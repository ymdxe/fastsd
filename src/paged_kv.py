"""Block-table KV storage for the custom varlen target executor."""
from collections import deque
from itertools import accumulate
from threading import Lock

import torch

from .runtime import accelerator_runtime


class PageCapacityError(RuntimeError):
    pass


class PagedKVPool:
    """One block ID describes the same token positions on every layer/shard."""

    def __init__(self, *, layers, devices, heads, head_dim, dtype, budget_bytes, block_tokens):
        self.devices = tuple(devices)
        self.block_tokens = block_tokens
        self.bytes_per_token = 2 * layers * len(devices) * heads * head_dim * dtype.itemsize
        self.block_bytes = self.bytes_per_token * block_tokens
        self.capacity = budget_bytes // self.block_bytes
        if not self.capacity:
            raise ValueError(f"Paged KV budget must fit one block ({self.block_bytes} bytes)")
        shape = (self.capacity, block_tokens, heads, head_dim)
        self.layers = tuple((torch.empty(shape, device=device, dtype=dtype),
                             torch.empty(shape, device=device, dtype=dtype))
                            for _ in range(layers) for device in devices)
        self.free = deque(range(self.capacity))
        self.pending = []
        self.lock = Lock()
        self.peak_pages = 0
        self.demand_floor = 0

    def block_count(self, tokens):
        return (tokens + self.block_tokens - 1) // self.block_tokens

    def rounded_bytes(self, tokens):
        return self.block_count(tokens) * self.block_bytes

    def _collect(self, *, wait=False):
        remaining = []
        for blocks, events in self.pending:
            if wait:
                for event in events:
                    event.synchronize()
            if wait or all(event.query() for event in events):
                self.free.extend(blocks)
            else:
                remaining.append((blocks, events))
        self.pending = remaining

    def available_bytes(self, *, wait=False):
        with self.lock:
            self._collect(wait=wait)
            return len(self.free) * self.block_bytes

    def protect_demand(self, nbytes):
        with self.lock:
            self.demand_floor = nbytes // self.block_bytes

    def allocate(self, count, *, speculative=False):
        with self.lock:
            required = count + self.demand_floor if speculative else count
            if required > len(self.free):
                self._collect()
            if count > len(self.free) and not speculative:
                self._collect(wait=True)
            if required > len(self.free):
                raise PageCapacityError(f"Paged KV needs {count} free blocks and has {len(self.free)}")
            result = [self.free.popleft() for _ in range(count)]
            if not speculative:
                self.demand_floor = max(0, self.demand_floor - count)
            self.peak_pages = max(self.peak_pages, self.capacity - len(self.free))
            return result

    def release(self, blocks, events):
        with self.lock:
            if events:
                self.pending.append((tuple(blocks), events))
            else:
                self.free.extend(blocks)

    def fence(self):
        events = []
        for device in self.devices:
            runtime = accelerator_runtime(device)
            if runtime is not None:
                event = runtime.Event()
                event.record(runtime.current_stream(device))
                events.append(event)
        return tuple(events)

    def create(self, length, *, speculative=False):
        cache = PagedKVCache(self)
        cache.reserve(length, speculative=speculative)
        cache.length = length
        return cache


class PagedKVCache:
    def __init__(self, pool):
        self.pool = pool
        self.blocks = []
        self.length = 0
        self.events = ()
        self._fastsd_devices = pool.devices if len(pool.devices) > 1 else ()

    def get_seq_length(self):
        return self.length

    def reserve(self, length, *, speculative=False):
        needed = self.pool.block_count(length) - len(self.blocks)
        if needed > 0:
            self.blocks.extend(self.pool.allocate(needed, speculative=speculative))

    def crop(self, length):
        length = self.length + length if length < 0 else length
        self.length = min(self.length, max(0, length))
        count = self.pool.block_count(self.length)
        if len(self.blocks) > count:
            self.pool.release(self.blocks[count:], self.events)
            del self.blocks[count:]

    def __del__(self):
        if self.blocks:
            self.pool.release(self.blocks, self.events)

    def transfer_views(self):
        """Page-major segments ordered by layer and then TP shard."""
        segments = []
        for index, block in enumerate(self.blocks[:self.pool.block_count(self.length)]):
            valid = min(self.pool.block_tokens, self.length - index * self.pool.block_tokens)
            segments.extend((key[block, :valid], value[block, :valid]) for key, value in self.pool.layers)
        return segments

    def host_copy(self, views):
        return PagedHostCache(self.pool, self.length, views)


class PagedHostCache:
    """Pinned committed segments, with no references to individual device pages."""
    def __init__(self, pool, length, views):
        self.pool = pool
        self.length = length
        self.views = views
        self._fastsd_devices = pool.devices if len(pool.devices) > 1 else ()

    def get_seq_length(self):
        return self.length

    def transfer_views(self):
        return self.views


class PagedAdmissionBudget:
    """Account for the peak live pages of the selected verify and prefill slices."""

    def __init__(self, pool):
        self.pool = pool
        self.pages = {}
        self.used = 0

    def admit(self, item, execution_slice):
        if item.task_type == 'prefill':
            tokens = execution_slice.offset + execution_slice.draft_token_count
        else:
            tokens = item.base_prefix_len + item.accepted_so_far + execution_slice.draft_token_count
        pages = self.pool.block_count(tokens)
        used = self.used - self.pages.get(item.work_id, 0) + pages
        if used > self.pool.capacity:
            if not self.pages:
                raise PageCapacityError(
                    f"A single target sequence needs {pages} KV pages and the pool has {self.pool.capacity}")
            return False
        self.pages[item.work_id] = pages
        self.used = used
        return True


class PagedBatch:
    """Stable physical slots for appends and a block table for attention."""
    def __init__(self, caches, ranges):
        self.pool = caches[0].pool
        block_tokens = self.pool.block_tokens
        self.query_lengths = tuple(end - start for start, end, _ in ranges)
        self.ends_q = tuple(accumulate(self.query_lengths))
        self.key_lengths = tuple(cached + end - start for start, end, cached in ranges)
        self.slots = []
        rows = []
        for cache, (_, _, cached), length in zip(caches, ranges, self.key_lengths):
            cache.reserve(length)
            rows.append(cache.blocks[:self.pool.block_count(length)])
            for position in range(cached, length):
                block, offset = divmod(position, block_tokens)
                self.slots.append(cache.blocks[block] * block_tokens + offset)
        width = max(map(len, rows))
        # The kernel uses sequence lengths to mask unused cells.
        self.table = [row + [0] * (width - len(row)) for row in rows]

    def metadata(self, device):
        slots = torch.tensor(self.slots, device=device, dtype=torch.long)
        table = torch.tensor(self.table, device=device, dtype=torch.int32)
        return slots, table


def make_paged_pool(model, args, *, tp_size=1):
    """Use the aggregate KV budget for all shards, including CUDA process TP."""
    devices = getattr(model, "tp_devices", ()) or (model.device,)
    heads = model.config.num_key_value_heads // tp_size
    head_dim = getattr(model.model.layers[0].self_attn, "head_dim",
                       model.config.hidden_size // model.config.num_attention_heads)
    rank_budget = int(args.kv_residency_budget_mb) * 1024 ** 2 * len(devices) // tp_size
    return PagedKVPool(layers=len(model.model.layers), devices=devices, heads=heads,
                       head_dim=head_dim, dtype=model.dtype, budget_bytes=rank_budget,
                       block_tokens=128 if model.device.type == "npu" else 256)
