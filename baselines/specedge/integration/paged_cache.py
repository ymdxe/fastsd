"""On-demand, page-backed KV for the official single-chain verifier."""

from collections import OrderedDict
from dataclasses import dataclass, field
from time import perf_counter, time_ns

import torch

from offload import empty_stats
from tp import ShardedCache


@dataclass
class SequenceKV:
    request_id: int
    length: int = 0
    pages: list = field(default_factory=list)


class PagedKVStore:
    def __init__(self, config, devices, dtype, block_tokens, budget_bytes, *, observe_copy=None):
        self.devices = tuple(devices)
        if not self.devices or block_tokens <= 0 or config.num_key_value_heads % len(self.devices):
            raise ValueError("invalid page size or TP layout for SpecEdge paged KV")
        self.dtype = dtype
        self.block_tokens = block_tokens
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        self.page_shape = (2, config.num_hidden_layers, config.num_key_value_heads // len(devices),
                           block_tokens, head_dim)
        self.page_bytes = len(devices) * torch.empty((), dtype=dtype).element_size()
        for dimension in self.page_shape:
            self.page_bytes *= dimension
        self.capacity = budget_bytes // self.page_bytes
        if self.capacity < 1:
            raise MemoryError(f"SpecEdge requires {self.page_bytes} bytes for a KV page; budget is {budget_bytes}")
        self.sessions = {}
        self.resident = OrderedDict()
        self.used_pages = 0
        self.peak_pages = 0
        self.observe_copy = observe_copy

    def page_count(self, length):
        return (length + self.block_tokens - 1) // self.block_tokens

    def create(self, client, request_id):
        self.release(client)
        self.sessions[client] = SequenceKV(request_id)
        return self.sessions[client]

    def release(self, client, request_id=None):
        session = self.sessions.get(client)
        if session is None or (request_id is not None and session.request_id != request_id):
            return False
        if client in self.resident:
            self.resident.pop(client)
            self.used_pages -= len(session.pages)
        self.sessions.pop(client)
        session.pages.clear()
        return True

    def _allocate(self):
        return tuple(torch.empty(self.page_shape, dtype=self.dtype, device=device) for device in self.devices)

    def _record_copy(self, direction, client, session, stats, started_ns, started_s):
        elapsed_ms = (perf_counter() - started_s) * 1000
        nbytes = session.length * (self.page_bytes // self.block_tokens)
        stats["restores" if direction == "h2d" else "evictions"] += 1
        stats[f"{direction}_bytes"] += nbytes
        stats["io_stall_ms_total"] += elapsed_ms
        stats["io_stall_count"] += 1
        if direction == "h2d":
            stats["exposed_h2d_stall_ms"] += elapsed_ms
        if self.observe_copy is not None:
            self.observe_copy(direction, client, session.request_id, nbytes, started_ns, elapsed_ms)

    def _offload(self, client, stats):
        session = self.sessions[client]
        started_ns, started_s = time_ns(), perf_counter()
        backing = []
        for index, page in enumerate(session.pages):
            valid = min(self.block_tokens, session.length - index * self.block_tokens)
            backing.append(tuple(shard[..., :valid, :].to("cpu", copy=True) for shard in page))
        self.used_pages -= len(session.pages)
        session.pages = backing
        self.resident.pop(client)
        self._record_copy("d2h", client, session, stats, started_ns, started_s)

    def reserve(self, lengths, stats):
        """Allocate for a group that fits, protecting its hits and page growth."""
        pages = {client: self.page_count(length) for client, length in lengths.items()}
        if sum(pages.values()) > self.capacity:
            raise ValueError("SpecEdge verify group exceeds its KV page capacity")
        additional = sum(count - (len(self.sessions[client].pages) if client in self.resident else 0)
                         for client, count in pages.items())
        for victim in list(self.resident):
            if self.used_pages + additional <= self.capacity:
                break
            if victim not in pages:
                # Match the existing policy's attribution to the request requiring space.
                self._offload(victim, stats[next(iter(pages))])
        for client, count in pages.items():
            session = self.sessions[client]
            resident = client in self.resident
            if not resident:
                backing = session.pages
                started_ns, started_s = time_ns(), perf_counter()
                restored = []
                for page in backing:
                    destination = self._allocate()
                    for shard, host in zip(destination, page, strict=True):
                        shard[..., :host.shape[-2], :].copy_(host)
                    restored.append(destination)
                session.pages = restored
                self.used_pages += len(restored)
                self.resident[client] = None
                if backing:
                    self._record_copy("h2d", client, session, stats[client], started_ns, started_s)
            while len(session.pages) < count:
                session.pages.append(self._allocate())
                self.used_pages += 1
            self.resident.move_to_end(client)
            self.peak_pages = max(self.peak_pages, self.used_pages)

    def commit(self, client, length):
        session = self.sessions[client]
        keep = self.page_count(length)
        self.used_pages -= len(session.pages) - keep
        del session.pages[keep:]
        session.length = length


class PagedAttentionShard:
    """Stage only one layer's live prefixes for the official SDPA kernel."""

    def __init__(self, rank, device, block_tokens):
        self.rank = rank
        self.device = device
        self.block_tokens = block_tokens
        self.rows = ()

    def update(self, key, value, layer_idx, cache_batch_indices, cache_seq_indices):
        key_length = max(start + width for _, start, width in self.rows)
        shape = (len(self.rows), key.shape[1], key_length, key.shape[3])
        keys, values = key.new_zeros(shape), value.new_zeros(shape)
        for row, (session, start, width) in enumerate(self.rows):
            end = start + width
            for index in range((end + self.block_tokens - 1) // self.block_tokens):
                block_start = index * self.block_tokens
                upper = min(end, block_start + self.block_tokens)
                lower = max(start, block_start)
                page = session.pages[index][self.rank]
                page_key, page_value = page[0, layer_idx], page[1, layer_idx]
                if lower < upper:
                    target = slice(lower - block_start, upper - block_start)
                    source = slice(lower - start, upper - start)
                    page_key[:, target].copy_(key[row, :, source])
                    page_value[:, target].copy_(value[row, :, source])
                keys[row, :, block_start:upper].copy_(page_key[:, :upper - block_start])
                values[row, :, block_start:upper].copy_(page_value[:, :upper - block_start])
        return keys, values


class PagedModelCache(ShardedCache):
    def __init__(self, devices, block_tokens):
        self.shards = [PagedAttentionShard(rank, device, block_tokens) for rank, device in enumerate(devices)]
        self.cached_args = {}


class PagedBatchEngine:
    def __init__(self, model, devices, block_tokens):
        self.model = model
        self.cache = PagedModelCache(devices, block_tokens)

    def forward(self, rows, input_ids, position_ids, attention_mask, *, prefill=False):
        for shard in self.cache.shards:
            shard.rows = rows
        cache = self.cache.shards[0] if len(self.cache.shards) == 1 else self.cache
        device = input_ids.device
        batch, width = input_ids.shape
        batch_indices = torch.arange(batch, device=device).repeat_interleave(width)
        starts = torch.tensor([start for _, start, _ in rows], device=device)
        seq_indices = starts.unsqueeze(1) + torch.arange(width, device=device)
        try:
            forward = self.model.get_decoder() if prefill else self.model
            mask = attention_mask.eq(0).to(attention_mask.dtype) * torch.finfo(attention_mask.dtype).min
            return forward(input_ids=input_ids, position_ids=position_ids, past_key_values=cache,
                           cache_batch_indices=batch_indices, cache_seq_indices=seq_indices.flatten(),
                           attention_mask=mask)[0]
        finally:
            for shard in self.cache.shards:
                shard.rows = ()
            self.cache.cached_args.clear()
