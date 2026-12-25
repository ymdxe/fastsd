"""Execute the HTTP owner's batches on every tensor-parallel rank."""

from datetime import timedelta
import itertools
import threading
import time

import torch
import torch.distributed as dist
import torch.nn.functional as functional

from torch.distributed.tensor import DTensor, Replicate, Shard

from .runtime import accelerator_runtime
from .cache_protocol import CacheSnapshot
from .cache_transfer import CacheTransferManager
from .kvcache_batching import KVCacheModel_batching
from .kvcache_varlen import varlen_generate
from .minimal_prefetch import CudaH1Copy


# On the NPU build, torch.nn.functional.linear with a mixture of DTensor
# weights and inputs is decomposed to aten.matmul, whose DTensor sharding
# strategy is not registered.  The standard DTensor TP hooks still transform
# the inputs correctly; only the final linear kernel needs to use aten.mm,
# which does have a sharding strategy.  Keep this compatibility shim local to
# the process-TP service and transparent for non-DTensor weights.
_ORIGINAL_LINEAR = functional.linear


def _linear_with_dtensor(input, weight, bias=None):
    if not isinstance(weight, DTensor):
        return _ORIGINAL_LINEAR(input, weight, bias)
    if not isinstance(input, DTensor):
        # Column-wise weights expect replicated input; row-wise weights expect
        # the local input shard.  Normally the TP pre-hook already did this.
        rowwise = any(
            isinstance(placement, Shard) and placement.dim in (1, -1)
            for placement in weight.placements
        )
        input = DTensor.from_local(
            input,
            weight.device_mesh,
            [Shard(-1) if rowwise else Replicate()],
            run_check=False,
        )
    if input.ndim == 2:
        output = torch.mm(input, weight.t())
    else:
        original_shape = input.shape
        output = torch.mm(input.reshape(-1, original_shape[-1]), weight.t())
        output = output.reshape(*original_shape[:-1], output.shape[-1])
    if bias is not None:
        output = output + bias
    return output


functional.linear = _linear_with_dtensor


class CudaTPService:
    def __init__(self, model):
        self.model = model
        self.device = model.device
        self.rank = dist.get_rank()
        self.size = dist.get_world_size()
        self.lock = threading.Lock()
        self.failed = False
        # Commands carry small CPU metadata. The control group can wait during
        # an idle HTTP period without consuming an accelerator stream or collective timeout.
        self.commands = dist.new_group(backend="gloo", timeout=timedelta(hours=24))
        ready = torch.ones(1, dtype=torch.int32, device=self.device)
        dist.all_reduce(ready)
        self.startup_collective = {"backend": dist.get_backend(), "all_reduce_sum": int(ready.item())}
        if self.startup_collective["all_reduce_sum"] != self.size:
            raise RuntimeError("Distributed TP all_reduce failed during startup")
        self.forwards = 0

    def send(self, operation, *args):
        if self.failed:
            raise RuntimeError("Distributed TP execution already failed")
        with self.lock:
            try:
                dist.broadcast_object_list([(operation, args)], src=0, group=self.commands)
            except BaseException:
                self.failed = True
                raise

    def forward(self, manager, model, residuals, proc_ids, pad_token_id,
                *, is_prefill=False, sample_next=True, prefetched=None, cache_only=False, logit_lengths=None):
        lengths = [res.numel() for res in residuals]
        if any(length <= 0 for length in lengths):
            raise ValueError("Distributed TP requires nonempty forward residuals")
        caches = manager._past_key_values
        prefetched = prefetched or {}
        rows = [(pid, length, int(caches[pid].get_seq_length()) if pid in caches else 0,
                 prefetched.get(pid)) for pid, length in zip(proc_ids, lengths, strict=True)]
        tokens = torch.cat([res.to(device=self.device, dtype=torch.long).reshape(-1) for res in residuals])
        self.send("forward", rows, is_prefill, cache_only, logit_lengths)
        try:
            dist.broadcast(tokens, src=0)
            result = varlen_generate(manager, model, list(tokens.split(lengths)), proc_ids,
                                     pad_token_id, is_prefill=is_prefill, sample_next=sample_next,
                                     cache_only=cache_only, logit_lengths=logit_lengths)
            self.forwards += 1
            return result
        except BaseException:
            self.failed = True
            raise

    def finish(self):
        self.send("stop")
        stats = [None] * self.size
        dist.gather_object(None, stats, dst=0, group=self.commands)
        return stats[1:]

    @torch.no_grad()
    def serve(self, args):
        """Apply rank 0's forward and placement decisions to this rank's KV."""
        manager = KVCacheModel_batching(self.model, attention_backend=args.target_attention_backend)
        manager.vocab_size = self.model.config.vocab_size
        manager.bounded_probabilities = True
        caches = manager._past_key_values
        runtime = accelerator_runtime(self.device) or torch.cuda
        stream = runtime.current_stream(self.device)
        transfers = CacheTransferManager(self.device, warmup_pool=False,
                                         pinned_pool_bytes=int(args.pinned_pool_mb) * 1024 ** 2)
        prefetch = CudaH1Copy(self.device)
        candidates = {}
        offloaded_sources = {}
        retired = []
        prefetch_bytes = 0

        def retire(pid):
            ticket = candidates.pop(pid, None)
            if ticket is not None:
                retired.append(ticket)

        while True:
            message = [None]
            dist.broadcast_object_list(message, src=0, group=self.commands)
            operation, payload = message[0]
            for ticket in retired[:]:
                if prefetch.ready(ticket):
                    prefetch.release(ticket)
                    retired.remove(ticket)
            transfers.collect()
            if operation == "stop":
                break
            if operation == "drop":
                pid, = payload
                retire(pid)
                manager.reset(pid)
                offloaded_sources.pop(pid, None)
            elif operation == "evict":
                pid, length, owner_source = payload
                retire(pid)
                cache = caches[pid]
                cache.crop(length)
                transfers.mark_computed(cache, producer_stream=stream)
                caches[pid] = transfers.submit_d2h(cache).destination_cache
                offloaded_sources[pid] = owner_source
            elif operation == "prefetch":
                pid, owner_source, ticket_id = payload
                if offloaded_sources.get(pid) != owner_source:
                    continue  # forward or eviction superseded the H1 snapshot
                retire(pid)
                snapshot = CacheSnapshot.capture(caches[pid], owner=pid)
                nbytes = prefetch.describe(snapshot.cache)
                if nbytes:
                    # The D2H ticket can finish after the owner's matching
                    # event. Join it on this rank's H1 copy stream.
                    ready = getattr(snapshot.cache, "_fastsd_ready_event", None)
                    if ready is not None:
                        prefetch._stream().wait_event(ready)
                    try:
                        ticket = prefetch.allocate(pid, snapshot, nbytes, time.monotonic())
                    except torch.OutOfMemoryError:
                        continue  # the next forward uses demand restore on this rank
                    prefetch.submit(ticket)
                    ticket.tp_ticket_id = ticket_id
                    candidates[pid] = ticket
                    prefetch_bytes += ticket.submitted_bytes
            elif operation == "retire":
                pid, ticket_id = payload
                candidate = candidates.get(pid)
                if candidate is not None and candidate.tp_ticket_id == ticket_id:
                    retire(pid)
            elif operation == "forward":
                rows, is_prefill, cache_only, logit_lengths = payload
                proc_ids, lengths, positions, ticket_ids = zip(*rows)
                tokens = torch.empty(sum(lengths), dtype=torch.long, device=self.device)
                dist.broadcast(tokens, src=0)
                leases = []
                try:
                    for pid, length, ticket_id in zip(proc_ids, positions, ticket_ids):
                        candidate = candidates.get(pid)
                        retire(pid)
                        was_offloaded = offloaded_sources.pop(pid, None) is not None
                        if length == 0:
                            manager.reset(pid)
                            continue
                        cache = caches[pid]
                        if int(cache.get_seq_length()) < length:
                            raise RuntimeError(f"Distributed TP cache for {pid!r} is shorter than {length}")
                        if candidate is not None and candidate.tp_ticket_id == ticket_id:
                            stream.wait_event(candidate.copy_done)
                            cache = prefetch.consume(candidate, stream)
                        elif was_offloaded:
                            cache.crop(length)
                            lease = transfers.bind_to_consumer(transfers.submit_h2d(cache), compute_stream=stream)
                            leases.append(lease)
                            cache = lease.cache
                        cache.crop(length)
                        caches[pid] = cache
                    varlen_generate(manager, self.model, list(tokens.split(lengths)), proc_ids,
                                    None, is_prefill=is_prefill, sample_next=False, return_results=False,
                                    cache_only=cache_only, logit_lengths=logit_lengths)
                    self.forwards += 1
                finally:
                    for lease in leases:
                        transfers.release_consumer(lease, compute_stream=stream)
            else:
                raise RuntimeError(f"Unknown Distributed TP command {operation!r}")
        for ticket in [*retired, *candidates.values()]:
            prefetch.finish(ticket)
            prefetch.release(ticket)
        transfers.close()
        stream.synchronize()
        dist.gather_object({"rank": self.rank, "device": str(self.device), "forwards": self.forwards,
                            "h2d_bytes": transfers.metrics["h2d_bytes"] + prefetch_bytes,
                            "d2h_bytes": transfers.metrics["d2h_bytes"], "prefetch_bytes": prefetch_bytes,
                            "max_memory_allocated": runtime.max_memory_allocated(self.device),
                            "max_memory_reserved": runtime.max_memory_reserved(self.device)},
                           dst=0, group=self.commands)


class DistributedH1Copy(CudaH1Copy):
    """Mirror the owner's submitted H1 tickets on the peer ranks."""

    def __init__(self, device, tp):
        super().__init__(device)
        self.tp = tp
        self.ticket_ids = itertools.count()

    def submit(self, ticket):
        super().submit(ticket)
        ticket.tp_ticket_id = next(self.ticket_ids)
        self.tp.send("prefetch", ticket.pid, ticket.snapshot.source_identity, ticket.tp_ticket_id)

    def release(self, ticket):
        if hasattr(ticket, "tp_ticket_id") and not self.tp.failed:
            self.tp.send("retire", ticket.pid, ticket.tp_ticket_id)
        super().release(ticket)
