"""H1-only speculative KV copies without an arena or chunking.

The worker owns copy submission. Formal KV is installed only by the executor,
after a nonblocking readiness and snapshot check. Unclaimed copies always run
to completion, including copies invalidated by release or a demand restore.
"""

from collections import deque
from dataclasses import dataclass
import threading
import time

from .cache_devices import kv_copy_group, kv_copy_stream, kv_layer_device, record_cache_consumer
from diagnostic_trace import trace as DIAG
from .cache_protocol import prefetch_horizon, prefetch_pid
from .cache_residency import CPU_RESIDENT, EMERGENCY_FREE_BYTES
from .cache_views import transfer_views
from .paged_kv import PageCapacityError, PagedHostCache


def matching_snapshot(previous, current):
    return (previous is not None and current is not None
            and previous.cache is current.cache
            and previous.session_epoch == current.session_epoch
            and previous.content_version == current.content_version
            and previous.valid_len == current.valid_len)


@dataclass(eq=False)
class H1Ticket:
    pid: object
    snapshot: object
    destination_cache: object
    copy_done: object
    copy_start: object
    nbytes: int
    prepared_at: float
    state: str = "prepared"
    reported: bool = False
    submitted: bool = False
    fenced: bool = False
    wait_on_consume: bool = False
    submitted_bytes: int = 0
    session_hint: bool = False
    promoted: bool = False

    def matches(self, snapshot):
        return matching_snapshot(self.snapshot, snapshot)


class CudaH1Copy:
    """Allocate the complete destination before submitting any H2D work."""

    def __init__(self, device, *, devices=()):
        import torch
        from .cache_views import dynamic_cache_from_views
        from .runtime import accelerator_runtime

        self.torch = torch
        self.runtime = accelerator_runtime(device)
        self.make_cache = dynamic_cache_from_views
        self.device = torch.device(device)
        self.stream = None
        self.devices = devices
        self.peer_streams = {}

    def _stream(self):
        if self.stream is None:
            self.stream = self.runtime.Stream(device=self.device)
        return self.stream

    def free_bytes(self):
        if self.devices:
            return len(self.devices) * min(self.runtime.mem_get_info(device)[0] for device in self.devices)
        return self.runtime.mem_get_info(self.device)[0]

    @staticmethod
    def source_ready(cache):
        event = getattr(cache, "_fastsd_ready_event", None)
        return event is None or event.query()

    def describe(self, cache):
        from .runtime import is_pinned_for

        tensors = [tensor for pair in transfer_views(cache) for tensor in pair]
        if not tensors or any(t.device.type != "cpu" or not is_pinned_for(t, self.device) for t in tensors):
            return 0
        if isinstance(cache, PagedHostCache):
            return cache.pool.rounded_bytes(cache.get_seq_length())
        return sum(t.numel() * t.element_size() for t in tensors)

    def allocate(self, pid, snapshot, nbytes, prepared_at):
        torch = self.torch
        # Allocate destinations up front. NPU peer DMA also uses temporary primary storage.
        with self.runtime.stream(self._stream()):
            if isinstance(snapshot.cache, PagedHostCache):
                destination = snapshot.cache.pool.create(snapshot.valid_len, speculative=True)
            else:
                pairs = []
                for index, pair in enumerate(transfer_views(snapshot.cache)):
                    device = kv_layer_device(snapshot.cache, index, self.device)
                    # NPU peers use the primary context for allocation and D2D submission.
                    stream = self.stream
                    if self.devices:
                        stream = kv_copy_stream(self.runtime, stream, self.peer_streams, device)
                    with self.runtime.stream(stream):
                        pairs.append(tuple(torch.empty_like(t, device=device) for t in pair))
                destination = self.make_cache(pairs, devices=self.devices)
            start = self.runtime.Event(enable_timing=True)
            done = self.runtime.Event(enable_timing=True)
            # PyTorch creates CUDA events lazily: materialize both before DMA
            # so recording the completion fence needs no new event allocation.
            start.record(self.stream)
            done.record(self.stream)
        return H1Ticket(pid, snapshot, destination, done, start, nbytes, prepared_at)

    def submit(self, ticket, *, wait_for_source=False):
        if DIAG.final_dir:
            ticket.submit_mono_s = time.monotonic()
            ticket.copy_sizes_bytes = []
        with self.runtime.stream(self._stream()):
            if wait_for_source:
                producer = getattr(ticket.snapshot.cache, "_fastsd_ready_event", None)
                if producer is not None:
                    self.stream.wait_event(producer)
            ticket.copy_start.record(self.stream)
            ticket.submitted = True
            try:
                with kv_copy_group(self.runtime, self.stream, self.peer_streams,
                                   dependency=ticket.copy_start, sharded=bool(self.devices)) as copy:
                    for source_pair, target_pair in zip(transfer_views(ticket.snapshot.cache),
                                                        transfer_views(ticket.destination_cache)):
                        for source, target in zip(source_pair, target_pair):
                            copy(source, target)
                            size = source.numel() * source.element_size()
                            ticket.submitted_bytes += size
                            if DIAG.final_dir:
                                ticket.copy_sizes_bytes.append(size)
            finally:
                # Also fence a partially submitted copy if submission fails.
                ticket.copy_done.record(self.stream)
                ticket.fenced = True

    @staticmethod
    def ready(ticket):
        return ticket.fenced and ticket.copy_done.query()

    @staticmethod
    def copy_ms(ticket):
        return ticket.copy_start.elapsed_time(ticket.copy_done)

    def consume(self, ticket, compute_stream):
        # Either host-ready, or the single consumer stream already waits on copy_done.
        record_cache_consumer(ticket.destination_cache, self.runtime, compute_stream,
                              ready=ticket.copy_done if self.devices else None)
        return ticket.destination_cache

    @staticmethod
    def release(ticket):
        ticket.snapshot = ticket.destination_cache = None
        ticket.copy_start = ticket.copy_done = None
        ticket.state = "retired"

    def finish(self, ticket):
        if not ticket.fenced:
            # A CUDA error prevented recording the final fence. Keep all
            # storage alive until shutdown can drain the whole copy stream.
            self.stream.synchronize()
            ticket.copy_done.record(self.stream)
            ticket.fenced = True
        ticket.copy_done.synchronize()

    def is_oom(self, error):
        from .runtime import is_device_oom

        return is_device_oom(error, self.device)


class H1Prefetcher:
    """One candidate table and at most one outstanding copy per pid.

    All speculative destinations share the H1 cap. The predicted pool
    publishes only the latest budgeted forecast to this worker.
    """

    def __init__(self, *, residency, manager, get_cache, driver, metrics,
                 max_bytes, reclaim=lambda needed: None, thread_setup=lambda: None,
                 tick=lambda: 0, clock=time.perf_counter, on_ready=None):
        self.residency, self.manager = residency, manager
        self.get_cache, self.driver = get_cache, driver
        self.metrics, self.max_bytes = metrics, max(0, int(max_bytes))
        self.reclaim, self.thread_setup, self.clock = reclaim, thread_setup, clock
        self.tick = tick
        self.on_ready = on_ready
        self.lock = residency.lock
        self.tickets, self.preparing = {}, set()
        self.reserved_bytes = 0
        self.queue, self.queued = deque(), set()
        self.condition = threading.Condition()
        self.budget_work = None
        self.budget_error = None
        self.stopped = False
        self.thread = None
        for name in ("prefetch_ready_hit", "prefetch_pending_hit", "prefetch_demand_miss", "prefetch_session_hits",
                     "prefetch_skipped_no_memory", "prefetch_skipped_stale",
                     "prefetch_copy_ms", "prefetch_copy_count", "prefetch_lead_ms",
                     "prefetch_lead_count", "prefetch_bytes", "prefetch_candidates",
                     "prefetch_candidates_created", "prefetch_candidates_peak",
                     "prefetch_allocation_oom", "prefetch_async_failed",
                     "prefetch_reserved_bytes_peak"):
            metrics.setdefault(name, 0)

    def start(self):
        if self.thread is None:
            self.thread = threading.Thread(target=self._run, name="fastsd-h1-prefetch", daemon=True)
            self.thread.start()

    def submit(self, targets, **_kwargs):
        added = False
        with self.condition:
            for target in targets:
                pid = prefetch_pid(target)
                if prefetch_horizon(target) == 1 and pid not in self.queued:
                    self.queue.append(pid)
                    self.queued.add(pid)
                    added = True
            self.condition.notify()
        return added

    refresh = submit

    def submit_budget(self, work):
        # Coalesce ingress updates instead of building a backlog of old plans.
        with self.condition:
            self.budget_work = work
            self.condition.notify()

    def stop(self):
        with self.condition:
            self.stopped = True
            self.condition.notify()

    def join(self, timeout=None):
        if self.thread is not None:
            self.thread.join(timeout)

    def _run(self):
        try:
            self.thread_setup()
        except Exception as exc:
            self._error(exc)
            self.budget_error = exc
            if self.on_ready is not None:
                self.on_ready()
            return
        while True:
            with self.condition:
                if not self.queue and self.budget_work is None and not self.stopped:
                    self.condition.wait(.01)
                if self.stopped:
                    return
                work = self.budget_work
                pid = self.queue.popleft() if self.queue else None
                self.queued.discard(pid)
            if work is not None:
                try:
                    work()
                except Exception as exc:
                    self.budget_error = exc
                    return
                finally:
                    with self.condition:
                        if self.budget_work is work:
                            self.budget_work = None
                    self.on_ready()
            try:
                self.collect()
                if pid is not None:
                    self.prepare(pid)
            except Exception as exc:
                self._error(exc)

    def _error(self, exc):
        self.metrics["prefetch_async_failed"] += 1
        self.metrics["prefetch_async_last_error"] = repr(exc)

    def _eligible_locked(self, pid):
        record = self.manager.get(pid)
        return (record is not None and record.state == CPU_RESIDENT
                and not record.in_transfer and not record.protected(self.tick())
                and pid not in self.residency.active and pid not in self.residency.reserved)

    def _snapshot_locked(self, pid):
        cache = self.get_cache(pid)
        return None if cache is None else self.residency.snapshot_locked(pid, cache)

    def matching_candidate(self, pid, snapshot):
        with self.lock:
            ticket = self.residency.candidates.get(pid)
            if ticket is not None and ticket.state == "copying" and ticket.matches(snapshot):
                return ticket
            return None

    def budget_source(self, pid):
        """Return a stable CPU source and its allocation size before reclaim."""
        with self.lock:
            if not self._eligible_locked(pid):
                return None, 0
            snapshot = self._snapshot_locked(pid)
            if snapshot is None:
                return None, 0
            if self.matching_candidate(pid, snapshot) is not None:
                return snapshot, 0  # Already included in reserved_bytes.
            if pid in self.tickets or pid in self.preparing:
                return None, 0
            size = self.driver.describe(snapshot.cache)
            return (snapshot, size) if size > 0 else (None, 0)

    def prepare(self, pid, *, wait_for_source=False, budget_source=None, session_hint=False,
                cancelled=None):
        with self.lock:
            if pid in self.tickets or pid in self.preparing or not self._eligible_locked(pid):
                return False
            snapshot = self._snapshot_locked(pid)
            if snapshot is None or (not wait_for_source and not self.driver.source_ready(snapshot.cache)):
                return False
            if budget_source is not None and not matching_snapshot(budget_source, snapshot):
                return False
            self.preparing.add(pid)
        ticket = None
        accounted = False
        copied_accounted = False
        try:
            size = self.driver.describe(snapshot.cache)
            if size <= 0:
                return False
            if budget_source is None:
                required = (0 if isinstance(snapshot.cache, PagedHostCache) else size) + EMERGENCY_FREE_BYTES
                free = self.driver.free_bytes()  # one admission check, never per chunk
                if free < required:
                    self.reclaim(required)
                    if self.driver.free_bytes() < required:
                        self.metrics["prefetch_skipped_no_memory"] += 1
                        return False
            with self.lock:
                current = self._snapshot_locked(pid)
                if (not matching_snapshot(snapshot, current)
                        or not self._eligible_locked(pid)):
                    self.metrics["prefetch_skipped_stale"] += 1
                    return False
                if self.reserved_bytes + size > self.max_bytes:
                    self.metrics["prefetch_skipped_no_memory"] += 1
                    return False
                self.reserved_bytes += size
                self.metrics["prefetch_reserved_bytes_peak"] = max(
                    self.metrics["prefetch_reserved_bytes_peak"], self.reserved_bytes)
                accounted = True
            ticket = self.driver.allocate(pid, snapshot, size, self.clock())
            with self.lock:
                current = self._snapshot_locked(pid)
                if ((cancelled is not None and cancelled()) or current is None
                        or not ticket.matches(current) or not self._eligible_locked(pid)):
                    self.metrics["prefetch_skipped_stale"] += 1
                    self.driver.release(ticket)
                    self.reserved_bytes -= size
                    accounted = False
                    return False
            if wait_for_source:
                self.driver.submit(ticket, wait_for_source=True)
            else:
                self.driver.submit(ticket)
            ticket.state = "copying"
            ticket.session_hint = session_hint
            self.metrics["prefetch_bytes"] += ticket.submitted_bytes if isinstance(snapshot.cache, PagedHostCache) else size
            copied_accounted = True
            self.metrics["prefetch_candidates_created"] += 1
            self.metrics["prefetch_async_submitted"] = self.metrics.get("prefetch_async_submitted", 0) + 1
            with self.lock:
                self.tickets[pid] = ticket
                current = self._snapshot_locked(pid)
                published = current is not None and ticket.matches(current) and self._eligible_locked(pid)
                if published:
                    self.residency.candidates[pid] = ticket
                else:
                    ticket.state = "draining"
                    self.metrics["prefetch_skipped_stale"] += 1
                self._gauge_locked()
            return published or budget_source is None
        except Exception as exc:
            if isinstance(exc, PageCapacityError):
                self.metrics["prefetch_skipped_no_memory"] += 1
            elif self.driver.is_oom(exc):
                self.metrics["prefetch_allocation_oom"] += 1
                self.metrics["prefetch_skipped_no_memory"] += 1
            else:
                self.metrics["prefetch_async_failed"] += 1
                self.metrics["prefetch_async_last_error"] = repr(exc)
            if ticket is not None and ticket.submitted:
                if not copied_accounted:
                    self.metrics["prefetch_bytes"] += ticket.submitted_bytes
                ticket.state = "draining"
                with self.lock:
                    self.tickets[pid] = ticket
            else:
                if ticket is not None:
                    self.driver.release(ticket)
                if accounted:
                    with self.lock:
                        self.reserved_bytes -= size
            return False
        finally:
            with self.lock:
                self.preparing.discard(pid)

    def _gauge_locked(self):
        count = len(self.residency.candidates)
        self.metrics["prefetch_candidates"] = count
        self.metrics["prefetch_candidates_peak"] = max(self.metrics["prefetch_candidates_peak"], count)

    def _report_locked(self, ticket):
        if not ticket.reported:
            if DIAG.final_dir and ticket.submitted_bytes:
                fields = dict(direction="h2d", purpose="prefetch", bytes=ticket.submitted_bytes,
                              chunk_end=1, **DIAG.ticket_fields(ticket))
                DIAG.emit("kv_copy_submit", submitted_mono_s=getattr(ticket, "submit_mono_s", None),
                          copy_sizes_bytes=getattr(ticket, "copy_sizes_bytes", None),
                          destination_identity=id(ticket.destination_cache), **fields)
                DIAG.gpu_span("kv_copy", ticket.copy_start, ticket.copy_done, **fields)
            elapsed_ms = self.driver.copy_ms(ticket)
            if elapsed_ms:
                self.metrics["prefetch_peak_bytes_per_s"] = max(
                    self.metrics.get("prefetch_peak_bytes_per_s", 0), ticket.submitted_bytes * 1000 / elapsed_ms)
            self.metrics["prefetch_copy_ms"] += elapsed_ms
            self.metrics["prefetch_copy_count"] += 1
            self.metrics["prefetch_async_completed"] = self.metrics.get("prefetch_async_completed", 0) + 1
            ticket.reported = True

    def _release_locked(self, ticket):
        if self.tickets.get(ticket.pid) is not ticket:
            return
        if self.residency.candidates.get(ticket.pid) is ticket:
            self.residency.candidates.pop(ticket.pid)
        self.tickets.pop(ticket.pid, None)
        if not ticket.promoted:
            self.reserved_bytes -= ticket.nbytes
        self.driver.release(ticket)
        self._gauge_locked()

    def promote(self, ticket):
        """The resident record now owns these bytes. Keep the ticket for tracing."""
        with self.lock:
            self.reserved_bytes -= ticket.nbytes
            ticket.promoted = True

    def collect(self):
        notify = False
        with self.lock:
            for ticket in list(self.tickets.values()):
                if ticket.state in {"claimed", "reclaiming"} or not self.driver.ready(ticket):
                    continue
                newly_ready = not ticket.reported
                self._report_locked(ticket)
                current = self._snapshot_locked(ticket.pid)
                stale = current is None or not ticket.matches(current)
                if ticket.state == "draining" or stale:
                    if stale and ticket.state != "draining":
                        self.metrics["prefetch_skipped_stale"] += 1
                    self._release_locked(ticket)
                elif newly_ready:
                    notify = True
        if notify and self.on_ready is not None:
            self.on_ready()

    def claim(self, pid, snapshot, *, stream_wait=False):
        with self.lock:
            ticket = self.residency.candidates.pop(pid, None)
            self._gauge_locked()
            if ticket is None:
                return None
            self.metrics["prefetch_claims"] = self.metrics.get("prefetch_claims", 0) + 1
            lead = max(0., (self.clock() - ticket.prepared_at) * 1000.)
            self.metrics["prefetch_lead_ms"] += lead
            self.metrics["prefetch_lead_count"] += 1
            self.metrics["prefetch_claim_lead_ms_sum"] = self.metrics.get("prefetch_claim_lead_ms_sum", 0) + lead
            self.metrics["prefetch_claim_lead_ms_max"] = max(
                self.metrics.get("prefetch_claim_lead_ms_max", 0), lead)
            if not ticket.matches(snapshot):
                self.metrics["prefetch_skipped_stale"] += 1
                self.retire(ticket)
                return None
            if not self.driver.ready(ticket):
                self.metrics["prefetch_pending_hit"] += 1
                if not stream_wait or not ticket.fenced:
                    self.retire(ticket)
                    return None
                ticket.wait_on_consume = True
            else:
                self._report_locked(ticket)
                self.metrics["prefetch_ready_hit"] += 1
            if ticket.session_hint:
                self.metrics["prefetch_session_hits"] += 1
            ticket.state = "claimed"
            return ticket

    def wait_for_candidate(self, pid):
        """Wait for an already submitted candidate, without claiming it."""
        with self.lock:
            ticket = self.residency.candidates.get(pid)
        # The admitted job reserves the session until both forward phases
        # finish. Wait outside the cache lock so unrelated work can proceed.
        if ticket is not None and not self.driver.ready(ticket):
            self.driver.finish(ticket)
            return True
        return False

    def consume(self, ticket, compute_stream):
        if ticket.wait_on_consume:
            # A claimed pending ticket retains the pinned source until retire/collect.
            trace_wait = getattr(DIAG, "kv_io_traced", False) and not self.driver.ready(ticket)
            if trace_wait:
                start = self.driver.runtime.Event(enable_timing=True)
                end = self.driver.runtime.Event(enable_timing=True)
                start.record(compute_stream)
            compute_stream.wait_event(ticket.copy_done)
            if trace_wait:
                end.record(compute_stream)
                DIAG.gpu_span("kv_io_wait", start, end, direction="h2d", stage="h1_consume",
                              **DIAG.ticket_fields(ticket))
        return self.driver.consume(ticket, compute_stream)

    def retire(self, ticket):
        with self.lock:
            if ticket.state == "retired":
                return
            if self.driver.ready(ticket):
                self._report_locked(ticket)
                self._release_locked(ticket)
            else:
                # Retain destination, event and pinned source until DMA ends.
                ticket.state = "draining"

    def _discard(self, pid, *, wait, demand=True):
        with self.lock:
            ticket = self.tickets.get(pid)
            if ticket is None or ticket.state in {"claimed", "reclaiming"}:
                return 0, False
            if self.residency.candidates.get(pid) is ticket:
                self.residency.candidates.pop(pid)
            # Own this unpublished ticket until retire. Concurrent collect must
            # neither release its fence nor return its bytes during finish().
            ticket.state = "reclaiming"
            self._gauge_locked()
        waited = wait and not self.driver.ready(ticket)
        if waited:
            started = time.time_ns()
            self.driver.finish(ticket)
            if demand and getattr(DIAG, "kv_io_traced", False):
                DIAG.kv_io_host_wait(started, "h2d", "demand_reclaim")
        self.retire(ticket)
        return ticket.nbytes, waited

    def discard_candidates(self, pids, *, wait=False, max_bytes=None, demand=True):
        """Unpublish unused copies and keep their storage fenced until DMA ends."""
        discarded = 0
        for pid in dict.fromkeys(pids):
            size, _ = self._discard(pid, wait=wait, demand=demand)
            discarded += size
            if max_bytes is not None and discarded >= max_bytes:
                break
        return discarded

    def abandon_unclaimed(self, *, keep_ready=()):
        """Drop the previous lookahead without waiting on its DMA fences.

        Claimed tickets belong to the admitted forward and are left intact.
        Unclaimed tickets are unpublished immediately.  A copy that is still
        in flight remains in ``draining`` until its completion event fires, so
        its destination and reservation cannot be released early.
        """
        keep_ready = set(keep_ready)
        with self.lock:
            pids = [pid for pid, ticket in self.tickets.items()
                    if ticket.state not in {"claimed", "reclaiming"}
                    and not (pid in keep_ready and self.driver.ready(ticket))]
        return self.discard_candidates(pids, wait=False, demand=False)

    def reclaim_paged_candidates(self, pool, demand, protected):
        """Release unmatched speculative pages when a real batch needs them."""
        protected = set(protected)
        waited = False
        with self.lock:
            pids = list(self.tickets)
        for pid in pids:
            if pool.available_bytes() >= demand:
                break
            if pid not in protected:
                _, synced = self._discard(pid, wait=True)
                waited |= synced
        return waited

    def close(self):
        self.stop()
        self.join()
        with self.lock:
            tickets = list(self.tickets.values())
        for ticket in tickets:
            self.driver.finish(ticket)
            self.retire(ticket)
