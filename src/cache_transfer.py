"""Event-fenced KV transport. Submission never touches the compute stream."""
from collections import defaultdict
from contextlib import contextmanager
import threading
import time
import json
import math
from diagnostic_trace import trace as DIAG, request_meta as diag_req, item_meta as diag_item, queue_rows as diag_queues, backlog as diag_backlog
import weakref
import torch
from .runtime import accelerator_runtime, device_type, is_accelerator, is_pinned_for
from .cache_views import dynamic_cache_from_views, transfer_views
from .paged_kv import PageCapacityError, PagedHostCache, PagedKVCache
from .cache_devices import kv_copy_group, kv_copy_stream, kv_layer_device, record_cache_consumer
from .cache_protocol import CacheSnapshot, CacheLease, KVTransferTicket


def _shape_key(shape):
    """A stable key usable by runtime contexts and saved replay evidence."""
    if isinstance(shape, str):
        return shape
    return json.dumps(shape, sort_keys=True, separators=(",", ":"))


def _percentile(values, quantile):
    values = sorted(float(value) for value in values)
    position = (len(values) - 1) * quantile
    low = int(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (position - low)


class OverlapController:
    """Only replay-calibrated contexts receive speculative compute-window DMA.

    Unknown shapes pause. Explicit probes are bounded and recorded separately;
    normal runtime observations can revoke, but never invent, calibration.
    """

    def __init__(self, group_bytes, rate_bytes_per_second, idle_rate_bytes_per_second,
                 *, online_fraction=0.0, clock=time.perf_counter):
        self.group_bytes = int(group_bytes)
        self.rate = float(rate_bytes_per_second)
        self.idle_rate = float(idle_rate_bytes_per_second)
        # Online mode: no calibration file, so compute-window DMA runs at a
        # conservative fraction of the idle rate and disables itself when the
        # measured forward time degrades.  0.0 keeps the old strict gate.
        self.online_fraction = max(0.0, float(online_fraction))
        online_idle_rate = (
            0.0 if self.online_fraction <= 0.0 else
            float("inf") if math.isinf(self.idle_rate)
            else self.idle_rate * self.online_fraction
        )
        self.online_rate = max(0.0, min(self.rate, online_idle_rate))
        self.online_baselines = {}
        self.online_violations = {}
        self.online_paused = set()
        self.clock = clock
        self.profiles = {}
        self.context = None
        self.state, self.reason = "paused", "uncalibrated_context"
        self.transitions = []
        self.changed_at = clock()
        self.tokens, self.refilled_at = float(group_bytes), clock()
        self.lock = threading.RLock()

    def _transition(self, state, reason, group_bytes, rate):
        now = self.clock()
        if (state, reason) != (self.state, self.reason):
            self.transitions.append(dict(state=state, reason=reason,
                previous_state=self.state, duration_s=now - self.changed_at,
                group_bytes=int(group_bytes),
                rate_bytes_per_second=(None if math.isinf(float(rate)) else float(rate)),
                context=self.context, at=now))
            self.state, self.reason, self.changed_at = state, reason, now

    def context_for(self, shape):
        with self.lock:
            self.context = _shape_key(shape)

    def install_calibration(self, shape, *, baseline_ms, sample_ms, group_bytes,
                            rate_bytes_per_second, evidence):
        baseline, sample = list(baseline_ms), list(sample_ms)
        if (len(baseline) < 5 or len(sample) != len(baseline)
                or not evidence or not all(math.isfinite(float(v)) and float(v) > 0
                                           for v in baseline + sample)):
            raise ValueError("calibration requires at least five positive paired samples and evidence")
        if not 0 < int(group_bytes) <= self.group_bytes or not 0 < float(rate_bytes_per_second) <= self.rate:
            raise ValueError("calibration exceeds configured speculative limits")
        p50 = _percentile(sample, .5) / _percentile(baseline, .5) - 1
        p95 = _percentile(sample, .95) / _percentile(baseline, .95) - 1
        passed = p50 <= .01 and p95 <= .02
        with self.lock:
            self.profiles[_shape_key(shape)] = dict(
                state="overlap" if passed else "paused",
                reason="paired_replay_pass" if passed else "paired_replay_failed",
                group_bytes=int(group_bytes), rate_bytes_per_second=float(rate_bytes_per_second),
                p50_increase=p50, p95_increase=p95, baseline_ms=_percentile(baseline, .5),
                evidence=evidence, sample_count=len(baseline), violations=0)
        return passed

    def install_probe(self, shape, *, group_bytes=256 * 1024,
                      rate_bytes_per_second=4 * 1024 ** 2, evidence):
        if not evidence or not 0 < group_bytes <= self.group_bytes or not 0 < rate_bytes_per_second <= self.rate:
            raise ValueError("probe requires evidence and limits within the configured budget")
        with self.lock:
            self.profiles[_shape_key(shape)] = dict(state="probe", reason="explicit_calibration_probe",
                group_bytes=int(group_bytes), rate_bytes_per_second=float(rate_bytes_per_second),
                evidence=evidence, violations=0)

    def allowance(self, *, computing, blocked_reason=None):
        with self.lock:
            profile = self.profiles.get(self.context)
            if blocked_reason:
                state, reason, group, rate = "paused", blocked_reason, 0, 0
            elif not computing:
                state, reason, group, rate = "overlap", "gpu_idle", self.group_bytes, self.idle_rate
            elif profile is None:
                if self.online_fraction > 0 and self.context not in self.online_paused:
                    state, reason = "overlap", "online_conservative"
                    group, rate = self.group_bytes, self.online_rate
                elif self.context in self.online_paused:
                    state, reason, group, rate = "paused", "online_disturbance_limit", 0, 0
                else:
                    state, reason, group, rate = "paused", "uncalibrated_context", 0, 0
            else:
                state, reason = profile["state"], profile["reason"]
                group, rate = profile["group_bytes"], profile["rate_bytes_per_second"]
                if state == "paused":
                    group, rate = 0, 0
            self._transition(state, reason, group, rate)
            now = self.clock()
            if math.isinf(rate):
                self.tokens = float(group)
            else:
                self.tokens = min(float(group), self.tokens + max(0, now - self.refilled_at) * rate)
            self.refilled_at = now
            return min(int(self.tokens), int(group))

    def consume(self, size):
        with self.lock:
            self.tokens = max(0, self.tokens - size)

    def observe(self, shape, milliseconds, *, speculative):
        with self.lock:
            key = _shape_key(shape)
            profile = self.profiles.get(key)
            if profile is None and self.online_fraction > 0:
                # Online mode learns its own per-shape baseline and disables
                # that shape once it repeatedly disturbs the forward.
                baseline = self.online_baselines.get(key)
                if not speculative:
                    self.online_baselines[key] = (milliseconds if baseline is None
                                                  else 0.8 * baseline + 0.2 * milliseconds)
                    return
                if baseline is None or key in self.online_paused:
                    return
                ratio = milliseconds / baseline - 1
                violations = self.online_violations.get(key, 0) + 1 if ratio > .02 else 0
                self.online_violations[key] = violations
                if violations >= 6:
                    self.online_paused.add(key)
                    self._transition("paused", "online_disturbance_limit",
                                     self.group_bytes, self.online_rate)
                elif violations >= 3:
                    # Back off globally: half the online rate, keep going.
                    self.online_rate = max(self.group_bytes / 1000.0, self.online_rate / 2)
                return
            if not speculative or profile is None or profile.get("baseline_ms") is None:
                return
            ratio = milliseconds / profile["baseline_ms"] - 1
            profile["violations"] = profile.get("violations", 0) + 1 if ratio > .02 else 0
            if profile["violations"] >= 6:
                profile.update(state="paused", reason="runtime_disturbance_limit")
            elif profile["violations"] >= 3:
                profile.update(state="throttled", reason="runtime_disturbance_throttle")
                profile["group_bytes"] = max(1, profile["group_bytes"] // 2)
                profile["rate_bytes_per_second"] /= 2

    def status(self):
        with self.lock:
            return dict(state=self.state, reason=self.reason, context=self.context,
                        duration_s=self.clock() - self.changed_at,
                        transitions=list(self.transitions), profiles=dict(self.profiles),
                        online_fraction=self.online_fraction,
                        online_rate_bytes_per_second=(
                            None if math.isinf(self.online_rate) else self.online_rate
                        ),
                        online_paused_shapes=sorted(self.online_paused))


class _StorageLease:
    """A slab interval survives DMA, consumers, and all registered cache owners."""

    def __init__(self, arena, offset, size):
        self.arena, self.offset, self.size = arena, offset, size
        self.events, self.owners = [], set()
        self.retired = False
        self.on_recycle = None

    def reusable(self):
        return self.retired and not self.owners and all(event.query() for event in self.events)


class _SlabArena:
    def __init__(self, tensor):
        self.tensor = tensor
        self.capacity = tensor.numel()
        self.free = [(0, self.capacity)]
        self.leases = []
        self.lock = threading.RLock()

    def collect(self):
        with self.lock:
            for lease in list(self.leases):
                if lease.reusable():
                    self.leases.remove(lease)
                    self.free.append((lease.offset, lease.size))
                    if lease.on_recycle is not None:
                        lease.on_recycle()
                        lease.on_recycle = None
            merged = []
            for offset, size in sorted(self.free):
                if merged and merged[-1][0] + merged[-1][1] == offset:
                    previous, count = merged[-1]
                    merged[-1] = previous, count + size
                else:
                    merged.append((offset, size))
            self.free = merged

    def acquire(self, tensors):
        sizes = [((tensor.numel() * tensor.element_size() + 255) // 256) * 256 for tensor in tensors]
        total = sum(sizes)
        self.collect()
        with self.lock:
            for index, (offset, size) in enumerate(self.free):
                if size < total:
                    continue
                self.free.pop(index)
                if total < size:
                    self.free.insert(index, (offset + total, size - total))
                lease = _StorageLease(self, offset, total)
                self.leases.append(lease)
                views = []
                cursor = offset
                for source, count in zip(tensors, sizes):
                    length = source.numel() * source.element_size()
                    views.append(self.tensor.narrow(0, cursor, length).view(source.dtype).view(source.shape))
                    cursor += count
                return lease, views
        return None, None


class _Lease:
    def __init__(self):
        self.tensors, self.events = [], []
        self.hits = self.misses = 0
        self.collect_ns = self.alloc_ns = self.pin_ns = self.wrap_ns = 0

    def ready(self):
        return all(e.query() for e in self.events)


class PinnedBufferPool:
    def __init__(self, max_bytes=128 * 1024 ** 2, *, device="cuda"):
        self.device = device
        self.max_bytes = int(max_bytes)
        self.free, self.pending = defaultdict(list), []
        self.bytes, self.closed = 0, False
        self.lock = threading.RLock()

    def collect(self):
        with self.lock:
            pending, self.pending = self.pending, []
            for lease in pending:
                if not lease.ready():
                    self.pending.append(lease)
                    continue
                for tensor in lease.tensors:
                    size = tensor.numel() * tensor.element_size()
                    if not self.closed and self.bytes + size <= self.max_bytes:
                        self.free[tensor.numel(), tensor.dtype].append(tensor)
                        self.bytes += size

    def acquire(self, like, lease):
        # Bucket by 64 tokens of this layer. A flat prefix stays contiguous
        # even when head count > 1 and the last sequence bucket isn't full.
        count = like.numel()
        length = like.shape[-2]
        capacity = ((length + 63) // 64 * 64 * (count // length)) if length >= 64 else count
        if capacity * like.element_size() > self.max_bytes:
            capacity = count
        key = capacity, like.dtype
        if not lease.tensors:
            start = time.perf_counter_ns()
            self.collect()
            lease.collect_ns = time.perf_counter_ns() - start
        with self.lock:
            bucket = self.free.get(key)
            if bucket:
                tensor = bucket.pop()
                if not bucket:
                    del self.free[key]
                self.bytes -= tensor.numel() * tensor.element_size()
                lease.hits += 1
            else:
                tensor = None
        if tensor is None:
            lease.misses += 1
            npu = device_type(self.device) == "npu"
            start = time.perf_counter_ns()
            tensor = torch.empty(capacity, dtype=like.dtype, device="cpu", pin_memory=not npu)
            lease.alloc_ns += time.perf_counter_ns() - start
            if npu:
                start = time.perf_counter_ns()
                tensor = tensor.pin_memory(device="npu")
                lease.pin_ns += time.perf_counter_ns() - start
        lease.tensors.append(tensor)
        return tensor.narrow(0, 0, count).view(like.shape)

    def release(self, lease, *, collect=True):
        with self.lock:
            self.pending.append(lease)
        if collect:
            self.collect()

    def close(self):
        with self.lock:
            self.closed = True
            pending, self.pending = self.pending, []
            self.free.clear()
            self.bytes = 0
        for lease in pending:
            for event in lease.events:
                event.synchronize()


class CacheTransferManager:
    def __init__(self, device, *, enabled=True, pinned_pool_bytes=128 * 1024 ** 2,
                 mode="overlap", prefetch_bytes=64 * 1024 ** 2,
                 chunk_bytes=4 * 1024 ** 2, headroom_bytes=512 * 1024 ** 2,
                 speculative_chunk_bytes=256 * 1024,
                 disturbance_budget=0.1, adaptive_fallback=False, record_timeline=False,
                 rate_bytes_per_second=64 * 1024 ** 2,
                 idle_rate_bytes_per_second=512 * 1024 ** 2,
                 online_fraction=0.0,
                 event_pool_size=256, warmup_pool=False):
        if mode not in {"overlap", "cpu_prepare"}:
            raise ValueError("unknown KV prefetch mode: " + str(mode))
        # ``0`` and ``inf`` are accepted as an explicit unlimited rate.  The
        # command-line layer uses 0 because JSON/config files cannot reliably
        # round-trip infinity.
        if float(rate_bytes_per_second) == 0:
            rate_bytes_per_second = float("inf")
        if float(idle_rate_bytes_per_second) == 0:
            idle_rate_bytes_per_second = float("inf")
        if (min(prefetch_bytes, headroom_bytes) < 0 or chunk_bytes <= 0
                or speculative_chunk_bytes <= 0
                or min(rate_bytes_per_second, idle_rate_bytes_per_second) <= 0
                or not all((math.isfinite(float(rate)) or math.isinf(float(rate))) for rate in (
                    rate_bytes_per_second, idle_rate_bytes_per_second))
                or event_pool_size < 2):
            raise ValueError("invalid KV transfer budget")
        self.runtime = accelerator_runtime(device)
        self.device = torch.device(device)
        self.enabled = bool(enabled and self.runtime is not None)
        self.mode = self.requested_mode = mode
        self.prefetch_limit, self.chunk_bytes = int(prefetch_bytes), int(chunk_bytes)
        self.speculative_chunk_bytes = int(speculative_chunk_bytes)
        self.headroom_bytes = int(headroom_bytes)
        self.pool = PinnedBufferPool(pinned_pool_bytes, device=self.device)
        self.lock = threading.RLock()  # metadata only, never allocation/copy/wait
        self.collect_lock = threading.RLock()
        self.gate = threading.Condition(threading.RLock())
        self.admitted = self.executing = self.submitting = 0
        self.demand_submitting = 0
        self.offload_submitting = 0
        self.last_compute = None
        self.pending = []
        self.speculative_bytes = 0
        self.metrics = defaultdict(float)
        for key in ("h2d_bytes", "d2h_bytes", "copies"):
            self.metrics[key] = 0
        self.metrics["prefetch_bytes_by_horizon"] = {}
        self.metrics["speculative_bytes_by_horizon"] = {}
        self.metrics["kv_transfer_by_horizon"] = {}
        self.metrics["kv_transfer_recent_tickets"] = []
        self.metrics["kv_transfer_timing_basis"] = "host_first_submission_to_completion_observed"
        self.metrics["configured_pinned_pool_bytes"] = int(pinned_pool_bytes)
        self.metrics["configured_chunk_bytes"] = int(chunk_bytes)
        self.metrics["configured_speculative_chunk_bytes"] = int(speculative_chunk_bytes)
        self.metrics["configured_rate_bytes_per_s"] = (
            None if math.isinf(rate_bytes_per_second) else float(rate_bytes_per_second)
        )
        self.metrics["configured_idle_rate_bytes_per_s"] = (
            None if math.isinf(idle_rate_bytes_per_second) else float(idle_rate_bytes_per_second)
        )
        self.forward_baselines = {}
        self.controller = OverlapController(chunk_bytes, rate_bytes_per_second,
                                            idle_rate_bytes_per_second,
                                            online_fraction=online_fraction)
        self.gpu_arena = None
        self.event_pool_size = int(event_pool_size)
        self._events = []
        self._cache_owners = {}
        self.calibration_context = None
        self.timeline = [] if record_timeline or DIAG.active else None
        # Streams are created on first use so a BYPASS run allocates nothing.
        self._h2d_stream = None
        self._prefetch_stream = None
        self._d2h_stream = None
        self._tp_copy_streams = {"h2d": {}, "d2h": {}}
        if DIAG.active and self.enabled: DIAG.gpu_init(torch, self.device)
        if self.enabled and warmup_pool:
            self.warmup_prefetch_pool()

    def _stream(self, name):
        """Return (and lazily create) one of the transfer streams."""

        attribute = "_" + name
        stream = getattr(self, attribute)
        if stream is None and self.enabled:
            stream = self.runtime.Stream(device=self.device)
            setattr(self, attribute, stream)
        return stream

    @property
    def h2d_stream(self):
        return self._stream("h2d_stream")

    @property
    def prefetch_stream(self):
        return self._stream("prefetch_stream")

    @property
    def d2h_stream(self):
        return self._stream("d2h_stream")

    def warmup_prefetch_pool(self):
        """Controlled maintenance only: no allocation or driver query in forward."""
        if not self.enabled or self.gpu_arena is not None:
            return
        with self.gate:
            if self.executing or self.admitted or self.submitting:
                raise RuntimeError("prefetch pool warmup requires an idle executor")
            free, _ = self.runtime.mem_get_info(self.device)
            capacity = min(self.prefetch_limit, max(0, free - self.headroom_bytes))
            if capacity <= 0:
                self.metrics["prefetch_pool_unavailable"] += 1
                return
            with self.runtime.stream(self.prefetch_stream):
                gpu = torch.empty(capacity, dtype=torch.uint8, device=self.device)
                events = [self.runtime.Event(enable_timing=self.timeline is not None)
                          for _ in range(self.event_pool_size)]
                for event in events:
                    event.record(self.prefetch_stream)
            self.prefetch_stream.synchronize()
            self.gpu_arena = _SlabArena(gpu)
            self._events = events
            self.metrics["prefetch_pool_gpu_bytes"] = capacity

    def set_forward_context(self, shape):
        self.controller.context_for(shape)

    def install_calibration(self, shape, **kwargs):
        return self.controller.install_calibration(shape, **kwargs)

    def install_probe(self, shape, **kwargs):
        return self.controller.install_probe(shape, **kwargs)

    def disable_shape(self, shape, *, reason):
        with self.controller.lock:
            key = _shape_key(shape)
            profile = self.controller.profiles.setdefault(key, dict(
                group_bytes=self.chunk_bytes, rate_bytes_per_second=self.controller.rate))
            profile.update(state="paused", reason=str(reason))

    def load_calibration(self, path, *, context=None):
        """Load replay quotas only for the exact hardware and forward context.

        A shape alone does not identify its model or GPU. Require the caller's
        live context, rather than trusting an artifact to declare its own match.
        Validate the entire file before publishing any newly accepted profiles.
        """
        with open(path, encoding="utf-8") as handle:
            records = json.load(handle)
        required = ("gpu_uuid", "model", "dtype", "attention_backend",
                    "forward_primitive", "kv_batch_mode")
        saved_context = records.get("context") if isinstance(records, dict) else None
        for label, values in (("runtime", context), ("saved", saved_context)):
            if not isinstance(values, dict) or any(
                    key not in values or not str(values[key]).strip() or values[key] is None
                    for key in required):
                raise ValueError(f"{label} calibration context requires " + ", ".join(required))
        mismatch = [key for key in required if (
            str(context[key]).strip().casefold() != str(saved_context[key]).strip().casefold()
            if key == "gpu_uuid" else str(context[key]) != str(saved_context[key]))]
        if mismatch:
            raise ValueError("calibration context mismatch: " + ", ".join(mismatch))
        profiles = records.get("profiles", [])
        if not isinstance(profiles, list):
            raise ValueError("calibration profiles must be a list")
        staged = OverlapController(self.chunk_bytes, self.controller.rate,
                                   self.controller.idle_rate)
        for record in profiles:
            record = dict(record)
            shape = record.pop("shape")
            staged.install_calibration(shape, **record)
        with self.controller.lock:
            self.controller.profiles = dict(staged.profiles)
            self.calibration_context = {key: str(context[key]) for key in required}
        return len(staged.profiles)

    def controller_status(self):
        return dict(requested_mode=self.requested_mode,
                    calibration_context=self.calibration_context, **self.controller.status())

    @staticmethod
    def _storage_ranges(cache):
        # Paged caches are owned by their block pool, never by the slab arena.
        ranges = []
        if isinstance(cache, (PagedKVCache, PagedHostCache)):
            return ranges
        for layer in cache.to_legacy_cache():
            for tensor in layer:
                if tensor.numel():
                    # Account for non-contiguous views sharing slab storage.
                    start = tensor.data_ptr()
                    span = (1 + sum((size - 1) * abs(stride)
                                    for size, stride in zip(tensor.shape, tensor.stride()))) * tensor.element_size()
                    ranges.append((start, start + span))
        return ranges

    def retain_cache(self, cache, *, owner):
        """Register ownership by storage ranges, including aliased cache wrappers."""
        ranges = self._storage_ranges(cache)
        with self.lock:
            previous = self._cache_owners.pop(owner, set())
            current = set()
            if self.gpu_arena is not None:
                base = self.gpu_arena.tensor.data_ptr()
                for lease in self.gpu_arena.leases:
                    low, high = base + lease.offset, base + lease.offset + lease.size
                    if any(start < high and end > low for start, end in ranges):
                        current.add(lease)
            for lease in previous - current:
                lease.owners.discard(owner)
            for lease in current:
                lease.owners.add(owner)
            if current:
                self._cache_owners[owner] = current

    def release_cache(self, *, owner):
        with self.lock:
            for lease in self._cache_owners.pop(owner, ()):
                lease.owners.discard(owner)

    @staticmethod
    def mark_computed(cache, *, producer_stream):
        if isinstance(cache, PagedKVCache):
            device = cache.pool.devices[0]
        else:
            legacy = transfer_views(cache)
            device = legacy[0][0].device if legacy else torch.device("cpu")
        if is_accelerator(device):
            if producer_stream is None:
                raise ValueError("CUDA KV requires its actual producer stream")
            event = accelerator_runtime(device).Event()
            event.record(producer_stream)
            cache._fastsd_ready_event = event
            return event
        return None

    @staticmethod
    def wait_ready(cache, device, *, compute_stream=None):
        event = getattr(cache, "_fastsd_ready_event", None)
        if event is None:
            return
        if is_accelerator(device):
            if compute_stream is None:
                raise ValueError("consumer must specify compute_stream")
            compute_stream.wait_event(event)
            record_cache_consumer(cache, accelerator_runtime(device), compute_stream, ready=event)
        else:
            event.synchronize()

    def admit(self):
        with self.gate:
            self.admitted += 1
            # The previous phase's profile cannot authorize copies in the gap
            # before this newly admitted phase installs its own context.
            self.controller.context_for(None)

    def release_admission(self):
        with self.gate:
            self.admitted = max(0, self.admitted - 1)
            self.gate.notify_all()

    def _gpu_idle(self):
        return self.last_compute is None or self.last_compute.query()

    @contextmanager
    def _speculation_slot(self, *, preparing=False):
        with self.gate:
            # ``cpu_prepare`` never submits speculative GPU DMA; every other
            # mode may overlap with an in-flight forward.
            allowed = (self.enabled and self.mode != "cpu_prepare"
                       and not self.submitting)
            if allowed:
                self.submitting += 1
        try:
            DIAG.emit("prefetch_gate", preparing=preparing, allowed=bool(allowed), mode=self.mode, admitted=self.admitted, executing=self.executing)
            yield allowed
        finally:
            if allowed:
                with self.gate:
                    self.submitting -= 1
                    self.gate.notify_all()

    def begin_execution(self, shape=None):
        start = time.perf_counter()
        if shape is not None:
            self.set_forward_context(shape)
        with self.gate:
            self.executing += 1
        # A forward only waits for its own demand tickets in bind_to_consumer.
        # Already-issued speculative DMA is never drained on an unrelated PID.
        delay = (time.perf_counter() - start) * 1000.0
        self.metrics["prefetch_drain_ms"] += delay
        return delay

    def end_execution(self, *, compute_stream):
        event = None
        if compute_stream is not None:
            event = self.runtime.Event()
            event.record(compute_stream)
        with self.gate:
            self.last_compute = event
            self.executing -= 1
            self.gate.notify_all()
        self.poll_completed()

    def _reserve_speculation(self, size):
        # Reject an impossible reservation without entering the CUDA driver.
        # During a forward, the worker may retry several predicted devices;
        # a full local budget cannot be relieved by querying device memory.
        with self.lock:
            if size + self.speculative_bytes > self.prefetch_limit:
                self.metrics["prefetch_budget_skips"] += 1
                self.metrics["prefetch_local_budget_skips"] += 1
                return False
            if self.gpu_arena is not None:
                # Slabs were allocated after checking headroom during warmup.
                self.speculative_bytes += size
                self.metrics["prefetch_reserved_bytes"] = self.speculative_bytes
                self.metrics["prefetch_reserved_bytes_peak"] = max(
                    self.metrics.get("prefetch_reserved_bytes_peak", 0),
                    self.speculative_bytes,
                )
                return True
            self.metrics["prefetch_pool_unavailable"] += 1
            return False

    def submit_h2d(self, snapshot, *, purpose="demand"):
        started = time.perf_counter()
        if not isinstance(snapshot, CacheSnapshot):
            snapshot = CacheSnapshot.capture(snapshot)
        if purpose == "prefetch":
            with self._speculation_slot(preparing=True) as allowed:
                return self._prepare(snapshot, self.device, purpose) if allowed else None
        with self.gate:
            self.demand_submitting += 1
        try:
            ticket = self._prepare(snapshot, self.device, purpose)
            ticket.demand_started_at = started
            self._advance(ticket, all_chunks=True)
            return ticket
        finally:
            with self.gate:
                self.demand_submitting -= 1

    def submit_d2h(self, snapshot, *, purpose="offload"):
        if not isinstance(snapshot, CacheSnapshot):
            snapshot = CacheSnapshot.capture(snapshot)
        with self.gate:
            self.offload_submitting += 1
        try:
            start = time.perf_counter_ns()
            ticket = self._prepare(snapshot, torch.device("cpu"), purpose)
            prepared = time.perf_counter_ns()
            self._advance(ticket, all_chunks=True)
            advanced = time.perf_counter_ns()
            lease = getattr(ticket, "_pinned_lease", None)
            if lease is not None:
                stats = dict(pool_hits=lease.hits, pool_misses=lease.misses,
                             collect_ns=lease.collect_ns, alloc_ns=lease.alloc_ns,
                             pin_ns=lease.pin_ns, wrap_ns=lease.wrap_ns,
                             prepare_ns=prepared - start, advance_ns=advanced - prepared)
                with self.lock:
                    for key, value in stats.items():
                        self.metrics["d2h_" + key] += value
                if DIAG.final_dir:
                    DIAG.emit("kv_d2h_host", **DIAG.ticket_fields(ticket), **stats)
            return ticket
        finally:
            with self.gate:
                self.offload_submitting -= 1

    @staticmethod
    def _wait_for_io(event, direction, stage):
        started = time.time_ns() if DIAG.kv_io_traced and not event.query() else None
        event.synchronize()
        if started is not None:
            DIAG.kv_io_host_wait(started, direction, stage)

    def drain_paged_offloads(self, pool):
        return self.drain_offloads(pool=pool)

    def drain_offloads(self, *, pool=None, demand=True):
        """Wait for D2H fences before reusing their source storage."""
        with self.lock:
            events = [ticket.copy_done for ticket in self.pending
                      if ticket.direction == "d2h" and ticket.copy_done is not None
                      and (pool is None or getattr(ticket.source_lease, "pool", None) is pool)]
        for event in events:
            self._wait_for_io(event, "d2h", "demand_reclaim" if demand else "budget_prefetch_reclaim")
        if events:
            self.poll_completed()
        return bool(events)

    def pending_d2h_bytes(self):
        """GPU source bytes retained while an offload is in flight."""
        with self.lock:
            tickets = list(self.pending)
        return sum(ticket.bytes_reserved for ticket in tickets
                   if ticket.direction == "d2h" and not ticket.ready())

    def _prepare(self, snapshot, device, purpose):
        cache = snapshot.cache
        legacy = transfer_views(cache)
        size = sum(t.numel() * t.element_size() for layer in legacy for t in layer)
        ticket = KVTransferTicket(snapshot, purpose, source_lease=cache,
                                  bytes_reserved=size,
                                  prepared_at=time.perf_counter(),
                                  producer_ready=getattr(cache, "_fastsd_ready_event", None),
                                  direction="h2d" if is_accelerator(device) else "d2h")
        ticket._source_ranges = self._storage_ranges(cache)
        ticket._source_storage_leases = []
        with self.lock:
            if self.gpu_arena is not None:
                base = self.gpu_arena.tensor.data_ptr()
                ticket._source_storage_leases = [lease for lease in self.gpu_arena.leases
                    if any(start < base + lease.offset + lease.size and end > base + lease.offset
                           for start, end in ticket._source_ranges)]
        if not legacy or legacy[0][0].device == device:
            ticket.destination_cache = cache
            ticket.copy_done = ticket.producer_ready
            ticket.copy_state = "copying" if ticket.copy_done is not None else "ready"
            ticket.bytes_reserved = 0
            return ticket
        speculative = purpose == "prefetch"
        devices = getattr(cache, "_fastsd_devices", ())
        if speculative and devices:
            raise ValueError("Sharded NPU KV requires H1 prefetch instead of the single-device arena")
        sources = [source for layer in legacy for source in layer]
        if speculative and any(not is_pinned_for(source, self.device) for source in sources):
            # A check for GPU idleness cannot serialize a subsequent CPU copy
            # with admission. Pageable sources therefore use normal demand;
            # offloaded production KV is already pinned for asynchronous H2D.
            self.metrics["prefetch_deferred_cpu_staging"] += 1
            return None
        paged_restore = device.type != "cpu" and isinstance(cache, PagedHostCache)
        if speculative and paged_restore:
            raise ValueError("Paged KV speculative transfers require H1")
        if speculative and not self._reserve_speculation(size):
            return None

        def wrap_copies(copies):
            if isinstance(cache, PagedKVCache):
                return cache.host_copy(copies)
            return dynamic_cache_from_views(copies, devices=devices)

        lease = _Lease()
        storage_lease = None
        try:
            with self.lock:
                for source_storage in ticket._source_storage_leases:
                    source_storage.owners.add(("dma-source", id(ticket)))
            paged_targets = None
            if paged_restore:
                try:
                    ticket.destination_cache = cache.pool.create(snapshot.valid_len)
                except PageCapacityError:
                    # An evicted sequence owns its source pages until its DMA
                    # completes. Wait only on actual pressure in the page pool.
                    self.drain_paged_offloads(cache.pool)
                    ticket.destination_cache = cache.pool.create(snapshot.valid_len)
                paged_targets = transfer_views(ticket.destination_cache)
            if not self.enabled:
                if ticket.producer_ready is not None:
                    ticket.producer_ready.synchronize()
                sync_start = time.time_ns() if DIAG.kv_io_traced and self.runtime is not None else None
                if devices and self.device.type == "npu":
                    # Synchronous mode must also avoid direct host DMA on peers.
                    primary = self.runtime.current_stream(self.device)
                    targets = paged_targets
                    if targets is None:
                        targets = [tuple(torch.empty_like(t, device=kv_layer_device(cache, i, device))
                                         for t in pair) for i, pair in enumerate(legacy)]
                        ticket.destination_cache = wrap_copies(targets)
                    try:
                        with kv_copy_group(self.runtime, primary, {}, sharded=True) as copy:
                            for inputs, outputs in zip(legacy, targets, strict=True):
                                for src, dst in zip(inputs, outputs, strict=True):
                                    copy(src, dst)
                    finally:
                        primary.synchronize()
                    ticket.submitted_bytes = size
                    self.metrics[ticket.direction + "_bytes"] += size
                elif paged_targets is not None:
                    for sources, targets in zip(legacy, paged_targets, strict=True):
                        for source, target in zip(sources, targets, strict=True):
                            target.copy_(source)
                else:
                    copied = [tuple(t.to(kv_layer_device(cache, index, device)) for t in pair)
                              for index, pair in enumerate(legacy)]
                    ticket.destination_cache = wrap_copies(copied)
                if sync_start is not None:
                    DIAG.kv_io_host_wait(sync_start, ticket.direction, "synchronous_copy")
                ticket.copy_state = "ready"
            else:
                if is_accelerator(legacy[0][0].device) and ticket.producer_ready is None:
                    raise ValueError("GPU KV must be marked by its producer before transfer")
                gpu_targets = None
                if speculative:
                    # Pinned sources only: describe existing host data and
                    # destination slab views without staging or allocation.
                    with self.lock:
                        storage_lease, gpu_targets = self.gpu_arena.acquire(sources)
                        if storage_lease is None:
                            self.metrics["prefetch_pool_capacity_skips"] += 1
                            self.speculative_bytes -= size
                            return None
                    ticket._storage_lease = storage_lease
                    ticket._pooled_events = []
                copied = []
                tensor_index = 0
                for layer_index, layer in enumerate(legacy):
                    layer_device = kv_layer_device(cache, layer_index, device)
                    pair = []
                    for component, source in enumerate(layer):
                        if device.type == "cpu":
                            target = self.pool.acquire(source, lease)
                        else:
                            if speculative:
                                target = gpu_targets[tensor_index]
                            elif not is_pinned_for(source, self.device):
                                if ticket.producer_ready is not None:
                                    self._wait_for_io(ticket.producer_ready, "d2h", "demand_staging")
                                staged = self.pool.acquire(source, lease)
                                staged.copy_(source)
                                source = staged
                            if paged_targets is not None:
                                target = paged_targets[layer_index][component]
                            elif not speculative:
                                stream = self.h2d_stream
                                if devices:
                                    stream = kv_copy_stream(self.runtime, stream,
                                                            self._tp_copy_streams["h2d"], layer_device)
                                with self.runtime.stream(stream):
                                    target = torch.empty_like(source, device=layer_device)
                        pair.append(target)
                        tensor_index += 1
                        # Demand and offload submit the entire ticket at once.
                        # Copy each valid K/V view directly like H1: splitting
                        # sequence ranges across heads creates strided copies.
                        if speculative:
                            split_bytes = min(self.chunk_bytes, self.speculative_chunk_bytes)
                        elif (devices and self.device.type == "npu" and
                              (source if device.type == "cpu" else target).device != self.device):
                            # Peer DMA uses a temporary primary-device staging buffer.
                            split_bytes = self.chunk_bytes
                        else:
                            ticket.chunks.append((source, target))
                            continue
                        views = [(source, target)]
                        while views:
                            src, dst = views.pop()
                            if src.numel() * src.element_size() <= split_bytes:
                                ticket.chunks.append((src, dst))
                                continue
                            # Keep whole heads until a single head exceeds the cap.
                            dim = next((i for i, n in enumerate(src.shape) if n > 1), None)
                            if dim is None:
                                raise ValueError("chunk budget must fit at least one KV element")
                            half = src.shape[dim] >> 1
                            views.append((src.narrow(dim, half, src.shape[dim] - half),
                                          dst.narrow(dim, half, dst.shape[dim] - half)))
                            views.append((src.narrow(dim, 0, half), dst.narrow(dim, 0, half)))
                    copied.append(tuple(pair))
                if paged_targets is None:
                    wrap_start = time.perf_counter_ns()
                    ticket.destination_cache = wrap_copies(copied)
                    lease.wrap_ns = time.perf_counter_ns() - wrap_start
            ticket.destination_cache._fastsd_valid_length = snapshot.valid_len
            if lease.tensors:
                ticket._pinned_lease = lease
                if device.type == "cpu":
                    ticket.destination_cache._fastsd_pinned_lease = lease
                    # A CPU-cache wrapper may die when a prefetch worker drops
                    # its last reference during forward. Queue reclamation only;
                    # pinned memory collection happens during idle maintenance.
                    weakref.finalize(ticket.destination_cache, self.pool.release, lease, collect=False)
                    # The finalizer now owns the return, including failure paths.
                    lease = None
            with self.lock:
                self.pending.append(ticket)
                self.metrics["copies"] += 1
            DIAG.emit("kv_ticket_prepared", ticket_id=id(ticket), purpose=purpose, direction=ticket.direction, source_identity=snapshot.source_identity, session_epoch=snapshot.session_epoch, content_version=snapshot.content_version, valid_len=snapshot.valid_len, bytes=size)
            return ticket
        except BaseException:
            if speculative:
                with self.lock:
                    self.speculative_bytes -= size
            if storage_lease is not None:
                storage_lease.retired = True
            with self.lock:
                for source_storage in ticket._source_storage_leases:
                    source_storage.owners.discard(("dma-source", id(ticket)))
            if lease is not None and lease.tensors:
                self.pool.release(lease)
            raise

    def _advance(self, ticket, *, all_chunks=False, byte_limit=None):
        if ticket is None:
            return
        # Only the ticket's consumer contends here, never unrelated forward A.
        with ticket.lock:
            if ticket.retired or ticket.copy_state in {"ready", "invalid-draining"}:
                return
            if ticket.next_chunk == len(ticket.chunks):
                return
            if not all_chunks and byte_limit is not None:
                first = ticket.chunks[ticket.next_chunk][0]
                if first.numel() * first.element_size() > byte_limit:
                    self.metrics["prefetch_rate_limit_skips"] += 1
                    return
            stream = (self.d2h_stream if ticket.direction == "d2h" else
                      self.h2d_stream if ticket.claimed_by is not None or ticket.purpose != "prefetch"
                      else self.prefetch_stream)
            speculative = ticket.purpose == "prefetch" and ticket.claimed_by is None and not all_chunks
            event = trace_start = None
            if speculative:
                # Completed intermediate groups can reuse their descriptors;
                # final copy events remain ticket-owned through consumption.
                previous_events = getattr(ticket, "_pooled_events", [])
                if (ticket.copy_done is None and ticket.last_copy is not None
                        and ticket.last_copy.query() and (self.timeline is None or DIAG.active)):
                    if DIAG.active:
                        DIAG.gpu_collect()
                    lease = ticket._storage_lease
                    lease.events[:] = [old for old in lease.events if not old.query()]
                    with self.lock:
                        self._events.extend(previous_events)
                        ticket._pooled_events = []
                needed = 2 if self.timeline is not None else 1
                with self.lock:
                    if len(self._events) < needed:
                        self.metrics["prefetch_event_pool_skips"] += 1
                        return
                    event = self._events.pop()
                    if needed == 2:
                        trace_start = self._events.pop()
                    ticket._pooled_events.extend(e for e in (event, trace_start) if e is not None)
            if ticket.copy_started_at is None:
                ticket.copy_started_at = time.perf_counter()
            with self.runtime.stream(stream):
                dependency = ticket.last_copy or ticket.producer_ready
                if dependency is not None:
                    stream.wait_event(dependency)
                if self.timeline is not None:
                    if trace_start is None:
                        trace_start = self.runtime.Event(enable_timing=True)
                    trace_start.record(stream)
                limit = len(ticket.chunks)
                if not all_chunks:
                    # A chunk is a BYTE budget, not one tensor per polling
                    # interval. Small per-layer K/V tensors share a submission.
                    limit, total = ticket.next_chunk, 0
                    while limit < len(ticket.chunks):
                        source = ticket.chunks[limit][0]
                        size = source.numel() * source.element_size()
                        if total + size > (self.chunk_bytes if byte_limit is None else byte_limit):
                            break
                        total += size
                        limit += 1
                ticket.last_chunk_bytes = 0
                copy_sizes = [] if DIAG.final_dir else None
                with kv_copy_group(self.runtime, stream, self._tp_copy_streams[ticket.direction],
                                   dependency=trace_start or dependency,
                                   sharded=bool(getattr(ticket.source_lease, "_fastsd_devices", ()))) as copy:
                    for index in range(ticket.next_chunk, limit):
                        source, target = ticket.chunks[index]
                        copy(source, target)
                        size = source.numel() * source.element_size()
                        if copy_sizes is not None:
                            copy_sizes.append(size)
                        ticket.submitted_bytes += size
                        ticket.last_chunk_bytes += size
                        self.metrics[ticket.direction + "_bytes"] += size
                        if ticket.purpose == "prefetch":
                            key = str(ticket.transfer_horizon)
                            counts = self.metrics["prefetch_bytes_by_horizon"]
                            counts[key] = counts.get(key, 0) + size
                        if ticket.purpose == "prefetch" and ticket.claimed_by is None:
                            self.metrics["speculative_submitted_bytes"] += size
                            counts = self.metrics["speculative_bytes_by_horizon"]
                            counts[key] = counts.get(key, 0) + size
                ticket.next_chunk = limit
                if event is None:
                    event = self.runtime.Event(enable_timing=self.timeline is not None)
                event.record(stream)
                if self.timeline is not None:
                    if DIAG.active:
                        fields = dict(direction=ticket.direction, purpose=ticket.purpose,
                                      bytes=ticket.last_chunk_bytes, **DIAG.ticket_fields(ticket))
                        if DIAG.final_dir:
                            DIAG.emit("kv_copy_submit", chunk_end=limit, copy_sizes_bytes=copy_sizes,
                                      destination_identity=id(ticket.destination_cache), **fields)
                        DIAG.gpu_span("kv_copy", trace_start, event, chunk_end=limit, **fields)
                    else:
                        self.timeline.append((trace_start, event, ticket.direction,
                            ticket.purpose if ticket.claimed_by is None else "demand"))
                ticket.last_copy = event
                ticket.copy_state = "copying"
                if limit == len(ticket.chunks):
                    ticket.copy_done = event  # recorded; covers ALL writes
                    ticket.destination_cache._fastsd_ready_event = event
                for lease in (getattr(ticket, "_pinned_lease", None),
                              getattr(ticket.source_lease, "_fastsd_pinned_lease", None)):
                    if lease is not None:
                        lease.events = [e for e in lease.events if not e.query()]
                        lease.events.append(event)
                for lease in (getattr(ticket, "_storage_lease", None),
                              *getattr(ticket, "_source_storage_leases", ())):
                    if lease is not None:
                        lease.events[:] = [old for old in lease.events if not old.query()]
                        lease.events.append(event)

    def advance_prefetch(self, ticket):
        with self._speculation_slot() as allowed:
            if allowed and ticket.claimed_by is None:
                # At most one uncompleted speculative chunk across all tickets.
                with self.lock:
                    in_flight = any(t.purpose == "prefetch" and t.last_copy is not None
                                    and not t.last_copy.query() for t in self.pending)
                    demand = self.demand_submitting or any(
                        (t.claimed_by is not None or t.purpose != "prefetch")
                        and t.direction == "h2d" and (
                            (t.last_copy is not None and not t.last_copy.query())
                            or (not t.ready() and not t.retired))
                        for t in self.pending)
                    offload = self.offload_submitting or any(t.direction == "d2h" and (
                        (t.last_copy is not None and not t.last_copy.query())
                        or (not t.ready() and not t.retired))
                                  for t in self.pending)
                reason = "demand_h2d_pending" if demand else "required_d2h_pending" if offload else None
                allowance = self.controller.allowance(computing=bool(self.admitted or self.executing or not self._gpu_idle()),
                                                       blocked_reason=reason)
                status = self.controller.status()
                self.metrics["overlap_controller_state"] = status["state"]
                self.metrics["overlap_controller_reason"] = status["reason"]
                self.metrics["overlap_controller_allowance_bytes"] = allowance
                if reason:
                    self.metrics["prefetch_" + reason + "_skips"] += 1
                if not in_flight and allowance > 0:
                    before = ticket.submitted_bytes
                    self._advance(ticket, byte_limit=allowance)
                    self.controller.consume(ticket.submitted_bytes - before)

    def bind_to_consumer(self, ticket, *, compute_stream):
        started = ticket.demand_started_at or time.perf_counter()
        prefetch = ticket.purpose == "prefetch"
        needs_host_submission = not prefetch or ticket.copy_done is None
        if prefetch and ticket.claimed_by is None:
            ticket.claimed_by = "direct-consumer"
            ticket.demand_started_at = started
        self._advance(ticket, all_chunks=True)
        if ticket.retired:
            raise RuntimeError("cannot consume a retired transfer")
        lease = CacheLease(ticket, ticket.destination_cache)
        lease._storage_leases = [storage for storage in (
            getattr(ticket, "_storage_lease", None),
            *getattr(ticket, "_source_storage_leases", ())) if storage is not None]
        with self.lock:
            for storage in lease._storage_leases:
                storage.owners.add(("consumer", id(lease)))
        copy_pending = ticket.copy_done is not None and not (prefetch and ticket.ready())
        if self.runtime is not None and compute_stream is not None and ticket.direction == "h2d":
            if ticket.bytes_reserved and needs_host_submission:
                lease.host_setup_ms = (time.perf_counter() - started) * 1000.0
            if copy_pending:
                trace_wait = DIAG.kv_io_traced and not ticket.copy_done.query()
                lease.wait_start = self.runtime.Event(enable_timing=True)
                lease.wait_end = self.runtime.Event(enable_timing=True)
                lease.wait_start.record(compute_stream)
                compute_stream.wait_event(ticket.copy_done)
                lease.wait_end.record(compute_stream)
                if trace_wait:
                    DIAG.gpu_span("kv_io_wait", lease.wait_start, lease.wait_end,
                                  direction=ticket.direction, stage="consume", **DIAG.ticket_fields(ticket))
            record_cache_consumer(lease.cache, self.runtime, compute_stream,
                                  ready=ticket.copy_done if copy_pending else None)
        else:
            if copy_pending:
                self._wait_for_io(ticket.copy_done, ticket.direction, "consume_sync")
            if ticket.bytes_reserved and (needs_host_submission or copy_pending):
                lease.host_setup_ms = (time.perf_counter() - started) * 1000.0
        return lease

    def release_consumer(self, lease, *, compute_stream):
        event = None
        if compute_stream is not None:
            event = self.runtime.Event()
            event.record(compute_stream)
            lease.ticket.consumer_done = event
        with self.lock:
            for storage in getattr(lease, "_storage_leases", ()):
                if event is not None:
                    storage.events.append(event)
                storage.owners.discard(("consumer", id(lease)))
        self.retire(lease.ticket)

    def speculative_inflight(self):
        with self.lock:
            return any(t.purpose == "prefetch" and t.claimed_by is None
                       and t.last_copy is not None and not t.last_copy.query()
                       for t in self.pending)

    def observe_forward(self, shape, milliseconds, *, speculative):
        if milliseconds <= 0:
            return
        baseline = self.forward_baselines.get(shape)
        if not speculative:
            self.forward_baselines[shape] = milliseconds if baseline is None else 0.8 * baseline + 0.2 * milliseconds
        elif self.mode == "overlap" and baseline is not None:
            ratio = milliseconds / baseline - 1
            self.metrics["forward_disturbance_ratio_max"] = max(self.metrics["forward_disturbance_ratio_max"], ratio)
        self.controller.observe(shape, milliseconds, speculative=speculative)

    def protect_source_write(self, cache, *, producer_stream):
        # Future chunks must not read a prefix after it is overwritten.
        ranges = self._storage_ranges(cache)
        with self.lock:
            readers = [t for t in self.pending if t.source_identity == id(cache) or any(
                low < end and high > start
                for low, high in getattr(t, "_source_ranges", ()) for start, end in ranges)]
        for ticket in readers:
            if ticket.claimed_by is None:
                self.retire(ticket)
            else:
                self._advance(ticket, all_chunks=True)
            if ticket.last_copy is not None:
                if producer_stream is not None:
                    trace_wait = DIAG.kv_io_traced and not ticket.last_copy.query()
                    if trace_wait:
                        start = self.runtime.Event(enable_timing=True)
                        end = self.runtime.Event(enable_timing=True)
                        start.record(producer_stream)
                    producer_stream.wait_event(ticket.last_copy)
                    if trace_wait:
                        end.record(producer_stream)
                        DIAG.gpu_span("kv_io_wait", start, end, direction=ticket.direction,
                                      stage="protect_write", **DIAG.ticket_fields(ticket))
                else:
                    io_started = time.time_ns() if DIAG.kv_io_traced and not ticket.last_copy.query() else None
                    ticket.last_copy.synchronize()
                    if io_started is not None:
                        DIAG.kv_io_host_wait(io_started, ticket.direction, "protect_write")

    def retire(self, ticket):
        with ticket.lock:
            if ticket.retired:
                return
            ticket.retired = True
            ticket.copy_state = "invalid-draining"
            if ticket.purpose == "prefetch" and ticket.claimed_by is None:
                self.metrics["prefetch_wasted_bytes"] += ticket.submitted_bytes

    def poll_completed(self):
        # Executor maintenance and prefetch progress can collect concurrently.
        # Serialize the whole scan/release, not just the pending-list removal.
        with self.collect_lock:
            return self._poll_completed()

    def _record_transfer(self, ticket):
        """Report each finished/drained ticket once, including cancelled DMA.

        Host completion observation includes throttling, contention and polling
        latency. It measures prefetch readiness time, not PCIe wire bandwidth.
        Recent ticket details are bounded; aggregate counters cover the run.
        """
        ticket.reported = True
        if ticket.copy_started_at is None or ticket.submitted_bytes == 0:
            return
        ticket.completed_at = time.perf_counter()
        elapsed = max(0.0, ticket.completed_at - ticket.copy_started_at)
        ticket.transfer_elapsed_s = elapsed
        ticket.transfer_rate_bytes_per_s = ticket.submitted_bytes / elapsed if elapsed else None
        completed = (ticket.copy_done is not None and ticket.copy_done.query()) or ticket.copy_state == "ready"
        if completed and ticket.ready_observed_at is None:
            ticket.ready_observed_at = ticket.completed_at
        if completed:
            if elapsed:
                key = "kv_transfer_" + ticket.direction + "_peak_bytes_per_s"
                self.metrics[key] = max(self.metrics.get(key, 0), ticket.transfer_rate_bytes_per_s)
            self.metrics["kv_transfer_samples"] += 1
            self.metrics["kv_transfer_total_s"] += elapsed
            self.metrics["kv_transfer_avg_s"] = self.metrics["kv_transfer_total_s"] / self.metrics["kv_transfer_samples"]
            category = "prefetch" if ticket.purpose == "prefetch" else "demand"
            prefix = "kv_transfer_" + category
            self.metrics[prefix + "_samples"] += 1
            self.metrics[prefix + "_total_s"] += elapsed
            self.metrics[prefix + "_avg_s"] = self.metrics[prefix + "_total_s"] / self.metrics[prefix + "_samples"]
            prefix = "kv_transfer_" + ticket.direction
            self.metrics[prefix + "_samples"] += 1
            self.metrics[prefix + "_total_s"] += elapsed
            self.metrics[prefix + "_avg_s"] = self.metrics[prefix + "_total_s"] / self.metrics[prefix + "_samples"]
        if ticket.purpose == "prefetch":
            bucket = self.metrics["kv_transfer_by_horizon"].setdefault(str(ticket.transfer_horizon),
                dict(tickets=0, completed=0, retired=0, bytes=0, total_s=0.0))
            bucket["tickets"] += 1
            bucket["completed"] += int(completed)
            bucket["retired"] += int(ticket.retired and ticket.claimed_by is None)
            bucket["bytes"] += ticket.submitted_bytes
            bucket["total_s"] += elapsed
            bucket["avg_s"] = bucket["total_s"] / bucket["tickets"]
            bucket["rate_bytes_per_s"] = bucket["bytes"] / bucket["total_s"] if bucket["total_s"] else None
        recent = self.metrics["kv_transfer_recent_tickets"]
        recent.append(dict(ticket_id=id(ticket), purpose=ticket.purpose, direction=ticket.direction,
            horizon=ticket.transfer_horizon if ticket.purpose == "prefetch" else None,
            reserved_bytes=ticket.bytes_reserved, submitted_bytes=ticket.submitted_bytes,
            elapsed_s=elapsed, rate_bytes_per_s=ticket.transfer_rate_bytes_per_s,
            preparation_to_observed_s=(ticket.completed_at - ticket.prepared_at
                                       if ticket.prepared_at is not None else None),
            intent_to_submit_s=(ticket.copy_started_at - ticket.intent_at
                                if ticket.copy_started_at is not None and ticket.intent_at is not None
                                else None),
            intent_to_claim_s=(ticket.claimed_at - ticket.intent_at
                               if ticket.claimed_at is not None and ticket.intent_at is not None
                               else None),
            ready_to_claim_s=(ticket.claimed_at - ticket.ready_observed_at
                              if ticket.claimed_at is not None and ticket.ready_observed_at is not None
                              else None),
            claimed=ticket.claimed_by is not None, retired=ticket.retired))
        if len(recent) > 256:
            del recent[0]
            self.metrics["kv_transfer_ticket_details_dropped"] += 1

    def _poll_completed(self):
        DIAG.gpu_collect()
        with self.lock:
            tickets = list(self.pending)
        completed, remove = [], []
        for ticket in tickets:
            with ticket.lock:
                if ticket.ready() and not ticket.retired:
                    ticket.copy_state = "ready"
                    if not ticket.reported:
                        self._record_transfer(ticket)
                        completed.append(ticket)
                drained = ticket.last_copy is None or ticket.last_copy.query()
                if ticket.retired and drained and not ticket.reported:
                    self._record_transfer(ticket)
                used = ticket.consumer_done is None or ticket.consumer_done.query()
                if drained and used and (ticket.retired or
                        (ticket.purpose != "prefetch" and ticket.ready())):
                    remove.append(ticket)
                    if ticket.direction == "h2d" and getattr(ticket, "_pinned_lease", None) is not None:
                        self.pool.release(ticket._pinned_lease,
                                          collect=not (self.executing or self.admitted) and self._gpu_idle())
                        ticket._pinned_lease = None
                    ticket.chunks.clear()
                    ticket.source_lease = None
                    # Timeline consumers retain their event values until export.
                    if DIAG.active:
                        DIAG.gpu_collect()
                    with self.lock:
                        if self.timeline is None or DIAG.active:
                            events = list(getattr(ticket, "_pooled_events", ()))
                            storage = getattr(ticket, "_storage_lease", None)
                            if storage is not None:
                                # Install the callback before exposing retired
                                # state to another thread's arena.acquire().
                                storage.on_recycle = lambda events=events: self._events.extend(events)
                            else:
                                self._events.extend(events)
                        for source_storage in getattr(ticket, "_source_storage_leases", ()):
                            source_storage.owners.discard(("dma-source", id(ticket)))
                        storage = getattr(ticket, "_storage_lease", None)
                        if storage is not None:
                            storage.events[:] = [event for event in storage.events if not event.query()]
                            storage.retired = True
                        ticket._pooled_events = []
        with self.lock:
            for ticket in remove:
                if ticket in self.pending:
                    self.pending.remove(ticket)
                    if ticket.purpose == "prefetch" and not ticket.budget_released:
                        self.speculative_bytes -= ticket.bytes_reserved
                        ticket.budget_released = True
            self.metrics["prefetch_inflight_bytes"] = sum(
                t.bytes_reserved for t in self.pending
                if t.purpose == "prefetch" and not t.ready())
            self.metrics["prefetch_reserved_bytes"] = self.speculative_bytes
            self.metrics["prefetch_dma_inflight_bytes"] = sum(
                t.last_chunk_bytes for t in self.pending if t.purpose == "prefetch"
                and t.claimed_by is None and t.last_copy is not None and not t.last_copy.query())
            self.metrics["d2h_dma_inflight_bytes"] = sum(
                t.last_chunk_bytes for t in self.pending if t.direction == "d2h"
                and t.last_copy is not None and not t.last_copy.query())
        if not (self.executing or self.admitted) and self._gpu_idle():
            self.pool.collect()
        with self.lock:
            if self.gpu_arena is not None:
                self.gpu_arena.collect()
        return completed

    collect = poll_completed

    def move(self, cache, device, *, compute_stream=None):
        """Compatibility demand API; background code uses submit_* only."""
        device = torch.device(device)
        if device.type == "cpu":
            return self.submit_d2h(cache).destination_cache
        ticket = self.submit_h2d(cache)
        if compute_stream is None and is_accelerator(device):
            compute_stream = self.runtime.current_stream(device)
        return self.bind_to_consumer(ticket, compute_stream=compute_stream).cache

    def close(self):
        with self.lock:
            tickets = list(self.pending)
        for ticket in tickets:
            self.retire(ticket)
            for event in (ticket.last_copy, ticket.consumer_done):
                if event is not None:
                    event.synchronize()
        self.poll_completed()
        self.pool.close()
