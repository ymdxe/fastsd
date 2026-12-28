"""Explicit target KV cache residency states, budget and victim choice.

``BYPASS`` keeps every cache on the GPU and none of the transfer machinery
(tickets, CUDA events, pinned buffers, prefetch thread, planner lookahead) may
run. ``ACTIVE`` tracks sessions whenever an explicit byte budget is
configured. Offloading covers the space needed by upcoming allocations and
preserves device memory for execution, using these states::

    GPU_RESIDENT --evict--> EVICTION_PENDING --D2H done--> CPU_RESIDENT
          ^                                                     |
          |                                            prefetch | demand
          +--RESTORE done-- RESTORE_PENDING <--claim-- PREFETCH_PENDING

Only the control owner mutates records.  The executor may read a record and
advance its ticket.  This module performs no CUDA calls and holds no cache
references beyond what callers register, so it is unit-testable on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import threading
import time

BYPASS = "bypass"
ACTIVE = "active"

ACTIVATION_MODES = ("eager", "bypass")

GPU_RESIDENT = "gpu_resident"
EVICTION_PENDING = "eviction_pending"
CPU_RESIDENT = "cpu_resident"
PREFETCH_PENDING = "prefetch_pending"
RESTORE_PENDING = "restore_pending"

EMERGENCY_FREE_BYTES = 256 * 1024 ** 2

STATES = (GPU_RESIDENT, EVICTION_PENDING, CPU_RESIDENT,
          PREFETCH_PENDING, RESTORE_PENDING)

# A cache may only leave a state through one of these edges.  Failure paths
# fall back to the last durable state (GPU_RESIDENT or CPU_RESIDENT) so a
# record is never left in an ambiguous state.
_TRANSITIONS = {
    GPU_RESIDENT: {EVICTION_PENDING},
    EVICTION_PENDING: {CPU_RESIDENT, GPU_RESIDENT},
    CPU_RESIDENT: {PREFETCH_PENDING, RESTORE_PENDING},
    PREFETCH_PENDING: {RESTORE_PENDING, CPU_RESIDENT},
    RESTORE_PENDING: {GPU_RESIDENT, CPU_RESIDENT},
}

_DURABLE = (GPU_RESIDENT, CPU_RESIDENT)


class InvalidTransition(RuntimeError):
    """Raised when a caller tries to move a record along a missing edge."""


def resident_kv_bytes(cache, *, valid_bytes: int, bytes_per_token: int) -> int:
    """Return the bytes occupied by valid KV tokens.

    Varlen buffers may be larger than the current sequence, but unused
    capacity is not part of residency accounting.  The cache and token-size
    arguments remain part of this helper's API for callers that share it with
    transfer accounting.
    """
    if getattr(cache, 'blocks', None) is not None:
        return len(cache.blocks) * cache.pool.block_tokens * bytes_per_token
    return max(0, int(valid_bytes))


@dataclass
class SessionRecord:
    """One live target session's cache ownership and placement."""

    pid: object
    state: str = GPU_RESIDENT
    epoch: int = 0
    version: int = 0
    valid_len: int = 0
    cpu_valid_len: int = 0
    nbytes: int = 0
    bytes_per_token: int = 0
    last_used_tick: int = -1
    last_used_time: float = 0.0
    draft_total_time: float = 0.0
    transport_rtt: float = 0.0
    planned_tick: int = -1
    in_transfer: bool = False
    gpu_cache: object = None
    cpu_cache: object = None

    @property
    def gpu_nbytes(self) -> int:
        return resident_kv_bytes(self.gpu_cache, valid_bytes=self.nbytes,
                                 bytes_per_token=self.bytes_per_token)

    def protected(self, tick: int) -> bool:
        return self.planned_tick >= tick or self.in_transfer

    def __repr__(self):  # pragma: no cover - debugging aid
        return (f"SessionRecord(pid={self.pid!r}, state={self.state}, "
                f"v={self.version}, len={self.valid_len}, bytes={self.nbytes})")


class ResidencyManager:
    """Budget-driven placement policy for target KV caches.

    ``budget_bytes <= 0`` disables the manager permanently: ``active`` stays
    False, no records are tracked and callers must take their bypass path.
    """

    def __init__(self, *, budget_bytes=0, headroom_bytes=0, clock=time.monotonic,
                 victim_policy="cost_minus_idle_descending",
                 activation_mode="eager", seed=0):
        self.budget_bytes = max(0, int(budget_bytes))
        self.headroom_bytes = max(0, int(headroom_bytes))
        self.clock = clock
        self.victim_policy = str(victim_policy)
        if self.victim_policy not in {"lru", "cost_minus_idle_descending", "random"}:
            raise ValueError(
                "victim_policy must be 'lru', 'cost_minus_idle_descending' or 'random'"
            )
        # Isolate eviction randomness from scheduling and token sampling.
        self._victim_rng = random.Random(seed)
        self.lock = threading.RLock()
        self.records: dict = {}
        self.activation_mode = str(activation_mode).strip().lower()
        if self.activation_mode not in ACTIVATION_MODES:
            raise ValueError("activation_mode must be 'eager' or 'bypass'")
        self.mode = ACTIVE if self.budget_bytes > 0 and self.activation_mode == "eager" else BYPASS
        self.emergency_free_bytes = EMERGENCY_FREE_BYTES
        self.free_bytes = None
        self.emergency = False
        self._started = False
        self.counters = {
            "activations": 0,
            "deactivations": 0,
            "evictions": 0,
            "restores": 0,
            "prefetch_issued": 0,
            "prefetch_claimed": 0,
            "prefetch_cancelled": 0,
            "invalid_transitions": 0,
            "pressure_samples": 0,
            "pressure_guard_trips": 0,
            "emergency_pressure_samples": 0,
            "emergency_eviction_rounds": 0,
            "emergency_evictions": 0,
            "emergency_blocked_rounds": 0,
        }

    # -- mode ------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        return self.active

    @property
    def active(self) -> bool:
        return self.mode == ACTIVE

    def mark_started(self) -> bool:
        """One-time resource setup hook; returns True the first time."""

        with self.lock:
            if not self.active or self._started:
                return False
            self._started = True
            self.counters["activations"] += 1
            return True

    # -- records ---------------------------------------------------------
    def note_created(self, pid, *, nbytes=0, bytes_per_token=0, valid_len=0,
                     epoch=0, version=0, cache=None):
        with self.lock:
            if not self.active:
                return None
            record = self.records.get(pid)
            if record is None:
                record = SessionRecord(pid=pid, last_used_time=self.clock())
                self.records[pid] = record
            record.state = GPU_RESIDENT
            record.valid_len = int(valid_len)
            record.cpu_valid_len = int(valid_len)
            record.gpu_cache = cache
            record.epoch = int(epoch)
            record.version = int(version)
            if bytes_per_token:
                record.bytes_per_token = int(bytes_per_token)
            record.nbytes = int(nbytes) if nbytes else (
                record.valid_len * record.bytes_per_token)
            return record

    def note_used(self, pid, tick):
        with self.lock:
            if not self.active:
                return
            record = self.records.get(pid)
            if record is not None:
                record.last_used_tick = int(tick)
                record.last_used_time = self.clock()
                record.planned_tick = int(tick)

    def note_request_cost(self, pid, *, draft_total_time=0.0, transport_rtt=0.0):
        """Remember the latest round's draft and transport costs in seconds."""
        values = (float(draft_total_time), float(transport_rtt))
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("offload timing must be finite and non-negative")
        with self.lock:
            if not self.active:
                return
            record = self.records.get(pid)
            if record is not None:
                record.draft_total_time, record.transport_rtt = values

    def note_mutated(self, pid, *, version=0, valid_len=0):
        with self.lock:
            if not self.active:
                return None
            record = self.records.get(pid)
            if record is None:
                return None
            record.version = int(version) if version else record.version + 1
            if valid_len:
                record.valid_len = int(valid_len)
            if record.bytes_per_token:
                record.nbytes = record.valid_len * record.bytes_per_token
            return record

    def release(self, pid):
        with self.lock:
            return self.records.pop(pid, None)

    def get(self, pid):
        with self.lock:
            return self.records.get(pid)

    def state_of(self, pid):
        record = self.get(pid)
        return None if record is None else record.state

    # -- transitions -----------------------------------------------------
    def transition(self, pid, new_state):
        with self.lock:
            record = self.records.get(pid)
            if record is None:
                raise InvalidTransition(f"unknown session {pid!r}")
            if new_state not in _TRANSITIONS.get(record.state, ()):
                self.counters["invalid_transitions"] += 1
                raise InvalidTransition(
                    f"{pid!r}: {record.state} -> {new_state}")
            record.state = new_state
            record.in_transfer = new_state in (EVICTION_PENDING, PREFETCH_PENDING,
                                               RESTORE_PENDING)
            if new_state == GPU_RESIDENT:
                record.gpu_cache = record.gpu_cache
            elif new_state == CPU_RESIDENT:
                record.cpu_valid_len = record.valid_len
            return record

    def force_state(self, pid, state):
        """Recovery only: land in a durable state after a failed transfer."""

        if state not in _DURABLE:
            raise InvalidTransition(f"force_state requires a durable state, got {state}")
        with self.lock:
            record = self.records.get(pid)
            if record is None:
                return None
            record.state = state
            record.in_transfer = False
            return record

    def protect(self, pid, until_tick):
        with self.lock:
            record = self.records.get(pid)
            if record is not None:
                record.planned_tick = max(record.planned_tick, int(until_tick))

    def unprotect(self, pid):
        with self.lock:
            record = self.records.get(pid)
            if record is not None:
                record.planned_tick = -1

    # -- pressure --------------------------------------------------------
    def used_bytes(self) -> int:
        with self.lock:
            if not self.active:
                return 0
            return sum(r.gpu_nbytes for r in self.records.values()
                       if r.state in (GPU_RESIDENT, EVICTION_PENDING, RESTORE_PENDING))

    def committed_eviction_bytes(self):
        # Pending records remain charged until submission settles. Deriving
        # this from state also handles rollback and session release exactly once.
        with self.lock:
            return sum(r.gpu_nbytes for r in self.records.values() if r.state == EVICTION_PENDING)

    def claim_eviction(self, tick, *, extra, limit, physical_shortfall, exclude, cancelled):
        """Claim one victim. Return dependent bytes if another submit covers the gap.

        This credits commitments only when choosing victims. Neither used_bytes
        nor the physical free-memory guard gives credit for an in-flight DMA.
        """
        with self.lock:
            if cancelled is not None and cancelled():
                return None, 0, None
            gap = max(0, self.used_bytes() + extra - limit)
            committed = self.committed_eviction_bytes()
            if gap <= committed and physical_shortfall <= 0:
                return None, gap, None
            victims = self.rank_victims(tick, exclude=exclude)
            if not victims:
                return None, min(gap, committed), 0
            return self.transition(victims[0], EVICTION_PENDING), 0, len(victims)

    def non_evictable_bytes(self, tick, protected):
        """Device KV that a speculative H1 reclaim cannot free at this tick."""
        with self.lock:
            return sum(r.gpu_nbytes for r in self.records.values()
                       if r.state in (EVICTION_PENDING, RESTORE_PENDING)
                       or (r.state == GPU_RESIDENT and (r.pid in protected or r.protected(tick))))

    def update_pressure(self, used_bytes, *, guard_free_bytes=None) -> bool:
        """Sample budget and free memory; return whether eviction is needed."""

        with self.lock:
            if not self.active:
                return False
            self.counters["pressure_samples"] += 1
            if guard_free_bytes is not None and guard_free_bytes < self.headroom_bytes:
                # Headroom is diagnostic; allocations use the device safety margin.
                self.counters["pressure_guard_trips"] += 1
            self._record_free_bytes(guard_free_bytes)
            self.counters["emergency_pressure_samples"] += int(self.emergency)
            return int(used_bytes) > self.budget_bytes or self.emergency

    def _record_free_bytes(self, free_bytes):
        self.free_bytes = None if free_bytes is None else max(0, int(free_bytes))
        self.emergency = (self.enabled and self.free_bytes is not None
                          and self.free_bytes < self.emergency_free_bytes)

    def needs_eviction(self) -> bool:
        with self.lock:
            if not self.active:
                return False
            return self.used_bytes() > self.budget_bytes or self.emergency

    def deficit_bytes(self, extra_bytes=0, *, guard_free_bytes=None, physical_extra_bytes=None) -> int:
        """Cover allocations that would exceed the KV budget or device safety margin.

        Physical usage already includes allocated H1 destinations.
        """

        with self.lock:
            if not self.active:
                return 0
            used = self.used_bytes()
            if guard_free_bytes is not None:
                self._record_free_bytes(guard_free_bytes)
            extra = max(0, int(extra_bytes))
            physical_extra = extra if physical_extra_bytes is None else max(0, int(physical_extra_bytes))
            physical = (self.emergency_free_bytes + physical_extra - guard_free_bytes
                        if guard_free_bytes is not None else 0)
            return max(0, used + extra - self.budget_bytes, physical)

    def pending_restore(self, pids):
        """Pids in ``pids`` whose cache is not currently on the GPU."""

        with self.lock:
            out = []
            for pid in pids:
                record = self.records.get(pid)
                if record is not None and record.state != GPU_RESIDENT:
                    out.append(pid)
            return out

    def cpu_resident_count(self) -> int:
        with self.lock:
            return sum(1 for r in self.records.values() if r.state == CPU_RESIDENT)

    def predict_sessions(self, limit, *, now, next_forward_at, in_flight=(), exclude=(), cpu_only=False, fifo=False):
        """Rank known sessions by when their next proposal might reach target."""
        if limit <= 0:
            return []
        in_flight, exclude = set(in_flight), set(exclude)
        with self.lock:
            candidates = []
            for record in self.records.values():
                if (record.pid in exclude or record.state not in _DURABLE
                        or (cpu_only and (record.state != CPU_RESIDENT or record.pid in in_flight))
                        or record.last_used_tick < 0 or record.valid_len <= 0):
                    continue
                last_response = next_forward_at if record.pid in in_flight else record.last_used_time
                expected_arrival = last_response + record.draft_total_time + record.transport_rtt
                if fifo:
                    candidates.append((expected_arrival, record.pid, record.pid))
                else:
                    candidates.append((max(now, expected_arrival), -record.last_used_time, record.pid))
        candidates.sort(key=lambda candidate: candidate[:2])
        return [pid for _, _, pid in candidates[:limit]]

    # -- victims ---------------------------------------------------------
    def rank_victims(self, tick, *, exclude=()):
        """Rank unprotected GPU sessions according to the configured policy.

        LRU ranks oldest first; the cost policy ranks by draft/transport cost
        minus idle time. Random uniformly shuffles eligible sessions without
        replacement. All policies share protection and byte-budget rules.
        """
        excluded = set(exclude)
        with self.lock:
            if not self.active:
                return []
            now = self.clock()
            candidates = [
                r for r in self.records.values()
                if r.state == GPU_RESIDENT and not r.in_transfer
                and r.gpu_nbytes > 0 and r.pid not in excluded and not r.protected(tick)
            ]
            if self.victim_policy == "lru":
                candidates.sort(key=lambda r: (r.last_used_tick, r.last_used_time))
            elif self.victim_policy == "random":
                self._victim_rng.shuffle(candidates)
            else:
                candidates.sort(key=lambda r: (
                    r.draft_total_time + r.transport_rtt
                    - (now - r.last_used_time)), reverse=True)
            return [record.pid for record in candidates]

    def select_victims(self, needed_bytes, tick, *, exclude=()):
        """Take the ranked prefix that can reclaim the requested bytes."""
        if needed_bytes <= 0:
            return []
        chosen, total = [], 0
        for pid in self.rank_victims(tick, exclude=exclude):
            if total >= needed_bytes:
                break
            chosen.append(pid)
            total += self.records[pid].gpu_nbytes
        return chosen

    # -- reporting -------------------------------------------------------
    def stats(self):
        with self.lock:
            counts = {state: 0 for state in STATES}
            for record in self.records.values():
                counts[record.state] = counts.get(record.state, 0) + 1
            return {
                "mode": self.mode,
                "activation_mode": self.activation_mode,
                "reclaim_policy": "budget",
                "victim_policy": self.victim_policy,
                "budget_bytes": self.budget_bytes,
                "used_bytes": self.used_bytes(),
                "committed_eviction_bytes": self.committed_eviction_bytes(),
                "emergency": self.emergency,
                "emergency_free_bytes": self.emergency_free_bytes,
                "last_free_bytes": self.free_bytes,
                "states": counts,
                "sessions": len(self.records),
                **{f"residency_{k}": v for k, v in self.counters.items()},
            }
