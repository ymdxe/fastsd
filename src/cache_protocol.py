"""Storage ownership and transfer metadata; no CUDA calls in this module."""

from dataclasses import dataclass, field
import threading


@dataclass(frozen=True)
class PrefetchTarget:
    pid: object
    horizon: int = 1
    prediction_tick: int = 0

    def __post_init__(self):
        if self.horizon < 1:
            raise ValueError("prefetch horizon must be positive")


def prefetch_pid(target):
    return target.pid if isinstance(target, PrefetchTarget) else target


def prefetch_horizon(target):
    return target.horizon if isinstance(target, PrefetchTarget) else 1


def ordered_prefetch_targets(targets):
    """Deduplicate by pid, choosing its earliest horizon with stable ties.

    Bare pids remain accepted for integrations predating horizon labels.
    """
    earliest = {}
    for target in targets:
        pid = prefetch_pid(target)
        if pid not in earliest or prefetch_horizon(target) < prefetch_horizon(earliest[pid]):
            earliest[pid] = target
    return tuple(sorted(earliest.values(), key=prefetch_horizon))


@dataclass(frozen=True)
class CacheSnapshot:
    cache: object
    session_epoch: int = 0
    content_version: int = 0
    valid_len: int = 0
    source_identity: int = 0
    owner: object = None

    @classmethod
    def capture(cls, cache, *, session_epoch=0, content_version=0, owner=None):
        return cls(cache, session_epoch, content_version,
                   int(cache.get_seq_length()), id(cache), owner)


@dataclass(eq=False)
class KVTransferTicket:
    snapshot: CacheSnapshot
    purpose: str
    destination_cache: object = None
    source_lease: object = None
    producer_ready: object = None
    copy_done: object = None
    copy_state: str = "queued"
    claimed_by: object = None
    bytes_reserved: int = 0
    last_copy: object = None
    consumer_done: object = None
    chunks: list = field(default_factory=list)
    next_chunk: int = 0
    submitted_bytes: int = 0
    direction: str = "h2d"
    lock: object = field(default_factory=threading.RLock, repr=False)
    retired: bool = False
    reported: bool = False
    budget_released: bool = False
    demand_started_at: float = None
    copy_started_at: float = None
    last_chunk_bytes: int = 0
    horizon: int = 1
    prediction_tick: int = 0
    transfer_horizon: int = 1
    prepared_at: float = None
    completed_at: float = None
    transfer_elapsed_s: float = None
    transfer_rate_bytes_per_s: float = None
    # Host-side timing for prefetch lead/claim diagnostics.  These fields are
    # metadata only; CUDA readiness continues to be represented by copy_done.
    intent_at: float = None
    claimed_at: float = None
    ready_observed_at: float = None

    @property
    def session_epoch(self):
        return self.snapshot.session_epoch

    @property
    def content_version(self):
        return self.snapshot.content_version

    @property
    def valid_len(self):
        return self.snapshot.valid_len

    @property
    def source_identity(self):
        return self.snapshot.source_identity

    def matches(self, snapshot):
        return (self.copy_state != "invalid-draining" and not self.retired
                and self.session_epoch == snapshot.session_epoch
                and self.content_version == snapshot.content_version
                and self.valid_len == snapshot.valid_len
                and self.source_identity == snapshot.source_identity)

    def ready(self):
        # An unrecorded event is never a promise for future submissions.
        return self.copy_state == "ready" or (
            self.copy_state == "copying" and self.copy_done is not None
            and self.copy_done.query())


@dataclass
class CacheLease:
    ticket: KVTransferTicket
    cache: object
    wait_start: object = None
    wait_end: object = None
    host_setup_ms: float = 0.0

    def exposed_stall_ms(self):
        stall = self.io_stall_ms()
        return self.host_setup_ms if stall is None else stall

    def io_stall_ms(self, *, wait=False):
        if self.wait_end is None:
            return self.host_setup_ms
        if not self.wait_end.query():
            if not wait:
                return None
            self.wait_end.synchronize()
        return self.host_setup_ms + max(0.0, self.wait_start.elapsed_time(self.wait_end))
