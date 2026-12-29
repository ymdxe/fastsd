"""Work-conserving micro-batching draft engine for FastSD edge workers.

Multiple logical edge slots (and optional concurrent in-flight lanes per slot)
submit single-step draft forwards as futures to a shared ``BatchedDraftEngine``
owning one loaded draft model and one ``KVCacheModel_batching``.  On CPU this
turns ``N`` independent ``batch=1`` GEMVs (each re-streaming the full model
weights from DRAM) into coalesced padding-free GEMMs via ``varlen_generate``
while preserving per-request RNG streams, exact top-k rejection distributions,
and ``KVCacheModel`` rollback semantics.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
import concurrent.futures
from contextlib import contextmanager
from dataclasses import dataclass, field
import os
from pathlib import Path
import threading
import time
from typing import Any

import torch

from .cpu_draft_kv import CpuDraftKV
from .kvcache_batching import KVCacheModel_batching
from .kvcache_varlen import supports_varlen_model, varlen_generate
from .speculative_sampling import sample_with_generator
from .util import sample


def _resolve_pad_token_id(model: torch.nn.Module) -> int:
    config = getattr(model, "config", None)
    for attr in ("pad_token_id", "eos_token_id"):
        value = getattr(config, attr, None)
        if isinstance(value, (list, tuple)) and value:
            value = value[0]
        if value is not None:
            return max(0, int(value))
    return 0


@dataclass
class _StepRequest:
    slot_key: Any
    input_ids: torch.Tensor
    sample_next: bool
    generator: torch.Generator | None
    proactive: bool
    est_tokens: int
    cancel_check: Callable[[], bool] | None
    future: concurrent.futures.Future
    enqueued_at: float
    started: bool = False
    continuing: bool = False

    @property
    def step_enqueued_at(self) -> float:
        return self.enqueued_at

    @property
    def seq_len(self) -> int:
        return int(self.input_ids.shape[1])

    def residual_from(self, cached_len: int) -> torch.Tensor:
        residual = self.input_ids[:, cached_len:]
        return residual.unsqueeze(0) if residual.dim() == 1 else residual


@dataclass
class _ActiveRound:
    """Multi-token draft round retained inside the engine across all gamma steps."""

    slot_key: Any
    prefix_ids: torch.Tensor
    seq_len: int
    remaining: int
    sample_next: bool
    generator: torch.Generator | None
    est_tokens: int
    future: concurrent.futures.Future
    enqueued_at: float
    step_enqueued_at: float
    proactive: bool = False
    started: bool = False
    continuing: bool = False
    generated: list[torch.Tensor] = field(default_factory=list)
    q_rows: list[torch.Tensor] = field(default_factory=list)
    ran_tokens: int = 0
    forward_wall_s: float = 0.0
    forward_cpu_s: float = 0.0
    queue_wait_s: float = 0.0
    batch_steps: int = 0
    batch_size_sum: int = 0

    def residual_from(self, cached_len: int) -> torch.Tensor:
        if not self.generated:
            residual = self.prefix_ids[:, cached_len:]
        elif cached_len == self.seq_len - 1:
            residual = self.generated[-1]
        else:
            residual = torch.cat([self.prefix_ids, *self.generated], dim=1)[:, cached_len:]
        return residual.unsqueeze(0) if residual.dim() == 1 else residual


class BatchedDraftEngine:
    """Single-executor continuous-batching engine shared across draft threads.

    Only the dedicated background worker thread invokes PyTorch forward/cache
    operations, avoiding OpenMP thread-pool contention across concurrent edge
    slot threads.  Batch formation is work-conserving: once all locally active
    drafting lanes have submitted (or ``max_batch_size`` / ``token_budget`` is
    reached), the batch fires immediately without waiting out ``wait_ms``.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        vocab_size: int,
        temperature: float,
        top_k: int,
        top_p: float,
        exact_top_k: bool = False,
        max_batch_size: int = 16,
        wait_ms: float = 0.0,
        token_budget: int = 2048,
        attention_backend: str = "sdpa_per_sequence",
        max_decode_only_streak: int = 4,
        on_samples: Callable[[int, int, int], None] | None = None,
    ) -> None:
        if int(max_batch_size) < 1:
            raise ValueError("max_batch_size must be >= 1")
        if float(wait_ms) < 0.0:
            raise ValueError("wait_ms must be >= 0")
        if int(token_budget) < 1:
            raise ValueError("token_budget must be >= 1")

        self.model = model
        self.vocab_size = int(vocab_size)
        self.max_batch_size = int(max_batch_size)
        self.wait_s = float(wait_ms) / 1000.0
        self.token_budget = int(token_budget)
        self.on_samples = on_samples
        self.max_decode_only_streak = max(1, int(max_decode_only_streak))

        self._use_varlen = supports_varlen_model(model)
        self._pad_token_id = _resolve_pad_token_id(model)
        self._kv = KVCacheModel_batching(
            model,
            temperature,
            top_k,
            top_p,
            attention_backend=attention_backend,
            exact_top_k=bool(exact_top_k),
        )
        self._kv.vocab_size = self.vocab_size
        self._kv.bounded_probabilities = True
        cpu_sdpa = self._use_varlen and model.device.type == "cpu" and attention_backend == "sdpa_per_sequence"
        self._cpu_kv = CpuDraftKV() if cpu_sdpa else None

        self._cv = threading.Condition()
        self._streams: dict[int, SharedSlotStream] = {}
        self._control_ops: deque[tuple[Any, ...]] = deque()
        self._normal_decode: deque[_StepRequest] = deque()
        self._normal_prefill: deque[_StepRequest] = deque()
        self._proactive: deque[_StepRequest] = deque()
        self._drafting_slots: set[Any] = set()
        self._proactive_slots: set[Any] = set()
        self._consecutive_decode_only = 0
        self._stopped = False
        self._fatal: BaseException | None = None

        self._batches_run = 0
        self._steps_run = 0
        self._rounds_run = 0
        self._rounds_steps_sum = 0
        self._cache_hits = 0
        self._prefill_steps_run = 0
        self._proactive_steps_run = 0
        self._proactive_cancelled = 0
        self._tokens_run = 0
        self._forward_wall_s = 0.0
        self._forward_process_s = 0.0
        self._queue_wait_s = 0.0
        self._idle_wait_s = 0.0
        self._pre_work_idle_s = 0.0
        self._coalesce_wait_s = 0.0
        self._first_work_at: float | None = None
        self._closed_at: float | None = None
        self._max_observed_batch = 0

        self._thread = threading.Thread(
            target=self._run, name="batched-draft-engine", daemon=True
        )
        self._thread.start()

    @property
    def use_varlen(self) -> bool:
        return self._use_varlen

    def open_slot(self, proc_id: int, items: Iterable[tuple[int, dict[str, Any]]]) -> SharedSlotStream:
        stream = SharedSlotStream(items)
        with self._cv:
            self._streams[proc_id] = stream
        return stream

    def enter_draft(self, slot_key: Any, *, proactive: bool = False) -> None:
        with self._cv:
            target = self._proactive_slots if proactive else self._drafting_slots
            target.add(slot_key)

    def exit_draft(self, slot_key: Any, *, proactive: bool = False) -> None:
        with self._cv:
            target = self._proactive_slots if proactive else self._drafting_slots
            if slot_key in target:
                target.remove(slot_key)
                # Fewer lanes are expected to contribute; wake any coalesce wait.
                self._cv.notify_all()

    def is_saturated(self) -> bool:
        with self._cv:
            return len(self._normal_decode) + len(self._normal_prefill) >= self.max_batch_size

    def has_pending_normal(self) -> bool:
        with self._cv:
            return bool(self._normal_decode or self._normal_prefill)

    def notify_cancel(self) -> int:
        with self._cv:
            removed = self._prune_cancelled_locked()
            if removed:
                self._cv.notify_all()
            return removed

    def submit_step(
        self,
        slot_key: Any,
        input_ids: torch.Tensor,
        *,
        cached_len_hint: int = 0,
        sample_next: bool = True,
        generator: torch.Generator | None = None,
        proactive: bool = False,
        cancel_check: Callable[[], bool] | None = None,
    ) -> concurrent.futures.Future:
        if proactive and cancel_check is not None and cancel_check():
            fut: concurrent.futures.Future = concurrent.futures.Future()
            fut.cancel()
            with self._cv:
                self._proactive_cancelled += 1
            return fut

        seq_len = int(input_ids.shape[1])
        est_tokens = max(1, seq_len - max(0, int(cached_len_hint)))
        fut = concurrent.futures.Future()
        req = _StepRequest(
            slot_key=slot_key,
            input_ids=input_ids,
            sample_next=bool(sample_next),
            generator=generator,
            proactive=bool(proactive),
            est_tokens=est_tokens,
            cancel_check=cancel_check,
            future=fut,
            enqueued_at=time.monotonic(),
        )
        with self._cv:
            if self._fatal is not None:
                fut.set_exception(self._fatal)
                return fut
            if self._stopped:
                fut.set_exception(RuntimeError("batched draft engine is stopped"))
                return fut
            if self._first_work_at is None:
                self._first_work_at = req.enqueued_at
            if proactive:
                self._proactive.append(req)
            elif est_tokens <= 1 and cached_len_hint > 0:
                self._normal_decode.append(req)
            else:
                self._normal_prefill.append(req)
            self._cv.notify_all()
        return fut

    def submit_round(
        self,
        slot_key: Any,
        input_ids: torch.Tensor,
        gamma: int,
        *,
        cached_len_hint: int = 0,
        sample_next: bool = True,
        generator: torch.Generator | None = None,
    ) -> concurrent.futures.Future:
        """Submit an entire ``gamma``-token non-proactive round without per-token thread hops.

        The round stays resident inside the engine across iterations so
        consecutive tokens execute back-to-back while newly arriving rounds
        join at iteration boundaries (continuous batching).
        """
        steps = int(gamma)
        fut: concurrent.futures.Future = concurrent.futures.Future()
        if steps <= 0:
            fut.set_result((input_ids, [], max(0, int(cached_len_hint)), 0, 0.0, 0.0, 0.0, 0, 0))
            return fut
        seq_len = int(input_ids.shape[1])
        est_tokens = max(1, seq_len - max(0, int(cached_len_hint)))
        now = time.monotonic()
        rnd = _ActiveRound(
            slot_key=slot_key,
            prefix_ids=input_ids,
            seq_len=seq_len,
            remaining=steps,
            sample_next=bool(sample_next),
            generator=generator,
            est_tokens=est_tokens,
            future=fut,
            enqueued_at=now,
            step_enqueued_at=now,
        )
        with self._cv:
            if self._fatal is not None:
                fut.set_exception(self._fatal)
                return fut
            if self._stopped:
                fut.set_exception(RuntimeError("batched draft engine is stopped"))
                return fut
            if self._first_work_at is None:
                self._first_work_at = now
            if est_tokens <= 1 and cached_len_hint > 0:
                self._normal_decode.append(rnd)
            else:
                self._normal_prefill.append(rnd)
            self._cv.notify_all()
        return fut

    def rollback(self, slot_key: Any, end_pos: int) -> None:
        fut: concurrent.futures.Future = concurrent.futures.Future()
        with self._cv:
            if self._fatal is not None:
                raise self._fatal
            if self._stopped:
                return
            self._control_ops.append(("rollback", slot_key, int(end_pos), fut))
            self._cv.notify_all()
        fut.result()

    def reset(self, slot_key: Any, *, wait: bool = False) -> None:
        fut: concurrent.futures.Future | None = concurrent.futures.Future() if wait else None
        with self._cv:
            self._drafting_slots.discard(slot_key)
            self._proactive_slots.discard(slot_key)
            if self._stopped:
                return
            self._control_ops.append(("reset", slot_key, fut))
            self._cv.notify_all()
        if fut is not None:
            fut.result()

    def stats(self, *, timeout: float | None = None) -> dict[str, Any] | None:
        if timeout is not None:
            if not self._cv.acquire(timeout=float(timeout)):
                return None
        else:
            self._cv.acquire()
        try:
            batches = self._batches_run
            steps = self._steps_run
            rounds = self._rounds_run
            fwd = self._forward_wall_s
            idle = self._idle_wait_s
            coalesce = self._coalesce_wait_s
            denom = fwd + idle + coalesce
            if self._first_work_at is None:
                active_span_s = 0.0
            else:
                end_t = self._closed_at if self._closed_at is not None else time.monotonic()
                active_span_s = max(0.0, end_t - self._first_work_at)
            overhead = max(0.0, active_span_s - denom)
            cpu_kv = self._cpu_kv
            return {
                "use_varlen": self._use_varlen,
                "cpu_decode_batches": cpu_kv.decode_batches if cpu_kv else 0,
                "cpu_grouped_batches": cpu_kv.grouped_batches if cpu_kv else 0,
                "cpu_decode_rows": cpu_kv.decode_rows if cpu_kv else 0,
                "cpu_decode_groups": cpu_kv.decode_groups if cpu_kv else 0,
                "max_batch_size": self.max_batch_size,
                "wait_ms": self.wait_s * 1000.0,
                "token_budget": self.token_budget,
                "batches_run": batches,
                "steps_run": steps,
                "rounds_run": rounds,
                "avg_round_steps": (self._rounds_steps_sum / rounds) if rounds else 0.0,
                "cache_hits": self._cache_hits,
                "avg_batch_size": (steps / batches) if batches else 0.0,
                "max_observed_batch": self._max_observed_batch,
                "prefill_steps_run": self._prefill_steps_run,
                "proactive_steps_run": self._proactive_steps_run,
                "proactive_cancelled": self._proactive_cancelled,
                "refill_requests": sum(s.refill_requests for s in self._streams.values()),
                "peak_inflight_per_slot": {pid: s.peak_inflight for pid, s in self._streams.items()},
                "tokens_run": self._tokens_run,
                "forward_wall_s": fwd,
                "forward_process_s": self._forward_process_s,
                "idle_wait_s": idle,
                "pre_work_idle_s": self._pre_work_idle_s,
                "coalesce_wait_s": coalesce,
                "overhead_wall_s": overhead,
                "active_span_s": active_span_s,
                "busy_ratio": (fwd / denom) if denom > 0.0 else 0.0,
                "wall_busy_ratio": (fwd / active_span_s) if active_span_s > 0.0 else 0.0,
                "avg_queue_wait_ms": (self._queue_wait_s * 1000.0 / steps) if steps else 0.0,
            }
        finally:
            self._cv.release()

    def close(self, *, timeout: float = 30.0) -> None:
        with self._cv:
            if self._stopped:
                return
            self._stopped = True
            self._closed_at = time.monotonic()
            self._cv.notify_all()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=float(timeout))
        with self._cv:
            self._fail_pending_locked(RuntimeError("batched draft engine stopped"))

    def __enter__(self) -> BatchedDraftEngine:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _prune_cancelled_locked(self) -> int:
        if not self._proactive:
            return 0
        removed = 0
        kept: deque[_StepRequest] = deque()
        while self._proactive:
            req = self._proactive.popleft()
            if not req.started and (
                req.future.cancelled()
                or (req.cancel_check is not None and req.cancel_check())
            ):
                req.future.cancel()
                removed += 1
            else:
                kept.append(req)
        self._proactive = kept
        self._proactive_cancelled += removed
        return removed

    def _fail_pending_locked(self, exc: BaseException) -> None:
        while self._control_ops:
            op = self._control_ops.popleft()
            fut = op[-1]
            if fut is not None and not fut.done():
                fut.set_exception(exc)
        for q in (self._normal_decode, self._normal_prefill, self._proactive):
            while q:
                req = q.popleft()
                if not req.future.done():
                    req.future.set_exception(exc)

    def _earliest_normal_locked(self) -> float:
        times = []
        if self._normal_decode:
            times.append(self._normal_decode[0].step_enqueued_at)
        if self._normal_prefill:
            times.append(self._normal_prefill[0].step_enqueued_at)
        return min(times)

    def _collect_locked(self) -> tuple[list[tuple[Any, ...]], list[Any]]:
        while True:
            self._prune_cancelled_locked()
            if self._control_ops:
                # Drain lightweight reset/rollback ops immediately without firing
                # a premature partial forward; a thread finishing rollback may be
                # about to enqueue the next step of the current micro-batch.
                controls = list(self._control_ops)
                self._control_ops.clear()
                return controls, []
            if self._normal_decode or self._normal_prefill or self._proactive:
                break
            if self._stopped:
                return [], []
            wait_started = time.monotonic()
            had_work = self._first_work_at is not None
            self._cv.wait()
            waited = max(0.0, time.monotonic() - wait_started)
            if had_work:
                self._idle_wait_s += waited
            else:
                self._pre_work_idle_s += waited

        has_normal = bool(self._normal_decode or self._normal_prefill)
        has_continuing = any(r.continuing for r in self._normal_decode) or any(
            r.continuing for r in self._normal_prefill
        )
        if self.wait_s > 0.0 and not has_continuing:
            if has_normal:
                deadline = self._earliest_normal_locked() + self.wait_s
                while not self._stopped and not self._control_ops:
                    n_normal = len(self._normal_decode) + len(self._normal_prefill)
                    est_tokens = sum(r.est_tokens for r in self._normal_decode) + sum(
                        r.est_tokens for r in self._normal_prefill
                    )
                    target = min(self.max_batch_size, max(1, len(self._drafting_slots)))
                    if n_normal >= target or est_tokens >= self.token_budget:
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        break
                    cw_started = time.monotonic()
                    self._cv.wait(timeout=remaining)
                    self._coalesce_wait_s += max(0.0, time.monotonic() - cw_started)
            elif self._proactive:
                deadline = self._proactive[0].enqueued_at + min(self.wait_s, 0.002)
                while not self._stopped and not self._control_ops and not (
                    self._normal_decode or self._normal_prefill
                ):
                    self._prune_cancelled_locked()
                    if not self._proactive:
                        break
                    target = min(self.max_batch_size, max(1, len(self._proactive_slots)))
                    if len(self._proactive) >= target:
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        break
                    cw_started = time.monotonic()
                    self._cv.wait(timeout=remaining)
                    self._coalesce_wait_s += max(0.0, time.monotonic() - cw_started)
            if self._control_ops:
                controls = list(self._control_ops)
                self._control_ops.clear()
                return controls, []

        self._prune_cancelled_locked()
        controls: list[tuple[Any, ...]] = []

        batch: list[_StepRequest] = []
        seen_slots: set[Any] = set()
        tokens = 0
        has_prefill = False
        has_decode = False

        def admit_from(q: deque[_StepRequest], *, is_prefill_queue: bool, is_proactive: bool = False) -> None:
            nonlocal tokens, has_prefill, has_decode
            deferred: deque[_StepRequest] = deque()
            while q and len(batch) < self.max_batch_size:
                req = q.popleft()
                if is_proactive and (
                    req.future.cancelled()
                    or (req.cancel_check is not None and req.cancel_check())
                ):
                    req.future.cancel()
                    self._proactive_cancelled += 1
                    continue
                if req.slot_key in seen_slots:
                    deferred.append(req)
                    continue
                if batch and tokens + req.est_tokens > self.token_budget:
                    deferred.append(req)
                    # A single large prefill should not block smaller decode items behind it.
                    if is_prefill_queue:
                        continue
                    break
                req.started = True
                batch.append(req)
                seen_slots.add(req.slot_key)
                tokens += req.est_tokens
                if is_prefill_queue:
                    has_prefill = True
                else:
                    has_decode = True
            if deferred:
                deferred.extend(q)
                q.clear()
                q.extend(deferred)

        prefill_first = bool(self._normal_prefill) and (
            self._consecutive_decode_only >= self.max_decode_only_streak
        )
        if prefill_first:
            admit_from(self._normal_prefill, is_prefill_queue=True)
            admit_from(self._normal_decode, is_prefill_queue=False)
        else:
            admit_from(self._normal_decode, is_prefill_queue=False)
            admit_from(self._normal_prefill, is_prefill_queue=True)

        # Piggyback proactive decode steps only when they cannot slow down a prefill
        # or crowd out required normal steps.
        if len(batch) < self.max_batch_size and (not has_prefill or not batch):
            admit_from(self._proactive, is_prefill_queue=False, is_proactive=True)

        if has_decode and not has_prefill and self._normal_prefill:
            self._consecutive_decode_only += 1
        elif has_prefill or not self._normal_prefill:
            self._consecutive_decode_only = 0

        return controls, batch

    def _run(self) -> None:
        try:
            torch.init_num_threads()
            while True:
                with self._cv:
                    controls, batch = self._collect_locked()
                    if not controls and not batch and self._stopped:
                        break
                self._execute_batch(controls, batch)
        except BaseException as exc:
            with self._cv:
                self._fatal = exc
                self._stopped = True
                self._fail_pending_locked(exc)
                self._cv.notify_all()

    @torch.no_grad()
    def _execute_batch(
        self, controls: list[tuple[Any, ...]], batch: list[_StepRequest]
    ) -> None:
        for op in controls:
            kind = op[0]
            if kind == "reset":
                _, slot_key, fut = op
                try:
                    self._kv.reset(slot_key)
                except BaseException as exc:
                    if fut is not None and not fut.done():
                        fut.set_exception(exc)
                else:
                    if fut is not None and not fut.done():
                        fut.set_result(None)
            elif kind == "rollback":
                _, slot_key, end_pos, fut = op
                try:
                    self._kv.rollback(slot_key, end_pos)
                except BaseException as exc:
                    if not fut.done():
                        fut.set_exception(exc)
                else:
                    if not fut.done():
                        fut.set_result(None)

        if not batch:
            return

        to_run: list[Any] = []
        residuals: list[torch.Tensor] = []
        slot_keys: list[Any] = []
        prefills: list[bool] = []
        sample_flags: list[bool] = []
        generators: list[torch.Generator | None] = []
        seq_lens: list[int] = []
        continuing: list[_ActiveRound] = []
        finished_rounds = 0
        finished_round_steps = 0
        cache_hits = 0
        cached_samples = []

        def finish_or_continue_round(
            req: _ActiveRound,
            tok: torch.Tensor,
            q_row: torch.Tensor,
            cached_after: int,
            ran_tokens: int,
            elapsed_s: float,
            wait_s: float,
            batch_size: int,
            now_t: float,
        ) -> None:
            nonlocal finished_rounds, finished_round_steps
            if ran_tokens > 0:
                req.ran_tokens += ran_tokens
                req.forward_wall_s += elapsed_s
                req.forward_cpu_s += elapsed_s / max(1, batch_size)
                req.queue_wait_s += wait_s
                req.batch_steps += 1
                req.batch_size_sum += batch_size
            req.generated.append(tok)
            req.q_rows.append(q_row)
            req.seq_len += 1
            req.remaining -= 1
            if req.remaining <= 0:
                full_x = torch.cat([req.prefix_ids, *req.generated], dim=1)
                finished_rounds += 1
                finished_round_steps += len(req.generated)
                if not req.future.done():
                    req.future.set_result(
                        (
                            full_x,
                            req.q_rows,
                            cached_after,
                            req.ran_tokens,
                            req.forward_wall_s,
                            req.forward_cpu_s,
                            req.queue_wait_s,
                            req.batch_steps,
                            req.batch_size_sum,
                        )
                    )
            else:
                req.continuing = True
                req.est_tokens = 1
                req.step_enqueued_at = now_t
                continuing.append(req)

        now_pre = time.monotonic()
        for req in batch:
            if req.future.cancelled():
                continue
            cached_len = self._kv.cached_length(req.slot_key)
            seq_len = req.seq_len
            ref_tensor = req.prefix_ids if isinstance(req, _ActiveRound) else req.input_ids
            if cached_len > seq_len:
                req.future.set_exception(
                    ValueError("draft KV extends beyond input; crop unused ahead tokens first")
                )
                continue
            if cached_len == seq_len:
                try:
                    q_row = (
                        self._kv.probability_rows(req.slot_key, seq_len - 1, seq_len)[:, 0, :]
                        .detach()
                        .float()
                        .clone()
                    )
                    if req.sample_next:
                        tok = (
                            sample_with_generator(q_row, generator=req.generator)
                            if req.generator is not None
                            else sample(q_row)
                        )
                    else:
                        tok = torch.argmax(q_row, dim=-1, keepdim=True)
                    tok = tok.reshape(1, 1).to(device=ref_tensor.device, dtype=ref_tensor.dtype)
                except BaseException as exc:
                    if not req.future.done():
                        req.future.set_exception(exc)
                else:
                    cache_hits += 1
                    cached_samples.append(req)
                    if isinstance(req, _ActiveRound):
                        finish_or_continue_round(req, tok, q_row, seq_len, 0, 0.0, 0.0, 1, now_pre)
                    elif not req.future.done():
                        req.future.set_result((tok, q_row, seq_len, 0, 0.0, 0.0, 1))
                continue

            residual = req.residual_from(cached_len)
            to_run.append(req)
            residuals.append(residual)
            slot_keys.append(req.slot_key)
            prefills.append(cached_len == 0)
            sample_flags.append(req.sample_next)
            generators.append(req.generator)
            seq_lens.append(seq_len)

        if self.on_samples and cached_samples:
            self._record_samples(cached_samples)
        if not to_run:
            if cache_hits or continuing or finished_rounds:
                with self._cv:
                    self._cache_hits += cache_hits
                    self._rounds_run += finished_rounds
                    self._rounds_steps_sum += finished_round_steps
                    for req in reversed(continuing):
                        self._normal_decode.appendleft(req)
            return

        batch_size = len(to_run)
        total_tokens = sum(int(res.numel()) for res in residuals)
        started = time.monotonic()
        process_start = time.process_time()
        try:
            if self._use_varlen:
                outputs = varlen_generate(
                    self._kv,
                    self.model,
                    residuals,
                    slot_keys,
                    self._pad_token_id,
                    is_prefill=prefills,
                    sample_next=sample_flags,
                    generators=generators,
                    cpu_draft=self._cpu_kv,
                )
            else:
                outputs = self._kv.forward_residuals(
                    residuals,
                    slot_keys,
                    self._pad_token_id,
                    prefills,
                    sample_flags,
                    generators=generators,
                )
        except BaseException as exc:
            for req in to_run:
                if not req.future.done():
                    req.future.set_exception(exc)
            if continuing or cache_hits or finished_rounds:
                with self._cv:
                    self._cache_hits += cache_hits
                    self._rounds_run += finished_rounds
                    self._rounds_steps_sum += finished_round_steps
                    for req in reversed(continuing):
                        self._normal_decode.appendleft(req)
            return

        process_s = time.process_time() - process_start
        finished_t = time.monotonic()
        elapsed_s = max(0.0, finished_t - started)
        if self.on_samples:
            self._record_samples(to_run)
        batch_wait_s = 0.0
        for req, out, residual, slot_key, seq_len in zip(
            to_run, outputs, residuals, slot_keys, seq_lens, strict=True
        ):
            wait_s = max(0.0, started - req.step_enqueued_at)
            batch_wait_s += wait_s
            ref_tensor = req.prefix_ids if isinstance(req, _ActiveRound) else req.input_ids
            try:
                tok_raw = out[-1:] if self._use_varlen else out
                tok = tok_raw.reshape(1, 1).to(device=ref_tensor.device, dtype=ref_tensor.dtype)
                q_row = (
                    self._kv.probability_rows(slot_key, seq_len - 1, seq_len)[:, 0, :]
                    .detach()
                    .float()
                    .clone()
                )
            except BaseException as exc:
                if not req.future.done():
                    req.future.set_exception(exc)
            else:
                if isinstance(req, _ActiveRound):
                    finish_or_continue_round(
                        req, tok, q_row, seq_len, int(residual.numel()), elapsed_s, wait_s, batch_size, finished_t
                    )
                elif not req.future.done():
                    req.future.set_result(
                        (tok, q_row, seq_len, int(residual.numel()), elapsed_s, wait_s, batch_size)
                    )

        with self._cv:
            self._cache_hits += cache_hits
            self._batches_run += 1
            self._steps_run += batch_size
            self._rounds_run += finished_rounds
            self._rounds_steps_sum += finished_round_steps
            self._prefill_steps_run += sum(prefills)
            self._proactive_steps_run += sum(r.proactive for r in to_run)
            self._tokens_run += total_tokens
            self._forward_wall_s += elapsed_s
            self._forward_process_s += process_s
            self._queue_wait_s += batch_wait_s
            if batch_size > self._max_observed_batch:
                self._max_observed_batch = batch_size
            for req in reversed(continuing):
                self._normal_decode.appendleft(req)

    def _record_samples(self, requests):
        # Cache reuse alone never enters the sampler. A new draw from cached q does.
        normal = sum(not r.proactive and r.sample_next for r in requests)
        ahead = sum(r.proactive and r.sample_next for r in requests)
        self.on_samples(normal, ahead, len(requests) - normal - ahead)


class _ProxyPastKV:
    """Minimal read-only cache handle matching ``get_seq_length()`` callers."""

    def __init__(self, proxy: BatchedKVCacheProxy) -> None:
        self._proxy = proxy

    def get_seq_length(self) -> int:
        return self._proxy._cached_len


class BatchedKVCacheProxy:
    """Drop-in ``KVCacheModel`` facade backed by a shared ``BatchedDraftEngine``."""

    def __init__(
        self,
        engine: BatchedDraftEngine,
        slot_key: Any,
        *,
        generator: torch.Generator | None = None,
        bounded_probabilities: bool = True,
    ) -> None:
        self._engine = engine
        self._model = engine.model
        self._slot_key = slot_key
        self._generator = generator
        self.bounded_probabilities = bool(bounded_probabilities)
        self.vocab_size = engine.vocab_size
        self._cached_len = 0
        self._past_key_values = _ProxyPastKV(self)
        self._prob_rows: dict[int, torch.Tensor] = {}
        self._prob_keep_from = 0
        self._draft_depth = 0

        self.forward_tokens = 0
        self.forward_cpu_s = 0.0
        self.forward_wall_s = 0.0
        self.queue_wait_s = 0.0
        self.batch_steps = 0
        self.batch_size_sum = 0

    @contextmanager
    def draft_round(self, *, proactive: bool = False) -> Iterator[None]:
        self._draft_depth += 1
        if self._draft_depth == 1:
            self._engine.enter_draft(self._slot_key, proactive=proactive)
        try:
            yield
        finally:
            self._draft_depth -= 1
            if self._draft_depth == 0:
                self._engine.exit_draft(self._slot_key, proactive=proactive)

    def should_defer_proactive(self) -> bool:
        return self._engine.is_saturated()

    def notify_proactive_cancel(self) -> None:
        self._engine.notify_cancel()

    def retain_probabilities(self, start: int) -> None:
        if self.bounded_probabilities:
            self._prob_keep_from = max(0, int(start))
            stale = [pos for pos in self._prob_rows if pos < self._prob_keep_from]
            for pos in stale:
                del self._prob_rows[pos]

    def probability_rows(self, start: int, end: int) -> torch.Tensor:
        start, end = int(start), int(end)
        if end < start or any(pos not in self._prob_rows for pos in range(start, end)):
            raise ValueError(f"probability rows [{start}, {end}) are outside the retained window")
        if end == start:
            return torch.empty((1, 0, self.vocab_size), dtype=torch.float32)
        return torch.stack([self._prob_rows[pos] for pos in range(start, end)], dim=0).unsqueeze(0)

    def _store_row(self, pos: int, row: torch.Tensor) -> None:
        if self.bounded_probabilities and pos < self._prob_keep_from:
            return
        self._prob_rows[int(pos)] = row.reshape(-1)

    @torch.no_grad()
    def _generate(
        self,
        prefix: torch.Tensor,
        gamma: int,
        *,
        return_prob_rows: bool,
        sample_next: bool = True,
        generator: torch.Generator | None = None,
        proactive: bool = False,
        cancel_check: Callable[[], bool] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        steps = int(gamma)
        if steps <= 0:
            if return_prob_rows:
                return prefix, torch.empty((0, self.vocab_size), device=prefix.device, dtype=torch.float32)
            return prefix
        active_gen = self._generator if generator is None else generator
        if not proactive and cancel_check is None:
            with self.draft_round(proactive=False):
                fut = self._engine.submit_round(
                    self._slot_key,
                    prefix,
                    steps,
                    cached_len_hint=self._cached_len,
                    sample_next=sample_next,
                    generator=active_gen,
                )
                (
                    x,
                    q_rows,
                    new_cached_len,
                    ran_tokens,
                    wall_s,
                    cpu_s,
                    wait_s,
                    b_steps,
                    b_sum,
                ) = fut.result()
            self._cached_len = int(new_cached_len)
            if ran_tokens > 0:
                self.forward_tokens += int(ran_tokens)
                self.forward_wall_s += float(wall_s)
                self.forward_cpu_s += float(cpu_s)
                self.queue_wait_s += float(wait_s)
                self.batch_steps += int(b_steps)
                self.batch_size_sum += int(b_sum)
            base_pos = int(prefix.shape[1]) - 1
            for offset, q_row in enumerate(q_rows):
                self._store_row(base_pos + offset, q_row)
            if return_prob_rows:
                rows = (
                    torch.cat(q_rows, dim=0)
                    if q_rows
                    else torch.empty((0, self.vocab_size), device=x.device, dtype=torch.float32)
                )
                return x, rows
            return x

        x = prefix
        sampled_rows: list[torch.Tensor] = []
        with self.draft_round(proactive=proactive):
            for _ in range(steps):
                fut = self._engine.submit_step(
                    self._slot_key,
                    x,
                    cached_len_hint=self._cached_len,
                    sample_next=sample_next,
                    generator=active_gen,
                    proactive=proactive,
                    cancel_check=cancel_check,
                )
                next_tok, q_row, new_cached_len, ran_tokens, wall_s, wait_s, batch_size = fut.result()
                self._cached_len = int(new_cached_len)
                if ran_tokens > 0:
                    self.forward_tokens += int(ran_tokens)
                    self.forward_wall_s += float(wall_s)
                    self.forward_cpu_s += float(wall_s) / max(1, int(batch_size))
                    self.queue_wait_s += float(wait_s)
                    self.batch_steps += 1
                    self.batch_size_sum += int(batch_size)
                self._store_row(int(x.shape[1]) - 1, q_row)
                if return_prob_rows:
                    sampled_rows.append(q_row)
                x = torch.cat((x, next_tok), dim=1)
        if return_prob_rows:
            rows = (
                torch.cat(sampled_rows, dim=0)
                if sampled_rows
                else torch.empty((0, self.vocab_size), device=x.device, dtype=torch.float32)
            )
            return x, rows
        return x

    @torch.no_grad()
    def generate(
        self,
        input: torch.Tensor,
        gamma: int,
        sample_next: bool = True,
        *,
        proactive: bool = False,
        cancel_check: Callable[[], bool] | None = None,
    ) -> torch.Tensor:
        result = self._generate(
            input,
            gamma,
            return_prob_rows=False,
            sample_next=sample_next,
            proactive=proactive,
            cancel_check=cancel_check,
        )
        assert isinstance(result, torch.Tensor)
        return result

    @torch.no_grad()
    def generate_with_probs(
        self,
        input: torch.Tensor,
        gamma: int,
        *,
        generator: torch.Generator | None = None,
        sample_next: bool = True,
        proactive: bool = False,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        result = self._generate(
            input,
            gamma,
            return_prob_rows=True,
            sample_next=sample_next,
            generator=generator,
            proactive=proactive,
            cancel_check=cancel_check,
        )
        assert isinstance(result, tuple)
        return result

    @torch.no_grad()
    def rollback(self, end_pos: int) -> None:
        end_pos = max(0, int(end_pos))
        self._cached_len = min(self._cached_len, end_pos)
        stale = [pos for pos in self._prob_rows if pos >= end_pos]
        for pos in stale:
            del self._prob_rows[pos]
        self._prob_keep_from = min(self._prob_keep_from, max(0, end_pos - 1))
        self._engine.rollback(self._slot_key, end_pos)

    def reset(self) -> None:
        self._cached_len = 0
        self._prob_rows.clear()
        self._prob_keep_from = 0
        self._engine.reset(self._slot_key, wait=False)


class SharedSlotStream:
    """Two regular requests per slot, then one refill whenever all are waiting on Verify.

    The lane count is the hard memory/session bound. A single reader stages
    the next released item. Never hold the admission condition over input I/O:
    the other lanes must still be able to finish Verify and release their KV.
    """

    def __init__(self, items: Iterable[tuple[int, dict[str, Any]]]) -> None:
        self._iterator = iter(items)
        self._lock = threading.Lock()
        self._cv = threading.Condition()
        self._active = 0
        self._waiting: set[concurrent.futures.Future] = set()
        self.peak_inflight = 0
        self.refill_requests = 0
        self.log_lock = threading.Lock()
        self.exhausted = False

    def verify_result(self, future: concurrent.futures.Future):
        if future.done():
            return future.result()
        with self._cv:
            self._waiting.add(future)
            if len(self._waiting) == self._active:
                self._cv.notify()
        try:
            return future.result()
        finally:
            with self._cv:
                self._waiting.remove(future)

    def _can_admit(self) -> bool:
        return self._active < 2 or (
            len(self._waiting) == self._active and not any(f.done() for f in self._waiting)
        )

    def __iter__(self) -> Iterator[tuple[int, dict[str, Any]]]:
        while True:
            with self._lock:
                if self.exhausted:
                    return
                try:
                    item = next(self._iterator)
                except StopIteration:
                    self.exhausted = True
                    return
                with self._cv:
                    # Check *after* the blocking read: an RPC can finish while
                    # waiting for the next scheduled arrival.
                    self._cv.wait_for(self._can_admit)
                    self.refill_requests += self._active >= 2
                    self._active += 1
                    self.peak_inflight = max(self.peak_inflight, self._active)
            try:
                yield item
            finally:
                with self._cv:
                    self._active -= 1
                    self._cv.notify()


def partition_proc_ids(num_drafts: int, num_workers: int) -> list[list[int]]:
    """Split ``0..num_drafts-1`` evenly into contiguous slices across engines."""
    total = max(0, int(num_drafts))
    workers = max(1, min(total, int(num_workers))) if total else 0
    if not total:
        return []
    base, extra = divmod(total, workers)
    slices: list[list[int]] = []
    start = 0
    for idx in range(workers):
        size = base + (1 if idx < extra else 0)
        slices.append(list(range(start, start + size)))
        start += size
    return slices


def parse_cpulist(spec: str) -> list[int]:
    """Parse a Linux sysfs cpulist such as ``'0-19,40-59'`` into sorted CPU IDs."""
    cpus: set[int] = set()
    for part in spec.strip().split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            lo_s, hi_s = token.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                raise ValueError(f"invalid cpulist range: {token!r}")
            cpus.update(range(lo, hi + 1))
        else:
            cpus.add(int(token))
    return sorted(cpus)


def pin_worker_numa(
    worker_idx: int,
    num_workers: int,
    num_threads: int = 0,
    *,
    node_root: str | os.PathLike[str] = "/sys/devices/system/node",
) -> dict[str, Any]:
    """Pin the current process to a local NUMA node before allocating model weights.

    Respects the inherited ``sched_getaffinity`` mask.  When a single worker
    maps to a NUMA node, it keeps the full node mask so the OS can dodge busy
    cores from co-located jobs while still guaranteeing local DRAM placement.
    When multiple sibling workers share one node, the node's CPUs are split
    into disjoint slices whenever each slice covers ``num_threads``.
    """
    if not (hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity")):
        return {"pinned": False, "reason": "unsupported_os"}
    try:
        allowed_list = sorted(os.sched_getaffinity(0))
    except OSError as exc:
        return {"pinned": False, "reason": str(exc)}
    if not allowed_list:
        return {"pinned": False, "reason": "empty_affinity"}
    allowed = set(allowed_list)

    nodes: list[tuple[int, list[int]]] = []
    root = Path(node_root)
    if root.is_dir():
        for entry in root.iterdir():
            name = entry.name
            if not name.startswith("node") or not name[4:].isdigit():
                continue
            cpulist_path = entry / "cpulist"
            if not cpulist_path.is_file():
                continue
            try:
                node_cpus = [c for c in parse_cpulist(cpulist_path.read_text(encoding="utf-8")) if c in allowed]
            except (OSError, ValueError):
                continue
            if node_cpus:
                nodes.append((int(name[4:]), node_cpus))
        nodes.sort(key=lambda item: item[0])
    if not nodes:
        nodes = [(0, allowed_list)]

    total_workers = max(1, int(num_workers))
    w_idx = max(0, int(worker_idx))
    node_pos = w_idx % len(nodes)
    node_id, node_cpus = nodes[node_pos]
    peers = [w for w in range(total_workers) if w % len(nodes) == node_pos]
    peer_count = max(1, len(peers))
    target_cpus = node_cpus
    if peer_count > 1:
        rank = peers.index(w_idx) if w_idx in peers else (w_idx % peer_count)
        base, extra = divmod(len(node_cpus), peer_count)
        start = rank * base + min(rank, extra)
        size = base + (1 if rank < extra else 0)
        sliced = node_cpus[start : start + size]
        if sliced and (int(num_threads) <= 0 or len(sliced) >= int(num_threads)):
            target_cpus = sliced

    try:
        os.sched_setaffinity(0, set(target_cpus))
    except OSError as exc:
        return {"pinned": False, "numa_node": node_id, "reason": str(exc)}
    return {
        "pinned": True,
        "numa_node": node_id,
        "cpus": target_cpus,
        "cpu_count": len(target_cpus),
        "node_cpu_count": len(node_cpus),
        "peers_on_node": peer_count,
    }
