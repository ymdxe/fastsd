import asyncio
from functools import wraps
import hashlib
import json
import multiprocessing as mp
import os
import queue as py_queue
import signal
import sys
import threading
import uuid
from typing import Dict, Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.engine import Decoding
from src.common_metrics import io_stall_fields
from src.draft_work_queue import DraftWorkQueue
from src.util import parse_arguments
from src.request_validation import canonicalize_request
from src.idempotency import IdempotencyCache, IdempotencyConflict
from src.run_artifacts import replace_json
from src.tp_runtime import torchrun_rank, uses_process_tp
import uvicorn
import time
from diagnostic_trace import trace as DIAG, request_meta as diag_req, item_meta as diag_item, queue_rows as diag_queues, backlog as diag_backlog


app = FastAPI(title="FastSD Cloud Target Service")

# 进程内 IPC 句柄（由 main 初始化）
request_queue: Optional[mp.Queue] = None
response_queue: Optional[mp.Queue] = None
worker_proc: Optional[mp.Process] = None
_request_max_tokens: int = 400
_server_sched_mode: str = "fastsd"
_validate_chain = False
_FASTSD_PROTOCOLS = {"fastsd", "prefetch_driven"}
_enable_latency_priority: bool = True

# FastAPI 请求等待表
_pending: Dict[str, asyncio.Future] = {}
_pending_first_tokens: Dict[str, asyncio.Future] = {}
_pending_token_streams: Dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = {}
_pending_sessions: Dict[str, str] = {}
_pending_meta: Dict[str, str] = {}
_pending_task_ids: Dict[str, str] = {}
_pending_lock = threading.Lock()
# Admission gate shared with /exit.  Closing admission and publishing the
# worker sentinel happen under the same lock, so an admitted request is always
# published before None and no new request can be published after it.
_admission_closed: bool = False
_exit_sent: bool = False
_prefill_arrivals: Dict[str, dict] = {}
_prefill_timing_updates: Dict[str, dict] = {}
_cloud_time_lock = threading.Lock()
_cloud_total_ms_sum: float = 0.0
_cloud_total_ms_count: int = 0
_idempotency_cache = IdempotencyCache(
    max_entries=int(os.environ.get("FASTSD_IDEMPOTENCY_MAX_ENTRIES", "4096")),
    ttl_s=float(os.environ.get("FASTSD_IDEMPOTENCY_TTL_S", "1800")),
)
_metrics_dir: Optional[str] = None
_draft_work_queue: Optional[DraftWorkQueue] = None
_worker_checkpoint_lock = threading.Lock()


def _persist_failed_worker_checkpoint(proc) -> None:
    exitcode = proc.exitcode
    if not _metrics_dir or exitcode in (None, 0):
        return
    path = os.path.join(_metrics_dir, "scheduler_metrics.json")
    with _worker_checkpoint_lock:
        try:
            try:
                with open(path, encoding="utf-8") as stream:
                    payload = json.load(stream)
            except (FileNotFoundError, ValueError):
                payload = {}
            scheduler = payload.setdefault("fastsd_scheduler", {})
            if scheduler.get("worker_exitcode") == exitcode:
                return
            scheduler.update(metrics_status="partial", worker_exitcode=exitcode)
            scheduler.setdefault("worker_error", f"target worker exited with code {exitcode}")
            replace_json(path, payload)
            _worker_lifecycle("worker_failed", child_pid=proc.pid, exitcode=exitcode)
        except OSError as exc:
            print(f"[FASTSD] failed to preserve worker checkpoint: {exc}", file=sys.stderr)


def _worker_lifecycle(event: str, **fields) -> None:
    """Persist target-worker lifecycle events for round-level diagnosis."""

    if not _metrics_dir:
        return
    try:
        os.makedirs(_metrics_dir, exist_ok=True)
        path = os.path.join(_metrics_dir, "worker_lifecycle.jsonl")
        payload = {
            "event": event,
            "time_epoch_s": time.time(),
            "pid": os.getpid(),
            **fields,
        }
        with open(path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, ensure_ascii=True) + "\n")
    except OSError:
        # Lifecycle diagnostics must never take down the HTTP service.
        pass


def _mark_worker_ready(args, mode: str) -> None:
    """Mark readiness only after the target model has finished loading."""

    lifecycle_dir = getattr(args, "exp_name", None)
    if not lifecycle_dir:
        return
    try:
        os.makedirs(lifecycle_dir, exist_ok=True)
        with open(os.path.join(lifecycle_dir, "worker_ready"), "w", encoding="utf-8") as stream:
            stream.write(str(os.getpid()))
        with open(os.path.join(lifecycle_dir, "worker_lifecycle.jsonl"), "a", encoding="utf-8") as stream:
            stream.write(json.dumps({"event": "worker_ready", "time_epoch_s": time.time(),
                                     "pid": os.getpid(), "mode": mode}) + "\n")
    except OSError:
        pass


def _persist_idempotency_metrics():
    if _metrics_dir:
        os.makedirs(_metrics_dir, exist_ok=True)
        path = os.path.join(_metrics_dir, "idempotency_metrics.json")
        temporary = path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as stream:
            json.dump(_idempotency_cache.stats(), stream, indent=2)
        os.replace(temporary, path)


def idempotent(route):
    """Replay the entire HTTP result before touching session or timing state."""
    def decorate(handler):
        @wraps(handler)
        async def wrapped(req=None):
            if req is None or (req.request_id is None and req.request_seq is None):
                # Older clients retain their original, non-retry protocol.
                return await handler() if req is None else await handler(req)
            if not req.request_id or req.request_seq is None:
                raise HTTPException(status_code=422, detail="request_id and request_seq are required together")
            key = ("POST", route, req.session_id, getattr(req, "task_id", ""), req.request_seq)
            expected = json.dumps(key, ensure_ascii=False, separators=(",", ":"))
            if req.request_id != expected:
                raise HTTPException(status_code=422, detail="request_id does not match method/route/session/task/sequence")
            payload = req.model_dump() if hasattr(req, "model_dump") else req.dict()
            fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True,
                ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
            try:
                result, replayed = await _idempotency_cache.execute(
                    key, fingerprint, lambda: handler(req))
            except IdempotencyConflict as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            if isinstance(result, dict):
                result = {**result, "request_id": req.request_id, "replayed": replayed}
            return result
        return wrapped
    return decorate


def _finite_nonnegative(value: float, field: str) -> float:
    """Validate a duration without hiding invalid telemetry as zero."""

    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise HTTPException(status_code=422, detail=f"{field} must be finite and non-negative") from exc
    if not number == number or number in (float("inf"), float("-inf")) or number < 0.0:
        raise HTTPException(status_code=422, detail=f"{field} must be finite and non-negative")
    return number


def _compute_upload_timing(edge_send_time_ns: int, clock_offset_ns: int,
                           cloud_receive_time_ns: int, clock_uncertainty_ns: int = 0) -> dict:
    from src.clock_bounds import duration_bounds
    edge_send = int(edge_send_time_ns)
    if edge_send <= 0:
        raise HTTPException(status_code=422, detail="edge_send_time_ns must be positive")
    raw = int(cloud_receive_time_ns) - edge_send - int(clock_offset_ns)
    try:
        return duration_bounds(raw, int(clock_uncertainty_ns))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={
            "code": "negative_synchronized_upload_duration",
            "message": str(exc), "duration_ns": raw,
            "clock_offset_ns": int(clock_offset_ns),
            "clock_uncertainty_ns": int(clock_uncertainty_ns),
            "edge_send_time_ns": edge_send,
            "cloud_receive_time_ns": int(cloud_receive_time_ns)}) from exc



def _compute_upload_seconds(edge_send_time_ns: int, clock_offset_ns: int,
                            cloud_receive_time_ns: int, clock_uncertainty_ns: int = 0) -> float:
    return _compute_upload_timing(edge_send_time_ns, clock_offset_ns,
        cloud_receive_time_ns, clock_uncertainty_ns)["scheduler_seconds"]


def _get_avg_cloud_total_ms() -> float:
    with _cloud_time_lock:
        if _cloud_total_ms_count <= 0:
            return 0.0
        return _cloud_total_ms_sum / float(_cloud_total_ms_count)


def _record_cloud_total_ms(value_ms: float) -> None:
    global _cloud_total_ms_sum, _cloud_total_ms_count
    with _cloud_time_lock:
        _cloud_total_ms_sum += max(0.0, float(value_ms))
        _cloud_total_ms_count += 1


class RequestIdentity(BaseModel):
    request_id: Optional[str] = None
    request_seq: Optional[int] = Field(default=None, ge=1)


class SessionInitRequest(RequestIdentity):
    session_id: str = ""
    task_id: str = ""


class SessionReleaseRequest(RequestIdentity):
    session_id: str
    task_id: str = ""


class PrefillRequest(RequestIdentity):
    session_id: str
    task_id: str
    draft_output: list[int]
    prefix_len: int
    lag: float
    current_time: float
    local_prefill_s: Optional[float] = None
    local_decode_per_token_s: Optional[float] = None
    prompt_len: Optional[int] = None
    gamma: int = 0
    prefill_gamma: int = 0
    timing_required: bool = False
    timing_priority: bool = False
    edge_send_time_ns: int = 0
    clock_offset_ns: int = 0
    clock_uncertainty_ns: int = Field(default=0, ge=0, le=500_000_000)


class PrefillArrivalRequest(RequestIdentity):
    session_id: str
    task_id: str
    edge_send_time_ns: int = 0
    clock_offset_ns: int = 0
    clock_uncertainty_ns: int = Field(default=0, ge=0, le=500_000_000)


class PrefillTimingRequest(RequestIdentity):
    session_id: str
    task_id: str
    gamma: int
    local_prefill_s: Optional[float] = None
    local_prefill_ms: Optional[float] = None
    local_decode_per_token_s: Optional[float] = None
    local_decode_per_token_ms: Optional[float] = None
    # Formula-name aliases accepted for replaying timing traces.
    T_i_p: Optional[float] = None
    T_i_d: Optional[float] = None
    T_i_push: Optional[float] = None
    edge_send_time_ns: int
    clock_offset_ns: int = 0
    clock_uncertainty_ns: int = Field(default=0, ge=0, le=500_000_000)


class PrefillCancelRequest(RequestIdentity):
    session_id: str
    task_id: str


class VerifyRequest(RequestIdentity):
    session_id: str
    task_id: str
    draft_output: list[int]
    prefix_len: int
    lag: float
    current_time: float
    gamma: int = 0
    transport_rtt: float = 0.0
    tail_only: bool = False
    has_bridge_token: bool = False
    timing_priority: bool = False
    fresh_decode_tokens: Optional[int] = Field(default=None, ge=0)
    draft_timing_valid: Optional[bool] = None
    local_decode_per_token_s: Optional[float] = None
    local_decode_per_token_ms: Optional[float] = None
    T_i_d: Optional[float] = None
    T_i_pull: Optional[float] = None
    last_pull_s: Optional[float] = None
    pull_s: Optional[float] = None
    verify_method: str = "rejection"
    sampling_seed: int = 0
    draft_prob_block: Optional[str] = None
    edge_send_time_ns: int = 0
    clock_offset_ns: int = 0
    clock_uncertainty_ns: int = Field(default=0, ge=0, le=500_000_000)


class ValidateRequest(VerifyRequest):
    local_prefill_s: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    prompt: Optional[list[int]] = None  # first round only
    tail_only: bool = True
    has_bridge_token: bool = True


class GenerateRequest(RequestIdentity):
    """Target-only autoregressive request; deliberately has no draft fields."""

    session_id: str = ""
    task_id: str
    prompt: str
    max_tokens: int = Field(default=400, ge=1)
    stream_tokens: bool = False


class CloudTargetWorker(Decoding):
    """
    云端 target 侧服务：
    仅复用 Decoding 中的 run_target_process_batching。
    """

    def __init__(self, args):
        super().__init__(args, service_worker=True)

    def load_data(self):
        return

    def preprocess(self, input_text: str) -> str:
        return input_text

    def postprocess(self, input_text: str, output_text: str) -> str:
        return output_text

    def eval(self):
        # 云端 worker 不通过 Decoding.eval 驱动，这里仅满足抽象基类要求。
        return


class _ResponseQueueProxy:
    def __init__(self, shared_queue: mp.Queue, request_id: str) -> None:
        self.shared_queue = shared_queue
        self.request_id = request_id

    def put(self, payload: dict) -> None:
        self.shared_queue.put({"request_id": self.request_id, "payload": payload})


class _ResponseQueuesProxy:
    def __init__(self, shared_queue: mp.Queue) -> None:
        self.shared_queue = shared_queue

    def __getitem__(self, request_id: str) -> _ResponseQueueProxy:
        return _ResponseQueueProxy(self.shared_queue, request_id)


def _worker_entry(args, req_q: mp.Queue, resp_q: mp.Queue) -> None:
    """
    Worker 进程入口（必须是模块级函数，便于 spawn 模式 pickle）。
    """
    mode = os.environ.get("FASTSD_TARGET_MODE", "speculative").lower()
    cuda_tp = _uses_process_tp(args)
    worker = None
    try:
        # The controller owns worker shutdown through the queue sentinel.  A
        # terminal SIGINT delivered to the parent must not make the AR child
        # disappear first and turn in-flight edge requests into HTTP 503s.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        # This file is written by the child as well as the parent.  It makes a
        # premature AR worker exit distinguishable from an edge-side 503.
        lifecycle_dir = getattr(args, "exp_name", None)
        if lifecycle_dir:
            os.makedirs(lifecycle_dir, exist_ok=True)
            replace_json(os.path.join(lifecycle_dir, "scheduler_metrics.json"), {
                "fastsd_scheduler": {"metrics_status": "starting", "target_mode": mode},
            })
            with open(os.path.join(lifecycle_dir, "worker_lifecycle.jsonl"), "a", encoding="utf-8") as stream:
                stream.write(json.dumps({"event": "worker_start", "time_epoch_s": time.time(),
                                         "pid": os.getpid(), "mode": mode}) + "\n")
        worker = CloudTargetWorker(args)
        if mode == "ar":
            worker.load_service_tokenizer()
        else:
            worker.load_tokenizer()
        worker._service_ready_callback = lambda: _mark_worker_ready(args, mode)
        response_queues = _ResponseQueuesProxy(resp_q)
        if mode == "ar":
            worker.run_target_process_autoregressive(worker.tokenizer, req_q, response_queues)
        else:
            worker.run_target_process_batching(worker.tokenizer, req_q, response_queues)
        if cuda_tp:
            peers = worker._cuda_tp.finish()
            scheduler = worker.last_generation_metrics["fastsd_scheduler"]
            target_tp = scheduler["target_tp"]
            target_tp["startup_collective"] = worker._cuda_tp.startup_collective
            target_tp["rank0_forwards"] = worker._cuda_tp.forwards
            target_tp["worker_ranks"] = peers
            for peer in peers:
                target_tp["max_memory"][str(peer["rank"])] = {
                    key: peer[key] for key in ("max_memory_allocated", "max_memory_reserved")
                }
            target_tp["kv_transfer_trace_rank"] = 0
            torch.distributed.destroy_process_group()
            worker.persist_target_metrics("complete")
    except BaseException as exc:
        if worker is not None:
            worker.persist_target_metrics("partial", error=exc)
        lifecycle_dir = getattr(args, "exp_name", None)
        if lifecycle_dir:
            try:
                if worker is None:
                    replace_json(os.path.join(lifecycle_dir, "scheduler_metrics.json"), {
                        "fastsd_scheduler": {"metrics_status": "partial", "target_mode": mode,
                                             "worker_error": f"{type(exc).__name__}: {exc}"},
                    })
                os.makedirs(lifecycle_dir, exist_ok=True)
                with open(os.path.join(lifecycle_dir, "worker_lifecycle.jsonl"), "a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"event": "worker_error", "time_epoch_s": time.time(),
                                             "pid": os.getpid(), "mode": mode,
                                             "error": f"{type(exc).__name__}: {exc}"}) + "\n")
            except OSError:
                pass
        raise
    finally:
        if cuda_tp and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        lifecycle_dir = getattr(args, "exp_name", None)
        if lifecycle_dir:
            try:
                with open(os.path.join(lifecycle_dir, "worker_lifecycle.jsonl"), "a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"event": "worker_exit", "time_epoch_s": time.time(),
                                             "pid": os.getpid(), "mode": mode}) + "\n")
            except OSError:
                pass


def _start_worker(args, req_q: mp.Queue, resp_q: mp.Queue) -> mp.Process:
    """
    启动 Worker 进程，内部使用 Decoding.run_target_process_batching。
    """
    ctx = mp.get_context("spawn")
    # The parent owns shutdown through /exit.  A daemon worker can be torn
    # down as a side effect of an unrelated parent shutdown and leave edges
    # observing a cascade of 503 responses before the round is drained.
    proc = ctx.Process(target=_worker_entry, args=(args, req_q, resp_q), daemon=False)
    proc.start()
    _worker_lifecycle("worker_spawn", child_pid=proc.pid, mode=os.environ.get("FASTSD_TARGET_MODE", "speculative"))
    return proc


def _dispatch_worker_result(message: dict) -> None:
    response_key = message.get("request_id")
    payload = message.get("payload", {})
    with _pending_lock:
        if payload.get("event") == "ar_token":
            stream = _pending_token_streams.get(response_key)
            if stream is not None:
                loop, token_queue = stream
                loop.call_soon_threadsafe(token_queue.put_nowait, payload)
            return
        if payload.get("event") == "ar_first_token":
            future = _pending_first_tokens.pop(response_key, None)
        else:
            future = _pending.get(response_key)
            session_id = _pending_meta.get(response_key)
            _drop_pending_locked(response_key, session_id)
    if future is not None and not future.done():
        def deliver():
            if not future.done():
                future.set_result(payload)

        future.get_loop().call_soon_threadsafe(deliver)


def _start_result_dispatcher(loop: asyncio.AbstractEventLoop) -> None:
    """
    后台线程：
    从 response_queue 中取结果，唤醒对应的 HTTP 请求 Future。
    """
    def _run():
        checkpoint_saved = False
        while True:
            if response_queue is None:
                time.sleep(0.01)
                continue
            try:
                msg = response_queue.get(timeout=0.5)
            except py_queue.Empty:
                # A dead worker must not leave HTTP callers awaiting a
                # Future forever.  The next request will receive a 503 from
                # ``_enqueue_and_wait`` as well.
                if worker_proc is not None and not worker_proc.is_alive():
                    if not checkpoint_saved:
                        _persist_failed_worker_checkpoint(worker_proc)
                        checkpoint_saved = True
                    with _pending_lock:
                        pending = list(_pending.values())
                        _pending.clear()
                        _pending_first_tokens.clear()
                        _pending_token_streams.clear()
                        _pending_meta.clear()
                        _pending_sessions.clear()
                        _pending_task_ids.clear()
                        _prefill_arrivals.clear()
                        _prefill_timing_updates.clear()
                    for fut in pending:
                        if not fut.done():
                            loop.call_soon_threadsafe(
                                fut.set_exception,
                                RuntimeError("target worker exited before returning a response"),
                            )
                continue
            _dispatch_worker_result(msg)

    t = threading.Thread(target=_run, daemon=True)
    t.start()


@app.on_event("startup")
def startup_event() -> None:
    """
    FastAPI 启动时启动结果分发线程。
    队列与 Worker 由 main 初始化。
    """
    loop = asyncio.get_event_loop()
    _start_result_dispatcher(loop)


@app.get("/health")
def health() -> dict:
    with _pending_lock:
        draining = _admission_closed
    worker_alive = bool(worker_proc is not None and worker_proc.is_alive())
    if worker_proc is not None and not worker_alive:
        _persist_failed_worker_checkpoint(worker_proc)
    worker_ready = bool(
        worker_alive
        and (_metrics_dir is None or os.path.exists(os.path.join(_metrics_dir, "worker_ready")))
    )
    if request_queue is None:
        status = "not_initialized"
    elif draining:
        # The worker may stay alive for a while to drain accepted work.
        status = "draining"
    elif not worker_alive:
        status = "failed"
    elif not worker_ready:
        status = "starting"
    else:
        status = "ok"
    return {
        "status": status,
        "draining": draining,
        "worker_alive": worker_alive,
        "worker_pid": getattr(worker_proc, "pid", None) if worker_proc is not None else None,
        "worker_exitcode": (
            getattr(worker_proc, "exitcode", None)
            if worker_proc is not None and not worker_proc.is_alive()
            else None
        ),
        "model_ready": worker_ready,
        "validate_chain": _validate_chain,
        "server_sched_mode": _server_sched_mode,
        "worker_ready": worker_ready,
        "target_mode": os.environ.get("FASTSD_TARGET_MODE", "speculative"),
        "target_tp_size": int(os.environ.get("TARGET_TP_SIZE", "1")),
        "target_tp_gpus": os.environ.get("TARGET_TP_GPUS", ""),
        "idempotency": _idempotency_cache.stats(),
    }


@app.get("/clock/sync")
def clock_sync() -> dict:
    """Return an epoch timestamp for the Edge NTP-style clock calibration."""

    return {"cloud_time_ns": time.time_ns()}


class DraftClaimRequest(BaseModel):
    run_id: str
    node: str
    proc_id: int
    claim_seq: int


@app.post("/draft-work/claim")
async def claim_draft_work(request: DraftClaimRequest) -> dict:
    if _draft_work_queue is None:
        raise HTTPException(status_code=404, detail="draft work queue is disabled")
    deadline = time.monotonic() + 10
    while not _admission_closed:
        try:
            result = _draft_work_queue.claim(request.run_id, request.node, request.proc_id, request.claim_seq)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        remaining = deadline - time.monotonic()
        if result["status"] != "wait" or remaining <= 0:
            return result
        # Wait asynchronously so idle drafts do not occupy inference threads.
        await asyncio.sleep(min(result["retry_after_s"], remaining))
    return {"status": "done"}


@app.post("/session/init")
@idempotent("/session/init")
async def session_init(req: Optional[SessionInitRequest] = None) -> dict:
    """
    返回新的 session_id（UUID）。
    """
    print("Initializing new session...")
    return {"session_id": uuid.uuid4().hex}


def _drop_pending_locked(response_key: str, req_id: str | None) -> None:
    """Remove one request registration; caller holds ``_pending_lock``."""

    _pending.pop(response_key, None)
    _pending_first_tokens.pop(response_key, None)
    _pending_token_streams.pop(response_key, None)
    _pending_meta.pop(response_key, None)
    if req_id is None:
        return
    _pending_task_ids.pop(req_id, None)
    if _pending_sessions.get(req_id) == response_key:
        _pending_sessions.pop(req_id, None)


def _release_abandoned_session(req_id):
    # Caller holds admission lock, so release cannot be published after exit.
    _prefill_arrivals.pop(req_id, None)
    _prefill_timing_updates.pop(req_id, None)
    if request_queue is not None and not _admission_closed:
        request_queue.put({"control_type": "session_release", "proc_id": req_id})


@app.post("/session/release")
@idempotent("/session/release")
async def session_release(req: SessionReleaseRequest) -> dict:
    result = await _enqueue_and_wait({"control_type": "session_release"}, req.session_id)
    _prefill_arrivals.pop(req.session_id, None)
    _prefill_timing_updates.pop(req.session_id, None)
    return {"session_id": req.session_id, **result}


def _ar_request(req: GenerateRequest) -> dict:
    if os.environ.get("FASTSD_TARGET_MODE", "speculative").lower() != "ar":
        raise HTTPException(status_code=404, detail="target-only AR mode is disabled")
    if not req.prompt:
        raise HTTPException(status_code=422, detail="prompt must not be empty")
    return {
        "task_type": "ar",
        "prompt": req.prompt,
        "max_tokens": int(req.max_tokens),
        "task_id": req.task_id,
    }


@app.post("/generate")
@idempotent("/generate")
async def generate(req: GenerateRequest) -> dict:
    """Direct target-only AR generation endpoint."""
    result = await _enqueue_and_wait(_ar_request(req), req.session_id or req.task_id)
    return {"task_id": req.task_id, **result}


@app.post("/generate/stream")
async def generate_stream(req: GenerateRequest) -> StreamingResponse:
    request = _ar_request(req)

    async def all_token_events():
        tokens = asyncio.Queue()
        completion = asyncio.create_task(_enqueue_and_wait(
            request, req.session_id or req.task_id, token_stream=tokens))
        completion.add_done_callback(lambda _: tokens.put_nowait(None))
        try:
            while (event := await tokens.get()) is not None:
                yield json.dumps(event) + "\n"
            result = await completion
        except HTTPException as exc:
            result = {"status": "error", "success": False, "error": exc.detail}
        finally:
            if not completion.done():
                completion.cancel()
                await asyncio.gather(completion, return_exceptions=True)
        yield json.dumps({"event": "done", "result": result}) + "\n"

    async def events():
        first_token = asyncio.get_running_loop().create_future()
        completion = asyncio.create_task(_enqueue_and_wait(
            request, req.session_id or req.task_id, first_token=first_token))
        try:
            await asyncio.wait((first_token, completion), return_when=asyncio.FIRST_COMPLETED)
            if first_token.done():
                yield json.dumps(first_token.result()) + "\n"
            result = await completion
        except HTTPException as exc:
            result = {"status": "error", "success": False, "error": exc.detail}
        finally:
            first_token.cancel()
            if not completion.done():
                completion.cancel()
                await asyncio.gather(completion, return_exceptions=True)
        yield json.dumps({"event": "done", "result": result}) + "\n"

    return StreamingResponse(all_token_events() if req.stream_tokens else events(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-transform", "X-Accel-Buffering": "no"})


async def _enqueue_and_wait(request_dict: dict, req_id: str, *, first_token=None, token_stream=None) -> dict:
    if request_queue is None:
        return {"error": "queues_not_initialized"}
    if worker_proc is not None and not worker_proc.is_alive():
        raise HTTPException(status_code=503, detail="target worker is not alive")

    loop = asyncio.get_running_loop()
    fut = loop.create_future()
    response_key = uuid.uuid4().hex
    request_dict["response_key"] = response_key
    request_dict["proc_id"] = req_id
    # Admission check, pending registration and publication are one ordered
    # critical section.  /exit closes admission and publishes None under the
    # same lock, so:
    #   * exit first  -> this request gets 503 and is never queued;
    #   * request first -> it is queued before None and will be drained.
    with _pending_lock:
        if _admission_closed:
            raise HTTPException(
                status_code=503, detail="target worker is shutting down"
            )
        if req_id in _pending_sessions:
            if request_dict.get("control_type") != "session_release":
                raise HTTPException(status_code=409, detail="session already has an in-flight request")
            old_key = _pending_sessions[req_id]
            old_future = _pending.get(old_key)
            _drop_pending_locked(old_key, req_id)
            if old_future is not None and not old_future.done():
                old_future.set_result({"error": "session released"})
        _pending[response_key] = fut
        if first_token is not None:
            _pending_first_tokens[response_key] = first_token
            request_dict["stream_first_token"] = True
        if token_stream is not None:
            _pending_token_streams[response_key] = (loop, token_stream)
            request_dict["stream_tokens"] = True
        _pending_sessions[req_id] = response_key
        _pending_meta[response_key] = req_id
        _pending_task_ids[req_id] = str(request_dict.get("task_id", ""))
        try:
            request_dict["_diag_http_queue_mono_ns"] = time.monotonic_ns()
            enqueued_epoch_ns = time.time_ns()
            DIAG.emit("http_enqueue", **diag_req(request_dict))
            if request_dict.get("task_type") == "ar":
                request_dict["_ar_enqueued_monotonic_ns"] = time.monotonic_ns()
            request_queue.put(request_dict)
        except BaseException as exc:
            _drop_pending_locked(response_key, req_id)
            raise HTTPException(
                status_code=503,
                detail=f"failed to enqueue target request: {exc}",
            ) from exc

    try:
        timeout_name = "AR_REQUEST_TIMEOUT_S" if request_dict.get("task_type") == "ar" else "FASTSD_REQUEST_TIMEOUT_S"
        timeout = float(os.environ.get(timeout_name, "86400"))
        response = await asyncio.wait_for(fut, timeout=timeout if timeout > 0 else None)
        if request_dict.get("task_type") in {"prefill", "verify", "ar"}:
            queue_wait_ms = response.get("target_queue_wait_ms", response.get("queue_wait_ms"))
            response["cloud_enqueue_time_ns"] = enqueued_epoch_ns
            response["cloud_send_time_ns"] = time.time_ns()
            if queue_wait_ms is not None:
                response["target_queue_wait_ms"] = queue_wait_ms
                response["target_service_ms"] = max(0.0, (time.monotonic_ns() -
                    request_dict["_diag_http_queue_mono_ns"]) / 1e6 - queue_wait_ms)
        DIAG.emit("http_result_ready", **diag_req(request_dict))
        return response
    except asyncio.TimeoutError as exc:
        with _pending_lock:
            _drop_pending_locked(response_key, req_id)
            if request_dict.get("task_type") != "ar":
                _release_abandoned_session(req_id)
        raise HTTPException(status_code=504, detail="target request timed out; session released") from exc
    except BaseException:
        with _pending_lock:
            _drop_pending_locked(response_key, req_id)
            if request_dict.get("task_type") != "ar":
                _release_abandoned_session(req_id)
        raise


@app.post("/prefill/arrival")
@idempotent("/prefill/arrival")
async def prefill_arrival(req: PrefillArrivalRequest) -> dict:
    """Record a Prefill arrival without sending work to the target worker.

    The target worker must not see a Prefill until the Edge uploads its first
    local draft round.  The monotonic timestamp is kept in the cloud process
    and copied into the later token upload so scheduler wait time starts here,
    rather than when the upload reaches the worker.
    """

    if _validate_chain:
        raise HTTPException(status_code=409, detail="use /validate instead of separate Prefill")
    if request_queue is None:
        return {"error": "queues_not_initialized"}

    cloud_arrival_time_ns = time.time_ns()
    cloud_arrival_monotonic_s = time.monotonic()
    with _pending_lock:
        pending_response = _pending_sessions.get(req.session_id)
        if pending_response is not None:
            raise HTTPException(status_code=409, detail="session has an in-flight request")
        previous = _prefill_arrivals.get(req.session_id)
        if previous is not None:
            if previous.get("task_id") != str(req.task_id):
                raise HTTPException(status_code=409, detail="session already has a different Prefill arrival")
            return {
                "session_id": req.session_id,
                "task_id": req.task_id,
                "status": "arrival_recorded",
                "cloud_arrival_time_ns": int(previous["cloud_arrival_time_ns"]),
            }
        _prefill_arrivals[req.session_id] = {
            "task_id": str(req.task_id),
            "cloud_arrival_time_ns": int(cloud_arrival_time_ns),
            "cloud_arrival_monotonic_s": float(cloud_arrival_monotonic_s),
        }
    return {
        "session_id": req.session_id,
        "task_id": req.task_id,
        "status": "arrival_recorded",
        "cloud_arrival_time_ns": int(cloud_arrival_time_ns),
    }


@app.post("/prefill")
@idempotent("/prefill")
async def prefill(req: PrefillRequest) -> dict:
    if _validate_chain:
        raise HTTPException(status_code=409, detail="use /validate instead of separate Prefill")
    if request_queue is None:
        return {"error": "queues_not_initialized"}

    req_id = req.session_id
    with _pending_lock:
        arrival = dict(_prefill_arrivals.get(req_id) or {})
    if arrival and arrival.get("task_id") != str(req.task_id):
        raise HTTPException(status_code=409, detail="Prefill task_id does not match recorded arrival")
    arrival_recorded = bool(arrival)
    timing_required = bool(req.timing_required) and not arrival_recorded

    request_dict = {
        "request_id": req.request_id,
        "request_seq": req.request_seq,
        "task_id": req.task_id,
        # Keep multiprocessing.Queue payloads tensor-free.  Passing a torch
        # storage through the queue uses the resource_sharer FD channel and
        # eventually fails in long experiments with "received 0 items of
        # ancdata".  The target worker tensorizes this plain list on ingress.
        "draft_output": [int(token) for token in req.draft_output],
        "prefix_len": req.prefix_len,
        "prompt_len": int(req.prompt_len or req.prefix_len),
        "proc_id": req_id,
        "lag": req.lag,
        "current_time": req.current_time,
        "prefill_gamma": int(req.prefill_gamma or req.gamma or 0),
        "timing_required": timing_required,
        "timing_priority": bool(req.timing_priority),
        "local_prefill_s": req.local_prefill_s,
        "local_decode_per_token_s": req.local_decode_per_token_s,
        # Arrival-gated requests are executable only after this token upload;
        # legacy timing-gated requests retain the old control-message path.
        "timing_ready": not timing_required,
        "edge_send_time_ns": int(req.edge_send_time_ns or 0),
        "clock_offset_ns": int(req.clock_offset_ns or 0),
        "task_type": "prefill",
    }
    if arrival_recorded:
        request_dict.update(
            {
                "arrival_time_ns": int(arrival["cloud_arrival_time_ns"]),
                "arrival_monotonic_s": float(arrival["cloud_arrival_monotonic_s"]),
                "cloud_arrival_time_ns": int(arrival["cloud_arrival_time_ns"]),
                "cloud_arrival_monotonic_s": float(arrival["cloud_arrival_monotonic_s"]),
                "arrival_recorded": True,
            }
        )
    try:
        request_dict = canonicalize_request(
            request_dict,
            max_tokens=_request_max_tokens,
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if request_dict.get("timing_required") and (
        _server_sched_mode not in _FASTSD_PROTOCOLS or not _enable_latency_priority
    ):
        raise HTTPException(status_code=422, detail="timing-aware Prefill is FastSD-only")
    try:
        resp = await _enqueue_and_wait(request_dict, req_id)
    except BaseException:
        # Release request-scoped timing/arrival state when the long poll fails.
        _prefill_timing_updates.pop(req_id, None)
        if arrival_recorded:
            with _pending_lock:
                _prefill_arrivals.pop(req_id, None)
        raise
    if "error" in resp:
        _prefill_timing_updates.pop(req_id, None)
        if arrival_recorded:
            with _pending_lock:
                _prefill_arrivals.pop(req_id, None)
        raise HTTPException(status_code=422, detail=str(resp["error"]))
    if "status" in resp:
        out = {"session_id": req_id, "status": resp["status"]}
    else:
        out = {"session_id": req_id, "status": "prefill_ok"}
    for metric in ("forward_gpu_ms", "batch_start_delay_ms", "target_queue_wait_ms", "target_service_ms",
                   "cloud_enqueue_time_ns"):
        if metric in resp:
            out[metric] = resp[metric]
    out.update(io_stall_fields(resp, allow_unmarked=True))
    timing = _prefill_timing_updates.pop(req_id, {})
    if arrival_recorded:
        with _pending_lock:
            _prefill_arrivals.pop(req_id, None)
    out["cloud_send_time_ns"] = time.time_ns()
    DIAG.emit("http_response_send", task_id=req.task_id, session_id=req.session_id, cloud_send_time_ns=out["cloud_send_time_ns"])
    if arrival_recorded:
        out["cloud_arrival_time_ns"] = int(arrival["cloud_arrival_time_ns"])
    if "push_s" in timing:
        out["push_s"] = float(timing["push_s"])
    out["timing_ready"] = True
    return out


@app.post("/prefill/timing")
@idempotent("/prefill/timing")
async def prefill_timing(req: PrefillTimingRequest) -> dict:
    """Legacy timing-control endpoint kept for older clients.

    This endpoint intentionally uses a separate HTTP connection/session on the
    Edge.  The arrival-plus-token-upload FastSD path does not call it; it only
    sends a control message for older timing-gated requests.
    """

    if request_queue is None:
        return {"error": "queues_not_initialized"}
    if _server_sched_mode not in _FASTSD_PROTOCOLS or not _enable_latency_priority:
        raise HTTPException(status_code=422, detail="/prefill/timing is FastSD-only")
    local_prefill_s = req.local_prefill_s
    if local_prefill_s is None and req.T_i_p is not None:
        local_prefill_s = req.T_i_p
    if local_prefill_s is None and req.local_prefill_ms is not None:
        local_prefill_s = float(req.local_prefill_ms) / 1000.0
    local_decode_s = req.local_decode_per_token_s
    if local_decode_s is None and req.T_i_d is not None:
        local_decode_s = req.T_i_d
    if local_decode_s is None and req.local_decode_per_token_ms is not None:
        local_decode_s = float(req.local_decode_per_token_ms) / 1000.0
    if local_prefill_s is None or local_decode_s is None:
        raise HTTPException(status_code=422, detail="timing update requires local Prefill and Decode durations")
    local_prefill_s = _finite_nonnegative(local_prefill_s, "local_prefill_s")
    local_decode_s = _finite_nonnegative(local_decode_s, "local_decode_per_token_s")
    if int(req.gamma) <= 0 or int(req.gamma) > _request_max_tokens:
        raise HTTPException(status_code=422, detail="gamma must be positive and within max_tokens")

    with _pending_lock:
        response_key = _pending_sessions.get(req.session_id)
        pending_task = _pending_task_ids.get(req.session_id)
    if response_key is None:
        raise HTTPException(status_code=409, detail="no in-flight Prefill for session")
    if pending_task is not None and pending_task != str(req.task_id):
        raise HTTPException(status_code=409, detail="timing task_id does not match Prefill")

    cloud_receive_time_ns = time.time_ns()
    push_s = _compute_upload_seconds(
        req.edge_send_time_ns,
        req.clock_offset_ns,
        cloud_receive_time_ns,
        req.clock_uncertainty_ns,
    )
    update = {
        "control_type": "prefill_timing",
        "task_type": "prefill_timing",
        "proc_id": req.session_id,
        "task_id": req.task_id,
        "response_key": response_key,
        "local_prefill_s": local_prefill_s,
        "local_decode_per_token_s": local_decode_s,
        "prefill_gamma": int(req.gamma),
        "m_i": int(req.gamma),
        "push_s": push_s,
        "T_i_p": local_prefill_s,
        "T_i_d": local_decode_s,
        "T_i_push": push_s,
        "timing_ready": True,
        "timing_cloud_receive_time_ns": cloud_receive_time_ns,
    }
    previous = _prefill_timing_updates.get(req.session_id)
    if previous is not None:
        comparable = (previous.get("local_prefill_s"), previous.get("local_decode_per_token_s"), previous.get("m_i"))
        current = (update["local_prefill_s"], update["local_decode_per_token_s"], update["m_i"])
        if comparable != current:
            raise HTTPException(status_code=409, detail="conflicting duplicate Prefill timing update")
        return {"session_id": req.session_id, "status": "timing_ready", "push_s": previous["push_s"]}
    _prefill_timing_updates[req.session_id] = update
    try:
        request_queue.put(update)
    except BaseException:
        _prefill_timing_updates.pop(req.session_id, None)
        raise
    return {"session_id": req.session_id, "status": "timing_ready", "push_s": push_s}


@app.post("/prefill/cancel")
@idempotent("/prefill/cancel")
async def prefill_cancel(req: PrefillCancelRequest) -> dict:
    """Cancel a timing-gated Prefill whose Edge draft failed or timed out.

    The Edge cannot join its HTTP executor while the original Prefill long poll
    is waiting for ``prefill_timing``.  Removing the pending future and
    completing it with an error lets that request unwind, while the worker
    receives a matching control message and discards a queued WorkItem (or
    remembers the cancellation if ingress has not happened yet).
    """

    if request_queue is None:
        return {"error": "queues_not_initialized"}
    with _pending_lock:
        response_key = _pending_sessions.get(req.session_id)
        pending_task = _pending_task_ids.get(req.session_id)
        fut = _pending.get(response_key) if response_key is not None else None
        arrival = _prefill_arrivals.get(req.session_id)
        if response_key is None and arrival is None:
            raise HTTPException(status_code=409, detail="no in-flight Prefill for session")
        if pending_task is not None and pending_task != str(req.task_id):
            raise HTTPException(status_code=409, detail="cancel task_id does not match Prefill")
        if arrival is not None and arrival.get("task_id") != str(req.task_id):
            raise HTTPException(status_code=409, detail="cancel task_id does not match recorded arrival")
        _prefill_arrivals.pop(req.session_id, None)
        if response_key is not None:
            _pending.pop(response_key, None)
            _pending_meta.pop(response_key, None)
            _pending_task_ids.pop(req.session_id, None)
            if _pending_sessions.get(req.session_id) == response_key:
                _pending_sessions.pop(req.session_id, None)
    _prefill_timing_updates.pop(req.session_id, None)
    if fut is not None and not fut.done():
        # A normal result keeps the cancellation as an expected HTTP 422 from
        # /prefill, rather than creating an unobserved Future exception.
        fut.set_result({"error": "prefill cancelled by Edge"})
    if response_key is not None:
        request_queue.put(
            {
                "control_type": "prefill_cancel",
                "task_type": "prefill_cancel",
                "proc_id": req.session_id,
                "task_id": req.task_id,
            }
        )
    return {"session_id": req.session_id, "status": "cancelled"}


@app.post("/verify")
@idempotent("/verify")
async def verify(req: VerifyRequest) -> dict:
    return await _verify(req)


@app.post("/validate")
@idempotent("/validate")
async def validate(req: ValidateRequest) -> dict:
    return await _verify(req)


async def _verify(req: VerifyRequest) -> dict:
    if isinstance(req, ValidateRequest) != _validate_chain:
        raise HTTPException(status_code=409, detail="Edge and Target verification protocols differ")
    api_start = time.monotonic()
    cloud_receive_time_ns = time.time_ns()
    if request_queue is None:
        return {"error": "queues_not_initialized"}

    req_id = req.session_id

    avg_cloud_total_ms = _get_avg_cloud_total_ms()

    request_dict = {
        "request_id": req.request_id,
        "request_seq": req.request_seq,
        "task_id": req.task_id,
        "draft_output": [int(token) for token in req.draft_output],
        "prefix_len": req.prefix_len,
        "proc_id": req_id,
        "lag": req.lag,
        "current_time": req.current_time,
        "gamma": req.gamma,
        "transport_rtt": req.transport_rtt,
        "avg_cloud_total_ms": avg_cloud_total_ms,
        "task_type": "verify",
        "tail_only": req.tail_only,
        "has_bridge_token": req.has_bridge_token,
        "fresh_decode_tokens": req.fresh_decode_tokens,
        "draft_timing_valid": req.draft_timing_valid,
        "local_decode_per_token_s": req.local_decode_per_token_s,
        "local_decode_per_token_ms": req.local_decode_per_token_ms,
        "T_i_d": req.T_i_d,
        "T_i_pull": req.T_i_pull,
        "last_pull_s": req.last_pull_s,
        "pull_s": req.pull_s,
        "verify_method": req.verify_method,
        "sampling_seed": int(req.sampling_seed),
        "draft_prob_block": req.draft_prob_block,
        "edge_send_time_ns": int(req.edge_send_time_ns or 0),
        "clock_offset_ns": int(req.clock_offset_ns or 0),
    }
    if _validate_chain:
        request_dict.update(validate_chain=True, prompt=req.prompt)
        if req.prompt is not None and req.local_prefill_s is not None:
            request_dict["local_prefill_s"] = req.local_prefill_s
    if _server_sched_mode in _FASTSD_PROTOCOLS and req.timing_priority and _enable_latency_priority:
        # FastSD requests must carry an auditable upload timestamp.  Legacy
        # baseline requests keep their historical RTT path untouched.
        if request_dict["edge_send_time_ns"] <= 0:
            raise HTTPException(status_code=422, detail="FastSD Verify requires edge_send_time_ns")
        try:
            push_timing = _compute_upload_timing(
                request_dict["edge_send_time_ns"],
                request_dict["clock_offset_ns"],
                cloud_receive_time_ns,
                req.clock_uncertainty_ns,
            )
            request_dict["push_s"] = push_timing["scheduler_seconds"]
            request_dict["push_timing"] = push_timing
        except HTTPException as exc:
            if (exc.status_code == 422 and isinstance(exc.detail, dict)
                    and exc.detail.get("code") == "negative_synchronized_upload_duration"):
                # No call to _enqueue_and_wait has occurred at this point.
                raise HTTPException(status_code=422, detail={**exc.detail,
                    "code": "negative_upload_pre_enqueue", "route": "/validate" if _validate_chain else "/verify",
                    "enqueued": False}) from exc
            raise
    for field in ("local_decode_per_token_s", "local_decode_per_token_ms", "last_pull_s", "pull_s"):
        if request_dict.get(field) is not None:
            request_dict[field] = _finite_nonnegative(request_dict[field], field)
    try:
        request_dict = canonicalize_request(
            request_dict,
            max_tokens=_request_max_tokens,
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    resp = await _enqueue_and_wait(request_dict, req_id)
    if "error" in resp:
        raise HTTPException(status_code=422, detail=str(resp["error"]))
    accepted = int(resp["accepted"])
    final_token = resp["final_token"]
    final_token_id = int(final_token.item()) if hasattr(final_token, "item") else int(
        final_token
    )

    out = {"session_id": req_id, "accepted": accepted, "final_token": final_token_id}
    if _validate_chain:
        out["cloud_arrival_time_ns"] = cloud_receive_time_ns
    if resp.get("stop_reason") == "eos":
        out["stop_reason"] = "eos"
        _prefill_arrivals.pop(req_id, None)
        _prefill_timing_updates.pop(req_id, None)
    if "verify_ms" in resp:
        out["verify_ms"] = float(resp["verify_ms"])
    if resp.get("verify_gpu_ms") is not None:
        out["verify_gpu_ms"] = float(resp["verify_gpu_ms"])
    for metric in ("forward_gpu_ms", "batch_start_delay_ms", "expected_progress", "target_queue_wait_ms",
                   "target_service_ms", "cloud_enqueue_time_ns"):
        if metric in resp:
            out[metric] = resp[metric]
    out.update(io_stall_fields(resp, allow_unmarked=True))
    if "suggested_gamma" in resp:
        out["suggested_gamma"] = int(resp["suggested_gamma"])
    out["cloud_send_time_ns"] = time.time_ns()
    DIAG.emit("http_response_send", task_id=req.task_id, session_id=req.session_id, cloud_send_time_ns=out["cloud_send_time_ns"])
    if "push_s" in request_dict:
        out["push_s"] = float(request_dict["push_s"])
        out["push_timing"] = request_dict["push_timing"]
    # Cloud-side end-to-end service time for this HTTP verify request.
    out["cloud_total_ms"] = (time.monotonic() - api_start) * 1000.0
    _record_cloud_total_ms(out["cloud_total_ms"])
    return out


@app.post("/exit")
def exit_worker() -> dict:
    global _admission_closed, _exit_sent
    _persist_idempotency_metrics()
    if request_queue is None:
        return {"status": "queues_not_initialized"}
    if worker_proc is not None and not worker_proc.is_alive():
        _persist_failed_worker_checkpoint(worker_proc)
        return {"status": "worker_exited", "worker_exitcode": worker_proc.exitcode}
    with _pending_lock:
        if _exit_sent:
            # Idempotent: exactly one sentinel is ever published.
            return {"status": "already_sent", "draining": True}
        # Close admission before publishing the sentinel, in the same lock
        # used by request admission.  Any request that won the lock earlier
        # is already ahead of None; any later request gets 503.
        _admission_closed = True
        try:
            if _metrics_dir and os.environ.get("FASTSD_WINDOW_ROUND") == "1":
                with open(os.path.join(_metrics_dir, "window-cancel"), "w"):
                    pass
            request_queue.put(None)
        except BaseException as exc:
            _admission_closed = False
            raise HTTPException(
                status_code=503,
                detail=f"failed to signal target shutdown: {exc}",
            ) from exc
        _exit_sent = True
    return {"status": "sent", "draining": True}


def _shutdown_worker_process(drain_timeout=30) -> None:
    """Drain and join the target worker when uvicorn itself is stopping."""

    global _admission_closed, _exit_sent
    proc = worker_proc
    if proc is None:
        return
    if proc.is_alive():
        with _pending_lock:
            if not _exit_sent and request_queue is not None:
                _admission_closed = True
                try:
                    request_queue.put(None)
                    _exit_sent = True
                except BaseException:
                    _admission_closed = False
        proc.join(timeout=drain_timeout)
    if proc.is_alive():
        _worker_lifecycle("worker_force_terminate", child_pid=proc.pid)
        proc.terminate()
        proc.join(timeout=5)
    _persist_failed_worker_checkpoint(proc)
    _worker_lifecycle("worker_joined", child_pid=proc.pid, exitcode=proc.exitcode)


def _uses_process_tp(args):
    device = getattr(args, "target_device", "cuda:0")
    if not device or device == "cuda:0":
        device = os.environ.get("FASTSD_TARGET_DEVICE", "cuda:0")
    return uses_process_tp(int(getattr(args, "target_tp_size", 1)), device)


def _run_tp_peer(args):
    # The owner's trace uses one device clock. Peer counters are gathered
    # into the scheduler metrics separately after the last collective.
    DIAG.enabled = DIAG.active = False
    DIAG.final_dir = None
    try:
        worker = CloudTargetWorker(args)
        worker._load_target_model_for_service(args.target_model, worker._service_target_device())
        worker._cuda_tp.serve(args)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


class _TPHTTPServer(uvicorn.Server):
    async def on_tick(self, counter):
        # The launcher monitors this HTTP process as rank 0. Reflect the
        # compute child's termination in the launcher's exit status.
        if worker_proc.exitcode is not None:
            return True
        return await super().on_tick(counter)


def main() -> None:
    global request_queue, response_queue, worker_proc, _request_max_tokens, _server_sched_mode, _enable_latency_priority, _metrics_dir
    global _draft_work_queue, _validate_chain
    args = parse_arguments()
    _validate_chain = args.validate_chain
    cuda_tp = _uses_process_tp(args)
    if cuda_tp and torchrun_rank(args.target_tp_size) != 0:
        _run_tp_peer(args)
        return
    _metrics_dir = args.exp_name
    manifest = os.environ.get("FASTSD_DRAFT_WORK_MANIFEST")
    if manifest:
        _draft_work_queue = DraftWorkQueue(
            os.environ["FASTSD_FINAL_RUN_ID"], manifest, os.environ["FASTSD_DRAFT_WORK_GATE"],
            os.path.join(_metrics_dir, "draft_claims.csv"),
            list(map(int, os.environ["FASTSD_DRAFT_WORK_SPLIT"].split(","))),
        )
    if _metrics_dir:
        try:
            os.remove(os.path.join(_metrics_dir, "worker_ready"))
        except FileNotFoundError:
            pass
    _request_max_tokens = int(args.max_tokens)
    _server_sched_mode = str(getattr(args, "server_sched_mode", "fastsd"))
    _enable_latency_priority = bool(getattr(args, "enable_latency_priority", False))

    ctx = mp.get_context("spawn")
    request_queue = ctx.Queue()
    response_queue = ctx.Queue()

    worker_proc = _start_worker(args, request_queue, response_queue)

    # Keep the shared-server default loopback-only.  A wider bind requires an
    # explicit CLOUD_SERVICE_HOST override in the run plan/configuration.
    host = os.environ.get("CLOUD_SERVICE_HOST", "127.0.0.1")
    port = int(os.environ.get("CLOUD_SERVICE_PORT", "8001"))
    options = dict(host=host, port=port, workers=1)
    if _validate_chain:
        # CPU drafting can outlast the default 5 s idle connection lifetime.
        # Keep the transport open between rounds, not the in-flight RPC deadline.
        options["timeout_keep_alive"] = 120
    try:
        if cuda_tp:
            _TPHTTPServer(uvicorn.Config(app, **options)).run()
        else:
            uvicorn.run(app, **options)
    finally:
        _shutdown_worker_process(drain_timeout=15 if cuda_tp else 30)
        _persist_idempotency_metrics()
    if cuda_tp and worker_proc.exitcode != 0:
        raise SystemExit(worker_proc.exitcode or 1)


if __name__ == "__main__":
    main()
