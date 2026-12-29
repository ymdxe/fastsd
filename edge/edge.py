import argparse
import concurrent.futures
from contextlib import contextmanager, nullcontext
import glob
import json
import multiprocessing as mp
import os
import re
import signal
import statistics
import sys
import threading
import time
import uuid
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from diagnostic_trace import trace as DIAG, request_meta as diag_req, item_meta as diag_item, queue_rows as diag_queues, backlog as diag_backlog
from typing import Any, Callable, Dict, List

import requests
import torch
from transformers import AutoModelForCausalLM

from src.arrival import poisson_arrival_offsets, replica_request_id, shard_samples, source_sample_id
try:
    from src.arrival import PACED_ARRIVAL_DISTRIBUTIONS, paced_series_offsets
except ImportError:  # lightweight entrypoint tests stub src.arrival
    PACED_ARRIVAL_DISTRIBUTIONS = ("staggered_rr", "staggered_poisson")
    paced_series_offsets = None
from src.engine import Decoding
from src.experiment_gamma import worker_gammas
from src.kvcache import KVCacheModel
from src.metrics import elapsed_ms, request_latency
try:
    from src.common_metrics import evaluate_slo
except ImportError:  # lightweight entrypoint tests stub the src package
    def evaluate_slo(records, *, wallclock_s, thresholds=None):
        del records, wallclock_s, thresholds
        return {}
try:
    from src.speculative_sampling import (
        encode_sparse_block,
        make_generator,
        sparse_block_from_dense,
    )
except ImportError:  # lightweight entrypoint tests stub the src package
    def _missing_sampling_dependency(*_args, **_kwargs):
        raise RuntimeError("src.speculative_sampling is required for rejection mode")

    encode_sparse_block = _missing_sampling_dependency
    make_generator = _missing_sampling_dependency
    sparse_block_from_dense = _missing_sampling_dependency
try:
    from src.runtime import configure_torch_threads, resolve_dtype, synchronize
except ImportError:  # lightweight entrypoint tests may stub old runtime helpers
    from src.runtime import configure_torch_threads, resolve_dtype

    def synchronize(device: Any) -> None:
        del device
from src.experiment_methods import fastsd_method
from src.util import parse_arguments, seed_everything
try:
    from src.progress_control import AheadController
except ImportError:  # entrypoint tests replace the src package with stubs
    AheadController = None
try:
    from src.batched_draft import (
        BatchedDraftEngine,
        BatchedKVCacheProxy,
        partition_proc_ids,
        pin_worker_numa,
    )
except ImportError:  # entrypoint tests replace the src package with stubs
    BatchedDraftEngine = None
    BatchedKVCacheProxy = None
    partition_proc_ids = None
    pin_worker_numa = None


def _verify_with_ready_time(verify_call, **kwargs):
    response, elapsed = verify_call(**kwargs)
    response = dict(response)
    response["_response_ready_monotonic"] = time.monotonic()
    DIAG.emit("verify_ready", task_id=kwargs.get("task_id"), session_id=kwargs.get("session_id"), prefix_len=kwargs.get("prefix_len"), ready_s=response["_response_ready_monotonic"])
    return response, elapsed



def _validate_prefill_response(response: Dict[str, Any]) -> Dict[str, Any]:
    """Validate the state-establishing RPC before a verify can be submitted."""

    if not isinstance(response, dict) or response.get("status") != "prefill_ok":
        raise RuntimeError(f"prefill failed: {response}")
    return response


def _validate_prefill_arrival_response(response: Dict[str, Any]) -> Dict[str, Any]:
    """Validate the lightweight arrival acknowledgement."""

    if not isinstance(response, dict) or response.get("status") != "arrival_recorded":
        raise RuntimeError(f"prefill arrival failed: {response}")
    return response


def _shutdown_executor(executor: concurrent.futures.Executor, *, wait: bool = True) -> None:
    """Shutdown an HTTP executor across Python versions with cancel support."""

    try:
        executor.shutdown(wait=wait, cancel_futures=True)
    except TypeError:
        # ``cancel_futures`` was added in Python 3.9.
        executor.shutdown(wait=wait)


def _submit_http_call(
    executor: concurrent.futures.Executor, function: Callable[..., Any], *args, **kwargs
) -> concurrent.futures.Future:
    """Submit one HTTP call and close the executor if that call fails."""

    future = executor.submit(function, *args, **kwargs)

    def close_after_failure(done_future: concurrent.futures.Future) -> None:
        if done_future.cancelled():
            return
        try:
            failed = done_future.exception() is not None
        except BaseException:
            failed = True
        if failed:
            # ``wait=False`` is intentional here: this callback can execute on
            # the executor's worker thread.  The caller still joins it in the
            # normal/failure path via ``_shutdown_executor(..., wait=True)``.
            _shutdown_executor(executor, wait=False)

    future.add_done_callback(close_after_failure)
    return future


def _run_first_draft_with_prefill(
    executor: concurrent.futures.Executor,
    prefill_call: Callable[[], Dict[str, Any]],
    draft_call: Callable[[], Any],
    *,
    overlap: bool,
    timeout: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    timing_call: Callable[[Dict[str, float]], Dict[str, Any]] | None = None,
    cancel_call: Callable[[], Any] | None = None,
) -> tuple[Any, Dict[str, Any], Dict[str, float]]:
    """Start prompt Prefill independently from local first-round drafting.

    The returned timestamps are monotonic and describe the two operations' actual
    intervals.  Prefill validation happens before this helper returns, which gives
    the caller a hard gate before it submits the first Verify.  ``draft_call`` is
    deliberately invoked exactly once so the resulting KV/probability state can be
    reused by the normal decoding loop.
    """

    # A timing-required Prefill is a long poll that cannot complete until the
    # timing update arrives.  Treat the presence of ``timing_call`` as an
    # explicit requirement to overlap, even if an older caller omitted the
    # overlap flag.
    overlap = bool(overlap or timing_call is not None)
    prefill_started_at = clock()
    prefill_future = None

    def run_prefill() -> tuple[Dict[str, Any], float]:
        response = prefill_call()
        completed_at = clock()
        _validate_prefill_response(response)
        return response, completed_at

    def unpack_draft_result(result: Any) -> tuple[Any, Dict[str, Any]]:
        # The timing-aware Edge generator may return ``(tokens, timing_dict)``;
        # retain the original plain-output contract for existing callers/tests.
        if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
            return result[0], result[1]
        return result, {}

    def upload_timing(local_timing: Dict[str, Any], first_draft_ms: float):
        if timing_call is None:
            return None
        response = timing_call(
            {
                "local_prefill_s": float(
                    local_timing.get("local_prefill_s", first_draft_ms / 1000.0)
                ),
                "local_decode_per_token_s": float(
                    local_timing.get("local_decode_per_token_s", first_draft_ms / 1000.0)
                ),
            }
        )
        if not isinstance(response, dict) or response.get("status") != "timing_ready":
            raise RuntimeError(f"prefill timing update failed: {response}")
        return response

    try:
        if overlap:
            prefill_future = _submit_http_call(executor, run_prefill)
            draft_started_at = clock()
            draft_result = draft_call()
            draft_completed_at = clock()
            draft_output, local_timing = unpack_draft_result(draft_result)
            # This call must happen before waiting for the long-poll Prefill.
            # Otherwise the cloud cannot mark its WorkItem timing-ready and the
            # future would wait forever.
            timing_response = upload_timing(
                local_timing,
                max(0.0, (draft_completed_at - draft_started_at) * 1000.0),
            )

            wait_timeout = None
            if timeout is not None:
                wait_timeout = max(0.0, timeout - (clock() - prefill_started_at))
            try:
                prefill_response, prefill_completed_at = prefill_future.result(
                    timeout=wait_timeout
                )
            except concurrent.futures.TimeoutError as exc:
                raise TimeoutError("prefill timed out before first verify") from exc
        else:
            prefill_response, prefill_completed_at = run_prefill()
            draft_started_at = clock()
            draft_result = draft_call()
            draft_completed_at = clock()
            draft_output, local_timing = unpack_draft_result(draft_result)
            timing_response = upload_timing(
                local_timing,
                max(0.0, (draft_completed_at - draft_started_at) * 1000.0),
            )
    except BaseException:
        # No Verify may be queued after a Prefill/draft/timing failure.  Also
        # release a cloud long-poll before joining the executor; otherwise a
        # local draft exception would leave the timing-gated Prefill blocked.
        if prefill_future is not None and not prefill_future.done() and cancel_call is not None:
            try:
                cancel_call()
            except BaseException:
                # Preserve the original local error; the cloud endpoint has
                # its own timeout/worker-death cleanup path.
                pass
        _shutdown_executor(executor, wait=True)
        raise

    timings = {
        "prefill_started_at": float(prefill_started_at),
        "prefill_completed_at": float(prefill_completed_at),
        "draft_started_at": float(draft_started_at),
        "draft_completed_at": float(draft_completed_at),
        "prefill_ms": max(0.0, (prefill_completed_at - prefill_started_at) * 1000.0),
        "first_draft_ms": max(0.0, (draft_completed_at - draft_started_at) * 1000.0),
    }
    for field in ("local_prefill_s", "local_decode_per_token_s", "local_prefill_ms", "local_decode_per_token_ms"):
        if field in local_timing:
            timings[field] = float(local_timing[field])
    if isinstance(timing_response, dict):
        for field in ("push_s", "push_ms", "timing_upload_s", "timing_upload_ms"):
            if field in timing_response:
                timings[field] = float(timing_response[field])
    timings["prefill_first_draft_overlap_ms"] = max(
        0.0,
        (
            min(prefill_completed_at, draft_completed_at)
            - max(prefill_started_at, draft_started_at)
        )
        * 1000.0,
    ) if overlap else 0.0
    timings["prefill_wait_after_first_draft_ms"] = (
        max(0.0, (prefill_completed_at - draft_completed_at) * 1000.0)
        if overlap
        else 0.0
    )
    return draft_output, prefill_response, timings


def _run_first_draft_after_arrival(
    executor: concurrent.futures.Executor,
    arrival_call: Callable[[], Dict[str, Any]],
    draft_call: Callable[[], Any],
    prefill_upload_call: Callable[[Any], Dict[str, Any]],
    *,
    timeout: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    cancel_call: Callable[[], Any] | None = None,
) -> tuple[Any, Dict[str, Any], Dict[str, float]]:
    """Record arrival, draft locally, then upload tokens to start Prefill.

    The arrival RPC carries no prompt or draft tokens.  It is issued in the
    background so local first-round generation can proceed while the cloud is
    idle.  Only after that round completes are the generated tokens uploaded;
    the upload response is the state-establishing Prefill response.
    """

    arrival_started_at = clock()
    arrival_future = _submit_http_call(executor, arrival_call)

    def unpack_draft_result(result: Any) -> tuple[Any, Dict[str, Any]]:
        if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
            return result[0], result[1]
        return result, {}

    try:
        draft_started_at = clock()
        draft_result = draft_call()
        draft_completed_at = clock()
        draft_output, local_timing = unpack_draft_result(draft_result)

        wait_timeout = None
        if timeout is not None:
            wait_timeout = max(0.0, timeout - (clock() - arrival_started_at))
        try:
            arrival_response = arrival_future.result(timeout=wait_timeout)
        except concurrent.futures.TimeoutError as exc:
            raise TimeoutError("prefill arrival acknowledgement timed out") from exc
        arrival_completed_at = clock()
        _validate_prefill_arrival_response(arrival_response)

        upload_started_at = clock()
        prefill_response = prefill_upload_call(draft_output)
        prefill_completed_at = clock()
        _validate_prefill_response(prefill_response)
    except BaseException:
        if cancel_call is not None:
            try:
                cancel_call()
            except BaseException:
                pass
        _shutdown_executor(executor, wait=True)
        raise

    timings = {
        "arrival_started_at": float(arrival_started_at),
        "arrival_completed_at": float(arrival_completed_at),
        "prefill_started_at": float(upload_started_at),
        "prefill_completed_at": float(prefill_completed_at),
        "draft_started_at": float(draft_started_at),
        "draft_completed_at": float(draft_completed_at),
        "prefill_ms": max(0.0, (prefill_completed_at - upload_started_at) * 1000.0),
        "first_draft_ms": max(0.0, (draft_completed_at - draft_started_at) * 1000.0),
        # The cloud Prefill starts only after the local round has been sent.
        "prefill_first_draft_overlap_ms": 0.0,
        "prefill_wait_after_first_draft_ms": 0.0,
    }
    for field in (
        "local_prefill_s",
        "local_decode_per_token_s",
        "local_prefill_ms",
        "local_decode_per_token_ms",
    ):
        if field in local_timing:
            timings[field] = float(local_timing[field])
    return draft_output, prefill_response, timings


def _timed_local_draft_generate(approx_model_cache: Any, prefix: Any, gamma: int):
    """Generate one first Prefill token plus ``gamma-1`` Decode tokens.

    ``KVCacheModel.generate(prefix, gamma)`` performs exactly this sequence,
    but does not expose the first full-prefix forward separately.  Splitting
    the loop preserves sampling/KV semantics while making the two terms in the
    priority formula directly measurable.  CUDA synchronization brackets each
    forward so asynchronous kernel launches cannot under-report latency.
    """

    gamma = int(gamma)
    if gamma <= 0:
        return prefix, {"local_prefill_s": 0.0, "local_decode_per_token_s": 0.0}
    device = getattr(getattr(approx_model_cache, "_model", None), "device", "cpu")
    round_ctx = getattr(approx_model_cache, "draft_round", nullcontext)
    with round_ctx():
        synchronize(device)
        started = time.monotonic_ns()
        output = approx_model_cache.generate(prefix, 1)
        synchronize(device)
        prefill_s = max(0.0, (time.monotonic_ns() - started) / 1_000_000_000.0)
        decode_s = 0.0
        if gamma > 1:
            synchronize(device)
            decode_started = time.monotonic_ns()
            if hasattr(approx_model_cache, "draft_round"):
                # Keep the remaining gamma-1 decode tokens inside the batched
                # engine as a single continuous round instead of bouncing across
                # condition variables once per token.
                output = approx_model_cache.generate(output, gamma - 1)
                synchronize(device)
            else:
                for _ in range(gamma - 1):
                    output = approx_model_cache.generate(output, 1)
                    synchronize(device)
            decode_s = max(0.0, (time.monotonic_ns() - decode_started) / 1_000_000_000.0)
            decode_s /= float(gamma - 1)
    return output, {
        "local_prefill_s": prefill_s,
        "local_decode_per_token_s": decode_s,
        "local_prefill_ms": prefill_s * 1000.0,
        "local_decode_per_token_ms": decode_s * 1000.0,
    }


def configure_spawn_executable() -> str | None:
    """Use an explicitly configured Python wrapper for spawn children.

    Python's spawn implementation otherwise derives the child executable from
    ``sys.executable``.  On node3 that would bypass the glibc-compatible
    ``PYTHON_BIN`` wrapper and launch the incompatible interpreter directly.
    With no override, leave multiprocessing's normal interpreter selection
    untouched.
    """

    configured = os.environ.get("PYTHON_BIN")
    if configured is None:
        return None
    if not configured:
        raise ValueError("PYTHON_BIN is set but empty; provide an executable Python wrapper")

    executable = os.path.abspath(os.path.expanduser(configured))
    if not os.path.isfile(executable):
        raise FileNotFoundError(
            f"PYTHON_BIN does not point to a regular file: {executable}"
        )
    if not os.access(executable, os.X_OK):
        raise PermissionError(f"PYTHON_BIN is not executable: {executable}")

    mp.set_executable(executable)
    return executable


class EdgeClient:
    """边缘端 HTTP 客户端，负责与云端 target 服务通信。"""

    def __init__(
        self,
        server_url: str,
        timeout: float = 86400.0,
        timing_priority: bool = False,
        clock_uncertainty_limit_ms: float = 10.0,
        clock_recovery_log: str | None = None,
        simulated_transfer_delay_ms: float = 0.0,
        rpc_directory: str | None = None,
    ):
        self.server_url = server_url.rstrip("/")
        self.timeout = timeout
        self.timing_priority = bool(timing_priority)
        self.session = requests.Session()
        # Timing updates must not share the in-flight /prefill connection.
        self.timing_session = requests.Session()
        # 避免 127.0.0.1 请求被环境变量代理劫持到其他服务。
        self.session.trust_env = False
        self.timing_session.trust_env = False
        # Defined as cloud_epoch - edge_epoch, measured by NTP-style probes.
        self.clock_offset_ns = 0
        self.clock_uncertainty_ns = 0
        self.clock_uncertainty_limit_ms = float(clock_uncertainty_limit_ms)
        self.clock_recovery_log = clock_recovery_log
        self.simulated_transfer_delay_ms = max(0.0, float(simulated_transfer_delay_ms))
        self._clock_lock = threading.RLock()
        self._last_clock_calibration = {}
        self._clock_calibrated_at = None
        self._clock_recovery_sequence = 0
        self._stats_lock = threading.Lock()
        self._identity_lock = threading.Lock()
        self._client_id = uuid.uuid4().hex
        self._request_sequences = {}
        self._wire_log = None
        if rpc_directory:
            self._wire_log = open(os.path.join(rpc_directory, f"rpc-{self._client_id}.jsonl"),
                                  "x", encoding="utf-8", buffering=1)
        self._retry_count = 0
        self._replayed_count = 0
        self._last_error = None
        self._request_bytes = 0
        self._response_bytes = 0
        self._rpc_count = 0
        self._clock_sync_rpc_count = 0
        self._clock_sync_time_s = 0.0
        self._clock_recovery_count = 0
        self._clock_pull_recovery_count = 0
        self._clock_upload_recovery_count = 0
        self._clock_recovery_time_s = 0.0
        self._clock_rejected_upload_http_s = 0.0

    def snapshot_transport_stats(self) -> Dict[str, Any]:
        """Return application-layer HTTP byte/RPC counters for this client."""

        with self._stats_lock:
            return {
                "request_bytes": int(self._request_bytes),
                "response_bytes": int(self._response_bytes),
                "rpc_count": int(self._rpc_count),
                "retry_count": self._retry_count,
                "replayed_count": self._replayed_count,
                "replayed": self._replayed_count > 0,
                "last_error": self._last_error,
                "clock_sync_rpc_count": int(self._clock_sync_rpc_count),
                "clock_sync_time_s": float(self._clock_sync_time_s),
                "clock_recovery_count": int(self._clock_recovery_count),
                "clock_pull_recovery_count": int(self._clock_pull_recovery_count),
                "clock_upload_recovery_count": int(self._clock_upload_recovery_count),
                "clock_recovery_time_s": float(self._clock_recovery_time_s),
                "clock_rejected_upload_http_s": float(self._clock_rejected_upload_http_s),
            }

    def reset_transport_stats(self) -> None:
        """Exclude health checks and stateful warmups from measured requests."""

        with self._stats_lock:
            self._request_bytes = 0
            self._response_bytes = 0
            self._rpc_count = 0
            self._retry_count = 0
            self._replayed_count = 0
            self._last_error = None
            self._clock_sync_rpc_count = 0
            self._clock_sync_time_s = 0.0
            self._clock_recovery_count = 0
            self._clock_pull_recovery_count = 0
            self._clock_upload_recovery_count = 0
            self._clock_recovery_time_s = 0.0
            self._clock_rejected_upload_http_s = 0.0

    def _identify_request(self, path, payload):
        """Allocate once per logical RPC; all wire attempts reuse this body."""
        with self._identity_lock:
            if "request_id" in payload:
                return
            session_id = payload.setdefault("session_id", self._client_id)
            task_id = payload.setdefault("task_id", "")
            scope = (session_id, task_id)
            sequence = self._request_sequences.get(scope, 0) + 1
            self._request_sequences[scope] = sequence
            payload["request_seq"] = sequence
            payload["request_id"] = json.dumps(
                ("POST", path, session_id, task_id, sequence),
                ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def _is_connection_failure(error):
        from http.client import RemoteDisconnected
        from urllib3.exceptions import ProtocolError, TimeoutError as UrllibTimeout

        response = getattr(error, "response", None)
        if response is not None and response.status_code >= 400:
            return False

        # requests can wrap a read timeout in ConnectionError. Inspect the
        # exception chain before accepting any connection/protocol exception.
        errors, pending, seen = [], [error], set()
        while pending:
            current = pending.pop()
            if not isinstance(current, BaseException) or id(current) in seen:
                continue
            seen.add(id(current))
            errors.append(current)
            pending.extend(current.args)
            pending.extend((current.__cause__, current.__context__,
                            getattr(current, "reason", None)))
        if any(isinstance(exc, (requests.exceptions.Timeout, TimeoutError, UrllibTimeout))
               for exc in errors):
            return False
        return any(isinstance(exc, (requests.exceptions.ConnectionError,
            requests.exceptions.ChunkedEncodingError, RemoteDisconnected, ProtocolError))
            for exc in errors)

    @contextmanager
    def _wire_attempt(self, path, payload=None, size=0, retry=0):
        """One send plus received body deltas, including streams interrupted at cutoff."""
        if self._wire_log is None:
            yield None
            return
        request_id = payload["request_id"] if payload else uuid.uuid4().hex
        identity = dict(route=path, request_id=request_id, retry=retry,
                        task_id=payload.get("task_id") if payload else None)

        def emit(kind, request_bytes=0, response_bytes=0, status=None):
            row = dict(identity, timestamp_epoch_s=time.time(), kind=kind, request_bytes=request_bytes,
                       response_bytes=response_bytes, status=status)
            with self._stats_lock:
                self._wire_log.write(json.dumps(row, separators=(",", ":")) + "\n")

        emit("send", request_bytes=size)
        try:
            yield emit
        except Exception as exc:
            emit("failed", status=type(exc).__name__)
            raise

    def _post(self, path: str, payload: Dict[str, Any], *,
              session_attr: str = "session") -> Dict[str, Any]:
        self._identify_request(path, payload)
        url = f"{self.server_url}{path}"
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        last_error = None
        for retry_count in range(4):
            DIAG.emit("wire_send", route=path, request_id=payload["request_id"], retry_count=retry_count, task_id=payload.get("task_id"), session_id=payload.get("session_id"), fields=list(payload), bytes=len(body), token_count=len(payload.get("draft_output") or []), probability_block_bytes=len(payload.get("draft_prob_block") or ""), kv_field_present=any("cache" in k.lower() or "past_key" in k.lower() for k in payload), prefix_len=payload.get("prefix_len"))
            with self._stats_lock:
                self._request_bytes += len(body)
                self._rpc_count += 1
            try:
                if self.simulated_transfer_delay_ms:
                    time.sleep(self.simulated_transfer_delay_ms / 1000.0)
                with self._wire_attempt(path, payload, len(body), retry_count) as wire:
                    response = getattr(self, session_attr).post(
                        url, data=body, headers={"Content-Type": "application/json"},
                        timeout=self.timeout)
                    response_bytes = len(response.content)
                    if wire:
                        wire("response", response_bytes=response_bytes, status=response.status_code)
                break
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                with self._stats_lock:
                    self._last_error = last_error
                retryable = self._is_connection_failure(exc)
                DIAG.emit("transport_error", route=path, request_id=payload["request_id"],
                    retry_count=retry_count, last_error=last_error, replayed=False,
                    retryable=retryable)
                print("[HTTP-TRANSPORT] " + json.dumps(dict(route=path,
                    request_id=payload["request_id"], retry_count=retry_count,
                    last_error=last_error, replayed=False, retryable=retryable)), flush=True)
                if retry_count == 3 or not retryable:
                    raise
                getattr(self, session_attr).close()
                replacement = requests.Session()
                replacement.trust_env = False
                setattr(self, session_attr, replacement)
                time.sleep((0.5, 1.0, 2.0)[retry_count])
                with self._stats_lock:
                    self._retry_count += 1
        with self._stats_lock:
            self._response_bytes += response_bytes
        DIAG.emit("http_body_received", route=path, task_id=payload.get("task_id"), session_id=payload.get("session_id"), prefix_len=payload.get("prefix_len"), status=response.status_code, response_bytes=len(response.content))
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            # Keep validation diagnostics in the worker log.  Token payloads
            # and prompts are deliberately omitted from this error context.
            context = {name: payload[name] for name in (
                "task_id", "prefix_len", "gamma", "tail_only", "has_bridge_token",
                "edge_send_time_ns", "clock_offset_ns",
            ) if name in payload}
            if "draft_output" in payload:
                context["draft_output_length"] = len(payload["draft_output"])
            raise requests.HTTPError(
                f"{exc}; response_detail={response.text[:4096]}; "
                f"request_context={json.dumps(context, sort_keys=True)}",
                request=exc.request, response=response,
            ) from exc
        result = response.json()
        if isinstance(result, dict):
            result["retry_count"] = retry_count
            result["last_error"] = last_error
            result.setdefault("replayed", False)
            with self._stats_lock:
                self._replayed_count += int(bool(result["replayed"]))
            DIAG.emit("http_request_complete", route=path, request_id=payload["request_id"],
                retry_count=retry_count, last_error=last_error, replayed=bool(result["replayed"]))
        return result

    def health(self) -> Dict[str, Any]:
        url = f"{self.server_url}/health"
        if self.simulated_transfer_delay_ms:
            time.sleep(self.simulated_transfer_delay_ms / 1000.0)
        with self._wire_attempt("/health") as wire:
            response = self.session.get(url, timeout=self.timeout)
            if wire:
                wire("response", response_bytes=len(response.content), status=response.status_code)
        with self._stats_lock:
            self._response_bytes += len(response.content)
            self._rpc_count += 1
        response.raise_for_status()
        return response.json()

    def release_session(self, session_id: str) -> Dict[str, Any]:
        # A separate connection can cancel a still-running verify long poll.
        payload = self._post("/session/release", {"session_id": session_id},
                             session_attr="timing_session")
        if payload.get("status") != "released":
            raise RuntimeError(f"session release failed: {payload}")
        return payload

    def init_session(self) -> str:
        resp = self._post("/session/init", {})
        return resp["session_id"]

    def generate_autoregressive(
        self, *, prompt: str, task_id: str, max_tokens: int, on_token=None, on_input=None
    ) -> Dict[str, Any]:
        """Receive the first AR token separately from the final result."""
        path = "/generate/stream"
        payload = {
            "session_id": self._client_id,
            "task_id": str(task_id),
            "prompt": str(prompt),
            "max_tokens": int(max_tokens),
        }
        if on_token is not None:
            payload["stream_tokens"] = True
        self._identify_request(path, payload)
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        with self._stats_lock:
            self._request_bytes += len(body)
            self._rpc_count += 1
        first_token_at = completion_at = result = None
        position = 0
        response_bytes = 0
        edge_send_time_ns = time.time_ns()
        if self.simulated_transfer_delay_ms:
            time.sleep(self.simulated_transfer_delay_ms / 1000.0)
        with self._wire_attempt(path, payload, len(body)) as wire, self.session.post(
                f"{self.server_url}{path}", data=body, headers={"Content-Type": "application/json"},
                timeout=self.timeout, stream=True) as response:
            if wire and response.status_code >= 400:
                wire("response", response_bytes=len(response.content), status=response.status_code)
            response.raise_for_status()
            if response.headers.get("Content-Type", "").split(";", 1)[0] != "application/x-ndjson":
                raise RuntimeError("AR timing requires an NDJSON token stream")
            chunk_size = None if response.headers.get("Transfer-Encoding", "").lower() == "chunked" else 1
            for line in response.iter_lines(chunk_size=chunk_size):
                received_at = time.monotonic()
                response_bytes += len(line) + 1
                if wire:
                    wire("chunk", response_bytes=len(line) + 1, status=response.status_code)
                if not line:
                    continue
                event = json.loads(line)
                if event.get("event") == "ar_first_token" and first_token_at is None and result is None:
                    first_token_at = received_at
                elif event.get("event") == "ar_token" and on_token is not None and result is None:
                    position += 1
                    if event.get("position") != position:
                        raise RuntimeError("AR token stream is out of sequence")
                    if first_token_at is None:
                        first_token_at = received_at
                    if on_input is not None and "input_token_count" in event:
                        on_input(received_at, event["input_token_count"])
                    on_token(received_at, position)
                elif event.get("event") == "done" and result is None:
                    completion_at = received_at
                    result = event["result"]
                    result.update(edge_send_time_ns=edge_send_time_ns, edge_receive_time_ns=time.time_ns())
                else:
                    raise RuntimeError("Unexpected AR stream event")
            if wire:
                wire("response", status=response.status_code)
        with self._stats_lock:
            self._response_bytes += response_bytes
        if result is None:
            raise RuntimeError("AR stream ended without a final result")
        if result.get("status") == "ok" and result.get("generated_tokens") and first_token_at is None:
            raise RuntimeError("AR stream completed without a first-token event")
        if on_token is not None and result.get("status") == "ok" and result.get("generated_tokens") != position:
            raise RuntimeError("AR token stream count does not match the reported output")
        # These timestamps are observed by the edge process.  Do not reuse the
        # target worker's internal monotonic timestamps: monotonic clocks are
        # process/host local and cannot be compared across machines.
        return {**result, "edge_first_token_monotonic_s": first_token_at,
                "edge_completion_monotonic_s": completion_at,
                # Compatibility aliases. Both are edge-observed timestamps;
                # they are never copied from the target worker response.
                "first_token_monotonic_s": first_token_at,
                "completion_monotonic_s": completion_at,
                "request_id": payload["request_id"],
                "retry_count": 0, "replayed": False}


    def synchronize_clock(self, samples: int = 5) -> dict[str, Any]:
        """Calibrate cloud-edge epoch offset with NTP-style probes.

        The minimum-RTT sample is used as the least-contended offset estimate;
        no RTT/2 value is ever used as an application upload/pull duration.
        """

        with self._clock_lock:
            started = time.monotonic()
            measurements = []
            calibration = {"samples": measurements, "accepted": False,
                "uncertainty_limit_ms": self.clock_uncertainty_limit_ms}
            self._last_clock_calibration = calibration
            try:
                for _ in range(max(1, int(samples))):
                    # GET has an empty application body. Count every attempt,
                    # including a probe which later fails at transport level.
                    with self._stats_lock:
                        self._rpc_count += 1
                        self._clock_sync_rpc_count += 1
                    with self._wire_attempt("/clock/sync") as wire:
                        edge_before = time.time_ns()
                        response = self.session.get(f"{self.server_url}/clock/sync", timeout=self.timeout)
                        edge_after = time.time_ns()
                        if wire:
                            wire("response", response_bytes=len(response.content), status=response.status_code)
                    with self._stats_lock:
                        self._response_bytes += len(response.content)
                    response.raise_for_status()
                    cloud_time = int(response.json()["cloud_time_ns"])
                    midpoint = (edge_before + edge_after) // 2
                    measurements.append({"edge_before_ns": edge_before,
                        "edge_after_ns": edge_after, "cloud_time_ns": cloud_time,
                        "rtt_ns": edge_after - edge_before,
                        "clock_offset_ns": cloud_time - midpoint})
                    if edge_after < edge_before:
                        raise RuntimeError("edge epoch clock moved backwards during calibration")
                best = min(measurements, key=lambda item: item["rtt_ns"])
                uncertainty = int((best["rtt_ns"] + 1) // 2)
                calibration.update(clock_offset_ns=int(best["clock_offset_ns"]),
                    clock_uncertainty_ns=uncertainty, sample_count=len(measurements))
                if self.clock_uncertainty_limit_ms > 0 and uncertainty > self.clock_uncertainty_limit_ms * 1_000_000:
                    raise RuntimeError(
                        "clock calibration uncertainty exceeds configured limit: "
                        f"{uncertainty / 1_000_000:.3f}ms > {self.clock_uncertainty_limit_ms:.3f}ms"
                    )
                self.clock_offset_ns = calibration["clock_offset_ns"]
                self.clock_uncertainty_ns = uncertainty
                calibration["accepted"] = True
                self._clock_calibrated_at = time.monotonic()
                return calibration
            except Exception as exc:
                calibration["error"] = repr(exc)
                raise
            finally:
                calibration["elapsed_s"] = time.monotonic() - started
                with self._stats_lock:
                    self._clock_sync_time_s += calibration["elapsed_s"]

    def _clock_snapshot(self) -> dict[str, int]:
        with self._clock_lock:
            return {"clock_offset_ns": int(self.clock_offset_ns),
                "clock_uncertainty_ns": int(self.clock_uncertainty_ns)}

    def copy_clock_calibration_from(self, other: "EdgeClient") -> bool:
        with other._clock_lock:
            if other._clock_calibrated_at is None:
                return False
            offset = int(other.clock_offset_ns)
            uncertainty = int(other.clock_uncertainty_ns)
            calibrated_at = other._clock_calibrated_at
            last = dict(other._last_clock_calibration)
        with self._clock_lock:
            self.clock_offset_ns = offset
            self.clock_uncertainty_ns = uncertainty
            self._clock_calibrated_at = calibrated_at
            self._last_clock_calibration = last
        return True

    def _recalibrate_recovery(self, event: dict) -> None:
        try:
            calibration = self.synchronize_clock(samples=5)
        except Exception:
            event["calibrations"].append(dict(self._last_clock_calibration))
            raise
        event["calibrations"].append(calibration)

    def _record_clock_recovery(self, event: dict, started: float, *, elapsed_s: float | None = None) -> None:
        event["recovery_elapsed_s"] = time.monotonic() - started if elapsed_s is None else elapsed_s
        event["recorded_epoch_ns"] = time.time_ns()
        with self._stats_lock:
            self._clock_recovery_sequence += 1
            event["sequence"] = self._clock_recovery_sequence
            self._clock_recovery_count += 1
            if event["kind"] == "negative_pull":
                self._clock_pull_recovery_count += 1
            else:
                self._clock_upload_recovery_count += 1
            self._clock_recovery_time_s += event["recovery_elapsed_s"]
            self._clock_rejected_upload_http_s += sum(
                item["http_elapsed_s"] for item in event.get("rejected_uploads", [])
            )
            if self.clock_recovery_log:
                parent = os.path.dirname(self.clock_recovery_log)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                with open(self.clock_recovery_log, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(event, ensure_ascii=True) + "\n")
        brief = {name: event[name] for name in ("kind", "route", "task_id", "status",
            "sequence", "recovery_elapsed_s") if name in event}
        brief["calibration_attempts"] = len(event["calibrations"])
        brief["audit_file"] = self.clock_recovery_log
        print("[CLOCK_RECOVERY] " + json.dumps(brief if self.clock_recovery_log else event), flush=True)

    def _ensure_clock(self) -> bool:
        # Bound calibration staleness; all probe costs remain in request E2E.
        if self._clock_calibrated_at is None or time.monotonic() - self._clock_calibrated_at > 30:
            self.synchronize_clock(samples=5)
            return True
        return False

    def _attach_pull(self, response: Dict[str, Any], edge_receive_time_ns: int,
                     *, route: str = "unknown", task_id: str | None = None,
                     edge_send_time_ns: int | None = None) -> Dict[str, Any]:
        from src.clock_bounds import duration_bounds
        response.update(edge_send_time_ns=edge_send_time_ns, edge_receive_time_ns=edge_receive_time_ns,
                        _response_received_monotonic=time.monotonic())
        cloud_send = response.get("cloud_send_time_ns")
        if cloud_send is None:
            response.setdefault("pull_s", 0.0)
            response["pull_timing_available"] = False
            return response
        receipt, cloud_send = int(edge_receive_time_ns), int(cloud_send)
        if receipt <= 0 or cloud_send <= 0:
            raise RuntimeError("invalid cloud_send_time_ns in timing response")
        state = self._clock_snapshot()
        raw = receipt - cloud_send + state["clock_offset_ns"]
        event = None
        try:
            bounds = duration_bounds(raw, state["clock_uncertainty_ns"])
        except ValueError:
            started = time.monotonic()
            event = {"kind": "negative_pull", "route": route, "task_id": task_id,
                "edge_receive_time_ns": receipt, "cloud_send_time_ns": cloud_send,
                "model_rpc_retransmitted": False, "max_calibration_attempts": 3,
                "observations": [{"raw_pull_ns": raw, **state}], "calibrations": []}
            try:
                for _ in range(3):
                    self._recalibrate_recovery(event)
                    state = self._clock_snapshot()
                    raw = receipt - cloud_send + state["clock_offset_ns"]
                    event["observations"].append({"raw_pull_ns": raw, **state})
                    try:
                        bounds = duration_bounds(raw, state["clock_uncertainty_ns"])
                        break
                    except ValueError:
                        continue
                else:
                    raise RuntimeError("pull interval remains entirely negative after 3 clock calibrations")
                event["status"] = "recovered"
            except Exception as exc:
                event.update(status="failed", error=repr(exc))
                raise
            finally:
                self._record_clock_recovery(event, started)
            response["clock_recovery_pull_s"] = event["recovery_elapsed_s"]
            response["pull_is_posthoc_calibrated"] = True
        # The scheduler consumes an explicitly labelled conservative upper
        # estimate, not the signed midpoint or a clipped point measurement.
        response.update(pull_s=bounds["scheduler_seconds"],
            pull_ms=bounds["scheduler_seconds"] * 1000,
            pull_timing_available=True, pull_timing=bounds)
        if self._clock_calibrated_at is not None:
            response["cloud_send_to_client_receive_upper_ms"] = response["pull_ms"]
            enqueued = response.get("cloud_enqueue_time_ns")
            if enqueued is not None and edge_send_time_ns is not None:
                raw_enqueue = enqueued - edge_send_time_ns - state["clock_offset_ns"]
                upper = raw_enqueue + state["clock_uncertainty_ns"]
                if upper >= 0 and event is None:
                    response["edge_send_to_cloud_enqueue_upper_ms"] = upper / 1e6
        if self.clock_recovery_log:
            path = os.path.join(os.path.dirname(self.clock_recovery_log), "timing-observations.jsonl")
            record = {"route": route, "task_id": task_id, "pull": bounds,
                "push": response.get("push_timing"), "clock": state,
                "edge_receive_time_ns": receipt, "cloud_send_time_ns": cloud_send,
                "posthoc_calibration": event is not None}
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with self._stats_lock, open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
        return response

    def close(self) -> None:
        self.session.close()
        self.timing_session.close()
        if self._wire_log:
            self._wire_log.close()

    def prefill_arrival(
        self,
        session_id: str,
        task_id: str,
        edge_send_time_ns: int | None = None,
    ) -> Dict[str, Any]:
        """Tell the cloud that a Prefill task has arrived.

        This request intentionally contains no prompt or draft token payload.
        The cloud records its own arrival timestamps and keeps the task pending
        until the first local draft round is uploaded.
        """

        if edge_send_time_ns is None:
            edge_send_time_ns = time.time_ns()
        payload = {
            "session_id": session_id,
            "task_id": task_id,
            "edge_send_time_ns": int(edge_send_time_ns),
            "clock_offset_ns": int(self.clock_offset_ns),
            "clock_uncertainty_ns": int(self.clock_uncertainty_ns),
        }
        return self._post("/prefill/arrival", payload)

    def prefill(
        self,
        session_id: str,
        task_id: str,
        draft_output: List[int],
        prefix_len: int,
        lag: float,
        current_time: float,
        gamma: int = 0,
        timing_required: bool = False,
        edge_send_time_ns: int | None = None,
        prompt_len: int | None = None,
        timing_estimate: Dict[str, float] | None = None,
    ) -> Dict[str, Any]:
        if self._ensure_clock():
            edge_send_time_ns = None
        if edge_send_time_ns is None:
            edge_send_time_ns = time.time_ns()
        payload = {
            "session_id": session_id,
            "task_id": task_id,
            "draft_output": draft_output,
            "prefix_len": prefix_len,
            "prompt_len": int(prompt_len if prompt_len is not None else prefix_len),
            "lag": lag,
            "current_time": current_time,
            "gamma": int(gamma),
            "prefill_gamma": int(gamma),
            "timing_required": bool(timing_required),
            # Historical local estimates allow priority scoring without
            # waiting for the current first draft to complete.
            "timing_priority": bool(self.timing_priority and (timing_required or timing_estimate)),
            **(timing_estimate or {}),
            "edge_send_time_ns": int(edge_send_time_ns),
            "clock_offset_ns": int(self.clock_offset_ns),
            "clock_uncertainty_ns": int(self.clock_uncertainty_ns),
        }
        response = self._post("/prefill", payload)
        return self._attach_pull(response, time.time_ns(), route="/prefill", task_id=task_id,
                                 edge_send_time_ns=edge_send_time_ns)

    def prefill_timing(
        self,
        session_id: str,
        task_id: str,
        gamma: int,
        local_prefill_s: float,
        local_decode_per_token_s: float,
    ) -> Dict[str, Any]:
        """Upload local first-token/Decode measurements and unlock Prefill."""

        edge_send_time_ns = time.time_ns()
        payload = {
            "session_id": session_id,
            "task_id": task_id,
            "gamma": int(gamma),
            "local_prefill_s": float(local_prefill_s),
            "local_decode_per_token_s": float(local_decode_per_token_s),
            "T_i_p": float(local_prefill_s),
            "T_i_d": float(local_decode_per_token_s),
            "edge_send_time_ns": edge_send_time_ns,
            "clock_offset_ns": int(self.clock_offset_ns),
            "clock_uncertainty_ns": int(self.clock_uncertainty_ns),
        }
        # This call intentionally uses a different Session from /prefill.
        upload_started = time.monotonic()
        result = self._post("/prefill/timing", payload, session_attr="timing_session")
        if result.get("status") != "timing_ready":
            raise RuntimeError(f"prefill timing update failed: {result}")
        result["timing_upload_s"] = max(0.0, time.monotonic() - upload_started)
        result["timing_upload_ms"] = result["timing_upload_s"] * 1000.0
        return result

    def prefill_cancel(self, session_id: str, task_id: str) -> Dict[str, Any]:
        """Release a timing-gated cloud Prefill after a local failure.

        This uses the independent control connection so it can run while the
        original ``/prefill`` request is blocked in its long poll.
        """

        payload = {
            "session_id": session_id,
            "task_id": task_id,
        }
        result = self._post("/prefill/cancel", payload, session_attr="timing_session")
        if result.get("status") != "cancelled":
            raise RuntimeError(f"prefill cancel failed: {result}")
        return result

    def verify(
        self,
        session_id: str,
        task_id: str,
        draft_output: List[int],
        prefix_len: int,
        lag: float,
        current_time: float,
        gamma: int,
        transport_rtt: float = 0.0,
        tail_only: bool = False,
        has_bridge_token: bool = False,
        local_decode_per_token_s: float | None = None,
        fresh_decode_tokens: int | None = None,
        draft_timing_valid: bool | None = None,
        last_pull_s: float | None = None,
        edge_send_time_ns: int | None = None,
        verify_method: str = "rejection",
        sampling_seed: int | None = None,
        draft_prob_block: str | None = None,
        validate_chain: bool = False,
        prompt: List[int] | None = None,
        local_prefill_s: float | None = None,
    ) -> tuple[Dict[str, Any], float]:
        if self._ensure_clock():
            edge_send_time_ns = None
        if edge_send_time_ns is None:
            edge_send_time_ns = time.time_ns()
        payload = {
            "session_id": session_id,
            "task_id": task_id,
            "draft_output": draft_output,
            "prefix_len": prefix_len,
            "lag": lag,
            "current_time": current_time,
            "gamma": gamma,
            "transport_rtt": transport_rtt,
            "tail_only": tail_only,
            "has_bridge_token": has_bridge_token,
            "timing_priority": self.timing_priority,
            "local_decode_per_token_s": local_decode_per_token_s,
            "last_pull_s": last_pull_s,
            "T_i_d": local_decode_per_token_s,
            "fresh_decode_tokens": fresh_decode_tokens,
            "draft_timing_valid": draft_timing_valid,
            "T_i_pull": last_pull_s,
            "edge_send_time_ns": int(edge_send_time_ns),
            "clock_offset_ns": int(self.clock_offset_ns),
            "clock_uncertainty_ns": int(self.clock_uncertainty_ns),
            "verify_method": str(verify_method),
            "sampling_seed": int(sampling_seed or 0),
            "draft_prob_block": draft_prob_block,
        }
        route = "/validate" if validate_chain else "/verify"
        if prompt is not None:
            payload["prompt"] = prompt
            if local_prefill_s is not None:
                payload["local_prefill_s"] = local_prefill_s
        transport_start = time.monotonic()
        resp = self._post(route, payload)
        edge_receive_time_ns = time.time_ns()
        measured_http_total = time.monotonic() - transport_start
        self._attach_pull(resp, edge_receive_time_ns, route=route, task_id=task_id,
                          edge_send_time_ns=edge_send_time_ns)
        return resp, measured_http_total


class EdgeRunner(Decoding):
    """边缘端运行器：复用 Decoding 基类并执行 draft 侧循环。"""

    def __init__(self, args: argparse.Namespace):
        super().__init__(args)
        self.is_target_only_ar = str(getattr(args, "case", "")).lower() in {"ar", "vllm-ar", "target-only", "target_only", "mindie"}
        if self.is_target_only_ar:
            # The target tokenizer is needed to format prompts, but no draft
            # model is loaded or instantiated on this path.
            args.draft_model = args.target_model
        self.load_tokenizer()
        self.answer_trigger = "The answer is"
        self.gsm8k_prompt = self._create_gsm8k_demo_text(
            n_shot=8,
            cot_flag=True,
            answer_trigger=self.answer_trigger,
        )

    def _load_draft_model(self, model_path: str, device: str):
        """Load either a GPTQ draft or a regular Transformers checkpoint."""
        quant_config = os.path.join(model_path, "quantize_config.json")
        if os.path.exists(quant_config):
            try:
                from auto_gptq import AutoGPTQForCausalLM
            except ImportError as exc:
                raise RuntimeError(
                    "GPTQ draft requested, but auto_gptq is unavailable. "
                    "Install auto-gptq or provide a non-GPTQ Transformers checkpoint."
                ) from exc
            return AutoGPTQForCausalLM.from_quantized(
                model_path,
                device=device,
                use_safetensors=True,
                trust_remote_code=True,
                use_triton=False,
            )

        return AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map={"": device},
            torch_dtype=resolve_dtype(getattr(self.args, "draft_dtype", "auto"), device),
            trust_remote_code=True,
        ).eval()

    def load_data(self):
        return

    def preprocess(self, input_text):
        return input_text.strip()

    def _prepare_comparison_tokenizer(self):
        from baselines.specedge.integration.modeling import compare_token_signatures, load_tokenizer, model_config

        architecture = model_config(self.args.target_model)
        self._comparison_chat = architecture.model_type == "qwen3"
        target_path = os.environ.get("FASTSD_COMPARISON_TOKENIZER", self.args.target_model)
        draft_path = os.environ.get("FASTSD_COMPARISON_DRAFT_TOKENIZER", self.args.draft_model)
        self._comparison_tokenizer, target_signature = load_tokenizer(
            self.args.target_model, target_path, architecture, chat=self._comparison_chat,
        )
        if not getattr(self, "is_target_only_ar", False):
            _, draft_signature = load_tokenizer(self.args.draft_model, draft_path, model_config(self.args.draft_model))
            compare_token_signatures(target_signature, draft_signature)
        self.args.eos_token_ids = target_signature["eos"]["effective"]
        self.args.canonical_tokenizer_model = target_path
        self.args.canonical_inputs = True

    def _encode_input_ids(self, tokenizer, input_text: str, sample: dict | None = None):
        dataset = sample.get("dataset", self.args.dataset) if sample is not None else self.args.dataset
        if getattr(self.args, "specedge_comparison", False):
            from baselines.specedge.integration.dataset_adapter import ADAPTERS

            if not hasattr(self, "_comparison_chat"):
                self._prepare_comparison_tokenizer()
            prompt = ADAPTERS[dataset].build_prompt(sample, self._comparison_tokenizer, chat=self._comparison_chat)
            return self._comparison_tokenizer.encode(prompt, return_tensors="pt")
        return tokenizer.encode(input_text, return_tensors="pt")

    def postprocess(self, input_text, output_text):
        return output_text

    def _create_gsm8k_demo_text(self, n_shot=8, cot_flag=True, answer_trigger="The answer is"):
        from src.benchmark_prompts import gsm8k_demo_text

        return gsm8k_demo_text(n_shot, cot_flag, answer_trigger)

    def _preprocess_gsm8k(self, question_text: str) -> str:
        """Format GSM8K input in the same few-shot style as benchmark script."""
        return self.gsm8k_prompt + "Q: " + question_text + "\nA:"

    def _sample_prompt(self, sample: dict, proc_id: int, idx: int) -> tuple[str, str]:
        """Return the canonical prompt/task id for a raw or canonical sample."""

        if "sample_id" in sample and "prompt" in sample:
            return sample["prompt"].strip(), str(sample["sample_id"])
        dataset = sample.get("dataset", self.args.dataset)
        if dataset == "gsm8k":
            return (
                self._preprocess_gsm8k(sample["question"].strip()),
                str(sample.get("task_id", f"gsm8k-{proc_id}-{idx}")),
            )
        if dataset == "humaneval":
            return (
                sample["prompt"].strip(),
                str(sample.get("task_id", f"humaneval-{proc_id}-{idx}")),
            )
        raise ValueError(f"Unsupported raw dataset: {dataset}")

    def _make_draft_cache(
        self,
        draft_model,
        *,
        verify_method: str,
        draft_top_k: int,
        generator,
        draft_engine=None,
        slot_key=None,
    ):
        if draft_engine is not None:
            return BatchedKVCacheProxy(
                draft_engine,
                slot_key,
                generator=generator,
                bounded_probabilities=True,
            )
        draft_cache_top_k = draft_top_k if verify_method == "rejection" else self.args.top_k
        draft_cache_top_p = 0.0 if verify_method == "rejection" else self.args.top_p
        cache = KVCacheModel(
            draft_model,
            self.args.temp,
            draft_cache_top_k,
            draft_cache_top_p,
            generator=generator,
            exact_top_k=(verify_method == "rejection"),
            bounded_probabilities=True,
        )
        cache.vocab_size = self.args.vocab_size
        return cache

    def _effective_edge_batch_workers(self) -> int:
        batch_size = int(getattr(self.args, "edge_batch_size", 1))
        if batch_size <= 1:
            return 0
        requested = int(getattr(self.args, "edge_batch_workers", 0))
        if requested < 0:
            raise ValueError("--edge_batch_workers must be >= 0")
        total = max(1, int(getattr(self.args, "num_drafts", 1)))
        if os.environ.get("FASTSD_FINAL_METRICS") == "1" and self.args.arrival_distribution == "staggered_rr":
            return max(1, requested)
        return max(1, min(total, requested if requested > 0 else 1))

    def _warmup_stateful_requests(
        self,
        client: EdgeClient,
        draft_model,
        tokenizer,
        samples,
        proc_id: int,
        *,
        sampling_device,
        draft_engine=None,
        warmup_gamma: int | None = None,
    ) -> None:
        """Exercise the real session/prefill/verify path before measurement.

        Warmups deliberately do not write metric records.  They are repeated
        per draft process so every model copy is warmed, while the target
        receives the same stateful protocol traffic through the configured
        topology.  Any failed warmup raises and aborts the run rather than
        silently turning a requested warmup into a no-op.
        """

        count = int(getattr(self.args, "warmup_requests", 0))
        if count <= 0 or not samples:
            return
        validate_chain = getattr(self.args, "validate_chain", False)
        warmup_sample = samples[0]
        input_text, task_id = self._sample_prompt(warmup_sample, proc_id, 0)
        input_ids = self._encode_input_ids(tokenizer, input_text, sample=warmup_sample).to(draft_model.device)
        for warmup_idx in range(count):
            if draft_engine is None:
                seed_everything(100000 + proc_id * count + warmup_idx)
            session_id = client.init_session()
            response = {}
            cache = None
            try:
                prefix = input_ids.clone()
                if not validate_chain:
                    response = client.prefill(
                        session_id=session_id,
                        task_id=f"warmup-{proc_id}-{warmup_idx}-{task_id}",
                        draft_output=prefix[0].tolist(),
                        prefix_len=prefix.shape[1],
                        lag=0.0,
                        current_time=time.time(),
                    )
                    if response.get("status") != "prefill_ok":
                        raise RuntimeError(f"warmup prefill failed: {response}")
                verify_method = str(getattr(self.args, "verify_method", "rejection")).lower()
                draft_top_k = int(getattr(self.args, "draft_top_k", 64))
                cache = self._make_draft_cache(
                    draft_model,
                    verify_method=verify_method,
                    draft_top_k=draft_top_k,
                    generator=make_generator(
                        int(self.args.seed) + proc_id * count + warmup_idx,
                        sampling_device,
                    ),
                    draft_engine=draft_engine,
                    slot_key=("warmup", proc_id, warmup_idx),
                )
                if verify_method == "rejection":
                    draft, draft_rows = cache.generate_with_probs(prefix, 1)
                    sparse_ids, sparse_probs = sparse_block_from_dense(draft_rows, draft_top_k)
                    draft_prob_block = encode_sparse_block(sparse_ids, sparse_probs)
                else:
                    draft = cache.generate(prefix, 1)
                    draft_prob_block = None
                response, _ = client.verify(
                    session_id=session_id,
                    task_id=f"warmup-{proc_id}-{warmup_idx}-{task_id}",
                    draft_output=draft[0, -2:].tolist() if validate_chain else draft[0].tolist(),
                    prefix_len=prefix.shape[1],
                    lag=0.0,
                    current_time=time.time(),
                    gamma=1,
                    validate_chain=validate_chain,
                    prompt=prefix[0].tolist() if validate_chain else None,
                    tail_only=validate_chain,
                    has_bridge_token=validate_chain,
                    verify_method=verify_method,
                    sampling_seed=int(self.args.seed) + proc_id * count + warmup_idx,
                    draft_prob_block=draft_prob_block,
                )
                if "final_token" not in response or "accepted" not in response:
                    raise RuntimeError(f"warmup verify failed: {response}")
                if getattr(self.args, "warmup_max_new_tokens", None) is not None:
                    # A verify round may return an accepted proposal plus a bonus.
                    # Apply the same output cap as formal generation before release.
                    accepted = int(response["accepted"])
                    final = torch.tensor([[int(response["final_token"])]], device=draft.device, dtype=draft.dtype)
                    warmup_output = torch.cat((draft[:, :accepted], final), dim=1)
                    warmup_output = warmup_output[:, :input_ids.shape[1] + int(self.args.warmup_max_new_tokens)]
                    if not 0 < warmup_output.shape[1] - input_ids.shape[1] <= int(self.args.warmup_max_new_tokens):
                        raise RuntimeError("Warmup output violated its token cap")
            finally:
                if cache is not None and draft_engine is not None:
                    cache.reset()
                if response.get("stop_reason") != "eos":
                    client.release_session(session_id)

    @staticmethod
    def _percentile(values: List[float], q: float) -> float:
        if not values:
            return 0.0
        if len(values) == 1:
            return float(values[0])
        ordered = sorted(float(v) for v in values)
        idx = int(round((len(ordered) - 1) * q))
        idx = max(0, min(len(ordered) - 1, idx))
        return ordered[idx]

    def _metrics_path(self, proc_id: int) -> str:
        suffix = f"-{os.getpid()}" if hasattr(self, "_slot_queues") else ""
        return os.path.join(self.args.exp_name, f"edge_metrics_proc{proc_id}{suffix}.jsonl")

    @staticmethod
    def _truncate_at_eos(prefix: torch.Tensor, eos_token_id: int | List[int] | None, start_idx: int) -> tuple[torch.Tensor, bool]:
        """Truncate newly generated suffix at the first EOS token if present."""
        if eos_token_id is None:
            return prefix, False
        if start_idx >= prefix.shape[1]:
            return prefix, False
        suffix = prefix[0, start_idx:].tolist()
        eos_ids = {eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id)
        eos_offset = next((idx for idx, token in enumerate(suffix) if token in eos_ids), None)
        if eos_offset is None:
            return prefix, False
        keep_len = start_idx + eos_offset + 1
        return prefix[:, :keep_len], True

    @staticmethod
    def _truncate_on_humaneval_markers(generated_text: str) -> tuple[str, bool]:
        """
        HumanEval samples should stop at function solution.
        If model starts generating tests/runner blocks, truncate before them.
        """
        markers = [
            "\nif __name__ == \"__main__\":",
            "\n#tests",
            "\nimport unittest",
            "\nimport pytest",
            "\nclass Test",
        ]
        cut = -1
        for marker in markers:
            idx = generated_text.find(marker)
            if idx != -1 and (cut == -1 or idx < cut):
                cut = idx
        if cut == -1:
            return generated_text, False
        return generated_text[:cut].rstrip(), True

    @staticmethod
    def _truncate_on_gsm8k_markers(generated_text: str) -> tuple[str, bool]:
        """
        GSM8K few-shot prompt uses `Q:`/`A:` pattern.
        Stop once model starts generating the next `Q:` block.
        """
        match = re.search(r"\n\s*Q:", generated_text)
        if match is None:
            return generated_text, False
        cut = match.start()
        return generated_text[:cut].rstrip(), True

    @staticmethod
    def _is_degenerate_repeat(prefix: torch.Tensor, input_len: int, window: int = 64) -> bool:
        """
        Stop on obvious collapse mode: a long run of the same token.
        This prevents runaway outputs like '111111...' or repeated whitespace.
        """
        if prefix.shape[1] - input_len < window:
            return False
        tail = prefix[0, -window:]
        return bool((tail == tail[-1]).all().item())

    def _write_summary(self, wallclock_s: float) -> None:
        from src.common_metrics import summarize_io_stall

        records: List[Dict[str, Any]] = []
        for path in sorted(glob.glob(os.path.join(self.args.exp_name, "edge_metrics_proc*.jsonl"))):
            with open(path, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    records.append(json.loads(line))

        task_e2e = [float(r.get("task_e2e_ms", 0.0)) for r in records]
        request_e2e = [float(r.get("request_e2e_ms", 0.0)) for r in records]
        decode_e2e = [float(r["decode_e2e_ms"]) for r in records if r.get("decode_e2e_ms") is not None]
        ttft = [float(r["ttft_ms"]) for r in records if r.get("ttft_ms") is not None]
        decode_ttft = [
            float(r["decode_ttft_ms"])
            for r in records
            if r.get("decode_ttft_ms") is not None
        ]
        tpot = [
            float(r["tpot_ms"])
            for r in records
            if int(r.get("generated_tokens", 0)) > 1 and r.get("tpot_ms") is not None
        ]
        arrival_lag = [float(r.get("arrival_lag_ms", 0.0)) for r in records]
        overlap_prefill_first_draft = [
            float(bool(r.get("overlap_prefill_first_draft", False))) for r in records
        ]
        prefill_ms = [float(r.get("prefill_ms", 0.0)) for r in records]
        first_draft_ms = [float(r.get("first_draft_ms", 0.0)) for r in records]
        local_prefill_ms = [float(r.get("local_prefill_ms", 0.0)) for r in records]
        local_decode_per_token_ms = [
            float(r.get("local_decode_per_token_ms", 0.0)) for r in records
        ]
        push_ms = [float(r.get("avg_push_ms", 0.0)) for r in records]
        pull_ms = [float(r.get("avg_pull_ms", 0.0)) for r in records]
        prefill_first_draft_overlap_ms = [
            float(r.get("prefill_first_draft_overlap_ms", 0.0)) for r in records
        ]
        prefill_wait_after_first_draft_ms = [
            float(r.get("prefill_wait_after_first_draft_ms", 0.0)) for r in records
        ]
        ahead_generated = [int(r.get("ahead_generated_tokens", 0)) for r in records]
        ahead_reused = [int(r.get("ahead_reused_tokens", 0)) for r in records]
        ahead_discarded = [int(r.get("ahead_discarded_tokens", 0)) for r in records]
        ahead_forward_ms = [float(r.get("ahead_forward_ms", 0.0)) for r in records]
        reuse_hit_rounds = [int(r.get("reuse_hit_rounds", 0)) for r in records]
        reuse_miss_rounds = [int(r.get("reuse_miss_rounds", 0)) for r in records]
        reuse_skip_not_full_accept_rounds = [
            int(r.get("reuse_skip_not_full_accept_rounds", 0)) for r in records
        ]
        def union_seconds(intervals):
            intervals = sorted(
                (float(a), float(b)) for a, b in intervals
                if a is not None and b is not None and float(b) >= float(a)
            )
            if not intervals:
                return 0.0
            total = 0.0
            cur_a, cur_b = intervals[0]
            for a, b in intervals[1:]:
                if a <= cur_b:
                    cur_b = max(cur_b, b)
                else:
                    total += cur_b - cur_a
                    cur_a, cur_b = a, b
            return total + cur_b - cur_a

        def pick(record, epoch_key, mono_key):
            value = record.get(epoch_key)
            return value if value is not None else record.get(mono_key)

        decode_intervals = [
            (pick(r, "first_token_epoch_s", "first_token_monotonic_s"),
             pick(r, "completion_epoch_s", "completion_monotonic_s"))
            for r in records
            if pick(r, "first_token_epoch_s", "first_token_monotonic_s") is not None
        ]
        request_intervals = [
            (pick(r, "processing_start_epoch_s", "processing_start_monotonic_s"),
             pick(r, "completion_epoch_s", "completion_monotonic_s"))
            for r in records
        ]
        decode_busy_s = union_seconds(decode_intervals)
        request_busy_s = union_seconds(request_intervals)
        total_tokens = sum(int(r.get("generated_tokens", 0)) for r in records)
        max_generated_tokens_observed = max(
            (int(r.get("generated_tokens", 0)) for r in records),
            default=0,
        )
        total_accepted = sum(int(r.get("accepted_total", 0)) for r in records)
        total_drafted = sum(int(r.get("drafted_total", 0)) for r in records)
        q_tail = [float(r["q_tail"]) for r in records if r.get("q_tail") is not None]
        actual_arrivals = [float(r["actual_arrival_s"]) for r in records if "actual_arrival_s" in r]
        scheduled_arrivals = [
            float(r["scheduled_arrival_s"]) for r in records if "scheduled_arrival_s" in r
        ]
        processing_starts = [float(r["processing_start_monotonic_s"]) for r in records]
        processing_completions = [float(r["completion_monotonic_s"]) for r in records]
        active_window_start = min(processing_starts) if processing_starts else None
        active_window_end = max(processing_completions) if processing_completions else None
        active_window_s = (
            active_window_end - active_window_start if processing_starts else 0.0
        )
        actual_arrival_span_s = 0.0
        scheduled_arrival_span_s = 0.0
        if len(actual_arrivals) > 1:
            actual_arrival_span_s = max(actual_arrivals) - min(actual_arrivals)
        if len(scheduled_arrivals) > 1:
            scheduled_arrival_span_s = max(scheduled_arrivals) - min(scheduled_arrivals)
        validate_chain = getattr(self.args, "validate_chain", False)
        decode_origin = "first_draft_start" if validate_chain else "prefill_complete"
        summary = {
            "profile": self.args.profile,
            "validate_chain": validate_chain,
            "server_sched_mode": self.args.server_sched_mode,
            "enable_pipeline": bool(getattr(self.args, "enable_pipeline", True)),
            "enable_proactive_draft": bool(getattr(self.args, "enable_proactive_draft", True)),
            "overlap_prefill_first_draft": bool(
                getattr(self.args, "overlap_prefill_first_draft", False)
            ),
            "enable_latency_priority": bool(
                getattr(self.args, "enable_latency_priority", False)
            ),
            "num_drafts": int(self.args.num_drafts),
            "warmup_requests_per_process": int(getattr(self.args, "warmup_requests", 0)),
            "warmup_included_in_metrics": False,
            "arrival_distribution": self.args.arrival_distribution,
            "arrival_rate_rps": float(self.args.arrival_rate),
            "arrival_seed": int(self.args.arrival_seed),
            "latency_basis": "request_processing_start",
            "ttft_definition": "CPU_worker_request_processing_start_before_session_and_input_preparation_to_first_visible_output_token",
            "task_e2e_definition": "same_request_processing_start_as_TTFT_to_request_completion",
            "request_e2e_definition": "same_request_processing_start_as_TTFT_to_request_completion",
            "decode_e2e_definition": f"{decode_origin}_to_request_completion",
            "decode_ttft_definition": f"{decode_origin}_to_first_output_token_visible",
            "tpot_definition": "(request_completion-first_token_time)/(output_tokens-1)",
            "scheduled_arrival_span_s": float(scheduled_arrival_span_s),
            "realized_scheduled_arrival_rate_rps": (
                float((len(scheduled_arrivals) - 1) / scheduled_arrival_span_s)
                if scheduled_arrival_span_s > 0
                else 0.0
            ),
            "actual_arrival_span_s": float(actual_arrival_span_s),
            "actual_model_start_rate_rps": (
                float((len(actual_arrivals) - 1) / actual_arrival_span_s)
                if actual_arrival_span_s > 0
                else 0.0
            ),
            "num_tasks": len(records),
            "io_stall": summarize_io_stall(records),
            "wallclock_s": float(wallclock_s),
            "benchmark_start_epoch_s": getattr(self, "_benchmark_start_epoch_s", None),
            "benchmark_end_epoch_s": getattr(self, "_benchmark_end_epoch_s", None),
            "wallclock_definition": "parent_eval_start_to_all_workers_joined_including_process_startup_warmup_and_load_gaps",
            "total_generated_tokens": int(total_tokens),
            "max_generated_tokens_observed": int(max_generated_tokens_observed),
            "system_tok_per_s": float(total_tokens / wallclock_s) if wallclock_s > 0 else 0.0,
            "active_window_s": float(active_window_s),
            "active_window_start_monotonic_s": active_window_start,
            "active_window_end_monotonic_s": active_window_end,
            "active_window_definition": "first_worker_request_processing_start_to_last_request_completion_including_load_gaps",
            "active_window_tok_per_s": float(total_tokens / active_window_s) if active_window_s > 0 else 0.0,
            "accept_rate": float(total_accepted / total_drafted) if total_drafted > 0 else 0.0,
            "decode_busy_s": float(decode_busy_s),
            "decode_busy_tok_per_s": (
                float(total_tokens / decode_busy_s) if decode_busy_s > 0 else 0.0
            ),
            "request_busy_s": float(request_busy_s),
            "request_busy_tok_per_s": (
                float(total_tokens / request_busy_s) if request_busy_s > 0 else 0.0
            ),
            "request_busy_rps": (
                float(len(records) / request_busy_s) if request_busy_s > 0 else 0.0
            ),
            "total_accepted_tokens": int(total_accepted),
            "total_drafted_tokens": int(total_drafted),
            "ahead_generated_tokens": int(sum(ahead_generated)),
            "ahead_reused_tokens": int(sum(ahead_reused)),
            "ahead_discarded_tokens": int(sum(ahead_discarded)),
            "ahead_reuse_rate": (
                float(sum(ahead_reused) / sum(ahead_generated))
                if sum(ahead_generated) > 0
                else 0.0
            ),
            "ahead_forward_ms": float(sum(ahead_forward_ms)),
            "reuse_hit_rounds": int(sum(reuse_hit_rounds)),
            "reuse_miss_rounds": int(sum(reuse_miss_rounds)),
            "reuse_skip_not_full_accept_rounds": int(sum(reuse_skip_not_full_accept_rounds)),
            "mean_accepted_tokens_per_task": (
                float(total_accepted / len(records)) if records else 0.0
            ),
            "mean_drafted_tokens_per_task": (
                float(total_drafted / len(records)) if records else 0.0
            ),
            "mean_accepted_tokens_per_verify": (
                float(statistics.mean([
                    float(r["mean_accepted_tokens_per_verify"])
                    for r in records
                    if r.get("mean_accepted_tokens_per_verify") is not None
                ]))
                if any(r.get("mean_accepted_tokens_per_verify") is not None for r in records)
                else None
            ),
            "q_tail_avg": float(statistics.mean(q_tail)) if q_tail else None,
            "task_e2e_ms_avg": float(statistics.mean(task_e2e)) if task_e2e else 0.0,
            "task_e2e_ms_p50": self._percentile(task_e2e, 0.50),
            "task_e2e_ms_p90": self._percentile(task_e2e, 0.90),
            "task_e2e_ms_p95": self._percentile(task_e2e, 0.95),
            "task_e2e_ms_p99": self._percentile(task_e2e, 0.99),
            "decode_e2e_ms_avg": float(statistics.mean(decode_e2e)) if decode_e2e else 0.0,
            "decode_e2e_ms_p50": self._percentile(decode_e2e, 0.50),
            "decode_e2e_ms_p90": self._percentile(decode_e2e, 0.90),
            "decode_e2e_ms_p95": self._percentile(decode_e2e, 0.95),
            "decode_e2e_ms_p99": self._percentile(decode_e2e, 0.99),
            "request_e2e_ms_avg": float(statistics.mean(request_e2e)) if request_e2e else 0.0,
            "request_e2e_ms_p50": self._percentile(request_e2e, 0.50),
            "request_e2e_ms_p90": self._percentile(request_e2e, 0.90),
            "request_e2e_ms_p95": self._percentile(request_e2e, 0.95),
            "request_e2e_ms_p99": self._percentile(request_e2e, 0.99),
            "ttft_ms_avg": float(statistics.mean(ttft)) if ttft else 0.0,
            "ttft_ms_p50": self._percentile(ttft, 0.50),
            "ttft_ms_p90": self._percentile(ttft, 0.90),
            "ttft_ms_p95": self._percentile(ttft, 0.95),
            "ttft_ms_p99": self._percentile(ttft, 0.99),
            "decode_ttft_ms_avg": float(statistics.mean(decode_ttft)) if decode_ttft else 0.0,
            "decode_ttft_ms_p50": self._percentile(decode_ttft, 0.50),
            "decode_ttft_ms_p90": self._percentile(decode_ttft, 0.90),
            "decode_ttft_ms_p95": self._percentile(decode_ttft, 0.95),
            "decode_ttft_ms_p99": self._percentile(decode_ttft, 0.99),
            "tpot_ms_avg": float(statistics.mean(tpot)) if tpot else 0.0,
            "tpot_ms_p50": self._percentile(tpot, 0.50),
            "tpot_ms_p90": self._percentile(tpot, 0.90),
            "tpot_ms_p95": self._percentile(tpot, 0.95),
            "tpot_ms_p99": self._percentile(tpot, 0.99),
            "arrival_lag_ms_avg": float(statistics.mean(arrival_lag)) if arrival_lag else 0.0,
            "arrival_lag_ms_p95": self._percentile(arrival_lag, 0.95),
            "overlap_prefill_first_draft_avg": (
                float(statistics.mean(overlap_prefill_first_draft))
                if overlap_prefill_first_draft
                else 0.0
            ),
            "prefill_ms_avg": float(statistics.mean(prefill_ms)) if prefill_ms else 0.0,
            "first_draft_ms_avg": (
                float(statistics.mean(first_draft_ms)) if first_draft_ms else 0.0
            ),
            "local_prefill_ms_avg": (
                float(statistics.mean(local_prefill_ms)) if local_prefill_ms else 0.0
            ),
            "local_decode_per_token_ms_avg": (
                float(statistics.mean(local_decode_per_token_ms))
                if local_decode_per_token_ms
                else 0.0
            ),
            "push_ms_avg": float(statistics.mean(push_ms)) if push_ms else 0.0,
            "pull_ms_avg": float(statistics.mean(pull_ms)) if pull_ms else 0.0,
            "prefill_first_draft_overlap_ms_avg": (
                float(statistics.mean(prefill_first_draft_overlap_ms))
                if prefill_first_draft_overlap_ms
                else 0.0
            ),
            "prefill_wait_after_first_draft_ms_avg": (
                float(statistics.mean(prefill_wait_after_first_draft_ms))
                if prefill_wait_after_first_draft_ms
                else 0.0
            ),
            "slo": evaluate_slo(records, wallclock_s=wallclock_s, dataset=self.args.dataset),
        }
        summary_path = os.path.join(self.args.exp_name, "edge_metrics_summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=True)
        self.color_print(f"[METRICS] wrote summary: {summary_path}", 2)

    def _assigned_samples(self, samples, proc_id):
        workers = max(1, int(getattr(self.args, "num_drafts", 1)))
        assignment = getattr(self.args, "dataset_assignment", "shard")
        if assignment == "assign":
            path = os.path.join(os.path.dirname(self._resolve_data_file()), f"assignment-{proc_id}.json")
            with open(path, encoding="utf-8") as stream:
                entries = json.load(stream)
            node = os.environ.get("FASTSD_FINAL_NODE", "node1")
            if any((row["final_node"], row["final_proc_id"]) != (node, proc_id) for row in entries):
                raise ValueError(f"assignment does not belong to {node}/{proc_id}: {path}")
            return [(index, {**samples[row["source_index"]], **row}) for index, row in enumerate(entries)]
        if assignment != "replicate":
            return shard_samples(samples, num_shards=workers, shard_id=proc_id,
                                 max_items=int(getattr(self.args, "max_tasks_per_draft", 0)))

        if os.environ.get("FASTSD_FINAL_METRICS") == "1":
            schedule_file = os.path.join(os.path.dirname(self._resolve_data_file()), f"arrivals-{proc_id}.json")
            with open(schedule_file, encoding="utf-8") as stream:
                schedule = json.load(stream)
            if self.args.arrival_distribution == "staggered_rr":
                node = os.environ["FASTSD_FINAL_NODE"]
                if any((r["final_node"], r["final_proc_id"]) != (node, proc_id) for r in schedule):
                    raise ValueError(f"invalid staggered_rr ownership in {schedule_file}")
                return [(i, {**samples[r["source_index"]], **r}) for i, r in enumerate(schedule)]
            if len(schedule) != len(samples):
                raise ValueError(f"dataset and arrival plan disagree: {schedule_file}")
        else:
            dist = getattr(self.args, "arrival_distribution", "immediate")
            if dist == "poisson":
                offsets = poisson_arrival_offsets(
                    len(samples), float(self.args.arrival_rate) / workers, int(self.args.arrival_seed) + proc_id
                )
            elif dist in PACED_ARRIVAL_DISTRIBUTIONS:
                if paced_series_offsets is None:
                    raise RuntimeError("src.arrival.paced_series_offsets is required for paced arrival modes")
                all_offsets = paced_series_offsets(
                    len(samples) * workers,
                    float(self.args.arrival_rate),
                    mode=dist,
                    seed=int(self.args.arrival_seed),
                    num_drafts=workers,
                    min_gap_s=float(getattr(self.args, "arrival_min_gap_s", 0.0) or 0.0),
                    min_gap_ratio=getattr(self.args, "arrival_min_gap_ratio", None),
                    jitter_ratio=float(getattr(self.args, "arrival_jitter_ratio", 0.0) or 0.0),
                )
                offsets = all_offsets[proc_id::workers]
            else:
                offsets = [0.0] * len(samples)
            schedule = enumerate(offsets, start=proc_id * len(samples))
        node = os.environ.get("FASTSD_FINAL_NODE", "node1")
        assigned = []
        for index, (sample, (campaign_index, offset)) in enumerate(zip(samples, schedule, strict=True)):
            dataset = sample.get("dataset", self.args.dataset)
            request_id = replica_request_id(dataset, node, proc_id, index)
            assigned.append((index, {**sample, "sample_id": request_id, "task_id": request_id,
                                     "dataset": dataset,
                                     "source_sample_id": source_sample_id(sample, index), "source_index": index,
                                     "campaign_index": campaign_index, "scheduled_arrival_s": offset}))
        return assigned

    def _uses_timed_arrivals(self) -> bool:
        return getattr(self.args, "arrival_distribution", "immediate") in (
            "poisson",
            *PACED_ARRIVAL_DISTRIBUTIONS,
        )

    def _scheduled_offsets(self, samples, assigned):
        dist = getattr(self.args, "arrival_distribution", "immediate")
        if dist not in ("poisson", *PACED_ARRIVAL_DISTRIBUTIONS):
            return None
        rows = ([sample for _, sample in assigned]
                if getattr(self.args, "dataset_assignment", "shard") in {"replicate", "assign"} else samples)
        if rows and all("scheduled_arrival_s" in sample for sample in rows):
            return [float(sample["scheduled_arrival_s"]) for sample in rows]
        if dist in PACED_ARRIVAL_DISTRIBUTIONS:
            if paced_series_offsets is None:
                raise RuntimeError("src.arrival.paced_series_offsets is required for paced arrival modes")
            return paced_series_offsets(
                len(rows),
                float(self.args.arrival_rate),
                mode=dist,
                seed=int(self.args.arrival_seed),
                num_drafts=max(1, int(getattr(self.args, "num_drafts", 1))),
                min_gap_s=float(getattr(self.args, "arrival_min_gap_s", 0.0) or 0.0),
                min_gap_ratio=getattr(self.args, "arrival_min_gap_ratio", None),
                jitter_ratio=float(getattr(self.args, "arrival_jitter_ratio", 0.0) or 0.0),
            )
        return poisson_arrival_offsets(len(rows), self.args.arrival_rate, self.args.arrival_seed)

    def _claim_samples(self, client, samples, proc_id, origin):
        from src.final_metrics import window_arrival_allowed

        sequence = 1
        while window_arrival_allowed(origin, 0):
            result = client._post("/draft-work/claim", {
                "run_id": os.environ["FASTSD_FINAL_RUN_ID"], "node": os.environ["FASTSD_FINAL_NODE"],
                "proc_id": proc_id, "claim_seq": sequence,
            })
            if result["status"] == "done":
                return
            if result["status"] == "wait":
                continue
            if result["status"] != "claimed":
                raise RuntimeError(f"Unexpected draft work queue status: {result['status']}")
            row = result["request"]
            yield row["campaign_index"], {**samples[row["source_index"]], **row}
            sequence += 1

    def _run_final_target_only_worker(self, samples, proc_id: int) -> None:
        from src import final_metrics
        from src.mindie_client import MindIEClient

        def format_prompt(sample, index):
            return self._sample_prompt(sample, proc_id, index)

        mindie = self.args.case == "mindie"
        vllm = self.args.case == "vllm-ar"
        if vllm:
            from src.vllm_ar import VLLMARClient

            client = VLLMARClient(self.args.server_url, timeout=self.args.request_timeout,
                                  temperature=self.args.temp, top_k=self.args.top_k, top_p=self.args.top_p)
        elif mindie:
            client = MindIEClient(self.args.server_url, timeout=self.args.request_timeout,
                                  temperature=self.args.temp, top_k=self.args.top_k, top_p=self.args.top_p)
        else:
            client = EdgeClient(self.args.server_url, timeout=self.args.request_timeout,
                                rpc_directory=self.args.exp_name,
                                simulated_transfer_delay_ms=getattr(self.args, "simulated_transfer_delay_ms", 0.0))

        def generate(prompt, task_id, seed, recorder=None):
            options = {"on_token": recorder.record} if recorder is not None else {}
            if vllm or mindie:
                return client.generate(prompt=prompt, max_tokens=self.args.max_tokens, seed=seed, **options)
            if recorder is not None:
                options["on_input"] = lambda at, count: recorder.progress("input", at, input_token_count=count)
            result = client.generate_autoregressive(prompt=prompt, task_id=task_id, max_tokens=self.args.max_tokens, **options)
            if result.get("status") != "ok":
                raise RuntimeError(result.get("error") or "target-only generation failed")
            return result

        try:
            indexed = self._assigned_samples(samples, proc_id)
            for warmup_idx in range(self.args.warmup_requests):
                prompt, _ = format_prompt(samples[0], 0)
                generate(prompt, f"warmup-{proc_id}-{warmup_idx}",
                         self.args.seed + proc_id * self.args.warmup_requests + warmup_idx)
            final_metrics.record_worker_gamma(self.args.exp_name, proc_id, None)
            origin = final_metrics.await_measurement(self.args.exp_name, proc_id)
            if self.args.arrival_distribution == "staggered_rr":
                indexed = final_metrics.issue_open_loop(self.args.exp_name, proc_id, indexed, origin)
            for index, sample in indexed:
                scheduled = float(sample["scheduled_arrival_s"])
                if not final_metrics.window_arrival_allowed(origin, scheduled):
                    break
                remaining = origin + scheduled - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
                started = time.monotonic()
                started_epoch = time.time()
                if not final_metrics.begin_window_request(self.args.exp_name, proc_id, sample, origin,
                                                          started_epoch=started_epoch):
                    break
                record = {
                    "sample_id": sample["sample_id"], "campaign_index": sample["campaign_index"],
                    "dataset": sample.get("dataset", self.args.dataset),
                    "proc_id": proc_id, "scheduled_arrival_s": scheduled,
                    "actual_arrival_s": started - origin,
                    "arrival_lag_ms": elapsed_ms(origin + scheduled, started),
                    "processing_start_epoch_s": started_epoch,
                    "latency_basis": "offered_arrival", "ttft_basis": final_metrics.TTFT_BASIS,
                    "latency_source": "vllm_openai_stream" if vllm else "mindie_tgi_stream" if mindie else "edge_stream",
                }
                try:
                    prompt, task_id = format_prompt(sample, index)
                    recorder = final_metrics.TokenRecorder(self.args.exp_name, proc_id, sample, origin,
                                                           worker_start=started)
                    result = generate(prompt, task_id, self.args.seed + sample["campaign_index"], recorder)
                    first = result.pop("edge_first_token_monotonic_s")
                    finished = result.pop("edge_completion_monotonic_s")
                    recorder.rpc("ar", finished, result)
                    release = origin + scheduled
                    token_count = result["generated_tokens"]
                    record.update(
                        result, task_id=task_id, success=True,
                        ttft_ms=elapsed_ms(started, first) if first is not None else None,
                        arrival_ttft_ms=elapsed_ms(release, first) if first is not None else None,
                        tpot_ms=elapsed_ms(first, finished) / (token_count - 1)
                        if first is not None and token_count > 1 else None,
                        e2e_ms=elapsed_ms(release, finished),
                        service_e2e_ms=elapsed_ms(started, finished),
                        service_ttft_ms=elapsed_ms(started, first) if first is not None else None,
                        completion_epoch_s=started_epoch + finished - started,
                        reference=sample.get("reference", sample.get("answer")),
                    )
                except Exception as exc:
                    record.update(status=final_metrics.window_stop_status(exc), success=False, completion_epoch_s=time.time(),
                                  error_type=type(exc).__name__, error=str(exc))
                final_metrics.record_request(self.args.exp_name, proc_id, record)
        finally:
            client.close()

    def _run_target_only_ar_worker(self, samples, proc_id: int, arrival_origin=None) -> None:
        """Run one concurrent AR edge worker without loading a draft model."""
        from src.common_metrics import IO_STALL_NOT_APPLICABLE

        client = EdgeClient(
            self.args.server_url,
            timeout=self.args.request_timeout,
            simulated_transfer_delay_ms=getattr(self.args, "simulated_transfer_delay_ms", 0.0),
            clock_uncertainty_limit_ms=float(getattr(self.args, "timing_max_clock_uncertainty_ms", 100.0)),
        )
        try:
            health = client.health()
            if health.get("status") not in {"ok", "healthy"}:
                raise RuntimeError(f"Cloud service health check failed: {health}")
            indexed_samples = self._assigned_samples(samples, proc_id)
            arrival_offsets = self._scheduled_offsets(samples, indexed_samples)
            seed_everything(42 + proc_id)
            records = []
            for local_idx, (global_idx, sample) in enumerate(indexed_samples):
                scheduled_arrival_s = 0.0
                arrival_lag_ms = 0.0
                actual_arrival_s = None
                if arrival_offsets is not None and arrival_origin is not None:
                    scheduled_arrival_s = float(arrival_offsets[global_idx])
                    remaining_s = scheduled_arrival_s - (time.monotonic() - arrival_origin)
                    if remaining_s > 0:
                        time.sleep(remaining_s)
                    actual_arrival_s = time.monotonic() - arrival_origin
                started = time.monotonic()
                started_epoch = time.time()
                prompt, task_id = self._sample_prompt(sample, proc_id, local_idx)
                if getattr(self.args, "specedge_comparison", False):
                    from baselines.specedge.integration.dataset_adapter import ADAPTERS

                    prompt = ADAPTERS[sample.get("dataset", self.args.dataset)].build_prompt(
                        sample, self._comparison_tokenizer, chat=self._comparison_chat,
                    )
                if actual_arrival_s is not None:
                    arrival_lag_ms = max(0.0, (started - arrival_origin - scheduled_arrival_s) * 1000.0)
                response = client.generate_autoregressive(
                    prompt=prompt, task_id=task_id, max_tokens=self.args.max_tokens
                )
                finished = response["edge_completion_monotonic_s"]
                first_token_at = response.get("edge_first_token_monotonic_s")
                e2e_ms = elapsed_ms(started, finished)
                output_tokens = int(response.get("output_tokens", response.get("generated_tokens", 0)) or 0)
                ttft, tpot, ttft_fallback = request_latency(
                    e2e_ms,
                    elapsed_ms(started, first_token_at) if first_token_at is not None else None,
                    output_tokens,
                    fallback_to_e2e=False,
                )
                records.append({
                    "sample_id": task_id,
                    "task_id": task_id,
                    "proc_id": int(proc_id),
                    "success": response.get("success", response.get("status") == "ok"),
                    "status": response.get("status", "ok"),
                    "ttft_ms": ttft,
                    "ttft_fallback_to_e2e": ttft_fallback,
                    "tpot_ms": tpot,
                    "e2e_ms": e2e_ms,
                    "request_e2e_ms": e2e_ms,
                    "latency_basis": "edge_request_start_to_edge_first_output",
                    "latency_source": "edge_stream",
                    "queue_wait_ms": response.get("queue_wait_ms"),
                    "generated_tokens": output_tokens,
                    "output_tokens": output_tokens,
                    "output_token_ids": response.get("output_token_ids", []),
                    "output_text": response.get("output_text", ""),
                    "reference": sample.get("reference", sample.get("answer")),
                    "scheduled_arrival_s": scheduled_arrival_s,
                    "actual_arrival_s": actual_arrival_s,
                    "arrival_lag_ms": arrival_lag_ms,
                    "processing_start_monotonic_s": started,
                    "processing_start_epoch_s": started_epoch,
                    "first_token_monotonic_s": first_token_at,
                    "first_token_epoch_s": started_epoch + (first_token_at - started) if first_token_at is not None else None,
                    "completion_monotonic_s": finished,
                    "completion_epoch_s": started_epoch + (finished - started),
                    "request_id": response.get("request_id"),
                    "retry_count": response.get("retry_count", 0),
                    "replayed": response.get("replayed", False),
                    "draft_metrics": "n/a",
                    "verify_metrics": "n/a",
                    **IO_STALL_NOT_APPLICABLE,
                })
            with open(self._metrics_path(proc_id), "w", encoding="utf-8") as stream:
                for record in records:
                    stream.write(json.dumps(record, ensure_ascii=True) + "\n")
        finally:
            client.close()

    def _eval_target_only_ar(self) -> None:
        """Run concurrent target-only AR edge workers and emit common metrics."""
        from src.common_metrics import summarize_requests

        os.makedirs(self.args.exp_name, exist_ok=True)
        existing_metrics = glob.glob(os.path.join(self.args.exp_name, "edge_metrics_proc*.jsonl"))
        if existing_metrics:
            raise FileExistsError(
                "refusing to overwrite existing Edge metrics; use a new exp_name: "
                + ", ".join(sorted(existing_metrics))
            )
        if getattr(self.args, "specedge_comparison", False):
            self._prepare_comparison_tokenizer()
        num_workers = max(1, int(getattr(self.args, "num_drafts", 1)))
        run_started_epoch = time.time()
        run_started = time.monotonic()
        arrival_origin = run_started if self._uses_timed_arrivals() else None
        final_run = os.environ.get("FASTSD_FINAL_METRICS") == "1"
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
            if final_run:
                sample_cache = {}
                futures = [executor.submit(self._run_final_target_only_worker,
                                           self._load_worker_samples(proc_id, cache=sample_cache), proc_id)
                           for proc_id in range(num_workers)]
            else:
                samples = self._load_worker_samples(0)
                futures = [executor.submit(self._run_target_only_ar_worker, samples, proc_id, arrival_origin)
                           for proc_id in range(num_workers)]
            errors = []
            for future in futures:
                try:
                    future.result()
                except BaseException as exc:
                    errors.append(exc)
        if final_run:
            if errors:
                raise errors[0]
            return  # final_report.py consumes the incremental request CSVs.
        wallclock = max(0.0, time.monotonic() - run_started)
        run_finished_epoch = time.time()
        records = []
        for path in sorted(glob.glob(os.path.join(self.args.exp_name, "edge_metrics_proc*.jsonl"))):
            with open(path, encoding="utf-8") as stream:
                records.extend(json.loads(line) for line in stream if line.strip())
        summary = summarize_requests(
            records,
            method="ar",
            dataset=self.args.dataset,
            workload_hash=str(getattr(self.args, "workload_hash", "") or ""),
            run_id=os.path.basename(self.args.exp_name.rstrip("/")),
            wallclock_s=wallclock,
            concurrency=num_workers,
            arrival_distribution=getattr(self.args, "arrival_distribution", "immediate"),
            extra={
                "case": "ar",
                "benchmark_start_epoch_s": run_started_epoch,
                "benchmark_end_epoch_s": run_finished_epoch,
                "latency_source": "edge_stream",
                "active_edge_workers": len({record["proc_id"] for record in records}),
                "server_sched_mode": "target-only",
                "draft_model_loaded": False,
                "draft_metrics": "n/a",
                "verify_metrics": "n/a",
                "prefetch": "disabled",
                "offload": "disabled",
                "tok_per_s": (sum(r.get("generated_tokens", 0) for r in records) / wallclock if wallclock > 0 else 0.0),
            },
        )
        with open(os.path.join(self.args.exp_name, "edge_metrics_summary.json"), "w", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2, ensure_ascii=True)
        if errors:
            raise RuntimeError(f"{len(errors)} AR edge worker(s) failed: {errors[0]}")

    def eval(self):
        if self.is_target_only_ar:
            self._eval_target_only_ar()
            return
        configure_spawn_executable()
        if getattr(self.args, "edge_backend", "cuda") == "cuda" and torch.cuda.is_available():
            torch.cuda.init()
        torch.multiprocessing.set_start_method("spawn", force=True)
        existing_metrics = glob.glob(
            os.path.join(self.args.exp_name, "edge_metrics_proc*.jsonl")
        )
        if existing_metrics:
            raise FileExistsError(
                "refusing to overwrite existing Edge metrics; use a new exp_name: "
                + ", ".join(sorted(existing_metrics))
            )

        # 启动多个边缘 draft 进程，每个进程独立 session_id
        wallclock_start = time.monotonic()
        self._benchmark_start_epoch_s = time.time()
        processes = []
        arrival_barrier = None
        arrival_start_time = None
        ctx = mp.get_context("spawn")
        if self._uses_timed_arrivals() and self.args.num_drafts > 1:
            arrival_barrier = ctx.Barrier(self.args.num_drafts)
            arrival_start_time = ctx.Value("d", 0.0)
        edge_batch_size = int(getattr(self.args, "edge_batch_size", 1))
        max_inflight = int(getattr(self.args, "edge_max_inflight_per_slot", 1))
        if edge_batch_size < 1 or max_inflight < 1:
            raise ValueError("--edge_batch_size and --edge_max_inflight_per_slot must be >= 1")
        if edge_batch_size == 1 and max_inflight > 1:
            raise ValueError("--edge_max_inflight_per_slot > 1 requires --edge_batch_size > 1")
        if edge_batch_size > 1:
            if os.environ.get("FASTSD_COW_DRAFT") == "1":
                raise ValueError("FASTSD_COW_DRAFT cannot be combined with --edge_batch_size > 1")
            if BatchedDraftEngine is None or partition_proc_ids is None:
                raise RuntimeError("src.batched_draft is required when --edge_batch_size > 1")
            engines = self._effective_edge_batch_workers()
            slots = self.args.num_drafts
            if engines > slots:
                if engines != 2 * slots or max_inflight not in (1, 2):
                    raise ValueError("shared slots require two engines per slot and one or two in-flight requests")
                # Both copies must load before any shared slot signals ready.
                arrival_barrier = ctx.Barrier(engines)
                slices = [[i % slots] for i in range(engines)]
                self._slot_queues = [ctx.Queue() for _ in range(slots)]
                self._slot_turns = {}
                if max_inflight == 1:
                    for pid in range(slots):
                        pair = (ctx.Event(), ctx.Event())
                        pair[0].set()
                        self._slot_turns[pid] = pair
            else:
                slices = partition_proc_ids(slots, engines)
            for worker_idx, proc_ids in enumerate(slices):
                proc = ctx.Process(
                    target=self.run_draft_engine_process,
                    args=(self.tokenizer, worker_idx, proc_ids, arrival_barrier, arrival_start_time),
                )
                proc.start()
                processes.append(proc)
        else:
            for proc_id in range(self.args.num_drafts):
                proc = ctx.Process(
                    target=self.run_draft_process_http,
                    args=(self.tokenizer, proc_id, arrival_barrier, arrival_start_time),
                )
                proc.start()
                processes.append(proc)

        for proc in processes:
            proc.join()

        self._benchmark_end_epoch_s = time.time()
        self._write_summary(max(0.0, time.monotonic() - wallclock_start))
        failed = [proc.exitcode for proc in processes if proc.exitcode != 0]
        if failed:
            raise RuntimeError(f"{len(failed)} draft process(es) failed with exit codes {failed}")

    def _resolve_data_file(self) -> str:
        from src.evaluation import DATASET_FILES

        if self.args.dataset_file:
            return self.args.dataset_file
        if self.args.dataset not in DATASET_FILES:
            raise ValueError(f"Unsupported dataset: {self.args.dataset}")

        if os.path.isdir(self.args.data_path):
            return os.path.join(self.args.data_path, DATASET_FILES[self.args.dataset])
        return self.args.data_path

    def _load_worker_samples(self, proc_id, *, cache=None):
        from pathlib import Path
        from src.experiment_datasets import worker_dataset

        source = Path(self._resolve_data_file())
        dataset = worker_dataset(source.parent, self.args.dataset, proc_id,
                                 max(1, int(getattr(self.args, "num_drafts", 1))))
        if dataset != self.args.dataset:
            source = source.with_name(f"{dataset}.jsonl")
        if cache is not None and source in cache:
            return cache[source]
        with source.open(encoding="utf-8") as stream:
            samples = [{**json.loads(line), "dataset": dataset} for line in stream if line.strip()]
        if cache is not None:
            cache[source] = samples
        return samples

    @torch.no_grad()
    def run_draft_engine_process(
        self,
        tokenizer,
        worker_idx: int,
        proc_ids: list[int],
        arrival_barrier=None,
        arrival_start_time=None,
        online_work=None,
    ):
        """Host one shared micro-batching draft engine for a slice of logical slots."""
        if not proc_ids:
            return
        from src.experiment_devices import configured_worker_devices

        devices = configured_worker_devices(self.args.num_drafts) if online_work is None else None
        if devices is not None:
            assigned = {devices[pid] for pid in proc_ids}
            if len(assigned) != 1:
                raise ValueError(f"batched engine {worker_idx} requires one device per shard, got {sorted(assigned)}")
            device = next(iter(assigned))
        elif getattr(self.args, "edge_use_cpu", False):
            device = "cpu"
        else:
            device_index = worker_idx % self.args.edge_gpus + self.args.edge_gpu_start
            device = f"{getattr(self.args, 'edge_backend', 'cuda')}:{device_index}"
        if device.startswith("npu:"):
            from src.runtime import accelerator_runtime

            accelerator_runtime(device).set_device(device)
        pin_info: dict[str, Any] | None = None
        if device == "cpu" and bool(getattr(self.args, "edge_pin_numa", False)) and pin_worker_numa is not None:
            pin_info = pin_worker_numa(
                worker_idx,
                self._effective_edge_batch_workers(),
                int(getattr(self.args, "edge_threads", 0) or 0),
            )
            self.color_print(f"[EdgeEngine {worker_idx}] NUMA pin: {pin_info}", 3)
        if device == "cpu" or device.startswith("npu:"):
            configure_torch_threads(self.args.edge_threads)
        self.color_print(
            f"[EdgeEngine {worker_idx}] loading shared draft model on {device} for slots {proc_ids[0]}..{proc_ids[-1]}",
            3,
        )
        draft_model = self._load_draft_model(self.args.draft_model, device)
        verify_method = str(getattr(self.args, "verify_method", "rejection")).lower()
        draft_top_k = int(getattr(self.args, "draft_top_k", 64))
        draft_cache_top_k = draft_top_k if verify_method == "rejection" else self.args.top_k
        draft_cache_top_p = 0.0 if verify_method == "rejection" else self.args.top_p
        samples_log = None
        if os.environ.get("FASTSD_FINAL_METRICS") == "1":
            samples_log = open(os.path.join(self.args.exp_name, f"draft-samples-{worker_idx}.csv"),
                               "x", encoding="utf-8", buffering=1)
            samples_log.write("timestamp_epoch_s,engine,regular_tokens,proactive_tokens,greedy_probes\n")

        def record_samples(normal, proactive, probes):
            samples_log.write(f"{time.time()},{worker_idx},{normal},{proactive},{probes}\n")

        engine = BatchedDraftEngine(
            draft_model,
            on_samples=record_samples if samples_log else None,
            vocab_size=self.args.vocab_size,
            temperature=self.args.temp,
            top_k=draft_cache_top_k,
            top_p=draft_cache_top_p,
            exact_top_k=(verify_method == "rejection"),
            max_batch_size=int(getattr(self.args, "edge_batch_size", 1)),
            wait_ms=self.args.edge_batch_wait_ms,
            token_budget=int(getattr(self.args, "edge_batch_token_budget", 2048)),
            attention_backend="sdpa_per_sequence",
        )
        if hasattr(self, "_slot_queues"):
            os.environ["FASTSD_SHARED_SLOT"] = "1"
            self._primary_engine = worker_idx < self.args.num_drafts
        errors: list[tuple[int, BaseException]] = []
        error_lock = threading.Lock()
        threads: list[threading.Thread] = []

        def run_slot(pid: int) -> None:
            try:
                self.run_draft_process_http(
                    tokenizer,
                    pid,
                    arrival_barrier,
                    arrival_start_time,
                    online_work=online_work,
                    draft_engine=engine,
                    shared_draft_model=draft_model,
                )
            except BaseException as exc:
                with error_lock:
                    errors.append((pid, exc))

        term_event = threading.Event()
        prev_sigterm = None
        install_sigterm = (
            hasattr(signal, "SIGTERM")
            and threading.current_thread() is threading.main_thread()
        )
        if install_sigterm:
            def _handle_sigterm(_signum, _frame) -> None:
                term_event.set()
            prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, _handle_sigterm)

        def _flush_stats(*, timeout: float | None = 1.0, terminated: bool = False) -> None:
            exp_dir = getattr(self.args, "exp_name", None)
            if not exp_dir or not os.path.isdir(exp_dir):
                return
            stats = engine.stats(timeout=timeout)
            if stats is None:
                return
            stats.update(
                worker_idx=int(worker_idx),
                pid=os.getpid(), process_cpu_s=time.process_time(),
                device=device,
                threads=int(torch.get_num_threads()),
                proc_ids=list(proc_ids),
                max_inflight_per_slot=int(getattr(self.args, "edge_max_inflight_per_slot", 1)),
                pin_numa=bool(getattr(self.args, "edge_pin_numa", False)),
                pin_info=pin_info,
                terminated_by_signal=bool(terminated),
                updated_epoch_s=time.time(),
            )
            stats_path = os.path.join(exp_dir, f"edge_batch_stats_worker{worker_idx}.json")
            tmp_path = f"{stats_path}.tmp"
            try:
                with open(tmp_path, "w", encoding="utf-8") as handle:
                    json.dump(stats, handle, ensure_ascii=True)
                os.replace(tmp_path, stats_path)
            except OSError:
                try:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
                except OSError:
                    pass

        try:
            _flush_stats()
            for pid in proc_ids:
                thread = threading.Thread(
                    target=run_slot, args=(pid,), name=f"draft-slot-{pid}", daemon=True
                )
                thread.start()
                threads.append(thread)
            last_flush = time.monotonic()
            while any(t.is_alive() for t in threads):
                if term_event.wait(timeout=0.5):
                    break
                now = time.monotonic()
                if now - last_flush >= 15.0:
                    _flush_stats(timeout=0.5, terminated=False)
                    last_flush = now
            if not term_event.is_set():
                for thread in threads:
                    thread.join()
        finally:
            terminated = term_event.is_set()
            _flush_stats(timeout=1.5 if terminated else None, terminated=terminated)
            if terminated:
                # Exit immediately after flushing stats without closing the
                # engine or triggering Python ThreadPoolExecutor teardown;
                # otherwise live daemon slot threads wake up with shutdown
                # RuntimeErrors and append spurious post-cutoff failure rows.
                for stream in (sys.stdout, sys.stderr):
                    try:
                        stream.flush()
                    except Exception:
                        pass
                os._exit(0)
            engine.close(timeout=30.0)
            if samples_log:
                samples_log.close()
            if install_sigterm and prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)

        if errors:
            pid, exc = errors[0]
            raise RuntimeError(f"draft slot {pid} failed inside engine {worker_idx}: {exc}") from exc

    @torch.no_grad()
    def run_draft_process_http(
        self,
        tokenizer,
        proc_id: int,
        arrival_barrier=None,
        arrival_start_time=None,
        online_work=None,
        *,
        draft_engine=None,
        shared_draft_model=None,
        lane_id: int = 0,
        shared_stream=None,
        shared_arrival_offsets=None,
        shared_arrival_origin=None,
        shared_worker_gamma=None,
        shared_timing_protocol=None,
        shared_clock_client=None,
    ):
        """Run one draft worker and always close each task's HTTP executor."""

        executor_holder: Dict[str, Any] = {}
        primary_exc: BaseException | None = None
        try:
            return self._run_draft_process_http_impl(
                tokenizer,
                proc_id,
                arrival_barrier,
                arrival_start_time,
                executor_holder,
                online_work,
                draft_engine=draft_engine,
                shared_draft_model=shared_draft_model,
                lane_id=lane_id,
                shared_stream=shared_stream,
                shared_arrival_offsets=shared_arrival_offsets,
                shared_arrival_origin=shared_arrival_origin,
                shared_worker_gamma=shared_worker_gamma,
                shared_timing_protocol=shared_timing_protocol,
                shared_clock_client=shared_clock_client,
            )
        except BaseException as exc:
            primary_exc = exc
            raise
        finally:
            siblings = executor_holder.get("sibling_lanes")
            sibling_exc: BaseException | None = None
            if siblings is not None:
                sibling_threads, sibling_errors, slot_stream, on_exhausted = siblings
                for thread in sibling_threads:
                    thread.join()
                if sibling_errors:
                    sibling_exc = sibling_errors[0]
                elif primary_exc is None and slot_stream.exhausted and on_exhausted is not None:
                    try:
                        on_exhausted()
                    except BaseException as exc:
                        sibling_exc = exc
            executor = executor_holder.get("executor")
            if executor is not None:
                _shutdown_executor(executor, wait=True)
            client = executor_holder.get("client")
            if client is not None:
                client.close()
            if primary_exc is None and sibling_exc is not None:
                raise sibling_exc

    def _run_draft_process_http_impl(
        self,
        tokenizer,
        proc_id: int,
        arrival_barrier=None,
        arrival_start_time=None,
        executor_holder: Dict[str, Any] | None = None,
        online_work=None,
        *,
        draft_engine=None,
        shared_draft_model=None,
        lane_id: int = 0,
        shared_stream=None,
        shared_arrival_offsets=None,
        shared_arrival_origin=None,
        shared_worker_gamma=None,
        shared_timing_protocol=None,
        shared_clock_client=None,
    ):
        from src.common_metrics import IOStall
        from src import final_metrics
        from src.progress_control import specedge_draft_depth

        final_run = online_work is None and final_metrics.enabled()
        specedge_context = getattr(self.args, "specedge_max_context", None)
        specedge = specedge_context is not None
        validate_chain = getattr(self.args, "validate_chain", False)
        worker_gamma = int(self.args.gamma)
        if online_work is None:
            worker_gamma = worker_gammas(worker_gamma, self.args.num_drafts)[proc_id]
        central = online_work is None and getattr(self.args, "dataset_assignment", "shard") == "central"
        if central and not (final_run and (os.environ.get("FASTSD_WINDOW_DURATION_S")
                                          or os.environ.get("FASTSD_FULL_DATASET") == "1")):
            raise ValueError("central draft assignment requires a timed or full-dataset final experiment")

        # NPU card masks are applied by the launcher. Workers use logical ordinals.
        from src.experiment_devices import configured_worker_devices

        devices = configured_worker_devices(self.args.num_drafts) if online_work is None else None
        if devices is not None:
            device = devices[proc_id]
        elif getattr(self.args, "edge_use_cpu", False):
            device = "cpu"
        else:
            device_index = proc_id % self.args.edge_gpus + self.args.edge_gpu_start
            device = f"{getattr(self.args, 'edge_backend', 'cuda')}:{device_index}"
        if device.startswith("npu:") and draft_engine is None:
            from src.runtime import accelerator_runtime

            accelerator_runtime(device).set_device(device)
        if draft_engine is None:
            if device == "cpu" or device.startswith("npu:"):
                configure_torch_threads(getattr(self.args, "edge_threads", None))
            self.color_print(f"[Edge {proc_id}] loading draft model on {device}", 3)
            draft_model = self._load_draft_model(self.args.draft_model, device)
        else:
            draft_model = shared_draft_model if shared_draft_model is not None else draft_engine.model
        sampling_device = draft_model.device
        if device.startswith("npu:"):
            from src.speculative_sampling import seeded_sampling_device

            sampling_device = seeded_sampling_device(sampling_device)

        client = EdgeClient(
            self.args.server_url,
            timeout=self.args.request_timeout,
            simulated_transfer_delay_ms=getattr(self.args, "simulated_transfer_delay_ms", 0.0),
            rpc_directory=self.args.exp_name if final_run else None,
            timing_priority=bool(
                getattr(self.args, "enable_latency_priority", False)
                and self.args.server_sched_mode == "fastsd"
            ),
            clock_uncertainty_limit_ms=float(getattr(self.args, "timing_max_clock_uncertainty_ms", 10.0)),
            clock_recovery_log=os.path.join(
                self.args.exp_name,
                f"clock-recovery-proc{proc_id}.jsonl" if lane_id == 0 else f"clock-recovery-proc{proc_id}-lane{lane_id}.jsonl",
            ),
        )
        if executor_holder is not None:
            executor_holder["client"] = client
        max_inflight = int(getattr(self.args, "edge_max_inflight_per_slot", 1))
        if lane_id > 0:
            if shared_worker_gamma is not None:
                worker_gamma = int(shared_worker_gamma)
            timing_protocol = bool(
                shared_timing_protocol
                if shared_timing_protocol is not None
                else client.timing_priority
            )
            if timing_protocol and (
                shared_clock_client is None or not client.copy_clock_calibration_from(shared_clock_client)
            ):
                client.synchronize_clock(samples=5)
            indexed_samples = shared_stream
            arrival_offsets = shared_arrival_offsets
            arrival_origin = shared_arrival_origin
            log_lock = shared_stream.log_lock
        else:
            health = client.health()
            if health.get("status") not in {"ok", "healthy"}:
                raise RuntimeError(f"Cloud service health check failed: {health}")
            if validate_chain and (not health.get("validate_chain") or
                                   health.get("server_sched_mode") != self.args.server_sched_mode):
                raise RuntimeError("Validate requires matching Edge and Target protocols and schedulers")
            timing_protocol = bool(
                getattr(self.args, "enable_latency_priority", False)
                and self.args.server_sched_mode == "fastsd"
            )
            if timing_protocol:
                clock_info = client.synchronize_clock(samples=5)
                max_uncertainty_ms = float(
                    getattr(self.args, "timing_max_clock_uncertainty_ms", 10.0)
                )
                if max_uncertainty_ms > 0 and clock_info["clock_uncertainty_ns"] > max_uncertainty_ms * 1_000_000:
                    raise RuntimeError(
                        "clock calibration uncertainty exceeds configured limit: "
                        f"{clock_info['clock_uncertainty_ns'] / 1_000_000:.3f}ms > {max_uncertainty_ms:.3f}ms"
                    )

            if online_work is None:
                samples = self._load_worker_samples(proc_id)

                if getattr(self.args, "specedge_comparison", False):
                    self._prepare_comparison_tokenizer()
                self._warmup_stateful_requests(
                    client, draft_model, tokenizer, samples, proc_id,
                    sampling_device=sampling_device, draft_engine=draft_engine,
                )
            client.reset_transport_stats()
            primary = getattr(self, "_primary_engine", True)
            if primary and (final_run or (online_work is None and os.environ.get("FASTSD_WORKER_GAMMAS"))):
                final_metrics.record_worker_gamma(self.args.exp_name, proc_id, worker_gamma)

            if online_work is not None:
                indexed_samples = online_work(proc_id)
                arrival_offsets = None
            elif central:
                arrival_offsets = None
            else:
                indexed_samples = self._assigned_samples(samples, proc_id)
                arrival_offsets = self._scheduled_offsets(samples, indexed_samples)
            arrival_origin = None
            if central or arrival_offsets is not None:
                if final_run:
                    if hasattr(self, "_slot_queues"):
                        arrival_barrier.wait()
                    arrival_origin = final_metrics.await_measurement(self.args.exp_name, proc_id, primary=primary)
                elif arrival_barrier is not None:
                    arrival_barrier.wait()
                    if proc_id == 0:
                        arrival_start_time.value = time.monotonic()
                    arrival_barrier.wait()
                    arrival_origin = float(arrival_start_time.value)
                else:
                    arrival_origin = time.monotonic()
            if central:
                indexed_samples = self._claim_samples(client, samples, proc_id, arrival_origin)
            if online_work is None and draft_engine is None:
                seed_everything(42 + proc_id)
            log_lock = nullcontext()
        processing_origin = arrival_origin if arrival_origin is not None else time.monotonic()
        if lane_id == 0 and final_run and self.args.arrival_distribution == "staggered_rr":
            options = {}
            if hasattr(self, "_slot_queues"):
                turns = self._slot_turns.get(proc_id)
                options = dict(channel=self._slot_queues[proc_id], consumers=2, primary=primary,
                               turns=turns if primary or not turns else turns[::-1])
                max_inflight = 1  # One lane per physical engine sharing the slot.
            indexed_samples = final_metrics.issue_open_loop(self.args.exp_name, proc_id, indexed_samples,
                                                           arrival_origin, **options)
        elif lane_id == 0 and (central or arrival_offsets is not None):
            # Pace the source once per slot. Sleeping inside an admitted lane
            # would count a future arrival as runnable work and block refills.
            def released(items):
                for i, row in items:
                    offset = float(row["scheduled_arrival_s"] if central else arrival_offsets[i])
                    if not final_metrics.window_arrival_allowed(arrival_origin, offset):
                        return
                    remaining_s = offset - (time.monotonic() - arrival_origin)
                    if remaining_s > 0:
                        time.sleep(remaining_s)
                    yield i, row

            indexed_samples = released(indexed_samples)
        if lane_id == 0 and draft_engine is not None and max_inflight > 1:
            slot_stream = draft_engine.open_slot(proc_id, indexed_samples)
            indexed_samples = slot_stream
            log_lock = slot_stream.log_lock
            sibling_threads: list[threading.Thread] = []
            sibling_errors: list[BaseException] = []
            sibling_err_lock = threading.Lock()
            on_exhausted = executor_holder.get("on_slot_exhausted") if executor_holder is not None else None

            def run_sibling(sib_lane: int) -> None:
                try:
                    self.run_draft_process_http(
                        tokenizer,
                        proc_id,
                        online_work=online_work,
                        draft_engine=draft_engine,
                        shared_draft_model=draft_model,
                        lane_id=sib_lane,
                        shared_stream=slot_stream,
                        shared_arrival_offsets=arrival_offsets,
                        shared_arrival_origin=arrival_origin,
                        shared_worker_gamma=worker_gamma,
                        shared_timing_protocol=timing_protocol,
                        shared_clock_client=client,
                    )
                except BaseException as exc:
                    with sibling_err_lock:
                        sibling_errors.append(exc)

            for sib_lane in range(1, max_inflight):
                thread = threading.Thread(
                    target=run_sibling, args=(sib_lane,), name=f"draft-slot-{proc_id}-lane-{sib_lane}", daemon=True
                )
                thread.start()
                sibling_threads.append(thread)
            if executor_holder is not None:
                executor_holder["sibling_lanes"] = (sibling_threads, sibling_errors, slot_stream, on_exhausted)

        prefill_timing_estimate = {}
        # Keep the proactive controller alive across requests handled by this
        # draft process.  Reinitializing it for every task prevented the
        # cooldown/probe policy from learning that a workload's overlap was
        # consistently wasted, so every task paid the cold-start probe again.
        fast_validate = validate_chain and self.args.server_sched_mode == "fastsd"
        ahead_controller = AheadController(beta=self.args.ahead_beta if fast_validate else None)
        for idx, (global_idx, sample) in enumerate(indexed_samples):
            dataset = sample.get("dataset", self.args.dataset)
            request = sample.get("online_request") if online_work is not None else None
            if request is not None and request.cancelled.is_set():
                continue
            scheduled_arrival_s = 0.0
            if central or arrival_offsets is not None:
                scheduled_arrival_s = float(sample["scheduled_arrival_s"] if central else arrival_offsets[global_idx])
                actual_arrival_s = max(0.0, time.monotonic() - arrival_origin)
            else:
                actual_arrival_s = 0.0
            request_start = time.monotonic()
            request_start_epoch = time.time()
            if final_run:
                with log_lock:
                    admitted = final_metrics.begin_window_request(
                        self.args.exp_name, proc_id, sample, arrival_origin, started_epoch=request_start_epoch
                    )
                if not admitted:
                    break
            arrival_lag_ms = max(0.0, (actual_arrival_s - scheduled_arrival_s) * 1000.0)
            DIAG.emit("request_start", task_id=sample.get("sample_id"), index=idx,
                      scheduled_arrival_s=scheduled_arrival_s, actual_arrival_s=actual_arrival_s,
                      arrival_lag_ms=arrival_lag_ms, local_t0=arrival_origin,
                      pending_arrived=None if central else diag_backlog(arrival_offsets or [], actual_arrival_s, global_idx))
            transport_before = client.snapshot_transport_stats()
            session_id = None
            approx_model_cache = None
            target_eos = False
            try:
                session_id = client.init_session()
                sampling_seed = int(self.args.seed) + int(sample.get("campaign_index", global_idx))
                if request is not None and request.seed is not None:
                    sampling_seed = request.seed
                verify_method = str(getattr(self.args, "verify_method", "rejection")).lower()
                draft_top_k = int(getattr(self.args, "draft_top_k", 64))
                draft_generator = make_generator(sampling_seed, sampling_device)
                approx_model_cache = self._make_draft_cache(
                    draft_model,
                    verify_method=verify_method,
                    draft_top_k=draft_top_k,
                    generator=draft_generator,
                    draft_engine=draft_engine,
                    slot_key=(proc_id, lane_id, global_idx, idx),
                )

                input_text, task_id = self._sample_prompt(sample, proc_id, idx)

                # input_text = 'def fib(n'  # for debug
                input_ids = (torch.tensor([request.prompt_ids], dtype=torch.long) if request is not None
                             else self._encode_input_ids(tokenizer, input_text, sample=sample)).to(draft_model.device)
                prefix = input_ids.clone()
                max_new_tokens = request.max_tokens if request is not None else self.args.max_tokens
                max_len = input_ids.shape[1] + max_new_tokens
                if specedge and (input_ids.shape[1] < 2 or max_len + worker_gamma > specedge_context):
                    raise ValueError(f"prompt={input_ids.shape[1]}, gamma={worker_gamma}, max_tokens={max_new_tokens} "
                                     f"must fit SPECEDGE_MAX_CONTEXT={specedge_context}")
                first_token_time = None
                first_token_epoch = None
                token_recorder = (final_metrics.TokenRecorder(self.args.exp_name, proc_id, sample, arrival_origin,
                                                              worker_start=request_start)
                                  if final_run else None)
                if token_recorder is not None:
                    token_recorder.progress("input", time.monotonic(), input_token_count=int(input_ids.shape[1]))
                defer_token_record = token_recorder is not None and self.args.stop_policy == "dataset"
                pipeline_enabled = bool(getattr(self.args, "enable_pipeline", True))
                proactive_enabled = bool(getattr(self.args, "enable_proactive_draft", True))
                ahead_cap = worker_gamma + 1 if specedge else self.args.ahead_max_tokens
                probe_generator = None
                if validate_chain and proactive_enabled:
                    if fast_validate and ahead_cap == 0:
                        ahead_cap = worker_gamma + 1
                    if not fast_validate:
                        probe_generator = make_generator(sampling_seed ^ 0x37A9B1D2, sampling_device)
                    ahead_cap = min(ahead_cap, worker_gamma + 1)
                overlap_prefill_first_draft = not validate_chain and (
                    timing_protocol or getattr(self.args, "overlap_prefill_first_draft", False))
                final_token = None
                reused_pending_tokens: List[int] = []
                reused_pending_prob_rows: List[torch.Tensor] = []
                current_gamma = min(worker_gamma, int(max_new_tokens))
                verify_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                if executor_holder is not None:
                    executor_holder["executor"] = verify_executor
                # ``current_time`` is a cloud scheduler protocol field (epoch time);
                # all local duration/ordering measurements use ``monotonic``.
                prefill_current_time = time.time()
                prefill_send_time_ns = time.time_ns()
                prefill_call = lambda: client.prefill(
                    session_id=session_id,
                    task_id=task_id,
                    draft_output=prefix[0].tolist(),
                    prefix_len=prefix.shape[1],
                    lag=0.0,
                    current_time=prefill_current_time,
                    gamma=current_gamma,
                    timing_required=False,
                    timing_estimate=prefill_timing_estimate if timing_protocol else None,
                    edge_send_time_ns=prefill_send_time_ns,
                )
                # Upload the prompt immediately and generate the first draft
                # once. Verify waits until both independent operations finish.
                first_round_x = None
                first_round_draft_ms = 0.0
                prefill_ms = 0.0
                prefill_first_draft_overlap_ms = 0.0
                prefill_wait_after_first_draft_ms = 0.0
                decode_start = None
                first_round_draft_started_at = None
                first_round_timings = {}
                if validate_chain:
                    # The first proposal and prompt travel together; the regular
                    # fresh-draft path below generates both tokens and q rows.
                    decode_start = time.monotonic()
                elif prefix.shape[1] < max_len:
                    if timing_protocol:
                        first_round_x, prefill_resp, first_round_timings = _run_first_draft_with_prefill(
                            verify_executor, prefill_call,
                            lambda: _timed_local_draft_generate(approx_model_cache, prefix, current_gamma),
                            overlap=True,
                            timeout=float(getattr(self.args, "request_timeout", 0.0)),
                            cancel_call=lambda: client.release_session(session_id),
                        )
                        prefill_timing_estimate = {
                            key: float(first_round_timings[key])
                            for key in ("local_prefill_s", "local_decode_per_token_s")
                            if key in first_round_timings
                        }
                    else:
                        if specedge:
                            draft_call = lambda: _timed_local_draft_generate(approx_model_cache, prefix, current_gamma)
                        else:
                            draft_call = lambda: approx_model_cache.generate(prefix, current_gamma)
                        first_round_x, prefill_resp, first_round_timings = _run_first_draft_with_prefill(
                            verify_executor,
                            prefill_call,
                            draft_call,
                            overlap=overlap_prefill_first_draft,
                            timeout=float(getattr(self.args, "request_timeout", 0.0)),
                        )
                    if timing_protocol and "cloud_send_time_ns" not in prefill_resp:
                        raise RuntimeError("FastSD Prefill response omitted cloud_send_time_ns")
                    prefill_ms = first_round_timings["prefill_ms"]
                    first_round_draft_ms = first_round_timings["first_draft_ms"]
                    prefill_first_draft_overlap_ms = first_round_timings[
                        "prefill_first_draft_overlap_ms"
                    ]
                    prefill_wait_after_first_draft_ms = first_round_timings[
                        "prefill_wait_after_first_draft_ms"
                    ]
                    first_round_draft_started_at = first_round_timings["draft_started_at"]
                    decode_start = first_round_timings["prefill_completed_at"]
                else:
                    # Keep the session protocol valid even when no decode round is
                    # requested.  This branch normally does not occur in benchmark
                    # runs (max_tokens is positive), but it avoids an unnecessary
                    # local draft call for a zero-length output.
                    prefill_start = time.monotonic()
                    try:
                        prefill_resp = _validate_prefill_response(prefill_call())
                    except BaseException:
                        _shutdown_executor(verify_executor, wait=True)
                        raise
                    prefill_completed_at = time.monotonic()
                    prefill_ms = max(0.0, (prefill_completed_at - prefill_start) * 1000.0)
                    decode_start = prefill_completed_at
                last_transport_rtt = 0.0
                if validate_chain:
                    last_pull_s = first_prefill_pull_s = first_prefill_push_s = 0.0
                else:
                    if token_recorder is not None:
                        token_recorder.rpc("prefill", prefill_resp.get("_response_received_monotonic", decode_start),
                                           prefill_resp)
                    last_pull_s = float(prefill_resp.get("pull_s", 0.0))
                    first_prefill_pull_s = last_pull_s
                    first_prefill_push_s = float(
                        first_round_timings.get("push_s", prefill_resp.get("push_s", 0.0))
                        if isinstance(first_round_timings, dict)
                        else prefill_resp.get("push_s", 0.0)
                    )
                ahead_control = ahead_controller
                ahead_generated_tokens = ahead_reused_tokens = 0
                ahead_forward_s = response_consumption_delay_s = 0.0
                ahead_forward_per_token_s = 0.0
                draft_step_s = 0.0
                effective_depths = {}
                previous_verify_wait_s = ahead_control.wait_s if fast_validate else 0.0
                reuse_hit_rounds = 0
                reuse_miss_rounds = 0
                reuse_miss_not_full_accept_rounds = 0
                sum_round_ms = 0.0
                sum_draft_ms = 0.0
                sum_wait_ms = 0.0
                sum_http_total_ms = 0.0
                sum_cloud_total_ms = 0.0
                sum_verify_ms = 0.0
                target_components = {key: 0.0 for key in (
                    "forward_gpu_ms", "batch_start_delay_ms")}
                io_stall = IOStall()
                if validate_chain:
                    queue_wait_ms = 0.0
                    prefill_queue_wait_ms = target_arrival_ns = target_completion_ns = None
                else:
                    io_stall.add(prefill_resp, allow_unmarked=True)
                    queue_wait_ms = prefill_queue_wait_ms = prefill_resp.get("target_queue_wait_ms")
                    target_arrival_ns = prefill_resp.get("cloud_arrival_time_ns")
                    target_completion_ns = prefill_resp.get("cloud_send_time_ns")
                sum_transport_rtt_ms = 0.0
                sum_push_ms = 0.0
                sum_pull_ms = 0.0
                accepted_total = 0
                drafted_total = 0
                rounds = 0
                pending_ahead_observation = None
                first_round_pending = first_round_x is not None
                while prefix.shape[1] < max_len:
                    if request is not None and request.cancelled.is_set():
                        raise InterruptedError("completion stream closed")
                    prefix_len = prefix.shape[1]
                    approx_model_cache.retain_probabilities(prefix_len - 1)
                    round_start = time.monotonic()
                    req_gamma = min(current_gamma, max_len - prefix_len)
                    if specedge or validate_chain:
                        effective_depths[req_gamma] = effective_depths.get(req_gamma, 0) + 1
                    local_decode_per_token_s = None
                    fresh_decode_tokens = 0
                    reuse_count = 0

                    # 若上一轮复用 token 不足 gamma，这里补齐到 gamma 后再发起验证。
                    if first_round_pending:
                        # The helper already produced this exact first-round state;
                        # never regenerate it after waiting for Prefill.
                        x = first_round_x
                        first_round_pending = False
                        round_start = float(first_round_draft_started_at)
                        draft_elapsed = first_round_draft_ms / 1000.0
                        local_decode_per_token_s = float(
                            first_round_timings.get(
                                "local_decode_per_token_s",
                                draft_elapsed / max(1, req_gamma),
                            )
                        )
                        fresh_decode_tokens = max(0, req_gamma - 1)
                        if not fresh_decode_tokens:
                            local_decode_per_token_s = None
                        if verify_method == "rejection":
                            start = max(0, prefix_len - 1)
                            draft_rows = approx_model_cache.probability_rows(start, start + req_gamma)[0].detach().float()
                        else:
                            draft_rows = None
                    elif reused_pending_tokens:
                        draft_started = time.monotonic()
                        reuse_count = min(len(reused_pending_tokens), req_gamma)
                        ahead_reused_tokens += reuse_count
                        reuse_tensor = torch.tensor(
                            [reused_pending_tokens[:reuse_count]],
                            device=prefix.device,
                            dtype=prefix.dtype,
                        )
                        x = torch.cat((prefix, reuse_tensor), dim=1)
                        approx_model_cache.rollback(min(
                            approx_model_cache._past_key_values.get_seq_length(), x.shape[1] - 1
                        ))
                        if reuse_count < req_gamma:
                            fresh_decode_tokens = req_gamma - reuse_count
                            synchronize(getattr(draft_model, "device", "cpu"))
                            fresh_started = time.monotonic()
                            if verify_method == "rejection":
                                x, generated_rows = approx_model_cache.generate_with_probs(
                                    x, req_gamma - reuse_count
                                )
                                draft_rows = torch.cat(
                                    [
                                        row.to(x.device).reshape(1, -1)
                                        for row in reused_pending_prob_rows[:reuse_count]
                                    ]
                                    + [generated_rows],
                                    dim=0,
                                )
                            else:
                                x = approx_model_cache.generate(x, req_gamma - reuse_count)
                                draft_rows = None
                            synchronize(getattr(draft_model, "device", "cpu"))
                            local_decode_per_token_s = (time.monotonic() - fresh_started) / fresh_decode_tokens
                        elif verify_method == "rejection":
                            draft_rows = torch.cat(
                                [
                                    row.to(x.device).reshape(1, -1)
                                    for row in reused_pending_prob_rows[:reuse_count]
                                ],
                                dim=0,
                            )
                        else:
                            draft_rows = None
                        draft_elapsed = max(0.0, time.monotonic() - draft_started)
                        # Full reuse carries no fresh decode-speed observation.
                    else:
                        draft_started = time.monotonic()
                        cached = approx_model_cache._past_key_values
                        if cached is None or cached.get_seq_length() == 0:
                            x, timing = _timed_local_draft_generate(approx_model_cache, prefix, req_gamma)
                            if validate_chain:
                                first_round_timings = timing
                                first_round_draft_ms = (time.monotonic() - draft_started) * 1000.0
                            fresh_decode_tokens = max(0, req_gamma - 1)
                            local_decode_per_token_s = timing["local_decode_per_token_s"] if fresh_decode_tokens else None
                            draft_rows = (approx_model_cache.probability_rows(
                                prefix_len - 1, prefix_len - 1 + req_gamma)[0].detach().float()
                                if verify_method == "rejection" else None)
                        else:
                            synchronize(getattr(draft_model, "device", "cpu"))
                            fresh_started = time.monotonic()
                            if verify_method == "rejection":
                                x, draft_rows = approx_model_cache.generate_with_probs(prefix, req_gamma)
                            else:
                                x, draft_rows = approx_model_cache.generate(prefix, req_gamma), None
                            synchronize(getattr(draft_model, "device", "cpu"))
                            fresh_decode_tokens = req_gamma
                            local_decode_per_token_s = (time.monotonic() - fresh_started) / req_gamma
                        draft_elapsed = max(0.0, time.monotonic() - draft_started)

                    # Credit only candidates actually consumed by this round.
                    if pending_ahead_observation is not None:
                        generated, cost, stall = pending_ahead_observation
                        ahead_control.observe(generated, reuse_count, cost, stall)
                        pending_ahead_observation = None

                    draft_prob_block = None
                    if verify_method == "rejection":
                        if draft_rows is None or int(draft_rows.shape[0]) != req_gamma:
                            raise RuntimeError(
                                "draft probability rows do not match the requested gamma"
                            )
                        sparse_ids, sparse_probs = sparse_block_from_dense(
                            draft_rows, draft_top_k
                        )
                        draft_prob_block = encode_sparse_block(sparse_ids, sparse_probs)

                    has_bridge_token = validate_chain or (pipeline_enabled and final_token is not None)
                    if validate_chain:
                        payload_tokens = x[0, prefix_len - 1:prefix_len + req_gamma].tolist()
                    elif pipeline_enabled:
                        pending_tokens = x[0, prefix_len:prefix_len + req_gamma].tolist()
                        if has_bridge_token:
                            # 发送：上一轮 final_token + 本轮 gamma 个 draft token
                            payload_tokens = [final_token] + pending_tokens
                        else:
                            # 首轮无上一轮 final_token，仅发送本轮 gamma 个 draft token
                            payload_tokens = pending_tokens
                    else:
                        # vanilla verify: send full prefix + gamma draft tokens.
                        payload_tokens = x[0, :prefix_len + req_gamma].tolist()
                    if getattr(self.args, "debug_verify_tokens", False):
                        debug_tail = 16
                        self.color_print(
                            f"[VERIFY-EDGE-SEND][pid={proc_id}][session={session_id}] "
                            f"prefix_len={prefix_len} has_bridge_token={has_bridge_token} "
                            f"tail_ids={payload_tokens[-debug_tail:]}",
                            3,
                        )

                    # Keep KV victim cost based on decode alone. Send the
                    # one-off prompt duration separately for Prefill priority.
                    if fast_validate and rounds == 0:
                        draft_lag = local_decode_per_token_s * req_gamma if fresh_decode_tokens else 0.0
                    elif first_round_draft_ms > 0 and rounds == 0:
                        draft_lag = draft_elapsed
                    else:
                        draft_lag = max(0.0, time.monotonic() - round_start)
                    send_delay_ms = max(0.0, float(getattr(self.args, "edge_send_delay_ms", 0.0) or 0.0))
                    if send_delay_ms:
                        time.sleep(send_delay_ms / 1000.0)
                    verify_future = _submit_http_call(
                        verify_executor,
                        _verify_with_ready_time,
                        client.verify,
                        session_id=session_id,
                        task_id=task_id,
                        draft_output=payload_tokens,
                        prefix_len=prefix_len,
                        lag=draft_lag,
                        current_time=time.time(),
                        gamma=req_gamma,
                        transport_rtt=last_transport_rtt,
                        tail_only=pipeline_enabled,
                        has_bridge_token=has_bridge_token,
                        validate_chain=validate_chain,
                        prompt=input_ids[0].tolist() if validate_chain and rounds == 0 else None,
                        local_prefill_s=first_round_timings.get("local_prefill_s") if fast_validate and rounds == 0 else None,
                        local_decode_per_token_s=local_decode_per_token_s,
                        fresh_decode_tokens=fresh_decode_tokens,
                        draft_timing_valid=fresh_decode_tokens > 0 and bool(local_decode_per_token_s),
                        last_pull_s=last_pull_s,
                        verify_method=verify_method,
                        sampling_seed=sampling_seed,
                        draft_prob_block=draft_prob_block,
                    )
                    if draft_engine is not None and proactive_enabled:
                        verify_future.add_done_callback(lambda _fut: draft_engine.notify_cancel())
                    if rounds > 0 or first_round_draft_ms <= 0:
                        draft_elapsed = max(0.0, time.monotonic() - round_start)
                    if getattr(self.args, "debug_pipeline", False):
                        self.color_print(
                            f"[PIPELINE-EDGE][pid={proc_id}][session={session_id}] "
                            f"send req_gamma={req_gamma} draft_ms={draft_elapsed*1000:.2f} "
                            f"transport_rtt_prev={last_transport_rtt*1000:.2f}ms "
                            f"prefix_len={prefix_len} payload_tokens={len(payload_tokens)}",
                            3,
                        )

                    # Proactive length is independently capped and benefit-gated.
                    overlap_tokens: List[int] = []
                    overlap_prob_rows: List[torch.Tensor] = []
                    overlap_prefix = x
                    ahead_rng_state = None
                    max_overlap_tokens = max(0, min(ahead_cap, max_len - x.shape[1]))
                    ahead_started = time.monotonic()
                    wait_start = time.monotonic()
                    wait_draft_steps = 0
                    if getattr(self.args, "debug_verify_tokens", False):
                        self.color_print(
                            f"[VERIFY-EDGE-WAIT-START][pid={proc_id}][session={session_id}] "
                            f"prefix_len={prefix_len} max_overlap_tokens={max_overlap_tokens}",
                            3,
                        )
                    if proactive_enabled:
                        # The first round has no previous verify wait estimate.
                        # Seed the controller with the measured cost of the
                        # current draft when its rolling ahead estimate is
                        # still empty; this lets the bounded probe make a
                        # meaningful wait-window decision on the next round.
                        if ahead_forward_per_token_s <= 0 and local_decode_per_token_s:
                            ahead_forward_per_token_s = float(local_decode_per_token_s)
                        if not specedge:
                            ahead_control.begin_round(cap=max_overlap_tokens,
                                expected_wait_s=previous_verify_wait_s, draft_s=ahead_forward_per_token_s)
                        while not verify_future.done() and len(overlap_tokens) < max_overlap_tokens:
                            if draft_engine is not None and approx_model_cache.should_defer_proactive():
                                break
                            if not specedge and not ahead_control.allow(
                                steps=len(overlap_tokens), cap=max_overlap_tokens,
                                elapsed_s=time.monotonic() - ahead_started,
                                expected_wait_s=previous_verify_wait_s,
                                draft_s=ahead_forward_per_token_s,
                            ):
                                break
                            step_started = time.monotonic()
                            DIAG.emit("ahead_step_start", task_id=task_id, prefix_len=prefix_len, step=len(overlap_tokens), round=rounds, controller_state="specedge" if specedge else ahead_control.state)
                            proactive_kwargs = (
                                {"proactive": True, "cancel_check": verify_future.done}
                                if draft_engine is not None
                                else {}
                            )
                            try:
                                if verify_method == "rejection":
                                    if validate_chain and len(overlap_tokens) == 1:
                                        ahead_rng_state = draft_generator.get_state()
                                    overlap_prefix, overlap_rows = approx_model_cache.generate_with_probs(
                                        overlap_prefix, 1,
                                        # Only the branch guess is greedy. Reusable proposals
                                        # always consume the normal draft RNG and carry q.
                                        sample_next=not (fast_validate and not overlap_tokens),
                                        generator=probe_generator if not overlap_tokens else None,
                                        **proactive_kwargs,
                                    )
                                    overlap_prob_rows.append(overlap_rows[0].detach().float())
                                else:
                                    overlap_prefix = approx_model_cache.generate(
                                        overlap_prefix, 1, **proactive_kwargs
                                    )
                            except concurrent.futures.CancelledError:
                                break
                            overlap_tokens.append(int(overlap_prefix[0, -1].item()))
                            wait_draft_steps += 1
                            step_s = time.monotonic() - step_started
                            DIAG.emit("ahead_step_end", task_id=task_id, prefix_len=prefix_len, step=len(overlap_tokens)-1, round=rounds, step_start_s=step_started, step_s=step_s, verify_done=verify_future.done())
                            ahead_forward_s += step_s
                            ahead_forward_per_token_s = (0.8 * ahead_forward_per_token_s + 0.2 * step_s
                                                         if ahead_forward_per_token_s else step_s)
                            if getattr(self.args, "debug_verify_tokens", False) and (
                                wait_draft_steps == 1
                                or wait_draft_steps % 8 == 0
                                or wait_draft_steps == max_overlap_tokens
                            ):
                                self.color_print(
                                    f"[VERIFY-EDGE-WAIT-DRAFT][pid={proc_id}][session={session_id}] "
                                    f"drafted_while_wait={wait_draft_steps} latest_token={overlap_tokens[-1]} "
                                    f"verify_done={verify_future.done()}",
                                    3,
                                )

                    if draft_engine is not None and max_inflight > 1:
                        verify_resp, measured_http_total = indexed_samples.verify_result(verify_future)
                    else:
                        verify_resp, measured_http_total = verify_future.result()

                    if getattr(self.args, "debug_verify_tokens", False):
                        wait_ms = (time.monotonic() - wait_start) * 1000.0
                        debug_tail = 8
                        self.color_print(
                            f"[VERIFY-EDGE-WAIT-END][pid={proc_id}][session={session_id}] "
                            f"wait_ms={wait_ms:.2f} drafted_while_wait={wait_draft_steps} "
                            f"verify_done={verify_future.done()} overlap_tail={overlap_tokens[-debug_tail:]}",
                            3,
                        )

                    target_eos = verify_resp.get("stop_reason") == "eos"
                    response_consumed_at = time.monotonic()
                    response_delay = max(0.0, response_consumed_at - verify_resp.get("_response_ready_monotonic", response_consumed_at))
                    response_consumption_delay_s += response_delay
                    DIAG.emit("verify_consumed", task_id=task_id, prefix_len=prefix_len, round=rounds, ready_s=verify_resp.get("_response_ready_monotonic"), consumed_s=response_consumed_at, delay_s=response_delay, ahead_steps=len(overlap_tokens))
                    if fast_validate:
                        if rounds > 0:
                            ahead_control.observe_decode_wait(measured_http_total)
                            previous_verify_wait_s = ahead_control.wait_s
                    else:
                        previous_verify_wait_s = measured_http_total
                    ahead_generated_tokens += len(overlap_tokens)
                    if timing_protocol and "cloud_send_time_ns" not in verify_resp:
                        raise RuntimeError("FastSD Verify response omitted cloud_send_time_ns")
                    if "pull_s" in verify_resp:
                        last_pull_s = float(verify_resp["pull_s"])
                    verify_ms = float(verify_resp.get("verify_ms", 0.0))
                    cloud_total_ms = float(verify_resp.get("cloud_total_ms", 0.0))
                    push_s = float(verify_resp.get("push_s", 0.0))
                    pull_s = float(verify_resp.get("pull_s", last_pull_s))
                    # A purer transport estimate: subtract cloud-side service time from end-to-end HTTP time.
                    last_transport_rtt = max(0.0, measured_http_total - cloud_total_ms / 1000.0)
                    round_elapsed = max(0.0, time.monotonic() - round_start)
                    wait_elapsed_ms = max(0.0, (time.monotonic() - wait_start) * 1000.0)
                    sum_round_ms += round_elapsed * 1000.0
                    sum_draft_ms += draft_elapsed * 1000.0
                    sum_wait_ms += wait_elapsed_ms
                    sum_http_total_ms += measured_http_total * 1000.0
                    sum_cloud_total_ms += cloud_total_ms
                    sum_verify_ms += verify_ms
                    for key in target_components:
                        target_components[key] += float(verify_resp.get(key, 0.0))
                    io_stall.add(verify_resp, allow_unmarked=True)
                    verify_queue_wait_ms = verify_resp.get("target_queue_wait_ms")
                    if queue_wait_ms is not None:
                        queue_wait_ms = None if verify_queue_wait_ms is None else queue_wait_ms + verify_queue_wait_ms
                    if validate_chain and rounds == 0:
                        target_arrival_ns = verify_resp["cloud_arrival_time_ns"]
                    target_completion_ns = verify_resp.get("cloud_send_time_ns")
                    sum_transport_rtt_ms += last_transport_rtt * 1000.0
                    sum_push_ms += push_s * 1000.0
                    sum_pull_ms += pull_s * 1000.0
                    rounds += 1

                    accepted = int(verify_resp["accepted"])
                    accepted_cnt = accepted - prefix_len
                    accepted_total += max(0, accepted_cnt)
                    drafted_total += max(1, req_gamma)
                    final_token = int(verify_resp["final_token"])
                    if specedge:
                        if local_decode_per_token_s:
                            draft_step_s = local_decode_per_token_s
                        current_gamma = specedge_draft_depth(worker_gamma, draft_s=draft_step_s,
                            verify_s=(verify_resp.get("verify_gpu_ms") or verify_ms) / 1000.0,
                            rtt_s=last_transport_rtt)
                    elif "suggested_gamma" in verify_resp:
                        current_gamma = int(verify_resp["suggested_gamma"])
                    if getattr(self.args, "debug_pipeline", False):
                        self.color_print(
                            f"[PIPELINE-EDGE][pid={proc_id}][session={session_id}] "
                            f"recv accepted={accepted_cnt}/{req_gamma} round_ms={round_elapsed*1000:.2f} "
                            f"transport_rtt={last_transport_rtt*1000:.2f}ms "
                            f"http_total_ms={measured_http_total*1000:.2f} cloud_total_ms={cloud_total_ms:.2f} "
                            f"verify_ms={verify_ms:.2f} "
                            f"suggested_gamma={current_gamma}",
                            3,
                        )
                    if getattr(self.args, "debug_verify_tokens", False):
                        self.color_print(
                            f"[VERIFY-EDGE-RESP][pid={proc_id}][session={session_id}] "
                            f"accepted={accepted} final_token={final_token} req_gamma={req_gamma} suggested_gamma={current_gamma} "
                            f"drafted_while_wait={wait_draft_steps}",
                            3,
                        )
                    final_token_tensor = torch.tensor([[final_token]], device=x.device, dtype=x.dtype)

                    prefix = torch.cat((x[:, :accepted], final_token_tensor), dim=1)
                    prefix = prefix[:, :max_len]
                    # Verify already clips the suffix at the target EOS and releases
                    # its KV. Draft and target generation configs may disagree.
                    hit_eos = target_eos
                    output_at = time.monotonic() if token_recorder is not None or first_token_time is None else None
                    if first_token_time is None and prefix.shape[1] > input_ids.shape[1]:
                        first_token_time = output_at
                        first_token_epoch = time.time()
                    # The verified output survives a cutoff during draft cache maintenance.
                    if token_recorder is not None and not defer_token_record:
                        token_recorder.record(output_at, prefix.shape[1] - input_ids.shape[1])
                    if request is not None:
                        request.emit(prefix[0, prefix_len:].tolist())
                    reused_pending_tokens = []
                    reused_pending_prob_rows = []

                    if proactive_enabled and accepted_cnt == req_gamma and overlap_tokens:
                        if overlap_tokens[0] == final_token:
                            reuse_limit = min(worker_gamma if specedge else current_gamma,
                                              max(0, max_len - prefix.shape[1]))
                            reused_pending_tokens = overlap_tokens[1 : 1 + reuse_limit]
                            if verify_method == "rejection":
                                reused_pending_prob_rows = [
                                    row.detach().float()
                                    for row in overlap_prob_rows[1 : 1 + len(reused_pending_tokens)]
                                ]
                            reuse_hit_rounds += 1
                            if getattr(self.args, "debug_verify_tokens", False):
                                self.color_print(
                                    f"[VERIFY-EDGE-REUSE-HIT][pid={proc_id}][session={session_id}] "
                                    f"final_token={final_token} overlap_first={overlap_tokens[0]} "
                                    f"reused_count={len(reused_pending_tokens)}",
                                    2,
                                )
                        else:
                            reuse_miss_rounds += 1
                            if getattr(self.args, "debug_verify_tokens", False):
                                self.color_print(
                                    f"[VERIFY-EDGE-DROP][pid={proc_id}][session={session_id}] "
                                    f"final_token={final_token} overlap_first={overlap_tokens[0]}",
                                    3,
                                )
                    elif proactive_enabled and accepted_cnt == req_gamma:
                        reuse_miss_rounds += 1
                        if getattr(self.args, "debug_verify_tokens", False):
                            self.color_print(
                                f"[VERIFY-EDGE-REUSE-MISS][pid={proc_id}][session={session_id}] "
                                f"reason=overlap_empty final_token={final_token}",
                                3,
                            )
                    elif proactive_enabled:
                        reuse_miss_not_full_accept_rounds += 1
                        if getattr(self.args, "debug_verify_tokens", False):
                            self.color_print(
                                f"[VERIFY-EDGE-REUSE-SKIP][pid={proc_id}][session={session_id}] "
                                f"reason=not_full_accept accepted_cnt={accepted_cnt} gamma={req_gamma}",
                                3,
                            )

                    # Discarded work must not change future q draws based on RPC latency.
                    if ahead_rng_state is not None and not reused_pending_tokens:
                        draft_generator.set_state(ahead_rng_state)
                    if reused_pending_tokens and not hit_eos and prefix.shape[1] < max_len:
                        if specedge:
                            # The calibrated depth budgets fresh draft forwards. Aligned
                            # candidates extend the next proposal up to the worker cap.
                            current_gamma = min(worker_gamma, current_gamma + len(reused_pending_tokens))
                        # The last generated token has no KV yet. Keep exactly the
                        # prefix used for next round, including confirmed ahead KV.
                        keep = min(approx_model_cache._past_key_values.get_seq_length(),
                                   prefix.shape[1] + len(reused_pending_tokens) - 1)
                        approx_model_cache.rollback(keep)
                    else:
                        approx_model_cache.rollback(min(accepted, prefix.shape[1]))
                        reused_pending_tokens = []
                        reused_pending_prob_rows = []

                    if token_recorder is not None:
                        token_recorder.rpc("validate" if validate_chain else "verify",
                                           verify_resp.get("_response_received_monotonic", response_consumed_at),
                                           verify_resp, round=rounds,
                                           ahead_generated_tokens=ahead_generated_tokens,
                                           ahead_reused_tokens=ahead_reused_tokens,
                                           ahead_discarded_tokens=(ahead_generated_tokens - ahead_reused_tokens
                                                                   - len(reused_pending_tokens)),
                                           ahead_forward_ms=ahead_forward_s * 1000.0,
                                           response_ready_to_consumed_ms=response_delay * 1000.0)

                    if overlap_tokens and not specedge:
                        pending_ahead_observation = (len(overlap_tokens), ahead_forward_per_token_s, response_delay)

                    if hit_eos:
                        if defer_token_record:
                            token_recorder.record(output_at, prefix.shape[1] - input_ids.shape[1])
                        if getattr(self.args, "debug_verify_tokens", False):
                            self.color_print(
                                f"[VERIFY-EDGE-STOP][pid={proc_id}][session={session_id}] reason=eos_token",
                                2,
                            )
                        break
                    if not getattr(self.args, "specedge_comparison", False) and self._is_degenerate_repeat(prefix, input_ids.shape[1]):
                        if defer_token_record:
                            token_recorder.record(output_at, prefix.shape[1] - input_ids.shape[1])
                        self.color_print(
                            f"[VERIFY-EDGE-STOP][pid={proc_id}][session={session_id}] reason=degenerate_repeat",
                            2,
                        )
                        break
                    if self.args.stop_policy == "dataset" and dataset == "humaneval":
                        current_text = tokenizer.decode(
                            prefix[0, input_ids.shape[1]:], skip_special_tokens=True
                        )
                        truncated_text, marker_hit = self._truncate_on_humaneval_markers(current_text)
                        if marker_hit:
                            trunc_ids = tokenizer.encode(truncated_text, add_special_tokens=False)
                            trunc_tensor = torch.tensor(
                                [trunc_ids], device=prefix.device, dtype=prefix.dtype
                            )
                            prefix = torch.cat((input_ids, trunc_tensor), dim=1)
                            if defer_token_record:
                                token_recorder.record(output_at, prefix.shape[1] - input_ids.shape[1])
                            self.color_print(
                                f"[VERIFY-EDGE-STOP][pid={proc_id}][session={session_id}] reason=humaneval_stop_marker",
                                2,
                            )
                            break
                    if self.args.stop_policy == "dataset" and dataset == "gsm8k":
                        current_text = tokenizer.decode(
                            prefix[0, input_ids.shape[1]:], skip_special_tokens=True
                        )
                        truncated_text, marker_hit = self._truncate_on_gsm8k_markers(current_text)
                        if marker_hit:
                            trunc_ids = tokenizer.encode(truncated_text, add_special_tokens=False)
                            trunc_tensor = torch.tensor(
                                [trunc_ids], device=prefix.device, dtype=prefix.dtype
                            )
                            prefix = torch.cat((input_ids, trunc_tensor), dim=1)
                            if defer_token_record:
                                token_recorder.record(output_at, prefix.shape[1] - input_ids.shape[1])
                            self.color_print(
                                f"[VERIFY-EDGE-STOP][pid={proc_id}][session={session_id}] reason=gsm8k_next_question_marker",
                                2,
                            )
                            break

                    if defer_token_record:
                        token_recorder.record(output_at, prefix.shape[1] - input_ids.shape[1])

                if pending_ahead_observation is not None:
                    generated, cost, stall = pending_ahead_observation
                    ahead_control.observe(generated, 0, cost, stall)
                _shutdown_executor(verify_executor, wait=True)
                if executor_holder is not None:
                    executor_holder["executor"] = None
                completion_time = time.monotonic()
                completion_epoch = time.time()
                DIAG.emit("request_complete", task_id=task_id, index=idx, start_s=request_start,
                          completion_s=completion_time, local_t0=arrival_origin,
                          pending_arrived=None if central else diag_backlog(
                              arrival_offsets or [], completion_time - arrival_origin if arrival_origin else 0, global_idx))
                transport_after = client.snapshot_transport_stats()
                transport_delta = {
                    key: int(transport_after[key] - transport_before[key])
                    for key in ("request_bytes", "response_bytes", "rpc_count",
                                "retry_count", "replayed_count")
                }
                generated_text = tokenizer.decode(
                    prefix[0, input_ids.shape[1]:], skip_special_tokens=True
                )
                total_reuse_rounds = reuse_hit_rounds + reuse_miss_rounds
                reuse_hit_rate = (reuse_hit_rounds / total_reuse_rounds) if total_reuse_rounds > 0 else 0.0
                self.color_print(
                    f"[Edge {proc_id}] task {task_id} reuse stats: "
                    f"hit={reuse_hit_rounds} miss={reuse_miss_rounds} "
                    f"skip_not_full_accept={reuse_miss_not_full_accept_rounds} "
                    f"hit_rate={reuse_hit_rate:.3f}",
                    2,
                )
                self.color_print(
                    f"[Edge {proc_id}] finished task {task_id}, generated {prefix.shape[1] - input_ids.shape[1]} tokens",
                    2,
                )
                self.color_print(f"[Edge {proc_id}] task {task_id} output:\n{generated_text}", 2)

                generated_tokens = int(prefix.shape[1] - input_ids.shape[1])
                input_ids_hash = sample.get("input_ids_sha256")
                if getattr(self.args, "specedge_comparison", False) or os.environ.get("FASTSD_COMPARISON_METHOD"):
                    from src.evaluation import token_ids_hash

                    input_ids_hash = token_ids_hash(input_ids[0].tolist())
                request_e2e_ms = elapsed_ms(request_start, completion_time)
                task_e2e_ms = request_e2e_ms
                decode_e2e_ms = elapsed_ms(decode_start, completion_time)
                ttft_value, tpot_value, ttft_fallback = request_latency(
                    request_e2e_ms,
                    elapsed_ms(request_start, first_token_time) if first_token_time is not None and generated_tokens else None,
                    generated_tokens,
                    fallback_to_e2e=False,
                )
                decode_ttft_value = (
                    elapsed_ms(decode_start, first_token_time)
                    if first_token_time is not None and generated_tokens
                    else None
                )
                completion_s = completion_time - processing_origin
                per_task = {
                    "task_id": task_id,
                    "proc_id": int(proc_id),
                    "profile": self.args.profile,
                    "server_sched_mode": self.args.server_sched_mode,
                    "verify_method": verify_method,
                    "draft_top_k": int(draft_top_k),
                    # q_k is the exact normalized top-k draft distribution, so its
                    # transmitted sparse support has zero omitted mass.  Keep the
                    # experiment-facing q_tail name alongside the detailed field.
                    "q_tail": 0.0 if verify_method == "rejection" else None,
                    "draft_support_tail_mass": 0.0 if verify_method == "rejection" else None,
                    "enable_pipeline": pipeline_enabled,
                    "enable_proactive_draft": proactive_enabled,
                    **({"specedge_implementation": "standard_sd_single_chain",
                        "verify_gamma_histogram": effective_depths} if specedge else {}),
                    "enable_latency_priority": timing_protocol,
                    "generated_tokens": generated_tokens,
                    "input_token_count": int(input_ids.shape[1]),
                    "prompt_sha256": sample.get("prompt_sha256"),
                    "input_ids_sha256": input_ids_hash,
                    "max_tokens": int(max_new_tokens),
                    "temperature": self.args.temp,
                    "top_p": self.args.top_p,
                    "top_k": self.args.top_k,
                    "seed": self.args.seed,
                    "stop_policy": self.args.stop_policy,
                    "client_count": self.args.num_drafts,
                    "arrival_distribution": self.args.arrival_distribution,
                    "arrival_rate": self.args.arrival_rate,
                    "arrival_seed": self.args.arrival_seed,
                    "canonical_inputs": bool(getattr(self.args, "canonical_inputs", False)),
                    "tokenizer_model": getattr(self.args, "canonical_tokenizer_model", self.args.draft_model),
                    "eos_token_ids": getattr(self.args, "eos_token_ids", [tokenizer.eos_token_id]),
                    "stop_reason": "eos" if hit_eos else "max_tokens" if prefix.shape[1] >= max_len else "other",
                    "global_sample_index": int(global_idx),
                    "sampling_seed": int(sampling_seed),
                    "scheduled_arrival_s": scheduled_arrival_s,
                    "actual_arrival_s": actual_arrival_s,
                    "arrival_lag_ms": arrival_lag_ms,
                    "latency_basis": "request_processing_start",
                    "processing_start_s": request_start - processing_origin,
                    "processing_start_monotonic_s": request_start,
                    "processing_start_epoch_s": request_start_epoch,
                    "completion_monotonic_s": completion_time,
                    "completion_epoch_s": completion_epoch,
                    "first_token_monotonic_s": first_token_time,
                    "first_token_epoch_s": first_token_epoch,
                    "prefill_ms": prefill_ms,
                    "local_prefill_s": float(first_round_timings.get("local_prefill_s", 0.0)),
                    "local_prefill_ms": float(first_round_timings.get("local_prefill_ms", 0.0)),
                    "local_decode_per_token_s": float(
                        first_round_timings.get("local_decode_per_token_s", 0.0)
                    ),
                    "local_decode_per_token_ms": float(
                        first_round_timings.get("local_decode_per_token_ms", 0.0)
                    ),
                    "prefill_push_ms": first_prefill_push_s * 1000.0,
                    "prefill_timing_upload_ms": float(
                        first_round_timings.get("timing_upload_ms", 0.0)
                    ),
                    "prefill_pull_ms": first_prefill_pull_s * 1000.0,
                    "overlap_prefill_first_draft": overlap_prefill_first_draft,
                    "first_draft_ms": first_round_draft_ms,
                    "prefill_first_draft_overlap_ms": prefill_first_draft_overlap_ms,
                    "prefill_wait_after_first_draft_ms": prefill_wait_after_first_draft_ms,
                    "request_e2e_ms": request_e2e_ms,
                    "e2e_ms": request_e2e_ms,
                    "decode_e2e_ms": decode_e2e_ms,
                    **target_components,
                    **io_stall.fields(),
                    "queue_wait_ms": queue_wait_ms,
                    "target_prefill_queue_wait_ms": prefill_queue_wait_ms,
                    "target_arrival_epoch_ns": target_arrival_ns,
                    "target_completion_epoch_ns": target_completion_ns,
                    "ttft_ms": ttft_value,
                    "dataset": dataset,
                    "ttft_basis": final_metrics.TTFT_BASIS,
                    "ttft_fallback_to_e2e": ttft_fallback,
                    "decode_ttft_ms": decode_ttft_value,
                    "tpot_ms": tpot_value,
                    "completion_s": completion_s,
                    "task_e2e_ms": task_e2e_ms,
                    "tok_per_s_task": float(generated_tokens / (task_e2e_ms / 1000.0)) if task_e2e_ms > 0 else 0.0,
                    "request_throughput_tok_s": float(generated_tokens / (request_e2e_ms / 1000.0)) if request_e2e_ms > 0 else None,
                    "rounds": int(rounds),
                    "avg_round_ms": float(sum_round_ms / rounds) if rounds > 0 else 0.0,
                    "avg_draft_ms": float(sum_draft_ms / rounds) if rounds > 0 else 0.0,
                    "avg_wait_ms": float(sum_wait_ms / rounds) if rounds > 0 else 0.0,
                    "avg_http_total_ms": float(sum_http_total_ms / rounds) if rounds > 0 else 0.0,
                    "one_way_timing_policy": "calibration_upper_bound_v1",
                    "avg_cloud_total_ms": float(sum_cloud_total_ms / rounds) if rounds > 0 else 0.0,
                    "avg_verify_ms": float(sum_verify_ms / rounds) if rounds > 0 else 0.0,
                    "avg_transport_rtt_ms": float(sum_transport_rtt_ms / rounds) if rounds > 0 else 0.0,
                    "avg_push_ms": float(sum_push_ms / rounds) if rounds > 0 else 0.0,
                    "avg_pull_ms": float(sum_pull_ms / rounds) if rounds > 0 else 0.0,
                    "accepted_total": int(accepted_total),
                    "drafted_total": int(drafted_total),
                    "accept_rate": float(accepted_total / drafted_total) if drafted_total > 0 else 0.0,
                    "accept_length": float(accepted_total / rounds) if rounds > 0 else 0.0,
                    "verify_steps": int(rounds),
                    "mean_accepted_tokens_per_verify": (
                        float(accepted_total / rounds) if rounds > 0 else None
                    ),
                    "ahead_generated_tokens": ahead_generated_tokens,
                    "ahead_reused_tokens": ahead_reused_tokens,
                    "ahead_discarded_tokens": ahead_generated_tokens - ahead_reused_tokens,
                    "ahead_forward_ms": ahead_forward_s * 1000.0,
                    "response_ready_to_consumed_ms": response_consumption_delay_s * 1000.0,
                    "draft_forward_tokens": approx_model_cache.forward_tokens,
                    "draft_forward_cpu_ms": approx_model_cache.forward_cpu_s * 1000.0,
                    "ahead_max_tokens": ahead_cap,
                    "reuse_hit_rounds": int(reuse_hit_rounds),
                    "reuse_miss_rounds": int(reuse_miss_rounds),
                    "reuse_skip_not_full_accept_rounds": int(reuse_miss_not_full_accept_rounds),
                    "output_text": generated_text,
                    "output_token_ids": [
                        int(token_id)
                        for token_id in prefix[0, input_ids.shape[1] :].tolist()
                    ],
                    "reference": sample.get("reference", sample.get("answer")),
                    "workload_hash": self.args.workload_hash,
                    "request_bytes": transport_delta["request_bytes"],
                    "response_bytes": transport_delta["response_bytes"],
                    "rpc_count": transport_delta["rpc_count"],
                    "retry_count": transport_delta["retry_count"],
                    "last_error": (transport_after["last_error"]
                                   if transport_delta["retry_count"] else None),
                    "replayed": transport_delta["replayed_count"] > 0,
                    "replayed_count": transport_delta["replayed_count"],
                    "transport_bytes_definition": (
                        "application-layer HTTP JSON body/response bytes; excludes HTTP framing, "
                        "TCP/IP, and SSH encapsulation"
                    ),
                }
                if fast_validate:
                    per_task.update(ahead_beta=self.args.ahead_beta)
                if validate_chain:
                    method = (fastsd_method(self.args) if fast_validate and self.args.predicted_pool
                              else f"{self.args.server_sched_mode}_validate")
                    per_task.update(method=method, draft_structure="single_chain",
                                    prefill_protocol="validate_chain", verify_gamma_histogram=effective_depths)
                elif specedge:
                    per_task.update(method="specedge", draft_structure="single_chain")
                elif self.args.server_sched_mode == "standard_sd":
                    per_task["method"] = "standard_sd"
                elif self.args.server_sched_mode == "specedge":
                    per_task.update(
                        method="specedge_sched",
                        baseline_scope="server_scheduler_only",
                        implementation="fastsd_shared_backend",
                        draft_structure="single_chain",
                    )
                elif comparison_method := os.environ.get("FASTSD_COMPARISON_METHOD"):
                    per_task["method"] = comparison_method
                if draft_engine is not None and approx_model_cache.batch_steps > 0:
                    per_task["draft_avg_batch_size"] = float(
                        approx_model_cache.batch_size_sum / approx_model_cache.batch_steps
                    )
                    per_task["draft_queue_wait_ms"] = float(approx_model_cache.queue_wait_s * 1000.0)
                with log_lock:
                    with open(self._metrics_path(proc_id), "a") as f:
                        f.write(json.dumps(per_task, ensure_ascii=True) + "\n")
                if request is not None:
                    request.finish(generated_text, per_task["output_token_ids"], per_task["stop_reason"])
                if final_run:
                    offered_e2e = elapsed_ms(arrival_origin + scheduled_arrival_s, completion_time)
                    offered_ttft = (elapsed_ms(arrival_origin + scheduled_arrival_s, first_token_time)
                                    if ttft_value is not None else None)
                    with log_lock:
                        final_metrics.record_request(self.args.exp_name, proc_id, {
                            **per_task, "sample_id": sample["sample_id"], "session_id": session_id,
                            "worker_gamma": worker_gamma,
                            "campaign_index": sample["campaign_index"], "status": "ok", "success": True,
                            "ttft_ms": ttft_value, "arrival_ttft_ms": offered_ttft, "e2e_ms": offered_e2e,
                            "tpot_ms": tpot_value if generated_tokens > 1 else None,
                            "service_e2e_ms": request_e2e_ms,
                            "service_ttft_ms": ttft_value,
                            "ttft_fallback_to_e2e": False, "latency_basis": "offered_arrival",
                            "accepted_tokens": accepted_total, "draft_proposed_tokens": drafted_total,
                        })
            except Exception as exc:
                if request is not None:
                    executor = executor_holder.get("executor") if executor_holder is not None else None
                    if executor is not None:
                        _shutdown_executor(executor, wait=True)
                        executor_holder["executor"] = None
                    request.fail(exc)
                    continue
                if final_run:
                    with log_lock:
                        final_metrics.record_request(self.args.exp_name, proc_id, dict(
                            sample_id=sample["sample_id"], proc_id=proc_id, status=final_metrics.window_stop_status(exc), success=False,
                            worker_gamma=worker_gamma, dataset=dataset, ttft_basis=final_metrics.TTFT_BASIS,
                            campaign_index=sample["campaign_index"],
                            processing_start_epoch_s=request_start_epoch, completion_epoch_s=time.time(),
                            scheduled_arrival_s=scheduled_arrival_s, actual_arrival_s=actual_arrival_s,
                            arrival_lag_ms=arrival_lag_ms, error_type=type(exc).__name__, error=str(exc),
                        ))
                    executor = executor_holder.get("executor") if executor_holder is not None else None
                    if executor is not None:
                        _shutdown_executor(executor, wait=True)
                        executor_holder["executor"] = None
                    continue
                if self.args.server_sched_mode == "specedge" or os.environ.get("FASTSD_COMPARISON_METHOD"):
                    failure = dict(
                        global_sample_index=global_idx, sample_id=sample.get("sample_id", sample.get("task_id", str(global_idx))),
                        error_type=type(exc).__name__, error=str(exc), arrival_lag_ms=arrival_lag_ms,
                    )
                    path = os.path.join(self.args.exp_name, f"failed_requests_proc{proc_id}.jsonl")
                    with log_lock:
                        with open(path, "a", encoding="utf-8") as stream:
                            stream.write(json.dumps(failure) + "\n")
                raise
            finally:
                if approx_model_cache is not None and draft_engine is not None:
                    try:
                        approx_model_cache.reset()
                    except Exception:
                        pass
                # Persist completion before releasing edge-terminated sessions.
                if session_id is not None and not target_eos:
                    try:
                        client.release_session(session_id)
                    except Exception as release_error:
                        self.color_print(f"Failed to release {session_id}: {release_error}", 2)



def parse_edge_arguments() -> argparse.Namespace:
    edge_parser = argparse.ArgumentParser(add_help=False)
    edge_parser.add_argument("--specedge-comparison", dest="specedge_comparison", action="store_true")
    edge_parser.add_argument(
        "--case", type=str, default=os.environ.get("EDGE_CASE", "sd"),
    )
    edge_parser.add_argument("--dataset", type=str, default=None)
    edge_parser.add_argument("--dataset-assignment", choices=("replicate", "shard", "assign", "central"), default="shard")
    edge_parser.add_argument("--server_url", type=str, default="http://127.0.0.1:8001")
    edge_parser.add_argument("--request_timeout", type=float)
    edge_parser.add_argument("--simulated_transfer_delay_ms", type=float,
                             default=float(os.environ.get("FASTSD_SIMULATED_TRANSFER_DELAY_MS", "0")))
    edge_parser.add_argument("--edge_gpu_start", type=int, default=0)
    edge_parser.add_argument("--edge_gpus", type=int, default=1)
    edge_parser.add_argument("--edge_backend", choices=("cuda", "npu"), default="cuda")
    edge_parser.add_argument("--openai-port", type=int, help="serve OpenAI-compatible completions from the draft workers")
    edge_parser.add_argument("--openai-host", default="127.0.0.1")
    edge_parser.add_argument("--served-model-name")
    edge_parser.add_argument(
        "--max_tasks_per_draft",
        type=int,
        default=0,
        help="max tasks per Edge shard; <= 0 processes the full canonical shard",
    )
    edge_parser.add_argument(
        "--edge_send_delay_ms",
        type=float,
        default=float(os.environ.get("EDGE_SEND_DELAY_MS", "0") or 0),
        help="sleep after each draft before submitting Verify/Validate, in milliseconds",
    )

    edge_args, remaining = edge_parser.parse_known_args()
    if edge_args.edge_gpus < 1 or edge_args.edge_gpu_start < 0:
        edge_parser.error("edge_gpus must be positive and edge_gpu_start must be nonnegative")
    if edge_args.request_timeout is None:
        timeout = os.environ.get("EDGE_REQUEST_TIMEOUT_S", "86400")
        if edge_args.case in {"ar", "vllm-ar", "target-only", "target_only"}:
            timeout = os.environ.get("AR_REQUEST_TIMEOUT_S", timeout)
        edge_args.request_timeout = float(timeout)

    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0]] + remaining
        base_args = parse_arguments(target_tokenizer_only=True)
    finally:
        sys.argv = original_argv

    base_args.server_url = edge_args.server_url
    base_args.request_timeout = edge_args.request_timeout
    base_args.simulated_transfer_delay_ms = edge_args.simulated_transfer_delay_ms
    base_args.edge_gpu_start = edge_args.edge_gpu_start
    base_args.edge_gpus = edge_args.edge_gpus
    base_args.edge_backend = edge_args.edge_backend
    base_args.openai_port = edge_args.openai_port
    base_args.openai_host = edge_args.openai_host
    base_args.served_model_name = edge_args.served_model_name
    base_args.case = edge_args.case
    base_args.dataset_assignment = edge_args.dataset_assignment
    if edge_args.dataset is not None:
        base_args.dataset = edge_args.dataset
    base_args.specedge_comparison = edge_args.specedge_comparison
    if base_args.specedge_comparison:
        from baselines.specedge.integration.settings import check_comparison_sampling

        check_comparison_sampling(base_args.temp, base_args.top_p, base_args.top_k, base_args.verify_method)
    # Edge is the formal canonical-request launcher.  Keep its default
    # unbounded even though legacy benchmark entrypoints retain their explicit
    # smoke cap from src.util.parse_arguments().
    base_args.max_tasks_per_draft = edge_args.max_tasks_per_draft
    base_args.edge_send_delay_ms = max(0.0, float(edge_args.edge_send_delay_ms))
    return base_args


if __name__ == "__main__":
    args = parse_edge_arguments()
    runner = EdgeRunner(args)
    if args.openai_port is not None:
        if __package__:
            from .openai_service import serve
        else:
            from openai_service import serve

        serve(runner)
    else:
        runner.eval()
