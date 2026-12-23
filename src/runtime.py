"""Small runtime adapters shared by CPU, CUDA and NPU evaluation paths.

The project has several entry points that load the same draft model.  Keeping
device, dtype, synchronization, and thread policy here keeps accelerator
selection consistent across model, executor and KV transfer workers.
"""

from __future__ import annotations

import importlib
import os
from typing import Any

import torch


_DTYPE_NAMES = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}


def is_cpu_device(device: Any) -> bool:
    """Return whether *device* names a CPU device."""

    return str(device).split(":", 1)[0].lower() == "cpu"


def device_type(device: Any) -> str:
    return str(device).split(":", 1)[0].lower()


def is_accelerator(device: Any) -> bool:
    return device_type(device) in {"cuda", "npu"}


def accelerator_runtime(device: Any):
    backend = device_type(device)
    if backend == "npu":
        importlib.import_module("torch_npu")
        return torch.npu
    if backend == "cuda":
        return torch.cuda
    return None


def is_device_oom(error: BaseException, device: Any) -> bool:
    runtime = accelerator_runtime(device)
    if isinstance(error, getattr(runtime, "OutOfMemoryError", ())) or isinstance(
            error, getattr(torch, "OutOfMemoryError", ())):
        return True
    return device_type(device) == "npu" and isinstance(error, RuntimeError) and any(
        marker in str(error).lower()
        for marker in ("out of memory", "acl_error_rt_memory_allocation")
    )


def is_pinned_for(tensor, device: Any) -> bool:
    if device_type(device) == "npu":
        return tensor.is_pinned(device="npu")
    return tensor.is_pinned()


def pinned_buffer_like(tensor, device: Any):
    if device_type(device) == "npu":
        return torch.empty_like(tensor, device="cpu").pin_memory(device="npu")
    return torch.empty_like(tensor, device="cpu", pin_memory=True)


def check_npu_kv_transport(device, *, primary_device=None):
    from .cache_devices import kv_copy_group

    runtime = accelerator_runtime(device)
    device = torch.device(device)
    previous = runtime.current_device()
    primary = (torch.device(primary_device) if primary_device is not None
               else torch.device(device.type, previous))
    peer = device.index is not None and device != primary
    copy_stream = compute_stream = None
    stage = "select primary"
    try:
        runtime.set_device(primary)
        copy_stream = runtime.Stream(device=primary)
        compute_stream = runtime.Stream(device=primary)
        if primary_device is not None:
            print(f"[KV probe] shard={device} primary={primary} previous={previous} "
                  f"current={runtime.current_device()} copy={copy_stream} "
                  f"compute={compute_stream} shard_stream={runtime.current_stream(device)}", flush=True)
        stage = "initialize source"
        with runtime.stream(copy_stream):
            # Known CPU pattern checks every element and avoids aclnnInplaceOne.
            expected = torch.arange(1, 17, dtype=torch.float32, device="cpu")
            seed = expected.to(primary)
            source = seed.to(device, non_blocking=True) if peer else seed
            if peer:
                runtime.current_stream(device).synchronize()
                copy_stream.synchronize()
            host = pinned_buffer_like(source, primary)
            if not is_pinned_for(host, primary):
                raise RuntimeError("KV backing tensor is not pinned for NPU")
            restored = torch.empty_like(source)
            start = runtime.Event(enable_timing=True)
            done = runtime.Event(enable_timing=True)
            start.record(copy_stream)
            with kv_copy_group(runtime, copy_stream, {}, dependency=start, sharded=peer) as copy:
                stage = "D2H"
                copy(source, host)
                if peer:
                    copy_stream.synchronize()
                    torch.testing.assert_close(host, expected, rtol=0, atol=0)
                stage = "H2D"
                copy(host, restored)
            done.record(copy_stream)
            if peer:
                done.synchronize()
        stage = "verify restored shard"
        with runtime.stream(compute_stream):
            compute_stream.wait_event(done)
            if peer:
                peer_stream = runtime.current_stream(device)
                peer_stream.wait_event(done)
                restored.record_stream(peer_stream)
                result = restored.to(primary, non_blocking=True)
                returned = runtime.Event()
                returned.record(peer_stream)
                compute_stream.wait_event(returned)
            else:
                restored.record_stream(compute_stream)
                result = restored
            torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
        if not done.query() or start.elapsed_time(done) < 0:
            raise RuntimeError("NPU KV transfer probe failed fence or timing check")
    except Exception as exc:
        raise RuntimeError(f"NPU KV probe failed: shard={device} primary={primary} stage={stage}") from exc
    finally:
        try:
            if compute_stream is not None:
                compute_stream.synchronize()
            if copy_stream is not None:
                copy_stream.synchronize()
        finally:
            runtime.set_device(previous)


def resolve_dtype(dtype: str | torch.dtype | None, device: Any) -> torch.dtype:
    """Resolve a model dtype, using fp32 for CPU ``auto`` and bf16 for CUDA.

    ``auto`` is deliberately device-aware.  Explicit dtype requests are never
    silently changed; callers can therefore make a reproducibility decision
    visible in a manifest.
    """

    if isinstance(dtype, torch.dtype):
        return dtype
    name = "auto" if dtype is None else str(dtype).lower()
    if name == "auto":
        return torch.float32 if is_cpu_device(device) else torch.bfloat16
    try:
        return _DTYPE_NAMES[name]
    except KeyError as exc:
        supported = ", ".join(sorted(_DTYPE_NAMES))
        raise ValueError(f"Unsupported dtype {dtype!r}; use one of {supported}, auto") from exc


def configure_torch_threads(num_threads: int | None) -> int | None:
    """Configure the in-process PyTorch thread pool and return the value used.

    Launchers set OMP/MKL variables before Python starts, and this function
    repeats the values for child/runtime paths that configure threads after
    import.  ``torch.set_num_threads`` remains the authoritative in-process
    setting used by the latency and 4x8 tracks.
    """

    if num_threads is None:
        return None
    value = int(num_threads)
    if value <= 0:
        raise ValueError("thread count must be positive")
    thread_value = str(value)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = thread_value
    os.environ["TORCH_NUM_THREADS"] = thread_value
    torch.set_num_threads(value)
    interop_override = os.environ.get("TORCH_NUM_INTEROP_THREADS")
    interop_value = value if interop_override is None else int(interop_override)
    if interop_value <= 0:
        raise ValueError("interop thread count must be positive")
    try:
        torch.set_num_interop_threads(interop_value)
    except RuntimeError:
        # PyTorch raises when another component initialized the inter-op pool.
        # An explicit experiment setting must still hold when it is initialized.
        if interop_override is not None and torch.get_num_interop_threads() != interop_value:
            raise RuntimeError("Initialized interop thread pool differs from the requested value")
    return value


def synchronize(device: Any) -> None:
    runtime = accelerator_runtime(device)
    if runtime is not None and (device_type(device) == "npu" or runtime.is_available()):
        runtime.synchronize(device)


def thread_environment(num_threads: int) -> dict[str, str]:
    """Return conservative BLAS environment values for a worker launcher."""

    value = str(int(num_threads))
    return {
        "OMP_NUM_THREADS": value,
        "MKL_NUM_THREADS": value,
        "OPENBLAS_NUM_THREADS": value,
        "NUMEXPR_NUM_THREADS": value,
        "VECLIB_MAXIMUM_THREADS": value,
        "TORCH_NUM_THREADS": value,
    }


def describe_runtime(device: Any, dtype: str | torch.dtype | None, threads: int | None) -> dict[str, Any]:
    """Create a serializable runtime description for manifests and JSONL."""

    resolved = resolve_dtype(dtype, device)
    return {
        "device": str(device),
        "dtype": str(resolved).removeprefix("torch."),
        "requested_dtype": "auto" if dtype is None else str(dtype),
        "threads": int(threads) if threads is not None else None,
        "cuda_synchronize": device_type(device) == "cuda",
        "accelerator_synchronize": is_accelerator(device),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
    }
