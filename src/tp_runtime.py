"""Explicit target tensor-parallel runtime helpers.

The single-GPU path deliberately stays untouched.  TP=2 is opt-in and uses
PyTorch's distributed process group plus Transformers' native ``tp_plan``
when the installed model implementation supports it.  This module only
initializes/records the runtime; it never downloads a checkpoint or silently
falls back to a duplicated full model.
"""

from __future__ import annotations

import os
from datetime import timedelta
from typing import Any

import torch
from .runtime import accelerator_runtime, device_type


def configured_tp(args: Any) -> tuple[int, list[int]]:
    size = int(getattr(args, "target_tp_size", os.environ.get("TARGET_TP_SIZE", 1)))
    raw = str(getattr(args, "target_tp_gpus", os.environ.get("TARGET_TP_GPUS", "")))
    gpus = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if size == 1 and not gpus:
        gpus = [0]
    if size < 1 or len(gpus) != size:
        raise RuntimeError(
            f"explicit TP configuration invalid: TARGET_TP_SIZE={size}, "
            f"TARGET_TP_GPUS={raw!r}"
        )
    target_device = getattr(args, "target_device", None)
    if target_device in (None, "cuda:0"):
        target_device = os.environ.get("FASTSD_TARGET_DEVICE", "cuda:0")
    if size > 1 and device_type(target_device) == "npu":
        if os.environ.get("FASTSD_TP_IMPL") not in {"split_qwen_ffn", "local_hccl"}:
            raise ValueError("NPU TP requires FASTSD_TP_IMPL=local_hccl (or legacy split_qwen_ffn)")
        if gpus != [0, 1] or accelerator_runtime(target_device).device_count() != 2:
            raise ValueError("Qwen NPU TP requires exactly logical NPU 0 and 1")
        return size, gpus
    if size > 1 and not torch.cuda.is_available():
        raise RuntimeError("TARGET_TP_SIZE>1 requires CUDA/NCCL; CPU TP is unsupported")
    if size > 1 and any(gpu < 0 or gpu >= torch.cuda.device_count() for gpu in gpus):
        raise RuntimeError(
            f"TARGET_TP_GPUS={gpus} is outside visible CUDA devices "
            f"(count={torch.cuda.device_count()})"
        )
    return size, gpus


def init_process_group_if_needed(size: int, gpus: list[int], *, device="cuda:0") -> int:
    """Bind an externally launched rank and initialize its accelerator collective."""

    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if size <= 1:
        return 0
    if not torch.distributed.is_available():
        raise RuntimeError("torch.distributed is unavailable; cannot run explicit TP")
    backend = {"cuda": "nccl", "npu": "hccl"}.get(device_type(device))
    if backend is None:
        raise ValueError(f"TP collective unsupported on {device}")
    runtime = accelerator_runtime(device)
    if len(gpus) != size or len(set(gpus)) != size or not 0 <= local_rank < size:
        raise ValueError(f"Invalid TP device list {gpus} or local rank {local_rank} for size {size}")
    if not torch.distributed.is_initialized():
        needed = ("MASTER_ADDR", "MASTER_PORT", "RANK", "LOCAL_RANK", "WORLD_SIZE")
        if any(name not in os.environ for name in needed) or int(os.environ["WORLD_SIZE"]) != size:
            raise RuntimeError(
                "TP requires a torchrun environment whose WORLD_SIZE matches TARGET_TP_SIZE"
            )
        runtime.set_device(gpus[local_rank])
        torch.distributed.init_process_group(
            backend=backend, rank=rank, world_size=size, timeout=timedelta(minutes=3),
        )
    if (torch.distributed.get_world_size() != size
            or torch.distributed.get_backend() != backend):
        raise RuntimeError(
            f"Process group must use {backend} with world size {size}"
        )
    return local_rank


def memory_snapshot(gpus: list[int], *, device="cuda:0") -> dict[str, Any]:
    result: dict[str, Any] = {}
    runtime = accelerator_runtime(device)
    if runtime is None or not runtime.is_available():
        return result
    backend = device_type(device)
    if backend == "npu":
        ordinal = getattr(device, "index", None)
        gpus = [runtime.current_device() if ordinal is None else ordinal]
    for gpu in gpus:
        stats = runtime.memory_stats(gpu)
        result[str(gpu)] = {
            "max_memory_allocated": int(runtime.max_memory_allocated(gpu)),
            "max_memory_reserved": int(runtime.max_memory_reserved(gpu)),
            f"{backend}_allocated_bytes_peak": int(stats.get("allocated_bytes.all.peak", 0)),
            f"{backend}_reserved_bytes_peak": int(stats.get("reserved_bytes.all.peak", 0)),
        }
    return result

