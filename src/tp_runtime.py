"""Explicit target tensor-parallel runtime helpers.

CUDA distributed ranks can use Transformers' native ``tp_plan``. The
FastSD NPU executor uses local device shards with one scheduler. This module
validates visible device indices and records the selected placement.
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
    if size < 1 or len(gpus) != size or len(set(gpus)) != size or min(gpus) < 0:
        raise RuntimeError(
            f"explicit TP configuration invalid: TARGET_TP_SIZE={size}, "
            f"TARGET_TP_GPUS={raw!r}"
        )
    target_device = getattr(args, "target_device", None)
    if target_device in (None, "cuda:0"):
        target_device = os.environ.get("FASTSD_TARGET_DEVICE", "cuda:0")
    if size > 1 and device_type(target_device) == "npu":
        if size != 2:
            raise ValueError("Qwen3 NPU tensor parallelism requires exactly two visible devices")
        runtime = accelerator_runtime(target_device)
        if not runtime.is_available() or max(gpus) >= runtime.device_count():
            raise RuntimeError(f"NPU TP devices {gpus} are outside the visible NPU device set")
        if str(target_device) != f"npu:{gpus[0]}":
            raise ValueError("NPU target_device must be the first logical device in the TP list")
        return size, gpus
    if size > 1 and not torch.cuda.is_available():
        raise RuntimeError("TARGET_TP_SIZE>1 requires CUDA/NCCL; CPU TP is unsupported")
    if size > 1 and any(gpu < 0 or gpu >= torch.cuda.device_count() for gpu in gpus):
        raise RuntimeError(
            f"TARGET_TP_GPUS={gpus} is outside visible CUDA devices "
            f"(count={torch.cuda.device_count()})"
        )
    return size, gpus


def torchrun_rank(size: int) -> int:
    """Validate a single-host torchrun world before starting any HTTP server."""
    needed = ("MASTER_ADDR", "MASTER_PORT", "RANK", "LOCAL_RANK", "WORLD_SIZE")
    if any(not os.environ.get(name) for name in needed):
        raise RuntimeError("CUDA TP requires torchrun with RANK, LOCAL_RANK, WORLD_SIZE, MASTER_ADDR and MASTER_PORT")
    if not 0 < int(os.environ["MASTER_PORT"]) <= 65535:
        raise RuntimeError("CUDA TP requires a resolved torchrun MASTER_PORT")
    rank = int(os.environ["RANK"])
    if int(os.environ["WORLD_SIZE"]) != size or int(os.environ["LOCAL_RANK"]) != rank or not 0 <= rank < size:
        raise RuntimeError("CUDA TP requires a single-host torchrun world matching TARGET_TP_SIZE")
    return rank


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
    if backend == "nccl":
        rank = local_rank = torchrun_rank(size)
        if gpus != list(range(size)):
            raise ValueError("CUDA TP expects visible ordinals 0..TP_SIZE-1. Select physical GPUs with CUDA_VISIBLE_DEVICES.")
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
            or torch.distributed.get_backend() != backend or torch.distributed.get_rank() != rank):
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
    if backend == "npu" and len(gpus) == 1:
        ordinal = getattr(device, "index", None)
        gpus = [runtime.current_device() if ordinal is None else ordinal]
    for gpu in gpus:
        stats = runtime.memory_stats(gpu)
        result[str(gpu)] = {
            "max_memory_allocated": int(runtime.max_memory_allocated(gpu)),
            "max_memory_reserved": int(runtime.max_memory_reserved(gpu)),
            f"{backend}_allocated_bytes_peak": stats.get("allocated_bytes.all.peak"),
            f"{backend}_reserved_bytes_peak": stats.get("reserved_bytes.all.peak"),
        }
    return result


def target_npu_indices(device, devices=()):
    from .gpu_device_mapping import resolve_npu_indices
    return [index for shard in (devices or (device,)) for index in resolve_npu_indices(shard)]


def target_tp_metrics(model, size, gpus):
    local_npu = bool(getattr(model, "tp_devices", ()))
    strategy = ("npu_peer_reduce" if local_npu else
                "transformers_tp_plan_auto" if size > 1 else "single_device")
    return {
        "size": size, "gpus": gpus,
        **({"npu_transfer": model.transfer_mode} if local_npu and hasattr(model, "transfer_mode") else {}),
        "npu_indices": target_npu_indices(model.device, getattr(model, "tp_devices", ())),
        "max_memory": memory_snapshot(
            [model.device.index] if getattr(model, "_fastsd_cuda_tp_size", 1) > 1 else gpus,
            device=model.device),
        "nccl_peak_bytes": None, "collective_strategy": strategy,
        "partitioned_components": ["q_proj", "k_proj", "v_proj", "o_proj", "mlp", "kv_heads"] if size > 1 else [],
        "layer_collective": ("reduce_to_primary" if local_npu else "all_reduce" if size > 1 else None),
        "embedding_lm_head": ("primary_device" if local_npu else "native_tp_plan" if size > 1 else "single_device"),
    }
