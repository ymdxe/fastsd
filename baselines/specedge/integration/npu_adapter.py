"""NPU runtime hooks for the pinned SpecEdge verifier."""

from contextlib import contextmanager
from importlib import import_module
from time import perf_counter

import torch

import log
import util
from model.cache import KVCache
from cpu_adapter import CPUCompatibleSpecEdgeEngine
from specedge.engine.graph import BatchGraphEngine


def load_npu_runtime():
    try:
        runtime = import_module("torch_npu").npu
    except ImportError as error:
        raise RuntimeError("SpecEdge NPU target requires a working torch_npu installation") from error
    if not runtime.is_available():
        raise RuntimeError("SpecEdge NPU target requires an available NPU")
    return runtime


class EagerNpuDraftEngine(CPUCompatibleSpecEdgeEngine):
    device_type = "npu"
    adapter_name = "specedge_npu_eager"


class EagerBatchEngine(BatchGraphEngine):
    def __init__(self, model, max_len, max_batch_size, max_n_beams):
        self._logger = log.get_logger()
        self._model = model
        self._device = model.device
        self._dtype = model.dtype
        self.max_len = max_len
        self.max_batch_size = max_batch_size
        self._max_n_beams = max_n_beams
        self._use_cuda_graphs = False
        self._past_key_values = KVCache(
            config=model.config, batch_size=max_batch_size, max_n_beams=max_n_beams,
            max_len=max_len, device=self._device, dtype=self._dtype,
        )


def check_npu_peer_copy(devices, dtype):
    source = torch.ones(16, dtype=dtype, device=devices[0])
    transferred = source.to(devices[1]).to(devices[0])
    if (source + transferred).sum().item() != 32:
        raise RuntimeError(f"SpecEdge NPU TP peer copy failed for {devices}")


@contextmanager
def npu_timing(runtime, devices=()):
    original = util.Timing

    class Timing:
        def __init__(self, device=None, mode="no-sync", enabled=True):
            self.device = device
            self.synchronize = enabled and mode != "no-sync"
            self.enabled = enabled
            self.elapsed = 0.0

        def __enter__(self):
            if self.synchronize:
                for device in devices or (self.device,):
                    runtime.synchronize(device)
            self.started = perf_counter()
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            if not self.enabled or exc_type is not None:
                return
            if self.synchronize:
                for device in devices or (self.device,):
                    runtime.synchronize(device)
            self.elapsed = (perf_counter() - self.started) * 1000

    util.Timing = Timing
    try:
        yield
    finally:
        util.Timing = original


def npu_sampling_device(device):
    try:
        generator = torch.Generator(device=device).manual_seed(0)
        sample = torch.rand(2, device=device, generator=generator)
        torch.multinomial(sample, 1, generator=generator)
    except (RuntimeError, TypeError) as error:
        oom_type = getattr(torch, "OutOfMemoryError", ())
        if isinstance(error, oom_type) or "out of memory" in str(error).lower():
            raise
        return torch.device("cpu")
    return device
