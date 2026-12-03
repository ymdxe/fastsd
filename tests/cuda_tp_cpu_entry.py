"""Exercise the CUDA TP control flow with Gloo on hosts lacking two GPUs."""

import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoModelForCausalLM

from cloud import cloud_service
from src import engine
from src.cuda_tp_service import CudaTPService


def load_target(self, path, _device):
    size = self.args.target_tp_size
    if size == 1:
        return AutoModelForCausalLM.from_pretrained(path).eval()
    if os.environ.get("FASTSD_TEST_FAIL_RANK") == os.environ["RANK"]:
        raise RuntimeError("injected TP model load failure")
    model = AutoModelForCausalLM.from_pretrained(path, tp_plan="auto").eval()
    model._fastsd_cuda_tp_size = size
    self._cuda_tp = CudaTPService(model)
    return model


# Apply the adapter on import as multiprocessing spawn reimports this file.
engine.configured_tp = lambda args: (args.target_tp_size, list(range(args.target_tp_size)))
cloud_service.CloudTargetWorker._load_target_model_for_service = load_target
torch.cuda.current_stream = lambda *args: SimpleNamespace(synchronize=lambda: None)
torch.cuda.max_memory_allocated = lambda *args: None
torch.cuda.max_memory_reserved = lambda *args: None

if __name__ == "__main__":
    cloud_service.main()
