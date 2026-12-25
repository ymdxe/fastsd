#!/usr/bin/env bash
# Run inside the environment used by the target or edge worker.
set -euo pipefail
cd "$(dirname "$0")"
python_bin="${PYTHON:-python3}"
profile="${1:-npu}"
case "$profile" in
  npu)
    # Check the vendor stack before making any package changes.
    "$python_bin" - <<'PY'
try:
    import torch
    import torch_npu
except ImportError as exc:
    raise SystemExit(f"Load CANN and activate the matching torch/torch_npu environment first: {exc}")
print("torch", torch.__version__, "torch_npu", torch_npu.__version__)
if not torch.npu.is_available():
    raise SystemExit("No visible Ascend device. Check the driver and ASCEND_RT_VISIBLE_DEVICES.")
PY
    ;;
  cpu)
    "$python_bin" -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
    ;;
  existing)
    "$python_bin" -c 'import torch; print("Using torch", torch.__version__)'
    ;;
  *)
    echo 'Usage: bash install.sh [npu|cpu|existing]' >&2
    exit 2
    ;;
esac

# Constrain pip to the installed accelerator build, including local version tags.
torch_version=$("$python_bin" -c 'from importlib.metadata import version; print(version("torch"))')
"$python_bin" -m pip install "torch==$torch_version" -r requirements.clean.txt
"$python_bin" -c 'import cloud.cloud_service, edge.edge'
if [[ "$profile" == npu ]]; then
  "$python_bin" - <<'PY'
import os
import torch
import torch_npu
from src.attention_backend import require_attention_backend

backend = os.getenv("TARGET_ATTENTION_BACKEND", "npu_fused_varlen")
print(require_attention_backend(backend, device="npu:0", dtype=torch.bfloat16))
print("Visible NPUs:", torch.npu.device_count())
PY
fi
