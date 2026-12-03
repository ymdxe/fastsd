#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"

export DATASET=humaneval TOTAL_REQUESTS="${TOTAL_REQUESTS:-164}" TOTAL_DRAFTS="${TOTAL_DRAFTS:-128}" EDGE_THREADS="${EDGE_THREADS:-4}"
export N1_DRAFTS="${N1_DRAFTS:-20}" N2_DRAFTS="${N2_DRAFTS:-16}" N3_DRAFTS="${N3_DRAFTS:-44}" N4_DRAFTS="${N4_DRAFTS:-48}"
export N1_REQUESTS="${N1_REQUESTS:-31}" N2_REQUESTS="${N2_REQUESTS:-31}" N3_REQUESTS="${N3_REQUESTS:-51}" N4_REQUESTS="${N4_REQUESTS:-51}"
export N4_HOST="${N4_HOST:-npu}"
export N4_REPO="${N4_REPO:-/home/zhangh/workspace/code}"
export N4_PY="${N4_PY:-/home/zhangh/venvs/fastsd_npu/bin/python}"
export N4_EXP_ROOT="${N4_EXP_ROOT:-$N4_REPO/runtime/node4}"
export N1_RELAY_IP="${N1_RELAY_IP:-202.199.13.149}"
export CPU_RESERVE_CORES="${CPU_RESERVE_CORES:-4}" CPU_LOAD_WARN_ONLY="${CPU_LOAD_WARN_ONLY:-1}"
export ARRIVAL_DISTRIBUTION="${ARRIVAL_DISTRIBUTION:-poisson}"
default_target_backend=cuda
if [[ "$N4_DRAFTS" != 0 ]]; then
  default_target_backend=npu
fi
if [[ "${TARGET_BACKEND:-$default_target_backend}" == npu ]]; then
  export TARGET_ATTENTION_BACKEND="${TARGET_ATTENTION_BACKEND:-npu_fused_varlen}"
else
  export TARGET_ATTENTION_BACKEND="${TARGET_ATTENTION_BACKEND:-sdpa_per_sequence}"
fi
export TARGET_ON_N2=0 TARGET_GPU="${TARGET_GPU:-0}" DIAG_KV_BUDGET_MB="${DIAG_KV_BUDGET_MB:-4096}"
export HUMANEVAL_SOURCE="${HUMANEVAL_SOURCE:-$ROOT/data/humaneval.jsonl}"
export GPU_HOST="${GPU_HOST:-zhangh@node1.sanzo.top}"
export N2_HOST="${N2_HOST:-zhangh@node2.sanzo.top}"
export N3_HOST="${N3_HOST:-zhangh@10.66.0.2}"
export GPU_REPO="${GPU_REPO:-/home/zhangh/new_new_fastsd}"
export N2_REPO="${N2_REPO:-/home/hdd/zhangh/workspace/new_new_fastsd}"
export N3_REPO="${N3_REPO:-/home/zhangh/workspace/new_new_fastsd}"
export TARGET_MODEL_NODE2="${TARGET_MODEL_NODE2:-/dev/shm/models/Qwen3-8B}"
export TARGET_MIN_FREE_MB="${TARGET_MIN_FREE_MB:-18000}"
export PORT_BASE="${PORT_BASE:-41003}" TUNNEL_BASE="${TUNNEL_BASE:-41004}"
export TUNNEL_TIMEOUT="${TUNNEL_TIMEOUT:-600}"
export RUN_TAG="${RUN_TAG:-humaneval128_$(date +%Y%m%d_%H%M%S)}"

exec bash "$HERE/runall_five.sh" "$@"
