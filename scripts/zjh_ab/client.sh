#!/usr/bin/env bash
# client.sh â€” run the draft edge on node3 against an already-running target.
#
#   ./client.sh sd-cpu
#   ./client.sh fastsd
#   KV_RESIDENCY_BUDGET_MB=256 RUN_NAME=pressure-fastsd ./client.sh fastsd
#
# This host never starts or stops the target.  It waits for /health, then runs
# the edge and writes exp/zjh_ab/<run>/edge/.  If node3 cannot reach node2 over
# HTTP directly it falls back to an SSH tunnel for its own connection only.
set -euo pipefail

CASE="${1:?usage: client.sh <fastsd|fastsd_noprefetch|fastsd_lru|fastsd_lru_noprefetch|fastsd_fifo>}"
[[ "$CASE" == standard_sd ]] && CASE=sd-cpu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=params.env
source "$HERE/params.env"
DRY_RUN="${DRY_RUN:-0}"
export no_proxy="${no_proxy:-127.0.0.1,localhost,10.66.0.3}" NO_PROXY="${NO_PROXY:-127.0.0.1,localhost,10.66.0.3}"

# Dual-edge / Poisson overrides (safe defaults preserve the old single-edge run).
DATA_PATH="${DATA_PATH:-data}"
ARRIVAL_DISTRIBUTION="${ARRIVAL_DISTRIBUTION:-immediate}"
ARRIVAL_RATE="${ARRIVAL_RATE:-1.0}"
ARRIVAL_SEED="${ARRIVAL_SEED:-1234}"
export SLO_TTFT_MS SLO_TPOT_MS SLO_E2E_MS

RUN="${RUN_NAME:-$CASE}"
EXP_DIR="$EXP_ROOT/$RUN/edge"
mkdir -p "$EXP_DIR"

RUN() { if [ "$DRY_RUN" = "1" ]; then printf '  [dry] %s\n' "$*"; else "$@"; fi; }

# edge.py imports diagnostic_trace before it fixes sys.path.
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

# HuggingFace tokenizers/Rayon creates a Rust global thread pool sized by the
# host CPU count.  With many draft workers that alone can exhaust the pids
# limit, so keep it tiny; torch threads are controlled by --edge_threads.
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

TUNNEL_PID=""
HOST_SAMPLE_PID=""
cleanup() {
  [ -n "$TUNNEL_PID" ] && kill "$TUNNEL_PID" 2>/dev/null || true
  if [[ -n "$HOST_SAMPLE_PID" ]]; then
    kill "$HOST_SAMPLE_PID" 2>/dev/null || true
    wait "$HOST_SAMPLE_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

SERVER_URL="$TARGET_URL"
say() { printf '\n=== %s ===\n' "$*"; }

say "check target at $TARGET_URL"
if [ "$DRY_RUN" != "1" ] && [[ "$CASE" != mindie ]]; then
  if [[ "${EDGE_MANAGED_TUNNEL:-0}" == 1 ]]; then
    echo "using runner-provided target URL"
  elif curl -sf -m 3 "$TARGET_URL/health" >/dev/null 2>&1; then
    echo "direct HTTP reachable"
  else
    echo "direct HTTP blocked -> opening an SSH tunnel for this host only"
    ssh -o BatchMode=yes -N -L "$TUNNEL_LOCAL_PORT:127.0.0.1:$CLOUD_SERVICE_PORT" \
        "$SSH_NODE2" &
    TUNNEL_PID=$!
    SERVER_URL="http://127.0.0.1:$TUNNEL_LOCAL_PORT"
    sleep 2
  fi

  target_ready() {
    local response
    response=$(curl --noproxy '*' -sf -m 3 "$SERVER_URL/health" 2>/dev/null) || return 1
    [[ "$CASE" != vllm-ar ]] || return 0
    [[ "$response" =~ \"worker_ready\"[[:space:]]*:[[:space:]]*true && "$response" =~ \"model_ready\"[[:space:]]*:[[:space:]]*true ]]
  }
  say "wait for /health"
  waited=0
  until target_ready; do
    sleep 5; waited=$((waited + 5))
    if [ "$waited" -ge "$HEALTH_TIMEOUT_S" ]; then
      echo "target not healthy after ${HEALTH_TIMEOUT_S}s at $SERVER_URL" >&2
      echo "start it on node2 first: ./scripts/zjh_ab/serve.sh $CASE" >&2
      exit 1
    fi
  done
  echo "healthy after ${waited}s"
fi

if [[ -n "${FASTSD_WINDOW_DURATION_S:-}" ]]; then
  DATASET_ASSIGNMENT="${DATASET_ASSIGNMENT:-replicate}"
fi

case "${DATASET_ASSIGNMENT:-shard}" in
  replicate|shard|assign|central) ;;
  *) echo "Invalid DATASET_ASSIGNMENT=$DATASET_ASSIGNMENT" >&2; exit 2 ;;
esac

DEVICE="${EDGE_DRAFT_BACKEND:-cpu}"
DEVICE_ARGS=(--edge_use_cpu --edge_gpus 1)
DEVICE_ENV=(CUDA_VISIBLE_DEVICES="$DRAFT_GPU")
if [[ "$DEVICE" == npu ]]; then
  npu_cards="${EDGE_NPU_DEVICES:-}"
  if [[ ! "$npu_cards" =~ ^[0-7](,[0-7]){0,6}$ ]]; then
    echo 'EDGE_NPU_DEVICES must list one to seven physical NPU indices in 0..7' >&2
    exit 2
  fi
  IFS=',' read -r -a cards <<<"$npu_cards"
  declare -A assigned_cards=()
  for card in "${cards[@]}"; do
    if [[ -n "${assigned_cards[$card]:-}" ]]; then
      echo "Duplicate NPU draft card $card" >&2
      exit 2
    fi
    assigned_cards[$card]=1
  done
  DEVICE_ARGS=(--edge_backend npu --edge_gpus "${#cards[@]}")
  DEVICE_ENV=(ASCEND_RT_VISIBLE_DEVICES="$npu_cards" PYTHON_BIN="${PYTHON_BIN:-$NODE3_PY}")
elif [[ "$DEVICE" != cpu ]]; then
  echo "Invalid EDGE_DRAFT_BACKEND=$DEVICE" >&2
  exit 2
fi
EXTRA=()
if [[ "$CASE" == mindie || "$CASE" == ar || "$CASE" == vllm-ar || "$CASE" == target-only || "$CASE" == target_only ]]; then
  EXTRA=(--profile vanilla --server_sched_mode vanilla --no-enable_pipeline
         --no-enable_proactive_draft --no-enable_latency_priority
         --no-overlap_prefill_first_draft --no-kv_prefetch)
  if [[ "$CASE" == ar || "$CASE" == target-only || "$CASE" == target_only ]]; then
    EXTRA+=(--scheduler_policy fifo)
  fi
elif [[ "$CASE" == standard_sd ]]; then
  EXTRA=(--profile vanilla --server_sched_mode standard_sd --no-enable_pipeline
         --no-enable_proactive_draft --no-enable_latency_priority
         --no-overlap_prefill_first_draft --no-kv_prefetch)
elif [[ "$CASE" =~ ^(fastsd|fastsd_noprefetch|fastsd_lru|fastsd_lru_noprefetch|fastsd_fifo|specedge_validate)$ ]]; then
  EXTRA=(--profile custom --server_sched_mode "${CASE%%_*}" --validate_chain
         --enable_pipeline --enable_proactive_draft --no-overlap_prefill_first_draft --no-pipeline_gamma_adapt)
  if [[ "$CASE" == fastsd* ]]; then
    victim=cost_minus_idle_descending
    [[ "$CASE" != fastsd_lru* ]] || victim=lru
    [[ "$CASE" != fastsd_fifo ]] || EXTRA+=(--scheduler_policy fifo)
    EXTRA+=(--enable_latency_priority --predicted_pool --kv_residency_victim_policy "$victim")
    if [[ "$CASE" == *_noprefetch ]]; then
      EXTRA+=(--no-kv_prefetch)
    else
      EXTRA+=(--kv_prefetch)
    fi
  else
    EXTRA+=(--no-enable_latency_priority --no-kv_prefetch)
  fi
elif [[ "$CASE" == specedge || "$CASE" == specedge-single-chain ]]; then
  EXTRA=(--profile custom --server_sched_mode specedge
         --specedge_max_context "${SPECEDGE_MAX_CONTEXT:-2048}"
         --enable_pipeline --enable_proactive_draft --no-enable_latency_priority
         --no-overlap_prefill_first_draft --no-kv_prefetch)
elif [[ "$CASE" == fastsd* ]]; then
  EXTRA=(--server_sched_mode fastsd)
  if [[ "$CASE" == fastsd-predicted-pool-no-prefetch* ]]; then
    EXTRA+=(--no-kv_prefetch)
  fi
  if [[ "$CASE" == *nopipeline* ]]; then
    EXTRA+=(--no-enable_pipeline --no-overlap_prefill_first_draft)
  else
    EXTRA+=(--enable_pipeline --overlap_prefill_first_draft)
  fi
  if [[ "$CASE" == *noproactive* ]]; then
    EXTRA+=(--no-enable_proactive_draft)
  else
    EXTRA+=(--enable_proactive_draft)
  fi
  if [[ "$CASE" == *nolatency* ]]; then
    EXTRA+=(--no-enable_latency_priority)
  else
    EXTRA+=(--enable_latency_priority)
  fi
else
  EXTRA=(--profile vanilla --server_sched_mode standard_sd --no-enable_pipeline
         --no-enable_proactive_draft --no-enable_latency_priority
         --no-overlap_prefill_first_draft --no-kv_prefetch)
fi

request_timeout="${EDGE_REQUEST_TIMEOUT_S:-86400}"
if [[ "$CASE" == ar || "$CASE" == vllm-ar || "$CASE" == target-only || "$CASE" == target_only ]]; then
  request_timeout="${AR_REQUEST_TIMEOUT_S:-${EDGE_REQUEST_TIMEOUT_S:-86400}}"
fi

ARGS=(
  --case "$CASE"
  --dataset "$DATASET" --data_path "$DATA_PATH"
  --arrival_distribution "$ARRIVAL_DISTRIBUTION"
  --arrival_rate "$ARRIVAL_RATE"
  --arrival_seed "$ARRIVAL_SEED"
  --warmup_requests "${WARMUP_REQUESTS:-0}"
  --target_model "$TARGET_MODEL"
  --draft_dtype "${DRAFT_DTYPE:-bfloat16}" --num_drafts "$INSTANCES"
  --max_tokens "$MAX_TOKENS" --gamma "$GAMMA" --seed "$SEED"
  --verify_method "${VERIFY_METHOD:-rejection}" --draft_top_k "${DRAFT_TOP_K:-64}" --temp "$TEMPERATURE" --top_k "$TOP_K" --top_p "$TOP_P" --stop_policy "${STOP_POLICY:-eos}"
  --edge_threads "$EDGE_THREADS"
  --edge_send_delay_ms "${EDGE_SEND_DELAY_MS:-0}"
  --batch_size "$BATCH_SIZE" --token_budget "$TOKEN_BUDGET" --kv_batch_mode varlen
  "${DEVICE_ARGS[@]}"
  --request_timeout "$request_timeout"
  --timing_max_clock_uncertainty_ms "${TIMING_MAX_CLOCK_UNCERTAINTY_MS:-100}"
  --server_url "$SERVER_URL"
  "${EXTRA[@]}"
  --exp_name "$EXP_DIR"
)
if [[ -n "${EDGE_BATCH_SIZE:-}" ]]; then
  ARGS+=(--edge_batch_size "$EDGE_BATCH_SIZE" --edge_batch_token_budget "${EDGE_BATCH_TOKEN_BUDGET:-2048}")
  if [[ "${EDGE_PIN_NUMA:-0}" == 1 ]]; then ARGS+=(--edge_pin_numa); fi
  if [[ -n "${EDGE_BATCH_WORKERS:-}" ]]; then
    ARGS+=(--edge_batch_workers "$EDGE_BATCH_WORKERS")
  fi
  # Per-worker mode uses one in-flight request per slot; make this explicit
  # so older util.py defaults cannot leave max_inflight>1 with batch_size=1.
  if [[ -n "${EDGE_MAX_INFLIGHT_PER_SLOT:-}" ]]; then
    ARGS+=(--edge_max_inflight_per_slot "$EDGE_MAX_INFLIGHT_PER_SLOT")
  elif [[ "$EDGE_BATCH_SIZE" == "1" ]]; then
    ARGS+=(--edge_max_inflight_per_slot 1)
  fi
elif [[ -n "${EDGE_MAX_INFLIGHT_PER_SLOT:-}" ]]; then
  ARGS+=(--edge_max_inflight_per_slot "$EDGE_MAX_INFLIGHT_PER_SLOT")
fi
if [[ "$CASE" != mindie && "$CASE" != ar && "$CASE" != vllm-ar && "$CASE" != target-only && "$CASE" != target_only ]]; then
  ARGS+=(--draft_model "$DRAFT_MODEL")
  max_tasks=$(( (REQUESTS + INSTANCES - 1) / INSTANCES ))
else
  max_tasks="$REQUESTS"
fi
if [[ "${DATASET_ASSIGNMENT:-shard}" != shard ]]; then
  ARGS+=(--dataset-assignment "$DATASET_ASSIGNMENT" --max_tasks_per_draft 0)
else
  ARGS+=(--max_tasks_per_draft "$max_tasks")
fi
if [[ -n "${EDGE_OPENAI_PORT:-}" ]]; then
  ARGS+=(--openai-port "$EDGE_OPENAI_PORT" --openai-host "${EDGE_OPENAI_HOST:-127.0.0.1}")
  [[ -z "${EDGE_SERVED_MODEL_NAME:-}" ]] || ARGS+=(--served-model-name "$EDGE_SERVED_MODEL_NAME")
fi

say "run edge [$RUN] draft_device=$DEVICE"
echo "DEBUG assignment=${DATASET_ASSIGNMENT:-unset} window=${FASTSD_WINDOW_DURATION_S:-unset}" >&2
CMD=("$NODE3_PY" edge/edge.py "${ARGS[@]}")
if [[ -n "${EDGE_CPU_AFFINITY:-}" ]]; then
  command -v taskset >/dev/null 2>&1 || {
    echo "EDGE_CPU_AFFINITY=$EDGE_CPU_AFFINITY requires taskset" >&2
    exit 2
  }
  CMD=(taskset -c "$EDGE_CPU_AFFINITY" "${CMD[@]}")
  say "edge CPU affinity=$EDGE_CPU_AFFINITY"
fi
if [ "$DRY_RUN" = "1" ]; then
  RUN env "${DEVICE_ENV[@]}" "${CMD[@]}"
elif [[ -n "${EDGE_OPENAI_PORT:-}" ]]; then
  env "${DEVICE_ENV[@]}" "${CMD[@]}"
else
  if [[ "${FASTSD_FINAL_METRICS:-0}" == 1 ]]; then
    "$NODE3_PY" -m src.final_metrics "$EXP_DIR" "$$" >"$EXP_DIR/host_samples.log" 2>&1 &
    HOST_SAMPLE_PID=$!
  fi
  env "${DEVICE_ENV[@]}" timeout "$RUN_TIMEOUT_S" \
    "${CMD[@]}"
fi
say "edge finished -> $EXP_DIR"
