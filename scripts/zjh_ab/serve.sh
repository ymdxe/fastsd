#!/usr/bin/env bash
# serve.sh — run the cloud target on node2. Foreground; Ctrl-C stops it.
#
#   ./serve.sh sd-cpu                   # Standard speculative decoding with batch admission
#   ./serve.sh fastsd                  # FastSD default configuration
#   KV_RESIDENCY_BUDGET_MB=256 RUN_NAME=pressure-fastsd ./serve.sh fastsd
#
# Nothing on this host talks to node3.  It just serves and, on exit, writes
# exp/zjh_ab/<run>/target/scheduler_metrics.json.
set -euo pipefail

CASE="${1:?usage: serve.sh <fastsd|fastsd_noprefetch|fastsd_lru|fastsd_lru_noprefetch|fastsd_fifo>}"
[[ "$CASE" == standard_sd ]] && CASE=sd-cpu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
requested_attention_backend="${TARGET_ATTENTION_BACKEND:-}"
requested_exp_root="${EXP_ROOT:-}"
requested_run_name="${RUN_NAME:-}"
# shellcheck source=params.env
source "$HERE/params.env"
TARGET_ATTENTION_BACKEND="${requested_attention_backend:-${TARGET_ATTENTION_BACKEND:-sdpa_per_sequence}}"

if [[ -n "${TARGET_TP_GPUS:-}" ]]; then
  TARGET_VISIBLE_GPUS="$TARGET_TP_GPUS"
  if [[ ! "$TARGET_TP_GPUS" =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ ]]; then
    echo "TARGET_TP_GPUS must contain numeric physical GPU indices" >&2
    exit 2
  fi
  IFS=',' read -r -a TARGET_PHYSICAL_TP_GPUS <<< "$TARGET_TP_GPUS"
  if [[ "${#TARGET_PHYSICAL_TP_GPUS[@]}" -ne "${TARGET_TP_SIZE}" ]]; then
    echo "TARGET_TP_GPUS must contain TARGET_TP_SIZE physical GPUs" >&2
    exit 2
  fi
  declare -A seen_devices=()
  for physical in "${TARGET_PHYSICAL_TP_GPUS[@]}"; do
    if [[ -n "${seen_devices[$physical]:-}" ]]; then
      echo "TARGET_TP_GPUS contains duplicate device $physical" >&2
      exit 2
    fi
    seen_devices[$physical]=1
  done
  TARGET_TP_GPUS=""
  for TARGET_TP_ORDINAL in "${!TARGET_PHYSICAL_TP_GPUS[@]}"; do
    if [[ -n "$TARGET_TP_GPUS" ]]; then
      TARGET_TP_GPUS+=","
    fi
    TARGET_TP_GPUS+="$TARGET_TP_ORDINAL"
  done
else
  if (( TARGET_TP_SIZE > 1 )); then
    echo "TARGET_TP_GPUS is required for multi-rank TP" >&2
    exit 2
  fi
  TARGET_VISIBLE_GPUS="${TARGET_GPU}"
  # CUDA_VISIBLE_DEVICES remaps the selected physical GPU to visible ordinal 0.
  TARGET_TP_GPUS="0"
fi

RUN="${requested_run_name:-${RUN_NAME:-$CASE}}"
EXP_DIR="${requested_exp_root:-$EXP_ROOT}/$RUN/target"
mkdir -p "$EXP_DIR"

POWER_MONITOR_PID=""
HOST_SAMPLE_PID=""
stop_power_monitor() {
  if [[ -n "${VLLM_METRICS_PID:-}" ]]; then
    kill "$VLLM_METRICS_PID" 2>/dev/null || true
    wait "$VLLM_METRICS_PID" 2>/dev/null || true
  fi
  if [[ -n "$HOST_SAMPLE_PID" ]]; then
    kill "$HOST_SAMPLE_PID" 2>/dev/null || true
    wait "$HOST_SAMPLE_PID" 2>/dev/null || true
  fi
  if [[ -n "$POWER_MONITOR_PID" ]]; then
    kill -TERM "$POWER_MONITOR_PID" 2>/dev/null || true
    wait "$POWER_MONITOR_PID" 2>/dev/null || true
    POWER_MONITOR_PID=""
  fi
}
start_power_monitor() {
  if [[ "${FASTSD_FINAL_METRICS:-0}" == 1 ]]; then
    export FASTSD_FINAL_TRACE_DIR="$EXP_DIR/final_trace"
    "$NODE2_PY" -m src.final_metrics "$EXP_DIR" "$$" >"$EXP_DIR/host_samples.log" 2>&1 &
    HOST_SAMPLE_PID=$!
  fi
  [[ "${TARGET_BACKEND:-cuda}" != npu ]] || return 0
  case "${POWER_MONITOR:-0}" in
    1|true|yes|on)
      "$NODE2_PY" -m src.power_monitor \
        --role target \
        --experiment-id "${POWER_EXPERIMENT_ID:-$RUN}" \
        --output-dir "$EXP_DIR" \
        --sample-interval-ms "${POWER_SAMPLE_INTERVAL_MS:-250}" \
        >"$EXP_DIR/power_monitor.log" 2>&1 &
      POWER_MONITOR_PID=$!
      echo "$POWER_MONITOR_PID" >"$EXP_DIR/power_monitor.pid"
      ;;
  esac
}
trap 'stop_power_monitor' EXIT
trap 'stop_power_monitor; exit 143' INT TERM

export CLOUD_SERVICE_HOST CLOUD_SERVICE_PORT
export TARGET_TP_SIZE TARGET_TP_GPUS
case "${TARGET_BACKEND:-cuda}" in
  npu)
    export FASTSD_TARGET_DEVICE="${FASTSD_TARGET_DEVICE:-npu:0}"
    export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-$TARGET_VISIBLE_GPUS}"
    ;;
  cuda)
    export FASTSD_TARGET_DEVICE="${FASTSD_TARGET_DEVICE:-cuda:0}"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES="$TARGET_VISIBLE_GPUS"
    ;;
  *) echo "unknown TARGET_BACKEND: $TARGET_BACKEND" >&2; exit 2 ;;
esac

if [[ "$CASE" == vllm-ar ]]; then
  vllm_python="${VLLM_PYTHON:-$NODE2_PY}"
  kv_per_rank=$(( ${KV_RESIDENCY_BUDGET_MB:-0} * 1024 * 1024 / TARGET_TP_SIZE ))
  vllm_args=(--host "$CLOUD_SERVICE_HOST" --port "$CLOUD_SERVICE_PORT"
             --model "$TARGET_MODEL_NODE2" --served-model-name fastsd-ar
             --tensor-parallel-size "$TARGET_TP_SIZE" --dtype "${TARGET_DTYPE:-bfloat16}"
             --max-num-seqs "$BATCH_SIZE" --max-num-batched-tokens "$TOKEN_BUDGET"
             --max-model-len "${VLLM_MAX_MODEL_LEN:-4096}"
             --generation-config vllm --seed "$SEED" --trust-remote-code)
  (( ! kv_per_rank )) || vllm_args+=(--kv-cache-memory-bytes "$kv_per_rank")
  if [[ -n "${VLLM_KV_OFFLOADING_SIZE_GIB:-}" ]]; then
    vllm_args+=(--kv-offloading-size "$VLLM_KV_OFFLOADING_SIZE_GIB")
  fi
  start_power_monitor
  "$NODE2_PY" -m src.vllm_ar "$EXP_DIR" "$$" "http://$CLOUD_SERVICE_HOST:$CLOUD_SERVICE_PORT" \
    "${TARGET_BACKEND:-cuda}" "$TARGET_VISIBLE_GPUS" "$TARGET_TP_SIZE" "$BATCH_SIZE" "$TOKEN_BUDGET" \
    "$kv_per_rank" "${VLLM_KV_OFFLOADING_SIZE_GIB:-}" "${VLLM_MAX_MODEL_LEN:-4096}" >"$EXP_DIR/vllm_metrics.log" 2>&1 &
  VLLM_METRICS_PID=$!
  printf 'vLLM launcher:' >&2
  printf ' %q' "$vllm_python" -m vllm.entrypoints.openai.api_server "${vllm_args[@]}" >&2
  printf '\n' >&2
  "$vllm_python" -m vllm.entrypoints.openai.api_server "${vllm_args[@]}"
  exit
fi

TARGET_LAUNCH=("$NODE2_PY")
if (( TARGET_TP_SIZE > 1 )) && [[ "${TARGET_BACKEND:-cuda}" == cuda || "${FASTSD_NPU_TP_TRANSFER:-hccl}" == hccl ]]; then
  if [[ "$FASTSD_TARGET_DEVICE" != "${TARGET_BACKEND:-cuda}:0" ]]; then
    echo 'TP requires logical device 0 after device remapping' >&2
    exit 2
  fi
  TP_MASTER_PORT="${TP_MASTER_PORT:-0}"
  if [[ ! "$TP_MASTER_PORT" =~ ^(0|[1-9][0-9]{0,4})$ ]] || (( TP_MASTER_PORT > 65535 )); then
    echo 'TP_MASTER_PORT must be between 0 and 65535' >&2
    exit 2
  fi
  if [[ "$TP_MASTER_PORT" != 0 && "$TP_MASTER_PORT" == "$CLOUD_SERVICE_PORT" ]]; then
    echo 'TP_MASTER_PORT and CLOUD_SERVICE_PORT must be different' >&2
    exit 2
  fi
  NODE2_PY_PATH=$(command -v "$NODE2_PY")
  TORCHRUN="$(dirname "$NODE2_PY_PATH")/torchrun"
  if [[ -x "$TORCHRUN" ]]; then
    TORCHRUN_CMD=("$TORCHRUN")
  elif [[ -x "${FASTSD_TORCHRUN:-/home/zhangh/venvs/fastsd_npu/bin/torchrun}" ]]; then
    TORCHRUN_CMD=("${FASTSD_TORCHRUN:-/home/zhangh/venvs/fastsd_npu/bin/torchrun}")
  else
    # The NPU wrapper is not next to the venv's torchrun when it is used as
    # NODE2_PY; run the same distributed entry through that interpreter.
    TORCHRUN_CMD=("$NODE2_PY_PATH" -m torch.distributed.run)
  fi
  export PYTHON_EXEC="$NODE2_PY_PATH"
  TARGET_LAUNCH=("${TORCHRUN_CMD[@]}" --nproc_per_node="$TARGET_TP_SIZE" --nnodes=1
                 --master_addr=127.0.0.1 --master_port="$TP_MASTER_PORT")
  if [[ "$TP_MASTER_PORT" == 0 ]]; then
    # Static rendezvous would pass MASTER_PORT=0 on to every rank.
    TARGET_LAUNCH+=(--rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:0 --local_addr=127.0.0.1)
  fi
  printf 'target launcher:' >&2
  printf ' %q' "${TARGET_LAUNCH[@]}" >&2
  printf '\n' >&2
fi

RESIDENCY=(
  --kv_residency_budget_mb "$KV_RESIDENCY_BUDGET_MB"
  --kv_prefetch_online_fraction "$KV_PREFETCH_ONLINE_FRACTION"
  --kv_prefetch_implementation "${KV_PREFETCH_IMPLEMENTATION:-h1}"
  --kv_prefetch_chunk_kb "${KV_PREFETCH_CHUNK_KB:-4096}"
  --kv_prefetch_rate_mb_s "${KV_PREFETCH_RATE_MB_S:-100000}"
  --kv_prefetch_idle_rate_mb_s "${KV_PREFETCH_IDLE_RATE_MB_S:-100000}"
  --no-measure_forward_gpu
)
if [[ -n "${KV_PREFETCH_MB:-}" ]]; then
  RESIDENCY+=(--kv_prefetch_mb "$KV_PREFETCH_MB")
fi
if [[ -n "${PINNED_POOL_MB:-}" ]]; then
  RESIDENCY+=(--pinned_pool_mb "$PINNED_POOL_MB")
fi
if [[ "${KV_OVERLAP_AUTO_FALLBACK:-1}" == "0" ]]; then
  RESIDENCY+=(--no-kv_overlap_auto_fallback)
fi

ENERGY=(--no-measure_energy)
case "${MEASURE_ENERGY:-0}" in
  1|true|yes|on) ENERGY=(--measure_energy) ;;
esac

COMMON=(
  --target_model "$TARGET_MODEL_NODE2"
  --target_dtype "${TARGET_DTYPE:-bfloat16}" --draft_dtype "${DRAFT_DTYPE:-bfloat16}"
  --target_device "$FASTSD_TARGET_DEVICE"
  --target_tp_size "${TARGET_TP_SIZE:-1}"
  --target_tp_gpus "${TARGET_TP_GPUS:-0}"
  --batch_size "$BATCH_SIZE" --token_budget "$TOKEN_BUDGET"
  --max_tokens "$MAX_TOKENS" --num_drafts "$INSTANCES" --gamma "$GAMMA"
  --seed "$SEED"
  --verify_method "${VERIFY_METHOD:-rejection}" --draft_top_k "${DRAFT_TOP_K:-64}" --temp "$TEMPERATURE" --top_k "$TOP_K" --top_p "$TOP_P" --stop_policy "${STOP_POLICY:-eos}"
  "${ENERGY[@]}" --no-pipeline_gamma_adapt
  --target_attention_backend "$TARGET_ATTENTION_BACKEND" --kv_batch_mode varlen
  --target_compile "${TARGET_COMPILE:-eager}"
  --session_idle_timeout "${SESSION_IDLE_TIMEOUT:-0}"
  --exp_name "$EXP_DIR"
  "${RESIDENCY[@]}"
)

DRAFT_MODEL_RESOLVED="${DRAFT_MODEL:-$N2_DRAFT_MODEL}"
if [[ "${TARGET_BACKEND:-cuda}" == npu && -n "$DRAFT_MODEL_RESOLVED" && ! -d "$DRAFT_MODEL_RESOLVED" ]]; then
  _npu_tok_dir="/home/zhangh/workspace/notes/fastsd/exp/npu-table6-20261202/draft-tokenizers/${DRAFT_MODEL_RESOLVED##*/}"
  if [[ -d "$_npu_tok_dir" ]]; then
    DRAFT_MODEL_RESOLVED="$_npu_tok_dir"
  fi
fi

BASELINE_RESIDENCY=(--kv_residency_victim_policy lru)

case "$CASE" in
  ar|target-only|target_only)
    export FASTSD_TARGET_MODE=ar
    start_power_monitor
    "${TARGET_LAUNCH[@]}" cloud/cloud_service.py "${COMMON[@]}" \
      --profile vanilla --server_sched_mode vanilla --scheduler_policy fifo \
      --prefill_chunk_quantum "${AR_PREFILL_CHUNK_TOKENS:-128}" \
      --no-enable_pipeline --no-enable_proactive_draft \
      --no-enable_latency_priority --no-overlap_prefill_first_draft \
      --no-kv_prefetch --kv_prefetch_mode overlap \
      "${BASELINE_RESIDENCY[@]}"
    ;;
  fastsd|fastsd_noprefetch|fastsd_lru|fastsd_lru_noprefetch|fastsd_fifo|specedge_validate)
    export FASTSD_TARGET_MODE=speculative
    policy=legacy
    [[ "$CASE" != fastsd_fifo ]] || policy=fifo
    COMMON+=(--draft_model "$DRAFT_MODEL_RESOLVED" --profile custom
             --server_sched_mode "${CASE%%_*}" --validate_chain --scheduler_policy "$policy"
             --enable_pipeline --enable_proactive_draft --no-overlap_prefill_first_draft)
    if [[ "$CASE" == fastsd* ]]; then
      victim=cost_minus_idle_descending
      [[ "$CASE" != fastsd_lru* ]] || victim=lru
      COMMON+=(--predicted_pool)
      if [[ "$CASE" == *_noprefetch ]]; then
        COMMON+=(--enable_latency_priority --no-kv_prefetch)
      else
        COMMON+=(--enable_latency_priority --kv_prefetch)
      fi
      COMMON+=(--kv_residency_victim_policy "$victim")
    else
      COMMON+=(--no-enable_latency_priority --no-kv_prefetch "${BASELINE_RESIDENCY[@]}")
    fi
    start_power_monitor
    "${TARGET_LAUNCH[@]}" cloud/cloud_service.py "${COMMON[@]}"
    ;;
  sd-cpu|standard_sd|standard-sd-kv-budget|standard-sd-kv-budget-lru|standard-sd-kv-budget-random|specedge|specedge-single-chain)
    export FASTSD_TARGET_MODE=speculative
    COMMON+=(--draft_model "$DRAFT_MODEL_RESOLVED")
    start_power_monitor
    case "$CASE" in
      standard-sd-kv-budget) BASELINE_RESIDENCY=(--kv_residency_victim_policy cost_minus_idle_descending) ;;
      standard-sd-kv-budget-random) BASELINE_RESIDENCY=(--kv_residency_victim_policy random) ;;
    esac
    scheduler=standard_sd
    [[ "$CASE" != specedge* ]] || scheduler=specedge
    # Both baselines use continuous FIFO batching and demand KV restores.
    "${TARGET_LAUNCH[@]}" cloud/cloud_service.py "${COMMON[@]}" \
      --profile vanilla --server_sched_mode "$scheduler" \
      --no-enable_pipeline --no-overlap_prefill_first_draft \
      --no-enable_proactive_draft --no-enable_latency_priority \
      --no-kv_prefetch --kv_prefetch_mode overlap \
      "${BASELINE_RESIDENCY[@]}"
    ;;
  fastsd*)
    export FASTSD_TARGET_MODE=speculative
    COMMON+=(--draft_model "${DRAFT_MODEL:-$N2_DRAFT_MODEL}")
    policy=legacy
    [[ "$CASE" != *norobin* ]] || policy=fifo
    scheduler=fastsd
    [[ "$CASE" != fastsd-prefetch-driven ]] || scheduler=prefetch_driven
    FASTSD_FLAGS=(--profile custom --server_sched_mode "$scheduler" --scheduler_policy "$policy")
    if [[ "$CASE" == *norobin* ]]; then
      FASTSD_FLAGS+=(--batch_planner standard_sd_fifo --kv_residency_victim_policy cost_minus_idle_descending)
    fi
    if [[ "$CASE" == fastsd-predicted-pool* ]]; then
      FASTSD_FLAGS+=(--predicted_pool)
    elif [[ "$CASE" == fastsd-frozen-batch ]]; then
      FASTSD_FLAGS+=(--freeze_prefetch_batch --kv_residency_victim_policy cost_minus_idle_descending)
    elif [[ "$CASE" == fastsd ]]; then
      FASTSD_FLAGS+=(--prefetch_session_lookahead --kv_residency_victim_policy cost_minus_idle_descending)
    fi
    if [[ "$CASE" == *-lru ]]; then
      FASTSD_FLAGS+=(--kv_residency_victim_policy lru)
    elif [[ "$CASE" == *-random ]]; then
      FASTSD_FLAGS+=(--kv_residency_victim_policy random)
    elif [[ "$CASE" == fastsd-kv-budget || "$CASE" == fastsd-predicted-pool* ]]; then
      FASTSD_FLAGS+=(--kv_residency_victim_policy cost_minus_idle_descending)
    fi
    if [[ "$CASE" == *nopipeline* ]]; then
      FASTSD_FLAGS+=(--no-enable_pipeline --no-overlap_prefill_first_draft)
    else
      FASTSD_FLAGS+=(--enable_pipeline --overlap_prefill_first_draft)
    fi
    if [[ "$CASE" == *noproactive* ]]; then
      FASTSD_FLAGS+=(--no-enable_proactive_draft)
    else
      FASTSD_FLAGS+=(--enable_proactive_draft)
    fi
    if [[ "$CASE" == *nolatency* ]]; then
      FASTSD_FLAGS+=(--no-enable_latency_priority)
    else
      FASTSD_FLAGS+=(--enable_latency_priority)
    fi
    if [[ "$CASE" == *noprefetch* || "$CASE" == *-no-prefetch* ]]; then
      FASTSD_FLAGS+=(--no-kv_prefetch)
    else
      FASTSD_FLAGS+=(--kv_prefetch)
    fi
    start_power_monitor
    "${TARGET_LAUNCH[@]}" cloud/cloud_service.py "${COMMON[@]}" \
      "${FASTSD_FLAGS[@]}" --kv_prefetch_mode overlap
    ;;
  *)
    echo "unknown case: $CASE (expected sd-cpu or a fastsd* variant)" >&2
    exit 2
    ;;
esac
