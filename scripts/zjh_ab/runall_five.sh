#!/usr/bin/env bash
# FastSD/prefetch experiment runner.
#
# Run on node1 or use --controller-node npu from the 910B3 checkout.
#   cd /home/zhangh/workspace/new_new_fastsd
#   bash scripts/zjh_ab/runall_humaneval_128.sh
#
# The controller syncs runtime files to the remote target and edges.
# A persistent supervisor owns each target, edge and tunnel process tree.
# A dropped control connection therefore does not kill the remote jobs.  The
# tunnel guard uses ordinary ssh keepalives and reconnects without autossh.
# Existing result directories are never removed; use a fresh RUN_TAG for
# each campaign.
set -euo pipefail

SCRIPT_SOURCE="${BASH_SOURCE[0]:-$PWD/scripts/zjh_ab/runall_five.sh}"
ROOT="$(cd "$(dirname "$SCRIPT_SOURCE")/../.." && pwd)"
ORIGINAL_ARGS=("$@")

# The same option table drives parsing and --help. Values set here take
# precedence over the legacy environment variables and launcher defaults.
cli_options() {
  cat <<'EOF'
Suite and workload|
suite|RUNALL_SUITE|five, fastsd_abba, arrival, lambda, final
method|FINAL_METHOD|final suite: fastsd, fastsd_noprefetch, fastsd_lru, fastsd_lru_noprefetch, fastsd_fifo
mindie-url|MINDIE_URL|MindIE base URL reachable from all active edges (default: use existing SSH tunnels and --port-base)
specedge-max-context|SPECEDGE_MAX_CONTEXT|SpecEdge context limit in tokens (default: 2048)
final-spec|FINAL_SPEC|JSON run spec for final CSV collection
run-tag|RUN_TAG|unique campaign name
dataset|DATASET|humaneval, or gsm8k/sharegpt/longbench with --suite final
dataset-source|DATASET_SOURCE|source JSONL file
dataset-placement|DATASET_PLACEMENT|JSON file assigning datasets to nodes or local workers (final static replicas)
dataset-assignment|DATASET_ASSIGNMENT|replicate (default), shard, or central with fastsd_central_queue
total-requests|TOTAL_REQUESTS|total request count in shard mode
n1-requests|N1_REQUESTS|node1 requests in shard mode
n2-requests|N2_REQUESTS|node2 requests in shard mode
n3-requests|N3_REQUESTS|node3 requests in shard mode
n4-requests|N4_REQUESTS|node4 requests in shard mode
arrival|ARRIVAL_RATE|arrival rate in req/s (default 1.6)
arrival-distribution|ARRIVAL_DISTRIBUTION|poisson, staggered_rr or immediate
arrival-scope|ARRIVAL_SCOPE|per_node (five/ABBA) or total (arrival/lambda/final)
arrival-seed|ARRIVAL_SEED|arrival seed (default 1234)
ar-arrival|AR_ARRIVAL_RATE|override the AR baseline rate per node (default uses --arrival and --arrival-scope)
seed|SEED|model RNG seed (default 1234)
warmup-requests|WARMUP_REQUESTS|warm-up requests per edge worker
measurement-mode|MEASUREMENT_MODE|final: full (drain assignment, no deadline) or snapshot
duration-s|DURATION_S|enable fixed-duration final round, 180-2700 seconds (snapshot default 2400)
warmup-s|WARMUP_S|discard completions before this many seconds (default 60)
grace-s|GRACE_S|post-window drain time (default 120 seconds, 0 for token snapshots)
max-round-s|MAX_ROUND_S|whole-round deadline including setup and cleanup (snapshot default 3600)
snapshot-lookback-s|SNAPSHOT_LOOKBACK_S|token throughput and latency lookback at duration-s (four_methods default 600)
Inference and scheduling|
gamma|DIAG_GAMMA|fallback draft tokens per step (default 8; supports 4, 6, 8, 12, 16)
gamma-policy|FASTSD_GAMMA_POLICY|JSON draft-depth policy with node-local worker IDs or inclusive ranges
n1-gamma|N1_GAMMA|node1 draft tokens per step (default uses --gamma)
n2-gamma|N2_GAMMA|node2 draft tokens per step (default uses --gamma)
n3-gamma|N3_GAMMA|node3 draft tokens per step (default uses --gamma)
n4-gamma|N4_GAMMA|node4 draft tokens per step (default uses --gamma)
verify-method|VERIFY_METHOD|rejection (default) or greedy
temperature|TEMPERATURE|sampling temperature (default 0.7)
top-k|TOP_K|target top-k (default 0)
top-p|TOP_P|target top-p (default 1)
draft-top-k|DRAFT_TOP_K|rejection-mode draft support size (default 64)
target-dtype|TARGET_DTYPE|target model precision (default bfloat16)
draft-dtype|DRAFT_DTYPE|draft model precision (default bfloat16)
stop-policy|STOP_POLICY|eos (default) or dataset
batch-size|BATCH_SIZE|maximum batch size (default 32)
ar-prefill-chunk-tokens|AR_PREFILL_CHUNK_TOKENS|max prompt tokens per request per AR iteration (default 128)
token-budget|DIAG_BUDGET|forward tokens per batch (default 4096, minimum 16)
max-tokens|MAX_TOKENS|maximum generated tokens per request
wait-lambda|WAIT_LAMBDA|scheduler wait aging coefficient
wait-linear-until-s|WAIT_LINEAR_UNTIL_S|scheduler linear aging window in seconds
wait-linear-alpha|WAIT_LINEAR_ALPHA|scheduler linear aging coefficient
session-idle-timeout|SESSION_IDLE_TIMEOUT|target session idle timeout in seconds
KV cache|
kv-cache-budget|DIAG_KV_BUDGET_MB|MiB or G/GiB suffix (default 4GiB), 0 disables offload
prefetch-implementation|KV_PREFETCH_IMPLEMENTATION|h1 (default) or legacy
prefetch-mib|KV_PREFETCH_MB|prefetch budget in MiB (default 1024 for H1 and 256 for legacy)
prefetch-chunk-kib|KV_PREFETCH_CHUNK_KB|prefetch chunk size in KiB
prefetch-rate|KV_PREFETCH_RATE_MB_S|prefetch rate in MiB/s (0 unlimited)
prefetch-idle-rate|KV_PREFETCH_IDLE_RATE_MB_S|idle prefetch rate in MiB/s (0 unlimited)
prefetch-online-fraction|KV_PREFETCH_ONLINE_FRACTION|online prefetch rate fraction
prefetch-before-submit|KV_PREFETCH_BEFORE_SUBMIT|0 or 1 (legacy)
prefetch-lookahead-rounds|KV_PREFETCH_LOOKAHEAD_ROUNDS|prefetch lookahead in rounds (legacy)
prefetch-horizon-limit|KV_PREFETCH_HORIZON_LIMIT|maximum prefetch horizon (legacy)
prefetch-h2-max-pids|KV_PREFETCH_H2_MAX_PIDS|maximum horizon-2 sessions (legacy)
spec-chunk-kib|SPEC_CHUNK_KB|speculative transfer chunk size in KiB
kv-overlap-auto-fallback|KV_OVERLAP_AUTO_FALLBACK|0 or 1
Models and placement|
target-model|ALL_TARGET_MODELS|target model path on all hosts
server-target-model|TARGET_MODEL_NODE2|target model path on the target server
edge-target-model|EDGE_TARGET_MODEL|target tokenizer/model path on edge hosts
draft-model|ALL_DRAFT_MODELS|draft model path on all hosts
n1-draft-model|N1_DRAFT_MODEL|node1 draft model path
n2-draft-model|N2_DRAFT_MODEL|node2 and CUDA server draft model path
n3-draft-model|N3_DRAFT_MODEL|node3 draft model path
n4-draft-model|N4_DRAFT_MODEL|node4 draft model path
n4-target-model|N4_TARGET_MODEL|node4 target model path
total-drafts|TOTAL_DRAFTS|total number of draft instances
n1-drafts|N1_DRAFTS|node1 draft instances
n2-drafts|N2_DRAFTS|node2 draft instances
n3-drafts|N3_DRAFTS|node3 draft instances
n4-drafts|N4_DRAFTS|node4 draft instances
edge-threads|EDGE_THREADS|CPU threads per draft worker
cpu-reserve-cores|CPU_RESERVE_CORES|reserved CPU cores
cpu-load-warn-only|CPU_LOAD_WARN_ONLY|0 or 1
expected-draft-cpu-model|EXPECTED_DRAFT_CPU_MODEL|required CPU model substring
target-backend|TARGET_BACKEND|cuda or npu
target-attention-backend|TARGET_ATTENTION_BACKEND|target attention (sdpa_per_sequence, flash_attn_varlen, npu_fused_varlen, flash_attn_paged or npu_fused_paged)
target-compile|TARGET_COMPILE|target MLP compilation (eager, torchair or inductor)
target-gpu|TARGET_TP_GPUS|single physical device index
target-tp-gpus|TARGET_TP_GPUS|comma-separated physical device indices
target-tp-size|TARGET_TP_SIZE|number of target devices (default 1)
tp-master-port|TP_MASTER_PORT|CUDA TP rendezvous port (default 0 for automatic selection)
target-min-free-mib|TARGET_MIN_FREE_MB|minimum free device memory in MiB
npu-target-device|NPU_TARGET_DEVICE|visible NPU device (default npu:0)
Hosts and paths|
gpu-host|GPU_HOST|target SSH host
gpu-repo|GPU_REPO|target checkout
gpu-python|GPU_PY|target Python
gpu-exp-root|GPU_EXP_ROOT|target experiment output directory
controller-node|RUNALL_CONTROLLER|node1 or npu (default npu when the local NPU Python wrapper exists)
n1-host|N1_HOST|node1 SSH host when the controller is on 910B3
n1-repo|N1_REPO|node1 checkout
n1-python|N1_PY|node1 Python
n1-exp-root|N1_EXP_ROOT|node1 experiment output directory
n2-host|N2_HOST|node2 SSH host
n2-repo|N2_REPO|node2 checkout
n2-python|N2_PY|node2 Python
n2-exp-root|N2_EXP_ROOT|node2 experiment output directory
n3-host|N3_HOST|node3 SSH host
n3-repo|N3_REPO|node3 checkout
n3-python|N3_PY|node3 Python
n3-exp-root|N3_EXP_ROOT|node3 experiment output directory
n4-host|N4_HOST|node4 SSH host
n4-repo|N4_REPO|node4 checkout
n4-python|N4_PY|node4 Python
n4-exp-root|N4_EXP_ROOT|node4 experiment output directory
n4-draft-devices|N4_DRAFT_DEVICES|physical NPU indices for node4 drafts, up to seven cards
n4-draft-layout|N4_DRAFT_LAYOUT|exact CPU and physical NPU draft counts on node4, e.g. cpu=40,5=8,6=9,7=9
npu-proxy-jump|NPU_PROXY_JUMP|SSH jump host for node4 target
n2-npu-host|N2_NPU_HOST|node4 address as seen from node2
n1-relay-ip|N1_RELAY_IP|node1 relay address
npu-sync-runtime|NPU_SYNC_RUNTIME|0 or 1
target-on-n2|TARGET_ON_N2|0 or 1
direct-target|DIRECT_TARGET|1 for direct CPU to NPU HTTP, 0 for SSH tunnel fallback
direct-target-host|TARGET_DIRECT_HOST|reachable NPU address for direct HTTP (default 219.216.64.157)
direct-target-port|DIRECT_TARGET_PORT|NPU HTTP port used in direct mode (default PORT_BASE)
local-python|LOCAL_PY|controller Python
nfs-root|NFS_ROOT|shared output root
report-root|REPORT_ROOT|report directory
state-root|RUNALL_STATE_ROOT|controller state directory
ssh-control-dir|SSH_CONTROL_DIR|SSH multiplexing socket directory
port-base|PORT_BASE|first target HTTP port
tunnel-base|TUNNEL_BASE|first local tunnel port
manual-tunnel|MANUAL_TUNNEL|0 or 1
ssh-check-sshd|SSH_CHECK_SSHD|0 or 1
ssh-min-maxstartups|SSH_MIN_MAXSTARTUPS|required sshd MaxStartups
ssh-min-maxsessions|SSH_MIN_MAXSESSIONS|required sshd MaxSessions
skip-sync|SKIP_SYNC|0 or 1
sync-only|SYNC_ONLY|0 or 1
Timing and telemetry|
measure-energy|MEASURE_ENERGY|0 or 1
power-monitor|POWER_MONITOR|0 or 1
power-sample-interval-ms|POWER_SAMPLE_INTERVAL_MS|power telemetry interval in ms
power-txt-interval-ms|POWER_TXT_INTERVAL_MS|device telemetry interval in ms
ready-timeout|READY_TIMEOUT|target readiness and warm-up timeout in seconds
round-timeout|ROUND_TIMEOUT|round timeout in seconds
request-timeout|FASTSD_REQUEST_TIMEOUT_S|target request timeout in seconds
edge-request-timeout|EDGE_REQUEST_TIMEOUT_S|edge request timeout in seconds
ar-request-timeout|AR_REQUEST_TIMEOUT_S|AR request timeout in seconds
edge-health-timeout|HEALTH_TIMEOUT_S|edge health timeout in seconds
clock-uncertainty-ms|TIMING_MAX_CLOCK_UNCERTAINTY_MS|edge clock calibration tolerance in ms
stop-timeout|STOP_TIMEOUT|graceful stop timeout in seconds
tunnel-timeout|TUNNEL_TIMEOUT|tunnel readiness timeout in seconds
gpu-release-timeout|GPU_RELEASE_TIMEOUT|GPU release timeout in seconds
port-release-timeout|PORT_RELEASE_TIMEOUT|port release timeout in seconds
collect-retries|COLLECT_RETRIES|artifact collection attempts
collect-retry-delay|COLLECT_RETRY_DELAY|initial collection retry delay in seconds
collect-timeout|COLLECT_TIMEOUT|artifact transfer timeout in seconds
idempotency-max-entries|FASTSD_IDEMPOTENCY_MAX_ENTRIES|target deduplication capacity
idempotency-ttl|FASTSD_IDEMPOTENCY_TTL_S|target deduplication TTL in seconds
EOF
}

usage() {
  printf '%s\n' 'Usage: runall_five.sh [--plan] [--option value ...]' \
    'Arguments override environment variables. --plan prints settings without SSH or writes.'
  while IFS='|' read -r option variable description; do
    if [[ -z "$variable" ]]; then
      printf '\n%s\n' "$option"
    else
      printf '  %-31s %s\n' "--$option" "$description"
    fi
  done < <(cli_options)
}

cli_error() { printf 'runall_five.sh: %s\n' "$*" >&2; exit 2; }
# Use a whitelist rather than allowing arbitrary environment assignment.
declare -A CLI_OPTIONS=()
while IFS='|' read -r option variable _; do
  [[ -z "$variable" ]] || CLI_OPTIONS[$option]="$variable"
done < <(cli_options)
PLAN_ONLY=0
while (( $# )); do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --plan) PLAN_ONLY=1; shift; continue ;;
    --*) option="${1%%=*}"; option="${option#--}" ;;
    *) cli_error "unexpected argument $1 (see --help)" ;;
  esac
  case "$option" in
    batchsize) option=batch-size ;;
    tokenbudget) option=token-budget ;;
    kvcachebudget|kv-cache-budget-mib|kv-budget-mib) option=kv-cache-budget ;;
    arrival-rate) option=arrival ;;
    target-tp-devices) option=target-tp-gpus ;;
    ar-arrival-rate) option=ar-arrival ;;
  esac
  variable="${CLI_OPTIONS[$option]:-}"
  [[ -n "$variable" ]] || cli_error "unknown option $1 (see --help)"
  if [[ "$1" == *=* ]]; then
    value="${1#*=}"
  else
    (( $# >= 2 )) && [[ "$2" != --* ]] || cli_error "--$option requires a value"
    value="$2"
    shift
  fi
  [[ -n "$value" ]] || cli_error "--$option requires a value"
  case "$variable" in
    ALL_TARGET_MODELS) TARGET_MODEL_NODE2="$value" EDGE_TARGET_MODEL="$value" N4_TARGET_MODEL="$value" ;;
    ALL_DRAFT_MODELS) N1_DRAFT_MODEL="$value" N2_DRAFT_MODEL="$value" N3_DRAFT_MODEL="$value" N4_DRAFT_MODEL="$value" ;;
    *) printf -v "$variable" '%s' "$value" ;;
  esac
  # An explicit single-device selection also overrides an inherited TP size.
  [[ "$option" != target-gpu ]] || TARGET_TP_SIZE=1
  shift
done

if [[ -n "${FINAL_METHOD:-}" ]]; then
  RUNALL_SUITE="${RUNALL_SUITE:-final}"
else
  RUNALL_SUITE="${RUNALL_SUITE:-five}"
fi
if [[ "$RUNALL_SUITE" == final ]]; then
  FASTSD_FINAL_METRICS=1
  case "${FINAL_METHOD:-fastsd}" in
    fastsd|fastsd_validate_predicted_pool|fastsd_validate_predict_pool) FINAL_METHOD=fastsd ;;
    fastsd_noprefetch|fastsd_validate_predicted_pool_no_prefetch) FINAL_METHOD=fastsd_noprefetch ;;
    fastsd_lru|fastsd_validate_predicted_pool_lru) FINAL_METHOD=fastsd_lru ;;
    fastsd_lru_noprefetch|fastsd_validate_predicted_pool_no_prefetch_lru) FINAL_METHOD=fastsd_lru_noprefetch ;;
    fastsd_fifo|no_robin|fastsd_validate_predicted_pool_fifo) FINAL_METHOD=fastsd_fifo ;;
    target_only|target-only|ar) FINAL_METHOD=target_only ;;
    standard_sd|standard-sd|sd-cpu) FINAL_METHOD=standard_sd ;;
    specedge_validate|specedge) FINAL_METHOD=specedge_validate ;;
    *) cli_error "unknown FINAL_METHOD: $FINAL_METHOD" ;;
  esac
fi

MINDIE=0
MINDIE_URL="${MINDIE_URL:-}"
if [[ "$RUNALL_SUITE" == final && "${FINAL_METHOD:-}" == mindie ]]; then
  MINDIE=1
  TARGET_BACKEND="${TARGET_BACKEND:-npu}"
  WARMUP_REQUESTS="${WARMUP_REQUESTS:-1}"
  [[ "$TARGET_BACKEND" == npu ]] || cli_error 'MindIE requires --target-backend npu'
  [[ "${STOP_POLICY:-eos}" == eos ]] || cli_error 'MindIE supports --stop-policy eos'
  [[ "$WARMUP_REQUESTS" =~ ^(0|[1-9][0-9]*)$ ]] || cli_error 'invalid MindIE warm-up request count'
  if [[ -n "$MINDIE_URL" ]]; then
    [[ "$MINDIE_URL" =~ ^https?://[^/@?#[:space:]]+/?$ ]] || cli_error 'MindIE URL must be an HTTP(S) service base URL'
    MANUAL_TUNNEL=1
  fi
fi

if [[ -z "${RUNALL_CONTROLLER:-}" ]]; then
  RUNALL_CONTROLLER=node1
  [[ ! -x "$ROOT/run_npu_python.sh" ]] || RUNALL_CONTROLLER=npu
fi
NPU_CONTROLLER=0
case "$RUNALL_CONTROLLER" in
  node1) ;;
  npu)
    NPU_CONTROLLER=1
    TARGET_BACKEND=npu TARGET_ON_N2=0 GPU_HOST=local N4_HOST=local
    N4_REPO="$ROOT" GPU_REPO="$ROOT"
    N4_PY="${N4_PY:-$ROOT/run_npu_python.sh}"
    GPU_PY="${GPU_PY:-$N4_PY}" LOCAL_PY="${LOCAL_PY:-$N4_PY}"
    N1_HOST="${N1_HOST:-zhangh@202.199.13.149}"
    N1_REPO="${N1_REPO:-/home/zhangh/workspace/new_new_fastsd}"
    N2_HOST="${N2_HOST:-zhangh@node2.sanzo.top}"
    N2_REPO="${N2_REPO:-/home/hdd/zhangh/workspace/new_new_fastsd}"
    N3_HOST="${N3_HOST:-zhangh@10.66.0.2}"
    N3_REPO="${N3_REPO:-/home/zhangh/workspace/new_new_fastsd}"
    N1_EXP_ROOT="${N1_EXP_ROOT:-/dev/shm/fastsd_exp/node1}"
    NPU_PROXY_JUMP=""
    ;;
  *) cli_error 'controller-node must be node1 or npu' ;;
esac
N1_HOST="${N1_HOST:-local}" N1_REPO="${N1_REPO:-$ROOT}"
N4_DRAFT_DEVICES="${N4_DRAFT_DEVICES:-}"
N4_DRAFT_LAYOUT="${N4_DRAFT_LAYOUT:-}"
N4_DRAFTS="${N4_DRAFTS:-0}"
N4_REQUESTS="${N4_REQUESTS:-0}"
N4_HOST="${N4_HOST:-npu}"
N4_REPO="${N4_REPO:-/home/zhangh/workspace/code}"
N4_PY="${N4_PY:-/home/zhangh/venvs/fastsd_npu/bin/python}"
N4_EXP_ROOT="${N4_EXP_ROOT:-$N4_REPO/runtime/node4}"
NPU_TARGET_DEVICE="${NPU_TARGET_DEVICE:-npu:0}"
NPU_SYNC_RUNTIME="${NPU_SYNC_RUNTIME:-1}"
NPU_PROXY_JUMP="${NPU_PROXY_JUMP-${N2_HOST:-}}"
N2_NPU_HOST="${N2_NPU_HOST:-$N4_HOST}"
N1_RELAY_IP="${N1_RELAY_IP:-202.199.13.149}"
RELAY_BIND=127.0.0.1
if (( ! NPU_CONTROLLER )) && [[ "$N4_DRAFTS" != 0 ]]; then
  GPU_HOST="$N4_HOST" GPU_REPO="$N4_REPO" GPU_PY="$N4_PY"
  TARGET_BACKEND="${TARGET_BACKEND:-npu}"
fi
TARGET_BACKEND="${TARGET_BACKEND:-cuda}"
NODE4_TARGET=0
if [[ "$TARGET_BACKEND" == npu ]]; then
  GPU_HOST="${GPU_HOST:-$N4_HOST}"
  if [[ "$GPU_HOST" == "$N4_HOST" ]]; then
    NODE4_TARGET=1
    GPU_REPO="${GPU_REPO:-$N4_REPO}" GPU_PY="${GPU_PY:-$N4_PY}"
    TARGET_ON_N2=0
    (( NPU_CONTROLLER )) || RELAY_BIND=0.0.0.0
  fi
  TARGET_ATTENTION_BACKEND="${TARGET_ATTENTION_BACKEND:-npu_fused_varlen}"
else
  TARGET_ATTENTION_BACKEND="${TARGET_ATTENTION_BACKEND:-sdpa_per_sequence}"
fi
for setting in GPU_HOST N2_HOST N3_HOST GPU_REPO N2_REPO N3_REPO TARGET_ON_N2; do
  printf -v "$setting" '%s' "${!setting:-}"
done
N2_PY="${N2_PY:-/home/hdd/zhangh/envs/new_fastsd/bin/python}"
N3_PY="${N3_PY:-/home/zhangh/envs/fastsd_cpu/bin/python}"
N1_PY="${N1_PY:-/home/zhangh/venvs/fastsd_cpu/bin/python}"
LOCAL_PY="${LOCAL_PY:-/home/zhangh/venvs/fastsd_cpu/bin/python}"
GPU_PY="${GPU_PY:-/home/hdd/zhangh/envs/new_fastsd/bin/python}"
TARGET_TP_GPUS="${TARGET_TP_GPUS:-}"
if (( ${TARGET_TP_SIZE:-1} > 1 )) && [[ -z "$TARGET_TP_GPUS" ]]; then
  # A single TARGET_GPU is not a multi-device placement. Use the allocator's
  # visible logical ordinals unless TARGET_TP_GPUS explicitly overrides them.
  TARGET_TP_GPUS="$(seq -s, 0 $(( ${TARGET_TP_SIZE:-1} - 1 )))"
elif [[ -z "$TARGET_TP_GPUS" ]]; then
  TARGET_TP_GPUS="${TARGET_GPU:-}"
  if (( NPU_CONTROLLER )); then TARGET_TP_GPUS="${TARGET_TP_GPUS:-0}"; fi
fi
TARGET_GPU="$TARGET_TP_GPUS"
TARGET_MIN_FREE_MB="${TARGET_MIN_FREE_MB:-20000}"
COLLECT_RETRIES="${COLLECT_RETRIES:-5}"
COLLECT_RETRY_DELAY="${COLLECT_RETRY_DELAY:-2}"
if [[ "${MEASUREMENT_MODE:-}" == full ]]; then
  COLLECT_TIMEOUT="${COLLECT_TIMEOUT:-1800}"
else
  COLLECT_TIMEOUT="${COLLECT_TIMEOUT:-12}"
fi
PORT_BASE="${PORT_BASE:-40003}"
PORT="${PORT:-$PORT_BASE}"
if (( ${DIRECT_TARGET:-0} )) && [[ -n "${DIRECT_TARGET_PORT:-}" ]]; then
  PORT_BASE="$DIRECT_TARGET_PORT"
  PORT="$DIRECT_TARGET_PORT"
fi
TUNNEL_BASE="${TUNNEL_BASE:-40004}"
TUNNEL_PORT="${TUNNEL_PORT:-$TUNNEL_BASE}"
RELAY_PORT="${RELAY_PORT:-$((TUNNEL_BASE + 10))}"
N2_TUNNEL_PORT="${N2_TUNNEL_PORT:-$TUNNEL_BASE}"
N3_TUNNEL_PORT="${N3_TUNNEL_PORT:-$TUNNEL_BASE}"
if (( NODE4_TARGET && ! NPU_CONTROLLER )); then
  N2_TUNNEL_PORT="$PORT"
fi
NFS_ROOT="${NFS_ROOT:-/mnt/nfs0/zhangh/fastsd_exp}"
GPU_EXP_ROOT="${GPU_EXP_ROOT:-/dev/shm/fastsd_exp/target}"
N2_EXP_ROOT="${N2_EXP_ROOT:-/dev/shm/fastsd_exp/node2}"
N3_EXP_ROOT="${N3_EXP_ROOT:-/dev/shm/fastsd_exp/node3}"
N1_EXP_ROOT="${N1_EXP_ROOT:-$NFS_ROOT/node1}"
N2_DRAFT_MODEL="${N2_DRAFT_MODEL:-/mnt/nfs0/zhangh/models/Qwen3-0.6B}"
N1_DRAFT_MODEL="${N1_DRAFT_MODEL:-/mnt/nfs0/zhangh/models/Qwen3-0.6B}"
N3_DRAFT_MODEL="${N3_DRAFT_MODEL:-/mnt/nfs0/zhangh/models/Qwen3-0.6B}"
N1_TARGET_MODEL="${N1_TARGET_MODEL:-/mnt/nfs0/zhangh/models/Qwen3-8B}"
N4_TARGET_MODEL="${N4_TARGET_MODEL:-${TARGET_MODEL_NODE2:-$N1_TARGET_MODEL}}"
N4_DRAFT_MODEL="${N4_DRAFT_MODEL:-$N1_DRAFT_MODEL}"
FINAL_METRICS="${FASTSD_FINAL_METRICS:-0}"
DATASET="${DATASET:-humaneval}"
if [[ "$DATASET" == humaneval ]]; then
  DATASET_SOURCE="${DATASET_SOURCE:-${HUMANEVAL_SOURCE:-$ROOT/data/humaneval.jsonl}}"
else
  DATASET_SOURCE="${DATASET_SOURCE:-$ROOT/data/$DATASET.jsonl}"
fi
MAX_TOKENS="${MAX_TOKENS:-400}"
SEED="${SEED:-1234}"
TOTAL_DRAFTS="${TOTAL_DRAFTS:-128}"
N1_DRAFTS="${N1_DRAFTS:-24}"
N2_DRAFTS="${N2_DRAFTS:-24}"
N3_DRAFTS="${N3_DRAFTS:-80}"
EDGE_THREADS="${EDGE_THREADS:-2}"
CPU_RESERVE_CORES="${CPU_RESERVE_CORES:-4}"
CPU_LOAD_WARN_ONLY="${CPU_LOAD_WARN_ONLY:-1}"
ARRIVAL_DISTRIBUTION="${ARRIVAL_DISTRIBUTION:-poisson}"
ARRIVAL_RATE="${ARRIVAL_RATE:-1.6}"
BATCH_SIZE="${BATCH_SIZE:-32}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_K="${TOP_K:-0}"
TOP_P="${TOP_P:-1}"
DRAFT_TOP_K="${DRAFT_TOP_K:-64}"
AR_ARRIVAL_RATE="${AR_ARRIVAL_RATE:-}"
POWER_MONITOR="${POWER_MONITOR:-1}"
MEASURE_ENERGY="${MEASURE_ENERGY:-1}"
POWER_SAMPLE_INTERVAL_MS="${POWER_SAMPLE_INTERVAL_MS:-250}"
N1_REQUESTS="${N1_REQUESTS:-31}"
N2_REQUESTS="${N2_REQUESTS:-31}"
N3_REQUESTS="${N3_REQUESTS:-102}"
POWER_TXT_INTERVAL_MS="${POWER_TXT_INTERVAL_MS:-250}"
REPORT_ROOT="${REPORT_ROOT:-$NFS_ROOT/reports}"
READY_TIMEOUT="${READY_TIMEOUT:-1200}"
STOP_TIMEOUT="${STOP_TIMEOUT:-180}"
TUNNEL_TIMEOUT="${TUNNEL_TIMEOUT:-45}"
GPU_RELEASE_TIMEOUT="${GPU_RELEASE_TIMEOUT:-30}"
PORT_RELEASE_TIMEOUT="${PORT_RELEASE_TIMEOUT:-10}"
SSH_CHECK_SSHD="${SSH_CHECK_SSHD:-1}"
SSH_MIN_MAXSTARTUPS="${SSH_MIN_MAXSTARTUPS:-5}"
SSH_MIN_MAXSESSIONS="${SSH_MIN_MAXSESSIONS:-4}"
MANUAL_TUNNEL="${MANUAL_TUNNEL:-0}"
DIRECT_TARGET="${DIRECT_TARGET:-0}"
TARGET_DIRECT_HOST="${TARGET_DIRECT_HOST:-219.216.64.157}"
# Default name for this diagnostic campaign; callers may override RUN_TAG.
RUN_TAG="${RUN_TAG:-h1_pair_$(date +%Y%m%d_%H%M%S)}"
SYNC_ONLY="${SYNC_ONLY:-0}"
SKIP_SYNC="${SKIP_SYNC:-0}"
# Optional token budget override; both conditions use the same value.
TOKEN_BUDGET_OVERRIDE="${TOKEN_BUDGET_OVERRIDE:-}"
VERIFY_METHOD="${VERIFY_METHOD:-rejection}"
DATASET_ASSIGNMENT="${DATASET_ASSIGNMENT:-replicate}"
WINDOW_MODE=0
FULL_MODE=0
TOKEN_SNAPSHOT=0
case "${MEASUREMENT_MODE:-}" in
  full)
    [[ "$RUNALL_SUITE" == final && "$DATASET_ASSIGNMENT" != shard && -z "$AR_ARRIVAL_RATE" ]] ||
      cli_error 'full measurement requires --suite final, complete datasets and a shared --arrival'
    FULL_MODE=1
    ROUND_TIMEOUT=0  # GNU timeout 0 disables the edge process deadline.
    [[ "${FINAL_METHOD:-}" != fastsd_central_queue ]] || DATASET_ASSIGNMENT=central
    unset FASTSD_ROUND_HARD_EPOCH FASTSD_WINDOW_DURATION_S FASTSD_WINDOW_CUTOFF_EPOCH
    unset FASTSD_REPORT_{DURATION_S,WARMUP_S,GRACE_S,MAX_ROUND_S,SNAPSHOT_LOOKBACK_S}
    export MEASUREMENT_MODE=full
    ;;
  snapshot) SNAPSHOT_LOOKBACK_S="${SNAPSHOT_LOOKBACK_S:-600}" ;;
  "") ;;
  *) cli_error 'measurement mode must be full or snapshot' ;;
esac
if (( ! FULL_MODE )) && [[ -n "${DURATION_S:-}${WARMUP_S:-}${GRACE_S:-}${MAX_ROUND_S:-}${SNAPSHOT_LOOKBACK_S:-}" || "${FINAL_METHOD:-}" == fastsd_central_queue ]]; then
  WINDOW_MODE=1
  source "$ROOT/scripts/zjh_ab/phase_env.sh"
  if [[ "${FINAL_METHOD:-}" == fastsd_central_queue ]]; then
    DATASET_ASSIGNMENT=central
  else
    DATASET_ASSIGNMENT=replicate
  fi
  WARMUP_REQUESTS=0
  if [[ -n "${SNAPSHOT_LOOKBACK_S:-}" || "${FINAL_METHOD:-}" == fastsd_central_queue ]]; then
    TOKEN_SNAPSHOT=1
    DURATION_S="${DURATION_S:-2400}"
    MAX_ROUND_S="${MAX_ROUND_S:-3600}"
    GRACE_S="${GRACE_S:-0}"
  fi
  DURATION_S="${DURATION_S:-900}" WARMUP_S="${WARMUP_S:-60}" GRACE_S="${GRACE_S:-120}" MAX_ROUND_S="${MAX_ROUND_S:-1800}"
  for setting in DURATION_S WARMUP_S GRACE_S MAX_ROUND_S; do
    [[ "${!setting}" =~ ^(0|[1-9][0-9]{0,3})$ ]] || cli_error "$setting must be integer seconds"
  done
  (( 180 <= DURATION_S && DURATION_S <= 2700 && WARMUP_S < DURATION_S )) ||
    cli_error 'require 180 <= duration-s <= 2700 and 0 <= warmup-s < duration-s'
  if (( TOKEN_SNAPSHOT )); then
    if [[ -z "${SNAPSHOT_LOOKBACK_S:-}" ]]; then
      SNAPSHOT_LOOKBACK_S=$(( DURATION_S - WARMUP_S < 600 ? DURATION_S - WARMUP_S : 600 ))
    fi
    [[ "$SNAPSHOT_LOOKBACK_S" =~ ^[1-9][0-9]{0,3}$ ]] && (( SNAPSHOT_LOOKBACK_S <= DURATION_S - WARMUP_S )) ||
      cli_error 'require 1 <= snapshot-lookback-s <= duration-s - warmup-s'
    export FASTSD_REPORT_SNAPSHOT_LOOKBACK_S="$SNAPSHOT_LOOKBACK_S"
  fi
  (( DURATION_S + WARMUP_S + GRACE_S <= MAX_ROUND_S && MAX_ROUND_S <= 3600 )) ||
    cli_error 'require duration-s + warmup-s + effective grace-s <= max-round-s <= 3600'
  export FASTSD_REPORT_DURATION_S="$DURATION_S" FASTSD_REPORT_WARMUP_S="$WARMUP_S" \
    FASTSD_REPORT_GRACE_S="$GRACE_S" FASTSD_REPORT_MAX_ROUND_S="$MAX_ROUND_S"
  [[ "$RUNALL_SUITE" == final ]] ||
    cli_error 'fixed-duration rounds use --suite final and a four_methods method'
  [[ -z "$AR_ARRIVAL_RATE" ]] || cli_error 'fixed-duration rounds use the shared --arrival for every method'
fi
[[ "$DATASET_ASSIGNMENT" =~ ^(replicate|shard)$ || "${FINAL_METHOD:-}" == fastsd_central_queue ]] ||
  cli_error 'dataset assignment must be replicate or shard (central requires fastsd_central_queue)'
DATASET_SIZE=""
DATASET_PLACEMENT_JSON="${DATASET_PLACEMENT_JSON:-null}"
if [[ -n "${DATASET_PLACEMENT:-}" ]]; then
  [[ -r "$DATASET_PLACEMENT" ]] || cli_error "cannot read dataset placement: $DATASET_PLACEMENT"
  DATASET_PLACEMENT_JSON=$(<"$DATASET_PLACEMENT")
fi
if [[ "$DATASET_PLACEMENT_JSON" != null ]]; then
  [[ "$FINAL_METRICS" == 1 && "$DATASET_ASSIGNMENT" == replicate ]] ||
    cli_error 'dataset placement requires --suite final and static replicas'
fi
if [[ "$DATASET_ASSIGNMENT" != shard ]]; then
  count_python="$LOCAL_PY"
  if [[ ! -x "$count_python" ]]; then
    count_python=python3
  fi
  DATASET_SIZE=$("$count_python" "$ROOT/scripts/zjh_ab/final_workload.py" count "$DATASET" "$DATASET_SOURCE") ||
    cli_error 'could not read the complete dataset'
  for node in N1 N2 N3 N4; do
    drafts="${node}_DRAFTS"
    [[ "${!drafts}" =~ ^(0|[1-9][0-9]{0,8})$ ]] || cli_error "$drafts must be a nonnegative integer"
  done
  if [[ "$ARRIVAL_DISTRIBUTION" == staggered_rr ]]; then
    [[ "$WINDOW_MODE" == 1 && "$DATASET_ASSIGNMENT" == replicate && "$DATASET_PLACEMENT_JSON" == null && ( "$PLAN_ONLY" == 1 || -n "${FASTSD_WINDOW_WORKLOAD:-}" ) ]] ||
      cli_error 'use final_campaign.py --arrival-distribution staggered_rr for a shared static snapshot'
    mixed_counts=$("$count_python" "$ROOT/scripts/zjh_ab/final_workload.py" staggered-counts "$ARRIVAL_RATE" "$DURATION_S" \
      "$N1_DRAFTS" "$N2_DRAFTS" "$N3_DRAFTS" "$N4_DRAFTS") || cli_error 'invalid staggered_rr counts'
    read -r N1_REQUESTS N2_REQUESTS N3_REQUESTS N4_REQUESTS <<<"$mixed_counts"
  elif [[ "$DATASET_PLACEMENT_JSON" != null ]]; then
    mixed_counts=$("$count_python" "$ROOT/scripts/zjh_ab/final_workload.py" placement-counts "$DATASET" "$DATASET_SOURCE" \
      "$N1_DRAFTS" "$N2_DRAFTS" "$N3_DRAFTS" "$N4_DRAFTS" --placement-json "$DATASET_PLACEMENT_JSON") ||
      cli_error 'invalid dataset placement'
    read -r N1_REQUESTS N2_REQUESTS N3_REQUESTS N4_REQUESTS <<<"$mixed_counts"
  else
    for node in N1 N2 N3 N4; do
      drafts="${node}_DRAFTS"
      printf -v "${node}_REQUESTS" '%s' "$((DATASET_SIZE * ${!drafts}))"
    done
  fi
  TOTAL_REQUESTS=$((N1_REQUESTS + N2_REQUESTS + N3_REQUESTS + N4_REQUESTS))
else
  TOTAL_REQUESTS="${TOTAL_REQUESTS:-164}"
fi
for setting in TOTAL_REQUESTS TOTAL_DRAFTS EDGE_THREADS N{1,2,3,4}_{DRAFTS,REQUESTS} CPU_RESERVE_CORES; do
  [[ "${!setting}" =~ ^(0|[1-9][0-9]{0,8})$ ]] || { printf '%s must be a nonnegative integer\n' "$setting" >&2; exit 2; }
done
if [[ "${FINAL_METRICS:-0}" != 1 ]] && (( N1_DRAFTS < 1 || N2_DRAFTS < 1 || N3_DRAFTS < 1 || EDGE_THREADS < 1 ||
      N1_REQUESTS < 1 || N2_REQUESTS < 1 || N3_REQUESTS < 1 ||
      (N4_DRAFTS == 0) != (N4_REQUESTS == 0) )); then
  printf '%s\n' 'Active nodes require positive instance and request counts and EDGE_THREADS must be positive' >&2
  exit 2
fi
(( EDGE_THREADS > 0 && TOTAL_DRAFTS > 0 )) || cli_error 'EDGE_THREADS and TOTAL_DRAFTS must be positive'
if [[ "$FINAL_METRICS" == 1 ]]; then
  [[ "$DATASET" =~ ^(humaneval|gsm8k|sharegpt|longbench)$ && "$ARRIVAL_DISTRIBUTION" =~ ^(poisson|staggered_rr)$ ]] ||
    cli_error 'final metrics require a supported dataset and Poisson or staggered_rr arrivals'
  for node in N1 N2 N3 N4; do
    drafts="${node}_DRAFTS" requests="${node}_REQUESTS"
    if (( ! WINDOW_MODE && (${!drafts} == 0) != (${!requests} == 0) )); then
      printf '%s\n' "$node requires both a positive draft and request count, or both zero" >&2
      exit 2
    fi
  done
elif [[ "$DATASET" != humaneval ]]; then
  cli_error 'use --suite final for datasets other than HumanEval'
fi
[[ "$CPU_LOAD_WARN_ONLY" =~ ^[01]$ ]] || { printf '%s\n' 'CPU_LOAD_WARN_ONLY must be 0 or 1' >&2; exit 2; }
if (( TOTAL_REQUESTS < 1 )); then
  printf '%s\n' "TOTAL_REQUESTS must be positive" >&2
  exit 2
fi
if (( N1_DRAFTS + N2_DRAFTS + N3_DRAFTS + N4_DRAFTS != TOTAL_DRAFTS )); then
  printf '%s\n' "instance split does not sum to TOTAL_DRAFTS" >&2
  exit 2
fi
if (( N1_REQUESTS + N2_REQUESTS + N3_REQUESTS + N4_REQUESTS != TOTAL_REQUESTS )); then
  printf '%s\n' "request split does not sum to TOTAL_REQUESTS" >&2
  exit 2
fi
WAIT_LAMBDA="${WAIT_LAMBDA:-0.01}"
WAIT_LINEAR_UNTIL_S="${WAIT_LINEAR_UNTIL_S:-0}"
WAIT_LINEAR_ALPHA="${WAIT_LINEAR_ALPHA:-}"
FASTSD_IDEMPOTENCY_MAX_ENTRIES="${FASTSD_IDEMPOTENCY_MAX_ENTRIES:-4096}"
FASTSD_IDEMPOTENCY_TTL_S="${FASTSD_IDEMPOTENCY_TTL_S:-1800}"


log() { printf '%s %s\n' "$(date -Ins)" "$*" >&2; }

if (( NODE4_TARGET && ! NPU_CONTROLLER )) && [[ -z "$NPU_PROXY_JUMP" ]]; then
  NPU_PROXY_JUMP="$N2_HOST"
fi

retry() {
  local attempts="${COLLECT_RETRIES:-5}" delay="${COLLECT_RETRY_DELAY:-2}" n=1
  until "$@"; do
    if (( n >= attempts )); then
      log "retry exhausted (${attempts}): $*"
      return 1
    fi
    log "retry ${n}/${attempts} in ${delay}s: $*"
    sleep "$delay"
    n=$((n + 1))
    delay=$((delay * 2))
  done
}
[[ -z "$TARGET_ON_N2" || "$TARGET_ON_N2" =~ ^[01]$ ]] || cli_error 'TARGET_ON_N2 must be 0 or 1'
TARGET_PHYSICAL_GPUS=()
if [[ -n "$TARGET_TP_GPUS" ]]; then
  [[ "$TARGET_TP_GPUS" =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ ]] ||
    cli_error 'target devices must be comma-separated numeric physical indices'
  IFS=',' read -r -a TARGET_PHYSICAL_GPUS <<<"$TARGET_TP_GPUS"
  declare -A seen_target_gpus=()
  for gpu in "${TARGET_PHYSICAL_GPUS[@]}"; do
    [[ -z "${seen_target_gpus[$gpu]:-}" ]] || cli_error "duplicate target device $gpu"
    seen_target_gpus[$gpu]=1
  done
fi
# Keep TP explicit for existing environment-based launchers.
TARGET_TP_SIZE="${TARGET_TP_SIZE:-1}"
[[ "$TARGET_TP_SIZE" =~ ^[1-9][0-9]{0,8}$ ]] || cli_error 'TARGET_TP_SIZE must be a positive integer'
if [[ "$TARGET_TP_SIZE" == 1 && "${#TARGET_PHYSICAL_GPUS[@]}" -gt 1 ]]; then
  cli_error 'TP=1 requires one numeric physical GPU; use --target-tp-size for a multi-GPU plan'
fi
if [[ -n "$TARGET_TP_GPUS" || "$TARGET_TP_SIZE" != 1 ]]; then
  [[ "${#TARGET_PHYSICAL_GPUS[@]}" == "$TARGET_TP_SIZE" ]] || cli_error 'target device count must match TARGET_TP_SIZE'
fi
case "$TARGET_BACKEND" in
  cuda) ;;
  npu) [[ "$NPU_TARGET_DEVICE" =~ ^npu:[0-9]+$ ]] || { log 'NPU_TARGET_DEVICE must be npu:<index>'; exit 2; } ;;
  *) log "unknown TARGET_BACKEND: $TARGET_BACKEND"; exit 2 ;;
esac
TP_MASTER_PORT="${TP_MASTER_PORT:-0}"
PROCESS_TP=0
if [[ "$TARGET_BACKEND" == cuda || "${FASTSD_NPU_TP_TRANSFER:-hccl}" == hccl ]] && (( TARGET_TP_SIZE > 1 )); then
  PROCESS_TP=1
  [[ "$TP_MASTER_PORT" =~ ^(0|[1-9][0-9]{0,4})$ ]] && (( TP_MASTER_PORT <= 65535 )) ||
    cli_error 'TP master port must be an integer between 0 and 65535'
fi
case "$TARGET_BACKEND:$TARGET_ATTENTION_BACKEND" in
  cuda:sdpa_per_sequence|cuda:flash_attn_varlen|cuda:flash_attn_paged|npu:sdpa_per_sequence|npu:npu_fused_varlen|npu:npu_fused_paged) ;;
  *) log "unsupported target attention configuration: $TARGET_BACKEND/$TARGET_ATTENTION_BACKEND"; exit 2 ;;
esac
TARGET_COMPILE="${TARGET_COMPILE:-eager}"
case "$TARGET_BACKEND:$TARGET_COMPILE" in
  cuda:eager|cuda:inductor|npu:eager|npu:torchair) ;;
  *) log "unsupported target compile configuration: $TARGET_BACKEND/$TARGET_COMPILE"; exit 2 ;;
esac
RUN_GAMMA="${DIAG_GAMMA:-8}"
KV_PREFETCH_IMPLEMENTATION="${KV_PREFETCH_IMPLEMENTATION:-h1}"
if [[ "$KV_PREFETCH_IMPLEMENTATION" == h1 ]]; then
  KV_PREFETCH_MB="${KV_PREFETCH_MB:-1024}"
else
  KV_PREFETCH_MB="${KV_PREFETCH_MB:-256}"
fi
for setting in RUN_GAMMA BATCH_SIZE MAX_TOKENS DRAFT_TOP_K; do
  [[ "${!setting}" =~ ^[1-9][0-9]{0,8}$ ]] || cli_error "$setting must be a positive integer"
done
TARGET_GAMMA=0
GAMMA_RUNTIME_JSON=""
if [[ -n "${FASTSD_GAMMA_POLICY:-}" ]]; then
  resolved_gammas=$("$LOCAL_PY" "$ROOT/src/experiment_gamma.py" "$RUN_GAMMA" "$FASTSD_GAMMA_POLICY" \
    "$N1_DRAFTS" "$N2_DRAFTS" "$N3_DRAFTS" "$N4_DRAFTS" \
    "${N1_GAMMA:-}" "${N2_GAMMA:-}" "${N3_GAMMA:-}" "${N4_GAMMA:-}") || cli_error 'invalid gamma policy'
  mapfile -t gamma_rows <<<"$resolved_gammas"
  TARGET_GAMMA="${gamma_rows[0]}"
  RUN_GAMMA="${gamma_rows[1]}"
  GAMMA_RUNTIME_JSON="${gamma_rows[2]}"
  for index in 1 2 3 4; do
    read -r "N${index}_GAMMA" "N${index}_WORKER_GAMMAS" <<<"${gamma_rows[index + 2]}"
  done
else
  for node in N1 N2 N3 N4; do
    gamma_setting="${node}_GAMMA"
    drafts_setting="${node}_DRAFTS"
    node_gamma="${!gamma_setting:-$RUN_GAMMA}"
    [[ "$node_gamma" =~ ^[1-9][0-9]{0,8}$ ]] || cli_error "$gamma_setting must be a positive integer"
    printf -v "$gamma_setting" '%s' "$node_gamma"
    if (( ${!drafts_setting} > 0 && node_gamma > TARGET_GAMMA )); then
      TARGET_GAMMA="$node_gamma"
    fi
  done
fi
RUN_BUDGET="${DIAG_BUDGET:-${TOKEN_BUDGET_OVERRIDE:-4096}}"
[[ "$RUN_BUDGET" =~ ^[1-9][0-9]{0,18}$ ]] && (( RUN_BUDGET >= 16 )) ||
  cli_error 'token budget must be an integer of at least 16 (minimum prefill chunk)'
if [[ -n "$GAMMA_RUNTIME_JSON" && "${FINAL_METHOD:-}" != ar && "${FINAL_METHOD:-}" != mindie ]]; then
  (( RUN_BUDGET > TARGET_GAMMA )) || cli_error 'token budget must fit the maximum active gamma plus one bridge token'
fi
case "${DIAG_KV_BUDGET_MB:-4096}" in
  *[gG]|*[gG][iI][bB]|*[gG][bB])
    kv_gib="${DIAG_KV_BUDGET_MB%%[gG]*}"
    [[ "$kv_gib" =~ ^(0|[1-9][0-9]{0,8})$ ]] || cli_error 'KV budget must be integer MiB or GiB'
    RUN_KV_BUDGET_MB=$((kv_gib * 1024)) ;;
  *) RUN_KV_BUDGET_MB="${DIAG_KV_BUDGET_MB:-4096}" ;;
esac
[[ "$RUN_KV_BUDGET_MB" =~ ^(0|[1-9][0-9]*)$ ]] || cli_error 'KV budget must be integer MiB or GiB'
[[ "$TOP_K" =~ ^(0|[1-9][0-9]*)$ ]] || cli_error 'top-k must be a nonnegative integer'
[[ "${STOP_POLICY:-eos}" =~ ^(eos|dataset)$ ]] || cli_error 'stop policy must be eos or dataset'
[[ "$VERIFY_METHOD" =~ ^(rejection|greedy)$ ]] || cli_error 'verify method must be rejection or greedy'
[[ "$KV_PREFETCH_IMPLEMENTATION" =~ ^(h1|legacy)$ ]] || cli_error 'prefetch implementation must be h1 or legacy'
[[ "$ARRIVAL_DISTRIBUTION" =~ ^(poisson|staggered_rr|immediate)$ ]] || cli_error 'arrival distribution must be poisson or immediate'
for setting in ARRIVAL_RATE AR_ARRIVAL_RATE TEMPERATURE TOP_P; do
  [[ "$setting" != AR_ARRIVAL_RATE || -n "$AR_ARRIVAL_RATE" ]] || continue
  [[ "${!setting}" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][-+]?[0-9]+)?$ ]] ||
    cli_error "$setting must be a nonnegative number"
done
LC_ALL=C awk -v rate="$ARRIVAL_RATE" -v ar_rate="${AR_ARRIVAL_RATE:-$ARRIVAL_RATE}" -v p="$TOP_P" -v dist="$ARRIVAL_DISTRIBUTION" \
  'BEGIN {exit !(p <= 1 && (dist != "poisson" || (rate > 0 && ar_rate > 0)))}' ||
  cli_error 'Poisson arrival rates must be positive and top-p must be between 0 and 1'

[[ "$VERIFY_METHOD" == rejection ]] || cli_error 'FastSD requires rejection sampling'
(( RUN_BUDGET > TARGET_GAMMA )) || cli_error 'FastSD requires space for gamma plus the bridge'
case "$RUNALL_SUITE" in
  five)
    REPORT_TITLE=FASTSD-FIVE
    (( RUN_KV_BUDGET_MB > 0 )) || cli_error 'LRU variants require a positive KV budget'
    ROUNDS=(
      'fastsd fastsd h1'
      'fastsd_noprefetch fastsd_noprefetch disabled'
      'fastsd_lru fastsd_lru h1'
      'fastsd_lru_noprefetch fastsd_lru_noprefetch disabled'
      'fastsd_fifo fastsd_fifo h1'
    )
    ;;
  fastsd_abba)
    REPORT_TITLE=FASTSD-ABBA
    ROUNDS=(
      'fastsd_h1_A1 fastsd h1'
      'fastsd_no_prefetch_B1 fastsd_noprefetch disabled'
      'fastsd_no_prefetch_B2 fastsd_noprefetch disabled'
      'fastsd_h1_A2 fastsd h1'
    )
    ;;
  arrival|lambda)
    REPORT_TITLE="FASTSD-${RUNALL_SUITE^^}"
    ROUNDS=('fastsd_h1_A1 fastsd h1')
    ;;
  final)
    REPORT_TITLE=FINAL
    [[ "${FINAL_METRICS:-0}" == 1 ]] || { log 'final suite requires FASTSD_FINAL_METRICS=1'; exit 2; }
    if [[ "$FINAL_METHOD" == *_lru* ]]; then
      (( RUN_KV_BUDGET_MB > 0 )) || cli_error "$FINAL_METHOD requires a positive KV budget"
    fi
    if [[ "$FINAL_METHOD" != fastsd* || "$FINAL_METHOD" == *_noprefetch ]]; then
      ROUNDS=("$FINAL_METHOD $FINAL_METHOD disabled")
    else
      [[ "$FINAL_METHOD" != *_lru* ]] || (( RUN_KV_BUDGET_MB > 0 )) || cli_error "$FINAL_METHOD requires a positive KV budget"
      [[ "$KV_PREFETCH_IMPLEMENTATION" == h1 ]] || cli_error "$FINAL_METHOD requires H1 prefetch"
      ROUNDS=("$FINAL_METHOD $FINAL_METHOD h1")
    fi
    ;;
  *) log "unknown RUNALL_SUITE: $RUNALL_SUITE"; exit 2 ;;
esac
for slot in "${!ROUNDS[@]}"; do
  if [[ "${ROUNDS[$slot]}" == *' h1' ]]; then
    [[ "$KV_PREFETCH_IMPLEMENTATION" == h1 ]] || cli_error "FastSD prefetch requires H1"
  fi
done
N1_ARRIVAL_RATE="$ARRIVAL_RATE" N2_ARRIVAL_RATE="$ARRIVAL_RATE" N3_ARRIVAL_RATE="$ARRIVAL_RATE" N4_ARRIVAL_RATE="$ARRIVAL_RATE"
ARRIVAL_SEED="${ARRIVAL_SEED:-1234}"
[[ "$ARRIVAL_SEED" =~ ^[0-9]{1,12}$ ]] || cli_error 'ARRIVAL_SEED must be a nonnegative integer'
N1_ARRIVAL_SEED=$((10#$ARRIVAL_SEED))
N2_ARRIVAL_SEED=$((N1_ARRIVAL_SEED + 4444))
N3_ARRIVAL_SEED=$((N1_ARRIVAL_SEED + 5555))
N4_ARRIVAL_SEED=$((N1_ARRIVAL_SEED + 6666))
case "$RUNALL_SUITE" in
  arrival|lambda|final) ARRIVAL_SCOPE="${ARRIVAL_SCOPE:-total}" ;;
  *) ARRIVAL_SCOPE="${ARRIVAL_SCOPE:-per_node}" ;;
esac
[[ "$ARRIVAL_SCOPE" =~ ^(per_node|total)$ ]] || cli_error 'arrival scope must be per_node or total'
[[ "$FINAL_METRICS" != 1 || "$ARRIVAL_SCOPE" == total ]] || cli_error 'final metrics use a global arrival stream (--arrival-scope total)'
if [[ "$ARRIVAL_SCOPE" == total ]]; then
  read -r N1_ARRIVAL_RATE N2_ARRIVAL_RATE N3_ARRIVAL_RATE N4_ARRIVAL_RATE < <(
    LC_ALL=C awk -v rate="$ARRIVAL_RATE" -v total="$TOTAL_REQUESTS" \
      -v first="$N1_REQUESTS" -v second="$N2_REQUESTS" -v third="$N3_REQUESTS" -v fourth="$N4_REQUESTS" \
      'BEGIN {printf "%.17g %.17g %.17g %.17g\n", rate*first/total, rate*second/total, rate*third/total, rate*fourth/total}'
  )
fi
if [[ -z "${ROUND_TIMEOUT:-}" && "$DATASET_ASSIGNMENT" == replicate && "$ARRIVAL_DISTRIBUTION" == poisson ]]; then
  ROUND_TIMEOUT=$(LC_ALL=C awk -v counts="$N1_REQUESTS $N2_REQUESTS $N3_REQUESTS $N4_REQUESTS" \
    -v rates="$N1_ARRIVAL_RATE $N2_ARRIVAL_RATE $N3_ARRIVAL_RATE $N4_ARRIVAL_RATE" \
    -v ar_rate="${AR_ARRIVAL_RATE:-0}" -v ready="$READY_TIMEOUT" '
      BEGIN {
        split(counts, n); split(rates, r); seconds = 0
        for (i=1; i<=4; i++) if (n[i] > 0) {
          rate = ar_rate > 0 && ar_rate < r[i] ? ar_rate : r[i]
          if (seconds < n[i] / rate) seconds = n[i] / rate
        }
        budget = ready + seconds * 1.5 + 1200
        printf "%.0f\n", (budget > 14400 ? budget : 14400)
      }')
fi
ROUND_TIMEOUT="${ROUND_TIMEOUT:-14400}"
if (( WINDOW_MODE )); then
  ROUND_TIMEOUT="$MAX_ROUND_S"
fi
AR_REQUEST_TIMEOUT_S="${AR_REQUEST_TIMEOUT_S:-86400}"
AR_PREFILL_CHUNK_TOKENS="${AR_PREFILL_CHUNK_TOKENS:-128}"
[[ "$AR_PREFILL_CHUNK_TOKENS" =~ ^[1-9][0-9]{0,8}$ ]] || cli_error "AR prefill chunk tokens must be a positive integer"
INSTANCE_SPLIT="$N1_DRAFTS/$N2_DRAFTS/$N3_DRAFTS"
REQUEST_SPLIT="$N1_REQUESTS/$N2_REQUESTS/$N3_REQUESTS"
NODE_ARRIVAL_RATES="$N1_ARRIVAL_RATE/$N2_ARRIVAL_RATE/$N3_ARRIVAL_RATE"
NODE_ARRIVAL_SEEDS="$N1_ARRIVAL_SEED/$N2_ARRIVAL_SEED/$N3_ARRIVAL_SEED"
if [[ "$N4_DRAFTS" != 0 ]]; then
  INSTANCE_SPLIT+="/$N4_DRAFTS"
  REQUEST_SPLIT+="/$N4_REQUESTS"
  NODE_ARRIVAL_RATES+="/$N4_ARRIVAL_RATE"
  NODE_ARRIVAL_SEEDS+="/$N4_ARRIVAL_SEED"
fi
print_run_plan() {
  if (( WINDOW_MODE )); then
    printf 'deadlines=%s/%s/%s/%s edge_inflight=%s edge_token_budget=%s pin_numa=%s\n' \
      "$FASTSD_REQUEST_TIMEOUT_S" "$EDGE_REQUEST_TIMEOUT_S" "$AR_REQUEST_TIMEOUT_S" "$SESSION_IDLE_TIMEOUT" \
      "${EDGE_MAX_INFLIGHT_PER_SLOT:-default}" "${EDGE_BATCH_TOKEN_BUDGET:-2048}" "${EDGE_PIN_NUMA:-0}"
  fi
  if (( MINDIE )); then
    printf 'dataset=%s target=%s devices=%s target_backend=npu\n' "$DATASET" "$GPU_HOST" "${TARGET_GPU:-unset}"
    printf 'target_service=mindie protocol=tgi target_url=%s target_port=%s client_workers=%s\n' \
      "${MINDIE_URL:-ssh-tunnel}" "$PORT_BASE" "$TOTAL_DRAFTS"
    printf 'target_runtime_settings=external (batch, TP and KV policy configured in MindIE)\n'
  else
    printf 'dataset=%s target=%s gpu=%s tp=%s kv_budget_mib=%s gamma=%s token_budget=%s target_backend=%s\n' \
      "$DATASET" "${GPU_HOST:-unset}" "${TARGET_GPU:-unset}" "$TARGET_TP_SIZE" "$RUN_KV_BUDGET_MB" "$RUN_GAMMA" "$RUN_BUDGET" "$TARGET_BACKEND"
    printf 'target_gamma=%s n1_gamma=%s n2_gamma=%s n3_gamma=%s n4_gamma=%s\n' \
      "$TARGET_GAMMA" "$N1_GAMMA" "$N2_GAMMA" "$N3_GAMMA" "$N4_GAMMA"
    if [[ -n "$GAMMA_RUNTIME_JSON" ]]; then
      printf 'gamma_assignment=%s\n' "$GAMMA_RUNTIME_JSON"
    fi
    printf 'target_attention_backend=%s\ntarget_compile=%s\n' "$TARGET_ATTENTION_BACKEND" "$TARGET_COMPILE"
    if [[ "$RUNALL_SUITE" == final ]]; then
      local victim=lru planner restore=demand_only protocol="$FINAL_METHOD" mode continuous=0 pool=0
      case "$FINAL_METHOD" in
        target_only) mode=vanilla planner=fcfs restore=disabled ;;
        standard_sd) mode=standard_sd planner=standard_sd_fifo ;;
        specedge_validate) mode=specedge planner=fifo continuous=1 ;;
        fastsd*)
          mode=fastsd protocol=validate_chain planner=robin continuous=1 pool=1
          [[ "$FINAL_METHOD" == *_lru* ]] || victim=cost_minus_idle_descending
          [[ "$FINAL_METHOD" != *_fifo ]] || planner=fifo
          [[ "$FINAL_METHOD" == *_noprefetch ]] || restore=h1
          ;;
      esac
      printf 'target_runtime=cloud_service prefill_protocol=%s server_sched_mode=%s\n' "$protocol" "$mode"
      printf 'continuous_batching=%s predicted_pool=%s phase_capacity=%s mixed_forward=%s\n' "$continuous" "$pool" "$BATCH_SIZE" "$pool"
      printf 'kv_reclaim_policy=budget kv_victim_policy=%s\n' "$victim"
      printf 'batch_planner=%s kv_restore_mode=%s\n' "$planner" "$restore"
    fi
  fi
  if (( PROCESS_TP )); then
    printf 'target_launcher=torchrun --nproc_per_node=%s --master_addr=127.0.0.1 --master_port=%s' \
      "$TARGET_TP_SIZE" "$TP_MASTER_PORT"
    if [[ "$TP_MASTER_PORT" == 0 ]]; then
      printf ' --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:0 --local_addr=127.0.0.1'
    fi
    printf '\n'
  fi
  if (( MINDIE )); then
    printf 'edge_target_tokenizer=%q\n' "${EDGE_TARGET_MODEL:-$N1_TARGET_MODEL}"
    printf 'arrival_scope=%s temperature=%s top_p=%s top_k=%s stop_policy=eos\n' \
      "$ARRIVAL_SCOPE" "$TEMPERATURE" "$TOP_P" "$TOP_K"
  else
    printf 'target_model=%q edge_target_model=%q n1_draft_model=%q n2_draft_model=%q n3_draft_model=%q n4_draft_model=%q\n' \
      "$target_model_path" "${EDGE_TARGET_MODEL:-$N1_TARGET_MODEL}" \
      "$N1_DRAFT_MODEL" "$N2_DRAFT_MODEL" "$N3_DRAFT_MODEL" "$N4_DRAFT_MODEL"
    if [[ -n "$target_launch_error" ]]; then
      printf 'target_launch_blocked=%s\n' "$target_launch_error"
    fi
    printf 'arrival_scope=%s verify=%s temperature=%s top_p=%s top_k=%s draft_top_k=%s\n' \
      "$ARRIVAL_SCOPE" "$VERIFY_METHOD" "$TEMPERATURE" "$TOP_P" "$TOP_K" "$DRAFT_TOP_K"
    printf 'target_dtype=%s draft_dtype=%s stop_policy=%s\n' "${TARGET_DTYPE:-bfloat16}" "${DRAFT_DTYPE:-bfloat16}" "${STOP_POLICY:-eos}"
    local planned_prefetch="$KV_PREFETCH_IMPLEMENTATION"
    if [[ "$RUNALL_SUITE" == final && ( "$FINAL_METHOD" != fastsd* || "$FINAL_METHOD" == *_noprefetch ) ]]; then planned_prefetch=disabled; fi
    printf 'prefetch_implementation=%s prefetch_mib=%s prefetch_chunk_kib=%s prefetch_rate=%s prefetch_idle_rate=%s prefetch_online_fraction=%s\n' \
      "$planned_prefetch" "$KV_PREFETCH_MB" "${KV_PREFETCH_CHUNK_KB:-4096}" \
      "${KV_PREFETCH_RATE_MB_S:-0}" "${KV_PREFETCH_IDLE_RATE_MB_S:-0}" "${KV_PREFETCH_ONLINE_FRACTION:-1.0}"
  fi
  printf 'warmup_requests=%s measure_energy=%s power_monitor=%s\n' "${WARMUP_REQUESTS:-0}" "$MEASURE_ENERGY" "$POWER_MONITOR"
  local planned_split="$REQUEST_SPLIT"
  [[ "$DATASET_ASSIGNMENT" != central ]] || planned_split=global-queue
  printf 'instances=%s split=%s threads=%s requests=%s (total=%s)\n' \
    "$TOTAL_DRAFTS" "$INSTANCE_SPLIT" "$EDGE_THREADS" "$planned_split" "$TOTAL_REQUESTS"
  if (( NPU_CONTROLLER )); then
    printf 'controller=npu target=local node1=%s node2=%s node3=%s node4=local n4_draft_devices=%s\n' \
      "$N1_HOST" "$N2_HOST" "$N3_HOST" "${N4_DRAFT_DEVICES:-cpu}"
    printf 'remote_edges=reverse-ssh:127.0.0.1:%s local_edge=http://127.0.0.1:%s\n' "$TUNNEL_BASE" "$PORT_BASE"
  elif (( NODE4_TARGET )) && [[ -z "$MINDIE_URL" || "$MINDIE" == 0 ]]; then
    printf 'proxy_jump=%s relay_bind=%s\n' "$NPU_PROXY_JUMP" "$RELAY_BIND"
    printf 'node1_url=http://127.0.0.1:%s node2_url=http://127.0.0.1:%s node3_url=http://%s:%s node4_url=http://127.0.0.1:%s\n' \
      "$TUNNEL_BASE" "$PORT_BASE" "$N1_RELAY_IP" "$TUNNEL_BASE" "$PORT_BASE"
  fi
  if [[ -n "$N4_DRAFT_LAYOUT" ]]; then
    printf 'node4_draft_layout=%s\n' "$N4_DRAFT_LAYOUT"
    printf 'draft_cpu=node4 workers=%s\n' "$N4_CPU_WORKERS"
  fi
  if (( NPU_CONTROLLER )) || [[ -n "$N4_DRAFT_LAYOUT" ]]; then
    for index in "${!N4_DRAFT_CARDS[@]}"; do
      local card_workers
      if [[ -n "$N4_DRAFT_LAYOUT" ]]; then
        card_workers="${N4_CARD_WORKERS[index]}"
      else
        card_workers=$((N4_DRAFTS / ${#N4_DRAFT_CARDS[@]} + (index < N4_DRAFTS % ${#N4_DRAFT_CARDS[@]})))
      fi
      printf 'draft_npu=%s workers=%s\n' "${N4_DRAFT_CARDS[index]}" "$card_workers"
    done
  fi
  if [[ "$TARGET_BACKEND" == npu ]] && (( ! MINDIE )); then
    printf 'npu_device=%s target_model=%s\n' "$NPU_TARGET_DEVICE" "$N4_TARGET_MODEL"
  fi
  printf 'cpu_reserve_cores=%s cpu_load_warn_only=%s\n' "$CPU_RESERVE_CORES" "$CPU_LOAD_WARN_ONLY"
  printf 'arrival_distribution=%s fastsd_rate=%s\n' "$ARRIVAL_DISTRIBUTION" "$ARRIVAL_RATE"
  if (( MINDIE )); then
    printf 'run_tag=%s port_base=%s tunnel_base=%s max_tokens=%s seed=%s\n' \
      "$RUN_TAG" "$PORT_BASE" "$TUNNEL_BASE" "$MAX_TOKENS" "$SEED"
  else
    printf 'run_tag=%s port_base=%s tunnel_base=%s batch_size=%s max_tokens=%s seed=%s wait_lambda=%s wait_linear_until_s=%s wait_linear_alpha=%s\n' \
      "$RUN_TAG" "$PORT_BASE" "$TUNNEL_BASE" "$BATCH_SIZE" "$MAX_TOKENS" "$SEED" "$WAIT_LAMBDA" "$WAIT_LINEAR_UNTIL_S" "$WAIT_LINEAR_ALPHA"
  fi
  if [[ "$DATASET_ASSIGNMENT" == central ]]; then
    printf 'dataset_assignment=central source_samples=%s global_arrival_seed=%s round_timeout=%s\n' \
      "$DATASET_SIZE" "$ARRIVAL_SEED" "$ROUND_TIMEOUT"
  else
    printf 'node_arrival_rates=%s node_arrival_seeds=%s\n' "$NODE_ARRIVAL_RATES" "$NODE_ARRIVAL_SEEDS"
    local samples_per_draft="${DATASET_SIZE:-sharded}"
    [[ "$ARRIVAL_DISTRIBUTION" != staggered_rr ]] || samples_per_draft=global_manifest
    [[ "$DATASET_PLACEMENT_JSON" == null ]] || samples_per_draft=by_worker_dataset
    printf 'dataset_assignment=%s samples_per_draft=%s round_timeout=%s\n' \
      "$DATASET_ASSIGNMENT" "$samples_per_draft" "$ROUND_TIMEOUT"
  fi
  if (( FULL_MODE )); then
    printf 'measurement_mode=full end=last_completion expected_requests=%s\n' "$TOTAL_REQUESTS"
  elif (( WINDOW_MODE )); then
    printf 'duration_s=%s warmup_s=%s grace_s=%s max_round_s=%s window_s=%s\n' \
      "$DURATION_S" "$WARMUP_S" "$GRACE_S" "$MAX_ROUND_S" "$((DURATION_S - WARMUP_S))"
    if (( TOKEN_SNAPSHOT )); then
      printf 'snapshot_at_s=%s snapshot_lookback_s=%s snapshot_start_s=%s\n' \
        "$DURATION_S" "$SNAPSHOT_LOOKBACK_S" "$((DURATION_S - SNAPSHOT_LOOKBACK_S))"
    fi
  fi
  printf 'Dataset source: %s\n' "$DATASET_SOURCE"
  if [[ "$DATASET_PLACEMENT_JSON" != null ]]; then
    printf 'Dataset placement: %s\n' "$DATASET_PLACEMENT_JSON"
  fi
  printf 'label serve_mode prefetch\n'
  printf '%s\n' "${ROUNDS[@]}"
}
target_model_path="${TARGET_MODEL_NODE2:-/mnt/nfs0/zhangh/models/Qwen3-8B}"
[[ "$TARGET_BACKEND" != npu ]] || target_model_path="$N4_TARGET_MODEL"
model_hint="${target_model_path%/}"
model_hint="${model_hint##*/}"
target_launch_error=''
if (( MINDIE )); then
  : # The deployed service owns its model, TP and attention configuration.
elif (( PROCESS_TP )) && [[ "$TARGET_BACKEND" == npu && ( "$TARGET_ATTENTION_BACKEND" == npu_fused_paged || "$TARGET_COMPILE" != eager || "${FINAL_METHOD:-}" == fastsd_prefetch_driven ) ]]; then
  target_launch_error='HCCL TP requires eager varlen without prefetch_driven. Set FASTSD_NPU_TP_TRANSFER=sync for single-process TP.'
elif [[ "${FINAL_METHOD:-}" =~ ^(fastsd_prefetch_driven|fastsd_kv_budget(_lru|_random)?)$ && "$TARGET_BACKEND" == cuda ]] && (( TARGET_TP_SIZE > 1 )); then
  target_launch_error="$FINAL_METHOD supports Ascend TP and single-device CUDA"
elif [[ "$TARGET_ATTENTION_BACKEND" == flash_attn_paged && "$TARGET_BACKEND" == cuda ]] && (( TARGET_TP_SIZE > 1 )); then
  target_launch_error='flash_attn_paged uses a single CUDA process. Use flash_attn_varlen for CUDA process TP.'
elif (( TARGET_TP_SIZE > 1 )); then
  if [[ "$TARGET_BACKEND" == npu ]] && (( TARGET_TP_SIZE != 2 )); then
    target_launch_error='Qwen3 NPU TP requires exactly two selected devices'
  elif (( RUN_KV_BUDGET_MB > 0 )) && [[ "$KV_PREFETCH_IMPLEMENTATION" != h1 ]]; then
    for round in "${ROUNDS[@]}"; do
      [[ "$round" != *' legacy' ]] || target_launch_error='Target TP requires H1 for asynchronous KV prefetch'
    done
  fi
elif [[ "${model_hint,,}" == *32b* || "${model_hint,,}" == *32-b* ]]; then
  target_launch_error='Qwen3-32B requires --target-tp-size 2 and two physical devices in --target-tp-gpus'
fi
if [[ "$TARGET_BACKEND" == npu && "$NPU_TARGET_DEVICE" != npu:0 ]]; then
  target_launch_error='NPU target must use npu:0 after remapping the physical device list'
elif [[ "$N4_DRAFTS" != 0 ]] && (( ! NODE4_TARGET )) && [[ "${ALLOW_EXTERNAL_N4_EDGE:-0}" != 1 ]]; then
  target_launch_error='node4 drafts require the colocated NPU target (or ALLOW_EXTERNAL_N4_EDGE=1)'
fi
N4_WORKER_DEVICES=""
N4_CARD_WORKERS=()
if [[ -n "$N4_DRAFT_LAYOUT" ]]; then
  [[ -z "$N4_DRAFT_DEVICES" ]] || cli_error 'choose one of --n4-draft-layout and --n4-draft-devices'
  layout_python="$LOCAL_PY"
  [[ -x "$layout_python" ]] || layout_python=python3
  layout_output=$("$layout_python" "$ROOT/src/experiment_devices.py" "$N4_DRAFT_LAYOUT" "$N4_DRAFTS") ||
    cli_error 'invalid --n4-draft-layout'
  mapfile -t layout_lines <<<"$layout_output"
  N4_DRAFT_DEVICES="${layout_lines[0]}"
  N4_WORKER_DEVICES="${layout_lines[1]}"
  N4_CPU_WORKERS="${layout_lines[2]}"
  read -r -a N4_CARD_WORKERS <<<"${layout_lines[3]:-}"
fi
N4_DRAFT_CARDS=()
if [[ -n "$N4_DRAFT_DEVICES" ]]; then
  [[ "$N4_DRAFT_DEVICES" =~ ^[0-7](,[0-7]){0,6}$ ]] || cli_error 'n4-draft-devices requires one to seven physical indices in 0..7'
  IFS=',' read -r -a N4_DRAFT_CARDS <<<"$N4_DRAFT_DEVICES"
  declare -A seen_draft_cards=()
  for card in "${N4_DRAFT_CARDS[@]}"; do
    [[ -z "${seen_draft_cards[$card]:-}" ]] || cli_error "duplicate NPU draft card $card"
    seen_draft_cards[$card]=1
    if (( NODE4_TARGET )); then
      for target_card in "${TARGET_PHYSICAL_GPUS[@]}"; do
        [[ "$card" != "$target_card" ]] || cli_error "NPU $card is assigned to both target and drafts"
      done
    fi
  done
  (( ! N4_DRAFTS || N4_DRAFTS >= ${#N4_DRAFT_CARDS[@]} )) || cli_error 'n4-drafts must be at least the number of draft cards'
fi
if (( PLAN_ONLY )); then
  print_run_plan
  exit 0
fi
[[ -z "$target_launch_error" ]] || cli_error "$target_launch_error"
for setting in GPU_HOST GPU_REPO N2_HOST N2_REPO N3_HOST N3_REPO TARGET_GPU TARGET_ON_N2; do
  [[ -n "${!setting}" ]] || cli_error "set $setting or pass its corresponding CLI option (see --help)"
done
if [[ "$FINAL_METRICS" == 1 && "$SYNC_ONLY" != 1 && ! -r "${FINAL_SPEC:-}" ]]; then
  cli_error 'final CSV collection requires a readable --final-spec JSON file'
fi
if (( WINDOW_MODE )) && [[ -z "${FASTSD_ROUND_HARD_EPOCH:-}" ]]; then
  export FASTSD_ROUND_HARD_EPOCH=$(( ${EPOCHSECONDS:-$(date +%s)} + MAX_ROUND_S ))
  exec timeout --kill-after=2 "$(( MAX_ROUND_S - 2 ))" bash "$SCRIPT_SOURCE" ${ORIGINAL_ARGS[@]+"${ORIGINAL_ARGS[@]}"}
fi
ROUND_HARD_EPOCH="${FASTSD_ROUND_HARD_EPOCH:-0}"
WINDOW_CUTOFF_EPOCH=$((ROUND_HARD_EPOCH - 60))
SSH_CONTROL_DIR="${SSH_CONTROL_DIR:-$ROOT/runtime/ssh-control}"
export SSH_CONTROL_DIR
SSH_CONFIG_FILE="${SSH_CONFIG_FILE:-$HOME/.local/share/fastsd-console/ssh-config}"
SSH_OPTS=()
if [[ -r "$SSH_CONFIG_FILE" ]]; then
  SSH_OPTS+=(-F "$SSH_CONFIG_FILE")
fi
SSH_OPTS+=(
  -o BatchMode=yes
  -o TCPKeepAlive=yes
  -o ServerAliveInterval=15
  -o ServerAliveCountMax=3
  -o ConnectTimeout=20
  -o ControlMaster=auto
  -o ControlPersist=600
  -o ControlPath="$SSH_CONTROL_DIR/%C"
)
RSYNC_SSH=ssh
for option in "${SSH_OPTS[@]}"; do
  RSYNC_SSH+=" '${option//\'/\'\'}'"
done

mkdir -p "$SSH_CONTROL_DIR"
chmod 700 "$SSH_CONTROL_DIR"
if [[ "$RUNALL_SUITE" == fastsd_abba && "$SKIP_SYNC" == 1 ]]; then
  log 'FASTSD-ABBA requires runtime sync to avoid comparing stale remote code'
  exit 2
fi
NPU_SSH_OPTS=()
NPU_RSYNC_SSH="$RSYNC_SSH"
if (( NODE4_TARGET && ! NPU_CONTROLLER )); then
  NPU_SSH_OPTS=(-J "$NPU_PROXY_JUMP")
  NPU_RSYNC_SSH+=" '-J' '${NPU_PROXY_JUMP//\'/\'\'}'"
fi

ssh_host() {
  local host="$1"
  shift
  if [[ "$host" == local ]]; then
    bash -c "$1"
    return
  fi
  local bound=()
  if (( WINDOW_MODE )); then
    bound=(timeout 60)
  fi
  if (( NODE4_TARGET )) && [[ "$host" == "$N4_HOST" ]]; then
    "${bound[@]}" ssh "${SSH_OPTS[@]}" "${NPU_SSH_OPTS[@]}" "$host" "$@"
  else
    "${bound[@]}" ssh "${SSH_OPTS[@]}" "$host" "$@"
  fi
}

copy_from_target() {
  if [[ "$GPU_HOST" == local ]]; then
    cp -a -- "$1" "$2"
  elif [[ "$TARGET_BACKEND" == npu ]]; then
    timeout "$COLLECT_TIMEOUT" rsync -az -e "$NPU_RSYNC_SSH" "$GPU_HOST:$1" "$2"
  else
    timeout "$COLLECT_TIMEOUT" scp "${SSH_OPTS[@]}" "$GPU_HOST:$1" "$2"
  fi
}

copy_host_artifacts() {
  local host="$1" src="$2" dest="$3" transport="${4:-$RSYNC_SSH}"
  shift 4
  if [[ "$host" == local ]]; then
    timeout "$COLLECT_TIMEOUT" rsync -a "$@" "$src" "$dest"
  else
    timeout "$COLLECT_TIMEOUT" rsync -az -e "$transport" "$@" "$host:$src" "$dest"
  fi
}

collect_once() {
  local artifact="$1"
  shift
  "$@" && return 0
  log "WARN: could not collect $artifact"
  return 1
}

ssh_gpu() { ssh_host "$GPU_HOST" "$@"; }
ssh_n2() { ssh "${SSH_OPTS[@]}" "$N2_HOST" "$@"; }
ssh_n3() { ssh "${SSH_OPTS[@]}" "$N3_HOST" "$@"; }

check_sshd_capacity_host() {
  local host="$1" output max_startups max_sessions
  if ! output=$(remote_command "$host" bash -lc \
      'if command -v sshd >/dev/null 2>&1; then sshd -T 2>/dev/null; elif [[ -x /usr/sbin/sshd ]]; then /usr/sbin/sshd -T 2>/dev/null; else exit 127; fi' \
      2>/dev/null); then
    log "cannot inspect sshd capacity on $host; set SSH_CHECK_SSHD=0 only after manual verification"
    return 1
  fi
  max_startups=$(awk '$1 == "maxstartups" {split($2, p, ":"); print p[1]; exit}' <<<"$output")
  max_sessions=$(awk '$1 == "maxsessions" {print $2; exit}' <<<"$output")
  if [[ ! "$max_startups" =~ ^[0-9]+$ || ! "$max_sessions" =~ ^[0-9]+$ ]]; then
    log "sshd capacity is unreadable on $host (MaxStartups=$max_startups MaxSessions=$max_sessions)"
    return 1
  fi
  log "sshd capacity $host: MaxStartups=$max_startups MaxSessions=$max_sessions"
  if (( max_startups < SSH_MIN_MAXSTARTUPS || max_sessions < SSH_MIN_MAXSESSIONS )); then
    log "sshd capacity too small on $host; need MaxStartups>=$SSH_MIN_MAXSTARTUPS MaxSessions>=$SSH_MIN_MAXSESSIONS"
    return 1
  fi
}

check_sshd_capacity() {
  [[ "$SSH_CHECK_SSHD" == 1 ]] || { log "SSH_CHECK_SSHD=0; skipping sshd capacity check"; return 0; }
  local failed=0
  if (( NPU_CONTROLLER )); then
    (( ! N1_DRAFTS )) || check_sshd_capacity_host "$N1_HOST" || failed=1
    (( ! N2_DRAFTS )) || check_sshd_capacity_host "$N2_HOST" || failed=1
    (( ! N3_DRAFTS )) || check_sshd_capacity_host "$N3_HOST" || failed=1
    return "$failed"
  fi
  check_sshd_capacity_host "$GPU_HOST" || failed=1
  [[ "$N2_HOST" == "$GPU_HOST" ]] || check_sshd_capacity_host "$N2_HOST" || failed=1
  [[ "$N3_HOST" == "$GPU_HOST" || "$N3_HOST" == "$N2_HOST" ]] || check_sshd_capacity_host "$N3_HOST" || failed=1
  return "$failed"
}

sync_host() {
  local host="$1" dest="$2" transport="${3:-$RSYNC_SSH}"
  [[ "$host" != local || "$dest" != "$ROOT" ]] || return 0
  log "sync runtime files -> $host:$dest"
  remote_command "$host" mkdir -p "$dest/scripts/zjh_ab"
  rsync -az -e "$transport" --exclude='params.env' --exclude='__pycache__/' --exclude='*.pyc' \
    "$ROOT/src/" "$host:$dest/src/"
  rsync -az -e "$transport" --exclude='params.env' --exclude='__pycache__/' --exclude='*.pyc' \
    "$ROOT/edge/" "$host:$dest/edge/"
  rsync -az -e "$transport" --exclude='params.env' --exclude='__pycache__/' --exclude='*.pyc' \
    "$ROOT/cloud/" "$host:$dest/cloud/"
  rsync -az -e "$transport" "$ROOT/diagnostic_trace.py" "$host:$dest/diagnostic_trace.py"
  rsync -az -e "$transport" --exclude='params.env' --exclude='__pycache__/' --exclude='*.pyc' \
    "$ROOT/scripts/zjh_ab/" "$host:$dest/scripts/zjh_ab/"
  rsync -az -e "$transport" --ignore-existing "$ROOT/scripts/zjh_ab/params.env" "$host:$dest/scripts/zjh_ab/"
  rsync -az -e "$transport" "$ROOT/scripts/monitor_gpu_power.py" "$host:$dest/scripts/monitor_gpu_power.py"
  if (( NPU_CONTROLLER )) && [[ "${FINAL_METHOD:-}" != specedge ]]; then
    remote_command "$host" mkdir -p "$dest/baselines/specedge/integration"
    rsync -az -e "$transport" --exclude='__pycache__/' --exclude='*.pyc' --exclude='test_*.py' \
      "$ROOT/baselines/specedge/integration/" "$host:$dest/baselines/specedge/integration/"
  fi
}

sync_all() {
  [[ "$SKIP_SYNC" == 1 ]] && { log "SKIP_SYNC=1; workload files only"; return; }
  if (( NPU_CONTROLLER )); then
    (( ! N1_DRAFTS )) || sync_host "$N1_HOST" "$N1_REPO"
    (( ! N2_DRAFTS )) || sync_host "$N2_HOST" "$N2_REPO"
    (( ! N3_DRAFTS )) || sync_host "$N3_HOST" "$N3_REPO"
    return
  fi
  if [[ "$TARGET_BACKEND" == npu ]]; then
    if [[ "$NPU_SYNC_RUNTIME" == 1 ]]; then
      sync_host "$GPU_HOST" "$GPU_REPO" "$NPU_RSYNC_SSH"
    else
      log "sync launch scripts -> $GPU_HOST:$GPU_REPO (NPU_SYNC_RUNTIME=0)"
      remote_command "$GPU_HOST" mkdir -p "$GPU_REPO/scripts/zjh_ab"
      rsync -az -e "$NPU_RSYNC_SSH" --exclude='params.env' --exclude='__pycache__/' --exclude='*.pyc' \
        "$ROOT/scripts/zjh_ab/" "$GPU_HOST:$GPU_REPO/scripts/zjh_ab/"
      rsync -az -e "$NPU_RSYNC_SSH" --ignore-existing "$ROOT/scripts/zjh_ab/params.env" "$GPU_HOST:$GPU_REPO/scripts/zjh_ab/"
    fi
  else
    sync_host "$GPU_HOST" "$GPU_REPO"
  fi
  if [[ "$GPU_HOST:$GPU_REPO" != "$N2_HOST:$N2_REPO" ]]; then
    sync_host "$N2_HOST" "$N2_REPO"
  fi
  if [[ "$GPU_HOST:$GPU_REPO" != "$N3_HOST:$N3_REPO" && "$N2_HOST:$N2_REPO" != "$N3_HOST:$N3_REPO" ]]; then
    sync_host "$N3_HOST" "$N3_REPO"
  fi
}

write_runtime_manifest() {
  find src edge cloud scripts/zjh_ab -type f \( -name '*.py' -o -name '*.sh' \) -print0 \
    | LC_ALL=C sort -z | xargs -0 sha256sum || return 1
  sha256sum -- diagnostic_trace.py scripts/monitor_gpu_power.py "$DATASET_SOURCE"
}

remote_command() {
  local host="$1" command
  shift
  if [[ "$host" == local ]]; then
    "$@"
    return
  fi
  printf -v command '%q ' "$@"
  ssh_host "$host" "$command"
}

# Record the job BEFORE attempting SSH. A lost SSH reply cannot hide a job
# that already started on the remote machine.
launch_job() {
  local host="$1" py="$2" repo="$3" state="$4" logfile="$5"
  shift 5
  local helper="$repo/scripts/zjh_ab/managed_job.py"
  local lease=()
  if (( WINDOW_MODE )); then
    lease=(--deadline-epoch "$((ROUND_HARD_EPOCH - 6))")
    if [[ "$state" == */edge.job.json ]]; then
      lease+=(--deadline-file "${state%/*}/edge/window-drain-epoch")
    fi
  fi
  printf '%s\t%s\t%s\t%s\n' "$host" "$py" "$helper" "$state" >>"$STATE_DIR/jobs.tsv"
  if [[ "$host" == local ]]; then
    "$py" "$helper" start --state "$state" --log "$logfile" --cwd "$repo" "${lease[@]}" -- "$@"
  else
    remote_command "$host" "$py" "$helper" start --state "$state" --log "$logfile" --cwd "$repo" "${lease[@]}" -- "$@"
  fi
}

job_status() {
  local host="$1" py="$2" repo="$3" state="$4"
  if [[ "$host" == local ]]; then
    "$py" "$repo/scripts/zjh_ab/managed_job.py" status "$state"
  else
    remote_command "$host" "$py" "$repo/scripts/zjh_ab/managed_job.py" status "$state"
  fi
}

cleanup_jobs() {
  if (( WINDOW_MODE )); then
    stop_window_jobs all
    return
  fi
  bash "$ROOT/scripts/zjh_ab/stop_runall.sh" --jobs-only "$STATE_DIR"
}

runner_exit() {
  local code=$?
  trap - EXIT INT TERM
  if [[ "${FINAL_METRICS:-0}" == 1 && "$code" != 0 && -n "${REPORT:-}" && -n "${CURRENT_RUN:-}" &&
        -d "$REPORT/$CURRENT_RUN" && ! -e "$REPORT/$CURRENT_RUN/csv/runs.csv" ]] &&
     { (( MINDIE )) || [[ -n "${TARGET_STATE:-}" ]]; }; then
    stop_round || true
    collect_round "$CURRENT_RUN" "$REPORT" || true
    printf 'controller_interrupted_or_failed\n' >"$REPORT/$CURRENT_RUN/round_failure"
    "$LOCAL_PY" "$ROOT/scripts/zjh_ab/final_report.py" collect "$REPORT/$CURRENT_RUN" \
      --spec "$FINAL_SPEC" --workload "$WORKLOAD_MANIFEST" || true
  fi
  if ! cleanup_jobs; then
    log "cleanup incomplete; retry: bash scripts/zjh_ab/stop_runall.sh $RUN_TAG"
    code=1
  fi
  if ! cleanup_tunnels; then
    log "tunnel cleanup incomplete; inspect the port/PID diagnostics above before restarting"
    code=1
  fi
  printf '%s\n' "$code" >"$STATE_DIR/runner.exit"
  exit "$code"
}

target_free_mib() {
  local device="${1:-$NPU_TARGET_DEVICE}"
  if [[ "$TARGET_BACKEND" == npu ]]; then
    remote_command "$GPU_HOST" env ASCEND_RT_VISIBLE_DEVICES="$TARGET_GPU" "$GPU_PY" -c \
      'import sys; import torch_npu; print(torch_npu.npu.mem_get_info(sys.argv[1])[0] // 1048576)' \
      "$device" | tail -n1 | tr -d '[:space:]'
  else
    ssh_gpu "nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i '$device'" | head -n1 | tr -d '[:space:]'
  fi
}

check_target_gpu() {
  local idx free device arg
  local devices=("$TARGET_GPU")
  (( TARGET_TP_SIZE == 1 )) || devices=("${TARGET_PHYSICAL_GPUS[@]}")
  for idx in "${!devices[@]}"; do
    device="GPU ${devices[idx]}"
    arg="${devices[idx]}"
    if [[ "$TARGET_BACKEND" == npu ]]; then
      arg="$NPU_TARGET_DEVICE"
      (( TARGET_TP_SIZE == 1 )) || arg="npu:$idx"
      device="NPU ${devices[idx]} ($arg)"
    fi
    free=$(target_free_mib "$arg") || { log "free-memory probe failed: $GPU_HOST $device"; return 1; }
    if [[ ! "$free" =~ ^[0-9]+$ ]]; then
      log "cannot read free memory for $GPU_HOST $device"
      return 1
    fi
    if (( free < TARGET_MIN_FREE_MB )); then
      log "$device has only ${free}MiB free; need at least ${TARGET_MIN_FREE_MB}MiB"
      return 1
    fi
    log "$device free=${free}MiB"
  done
}

check_cpu_host() {
  local role="$1" host="$2" instances="$3" probe output machine nproc load1
  local host_threads="$EDGE_THREADS"
  case "$role" in
    node1) host_threads="${N1_EDGE_THREADS:-$EDGE_THREADS}" ;;
    node2) host_threads="${N2_EDGE_THREADS:-$EDGE_THREADS}" ;;
    node3) host_threads="${N3_EDGE_THREADS:-$EDGE_THREADS}" ;;
    node4) host_threads="${N4_EDGE_THREADS:-$EDGE_THREADS}" ;;
  esac
  if [[ -n "${EXPECTED_DRAFT_CPU_MODEL:-}" ]]; then
    local cpu_model
    cpu_model=$(remote_command "$host" awk -F: '/^model name/{ print $2; exit }' /proc/cpuinfo) || return 1
    [[ "$cpu_model" == *"$EXPECTED_DRAFT_CPU_MODEL"* ]] || {
      log "CPU mismatch: node=$role expected=$EXPECTED_DRAFT_CPU_MODEL observed=$cpu_model"
      return 1
    }
  fi
  probe='printf "%s %s %s\n" "$(hostname)" "$(nproc)" "$(cut -d " " -f1 /proc/loadavg)"'
  if [[ "$host" == local ]]; then
    output=$(bash -c "$probe") || return 1
  else
    output=$(remote_command "$host" bash -c "$probe") || return 1
  fi
  read -r machine nproc load1 <<<"$output"
  if [[ ! "$nproc" =~ ^[1-9][0-9]*$ || ! "$load1" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
    log "CPU preflight failed: node=$role host=$host probe=$output"
    return 1
  fi
  local workers_var="N${role#node}_EDGE_BATCH_WORKERS"
  local engine_workers="${!workers_var:-$instances}"
  local required=$((engine_workers * host_threads))
  LC_ALL=C awk -v role="$role" -v host="$machine" -v cpus="$nproc" -v load1="$load1" \
    -v instances="$engine_workers" -v threads="$host_threads" -v required="$required" \
    -v reserve="$CPU_RESERVE_CORES" -v warn_only="$CPU_LOAD_WARN_ONLY" '
      BEGIN {
        free = (load1 < cpus) ? cpus - load1 : 0
        overload = required + reserve > free
        printf "CPU preflight node=%s host=%s nproc=%d load1=%.2f free_cores_est=%.2f required=%d (%d*%d) reserve=%d status=%s\n", role, host, cpus, load1, free, required, instances, threads, reserve, (overload ? (warn_only ? "WARN_OVERLOAD" : "BLOCKED_OVERLOAD") : "ok")
        if (overload && !warn_only) exit 1
      }'
}

check_edge_cpu() {
  local failed=0
  (( ! N1_DRAFTS )) || check_cpu_host node1 "$N1_HOST" "$N1_DRAFTS" || failed=1
  (( ! N2_DRAFTS )) || check_cpu_host node2 "$N2_HOST" "$N2_DRAFTS" || failed=1
  (( ! N3_DRAFTS )) || check_cpu_host node3 "$N3_HOST" "$N3_DRAFTS" || failed=1
  if [[ "$N4_DRAFTS" != 0 ]]; then
    check_cpu_host node4 "$N4_HOST" "$N4_DRAFTS" || failed=1
  fi
  return "$failed"
}

check_output_dirs() {
  if (( NPU_CONTROLLER )); then
    local probe='mkdir -p "$1" && test -w "$1"'
    remote_command local bash -c "$probe" _ "$GPU_EXP_ROOT" || return 1
    (( ! N1_DRAFTS )) || remote_command "$N1_HOST" bash -c "$probe" _ "$N1_EXP_ROOT" || return 1
    (( ! N2_DRAFTS )) || remote_command "$N2_HOST" bash -c "$probe" _ "$N2_EXP_ROOT" || return 1
    (( ! N3_DRAFTS )) || remote_command "$N3_HOST" bash -c "$probe" _ "$N3_EXP_ROOT" || return 1
    (( ! N4_DRAFTS )) || remote_command local bash -c "$probe" _ "$N4_EXP_ROOT" || return 1
    return 0
  fi
  ssh_gpu "mkdir -p '$GPU_EXP_ROOT' && touch '$GPU_EXP_ROOT/.write_test' && rm -f '$GPU_EXP_ROOT/.write_test'"     || { log "GPU output root not writable: $GPU_EXP_ROOT"; return 1; }
  mkdir -p "$N1_EXP_ROOT" && touch "$N1_EXP_ROOT/.write_test" && rm -f "$N1_EXP_ROOT/.write_test"     || { log "node1 output root not writable: $N1_EXP_ROOT"; return 1; }
  ssh_n2 "mkdir -p '$N2_EXP_ROOT' && touch '$N2_EXP_ROOT/.write_test' && rm -f '$N2_EXP_ROOT/.write_test'"     || { log "node2 output root not writable: $N2_EXP_ROOT"; return 1; }
  ssh_n3 "mkdir -p '$N3_EXP_ROOT' && touch '$N3_EXP_ROOT/.write_test' && rm -f '$N3_EXP_ROOT/.write_test'"     || { log "node3 output root not writable: $N3_EXP_ROOT"; return 1; }
  if [[ "$N4_DRAFTS" != 0 ]]; then
    ssh_host "$N4_HOST" "mkdir -p '$N4_EXP_ROOT' && touch '$N4_EXP_ROOT/.write_test' && rm -f '$N4_EXP_ROOT/.write_test'" \
      || { log "node4 output root not writable: $N4_EXP_ROOT"; return 1; }
  fi
}

check_host_port() {
  local host="$1" py="$2" repo="$3" port="$4" role="$5" wait_seconds="$6" status=0
  local bind_address="${7:-127.0.0.1}"
  if [[ "$host" == local ]]; then
    "$py" "$repo/scripts/zjh_ab/managed_job.py" check-port "$port" --wait "$wait_seconds" --bind-address "$bind_address"
  else
    remote_command "$host" "$py" "$repo/scripts/zjh_ab/managed_job.py" check-port "$port" --wait "$wait_seconds"
  fi || status=$?
  if (( status != 0 )); then
    log "port check failed: run=$CURRENT_RUN host=$host role=$role port=$port wait=${wait_seconds}s status=$status"
  fi
  return "$status"
}

kill_tunnel_port() {
  local host="$1" py="$2" repo="$3" port="$4" role="$5" status=0
  log "kill tunnel: host=$host role=$role port=$port"
  if [[ "$host" == local ]]; then
    "$py" "$repo/scripts/zjh_ab/managed_job.py" kill-port "$port" --wait "$PORT_RELEASE_TIMEOUT" || status=$?
  else
    remote_command "$host" "$py" "$repo/scripts/zjh_ab/managed_job.py" kill-port "$port" --wait "$PORT_RELEASE_TIMEOUT" || status=$?
  fi
  if (( status != 0 )); then
    log "tunnel cleanup failed: host=$host role=$role port=$port status=$status"
  fi
  return "$status"
}

cleanup_tunnels() {
  (( ! NPU_CONTROLLER )) || return 0 # Reverse forwards belong to the recorded local guard jobs.
  (( ! MINDIE )) || return 0 # MindIE rounds only stop their registered tunnel jobs.
  local failed=0
  if [[ "$MANUAL_TUNNEL" != 1 ]]; then
    kill_tunnel_port local "$LOCAL_PY" "$ROOT" "$TUNNEL_PORT" local || failed=1
    if [[ "$TARGET_ON_N2" != 1 ]]; then
      kill_tunnel_port "$N2_HOST" "$N2_PY" "$N2_REPO" "$N2_TUNNEL_PORT" node2 || failed=1
      if (( ! NODE4_TARGET )); then
        kill_tunnel_port "$N3_HOST" "$N3_PY" "$N3_REPO" "$N3_TUNNEL_PORT" node3 || failed=1
      fi
    fi
  fi
  return "$failed"
}

ensure_round_ports_free() {
  local wait_seconds="${1:-0}" failed=0
  (( MINDIE )) || check_host_port "$GPU_HOST" "$GPU_PY" "$GPU_REPO" "$PORT" target "$wait_seconds" || failed=1
  (( DIRECT_TARGET )) && return "$failed"
  if (( NPU_CONTROLLER )); then
    if [[ "$MANUAL_TUNNEL" != 1 ]]; then
      (( ! N1_DRAFTS && ! N2_DRAFTS && ! N3_DRAFTS )) || check_host_port "$N1_HOST" "$N1_PY" "$N1_REPO" "$TUNNEL_PORT" tunnel "$wait_seconds" || failed=1
      (( ! N1_DRAFTS && ! N2_DRAFTS && ! N3_DRAFTS )) || check_host_port "$N1_HOST" "$N1_PY" "$N1_REPO" "$RELAY_PORT" relay "$wait_seconds" || failed=1
    fi
    return "$failed"
  fi
  if [[ "$MANUAL_TUNNEL" != 1 ]]; then
    check_host_port local "$LOCAL_PY" "$ROOT" "$TUNNEL_PORT" tunnel "$wait_seconds" "$RELAY_BIND" || failed=1
    if [[ "$TARGET_ON_N2" != 1 ]]; then
      check_host_port "$N2_HOST" "$N2_PY" "$N2_REPO" "$N2_TUNNEL_PORT" tunnel "$wait_seconds" || failed=1
      if (( ! NODE4_TARGET )); then
        check_host_port "$N3_HOST" "$N3_PY" "$N3_REPO" "$N3_TUNNEL_PORT" tunnel "$wait_seconds" || failed=1
      fi
    fi
  fi
  return "$failed"
}

start_target() {
  local run="$1" gamma="$2" budget="$3" case_name="$4" rate="$5" idle="$6" online="$7" residency_budget="${8:-2048}"
  local target_bind_host=127.0.0.1
  (( DIRECT_TARGET )) && target_bind_host=0.0.0.0
  local target_instances="$TOTAL_DRAFTS"
  local request_timeout="${FASTSD_REQUEST_TIMEOUT_S:-86400}"
  local target_device="${FASTSD_TARGET_DEVICE:-cuda:0}" target_monitor="$POWER_MONITOR" energy="$MEASURE_ENERGY"
  local target_model="${TARGET_MODEL_NODE2:-/mnt/nfs0/zhangh/models/Qwen3-8B}"
  local target_draft_model="$N2_DRAFT_MODEL"
  local visibility=() draft_work_env=()
  if [[ "$DATASET_ASSIGNMENT" == central ]]; then
    local manifest="$GPU_EXP_ROOT/$run/draft-workload.jsonl" transport="$RSYNC_SSH"
    remote_command "$GPU_HOST" mkdir -p "$(dirname "$manifest")" || return 1
    if [[ "$GPU_HOST" == local ]]; then
      cp -- "$WORKLOAD_MANIFEST" "$manifest" || return 1
    else
      [[ "$TARGET_BACKEND" != npu ]] || transport="$NPU_RSYNC_SSH"
      retry rsync -az -e "$transport" "$WORKLOAD_MANIFEST" "$GPU_HOST:$manifest" || return 1
    fi
    draft_work_env=(FASTSD_DRAFT_WORK_MANIFEST="$manifest" FASTSD_DRAFT_WORK_GATE="$GPU_EXP_ROOT/$run/draft-work-gate"
                    FASTSD_DRAFT_WORK_SPLIT="$N1_DRAFTS,$N2_DRAFTS,$N3_DRAFTS,$N4_DRAFTS")
  fi
  if [[ "$TARGET_BACKEND" == npu ]]; then
    target_device="$NPU_TARGET_DEVICE" target_model="$N4_TARGET_MODEL" target_draft_model="$N4_DRAFT_MODEL"
    visibility=(ASCEND_RT_VISIBLE_DEVICES="${TARGET_TP_GPUS:-$TARGET_GPU}")
  fi
  if [[ "$case_name" == ar ]]; then
    request_timeout="$AR_REQUEST_TIMEOUT_S"
  fi
  TARGET_STATE="$GPU_EXP_ROOT/$run/target.job.json"
  TARGET_LOG="$GPU_EXP_ROOT/logs/${run}.target.log"
  launch_job "$GPU_HOST" "$GPU_PY" "$GPU_REPO" "$TARGET_STATE" "$TARGET_LOG" env \
    NODE2_PY="$GPU_PY" TARGET_GPU="$TARGET_GPU" TARGET_TP_SIZE="$TARGET_TP_SIZE" TARGET_TP_GPUS="$TARGET_TP_GPUS" \
    FASTSD_NPU_TP_TRANSFER="${FASTSD_NPU_TP_TRANSFER:-hccl}" TP_MASTER_PORT="$TP_MASTER_PORT" \
    TARGET_MODEL_NODE2="$target_model" TARGET_BACKEND="$TARGET_BACKEND" FASTSD_TARGET_DEVICE="$target_device" "${visibility[@]}" \
    TARGET_ATTENTION_BACKEND="$TARGET_ATTENTION_BACKEND" TARGET_COMPILE="$TARGET_COMPILE" \
    AR_PREFILL_CHUNK_TOKENS="$AR_PREFILL_CHUNK_TOKENS" \
    DATASET="$DATASET" \
    SESSION_IDLE_TIMEOUT="${SESSION_IDLE_TIMEOUT:-0}" \
    EXP_ROOT="$GPU_EXP_ROOT" RUN_NAME="$run" \
    FASTSD_IDEMPOTENCY_MAX_ENTRIES="$FASTSD_IDEMPOTENCY_MAX_ENTRIES" \
    FASTSD_IDEMPOTENCY_TTL_S="$FASTSD_IDEMPOTENCY_TTL_S" \
    FASTSD_REQUEST_TIMEOUT_S="$request_timeout" AR_REQUEST_TIMEOUT_S="$AR_REQUEST_TIMEOUT_S" \
    DRAFT_MODEL="$target_draft_model" INSTANCES="$target_instances" NUM_DRAFTS="$target_instances" BATCH_SIZE="$BATCH_SIZE" GAMMA="$gamma" TOKEN_BUDGET="$budget" MAX_TOKENS="$MAX_TOKENS" SEED="$SEED" \
    TEMPERATURE="$TEMPERATURE" TOP_K="$TOP_K" TOP_P="$TOP_P" DRAFT_TOP_K="$DRAFT_TOP_K" \
    VERIFY_METHOD="$VERIFY_METHOD" TARGET_DTYPE="${TARGET_DTYPE:-bfloat16}" DRAFT_DTYPE="${DRAFT_DTYPE:-bfloat16}" STOP_POLICY="${STOP_POLICY:-eos}" \
    FASTSD_WAIT_LAMBDA="$WAIT_LAMBDA" \
    FASTSD_WAIT_LINEAR_UNTIL_S="$WAIT_LINEAR_UNTIL_S" FASTSD_WAIT_LINEAR_ALPHA="$WAIT_LINEAR_ALPHA" \
    KV_PREFETCH_IMPLEMENTATION="${KV_PREFETCH_IMPLEMENTATION:-h1}" \
    KV_PREFETCH_LOOKAHEAD_ROUNDS="${KV_PREFETCH_LOOKAHEAD_ROUNDS:-1}" KV_PREFETCH_HORIZON_LIMIT="${KV_PREFETCH_HORIZON_LIMIT:-1}" \
    KV_PREFETCH_H2_MAX_PIDS="${KV_PREFETCH_H2_MAX_PIDS:-0}" \
    KV_RESIDENCY_BUDGET_MB="$residency_budget" KV_PREFETCH_MB="$KV_PREFETCH_MB" \
    PINNED_POOL_MB="${PINNED_POOL_MB:-}" \
    KV_PREFETCH_BEFORE_SUBMIT="${KV_PREFETCH_BEFORE_SUBMIT:-0}" \
    KV_PREFETCH_RATE_MB_S="$rate" KV_PREFETCH_IDLE_RATE_MB_S="$idle" \
    KV_PREFETCH_ONLINE_FRACTION="$online" KV_PREFETCH_CHUNK_KB="${KV_PREFETCH_CHUNK_KB:-4096}" \
    KV_PREFETCH_SPECULATIVE_CHUNK_KB="${SPEC_CHUNK_KB:-256}" \
    KV_OVERLAP_AUTO_FALLBACK="${KV_OVERLAP_AUTO_FALLBACK:-1}" \
    MEASURE_ENERGY="$energy" \
    FASTSD_FINAL_METRICS="$FINAL_METRICS" FASTSD_FINAL_RUN_ID="$run" FASTSD_FINAL_NODE=target \
    FASTSD_WINDOW_ROUND="$WINDOW_MODE" FASTSD_TOKEN_SNAPSHOT="$TOKEN_SNAPSHOT" FASTSD_FULL_DATASET="$FULL_MODE" \
    "${draft_work_env[@]}" \
    POWER_MONITOR="$target_monitor" POWER_SAMPLE_INTERVAL_MS="$POWER_SAMPLE_INTERVAL_MS" \
    CLOUD_SERVICE_HOST="$target_bind_host" CLOUD_SERVICE_PORT="$PORT" \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    bash scripts/zjh_ab/serve.sh "$case_name" || return 1
  # Readiness is checked once after both tunnels exist.  Doing it here as
  # well made the runner depend on SSH/job-status latency before it had even
  # created the tunnel, which could block forever when the target was healthy.
  return 0
}

start_guard() {
  local host="$1" py="$2" repo="$3" state="$4" logfile="$5" port="$6"
  local target_host="${7:-$GPU_HOST}" bind_address="${8:-127.0.0.1}" jump_host="${9:-}"
  launch_job "$host" "$py" "$repo" "$state" "$logfile" \
    bash scripts/zjh_ab/ssh_tunnel_guard.sh "$target_host" "$port" "$PORT" 2 "$bind_address" "$jump_host"
}

start_reverse_guard() {
  local host="$1" node="$2" run="$3"
  local directory="$GPU_EXP_ROOT/$run"
  launch_job local "$LOCAL_PY" "$ROOT" "$directory/$node.reverse.job.json" "$GPU_EXP_ROOT/logs/$run.$node.reverse.log" \
    env SSH_CONFIG_FILE="$SSH_CONFIG_FILE" bash scripts/zjh_ab/ssh_tunnel_guard.sh "$host" "$TUNNEL_PORT" "$PORT" 2 127.0.0.1 '' reverse
}

start_relay() {
  local run="$1" port="$2"
  launch_job "$N1_HOST" "$N1_PY" "$N1_REPO" "$N1_EXP_ROOT/$run/relay.job.json" "$N1_EXP_ROOT/logs/${run}.relay.log" \
    python3 scripts/zjh_ab/tcp_relay.py 10.66.0.3 "$port" "$TUNNEL_PORT"
}

start_edge() {
  local host="$1" py="$2" repo="$3" exp="$4" model="$5" data="$6" url="$7" seed="$8"
  local num_drafts="$9" req_count="${10}"
  shift 10
  local run="$1" gamma="$2" budget="$3" case_name="$4" arrival_rate="${5:-$ARRIVAL_RATE}" node="${6:-}"
  local request_timeout="${EDGE_REQUEST_TIMEOUT_S:-86400}"
  local edge_target_model="${EDGE_TARGET_MODEL:-$N1_TARGET_MODEL}" edge_models_dir="/mnt/nfs0/zhangh/models"
  [[ "$node" == node2 ]] && edge_models_dir="/vol1/zhangh/models"
  local edge_target_name="${edge_target_model##*/}"
  edge_target_model="$edge_models_dir/$edge_target_name"
  local client_script="scripts/zjh_ab/client.sh"
  local simulated_delay_ms="${SIMULATED_TRANSFER_DELAY_MS:-}"
  local edge_threads="$EDGE_THREADS"
  local edge_batch_workers="${EDGE_BATCH_WORKERS:-}"
  case "$node" in
    node1) edge_threads="${N1_EDGE_THREADS:-$EDGE_THREADS}"; edge_batch_workers="${N1_EDGE_BATCH_WORKERS:-$edge_batch_workers}" ;;
    node2) edge_threads="${N2_EDGE_THREADS:-$EDGE_THREADS}"; edge_batch_workers="${N2_EDGE_BATCH_WORKERS:-$edge_batch_workers}" ;;
    node3) edge_threads="${N3_EDGE_THREADS:-$EDGE_THREADS}"; edge_batch_workers="${N3_EDGE_BATCH_WORKERS:-$edge_batch_workers}" ;;
    node4) edge_threads="${N4_EDGE_THREADS:-$EDGE_THREADS}"; edge_batch_workers="${N4_EDGE_BATCH_WORKERS:-$edge_batch_workers}" ;;
  esac
  local node_delay_ms="${SIMULATED_TRANSFER_DELAY_MS:-}"
  case "$node" in
    node1) node_delay_ms="${N1_SIMULATED_TRANSFER_DELAY_MS:-${node_delay_ms:-0}}" ;;
    node2) node_delay_ms="${N2_SIMULATED_TRANSFER_DELAY_MS:-${node_delay_ms:-50}}" ;;
    node3) node_delay_ms="${N3_SIMULATED_TRANSFER_DELAY_MS:-${node_delay_ms:-100}}" ;;
  esac
  if [[ -z "$simulated_delay_ms" ]]; then
    case "$node" in
      node1) simulated_delay_ms=0 ;;
      node2) simulated_delay_ms=50 ;;
      node3) simulated_delay_ms=100 ;;
      *) simulated_delay_ms=0 ;;
    esac
  fi
  local worker_setting="N${node#node}_WORKER_GAMMAS" worker_depths=""
  if [[ -n "$GAMMA_RUNTIME_JSON" ]]; then
    worker_depths="${!worker_setting}"
  fi
  local window_env=() device_env=(EDGE_DRAFT_BACKEND=cpu FASTSD_WORKER_DEVICES=)
  if (( WINDOW_MODE )); then
    window_env=(FASTSD_WINDOW_DURATION_S="$DURATION_S" FASTSD_WINDOW_CUTOFF_EPOCH="$WINDOW_CUTOFF_EPOCH")
  fi
  if [[ "$case_name" == ar ]]; then
    request_timeout="$AR_REQUEST_TIMEOUT_S"
    arrival_rate="${AR_ARRIVAL_RATE:-$arrival_rate}"
    client_script="scripts/zjh_ab/client_ar.sh"
  fi
  if [[ "$node" == node4 && -n "$N4_DRAFT_DEVICES" && "$case_name" != ar && "$case_name" != mindie ]]; then
    device_env=(EDGE_DRAFT_BACKEND=npu EDGE_NPU_DEVICES="$N4_DRAFT_DEVICES" PYTHON_BIN="$py"
                FASTSD_WORKER_DEVICES="$N4_WORKER_DEVICES")
  fi
  launch_job "$host" "$py" "$repo" "$exp/$run/edge.job.json" "$exp/logs/${run}.edge.log" env \
    NODE3_PY="$py" MODELS="$edge_models_dir" DATASET_ASSIGNMENT="$DATASET_ASSIGNMENT" \
    TARGET_MODEL="$edge_target_model" DRAFT_MODEL="$model" \
    EXP_ROOT="$exp" RUN_NAME="$run" DATASET="$DATASET" DATA_PATH="$data" REQUESTS="$req_count" INSTANCES="$num_drafts" NUM_DRAFTS="$num_drafts" EDGE_THREADS="$edge_threads" EDGE_BATCH_SIZE="${EDGE_BATCH_SIZE:-}" EDGE_BATCH_WORKERS="$edge_batch_workers" EDGE_BATCH_TOKEN_BUDGET="${EDGE_BATCH_TOKEN_BUDGET:-2048}" EDGE_PIN_NUMA="${EDGE_PIN_NUMA:-0}" EDGE_MAX_INFLIGHT_PER_SLOT="${EDGE_MAX_INFLIGHT_PER_SLOT:-}" EDGE_SEND_DELAY_MS="${EDGE_SEND_DELAY_MS:-0}" \
    BATCH_SIZE="$BATCH_SIZE" GAMMA="$gamma" FASTSD_WORKER_GAMMAS="$worker_depths" TOKEN_BUDGET="$budget" MAX_TOKENS="$MAX_TOKENS" SEED="$SEED" \
    TEMPERATURE="$TEMPERATURE" TOP_K="$TOP_K" TOP_P="$TOP_P" DRAFT_TOP_K="$DRAFT_TOP_K" \
    VERIFY_METHOD="$VERIFY_METHOD" DRAFT_DTYPE="${DRAFT_DTYPE:-bfloat16}" STOP_POLICY="${STOP_POLICY:-eos}" \
    SPECEDGE_MAX_CONTEXT="${SPECEDGE_MAX_CONTEXT:-2048}" \
    TIMING_MAX_CLOCK_UNCERTAINTY_MS="${TIMING_MAX_CLOCK_UNCERTAINTY_MS:-100}" \
    MEASURE_ENERGY=0 POWER_MONITOR=0 \
    ARRIVAL_DISTRIBUTION="$ARRIVAL_DISTRIBUTION" ARRIVAL_RATE="$arrival_rate" ARRIVAL_SEED="$seed" \
    FASTSD_FINAL_METRICS="$FINAL_METRICS" FASTSD_FINAL_RUN_ID="$run" FASTSD_FINAL_NODE="$node" \
    FASTSD_TOKEN_SNAPSHOT="$TOKEN_SNAPSHOT" FASTSD_FULL_DATASET="$FULL_MODE" \
    "${window_env[@]}" \
    "${device_env[@]}" \
    FASTSD_FINAL_GATE_TIMEOUT_S="$READY_TIMEOUT" WARMUP_REQUESTS="${WARMUP_REQUESTS:-0}" \
    EDGE_REQUEST_TIMEOUT_S="$request_timeout" AR_REQUEST_TIMEOUT_S="$AR_REQUEST_TIMEOUT_S" \
    FASTSD_SIMULATED_TRANSFER_DELAY_MS="$node_delay_ms" EDGE_SIMULATED_TRANSFER_DELAY_MS="$node_delay_ms" EDGE_MANAGED_TUNNEL=1 \
    TARGET_URL="$url" RUN_TIMEOUT_S="$ROUND_TIMEOUT" HEALTH_TIMEOUT_S="${HEALTH_TIMEOUT_S:-900}" \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    bash "$client_script" "$case_name"
}

edge_gate_readiness() {
  local host="$1" directory="$2" expected="$3"
  remote_command "$host" bash -c '
    ready=0
    missing=()
    for (( worker=0; worker<$2; worker++ )); do
      if [[ -f "$1/ready-$worker" ]]; then
        ready=$((ready + 1))
      else
        missing+=("$worker")
      fi
    done
    IFS=,
    printf "%s/%s missing_workers=%s\n" "$ready" "$2" "${missing[*]:-none}"
  ' _ "$directory" "$expected"
}

release_measurement() {
  local run="$1" deadline=$((SECONDS + READY_TIMEOUT)) readiness status all_ready index epoch
  local hosts=("$N1_HOST" "$N2_HOST" "$N3_HOST" "$N4_HOST")
  local roots=("$N1_EXP_ROOT" "$N2_EXP_ROOT" "$N3_EXP_ROOT" "$N4_EXP_ROOT")
  local counts=("$N1_DRAFTS" "$N2_DRAFTS" "$N3_DRAFTS" "$N4_DRAFTS")
  local pythons=("$N1_PY" "$N2_PY" "$N3_PY" "$N4_PY")
  local repos=("$N1_REPO" "$N2_REPO" "$N3_REPO" "$N4_REPO")
  local diagnostics="$REPORT_ROOT/$RUN_TAG/$run/measurement_gate.log"
  local -a last_state=()
  ROUND_FAILURE_REASON=edge_readiness_timeout
  while (( SECONDS < deadline )); do
    if (( WINDOW_MODE && ${EPOCHSECONDS:-$(date +%s)} >= WINDOW_CUTOFF_EPOCH )); then
      log 'whole-round deadline reached before measurement gate release'
      return 124
    fi
    if [[ -n "$TARGET_STATE" ]]; then
      status=$(job_status "$GPU_HOST" "$GPU_PY" "$GPU_REPO" "$TARGET_STATE") || {
        ROUND_FAILURE_REASON=target_readiness_probe_failed; return 1;
      }
      if [[ "$status" != running ]]; then
        log "target exited before measurement gate: status=$status"
        ROUND_FAILURE_REASON=target_exited_before_gate
        return 1
      fi
    fi
    all_ready=1
    for index in "${!hosts[@]}"; do
      (( counts[index] )) || continue
      status=$(job_status "${hosts[index]}" "${pythons[index]}" "${repos[index]}" "${roots[index]}/$run/edge.job.json") || status=probe_failed
      readiness=$(edge_gate_readiness "${hosts[index]}" "${roots[index]}/$run/edge" "${counts[index]}") || readiness=probe_failed
      local state="node=node$((index + 1)) edge_status=$status ready=$readiness"
      if [[ "$state" != "${last_state[index]:-}" ]]; then
        log "$state"
        printf '%s %s\n' "$(date -Is)" "$state" >>"$diagnostics"
        last_state[index]="$state"
      fi
      if [[ "$status" == probe_failed || "$readiness" == probe_failed ]]; then
        ROUND_FAILURE_REASON=edge_readiness_probe_failed
        return 1
      fi
      if [[ "$status" != running ]]; then
        ROUND_FAILURE_REASON=edge_exited_before_gate
        return 1
      fi
      [[ "$readiness" == "${counts[index]}/${counts[index]} missing_workers=none" ]] || all_ready=0
    done
    (( all_ready )) && break
    sleep 2
  done
  [[ "${all_ready:-0}" == 1 ]] || { log 'timed out waiting for edge workers'; return 1; }
  ROUND_FAILURE_REASON=measurement_gate_delivery_failed
  epoch=$("$LOCAL_PY" -c 'import sys,time; print(time.time() + float(sys.argv[1]))' "${FINAL_GATE_LEAD_S:-15}") || return 1
  if (( WINDOW_MODE )); then
    if (( ${epoch%.*} >= WINDOW_CUTOFF_EPOCH )); then
      return 124
    fi
    WINDOW_END_EPOCH=$(LC_ALL=C awk -v start="$epoch" -v duration="$DURATION_S" -v cutoff="$WINDOW_CUTOFF_EPOCH" \
      'BEGIN { end = start + duration; printf "%.6f\n", (end < cutoff ? end : cutoff) }')
    WINDOW_DRAIN_EPOCH=$(LC_ALL=C awk -v end="$WINDOW_END_EPOCH" -v grace="$GRACE_S" -v cutoff="$WINDOW_CUTOFF_EPOCH" \
      'BEGIN { drain = end + grace; printf "%.6f\n", (drain < cutoff ? drain : cutoff) }')
    printf '%s\n' "$WINDOW_END_EPOCH" >"$REPORT_ROOT/$RUN_TAG/$run/window-stop-epoch"
    printf '%s\n' "$WINDOW_DRAIN_EPOCH" >"$REPORT_ROOT/$RUN_TAG/$run/window-drain-epoch"
  fi
  printf '%s\n' "$epoch" >"$REPORT_ROOT/$RUN_TAG/$run/measurement-start"
  if [[ "$DATASET_ASSIGNMENT" == central ]]; then
    remote_command "$GPU_HOST" bash -c 'printf "%s\n" "$2" "$3" >"$1.tmp" && mv "$1.tmp" "$1"' _ \
      "$GPU_EXP_ROOT/$run/draft-work-gate" "$epoch" "${WINDOW_END_EPOCH:-inf}" || return 1
  fi
  for index in "${!hosts[@]}"; do
    (( counts[index] )) || continue
    if (( WINDOW_MODE )); then
      remote_command "${hosts[index]}" bash -c 'printf "%s\n" "$2" >"$1.tmp" && mv "$1.tmp" "$1"' _ \
        "${roots[index]}/$run/edge/window-drain-epoch" "$WINDOW_DRAIN_EPOCH" || return 1
    fi
    remote_command "${hosts[index]}" bash -c 'printf "%s\n" "$2" >"$1.tmp" && mv "$1.tmp" "$1"' _ \
      "${roots[index]}/$run/edge/measurement-start" "$epoch" || return 1
  done
  log "all edge workers ready; measured arrivals begin at epoch $epoch"
}

wait_edges() {
  local run="$1" deadline=$((SECONDS + ROUND_TIMEOUT)) a=0 b=0 c=0 d=0 target
  while (( FULL_MODE || SECONDS < deadline )); do
    if (( WINDOW_MODE )) && (( ${EPOCHSECONDS:-$(date +%s)} >= ${WINDOW_DRAIN_EPOCH%.*} + 1 )); then
      if (( TOKEN_SNAPSHOT )); then
        touch "$REPORT_ROOT/$RUN_TAG/$run/snapshot-stop-triggered" || return 1
        log 'snapshot cutoff reached; stopping edge and target'
      else
        log 'in-flight grace period ended'
      fi
      return 0
    fi
    (( ! N1_DRAFTS )) || a=$(job_status "$N1_HOST" "$N1_PY" "$N1_REPO" "$N1_EXP_ROOT/$run/edge.job.json") || return 1
    (( ! N2_DRAFTS )) || b=$(job_status "$N2_HOST" "$N2_PY" "$N2_REPO" "$N2_EXP_ROOT/$run/edge.job.json") || return 1
    (( ! N3_DRAFTS )) || c=$(job_status "$N3_HOST" "$N3_PY" "$N3_REPO" "$N3_EXP_ROOT/$run/edge.job.json") || return 1
    if [[ "$N4_DRAFTS" != 0 ]]; then
      d=$(job_status "$N4_HOST" "$N4_PY" "$N4_REPO" "$N4_EXP_ROOT/$run/edge.job.json") || return 1
    fi

    if [[ -n "$TARGET_STATE" ]]; then
      target=$(job_status "$GPU_HOST" "$GPU_PY" "$GPU_REPO" "$TARGET_STATE") || return 2
      [[ "$target" == running ]] || { log "target exited during edge work: $target"; return 2; }
      if target=$(curl --noproxy '*' -sf -m 3 "http://127.0.0.1:$TUNNEL_PORT/health") &&
         [[ "${target// /}" == *'"worker_alive":false'* ]]; then
        log "target worker exited during edge work: $target"
        return 2
      fi
    fi

    # A failed edge must not stop the target while the other edges still have
    # in-flight verify requests. Wait until all active edges leave running.
    if [[ "$a" != running && "$b" != running && "$c" != running && "$d" != running ]]; then
      if [[ "$a/$b/$c/$d" == 0/0/0/0 ]] ||
         { (( WINDOW_MODE )) && [[ "$a/$b/$c/$d" =~ ^(0|124)/(0|124)/(0|124)/(0|124)$ ]]; }; then
        if (( ! WINDOW_MODE )) ||
           (( ! TOKEN_SNAPSHOT && ${EPOCHSECONDS:-$(date +%s)} >= ${WINDOW_END_EPOCH%.*} + 1 )); then
          return 0
        fi
      else
        log "edge finished with failure: node1=$a node2=$b node3=$c node4=$d"
        return 1
      fi
    fi

    sleep 3
  done
  log "edge round timed out"
  return 1
}

stop_window_jobs() {
  local selection="$1" host py helper state pid failed=0
  local stops=()
  [[ -f "$STATE_DIR/jobs.tsv" ]] || return 0
  while IFS=$'\t' read -r host py helper state; do
    [[ "$selection" == all || "$state" == */"$CURRENT_RUN"/edge.job.json ]] || continue
    remote_command "$host" "$py" "$helper" stop "$state" --grace 1 &
    stops+=("$!")
  done <"$STATE_DIR/jobs.tsv"
  for pid in "${stops[@]}"; do
    wait "$pid" || failed=1
  done
  return "$failed"
}

stop_round() {
  local target_pids="" cleanup_failed=0
  if (( WINDOW_MODE )); then
    stop_window_jobs edge || cleanup_failed=1
    local STOP_TIMEOUT="${FASTSD_STOP_TIMEOUT:-${STOP_TIMEOUT:-180}}"
  fi
  # Only send /exit when the listener belongs to this registered target.
  if [[ -n "${TARGET_STATE:-}" ]]; then
    if ! target_pids=$(remote_command "$GPU_HOST" "$GPU_PY" "$GPU_REPO/scripts/zjh_ab/managed_job.py" owned-pids "$TARGET_STATE"); then
      log "could not read owned target PIDs: host=$GPU_HOST state=$TARGET_STATE"
      cleanup_failed=1
    fi
  fi
  if [[ -n "${TARGET_STATE:-}" ]] && remote_command "$GPU_HOST" "$GPU_PY" "$GPU_REPO/scripts/zjh_ab/managed_job.py" owns-port "$TARGET_STATE" "$PORT"; then
    local exit_reply deadline=$((SECONDS + STOP_TIMEOUT))
    exit_reply=$(ssh_gpu "curl --noproxy '*' -sf -m 5 -X POST http://127.0.0.1:${PORT}/exit") || exit_reply=""
    # /exit acknowledges the sentinel before the worker flushes its trace.
    if (( WINDOW_MODE )) && [[ "${exit_reply// /}" == *'"draining":true'* ]]; then
      until remote_command "$GPU_HOST" "$GPU_PY" -c \
        'import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.is_file():
    sys.exit(1)
scheduler = json.loads(path.read_text()).get("fastsd_scheduler", {})
sys.exit(scheduler.get("metrics_status") not in {"complete", "partial"})' \
        "$GPU_EXP_ROOT/$CURRENT_RUN/target/scheduler_metrics.json"; do
        if (( SECONDS >= deadline )); then
          log "target did not finalize metrics within ${STOP_TIMEOUT}s"
          cleanup_failed=1
          break
        fi
        sleep 2
      done
    elif (( WINDOW_MODE )) && [[ -z "$exit_reply" ]]; then
      log "target did not acknowledge /exit"
      cleanup_failed=1
    fi
  fi
  cleanup_jobs || cleanup_failed=1
  if (( WINDOW_MODE )); then
    return "$cleanup_failed"
  fi
  # cleanup_jobs stops registered jobs, but an orphaned target child can keep
  # listening on PORT.  Kill the listener explicitly before the port check.
  if [[ -n "${TARGET_STATE:-}" ]]; then
    remote_command "$GPU_HOST" "$GPU_PY" \
      "$GPU_REPO/scripts/zjh_ab/managed_job.py" \
      kill-port "$PORT" --wait "$PORT_RELEASE_TIMEOUT" || cleanup_failed=1
  fi
  cleanup_tunnels || cleanup_failed=1
  ensure_round_ports_free "$PORT_RELEASE_TIMEOUT" || cleanup_failed=1
  check_target_gpu_released "$target_pids" || cleanup_failed=1
  if (( cleanup_failed == 0 && MINDIE )); then
    log "MindIE round jobs released: $CURRENT_RUN"
  elif (( cleanup_failed == 0 )); then
    log "round ports released: $CURRENT_RUN target=$PORT managed_tunnel=$TUNNEL_PORT (manual_tunnel=$MANUAL_TUNNEL)"
  else
    log "round cleanup not verified: $CURRENT_RUN target=$PORT managed_tunnel=$TUNNEL_PORT"
  fi
  return "$cleanup_failed"
}

check_target_gpu_released() {
  local target_pids="$1" running lingering memory_used deadline
  [[ -n "$target_pids" ]] || { log "target owned PID list empty; device release check skipped"; return 0; }
  deadline=$((SECONDS + GPU_RELEASE_TIMEOUT))
  if [[ "$TARGET_BACKEND" == npu ]]; then
    while (( SECONDS < deadline )); do
      check_target_gpu && return 0
      sleep 2
    done
    log "target NPU free memory below required minimum after ${GPU_RELEASE_TIMEOUT}s or unavailable"
    return 1
  fi
  while (( SECONDS < deadline )); do
    # Query the host once, then intersect with the job's owned PIDs. This
    # detects leaked workers on either card even with a multi-device mask.
    if ! running=$(ssh_gpu nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null); then
      log "cannot query GPU compute PIDs after target cleanup"
      return 1
    fi
    lingering=""
    while read -r pid; do
      [[ -n "$pid" ]] || continue
      if grep -Fxq "$pid" <<<"$running"; then
        lingering+=" $pid"
      fi
    done <<<"$target_pids"
    if [[ -z "$lingering" ]]; then
      memory_used=$(ssh_gpu nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$TARGET_GPU" 2>/dev/null || printf 'unknown')
      log "target GPU PIDs released: gpu=$TARGET_GPU memory_used_mib=$memory_used"
      return 0
    fi
    sleep 2
  done
  log "target GPU PIDs still alive after ${GPU_RELEASE_TIMEOUT}s:${lingering}"
  return 1
}

power_monitor_enabled() {
  case "${POWER_MONITOR:-0}" in
    1|true|yes|on) return 0 ;;
    *) return 1 ;;
  esac
}

energy_enabled() {
  case "$MEASURE_ENERGY" in
    1|true|yes|on) return 0 ;;
    *) return 1 ;;
  esac
}

collect_power_round() {
  local run="$1" report="$2"
  local d="$report/$run"
  local tsummary="$GPU_EXP_ROOT/$run/target/power_summary.json"

  [[ "$TARGET_BACKEND" != npu ]] && power_monitor_enabled || return 0

  mkdir -p "$d/target"

  copy_from_target "$tsummary" "$d/target/" || true
  copy_from_target "$GPU_EXP_ROOT/$run/target/power_samples.jsonl" "$d/target/" || true
  copy_from_target "$GPU_EXP_ROOT/$run/target/power_process_samples.jsonl" "$d/target/" || true

  if [[ -s "$d/target/power_summary.json" ]]; then
    log "target power collected for $run (edge CPU excluded)"
  else
    log "WARN: target power_summary missing for $run"
  fi
}

collect_window_round() {
  local run="$1" dest="$2/$1" index host transport pid failed=0
  local target_transport="$RSYNC_SSH" target_path="$GPU_EXP_ROOT/$run/target"
  local hosts=("$N1_HOST" "$N2_HOST" "$N3_HOST" "$N4_HOST")
  local roots=("$N1_EXP_ROOT" "$N2_EXP_ROOT" "$N3_EXP_ROOT" "$N4_EXP_ROOT")
  local counts=("$N1_DRAFTS" "$N2_DRAFTS" "$N3_DRAFTS" "$N4_DRAFTS")
  local copies=()
  mkdir -p "$dest/target" || return 1
  [[ "$TARGET_BACKEND" != npu ]] || target_transport="$NPU_RSYNC_SSH"
  (
    local status=0
    if (( MINDIE )); then
      copy_from_target "$target_path/gpu_samples.csv" "$dest/target/" || log 'WARN: MindIE NPU samples unavailable'
      exit 0
    fi
    copy_host_artifacts "$GPU_HOST" "$target_path/" "$dest/target/" "$target_transport" || status=1
    if [[ ! -s "$dest/target/target.log" ]]; then
      copy_from_target "$GPU_EXP_ROOT/logs/${run}.target.log" "$dest/target/target.log" || status=1
    fi
    exit "$status"
  ) &
  copies+=("$!")
  for index in "${!hosts[@]}"; do
    (( counts[index] )) || continue
    host="${hosts[index]}"
    local out="$dest/raw/node$((index + 1))" path="${roots[index]}"
    transport="$RSYNC_SSH"
    [[ "$index" != 3 ]] || transport="$NPU_RSYNC_SSH"
    (
      mkdir -p "$out" || exit 1
      local status=0
      copy_host_artifacts "$host" "$path/$run/edge/" "$out/" "$transport" || status=1
      copy_host_artifacts "$host" "$path/logs/${run}.edge.log" "$out/edge.log" "$transport" || status=1
      exit "$status"
    ) &
    copies+=("$!")
  done
  for pid in "${copies[@]}"; do
    wait "$pid" || failed=1
  done
  return "$failed"
}

collect_legacy_edge_metrics() {
  local dest="$1" f base ext node failed=0
  mkdir -p "$dest/edge" || return 1
  for node in node1 node2 node3 node4; do
    for f in "$dest/raw/$node"/edge_metrics*; do
      [[ -f "$f" ]] || continue
      base="${f##*/}"
      ext="${base##*.}"
      cp "$f" "$dest/edge/${base%.*}_${node}.${ext}" || failed=1
    done
  done
  return "$failed"
}

collect_round() {
  if (( WINDOW_MODE || FULL_MODE )); then
    collect_window_round "$@"
    return
  fi
  local run="$1" report="$2" failed=0
  local dest="$report/$run"
  local target_path="$GPU_EXP_ROOT/$run/target" artifact
  if (( NPU_CONTROLLER )); then
    collect_window_round "$@" || failed=1
    if (( ! MINDIE )) && energy_enabled; then
      "$LOCAL_PY" "$ROOT/scripts/monitor_gpu_power.py" --campaign-energy \
        "$dest/target/gpu_samples.csv" "$dest/target/scheduler_metrics.json" \
        --output "$dest/target/energy_metrics.json" || log "WARN: NPU energy unavailable for $run"
    fi
    collect_legacy_edge_metrics "$dest" || failed=1
    return "$failed"
  fi
  mkdir -p "$dest/target" "$dest/edge" "$dest/raw/"{node1,node2,node3} || return 1
  if (( MINDIE )); then
    if power_monitor_enabled || energy_enabled; then
      copy_from_target "$target_path/gpu_samples.csv" "$dest/target/" || log "WARN: MindIE NPU samples unavailable for $run"
    fi
  elif [[ "$TARGET_BACKEND" == npu ]]; then
    collect_once "NPU target artifacts for $run" timeout "$COLLECT_TIMEOUT" rsync -az -e "$NPU_RSYNC_SSH" \
      --include='/scheduler_metrics.json' --include='/idempotency_metrics.json' \
      --include='/worker_lifecycle.jsonl' --include='/target.log' --include='/gpu_samples.csv' \
      --exclude='*' \
      "$GPU_HOST:$target_path/" "$dest/target/" || failed=1
    for artifact in scheduler_metrics.json idempotency_metrics.json; do
      if [[ ! -s "$dest/target/$artifact" ]]; then
        log "WARN: missing NPU $artifact for $run at $GPU_HOST:$target_path/$artifact"
        failed=1
      fi
    done
  else
    for artifact in scheduler_metrics.json idempotency_metrics.json; do
      collect_once "$artifact for $run" copy_from_target "$target_path/$artifact" "$dest/target/" || failed=1
    done
    copy_from_target "$target_path/worker_lifecycle.jsonl" "$dest/target/" || true
    copy_from_target "$target_path/target.log" "$dest/target/target.log" 2>/dev/null || true
    copy_from_target "$target_path/energy_metrics.json" "$dest/target/" || true
    copy_from_target "$target_path/gpu_power.txt" "$dest/target/" || true
  fi
  if (( ! MINDIE )) && [[ ! -s "$dest/target/target.log" ]]; then
    collect_once "target.log for $run" copy_from_target "$GPU_EXP_ROOT/logs/${run}.target.log" "$dest/target/target.log" || failed=1
  fi
  if (( ! MINDIE )) && [[ "$TARGET_BACKEND" == npu ]] && energy_enabled; then
    "$LOCAL_PY" "$ROOT/scripts/monitor_gpu_power.py" --campaign-energy \
      "$dest/target/gpu_samples.csv" "$dest/target/scheduler_metrics.json" \
      --output "$dest/target/energy_metrics.json" || log "WARN: NPU energy unavailable for $run"
  fi
  (( ! N2_DRAFTS )) || collect_once node2 timeout "$COLLECT_TIMEOUT" rsync -az -e "$RSYNC_SSH" "$N2_HOST:$N2_EXP_ROOT/$run/edge/" "$dest/raw/node2/" || failed=1
  (( ! N3_DRAFTS )) || collect_once node3 timeout "$COLLECT_TIMEOUT" rsync -az -e "$RSYNC_SSH" "$N3_HOST:$N3_EXP_ROOT/$run/edge/" "$dest/raw/node3/" || failed=1
  (( ! N2_DRAFTS )) || collect_once node2/edge.log timeout "$COLLECT_TIMEOUT" scp "${SSH_OPTS[@]}" "$N2_HOST:$N2_EXP_ROOT/logs/${run}.edge.log" "$dest/raw/node2/edge.log" || failed=1
  (( ! N3_DRAFTS )) || collect_once node3/edge.log timeout "$COLLECT_TIMEOUT" scp "${SSH_OPTS[@]}" "$N3_HOST:$N3_EXP_ROOT/logs/${run}.edge.log" "$dest/raw/node3/edge.log" || failed=1
  (( ! N1_DRAFTS )) || collect_once node1 rsync -az "$N1_EXP_ROOT/$run/edge/" "$dest/raw/node1/" || failed=1
  (( ! N1_DRAFTS )) || collect_once node1/edge.log cp "$N1_EXP_ROOT/logs/${run}.edge.log" "$dest/raw/node1/edge.log" || failed=1
  if [[ "$N4_DRAFTS" != 0 ]]; then
    mkdir -p "$dest/raw/node4" || return 1
    collect_once node4 timeout "$COLLECT_TIMEOUT" rsync -az -e "$NPU_RSYNC_SSH" "$N4_HOST:$N4_EXP_ROOT/$run/edge/" "$dest/raw/node4/" || failed=1
    collect_once node4/edge.log timeout "$COLLECT_TIMEOUT" rsync -az -e "$NPU_RSYNC_SSH" \
      "$N4_HOST:$N4_EXP_ROOT/logs/${run}.edge.log" "$dest/raw/node4/edge.log" || failed=1
  fi
  if [[ "${FINAL_METRICS:-0}" == 1 ]] && (( ! MINDIE )); then
    local transport="$RSYNC_SSH"
    [[ "$TARGET_BACKEND" != npu ]] || transport="$NPU_RSYNC_SSH"
    collect_once 'final target telemetry' timeout "$COLLECT_TIMEOUT" rsync -az -e "$transport" \
      --include='/final_trace/' --include='/final_trace/**' --include='/*.csv' --exclude='*' \
      "$GPU_HOST:$target_path/" "$dest/target/" || failed=1
  fi
  collect_legacy_edge_metrics "$dest" || failed=1
  return "$failed"
}

start_gpu_power_txt() {
  local run="$1" filename=gpu_power.txt
  [[ "$TARGET_BACKEND" != npu ]] || filename=gpu_samples.csv
  POWER_TXT_STATE="$GPU_EXP_ROOT/$run/gpu_power.job.json"
  local out="$GPU_EXP_ROOT/$run/target/$filename"
  local logfile="$GPU_EXP_ROOT/logs/${run}.gpu_power.log"
  launch_job "$GPU_HOST" "$GPU_PY" "$GPU_REPO" "$POWER_TXT_STATE" "$logfile" \
    "$GPU_PY" "$GPU_REPO/scripts/monitor_gpu_power.py" \
    -o "$out" --backend "$TARGET_BACKEND" --gpus "$TARGET_GPU" \
    --interval-ms "$POWER_TXT_INTERVAL_MS" --print-every-s 0 \
    --duration "$((FULL_MODE ? 0 : ROUND_TIMEOUT + 300))" || return 1
}

run_round() {
  local run="$1" gamma="$2" budget="$3" case_name="$4" rate="$5" idle="$6" online="$7" slot="${8:-0}" residency_budget="${9:-2048}"
  PORT=$((PORT_BASE + slot * 2))
  TUNNEL_PORT=$((TUNNEL_BASE + slot * 2))
  N2_TUNNEL_PORT="$TUNNEL_PORT"
  N3_TUNNEL_PORT="$TUNNEL_PORT"
  local n3_url="http://127.0.0.1:$N3_TUNNEL_PORT" relay_jump="" n2_jump="" n2_target="$GPU_HOST"
  if (( NODE4_TARGET && ! NPU_CONTROLLER )); then
    N2_TUNNEL_PORT="$PORT"
    n3_url="http://$N1_RELAY_IP:$TUNNEL_PORT"
    N4_TARGET_URL="${N4_TARGET_URL:-http://127.0.0.1:$PORT}"
    relay_jump="$NPU_PROXY_JUMP"
    n2_jump=none
    n2_target="$N2_NPU_HOST"
  fi
  CURRENT_RUN="$run"
  TARGET_STATE=""
  ROUND_FAILURE_REASON=preflight_failed
  log "=== $run target_gamma=$gamma node_gammas=$N1_GAMMA/$N2_GAMMA/$N3_GAMMA/$N4_GAMMA budget=$budget residency=$residency_budget case=$case_name rate=$rate idle=$idle online=$online port=$PORT tunnel=$TUNNEL_PORT ==="
  mkdir -p "$REPORT_ROOT/$RUN_TAG/$run" || return 1
  if [[ -n "$GAMMA_RUNTIME_JSON" ]]; then
    printf '%s\n' "$GAMMA_RUNTIME_JSON" >"$REPORT_ROOT/$RUN_TAG/$run/gamma_assignment.json" || return 1
  fi
  check_edge_cpu 2>&1 | tee "$REPORT_ROOT/$RUN_TAG/$run/cpu_preflight.txt" || return 1
  (( MINDIE )) || check_target_gpu || return 1
  ensure_round_ports_free || return 1
  ROUND_FAILURE_REASON=target_start_or_readiness_failed
  if [[ "$TARGET_BACKEND" != npu ]]; then
    start_gpu_power_txt "$run" || return 1
  elif power_monitor_enabled || energy_enabled; then
    start_gpu_power_txt "$run" || log 'WARN: NPU utilization and power sampling unavailable'
  fi
  # Check BEFORE model allocation. A conflict belongs to someone else (or an
  # older runner); report it, never kill an arbitrary port owner.
  local n1_url="http://127.0.0.1:$TUNNEL_PORT" n2_url="http://127.0.0.1:$PORT" n4_url="${N4_TARGET_URL:-http://127.0.0.1:$PORT}"
  local health_url="$n1_url"
  if (( DIRECT_TARGET )); then
    n1_url="http://${TARGET_DIRECT_HOST}:$PORT"
    n2_url="$n1_url"
    n3_url="$n1_url"
    n4_url="$n1_url"
    health_url="$n1_url"
  fi
  if (( DIRECT_TARGET )); then
    log "direct target mode: ${TARGET_DIRECT_HOST}:$PORT"
  elif (( NPU_CONTROLLER )); then
    n2_url="http://10.66.0.3:$RELAY_PORT"
    n3_url="http://10.66.0.3:$RELAY_PORT"
    health_url="http://127.0.0.1:$PORT"
    if [[ "$MANUAL_TUNNEL" != 1 ]]; then
      (( ! N1_DRAFTS && ! N2_DRAFTS && ! N3_DRAFTS )) || start_reverse_guard "$N1_HOST" node1 "$run" || return 1
      (( ! N1_DRAFTS && ! N2_DRAFTS && ! N3_DRAFTS )) || start_relay "$run" "$RELAY_PORT" || return 1
    fi
  else
    if [[ "$MANUAL_TUNNEL" != 1 ]]; then
      start_guard local "$N1_PY" "$ROOT" "$N1_EXP_ROOT/$run/tunnel.job.json" "$N1_EXP_ROOT/logs/${run}.tunnel.log" "$TUNNEL_PORT" "$GPU_HOST" "$RELAY_BIND" "$relay_jump" || return 1
    fi
    if [[ "$TARGET_ON_N2" != 1 ]]; then
      if [[ "$MANUAL_TUNNEL" != 1 ]]; then
        start_guard "$N2_HOST" "$N2_PY" "$N2_REPO" "$N2_EXP_ROOT/$run/tunnel.job.json" "$N2_EXP_ROOT/logs/${run}.tunnel.log" "$N2_TUNNEL_PORT" "$n2_target" 127.0.0.1 "$n2_jump" || return 1
      fi
      n2_url="http://127.0.0.1:$N2_TUNNEL_PORT"
      if [[ "$MANUAL_TUNNEL" != 1 ]] && (( ! NODE4_TARGET )); then
        start_guard "$N3_HOST" "$N3_PY" "$N3_REPO" "$N3_EXP_ROOT/$run/tunnel.job.json" "$N3_EXP_ROOT/logs/${run}.tunnel.log" "$N3_TUNNEL_PORT" || return 1
      fi
    fi
  fi
  if (( MINDIE )); then
    if [[ -n "$MINDIE_URL" ]]; then
      n1_url="$MINDIE_URL" n2_url="$MINDIE_URL" n3_url="$MINDIE_URL" n4_url="$MINDIE_URL"
    fi
    # A tunnel job can be registered before SSH starts listening. These HTTP
    # probes only check connectivity; actual generation is checked by warm-up.
    local deadline=$((SECONDS + TUNNEL_TIMEOUT))
    local probe=(curl --noproxy '*' -sS -m 3 -o /dev/null)
    until { (( ! N1_DRAFTS )) || remote_command "$N1_HOST" "${probe[@]}" "${n1_url%/}/"; } &&
          { (( ! N2_DRAFTS )) || remote_command "$N2_HOST" "${probe[@]}" "${n2_url%/}/"; } &&
          { (( ! N3_DRAFTS )) || remote_command "$N3_HOST" "${probe[@]}" "${n3_url%/}/"; } &&
          { (( ! N4_DRAFTS )) || remote_command "$N4_HOST" "${probe[@]}" "${n4_url%/}/"; }; do
      if (( SECONDS >= deadline )); then
        log 'MindIE service is unreachable from an active edge'
        return 1
      fi
      sleep 2
    done
  else
    start_target "$run" "$gamma" "$budget" "$case_name" "$rate" "$idle" "$online" "$residency_budget" || return 1
    local startup_timeout="$TUNNEL_TIMEOUT" target_status
    local deadline=$((SECONDS + startup_timeout))
    until curl --noproxy '*' -sf -m 3 "$health_url/health" >/dev/null &&
          {
            { (( ! NPU_CONTROLLER || ! N1_DRAFTS )) || remote_command "$N1_HOST" curl --noproxy '*' -sf -m 3 "$n1_url/health" >/dev/null; } &&
            { (( NPU_CONTROLLER && ! N2_DRAFTS )) || remote_command "$N2_HOST" curl --noproxy '*' -sf -m 3 "$n2_url/health" >/dev/null; } &&
            { (( NPU_CONTROLLER && ! N3_DRAFTS )) || remote_command "$N3_HOST" curl --noproxy '*' -sf -m 3 "$n3_url/health" >/dev/null; } &&
            { (( ! N4_DRAFTS )) || remote_command "$N4_HOST" curl --noproxy '*' -sf -m 3 "$n4_url/health" >/dev/null; }
          }; do
      if (( SECONDS >= deadline )); then
        log "target HTTP or tunnel readiness failed within ${startup_timeout}s"
        if (( NPU_CONTROLLER )); then
          for logfile in "$GPU_EXP_ROOT/logs/$run".*.reverse.log; do
            [[ ! -f "$logfile" ]] || tail -n 30 "$logfile"
          done
        else
          tail -n 60 "$N1_EXP_ROOT/logs/${run}.tunnel.log" || true
        fi
        return 1
      fi
      if target_status=$(job_status "$GPU_HOST" "$GPU_PY" "$GPU_REPO" "$TARGET_STATE") && [[ "$target_status" != running ]]; then
        log "target exited before readiness: $target_status"
        return 1
      fi
      sleep 2
    done
    deadline=$((SECONDS + READY_TIMEOUT))
    local health_payload worker_status
    while :; do
      if ! health_payload=$(curl --noproxy '*' -sf -m 3 "$health_url/health"); then
        worker_status=unknown
      else
        worker_status=$("$LOCAL_PY" -c 'import json,sys; print(json.load(sys.stdin).get("status", "unknown"))' \
          <<< "$health_payload") || worker_status=unknown
      fi
      [[ "$worker_status" != ok ]] || break
      if [[ "$worker_status" == failed || "$worker_status" == draining ]] || (( SECONDS >= deadline )); then
        log "target worker failed readiness: $worker_status"
        return 1
      fi
      sleep 2
    done
  fi
  ROUND_FAILURE_REASON=edge_launch_failed
  (( ! N2_DRAFTS )) || start_edge "$N2_HOST" "$N2_PY" "$N2_REPO" "$N2_EXP_ROOT" "$N2_DRAFT_MODEL" "$N2_DATA_PATH" "$n2_url" "$N2_ARRIVAL_SEED" "$N2_DRAFTS" "$N2_REQUESTS" "$run" "$N2_GAMMA" "$budget" "$case_name" "$N2_ARRIVAL_RATE" node2 || return 1
  (( ! N3_DRAFTS )) || start_edge "$N3_HOST" "$N3_PY" "$N3_REPO" "$N3_EXP_ROOT" "$N3_DRAFT_MODEL" "$N3_DATA_PATH" "$n3_url" "$N3_ARRIVAL_SEED" "$N3_DRAFTS" "$N3_REQUESTS" "$run" "$N3_GAMMA" "$budget" "$case_name" "$N3_ARRIVAL_RATE" node3 || return 1
  (( ! N1_DRAFTS )) || start_edge "$N1_HOST" "$N1_PY" "$N1_REPO" "$N1_EXP_ROOT" "$N1_DRAFT_MODEL" "$N1_DATA_PATH" "$n1_url" "$N1_ARRIVAL_SEED" "$N1_DRAFTS" "$N1_REQUESTS" "$run" "$N1_GAMMA" "$budget" "$case_name" "$N1_ARRIVAL_RATE" node1 || return 1
  if [[ "$N4_DRAFTS" != 0 ]]; then
    EDGE_TARGET_MODEL="$N4_TARGET_MODEL" start_edge "$N4_HOST" "$N4_PY" "$N4_REPO" "$N4_EXP_ROOT" "$N4_DRAFT_MODEL" "$N4_DATA_PATH" "$n4_url" "$N4_ARRIVAL_SEED" "$N4_DRAFTS" "$N4_REQUESTS" "$run" "$N4_GAMMA" "$budget" "$case_name" "$N4_ARRIVAL_RATE" node4 || return 1
  fi

  if [[ "${FINAL_METRICS:-0}" == 1 ]]; then
    local gate_status=0
    release_measurement "$run" || gate_status=$?
    if (( gate_status != 0 )); then
      (( gate_status != 124 )) || ROUND_FAILURE_REASON=max_round_reached
      if (( ${WINDOW_MODE:-0} || ${FULL_MODE:-0} )); then
        printf '%s\n' "$ROUND_FAILURE_REASON" >"$REPORT_ROOT/$RUN_TAG/$run/round_failure"
      fi
      return 1
    fi
  fi
  local wait_status=0 failure=""
  wait_edges "$run" || wait_status=$?
  case "$wait_status" in
    2) failure=target_exited ;;
    1) failure=edge_failed ;;
  esac
  stop_round || failure="${failure:-cleanup_failed}"
  if (( ! WINDOW_MODE )) && ! collect_power_round "$run" "$REPORT_ROOT/$RUN_TAG"; then
    log "WARN: power collection failed for $run"
  fi
  if ! collect_round "$run" "$REPORT_ROOT/$RUN_TAG"; then
    log "WARN: collect failed for $run"
    failure="${failure:-collection_failed}"
  fi
  if [[ -n "$failure" ]]; then
    printf '%s\n' "$failure" >"$REPORT_ROOT/$RUN_TAG/$run/round_failure"
    log "WARN: $run failed ($failure)"
    (( WINDOW_MODE || FULL_MODE )) || return 1
  fi
  if [[ "${FINAL_METRICS:-0}" == 1 ]]; then
    local report_status=0
    ROUND_FAILURE_REASON=window_acceptance_failed
    "$LOCAL_PY" "$ROOT/scripts/zjh_ab/final_report.py" collect "$REPORT_ROOT/$RUN_TAG/$run" \
      --spec "$FINAL_SPEC" --workload "$WORKLOAD_MANIFEST" || report_status=$?
    if (( FULL_MODE )); then
      "$LOCAL_PY" "$ROOT/scripts/zjh_ab/accept.py" "$REPORT_ROOT/$RUN_TAG/$run" --full || report_status=$?
    elif (( WINDOW_MODE )); then
      "$LOCAL_PY" "$ROOT/scripts/zjh_ab/accept.py" "$REPORT_ROOT/$RUN_TAG/$run" --window \
        --duration-s "$DURATION_S" --warmup-s "$WARMUP_S" --expected-requests 0 || report_status=$?
      [[ -z "$failure" ]] || report_status=1
    fi
    return "$report_status"
  fi
  log "=== $run collected; request completion requires acceptance report ==="
}

cd "$ROOT"
[[ "$RUN_TAG" =~ ^[A-Za-z0-9_.-]+$ && "$RUN_TAG" != . && "$RUN_TAG" != .. ]] || { log "invalid RUN_TAG"; exit 2; }
RUNALL_STATE_ROOT="${RUNALL_STATE_ROOT:-$ROOT/runtime/runall}"
mkdir -p "$RUNALL_STATE_ROOT"
exec 9>"$RUNALL_STATE_ROOT/controller.lock"
flock -n 9 || { log "another runall is active; stop it with scripts/zjh_ab/stop_runall.sh"; exit 1; }
STATE_DIR="$RUNALL_STATE_ROOT/$RUN_TAG"
mkdir "$STATE_DIR" || { log "RUN_TAG already exists; choose a new tag"; exit 1; }
printf 'LOCAL_PY=%q\nSSH_CONTROL_DIR=%q\n' "$LOCAL_PY" "$SSH_CONTROL_DIR" >"$STATE_DIR/config.env"
if (( NODE4_TARGET )); then
  printf 'N4_HOST=%q\nNPU_PROXY_JUMP=%q\n' "$N4_HOST" "$NPU_PROXY_JUMP" >>"$STATE_DIR/config.env"
fi
"$LOCAL_PY" "$ROOT/scripts/zjh_ab/managed_job.py" register "$STATE_DIR/controller.json" --pid "$$"
printf '%s\n' "$RUN_TAG" >"$RUNALL_STATE_ROOT/latest"
trap runner_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if (( N1_DRAFTS )); then
  remote_command "$N1_HOST" test -x "$N1_PY" || { log "node1 Python missing: N1_PY=$N1_PY"; exit 1; }
fi
[[ -r "$ROOT/scripts/zjh_ab/params.env" ]] || { log 'missing local scripts/zjh_ab/params.env'; exit 1; }
workload="$(cd "$STATE_DIR" && pwd)/workload"
if [[ "${FINAL_METRICS:-0}" == 1 ]]; then
  workload_counts=("$N1_REQUESTS" "$N2_REQUESTS" "$N3_REQUESTS" "$N4_REQUESTS")
  if [[ "$DATASET_ASSIGNMENT" != shard ]]; then
    workload_counts=("$N1_DRAFTS" "$N2_DRAFTS" "$N3_DRAFTS" "$N4_DRAFTS")
  fi
  if (( WINDOW_MODE || FULL_MODE )) && [[ -n "${FASTSD_WINDOW_WORKLOAD:-}" ]]; then
    workload="$FASTSD_WINDOW_WORKLOAD"
  else
    "$LOCAL_PY" "$ROOT/scripts/zjh_ab/final_workload.py" "$DATASET_ASSIGNMENT" "$DATASET" "$DATASET_SOURCE" "$workload" \
      "$ARRIVAL_RATE" "$ARRIVAL_SEED" "${workload_counts[@]}" --placement-json "$DATASET_PLACEMENT_JSON"
  fi
  WORKLOAD_MANIFEST="$workload/all/$DATASET.jsonl"
  N1_DATA_PATH="$workload/node1"
  N2_DATA_PATH="runtime/final/$RUN_TAG/node2"
  N3_DATA_PATH="runtime/final/$RUN_TAG/node3"
  N4_DATA_PATH="$N4_REPO/runtime/final/$RUN_TAG/node4"
  if (( N1_DRAFTS )) && [[ "$N1_HOST" != local ]]; then
    N1_DATA_PATH="$N1_REPO/runtime/final/$RUN_TAG/node1"
    remote_command "$N1_HOST" mkdir -p "$N1_DATA_PATH"
    retry rsync -az -e "$RSYNC_SSH" "$workload/node1/" "$N1_HOST:$N1_DATA_PATH/"
  fi
  if (( N2_DRAFTS )); then
    remote_command "$N2_HOST" mkdir -p "$N2_REPO/$N2_DATA_PATH"
    retry rsync -az -e "$RSYNC_SSH" "$workload/node2/" "$N2_HOST:$N2_REPO/$N2_DATA_PATH/"
  fi
  if (( N3_DRAFTS )); then
    remote_command "$N3_HOST" mkdir -p "$N3_REPO/$N3_DATA_PATH"
    retry rsync -az -e "$RSYNC_SSH" "$workload/node3/" "$N3_HOST:$N3_REPO/$N3_DATA_PATH/"
  fi
  if [[ "$N4_HOST" == local ]]; then
    N4_DATA_PATH="$workload/node4"
  elif (( N4_DRAFTS )); then
    remote_command "$N4_HOST" mkdir -p "$N4_DATA_PATH"
    retry rsync -az -e "$NPU_RSYNC_SSH" "$workload/node4/" "$N4_HOST:$N4_DATA_PATH/"
  fi
else
shard_counts=("$N1_REQUESTS" "$N2_REQUESTS" "$N3_REQUESTS")
if [[ "$N4_DRAFTS" != 0 ]]; then
  shard_counts+=("$N4_REQUESTS")
fi
if [[ "$DATASET_ASSIGNMENT" == replicate ]]; then
  for (( i=1; i<=${#shard_counts[@]}; i++ )); do
    mkdir -p "$workload/node$i"
    cp -- "$DATASET_SOURCE" "$workload/node$i/humaneval.jsonl"
  done
else
  "$LOCAL_PY" "$ROOT/scripts/zjh_ab/shard_humaneval.py" "$DATASET_SOURCE" "$workload" "${shard_counts[@]}"
fi
N1_DATA_PATH="$workload/node1"
N2_DATA_PATH="runtime/humaneval/$RUN_TAG/node2"
N3_DATA_PATH="runtime/humaneval/$RUN_TAG/node3"
if (( N1_DRAFTS )) && [[ "$N1_HOST" != local ]]; then
  N1_DATA_PATH="$N1_REPO/runtime/humaneval/$RUN_TAG/node1"
  remote_command "$N1_HOST" mkdir -p "$N1_DATA_PATH"
  retry rsync -az -e "$RSYNC_SSH" "$workload/node1/" "$N1_HOST:$N1_DATA_PATH/"
fi
remote_command "$N2_HOST" mkdir -p "$N2_REPO/$N2_DATA_PATH"
remote_command "$N3_HOST" mkdir -p "$N3_REPO/$N3_DATA_PATH"
retry rsync -az -e "$RSYNC_SSH" "$workload/node2/humaneval.jsonl" "$N2_HOST:$N2_REPO/$N2_DATA_PATH/"
retry rsync -az -e "$RSYNC_SSH" "$workload/node3/humaneval.jsonl" "$N3_HOST:$N3_REPO/$N3_DATA_PATH/"
ssh_n2 "test -x '$N2_PY' && test -f '$N2_REPO/$N2_DATA_PATH/humaneval.jsonl'" || { log "node2 SSH/Python/dataset preflight failed"; exit 1; }
ssh_n3 "test -x '$N3_PY' && test -f '$N3_REPO/$N3_DATA_PATH/humaneval.jsonl'" || { log "node3 SSH/Python/dataset preflight failed"; exit 1; }
if [[ "$N4_HOST" == local ]]; then
  N4_DATA_PATH="$workload/node4"
elif [[ "$N4_DRAFTS" != 0 ]]; then
  N4_DATA_PATH="${N4_DATA_PATH:-runtime/humaneval/$RUN_TAG/node4}"
  [[ "$N4_DATA_PATH" == /* ]] || N4_DATA_PATH="$N4_REPO/$N4_DATA_PATH"
  remote_command "$N4_HOST" mkdir -p "$N4_DATA_PATH"
  retry rsync -az -e "$NPU_RSYNC_SSH" "$workload/node4/humaneval.jsonl" "$N4_HOST:$N4_DATA_PATH/"
  remote_command "$N4_HOST" test -x "$N4_PY" && remote_command "$N4_HOST" test -f "$N4_DATA_PATH/humaneval.jsonl" \
    || { log "node4 SSH/Python/dataset preflight failed"; exit 1; }
fi
fi
log "topology: target=$GPU_HOST device_index=$TARGET_GPU instances=$TOTAL_DRAFTS split=$INSTANCE_SPLIT threads=$EDGE_THREADS requests=$REQUEST_SPLIT verify=$VERIFY_METHOD"
log "stop command: bash scripts/zjh_ab/stop_runall.sh $RUN_TAG"
check_sshd_capacity || exit 1
REPORT="$REPORT_ROOT/$RUN_TAG"
if [[ "$RUNALL_SUITE" == fastsd_abba || "$RUNALL_SUITE" == final ]]; then
  mkdir -p "$REPORT_ROOT"
  mkdir "$REPORT" || { log 'report already exists; choose a new RUN_TAG'; exit 1; }
  print_run_plan >"$REPORT/run_plan.txt"
  write_runtime_manifest >"$REPORT/runtime.sha256"
fi
sync_all
CURRENT_RUN="startup"
cleanup_tunnels || { log "startup tunnel cleanup failed; refusing to start rounds"; exit 1; }
remote_command "$GPU_HOST" test -x "$GPU_PY" || { log "target Python missing: $GPU_PY"; exit 1; }
remote_command "$GPU_HOST" test -r "$GPU_REPO/scripts/zjh_ab/params.env"
(( ! N1_DRAFTS )) || remote_command "$N1_HOST" test -r "$N1_REPO/scripts/zjh_ab/params.env"
(( ! N2_DRAFTS )) || remote_command "$N2_HOST" test -r "$N2_REPO/scripts/zjh_ab/params.env"
(( ! N3_DRAFTS )) || remote_command "$N3_HOST" test -r "$N3_REPO/scripts/zjh_ab/params.env"
check_output_dirs || exit 1
[[ "$SYNC_ONLY" == 1 ]] && { log "SYNC_ONLY=1; sync complete"; exit 0; }

mkdir -p "$REPORT"
if [[ "$RUNALL_SUITE" != fastsd_abba ]]; then
  print_run_plan >"$REPORT/run_plan.txt"
fi

round_failures=0
conditions=()
for slot in "${!ROUNDS[@]}"; do
  if [[ "$RUNALL_SUITE" == fastsd_abba || "$RUNALL_SUITE" == final ]] && ! sha256sum --check --quiet "$REPORT/runtime.sha256"; then
    log "local runtime changed during the campaign; refusing to start another round"
    round_failures=$((round_failures + 1))
    break
  fi
  read -r label serve_mode prefetch <<< "${ROUNDS[$slot]}"
  run="${RUN_TAG}_${label}"
  conditions+=("$REPORT/$run")
  KV_PREFETCH_IMPLEMENTATION="${KV_PREFETCH_IMPLEMENTATION:-h1}" run_round "$run" "$TARGET_GAMMA" "$RUN_BUDGET" \
    "$serve_mode" "${KV_PREFETCH_RATE_MB_S:-0}" "${KV_PREFETCH_IDLE_RATE_MB_S:-0}" "${KV_PREFETCH_ONLINE_FRACTION:-1.0}" "$slot" "$RUN_KV_BUDGET_MB" || {
      log "forcing cleanup after failed round: $run"
      mkdir -p "$REPORT/$run"
      [[ -f "$REPORT/$run/round_failure" ]] || printf '%s\n' "${ROUND_FAILURE_REASON:-round_failed}" >"$REPORT/$run/round_failure"
      round_failures=$((round_failures + 1))
      if (( ${WINDOW_MODE:-0} || ${FULL_MODE:-0} )); then
        if [[ ! -f "$REPORT/$run/window_summary.json" ]]; then
          stop_round || true
          collect_round "$run" "$REPORT" || true
        fi
        continue
      fi
      if ! stop_round; then
        cleanup_jobs || true
        if { (( ${MINDIE:-0} )) && [[ ! -d "$REPORT/$run/raw" ]]; } ||
           [[ -n "${TARGET_STATE:-}" && ! -f "$REPORT/$run/target/target.log" ]]; then
          collect_round "$run" "$REPORT" || true
        fi
        log "could not verify cleanup; stopping remaining rounds"
        break
      fi
      if { (( ${MINDIE:-0} )) && [[ ! -d "$REPORT/$run/raw" ]]; } ||
         [[ -n "${TARGET_STATE:-}" && ! -f "$REPORT/$run/target/target.log" ]]; then
        collect_round "$run" "$REPORT" || true
      fi
    }
done
if [[ "$RUNALL_SUITE" == fastsd_abba ]] && ! sha256sum --check --quiet "$REPORT/runtime.sha256"; then
  log 'local runtime does not match the campaign manifest'
  round_failures=$((round_failures + 1))
fi
if [[ "${FINAL_METRICS:-0}" == 1 ]]; then
  for condition in "${conditions[@]}"; do
    if [[ ! -e "$condition/csv/runs.csv" ]] || { (( ${WINDOW_MODE:-0} || ${FULL_MODE:-0} )) && [[ ! -e "$condition/window_summary.json" ]]; }; then
      "$LOCAL_PY" "$ROOT/scripts/zjh_ab/final_report.py" collect "$condition" \
        --spec "$FINAL_SPEC" --workload "$WORKLOAD_MANIFEST" || true
    fi
  done
  (( round_failures == 0 ))
  exit $?
fi
accept_args=(--expected-requests "$TOTAL_REQUESTS" --expected-attention-backend "$TARGET_ATTENTION_BACKEND"
  --json-output "$REPORT/report.json")
report_status=0
"$LOCAL_PY" "$ROOT/scripts/zjh_ab/accept.py" "${conditions[@]}" "${accept_args[@]}" \
  2>&1 | tee "$REPORT/report.txt" || report_status=$?
if (( round_failures > 0 || report_status != 0 )); then
  log "$REPORT_TITLE RUN FAILED: rounds=$round_failures report_status=$report_status; $REPORT"
  exit 1
fi
log "$REPORT_TITLE DONE: $REPORT"
