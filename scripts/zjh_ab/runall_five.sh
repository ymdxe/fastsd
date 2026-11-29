#!/usr/bin/env bash
# FastSD/prefetch experiment runner.
#
# Run this on node1 CPU after copying the repository there:
#   cd /home/zhangh/workspace/new_new_fastsd
#   bash scripts/zjh_ab/runall_humaneval_128.sh
#
# The runner runs on node1 CPU and syncs runtime files to the target and edges.
# A persistent supervisor owns each target, edge and tunnel process tree.
# A dropped control connection therefore does not kill the remote jobs.  The
# tunnel guard uses ordinary ssh keepalives and reconnects without autossh.
# Existing result directories are never removed; use a fresh RUN_TAG for
# each campaign.
set -euo pipefail

SCRIPT_SOURCE="${BASH_SOURCE[0]:-$PWD/scripts/zjh_ab/runall_five.sh}"
ROOT="$(cd "$(dirname "$SCRIPT_SOURCE")/../.." && pwd)"

N4_DRAFTS="${N4_DRAFTS:-0}"
N4_REQUESTS="${N4_REQUESTS:-0}"
N4_HOST="${N4_HOST:-npu}"
N4_REPO="${N4_REPO:-/home/zhangh/workspace/code}"
N4_PY="${N4_PY:-/home/zhangh/venvs/fastsd_npu/bin/python}"
N4_EXP_ROOT="${N4_EXP_ROOT:-$N4_REPO/runtime/node4}"
NPU_TARGET_DEVICE="${NPU_TARGET_DEVICE:-npu:0}"
NPU_SYNC_RUNTIME="${NPU_SYNC_RUNTIME:-1}"
NPU_PROXY_JUMP="${NPU_PROXY_JUMP:-${N2_HOST:-}}"
N2_NPU_HOST="${N2_NPU_HOST:-$N4_HOST}"
N1_RELAY_IP="${N1_RELAY_IP:-202.199.13.149}"
RELAY_BIND=127.0.0.1
if [[ "$N4_DRAFTS" != 0 ]]; then
  GPU_HOST="$N4_HOST" GPU_REPO="$N4_REPO" GPU_PY="$N4_PY"
  TARGET_ON_N2=0
  RELAY_BIND=0.0.0.0
  TARGET_BACKEND="${TARGET_BACKEND:-npu}"
fi
TARGET_BACKEND="${TARGET_BACKEND:-cuda}"
TARGET_ATTENTION_BACKEND="${TARGET_ATTENTION_BACKEND:-sdpa_per_sequence}"
GPU_HOST="${GPU_HOST:?set GPU_HOST, e.g. zhangh@node1.sanzo.top}"
N2_HOST="${N2_HOST:?set N2_HOST, e.g. zhangh@node2.sanzo.top}"
N3_HOST="${N3_HOST:?set N3_HOST, e.g. zhangh@10.66.0.2}"
GPU_REPO="${GPU_REPO:?set GPU_REPO, e.g. /home/zhangh/new_new_fastsd}"
N2_REPO="${N2_REPO:?set N2_REPO, e.g. /home/hdd/zhangh/workspace/new_new_fastsd}"
N3_REPO="${N3_REPO:?set N3_REPO, e.g. /home/zhangh/workspace/new_new_fastsd}"
N2_PY="${N2_PY:-/home/hdd/zhangh/envs/new_fastsd/bin/python}"
N3_PY="${N3_PY:-/home/zhangh/envs/fastsd_cpu/bin/python}"
N1_PY="${N1_PY:-/home/zhangh/venvs/fastsd_cpu/bin/python}"
LOCAL_PY="${LOCAL_PY:-/home/zhangh/venvs/fastsd_cpu/bin/python}"
GPU_PY="${GPU_PY:-/home/hdd/zhangh/envs/new_fastsd/bin/python}"
TARGET_TP_GPUS="${TARGET_TP_GPUS:-${TARGET_GPU:?set TARGET_GPU explicitly}}"
TARGET_GPU="$TARGET_TP_GPUS"
TARGET_ON_N2="${TARGET_ON_N2:?set TARGET_ON_N2=0 or 1}"
TARGET_MIN_FREE_MB="${TARGET_MIN_FREE_MB:-20000}"
COLLECT_RETRIES="${COLLECT_RETRIES:-5}"
COLLECT_RETRY_DELAY="${COLLECT_RETRY_DELAY:-2}"
PORT_BASE="${PORT_BASE:-40003}"
PORT="${PORT:-$PORT_BASE}"
TUNNEL_BASE="${TUNNEL_BASE:-40004}"
TUNNEL_PORT="${TUNNEL_PORT:-$TUNNEL_BASE}"
N2_TUNNEL_PORT="${N2_TUNNEL_PORT:-$TUNNEL_BASE}"
N3_TUNNEL_PORT="${N3_TUNNEL_PORT:-$TUNNEL_BASE}"
if [[ "$N4_DRAFTS" != 0 ]]; then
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
HUMANEVAL_SOURCE="${HUMANEVAL_SOURCE:-$ROOT/data/humaneval.jsonl}"
TOTAL_DRAFTS="${TOTAL_DRAFTS:-128}"
N1_DRAFTS="${N1_DRAFTS:-24}"
N2_DRAFTS="${N2_DRAFTS:-24}"
N3_DRAFTS="${N3_DRAFTS:-80}"
EDGE_THREADS="${EDGE_THREADS:-2}"
CPU_RESERVE_CORES="${CPU_RESERVE_CORES:-4}"
CPU_LOAD_WARN_ONLY="${CPU_LOAD_WARN_ONLY:-1}"
ARRIVAL_DISTRIBUTION="${ARRIVAL_DISTRIBUTION:-poisson}"
ARRIVAL_RATE="${ARRIVAL_RATE:-1.6}"
BATCH_SIZE="${BATCH_SIZE:-8}"
AR_ARRIVAL_RATE="${AR_ARRIVAL_RATE:-0.05}"
POWER_MONITOR="${POWER_MONITOR:-1}"
POWER_SAMPLE_INTERVAL_MS="${POWER_SAMPLE_INTERVAL_MS:-250}"
N1_REQUESTS="${N1_REQUESTS:-31}"
N2_REQUESTS="${N2_REQUESTS:-31}"
N3_REQUESTS="${N3_REQUESTS:-102}"
POWER_TXT_INTERVAL_MS="${POWER_TXT_INTERVAL_MS:-250}"
REPORT_ROOT="${REPORT_ROOT:-$NFS_ROOT/reports}"
READY_TIMEOUT="${READY_TIMEOUT:-1200}"
ROUND_TIMEOUT="${ROUND_TIMEOUT:-14400}"
AR_REQUEST_TIMEOUT_S="${AR_REQUEST_TIMEOUT_S:-$ROUND_TIMEOUT}"
STOP_TIMEOUT="${STOP_TIMEOUT:-180}"
TUNNEL_TIMEOUT="${TUNNEL_TIMEOUT:-45}"
GPU_RELEASE_TIMEOUT="${GPU_RELEASE_TIMEOUT:-30}"
PORT_RELEASE_TIMEOUT="${PORT_RELEASE_TIMEOUT:-10}"
SSH_CHECK_SSHD="${SSH_CHECK_SSHD:-1}"
SSH_MIN_MAXSTARTUPS="${SSH_MIN_MAXSTARTUPS:-5}"
SSH_MIN_MAXSESSIONS="${SSH_MIN_MAXSESSIONS:-4}"
MANUAL_TUNNEL="${MANUAL_TUNNEL:-0}"
# Default name for this diagnostic campaign; callers may override RUN_TAG.
RUN_TAG="${RUN_TAG:-h1_pair_$(date +%Y%m%d_%H%M%S)}"
SYNC_ONLY="${SYNC_ONLY:-0}"
SKIP_SYNC="${SKIP_SYNC:-0}"
# Optional token budget override; both conditions use the same value.
TOKEN_BUDGET_OVERRIDE="${TOKEN_BUDGET_OVERRIDE:-}"
VERIFY_METHOD="${VERIFY_METHOD:-greedy}"
TOTAL_REQUESTS="${TOTAL_REQUESTS:-164}"
for setting in TOTAL_REQUESTS TOTAL_DRAFTS EDGE_THREADS N{1,2,3,4}_{DRAFTS,REQUESTS} CPU_RESERVE_CORES; do
  [[ "${!setting}" =~ ^(0|[1-9][0-9]{0,8})$ ]] || { printf '%s must be a nonnegative integer\n' "$setting" >&2; exit 2; }
done
if (( N1_DRAFTS < 1 || N2_DRAFTS < 1 || N3_DRAFTS < 1 || EDGE_THREADS < 1 ||
      N1_REQUESTS < 1 || N2_REQUESTS < 1 || N3_REQUESTS < 1 ||
      (N4_DRAFTS == 0) != (N4_REQUESTS == 0) )); then
  printf '%s\n' 'Active nodes require positive instance and request counts and EDGE_THREADS must be positive' >&2
  exit 2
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


SSH_CONTROL_DIR="${SSH_CONTROL_DIR:-$ROOT/runtime/ssh-control}"
export SSH_CONTROL_DIR
SSH_OPTS=(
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

log() { printf '%s %s\n' "$(date -Ins)" "$*" >&2; }

if [[ "$N4_DRAFTS" != 0 && -z "$NPU_PROXY_JUMP" ]]; then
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
[[ "$TARGET_ON_N2" == 0 || "$TARGET_ON_N2" == 1 ]] || { log "TARGET_ON_N2 must be 0 or 1"; exit 2; }
[[ "$TARGET_GPU" =~ ^[0-9]+$ ]] || { log "TP=1 requires one numeric physical GPU in TARGET_TP_GPUS or TARGET_GPU"; exit 2; }
case "$TARGET_BACKEND" in
  cuda) ;;
  npu) [[ "$NPU_TARGET_DEVICE" =~ ^npu:[0-9]+$ ]] || { log 'NPU_TARGET_DEVICE must be npu:<index>'; exit 2; } ;;
  *) log "unknown TARGET_BACKEND: $TARGET_BACKEND"; exit 2 ;;
esac
case "$TARGET_BACKEND:$TARGET_ATTENTION_BACKEND" in
  cuda:sdpa_per_sequence|cuda:flash_attn_varlen|npu:sdpa_per_sequence|npu:npu_fused_varlen) ;;
  *) log "unsupported target attention configuration: $TARGET_BACKEND/$TARGET_ATTENTION_BACKEND"; exit 2 ;;
esac
budget_for() {
  local default="$1"
  printf '%s\n' "${TOKEN_BUDGET_OVERRIDE:-$default}"
}

RUNALL_SUITE="${RUNALL_SUITE:-five}"
case "$RUNALL_SUITE" in
  five)
    REPORT_TITLE=FOUR-CONDITION
    ROUNDS=(
      'ar ar disabled'
      'standard_sd sd-cpu disabled'
      'fastsd fastsd h1'
      'fastsd_no_prefetch fastsd-noprefetch disabled'
    )
    ;;
  fastsd_abba)
    REPORT_TITLE=FASTSD-ABBA
    ROUNDS=(
      'fastsd_h1_A1 fastsd h1'
      'fastsd_no_prefetch_B1 fastsd-noprefetch disabled'
      'fastsd_no_prefetch_B2 fastsd-noprefetch disabled'
      'fastsd_h1_A2 fastsd h1'
    )
    ;;
  arrival|lambda)
    REPORT_TITLE="FASTSD-${RUNALL_SUITE^^}"
    ROUNDS=('fastsd_h1_A1 fastsd h1')
    ;;
  standard_sd_only)
    REPORT_TITLE=STANDARD-SD
    ROUNDS=('standard_sd sd-cpu disabled')
    ;;
  *) log "unknown RUNALL_SUITE: $RUNALL_SUITE"; exit 2 ;;
esac
N1_ARRIVAL_RATE="$ARRIVAL_RATE" N2_ARRIVAL_RATE="$ARRIVAL_RATE" N3_ARRIVAL_RATE="$ARRIVAL_RATE"
N1_ARRIVAL_SEED=1234 N2_ARRIVAL_SEED=5678 N3_ARRIVAL_SEED=6789
N4_ARRIVAL_RATE="$ARRIVAL_RATE" N4_ARRIVAL_SEED=7900
if [[ "$RUNALL_SUITE" == arrival || "$RUNALL_SUITE" == lambda ]]; then
  ARRIVAL_SEED="${ARRIVAL_SEED:-1234}"
  [[ "$ARRIVAL_SEED" =~ ^[0-9]{1,12}$ ]] || { log 'ARRIVAL_SEED must be a nonnegative integer'; exit 2; }
  N1_ARRIVAL_SEED=$((10#$ARRIVAL_SEED))
  N2_ARRIVAL_SEED=$((N1_ARRIVAL_SEED + 4444))
  N3_ARRIVAL_SEED=$((N1_ARRIVAL_SEED + 5555))
  N4_ARRIVAL_SEED=$((N1_ARRIVAL_SEED + 6666))
  read -r N1_ARRIVAL_RATE N2_ARRIVAL_RATE N3_ARRIVAL_RATE N4_ARRIVAL_RATE < <(
    LC_ALL=C awk -v rate="$ARRIVAL_RATE" -v total="$TOTAL_REQUESTS" \
      -v first="$N1_REQUESTS" -v second="$N2_REQUESTS" -v third="$N3_REQUESTS" -v fourth="$N4_REQUESTS" \
      'BEGIN {printf "%.17g %.17g %.17g %.17g\n", rate*first/total, rate*second/total, rate*third/total, rate*fourth/total}'
  )
fi
RUN_GAMMA="${DIAG_GAMMA:-4}"
RUN_BUDGET="${DIAG_BUDGET:-$(budget_for 32)}"
RUN_KV_BUDGET_MB="${DIAG_KV_BUDGET_MB:-3600}"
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
  printf 'dataset=humaneval target=%s gpu=%s tp=1 kv_budget_mib=%s gamma=%s token_budget=%s target_backend=%s\n' \
    "$GPU_HOST" "$TARGET_GPU" "$RUN_KV_BUDGET_MB" "$RUN_GAMMA" "$RUN_BUDGET" "$TARGET_BACKEND"
  printf 'target_attention_backend=%s\n' "$TARGET_ATTENTION_BACKEND"
  printf 'instances=%s split=%s threads=%s requests=%s (total=%s)\n' \
    "$TOTAL_DRAFTS" "$INSTANCE_SPLIT" "$EDGE_THREADS" "$REQUEST_SPLIT" "$TOTAL_REQUESTS"
  if [[ "$N4_DRAFTS" != 0 ]]; then
    printf 'proxy_jump=%s relay_bind=%s\n' "$NPU_PROXY_JUMP" "$RELAY_BIND"
    printf 'node1_url=http://127.0.0.1:%s node2_url=http://127.0.0.1:%s node3_url=http://%s:%s node4_url=http://127.0.0.1:%s\n' \
      "$TUNNEL_BASE" "$PORT_BASE" "$N1_RELAY_IP" "$TUNNEL_BASE" "$PORT_BASE"
  fi
  if [[ "$TARGET_BACKEND" == npu ]]; then
    printf 'npu_device=%s target_model=%s\n' "$NPU_TARGET_DEVICE" "$N4_TARGET_MODEL"
  fi
  printf 'cpu_reserve_cores=%s cpu_load_warn_only=%s\n' "$CPU_RESERVE_CORES" "$CPU_LOAD_WARN_ONLY"
  if [[ "$RUNALL_SUITE" == five ]]; then
    printf 'AR: %s edge instances (%s), no draft model, serial target, KV residency/offload disabled\n' \
      "$TOTAL_DRAFTS" "$INSTANCE_SPLIT"
    printf 'arrival_distribution=%s sd_fastsd_rate=%s ar_rate=%s AR request timeout=%ss\n' \
      "$ARRIVAL_DISTRIBUTION" "$ARRIVAL_RATE" "$AR_ARRIVAL_RATE" "$AR_REQUEST_TIMEOUT_S"
  else
    printf 'arrival_distribution=%s fastsd_rate=%s verify=%s temperature=%s top_p=%s top_k=%s\n' \
      "$ARRIVAL_DISTRIBUTION" "$ARRIVAL_RATE" "$VERIFY_METHOD" "${TEMPERATURE:-0}" "${TOP_P:-1}" "${TOP_K:-0}"
  fi
  if [[ "$RUNALL_SUITE" == arrival || "$RUNALL_SUITE" == lambda ]]; then
    printf 'run_tag=%s port_base=%s tunnel_base=%s batch_size=%s max_tokens=400 seed=1234 wait_lambda=%s wait_linear_until_s=%s wait_linear_alpha=%s\n' \
      "$RUN_TAG" "$PORT_BASE" "$TUNNEL_BASE" "$BATCH_SIZE" "$WAIT_LAMBDA" "$WAIT_LINEAR_UNTIL_S" "$WAIT_LINEAR_ALPHA"
    printf 'node_arrival_rates=%s node_arrival_seeds=%s\n' "$NODE_ARRIVAL_RATES" "$NODE_ARRIVAL_SEEDS"
  fi
  printf 'HumanEval source: %s\n' "$HUMANEVAL_SOURCE"
  printf 'label serve_mode prefetch\n'
  printf '%s\n' "${ROUNDS[@]}"
}
if [[ "${1:-}" == --plan && $# == 1 ]]; then
  print_run_plan
  exit 0
elif (( $# > 0 )); then
  log 'usage: runall_five.sh [--plan]'
  exit 2
fi
mkdir -p "$SSH_CONTROL_DIR"
chmod 700 "$SSH_CONTROL_DIR"
if [[ "$RUNALL_SUITE" == fastsd_abba && "$SKIP_SYNC" == 1 ]]; then
  log 'FASTSD-ABBA requires runtime sync to avoid comparing stale remote code'
  exit 2
fi
NPU_SSH_OPTS=()
NPU_RSYNC_SSH="$RSYNC_SSH"
if [[ "$N4_DRAFTS" != 0 ]]; then
  NPU_SSH_OPTS=(-J "$NPU_PROXY_JUMP")
  NPU_RSYNC_SSH+=" '-J' '${NPU_PROXY_JUMP//\'/\'\'}'"
fi

ssh_host() {
  local host="$1"
  shift
  if [[ "$N4_DRAFTS" != 0 && "$host" == "$N4_HOST" ]]; then
    ssh "${SSH_OPTS[@]}" "${NPU_SSH_OPTS[@]}" "$host" "$@"
  else
    ssh "${SSH_OPTS[@]}" "$host" "$@"
  fi
}

copy_from_target() {
  scp "${SSH_OPTS[@]}" "${NPU_SSH_OPTS[@]}" "$GPU_HOST:$1" "$2"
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
  check_sshd_capacity_host "$GPU_HOST" || failed=1
  [[ "$N2_HOST" == "$GPU_HOST" ]] || check_sshd_capacity_host "$N2_HOST" || failed=1
  [[ "$N3_HOST" == "$GPU_HOST" || "$N3_HOST" == "$N2_HOST" ]] || check_sshd_capacity_host "$N3_HOST" || failed=1
  return "$failed"
}

sync_host() {
  local host="$1" dest="$2" transport="${3:-$RSYNC_SSH}"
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
}

sync_all() {
  [[ "$SKIP_SYNC" == 1 ]] && { log "SKIP_SYNC=1; dataset shards only"; return; }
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
  sha256sum -- diagnostic_trace.py scripts/monitor_gpu_power.py "$HUMANEVAL_SOURCE"
}

remote_command() {
  local host="$1" command
  shift
  printf -v command '%q ' "$@"
  ssh_host "$host" "$command"
}

# Record the job BEFORE attempting SSH. A lost SSH reply cannot hide a job
# that already started on the remote machine.
launch_job() {
  local host="$1" py="$2" repo="$3" state="$4" logfile="$5"
  shift 5
  local helper="$repo/scripts/zjh_ab/managed_job.py"
  printf '%s\t%s\t%s\t%s\n' "$host" "$py" "$helper" "$state" >>"$STATE_DIR/jobs.tsv"
  if [[ "$host" == local ]]; then
    "$py" "$helper" start --state "$state" --log "$logfile" --cwd "$repo" -- "$@"
  else
    remote_command "$host" "$py" "$helper" start --state "$state" --log "$logfile" --cwd "$repo" -- "$@"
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
  bash "$ROOT/scripts/zjh_ab/stop_runall.sh" --jobs-only "$STATE_DIR"
}

runner_exit() {
  local code=$?
  trap - EXIT INT TERM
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
  if [[ "$TARGET_BACKEND" == npu ]]; then
    remote_command "$GPU_HOST" env ASCEND_RT_VISIBLE_DEVICES="$TARGET_GPU" "$GPU_PY" -c \
      'import sys; import torch_npu; print(torch_npu.npu.mem_get_info(sys.argv[1])[0] // 1048576)' \
      "$NPU_TARGET_DEVICE" | tail -n1 | tr -d '[:space:]'
  else
    ssh_gpu "nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i '$TARGET_GPU'" | head -n1 | tr -d '[:space:]'
  fi
}

check_target_gpu() {
  local free
  local device="GPU $TARGET_GPU"
  [[ "$TARGET_BACKEND" != npu ]] || device="NPU $TARGET_GPU ($NPU_TARGET_DEVICE)"
  free=$(target_free_mib) || { log "free-memory probe failed: $GPU_HOST $device"; return 1; }
  if [[ ! "$free" =~ ^[0-9]+$ ]]; then
    log "cannot read free memory for $GPU_HOST $device"
    return 1
  fi
  if (( free < TARGET_MIN_FREE_MB )); then
    log "$device has only ${free}MiB free; need at least ${TARGET_MIN_FREE_MB}MiB"
    return 1
  fi
  log "$device free=${free}MiB"
}

check_cpu_host() {
  local role="$1" host="$2" instances="$3" probe output machine nproc load1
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
  local required=$((instances * EDGE_THREADS))
  LC_ALL=C awk -v role="$role" -v host="$machine" -v cpus="$nproc" -v load1="$load1" \
    -v instances="$instances" -v threads="$EDGE_THREADS" -v required="$required" \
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
  check_cpu_host node1 local "$N1_DRAFTS" || failed=1
  check_cpu_host node2 "$N2_HOST" "$N2_DRAFTS" || failed=1
  check_cpu_host node3 "$N3_HOST" "$N3_DRAFTS" || failed=1
  if [[ "$N4_DRAFTS" != 0 ]]; then
    check_cpu_host node4 "$N4_HOST" "$N4_DRAFTS" || failed=1
  fi
  return "$failed"
}

check_output_dirs() {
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
  local failed=0
  if [[ "$MANUAL_TUNNEL" != 1 ]]; then
    kill_tunnel_port local "$LOCAL_PY" "$ROOT" "$TUNNEL_PORT" local || failed=1
    if [[ "$TARGET_ON_N2" != 1 ]]; then
      kill_tunnel_port "$N2_HOST" "$N2_PY" "$N2_REPO" "$N2_TUNNEL_PORT" node2 || failed=1
      if [[ "$N4_DRAFTS" == 0 ]]; then
        kill_tunnel_port "$N3_HOST" "$N3_PY" "$N3_REPO" "$N3_TUNNEL_PORT" node3 || failed=1
      fi
    fi
  fi
  return "$failed"
}

ensure_round_ports_free() {
  local wait_seconds="${1:-0}" failed=0
  check_host_port "$GPU_HOST" "$GPU_PY" "$GPU_REPO" "$PORT" target "$wait_seconds" || failed=1
  if [[ "$MANUAL_TUNNEL" != 1 ]]; then
    check_host_port local "$LOCAL_PY" "$ROOT" "$TUNNEL_PORT" tunnel "$wait_seconds" "$RELAY_BIND" || failed=1
    if [[ "$TARGET_ON_N2" != 1 ]]; then
      check_host_port "$N2_HOST" "$N2_PY" "$N2_REPO" "$N2_TUNNEL_PORT" tunnel "$wait_seconds" || failed=1
      if [[ "$N4_DRAFTS" == 0 ]]; then
        check_host_port "$N3_HOST" "$N3_PY" "$N3_REPO" "$N3_TUNNEL_PORT" tunnel "$wait_seconds" || failed=1
      fi
    fi
  fi
  return "$failed"
}

start_target() {
  local run="$1" gamma="$2" budget="$3" case_name="$4" rate="$5" idle="$6" online="$7" residency_budget="${8:-2048}"
  local target_instances="$TOTAL_DRAFTS"
  local request_timeout="${FASTSD_REQUEST_TIMEOUT_S:-300}"
  local target_device="${FASTSD_TARGET_DEVICE:-cuda:0}" target_monitor="$POWER_MONITOR" energy="${MEASURE_ENERGY:-1}"
  local target_model="${TARGET_MODEL_NODE2:-/mnt/nfs0/zhangh/models/Qwen3-8B}"
  local target_draft_model="$N2_DRAFT_MODEL"
  local visibility=()
  if [[ "$TARGET_BACKEND" == npu ]]; then
    target_device="$NPU_TARGET_DEVICE" target_model="$N4_TARGET_MODEL" target_draft_model="$N4_DRAFT_MODEL"
    visibility=(ASCEND_RT_VISIBLE_DEVICES="$TARGET_GPU")
    target_monitor=0 energy=0
  fi
  [[ "$case_name" != ar ]] || request_timeout="$AR_REQUEST_TIMEOUT_S"
  TARGET_STATE="$GPU_EXP_ROOT/$run/target.job.json"
  TARGET_LOG="$GPU_EXP_ROOT/logs/${run}.target.log"
  launch_job "$GPU_HOST" "$GPU_PY" "$GPU_REPO" "$TARGET_STATE" "$TARGET_LOG" env \
    NODE2_PY="$GPU_PY" TARGET_GPU="$TARGET_GPU" TARGET_TP_SIZE=1 TARGET_TP_GPUS="$TARGET_TP_GPUS" \
    TARGET_MODEL_NODE2="$target_model" TARGET_BACKEND="$TARGET_BACKEND" FASTSD_TARGET_DEVICE="$target_device" "${visibility[@]}" \
    TARGET_ATTENTION_BACKEND="$TARGET_ATTENTION_BACKEND" \
    EXP_ROOT="$GPU_EXP_ROOT" RUN_NAME="$run" \
    FASTSD_IDEMPOTENCY_MAX_ENTRIES="$FASTSD_IDEMPOTENCY_MAX_ENTRIES" \
    FASTSD_IDEMPOTENCY_TTL_S="$FASTSD_IDEMPOTENCY_TTL_S" \
    FASTSD_REQUEST_TIMEOUT_S="$request_timeout" \
    DRAFT_MODEL="$target_draft_model" INSTANCES="$target_instances" NUM_DRAFTS="$target_instances" BATCH_SIZE="$BATCH_SIZE" GAMMA="$gamma" TOKEN_BUDGET="$budget" MAX_TOKENS=400 SEED=1234 \
    TEMPERATURE="${TEMPERATURE:-0}" TOP_K="${TOP_K:-0}" TOP_P="${TOP_P:-1}" \
    VERIFY_METHOD="$VERIFY_METHOD" FASTSD_WAIT_LAMBDA="$WAIT_LAMBDA" \
    FASTSD_WAIT_LINEAR_UNTIL_S="$WAIT_LINEAR_UNTIL_S" FASTSD_WAIT_LINEAR_ALPHA="$WAIT_LINEAR_ALPHA" \
    KV_PREFETCH_IMPLEMENTATION="${KV_PREFETCH_IMPLEMENTATION:-h1}" \
    KV_PREFETCH_LOOKAHEAD_ROUNDS=1 KV_PREFETCH_HORIZON_LIMIT=1 KV_PREFETCH_H2_MAX_PIDS=0 \
    KV_RESIDENCY_BUDGET_MB="$residency_budget" KV_PREFETCH_MB="${KV_PREFETCH_MB:-256}" \
    KV_PREFETCH_BEFORE_SUBMIT="${KV_PREFETCH_BEFORE_SUBMIT:-0}" \
    KV_PREFETCH_RATE_MB_S="$rate" KV_PREFETCH_IDLE_RATE_MB_S="$idle" \
    KV_PREFETCH_ONLINE_FRACTION="$online" KV_PREFETCH_CHUNK_KB=4096 \
    KV_PREFETCH_SPECULATIVE_CHUNK_KB="${SPEC_CHUNK_KB:-256}" \
    KV_OVERLAP_AUTO_FALLBACK="${KV_OVERLAP_AUTO_FALLBACK:-1}" \
    MEASURE_ENERGY="$energy" \
    POWER_MONITOR="$target_monitor" POWER_SAMPLE_INTERVAL_MS="$POWER_SAMPLE_INTERVAL_MS" \
    CLOUD_SERVICE_HOST=127.0.0.1 CLOUD_SERVICE_PORT="$PORT" \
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

start_edge() {
  local host="$1" py="$2" repo="$3" exp="$4" model="$5" data="$6" url="$7" seed="$8"
  local num_drafts="$9" req_count="${10}"
  shift 10
  local run="$1" gamma="$2" budget="$3" case_name="$4" arrival_rate="${5:-$ARRIVAL_RATE}"
  local request_timeout="${EDGE_REQUEST_TIMEOUT_S:-600}"
  local client_script="scripts/zjh_ab/client.sh"
  [[ "$case_name" != ar ]] || request_timeout="$AR_REQUEST_TIMEOUT_S"
  if [[ "$case_name" == ar ]]; then
    arrival_rate="$AR_ARRIVAL_RATE"
    client_script="scripts/zjh_ab/client_ar.sh"
  fi
  launch_job "$host" "$py" "$repo" "$exp/$run/edge.job.json" "$exp/logs/${run}.edge.log" env \
    NODE3_PY="$py" MODELS=/mnt/nfs0/zhangh/models \
    TARGET_MODEL="${EDGE_TARGET_MODEL:-$N1_TARGET_MODEL}" DRAFT_MODEL="$model" \
    EXP_ROOT="$exp" RUN_NAME="$run" DATASET=humaneval DATA_PATH="$data" MT_BENCH_TURNS=1 REQUESTS="$req_count" INSTANCES="$num_drafts" NUM_DRAFTS="$num_drafts" EDGE_THREADS="$EDGE_THREADS" \
    BATCH_SIZE="$BATCH_SIZE" GAMMA="$gamma" TOKEN_BUDGET="$budget" MAX_TOKENS=400 SEED=1234 \
    TEMPERATURE="${TEMPERATURE:-0}" TOP_K="${TOP_K:-0}" TOP_P="${TOP_P:-1}" \
    VERIFY_METHOD="$VERIFY_METHOD" \
    MEASURE_ENERGY=0 POWER_MONITOR=0 \
    ARRIVAL_DISTRIBUTION="$ARRIVAL_DISTRIBUTION" ARRIVAL_RATE="$arrival_rate" ARRIVAL_SEED="$seed" \
    EDGE_REQUEST_TIMEOUT_S="$request_timeout" EDGE_MANAGED_TUNNEL=1 \
    TARGET_URL="$url" RUN_TIMEOUT_S="$ROUND_TIMEOUT" HEALTH_TIMEOUT_S=900 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    bash "$client_script" "$case_name"
}

wait_edges() {
  local run="$1" deadline=$((SECONDS + ROUND_TIMEOUT)) a b c d=0 target
  while (( SECONDS < deadline )); do
    a=$(job_status local "$N1_PY" "$ROOT" "$N1_EXP_ROOT/$run/edge.job.json") || return 1
    b=$(job_status "$N2_HOST" "$N2_PY" "$N2_REPO" "$N2_EXP_ROOT/$run/edge.job.json") || return 1
    c=$(job_status "$N3_HOST" "$N3_PY" "$N3_REPO" "$N3_EXP_ROOT/$run/edge.job.json") || return 1
    if [[ "$N4_DRAFTS" != 0 ]]; then
      d=$(job_status "$N4_HOST" "$N4_PY" "$N4_REPO" "$N4_EXP_ROOT/$run/edge.job.json") || return 1
    fi

    # A failed edge must not stop the target while the other edges still have
    # in-flight verify requests. Wait until all active edges leave running.
    if [[ "$a" != running && "$b" != running && "$c" != running && "$d" != running ]]; then
      if [[ "$a" == 0 && "$b" == 0 && "$c" == 0 && "$d" == 0 ]]; then
        return 0
      fi
      log "edge finished with failure: node1=$a node2=$b node3=$c node4=$d"
      return 1
    fi

    target=$(job_status "$GPU_HOST" "$GPU_PY" "$GPU_REPO" "$TARGET_STATE") || return 1
    [[ "$target" == running ]] || { log "target exited during edge work: $target"; return 1; }
    sleep 3
  done
  log "edge round timed out"
  return 1
}

stop_round() {
  local target_pids="" cleanup_failed=0
  # Only send /exit when the listener belongs to this registered target.
  if [[ -n "${TARGET_STATE:-}" ]]; then
    if ! target_pids=$(remote_command "$GPU_HOST" "$GPU_PY" "$GPU_REPO/scripts/zjh_ab/managed_job.py" owned-pids "$TARGET_STATE"); then
      log "could not read owned target PIDs: host=$GPU_HOST state=$TARGET_STATE"
      cleanup_failed=1
    fi
  fi
  if [[ -n "${TARGET_STATE:-}" ]] && remote_command "$GPU_HOST" "$GPU_PY" "$GPU_REPO/scripts/zjh_ab/managed_job.py" owns-port "$TARGET_STATE" "$PORT"; then
    ssh_gpu "curl --noproxy '*' -sf -m 5 -X POST http://127.0.0.1:${PORT}/exit" >/dev/null || true
    local deadline=$((SECONDS + STOP_TIMEOUT))
    while (( SECONDS < deadline )); do
      remote_command "$GPU_HOST" "$GPU_PY" -c \
        'import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.is_file():
    sys.exit(1)
scheduler = json.loads(path.read_text()).get("fastsd_scheduler", {})
sys.exit(scheduler.get("metrics_status", "complete") not in {"complete", "partial"})' \
        "$GPU_EXP_ROOT/$CURRENT_RUN/target/scheduler_metrics.json" && break
      sleep 2
    done
  fi
  cleanup_jobs || cleanup_failed=1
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
  if (( cleanup_failed == 0 )); then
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
    if ! running=$(ssh_gpu nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits -i "$TARGET_GPU" 2>/dev/null); then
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
  [[ "$TARGET_BACKEND" != npu ]] || return 1
  case "${POWER_MONITOR:-0}" in
    1|true|yes|on) return 0 ;;
    *) return 1 ;;
  esac
}

collect_power_round() {
  local run="$1" report="$2"
  local d="$report/$run"
  local tsummary="$GPU_EXP_ROOT/$run/target/power_summary.json"

  power_monitor_enabled || return 0

  mkdir -p "$d/target"

  retry copy_from_target "$tsummary" "$d/target/" || true
  retry copy_from_target "$GPU_EXP_ROOT/$run/target/power_samples.jsonl" "$d/target/" || true
  retry copy_from_target "$GPU_EXP_ROOT/$run/target/power_process_samples.jsonl" "$d/target/" || true

  if [[ -s "$d/target/power_summary.json" ]]; then
    log "target power collected for $run (edge CPU excluded)"
  else
    log "WARN: target power_summary missing for $run"
  fi
}

collect_round() {
  local run="$1" report="$2" failed=0
  local dest="$report/$run"
  mkdir -p "$dest/target" "$dest/edge" "$dest/raw/"{node1,node2,node3} || return 1
  retry copy_from_target "$GPU_EXP_ROOT/logs/${run}.target.log" "$dest/target/target.log" || failed=1
  retry copy_from_target "$GPU_EXP_ROOT/$run/target/scheduler_metrics.json" "$dest/target/" || failed=1
  copy_from_target "$GPU_EXP_ROOT/$run/target/worker_lifecycle.jsonl" "$dest/target/" || true
  retry copy_from_target "$GPU_EXP_ROOT/$run/target/idempotency_metrics.json" "$dest/target/" || failed=1
  if [[ "$TARGET_BACKEND" != npu ]]; then
    retry copy_from_target "$GPU_EXP_ROOT/$run/target/energy_metrics.json" "$dest/target/" || true
    retry copy_from_target "$GPU_EXP_ROOT/$run/target/gpu_power.txt" "$dest/target/" || true
  else
    if copy_from_target "$GPU_EXP_ROOT/$run/target/gpu_samples.csv" "$dest/target/" &&
       [[ -f "$dest/target/scheduler_metrics.json" ]]; then
      "$LOCAL_PY" "$ROOT/scripts/monitor_gpu_power.py" --campaign-energy \
        "$dest/target/gpu_samples.csv" "$dest/target/scheduler_metrics.json" \
        --output "$dest/target/energy_metrics.json" || log "WARN: NPU energy unavailable for $run"
    fi
  fi
  retry rsync -az -e "$RSYNC_SSH" "$N2_HOST:$N2_EXP_ROOT/$run/edge/" "$dest/raw/node2/" || failed=1
  retry rsync -az -e "$RSYNC_SSH" "$N3_HOST:$N3_EXP_ROOT/$run/edge/" "$dest/raw/node3/" || failed=1
  retry scp "${SSH_OPTS[@]}" "$N2_HOST:$N2_EXP_ROOT/logs/${run}.edge.log" "$dest/raw/node2/edge.log" || failed=1
  retry scp "${SSH_OPTS[@]}" "$N3_HOST:$N3_EXP_ROOT/logs/${run}.edge.log" "$dest/raw/node3/edge.log" || failed=1
  retry rsync -az "$N1_EXP_ROOT/$run/edge/" "$dest/raw/node1/" || failed=1
  retry cp "$N1_EXP_ROOT/logs/${run}.edge.log" "$dest/raw/node1/edge.log" || failed=1
  if [[ "$N4_DRAFTS" != 0 ]]; then
    mkdir -p "$dest/raw/node4" || return 1
    retry rsync -az -e "$NPU_RSYNC_SSH" "$N4_HOST:$N4_EXP_ROOT/$run/edge/" "$dest/raw/node4/" || failed=1
    retry copy_from_target "$N4_EXP_ROOT/logs/${run}.edge.log" "$dest/raw/node4/edge.log" || failed=1
  fi
  local f base ext node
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
    --duration "$((ROUND_TIMEOUT + 300))" || return 1
}

run_round() {
  local run="$1" gamma="$2" budget="$3" case_name="$4" rate="$5" idle="$6" online="$7" slot="${8:-0}" residency_budget="${9:-2048}"
  [[ "$case_name" != ar ]] || residency_budget=0
  PORT=$((PORT_BASE + slot * 2))
  TUNNEL_PORT=$((TUNNEL_BASE + slot * 2))
  N2_TUNNEL_PORT="$TUNNEL_PORT"
  N3_TUNNEL_PORT="$TUNNEL_PORT"
  local n3_url="http://127.0.0.1:$N3_TUNNEL_PORT" relay_jump="" n2_jump="" n2_target="$GPU_HOST"
  if [[ "$N4_DRAFTS" != 0 ]]; then
    N2_TUNNEL_PORT="$PORT"
    n3_url="http://$N1_RELAY_IP:$TUNNEL_PORT"
    N4_TARGET_URL="http://127.0.0.1:$PORT"
    relay_jump="$NPU_PROXY_JUMP"
    n2_jump=none
    n2_target="$N2_NPU_HOST"
  fi
  CURRENT_RUN="$run"
  TARGET_STATE=""
  log "=== $run gamma=$gamma budget=$budget residency=$residency_budget case=$case_name rate=$rate idle=$idle online=$online port=$PORT tunnel=$TUNNEL_PORT ==="
  mkdir -p "$REPORT_ROOT/$RUN_TAG/$run" || return 1
  check_edge_cpu 2>&1 | tee "$REPORT_ROOT/$RUN_TAG/$run/cpu_preflight.txt" || return 1
  check_target_gpu || return 1
  ensure_round_ports_free || return 1
  if [[ "$TARGET_BACKEND" != npu ]]; then
    start_gpu_power_txt "$run" || return 1
  else
    start_gpu_power_txt "$run" || log 'WARN: NPU utilization and power sampling unavailable'
  fi
  # Check BEFORE model allocation. A conflict belongs to someone else (or an
  # older runner); report it, never kill an arbitrary port owner.
  if [[ "$MANUAL_TUNNEL" != 1 ]]; then
    start_guard local "$N1_PY" "$ROOT" "$N1_EXP_ROOT/$run/tunnel.job.json" "$N1_EXP_ROOT/logs/${run}.tunnel.log" "$TUNNEL_PORT" "$GPU_HOST" "$RELAY_BIND" "$relay_jump" || return 1
  fi
  local n2_url="http://127.0.0.1:$PORT"
  if [[ "$TARGET_ON_N2" != 1 ]]; then
    if [[ "$MANUAL_TUNNEL" != 1 ]]; then
      start_guard "$N2_HOST" "$N2_PY" "$N2_REPO" "$N2_EXP_ROOT/$run/tunnel.job.json" "$N2_EXP_ROOT/logs/${run}.tunnel.log" "$N2_TUNNEL_PORT" "$n2_target" 127.0.0.1 "$n2_jump" || return 1
    fi
    n2_url="http://127.0.0.1:$N2_TUNNEL_PORT"
    if [[ "$MANUAL_TUNNEL" != 1 && "$N4_DRAFTS" == 0 ]]; then
      start_guard "$N3_HOST" "$N3_PY" "$N3_REPO" "$N3_EXP_ROOT/$run/tunnel.job.json" "$N3_EXP_ROOT/logs/${run}.tunnel.log" "$N3_TUNNEL_PORT" || return 1
    fi
  fi
  start_target "$run" "$gamma" "$budget" "$case_name" "$rate" "$idle" "$online" "$residency_budget" || return 1
  local deadline=$((SECONDS + TUNNEL_TIMEOUT)) target_status
  until curl --noproxy '*' -sf -m 3 "http://127.0.0.1:$TUNNEL_PORT/health" >/dev/null &&
        {
          remote_command "$N2_HOST" curl --noproxy '*' -sf -m 3 "$n2_url/health" >/dev/null &&
          remote_command "$N3_HOST" curl --noproxy '*' -sf -m 3 "$n3_url/health" >/dev/null &&
          { [[ "$N4_DRAFTS" == 0 ]] || remote_command "$N4_HOST" curl --noproxy '*' -sf -m 3 "$N4_TARGET_URL/health" >/dev/null; }
        }; do
    if (( SECONDS >= deadline )); then
      log "tunnel readiness failed; cleaning this round"
      tail -n 60 "$N1_EXP_ROOT/logs/${run}.tunnel.log" || true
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
    health_payload=$(curl --noproxy '*' -sf -m 3 "http://127.0.0.1:$TUNNEL_PORT/health") || health_payload='{}'
    worker_status=$("$LOCAL_PY" -c 'import json,sys; print(json.load(sys.stdin).get("status", "unknown"))' \
      <<< "$health_payload") || worker_status=unknown
    [[ "$worker_status" != ok ]] || break
    if [[ "$worker_status" == failed || "$worker_status" == draining ]] || (( SECONDS >= deadline )); then
      log "target worker failed readiness: $worker_status"
      return 1
    fi
    sleep 2
  done
  start_edge "$N2_HOST" "$N2_PY" "$N2_REPO" "$N2_EXP_ROOT" "$N2_DRAFT_MODEL" "$N2_DATA_PATH" "$n2_url" "$N2_ARRIVAL_SEED" "$N2_DRAFTS" "$N2_REQUESTS" "$run" "$gamma" "$budget" "$case_name" "$N2_ARRIVAL_RATE" || return 1
  start_edge "$N3_HOST" "$N3_PY" "$N3_REPO" "$N3_EXP_ROOT" "$N3_DRAFT_MODEL" "$N3_DATA_PATH" "$n3_url" "$N3_ARRIVAL_SEED" "$N3_DRAFTS" "$N3_REQUESTS" "$run" "$gamma" "$budget" "$case_name" "$N3_ARRIVAL_RATE" || return 1
  start_edge local "$N1_PY" "$ROOT" "$N1_EXP_ROOT" "$N1_DRAFT_MODEL" "$N1_DATA_PATH" "http://127.0.0.1:$TUNNEL_PORT" "$N1_ARRIVAL_SEED" "$N1_DRAFTS" "$N1_REQUESTS" "$run" "$gamma" "$budget" "$case_name" "$N1_ARRIVAL_RATE" || return 1
  if [[ "$N4_DRAFTS" != 0 ]]; then
    EDGE_TARGET_MODEL="$N4_TARGET_MODEL" start_edge "$N4_HOST" "$N4_PY" "$N4_REPO" "$N4_EXP_ROOT" "$N4_DRAFT_MODEL" "$N4_DATA_PATH" "$N4_TARGET_URL" "$N4_ARRIVAL_SEED" "$N4_DRAFTS" "$N4_REQUESTS" "$run" "$gamma" "$budget" "$case_name" "$N4_ARRIVAL_RATE" || return 1
  fi

  local edge_ok=1
  if ! wait_edges "$run"; then
    log "WARN: edge failed for $run; stopping target and collecting partial metrics"
    edge_ok=0
  fi

  if ! stop_round; then
    edge_ok=0
  fi
  if ! collect_power_round "$run" "$REPORT_ROOT/$RUN_TAG"; then
    log "WARN: power collection failed for $run"
  fi
  if ! collect_round "$run" "$REPORT_ROOT/$RUN_TAG"; then
    log "WARN: collect failed for $run"
    edge_ok=0
  fi
  if [[ "$edge_ok" == 0 ]]; then
    log "=== $run DONE WITH EDGE FAILURE ==="
    return 1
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
if [[ "$N4_DRAFTS" != 0 ]]; then
  printf 'N4_HOST=%q\nNPU_PROXY_JUMP=%q\n' "$N4_HOST" "$NPU_PROXY_JUMP" >>"$STATE_DIR/config.env"
fi
"$LOCAL_PY" "$ROOT/scripts/zjh_ab/managed_job.py" register "$STATE_DIR/controller.json" --pid "$$"
printf '%s\n' "$RUN_TAG" >"$RUNALL_STATE_ROOT/latest"
trap runner_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
[[ -x "$N1_PY" ]] || { log "node1 Python missing: N1_PY=$N1_PY"; exit 1; }
[[ -r "$ROOT/scripts/zjh_ab/params.env" ]] || { log 'missing local scripts/zjh_ab/params.env'; exit 1; }
workload="$(cd "$STATE_DIR" && pwd)/workload"
shard_counts=("$N1_REQUESTS" "$N2_REQUESTS" "$N3_REQUESTS")
if [[ "$N4_DRAFTS" != 0 ]]; then
  shard_counts+=("$N4_REQUESTS")
fi
"$LOCAL_PY" "$ROOT/scripts/zjh_ab/shard_humaneval.py" "$HUMANEVAL_SOURCE" "$workload" "${shard_counts[@]}"
N1_DATA_PATH="$workload/node1"
N2_DATA_PATH="runtime/humaneval/$RUN_TAG/node2"
N3_DATA_PATH="runtime/humaneval/$RUN_TAG/node3"
remote_command "$N2_HOST" mkdir -p "$N2_REPO/$N2_DATA_PATH"
remote_command "$N3_HOST" mkdir -p "$N3_REPO/$N3_DATA_PATH"
retry rsync -az -e "$RSYNC_SSH" "$workload/node2/humaneval.jsonl" "$N2_HOST:$N2_REPO/$N2_DATA_PATH/"
retry rsync -az -e "$RSYNC_SSH" "$workload/node3/humaneval.jsonl" "$N3_HOST:$N3_REPO/$N3_DATA_PATH/"
ssh_n2 "test -x '$N2_PY' && test -f '$N2_REPO/$N2_DATA_PATH/humaneval.jsonl'" || { log "node2 SSH/Python/dataset preflight failed"; exit 1; }
ssh_n3 "test -x '$N3_PY' && test -f '$N3_REPO/$N3_DATA_PATH/humaneval.jsonl'" || { log "node3 SSH/Python/dataset preflight failed"; exit 1; }
if [[ "$N4_DRAFTS" != 0 ]]; then
  N4_DATA_PATH="${N4_DATA_PATH:-runtime/humaneval/$RUN_TAG/node4}"
  [[ "$N4_DATA_PATH" == /* ]] || N4_DATA_PATH="$N4_REPO/$N4_DATA_PATH"
  remote_command "$N4_HOST" mkdir -p "$N4_DATA_PATH"
  retry rsync -az -e "$NPU_RSYNC_SSH" "$workload/node4/humaneval.jsonl" "$N4_HOST:$N4_DATA_PATH/"
  remote_command "$N4_HOST" test -x "$N4_PY" && remote_command "$N4_HOST" test -f "$N4_DATA_PATH/humaneval.jsonl" \
    || { log "node4 SSH/Python/dataset preflight failed"; exit 1; }
fi
log "topology: target=$GPU_HOST device_index=$TARGET_GPU instances=$TOTAL_DRAFTS split=$INSTANCE_SPLIT threads=$EDGE_THREADS requests=$REQUEST_SPLIT verify=$VERIFY_METHOD"
log "stop command: bash scripts/zjh_ab/stop_runall.sh $RUN_TAG"
check_sshd_capacity || exit 1
REPORT="$REPORT_ROOT/$RUN_TAG"
if [[ "$RUNALL_SUITE" == fastsd_abba ]]; then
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
remote_command "$N2_HOST" test -r "$N2_REPO/scripts/zjh_ab/params.env"
remote_command "$N3_HOST" test -r "$N3_REPO/scripts/zjh_ab/params.env"
check_output_dirs || exit 1
[[ "$SYNC_ONLY" == 1 ]] && { log "SYNC_ONLY=1; sync complete"; exit 0; }

mkdir -p "$REPORT"
if [[ "$RUNALL_SUITE" != fastsd_abba ]]; then
  print_run_plan >"$REPORT/run_plan.txt"
fi

round_failures=0
conditions=()
for slot in "${!ROUNDS[@]}"; do
  if [[ "$RUNALL_SUITE" == fastsd_abba ]] && ! sha256sum --check --quiet "$REPORT/runtime.sha256"; then
    log "local runtime changed during the campaign; refusing to start another round"
    round_failures=$((round_failures + 1))
    break
  fi
  read -r label serve_mode prefetch <<< "${ROUNDS[$slot]}"
  run="${RUN_TAG}_${label}"
  conditions+=("$REPORT/$run")
  KV_PREFETCH_IMPLEMENTATION="${prefetch/#disabled/h1}" run_round "$run" "$RUN_GAMMA" "$RUN_BUDGET" \
    "$serve_mode" 0 0 1.0 "$slot" "$RUN_KV_BUDGET_MB" || {
      log "forcing cleanup after failed round: $run"
      round_failures=$((round_failures + 1))
      if ! stop_round; then
        cleanup_jobs || true
        if [[ -n "${TARGET_STATE:-}" && ! -f "$REPORT/$run/target/target.log" ]]; then
          collect_round "$run" "$REPORT" || true
        fi
        log "could not verify cleanup; stopping remaining rounds"
        break
      fi
      if [[ -n "${TARGET_STATE:-}" && ! -f "$REPORT/$run/target/target.log" ]]; then
        collect_round "$run" "$REPORT" || true
      fi
    }
done
if [[ "$RUNALL_SUITE" == fastsd_abba ]] && ! sha256sum --check --quiet "$REPORT/runtime.sha256"; then
  log 'local runtime does not match the campaign manifest'
  round_failures=$((round_failures + 1))
fi
accept_args=(--expected-requests "$TOTAL_REQUESTS"
  --json-output "$REPORT/report.json")
report_status=0
"$LOCAL_PY" "$ROOT/scripts/zjh_ab/accept.py" "${conditions[@]}" "${accept_args[@]}" \
  2>&1 | tee "$REPORT/report.txt" || report_status=$?
if (( round_failures > 0 || report_status != 0 )); then
  log "$REPORT_TITLE RUN FAILED: rounds=$round_failures report_status=$report_status; $REPORT"
  exit 1
fi
log "$REPORT_TITLE DONE: $REPORT"
