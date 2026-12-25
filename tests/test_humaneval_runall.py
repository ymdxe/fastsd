"""Offline checks for the HumanEval runner and report."""

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

from scripts.zjh_ab.shard_humaneval import shard_humaneval
from scripts.zjh_ab.accept import summarize


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts/zjh_ab"
METHODS = ("ar", "standard_sd", "fastsd", "fastsd_no_prefetch")
ABBA_METHODS = ("fastsd_h1_A1", "fastsd_no_prefetch_B1", "fastsd_no_prefetch_B2", "fastsd_h1_A2")


class HumanEvalRunallTests(unittest.TestCase):
    @staticmethod
    def serve_script(directory):
        # Exercise the public defaults without sourcing a developer's local settings.
        script = Path(directory) / "serve.sh"
        shutil.copyfile(SCRIPTS / "serve.sh", script)
        shutil.copyfile(SCRIPTS / "params.env.example", script.with_name("params.env"))
        return script

    def test_five_cli_defaults_and_overrides_without_cluster_env(self):
        command = ["bash", SCRIPTS / "runall_five.sh"]
        env = {"PATH": os.environ["PATH"]}
        help_text = subprocess.check_output([*command, "--help"], env=env, text=True)
        for flag in ("--gamma", "--verify-method", "--temperature", "--batch-size", "--token-budget",
                     "--kv-cache-budget", "--arrival", "--target-tp-size"):
            self.assertIn(flag, help_text)
        defaults = subprocess.check_output([*command, "--plan"], env=env, text=True)
        self.assertIn("kv_budget_mib=4096 gamma=8 token_budget=4096", defaults)
        self.assertIn("verify=rejection temperature=0.7", defaults)
        self.assertIn("batch_size=32", defaults)
        self.assertIn("fastsd_rate=1.6", defaults)
        self.assertIn("fastsd_fifo fastsd_fifo h1", defaults)
        overrides = [*command, "--batchsize=12", "--gamma", "4", "--verify-method", "rejection",
                     "--temperature=0.2", "--kvcachebudget", "6GiB", "--arrival", "2.5",
                     "--ar-arrival", "0.06", "--arrival-seed", "2", "--prefetch-implementation", "h1", "--plan"]
        env.update(DIAG_GAMMA="7", BATCH_SIZE="8", VERIFY_METHOD="rejection", TEMPERATURE="0.1", ARRIVAL_RATE="1.6")
        result = subprocess.check_output(overrides, env=env, text=True)
        self.assertIn("kv_budget_mib=6144 gamma=4 token_budget=4096", result)
        self.assertIn("verify=rejection temperature=0.2", result)
        self.assertIn("fastsd_rate=2.5", result)
        self.assertIn("node_arrival_seeds=2/4446/5557", result)
        self.assertIn("fastsd fastsd h1", result)
        self.assertIn("token_budget=128", subprocess.check_output(
            [*overrides, "--token-budget=128"], env=dict(env, DIAG_BUDGET="64"), text=True))
        for args, message in ((["--gamma"], "requires a value"),
                              (["--n2-gamma", "0"], "N2_GAMMA must be a positive integer"),
                              (["--argument-that-does-not-exist"], "unknown option"),
                              (["--target-tp-size", "2", "--target-tp-gpus", "5,5"], "duplicate target")):
            result = subprocess.run([*command, "--plan", *args], env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn(message, result.stderr)

    def test_qwen32b_plan_accepts_npu_tensor_parallel_devices(self):
        command = ["bash", SCRIPTS / "runall_five.sh", "--suite", "final", "--dataset", "gsm8k",
                   "--target-model", "/models/Qwen3-32B", "--target-tp-size", "2", "--target-tp-gpus", "5,7"]
        env = {"PATH": os.environ["PATH"]}
        plan = subprocess.check_output([*command, "--target-backend", "npu", "--plan"], env=env, text=True)
        self.assertIn("gpu=5,7 tp=2", plan)
        self.assertIn("target_backend=npu", plan)
        self.assertNotIn("target_launch_blocked", plan)
        self.assertIn("target_launcher=torchrun --nproc_per_node=2", plan)
        legacy = subprocess.check_output([*command, "--target-backend", "npu", "--plan"],
                                         env=dict(env, FASTSD_NPU_TP_TRANSFER="sync"), text=True)
        self.assertNotIn("target_launcher=torchrun", legacy)

    def test_qwen32b_plan_accepts_cuda_tensor_parallel_devices(self):
        env = {"PATH": os.environ["PATH"], "TARGET_BACKEND": "cuda", "TARGET_TP_SIZE": "2",
               "TARGET_TP_GPUS": "2,3"}
        plan = subprocess.check_output(["bash", SCRIPTS / "runall_five.sh", "--suite", "final",
                                        "--dataset", "gsm8k", "--target-model", "/models/Qwen3-32B",
                                        "--tp-master-port", "29517", "--plan"], env=env, text=True)
        self.assertIn("gpu=2,3 tp=2", plan)
        self.assertIn("target_backend=cuda", plan)
        self.assertIn("target_launcher=torchrun --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29517", plan)
        self.assertNotIn("target_launch_blocked", plan)

    def test_plan_lists_five_modes_and_fixed_topology(self):
        env = dict(os.environ)
        for key in ("ARRIVAL_DISTRIBUTION", "TARGET_GPU", "TARGET_TP_GPUS", "TARGET_BACKEND"):
            env.pop(key, None)
        plan = subprocess.check_output(["bash", SCRIPTS / "runall_humaneval_128.sh", "--plan"], text=True, env=env)
        self.assertIn("gpu=0 tp=1 kv_budget_mib=4096", plan)
        self.assertIn("instances=128 split=20/16/44/48 threads=4 requests=3280/2624/7216/7872 (total=20992)", plan)
        self.assertIn("dataset_assignment=replicate samples_per_draft=164", plan)
        self.assertNotIn("AR: ", plan)
        self.assertIn("relay_bind=0.0.0.0", plan)
        self.assertIn("target_backend=npu", plan)
        self.assertIn("target_attention_backend=npu_fused_varlen", plan)
        self.assertIn("node3_url=http://202.199.13.149:41004 node4_url=http://127.0.0.1:41003", plan)
        self.assertIn("arrival_distribution=poisson", plan)
        self.assertEqual(plan.split("label serve_mode prefetch\n")[1].splitlines(), [
            "fastsd fastsd h1", "fastsd_noprefetch fastsd_noprefetch disabled",
            "fastsd_lru fastsd_lru h1", "fastsd_lru_noprefetch fastsd_lru_noprefetch disabled",
            "fastsd_fifo fastsd_fifo h1",
        ])

    def test_ar_arrival_rate_can_be_overridden_without_changing_sd_rate(self):
        env = dict(os.environ, AR_ARRIVAL_RATE="0.08", ARRIVAL_RATE="2.0")
        plan = subprocess.check_output(
            ["bash", SCRIPTS / "runall_humaneval_128.sh", "--plan"],
            text=True,
            env=env,
        )
        self.assertIn("fastsd_rate=2.0", plan)

    def test_abba_plan_preserves_workload_and_changes_only_prefetch_mode(self):
        env = dict(os.environ, ARRIVAL_DISTRIBUTION="poisson", ARRIVAL_RATE="1.6")
        env.pop("TARGET_GPU", None)
        env.pop("TARGET_TP_GPUS", None)
        plan = subprocess.check_output(
            ["bash", SCRIPTS / "runall_fastsd_abba.sh", "--plan"], text=True,
            env=env,
        )
        self.assertIn("gpu=0 tp=1 kv_budget_mib=4096", plan)
        self.assertIn("instances=128 split=20/16/44/48 threads=4 requests=3280/2624/7216/7872 (total=20992)", plan)
        self.assertIn("arrival_distribution=poisson fastsd_rate=1.6", plan)
        self.assertEqual(plan.split("label serve_mode prefetch\n")[1].splitlines(), [
            f"{method} {mode} {implementation}"
            for method, mode, implementation in zip(ABBA_METHODS, ("fastsd", "fastsd_noprefetch", "fastsd_noprefetch", "fastsd"), ("h1", "disabled", "disabled", "h1"))
        ])

    def test_abba_plan_honors_gpu_environment_and_tp_override(self):
        command = ["bash", SCRIPTS / "runall_fastsd_abba.sh", "--plan"]
        for override, expected in (("", "1"), ("2", "2")):
            with self.subTest(override=override):
                output = subprocess.check_output(command, text=True,
                    env=dict(os.environ, TARGET_GPU="1", TARGET_TP_GPUS=override))
                self.assertIn(f"gpu={expected} tp=1", output)
        rejected = subprocess.run(command, capture_output=True, text=True,
                                  env=dict(os.environ, TARGET_GPU="1", TARGET_TP_GPUS="1,2"))
        self.assertEqual(rejected.returncode, 2)
        self.assertIn("TP=1 requires one numeric physical GPU", rejected.stderr)

    def test_abba_report_discovers_all_repetitions_in_run_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for method in reversed(ABBA_METHODS):
                condition = root / f"trial_{method}"
                (condition / "edge").mkdir(parents=True)
                (condition / "edge" / "edge_metrics_proc0.jsonl").write_text(
                    json.dumps({"task_id": "sample", "generated_tokens": 10,
                                "processing_start_epoch_s": 1, "completion_epoch_s": 2,
                                "ttft_ms": 10, "tpot_ms": 110, "e2e_ms": 1000}) + "\n"
                )
            report = root / "report.json"
            subprocess.run([sys.executable, SCRIPTS / "accept.py", root, "--expected-requests", "1",
                            "--json-output", report], check=True, capture_output=True, text=True)
            rows = json.loads(report.read_text())

        self.assertEqual([row["method"] for row in rows], list(ABBA_METHODS))
        self.assertTrue(all(row["same_tasks"] and row["complete"] for row in rows))

    def test_runall_uses_dedicated_ar_client_adapter(self):
        runner = (SCRIPTS / "runall_five.sh").read_text(encoding="utf-8")
        adapter = (SCRIPTS / "client_ar.sh").read_text(encoding="utf-8")
        self.assertIn('client_script="scripts/zjh_ab/client.sh"', runner)
        self.assertIn('client_script="scripts/zjh_ab/client_ar.sh"', runner)
        self.assertIn('exec bash "$HERE/client.sh" "${1:-ar}"', adapter)
        self.assertIn('ARRIVAL_RATE="${ARRIVAL_RATE:-${AR_ARRIVAL_RATE:-0.05}}"', adapter)

    def test_runall_has_ssh_capacity_reuse_reconnect_and_gpu_cleanup_guards(self):
        runner = (SCRIPTS / "runall_five.sh").read_text(encoding="utf-8")
        guard = (SCRIPTS / "ssh_tunnel_guard.sh").read_text(encoding="utf-8")
        stop = (SCRIPTS / "stop_runall.sh").read_text(encoding="utf-8")
        managed = (SCRIPTS / "managed_job.py").read_text(encoding="utf-8")
        self.assertIn("ControlMaster=auto", runner)
        self.assertIn("check_sshd_capacity", runner)
        self.assertIn("check_target_gpu_released", runner)
        self.assertIn("owned-pids", runner)
        self.assertIn("cleanup_tunnels", runner)
        self.assertIn("kill-port", runner)
        self.assertIn("while :; do", guard)
        self.assertIn("ControlMaster=auto", stop)
        self.assertIn("owned-pids", managed)

    def test_round_cleanup_checks_target_and_all_managed_tunnel_ports(self):
        definitions = (SCRIPTS / "runall_five.sh").read_text().split('\ncd "$ROOT"\n')[0]
        command = definitions + """
TARGET_STATE='' CURRENT_RUN=trial
PORT=41003 TUNNEL_PORT=41004 N2_TUNNEL_PORT=41004 N3_TUNNEL_PORT=41004
remote_command() { return 1; }
cleanup_jobs() { echo cleanup; }
kill_tunnel_port() { return 0; }
check_host_port() { echo "$1 $4 $5 $6"; [[ "$1" != "${FAIL_HOST:-}" ]]; }
stop_round
"""
        env = dict(os.environ, GPU_HOST="target", N2_HOST="node2", N3_HOST="node3",
                   GPU_REPO="unused", N2_REPO="unused", N3_REPO="unused", TARGET_GPU="0", TARGET_ON_N2="0",
                   PORT_RELEASE_TIMEOUT="7")
        managed_ports = ["target 41003 target 7", "local 41004 tunnel 7",
                         "node2 41004 tunnel 7", "node3 41004 tunnel 7"]
        for manual, fail_host, ports in (
            ("0", "", managed_ports),
            ("0", "node2", managed_ports),
            ("1", "", managed_ports[:1]),
        ):
            with self.subTest(manual=manual, fail_host=fail_host):
                result = subprocess.run(["bash", "-c", command], env=dict(env, MANUAL_TUNNEL=manual, FAIL_HOST=fail_host),
                                        capture_output=True, text=True, timeout=5)
                self.assertEqual(result.returncode, int(bool(fail_host)), result.stderr)
                self.assertEqual(result.stdout.splitlines(), ["cleanup", *ports])
                self.assertEqual("round ports released" in result.stderr, not fail_host)
                self.assertEqual("round cleanup not verified" in result.stderr, bool(fail_host))

    @unittest.skipUnless(shutil.which("rsync"), "requires rsync")
    def test_rsync_passes_ssh_options_once_and_preserves_control_path(self):
        definitions = (SCRIPTS / "runall_five.sh").read_text().split('\ncd "$ROOT"\n')[0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ssh = root / "ssh"
            ssh.write_text('#!/bin/sh\nprintf "ssh-arg=<%s>\\n" "$@" >&2\nexit 42\n')
            ssh.chmod(0o700)
            control_dir = root / "control's directory"
            env = dict(os.environ, GPU_HOST="target", N2_HOST="node2", N3_HOST="node3",
                       GPU_REPO="unused", N2_REPO="unused", N3_REPO="unused", TARGET_GPU="0", TARGET_ON_N2="0",
                       PATH=f"{root}:{os.environ['PATH']}", SSH_CONTROL_DIR=str(control_dir))
            result = subprocess.run(["bash", "-c", definitions + '\nrsync -n -e "$RSYNC_SSH" dummy:source .\n'],
                                    env=env, capture_output=True, text=True, timeout=5)
        args = [line[len("ssh-arg=<"):-1] for line in result.stderr.splitlines() if line.startswith("ssh-arg=<")]
        self.assertEqual(args[:4], ["-o", "BatchMode=yes", "-o", "TCPKeepAlive=yes"], result.stderr)
        self.assertEqual(args[14:18], ["-o", f"ControlPath={control_dir}/%C", "dummy", "rsync"], result.stderr)
        self.assertNotIn("ssh", args)

    def test_round_loop_stops_when_cleanup_cannot_be_verified(self):
        runner = (SCRIPTS / "runall_five.sh").read_text()
        tail = runner[runner.index("\nround_failures=0\n"):]
        command = """
set -euo pipefail
RUNALL_SUITE=fastsd_abba REPORT_TITLE=FASTSD-ABBA
ROUNDS=('fastsd_h1_A1 fastsd h1' 'fastsd_no_prefetch_B1 fastsd-noprefetch disabled')
REPORT=/unused ROOT=/unused RUN_TAG=trial TARGET_GAMMA=4 RUN_GAMMA=4 RUN_BUDGET=32 RUN_KV_BUDGET_MB=6144 TOTAL_REQUESTS=164
TARGET_ATTENTION_BACKEND=npu_fused_varlen
LOCAL_PY=report_stub
log() { echo "$*" >&2; }
run_round() { echo "$1 $KV_PREFETCH_IMPLEMENTATION"; return 1; }
stop_round() { return 1; }
cleanup_jobs() { return 0; }
sha256sum() { return 0; }
report_stub() { echo report; }
"""
        with tempfile.TemporaryDirectory() as directory:
            command += '\nREPORT="$1"\n' + tail
            result = subprocess.run(["bash", "-c", command, "runner-test", directory],
                                    capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(result.stdout.splitlines(), ["trial_fastsd_h1_A1 h1", "report"])
        self.assertIn("could not verify cleanup; stopping remaining rounds", result.stderr)

    def test_disjoint_shards_keep_source_order(self):
        with tempfile.TemporaryDirectory() as directory:
            source = ROOT / "data/humaneval.jsonl"
            for counts in ([31, 31, 102], [31, 31, 51, 51]):
                with self.subTest(counts=counts):
                    output = Path(directory) / str(len(counts))
                    subprocess.run([sys.executable, SCRIPTS / "shard_humaneval.py", source, output,
                                    *map(str, counts)], check=True)
                    full = (output / "all/humaneval.jsonl").read_text().splitlines()
                    shards = [(output / f"node{node}/humaneval.jsonl").read_text().splitlines()
                              for node in range(1, len(counts) + 1)]
                    self.assertEqual([len(shard) for shard in shards], counts)
                    self.assertEqual([row for shard in shards for row in shard], full)
                    self.assertEqual(full, source.read_text().splitlines())
                    self.assertEqual(len({json.loads(row)["task_id"] for row in full}), 164)

    def test_four_node_round_starts_waits_stops_and_collects(self):
        definitions = (SCRIPTS / "runall_five.sh").read_text().split('\ncd "$ROOT"\n')[0]
        command = definitions + r'''
STATE_DIR="$TEST_ROOT/state"
mkdir -p "$STATE_DIR"
printf 'LOCAL_PY=/bin/true\nN4_HOST=npu\nNPU_PROXY_JUMP=node2\n' > "$STATE_DIR/config.env"
N1_DATA_PATH=shard1 N2_DATA_PATH=shard2 N3_DATA_PATH=shard3 N4_DATA_PATH=shard4
ssh() {
  printf 'ssh %s\n' "$*" >> "$TEST_ROOT/trace"
  [[ "$*" != *owned-pids* ]] || return 0
  [[ "$*" != *owns-port* ]] || return 1
  if [[ "$*" == *'status '* ]]; then
    if [[ "$*" == *target.job.json* ]]; then printf 'running\n'; else printf '0\n'; fi
  fi
  if [[ "$*" == *mem_get_info* ]]; then printf '32768\n'; fi
}
export -f ssh
local_python() {
  printf 'local %s\n' "$*" >> "$TEST_ROOT/trace"
  if [[ "$2" == status ]]; then printf '0\n'; fi
}
export -f local_python
scp() {
  local source="${@: -2:1}" dest="${@: -1}"
  printf 'scp %s\n' "$*" >> "$TEST_ROOT/trace"
  [[ "$dest" != */ ]] || dest+="${source##*/}"
  printf '{}\n' > "$dest"
}
rsync() {
  local source="${@: -2:1}" node="${@: -1}"
  printf 'rsync %s\n' "$*" >> "$TEST_ROOT/trace"
  [[ "$node" != *:* ]] || return 0
  node="${node%/}"
  if [[ "$source" == npu:*/target/ ]]; then
    printf '{"fastsd_scheduler":{"metrics_status":"complete","target_backend":"npu","target_attention_backend":"npu_fused_varlen","packed_attention":{"attention_calls":17}}}\n' > "$node/scheduler_metrics.json"
    printf '{}\n' > "$node/idempotency_metrics.json"
    printf 'target ready\n' > "$node/target.log"
    return 0
  fi
  if [[ "$node" == */edge.log ]]; then printf 'edge complete\n' > "$node"; return 0; fi
  printf '{"task_id":"%s","generated_tokens":9,"e2e_ms":100,"ttft_ms":20,"tpot_ms":10,"processing_start_epoch_s":1,"completion_epoch_s":1.1}\n' "${node##*/}" > "$node/edge_metrics_proc0.jsonl"
}
timeout() { shift; "$@"; }
curl() { printf '{"status":"ok"}\n'; }
check_edge_cpu() { return 0; }
check_host_port() { printf 'port %s %s %s\n' "$1" "$4" "${7:-127.0.0.1}" >> "$TEST_ROOT/trace"; }
kill_tunnel_port() { printf 'cleanup %s %s\n' "$1" "$4" >> "$TEST_ROOT/trace"; }
mkdir -p "$N1_EXP_ROOT/logs"
touch "$N1_EXP_ROOT/logs/trial_fastsd_h1_A1.edge.log"
sync_all
run_round trial_fastsd_h1_A1 "$TARGET_GAMMA" "$RUN_BUDGET" fastsd 0 0 1 0 "$RUN_KV_BUDGET_MB"
curl() { printf '{"status": "failed", "worker_alive": false}\n'; }
wait_status=0
wait_edges trial_fastsd_h1_A1 || wait_status=$?
[[ "$wait_status" == 2 ]]
'''
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = dict(os.environ, TEST_ROOT=directory, RUN_TAG="test", REPORT_ROOT=directory,
                       SSH_CONTROL_DIR=str(root / "ssh-control"), RUNALL_SUITE="arrival",
                       GPU_HOST="target", TARGET_GPU="0", N2_HOST="node2", N3_HOST="node3", N4_HOST="npu",
                       N2_REPO="/edge2", N3_REPO="/edge3", N4_REPO="/edge4", N1_PY="local_python", LOCAL_PY=sys.executable,
                       N4_PY="/npu/python", N1_EXP_ROOT=str(root / "edge1"), N4_EXP_ROOT="/edge4/runtime/node4",
                       N1_DRAFTS="20", N2_DRAFTS="16", N3_DRAFTS="44", N4_DRAFTS="48",
                       N1_REQUESTS="31", N2_REQUESTS="31", N3_REQUESTS="51", N4_REQUESTS="51", EDGE_THREADS="4",
                       PORT_BASE="41003", TUNNEL_BASE="41004", MANUAL_TUNNEL="0", SKIP_SYNC="0", TARGET_BACKEND="npu")
            result = subprocess.run(["bash", "-c", command, "four-node-test",
                                     "--gamma", "8", "--n1-gamma", "4", "--n3-gamma", "16", "--n4-gamma", "12",
                                     "--batch-size", "12", "--token-budget", "204", "--temperature", "0.3",
                                     "--verify-method", "rejection", "--draft-top-k", "32", "--kv-cache-budget", "3G",
                                     "--prefetch-chunk-kib", "2048"], env=env, capture_output=True, text=True, timeout=8)
            self.assertEqual(result.returncode, 0, result.stderr)
            trace = (root / "trace").read_text()
            jobs = (root / "state/jobs.tsv").read_text()
            self.assertEqual(jobs.count("tunnel.job.json"), 2)
            self.assertRegex(trace, r"local .*ssh_tunnel_guard.sh npu 41004 41003 2 0.0.0.0 node2")
            self.assertRegex(trace, r"node2 .*ssh_tunnel_guard.sh npu 41003 41003 2 127.0.0.1 none")
            self.assertRegex(trace, r"node3 .*TARGET_URL=http://202.199.13.149:41004 .*client.sh fastsd")
            self.assertRegex(trace, r"-J node2 npu .*INSTANCES=48 .*EDGE_THREADS=4 .*EDGE_MANAGED_TUNNEL=1 TARGET_URL=http://127.0.0.1:41003")
            self.assertRegex(trace, r"-J node2 npu .*TARGET_BACKEND=npu FASTSD_TARGET_DEVICE=npu:0 ASCEND_RT_VISIBLE_DEVICES=0")
            self.assertIn("TARGET_ATTENTION_BACKEND=npu_fused_varlen", trace)
            self.assertRegex(trace, r"local .*BATCH_SIZE=12 GAMMA=4 FASTSD_WORKER_GAMMAS= TOKEN_BUDGET=204 .*client.sh fastsd")
            self.assertRegex(trace, r"node2 .*BATCH_SIZE=12 GAMMA=8 FASTSD_WORKER_GAMMAS= TOKEN_BUDGET=204 .*client.sh fastsd")
            self.assertRegex(trace, r"node3 .*BATCH_SIZE=12 GAMMA=16 FASTSD_WORKER_GAMMAS= TOKEN_BUDGET=204 .*client.sh fastsd")
            self.assertRegex(trace, r"-J node2 npu .*BATCH_SIZE=12 GAMMA=12 FASTSD_WORKER_GAMMAS= TOKEN_BUDGET=204 .*client.sh fastsd")
            self.assertRegex(trace, r"-J node2 npu .*BATCH_SIZE=12 GAMMA=16 TOKEN_BUDGET=204 .*serve.sh fastsd")
            self.assertEqual(trace.count("TEMPERATURE=0.3 TOP_K=0 TOP_P=1 DRAFT_TOP_K=32 VERIFY_METHOD=rejection"), 5)
            self.assertIn("KV_RESIDENCY_BUDGET_MB=3072", trace)
            self.assertIn("KV_PREFETCH_CHUNK_KB=2048", trace)
            self.assertRegex(trace, r"rsync .*'-J' 'node2'.*npu:/dev/shm/fastsd_exp/target/trial_fastsd_h1_A1/target/")
            self.assertRegex(trace, r"-J node2 npu .*ASCEND_RT_VISIBLE_DEVICES=0 /npu/python .*mem_get_info.* npu:0")
            self.assertNotIn("nvidia-smi", trace)
            self.assertRegex(trace, r"-J node2 npu .* status /edge4/runtime/node4/trial_fastsd_h1_A1/edge.job.json")
            self.assertRegex(trace, r"-J node2 npu .* stop /edge4/runtime/node4/trial_fastsd_h1_A1/edge.job.json")
            self.assertIn("port local 41004 0.0.0.0", trace)
            self.assertIn("cleanup node2 41003", trace)
            self.assertNotIn("cleanup node3", trace)
            self.assertIn("npu:/edge4/runtime/node4/trial_fastsd_h1_A1/edge/", trace)
            self.assertIn("npu:/edge4/scripts/zjh_ab/", trace)
            self.assertIn("npu:/edge4/src/", trace)
            self.assertIn("npu:/edge4/cloud/", trace)
            self.assertIn("npu:/edge4/scripts/monitor_gpu_power.py", trace)
            condition = root / "test/trial_fastsd_h1_A1"
            self.assertEqual(len(list((condition / "edge").glob("edge_metrics_proc0_node*.jsonl"))), 4)
            self.assertEqual(json.loads((condition / "edge/edge_metrics_proc0_node4.jsonl").read_text())["task_id"], "node4")
            self.assertTrue((condition / "raw/node4/edge.log").is_file())
            self.assertTrue((condition / "target/energy_metrics.json").is_file())
            report = root / "report.json"
            subprocess.run([sys.executable, SCRIPTS / "accept.py", condition,
                            "--expected-requests", "4", "--expected-attention-backend", "npu_fused_varlen",
                            "--json-output", report], capture_output=True, check=True)
            row = json.loads(report.read_text())[0]
            self.assertTrue(row["complete"])
            self.assertTrue(row["attention_backend_verified"])
            self.assertEqual(row["power_status"], "unavailable_npu")
            (condition / "target/target.log").write_text("RuntimeError: NPU out of memory\n")
            subprocess.run([sys.executable, SCRIPTS / "accept.py", condition,
                            "--expected-requests", "4", "--json-output", report], capture_output=True, check=True)
            self.assertTrue(json.loads(report.read_text())[0]["oom"])

    def test_accept_resolves_sibling_target_and_rejects_failed_or_unverified_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            condition = root / "fastsd"
            edge, target = condition / "edge", root / "target"
            edge.mkdir(parents=True)
            target.mkdir()
            (edge / "edge_metrics_proc0.jsonl").write_text('{"task_id":"HumanEval/0"}\n')
            metrics_path = target / "scheduler_metrics.json"
            scheduler = dict(metrics_status="complete", target_backend="npu",
                             target_attention_backend="npu_fused_varlen", packed_attention={"attention_calls": 1})
            metrics_path.write_text(json.dumps({"fastsd_scheduler": scheduler}))
            self.assertTrue(summarize(str(condition), 1, "npu_fused_varlen")["complete"])
            self.assertEqual(summarize(str(condition), 2, "npu_fused_varlen")["status"], "incomplete")

            scheduler["metrics_status"] = "partial"
            metrics_path.write_text(json.dumps({"fastsd_scheduler": scheduler}))
            self.assertEqual(summarize(str(condition), 2, "npu_fused_varlen")["status"], "failed")

            scheduler.update(metrics_status="complete", target_attention_backend="sdpa_per_sequence")
            metrics_path.write_text(json.dumps({"fastsd_scheduler": scheduler}))
            row = summarize(str(condition), 1, "npu_fused_varlen")
            self.assertFalse(row["attention_backend_verified"])
            self.assertEqual(row["status"], "failed")

            scheduler.update(target_attention_backend="npu_fused_varlen", packed_attention={"attention_calls": 0})
            metrics_path.write_text(json.dumps({"fastsd_scheduler": scheduler}))
            self.assertFalse(summarize(str(condition), 1, "npu_fused_varlen")["attention_backend_verified"])

            (condition / "target").mkdir()
            self.assertIn("TARGET_MISSING", summarize(str(condition), 1, "npu_fused_varlen")["issues"])

    def test_cpu_preflight_warns_or_blocks_when_node4_has_no_spare_cores(self):
        definitions = (SCRIPTS / "runall_five.sh").read_text().split('\ncd "$ROOT"\n')[0]
        command = definitions + '\nremote_command() { echo "npu-host 192 0.75"; }\ncheck_cpu_host node4 npu 48\n'
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ, GPU_HOST="target", N2_HOST="node2", N3_HOST="node3",
                       GPU_REPO="unused", N2_REPO="unused", N3_REPO="unused", TARGET_GPU="0", TARGET_ON_N2="0",
                       SSH_CONTROL_DIR=directory, EDGE_THREADS="4", CPU_RESERVE_CORES="4")
            for warn_only, status in (("1", "WARN_OVERLOAD"), ("0", "BLOCKED_OVERLOAD")):
                result = subprocess.run(["bash", "-c", command], env=dict(env, CPU_LOAD_WARN_ONLY=warn_only),
                                        capture_output=True, text=True, timeout=5)
                self.assertEqual(result.returncode, int(warn_only == "0"), result.stderr)
                self.assertIn(f"host=npu-host nproc=192 load1=0.75 free_cores_est=191.25 required=192 (48*4) reserve=4 status={status}", result.stdout)

    def test_serve_modes_forward_budget_sampling_and_prefetch_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            for case, implementation, prefetch in (
                ("ar", "h1", False), ("sd-cpu", "h1", False), ("fastsd", "h1", True),
                ("fastsd-noprefetch", "h1", False),
            ):
                with self.subTest(case=case, implementation=implementation):
                    budget = "0" if case == "ar" else "6144"
                    env = dict(os.environ, NODE2_PY="/bin/echo", MEASURE_ENERGY="1", POWER_MONITOR="0",
                               EXP_ROOT=directory, RUN_NAME=case, TARGET_GPU="0", TARGET_TP_SIZE="1",
                               TARGET_TP_GPUS="0", KV_RESIDENCY_BUDGET_MB=budget, DRAFT_MODEL="draft",
                               KV_PREFETCH_IMPLEMENTATION=implementation, TEMPERATURE="0.7", TOP_K="10", TOP_P="0.9")
                    flags = shlex.split(subprocess.check_output(["bash", self.serve_script(directory), case],
                                                               env=env, text=True))
                    self.assertIn("--kv_prefetch" if prefetch else "--no-kv_prefetch", flags)
                    self.assertIn("--measure_energy", flags)
                    self.assertEqual("--draft_model" in flags, case != "ar")
                    for flag, value in (("--target_tp_gpus", "0"), ("--kv_residency_budget_mb", budget),
                                        ("--kv_prefetch_implementation", implementation),
                                        ("--temp", "0.7"), ("--top_k", "10"), ("--top_p", "0.9")):
                        self.assertEqual(flags[flags.index(flag) + 1], value)

    def test_serve_cuda_tp_runs_torchrun_with_remapped_devices(self):
        with tempfile.TemporaryDirectory() as directory:
            launcher = Path(directory) / "torchrun"
            launcher.write_text('#!/bin/bash\nprintf "%s\\n" "$CUDA_VISIBLE_DEVICES" "$FASTSD_TARGET_DEVICE" "$TARGET_TP_GPUS" "$@"\n')
            launcher.chmod(0o755)
            python = Path(directory) / "python"
            python.symlink_to(sys.executable)
            env = dict(os.environ, NODE2_PY=str(python), POWER_MONITOR="0", FASTSD_FINAL_METRICS="0",
                       EXP_ROOT=directory, TARGET_BACKEND="cuda", FASTSD_TARGET_DEVICE="",
                       TARGET_TP_SIZE="2", TARGET_TP_GPUS="2,3")
            for mode, port in (("ar", "29517"), ("sd-cpu", "0"), ("fastsd", "0")):
                with self.subTest(mode=mode, port=port):
                    result = subprocess.run(["bash", self.serve_script(directory), mode],
                                            env=dict(env, TP_MASTER_PORT=port),
                                            check=True, text=True, capture_output=True)
                    flags = result.stdout.splitlines()
                    self.assertEqual(flags[:3], ["2,3", "cuda:0", "0,1"])
                    self.assertIn("--nproc_per_node=2", flags)
                    self.assertIn("--master_addr=127.0.0.1", flags)
                    self.assertIn(f"--master_port={port}", flags)
                    self.assertEqual("--rdzv_endpoint=127.0.0.1:0" in flags, port == "0")
                    self.assertIn("cloud/cloud_service.py", flags)
                    self.assertEqual(flags[flags.index("--target_tp_gpus") + 1], "0,1")

    def test_serve_npu_tp_uses_torchrun_with_visible_ordinals(self):
        with tempfile.TemporaryDirectory() as directory:
            launcher = Path(directory) / "torchrun"
            launcher.write_text('#!/bin/bash\nprintf "%s\\n" "$ASCEND_RT_VISIBLE_DEVICES" "$FASTSD_TARGET_DEVICE" "$TARGET_TP_GPUS" "$@"\n')
            launcher.chmod(0o755)
            python = Path(directory) / "python"
            python.symlink_to(sys.executable)
            env = dict(PATH=os.environ["PATH"], NODE2_PY=str(python), POWER_MONITOR="0",
                       EXP_ROOT=directory, TARGET_BACKEND="npu", TARGET_TP_SIZE="2", TARGET_TP_GPUS="5,7")
            flags = subprocess.check_output(["bash", self.serve_script(directory), "fastsd"],
                                            env=env, text=True).splitlines()
            self.assertEqual(flags[:3], ["5,7", "npu:0", "0,1"])
            self.assertIn("--nproc_per_node=2", flags)
            self.assertIn("cloud/cloud_service.py", flags)

    def test_serve_npu_backend_passes_npu_device_to_cloud(self):
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ, NODE2_PY="/bin/echo", POWER_MONITOR="0", EXP_ROOT=directory,
                       TARGET_BACKEND="npu", SESSION_IDLE_TIMEOUT="90", FASTSD_TARGET_DEVICE="", TARGET_TP_SIZE="1", TARGET_TP_GPUS="3",
                       TARGET_ATTENTION_BACKEND="npu_fused_varlen", RUN_NAME="trial")
            flags = shlex.split(subprocess.check_output(["bash", self.serve_script(directory), "fastsd"], env=env, text=True))
            self.assertEqual(flags[flags.index("--target_device") + 1], "npu:0")
            self.assertEqual(flags[flags.index("--target_attention_backend") + 1], "npu_fused_varlen")
            self.assertEqual(flags[flags.index("--session_idle_timeout") + 1], "90")
            self.assertEqual(Path(flags[flags.index("--exp_name") + 1]), Path(directory) / "trial/target")

    def test_sharder_rejects_duplicates_and_wrong_counts_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            source.write_text('{"task_id": "a", "prompt": "sample"}\n' * 2)
            with self.assertRaisesRegex(ValueError, "duplicate sample ID"):
                shard_humaneval(source, root / "shards", (1, 1, 1))
            source.write_text('{"task_id": "a", "prompt": "sample"}\n')
            with self.assertRaisesRegex(ValueError, "expected 3 samples, found 1"):
                shard_humaneval(source, root / "shards", (1, 1, 1))
            self.assertFalse((root / "shards").exists())

    def test_four_condition_report_includes_timing_coverage_and_energy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for method in METHODS:
                target = root / f"trial_{method}" / "target"
                edge = target.parent / "edge"
                target.mkdir(parents=True)
                edge.mkdir()
                no_offload = method == "ar"
                prefetch = method == "fastsd"
                (target / "scheduler_metrics.json").write_text(json.dumps({} if no_offload else {
                    "cache_transfers": {"h2d_bytes": 2048, "d2h_bytes": 1024, "copies": 2,
                                        "kv_transfer_h2d_samples": 1, "kv_transfer_h2d_total_s": .006,
                                        "kv_transfer_h2d_avg_s": .006},
                    "kv_residency": {"mode": "active", "activation_mode": "eager",
                                     "budget_bytes": 1000, "residency_evictions": 3},
                    "prefetch_ready_hit": int(prefetch),
                    "prefetch_copy_ms": 1.0 if prefetch else 0.0,
                    "prefetch_copy_count": int(prefetch),
                }))
                (target / "energy_metrics.json").write_text(json.dumps({
                    "system_energy_j": 125.0, "sampled_gpu_indices": [0], "energy_source": "nvml_total_energy",
                }))
                for node in range(1, 2 if no_offload else 3):
                    record = {"task_id": str(node), "generated_tokens": 9, "e2e_ms": 100,
                              "ttft_ms": 20, "tpot_ms": 10, "processing_start_epoch_s": 1,
                              "completion_epoch_s": 1.1,
                              "io_stall_available": not no_offload, "io_stall_restore_count": 1,
                              "io_stall_count": int(node == 1), "io_stall_ms_total": 4.0 if node == 1 else 0.0,
                              "exposed_h2d_stall_ms": 4.0 if node == 1 else 0.0}
                    (edge / f"edge_metrics_proc0_node{node}.jsonl").write_text(json.dumps(record) + "\n")
                if no_offload:
                    record.update(task_id="2", ttft_fallback_to_e2e=True, ttft_ms=100, tpot_ms=0,
                                  queue_wait_ms=80, latency_source="edge_stream")
                    with (edge / "edge_metrics_proc0_node1.jsonl").open("a") as stream:
                        stream.write(json.dumps(record) + "\n")
                    (edge / "edge_metrics_summary_node1.json").write_text(json.dumps({"active_edge_workers": 1}))
            report = root / "report.json"
            text = subprocess.check_output([sys.executable, SCRIPTS / "accept.py", root,
                                            "--expected-requests", "2", "--json-output", report], text=True)
            rows = json.loads(report.read_text())

        self.assertEqual([row["method"] for row in rows], list(METHODS))
        self.assertTrue(all(row["same_tasks"] and row["complete"] for row in rows))
        self.assertTrue(all(row["tok_per_s"] > 0 and row["energy_j"] == 125.0 for row in rows))
        self.assertEqual(rows[0]["ttft_fallback_count"], 1)
        self.assertEqual(rows[0]["queue_wait_ms"], {"count": 1, "p50": 80, "p95": 80})
        self.assertEqual(rows[0]["active_edge_workers"], 1)
        self.assertEqual(rows[1]["queue_wait_ms"], {"count": 0, "p50": None, "p95": None})
        self.assertIn("AR queue wait (ms)", text)
        self.assertIsNone(rows[0]["io_stall"]["total_ms"])
        self.assertEqual(rows[2]["kv_transfer_timing"]["h2d"]["total_ms"], 6.0)
        self.assertEqual(rows[2]["kv_transfer_timing"]["prefetch_copy"]["avg_ms"], 1.0)
        self.assertEqual(rows[2]["io_stall"]["avg_ms"], 2.0)
        self.assertEqual(rows[2]["evictions"], 3)
        self.assertEqual(rows[2]["ready_hit"], 1)
        self.assertEqual(rows[2]["kv_budget_bytes"], 1000)
        self.assertIn("policy=eager mode=active budget=1000.0B", text)
        self.assertIn("gpus=[0]", text)


if __name__ == "__main__":
    unittest.main()
