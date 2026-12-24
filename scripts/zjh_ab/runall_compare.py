#!/usr/bin/env python3
"""Compare five FastSD variants on one workload."""

import argparse
import json
import math
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.specedge.integration.settings import OFFICIAL, OFFICIAL_OOM, check_comparison_sampling
from scripts import eval_suite
from scripts.zjh_ab.latency_percentiles import read_records, successful, write_report
from src.evaluation import DATASET_FILES


from src.experiment_methods import METHODS, canonical_method

MANAGED_JOB = "scripts/zjh_ab/managed_job.py"
GPU_PROBE = """
import ctypes
import subprocess
import sys
from uuid import UUID

import torch

device = torch.device(sys.argv[1])
if device.type != 'cuda':
    raise ValueError('arrival sweep requires a CUDA target')
properties = torch.cuda.get_device_properties(device)
gpu_uuid = getattr(properties, 'uuid', None)
if not gpu_uuid:
    try:
        driver = ctypes.CDLL('libcuda.so.1')
        handle = ctypes.c_int()
        raw_uuid = (ctypes.c_ubyte * 16)()
        logical_index = device.index if device.index is not None else torch.cuda.current_device()
        if driver.cuDeviceGet(ctypes.byref(handle), logical_index) == 0:
            if driver.cuDeviceGetUuid(ctypes.byref(raw_uuid), handle) == 0:
                gpu_uuid = UUID(bytes=bytes(raw_uuid))
    except (OSError, AttributeError):
        pass
command = ['nvidia-smi', '--query-gpu=index,uuid,memory.free', '--format=csv,noheader,nounits']
if gpu_uuid:
    gpu_uuid = str(gpu_uuid)
    command += ['-i', gpu_uuid if gpu_uuid.startswith('GPU-') else 'GPU-' + gpu_uuid]
rows = subprocess.check_output(command, text=True, timeout=10).splitlines()
if len(rows) != 1:
    raise RuntimeError('could not uniquely resolve the target CUDA device to an nvidia-smi GPU')
print(rows[0])
"""


def env_command(values, command):
    return ["env", *(f"{key}={value}" for key, value in values.items()), *command]


def build_commands(config, layout, manifest, method, timeout):
    execution = layout["execution"]
    topology, generation, dataset = (config[key] for key in ("topology", "generation", "dataset"))
    settings = eval_suite.specedge_settings(config) if method == "specedge" else config.get("specedge", {})
    models = eval_suite.resolve_models(config)
    target_python, edge_python = (execution[key] for key in ("node2_target_python", "node3_edge_python"))
    draft_threads = topology.get("draft_threads", 2)
    thread_env = {key: draft_threads for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TORCH_NUM_THREADS")}
    cpu_prefix, _ = eval_suite.shell_prefix(topology.get("cpu_prefix"))
    cpu_prefix = shlex.split(cpu_prefix)
    gpu_env = {}
    target_device = (settings.get("target_devices") or [topology["specedge_target_device"]])[0]
    if method != "specedge":
        target_device = topology.get("standard_sd_target_device", topology["specedge_target_device"])
    target_backend = target_device.split(":", 1)[0]
    if "target_visible_gpus" in topology:
        if target_backend == "npu":
            gpu_env["ASCEND_RT_VISIBLE_DEVICES"] = topology["target_visible_gpus"]
        elif target_backend == "cuda":
            gpu_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            gpu_env["CUDA_VISIBLE_DEVICES"] = topology["target_visible_gpus"]
    if method == "specedge":
        port = int(topology.get("specedge_port", 18000))
        bind = topology.get("specedge_bind_host", "127.0.0.1")
        target = env_command(gpu_env, [execution["node2_specedge_python"], "-O", "baselines/specedge/integration/server.py",
                                      "--config", str(layout["node2_specedge_config_linux"]), "--host", bind, "--port", str(port)])
        edge = env_command(thread_env, [*cpu_prefix, execution["node3_specedge_python"],
                           "baselines/specedge/integration/client_host.py", "--config", str(layout["specedge_config"])])
        raw = layout["node2_root"] / "specedge" / "raw" / config["run_id"]
        return target, edge, raw, port

    port = int(topology.get("target_port", 18001))
    address = topology.get("target_host", "127.0.0.1")
    fastsd, ar = method in METHODS, method == "ar"
    if fastsd and "wait_lambda" in topology:
        coefficient = topology["wait_lambda"]
        if (isinstance(coefficient, bool) or not isinstance(coefficient, (int, float))
                or not math.isfinite(coefficient) or coefficient < 0):
            raise ValueError("topology.wait_lambda must be a finite non-negative number")
        gpu_env.update(FASTSD_WAIT_LAMBDA=coefficient, FASTSD_WAIT_LINEAR_UNTIL_S=0, FASTSD_WAIT_LINEAR_ALPHA="")
    profile = ["--profile", "custom", "--server_sched_mode", "fastsd"] if fastsd else [
        "--profile", "vanilla", "--server_sched_mode", "vanilla", "--scheduler_policy", "fcfs",
    ]
    switches = ["--enable_pipeline", "--enable_proactive_draft", "--enable_latency_priority", "--overlap_prefill_first_draft"] if fastsd else [
        "--no-enable_pipeline", "--no-enable_proactive_draft", "--no-enable_latency_priority", "--no-overlap_prefill_first_draft",
    ]
    if fastsd:
        switches = ["--enable_pipeline", "--enable_proactive_draft", "--enable_latency_priority",
                    "--no-overlap_prefill_first_draft", "--validate_chain", "--predicted_pool",
                    "--scheduler_policy", "fifo" if method == "fastsd_fifo" else "legacy",
                    "--kv_prefetch_implementation", "h1",
                    "--no-kv_prefetch" if method.endswith("_noprefetch") else "--kv_prefetch",
                    "--kv_residency_victim_policy", "lru" if method.startswith("fastsd_lru") else "cost_minus_idle_descending"]
        if method.startswith("fastsd_lru") and not round(float(topology.get("fastsd_kv_budget_gb", 0)) * 1024):
            raise ValueError("LRU variants require a positive KV budget")
    else:
        switches += ["--no-kv_prefetch", "--kv_residency_victim_policy", "lru"]
    common = [
        "--dataset", dataset["name"], "--target_model", models["target"], "--max_tokens", generation["max_new_tokens"],
        "--temp", generation["temperature"], "--top_p", generation["top_p"],
        "--top_k", generation["top_k"], "--seed", generation["seed"], "--gamma", generation["gamma"],
        "--verify_method", generation["verify_method"],
        "--draft_top_k", generation.get("draft_top_k", 64), "--stop_policy", "eos",
        "--num_drafts", manifest["instances"], "--batch_size", topology.get("batch_size", 4),
        "--token_budget", topology.get("token_budget", 512), "--kv_batch_mode", "varlen",
        *profile, *switches,
    ]
    raw = layout["node2_root"] / method / "target"
    tokenizer = settings.get("tokenizer", config["models"].get("tokenizer", models["target"]))
    if ar:
        gpu_env["FASTSD_COMPARISON_TOKENIZER"] = tokenizer
    target = env_command({**gpu_env, "CLOUD_SERVICE_HOST": topology.get("target_bind_host", "127.0.0.1"),
                          "CLOUD_SERVICE_PORT": port, "FASTSD_TARGET_MODE": "ar" if ar else "speculative",
                          "FASTSD_REQUEST_TIMEOUT_S": timeout, "KV_PREFETCH_IMPLEMENTATION": "h1"}, [
        target_python, "cloud/cloud_service.py", *common, "--exp_name", str(raw),
        "--target_device", target_device,
        "--target_dtype", generation.get("target_dtype", settings.get("target_dtype", "float16")),
        "--kv_residency_budget_mb", 0 if ar else round(float(topology.get("fastsd_kv_budget_gb", 0)) * 1024),
        "--kv_prefetch_mode", "overlap",
        "--measure_energy" if topology.get("measure_energy", True) else "--no-measure_energy",
        *(["--temp", 0, "--top_p", 1, "--verify_method", "greedy"] if ar else ["--draft_model", models["node2_draft"]]),
    ])
    devices = eval_suite.specedge_draft_devices(topology)
    cpu_draft = all(device == "cpu" for device in devices)
    if not cpu_draft and not ar:
        ordinals = [int(device.removeprefix("cuda:")) for device in devices]
        first, count = min(ordinals), len(set(ordinals))
        if ordinals != [first + index % count for index in range(len(devices))]:
            raise ValueError("CUDA draft devices must be in contiguous round-robin order")
        placement = ["--no-edge_use_cpu", "--edge_gpus", count, "--edge_gpu_start", first]
    else:
        placement = ["--edge_use_cpu"]
    draft_tokenizer = settings.get("draft_tokenizer", config["models"].get("draft_tokenizer", models["node3_draft"]))
    edge = env_command({**thread_env, "FASTSD_COMPARISON_TOKENIZER": tokenizer,
                        "FASTSD_COMPARISON_DRAFT_TOKENIZER": draft_tokenizer}, [
        *cpu_prefix, edge_python, "edge/edge.py", *common, "--case", method,
        "--specedge-comparison", "--server_url", f"http://{address}:{port}", "--request_timeout", str(timeout),
        "--dataset_file", str(layout["canonical"]), "--workload_hash", manifest["workload_hash"],
        "--exp_name", str(layout["local_root"] / method / "edge"), "--max_tasks_per_draft", "0", "--mt_bench_turns", "1",
        "--arrival_distribution", dataset["arrival_distribution"], "--arrival_rate", dataset["arrival_rate_rps"],
        "--arrival_seed", dataset["arrival_seed"], "--edge_threads", draft_threads, *placement,
        *([] if ar else ["--draft_model", models["node3_draft"], "--draft_dtype", settings.get("draft_dtype", "auto"),
                         "--warmup_requests", topology.get("warmup_requests", 0)]),
    ])
    return list(map(str, target)), list(map(str, edge)), raw, port


class CleanupError(RuntimeError):
    pass


def execute_round(args, config, layout, method, commands, ssh):
    target, edge, raw, port = commands
    execution, root = layout["execution"], layout["local_root"]
    remote = bool(args.target_ssh)
    target_repo = execution["node2_repo"]
    host = config["topology"].get("target_host", "127.0.0.1")
    if method == "specedge":
        host = config["topology"].get("specedge_host", f"{host}:{port}").rsplit(":", 1)[0]
    remote_state = layout["node2_root"] / method / "target_job"
    edge_state = root / method / "edge_job"
    collected = root / method / "target_collected" if remote else Path(raw)
    target_job = [execution["node2_target_python"], str(Path(target_repo) / MANAGED_JOB)]
    edge_job = [sys.executable, MANAGED_JOB]
    sample_gpu = getattr(args, "methods", None) == "fastsd"
    monitor_state = remote_state.parent / "gpu_job"

    def target_call(command, **kwargs):
        argv = [*ssh, "--", args.target_ssh, shlex.join(command)] if remote else command
        return subprocess.run(argv, cwd=target_repo if not remote else ROOT, timeout=60, **kwargs)

    target_call([*target_job, "check-port", str(port)], check=True)
    target_backend = "cuda"
    if sample_gpu:
        if remote:
            check = target_call(["test", "!", "-e", str(layout["node2_root"])])
            if check.returncode:
                raise RuntimeError(f"could not verify fresh target run directory: {layout['node2_root']}")
        device = target[target.index("--target_device") + 1]
        target_backend = device.split(":", 1)[0]
        if target_backend not in {"cuda", "npu"}:
            raise ValueError(f"target power and utilization sampling unavailable for {device}")
        gpu_env = [value for value in target if value.startswith(
            ("CUDA_VISIBLE_DEVICES=", "CUDA_DEVICE_ORDER=", "ASCEND_RT_VISIBLE_DEVICES="))]
        probe_code = GPU_PROBE if target_backend == "cuda" else (
            "import sys, torch_npu\n"
            "from src.gpu_device_mapping import resolve_npu_indices\n"
            "device = sys.argv[1]\n"
            "index, = resolve_npu_indices(device)\n"
            "free, _ = torch_npu.npu.mem_get_info(device)\n"
            "print(f'{index},{device},{free // 1048576}')\n"
        )
        probe = target_call(["env", *gpu_env, target_job[0], "-c", probe_code, device],
                            stdout=subprocess.PIPE, text=True)
        if probe.returncode:
            raise RuntimeError(f"target GPU preflight failed for {device} (exit={probe.returncode})")
        gpu_info = probe.stdout.strip()
        gpu_index = str(int(gpu_info.split(",", 1)[0]))
        print(f"Target {target_backend} (index, device identity, free MiB): {gpu_info}", flush=True)
    if remote and method == "specedge":
        remote_yaml = layout["node2_specedge_config_linux"]
        target_call(["mkdir", "-p", str(remote_yaml.parent)], check=True)
        with layout["node2_specedge_config"].open("rb") as source:
            subprocess.run([*ssh, "--", args.target_ssh, f"cat > {shlex.quote(str(remote_yaml))}"],
                           stdin=source, check=True, timeout=60)

    edge_started = False
    monitor_started = False
    ready = False
    try:
        target_call([*target_job, "start", "--state", str(remote_state), "--log", str(raw / "target.log"),
                     "--cwd", target_repo, "--", *target], check=True)
        deadline = time.monotonic() + args.startup_timeout
        while time.monotonic() < deadline:
            state = target_call([*target_job, "status", str(remote_state)], check=True, capture_output=True, text=True).stdout.strip()
            if state != "running":
                raise RuntimeError(f"target exited before readiness (status={state})")
            try:
                if method == "specedge":
                    with socket.create_connection((host, port), timeout=2):
                        ready = True
                else:
                    with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=2) as response:
                        ready = json.load(response).get("status") == "ok"
            except (OSError, urllib.error.URLError):
                ready = False
            if ready and target_call([*target_job, "owns-port", str(remote_state), str(port)]).returncode == 0:
                break
            time.sleep(2)
        else:
            raise TimeoutError(f"target readiness timed out at {host}:{port}")

        if sample_gpu:
            monitor_started = True
            target_call([*target_job, "start", "--state", str(monitor_state), "--log", str(raw / "gpu_monitor.log"),
                         "--cwd", target_repo, "--", target_job[0], "scripts/monitor_gpu_power.py",
                         "--backend", target_backend, "--gpus", gpu_index, "--interval-ms", "1000", "--print-every-s", "0",
                         "--output", str(raw / "gpu_samples.csv")], check=True)
        edge_started = True
        subprocess.run([*edge_job, "start", "--state", str(edge_state), "--log", str(edge_state.parent / "edge.log"),
                        "--cwd", str(ROOT), "--", *edge], check=True)
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            state = subprocess.check_output([*edge_job, "status", str(edge_state)], text=True).strip()
            if state == "0":
                break
            if state != "running":
                raise RuntimeError(f"edge exited with status={state}")
            target_state = target_call([*target_job, "status", str(remote_state)], check=True, capture_output=True, text=True).stdout.strip()
            if target_state != "running":
                raise RuntimeError(f"target exited during the workload (status={target_state})")
            time.sleep(2)
        else:
            raise TimeoutError(f"{method} client exceeded {args.timeout:g} seconds")
    finally:
        cleanup_errors = []
        actions = []
        if edge_started:
            actions.append((subprocess.run, [*edge_job, "stop", str(edge_state)]))
        if monitor_started:
            actions.append((target_call, [*target_job, "stop", str(monitor_state)]))
        if ready and method != "specedge":
            try:
                owner = target_call([*target_job, "owns-port", str(remote_state), str(port)])
                if owner.returncode == 0:
                    bind_host = config["topology"].get("target_bind_host", "127.0.0.1")
                    local_host = "127.0.0.1" if bind_host == "0.0.0.0" else bind_host
                    local_url = f"http://{local_host}:{port}"
                    curl = ["curl", "--noproxy", "*", "-fsS", "--max-time", "2"]
                    result = target_call([*curl, "-X", "POST", f"{local_url}/exit"], stdout=subprocess.DEVNULL)
                    if result.returncode == 0:
                        deadline = time.monotonic() + 15
                        while time.monotonic() < deadline:
                            health = target_call([*curl, f"{local_url}/health"], capture_output=True, text=True)
                            if health.returncode or not json.loads(health.stdout).get("worker_alive"):
                                break
                            time.sleep(1)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                print(f"target shutdown endpoint failed: {error}", file=sys.stderr)
        actions.extend(((target_call, [*target_job, "stop", str(remote_state), "--grace", "30"]),
                        (target_call, [*target_job, "check-port", str(port), "--wait", "10"])))
        for runner, command in actions:
            try:
                if runner(command).returncode:
                    cleanup_errors.append(shlex.join(command))
            except (OSError, subprocess.SubprocessError) as error:
                cleanup_errors.append(str(error))
        if remote:
            collected.mkdir(parents=True, exist_ok=True)
            try:
                subprocess.run(["rsync", "-a", "--protect-args", "-e", shlex.join(ssh),
                                f"{args.target_ssh}:{raw}/", str(collected)], check=True, timeout=60)
            except (OSError, subprocess.SubprocessError) as error:
                cleanup_errors.append(f"target artifacts: {error}")
        if cleanup_errors:
            raise CleanupError(" | ".join(cleanup_errors))


def validate_requests(root, manifest, method, expected_ids):
    if method == "specedge":
        paths = (root / "specedge" / "requests").glob("client_*_requests.jsonl")
    else:
        paths = (root / method / "edge").glob("edge_metrics_proc*.jsonl")
    records = read_records(paths)
    ids = [str(row.get("sample_id", row.get("task_id"))) for row in records]
    if len(ids) != len(expected_ids) or set(ids) != expected_ids or not all(map(successful, records)):
        raise ValueError(f"incomplete workload: {len(records)} records for {len(expected_ids)} distinct expected tasks")
    if method == "specedge" and any(row.get("method") != manifest["specedge_method"] for row in records):
        raise ValueError("SpecEdge request labels differ from the prepared configuration")


def run(args):
    config = eval_suite.load_config(args.config)
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.run_id) or args.run_id in {".", ".."}:
        raise ValueError("use a fresh run ID containing letters, digits, dots, underscores or hyphens")
    dataset, topology, generation, specedge = (config.setdefault(key, {}) for key in ("dataset", "topology", "generation", "specedge"))
    config.update(run_id=args.run_id, canonical_prompt=True)
    methods = (args.methods,) if getattr(args, "methods", None) else METHODS
    config["specedge_comparison"] = False
    dataset.update(name=args.dataset, data_path=str(args.data_path.resolve()))
    dataset.setdefault("arrival_distribution", "poisson")
    dataset.setdefault("arrival_rate_rps", 1.6)
    dataset.setdefault("arrival_seed", 42)
    if args.max_requests is not None:
        dataset["max_requests"] = args.max_requests
    if args.dataset == "mt_bench" and not dataset.get("fixed_history_path"):
        specedge["mt_bench_turn_policy"] = "first_turn_only"
    check_comparison_sampling(generation["temperature"], generation["top_p"], generation["top_k"], generation.get("verify_method"))
    if generation.get("stop_policy", "eos") != "eos":
        raise ValueError("runall_compare uses EOS stopping for all methods")
    if not 0 < args.timeout or not 0 < args.startup_timeout or args.max_requests == 0:
        raise ValueError("timeouts must be positive and max-requests must be nonzero")
    topology.setdefault("specedge_target_device", "cuda:0")
    if "specedge" in methods:
        specedge_port = int(topology.get("specedge_port", 18000))
        topology.setdefault("specedge_host", f"{topology.get('target_host', '127.0.0.1')}:{specedge_port}")
        if topology["specedge_host"].rsplit(":", 1)[-1] != str(specedge_port):
            raise ValueError("topology.specedge_host port must equal topology.specedge_port")
    layout = eval_suite.output_layout(config)
    execution, root = layout["execution"], layout["local_root"]
    if Path(execution["node3_repo"]).resolve() != ROOT:
        raise ValueError(f"configure the local edge repo path as {ROOT}")
    if not args.target_ssh and Path(execution["node2_repo"]).resolve() != ROOT:
        raise ValueError("set --target-ssh when the target uses a remote checkout")
    root.mkdir(parents=True, exist_ok=False)
    resolved = root / "config.json"
    resolved.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    specedge_method = eval_suite.specedge_settings(config)["method"] if "specedge" in methods else None
    eval_suite.prepare(str(resolved), methods_override=[specedge_method if method == "specedge" else method for method in methods])
    manifest = json.loads(layout["manifest"].read_text(encoding="utf-8"))
    expected_ids = {str(row["sample_id"]) for row in read_records([layout["canonical"]])}
    if not expected_ids:
        raise ValueError("the selected workload is empty")
    commands = {method: build_commands(config, layout, manifest, method, args.timeout) for method in methods}
    rounds = {}
    command_path = root / "runall_commands.txt"
    command_path.write_text("\n\n".join(f"[{method}]\ntarget: {shlex.join(value[0])}\nedge: {shlex.join(value[1])}"
                                        for method, value in commands.items()) + "\n", encoding="utf-8")
    if args.dry_run:
        print(command_path)
        return 0

    with tempfile.TemporaryDirectory(prefix="fastsd-ssh-") as control:
        ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=10",
               "-o", "ControlMaster=auto", "-o", "ControlPersist=30", "-o", f"ControlPath={control}/%C"]
        if args.ssh_key:
            ssh.extend(["-i", str(args.ssh_key.expanduser())])
        for method in methods:
            label = manifest["specedge_method"] if method == "specedge" else method
            print(f"Running {label}", flush=True)
            info = rounds[method] = {"method": label, "status": "complete"}
            stop = False
            try:
                execute_round(args, config, layout, method, commands[method], ssh)
                validate_requests(root, manifest, method, expected_ids)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError, KeyboardInterrupt) as error:
                stop = isinstance(error, (CleanupError, KeyboardInterrupt))
                info.update(status="failed", error=str(error) or type(error).__name__)
                artifact = (root / method / "target_collected" if args.target_ssh else Path(commands[method][2])) / "specedge_run.json"
                if method == "specedge" and label == OFFICIAL and artifact.is_file() and not stop:
                    data = json.loads(artifact.read_text(encoding="utf-8"))
                    if (data.get("method") == OFFICIAL_OOM and data.get("oom") is True
                            and data.get("workload_hash") == manifest["workload_hash"]):
                        info.update(method=OFFICIAL_OOM, status="oom", error=data.get("error"))
                print(f"{info['method']} {info['status']}: {info['error']}", file=sys.stderr)
            (root / "rounds.json").write_text(json.dumps(rounds, indent=2) + "\n", encoding="utf-8")
            write_report(root)
            if stop:
                break
    print(root / "latency_percentiles.txt")
    return int(any(info["status"] == "failed" for info in rounds.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset", required=True, choices=sorted(DATASET_FILES))
    parser.add_argument("--data-path", required=True, type=Path, help="dataset directory or explicit JSONL file")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--methods", type=canonical_method, choices=METHODS, help="run a single FastSD variant")
    parser.add_argument("--target-ssh", help="user@target, omit when the target is local")
    parser.add_argument("--ssh-key", type=Path)
    parser.add_argument("--max-requests", type=int)
    parser.add_argument("--startup-timeout", type=float, default=900)
    parser.add_argument("--timeout", type=float, default=14_400, help="maximum client round duration in seconds")
    parser.add_argument("--dry-run", action="store_true", help="prepare workload and commands without starting services")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f"runall_compare: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
