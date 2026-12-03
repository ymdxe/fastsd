#!/usr/bin/env python3
"""Plan and execute the final FastSD campaign using runall_five on every round."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.run_artifacts import git_sha, sha256, utc_now, write_json_once
from scripts.zjh_ab.final_report import (
    WINDOW_TREND_FIELDS, add_snapshot_goodput, calibrate, campaign_report, collect, csv_write,
    json_file, json_lines, read_csv, read_lock,
)
from scripts.zjh_ab.final_workload import read_dataset, replicate
from src.final_metrics import WINDOW_DEFAULTS, validate_window

STAGES = ("smoke", "main", "calibrate", "scalability", "goodput", "scheduling", "kv", "ablation", "four_methods")
DRAFT_COUNTS = (8, 16, 32, 64, 96, 128, 256)
METHODS = ("ar", "fastsd", "standard_sd", "specedge", "no_prefetch", "no_robin", "no_offload", "lru", "lru_prefetch")
FOUR_METHODS = ("ar", "standard_sd", "specedge", "fastsd")
NODES = (1, 2, 3, 4)


def request_split(drafts, count):
    if count < sum(bool(value) for value in drafts):
        raise ValueError("workload has fewer requests than active nodes")
    requests = [int(value > 0) for value in drafts]
    for _ in range(count - sum(requests)):
        node = min((i for i, value in enumerate(drafts) if value), key=lambda i: (requests[i] / drafts[i], i))
        requests[node] += 1
    return requests


def build_plan(config, stage, workload_ids=None, drafts_filter=None, method_filter=None):
    rows = []
    skipped = []
    node_gammas = config.get("node_gammas", {})
    if not isinstance(node_gammas, dict) or node_gammas.keys() - {f"node{node}" for node in NODES}:
        raise ValueError("node_gammas must be an object with keys node1 through node4")
    for node, depth in node_gammas.items():
        if type(depth) is not int or not 1 <= depth <= 999_999_999:
            raise ValueError(f"{node} gamma must be a positive integer of at most 9 digits")
    workload_ids = workload_ids or (list(config["workloads"]) if stage in {"main", "calibrate"} else config["priority_workloads"])
    if stage == "smoke":
        workload_ids = workload_ids[:1]
    window = {}
    if stage == "four_methods":
        workload_ids = ["M4"]
        window = {key: config.get(key, default) for key, default in WINDOW_DEFAULTS.items()}
        window["grace_s"] = 0  # The snapshot is the end of the workload.
        validate_window(**window)
        lookback = config.get("snapshot_lookback_s", 30)
        if type(lookback) is not int or not 1 <= lookback <= window["duration_s"] - window["warmup_s"]:
            raise ValueError("require 1 <= snapshot-lookback-s <= duration-s - warmup-s")
        window["snapshot_lookback_s"] = lookback
    batch_size = config.get("batch_size", 32)
    sampling = {
        "verify_method": config.get("verify_method", "rejection"),
        "temperature": config.get("temperature", 0.7),
        "top_k": config.get("top_k", 0),
        "top_p": config.get("top_p", 1),
        "draft_top_k": config.get("draft_top_k", 64),
        "target_dtype": config.get("target_dtype", "bfloat16"),
        "draft_dtype": config.get("draft_dtype", "bfloat16"),
        "stop_policy": config.get("stop_policy", "eos"),
    }
    for workload in workload_ids:
        model = config["workloads"][workload]
        default_drafts = config["mechanism_drafts"]
        rate = config["base_rate_rps"]
        mindie = model.get("mindie")
        assignment = "shard" if stage == "smoke" else config.get("dataset_assignment", "replicate")
        if assignment not in {"replicate", "shard"}:
            raise ValueError("dataset_assignment must be replicate or shard")
        source = Path(model.get("dataset_source", ROOT / "data" / f"{model['dataset']}.jsonl")).resolve()
        dataset_size = len(read_dataset(model["dataset"], source))
        dataset_sha256 = sha256(source)
        if stage == "main":
            cells = [(options["drafts"], rate, "fastsd", "low", name, options)
                     for name, options in config["cpu_profiles"].items()]
        elif stage == "calibrate":
            cells = [(256, rate, "fastsd", "low", None, None)]
        elif stage in {"scalability", "scheduling"}:
            cells = [(drafts, offered, "fastsd", "low", None, None)
                     for drafts in DRAFT_COUNTS for offered in config["offered_rates_rps"]]
        elif stage == "mindie":
            cells = [(default_drafts, rate, "mindie", "low", None, None)]
        elif stage == "four_methods":
            if model["dataset"] != "humaneval":
                raise ValueError("four_methods requires HumanEval")
            assignment = "replicate"
            methods = tuple(method_filter) if method_filter else FOUR_METHODS
            cells = [(default_drafts, rate, method, "low", None, None) for method in methods]
        elif stage == "goodput":
            cells = [(drafts, offered, method, "low", None, None) for offered in config["offered_rates_rps"]
                     for drafts, method in ([(drafts, "fastsd") for drafts in DRAFT_COUNTS]
                                            + [(default_drafts, method) for method in METHODS if method != "fastsd"])]
            if mindie:
                cells.extend((default_drafts, offered, "mindie", "low", None, None)
                             for offered in config["offered_rates_rps"])
        elif stage in {"kv", "ablation"}:
            methods = (("fastsd", "lru", "lru_prefetch", "no_offload") if stage == "kv"
                       else ("fastsd", "no_prefetch", "no_robin", "standard_sd", "no_offload"))
            cells = [(default_drafts, rate, method, pressure, None, None)
                     for pressure in ("low", "high") for method in methods]
        else:
            cells = [(8, rate, "fastsd", "high", None, None)]
        if drafts_filter:
            cells = [cell for cell in cells if cell[0] in drafts_filter]
        for drafts, offered, method, pressure, cpu_profile, cpu in cells:
            label = dict(stage=stage, workload=workload, method=method, drafts=drafts, offered_rate_rps=offered,
                         pressure=pressure, cpu_profile=cpu_profile)
            if method == "mindie" and not mindie:
                skipped.append({**label, "reason": "no MindIE deployment configured for this workload"})
                continue
            if cpu:
                split = [0] * 4
                split[cpu["node"] - 1] = drafts
            else:
                split = config["draft_splits"].get(str(drafts))
            if split is None or (method == "no_offload" and not config["no_offload"].get(pressure)):
                reason = "topology not configured" if split is None else "no-offload feasibility not established"
                skipped.append({**label, "reason": reason})
                continue
            if len(split) != 4 or min(split) < 0 or sum(split) != drafts:
                raise ValueError(f"invalid draft split {split} for {drafts} workers")
            if not math.isfinite(offered) or offered <= 0:
                raise ValueError("offered rates must be finite and positive")
            if assignment == "replicate":
                requests = [workers * dataset_size for workers in split]
            else:
                count = (model["main_requests"] if stage == "main" else 8 if stage == "smoke"
                         else min(config["sweep_requests"], int(model.get("sweep_requests", model["main_requests"]))))
                requests = request_split(split, count)
            gamma = cpu["gamma"] if cpu else config.get("gamma", 8)
            if type(gamma) is not int or not 1 <= gamma <= 999_999_999:
                raise ValueError("gamma must be a positive integer of at most 9 digits")
            depths = [node_gammas.get(f"node{node}", gamma) for node in NODES]
            target_gamma = max(depth for depth, workers in zip(depths, split) if workers)
            token_budget = config.get("token_budget")
            if token_budget is None:
                token_budget = max(16, batch_size * (target_gamma + 1))
            settings = {**label, **sampling, **window, "dataset": model["dataset"], "target": model["target"], "draft": model["draft"],
                        "dataset_source": str(source), "dataset_sha256": dataset_sha256,
                        "dataset_assignment": assignment, "dataset_size": dataset_size,
                        "cpu_model_expected": cpu["cpu_model"] if cpu else None,
                        "gamma": gamma, "batch_size": batch_size, "token_budget": token_budget,
                        "edge_threads": config["edge_threads"], "max_tokens": 16 if stage == "smoke" else config["max_tokens"],
                        "warmup_requests_per_worker": 0 if window else config["warmup_requests"],
                        "requests": sum(requests), "draft_split": split, "request_split": requests,
                        "kv_budget_mib": 0 if method == "no_offload" else config["kv_budget_mib"][pressure]}
            if method == "mindie":
                settings.update(mindie=mindie, kv_budget_mib=None)
            gamma_fields = {f"n{node}_gamma": depth for node, depth in zip(NODES, depths)}
            # Keep existing uniform-depth run IDs. Effective overrides distinguish mixed-depth runs.
            effective_overrides = {f"n{node}_gamma": depth for node, depth, workers in zip(NODES, depths, split)
                                   if workers and depth != gamma}
            identity = hashlib.sha256(json.dumps({**settings, **effective_overrides}, sort_keys=True).encode()).hexdigest()[:12]
            settings.update(gamma_fields, target_gamma=target_gamma)
            for repeat in range(1, 2 if stage in {"smoke", "four_methods"} else config["repetitions"] + 1):
                rows.append({**settings, "config_id": identity, "repetition": repeat, "seed": config["seed"] + repeat - 1})
    return rows, skipped


def launcher_environment(config, row, report, spec_path, tag):
    model = config["workloads"][row["workload"]]
    models = Path(config["models_root"])
    target = str(models / model["target"])
    draft = str(models / model["draft"])
    env = dict(os.environ)
    for key in (*WINDOW_DEFAULTS, "snapshot_lookback_s"):
        env.pop(key.upper(), None)
    if row["stage"] == "four_methods":
        env.update({key.upper(): str(row[key]) for key in WINDOW_DEFAULTS})
        env["SNAPSHOT_LOOKBACK_S"] = str(row["snapshot_lookback_s"])
        env["AR_ARRIVAL_RATE"] = ""
    env.update({
        "RUNALL_SUITE": "final", "FASTSD_FINAL_METRICS": "1", "FINAL_METHOD": row["method"],
        "FINAL_SPEC": str(spec_path), "RUN_TAG": tag, "REPORT_ROOT": str(report / "rounds"),
        "DATASET": row["dataset"], "DATASET_SOURCE": row["dataset_source"], "TOTAL_DRAFTS": str(row["drafts"]),
        "TOTAL_REQUESTS": str(row["requests"]), "DATASET_ASSIGNMENT": row["dataset_assignment"], "ARRIVAL_DISTRIBUTION": "poisson", "ARRIVAL_SCOPE": "total",
        "ARRIVAL_RATE": str(row["offered_rate_rps"]), "ARRIVAL_SEED": str(row["seed"]), "SEED": str(row["seed"]),
        "DIAG_GAMMA": str(row["gamma"]), "DIAG_BUDGET": str(row["token_budget"]),
        "DIAG_KV_BUDGET_MB": str(row["kv_budget_mib"] or 0), "KV_HIGH": str(config.get("kv_high_ratio", 0.92)), "KV_LOW": str(config.get("kv_low_ratio", 0.65)), "EXPECTED_DRAFT_CPU_MODEL": row["cpu_model_expected"] or "",
        "EDGE_THREADS": str(row["edge_threads"]), "BATCH_SIZE": str(row["batch_size"]),
        "MAX_TOKENS": str(row["max_tokens"]), "WARMUP_REQUESTS": str(row["warmup_requests_per_worker"]),
        "EDGE_TARGET_MODEL": model.get("edge_target_path", target), "TARGET_MODEL_NODE2": model.get("target_path", target),
        "N4_TARGET_MODEL": model.get("n4_target_path", model.get("target_path", target)),
        "SYNC_ONLY": "0", "SKIP_SYNC": "0",
        **{key.upper(): str(row[key]) for key in ("verify_method", "temperature", "top_k", "top_p",
                                                 "draft_top_k", "target_dtype", "draft_dtype", "stop_policy")},
    })
    for node, (drafts, requests) in enumerate(zip(row["draft_split"], row["request_split"]), 1):
        env.update({f"N{node}_DRAFTS": str(drafts), f"N{node}_REQUESTS": str(requests),
                    f"N{node}_GAMMA": str(row[f"n{node}_gamma"]),
                    f"N{node}_DRAFT_MODEL": model.get(f"node{node}_draft_path", draft)})
    # A campaign can use different target hosts or devices for each model.
    model_env = model.get("launcher_env", {})
    if row["method"] == "mindie":
        mindie = row["mindie"]
        # Host placement may differ from the managed target for this workload.
        inherited = {key: value for key, value in model_env.items()
                     if key.startswith(("N2_", "N3_", "N4_")) and key != "N4_TARGET_URL"}
        model_env = {**inherited, **mindie.get("launcher_env", {}), "TARGET_BACKEND": "npu"}
        for key in ("GPU_HOST", "GPU_REPO", "GPU_PY", "GPU_EXP_ROOT", "TARGET_ON_N2",
                    "TARGET_ATTENTION_BACKEND", "TARGET_GPU", "TARGET_TP_GPUS", "TARGET_TP_SIZE", "N4_TARGET_URL"):
            env.pop(key, None)
        env["MINDIE_URL"] = mindie.get("url", "")
        env["PORT_BASE"] = str(mindie.get("port", 40003))
    for key, value in model_env.items():
        if key not in {"TARGET_GPU", "TARGET_TP_GPUS", "TARGET_TP_SIZE", "TARGET_MIN_FREE_MB",
                       "TARGET_BACKEND", "TARGET_ATTENTION_BACKEND", "GPU_HOST", "GPU_REPO",
                       "GPU_PY", "GPU_EXP_ROOT", "TARGET_ON_N2", "NPU_TARGET_DEVICE", "N4_TARGET_URL", "N4_HOST", "N4_REPO", "N4_PY", "N2_HOST", "N2_REPO", "N2_PY", "N3_HOST", "N3_REPO", "N3_PY", "ALLOW_EXTERNAL_N4_EDGE"}:
            raise ValueError(f"unexpected model launcher override {key}")
        env[key] = str(value)
    if "TARGET_GPU" in model_env and "TARGET_TP_GPUS" not in model_env:
        env.pop("TARGET_TP_GPUS", None)
        if "TARGET_TP_SIZE" not in model_env:
            env["TARGET_TP_SIZE"] = "1"
    return env


def execute_stage(config, stage, report, workload_ids, dry_run=False, keep_going=False, drafts_filter=None, method_filter=None):
    rows, skipped = build_plan(config, stage, workload_ids, drafts_filter, method_filter)
    if dry_run:
        for row in rows + skipped:
            print(json.dumps(row, ensure_ascii=False, sort_keys=True))
        return 0
    (report / stage).mkdir(parents=True, exist_ok=True)
    csv_write(report / stage / "plan.csv", rows)
    csv_write(report / stage / "skipped.csv", skipped, fields=["stage", "workload", "method", "drafts", "offered_rate_rps", "pressure", "cpu_profile", "reason"])
    if not rows:
        raise ValueError(f"no executable {stage} rows; inspect {report / stage / 'skipped.csv'}")
    lock = read_lock(report / "slo_thresholds.csv") if stage in {"scalability", "goodput", "scheduling", "kv", "ablation"} else {}
    if stage == "mindie":
        lock = read_lock(report / "slo_thresholds.csv")
    if any(row["workload"] not in lock for row in rows) and stage in {"scalability", "goodput", "scheduling", "kv", "ablation"}:
        raise ValueError("lock FastSD/256 SLO thresholds for every selected workload before running this stage")
    campaign = hashlib.sha256(str(report).encode()).hexdigest()[:8]
    failures = 0
    window_dirs = []
    if stage == "four_methods":
        settings = rows[0]
        workload_settings = {key: settings[key] for key in ("dataset", "dataset_sha256", "offered_rate_rps", "seed", "draft_split")}
        workload_id = hashlib.sha256(json.dumps(workload_settings, sort_keys=True).encode()).hexdigest()[:12]
        shared = report / stage / "workload-replicate" / workload_id
        manifest = shared / "all" / f"{settings['dataset']}.jsonl"
        if not manifest.is_file():
            shared.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=shared.parent) as directory:
                prepared = Path(directory) / "workload"
                replicate(settings["dataset"], Path(settings["dataset_source"]), prepared,
                          settings["offered_rate_rps"], settings["seed"], settings["draft_split"])
                prepared.rename(shared)
    for row in rows:
        tag = f"{campaign}_{stage}_{row['workload']}_{row['config_id']}_r{row['repetition']}"
        dest = report / "rounds" / tag / f"{tag}_{row['method']}"
        if stage == "four_methods":
            window_dirs.append((row["method"], dest))
        complete = read_csv(dest / "csv" / "runs.csv")
        if complete and complete[0]["status"] == "complete":
            print(f"already complete {tag}", flush=True)
            if stage == "four_methods":
                failures += int(json_file(dest / "window_summary.json").get("round_failed", False))
            continue
        attempt = 1
        base_tag = tag
        specs = report / "specs"
        specs.mkdir(exist_ok=True)
        if stage == "four_methods" and (specs / f"{tag}.json").exists():
            print(f"already attempted {tag}", flush=True)
            failures += int(not json_file(dest / "window_summary.json").get("accepted"))
            continue
        while (specs / f"{tag}.json").exists():
            attempt += 1
            tag = f"{base_tag}_a{attempt}"
            dest = report / "rounds" / tag / f"{tag}_{row['method']}"
            complete = read_csv(dest / "csv" / "runs.csv")
            if complete and complete[0]["status"] == "complete":
                break
        if complete and complete[0]["status"] == "complete":
            print(f"already complete {tag}", flush=True)
            continue
        spec_path = specs / f"{tag}.json"
        env = launcher_environment(config, row, report, spec_path, tag)
        if stage == "four_methods":
            env["FASTSD_WINDOW_WORKLOAD"] = str(shared)
        runtime_keys = ("GPU_HOST", "GPU_REPO", "GPU_PY", "GPU_EXP_ROOT", "TARGET_GPU", "TARGET_TP_GPUS", "TARGET_TP_SIZE",
                        "TARGET_ON_N2", "TARGET_BACKEND", "TARGET_ATTENTION_BACKEND", "NPU_TARGET_DEVICE", "NPU_PROXY_JUMP", "N4_TARGET_URL",
                        "N2_HOST", "N3_HOST", "N4_HOST", "N4_REPO", "N4_PY",
                        "EDGE_TARGET_MODEL", "TARGET_MODEL_NODE2", "N4_TARGET_MODEL", "N1_DRAFT_MODEL", "N2_DRAFT_MODEL",
                        "N3_DRAFT_MODEL", "N4_DRAFT_MODEL", "KV_HIGH", "KV_LOW", "KV_PREFETCH_MB", "WAIT_LAMBDA",
                        "MINDIE_URL", "PORT_BASE")
        write_json_once(spec_path, {**row, "run_id": dest.name, "attempt": attempt, "git_commit": git_sha(ROOT),
                                    "controller_started_utc": utc_now(), "runtime_env": {key: env.get(key) for key in runtime_keys},
                                    "slo": lock.get(row["workload"]),
                                    "slo_lock_sha256": sha256(report / "slo_thresholds.csv") if lock else None})
        workers = "client workers" if row["method"] == "mindie" else "drafts"
        print(f"run {tag}: {row['method']} {row['drafts']} {workers} @ {row['offered_rate_rps']} req/s", flush=True)
        with (specs / f"{tag}.log").open("x") as log:
            result = subprocess.run(["bash", str(ROOT / "scripts/zjh_ab/runall_five.sh")], cwd=ROOT, env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
            hard_expired = result.returncode in (124, 137)
            if stage == "four_methods" and (hard_expired or not (dest / "window_summary.json").exists()):
                dest.mkdir(parents=True, exist_ok=True)
                reason = "max_round_reached" if hard_expired else "launcher_failed"
                failure_file = dest / "round_failure"
                if not failure_file.is_file() or reason == "max_round_reached":
                    failure_file.write_text(reason + "\n")
                collect(dest, json_file(spec_path), json_lines(manifest))
        status = dict(run_id=dest.name, config_id=row["config_id"], exit_status=result.returncode, controller_finished_utc=utc_now())
        failed = bool(result.returncode)
        if stage == "four_methods":
            summary = json_file(dest / "window_summary.json")
            failed = bool(summary.get("round_failed", failed))
            status.update(round_failed=failed, reason=summary.get("reason"),
                          truncated=summary.get("truncated"), truncate_reason=summary.get("truncate_reason"))
        csv_write(specs / f"{tag}.status.csv", [status])
        if failed:
            failures += 1
            print(f"failed {tag}; see {log.name}", file=sys.stderr)
            if not keep_going and stage != "four_methods":
                return 1
    if stage == "four_methods":
        trend = []
        for method, path in window_dirs:
            summary = next(iter(read_csv(path / "csv" / "runs.csv")), {"method": method})
            add_snapshot_goodput(summary)
            trend.append({field: summary.get(field) for field in WINDOW_TREND_FIELDS})
        csv_write(report / stage / "window_trend.csv", trend, fields=WINDOW_TREND_FIELDS)
        print((report / stage / "window_trend.csv").read_text(), end="", flush=True)
    if stage == "calibrate" and not failures:
        calibrate(report, config["slo_rounding_ms"], config["repetitions"], tuple(workload_ids or config["workloads"]))
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[*STAGES, "mindie", "all", "report"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/evaluation/fastsd_final.example.json")
    parser.add_argument("--output", type=Path, default=ROOT / "runtime/final-campaign")
    parser.add_argument("--workload", choices=["M1", "M2", "M3", "M4"], action="append")
    parser.add_argument("--plan", action="store_true", help="print planned and unsupported cells without using SSH")
    parser.add_argument("--drafts", type=int, action="append", help="only run these draft counts (repeatable)")
    parser.add_argument("--keep-going", action="store_true")
    parser.add_argument("--arrival", type=float, help="global request arrival rate for four_methods")
    parser.add_argument("--method", action="append", choices=list(FOUR_METHODS), help="only run this method (repeatable)")
    parser.add_argument("--snapshot-lookback-s", type=int, help="seconds of token output sampled at duration-s (default 30)")
    for node in NODES:
        parser.add_argument(f"--n{node}-gamma", type=int, help=f"fixed draft depth for node{node}")
    for key in WINDOW_DEFAULTS:
        parser.add_argument("--" + key.replace("_", "-"), type=int,
                            help="accepted for compatibility; four_methods stops at the snapshot" if key == "grace_s" else None)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    config.setdefault("dataset_assignment", "replicate")
    node_gammas = config.setdefault("node_gammas", {})
    if not isinstance(node_gammas, dict):
        parser.error("node_gammas must be an object with keys node1 through node4")
    for node in NODES:
        depth = getattr(args, f"n{node}_gamma")
        env_name = f"N{node}_GAMMA"
        if depth is None and os.environ.get(env_name):
            try:
                depth = int(os.environ[env_name])
            except ValueError:
                parser.error(f"{env_name} must be a positive integer")
        if depth is not None:
            if not 1 <= depth <= 999_999_999:
                parser.error(f"node{node} gamma must be a positive integer of at most 9 digits")
            node_gammas[f"node{node}"] = depth
    overrides = {key: getattr(args, key) for key in WINDOW_DEFAULTS if getattr(args, key) is not None}
    if args.stage in {"four_methods", "all"}:
        if args.stage == "four_methods" and args.workload and args.workload != ["M4"]:
            parser.error("four_methods uses HumanEval (--workload M4)")
        for key, default in WINDOW_DEFAULTS.items():
            setting = os.environ.get(key.upper())
            if key in overrides:
                config[key] = overrides[key]
            elif setting:
                config[key] = int(setting)
            else:
                config.setdefault(key, default)
        if args.arrival is not None:
            config["base_rate_rps"] = args.arrival
        if args.snapshot_lookback_s is not None:
            config["snapshot_lookback_s"] = args.snapshot_lookback_s
        elif os.environ.get("SNAPSHOT_LOOKBACK_S"):
            config["snapshot_lookback_s"] = int(os.environ["SNAPSHOT_LOOKBACK_S"])
        config["grace_s"] = 0
        validate_window(**{key: config[key] for key in WINDOW_DEFAULTS})
    elif overrides or args.arrival is not None or args.snapshot_lookback_s is not None:
        parser.error("round timing options apply to four_methods")
    report = args.output.resolve()
    if args.stage == "report":
        campaign_report(report)
        return 0
    stages = STAGES if args.stage == "all" else (args.stage,)
    if args.plan:
        for stage in stages:
            execute_stage(config, stage, report, args.workload, dry_run=True, drafts_filter=args.drafts, method_filter=args.method)
        return 0
    report.mkdir(parents=True, exist_ok=True)
    with (report / "controller.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"a campaign is already running in {report}") from None
        write_json_once(report / "campaign_config.json", config)
        for stage in stages:
            if execute_stage(config, stage, report, args.workload, keep_going=args.keep_going, drafts_filter=args.drafts, method_filter=args.method):
                return 1
        if args.stage == "all":
            campaign_report(report)
        return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as error:
        sys.exit(str(error))
