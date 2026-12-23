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
from scripts.zjh_ab.final_workload import placement_counts, placement_inputs, read_dataset, replicate
from src.final_metrics import SNAPSHOT_LOOKBACK_DEFAULT_S, TTFT_BASIS, WINDOW_DEFAULTS, validate_window
from src.experiment_devices import parse_node4_draft_layout
from src.experiment_gamma import resolve_gamma

STAGES = ("smoke", "main", "calibrate", "scalability", "goodput", "scheduling", "kv", "ablation", "four_methods")
DRAFT_COUNTS = (8, 16, 32, 64, 96, 128, 256)
METHODS = ("ar", "fastsd", "standard_sd", "specedge", "no_prefetch", "no_robin", "no_offload", "lru", "lru_prefetch")
FOUR_METHODS = ("ar", "standard_sd", "specedge", "fastsd")
KV_VICTIM_METHODS = {
    f"{method}_kv_budget{suffix}": policy
    for method in ("fastsd", "standard_sd")
    for suffix, policy in (("", "cost_minus_idle_descending"), ("_lru", "lru"), ("_random", "random"))
}
VALIDATE_VICTIM_METHODS = {
    "fastsd_validate": "cost_minus_idle_descending",
    "fastsd_validate_lru": "lru",
    "fastsd_validate_random": "random",
}
POOL_METHODS = tuple(
    base + suffix
    for base in ("fastsd_predicted_pool", "fastsd_validate_predicted_pool")
    for suffix in ("", "_lru", "_random", "_no_prefetch", "_no_prefetch_lru", "_no_prefetch_random")
)
ABLATION_METHODS = ("fastsd", "no_prefetch", "no_robin", "standard_sd", "no_offload", *POOL_METHODS)
FOUR_METHODS_OPTIONS = (*FOUR_METHODS, *POOL_METHODS, *VALIDATE_VICTIM_METHODS, "specedge_validate",
                        "no_prefetch", "no_robin", "fastsd_frozen_batch", *KV_VICTIM_METHODS,
                        "fastsd_prefetch_driven", "fastsd_central_queue")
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
    requested_workloads = workload_ids
    rows = []
    skipped = []
    node_gammas = config.get("node_gammas", {})
    workload_ids = workload_ids or (list(config["workloads"]) if stage in {"main", "calibrate"} else config["priority_workloads"])
    if stage == "smoke":
        workload_ids = workload_ids[:1]
    window = {}
    if stage == "four_methods":
        workload_ids = requested_workloads or ["M4"]
        if config.get("measurement_mode", "snapshot") not in ("snapshot", "full"):
            raise ValueError("measurement_mode must be snapshot or full")
    full = stage == "four_methods" and config.get("measurement_mode") == "full"
    if stage == "four_methods" and not full:
        window = {key: config.get(key, default) for key, default in WINDOW_DEFAULTS.items()}
        window["grace_s"] = 0  # The snapshot is the end of the workload.
        validate_window(**window)
        lookback = config.get("snapshot_lookback_s", min(SNAPSHOT_LOOKBACK_DEFAULT_S, window["duration_s"] - window["warmup_s"]))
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
        placement = model.get("dataset_placement", config.get("dataset_placement"))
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
            methods = (*KV_VICTIM_METHODS, "no_offload") if stage == "kv" else ABLATION_METHODS
            if stage == "ablation" and method_filter:
                unsupported = set(method_filter) - set(ABLATION_METHODS)
                if unsupported:
                    raise ValueError(f"unknown ablation methods: {sorted(unsupported)}")
                methods = tuple(method_filter)
            cells = [(default_drafts, rate, method, pressure, None, None)
                     for pressure in ("low", "high") for method in methods]
        else:
            cells = [(8, rate, "fastsd", "high", None, None)]
        if drafts_filter:
            cells = [cell for cell in cells if cell[0] in drafts_filter]
        for drafts, offered, method, pressure, cpu_profile, cpu in cells:
            label = dict(stage=stage, workload=workload, method=method, drafts=drafts, offered_rate_rps=offered,
                         pressure=pressure, cpu_profile=cpu_profile)
            if (stage == "ablation" and method.startswith("fastsd_validate_")
                    and sampling["verify_method"] != "rejection"):
                skipped.append({**label, "reason": "Validate requires rejection sampling"})
                continue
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
            placement_settings = {}
            if placement is not None:
                if assignment != "replicate" or method == "fastsd_central_queue":
                    raise ValueError("dataset placement requires static replicas with fixed worker ownership")
                by_node, sources, datasets = placement_inputs(model["dataset"], source, split, placement)
                requests = placement_counts(by_node, datasets)
                placement_settings = dict(dataset_placement=placement, worker_dataset_map=by_node,
                                          dataset_sources={name: str(path) for name, path in sources.items()},
                                          dataset_hashes={name: sha256(path) for name, path in sources.items()})
            elif assignment == "replicate":
                requests = [workers * dataset_size for workers in split]
            else:
                count = (model["main_requests"] if stage == "main" else 8 if stage == "smoke"
                         else min(config["sweep_requests"], int(model.get("sweep_requests", model["main_requests"]))))
                requests = request_split(split, count)
            gamma = cpu["gamma"] if cpu else config.get("gamma", 8)
            gamma_settings = resolve_gamma(gamma, split, node_gammas, config.get("gamma_policy"))
            gamma = gamma_settings["gamma_policy"]["default"]
            target_gamma = gamma_settings["target_gamma"]
            depths = list(gamma_settings["node_gamma_map"].values())
            token_budget = config.get("token_budget")
            if token_budget is None:
                token_budget = 4096
            if type(token_budget) is not int or not 16 <= token_budget <= 2**63 - 1:
                raise ValueError("token_budget must be an integer between 16 and 2**63 - 1")
            if config.get("gamma_policy") is not None and method not in {"ar", "mindie"} and token_budget <= target_gamma:
                raise ValueError("token_budget must fit the maximum active gamma plus one bridge token")
            settings = {**label, **sampling, **window, **placement_settings, "ttft_basis": TTFT_BASIS,
                        "dataset": model["dataset"], "target": model["target"], "draft": model["draft"],
                        "dataset_source": str(source), "dataset_sha256": dataset_sha256,
                        "dataset_assignment": "central" if method == "fastsd_central_queue" else assignment,
                        "dataset_size": dataset_size,
                        "cpu_model_expected": cpu["cpu_model"] if cpu else None,
                        "gamma": gamma, "batch_size": batch_size, "token_budget": token_budget,
                        "edge_threads": config["edge_threads"], "max_tokens": 16 if stage == "smoke" else config["max_tokens"],
                        "warmup_requests_per_worker": 0 if window else config["warmup_requests"],
                        "requests": sum(requests), "draft_split": split,
                        "request_split": None if method == "fastsd_central_queue" else requests,
                        "kv_budget_mib": 0 if method == "no_offload" else config["kv_budget_mib"][pressure]}
            if full:
                settings["measurement_mode"] = "full"
            if method == "mindie":
                settings.update(mindie=mindie, kv_budget_mib=None)
            if method == "no_prefetch":
                settings.update(batch_planner="robin", kv_restore_mode="demand_only")
            elif method == "no_robin":
                settings.update(batch_planner="standard_sd_fifo", kv_restore_mode="h1",
                                kv_reclaim_policy="budget",
                                kv_victim_policy="cost_minus_idle_descending")
            if method.startswith("fastsd_validate") or method == "specedge_validate":
                if settings["verify_method"] != "rejection" or token_budget <= target_gamma:
                    raise ValueError("Validate requires rejection sampling and room for gamma + one bridge")
                fastsd = method != "specedge_validate"
                victim = ("lru" if method.endswith("_lru") else
                          "random" if method.endswith("_random") else
                          "cost_minus_idle_descending")
                if method.endswith(("_lru", "_random")) and settings["kv_budget_mib"] <= 0:
                    raise ValueError(f"{method} requires a positive KV budget")
                settings.update(target_runtime="cloud_service", target_verify_method="rejection",
                                prefill_protocol="validate_chain", draft_structure="single_chain",
                                batch_planner="robin" if fastsd else "dynamic_fifo",
                                kv_restore_mode="h1" if fastsd else "demand_only")
                if settings["kv_budget_mib"] > 0:
                    settings.update(kv_reclaim_policy="budget",
                                    kv_victim_policy=victim if fastsd else "lru")
            if method in POOL_METHODS:
                pool_victim = ("lru" if method.endswith("_lru") else
                               "random" if method.endswith("_random") else
                               "cost_minus_idle_descending")
                settings.update(predicted_pool=True, pool_capacity=batch_size, continuous_batching=True,
                                prefetch_session_lookahead=False, freeze_prefetch_batch=False,
                                batch_planner="robin",
                                kv_restore_mode="demand_only" if "_no_prefetch" in method else "h1")
                if settings["kv_budget_mib"] > 0:
                    settings.update(kv_reclaim_policy="budget", kv_victim_policy=pool_victim)
                elif method.endswith(("_lru", "_random")):
                    raise ValueError(f"{method} requires a positive KV budget")
            if method in {"standard_sd", "specedge"} and settings["kv_budget_mib"] > 0:
                settings.update(kv_reclaim_policy="budget", kv_victim_policy="lru")
            if method == "ar":
                ar_chunk = config.get("ar_prefill_chunk_tokens", 128)
                if type(ar_chunk) is not int or not 1 <= ar_chunk <= 999_999_999:
                    raise ValueError("ar_prefill_chunk_tokens must be a positive integer of at most 9 digits")
                settings.update(target_verify_method="target_only", target_runtime="cloud_service",
                                ar_scheduler="decode_first_continuous_batching", ar_sampling="greedy", ar_prefill_chunk_tokens=ar_chunk)
                if settings["kv_budget_mib"] > 0:
                    settings.update(kv_reclaim_policy="budget", kv_victim_policy="lru")
            if method == "specedge":
                max_context = config.get("specedge_max_context", 2048)
                if type(max_context) is not int or not 1 <= max_context <= 999_999_999:
                    raise ValueError("specedge_max_context must be a positive integer of at most 9 digits")
                if settings["kv_budget_mib"] <= 0:
                    raise ValueError("SpecEdge requires a positive KV budget")
                if max_context < settings["max_tokens"] + target_gamma + 2:
                    raise ValueError("SPECEDGE_MAX_CONTEXT must fit gamma, output budget, and a prompt")
                if token_budget <= target_gamma:
                    raise ValueError("SpecEdge token budget must fit maximum gamma plus a bridge token")
                settings.update(target_verify_method=settings["verify_method"], draft_structure="single_chain",
                                specedge_implementation="standard_sd_single_chain", specedge_max_context=max_context,
                                target_runtime="cloud_service", batch_planner="standard_sd_fifo",
                                kv_restore_mode="demand_only", gamma_policy_role="worker_upper_bound")
            if model["dataset"] == "mt_bench" or "mt_bench" in placement_settings.get("dataset_sources", {}):
                settings["mt_bench_turn_policy"] = "first_turn_only"
            if method == "fastsd":
                # FastSD is the newest predicted-pool implementation with the
                # fused Validate protocol (same behaviour as the explicit
                # fastsd_validate_predicted_pool experiment method).
                if settings["verify_method"] != "rejection" or token_budget <= target_gamma:
                    raise ValueError("Validate requires rejection sampling and room for gamma + one bridge")
                settings.update(target_runtime="cloud_service", target_verify_method="rejection",
                                prefill_protocol="validate_chain", draft_structure="single_chain",
                                batch_planner="robin", kv_restore_mode="h1",
                                predicted_pool=True, pool_capacity=batch_size,
                                continuous_batching=True, prefetch_session_lookahead=False,
                                freeze_prefetch_batch=False)
                if settings["kv_budget_mib"] > 0:
                    settings.update(kv_reclaim_policy="budget",
                                    kv_victim_policy="cost_minus_idle_descending")
            if method == "fastsd_central_queue":
                settings.update(freeze_prefetch_batch=False, prefetch_session_lookahead=True,
                                batch_planner="robin")
                if settings["kv_budget_mib"] > 0:
                    settings.update(kv_reclaim_policy="budget", kv_victim_policy="cost_minus_idle_descending")
            if method == "fastsd_frozen_batch":
                settings.update(freeze_prefetch_batch=True, kv_reclaim_policy="budget",
                                kv_victim_policy="cost_minus_idle_descending")
            elif method in KV_VICTIM_METHODS:
                if settings["kv_budget_mib"] <= 0:
                    raise ValueError(f"{method} requires a positive KV budget")
                fastsd = method.startswith("fastsd_")
                settings.update(freeze_prefetch_batch=False, kv_reclaim_policy="budget",
                                kv_victim_policy=KV_VICTIM_METHODS[method],
                                prefetch_session_lookahead=False,
                                batch_planner="robin" if fastsd else "standard_sd_fifo",
                                kv_restore_mode="h1" if fastsd else "demand_only")
            if config.get("runall_controller") == "npu":
                settings["runall_controller"] = "npu"
            if config.get("n4_draft_layout"):
                if config.get("n4_draft_devices"):
                    raise ValueError("choose one of n4_draft_layout and n4_draft_devices")
                layout = config["n4_draft_layout"]
                counts, cards, devices, _ = parse_node4_draft_layout(layout, split[3])
                settings.update(n4_draft_layout=",".join(f"{device}={count}" for device, count in counts.items()),
                                n4_draft_devices=[int(card) for card in cards], n4_worker_device_map=devices)
            elif split[3] and config.get("n4_draft_devices"):
                cards = config["n4_draft_devices"]
                if split[3] < len(cards):
                    raise ValueError("node4 worker count must cover every configured draft card")
                settings["n4_draft_devices"] = cards
            gamma_fields = {f"n{node}_gamma": depth for node, depth in zip(NODES, depths)}
            # Keep existing uniform-depth run IDs. Effective overrides distinguish mixed-depth runs.
            effective_overrides = {f"n{node}_gamma": depth for node, depth, workers in zip(NODES, depths, split)
                                   if workers and depth != gamma}
            if any(depth != gamma_settings["node_gamma_map"][node]
                   for node, workers in gamma_settings["worker_gamma_map"].items() for depth in workers.values()):
                effective_overrides["worker_gamma_map"] = gamma_settings["worker_gamma_map"]
            identity = hashlib.sha256(json.dumps({**settings, **effective_overrides}, sort_keys=True).encode()).hexdigest()[:12]
            settings.update(gamma_fields, **gamma_settings)
            for repeat in range(1, 2 if stage in {"smoke", "four_methods"} else config["repetitions"] + 1):
                rows.append({**settings, "config_id": identity, "repetition": repeat, "seed": config["seed"] + repeat - 1})
    return rows, skipped


def launcher_environment(config, row, report, spec_path, tag):
    model = config["workloads"][row["workload"]]
    models = Path(config["models_root"])
    target = str(models / model["target"])
    draft = str(models / model["draft"])
    env = dict(os.environ)
    env.pop("DATASET_PLACEMENT", None)
    if "dataset_placement" in row:
        env["DATASET_PLACEMENT_JSON"] = json.dumps(row["dataset_placement"], separators=(",", ":"))
    else:
        env.pop("DATASET_PLACEMENT_JSON", None)
    if config.get("gamma_policy") is not None or row["gamma_policy"]["workers"]:
        env["FASTSD_GAMMA_POLICY"] = json.dumps(row["gamma_policy"], separators=(",", ":"))
    else:
        env.pop("FASTSD_GAMMA_POLICY", None)
    for key in (*WINDOW_DEFAULTS, "snapshot_lookback_s"):
        env.pop(key.upper(), None)
        env.pop("FASTSD_REPORT_" + key.upper(), None)
    for key in ("MEASUREMENT_MODE", "FASTSD_ROUND_HARD_EPOCH", "FASTSD_WINDOW_DURATION_S",
                "FASTSD_WINDOW_CUTOFF_EPOCH", "FASTSD_TOKEN_SNAPSHOT", "FASTSD_WINDOW_WORKLOAD"):
        env.pop(key, None)
    if row["stage"] == "four_methods":
        if row.get("measurement_mode") == "full":
            env["MEASUREMENT_MODE"] = "full"
        else:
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
        "DIAG_KV_BUDGET_MB": str(row["kv_budget_mib"] or 0), "EXPECTED_DRAFT_CPU_MODEL": row["cpu_model_expected"] or "",
        "EDGE_THREADS": str(row["edge_threads"]), "BATCH_SIZE": str(row["batch_size"]),
        "MAX_TOKENS": str(row["max_tokens"]), "WARMUP_REQUESTS": str(row["warmup_requests_per_worker"]),
        "EDGE_TARGET_MODEL": model.get("edge_target_path", target), "TARGET_MODEL_NODE2": model.get("target_path", target),
        "N4_TARGET_MODEL": model.get("n4_target_path", model.get("target_path", target)),
        "SYNC_ONLY": "0", "SKIP_SYNC": "0",
        **{key.upper(): str(row[key]) for key in ("verify_method", "temperature", "top_k", "top_p",
                                                 "draft_top_k", "target_dtype", "draft_dtype", "stop_policy")},
    })
    for node, drafts in enumerate(row["draft_split"], 1):
        requests = row["request_split"][node - 1] if row["request_split"] is not None else drafts * row["dataset_size"]
        env.update({f"N{node}_DRAFTS": str(drafts), f"N{node}_REQUESTS": str(requests),
                    f"N{node}_GAMMA": str(row[f"n{node}_gamma"]),
                    f"N{node}_DRAFT_MODEL": model.get(f"node{node}_draft_path", draft)})
    if row["method"] == "ar":
        env["AR_PREFILL_CHUNK_TOKENS"] = str(row["ar_prefill_chunk_tokens"])
    if row["method"] == "specedge":
        env["SPECEDGE_MAX_CONTEXT"] = str(row["specedge_max_context"])
    # A campaign can use different target hosts or devices for each model.
    model_env = model.get("launcher_env", {})
    if row.get("runall_controller") == "npu" and row["method"] != "mindie":
        if model_env.get("TARGET_BACKEND") == "cuda":
            model_env = {}
        model_env = {**model_env, **model.get("npu_launcher_env", {})}
        # 910B3 card placement and the runtime wrapper can be selected per deployment.
        if env.get("TARGET_GPU") or env.get("TARGET_TP_GPUS"):
            model_env.pop("TARGET_GPU", None)
            model_env.pop("TARGET_TP_GPUS", None)
        for key in ("TARGET_TP_SIZE", "TARGET_ATTENTION_BACKEND", "GPU_PY"):
            if env.get(key):
                model_env.pop(key, None)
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
                       "TARGET_BACKEND", "TARGET_ATTENTION_BACKEND", "TARGET_COMPILE", "GPU_HOST", "GPU_REPO",
                       "GPU_PY", "GPU_EXP_ROOT", "TARGET_ON_N2", "NPU_TARGET_DEVICE", "N4_TARGET_URL", "N4_HOST", "N4_REPO", "N4_PY", "N2_HOST", "N2_REPO", "N2_PY", "N3_HOST", "N3_REPO", "N3_PY", "ALLOW_EXTERNAL_N4_EDGE"}:
            raise ValueError(f"unexpected model launcher override {key}")
        env[key] = str(value)
    if "TARGET_GPU" in model_env and "TARGET_TP_GPUS" not in model_env:
        env.pop("TARGET_TP_GPUS", None)
        if "TARGET_TP_SIZE" not in model_env:
            env["TARGET_TP_SIZE"] = "1"
    if row.get("runall_controller") == "npu":
        env.update(RUNALL_CONTROLLER="npu", TARGET_BACKEND="npu")
    env.pop("N4_DRAFT_LAYOUT", None)
    env.pop("N4_DRAFT_DEVICES", None)
    if row.get("n4_draft_layout"):
        env["N4_DRAFT_LAYOUT"] = row["n4_draft_layout"]
    elif row.get("n4_draft_devices"):
        env["N4_DRAFT_DEVICES"] = ",".join(map(str, row["n4_draft_devices"]))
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
    lock = {}
    if stage in {"calibrate", "scalability", "goodput", "scheduling", "kv", "ablation", "mindie"}:
        lock = read_lock(report / "slo_thresholds.csv", ttft_basis=TTFT_BASIS)
    if any(row["workload"] not in lock for row in rows) and stage in {"scalability", "goodput", "scheduling", "kv", "ablation"}:
        raise ValueError("lock FastSD/256 SLO thresholds for every selected workload before running this stage")
    campaign = hashlib.sha256(str(report).encode()).hexdigest()[:8]
    failures = 0
    window_dirs = []
    shared_workloads = {}
    if stage == "four_methods":
        for settings in rows:
            assignment = settings["dataset_assignment"]
            key = (settings["workload"], assignment)
            if key in shared_workloads:
                continue
            workload_settings = {name: settings[name] for name in ("dataset", "dataset_sha256", "offered_rate_rps", "seed", "draft_split")}
            for name in ("worker_dataset_map", "dataset_hashes"):
                if name in settings:
                    workload_settings[name] = settings[name]
            workload_id = hashlib.sha256(json.dumps(workload_settings, sort_keys=True).encode()).hexdigest()[:12]
            shared = report / stage / f"workload-{assignment}" / workload_id
            shared_workloads[key] = shared
            manifest = shared / "all" / f"{settings['dataset']}.jsonl"
            if not manifest.is_file():
                shared.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=shared.parent) as directory:
                    prepared = Path(directory) / "workload"
                    replicate(settings["dataset"], Path(settings["dataset_source"]), prepared,
                              settings["offered_rate_rps"], settings["seed"], settings["draft_split"],
                              central=assignment == "central", placement=settings.get("dataset_placement"))
                    prepared.rename(shared)
    for row in rows:
        tag = f"{campaign}_{stage}_{row['workload']}_{row['config_id']}_r{row['repetition']}"
        dest = report / "rounds" / tag / f"{tag}_{row['method']}"
        if stage == "four_methods":
            shared = shared_workloads[row["workload"], row["dataset_assignment"]]
            manifest = shared / "all" / f"{row['dataset']}.jsonl"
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
                        "TARGET_ON_N2", "TARGET_BACKEND", "TARGET_ATTENTION_BACKEND", "TARGET_COMPILE", "NPU_TARGET_DEVICE", "NPU_PROXY_JUMP", "N4_TARGET_URL",
                        "RUNALL_CONTROLLER", "N1_HOST", "N1_REPO", "N1_PY", "N2_HOST", "N3_HOST",
                        "N4_HOST", "N4_REPO", "N4_PY", "N4_DRAFT_DEVICES", "N4_DRAFT_LAYOUT",
                        "EDGE_TARGET_MODEL", "TARGET_MODEL_NODE2", "N4_TARGET_MODEL", "N1_DRAFT_MODEL", "N2_DRAFT_MODEL",
                        "N3_DRAFT_MODEL", "N4_DRAFT_MODEL", "KV_PREFETCH_MB", "WAIT_LAMBDA",
                        "MINDIE_URL", "PORT_BASE", "AR_PREFILL_CHUNK_TOKENS")
        write_json_once(spec_path, {**row, "run_id": dest.name, "attempt": attempt, "git_commit": git_sha(ROOT),
                                    "controller_started_utc": utc_now(), "runtime_env": {key: env.get(key) for key in runtime_keys},
                                    "slo": lock.get(row["workload"]),
                                    "slo_lock_sha256": sha256(report / "slo_thresholds.csv") if lock else None})
        workers = "client workers" if row["method"] == "mindie" else "drafts"
        print(f"run {tag}: {row['method']} {row['drafts']} {workers} @ {row['offered_rate_rps']} req/s", flush=True)
        with (specs / f"{tag}.log").open("x") as log:
            result = subprocess.run(["bash", str(ROOT / "scripts/zjh_ab/runall_five.sh")], cwd=ROOT, env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
            hard_expired = row.get("measurement_mode") != "full" and result.returncode in (124, 137)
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
            failed = bool(summary.get("round_failed", failed)) or (
                row.get("measurement_mode") == "full" and bool(result.returncode))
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
        calibrate(report, config["slo_rounding_ms"], config["repetitions"], tuple(workload_ids or config["workloads"]),
                  ttft_basis=TTFT_BASIS)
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
    parser.add_argument("--kv-budget-mb", type=int, help="shared target KV budget for four_methods (MiB)")
    parser.add_argument("--batch-size", type=int, help="maximum target batch size")
    parser.add_argument("--token-budget", type=int, help="forward tokens per batch (default 4096)")
    parser.add_argument("--ar-prefill-chunk-tokens", type=int, help="max prompt tokens per AR per iteration (default 128)")
    parser.add_argument("--specedge-max-context", type=int, help="SpecEdge context limit in tokens (default 2048)")
    parser.add_argument("--gamma", type=int, help="fallback draft depth, supports 4, 6, 8, 12, 16 (default 8; main uses CPU profiles)")
    parser.add_argument("--gamma-policy", type=json.loads, help="JSON policy overriding node-local worker depths")
    parser.add_argument("--dataset-placement", type=Path, help="JSON file assigning datasets by node and local worker")
    parser.add_argument("--method", action="append", choices=FOUR_METHODS_OPTIONS,
                        help="select methods for four_methods or ablation (repeatable)")
    parser.add_argument("--measurement-mode", choices=("snapshot", "full"),
                        help="four_methods: timed snapshot (default) or drain the complete assignment")
    parser.add_argument("--snapshot-lookback-s", type=int, help="seconds of output sampled at duration-s (default 600)")
    parser.add_argument("--draft-split", help="four_methods worker counts for node1,node2,node3,node4")
    parser.add_argument("--n4-draft-devices", help="node4 physical NPU indices for draft models, e.g. 1,2,3,4,5,6,7")
    parser.add_argument("--n4-draft-layout", help="exact node4 draft counts, e.g. cpu=40,5=8,6=9,7=9")
    for node in NODES:
        parser.add_argument(f"--n{node}-gamma", type=int, help=f"fixed draft depth for node{node} (overrides fallback)")
    for key in WINDOW_DEFAULTS:
        parser.add_argument("--" + key.replace("_", "-"), type=int,
                            help="accepted for compatibility; four_methods stops at the snapshot" if key == "grace_s" else None)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.dataset_placement is not None:
        config["dataset_placement"] = json.loads(args.dataset_placement.read_text(encoding="utf-8"))
        for workload in config["workloads"].values():
            workload.pop("dataset_placement", None)
    if args.gamma_policy is not None:
        config["gamma_policy"] = args.gamma_policy
    for key in ("ar_prefill_chunk_tokens", "specedge_max_context"):
        cli = getattr(args, key)
        if cli is not None:
            config[key] = cli
        elif os.environ.get(key.upper()):
            try:
                config[key] = int(os.environ[key.upper()])
            except ValueError:
                parser.error(f"{key.upper()} must be an integer")
    if args.gamma is not None:
        if not 1 <= args.gamma <= 999_999_999:
            parser.error("--gamma must be a positive integer of at most 9 digits")
        config["gamma"] = args.gamma
    if args.batch_size is not None:
        if not 1 <= args.batch_size <= 999_999_999:
            parser.error("--batch-size must be a positive integer of at most 9 digits")
        config["batch_size"] = args.batch_size
    if args.token_budget is not None:
        if not 16 <= args.token_budget <= 2**63 - 1:
            parser.error("--token-budget must be an integer between 16 and 2**63 - 1")
        config["token_budget"] = args.token_budget
    if args.kv_budget_mb is not None:
        if args.stage != "four_methods" or args.kv_budget_mb < 0:
            parser.error("--kv-budget-mb requires four_methods and a nonnegative budget")
        config["kv_budget_mib"]["low"] = args.kv_budget_mb
    default_controller = "npu" if os.access(ROOT / "run_npu_python.sh", os.X_OK) else "node1"
    config["runall_controller"] = os.environ.get("RUNALL_CONTROLLER") or default_controller
    if config["runall_controller"] not in {"node1", "npu"}:
        parser.error("RUNALL_CONTROLLER must be node1 or npu")
    cards_arg = args.n4_draft_devices if args.n4_draft_devices is not None else os.environ.get("N4_DRAFT_DEVICES", "")
    layout_arg = args.n4_draft_layout if args.n4_draft_layout is not None else os.environ.get("N4_DRAFT_LAYOUT", "")
    if layout_arg:
        if cards_arg or config.get("n4_draft_devices"):
            parser.error("choose one of --n4-draft-layout and --n4-draft-devices")
        config["n4_draft_layout"] = layout_arg
    if cards_arg:
        cards = cards_arg.split(",")
        valid_cards = set("01234567")
        if len(cards) > 7 or len(set(cards)) != len(cards) or not set(cards) <= valid_cards:
            parser.error("n4-draft-devices must list one to seven distinct physical indices in 0..7")
        config["n4_draft_devices"] = [int(card) for card in cards]
    if args.draft_split is not None:
        parts = args.draft_split.split(",")
        if args.stage != "four_methods" or len(parts) != len(NODES) or not all(part.isascii() and part.isdecimal() for part in parts):
            parser.error("--draft-split requires four_methods and four nonnegative integers for node1 through node4")
        split = [int(part) for part in parts]
        total = sum(split)
        if total == 0:
            parser.error("--draft-split requires at least one worker")
        config["mechanism_drafts"] = total
        config["draft_splits"][str(total)] = split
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
            policy = config.get("gamma_policy")
            if isinstance(policy, dict) and isinstance(policy.setdefault("nodes", {}), dict):
                policy["nodes"][f"node{node}"] = depth
    overrides = {key: getattr(args, key) for key in WINDOW_DEFAULTS if getattr(args, key) is not None}
    if args.stage in {"four_methods", "all"}:
        if args.arrival is not None:
            config["base_rate_rps"] = args.arrival
        mode = args.measurement_mode or os.environ.get("MEASUREMENT_MODE") or config.get("measurement_mode", "snapshot")
        if mode not in ("snapshot", "full"):
            parser.error("measurement_mode must be snapshot or full")
        config["measurement_mode"] = mode
        if mode == "full":
            if overrides or args.snapshot_lookback_s is not None:
                parser.error("full measurement cannot be combined with explicit window timing flags")
            for key in (*WINDOW_DEFAULTS, "snapshot_lookback_s"):
                config.pop(key, None)
        else:
            for key, default in WINDOW_DEFAULTS.items():
                setting = os.environ.get(key.upper())
                if key in overrides:
                    config[key] = overrides[key]
                elif setting:
                    config[key] = int(setting)
                else:
                    config.setdefault(key, default)
            if args.snapshot_lookback_s is not None:
                config["snapshot_lookback_s"] = args.snapshot_lookback_s
            elif os.environ.get("SNAPSHOT_LOOKBACK_S"):
                config["snapshot_lookback_s"] = int(os.environ["SNAPSHOT_LOOKBACK_S"])
            config["grace_s"] = 0
            validate_window(**{key: config[key] for key in WINDOW_DEFAULTS})
    elif args.measurement_mode or overrides or args.arrival is not None or args.snapshot_lookback_s is not None:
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
