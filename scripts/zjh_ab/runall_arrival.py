"""Sweep FastSD parameters through the HumanEval runner."""

import argparse
import csv
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.zjh_ab.latency_percentiles import latency_values, read_records, successful
from scripts.zjh_ab.accept import load_scheduler, target_artifact_dir
from src.common_metrics import percentile, summarize_requests


DEFAULT_RATES = ",".join(f"{tenths / 10:.1f}" for tenths in range(8, 41, 4))
RUNNER = ROOT / "scripts/zjh_ab/runall_humaneval_128.sh"
ROUND_LABEL = "fastsd_h1_A1"
FIELDS = (
    "rate", "method", "n", "complete", "oom", "gpu_util_avg", "target_queue_wait_p50",
    "target_queue_wait_p95", "ttft_p50", "ttft_p95", "tpot_p50", "tpot_p95", "e2e_p50", "e2e_p95",
    "tok_s", "goodput_tok_s", "h2d_bytes", "evictions", "io_stall_ms", "energy_j", "power_status",
    "target_attention_backend", "attention_backend_verified", "status",
)
OOM_PATTERN = re.compile(r"(?:CUDA|NPU) out of memory|\bOutOfMemoryError\b|cudaErrorMemoryAllocation", re.I)


def parse_values(text, label, *, allow_zero=False):
    try:
        values = [float(part) for part in text.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{label} must be comma-separated numbers") from error
    if any(not math.isfinite(value) or value < 0 or (not allow_zero and value == 0) for value in values):
        sign = "non-negative" if allow_zero else "positive"
        raise argparse.ArgumentTypeError(f"{label} must be finite and {sign}")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError(f"{label} must be distinct")
    return [0.0 if value == 0 else value for value in values]


def parse_rates(text):
    return parse_values(text, "rates")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return value
    return None


def build_plan(args, *, sweep="arrival"):
    try:
        fixed_rate = args.arrival_rate if sweep == "lambda" else None
        if sweep == "lambda" and fixed_rate is None:
            fixed_rate = float(os.environ.get("ARRIVAL_RATE") or 1.6)
        port_base = args.port_base if args.port_base is not None else int(os.environ.get("PORT_BASE") or 41003)
        tunnel_base = args.tunnel_base if args.tunnel_base is not None else int(os.environ.get("TUNNEL_BASE") or 41004)
    except ValueError as error:
        raise ValueError("ARRIVAL_RATE, PORT_BASE and TUNNEL_BASE must be numeric") from error
    if sweep == "lambda" and (number(fixed_rate) is None or fixed_rate <= 0):
        raise ValueError("fixed arrival rate must be finite and positive")
    sweep_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:12]
    report = args.reports_dir.expanduser().resolve() / f"{sweep}_{sweep_id}"
    rounds = []
    values = args.lambdas if sweep == "lambda" else args.rates
    tag = "l" if sweep == "lambda" else "r"
    ports = set()
    for slot, value in enumerate(values):
        port, tunnel = port_base + 2 * slot, tunnel_base + 2 * slot
        if not (1 <= port <= 65535 and 1 <= tunnel <= 65535):
            raise ValueError("sweep port range must fit in 1..65535")
        if port == tunnel or port in ports or tunnel in ports:
            raise ValueError("target and tunnel ports must be distinct for all rounds")
        ports.update((port, tunnel))
        value_tag = str(value).replace("+", "")
        run_tag = f"{sweep}_{sweep_id}_{tag}{value_tag}"
        folder = report / str(value)
        overrides = {
            "RUNALL_SUITE": sweep, "RUN_TAG": run_tag, "REPORT_ROOT": str(folder),
            "PORT_BASE": str(port), "TUNNEL_BASE": str(tunnel), "PORT": str(port),
            "TUNNEL_PORT": str(tunnel),
            "ARRIVAL_DISTRIBUTION": "poisson", "ARRIVAL_RATE": str(fixed_rate if sweep == "lambda" else value),
        }
        if sweep == "lambda":
            overrides.update(WAIT_LAMBDA=str(value), WAIT_LINEAR_UNTIL_S="0", WAIT_LINEAR_ALPHA="")
        command = ["env", *(f"{key}={setting}" for key, setting in overrides.items()), "bash", str(RUNNER)]
        rounds.append((value, run_tag, folder, command))
    return fixed_rate, report, rounds


def plan_text(report, rounds, *, sweep="arrival"):
    label = "lambda" if sweep == "lambda" else "rate"
    values = ",".join(str(row[0]) for row in rounds)
    lines = [f"report={report}", "method=fastsd", f"{label}s={values}"]
    if sweep == "lambda":
        lines.append("aging=exp(lambda * wait_s), FASTSD_WAIT_LINEAR_UNTIL_S=0")
    for value, run_tag, _, command in rounds:
        runner_plan = subprocess.check_output([*command, "--plan"], cwd=ROOT, text=True)
        lines.extend((f"{label}={value} run_tag={run_tag}", shlex.join(command), runner_plan.rstrip()))
    return "\n".join(lines) + "\n"


def target_measurement_window(records):
    starts = [value for row in records if (value := number(row.get("target_arrival_epoch_ns"))) is not None]
    ends = [value for row in records if (value := number(row.get("target_completion_epoch_ns"))) is not None]
    if not starts or not ends or min(starts) >= max(ends):
        return None
    return min(starts) / 1e9, max(ends) / 1e9


def gpu_utilization(path, window):
    if not path.is_file() or window is None:
        return None, 0, []
    values, indices = [], set()
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.reader(line for line in source if line.strip() and not line.startswith("#")):
            try:
                timestamp = datetime.fromisoformat(row[0]).timestamp()
                util = float(row[6])
                index = int(row[3])
            except (ValueError, IndexError):
                continue
            if window[0] <= timestamp <= window[1] and 0 <= util <= 100:
                values.append(util)
                indices.add(index)
    return (sum(values) / len(values) if values else None), len(values), sorted(indices)


def queue_trend(records):
    arrival_key = ("target_arrival_epoch_ns" if all(number(row.get("target_arrival_epoch_ns")) is not None for row in records)
                   else "scheduled_arrival_s")
    arrivals = [(number(row.get(arrival_key)), number(row.get("target_prefill_queue_wait_ms")))
                for row in records]
    if len(arrivals) < 9 or any(arrival is None or wait is None or wait < 0 for arrival, wait in arrivals):
        return None, []
    arrivals.sort()
    boundaries = [len(arrivals) * group // 3 for group in range(4)]
    medians = [percentile([wait for _, wait in arrivals[start:end]], 0.5)
               for start, end in zip(boundaries, boundaries[1:])]
    growing = medians[0] < medians[1] < medians[2] and medians[2] - medians[0] > max(50.0, medians[0] * 0.25)
    return growing, medians


def has_oom(logs):
    for path in logs:
        if path.is_file():
            with path.open(encoding="utf-8", errors="replace") as source:
                if any(OOM_PATTERN.search(line) for line in source):
                    return True
    return False


def summarize(rate, run_id, result, log, returncode):
    report = load_json(result / "report.json")
    accepted = report[0] if report else {}
    expected_n = accepted.get("expected_requests", 164)
    condition = result / f"{run_id}_{ROUND_LABEL}"
    edge = condition / "edge"
    target = Path(target_artifact_dir(condition))
    records = read_records(edge.glob("edge_metrics_proc*.jsonl"))
    valid = [record for record in records if successful(record)]
    task_ids = {row.get("task_id", row.get("sample_id")) for row in valid}
    span = number(accepted.get("span_s"))
    metrics = summarize_requests(records, method="fastsd", dataset="humaneval",
                                 workload_hash=None, run_id=run_id, wallclock_s=span if span and span > 0 else None)
    scheduler = load_scheduler(condition)
    energy = load_json(target / "energy_metrics.json")
    transfers = scheduler.get("cache_transfers") or {}
    residency = scheduler.get("kv_residency") or {}
    oom = bool(accepted.get("oom") or transfers.get("prefetch_allocation_oom")
               or scheduler.get("prefetch_allocation_oom") or has_oom((log, *condition.rglob("*.log"))))
    edge_failed_in_log = False
    if log.is_file():
        with log.open(encoding="utf-8", errors="replace") as source:
            edge_failed_in_log = any("WARN: edge failed for " in line for line in source)
    edge_failure = len(valid) < len(records) or edge_failed_in_log
    complete = (returncode == 0 and accepted.get("complete") is True and not oom and not edge_failure
                and len(valid) == len(task_ids) == expected_n and None not in task_ids)
    if oom:
        status = "oom"
    elif edge_failure:
        status = "edge_failure"
    elif complete:
        status = "complete"
    elif accepted.get("status") == "failed":
        status = "failed"
    elif accepted and (len(valid) != expected_n or len(task_ids) != expected_n or None in task_ids):
        status = "incomplete"
    else:
        status = "failed"
    util_path = target / "gpu_samples.csv"
    if not util_path.is_file():
        util_path = target / "gpu_power.txt"
    gpu_avg, gpu_n, gpu_indices = gpu_utilization(util_path, target_measurement_window(valid))
    if gpu_avg is None and (gpu_avg := number(energy.get("gpu_util_avg"))) is not None:
        gpu_n = energy.get("gpu_util_samples", 0)
        gpu_indices = energy.get("sampled_gpu_indices", [])
    growing, medians = queue_trend(valid)
    slo_goodput = number(metrics["goodput_tok_s_slo"])
    row = dict(rate=rate, run_id=run_id, method="fastsd", n=len(valid), complete=complete, oom=oom,
               status=status, edge_failure=edge_failure, returncode=returncode,
               error="; ".join(accepted.get("issues", [])) or (f"runner exit {returncode}" if returncode else None),
               result_dir=str(result), expected_n=expected_n, span_basis=accepted.get("span_basis"),
               observed_n=len(records), gpu_util_avg=gpu_avg, gpu_util_samples=gpu_n, gpu_indices=gpu_indices,
               queue_wait_growing=growing,
               prefill_queue_wait_p50_by_arrival_third=medians, tok_s=metrics["throughput_tok_s"],
               goodput_tok_s=metrics["goodput_tok_s"] if slo_goodput is None else slo_goodput,
               goodput_basis="successful_completion" if slo_goodput is None else "configured_slo",
               h2d_bytes=transfers.get("h2d_bytes"), evictions=residency.get("residency_evictions"),
               io_stall_ms=metrics["io_stall"]["total_ms"], io_stall_available_count=metrics["io_stall"]["available_count"],
               energy_j=energy.get("system_energy_j", energy.get("energy_j")),
               power_status=accepted.get("power_status", energy.get("measurement_status")),
               target_attention_backend=accepted.get("target_attention_backend"),
               attention_backend_verified=accepted.get("attention_backend_verified"))
    if "wait_priority_config" in scheduler:
        row["wait_priority_config"] = scheduler["wait_priority_config"]
    queue_key = ("target_prefill_queue_wait_ms" if any(
        row.get("target_prefill_queue_wait_ms") is not None for row in valid) else "queue_wait_ms")
    for label, key in (("target_queue_wait", queue_key), ("ttft", "ttft_ms"),
                       ("tpot", "tpot_ms"), ("e2e", "e2e_ms")):
        values = sorted(latency_values(valid, key))
        row[f"{label}_samples"] = len(values)
        for point in (50, 95):
            row[f"{label}_p{point}"] = percentile(values, point / 100)
    return row


def select_best(rows, explicit_limit):
    complete = [row for row in rows if row["complete"] and not row["oom"] and not row.get("edge_failure")]
    reference = min((row for row in complete if row["ttft_p95"] is not None),
                    key=lambda row: row["rate"], default=None)
    ttft_limit = explicit_limit
    if ttft_limit is None and reference is not None:
        ttft_limit = 3 * reference["ttft_p95"]
    candidates = []
    for row in rows:
        if not row["complete"] or row["oom"] or row.get("edge_failure"):
            row["selection_exclusion"] = row["status"]
        elif row["queue_wait_growing"] is not False:
            row["selection_exclusion"] = "queue_wait_growing" if row["queue_wait_growing"] else "queue_wait_unavailable"
        elif row["ttft_p95"] is None or row["ttft_p95"] > ttft_limit:
            row["selection_exclusion"] = "ttft_p95_missing_or_above_limit"
        elif row["goodput_tok_s"] is None:
            row["selection_exclusion"] = "goodput_unavailable"
        else:
            row["selection_exclusion"] = None
            candidates.append(row)
    ranked = sorted(candidates, key=lambda row: (
        not (row["gpu_util_avg"] is not None and 70 <= row["gpu_util_avg"] <= 90),
        -row["goodput_tok_s"], row["ttft_p95"], row["rate"],
    ))
    best = ranked[0] if ranked else None
    return dict(best_rate=best["rate"] if best else None, best_run_id=best["run_id"] if best else None,
                ranked_rates=[row["rate"] for row in ranked], gpu_util_preferred_pct=[70, 90],
                ttft_p95_limit_ms=ttft_limit, ttft_reference_rate=reference["rate"] if reference and explicit_limit is None else None,
                queue_growth_rule="strictly rising prefill queue medians across three arrival thirds, up by >50 ms and >25%")


def execute_rate(command, log):
    with log.open("x", encoding="utf-8") as output:
        with subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, start_new_session=True) as process:
            try:
                return process.wait()
            except KeyboardInterrupt:
                process.terminate()
                process.wait()
                raise


def run(args):
    _, report, rounds = build_plan(args)
    return run_sweep(args, report, rounds)


def verify_wait_config(row, requested):
    observed = row.get("wait_priority_config") or {}
    effective = number(observed.get("lambda"))
    formula = observed.get("formula")
    verified = effective == requested and formula == "exp" and number(observed.get("linear_until_s")) == 0
    row.update(effective_lambda=effective, aging_formula=formula, lambda_verified=verified)
    if row["complete"] and not verified:
        row.update(complete=False, status="lambda_unverified",
                   error=f"expected exp aging with lambda={requested}, got {observed}")


def run_sweep(args, report, rounds, *, sweep="arrival", fixed_rate=None):
    lambda_sweep = sweep == "lambda"
    label = "lambda" if lambda_sweep else "rate"
    fields = ("lambda", "effective_lambda", "aging_formula", "lambda_verified", *FIELDS) if lambda_sweep else FIELDS
    plan = plan_text(report, rounds, sweep=sweep)
    if args.plan:
        print(plan, end="")
        return 0
    ttft_limit = None if lambda_sweep else args.ttft_p95_limit_ms
    if ttft_limit is not None and (number(ttft_limit) is None or ttft_limit <= 0):
        raise ValueError("arrival_sweep.ttft_p95_limit_ms must be finite and positive")
    report.mkdir(parents=True, exist_ok=False)
    (report / "run_plan.txt").write_text(plan, encoding="utf-8")
    rows = []
    try:
        for value, run_id, folder, command in rounds:
            print(f"Running FastSD {label}={value:g} ({run_id})", flush=True)
            result = folder / run_id
            rate = fixed_rate if lambda_sweep else value
            try:
                if os.path.lexists(result):
                    raise FileExistsError(f"run_id already exists: {result}")
                folder.mkdir(exist_ok=False)
                log = folder / "runner.log"
                returncode = execute_rate(command, log)
                row = summarize(rate, run_id, result, log, returncode)
            except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as error:
                row = dict(rate=rate, run_id=run_id, method="fastsd", n=0, complete=False, oom=False,
                           status="failed", error=str(error))
            if lambda_sweep:
                row.update({"lambda": value, "rate": rate})
                verify_wait_config(row, value)
            rows.append({**dict.fromkeys(fields), **row})
            print(f"{label}={value:g} status={row['status']} logs={folder}", flush=True)
    finally:
        summary = {"runs": rows}
        if lambda_sweep:
            summary["arrival_rate_rps"] = fixed_rate
        else:
            summary["selection"] = select_best(rows, ttft_limit)
        with (report / f"{sweep}_summary.tsv").open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields, delimiter="\t", extrasaction="ignore", restval="")
            writer.writeheader()
            comparison_fields = ("gpu_util_avg", "tok_s", "goodput_tok_s", "h2d_bytes", "evictions",
                                 "io_stall_ms", "energy_j", "target_queue_wait_p50", "target_queue_wait_p95",
                                 "ttft_p50", "ttft_p95", "tpot_p50", "tpot_p95", "e2e_p50", "e2e_p95")
            writer.writerows(row if row["complete"] else {**row, **dict.fromkeys(comparison_fields)} for row in rows)
        write_json(report / f"{sweep}_summary.json", summary)
    print(f"Report: {report}")
    if not lambda_sweep:
        print(f"Best rate: {summary['selection']['best_rate']}")
    return int(any(not row["complete"] for row in rows))


def add_sweep_arguments(parser):
    parser.add_argument("--plan", action="store_true", help="print the sweep without touching disk or starting jobs")
    parser.add_argument("--methods", choices=("fastsd",), default="fastsd")
    parser.add_argument("--reports-dir", type=Path, default=os.environ.get("REPORT_ROOT") or ROOT / "reports")
    parser.add_argument("--port-base", type=int)
    parser.add_argument("--tunnel-base", type=int)


def launch_sweep(parser, runner, *, sweep="arrival"):
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        return runner(args)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(1, f"runall_{sweep}: {error}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_sweep_arguments(parser)
    parser.add_argument("--rates", type=parse_rates, default=DEFAULT_RATES, help=f"default: {DEFAULT_RATES}")
    parser.add_argument("--ttft-p95-limit-ms", type=float)
    return launch_sweep(parser, run)


if __name__ == "__main__":
    raise SystemExit(main())
