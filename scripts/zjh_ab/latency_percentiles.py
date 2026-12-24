#!/usr/bin/env python3
"""Write per-method latency distributions from a runall experiment directory."""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common_metrics import percentile, summarize_requests


PERCENTILES = (1, 5, 10, 25, 50, 75, 90, 95, 97, 99, 99.5, 99.9)
METRICS = ("e2e_ms", "ttft_ms", "tpot_ms", "queue_wait_ms", "arrival_lag_ms")


def read_records(paths):
    records = []
    for path in sorted(paths):
        with path.open(encoding="utf-8") as source:
            records.extend(json.loads(line) for line in source if line.strip())
    return records


def successful(record):
    status = str(record.get("status", "ok")).lower()
    return record.get("success") is not False and status not in {"error", "failed", "timeout", "cancelled", "canceled"}


def latency_values(records, metric):
    for row in records:
        if metric == "tpot_ms" and (row.get("generated_tokens", row.get("output_tokens")) or 0) <= 1:
            continue
        value = row.get(metric)
        if metric == "e2e_ms" and value is None:
            value = row.get("request_e2e_ms")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
            yield float(value)


def display(value):
    return "n/a" if value is None else f"{value:.3f}"


def write_report(root):
    manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
    status_path = root / "rounds.json"
    rounds = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    dataset = manifest["dataset"]
    lines = [
        f"run={manifest['run_id']} dataset={dataset['name']} expected_requests={manifest['num_requests']}",
        f"workload_hash={manifest['workload_hash']} instances={manifest['instances']}",
        f"arrival={dataset['arrival_distribution']} rate={dataset['arrival_rate_rps']} seed={dataset['arrival_seed']}",
        "All latencies in ms. Linear interpolation over successful requests. TPOT requires >1 output token.",
        "AR uses edge streaming and greedy decoding. Its TTFT includes target queue wait.",
        "TTFT fallback samples are included and counted. Missing measurements are shown as n/a.",
    ]
    columns = ("metric", "n", "unavailable", "min", "mean", *(f"p{point}" for point in PERCENTILES), "max")
    from src.experiment_methods import METHODS
    selected = manifest.get("methods")
    methods = selected if selected and set(selected).issubset(METHODS) else ("ar", "standard_sd", "specedge", "fastsd")
    for method in methods:
        round_info = rounds.get(method, {})
        label = round_info.get("method", method)
        if method == "specedge":
            paths = (root / "specedge" / "requests").glob("client_*_requests.jsonl")
        else:
            paths = (root / method / "edge").glob("edge_metrics_proc*.jsonl")
        observed = read_records(paths)
        valid = [row for row in observed if successful(row)]
        fallback = sum(row.get("ttft_fallback_to_e2e") is True for row in valid)
        summary = summarize_requests(
            observed, method=label, dataset=dataset["name"], workload_hash=manifest["workload_hash"],
            run_id=manifest["run_id"],
        )
        lines.extend((
            "", f"[{label}] status={round_info.get('status', 'pending')} observed={len(observed)} "
            f"successful={len(valid)} failed={len(observed) - len(valid)} TTFT_fallback={fallback} "
            f"tok/s={display(summary['throughput_tok_s'])}",
        ))
        if round_info.get("error"):
            lines.append(str(round_info["error"]))
        lines.append("\t".join(columns))
        for metric in METRICS:
            values = sorted(latency_values(valid, metric))
            distribution = (
                values[0], sum(values) / len(values),
                *(percentile(values, point / 100) for point in PERCENTILES), values[-1],
            ) if values else [None] * (len(PERCENTILES) + 3)
            lines.append("\t".join((metric, str(len(values)), str(len(valid) - len(values)), *map(display, distribution))))
    path = root / "latency_percentiles.txt"
    temporary = path.with_suffix(".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    print(write_report(parser.parse_args().run_dir))
