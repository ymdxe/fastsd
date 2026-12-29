#!/usr/bin/env python3
"""Validate measurements, lock SLOs and reconstruct campaign reports from CSV."""
import argparse
from bisect import bisect_right
import csv
from datetime import datetime
from decimal import Decimal, ROUND_CEILING
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.common_metrics import percentile
from src.draft_work_queue import CLAIM_FIELDS
from src.final_metrics import DELIVERY_READY, TOKEN_FIELDS, WINDOW_DEFAULTS, WORKER_GAMMA_FIELDS
from src.run_artifacts import replace_json, sha256, utc_now

csv.field_size_limit(max(csv.field_size_limit(), 16 * 1024 * 1024))
METRICS = ("ttft_ms", "tpot_ms", "e2e_ms")
PERCENTILES = (50, 85, 90, 95)
WINDOW_PERCENTILES = (50, 90, 95, 99)
COHORT_TREND_FIELDS = tuple(
    f"{cohort}_{metric}" for cohort in ("completion", "snapshot")
    for metric in ("throughput_tok_s", "ttft_p95_ms", "tpot_p95_ms", "e2e_p95_ms")
)
WINDOW_TREND_FIELDS = (
    "method", "measurement_mode", "status", "reason", "duration_s", "n_planned", "n_missing", "failed_count", "first_hard_error",
    "throughput_req_s", "io_stall_source", "snapshot_start_s", "snapshot_at_s", "snapshot_lookback_s", "snapshot_reached",
    "n_snapshot_tokens", "n_snapshot_completed", "n_ok", *COHORT_TREND_FIELDS,
    "client_delivered_tokens", "client_delivery_throughput_tok_s", "client_tokens_from_unfinished_requests",
    "throughput_tok_s", "goodput_s", "goodput_tok_s", "throughput_tok_per_j", "goodput_tok_per_j",
    "gpu_energy_j", "gpu_avg_power_w", "io_stall_s", "ttft_p95_ms", "tpot_p95_ms", "e2e_p95_ms",
    "target_kv_reclaim_policy", "target_kv_victim_policy", "target_kv_evictions", "target_kv_restores",
    "target_kv_eos_releases", "target_peak_gpu_kv_bytes",
    "snapshot_first_event_ttft_avg_ms", "n_first_event_ttft_samples", "n_ttft_samples",
    "target_pool_ready_first", "target_pool_overdue_prefill_selected", "ar_scheduler", "target_ar_overdue_prefill_selected",
    "window_pool_prefill_admissions", "window_pool_verify_admissions",
    "window_pool_mixed_batches", "window_pool_demand_batches", "target_kv_restore_mode",
    "target_prefetch_copy_count", "target_prefetch_bytes", "target_prefetch_ready_hits",
    "window_h2d_bytes", "window_d2h_bytes", "window_dispatched_predictions", "window_prefetch_budget_evictions",
)


def read_csv(path):
    if path is None or not Path(path).is_file():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_specedge_transfers(target):
    copies = read_csv(target / "specedge_transfers.csv")
    for row in copies:
        row.update(bytes=int(row["bytes"]), duration_ms=float(row["duration_ms"]),
                   submitted_epoch_s=int(row["start_epoch_ns"]) / 1e9)
    return copies


def csv_write(path, rows, *, fields=()):
    if not isinstance(rows, list):
        rows = list(rows)
    # Discover columns without materializing every key of a long token trace.
    names = dict.fromkeys(fields)
    for row in rows:
        names.update(row)
    names = list(names)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        writer = csv.DictWriter(stream, names)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})
    temporary.replace(path)


def json_file(path):
    return json.loads(path.read_text()) if path is not None and Path(path).is_file() else {}


def collect_worker_gammas(directory, spec):
    rows = []
    histogram = {}
    for path in sorted((directory / "raw").glob("node*/worker-gamma-*.csv")):
        for row in read_csv(path):
            depth = row["worker_gamma"]
            if depth:
                histogram[depth] = histogram.get(depth, 0) + 1
            rows.append({**row, "config_id": spec["config_id"]})
    csv_write(directory / "csv" / "worker_gammas.csv", rows, fields=[*WORKER_GAMMA_FIELDS, "config_id"])
    return dict(n_worker_gamma_records=len(rows), observed_worker_gamma_histogram=histogram if rows else None)


def json_lines(path):
    if path is None or not Path(path).is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def number(value):
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None
    except (TypeError, ValueError):
        return None


def values(rows, key):
    return [value for row in rows if (value := number(row.get(key))) is not None]


def specedge_completion_stats(rows):
    """Aggregate edge diagnostics over the same completed-request cohort."""
    observed = [row for row in rows if row.get("specedge_implementation") == "standard_sd_single_chain"]
    depths = Counter()
    for row in observed:
        depths.update(json.loads(row["verify_gamma_histogram"]))
    return {
        "specedge_completion_verify_gamma_histogram": dict(depths) if observed else None,
        **{f"specedge_completion_{key}": int(sum(values(observed, key))) if observed else None
           for key in ("ahead_generated_tokens", "ahead_reused_tokens", "ahead_discarded_tokens")},
    }


def window_latencies(samples):
    result = {}
    for metric, observations in samples.items():
        stem = metric.removesuffix("_ms")
        result[f"{stem}_avg_ms"] = statistics.fmean(observations) if observations else None
        for quantile in WINDOW_PERCENTILES:
            result[f"{stem}_p{quantile}_ms"] = percentile(observations, quantile / 100)
    return result


def successful(row):
    return str(row.get("success", "")).lower() == "true"


def ratio(num, den):
    return num / den if den else None


def intervals_union(rows):
    merged = []
    for begin, end in sorted(rows):
        if end < begin:
            raise ValueError("invalid interval")
        if merged and begin <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((begin, end))
    return merged


def interval_total(rows):
    return sum(end - begin for begin, end in intervals_union(rows))


def overlap(begin, end, intervals):
    # Forward spans are sorted and disjoint. Do not scan a multi-hour
    # workload for every individual KV copy.
    total = 0
    index = max(0, bisect_right(intervals, (begin, math.inf)) - 1)
    while index < len(intervals) and intervals[index][0] < end:
        start, stop = intervals[index]
        total += max(0, min(end, stop) - max(begin, start))
        index += 1
    return total


def goodput(requests, duration, limits):
    counts = {metric: 0 for metric in (*METRICS, "joint")}
    for row in requests:
        passes = {key: successful(row) and (observed := number(row.get(key))) is not None
                  and 0 <= observed <= float(limits[key]) for key in METRICS}
        for key, passed in passes.items():
            counts[key] += passed
        counts["joint"] += all(passes.values())
    return {f"{key}_{suffix}": result for key, count in counts.items() for suffix, result in (
        ("satisfied", count), ("satisfaction_ratio", ratio(count, len(requests))),
        ("goodput_rps", ratio(count, duration)))}


def queue_depth(rows, start, end):
    if start is None or end is None or end <= start:
        return []
    # Count RPCs once even when a prefill is split across several batches.
    first_launch = {}
    for row in rows:
        begin, stop = row.get("enqueued_ns"), row.get("launched_ns")
        if begin is None or stop is None:
            continue
        identifier = row["pid"], row.get("rpc_id") or begin
        if identifier not in first_launch or stop < first_launch[identifier][1]:
            first_launch[identifier] = (begin, stop)
    delta = {}
    for begin, stop in first_launch.values():
        if stop > begin:
            delta[begin] = delta.get(begin, 0) + 1
            delta[stop] = delta.get(stop, 0) - 1
    depth = 0
    result = []
    for moment, change in sorted(delta.items()):
        depth += change
        result.append({"target_monotonic_ns": moment, "queue_length": depth})
    return result


def edge_activity(records, split, start, end):
    workers = {(f"node{node}", proc): [] for node, drafts in enumerate(split, 1) for proc in range(drafts)}
    changes = {}
    for row in records:
        arrivals, actual, completion = (number(row.get(key)) for key in (
            "scheduled_arrival_s", "actual_arrival_s", "completion_epoch_s"))
        if actual is None or completion is None or start is None or end is None:
            continue
        key = row["node"], int(row["proc_id"])
        workers[key].append((start + actual, max(start + actual, min(end, completion))))
        if actual > arrivals:
            changes[arrivals] = changes.get(arrivals, 0) + 1
            changes[actual] = changes.get(actual, 0) - 1
    depth = 0
    edge_depth = []
    for timestamp, change in sorted(changes.items()):
        depth += change
        edge_depth.append(dict(seconds_since_gate=timestamp, queue_length=depth))
    duration = end - start if start is not None and end is not None else None
    utilization = []
    for (node, proc), intervals in workers.items():
        busy = interval_total(intervals) if duration else None
        utilization.append(dict(node=node, proc_id=proc, requests=len(intervals), busy_s=busy,
                                idle_s=max(0, duration - busy) if busy is not None else None,
                                utilization=ratio(busy, duration) if busy is not None else None))
    return edge_depth, utilization


def transfer_rows(events, trace_complete):
    # Join on process-unique ticket ID, then deduplicate repeated copies by
    # owner/session/version/valid length. Each ticket copies a logical KV block.
    def operation(row):
        return row["pid"], row["ticket_id"], row["chunk_end"]

    spans = {operation(row): row for row in events if row.get("operation") == "kv_copy"}
    submits = [row for row in events if row["kind"] == "kv_copy_submit"]
    consumes = {(row["pid"], row["ticket_id"]): row for row in events if row["kind"] == "kv_consumed"}
    forwards = intervals_union([(row["start_ms"], row["end_ms"]) for row in events
                                if row.get("operation") == "target_forward"])
    restored_cpu_blocks = {(row["pid"], row.get("cache_owner"), row.get("session_epoch"), row.get("source_identity"))
                           for row in submits if row["direction"] == "h2d" and (row["pid"], row["ticket_id"]) in consumes}
    seen = {}
    rows = []
    for entry in sorted(submits, key=lambda row: row.get("submitted_mono_s") or row["mono_ns"] / 1e9):
        timing = spans.get(operation(entry), {})
        consume = consumes.get((entry["pid"], entry["ticket_id"]))
        block = tuple(entry.get(key) for key in ("pid", "direction", "cache_owner", "session_epoch", "content_version", "valid_len", "chunk_end"))
        repeated = block in seen and seen[block] != entry["ticket_id"]
        seen[block] = entry["ticket_id"]
        begin, end = timing.get("start_ms"), timing.get("end_ms")
        elapsed = end - begin if begin is not None and end is not None else None
        used = True if consume else False if trace_complete and entry["direction"] == "h2d" else None
        if entry["direction"] == "d2h" and entry.get("destination_identity") is not None:
            location = entry["pid"], entry.get("cache_owner"), entry.get("session_epoch"), entry["destination_identity"]
            used = True if location in restored_cpu_blocks else False if trace_complete else None
        rows.append({**entry, "start_ms": begin, "end_ms": end, "duration_ms": elapsed,
                     "bandwidth_bytes_per_s": ratio(entry["bytes"] * 1000, elapsed),
                     "device_compute_overlap_ms": overlap(begin, end, forwards) if elapsed is not None else None,
                     "useful": used, "repeated_block": repeated,
                     "task_id": consume.get("task_id") if consume else None,
                     "consume_mono_ns": consume.get("mono_ns") if consume else None})
    return rows


def phase(epoch, start, stop):
    if epoch is None or start is None:
        return None
    if epoch < start:
        return "startup_or_warmup"
    return "measured" if stop is None or epoch <= stop else "drain"


def gpu_samples(path):
    if not path.is_file():
        return []
    names = "timestamp_iso monotonic_s seq gpu_index gpu_name power_w utilization_gpu_pct memory_used_mib temperature_c query_ms".split()
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader((line for line in stream if not line.startswith("#")), fieldnames=names))
    return [{**row, "timestamp_epoch_s": datetime.fromisoformat(row["timestamp_iso"]).timestamp()}
            for row in rows if row.get("timestamp_iso") and row["timestamp_iso"] != "timestamp_iso"]


def integrated_power(samples, start, stop, *, device_indices=None, max_gap_s=None):
    if start is None or stop is None or stop <= start:
        return None
    result = 0.0
    groups = device_indices if device_indices is not None else {row["gpu_index"] for row in samples}
    if not groups:
        return None
    for group in groups:
        rows = sorted((float(row["timestamp_epoch_s"]), number(row["power_w"])) for row in samples
                      if row["gpu_index"] == group)
        covered = 0.0
        for (a, pa), (b, pb) in zip(rows, rows[1:]):
            lo, hi = max(a, start), min(b, stop)
            if (hi <= lo or pa is None or pb is None or pa < 0 or pb < 0
                    or (max_gap_s is not None and b - a > max_gap_s)):
                continue
            first = pa + (pb - pa) * (lo - a) / (b - a)
            last = pa + (pb - pa) * (hi - a) / (b - a)
            result += (first + last) * (hi - lo) / 2
            covered += hi - lo
        if not covered or not math.isclose(covered, stop - start, abs_tol=.01):
            return None
    return result


def collect_window_power(target, spec, scheduler, start, stop):
    path = target / "gpu_samples.csv"
    if not path.is_file():
        path = target / "gpu_power.txt"
    samples = gpu_samples(path)
    metadata = {}
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.startswith("#"):
                    break
                key, delim, value = line[2:].strip().partition("=")
                if delim:
                    metadata[key] = value
    runtime = spec.get("runtime_env", {})
    devices = runtime.get("TARGET_TP_GPUS") or runtime.get("TARGET_GPU") or metadata.get("gpus", "")
    expected = {str(index) for index in scheduler.get("target_npu_indices", ())}
    if not expected:
        expected = {item for item in map(str.strip, devices.split(",")) if item.isdecimal()}
    is_npu = runtime.get("TARGET_BACKEND") == "npu" or path.name == "gpu_samples.csv"
    interval_ms = number(metadata.get("interval_ms")) or (1000 if is_npu else 250)
    max_gap = max(5 * interval_ms / 1000, 2.0)
    energy_j = integrated_power(samples, start, stop, device_indices=expected, max_gap_s=max_gap)
    seconds = stop - start if start is not None and stop is not None and stop > start else None
    for sample in samples:
        sample["energy_device"] = sample["gpu_index"] in expected
    return samples, dict(gpu_energy_j=energy_j,
                         gpu_avg_power_w=energy_j / seconds if energy_j is not None else None,
                         energy_scope="target_accelerators", energy_device_indices=sorted(expected),
                         energy_start_epoch_s=start, energy_end_epoch_s=stop, energy_max_sample_gap_s=max_gap)


# Only synchronous dependencies of the next forward. Submission, bind,
# background reclamation, allocator work and general scheduler idle are not waits.
FORWARD_IO_STAGES = frozenset({
    "admission_wait", "consume_sync", "protect_write", "demand_reclaim", "demand_staging",
    "synchronous_copy", "paged_prefetch_wait", "budget_prefetch_wait", "prefetch_ready",
})


def exposed_intervals(waits, forwards):
    """Subtract the union of device forwards from the union of KV waits."""
    busy = intervals_union(forwards)
    i = 0
    for left, right in intervals_union(waits):
        while i < len(busy) and busy[i][0] < right:
            begin, end = busy[i]
            if left < begin:
                yield left, begin
            left = max(left, end)
            if left >= right:
                break
            i += 1
        if left < right:
            yield left, right


def collect_io_stall(events, trace_status, trace_complete, start, stop, *, exposed=None):
    """Wall time in forward-dependent KV waits with no target forward running."""
    origins = {row["pid"]: row.get("origin_epoch_ns", row.get("epoch_ns"))
               for row in events if row["kind"] == "gpu_clock_origin"}
    observed = any(row["kind"] == "window_kv_io_start" and row.get("stall_basis") == "forward_blocked_v1"
                   for row in events)
    complete = (trace_complete and observed and start is not None and stop is not None and stop > start
                and not any(row.get("unresolved_kv_io_waits") or row.get("kv_io_wait_drops") for row in trace_status))
    begin_ns = round(start * 1e9) if start is not None else None
    stop_ns = round(stop * 1e9) if stop is not None else None
    # H1 completion notifications can lag the actual copy (polling). Don't
    # charge the notification delay or wait for every ticket in the frontier.
    blockers = {(row["pid"], ticket) for row in events if row.get("stage") == "admission_wait"
                for ticket in row["ticket_ids"]}
    copy_ends = {}
    if blockers:
        for row in events:
            if row.get("operation") != "kv_copy":
                continue
            key = row["pid"], row["ticket_id"]
            origin = origins.get(row["pid"])
            if key in blockers and origin is not None:
                copy_ends[key] = origin + round(row["end_ms"] * 1e6)

    intervals, compute, waits = [], [], []
    for row in events:
        forward = row.get("operation") == "target_forward"
        if row["kind"] == "kv_io_host_wait" and row.get("stage") in FORWARD_IO_STAGES:
            lo, hi = row["start_epoch_ns"], row["end_epoch_ns"]
            if row["stage"] == "admission_wait":
                ends = [copy_ends.get((row["pid"], ticket)) for ticket in row["ticket_ids"]]
                if not ends or None in ends:
                    complete = False
                    continue
                hi = max(lo, min(hi, min(ends)))
        elif row["kind"] == "cuda_span" and (forward or row["operation"] == "kv_io_wait"):
            origin = origins.get(row["pid"])
            if origin is None:
                complete = False
                continue
            lo = origin + round(row["start_ms"] * 1e6)
            hi = origin + round(row["end_ms"] * 1e6)
        else:
            continue
        clipped = None
        if hi < lo:
            complete = False
        elif begin_ns is not None and stop_ns is not None:
            left, right = max(lo, begin_ns), min(hi, stop_ns)
            clipped = max(0, right - left)
            if clipped:
                (compute if forward else intervals).append((left, right))
        if not forward:
            waits.append({**row, "start_epoch_ns": lo, "end_epoch_ns": hi,
                          "measurement_overlap_s": clipped / 1e9 if clipped is not None else None})
    if not complete:
        return waits, None
    segments = list(exposed_intervals(intervals, compute))
    if exposed is not None:
        exposed.extend(segments)
    return waits, sum(end - begin for begin, end in segments) / 1e9


def save_io_stall(directory, summary, events, trace_status, trace_complete, start, stop):
    exposed = []
    waits, seconds = collect_io_stall(events, trace_status, trace_complete, start, stop, exposed=exposed)
    summary.update(io_stall_s=seconds, io_stall_source="forward_blocked_v1" if seconds is not None else None,
                   io_stall_start_epoch_s=start, io_stall_end_epoch_s=stop)
    keys = {key: summary[key] for key in ("run_id", "config_id")}
    csv_write(directory / "csv" / "io_stall_events.csv", [{**row, **keys} for row in waits],
              fields=[*keys, "kind", "direction", "stage", "start_epoch_ns", "end_epoch_ns", "measurement_overlap_s"])
    csv_write(directory / "csv" / "io_stall_intervals.csv",
              ({**keys, "start_epoch_ns": lo, "end_epoch_ns": hi, "io_stall_s": (hi - lo) / 1e9}
               for lo, hi in exposed), fields=[*keys, "start_epoch_ns", "end_epoch_ns", "io_stall_s"])
    return waits


def rapl_totals(host_rows, start, stop):
    """Sum readable package energy over the sample-bracketed measured window."""
    if start is None or stop is None:
        return []
    result = []
    # A target and edge can be colocated. Package counters measure the host.
    for hostname in sorted({row["hostname"] for row in host_rows if row.get("hostname")}):
        rows = [row for row in host_rows if row.get("hostname") == hostname]
        node = rows[0]["node"]
        rows = sorted((float(row["timestamp_epoch_s"]), json.loads(row["rapl_json"] or "{}"))
                      for row in rows if row["node"] == node)
        package_ids = set().union(*(set(packages) for _, packages in rows))
        for package in sorted(package_ids):
            energy = covered = 0.0
            for (a, before), (b, after) in zip(rows, rows[1:]):
                lo, hi = max(a, start), min(b, stop)
                if hi <= lo:
                    continue
                first, last = before.get(package, {}), after.get(package, {})
                ea, eb, maximum = first.get("energy_uj"), last.get("energy_uj"), last.get("max_energy_range_uj")
                if ea is None or eb is None or (eb < ea and not maximum):
                    continue
                energy += (eb - ea + (maximum if eb < ea else 0)) * (hi - lo) / (b - a) / 1e6
                covered += hi - lo
            result.append(dict(hostname=hostname, node=node, package=package, covered_s=covered,
                               cpu_package_energy_j=energy if math.isclose(covered, stop - start, abs_tol=.01) else None))
    return result


def request_error(row):
    raw = json.loads(row.get("raw_json") or "{}")
    for source in (raw, row):
        if (source.get("status") in {"timeout", "failed", "request_error", "error"}
                or source.get("stop_reason") in {"request_error", "request_timeout"}
                or source.get("error_type") or source.get("error")):
            return f"{source.get('error_type') or source.get('status')}: {source.get('error') or source.get('stop_reason') or 'request error'}"[:400]
    return None


def audit_window(summary, records, workers, scheduler, samples):
    errors = summary.setdefault("validation_errors", [])
    start, end = summary.get("window_start_epoch_s"), summary.get("window_stop_epoch_s")
    failures = []
    for row in records:
        at = number(row.get("completion_epoch_s"))
        if (at is not None and start is not None and end is not None
                and not (start <= at < end or (summary.get("measurement_mode") == "full" and at == end))):
            continue
        error = request_error(row)
        if error:
            failures.append((at or 0, f"{row['sample_id']}: {error}"))
    summary.update(failed_count=len(failures), first_hard_error=min(failures)[1] if failures else None)
    if failures:
        errors.append(f"{len(failures)} failed requests, first: {summary['first_hard_error']}")
    if summary.get("stage") != "four_methods":
        return
    if summary.get("http_error_count"):
        rpc = summary["first_http_error"]
        if not summary["first_hard_error"]:
            summary["first_hard_error"] = f"{rpc['route']} HTTP {rpc['status']}"
        errors.append(f"{summary['http_error_count']} HTTP errors, first: {rpc['route']} HTTP {rpc['status']}")
    if len(records) != summary["n_planned"]:
        errors.append("missing request rows")
    if not summary.get("target_trace_complete"):
        errors.append("incomplete target trace")
    if summary["method"] not in {"target_only", "ar", "mindie"}:
        expected = {(f"node{i}", str(pid)): str(summary["worker_gamma_map"][f"node{i}"][str(pid)])
                    for i, count in enumerate(summary["draft_split"], 1) for pid in range(count)}
        observed = {(r["node"], str(r["proc_id"])): str(r["worker_gamma"]) for r in workers}
        if summary.get("gamma_assignment_mismatch"):
            errors.append("runtime gamma assignment differs from plan")
        if any(r.get("worker_gamma") and str(r["worker_gamma"]) != expected.get((r["node"], str(r["proc_id"]))) for r in records):
            errors.append("request gamma differs from worker policy")
        if observed != expected or len(workers) != len(expected) or any(r["run_id"] != summary["run_id"] for r in workers):
            errors.append(f"worker gamma mismatch: expected {len(expected)} workers, got {len(workers)}")
    if summary.get("max_tokens") and any((number(r.get("generated_tokens")) or 0) > summary["max_tokens"] for r in records):
        errors.append("generated tokens exceed max_tokens")
    tp = scheduler.get("target_tp") or {}
    size = int(summary.get("runtime_env", {}).get("TARGET_TP_SIZE") or 1)
    if summary.get("workload") == "M2" and summary.get("runtime_env", {}).get("TARGET_BACKEND") == "npu" and size != 2:
        errors.append("M2 requires two NPU ranks")
    if size > 1:
        ranks = tp.get("worker_ranks", [])
        devices = {str(i) for i in scheduler.get("target_npu_indices", [])}
        sampled = {str(r["gpu_index"]) for r in samples if number(r.get("power_w")) is not None
                   and number(r.get("utilization_gpu_pct")) is not None
                   and start is not None and end is not None and start <= float(r["timestamp_epoch_s"]) < end}
        if (tp.get("size") != size or not tp.get("rank0_forwards")
                or sorted(r["rank"] for r in ranks) != list(range(1, size))
                or any(r["forwards"] != tp["rank0_forwards"] for r in ranks)
                or len(devices) != size or not devices <= sampled):
            errors.append(f"incomplete TP{size} rank forwards or accelerator samples")
    for label, value, limit in (
        ("batch", summary.get("target_peak_batch_size"), summary["batch_size"]),
        ("tokens", summary.get("target_peak_batch_tokens"), summary["token_budget"]),
        ("effective tokens", scheduler.get("effective_token_budget"), summary["token_budget"]),
        ("resident KV", summary.get("target_peak_gpu_kv_bytes"), summary["kv_budget_mib"] * 2**20),
        ("configured KV", scheduler.get("validate_kv_budget_bytes"), summary["kv_budget_mib"] * 2**20),
        ("H1", scheduler.get("prefetch_reserved_bytes_peak"), summary["h1_prefetch_mib"] * 2**20 // size),
        ("configured H1", scheduler.get("kv_prefetch_budget_mib"), summary["h1_prefetch_mib"]),
    ):
        if value is not None and value > limit:
            errors.append(f"{label} exceeds limit: {value} > {limit}")


def window_accepted(summary):
    if summary.get("failed_count") or summary.get("round_failed") or summary.get("accepted") is False:
        return False
    if summary.get("measurement_mode") == "full" and not (
            summary.get("n_ok") == summary.get("n_planned") and (summary.get("duration_s") or 0) > 0
            and not any(summary.get(k) for k in ("truncated", "n_missing", "n_timeout", "n_cancelled"))):
        return False
    has_observations = (summary.get("snapshot_reached") is True and summary.get("n_output_tokens_before_snapshot", 0) > 0
                        if summary.get("measurement_mode") == "token_snapshot"
                        else summary.get("n_window_completed", 0) > 0 and summary.get("n_ok", 0) > 0)
    return (has_observations and summary.get("OOM") is False and summary.get("target_metrics_complete") is True
            and not summary.get("validation_errors"))


def add_snapshot_goodput(summary):
    """Use committed output tokens for goodput, including in saved snapshots."""
    if summary.get("measurement_mode") == "token_snapshot":
        rate = number(summary.get("throughput_tok_s"))
        summary.update(goodput_s=rate, goodput_tok_s=rate)
        summary.pop("goodput_req_s", None)


def collect_token_events(directory, spec, planned, records, errors, *, validate_completed):
    positions = {}
    events = []
    for path in sorted((directory / "raw").glob("node*/tokens-*.csv")):
        for row in read_csv(path):
            sample_id = row.get("sample_id")
            plan = planned.get(sample_id)
            previous_position, previous_at = positions.get(sample_id, (0, None))
            elapsed = number(row.get("elapsed_s"))
            position = number(row.get("output_position"))
            tokens = number(row.get("output_tokens"))
            latency = number(row.get("ttft_ms"))
            gap = number(row.get("output_gap_ms"))
            worker_start = number(row.get("worker_start_elapsed_s"))
            if (plan is None or row.get("run_id") != spec["run_id"] or row.get("node") != path.parent.name
                    or row.get("node") != plan.get("final_node")
                    or ("final_proc_id" in plan and row.get("proc_id") != str(plan["final_proc_id"]))
                    or (spec.get("worker_dataset_map") and row.get("dataset") != plan["dataset"])
                    or (spec.get("ttft_basis") and row.get("ttft_basis") != spec["ttft_basis"])
                    or elapsed is None or position is None or tokens is None or not 0 < tokens <= spec.get("max_tokens", 1_000_000)
                    or position > spec.get("max_tokens", 1_000_000)
                    or not tokens.is_integer() or position != previous_position + tokens
                    or (previous_at is not None and elapsed < previous_at)
                    or (previous_position == 0 and (latency is None or latency < 0 or gap is not None
                        or (spec.get("ttft_basis") and (worker_start is None or
                            not math.isclose(latency, (elapsed - worker_start) * 1000, abs_tol=.001)))))
                    or (previous_position > 0 and (gap is None or gap < 0 or latency is not None))):
                errors.append(f"invalid token event for {sample_id} in {path.name}")
                continue
            positions[sample_id] = (position, elapsed)
            chunk_tpot = gap / tokens if gap is not None else None
            events.append({**row, "config_id": spec["config_id"], "elapsed_s": elapsed,
                           "output_position": int(position), "output_tokens": int(tokens), "token_ms": chunk_tpot})
    if validate_completed and spec.get("stop_policy", "eos") == "eos":
        for row in records:
            if row["status"] == "ok" and successful(row) and (
                    positions.get(row["sample_id"], (0, None))[0] != number(row.get("generated_tokens"))):
                errors.append(f"token stream count mismatch for {row['sample_id']}")
    return events


def collect_token_snapshot(spec, events, *, reached):
    lookback = spec["snapshot_lookback_s"]
    at = spec["duration_s"]
    first = at - lookback
    for row in events:
        row["snapshot_included"] = reached and first <= row["elapsed_s"] < at
    snapshot = [row for row in events if row["snapshot_included"]]
    before = sum(row["output_tokens"] for row in events if row["elapsed_s"] < at)
    count = sum(row["output_tokens"] for row in snapshot)
    ttft = values(snapshot, "ttft_ms")
    gaps = values(snapshot, "output_gap_ms")
    tpot = [row["token_ms"] for row in snapshot if row["token_ms"] is not None for _ in range(row["output_tokens"])]
    return (dict(measurement_mode="token_snapshot", snapshot_start_s=first, snapshot_at_s=at, snapshot_lookback_s=lookback,
                 snapshot_reached=reached, n_output_tokens_before_snapshot=before, n_snapshot_tokens=count if reached else None,
                 n_ttft_samples=len(ttft), n_tpot_tokens=len(tpot), output_gap_p95_ms=percentile(gaps, .95),
                 throughput_tok_s=count / lookback if reached else None),
            {"ttft_ms": ttft, "tpot_ms": tpot})


def load_request_starts(directory, planned, errors):
    starts = {}
    for path in sorted((directory / "raw").glob("node*/starts-*.jsonl")):
        for row in json_lines(path):
            request_id = row["sample_id"]
            expected = planned.get(request_id)
            if (expected is None or request_id in starts or path.parent.name != expected.get("final_node")
                    or (row["node"], row["proc_id"]) != (expected.get("final_node"), expected.get("final_proc_id", row["proc_id"]))):
                errors.append(f"unexpected or duplicate start {request_id} in {path.name}")
                continue
            starts[request_id] = row
    return starts


def collect_client_delivery(directory, spec, records, starts, token_events, origin, start, stop):
    """Count observed client tokens on the same interval for every request and node."""
    keys = {key: spec[key] for key in ("run_id", "config_id")}
    raw = directory / "raw"
    available = (bool(token_events) or any(row.get("delivery_tracking") for row in starts.values())
                 or any(path.read_text(encoding="utf-8") == DELIVERY_READY for path in raw.glob("node*/ready-*")))
    seconds = stop - start if available and None not in (origin, start, stop) and stop > start else None
    first, last = (start - origin, stop - origin) if seconds else (0, 0)
    full = spec.get("measurement_mode") == "full"
    if full and seconds:
        # Include a delivery exactly at the last response; epoch-to-offset
        # conversion loses up to an epoch float's rounding precision.
        last += 2 * math.ulp(stop)
    progress_by_request = defaultdict(list)
    progress = []
    requests = {row["sample_id"]: row for row in records}
    for path in sorted(raw.glob("node*/progress-*.jsonl")):
        for event in json_lines(path):
            row = requests[event["sample_id"]]
            started = starts.get(event["sample_id"], {}).get("started_epoch_s")
            send_ns = event.get("edge_send_time_ns")
            upload_ms = event.get("edge_send_to_cloud_enqueue_upper_ms")
            if None not in (started, send_ns, upload_ms):
                event["edge_start_to_cloud_enqueue_upper_ms"] = max(0, (send_ns / 1e9 - started) * 1000) + upload_ms
            if row.get("scheduled_arrival_s") is not None:
                event["planned_arrival_to_event_ms"] = (event["elapsed_s"] - float(row["scheduled_arrival_s"])) * 1000
            progress_by_request[event["sample_id"]].append(event)
            progress.append({**event, **keys, "window_included": first <= event["elapsed_s"] < last})
    output = defaultdict(list)
    for event in token_events:
        event["client_delivery_included"] = first <= event["elapsed_s"] < last
        if event["elapsed_s"] < last:
            output[event["sample_id"]].append(event)

    by_node = defaultdict(list)
    for row in records:
        key = row["sample_id"]
        scheduled = number(row.get("scheduled_arrival_s"))
        started = starts.get(key, {}).get("started_epoch_s", number(row.get("processing_start_epoch_s")))
        completed = number(row.get("completion_epoch_s")) if successful(row) else None
        chunks = output[key]
        tracked = [event for event in progress_by_request[key] if event["elapsed_s"] < last]
        delivered = sum(event["output_tokens"] for event in chunks if event["client_delivery_included"])
        before_cutoff = completed is not None and (completed <= stop if full else completed < stop) if seconds else False
        inputs = values([event for event in tracked if event["kind"] == "input"], "input_token_count")
        row.update(
            client_started_in_window=bool(seconds and started is not None and start <= started < stop),
            client_completed_in_window=bool(before_cutoff and completed >= start),
            planned_arrival_epoch_s=origin + scheduled if None not in (origin, scheduled) else None,
            planned_to_edge_start_ms=max(0, (started - origin - scheduled) * 1000)
            if None not in (started, origin, scheduled) else None,
            client_input_tokens=int(sum(inputs)) if inputs else (number(row.get("input_token_count")) if before_cutoff else None),
            client_delivered_tokens=delivered if seconds else None,
            client_output_tokens_at_cutoff=chunks[-1]["output_position"] if chunks else (0 if seconds and started is not None and started < stop else None),
            client_tokens_from_unfinished_requests=(0 if before_cutoff else delivered) if seconds else None,
            first_client_token_elapsed_s=chunks[0]["elapsed_s"] if chunks else None,
            last_client_token_elapsed_s=chunks[-1]["elapsed_s"] if chunks else None,
            planned_to_first_client_token_ms=(chunks[0]["elapsed_s"] - scheduled) * 1000
            if chunks and scheduled is not None else None,
            planned_to_last_client_token_ms=(chunks[-1]["elapsed_s"] - scheduled) * 1000
            if chunks and scheduled is not None else None,
        )
        verify = [event for event in tracked if event["kind"] in {"verify", "validate"}]
        for name in ("ahead_generated_tokens", "ahead_reused_tokens", "ahead_discarded_tokens", "ahead_forward_ms"):
            row[f"observed_{name}"] = (number(row.get(name)) if before_cutoff else None)
            if row[f"observed_{name}"] is None and verify:
                row[f"observed_{name}"] = verify[-1][name]
        for name in ("target_queue_wait_ms", "target_service_ms", "edge_send_to_cloud_enqueue_upper_ms",
                     "cloud_send_to_client_receive_upper_ms", "response_ready_to_consumed_ms"):
            observed = values(tracked, name)
            row[f"observed_{name}"] = sum(observed) if observed else None
        if row.get("node"):
            by_node[row["node"]].append(row)

    def summarize(cohort):
        started = [row for row in cohort if row["client_started_in_window"]]
        inputs = values(started, "client_input_tokens")
        outputs = values([row for row in cohort if row["client_started_in_window"] or row["client_completed_in_window"]
                          or row["client_delivered_tokens"]], "client_output_tokens_at_cutoff")
        delivered = int(sum(values(cohort, "client_delivered_tokens"))) if seconds else None
        active = [row for row in cohort if row["client_started_in_window"] or row["client_completed_in_window"]
                  or row["client_delivered_tokens"]]
        return dict(client_started_requests=len(started) if seconds else None,
                    client_completed_requests=sum(row["client_completed_in_window"] for row in cohort) if seconds else None,
                    client_delivered_tokens=delivered,
                    client_delivery_throughput_tok_s=ratio(delivered, seconds),
                    client_tokens_from_unfinished_requests=int(sum(values(cohort, "client_tokens_from_unfinished_requests")))
                    if seconds else None, client_input_length_samples=len(inputs), client_output_length_samples=len(outputs),
                    client_input_tokens_mean=statistics.fmean(inputs) if inputs else None,
                    client_input_tokens_p95=percentile(inputs, .95),
                    client_output_tokens_mean=statistics.fmean(outputs) if outputs else None,
                    client_output_tokens_p95=percentile(outputs, .95),
                    **{f"client_observed_{key}": sum(observed) if (observed := values(active, f"observed_{key}")) else None
                       for key in ("ahead_generated_tokens", "ahead_reused_tokens", "ahead_discarded_tokens",
                                   "ahead_forward_ms")})

    for index, count in enumerate(spec.get("draft_split", ()), 1):
        if count:
            by_node[f"node{index}"]
    csv_write(directory / "csv" / "client_nodes.csv",
              [{**keys, "node": node, **summarize(cohort)} for node, cohort in sorted(by_node.items())])
    csv_write(directory / "csv" / "request_progress.csv", progress, fields=[*keys, "node", "sample_id", "kind", "elapsed_s"])
    csv_write(directory / "csv" / "token_events.csv", token_events,
              fields=[*TOKEN_FIELDS, "config_id", "client_delivery_included", "token_ms"])
    measured_progress = [row for row in progress if row["window_included"]]
    wait_samples = {f"client_{name}": values(measured_progress, name)
                    for name in ("target_queue_wait_ms", "target_service_ms", "edge_send_to_cloud_enqueue_upper_ms",
                                 "cloud_send_to_client_receive_upper_ms", "response_ready_to_consumed_ms")}
    wait_samples["client_planned_to_edge_start_ms"] = values(
        [row for row in records if row["client_started_in_window"]], "planned_to_edge_start_ms")
    return dict(client_delivery_window_s=seconds, **summarize(records), **window_latencies(wait_samples))


def collect_window_diagnostics(directory, spec, run_keys, records, starts, events, trace_complete, start, stop,
                               *, specedge_batches=None):
    """Align edge supply, CPU load and target scheduling with the token interval."""
    seconds = stop - start if start is not None and stop is not None and stop > start else None

    def included(epoch):
        return (seconds is not None and epoch is not None and start <= epoch
                and (epoch <= stop if spec.get("measurement_mode") == "full" else epoch < stop))

    preflight = directory / "cpu_preflight.txt"
    loads = {}
    if preflight.is_file():
        loads = dict(re.findall(r"CPU preflight node=(\S+) [^\n]*? load1=(\d+(?:\.\d+)?)", preflight.read_text()))
    roots = {"target": directory / "target"}
    roots.update((path.name, path) for path in sorted((directory / "raw").glob("node*")) if path.is_dir())
    roots.update((f"node{index}", directory / "raw" / f"node{index}")
                 for index, count in enumerate(spec.get("draft_split", ()), 1) if count)
    samples = []
    by_node = []
    draft_samples, rpc_events = [], []
    for node, root in roots.items():
        host_rows = read_csv(root / "host_samples.csv")
        samples.extend({**row, **run_keys, "node": node, "diagnostic_window_included": included(number(row.get("timestamp_epoch_s")))}
                       for row in host_rows)
        measured = [row for row in host_rows if included(number(row.get("timestamp_epoch_s")))]
        util = values(measured, "cpu_util_pct")
        load = values(measured, "cpu_load1")
        observed = node != "target" and any(root.glob("requests-*.csv"))
        completed = (sum(row["node"] == node and row["status"] == "ok" and successful(row)
                         and included(number(row.get("completion_epoch_s"))) for row in records)
                     if seconds and observed else None)
        started = (sum(row["node"] == node and included(starts.get(row["sample_id"])) for row in records)
                   if seconds and node != "target" and any(root.glob("starts-*.jsonl")) else None)
        drafts = [dict(r, **run_keys, node=node, window_included=included(float(r["timestamp_epoch_s"])))
                  for file in sorted(root.glob("draft-samples-*.csv")) for r in read_csv(file)]
        wire = [dict(r, **run_keys, node=node, window_included=included(r["timestamp_epoch_s"]))
                for file in sorted(root.glob("rpc-*.jsonl")) for r in json_lines(file)]
        draft_samples.extend(drafts)
        rpc_events.extend(wire)
        regular, proactive = (sum(int(r[k]) for r in drafts if r["window_included"])
                              for k in ("regular_tokens", "proactive_tokens"))
        cpu = [r for r in measured if number(r.get("draft_cpu_s")) is not None]
        cpu_s = float(cpu[-1]["draft_cpu_s"]) - float(cpu[0]["draft_cpu_s"]) if len(cpu) > 1 else None
        quota = None
        if cpu_s is not None:
            number_id = node.removeprefix("node")
            quota = ((float(cpu[-1]["timestamp_epoch_s"]) - float(cpu[0]["timestamp_epoch_s"]))
                     * spec.get(f"n{number_id}_edge_threads", spec["edge_threads"])
                     * int(cpu[0]["draft_processes"]))
        by_node.append({**run_keys, "node": node,
                        "regular_tokens": regular, "proactive_tokens": proactive,
                        "edge_new_tok_s": ratio(regular + proactive, seconds) if drafts else None,
                        "draft_cpu_s": cpu_s, "draft_cpu_quota_ratio": ratio(cpu_s, quota) if cpu_s is not None else None,
                        "request_bytes": sum(r["request_bytes"] for r in wire if r["window_included"]),
                        "response_bytes": sum(r["response_bytes"] for r in wire if r["window_included"]),
                        "preflight_load1": number(loads.get(node)),
                        "cpu_samples": len(util), "cpu_util_avg_pct": statistics.fmean(util) if util else None,
                        "cpu_util_p95_pct": percentile(util, .95), "cpu_load1_avg": statistics.fmean(load) if load else None,
                        "n_started": started, "n_completed": completed,
                        "completed_req_s": ratio(completed, seconds) if completed is not None else None})
    csv_write(directory / "csv" / "host_samples.csv", samples,
              fields=[*run_keys, "node", "timestamp_epoch_s", "cpu_util_pct", "diagnostic_window_included"])
    csv_write(directory / "csv" / "diagnostic_nodes.csv", by_node)
    csv_write(directory / "csv/draft_samples.csv", draft_samples, fields=[*run_keys, "node", "timestamp_epoch_s",
              "engine", "regular_tokens", "proactive_tokens", "greedy_probes", "window_included"])
    csv_write(directory / "csv/rpc_events.csv", rpc_events, fields=[*run_keys, "node", "timestamp_epoch_s",
              "route", "request_id", "retry", "kind", "request_bytes", "response_bytes", "status", "window_included"])

    measured = [row for row in events if included(row["epoch_ns"] / 1e9)] if trace_complete else []
    plans = [row for row in measured if row["kind"] == "plan_built" and row.get("plan_kind") in
             {"admission", "standard_sd_admission", "prefetch_driven_admission"}]
    lookahead = [row for row in measured if row["kind"] == "plan_built" and row.get("plan_kind", "").startswith("lookahead")]
    forwards = [row for row in measured if row["kind"] == "window_forward_done"]
    if specedge_batches is not None:
        forwards = [row for row in specedge_batches if trace_complete and included(number(row.get("timestamp_epoch_s")))]
    rebalances = [row for row in measured if row["kind"] == "kv_rebalance"]
    readiness = values(plans, "pending_ready_count")
    skipped = values(plans, "token_budget_skip_count")
    selected_counts = [len(row["selected"]) for row in plans if isinstance(row.get("selected"), list)]
    deficits = [row for row in rebalances if (number(row.get("deficit_bytes")) or 0) > 0]
    failed_http = [r for r in rpc_events if r["window_included"] and r["kind"] == "response"
                   and r["status"] >= 400]
    return dict(
        http_error_count=len(failed_http),
        first_http_error=(min(failed_http, key=lambda r: r["timestamp_epoch_s"]) if failed_http else None),
        diagnostic_window_start_epoch_s=start, diagnostic_window_end_epoch_s=stop,
        diagnostic_window_s=seconds,
        diagnostic_forward_count=len(forwards) if seconds and trace_complete else None,
        diagnostic_forward_host_ms_p95=percentile(values(forwards, "forward_host_ms"), .95),
        diagnostic_peak_batch_size=max(values(forwards, "batch_size"), default=None),
        diagnostic_peak_batch_tokens=max(values(forwards, "batch_tokens"), default=None),
        diagnostic_plan_count=len(plans) if seconds and trace_complete and specedge_batches is None else None,
        diagnostic_plan_ms_p95=percentile(values(plans, "duration_ms"), .95),
        diagnostic_lookahead_ms_p95=percentile(values(lookahead, "duration_ms"), .95),
        diagnostic_ready_peak=max(readiness, default=None),
        diagnostic_selected_peak=max(selected_counts, default=None),
        diagnostic_standard_token_budget_skips=int(sum(skipped)) if skipped else None,
        diagnostic_rebalance_count=len(rebalances) if rebalances else None,
        diagnostic_rebalance_ms_p95=percentile(values(rebalances, "duration_ms"), .95),
        diagnostic_rebalance_lock_wait_ms_p95=percentile(values(rebalances, "lock_wait_ms"), .95),
        diagnostic_rebalance_protected_peak=max(values(rebalances, "protected_count"), default=None),
        diagnostic_rebalance_deficit_count=len(deficits) if rebalances else None,
        diagnostic_rebalance_no_victim_count=(sum(row.get("eligible_victim_count") == 0 for row in deficits)
                                              if rebalances else None),
        diagnostic_rebalance_residual_peak_bytes=max(values(rebalances, "residual_deficit_bytes"), default=None),
    )


def collect_vllm_metrics(directory, run_keys, included):
    rows = [{**row, **run_keys, "window_included": included(number(row.get("timestamp_epoch_s")))}
            for row in read_csv(directory / "target" / "vllm_metrics.csv")
            if row.get("run_id") == run_keys["run_id"]]
    csv_write(directory / "csv" / "vllm_metrics.csv", rows,
              fields=[*run_keys, "timestamp_epoch_s", "metric", "labels", "value", "window_included"])
    return any(row["window_included"] and row["metric"] == "generation_tokens_total"
               and number(row.get("value")) is not None for row in rows)


def check_target_scheduler(spec, scheduler):
    expected = {}
    if spec.get("prefill_protocol") == "validate_chain":
        expected.update({key: spec[key] for key in ("method", "prefill_protocol", "verify_method")})
    if spec.get("predicted_pool"):
        method = spec["method"]
        # Archived runs stored victim selection separately from their method.
        if method.startswith("fastsd_validate_predicted_pool"):
            method = method.removesuffix("_lru").removesuffix("_random")
        expected.update(method=method, predicted_pool=True, continuous_batching=True,
                        pool_capacity=spec["batch_size"], batch_planner=spec.get("batch_planner", "robin"))
        if method == "fastsd_fifo":
            expected.update(batch_planner="fifo", scheduler="fifo")
        if spec.get("kv_restore_mode"):
            enabled = spec["kv_restore_mode"] == "h1"
            expected.update(kv_restore_mode=spec["kv_restore_mode"], kv_prefetch_requested=enabled,
                            kv_prefetch_implementation="h1" if enabled else "disabled")
            if not enabled:
                expected.update(prefetch_intents_issued=0, prefetch_ready_hit=0,
                                prefetch_copy_count=0, prefetch_bytes=0)
    errors = [f"Target {key}: expected {value!r}, observed {scheduler.get(key)!r}"
              for key, value in expected.items() if scheduler.get(key) != value]
    if (spec.get("predicted_pool") and spec.get("kv_restore_mode") == "demand_only"
            and (scheduler.get("cache_transfers") or {}).get("speculative_submitted_bytes")):
        errors.append("Target submitted speculative KV copies in demand-only pool ablation")
    if expected and spec.get("kv_victim_policy"):
        observed = (scheduler.get("kv_residency") or {}).get("victim_policy")
        if observed != spec["kv_victim_policy"]:
            errors.append(f"Target victim_policy: expected {spec['kv_victim_policy']!r}, observed {observed!r}")
    return errors


def pool_target_metrics(scheduler):
    # These are target lifetime counters, not snapshot-window deltas.
    return dict(target_kv_restore_mode=scheduler.get("kv_restore_mode"),
                target_h1_separate_budget=scheduler.get("h1_separate_budget"),
                target_pool_ready_first=scheduler.get("pool_ready_first"),
                target_pool_overdue_prefill_selected=scheduler.get("pool_overdue_prefill_selected"),
                target_prefetch_copy_count=scheduler.get("prefetch_copy_count"),
                target_prefetch_bytes=scheduler.get("prefetch_bytes"),
                target_prefetch_ready_hits=scheduler.get("prefetch_ready_hit"))


def pool_window_metrics(events, trace_complete):
    entries = Counter()
    mixed = demand = 0
    for event in events:
        if event.get("kind") != "plan_built":
            continue
        if event.get("plan_kind") == "lookahead_pool":
            entries.update(row[1] for row in event["pool_entries"])
        elif event.get("plan_kind") == "admission" and event.get("selected_count"):
            mixed += int(0 < event["pool_prefill_selected"] < event["selected_count"])
            demand += int(event["pool_demand"])
    stats = dict(window_pool_prefill_admissions=entries["prefill"] if trace_complete else None,
                window_pool_verify_admissions=entries["verify"] if trace_complete else None,
                window_pool_mixed_batches=mixed if trace_complete else None,
                window_pool_demand_batches=demand if trace_complete else None)
    if not trace_complete:
        return stats
    plans = [e for e in events if e.get("plan_kind") == "admission" and e["kind"] == "plan_built"]
    backfill = values(plans, "pool_cold_backfill")
    stats["window_pool_cold_backfill_rows"] = int(sum(backfill)) if backfill else None
    stats["window_pool_ready_empty_plans"] = sum(
        1 for p in plans if p.get("pending_ready_count") and not p["selected_count"])
    # All timestamps below are on the target monotonic clock. Count only
    # gaps bounded by measured batches. Queued work need not be KV-ready.
    batches = sorted((e for e in events if e["kind"] == "target_batch_done"), key=lambda e: e["start_ns"])
    if not batches:
        return stats
    gaps = [(a["end_ns"], b["start_ns"]) for a, b in zip(batches, batches[1:])]
    queued = [(e["enqueued_ns"], e["launched_ns"]) for e in events
              if e["kind"] == "target_queue" and e.get("enqueued_ns") is not None]
    busy = [(b["start_ns"], b["end_ns"]) for b in batches]
    waits = [(max(a, busy[0][1]), min(b, busy[-1][0])) for a, b in exposed_intervals(queued, busy)
             if b > busy[0][1] and a < busy[-1][0]]
    prefetch = intervals_union((e["mono_ns"] - round(e["duration_ms"] * 1e6), e["mono_ns"])
                               for e in events if e["kind"] == "kv_rebalance" and e["reason"] == "prefetch_budget")
    launch_ms = [(b["start_ns"] - round(b["requests"][0]["_plan_ready_at"] * 1e9)) / 1e6
                 for b in batches if b["requests"] and "_plan_ready_at" in b["requests"][0]]
    stats.update(window_batch_gap_p95_ms=percentile([(b - a) / 1e6 for a, b in gaps], .95),
                 window_plan_to_launch_p95_ms=percentile(launch_ms, .95),
                 window_queued_gap_s=interval_total(waits) / 1e9,
                 window_queued_gap_prefetch_s=sum(overlap(a, b, prefetch) for a, b in waits) / 1e9,
                 window_batches_during_prefetch=sum(
                     overlap(a, a + 1, prefetch) > 0 for a, _ in busy))
    return stats


def collect_window(directory, spec, workload):
    def epoch_file(name):
        path = directory / name
        return number(path.read_text().strip()) if path.is_file() else None

    t0 = epoch_file("measurement-start")
    full = spec.get("measurement_mode") == "full"
    warmup = 0 if full else spec["warmup_s"]
    duration = None if full else spec["duration_s"]
    window_s = None if full else duration - warmup
    window_start = t0 + warmup if t0 is not None else None
    window_end = t0 + duration if not full and t0 is not None else None
    stop_epoch = epoch_file("window-stop-epoch")
    drain_end = epoch_file("window-drain-epoch")
    failure_path = directory / "round_failure"
    failure = failure_path.read_text().strip() if failure_path.is_file() else None
    snapshot_stop = (directory / "snapshot-stop-triggered").is_file()
    hard_limited = (failure == "max_round_reached" or
                    (window_end is not None and drain_end is not None and drain_end + .001 < window_end + spec["grace_s"]))
    actual_end = min(window_end, stop_epoch) if window_end is not None and stop_epoch is not None else window_end

    def in_window(epoch):
        return (None not in (epoch, window_start, actual_end) and window_start <= epoch
                and (epoch <= actual_end if full else epoch < actual_end))

    run_keys = {key: spec[key] for key in ("run_id", "config_id")}
    planned = {row["sample_id"]: dict(row) for row in workload}
    errors = []
    if len(planned) != spec["requests"] or len(planned) != len(workload):
        errors.append("assignment count or identity mismatch")
    central = spec.get("dataset_assignment") == "central"
    if central:
        draft_stats = {(f"node{node}", proc): dict(node=f"node{node}", proc_id=proc, n_claimed=0,
                                                  n_started=0, n_completed=0, n_window_completed=0)
                       for node, count in enumerate(spec["draft_split"], 1) for proc in range(count)}
        claims_path = directory / "target" / "draft_claims.csv"
        if not claims_path.is_file():
            errors.append("missing draft work claim log")
        claims = []
        for claim in read_csv(claims_path):
            request_id = claim.get("sample_id")
            plan = planned.get(request_id)
            proc_id = claim.get("proc_id") or ""
            proc_id = int(proc_id) if proc_id.isascii() and proc_id.isdecimal() else None
            owner = draft_stats.get((claim.get("node"), proc_id))
            at = number(claim.get("claimed_epoch_s"))
            if (plan is None or "final_node" in plan or owner is None or claim.get("run_id") != spec["run_id"]
                    or claim.get("claim_seq") != str(owner["n_claimed"] + 1) or at is None):
                errors.append(f"unexpected or duplicate draft claim {request_id}")
                continue
            plan.update(final_node=owner["node"], final_proc_id=proc_id, claimed_epoch_s=at)
            owner["n_claimed"] += 1
            claims.append({**claim, **run_keys})
        csv_write(directory / "csv" / "draft_claims.csv", claims, fields=[*CLAIM_FIELDS, "config_id"])
    observations = {}
    for path in sorted((directory / "raw").glob("node*/requests-*.csv")):
        for row in read_csv(path):
            request_id = row.get("sample_id")
            expected = planned.get(request_id)
            if (expected is None or request_id in observations or row.get("run_id") != spec["run_id"]
                    or row.get("node") != expected.get("final_node") or path.parent.name != expected.get("final_node")
                    or (spec.get("worker_dataset_map") and row.get("dataset") != expected["dataset"])
                    or (successful(row) and spec.get("ttft_basis") and row.get("ttft_basis") != spec["ttft_basis"])
                    or row.get("proc_id") != str(expected.get("final_proc_id"))):
                errors.append(f"unexpected or duplicate request {request_id} in {path.name}")
                continue
            observations[request_id] = row
    if full:
        # The last client response is in the cohort. Never time the controller's
        # polling, SSH artifact collection or target teardown.
        actual_end = window_end = max(values(observations.values(), "completion_epoch_s"), default=None)
        if t0 is not None and actual_end is not None and actual_end > t0:
            window_s = actual_end - t0
        else:
            errors.append("missing or invalid full-dataset measurement interval")
    start_rows = load_request_starts(directory, planned, errors)
    starts = {key: row["started_epoch_s"] for key, row in start_rows.items()}

    if spec.get("arrival_distribution") == "staggered_rr":
        for path in sorted((directory / "raw").glob("node*/issued-*.jsonl")):
            for event in json_lines(path):
                plan = planned.get(event["sample_id"])
                if (not plan or "issued_s" in plan or plan["final_node"] != path.parent.name
                        or plan["final_proc_id"] != event["proc_id"] or plan["campaign_index"] != event["campaign_index"]
                        or not plan["scheduled_arrival_s"] <= event["issued_s"] < duration):
                    errors.append(f"invalid issuance {event['sample_id']}")
                    continue
                plan["issued_s"] = event["issued_s"]
        spec["n_issued"] = sum("issued_s" in plan for plan in planned.values())
        spec["unique_questions"] = len({r["question_sha256"] for r in workload})
        if spec["n_issued"] != len(planned):
            errors.append(f"incomplete open-loop issuance: {spec['n_issued']}/{len(planned)}")

    records = []
    for request_id, plan in planned.items():
        offered = t0 + plan["scheduled_arrival_s"] if t0 is not None else None
        if request_id in observations:
            row = dict(observations[request_id])
            if request_error(row):
                timed_out = row["status"] == "timeout"
                row.update(status="timeout" if timed_out else "failed", success=False,
                           stop_reason="request_timeout" if timed_out else "request_error")
            elif row["status"] == "ok" and successful(row):
                row["stop_reason"] = row.get("stop_reason") or "completed"
            elif row["status"] == "missing":
                row.update(stop_reason=row.get("stop_reason") or "not_started", success=False)
            else:
                if row["status"] != "cancelled" or row.get("stop_reason") not in {
                        "snapshot_reached", "duration_reached", "grace_expired", "max_round_reached"}:
                    row.update(status="failed", stop_reason="request_error", success=False)
        elif request_id in starts:
            stop_reason = "incomplete" if full else "grace_expired"
            if hard_limited:
                stop_reason = "max_round_reached"
            elif snapshot_stop:
                stop_reason = "snapshot_reached"
            elif failure:
                stop_reason = "error"
            row = dict(status="cancelled", success=False, processing_start_epoch_s=starts[request_id],
                       stop_reason=stop_reason)
        else:
            reason = "claimed_not_started" if "claimed_epoch_s" in plan else "not_started"
            if failure:
                reason = "max_round_reached" if hard_limited else "error"
            elif not full and offered is not None and offered >= actual_end:
                reason = "max_round_reached" if hard_limited else "duration_reached"
            row = dict(status="missing", success=False, stop_reason=reason)
        completion = number(row.get("completion_epoch_s"))
        included = row["status"] == "ok" and successful(row) and in_window(completion)
        owner_key = plan.get("final_node"), plan.get("final_proc_id")
        if central and owner_key in draft_stats:
            stats = draft_stats[owner_key]
            stats["n_started"] += int(request_id in starts)
            stats["n_completed"] += int(row["status"] == "ok" and successful(row))
            stats["n_window_completed"] += int(included)
        records.append({"dataset": spec.get("dataset"), **row, **plan, **run_keys,
                        "node": owner_key[0], "proc_id": owner_key[1],
                        "window_included": included})
    if central:
        csv_write(directory / "csv" / "draft_dispatch.csv", [{**run_keys, **row} for row in draft_stats.values()])

    engines = []
    for node, slots in enumerate(spec.get("draft_split", ()), 1):
        if not slots or spec["method"] == "target_only":
            continue
        stats = [json_file(p) for p in sorted((directory / "raw" / f"node{node}").glob("edge_batch_stats_worker*.json"))]
        engines.extend(dict(r, node=f"node{node}", **run_keys) for r in stats)
        if spec.get("arrival_distribution") == "staggered_rr" and node <= 3:
            count = spec[f"n{node}_edge_workers"]
            if sorted(r["worker_idx"] for r in stats) != list(range(count)):
                errors.append(f"node{node} missing physical engines")
            for r in stats:
                if (r["threads"] != spec[f"n{node}_edge_threads"] or r["token_budget"] != spec["edge_token_budget"]
                        or r["max_inflight_per_slot"] != spec["edge_max_inflight_per_slot"]
                        or bool((r["pin_info"] or {}).get("pinned")) != bool(spec["pin_numa"])):
                    errors.append(f"node{node} engine {r['worker_idx']} resource mismatch")
    csv_write(directory / "csv/edge_engines.csv", engines, fields=[*run_keys, "node", "worker_idx"])
    spec.update(physical_engines=len(engines), active_engines=sum(r["batches_run"] > 0 for r in engines))
    target = directory / "target"
    scheduler = json_file(target / "scheduler_metrics.json").get("fastsd_scheduler", {})
    errors.extend(check_target_scheduler(spec, scheduler))
    kv_residency = scheduler.get("kv_residency") or {}
    # "draining" is written after the final KV counters and before the optional
    # complete marker. A controller SIGTERM during that narrow window must not
    # turn valid eviction/restore counters into None. A non-empty KV counter
    # block is itself proof that the final scheduler snapshot was published.
    scheduler_metrics_ok = bool(kv_residency) or scheduler.get("metrics_status") in {"complete", "draining"}
    if full and scheduler.get("metrics_status") in {"partial", "running"}:
        scheduler_metrics_ok = False
    is_vllm = spec.get("method") == "ar" and scheduler.get("telemetry_source") == "vllm_prometheus"
    vllm_metrics_complete = is_vllm and collect_vllm_metrics(directory, run_keys, in_window)
    trace = target / "final_trace"
    events = []
    corrupt_trace = False
    for path in sorted(trace.glob("events-*.csv")):
        for row in read_csv(path):
            try:
                events.append(json.loads(row["raw_json"]))
            except (KeyError, TypeError, ValueError):
                corrupt_trace = True  # An interrupted write cannot certify the trace.
    trace_status = [json_file(path) for path in trace.glob("trace-summary-*.json")]
    trace_complete = not corrupt_trace and bool(trace_status) and len(events) == sum(row["written"] for row in trace_status) and all(
        not any(row.get(key) for key in ("dropped", "writer_errors", "writer_alive_at_close")) for row in trace_status)
    measured_events = [row for row in events if in_window(row["epoch_ns"] / 1e9)]
    forwards = [row for row in measured_events if row["kind"] == "window_forward_done"]
    if spec["method"] == "ar":
        target_completed = {row["task_id"] for row in measured_events if row["kind"] == "window_target_request_done"}
    else:
        # Edge decides the logical stop for speculation. Match a successful logical
        # request to its last target batch, including successful responses in drain.
        final_verify = {}
        for event in events:
            if event["kind"] == "target_batch_done":
                for request in event["requests"]:
                    if request.get("task_type") == "verify" and request.get("task_id") in planned:
                        key = request["task_id"]
                        final_verify[key] = max(final_verify.get(key, 0), event["epoch_ns"] / 1e9)
        target_completed = {row["sample_id"] for row in records if row["status"] == "ok" and successful(row)
                            and in_window(final_verify.get(row["sample_id"]))}
    kv = [row for row in measured_events if row["kind"] == "window_kv_activity"]
    copies = transfer_rows(events, trace_complete)
    for row in copies:
        epoch = row["epoch_ns"] / 1e9
        if row.get("submitted_mono_s") is not None:
            epoch += row["submitted_mono_s"] - row["mono_ns"] / 1e9
        row.update(submitted_epoch_s=epoch, window_included=in_window(epoch))
    measured_copies = [row for row in copies if row["window_included"]]
    native_specedge = spec["method"] == "specedge" and scheduler.get("telemetry_source") == "specedge_campaign_csv"
    specedge_batches = None
    peak_kv_pages = scheduler.get("kv_peak_pages")
    peak_gpu_kv_bytes = scheduler.get("max_gpu_resident_kv_bytes")
    window_peak_gpu_kv_bytes = None
    if native_specedge:
        specedge_batches = read_csv(target / "specedge_batches.csv")
        forwards = [row for row in specedge_batches if in_window(number(row.get("timestamp_epoch_s")))]
        peak_kv_pages = max(values(specedge_batches, "kv_peak_pages"), default=peak_kv_pages)
        peak_gpu_kv_bytes = max(values(specedge_batches, "kv_peak_bytes"), default=peak_gpu_kv_bytes)
        window_peak_gpu_kv_bytes = max(values(forwards, "kv_resident_bytes"), default=None)
        releases = [row for row in read_csv(target / "specedge_releases.csv")
                    if in_window(number(row.get("timestamp_epoch_s")))]
        kv = [*forwards, dict(releases=len(releases))]
        copies = read_specedge_transfers(target)
        for row in copies:
            row["window_included"] = in_window(row["submitted_epoch_s"])
        measured_copies = [row for row in copies if row["window_included"]]
        # One release represents a completed turn in the measured first-turn workload.
        target_completed = {row["campaign_index"] for row in releases}
        trace_complete = bool(specedge_batches) and (target / "specedge_run.json").is_file()
    observed_ok = [row for row in records if row["window_included"]]
    oom_pattern = re.compile(r"(?:CUDA|NPU) out of memory|\bOutOfMemoryError\b|cudaErrorMemoryAllocation|OOMKilled", re.I)

    def oom_in_log(path):
        with path.open(errors="replace") as stream:
            return any(oom_pattern.search(line) for line in stream)

    oom = any(oom_pattern.search(row.get("error") or "") for row in records) or any(
        oom_in_log(path) for path in directory.rglob("*.log"))
    summary = {**spec, "t0_epoch_s": t0, "window_start_epoch_s": window_start, "window_end_epoch_s": window_end,
               "window_stop_epoch_s": actual_end, "window_s": window_s,
               "n_planned": len(workload), "n_window_completed": len(observed_ok), "n_ok": len(observed_ok),
               "n_missing": sum(row["status"] == "missing" for row in records),
               "n_timeout": sum(row["status"] == "timeout" for row in records),
               "n_cancelled": sum(row["status"] == "cancelled" for row in records),
               "last_scheduled_arrival_s": max(values(workload, "scheduled_arrival_s"), default=None),
               "OOM": oom,
               "target_metrics_complete": scheduler_metrics_ok or vllm_metrics_complete,
               "target_trace_complete": trace_complete,
               "target_runtime": scheduler.get("target_runtime"),
               "target_attention_backend": scheduler.get("target_attention_backend"),
               "target_compile": scheduler.get("target_compile"),
               "target_kv_block_tokens": scheduler.get("kv_block_tokens"),
               "target_kv_pool_bytes": scheduler.get("kv_pool_bytes"),
               "target_kv_budget_effective_bytes": scheduler.get("kv_budget_effective_bytes"),
               "target_kv_peak_pages": peak_kv_pages,
               "target_requests_completed": len(target_completed) if trace_complete else None,
               "target_forward_count": len(forwards) if trace_complete else None,
               "target_peak_batch_size": max(values(forwards, "batch_size"), default=None),
               "target_peak_batch_tokens": max(values(forwards, "batch_tokens"), default=None),
               "target_kv_evictions": int(kv_residency.get("residency_evictions", 0)) if scheduler_metrics_ok else None,
               "target_kv_restores": int(kv_residency.get("residency_restores", 0)) if scheduler_metrics_ok else None,
               "target_kv_eos_releases": int(scheduler.get("kv_eos_releases", 0)) if scheduler_metrics_ok else None,
               "target_kv_reclaim_policy": kv_residency.get("reclaim_policy"),
               "target_kv_victim_policy": kv_residency.get("victim_policy"),
               "target_peak_gpu_kv_bytes": peak_gpu_kv_bytes,
               "window_peak_gpu_kv_bytes": window_peak_gpu_kv_bytes,
               "window_prefetch_budget_evictions": sum(values(
                   [row for row in kv if row.get("reason") == "prefetch_budget"], "evictions")) if trace_complete else None,
               "window_h2d_bytes": sum(row["bytes"] for row in measured_copies if row["direction"] == "h2d")
               if trace_complete else None,
               "window_d2h_bytes": sum(row["bytes"] for row in measured_copies if row["direction"] == "d2h")
               if trace_complete else None,
               "truncated": hard_limited or bool(failure),
               "truncate_reason": "max_round_reached" if hard_limited else "error" if failure else "duration_reached",
               "validation_errors": errors, "collected_utc": utc_now()}
    if full:
        incomplete = len(observed_ok) != spec["requests"] or not observed_ok
        if incomplete:
            errors.append(f"incomplete full dataset: {len(observed_ok)}/{spec['requests']} successful requests")
        if any((n := number(row.get("generated_tokens"))) is None or not n.is_integer() or n < 0
               for row in observed_ok):
            errors.append("missing or invalid output token count")
        summary.update(duration_s=window_s, warmup_s=0, truncated=bool(failure or incomplete),
                       truncate_reason="error" if failure or incomplete else "dataset_completed")
    if spec.get("predicted_pool") and scheduler.get("predicted_pool"):
        summary.update(pool_target_metrics(scheduler))
        summary.update(pool_window_metrics(measured_events, trace_complete))
    if scheduler.get("ar_scheduler") in {"fifo_continuous_batching", "decode_first_continuous_batching"}:
        summary.update(ar_scheduler=scheduler["ar_scheduler"], ar_sampling=scheduler.get("ar_sampling"),
                       target_ar_overdue_prefill_selected=scheduler.get("ar_overdue_prefill_selected"),
                       ar_prefill_chunk_tokens=scheduler.get("ar_prefill_chunk_tokens"),
                       ar_multi_request_forwards=sum(row["batch_size"] > 1 for row in forwards) if trace_complete else None,
                       ar_mixed_forwards=sum(bool(row.get("ar_decode_rows") and row.get("ar_prefill_rows"))
                                             for row in forwards) if trace_complete else None,
                       ar_prefill_tokens=sum(values(forwards, "ar_prefill_tokens")) if trace_complete else None,
                       ar_decode_tokens=sum(values(forwards, "ar_decode_rows")) if trace_complete else None)
    if is_vllm:
        summary.update(vllm_kv_cache_bytes_per_rank=scheduler.get("vllm_kv_cache_bytes_per_rank"),
                       vllm_max_model_len=scheduler.get("vllm_max_model_len"),
                       vllm_kv_offloading_gib=scheduler.get("vllm_kv_offloading_gib"))
    if central:
        summary.update(n_claimed=len(claims), n_unclaimed=len(workload) - len(claims))
    if spec.get("specedge_implementation") == "standard_sd_single_chain":
        summary.update(specedge_completion_stats(observed_ok))
    completion_samples = {metric: values(observed_ok, metric) for metric in METRICS}
    output_tokens = sum(int(tokens) for tokens in values(observed_ok, "generated_tokens"))
    completion_seconds = (actual_end - window_start if None not in (window_start, actual_end) and actual_end > window_start
                          else None)
    summary.update(completion_window_s=completion_seconds, completion_output_tokens=output_tokens,
                   completion_throughput_tok_s=ratio(output_tokens, completion_seconds))
    completion_latencies = window_latencies(completion_samples)
    summary.update({f"completion_{key}": value for key, value in completion_latencies.items()})
    track_delivery = any(row.get("delivery_tracking") for row in start_rows.values())
    token_events = collect_token_events(directory, spec, planned, records, errors,
                                        validate_completed=track_delivery or spec.get("snapshot_lookback_s") is not None)
    headline_latencies = completion_latencies
    if spec.get("snapshot_lookback_s") is not None:
        reached = (stop_epoch is not None and window_end is not None and stop_epoch + .001 >= window_end
                   and (snapshot_stop or failure in (None, "max_round_reached")))
        snapshot, token_samples = collect_token_snapshot(spec, token_events, reached=reached)
        summary.update(snapshot)
        snapshot_requests = []
        snapshot_start_epoch = t0 + snapshot["snapshot_start_s"] if reached else None
        for row in records:
            row["snapshot_e2e_included"] = bool(reached and row["window_included"]
                                                and snapshot_start_epoch <= number(row["completion_epoch_s"]) < window_end)
            if row["snapshot_e2e_included"]:
                snapshot_requests.append(row)
        token_samples["e2e_ms"] = values(snapshot_requests, "e2e_ms")
        # TTFT must use the same request cohort and the same basis as requests.csv
        # (request_start -> first visible token), not token-event samples from a
        # different population.
        # Keep the first-token event cohort separately to expose completion bias.
        summary["snapshot_first_event_ttft_avg_ms"] = (
            sum(token_samples["ttft_ms"]) / len(token_samples["ttft_ms"]) if token_samples["ttft_ms"] else None)
        summary["n_first_event_ttft_samples"] = len(token_samples["ttft_ms"])
        token_samples["ttft_ms"] = values(snapshot_requests, "ttft_ms")
        summary["n_ttft_samples"] = len(token_samples["ttft_ms"])
        headline_latencies = window_latencies(token_samples)
        summary.update({f"snapshot_{key}": value for key, value in headline_latencies.items()})
        summary.update(snapshot_throughput_tok_s=snapshot["throughput_tok_s"],
                       n_snapshot_completed=len(snapshot_requests) if reached else None)
        add_snapshot_goodput(summary)
        throughput_tokens = goodput_tokens = snapshot["n_snapshot_tokens"]
        energy_start = snapshot_start_epoch
        energy_stop = window_end if reached else None
    else:
        rate = ratio(output_tokens, window_s)
        summary.update(throughput_tok_s=rate, goodput_tok_s=rate, goodput_s=rate,
                       throughput_req_s=ratio(len(observed_ok), window_s), goodput_req_s=ratio(len(observed_ok), window_s))
        throughput_tokens = goodput_tokens = output_tokens
        energy_start, energy_stop = window_start, actual_end
    summary.update(collect_client_delivery(directory, spec, records, start_rows, token_events, t0, window_start, actual_end))
    # Integrate over the same interval that supplied the token numerator.
    samples, power = collect_window_power(target, spec, scheduler, energy_start, energy_stop)
    summary.update(power)
    energy_j = summary["gpu_energy_j"]
    summary.update(throughput_tok_per_j=ratio(throughput_tokens, energy_j) if throughput_tokens is not None else None,
                   goodput_tok_per_j=ratio(goodput_tokens, energy_j) if goodput_tokens is not None else None)
    waits = save_io_stall(directory, summary, events, trace_status, trace_complete, t0, actual_end)
    summary.update(collect_window_diagnostics(directory, spec, run_keys, records, starts, events,
                                              trace_complete, energy_start, energy_stop,
                                              specedge_batches=specedge_batches))
    if native_specedge:
        summary["specedge_official_revision"] = scheduler.get("official_revision")
        summary["draft_structure"] = scheduler.get("draft_structure")
        summary["target_verify_method"] = scheduler.get("verify_method")
        summary["target_persistent_slot_bytes"] = scheduler.get("persistent_slot_bytes")
        summary["target_verifier_scratch_kv_bytes"] = scheduler.get("verifier_scratch_kv_bytes")
        summary["target_peak_unpadded_batch_tokens"] = max(values(forwards, "unpadded_batch_tokens"), default=None)
    if spec["method"] in {"fastsd_frozen_batch", "fastsd_prefetch_driven"}:
        summary.update(
            target_scheduler=scheduler.get("scheduler"),
            window_predicted_batches=sum(row.get("plan_kind") == "lookahead_prefetch_driven"
                                         for row in measured_events) if trace_complete else None,
            window_dispatched_predictions=sum(row["kind"] == "prefetch_driven_dispatch"
                                              for row in measured_events) if trace_complete else None,
            window_batch_end_kv_offloads=sum(values([row for row in kv if row.get("reason") == "batch_end"],
                                                     "evictions")) if trace_complete else None,
            prefetch_ready_wait_s=sum(values([row for row in waits if row.get("stage") == "prefetch_ready"],
                                            "measurement_overlap_s")) if summary["io_stall_s"] is not None else None,
        )
    verifies = [r for r in measured_events if r["kind"] == "logical_verify"]
    if trace_complete and verifies:
        summary.update(logical_verify_count=len(verifies),
                       window_accepted_tokens=sum(r["accepted_tokens"] for r in verifies),
                       window_proposed_tokens=sum(r["proposed_tokens"] for r in verifies))
    summary.update(headline_latencies)
    summary.update(window_latencies({metric: values(observed_ok, metric) for metric in ("queue_wait_ms", "arrival_lag_ms")}))
    if spec.get("stage") == "four_methods" and failure:
        errors.append(f"round failure: {failure}")
    audit_window(summary, records, read_csv(directory / "csv/worker_gammas.csv"), scheduler, samples)
    if spec.get("arrival_distribution") == "staggered_rr":
        if spec["method"] != "target_only" and not verifies:
            errors.append("missing logical verify trace")
        if spec.get("runtime_env", {}).get("TARGET_BACKEND") == "npu":
            sampled = {str(r["gpu_index"]) for r in samples if in_window(number(r.get("timestamp_epoch_s")))
                       and all(number(r.get(k)) is not None for k in ("power_w", "memory_used_mib", "utilization_gpu_pct"))}
            if not sampled or not set(summary["energy_device_indices"]) <= sampled:
                errors.append("missing NPU power, AI Core or HBM samples")
        for node in read_csv(directory / "csv/diagnostic_nodes.csv"):
            if node["node"] == "target" or not number(node["n_started"]):
                continue
            if not number(node["request_bytes"]):
                errors.append(f"{node['node']} missing RPC bytes")
            if spec["method"] != "target_only" and number(node["draft_cpu_s"]) is None:
                errors.append(f"{node['node']} missing draft process CPU samples")
    summary["accepted"] = window_accepted(summary)
    summary["round_failed"] = not summary["accepted"] or bool(failure and failure != "max_round_reached")
    summary["reason"] = failure or (None if summary["accepted"] else
                                    "full_dataset_incomplete" if full and summary["truncated"] else
                                    "snapshot_not_reached" if summary.get("snapshot_reached") is False else "window_acceptance_failed")
    summary["status"] = "complete" if summary["accepted"] else "partial"
    csv_write(directory / "csv" / "requests.csv", records,
              fields=[*run_keys, "request_id", "worker_gamma", "window_included", "snapshot_e2e_included", "stop_reason"])
    csv_write(directory / "csv" / "workload.csv", [{**row, **run_keys} for row in planned.values()])
    csv_write(directory / "csv" / "target_events.csv", [{**row, **run_keys, "window_included": in_window(row["epoch_ns"] / 1e9)} for row in events])
    csv_write(directory / "csv" / "transfers.csv", [{**row, **run_keys} for row in copies],
              fields=[*run_keys, "direction", "bytes", "submitted_epoch_s", "window_included"])
    csv_write(directory / "csv" / "gpu_samples.csv", [{**row, **run_keys} for row in samples],
              fields=[*run_keys, "gpu_index", "timestamp_epoch_s", "power_w", "energy_device"])
    csv_write(directory / "csv" / "runs.csv", [summary])
    csv_write(directory / "window_summary.csv", [summary])
    replace_json(directory / "window_summary.json", summary)
    return int(not summary["accepted"])


def collect(directory, spec, workload):
    runtime_gamma = json_file(directory / "gamma_assignment.json")
    if runtime_gamma and spec.get("worker_gamma_map") and spec["worker_gamma_map"] != runtime_gamma["worker_gamma_map"]:
        spec = {**spec, "gamma_assignment_mismatch": True}
    spec = {**spec, **runtime_gamma}
    if runtime_gamma:
        spec["gamma"] = runtime_gamma["gamma_policy"]["default"]
        for node, depth in runtime_gamma["node_gamma_map"].items():
            spec[f"n{node.removeprefix('node')}_gamma"] = depth
    spec.update(collect_worker_gammas(directory, spec))
    if spec.get("measurement_mode") == "full":
        spec = {k: v for k, v in spec.items() if k not in (*WINDOW_DEFAULTS, "snapshot_lookback_s")}
        return collect_window(directory, spec, workload)
    if "duration_s" in spec and spec.get("dataset_assignment") in {"replicate", "assign", "central"}:
        return collect_window(directory, spec, workload)
    mindie = spec.get("method") == "mindie"
    target_only = mindie or spec.get("method") == "ar"
    run_id = spec["run_id"]
    config_id = spec["config_id"]
    output = directory / "csv"

    def save(name, rows, fields=()):
        csv_write(output / f"{name}.csv", ({**row, "run_id": run_id, "config_id": config_id} for row in rows),
                  fields=["run_id", "config_id", *fields])

    targets = directory / "target"
    expected = {row["sample_id"]: row for row in workload}
    requests = {}
    errors = []
    for path in sorted((directory / "raw").glob("node*/requests-*.csv")):
        for row in read_csv(path):
            sample = row["sample_id"]
            if (sample in requests or sample not in expected or row["run_id"] != run_id
                    or row["node"] != expected[sample]["final_node"]
                    or (spec.get("worker_dataset_map") and row.get("dataset") != expected[sample]["dataset"])
                    or (successful(row) and spec.get("ttft_basis") and row.get("ttft_basis") != spec["ttft_basis"])
                    or ("final_proc_id" in expected[sample]
                        and row.get("proc_id") != str(expected[sample]["final_proc_id"]))):
                errors.append(f"unexpected or duplicate request {sample} in {path.name}")
                continue
            requests[sample] = row
    records = [{**requests.get(key, {"status": "missing", "success": False}), "sample_id": key,
                "dataset": row.get("dataset", spec.get("dataset")),
                "node": row["final_node"], "campaign_index": row["campaign_index"],
                "source_sample_id": row.get("source_sample_id"), "source_index": row.get("source_index"),
                "scheduled_arrival_s": row["scheduled_arrival_s"]} for key, row in expected.items()]
    start_rows = load_request_starts(directory, expected, errors)
    token_events = collect_token_events(directory, spec, expected, records, errors,
                                        validate_completed=any(row.get("delivery_tracking") for row in start_rows.values()))
    completed = [row for row in records if successful(row)]
    start_file = directory / "measurement-start"
    start = number(start_file.read_text().strip()) if start_file.is_file() else None
    ends = values(records, "completion_epoch_s")
    # Include the whole offered interval even if a failed worker never sends
    # its tail. For partial runs this is diagnostic and excluded from figures.
    end = (start + max([*(epoch - start for epoch in ends), *values(token_events, "elapsed_s"),
                        *values(records, "scheduled_arrival_s")], default=0)) if start is not None else None
    duration = end - start if end is not None and end > start else None

    ledger = []
    for path in sorted((targets / "final_trace").glob("events-*.csv")):
        ledger.extend(json.loads(row["raw_json"]) for row in read_csv(path))
    ledger.sort(key=lambda row: row["mono_ns"])
    trace_summaries = [json_file(path) for path in sorted((targets / "final_trace").glob("trace-summary-*.json"))]
    traces_ok = bool(ledger and trace_summaries) and all(
        not any(row.get(key) for key in ("dropped", "writer_errors", "writer_alive_at_close", "unresolved_cuda_spans",
                                        "cuda_limit_drops")) for row in trace_summaries)
    traces_ok = traces_ok and len(ledger) == sum(row.get("written", 0) for row in trace_summaries)
    scheduler = json_file(targets / "scheduler_metrics.json").get("fastsd_scheduler", {})
    if spec.get("predicted_pool"):
        errors.extend(check_target_scheduler(spec, scheduler))
    is_vllm = spec.get("method") == "ar" and scheduler.get("telemetry_source") == "vllm_prometheus"
    if is_vllm and not collect_vllm_metrics(directory, {key: spec[key] for key in ("config_id", "run_id")},
                                           lambda epoch: phase(epoch, start, end) == "measured"):
        errors.append("vLLM target telemetry missing in measurement window")
    specedge = spec.get("method") == "specedge" and scheduler.get("telemetry_source") == "specedge_campaign_csv"
    specedge_batches = read_csv(targets / "specedge_batches.csv") if specedge else []
    specedge_complete = bool(specedge_batches) and (targets / "specedge_run.json").is_file()
    specedge_measured = [row for row in specedge_batches
                         if phase(number(row.get("timestamp_epoch_s")), start, end) == "measured"]
    specedge_verify_batches = [row for row in specedge_measured if row.get("stage", "verify") == "verify"]
    measured = [row for row in ledger if phase(row["epoch_ns"] / 1e9, start, end) == "measured"]
    plans = [row for row in measured if row["kind"] == "plan_built"]
    batches = [row for row in measured if row["kind"] == "target_batch_done"]
    rpc = [row for row in measured if row["kind"] == "target_queue"]
    kv_state = [row for row in measured if row["kind"] == "kv_state"]
    copies = transfer_rows(ledger, traces_ok)
    for row in copies:
        submitted = row.get("submitted_mono_s")
        # Estimate submission epoch using the same host clock pair when a
        # whole-copy H1 observation arrives after its submission.
        epoch = row["epoch_ns"] / 1e9
        if submitted is not None:
            epoch += submitted - row["mono_ns"] / 1e9
        row["phase"] = phase(epoch, start, end)
    if specedge:
        copies = read_specedge_transfers(targets)
        for row in copies:
            row["phase"] = phase(row["submitted_epoch_s"], start, end)
    measured_copies = [row for row in copies if row["phase"] == "measured"]
    if any(row["duration_ms"] is None for row in measured_copies):
        errors.append("missing GPU timing for a submitted KV copy")
    for direction in ("h2d", "d2h"):
        expected_bytes = scheduler.get(f"{direction}_bytes")
        if expected_bytes is not None and sum(row["bytes"] for row in copies if row["direction"] == direction) != expected_bytes:
            errors.append(f"{direction} event bytes differ from the target transfer counter")
    for row in completed:
        ttft, tpot, e2e = (number(row.get(key)) for key in METRICS)
        if e2e is None or e2e < 0 or (ttft is not None and not 0 <= ttft <= e2e) or (tpot is not None and tpot < 0):
            errors.append(f"inconsistent latency for {row['sample_id']}")

    depth = queue_depth(rpc, start, end)
    edge_depth, edge_workers = edge_activity(records, spec["draft_split"], start, end)
    gpu_file = targets / "gpu_samples.csv"
    if not gpu_file.is_file():
        gpu_file = targets / "gpu_power.txt"
    gpu = gpu_samples(gpu_file)
    hardware = read_csv(targets / "hardware.csv")
    host = read_csv(targets / "host_samples.csv")
    for root in sorted((directory / "raw").glob("node*")):
        hardware.extend(read_csv(root / "hardware.csv"))
        host.extend(read_csv(root / "host_samples.csv"))
    names = {row["node"]: row["hostname"] for row in hardware}
    for row in host:
        row["hostname"] = names.get(row["node"])
        row["phase"] = phase(number(row["timestamp_epoch_s"]), start, end)
    for row in gpu:
        row["phase"] = phase(row["timestamp_epoch_s"], start, end)
    devices = {row["gpu_index"]: row["gpu_name"] for row in gpu}
    expected_devices = {str(index) for index in scheduler.get("target_npu_indices", ())}
    if mindie:
        runtime = spec.get("runtime_env", {})
        expected_devices = set((runtime.get("TARGET_TP_GPUS") or runtime.get("TARGET_GPU") or "").split(",")) - {""}
    for device in sorted(set(devices) | expected_devices):
        hardware.append(dict(node="target", hostname=names.get("target"), gpu_name=devices.get(device),
                             gpu_index=device))
    rapl = rapl_totals(host, start, end)
    gpu_j = integrated_power(gpu, start, end) if expected_devices <= devices.keys() else None
    cpu_energy = values(rapl, "cpu_package_energy_j")
    cpu_j = sum(cpu_energy) if not mindie and rapl and len(cpu_energy) == len(rapl) and set(names.values()) <= {r["hostname"] for r in rapl} else None
    newest = utc_now()
    runtime_manifest = directory.parent / "runtime.sha256"
    if (directory / "round_failure").exists():
        errors.append((directory / "round_failure").read_text().strip())
    if len(workload) != spec["requests"] or len(expected) != len(workload):
        errors.append("workload size or identity mismatch")
    if len(requests) != len(workload):
        errors.append("missing request observations")
    if not duration or (not mindie and scheduler.get("metrics_status") != "complete"):
        errors.append("measurement window or target completion unavailable")
    if specedge and not specedge_complete:
        errors.append("SpecEdge target batch telemetry missing or incomplete")
    if not (target_only or specedge) and (not traces_ok or not rpc or not batches or not plans):
        errors.append("target event trace missing or incomplete")
    required_hosts = {f"node{i}" for i, count in enumerate(spec["draft_split"], 1) if count}
    if not mindie:
        required_hosts.add("target")
    if required_hosts - names.keys() or required_hosts - {row["node"] for row in host}:
        errors.append("host resource sample coverage incomplete")
    if target_only and not completed:
        errors.append("no successful target-only requests")
    throughput_tokens = sum(values(completed, "generated_tokens"))
    request_details = [json.loads(row["raw_json"]) for row in completed]
    verification_batches = [row for row in batches if any(req["task_type"] == "verify" for req in row["requests"])]
    busy_s = interval_total([(row["start_ns"], row["end_ns"]) for row in batches]) / 1e9 if batches else None
    summary = {**spec, "status": "partial" if errors else "complete", "validation_errors": errors,
               "runtime_manifest_sha256": sha256(runtime_manifest) if runtime_manifest.is_file() else None,
               "started_epoch_s": start, "ended_epoch_s": end, "collected_utc": newest, "duration_s": duration,
               "successes": len(completed), "failures": len(records) - len(completed),
               "throughput_rps": ratio(len(completed), duration), "output_tokens": throughput_tokens,
               "output_tokens_per_s": ratio(throughput_tokens, duration),
               "acceptance_rate": ratio(sum(values(completed, "accepted_tokens")), sum(values(completed, "draft_proposed_tokens"))),
               "draft_tokens_per_s": None if target_only else ratio(sum(values(completed, "draft_proposed_tokens")), duration),
               "draft_forward_tokens_per_s": None if target_only else ratio(sum(values(request_details, "draft_forward_tokens")), duration),
               "verify_steps_per_s": None if target_only else ratio(sum(values(request_details, "verify_steps")), duration),
               "target_verify_batches_per_s": (ratio(len(specedge_verify_batches), duration) if specedge_complete else
                                               ratio(len(verification_batches), duration) if not (target_only or specedge) else None),
               "worker_busy_s": busy_s, "worker_idle_s": max(0, duration - busy_s) if duration and busy_s is not None else None,
               "worker_utilization": ratio(busy_s, duration) if busy_s is not None else None,
               "target_queue_peak": max(values(depth, "queue_length"), default=None),
               "edge_queue_peak": max(values(edge_depth, "queue_length"), default=0) if len(requests) == len(workload) else None,
               "target_queue_wait_p95_ms": percentile(values(rpc, "wait_ms"), .95),
               "edge_queue_wait_p95_ms": percentile(values(completed, "arrival_lag_ms"), .95),
               "scheduling_invocations": len(plans) if plans else None,
               "scheduling_total_ms": sum(values(plans, "duration_ms")) if plans else None,
               "scheduling_mean_ms": statistics.fmean(plan_times) if (plan_times := values(plans, "duration_ms")) else None,
               "scheduling_lookahead_ms": sum(values([row for row in plans if row["plan_kind"].startswith("lookahead")], "duration_ms")) if plans else None,
               "scheduling_p95_ms": percentile(values(plans, "duration_ms"), .95),
               "gpu_energy_j": gpu_j, "cpu_package_energy_j": cpu_j,
               "gpu_sample_count": len(gpu),
               "gpu_tokens_per_j": ratio(throughput_tokens, gpu_j),
               "cpu_package_tokens_per_j": ratio(throughput_tokens, cpu_j),
               "target_gpu_memory_peak_mib": max(values([row for row in gpu if row["phase"] == "measured"], "memory_used_mib"), default=None),
               "target_gpu_util_pct_mean": statistics.fmean(gpu_util) if (gpu_util := values(
                   [row for row in gpu if row["phase"] == "measured"], "utilization_gpu_pct")) else None,
               "kv_resident_bytes_peak": max(values(batches, "gpu_kv_bytes"), default=None),
               "kv_resident_hits": sum(row["outcome"] == "resident_hit" for row in kv_state) if kv_state else None,
               "kv_demand_restores": sum(row["outcome"] == "demand_restore" for row in kv_state) if kv_state else None,
               "kv_prefetch_hits": sum(row["outcome"] == "prefetch_hit" for row in kv_state) if kv_state else None,
               "kv_offload_observed": (any(row["direction"] == "d2h" for row in measured_copies)
                                       if traces_ok or specedge_complete else None),
               "exposed_h2d_stall_ms": sum(values([row for row in measured if row["kind"] == "kv_consumed"], "exposed_stall_ms")) if traces_ok else None}
    save_io_stall(directory, summary, ledger, trace_summaries, traces_ok, start, end)
    if spec.get("predicted_pool"):
        summary.update(pool_target_metrics(scheduler))
    summary.update(collect_client_delivery(directory, spec, records, start_rows, token_events, start, start,
                                           math.nextafter(end, math.inf) if end is not None else None))
    if is_vllm:
        summary.update(target_service="vllm", client_workers=spec["drafts"],
                       vllm_kv_cache_bytes_per_rank=scheduler.get("vllm_kv_cache_bytes_per_rank"),
                       vllm_max_model_len=scheduler.get("vllm_max_model_len"),
                       vllm_kv_offloading_gib=scheduler.get("vllm_kv_offloading_gib"))
    if mindie:
        summary.update(target_service="mindie", client_workers=spec["drafts"],
                       gamma=None, token_budget=None, verify_method=None, draft=None, draft_dtype=None, draft_top_k=None,
                       batch_size=(spec.get("mindie", {}).get("deployment") or {}).get("maxBatchSize"))
    if spec.get("specedge_implementation") == "standard_sd_single_chain":
        summary.update(specedge_completion_stats(completed))
    if specedge:
        summary.update(draft_structure=scheduler.get("draft_structure"), target_verify_method=scheduler.get("verify_method"),
                       target_runtime=scheduler.get("target_runtime"),
                       target_persistent_slot_bytes=scheduler.get("persistent_slot_bytes"),
                       target_verifier_scratch_kv_bytes=scheduler.get("verifier_scratch_kv_bytes"),
                       target_kv_evictions=sum(values(specedge_measured, "evictions")) if specedge_complete else None,
                       target_kv_restores=sum(values(specedge_measured, "restores")) if specedge_complete else None)
    for direction in ("h2d", "d2h"):
        transfers = [row for row in measured_copies if row["direction"] == direction]
        summary.update({f"{direction}_bytes": sum(row["bytes"] for row in transfers) if traces_ok or specedge_complete else None,
                        f"{direction}_operations": len(transfers) if traces_ok or specedge_complete else None,
                        f"{direction}_tensor_copies": (sum(len(row["copy_sizes_bytes"]) for row in transfers)
                                                       if traces_ok and all(row.get("copy_sizes_bytes") is not None for row in transfers) else None),
                        f"{direction}_device_ms": sum(values(transfers, "duration_ms")) if traces_ok else None,
                        f"{direction}_overlap_ms": sum(values(transfers, "device_compute_overlap_ms")) if traces_ok else None,
                        f"{direction}_repeated_bytes": sum(row["bytes"] for row in transfers if row["repeated_block"]) if traces_ok else None})
        if direction == "h2d":
            for name, useful in (("useful", True), ("unused", False)):
                summary[f"h2d_{name}_bytes"] = sum(row["bytes"] for row in transfers if row["useful"] is useful) if traces_ok else None
            summary["h2d_unused_prefetch_bytes"] = sum(row["bytes"] for row in transfers if row["useful"] is False
                                                       and row["purpose"] == "prefetch") if traces_ok else None
    for metric in METRICS:
        for quantile in PERCENTILES:
            summary[f"{metric.removesuffix('_ms')}_p{quantile}_ms"] = percentile(values(completed, metric), quantile / 100)

    save("workload", workload, ("sample_id", "scheduled_arrival_s"))
    save("requests", records, (*METRICS, "worker_gamma"))
    save("hardware", hardware)
    save("host_samples", host)
    save("gpu_samples", gpu)
    save("rapl_energy", rapl)
    save("target_energy", [json_file(targets / "energy_metrics.json")])
    save("worker_lifecycle", json_lines(targets / "worker_lifecycle.jsonl"))
    save("target_trace_health", trace_summaries)
    save("target_events", ({**row, "phase": phase(row["epoch_ns"] / 1e9, start, end)} for row in ledger))
    save("scheduling", plans)
    save("queue_waits", rpc)
    save("queue_depth", depth)
    save("edge_queue_depth", edge_depth)
    save("edge_workers", edge_workers)
    save("worker_busy_intervals", batches)
    save("kv_state", kv_state)
    save("kv_transfers", copies, ("direction", "ticket_id", "bytes", "duration_ms", "useful", "phase"))
    save("kv_residency_counters", [scheduler.get("kv_residency", {})])
    save("scheduler_counters", [scheduler])
    if spec.get("slo"):
        save("goodput", [{"workload": spec["workload"], "status": summary["status"], "duration_s": duration,
                          **goodput(records, duration, spec["slo"])}])
    save("runs", [summary])
    return 0 if not errors else 1


def run_paths(report):
    return sorted(report.glob("rounds/*/*/csv/runs.csv"))


def read_lock(path, *, ttft_basis=None):
    data = {}
    for row in read_csv(path):
        key = row["workload"]
        if key in data or any(number(row.get(metric)) is None or float(row[metric]) < 0 for metric in METRICS):
            raise ValueError(f"invalid SLO lock for {key}")
        if ttft_basis and row.get("ttft_basis") != ttft_basis:
            raise ValueError(f"SLO lock for {key} uses a different TTFT basis; calibrate in a new report directory")
        data[key] = {metric: float(row[metric]) for metric in METRICS}
    return data


def calibrate(report, steps, repetitions, workloads, *, ttft_basis=None):
    path = report / "slo_thresholds.csv"
    locked = read_csv(path)
    existing = read_lock(path, ttft_basis=ttft_basis)
    workloads = tuple(workload for workload in workloads if workload not in existing)
    if not workloads:
        return
    sources = {workload: {} for workload in workloads}
    for runs in run_paths(report):
        row, = read_csv(runs)
        if (row["stage"], row["method"], row["drafts"], row["status"]) != ("calibrate", "fastsd", "256", "complete"):
            continue
        if row["workload"] in sources:
            if ttft_basis and row.get("ttft_basis") != ttft_basis:
                continue
            if row["repetition"] in sources[row["workload"]]:
                raise ValueError(f"multiple complete calibration rows for {row['workload']} repeat {row['repetition']}")
            sources[row["workload"]][row["repetition"]] = (row, runs.with_name("requests.csv"))
    output = []
    for workload, repetitions_found in sources.items():
        if set(repetitions_found) != set(map(str, range(1, repetitions + 1))):
            raise ValueError(f"{workload} requires {repetitions} complete FastSD/256 calibration repetitions")
        rows = []
        source_ids = []
        digests = []
        for meta, filename in repetitions_found.values():
            rows.extend(read_csv(filename))
            source_ids.append(meta["run_id"])
            digests.append(sha256(filename))
        item = {"workload": workload, "locked_utc": utc_now(), "source_run_ids": source_ids,
                "source_request_csv_sha256": digests, "method": "pooled successful defined P90, round upward"}
        bases = {meta.get("ttft_basis") or None for meta, _ in repetitions_found.values()}
        if len(bases) != 1:
            raise ValueError(f"mixed TTFT bases in calibration rows for {workload}")
        item["ttft_basis"] = bases.pop()
        for metric in METRICS:
            observations = values([row for row in rows if successful(row)], metric)
            statistic = percentile(observations, .90)
            step = Decimal(str(steps[metric]))
            if statistic is None or step <= 0:
                raise ValueError(f"unavailable or invalid calibration for {workload}/{metric}")
            rounded = (Decimal(str(statistic)) / step).to_integral_value(rounding=ROUND_CEILING) * step
            item.update({metric: float(rounded), f"raw_p90_{metric}": statistic, f"rounding_{metric}": float(step),
                         f"count_{metric}": len(observations)})
        output.append(item)
    csv_write(path, [*locked, *output])


def campaign_report(report):
    output = report / "analysis"
    rows = []
    lock_path = report / "slo_thresholds.csv"
    slos = read_lock(lock_path)
    lock_bases = {row["workload"]: row.get("ttft_basis") or None for row in read_csv(lock_path)}
    offload_rows = []
    for path in run_paths(report):
        row, = read_csv(path)
        add_snapshot_goodput(row)
        limit = slos.get(row["workload"])
        if limit and row["stage"] != "four_methods" and (row.get("ttft_basis") or None) == lock_bases[row["workload"]]:
            applied = json.loads(row.get("slo") or "null")
            if applied is not None and applied != limit:
                raise ValueError(f"locked SLO differs from the thresholds used by {row['run_id']}")
            row.update(goodput(read_csv(path.with_name("requests.csv")), number(row.get("duration_s")), limit))
        rows.append(row)
        if row["stage"] == "kv" and row["status"] == "complete":
            offload_rows.extend({**transfer, "workload": row["workload"], "method": row["method"], "pressure": row["pressure"]}
                                for transfer in read_csv(path.with_name("kv_transfers.csv")) if transfer.get("phase") == "measured")
    csv_write(output / "runs.csv", rows)
    csv_write(output / "kv_transfers.csv", offload_rows, fields=["run_id", "config_id", "direction", "bytes"])
    groups = {}
    metrics = ("throughput_rps", "output_tokens_per_s", "throughput_tok_s", "goodput_s",
               "ttft_p95_ms", "tpot_p95_ms", "e2e_p95_ms", "joint_goodput_rps",
               *COHORT_TREND_FIELDS,
               "target_queue_peak", "scheduling_total_ms", "h2d_bytes", "h2d_unused_bytes", "h2d_device_ms",
               "io_stall_s", "gpu_energy_j", "gpu_avg_power_w", "throughput_tok_per_j", "goodput_tok_per_j",
               "cpu_package_energy_j")
    for row in rows:
        if row["status"] == "complete":
            groups.setdefault(row["config_id"], []).append(row)
    aggregate = []
    for config, repeats in groups.items():
        data = {key: repeats[0][key] for key in ("stage", "workload", "pressure", "method", "drafts", "offered_rate_rps", "cpu_profile")}
        data.update(config_id=config, repetitions=len(repeats))
        for metric in metrics:
            samples = values(repeats, metric)
            data[f"{metric}_mean"] = statistics.fmean(samples) if samples else None
            data[f"{metric}_sd"] = statistics.stdev(samples) if len(samples) > 1 else None
        aggregate.append(data)
    csv_write(output / "summary.csv", aggregate)
    if aggregate:
        figures(output, read_csv(output / "summary.csv"))
    if offload_rows:
        transfer_figures(output, read_csv(output / "kv_transfers.csv"))


def figures(output, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots = {
        "main": ("throughput_rps", "e2e_p95_ms"), "scalability": ("throughput_rps", "e2e_p95_ms", "target_queue_peak"),
        "goodput": ("joint_goodput_rps",), "scheduling": ("scheduling_total_ms", "target_queue_peak"),
        "kv": ("h2d_bytes", "h2d_unused_bytes", "h2d_device_ms"), "ablation": ("throughput_rps", "e2e_p95_ms", "joint_goodput_rps"),
    }
    for (stage, workload) in sorted({(row["stage"], row["workload"]) for row in rows}):
        if stage not in plots:
            continue
        group = [row for row in rows if row["stage"] == stage and row["workload"] == workload]
        for metric in plots[stage]:
            valid = [row for row in group if number(row.get(f"{metric}_mean")) is not None]
            if not valid:
                continue
            fig, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
            if stage in {"scalability", "scheduling", "goodput"}:
                lines = {}
                for row in valid:
                    lines.setdefault(f"{row['method']} / {row['drafts']} drafts", []).append(row)
                for label, line in sorted(lines.items()):
                    line.sort(key=lambda row: float(row["offered_rate_rps"]))
                    axis.plot(values(line, "offered_rate_rps"), values(line, f"{metric}_mean"), marker="o", label=label)
                axis.set_xlabel("Offered requests / second")
                axis.legend(fontsize=8, ncol=2)
            else:
                labels = [row["cpu_profile"] or f"{row['method']} / {row['pressure']}" for row in valid]
                axis.bar(labels, values(valid, f"{metric}_mean"),
                         yerr=[number(row[f"{metric}_sd"]) or 0 for row in valid], capsize=3)
                axis.tick_params(axis="x", labelrotation=25)
            axis.set_title(f"{workload} {stage}")
            axis.set_ylabel(metric.replace("_", " "))
            axis.grid(axis="y", alpha=.25)
            fig.savefig(output / f"{stage}_{workload}_{metric}.svg")
            plt.close(fig)


def transfer_figures(output, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for workload in sorted({row["workload"] for row in rows}):
        groups = {}
        for row in rows:
            if row["workload"] == workload and row["direction"] == "h2d":
                groups.setdefault((row["pressure"], row["method"]), []).append(row)
        if not groups:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
        for (pressure, method), group in sorted(groups.items()):
            for axis, key, title in zip(axes, ("bytes", "duration_ms"), ("H2D submission bytes", "H2D device time (ms)")):
                observations = sorted(values(group, key))
                if observations:
                    axis.step(observations, [(i + 1) / len(observations) for i in range(len(observations))],
                              where="post", label=f"{method} / {pressure}")
                axis.set_xlabel(title)
                axis.set_ylabel("Cumulative fraction")
                axis.grid(alpha=.25)
        if axes[0].lines:
            axes[0].legend(fontsize=8)
        fig.suptitle(f"{workload} KV offloading")
        fig.savefig(output / f"kv_{workload}_h2d_distributions.svg")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["collect", "report"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--workload", type=Path)
    args = parser.parse_args()
    if args.command == "collect":
        if args.spec is None:
            parser.error("collect requires --spec")
        spec = json_file(args.spec)
        if os.environ.get("MEASUREMENT_MODE") == "full":
            spec["measurement_mode"] = "full"
        for key in WINDOW_DEFAULTS:
            if override := os.environ.get(f"FASTSD_REPORT_{key.upper()}"):
                spec[key] = int(override)
        if override := os.environ.get("FASTSD_REPORT_SNAPSHOT_LOOKBACK_S"):
            spec["snapshot_lookback_s"] = int(override)
        return collect(args.directory, spec, json_lines(args.workload))
    campaign_report(args.directory)
    return 0


if __name__ == "__main__":
    sys.exit(main())
