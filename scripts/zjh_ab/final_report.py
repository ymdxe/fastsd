#!/usr/bin/env python3
"""Validate measurements, lock SLOs and reconstruct campaign reports from CSV."""
import argparse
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.common_metrics import percentile
from src.final_metrics import TOKEN_FIELDS
from src.run_artifacts import replace_json, sha256, utc_now

csv.field_size_limit(max(csv.field_size_limit(), 16 * 1024 * 1024))
METRICS = ("ttft_ms", "tpot_ms", "e2e_ms")
PERCENTILES = (50, 85, 90, 95)
WINDOW_TREND_FIELDS = (
    "method", "snapshot_at_s", "snapshot_lookback_s", "snapshot_reached", "n_snapshot_tokens", "n_ok",
    "throughput_tok_s", "goodput_s", "goodput_tok_s", "throughput_tok_per_j", "goodput_tok_per_j",
    "gpu_energy_j", "gpu_avg_power_w", "io_stall_s", "ttft_p95_ms", "tpot_p95_ms", "e2e_p95_ms",
)


def read_csv(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def csv_write(path, rows, *, fields=()):
    rows = list(rows)
    names = list(dict.fromkeys([*fields, *(key for row in rows for key in row)]))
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
    return json.loads(path.read_text()) if path.is_file() else {}


def json_lines(path):
    if not path.is_file():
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
    return sum(max(0, min(end, stop) - max(begin, start)) for start, stop in intervals
               if stop > begin and start < end)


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


def collect_io_stall(events, trace_status, trace_complete, start, stop):
    """Clip target host and compute-stream waits to the workload lifetime."""
    origins = {row["pid"]: row.get("origin_epoch_ns", row["epoch_ns"])
               for row in events if row["kind"] == "gpu_clock_origin"}
    observed = any(row["kind"] == "window_kv_io_start" for row in events)
    complete = (trace_complete and observed and start is not None and stop is not None and stop > start
                and not any(row.get("unresolved_kv_io_waits") or row.get("kv_io_wait_drops") for row in trace_status))
    intervals = []
    waits = []
    begin_ns = round(start * 1e9) if start is not None else None
    stop_ns = round(stop * 1e9) if stop is not None else None
    for row in events:
        if row["kind"] == "kv_io_host_wait":
            lo, hi = row["start_epoch_ns"], row["end_epoch_ns"]
        elif row["kind"] == "cuda_span" and row["operation"] == "kv_io_wait":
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
                intervals.append((left, right))
        waits.append({**row, "start_epoch_ns": lo, "end_epoch_ns": hi,
                      "measurement_overlap_s": clipped / 1e9 if clipped is not None else None})
    return waits, interval_total(intervals) / 1e9 if complete else None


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


def window_accepted(summary):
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


def collect_token_snapshot(directory, spec, planned, records, errors, *, reached):
    lookback = spec["snapshot_lookback_s"]
    at = spec["duration_s"]
    first = at - lookback
    positions = {}
    events = []
    before = count = 0
    ttft = []
    gaps = []
    tpot = []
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
            if (plan is None or row.get("run_id") != spec["run_id"] or row.get("node") != path.parent.name
                    or row.get("node") != plan["final_node"] or row.get("proc_id") != str(plan["final_proc_id"])
                    or elapsed is None or position is None or tokens is None or not 0 < tokens <= spec.get("max_tokens", 1_000_000)
                    or not tokens.is_integer() or position != previous_position + tokens
                    or (previous_at is not None and elapsed < previous_at)
                    or (previous_position == 0 and (latency is None or latency < 0 or gap is not None))
                    or (previous_position > 0 and (gap is None or gap < 0 or latency is not None))):
                errors.append(f"invalid token event for {sample_id} in {path.name}")
                continue
            positions[sample_id] = (position, elapsed)
            included = reached and first <= elapsed < at
            chunk_tpot = gap / tokens if gap is not None else None
            events.append({**row, "config_id": spec["config_id"], "snapshot_included": included,
                           "token_ms": chunk_tpot})
            if elapsed < at:
                before += int(tokens)
            if included:
                count += int(tokens)
                if latency is not None:
                    ttft.append(latency)
                if chunk_tpot is not None:
                    gaps.append(gap)
                    tpot.extend([chunk_tpot] * int(tokens))
    if spec.get("stop_policy", "eos") == "eos":
        for row in records:
            if row["status"] == "ok" and successful(row) and (
                    positions.get(row["sample_id"], (0, None))[0] != number(row.get("generated_tokens"))):
                errors.append(f"token stream count mismatch for {row['sample_id']}")
    csv_write(directory / "csv" / "token_events.csv", events, fields=[*TOKEN_FIELDS, "config_id", "snapshot_included", "token_ms"])
    return (dict(measurement_mode="token_snapshot", snapshot_at_s=at, snapshot_lookback_s=lookback,
                 snapshot_reached=reached, n_output_tokens_before_snapshot=before, n_snapshot_tokens=count if reached else None,
                 n_ttft_samples=len(ttft), n_tpot_tokens=len(tpot), output_gap_p95_ms=percentile(gaps, .95),
                 throughput_tok_s=count / lookback if reached else None),
            {"ttft_ms": ttft, "tpot_ms": tpot})


def collect_window(directory, spec, workload):
    def epoch_file(name):
        path = directory / name
        return number(path.read_text().strip()) if path.is_file() else None

    t0 = epoch_file("measurement-start")
    warmup = spec["warmup_s"]
    duration = spec["duration_s"]
    window_s = duration - warmup
    window_start = t0 + warmup if t0 is not None else None
    window_end = t0 + duration if t0 is not None else None
    stop_epoch = epoch_file("window-stop-epoch")
    drain_end = epoch_file("window-drain-epoch")
    failure_path = directory / "round_failure"
    failure = failure_path.read_text().strip() if failure_path.is_file() else None
    snapshot_stop = (directory / "snapshot-stop-triggered").is_file()
    hard_limited = (failure == "max_round_reached" or
                    (window_end is not None and drain_end is not None and drain_end + .001 < window_end + spec["grace_s"]))
    actual_end = min(window_end, stop_epoch) if window_end is not None and stop_epoch is not None else window_end

    def in_window(epoch):
        return epoch is not None and window_start is not None and window_start <= epoch < actual_end

    run_keys = {key: spec[key] for key in ("run_id", "config_id")}
    planned = {row["sample_id"]: row for row in workload}
    errors = []
    if len(planned) != spec["requests"] or len(planned) != len(workload):
        errors.append("assignment count or identity mismatch")
    observations = {}
    starts = {}
    for path in sorted((directory / "raw").glob("node*/requests-*.csv")):
        for row in read_csv(path):
            request_id = row.get("sample_id")
            expected = planned.get(request_id)
            if (expected is None or request_id in observations or row.get("run_id") != spec["run_id"]
                    or row.get("node") != expected["final_node"] or path.parent.name != expected["final_node"]
                    or row.get("proc_id") != str(expected["final_proc_id"])):
                errors.append(f"unexpected or duplicate request {request_id} in {path.name}")
                continue
            observations[request_id] = row
    for path in sorted((directory / "raw").glob("node*/starts-*.jsonl")):
        for row in json_lines(path):
            request_id = row["sample_id"]
            expected = planned.get(request_id)
            if (expected is None or request_id in starts or path.parent.name != expected["final_node"]
                    or (row["node"], row["proc_id"]) != (expected["final_node"], expected["final_proc_id"])):
                errors.append(f"unexpected or duplicate start {request_id} in {path.name}")
                continue
            starts[request_id] = row["started_epoch_s"]

    records = []
    for request_id, plan in planned.items():
        offered = t0 + plan["scheduled_arrival_s"] if t0 is not None else None
        if request_id in observations:
            row = dict(observations[request_id])
            if row["status"] == "ok" and successful(row):
                row["stop_reason"] = row.get("stop_reason") or "completed"
            elif row["status"] == "timeout":
                row.update(stop_reason="request_timeout", success=False)
            else:
                row.update(status="cancelled", stop_reason=row.get("stop_reason") or "request_error", success=False)
        elif request_id in starts:
            stop_reason = "grace_expired"
            if hard_limited:
                stop_reason = "max_round_reached"
            elif snapshot_stop:
                stop_reason = "snapshot_reached"
            elif failure:
                stop_reason = "error"
            row = dict(status="cancelled", success=False, processing_start_epoch_s=starts[request_id],
                       stop_reason=stop_reason)
        else:
            reason = "not_started"
            if failure:
                reason = "max_round_reached" if hard_limited else "error"
            elif offered is not None and offered >= actual_end:
                reason = "max_round_reached" if hard_limited else "duration_reached"
            row = dict(status="missing", success=False, stop_reason=reason)
        completion = number(row.get("completion_epoch_s"))
        included = row["status"] == "ok" and successful(row) and in_window(completion)
        records.append({**row, **plan, **run_keys, "node": plan["final_node"], "proc_id": plan["final_proc_id"],
                        "window_included": included})

    target = directory / "target"
    scheduler = json_file(target / "scheduler_metrics.json").get("fastsd_scheduler", {})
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
               "target_metrics_complete": scheduler.get("metrics_status") == "complete" and trace_complete,
               "target_requests_completed": len(target_completed) if trace_complete else None,
               "target_forward_count": len(forwards) if trace_complete else None,
               "target_peak_batch_size": max(values(forwards, "batch_size"), default=None),
               "target_peak_batch_tokens": max(values(forwards, "batch_tokens"), default=None),
               "target_kv_evictions": sum(values(kv, "evictions")) if trace_complete else None,
               "target_kv_restores": sum(values(kv, "restores")) if trace_complete else None,
               "truncated": hard_limited or bool(failure),
               "truncate_reason": "max_round_reached" if hard_limited else "error" if failure else "duration_reached",
               "validation_errors": errors, "collected_utc": utc_now()}
    token_samples = {}
    if spec.get("snapshot_lookback_s") is not None:
        reached = (stop_epoch is not None and window_end is not None and stop_epoch + .001 >= window_end
                   and (snapshot_stop or failure in (None, "max_round_reached")))
        snapshot, token_samples = collect_token_snapshot(directory, spec, planned, records, errors, reached=reached)
        summary.update(snapshot)
        add_snapshot_goodput(summary)
        throughput_tokens = goodput_tokens = snapshot["n_snapshot_tokens"]
        energy_start = window_end - snapshot["snapshot_lookback_s"] if reached else None
        energy_stop = window_end if reached else None
    else:
        output_tokens = sum(int(tokens) for tokens in values(observed_ok, "generated_tokens"))
        summary.update(throughput_tok_s=output_tokens / window_s, goodput_tok_s=output_tokens / window_s,
                       goodput_req_s=len(observed_ok) / window_s)
        throughput_tokens = goodput_tokens = output_tokens
        energy_start, energy_stop = window_start, actual_end
    # Integrate over the same interval that supplied the token numerator.
    samples, power = collect_window_power(target, spec, scheduler, energy_start, energy_stop)
    summary.update(power)
    energy_j = summary["gpu_energy_j"]
    summary.update(throughput_tok_per_j=ratio(throughput_tokens, energy_j) if throughput_tokens is not None else None,
                   goodput_tok_per_j=ratio(goodput_tokens, energy_j) if goodput_tokens is not None else None)
    waits, summary["io_stall_s"] = collect_io_stall(events, trace_status, trace_complete, t0, actual_end)
    for metric in (*METRICS, "queue_wait_ms", "arrival_lag_ms"):
        observations_ms = token_samples[metric] if metric in token_samples else values(observed_ok, metric)
        stem = metric.removesuffix("_ms")
        summary[f"{stem}_avg_ms"] = statistics.fmean(observations_ms) if observations_ms else None
        for quantile in (50, 90, 95, 99):
            summary[f"{stem}_p{quantile}_ms"] = percentile(observations_ms, quantile / 100)
    summary["accepted"] = window_accepted(summary)
    summary["round_failed"] = not summary["accepted"] or bool(failure and failure != "max_round_reached")
    summary["reason"] = failure or (None if summary["accepted"] else
                                    "snapshot_not_reached" if summary.get("snapshot_reached") is False else "window_acceptance_failed")
    summary["status"] = "complete" if summary["accepted"] else "partial"
    csv_write(directory / "csv" / "requests.csv", records, fields=[*run_keys, "request_id", "window_included", "stop_reason"])
    csv_write(directory / "csv" / "workload.csv", [{**row, **run_keys} for row in workload])
    csv_write(directory / "csv" / "target_events.csv", [{**row, **run_keys, "window_included": in_window(row["epoch_ns"] / 1e9)} for row in events])
    csv_write(directory / "csv" / "io_stall_events.csv", [{**row, **run_keys} for row in waits],
              fields=[*run_keys, "kind", "direction", "stage", "start_epoch_ns", "end_epoch_ns", "measurement_overlap_s"])
    csv_write(directory / "csv" / "gpu_samples.csv", [{**row, **run_keys} for row in samples],
              fields=[*run_keys, "gpu_index", "timestamp_epoch_s", "power_w", "energy_device"])
    csv_write(directory / "csv" / "runs.csv", [summary])
    csv_write(directory / "window_summary.csv", [summary])
    replace_json(directory / "window_summary.json", summary)
    return int(not summary["accepted"])


def collect(directory, spec, workload):
    if "duration_s" in spec and spec.get("dataset_assignment") in {"replicate", "assign"}:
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
                    or ("final_proc_id" in expected[sample]
                        and row.get("proc_id") != str(expected[sample]["final_proc_id"]))):
                errors.append(f"unexpected or duplicate request {sample} in {path.name}")
                continue
            requests[sample] = row
    records = [{**requests.get(key, {"status": "missing", "success": False}), "sample_id": key,
                "node": row["final_node"], "campaign_index": row["campaign_index"],
                "source_sample_id": row.get("source_sample_id"), "source_index": row.get("source_index"),
                "scheduled_arrival_s": row["scheduled_arrival_s"]} for key, row in expected.items()]
    completed = [row for row in records if successful(row)]
    start_file = directory / "measurement-start"
    start = number(start_file.read_text().strip()) if start_file.is_file() else None
    ends = values(records, "completion_epoch_s")
    # Include the whole offered interval even if a failed worker never sends
    # its tail. For partial runs this is diagnostic and excluded from figures.
    end = max([*ends, start + max(values(records, "scheduled_arrival_s"), default=0)]) if start is not None else None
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
    if not target_only and (not traces_ok or not rpc or not batches or not plans):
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
               "target_verify_batches_per_s": None if target_only else ratio(len(verification_batches), duration),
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
               "kv_offload_observed": any(row["direction"] == "d2h" for row in measured_copies) if traces_ok else None,
               "exposed_h2d_stall_ms": sum(values([row for row in measured if row["kind"] == "kv_consumed"], "exposed_stall_ms")) if traces_ok else None}
    if mindie:
        summary.update(target_service="mindie", client_workers=spec["drafts"],
                       gamma=None, token_budget=None, verify_method=None, draft=None, draft_dtype=None, draft_top_k=None,
                       batch_size=(spec.get("mindie", {}).get("deployment") or {}).get("maxBatchSize"))
    for direction in ("h2d", "d2h"):
        transfers = [row for row in measured_copies if row["direction"] == direction]
        summary.update({f"{direction}_bytes": sum(row["bytes"] for row in transfers) if traces_ok else None,
                        f"{direction}_operations": len(transfers) if traces_ok else None,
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
    save("requests", records, METRICS)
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


def read_lock(path):
    data = {}
    for row in read_csv(path):
        key = row["workload"]
        if key in data or any(number(row.get(metric)) is None or float(row[metric]) < 0 for metric in METRICS):
            raise ValueError(f"invalid SLO lock for {key}")
        data[key] = {metric: float(row[metric]) for metric in METRICS}
    return data


def calibrate(report, steps, repetitions, workloads):
    path = report / "slo_thresholds.csv"
    locked = read_csv(path)
    existing = read_lock(path)
    workloads = tuple(workload for workload in workloads if workload not in existing)
    if not workloads:
        return
    sources = {workload: {} for workload in workloads}
    for runs in run_paths(report):
        row, = read_csv(runs)
        if (row["stage"], row["method"], row["drafts"], row["status"]) != ("calibrate", "fastsd", "256", "complete"):
            continue
        if row["workload"] in sources:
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
    slos = read_lock(report / "slo_thresholds.csv")
    offload_rows = []
    for path in run_paths(report):
        row, = read_csv(path)
        add_snapshot_goodput(row)
        limit = slos.get(row["workload"])
        if limit and row["stage"] != "four_methods":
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
        spec = json_file(args.spec)
        if override := os.environ.get("FASTSD_REPORT_SNAPSHOT_LOOKBACK_S"):
            spec["snapshot_lookback_s"] = int(override)
            spec["grace_s"] = 0
        return collect(args.directory, spec, json_lines(args.workload))
    campaign_report(args.directory)
    return 0


if __name__ == "__main__":
    sys.exit(main())
