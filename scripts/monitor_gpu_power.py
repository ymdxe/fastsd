#!/usr/bin/env python3
"""Log target-side GPU power from ``nvidia-smi`` into a ``.txt`` file.

This is a standalone sampler for the cloud/target GPU only.  It does not
import FastSD, does not touch the inference pipeline, and does not measure
the edge side.  Run it next to the target service, then stop it with Ctrl-C
(or ``--duration``); a summary is appended to the same file.

The output is CSV with ``#`` comment lines, so it stays human-readable in a
``.txt`` file and can still be loaded with ``pandas.read_csv(..., comment="#")``.

Examples
--------
    python scripts/monitor_gpu_power.py
    python scripts/monitor_gpu_power.py -o exp/run1/target/gpu_power.txt
    python scripts/monitor_gpu_power.py -o gpu_power.txt --gpus 0 --interval-ms 200
    python scripts/monitor_gpu_power.py -o gpu_power.txt --duration 600

Energy is integrated from sampled power with the trapezoidal rule.  A gap
larger than ``5 * interval`` (or 2 s) is not integrated, so a stalled
``nvidia-smi`` call cannot silently invent energy.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gpu_device_mapping import npu_smi_chip_map

QUERY_FIELDS = (
    "index",
    "name",
    "power.draw",
    "utilization.gpu",
    "memory.used",
    "temperature.gpu",
)
MIN_INTERVAL_MS = 50.0
MAX_INTEGRATION_GAP_S = 2.0


@dataclass(frozen=True)
class GpuSample:
    seq: int
    monotonic_s: float
    wall_time: str
    index: int
    name: str
    power_w: Optional[float]
    utilization_pct: Optional[float]
    memory_used_mib: Optional[float]
    temperature_c: Optional[float]
    query_ms: float


def _number(text: str) -> Optional[float]:
    """Parse an ``nvidia-smi`` cell, returning None for ``[N/A]``/``[Not Supported]``."""

    value = text.strip().replace(",", "")
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1].strip()
    if not value or value.lower() in {"n/a", "na", "not supported", "unknown"}:
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def _percentile(values: list[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _parse_gpus(text: str) -> Optional[set[int]]:
    if text.strip().lower() == "all":
        return None
    result: set[int] = set()
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            index = int(token)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"--gpus expects 'all' or comma-separated indices, got {text!r}"
            ) from exc
        if index < 0:
            raise argparse.ArgumentTypeError(f"GPU index must be >= 0, got {index}")
        result.add(index)
    if not result:
        raise argparse.ArgumentTypeError("--gpus selected no GPU")
    return result


def _query(nvidia_smi: str, timeout_s: float) -> tuple[list[GpuSample], list[str], float]:
    """Return parsed rows, raw error lines, and elapsed milliseconds."""

    command = [
        nvidia_smi,
        "--query-gpu=" + ",".join(QUERY_FIELDS),
        "--format=csv,noheader,nounits",
    ]
    started = time.monotonic()
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        elapsed_ms = (time.monotonic() - started) * 1000.0
        return [], [f"{type(exc).__name__}: {exc}"], elapsed_ms

    elapsed_ms = (time.monotonic() - started) * 1000.0
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        return [], [detail or f"nvidia-smi exited with {completed.returncode}"], elapsed_ms

    rows: list[GpuSample] = []
    errors: list[str] = []
    wall_time = datetime.now().astimezone().isoformat(timespec="milliseconds")
    for line_number, row in enumerate(
        csv.reader(io.StringIO(completed.stdout)), start=1
    ):
        cells = [cell.strip() for cell in row]
        if not cells or all(not cell for cell in cells):
            continue
        if len(cells) < len(QUERY_FIELDS):
            errors.append(f"line {line_number}: expected {len(QUERY_FIELDS)} columns, got {len(cells)}")
            continue
        index = _number(cells[0])
        if index is None:
            errors.append(f"line {line_number}: invalid GPU index {cells[0]!r}")
            continue
        rows.append(
            GpuSample(
                seq=0,
                monotonic_s=time.monotonic(),
                wall_time=wall_time,
                index=int(index),
                name=cells[1],
                power_w=_number(cells[2]),
                utilization_pct=_number(cells[3]),
                memory_used_mib=_number(cells[4]),
                temperature_c=_number(cells[5]),
                query_ms=elapsed_ms,
            )
        )
    return rows, errors, elapsed_ms


def _integrate(samples: Iterable[GpuSample], gap_limit_s: float) -> tuple[float, float]:
    """Trapezoidal energy and covered seconds over consecutive valid samples."""

    energy_j = 0.0
    covered_s = 0.0
    previous: Optional[GpuSample] = None
    for sample in samples:
        if sample.power_w is None:
            previous = None
            continue
        if previous is not None:
            delta_s = sample.monotonic_s - previous.monotonic_s
            if 0 < delta_s <= gap_limit_s:
                energy_j += 0.5 * (previous.power_w + sample.power_w) * delta_s
                covered_s += delta_s
        previous = sample
    return energy_j, covered_s


def _query_npu(binary, timeout_s, chips):
    # A single table snapshot gives exact HBM MiB, unlike integer "usages" percentages.
    started, wall = time.monotonic(), time.time()
    try:
        output = subprocess.run([binary, "info"], capture_output=True, text=True,
                                check=True, timeout=timeout_s).stdout
    except (subprocess.SubprocessError, OSError) as exc:
        return [], [str(exc)], (time.monotonic() - started) * 1000
    elapsed = time.monotonic() - started
    timestamp = datetime.fromtimestamp(wall + elapsed / 2).astimezone().isoformat()
    selected = {pair: index for index, pair in chips.items()}
    rows = []
    card = None
    for line in output.splitlines():
        cells = line.strip().strip("|").split("|")
        if len(cells) != 3:
            continue
        identity, bus, metrics = (cell.replace("/", " / ").split() for cell in cells)
        if not identity or not identity[0].isdecimal():
            continue
        if len(identity) > 1:
            card = int(identity[0])
            power, temp = map(_number, metrics[:2])
        elif (card, int(identity[0])) in selected and bus and ":" in bus[0] and len(metrics) >= 7:
            chip = int(identity[0])
            index = selected.pop((card, chip))
            rows.append(GpuSample(0, started + elapsed / 2, timestamp, index, f"NPU {card}/{chip}",
                                  power, _number(metrics[0]), _number(metrics[-3]), temp, elapsed * 1000))
    return rows, [f"missing NPU {card}/{chip} in info table" for card, chip in selected], elapsed * 1000


def write_npu_campaign_energy(samples_path, scheduler_path, output):
    from src.run_artifacts import replace_json

    scheduler = {}
    if scheduler_path.is_file():
        payload = json.loads(scheduler_path.read_text(encoding="utf-8"))
        scheduler = payload.get("fastsd_scheduler", payload)
    start = scheduler.get("campaign_start_monotonic_s")
    end = scheduler.get("campaign_end_monotonic_s")
    lines = samples_path.read_text(encoding="utf-8").splitlines() if samples_path.is_file() else []
    interval = next((float(line.split("=", 1)[1]) / 1000 for line in lines
                     if line.startswith("# interval_ms=")), 1.0)
    samples, utilization = {}, []
    for row in csv.reader(line for line in lines if not line.startswith("#")):
        if len(row) != 10:
            continue
        try:
            index = int(row[3])
            timestamp = float(row[1])
        except ValueError:
            continue
        samples.setdefault(index, []).append((timestamp, _number(row[5])))
        util = _number(row[6])
        if start is not None and end is not None and start <= timestamp <= end and util is not None:
            utilization.append(util)
    energy_j, covered_s, powers = 0.0, 0.0, []
    expected = set(scheduler.get("target_npu_indices") or samples)
    if start is not None and end is not None and end > start and expected and expected <= samples.keys():
        device_coverage = []
        for index in sorted(expected):
            points = sorted(samples[index], key=lambda point: point[0])
            coverage = 0.0
            for (before, power_before), (after, power_after) in zip(points, points[1:]):
                left, right = max(before, start), min(after, end)
                if (power_before is None or power_after is None or right <= left
                        or after - before > 5 * interval):
                    continue
                slope = (power_after - power_before) / (after - before)
                left_power = power_before + slope * (left - before)
                right_power = power_before + slope * (right - before)
                energy_j += (left_power + right_power) * 0.5 * (right - left)
                coverage += right - left
                powers.extend((left_power, right_power))
            device_coverage.append(coverage)
        if len(expected) == 1 or all(abs(value - (end - start)) < 0.01 for value in device_coverage):
            covered_s = min(device_coverage)
    replace_json(output, {
        "system_energy_j": energy_j if covered_s else None,
        "system_duration_s": end - start if start is not None and end is not None else None,
        "system_sampled_duration_s": covered_s,
        "system_avg_power_w": energy_j / covered_s if covered_s else None,
        "system_peak_power_w": max(powers, default=None) if len(expected) == 1 else None,
        "system_power_p95_w": _percentile(powers, 0.95) if len(expected) == 1 else None,
        "gpu_util_avg": sum(utilization) / len(utilization) if utilization else None,
        "gpu_util_samples": len(utilization),
        "sampled_gpu_indices": sorted(samples),
        "device_backend": "npu",
        "energy_source": "npu_smi_power_integration",
        "measurement_status": "estimated" if covered_s else "unavailable_npu",
    })


def _fmt(value: Optional[float], digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _summarize(
    samples: list[GpuSample],
    *,
    query_errors: int,
    gap_limit_s: float,
) -> dict:
    by_gpu: dict[int, list[GpuSample]] = {}
    for sample in samples:
        by_gpu.setdefault(sample.index, []).append(sample)

    gpu_rows = []
    total_energy_j: Optional[float] = 0.0
    for index in sorted(by_gpu):
        items = sorted(by_gpu[index], key=lambda item: item.monotonic_s)
        powers = [item.power_w for item in items if item.power_w is not None]
        energy_j, covered_s = _integrate(items, gap_limit_s)
        average_w = energy_j / covered_s if covered_s > 0 else None
        if powers:
            gpu_rows.append(
                {
                    "gpu_index": index,
                    "gpu_name": items[0].name,
                    "samples": len(items),
                    "power_samples": len(powers),
                    "average_power_w": average_w,
                    "p95_power_w": _percentile(powers, 0.95),
                    "max_power_w": max(powers),
                    "energy_j": energy_j,
                    "covered_s": covered_s,
                }
            )
            if total_energy_j is not None:
                total_energy_j += energy_j
        else:
            gpu_rows.append(
                {
                    "gpu_index": index,
                    "gpu_name": items[0].name,
                    "samples": len(items),
                    "power_samples": 0,
                    "average_power_w": None,
                    "p95_power_w": None,
                    "max_power_w": None,
                    "energy_j": None,
                    "covered_s": None,
                }
            )
            total_energy_j = None

    monotic_values = [item.monotonic_s for item in samples]
    duration_s = (
        max(monotic_values) - min(monotic_values) if len(monotic_values) > 1 else 0.0
    )
    return {
        "duration_s": duration_s,
        "sample_rows": len(samples),
        "query_errors": query_errors,
        "energy_method": "trapezoid",
        "total_energy_j": total_energy_j,
        "gpus": gpu_rows,
    }


def _write_header(
    handle,
    *,
    interval_ms: float,
    gpus: str,
    command: str,
    backend: str = "cuda",
) -> None:
    lines = [
        f"# FastSD target power log backend={backend}",
        f"# host={socket.gethostname()}",
        f"# started={datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"# interval_ms={interval_ms:g}",
        f"# gpus={gpus}",
        f"# command={command}",
        "# power is in W; memory is in MiB; NPU utilization is AI Core usage",
        "# energy is integrated with the trapezoid rule over consecutive valid samples",
        "# columns: timestamp_iso,monotonic_s,seq,gpu_index,gpu_name,power_w,"
        "utilization_gpu_pct,memory_used_mib,temperature_c,query_ms",
    ]
    for line in lines:
        handle.write(line + "\n")
    handle.flush()


def _write_summary(handle, summary: dict) -> None:
    handle.write("# ---- summary ----\n")
    handle.write(f"# duration_s={_fmt(summary['duration_s'], 3)}\n")
    handle.write(f"# sample_rows={summary['sample_rows']}\n")
    handle.write(f"# query_errors={summary['query_errors']}\n")
    handle.write(f"# energy_method={summary['energy_method']}\n")
    handle.write(f"# total_energy_j={_fmt(summary['total_energy_j'])}\n")
    handle.write(
        "# gpu_index,gpu_name,samples,power_samples,average_power_w,"
        "p95_power_w,max_power_w,energy_j,covered_s\n"
    )
    for row in summary["gpus"]:
        name = str(row["gpu_name"]).replace(",", " ")
        handle.write(
            f"# {row['gpu_index']},{name},{row['samples']},{row['power_samples']},"
            f"{_fmt(row['average_power_w'])},{_fmt(row['p95_power_w'])},"
            f"{_fmt(row['max_power_w'])},{_fmt(row['energy_j'])},"
            f"{_fmt(row['covered_s'], 3)}\n"
        )
    handle.write("# ---- end summary ----\n")
    handle.flush()


def _print_summary(summary: dict, output: Path) -> None:
    print(f"wrote {output}")
    print(
        f"samples={summary['sample_rows']} duration_s={summary['duration_s']:.3f} "
        f"query_errors={summary['query_errors']} "
        f"total_energy_j={_fmt(summary['total_energy_j'])}"
    )
    for row in summary["gpus"]:
        print(
            f"gpu {row['gpu_index']} {row['gpu_name']}: "
            f"avg={_fmt(row['average_power_w'])} W "
            f"p95={_fmt(row['p95_power_w'])} W "
            f"max={_fmt(row['max_power_w'])} W "
            f"energy={_fmt(row['energy_j'])} J "
            f"covered={_fmt(row['covered_s'], 3)} s"
        )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="output .txt path (default: gpu_power_<timestamp>.txt)",
    )
    parser.add_argument(
        "--interval-ms",
        type=float,
        default=250.0,
        help="sampling interval in milliseconds (default: 250, minimum: 50)",
    )
    parser.add_argument(
        "--gpus",
        default="all",
        help="'all' or comma-separated GPU indices, e.g. 0 or 0,1",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="stop after N seconds (default: 0 = until Ctrl-C/SIGTERM)",
    )
    parser.add_argument(
        "--nvidia-smi",
        default="nvidia-smi",
        help="path to the nvidia-smi binary (default: from PATH)",
    )
    parser.add_argument("--backend", choices=("cuda", "npu"), default="cuda")
    parser.add_argument("--npu-smi", default="npu-smi")
    parser.add_argument("--campaign-energy", nargs=2, type=Path, metavar=("SAMPLES", "SCHEDULER"))
    parser.add_argument(
        "--query-timeout-s",
        type=float,
        default=5.0,
        help="timeout for one nvidia-smi call (default: 5)",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="append to an existing output file instead of refusing/overwriting",
    )
    parser.add_argument(
        "--print-every-s",
        type=float,
        default=10.0,
        help="console status interval in seconds (default: 10, 0 = quiet)",
    )
    args = parser.parse_args(argv)
    if args.campaign_energy:
        if args.output is None:
            parser.error("--campaign-energy requires --output")
        write_npu_campaign_energy(*args.campaign_energy, args.output)
        return 0

    interval_ms = max(1000.0 if args.backend == "npu" else MIN_INTERVAL_MS, float(args.interval_ms))
    if interval_ms != float(args.interval_ms):
        print(
            f"[gpu-power] {args.backend} interval raised to {interval_ms:g} ms",
            file=sys.stderr,
        )
    interval_s = interval_ms / 1000.0
    gap_limit_s = max(5.0 * interval_s, MAX_INTEGRATION_GAP_S)
    try:
        gpu_filter = _parse_gpus(args.gpus)
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))
    if args.backend == "npu":
        try:
            chips = npu_smi_chip_map(binary=args.npu_smi, timeout_s=args.query_timeout_s)
        except (ValueError, subprocess.SubprocessError, OSError) as exc:
            parser.error(str(exc))
        if gpu_filter is not None:
            missing = gpu_filter - chips.keys()
            if missing:
                parser.error(f"npu-smi did not report selected NPU indices {sorted(missing)}")
            chips = {index: chip for index, chip in chips.items() if index in gpu_filter}

    def query():
        if args.backend == "npu":
            return _query_npu(args.npu_smi, args.query_timeout_s, chips)
        return _query(args.nvidia_smi, args.query_timeout_s)

    output = args.output
    if output is None:
        output = Path(
            f"gpu_power_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        )
    output = output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not args.append:
        print(
            f"[gpu-power] {output} exists; use --append or choose another path",
            file=sys.stderr,
        )
        return 2

    # Fail fast if the driver/GPU is not visible, instead of writing an empty log.
    startup_error: Optional[str] = None
    probe: list[GpuSample] = []
    for attempt in range(3):
        rows, errors, _ = query()
        if rows:
            probe = rows
            break
        startup_error = "; ".join(errors) or "nvidia-smi returned no GPU rows"
        if attempt < 2:
            time.sleep(1.0)
    if not probe:
        print(f"[gpu-power] cannot read GPU power: {startup_error}", file=sys.stderr)
        return 1
    if gpu_filter is not None:
        missing = gpu_filter - {row.index for row in probe}
        if missing:
            print(
                f"[gpu-power] requested GPU(s) {sorted(missing)} not reported; "
                f"visible={sorted({row.index for row in probe})}",
                file=sys.stderr,
            )
            return 2

    stop = threading.Event()

    def request_stop(signum, frame) -> None:
        del signum, frame
        stop.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    samples: list[GpuSample] = []
    query_errors = 0
    seq = 0
    start_monotonic = time.monotonic()
    deadline = start_monotonic + args.duration if args.duration > 0 else None
    next_print = start_monotonic + args.print_every_s if args.print_every_s > 0 else None

    mode = "a" if args.append else "w"
    with output.open(mode, encoding="utf-8", newline="") as handle:
        _write_header(
            handle,
            interval_ms=interval_ms,
            gpus=args.gpus,
            command=" ".join(sys.argv),
            backend=args.backend,
        )
        writer = csv.writer(handle)

        while not stop.is_set():
            tick = time.monotonic()
            if deadline is not None and tick >= deadline:
                break

            rows, errors, elapsed_ms = query()
            seq += 1
            if errors or not rows:
                query_errors += 1
                detail = "; ".join(errors) or "no GPU rows"
                handle.write(
                    f"# query_error seq={seq} elapsed_ms={elapsed_ms:.1f} {detail}\n"
                )
            if rows:
                selected = [
                    row for row in rows if gpu_filter is None or row.index in gpu_filter
                ]
                for row in selected:
                    sample = GpuSample(
                        seq=seq,
                        monotonic_s=(row.monotonic_s if args.backend == "npu"
                                     else row.monotonic_s - start_monotonic),
                        wall_time=row.wall_time,
                        index=row.index,
                        name=row.name,
                        power_w=row.power_w,
                        utilization_pct=row.utilization_pct,
                        memory_used_mib=row.memory_used_mib,
                        temperature_c=row.temperature_c,
                        query_ms=row.query_ms,
                    )
                    samples.append(sample)
                    writer.writerow(
                        [
                            sample.wall_time,
                            f"{sample.monotonic_s:.3f}",
                            sample.seq,
                            sample.index,
                            sample.name,
                            "" if sample.power_w is None else f"{sample.power_w:.2f}",
                            ""
                            if sample.utilization_pct is None
                            else f"{sample.utilization_pct:.0f}",
                            ""
                            if sample.memory_used_mib is None
                            else f"{sample.memory_used_mib:.0f}",
                            ""
                            if sample.temperature_c is None
                            else f"{sample.temperature_c:.0f}",
                            f"{sample.query_ms:.1f}",
                        ]
                    )
            handle.flush()

            if next_print is not None:
                now = time.monotonic()
                if now >= next_print:
                    latest: dict[int, Optional[float]] = {}
                    for sample in samples[-len(probe) :]:
                        latest[sample.index] = sample.power_w
                    parts = [
                        f"gpu{index}={_fmt(power)}W"
                        for index, power in sorted(latest.items())
                    ]
                    print(
                        f"[gpu-power] t={now - start_monotonic:.1f}s "
                        + " ".join(parts),
                        file=sys.stderr,
                        flush=True,
                    )
                    next_print = now + args.print_every_s

            sleep_s = interval_s - (time.monotonic() - tick)
            if sleep_s > 0:
                stop.wait(sleep_s)

        summary = _summarize(
            samples,
            query_errors=query_errors,
            gap_limit_s=gap_limit_s,
        )
        _write_summary(handle, summary)

    _print_summary(summary, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
