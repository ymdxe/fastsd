"""Incremental CSV recording and measurement gate for the final campaign."""
import csv
import json
import os
import queue
import signal
import socket
import sys
import threading
import time
from pathlib import Path


def enabled():
    return os.environ.get("FASTSD_FINAL_METRICS") == "1"


WINDOW_DEFAULTS = dict(duration_s=2400, warmup_s=60, grace_s=0, max_round_s=3600)
SNAPSHOT_LOOKBACK_DEFAULT_S = 600
TTFT_BASIS = "worker_processing_start"
DELIVERY_READY = "client_delivery_v1\n"


def validate_window(duration_s, warmup_s, grace_s, max_round_s):
    if not all(type(value) is int for value in (duration_s, warmup_s, grace_s, max_round_s)):
        raise ValueError("round timings must be integer seconds")
    if not 180 <= duration_s <= 2700 or not 0 <= warmup_s < duration_s:
        raise ValueError("require 180 <= duration_s <= 2700 and 0 <= warmup_s < duration_s")
    if grace_s < 0 or not duration_s + warmup_s + grace_s <= max_round_s <= 3600:
        raise ValueError("require grace_s >= 0 and duration_s + warmup_s + grace_s <= max_round_s <= 3600")


def window_arrival_allowed(origin, offset):
    if "FASTSD_WINDOW_DURATION_S" not in os.environ:
        return True
    cutoff = min(origin + int(os.environ["FASTSD_WINDOW_DURATION_S"]),
                 time.monotonic() + float(os.environ["FASTSD_WINDOW_CUTOFF_EPOCH"]) - time.time())
    return max(origin + offset, time.monotonic()) < cutoff


def begin_window_request(directory, worker, sample, origin, *, started_epoch):
    """Admit an assigned request and persist its start before the first RPC."""
    if not window_arrival_allowed(origin, sample["scheduled_arrival_s"]):
        return False
    with (Path(directory) / f"starts-{worker_file(worker)}.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(sample_id=sample["sample_id"], node=os.environ["FASTSD_FINAL_NODE"],
                                     dataset=sample.get("dataset"), proc_id=worker, started_epoch_s=started_epoch,
                                     delivery_tracking=True)) + "\n")
    return True


def window_stop_status(error):
    for cause in (error, error.__cause__, error.__context__):
        if cause is not None and "timeout" in type(cause).__name__.lower():
            return "timeout"
    return "failed"


def issue_open_loop(directory, worker, items, origin, *, channel=None, consumers=1, primary=True, turns=None):
    """Issue independently of lane admission. Only indices cross engine boundaries."""
    if channel is None:
        channel = queue.SimpleQueue()

    def publish():
        try:
            with (Path(directory) / f"issued-{worker}.jsonl").open("x", encoding="utf-8", buffering=1) as out:
                for i, sample in items:
                    offset = float(sample["scheduled_arrival_s"])
                    if not window_arrival_allowed(origin, offset):
                        break
                    time.sleep(max(0, origin + offset - time.monotonic()))
                    issued = time.monotonic() - origin
                    channel.put(i)
                    out.write(json.dumps(dict(sample_id=sample["sample_id"], campaign_index=sample["campaign_index"],
                                              proc_id=worker, issued_s=issued)) + "\n")
        finally:
            for _ in range(consumers):
                channel.put(None)

    if primary:
        threading.Thread(target=publish, name=f"issuer-{worker}", daemon=True).start()

    def consume():
        while True:
            if turns:
                turns[0].wait()
                turns[0].clear()
            i = channel.get()
            try:
                if i is None:
                    return
                yield items[i]
            finally:
                if turns:
                    turns[1].set()

    return consume()


def await_measurement(directory, worker, *, primary=True):
    """Register a warmed worker and translate the common epoch to its local clock."""
    path = Path(directory)
    if primary:
        (path / f"ready-{worker}").write_text(DELIVERY_READY, encoding="utf-8")
    deadline = time.monotonic() + float(os.environ.get("FASTSD_FINAL_GATE_TIMEOUT_S", "1800"))
    gate = path / "measurement-start"
    while time.monotonic() < deadline:
        try:
            epoch = float(gate.read_text())
        except FileNotFoundError:
            time.sleep(.1)
            continue
        origin = time.monotonic() + (epoch - time.time())
        if origin <= time.monotonic():
            raise RuntimeError("measurement gate arrived after its start epoch")
        return origin
    raise TimeoutError("measurement gate was not released")


REQUEST_FIELDS = (
    "run_id", "node", "dataset", "sample_id", "task_id", "proc_id", "worker_gamma", "status", "success",
    "generated_tokens", "input_token_count", "ttft_ms", "arrival_ttft_ms", "ttft_basis", "tpot_ms", "e2e_ms",
    "scheduled_arrival_s", "actual_arrival_s", "arrival_lag_ms", "queue_wait_ms",
    "processing_start_epoch_s", "completion_epoch_s", "accepted_tokens",
    "draft_proposed_tokens", "specedge_implementation", "verify_gamma_histogram", "ahead_generated_tokens",
    "ahead_reused_tokens", "ahead_discarded_tokens", "ahead_forward_ms", "response_ready_to_consumed_ms",
    "error_type", "error", "stop_reason", "raw_json",
)


WORKER_GAMMA_FIELDS = ("run_id", "node", "proc_id", "worker_gamma")


def record_worker_gamma(directory, worker, depth):
    path = Path(directory) / f"worker-gamma-{worker}.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, WORKER_GAMMA_FIELDS)
        writer.writeheader()
        writer.writerow(dict(run_id=os.environ["FASTSD_FINAL_RUN_ID"], node=os.environ["FASTSD_FINAL_NODE"],
                             proc_id=worker, worker_gamma=depth))


# Sibling lanes for one logical worker share its CSV files. Serialize the
# empty-file check through close so a second lane cannot publish a header.
_csv_lock = threading.Lock()


def _append_csv(path, fields, row, *, extrasaction="raise"):
    with _csv_lock, path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields, extrasaction=extrasaction)
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def worker_file(worker):
    # Multiple physical engines may consume a single logical slot.
    return f"{worker}-{os.getpid()}" if os.environ.get("FASTSD_SHARED_SLOT") else str(worker)


def record_request(directory, worker, record):
    row = {**record, "run_id": os.environ.get("FASTSD_FINAL_RUN_ID"),
           "node": os.environ.get("FASTSD_FINAL_NODE"), "raw_json": json.dumps(record)}
    if "verify_gamma_histogram" in record:
        row["verify_gamma_histogram"] = json.dumps(record["verify_gamma_histogram"], sort_keys=True)
    _append_csv(Path(directory) / f"requests-{worker_file(worker)}.csv", REQUEST_FIELDS, row, extrasaction="ignore")


TOKEN_FIELDS = ("run_id", "node", "proc_id", "dataset", "sample_id", "elapsed_s", "output_position",
                "output_tokens", "worker_start_elapsed_s", "ttft_ms", "arrival_ttft_ms", "ttft_basis", "output_gap_ms")


class TokenRecorder:
    """Persist output chunks as seen at the edge, including unfinished requests."""

    def __init__(self, directory, worker, sample, origin, *, worker_start):
        self.path = Path(directory) / f"tokens-{worker_file(worker)}.csv"
        self.progress_path = Path(directory) / f"progress-{worker_file(worker)}.jsonl"
        self.identity = dict(run_id=os.environ["FASTSD_FINAL_RUN_ID"], node=os.environ["FASTSD_FINAL_NODE"],
                             proc_id=worker, sample_id=sample["sample_id"], dataset=sample.get("dataset"),
                             worker_start_elapsed_s=worker_start - origin, ttft_basis=TTFT_BASIS)
        self.origin = origin
        self.worker_start = worker_start
        self.arrival = origin + float(sample["scheduled_arrival_s"])
        self.position = 0
        self.last_output = None

    def progress(self, kind, at, **fields):
        with self.progress_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({**self.identity, "kind": kind, "elapsed_s": at - self.origin, **fields}) + "\n")

    def rpc(self, kind, received_at, response, **fields):
        self.progress(kind, received_at, **fields, **{key: response[key] for key in (
            "edge_send_time_ns", "cloud_enqueue_time_ns", "target_queue_wait_ms", "target_service_ms",
            "cloud_send_time_ns", "edge_receive_time_ns", "edge_send_to_cloud_enqueue_upper_ms",
            "cloud_send_to_client_receive_upper_ms",
        ) if key in response})

    def record(self, at, position):
        if position <= self.position:
            return
        row = dict(self.identity, elapsed_s=at - self.origin, output_position=position,
                   output_tokens=position - self.position,
                   ttft_ms=(at - self.worker_start) * 1000 if self.last_output is None else None,
                   arrival_ttft_ms=(at - self.arrival) * 1000 if self.last_output is None else None,
                   output_gap_ms=(at - self.last_output) * 1000 if self.last_output is not None else None)
        _append_csv(self.path, TOKEN_FIELDS, row)
        self.position = position
        self.last_output = at


def read_pairs(path):
    try:
        return dict(line.split(":", 1) for line in Path(path).read_text().splitlines() if ":" in line)
    except OSError:
        return {}


def number_file(path):
    try:
        return int(path.read_text())
    except (OSError, ValueError):
        return None


def sample_host(directory, parent_pid, interval=1):
    """Linux host snapshots and readable powercap counters, sampled until the job exits."""
    run_id = os.environ.get("FASTSD_FINAL_RUN_ID")
    node = os.environ.get("FASTSD_FINAL_NODE")
    directory = Path(directory)
    info = read_pairs("/proc/cpuinfo")
    packages = sorted(Path("/sys/class/powercap").glob("*rapl:[0-9]*"))
    packages = [p for p in packages if p.name.count(":") == 1]
    start = {"run_id": run_id, "node": node, "hostname": socket.gethostname(),
             "cpu_model": info.get("model name", "").strip() or None,
             "logical_cpus": os.cpu_count(), "affinity_cpus": sorted(os.sched_getaffinity(0)),
             "kernel": os.uname().release}
    previous = None
    ticks_per_s = os.sysconf("SC_CLK_TCK")
    draft_cpu = {}
    stopping = False

    def stop(_signal, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    fields = ("run_id", "node", "timestamp_epoch_s", "timestamp_monotonic_s", "cpu_util_pct",
              "cpu_load1", "draft_cpu_s", "draft_processes", "mem_total_kib", "mem_available_kib", "rapl_json")
    with (directory / "hardware.csv").open("x", newline="") as hardware:
        writer = csv.DictWriter(hardware, start)
        writer.writeheader()
        writer.writerow({**start, "affinity_cpus": json.dumps(start["affinity_cpus"])})
    with (directory / "host_samples.csv").open("x", newline="") as samples:
        writer = csv.DictWriter(samples, fields)
        writer.writeheader()
        while os.getppid() == parent_pid:
            now_epoch, now_mono = time.time(), time.monotonic()
            # Linux process stat includes CPU time of all threads in this engine.
            for file in directory.glob("edge_batch_stats_worker*.json"):
                stats = json.loads(file.read_text())
                pid = stats["pid"]
                try:
                    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
                except FileNotFoundError:
                    draft_cpu[pid] = stats["process_cpu_s"]
                else:
                    draft_cpu[pid] = (int(fields[11]) + int(fields[12])) / ticks_per_s
            memory = read_pairs("/proc/meminfo")
            cpu = [int(value) for value in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
            total, idle = sum(cpu), cpu[3] + cpu[4]
            util = (100 * (1 - (idle - previous[1]) / (total - previous[0]))
                    if previous and total > previous[0] else None)
            previous = total, idle
            rapl = {p.name: {"energy_uj": number_file(p / "energy_uj"),
                             "max_energy_range_uj": number_file(p / "max_energy_range_uj")}
                    for p in packages}
            writer.writerow(dict(run_id=run_id, node=node, timestamp_epoch_s=now_epoch,
                                 timestamp_monotonic_s=now_mono, cpu_util_pct=util,
                                 cpu_load1=os.getloadavg()[0], draft_processes=len(draft_cpu),
                                 draft_cpu_s=sum(draft_cpu.values()) if draft_cpu else None,
                                 mem_total_kib=memory.get("MemTotal", "").split()[0] if memory else None,
                                 mem_available_kib=memory.get("MemAvailable", "").split()[0] if memory else None,
                                 rapl_json=json.dumps(rapl) if rapl else None))
            samples.flush()
            if stopping:
                break
            time.sleep(interval)


if __name__ == "__main__":
    sample_host(sys.argv[1], int(sys.argv[2]))
