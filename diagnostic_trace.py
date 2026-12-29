"""Buffered observational events for the isolated Config1 diagnostic campaign."""
import atexit
import bisect
import csv
import itertools
import json
import os
from pathlib import Path
import queue
import threading
import time

class DiagnosticTrace:
    def __init__(self):
        self.enabled = bool(os.environ.get("FASTSD_DIAGNOSTIC_DIR"))
        self.final_dir = os.environ.get("FASTSD_FINAL_TRACE_DIR")
        self.active = self.enabled or bool(self.final_dir)
        self.ticket_ids = itertools.count(1)
        self.path = None
        self.events = queue.Queue(maxsize=200000)
        self.emit_count = self.dropped = self.emit_ns = self.writer_cpu_ns = 0
        self.written = self.writer_errors = 0
        self.closing = False
        self.thread = None
        self.start_lock = threading.Lock()
        self.context = threading.local()
        self.gpu_lock = threading.Lock()
        self.origin = None
        self.gpu_pending = []
        self.gpu_limit_drops = 0
        self.kv_io_traced = False
        self.kv_io_wait_drops = 0

    def _start(self):
        if self.thread is not None:
            return
        with self.start_lock:
            if self.thread is not None:
                return
            root = Path(self.final_dir or os.environ["FASTSD_DIAGNOSTIC_DIR"])
            root.mkdir(parents=True, exist_ok=True)
            self.path = root / ("events-" + str(os.getpid()) + (".csv" if self.final_dir else ".jsonl"))
            self.thread = threading.Thread(target=self._writer, name="diagnostic-writer", daemon=True)
            self.thread.start()
            atexit.register(self.close)

    def emit(self, kind, **fields):
        if self.closing or not (self.enabled or (self.final_dir and kind in {
            "cuda_span", "gpu_clock_origin", "plan_built", "target_batch_done",
            "target_queue", "kv_consumed", "kv_state", "kv_copy_submit", "trace_closing",
            "window_forward_done", "logical_verify", "window_target_request_done", "window_kv_activity", "kv_rebalance",
            "window_kv_io_start", "kv_io_host_wait", "kv_d2h_host",
            "prefetch_driven_dispatch",
        })):
            return
        start = time.perf_counter_ns()
        self._start()
        event = {"kind": kind, "mono_ns": time.monotonic_ns(), "epoch_ns": time.time_ns(),
                 "pid": os.getpid(), "tid": threading.get_ident(), **fields}
        try:
            self.events.put_nowait(event)
            self.emit_count += 1
        except queue.Full:
            self.dropped += 1
        self.emit_ns += time.perf_counter_ns() - start

    def ticket_fields(self, ticket):
        identifier = getattr(ticket, "_trace_id", None)
        if identifier is None:
            identifier = ticket._trace_id = next(self.ticket_ids)
        snap = ticket.snapshot
        return dict(ticket_id=identifier, cache_owner=snap.owner, source_identity=snap.source_identity,
                    session_epoch=snap.session_epoch, content_version=snap.content_version,
                    valid_len=snap.valid_len)

    def _memory(self, handle):
        try:
            status = {}
            for line in Path("/proc/self/status").read_text().splitlines():
                key, _, value = line.partition(":")
                if key in ("VmRSS", "VmHWM", "VmSize", "VmSwap", "VmLck", "Threads"):
                    status[key] = int(value.split()[0])
            host = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                key, _, value = line.partition(":")
                if key in ("MemAvailable", "MemTotal", "SwapFree", "SwapTotal", "Mlocked", "Unevictable"):
                    host[key] = int(value.split()[0])
            vm = {}
            for line in Path("/proc/vmstat").read_text().splitlines():
                key, value = line.split()
                if key in ("pswpin", "pswpout", "pgmajfault", "oom_kill"):
                    vm[key] = int(value)
            handle.write(json.dumps({"kind":"memory_sample","pid":os.getpid(),
                "mono_ns":time.monotonic_ns(),"epoch_ns":time.time_ns(),
                "process":status,"host_kib":host,"host_vmstat":vm}) + "\n")
            self.written += 1
        except OSError:
            pass

    def _writer(self):
        try:
            with self.path.open("x", encoding="utf-8", newline="", buffering=1024*1024) as handle:
                if self.final_dir:
                    writer = csv.writer(handle)
                    writer.writerow(("run_id", "kind", "mono_ns", "epoch_ns", "pid", "tid", "raw_json"))
                next_sample = 0
                while True:
                    cpu = time.thread_time_ns()
                    try:
                        event = self.events.get(timeout=0.2)
                    except queue.Empty:
                        event = None
                    if event is False:
                        break
                    if event is not None:
                        payload = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
                        if self.final_dir:
                            writer.writerow((os.environ.get("FASTSD_FINAL_RUN_ID"), event["kind"],
                                             event["mono_ns"], event["epoch_ns"], event["pid"], event["tid"], payload))
                        else:
                            handle.write(payload + "\n")
                        self.written += 1
                    if time.monotonic() >= next_sample:
                        if not self.final_dir:
                            self._memory(handle)
                        handle.flush()
                        next_sample = time.monotonic() + 1
                    self.writer_cpu_ns += time.thread_time_ns() - cpu
        except BaseException as exc:
            self.writer_errors += 1
            self.writer_error = repr(exc)

    def gpu_init(self, torch, device):
        if not self.active or self.origin is not None or str(device) == "cpu":
            return
        from src.runtime import accelerator_runtime

        runtime = accelerator_runtime(device)
        if runtime is None:
            return
        origin = runtime.Event(enable_timing=True)
        origin.record(runtime.current_stream(device))
        origin.synchronize()
        origin_epoch_ns = time.time_ns()
        self.origin = origin
        self.emit("gpu_clock_origin", device=str(device), scope="one accelerator device",
                  origin_epoch_ns=origin_epoch_ns)

    def start_kv_io_trace(self):
        self.kv_io_traced = bool(self.final_dir)
        if self.kv_io_traced:
            self.emit("window_kv_io_start", stall_basis="forward_blocked_v1")

    def kv_io_host_wait(self, start_epoch_ns, direction, stage, **fields):
        self.emit("kv_io_host_wait", start_epoch_ns=start_epoch_ns, end_epoch_ns=time.time_ns(),
                  direction=direction, stage=stage, **fields)

    def gpu_span(self, kind, start, end, **fields):
        if not self.active or self.origin is None:
            self.kv_io_wait_drops += int(kind in {"kv_io_wait", "target_forward"})
            return
        with self.gpu_lock:
            if len(self.gpu_pending) >= 100000:
                self.gpu_limit_drops += 1
                self.kv_io_wait_drops += int(kind in {"kv_io_wait", "target_forward"})
                return
            self.gpu_pending.append((kind, start, end, fields))
        self.gpu_collect()

    def gpu_collect(self):
        if not self.active or self.origin is None:
            return
        with self.gpu_lock:
            remaining = []
            for kind, start, end, fields in self.gpu_pending:
                if end.query():
                    # Subtracting two float32 offsets several hours from the
                    # origin can erase sub-ms waits. Measure the pair directly.
                    start_ms = self.origin.elapsed_time(start)
                    self.emit("cuda_span", operation=kind, start_ms=start_ms,
                              end_ms=start_ms + start.elapsed_time(end), **fields)
                else:
                    remaining.append((kind, start, end, fields))
            self.gpu_pending = remaining

    def close(self):
        if self.closing or self.thread is None:
            return
        self.gpu_collect()
        self.emit("trace_closing", unresolved_cuda_spans=len(self.gpu_pending))
        self.closing = True
        if self.thread.is_alive():
            try:
                self.events.put(False, timeout=5)
            except queue.Full:
                self.dropped += self.events.qsize()
            self.thread.join(timeout=15)
        summary = {"emitted":self.emit_count,"written":self.written,"dropped":self.dropped,
                   "emit_host_ns":self.emit_ns,"writer_cpu_ns":self.writer_cpu_ns,
                   "writer_errors":self.writer_errors,"writer_error":getattr(self,"writer_error",None),
                   "writer_alive_at_close":self.thread.is_alive(),
                   "unresolved_cuda_spans":len(self.gpu_pending),"cuda_limit_drops":self.gpu_limit_drops,
                   "kv_io_wait_drops":self.kv_io_wait_drops,
                   "unresolved_kv_io_waits":sum(kind in {"kv_io_wait", "target_forward"} for kind, *_ in self.gpu_pending),
                   "scope":"Observer overhead is recorded, not subtracted from experiment latency."}
        self.path.with_name("trace-summary-"+str(os.getpid())+".json").write_text(json.dumps(summary,indent=2),encoding="utf-8")

def request_meta(req):
    return {k:req.get(k) for k in ("task_id","proc_id","work_id","task_type","prefix_len","gamma",
        "server_enqueue_monotonic","arrival_monotonic_s","_diag_http_queue_mono_ns",
        "timing_ready","timing_required","_plan_ready_at") if k in req}

def item_meta(item):
    return {**request_meta(item.request),"work_id":item.work_id,"proc_id":item.proc_id,
        "task_type":item.task_type,"category":item.category,"cursor":item.cursor,
        "remaining_tokens":item.remaining_tokens,"missed_cycles":item.missed_cycles,
        "finished":item.finished}

def queue_rows(queues):
    state = queues.snapshot() if hasattr(queues,"snapshot") else queues
    return [item_meta(x) for categories in state.values() for rows in categories.values() for x in rows]

def backlog(arrivals, actual, index):
    return max(0, bisect.bisect_right(arrivals, actual) - index - 1)

trace = DiagnosticTrace()
