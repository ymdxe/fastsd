"""SpecEdge dynamic FIFO over logical Validate calls."""
from collections import Counter
import queue
import time


class WorkerInbox(queue.Queue):
    """The relay publishes here. Only the consumer owns sessions and KV.

    Queue calls _put/_get under its mutex. Cancellation watermarks allow a
    sealed phase to observe a release behind unrelated, still-queued data.
    """
    def __init__(self, clock=time.monotonic):
        super().__init__()
        self.clock = clock
        self.sequence = 0
        self.ready = Counter()
        self.cancel_seq = {}

    def _put(self, msg):
        if msg is not None:
            self.sequence += 1
            msg['worker_enqueue_seq'] = self.sequence
            msg['worker_enqueue_monotonic'] = self.clock()
            pid = msg['proc_id']
            if msg.get('control_type') in ('session_release', 'prefill_cancel'):
                self.cancel_seq[pid] = self.sequence
            self.ready[pid] += 1
        super()._put(msg)

    def _get(self):
        msg = super()._get()
        if msg is not None:
            pid = msg['proc_id']
            self.ready[pid] -= 1
            if not self.ready[pid]:
                del self.ready[pid]
            if self.cancel_seq.get(pid) == msg['worker_enqueue_seq']:
                del self.cancel_seq[pid]
        return msg

    def busy(self):
        with self.mutex:
            return set(self.ready)

    def cancelled(self, req):
        with self.mutex:
            return self.cancel_seq.get(req['proc_id'], 0) > req['worker_enqueue_seq']


def run_dynamic_fifo(inbox, limit, *, token_budget, kv_budget_bytes, admit, execute, reserve, release,
                     reject, control, maintenance, sealed, phase_done, clock=time.monotonic):
    """Seal ordered Validate calls, run their prefills, then one batched Verify."""
    selected = {}
    batch_id = 0
    stopping = False
    pending = None

    def discard(pid, error):
        nonlocal pending
        req = selected.pop(pid)
        if pending is req:
            pending = None
        release([pid])
        reject(req, error)

    try:
        while not stopping:
            remaining = token_budget
            working_set = 0
            prefills, verifies = [], []
            while len(selected) < limit:
                try:
                    if pending is None:
                        msg = inbox.get_nowait() if selected else inbox.get(timeout=0.25)
                        admitted = False
                    else:
                        msg, pending = pending, None
                        admitted = True
                except queue.Empty:
                    if selected:
                        reason = "queue_empty"
                        break
                    maintenance()
                    continue
                if msg is None:
                    stopping = True
                    reason = "shutdown"
                    break
                pid = msg["proc_id"]
                kind = msg.get("control_type")
                if kind:
                    if kind == "session_release" and pid in selected:
                        working_set -= selected[pid]["validate_peak_kv_bytes"]
                        discard(pid, "session released")
                    control(msg)
                    continue
                req = msg if admitted else admit(msg)
                if req is None:
                    continue
                if pid in selected:
                    reject(req, "session already has an in-flight Validate")
                    continue
                if inbox.cancelled(req):
                    reject(req, "session released")
                    continue
                peak = req["validate_peak_kv_bytes"]
                if kv_budget_bytes and peak > kv_budget_bytes:
                    reject(req, "Validate working set exceeds the total KV budget")
                    continue
                if kv_budget_bytes and working_set + peak > kv_budget_bytes:
                    pending = req
                    reason = "kv_budget"
                    break
                prompt = req["prefill_tokens"]
                start = req["prefill_offset"]
                end = 0 if prompt is None else prompt.shape[1]
                width = req["draft_output"].shape[1]
                count = end - start + width
                fits = count <= remaining
                if not fits and selected:
                    pending = req
                    reason = "token_budget"
                    break
                if not fits:
                    # An overlong first call owns the FIFO head until its prompt
                    # is ready. Its Verify remains atomic and gets the only reply.
                    end = min(end, start + remaining)
                    pending = req
                working_set += peak
                selected[pid] = req
                reserve([pid])
                if start < end:
                    prefills.append([dict(req, task_type="prefill", draft_output=prompt[:, :end],
                                          prefix_len=end, tail_only=False, has_bridge_token=False, gamma=0,
                                          _prefill_continuation=start > 0,
                                          _prefill_final=end == prompt.shape[1])])
                if fits:
                    verifies.append(req)
                remaining -= (end - start) + (width if fits else 0)
                if not fits or remaining == 0:
                    reason = "token_budget"
                    break
            else:
                reason = "full"
            if not selected:
                continue
            batch_id += 1
            at = clock()
            sealed(batch_id, list(selected.values()), reason, at)
            for phase in [*prefills, verifies]:
                live = []
                for req in phase:
                    pid = req["proc_id"]
                    if pid not in selected or req["worker_enqueue_seq"] != selected[pid]["worker_enqueue_seq"]:
                        continue
                    if inbox.cancelled(req):
                        discard(pid, "session released")
                    else:
                        req["_plan_ready_at"] = at
                        req["_budget_round"] = batch_id
                        live.append(req)
                if live:
                    started = clock()
                    execute(live)
                    ended = clock()
                    if live[0]["task_type"] == "prefill":
                        logical = selected[live[0]["proc_id"]]
                        logical["prefill_offset"] = live[0]["prefix_len"]
                        logical["validate_prefill_ms"] += (ended - started) * 1000.0
                    phase_done(batch_id, live, started, ended)
            release(selected)
            selected.clear()
            maintenance()
    except Exception as exc:
        # The cloud dispatcher rejects remaining queued RPCs on worker death.
        for pid in list(selected):
            discard(pid, str(exc))
        if pending is not None:
            reject(pending, str(exc))
        raise
