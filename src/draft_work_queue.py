"""A run-scoped queue for the FastSD draft-pull experiment."""
import csv
import json
import threading
import time
from pathlib import Path


CLAIM_FIELDS = ("run_id", "node", "proc_id", "sample_id", "claim_seq", "claimed_epoch_s")


class DraftWorkQueue:
    def __init__(self, run_id, manifest, gate, claims, draft_split):
        self.run_id = run_id
        self.gate = Path(gate)
        self.claims = Path(claims)
        self.workers = {(f"node{node}", proc) for node, count in enumerate(draft_split, 1)
                        for proc in range(count)}
        with Path(manifest).open(encoding="utf-8") as stream:
            self.rows = [json.loads(line) for line in stream if line.strip()]
        self.next_index = 0
        self.last_claim = {}
        self.timing = None
        self.lock = threading.Lock()
        with self.claims.open("x", encoding="utf-8", newline="") as stream:
            csv.DictWriter(stream, CLAIM_FIELDS).writeheader()

    def claim(self, run_id, node, proc_id, seq):
        worker = (node, proc_id)
        if run_id != self.run_id or worker not in self.workers:
            raise ValueError("unknown draft or run")
        with self.lock:
            last_seq, last_row = self.last_claim.get(worker, (0, None))
            if seq < 1 or seq not in (last_seq, last_seq + 1):
                raise ValueError("invalid claim sequence")
            if self.timing is None:
                try:
                    self.timing = tuple(map(float, self.gate.read_text().split()))
                except FileNotFoundError:
                    return {"status": "wait", "retry_after_s": 0.25}
            start, cutoff = self.timing
            now = time.time()
            if now >= cutoff:
                return {"status": "done"}
            if seq == last_seq:
                return {"status": "claimed", "request": last_row}
            if self.next_index >= len(self.rows):
                return {"status": "done"}
            row = self.rows[self.next_index]
            arrival = start + row["scheduled_arrival_s"]
            if arrival >= cutoff:
                return {"status": "done"}
            if arrival > now:
                return {"status": "wait", "retry_after_s": arrival - now}
            # Record the owner before returning the task. A retry with the same
            # sequence returns the same grant, even if the HTTP response was lost.
            with self.claims.open("a", encoding="utf-8", newline="") as stream:
                csv.DictWriter(stream, CLAIM_FIELDS).writerow(dict(
                    run_id=run_id, node=node, proc_id=proc_id, sample_id=row["sample_id"],
                    claim_seq=seq, claimed_epoch_s=now))
            self.next_index += 1
            self.last_claim[worker] = (seq, row)
            return {"status": "claimed", "request": row}
