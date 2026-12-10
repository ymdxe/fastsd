"""Cloud-side output and draft-receipt ledger for formal experiments."""
import json
import os
import time
from pathlib import Path


def record_cloud_tokens(directory, task_id, kind, epoch_ns, **payload):
    event = dict(id=task_id, kind=kind, epoch_ns=epoch_ns, **payload)
    with (Path(directory) / "cloud-tokens.jsonl").open("a", encoding="utf-8") as stream:
        print(json.dumps(event, separators=(",", ":")), file=stream)


def record_queue_event(event, requests):
    """Log logical RPC identities on the NPU host at ingress and service boundaries."""
    directory = os.environ.get("FORMAL_DIR")
    if directory:
        stamp = time.time_ns()
        rows = [[req["response_key"], req["task_type"], req["task_id"]] for req in requests]
        with (Path(directory) / ("rpc-ingress.jsonl" if event == "enqueue" else "rpc-worker.jsonl")).open("a") as out:
            out.write(json.dumps([stamp, event, rows], separators=(",", ":")) + "\n")
