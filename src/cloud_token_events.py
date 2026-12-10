"""Cloud-side output and draft-receipt ledger for formal experiments."""
import json
from pathlib import Path


def record_cloud_tokens(directory, task_id, kind, epoch_ns, **payload):
    event = dict(id=task_id, kind=kind, epoch_ns=epoch_ns, **payload)
    with (Path(directory) / "cloud-tokens.jsonl").open("a", encoding="utf-8") as stream:
        print(json.dumps(event, separators=(",", ":")), file=stream)
