"""Dataset placement shared by the campaign controller and edge workers."""

import json
import re
from pathlib import Path


PERFORMANCE_DATASETS = ("sharegpt", "longbench")
MAIN_DATASETS = ("humaneval", "gsm8k", *PERFORMANCE_DATASETS)
DATASETS = (*MAIN_DATASETS, "mgsm", "mt_bench")
NODES = ("node1", "node2", "node3", "node4")
ROOT = Path(__file__).resolve().parents[1]
WORKER_DATASETS_FILE = "worker-datasets.json"


def resolve_placement(dataset, source, counts, placement):
    if len(counts) != len(NODES) or min(counts) < 0 or not sum(counts):
        raise ValueError("dataset placement requires a nonempty draft split across four nodes")
    if not isinstance(placement, dict) or placement.keys() - {"default", "nodes", "workers", "sources"}:
        raise ValueError("dataset placement must contain only default, nodes, workers and sources")
    nodes, workers, sources = (placement.get(key, {}) for key in ("nodes", "workers", "sources"))
    if any(not isinstance(mapping, dict) for mapping in (nodes, workers, sources)):
        raise ValueError("dataset placement nodes, workers and sources must be objects")
    if (nodes.keys() | workers.keys()) - set(NODES) or sources.keys() - set(DATASETS):
        raise ValueError("unknown node or dataset in dataset placement")
    default = placement.get("default", dataset)
    if default not in DATASETS or any(value not in DATASETS for value in nodes.values()):
        raise ValueError("unknown default or node dataset in dataset placement")
    paths = {name: ROOT / "data" / f"{name}.jsonl" for name in DATASETS}
    paths[dataset] = Path(source)
    for name, path in sources.items():
        if not isinstance(path, str) or not path:
            raise ValueError(f"dataset placement source for {name} must be a JSONL path")
        paths[name] = (ROOT / path).resolve()

    by_node = {}
    for node, count in zip(NODES, counts, strict=True):
        local = [nodes.get(node, default)] * count
        entries = workers.get(node, {})
        if not isinstance(entries, dict):
            raise ValueError(f"dataset placement workers.{node} must be an object")
        ranges = []
        for selector, name in entries.items():
            match = re.fullmatch(r"(0|[1-9][0-9]{0,8})(?:-(0|[1-9][0-9]{0,8}))?", str(selector))
            if match is None or name not in DATASETS:
                raise ValueError(f"invalid worker dataset assignment {node}/{selector}")
            first = int(match[1])
            last = int(match[2]) if match[2] is not None else first
            if last < first:
                raise ValueError(f"reversed worker range {node}/{selector}")
            ranges.append((first, last, name))
        previous = -1
        for first, last, name in sorted(ranges):
            if first <= previous:
                raise ValueError(f"overlapping worker dataset selectors on {node} at worker {first}")
            previous = last
            for worker in range(first, min(last + 1, count)):
                local[worker] = name
        if local:
            by_node[node] = local
    active = {name for local in by_node.values() for name in local}
    return by_node, {name: paths[name] for name in sorted(active)}


def worker_dataset(directory, default, worker, count):
    path = Path(directory) / WORKER_DATASETS_FILE
    if not path.is_file():
        return default
    names = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(names, list) or len(names) != count or any(name not in DATASETS for name in names):
        raise ValueError(f"invalid local worker dataset map {path}, expected {count} workers")
    return names[worker]
