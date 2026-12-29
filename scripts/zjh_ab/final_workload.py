#!/usr/bin/env python3
"""Construct a global arrival trace for replicated or sharded datasets."""
import argparse
import hashlib
import json
import math
import random
import shutil
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.arrival import poisson_arrival_offsets, replica_request_id, source_sample_id
from src.experiment_datasets import DATASETS, NODES, PERFORMANCE_DATASETS, WORKER_DATASETS_FILE, resolve_placement


def read_dataset(dataset, source):
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    fields = {
        "gsm8k": ("question",),
        "humaneval": ("prompt",), **dict.fromkeys(PERFORMANCE_DATASETS, ("sample_id", "prompt")),
    }[dataset]
    if not rows or any(not row.get(field) for row in rows for field in fields):
        raise ValueError(f"invalid {dataset} source {source}")
    return rows


def assignment_slots(seed, counts, requests=164):
    workers = [(f"node{node}", worker) for node, count in enumerate(counts, 1) for worker in range(count)]
    if not workers or min(counts) < 0:
        raise ValueError("invalid node draft counts")
    random.Random(seed ^ 0xF451).shuffle(workers)
    return [workers[index % len(workers)] for index in range(requests)]


def assignment_counts(seed, counts):
    requests = [0] * len(counts)
    for node, _ in assignment_slots(seed, counts):
        requests[int(node.removeprefix("node")) - 1] += 1
    return requests


def assign(dataset, source, output, rate, seed, counts):
    """Assign the 164 unique HumanEval requests over a shared source file."""
    rows = read_dataset(dataset, source)
    if dataset != "humaneval" or len(rows) != 164 or len({row.get("task_id") for row in rows}) != 164:
        raise ValueError("window runs require 164 unique HumanEval tasks")
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("invalid arrival rate")
    slots = assignment_slots(seed, counts)
    assignments = {worker: [] for worker in slots}
    manifest = output / "all" / "assignment.jsonl"
    manifest.parent.mkdir(parents=True)
    with manifest.open("x", encoding="utf-8") as stream:
        for index, ((node, worker), offset) in enumerate(zip(slots, poisson_arrival_offsets(len(rows), rate, seed), strict=True)):
            request_id = f"{dataset}-{index:06d}"
            row = dict(request_id=request_id, sample_id=request_id, task_id=request_id, dataset=dataset,
                       draft_id=f"{node}-d{worker:03d}", campaign_index=index, source_index=index,
                       source_sample_id=source_sample_id(rows[index], index), scheduled_arrival_s=offset,
                       final_node=node, final_proc_id=worker)
            assignments[node, worker].append(row)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    for node, count in enumerate(counts, 1):
        if not count:
            continue
        name = f"node{node}"
        directory = output / name
        directory.mkdir()
        shutil.copyfile(source, directory / f"{dataset}.jsonl")
        for worker in range(count):
            with (directory / f"assignment-{worker}.json").open("x", encoding="utf-8") as stream:
                json.dump(assignments.get((name, worker), []), stream, ensure_ascii=False)
    return manifest


def shard(dataset, source, output, rate, seed, counts):
    if not math.isfinite(rate) or rate <= 0 or min(counts) < 0 or sum(counts) < 1:
        raise ValueError("invalid rate or node request counts")
    rows = read_dataset(dataset, source)
    node_slots = [node for node, count in enumerate(counts, 1) for _ in range(count)]
    random.Random(seed ^ 0xF451).shuffle(node_slots)
    offsets = poisson_arrival_offsets(len(node_slots), rate, seed)
    result = []
    for index, (node, offset) in enumerate(zip(node_slots, offsets)):
        source_index = index % len(rows)
        row = dict(rows[source_index])
        sample_id = f"{dataset}-{index:06d}"
        row.update(dataset=dataset, source_sample_id=source_sample_id(row, source_index),
                   sample_id=sample_id, task_id=sample_id, campaign_index=index,
                   scheduled_arrival_s=offset, final_node=f"node{node}")
        result.append(row)
    for label in ["all", *[f"node{node}" for node, count in enumerate(counts, 1) if count]]:
        directory = output / label
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / f"{dataset}.jsonl").open("x", encoding="utf-8") as stream:
            for row in result:
                if label == "all" or row["final_node"] == label:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return result


def placement_inputs(dataset, source, counts, placement):
    by_node, sources = resolve_placement(dataset, source, counts, placement)
    datasets = {name: read_dataset(name, path) for name, path in sources.items()}
    return by_node, sources, datasets


def placement_counts(by_node, datasets):
    return [sum(len(datasets[name]) for name in by_node.get(node, ())) for node in NODES]


def staggered_slots(counts, rate, duration):
    """Weighted round robin across hosts, then round robin within each host."""
    if not math.isfinite(rate) or rate <= 0 or duration <= 0 or min(counts) < 0 or not sum(counts):
        raise ValueError("invalid staggered_rr topology or window")
    used = [0] * len(counts)
    for i in range(math.ceil(rate * duration)):
        if i / rate >= duration:
            break
        node = max((j for j, n in enumerate(counts) if n),
                   key=lambda j: counts[j] * (i + 1) - used[j] * sum(counts))
        yield f"node{node + 1}", used[node] % counts[node]
        used[node] += 1


def staggered_counts(counts, rate, duration):
    result = [0] * len(counts)
    for node, _ in staggered_slots(counts, rate, duration):
        result[int(node[4:]) - 1] += 1
    return result


def replicate(dataset, source, output, rate, seed, counts, *, central=False, placement=None, rr_duration=None):
    """Generate the same global arrivals for static replicas and draft pull."""
    if not math.isfinite(rate) or rate <= 0 or min(counts) < 0 or sum(counts) < 1:
        raise ValueError("invalid rate or node draft counts")
    if central and placement is not None:
        raise ValueError("dataset placement requires static replica ownership")
    by_node, sources, datasets = placement_inputs(dataset, source, counts, {} if placement is None else placement)
    worker_names = {(node, worker): name for node, names in by_node.items() for worker, name in enumerate(names)}
    worker_counts = dict.fromkeys(worker_names, 0)
    if rr_duration is not None:
        if central or placement is not None:
            raise ValueError("staggered_rr requires one global dataset with static ownership")
        slots = list(staggered_slots(counts, rate, rr_duration))
        offsets = [i / rate for i in range(len(slots))]
    else:
        slots = [worker for index in range(max(map(len, datasets.values())))
                 for worker, name in worker_names.items() if index < len(datasets[name])]
        random.Random(seed ^ 0xF451).shuffle(slots)
        offsets = poisson_arrival_offsets(len(slots), rate, seed)
    schedules = {worker: [] for worker in worker_counts}
    output.mkdir(parents=True, exist_ok=True)
    (output / "all").mkdir()
    with (output / "all" / f"{dataset}.jsonl").open("x", encoding="utf-8") as stream:
        for index, (worker_key, offset) in enumerate(zip(slots, offsets, strict=True)):
            node, worker = worker_key
            name = worker_names[worker_key]
            if rr_duration is not None:
                source_index = index % len(datasets[name])
                sample_id = f"{name}-{index:06d}"
            else:
                source_index = worker_counts[worker_key]
                worker_counts[worker_key] += 1
                sample_id = replica_request_id(name, node, worker, source_index)
            row = dict(request_id=sample_id, sample_id=sample_id, task_id=sample_id, dataset=name, campaign_index=index,
                       source_index=source_index, source_sample_id=source_sample_id(datasets[name][source_index], source_index),
                       scheduled_arrival_s=offset)
            if not central:
                row.update(final_node=node, final_proc_id=worker)
                if rr_duration is not None:
                    sample = datasets[name][source_index]
                    prompt = sample["question" if name == "gsm8k" else "prompt"]
                    row["question_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
                    schedules[worker_key].append(row)
                else:
                    schedules[worker_key].append((index, offset))
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    for node, names in by_node.items():
        directory = output / node
        directory.mkdir()
        for name in sorted(set(names)):
            shutil.copyfile(sources[name], directory / f"{name}.jsonl")
        if placement is not None:
            (directory / WORKER_DATASETS_FILE).write_text(json.dumps(names), encoding="utf-8")
        if not central:
            for worker in range(len(names)):
                with (directory / f"arrivals-{worker}.json").open("x", encoding="utf-8") as stream:
                    json.dump(schedules[node, worker], stream)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "staggered-counts":
        print(*staggered_counts(list(map(int, sys.argv[4:])), float(sys.argv[2]), int(sys.argv[3])))
        sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "assignment-counts":
        seed, *counts = map(int, sys.argv[2:])
        print(*assignment_counts(seed, counts))
        sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "placement-counts":
        parser = argparse.ArgumentParser(description="Count planned replica requests by node")
        parser.add_argument("dataset", choices=DATASETS)
        parser.add_argument("source", type=Path)
        parser.add_argument("counts", type=int, nargs=4)
        parser.add_argument("--placement-json", type=json.loads, required=True)
        args = parser.parse_args(sys.argv[2:])
        by_node, _, datasets = placement_inputs(args.dataset, args.source, args.counts, args.placement_json)
        print(*placement_counts(by_node, datasets))
        sys.exit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["count", "shard", "replicate", "assign", "central"])
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("rate", type=float, nargs="?")
    parser.add_argument("seed", type=int, nargs="?")
    parser.add_argument("counts", type=int, nargs="*")
    parser.add_argument("--placement-json", type=json.loads)
    args = parser.parse_args()
    if args.command == "count":
        print(len(read_dataset(args.dataset, args.source)))
    else:
        if args.output is None or args.rate is None or args.seed is None or len(args.counts) != 4:
            parser.error("workload generation requires output, rate, seed and four node counts")
        arguments = (args.dataset, args.source, args.output, args.rate, args.seed, args.counts)
        if args.command in {"replicate", "central"}:
            replicate(*arguments, central=args.command == "central", placement=args.placement_json)
        else:
            {"shard": shard, "assign": assign}[args.command](*arguments)
