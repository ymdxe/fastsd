#!/usr/bin/env python3
"""Construct a global arrival trace for replicated or sharded datasets."""
import argparse
import json
import math
import random
import shutil
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.arrival import poisson_arrival_offsets, replica_request_id, source_sample_id


def read_dataset(dataset, source):
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    field = {"gsm8k": "question", "mgsm": "question", "mt_bench": "turns", "humaneval": "prompt"}[dataset]
    if not rows or any(not row.get(field) for row in rows):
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
            row = dict(request_id=request_id, sample_id=request_id, task_id=request_id,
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
        row.update(source_sample_id=source_sample_id(row, source_index),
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


def replicate(dataset, source, output, rate, seed, counts):
    """Copy the source once per edge node and assign the global arrivals to drafts."""
    if not math.isfinite(rate) or rate <= 0 or min(counts) < 0 or sum(counts) < 1:
        raise ValueError("invalid rate or node draft counts")
    rows = read_dataset(dataset, source)
    worker_counts = {(f"node{node}", worker): 0
                     for node, count in enumerate(counts, 1) for worker in range(count)}
    # Shuffling worker slots retains the aggregate Poisson trace. On each
    # worker's successive slots, consume the next row in the original order.
    slots = list(worker_counts) * len(rows)
    random.Random(seed ^ 0xF451).shuffle(slots)
    offsets = poisson_arrival_offsets(len(slots), rate, seed)
    schedules = {worker: [] for worker in worker_counts}
    output.mkdir(parents=True, exist_ok=True)
    (output / "all").mkdir()
    with (output / "all" / f"{dataset}.jsonl").open("x", encoding="utf-8") as stream:
        for index, (worker_key, offset) in enumerate(zip(slots, offsets, strict=True)):
            node, worker = worker_key
            source_index = worker_counts[worker_key]
            worker_counts[worker_key] += 1
            schedules[worker_key].append((index, offset))
            sample_id = replica_request_id(dataset, node, worker, source_index)
            row = dict(request_id=sample_id, sample_id=sample_id, task_id=sample_id, campaign_index=index,
                       source_index=source_index, source_sample_id=source_sample_id(rows[source_index], source_index),
                       scheduled_arrival_s=offset, final_node=node, final_proc_id=worker)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    for node, count in enumerate(counts, 1):
        if not count:
            continue
        name = f"node{node}"
        directory = output / name
        directory.mkdir()
        shutil.copyfile(source, directory / f"{dataset}.jsonl")
        for worker in range(count):
            with (directory / f"arrivals-{worker}.json").open("x", encoding="utf-8") as stream:
                json.dump(schedules[name, worker], stream)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "assignment-counts":
        seed, *counts = map(int, sys.argv[2:])
        print(*assignment_counts(seed, counts))
        sys.exit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["count", "shard", "replicate", "assign"])
    parser.add_argument("dataset", choices=["gsm8k", "mgsm", "mt_bench", "humaneval"])
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("rate", type=float, nargs="?")
    parser.add_argument("seed", type=int, nargs="?")
    parser.add_argument("counts", type=int, nargs="*")
    args = parser.parse_args()
    if args.command == "count":
        print(len(read_dataset(args.dataset, args.source)))
    else:
        if args.output is None or args.rate is None or args.seed is None or len(args.counts) != 4:
            parser.error("workload generation requires output, rate, seed and four node counts")
        generate = {"replicate": replicate, "shard": shard, "assign": assign}[args.command]
        generate(args.dataset, args.source, args.output, args.rate, args.seed, args.counts)
