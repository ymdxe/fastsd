"""Resolve campaign draft depths against the active, node-local worker IDs."""

import argparse
import json
import os
import re
from collections import Counter


NODES = ("node1", "node2", "node3", "node4")


def _depth(value, label):
    if type(value) is not int or not 1 <= value <= 999_999_999:
        raise ValueError(f"{label} gamma must be a positive integer of at most 9 digits")
    return value


def _nodes(value, label):
    if not isinstance(value, dict) or value.keys() - set(NODES):
        raise ValueError(f"{label} must be an object with keys node1 through node4")
    return value


def resolve_gamma(default, split, node_gammas, policy=None, *, overrides=None):
    default = _depth(default, "default")
    legacy = _nodes(node_gammas, "node_gammas")
    policy = {} if policy is None else policy
    if not isinstance(policy, dict) or policy.keys() - {"mode", "default", "nodes", "workers", "length_buckets"}:
        raise ValueError("invalid gamma_policy object")
    mode = policy.get("mode", "node_worker")
    if mode not in ("node_worker", "node_worker_length"):
        raise ValueError("gamma_policy.mode must be node_worker or node_worker_length")
    if policy.get("length_buckets", {}) != {}:
        raise ValueError("length-based gamma is not implemented yet")
    default = _depth(policy.get("default", default), "gamma_policy.default")
    nodes = _nodes(policy.get("nodes", {}), "gamma_policy.nodes")
    workers = _nodes(policy.get("workers", {}), "gamma_policy.workers")
    for mapping in (legacy, nodes, overrides or {}):
        for node, depth in mapping.items():
            _depth(depth, node)
    node_overrides = {**legacy, **nodes, **(overrides or {})}
    node_map = {node: node_overrides.get(node, default) for node in NODES}
    worker_map = {}
    histogram = Counter()
    for node, count in zip(NODES, split, strict=True):
        ranges = workers.get(node, {})
        if not isinstance(ranges, dict):
            raise ValueError(f"gamma_policy.workers.{node} must map worker IDs or inclusive ranges to gamma")
        intervals = []
        for selector, depth in ranges.items():
            match = re.fullmatch(r"(0|[1-9][0-9]{0,8})(?:-(0|[1-9][0-9]{0,8}))?", selector)
            if match is None:
                raise ValueError(f"invalid worker selector {node}/{selector}")
            first = int(match[1])
            last = int(match[2]) if match[2] is not None else first
            if last < first:
                raise ValueError(f"reversed worker range {node}/{selector}")
            intervals.append((first, last, _depth(depth, f"{node}/{selector}")))
        previous = -1
        depths = [node_map[node]] * count
        for first, last, depth in sorted(intervals):
            if first <= previous:
                raise ValueError(f"overlapping worker gamma selectors on {node} at worker {first}")
            previous = last
            for worker in range(first, min(last + 1, count)):
                depths[worker] = depth
        if depths:
            worker_map[node] = {str(worker): depth for worker, depth in enumerate(depths)}
            histogram.update(depths)
    return {
        "gamma_policy": dict(mode=mode, default=default, nodes=node_overrides, workers=workers, length_buckets={}),
        "node_gamma_map": node_map,
        "worker_gamma_map": worker_map,
        "length_gamma_map": {},
        "effective_gamma_histogram": {str(depth): histogram[depth] for depth in sorted(histogram)},
        "target_gamma": max(histogram, default=0),
    }


def worker_gammas(default, count):
    """Read the resolved local assignment passed from the controller to an edge."""
    raw = os.environ.get("FASTSD_WORKER_GAMMAS")
    if not raw:
        return [default] * count
    depths = json.loads(raw)
    if not isinstance(depths, list) or len(depths) != count:
        raise ValueError(f"FASTSD_WORKER_GAMMAS must provide exactly {count} local worker depths")
    return [_depth(depth, f"worker {worker}") for worker, depth in enumerate(depths)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("default", type=int)
    parser.add_argument("policy", type=json.loads)
    parser.add_argument("counts", type=int, nargs=4)
    parser.add_argument("node_overrides", nargs=4)
    args = parser.parse_args()
    try:
        overrides = {node: int(value) for node, value in zip(NODES, args.node_overrides) if value}
        resolved = resolve_gamma(args.default, args.counts, {}, args.policy, overrides=overrides)
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(resolved["target_gamma"])
    print(resolved["gamma_policy"]["default"])
    print(json.dumps(resolved, separators=(",", ":")))
    for node in NODES:
        depths = list(resolved["worker_gamma_map"].get(node, {}).values())
        print(resolved["node_gamma_map"][node], json.dumps(depths, separators=(",", ":")))


if __name__ == "__main__":
    main()
