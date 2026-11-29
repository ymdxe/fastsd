#!/usr/bin/env python3
"""Prepare a full HumanEval workload and per-node edge shards."""

import argparse
import json
from pathlib import Path


def shard_humaneval(source: Path, output_dir: Path, counts: tuple[int, ...]) -> None:
    if len(counts) not in (3, 4):
        raise ValueError("expected three or four node counts")
    if any(count <= 0 for count in counts):
        raise ValueError("all node counts must be positive")

    rows = []
    sample_ids = set()
    with source.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("prompt"), str):
                raise ValueError(f"line {line_number}: expected an object with a prompt string")
            sample_id = row.get("sample_id", row.get("task_id"))
            if not isinstance(sample_id, (str, int)) or not str(sample_id).strip():
                raise ValueError(f"line {line_number}: missing or invalid sample ID")
            sample_id = str(sample_id)
            if sample_id in sample_ids:
                raise ValueError(f"line {line_number}: duplicate sample ID {sample_id!r}")
            sample_ids.add(sample_id)
            rows.append(line.rstrip("\r\n") + "\n")

    if len(rows) != sum(counts):
        raise ValueError(f"expected {sum(counts)} samples, found {len(rows)} in {source}")

    def write_shard(name: str, shard: list[str]) -> None:
        directory = output_dir / name
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "humaneval.jsonl").write_text("".join(shard), encoding="utf-8")

    write_shard("all", rows)
    offset = 0
    for node_number, count in enumerate(counts, start=1):
        write_shard(f"node{node_number}", rows[offset:offset + count])
        offset += count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("counts", nargs="+", type=int, metavar="COUNT")
    args = parser.parse_args()
    try:
        shard_humaneval(args.source, args.output_dir, tuple(args.counts))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
