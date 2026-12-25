#!/usr/bin/env python3
"""Convert FastSD JSONL datasets to a conservative SpecEdge input JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def prompt_for(sample: dict, dataset: str) -> tuple[str, str]:
    if dataset in {"humaneval", "sharegpt", "longbench"}:
        return str(sample["prompt"]), str(sample.get("task_id", sample.get("sample_id", "")))
    if dataset == "gsm8k":
        key = "question"
        return str(sample[key]), str(sample.get("task_id", sample.get("question_id", sample.get("sample_id", ""))))
    raise ValueError(f"Unsupported dataset: {dataset}")


def convert(input_path: Path, output_path: Path, dataset: str) -> int:
    rows = []
    for line in input_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sample = json.loads(line)
        prompt, sample_id = prompt_for(sample, dataset)
        rows.append({
            "sample_id": sample_id,
            "prompt": prompt,
            "reference": sample.get("reference", sample.get("answer")),
            "dataset": dataset,
            "turn": 1,
        })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["humaneval", "gsm8k", "sharegpt", "longbench"],
                        required=True)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    count = convert(args.input, args.output, args.dataset)
    print(json.dumps({"dataset": args.dataset, "requests": count, "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
