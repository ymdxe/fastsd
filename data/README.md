# Workload inputs

Each nonempty line is a JSON object. The counts below describe the files
in this checkout before replication, sharding, warm-up or sampling.

| Dataset | Rows | Input fields | Reference fields |
| --- | ---: | --- | --- |
| [HumanEval](humaneval.jsonl) | 164 | task_id, prompt, entry_point | canonical_solution, test |
| [GSM8K](gsm8k.jsonl) | 1,319 | question | answer |
| [ShareGPT](sharegpt.jsonl) | 110 | sample_id, prompt | None |
| [LongBench](longbench.jsonl) | 80 | sample_id, dataset, prompt | reference, source_length, context_truncated |

The main campaign datasets are HumanEval, GSM8K, ShareGPT and LongBench.
Preserve the original IDs and prompt text when comparing methods. Keep reference
answers out of prompts. For LongBench check context_truncated before grouping
runs by input length.

[Dataset placement](../src/experiment_datasets.py) determines which worker
receives each dataset. [Workload preparation](../scripts/zjh_ab/final_workload.py)
combines placement with the [arrival schedule](../src/arrival.py). Save the
resolved assignment and seed with the results. For the separate evaluation
suite, follow [evaluation.py](../src/evaluation.py) for canonical records.
