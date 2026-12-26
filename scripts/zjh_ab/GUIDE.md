# Distributed FastSD experiments

Run from the repository root. For one resolved configuration, start with
[runall_five.sh](runall_five.sh). The campaign wrapper
[runall_final_experiments.sh](runall_final_experiments.sh) builds multiple runs
using [final_campaign.py](final_campaign.py). The historical stage name
`four_methods` covers five methods.

```bash
bash scripts/zjh_ab/runall_five.sh --help
bash scripts/zjh_ab/runall_five.sh --controller-node npu --suite final --method fastsd --target-attention-backend npu_fused_varlen --plan
```

## Prepare the hosts

1. Install the [runtime](../README.md) on the controller and participating hosts.
   For remote runs, check SSH, rsync, clock synchronization and available ports.
2. Create local settings once. The example uses loopback and model directories
   under the checkout. Replace paths with weights available on the relevant hosts.

   ```bash
   cd scripts/zjh_ab
   test -e params.env || cp params.env.example params.env
   cd ../..
   ```

3. Check NODE2_PY and TARGET_MODEL_NODE2 on the server, NODE3_PY, DRAFT_MODEL
   and TARGET_MODEL on the edge, and TARGET_URL for connectivity. The controller
   copies params.env only if missing remotely. Update existing copies separately.
4. Override the launcher's site-specific host, repository, interpreter, device
   and relay defaults. Inspect the plan before dropping `--plan`. Choose a fresh
   run tag. The controller can synchronize files and start remote jobs.
   For standalone service debugging use [serve.sh](serve.sh) on the target and
   [client.sh](client.sh) on the edge, each with the same method argument.

## Isolate a mechanism

| Method | Selection | Restore | Eviction |
| --- | --- | --- | --- |
| fastsd | Robin | H1 | MinusIdle |
| fastsd_noprefetch | Robin | Demand | MinusIdle |
| fastsd_lru | Robin | H1 | LRU |
| fastsd_lru_noprefetch | Robin | Demand | LRU |
| fastsd_fifo | FIFO | H1 | MinusIdle |

Use a positive KV budget for eviction comparisons. Compare rows 1 and 2 for
prefetch, rows 1 and 3 for eviction, or rows 1 and 5 for ordering. FIFO still
respects generation and cache readiness. All five retain fused validation,
continuous batching and proactive drafting.

## Workloads and reports

[final_workload.py](final_workload.py) assigns inputs and arrival times.
With replicate assignment each worker processes the dataset. With shard assignment,
node request counts divide one workload. For 128 workers and 164 HumanEval rows,
these settings can mean 20,992 versus 164 requests. Confirm the printed total.

Use [accept.py](accept.py) for diagnostics and [final_report.py](final_report.py)
for campaign analysis. Check missing rows, warm-up boundaries and the TTFT basis
before comparing goodput. The [full protocol](../../docs/fastsd_final_experiments.md)
covers deployment JSON, workload mixes, reporting and reruns.

## Tracing

[diagnostic_trace.py](../../diagnostic_trace.py) is imported even with tracing off.
FASTSD_DIAGNOSTIC_DIR enables per-process JSONL. FASTSD_FINAL_TRACE_DIR selects
CSV and a filtered event set when used alone. Set one directory per run. The
writer uses a bounded queue, so inspect dropped events before using counts.
Typical events include plan construction, target completion and KV copies.
