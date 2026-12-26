# Baselines

## Target-only autoregressive decoding (AR)

The AR baseline runs the target model directly in FastSD. Each active sequence
generates one token per decode step. There is no draft model or verification RPC.

1. [serve.sh](../scripts/zjh_ab/serve.sh) selects `FASTSD_TARGET_MODE=ar`.
   The [cloud worker](../cloud/cloud_service.py#L404) enters
   [run_target_process_autoregressive](../src/engine.py#L1042).
2. FastSD's [continuous batching loop](../src/engine.py#L1330) prioritizes
   requests that are already decoding. New and partially processed prompts use
   the remaining token budget in chunks. As requests finish, waiting requests
   can join the next batch.
3. The experiments use [fused variable-length attention](../src/attention_backend.py#L30)
   (`npu_fused_varlen`). This backend calls `torch_npu.npu_fused_infer_attention_score`.
   With a KV residency budget, AR uses LRU eviction and restores KV on demand.
4. The edge reads token events from `/generate/stream` and records time to the
   first output token and request completion.

The repository also has separate vLLM and MindIE clients. Neither is part of
the native AR execution path.

## Speculative decoding comparisons

| Method | What it measures |
| --- | --- |
| [Standard SD](../src/standard_sd_planner.py) | Speculative decoding under a shared batch and token budget |
| [SpecEdge-Sched](../docs/SPECEDGE_SCHEDULER_BASELINE.md) | Our [dynamic FIFO scheduler](../src/specedge_scheduler.py) on the FastSD execution engine |

The [upstream and adapted SpecEdge paths](specedge/README.md) are optional
and use a separate checkout.

For comparable runs, keep the target weights, input IDs, arrival schedule,
output limits, sampling settings, hardware and precision fixed. Record the
attention backend, KV budget, measurement window and any failed or missing requests.
