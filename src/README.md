# FastSD runtime

Start with the [edge proposal](../edge/README.md) and the [cloud handler](../cloud/README.md).
For the distributed FastSD path, skip the local decoding methods near the top of
`engine.py`. Most of the target logic lives in nested functions inside
`Decoding.run_target_process_batching`.

## Target loop

Read the following checkpoints in request order. Some branches run only under
memory pressure or when prefetch is enabled. The links point to the current
definitions in `engine.py`.

| Question to answer | Function |
| --- | --- |
| Which model, scheduler and cache backend are initialized? | [run_target_process_batching](engine.py#L1542) |
| How does an incoming message become pending work or a control action? | [process_ingress_message](engine.py#L4490) |
| Which pending RPCs can enter a prediction generation? | [extend_pools](engine.py#L3823) |
| Which sessions are candidates for early KV restoration? | [prefetch_pool](engine.py#L3844) |
| Which copies fit the available memory and transfer budget? | [prepare_budget_prefetch](engine.py#L3416) |
| Which ready items can share the next forward? | [build_pool_plan](engine.py#L3895) |
| How does a plan become an executor job? | [submit_plan](engine.py#L4049) |
| Which cache entries can be moved to make room? | [rebalance_cache_memory](engine.py#L2422) |
| How are model inputs and results handled for a batch? | [run_target_batch](engine.py#L4185) |
| How are first-round prompts handled inside fused validation? | [prefill_validate_prompts](engine.py#L2760) |
| How are progress, completion and responses committed? | [apply_outcome](engine.py#L4349) |

## Admission and execution

A pool slot counts one logical RPC. A forward consumes a token budget and may
execute slices of work. For example, a split prefill that spans three forwards
uses one generation slot. The first fused Validate carries a prompt and occupies
a prefill slot while retaining verification scoring and execution.

Prefill and verification each have a current generation and a lookahead generation.
A full generation opens lookahead once execution has started. Reserving a plan
alone cannot advance it. At a forward boundary the planner checks readiness and
KV capacity again. It can fill remaining space with the next generation when
the last slice of the current generation of that type has been admitted.

When investigating an idle slot, check timing readiness, cancellation, generation
order and KV admission before changing priority scores. The
[pool tests](../tests/test_predicted_pool.py) exercise these boundaries.

## Verification and KV state

**All reported speculative decoding experiments used rejection sampling**
(`--verify_method rejection`). The target-only AR baseline generates tokens
directly and has no verification step. Greedy verification is available for
diagnostics.

Rejection sampling accepts a proposed token x with probability min(1, p(x)/q(x)), where
p is the target distribution and q the actual draft distribution. On rejection
the correction is sampled from normalized positive (p − q). If all candidates
pass, the target samples an extra token. The sparse representation must contain
the complete support of the configured draft distribution.

A session can be selected for a future batch before its cache is resident.
H1 uses time during a forward to stage KV for upcoming work. Check session,
version and prefix length before treating a completed copy as usable.
Disabling prefetch leaves demand restoration in place. Compare the
[KV policy tests](../tests/test_kv_victim_experiments.py) with the
[resident forward tests](../tests/test_resident_varlen.py) to separate
eviction decisions from model execution.

## KV offloading under memory pressure

When the target needs room for a forward or a prefetch, the
[rebalancing loop](engine.py#L2422) computes the byte deficit.
[ResidencyManager.rank_victims](cache_residency.py#L383) considers only
device-resident sessions with nonempty KV. It skips the active batch, protected
sessions and transfers in progress. The engine offloads eligible sessions to
host memory in rank order until it covers the deficit or runs out of candidates.
The byte count determines when to stop.

### MinusIdle (`cost_minus_idle_descending`)

After the target responds, the edge needs time to draft and exchange the next
proposal. FastSD estimates how much of that interval remains. For each candidate,
the [ranking code](cache_residency.py#L405) computes the following score in seconds.

```text
idle_time = now - last_used_time
score = draft_total_time + transport_rtt - idle_time
```

The engine [records the latest round](engine.py#L2382) for each session.
For the first fused Validate it estimates drafting time from the observed
per-token decode time multiplied by gamma, using zero when that observation
is unavailable. This keeps initial prompt processing out of the estimate.

**Higher scores are offloaded first.** A large score suggests more time before
the next proposal arrives. A negative score means the estimated interval has
already elapsed. The score can go below zero, so overdue sessions retain their
relative order. The estimate does not account for the size of the KV copy.

### Least recently used (`lru`)

[LRU](cache_residency.py#L400) chooses the session with the oldest
`last_used_tick`, breaking ties by the earliest `last_used_time`. It needs
no draft or network timing. This provides a familiar baseline for testing
whether estimates of the next request improve on recency alone.

LRU is also used in [vLLM's automatic prefix cache](https://docs.vllm.ai/en/v0.10.1/design/prefix_caching.html#eviction-lru).
In our experiments, both eviction policies run inside FastSD with the same
scheduler and memory budget.

### When the policies disagree

Suppose both sessions are eligible and either one frees enough space. All times
in this example are in milliseconds.

| Session | Draft time | RTT | Idle time | MinusIdle score |
| --- | ---: | ---: | ---: | ---: |
| A | 40 | 10 | 45 | 5 |
| B | 90 | 20 | 10 | 100 |

LRU offloads A because it was used less recently. MinusIdle offloads B because
A is expected to return sooner. If B returns earlier than predicted, the target
may have to wait for its KV to be restored.

To isolate victim selection, compare `fastsd` with `fastsd_lru` using H1, or
`fastsd_noprefetch` with `fastsd_lru_noprefetch` using demand restoration.
Keep the workload and positive KV budget fixed. Check that evictions occurred,
then compare transferred bytes, restore stalls and request latency.

## Module index

The last column gives example direct importers in this checkout. Launchers can
also select modules through command lines. The package marker is omitted.

### Decoding and worker state

| Module | Responsibility | Example importer |
| --- | --- | --- |
| [engine](engine.py) | Decoding base class, local algorithms and target loops | [edge.py](../edge/edge.py), [eval_gsm8k.py](../benchmark/eval_gsm8k.py) |
| [batched_draft](batched_draft.py) | Shared draft execution across worker lanes | [edge.py](../edge/edge.py), [openai_service.py](../edge/openai_service.py) |
| [draft_work_queue](draft_work_queue.py) | Assignment and claiming of draft work | [cloud_service.py](../cloud/cloud_service.py), [final_report.py](../scripts/zjh_ab/final_report.py) |
| [cpu_draft_kv](cpu_draft_kv.py) | CPU draft cache handling | [batched_draft.py](../src/batched_draft.py) |
| [kvcache](kvcache.py) | Single-model incremental forward and rollback | [edge.py](../edge/edge.py), [engine.py](../src/engine.py) |
| [kvcache4RC](kvcache4RC.py) | Two-draft cache used by the local RC path in engine.py | [engine.py](../src/engine.py) |
| [speculative_sampling](speculative_sampling.py) | Proposal encoding and acceptance rules | [edge.py](../edge/edge.py), [engine.py](../src/engine.py) |
| [probability_window](probability_window.py) | Absolute positions for retained probability rows | [kvcache.py](../src/kvcache.py), [kvcache_batching.py](../src/kvcache_batching.py) |
| [progress_control](progress_control.py) | Acceptance history and adaptive draft depth | [edge.py](../edge/edge.py), [engine.py](../src/engine.py) |

### Scheduling and RPCs

| Module | Responsibility | Example importer |
| --- | --- | --- |
| [fastsd_scheduler](fastsd_scheduler.py) | Work items, scoring, weighted rotation and execution slices | [engine.py](../src/engine.py), [predicted_pool.py](../src/predicted_pool.py) |
| [predicted_pool](predicted_pool.py) | Membership, frozen scores and generation boundaries | [engine.py](../src/engine.py), [test_predicted_pool.py](../tests/test_predicted_pool.py) |
| [scheduler_runtime](scheduler_runtime.py) | Ingress relay, executor jobs and wakeups | [engine.py](../src/engine.py), [test_npu_runtime.py](../tests/test_npu_runtime.py) |
| [standard_sd_planner](standard_sd_planner.py) | Budgeted admission for standard SD | [engine.py](../src/engine.py), [test_resident_varlen.py](../tests/test_resident_varlen.py) |
| [specedge_scheduler](specedge_scheduler.py) | SpecEdge scheduling comparison | [engine.py](../src/engine.py), [test_final_campaign.py](../tests/test_final_campaign.py) |
| [request_validation](request_validation.py) | RPC payload checks | [engine.py](../src/engine.py), [cloud_service.py](../cloud/cloud_service.py) |
| [session_lifecycle](session_lifecycle.py) | Deferred release and cancellation | [engine.py](../src/engine.py), [test_specedge_scheduler.py](../tests/test_specedge_scheduler.py) |
| [idempotency](idempotency.py) | Retry deduplication and conflict detection | [cloud_service.py](../cloud/cloud_service.py), [test_specedge_scheduler_integration.py](../tests/test_specedge_scheduler_integration.py) |
| [clock_bounds](clock_bounds.py) | Timing uncertainty across hosts | [edge.py](../edge/edge.py), [cloud_service.py](../cloud/cloud_service.py) |

### Target memory and transfers

| Module | Responsibility | Example importer |
| --- | --- | --- |
| [kvcache_batching](kvcache_batching.py) | Per-session target state and padded execution | [engine.py](../src/engine.py), [batched_draft.py](../src/batched_draft.py) |
| [kvcache_varlen](kvcache_varlen.py) | Variable-length execution without padded tokens | [engine.py](../src/engine.py), [batched_draft.py](../src/batched_draft.py) |
| [paged_kv](paged_kv.py) | Page allocation and admission budgeting | [engine.py](../src/engine.py), [cache_transfer.py](../src/cache_transfer.py) |
| [cache_offload_policy](cache_offload_policy.py) | Offload eligibility | [engine.py](../src/engine.py) |
| [cache_residency](cache_residency.py) | Session ownership and residency transitions | [engine.py](../src/engine.py), [minimal_prefetch.py](../src/minimal_prefetch.py) |
| [cache_protocol](cache_protocol.py) | Transfer records and storage ownership | [engine.py](../src/engine.py), [cache_transfer.py](../src/cache_transfer.py) |
| [cache_devices](cache_devices.py) | Multi-device KV copy coordination | [runtime.py](../src/runtime.py), [cache_transfer.py](../src/cache_transfer.py) |
| [cache_views](cache_views.py) | DynamicCache metadata over existing storage | [engine.py](../src/engine.py), [cache_devices.py](../src/cache_devices.py) |
| [cache_transfer](cache_transfer.py) | Transfer tickets, staging buffers and overlap | [engine.py](../src/engine.py), [cuda_tp_service.py](../src/cuda_tp_service.py) |
| [minimal_prefetch](minimal_prefetch.py) | One-step H1 prefetch and CUDA copies | [engine.py](../src/engine.py), [cuda_tp_service.py](../src/cuda_tp_service.py) |
| [prefetch_driven](prefetch_driven.py) | Recheck a frozen plan against live work | [engine.py](../src/engine.py), [test_specedge_scheduler_integration.py](../tests/test_specedge_scheduler_integration.py) |

### Runtime and model backends

| Module | Responsibility | Example importer |
| --- | --- | --- |
| [util](util.py) | Shared arguments, model paths and sampling utilities | [edge.py](../edge/edge.py), [engine.py](../src/engine.py) |
| [runtime](runtime.py) | Device, synchronization, thread and dtype helpers | [edge.py](../edge/edge.py), [engine.py](../src/engine.py) |
| [attention_backend](attention_backend.py) | Attention implementation selection | [util.py](../src/util.py), [engine.py](../src/engine.py) |
| [target_compile](target_compile.py) | Optional target compilation | [engine.py](../src/engine.py) |
| [gpu_device_mapping](gpu_device_mapping.py) | Physical and visible GPU IDs | [engine.py](../src/engine.py), [tp_runtime.py](../src/tp_runtime.py) |
| [cuda_tp_service](cuda_tp_service.py) | CUDA tensor-parallel service | [engine.py](../src/engine.py), [cuda_tp_cpu_entry.py](../tests/cuda_tp_cpu_entry.py) |
| [npu_tensor_parallel](npu_tensor_parallel.py) | Ascend parallel execution and communication | [engine.py](../src/engine.py), [test_npu_runtime.py](../tests/test_npu_runtime.py) |
| [tp_runtime](tp_runtime.py) | Shared tensor-parallel runtime | [engine.py](../src/engine.py), [cloud_service.py](../cloud/cloud_service.py) |
| [qwen3_tp_weights](qwen3_tp_weights.py) | Qwen3 weight partitioning | [npu_tensor_parallel.py](../src/npu_tensor_parallel.py), [tp.py](../baselines/specedge/integration/tp.py) |
| [mindie_client](mindie_client.py) | Optional MindIE client. Unused in the reported experiments. | [edge.py](../edge/edge.py) |
| [vllm_ar](vllm_ar.py) | Optional vLLM client and telemetry. Unused in the reported experiments. | [edge.py](../edge/edge.py), [test_experiment_startup.py](../tests/test_experiment_startup.py) |

### Workloads and measurement

| Module | Responsibility | Example importer |
| --- | --- | --- |
| [arrival](arrival.py) | Arrival offsets and replica identities | [edge.py](../edge/edge.py), [evaluation.py](../src/evaluation.py) |
| [benchmark_prompts](benchmark_prompts.py) | Prompt construction | [edge.py](../edge/edge.py), [client.py](../baselines/specedge/integration/client.py) |
| [evaluation](evaluation.py) | Canonical workload records | [edge.py](../edge/edge.py), [eval_suite.py](../scripts/eval_suite.py) |
| [experiment_datasets](experiment_datasets.py) | Dataset placement across workers | [edge.py](../edge/edge.py), [evaluation.py](../src/evaluation.py) |
| [experiment_devices](experiment_devices.py) | Node 4 CPU and NPU placement | [edge.py](../edge/edge.py), [final_campaign.py](../scripts/zjh_ab/final_campaign.py) |
| [experiment_gamma](experiment_gamma.py) | Draft depth by worker | [edge.py](../edge/edge.py), [final_campaign.py](../scripts/zjh_ab/final_campaign.py) |
| [experiment_methods](experiment_methods.py) | Method names and aliases | [edge.py](../edge/edge.py), [engine.py](../src/engine.py) |
| [metrics](metrics.py) | Request latency helpers | [edge.py](../edge/edge.py), [eval_suite.py](../scripts/eval_suite.py) |
| [common_metrics](common_metrics.py) | Shared comparison schema | [edge.py](../edge/edge.py), [engine.py](../src/engine.py) |
| [final_metrics](final_metrics.py) | Campaign measurement gate and CSV output | [edge.py](../edge/edge.py), [final_report.py](../scripts/zjh_ab/final_report.py) |
| [run_artifacts](run_artifacts.py) | Run files and sample identity checks | [engine.py](../src/engine.py), [parity.py](../src/parity.py) |
| [parity](parity.py) | Token-level comparison reports | [eval_suite.py](../scripts/eval_suite.py) |
| [energy_meter](energy_meter.py) | Energy accounting | [engine.py](../src/engine.py) |
| [gpu_energy](gpu_energy.py) | GPU energy and NPU telemetry | [energy_meter.py](../src/energy_meter.py), [power_monitor.py](../src/power_monitor.py) |
| [power_monitor](power_monitor.py) | Resource sampling and summaries | [serve.sh](../scripts/zjh_ab/serve.sh) via python -m |
