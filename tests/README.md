# Regression checks

From the repository root with the [runtime installed](../scripts/README.md),
run a focused suite or discover all local tests.

```bash
python3 -m unittest discover -s tests -p 'test_npu_runtime.py'
python3 -m unittest discover -s tests -p 'test_predicted_pool.py'
OMP_NUM_THREADS=1 python3 -m unittest discover -s tests
```

| Area | Start here |
| --- | --- |
| Ascend device mapping, attention and telemetry | [NPU runtime](test_npu_runtime.py) |
| Prediction, admission and executor coordination | [Pools](test_predicted_pool.py), [scheduler](test_fastsd_scheduler.py), [runtime](test_scheduler_runtime.py) |
| KV eviction and cache correctness | [Victims](test_kv_victim_experiments.py), [varlen](test_resident_varlen.py) |
| Proposal validation and rollback | [Sampling](test_speculative_sampling.py), [fused validation](test_validate_fused.py), [draft batching](test_batched_draft.py) |
| HTTP payloads | [Request validation](test_request_validation.py) |
| Workload and deployment plans | [Campaign](test_final_campaign.py), [HumanEval](test_humaneval_runall.py), [arrival](test_runall_arrival.py) |
| Scheduling baseline | [Policy](test_specedge_scheduler.py), [integration](test_specedge_scheduler_integration.py) |

The offline NPU tests use mocks. Validate real cards separately with the
[hardware check](../scripts/README.md). The HumanEval service tests stage
the public environment template in a temporary directory. They do not need
a local params.env. Arrival tests that assert per-node counts select shard mode.

For the CPU checks used by CI, see
[run_tests.py](../scripts/run_tests.py) and the [workflow](../.github/workflows/tests.yml).
A developer checkout may contain additional ignored tests discovered by unittest.
