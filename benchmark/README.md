# Local evaluation

Use these programs for model-level comparisons. For shared cloud admission,
network timing and multi-host workloads use the [campaign launcher](../scripts/zjh_ab/GUIDE.md).

| Question | Entry point |
| --- | --- |
| How does a decoding method handle a canonical workload? | [eval_unified.py](eval_unified.py) |
| What does target-only generation cost? | [eval_target_only.py](eval_target_only.py) |
| How much work can draft workers handle? | [eval_draft_pool.py](eval_draft_pool.py) |
| How did earlier experiments spawn model processes? | [eval_SingleDraft.py](eval_SingleDraft.py), [eval_MultiDraft.py](eval_MultiDraft.py) |

The older dataset-specific scripts have their own device settings and
[optional imports](../scripts/README.md). Check those settings before running
them. MultiDraftEval inherits Decoding from [engine.py](../src/engine.py).

The local target-only benchmark measures generation in isolation. For the
[AR serving baseline](../baselines/README.md), follow the cloud worker's
continuous batching loop.

[workbench/preview-ec6b7e63](workbench/preview-ec6b7e63/) contains a separate
deployment snapshot with shell launchers, a relay and hardware probes. Its
launchers assume specific host paths and a staged source directory.
