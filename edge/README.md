# Edge draft workers

[edge.py](edge.py) separates HTTP communication (`EdgeClient`) from model and
worker management (`EdgeRunner`). [openai_service.py](openai_service.py) exposes
the draft workers through an OpenAI-compatible API.

1. Follow `run_draft_process_http` into `_run_draft_process_http_impl` for the
   per-worker flow. For a shared draft engine start at `run_draft_engine_process`
   and [batched_draft.py](../src/batched_draft.py).
2. The worker tokenizes the prompt and maintains a local draft cache.
   The configured gamma controls proposal depth. In fused mode the first
   validation carries the prompt. The separate path sends prefill independently.
3. In `EdgeClient`, follow `validate_chain` to the [cloud route](../cloud/README.md).
   Rejection sampling requires the draft probabilities for each proposed token.
4. After verification, keep the accepted prefix and reconcile the cached suffix
   with the returned token. Proactive drafting may compute ahead while the RPC
   is outstanding. Only work consistent with the confirmed prefix can be reused.

For mismatched tokens, inspect the prefix length, bridge token and proposal
positions together. For latency, separate local draft time from RPC time and
server queueing. [client.sh](../scripts/zjh_ab/client.sh) sets up the worker
environment and import path.
