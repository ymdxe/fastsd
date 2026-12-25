# Cloud target service

[cloud_service.py](cloud_service.py) owns the HTTP routes. Start reading at
`main`, then `CloudTargetWorker` and the [target loop](../src/README.md#target-loop).
The HTTP process sends work to the model process over a queue. A response key
connects each result to its waiting HTTP request. The session ID identifies
persistent model state across several such requests.

| Route | When to inspect it |
| --- | --- |
| GET /health, /clock/sync | Check service state and estimate clock offsets |
| POST /session/init | Allocate a session before sending proposals |
| POST /validate | Verify a chain, including prompt handling on the first call |
| POST /prefill, /verify | Follow the separate RPC implementation |
| POST /prefill/arrival, /prefill/timing, /prefill/cancel | Trace arrival bookkeeping, delayed timing and cancellation |
| POST /draft-work/claim | Inspect draft work assignment |
| POST /generate, /generate/stream | Follow target generation requests |
| POST /session/release | Retire a session and reclaim its state |

For a stalled request, check whether it passed
[validation](../src/request_validation.py), entered the worker queue and produced
a response for the same key. A release can arrive while a forward still owns KV.
[SessionLifecycle](../src/session_lifecycle.py) coordinates deferred cleanup.

The [launcher](../scripts/zjh_ab/serve.sh) configures the target process.
Keep the repository root on PYTHONPATH for shared imports.
