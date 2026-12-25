# FastSD

FastSD studies **speculative decoding across edge devices and a shared cloud server**.
Each edge worker runs a small draft model. The server verifies proposals from many
workers with a larger target model. Each worker keeps the accepted prefix, appends
the server's token and continues from that state.

The server faces two scheduling problems. Drafts arrive at different times, and
the key/value (KV) cache for a returning session may have moved to host memory.
FastSD predicts which sessions will run next so it can start restoring their KV
while the accelerator is still processing the current batch.

## Follow a request

1. An [edge worker](edge/README.md) opens a session and drafts candidate tokens.
   In fused mode the first proposal carries the prompt.
2. The [cloud service](cloud/README.md) validates the RPC and routes it to a target
   worker. Separate sessions can make progress concurrently.
3. [Predicted pools](src/predicted_pool.py) track prefill and verification work.
   At each forward boundary the scheduler can combine ready work from both pools
   within shared batch, token and KV limits.
4. The [target loop](src/README.md) runs the batch, applies verification outcomes
   and returns results. The edge rolls back any rejected suffix.

For a guided code review, start with the [engine function index](src/README.md#target-loop).
For experiment design, start with the [five FastSD variants](scripts/zjh_ab/GUIDE.md).

## Repository guide

| Directory | What to look for |
| --- | --- |
| [src](src/README.md) | Decoding, admission, KV residency, hardware backends and metrics |
| [edge](edge/README.md) | Draft workers, transport and OpenAI-compatible serving |
| [cloud](cloud/README.md) | HTTP routes, session ownership and worker queues |
| [scripts](scripts/README.md) | Launchers, evaluation tools and resource monitoring |
| [scripts/zjh_ab](scripts/zjh_ab/GUIDE.md) | Distributed runs, ablations and reporting |
| [benchmark](benchmark/README.md) | Local model evaluation and earlier hardware experiments |
| [data](data/README.md) | Input schemas, dataset sizes and workload preparation |
| [baselines](baselines/README.md) | Our SpecEdge scheduler reproduction and optional adapters |
| [tests](tests/README.md) | CPU regression tests and hardware-specific checks |
| [docs](docs/fastsd_final_experiments.md) | Detailed campaign configuration and metric definitions |

[diagnostic_trace.py](diagnostic_trace.py) is a shared runtime dependency.
Keep it at the repository root when copying the server or client to a new host.

## Getting started on Ascend 910B

The primary experiment setup runs the target on Ascend 910B and distributes
draft workers across edge hosts. Run these commands from the repository root.
Preview a plan without SSH, model loading or an accelerator.

```bash
bash scripts/zjh_ab/runall_five.sh --controller-node npu --suite final \
  --method fastsd --target-attention-backend npu_fused_varlen --plan
```

On the 910B host, load CANN and activate the Python environment that already
contains the matching PyTorch and torch_npu builds. Then install the shared
dependencies and check the fused attention entry point.

```bash
bash install.sh npu
```

The [environment guide](scripts/README.md) covers device visibility, tensor
parallelism and CPU workers. For a CPU-only check, use a fresh virtual
environment and run the pool tests.

```bash
bash install.sh cpu
python3 -m unittest discover -s tests -p 'test_predicted_pool.py'
```

For a distributed run, prepare the host configuration, compatible model weights
and local environment file described in the [deployment guide](scripts/zjh_ab/GUIDE.md).
The checkout does not include model weights or machine-specific settings.

## Comparing runs

Keep the arrival trace, model pair, decoding parameters, device placement and KV
budget fixed when comparing methods. Inspect failed and missing requests alongside
throughput. A run with fewer completed requests can appear faster if slow requests
are omitted. The [experiment protocol](docs/fastsd_final_experiments.md) explains
the latency windows, goodput thresholds and report files.

## License

FastSD code is released under the [MIT License](LICENSE). Third-party code,
datasets and model weights remain subject to their own terms.

## Contact and reproducibility

Email [zhaangjunhao@gmail.com](mailto:zhaangjunhao@gmail.com) for research
questions. The address starts with **zhaang**, with **two consecutive letters “a”**.

Use [GitHub Issues](https://github.com/ymdxe/fastsd/issues) for bug reports.
Include the commit, hardware, method and a sanitized launch command.
When referencing an experiment, record the exact revision and workload configuration.
