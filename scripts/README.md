# Environment and tools

## Ascend 910B target

Start in the repository root on the target host. Load the CANN environment for
that machine and activate its matching Python environment. The driver, CANN,
torch and torch_npu form a host-specific stack. The repository does not pin
a verified 910B release combination. Record the host versions with each run.

```bash
npu-smi info
python3 -m pip show torch torch-npu
bash install.sh npu
python3 -m pip freeze > runtime-requirements.txt
```

[install.sh](../install.sh) defaults to npu. It checks device visibility before
installing [shared packages](../requirements.clean.txt), constrains torch to
the installed version and imports both services. It checks the symbol
`torch_npu.npu_fused_infer_attention_score` for the default fused path.
This check does not execute a model. Set TARGET_ATTENTION_BACKEND to
`sdpa_per_sequence` to check the alternate attention path.

Use BF16 or FP16 with `npu_fused_varlen`. For two cards, the default HCCL
path uses torchrun with one rank per card. TARGET_TP_GPUS lists physical
cards, while the first visible device is npu:0. With two free cards, run
the small Qwen3 comparison below. Use a fresh output path.

```bash
python3 scripts/zjh_ab/check_cuda_tp.py --backend npu --gpus 0,1 \
  --waves 1 --output /tmp/fastsd-hccl-check
```

For a controller on the 910B host set N4_PY to the absolute path of a Python
interpreter or wrapper that loads the vendor environment. The default
run_npu_python.sh is site-specific and is absent from a fresh checkout.
See the [campaign guide](zjh_ab/GUIDE.md) before running across hosts.

## Other environments

- For a fresh CPU worker or local tests, use `bash install.sh cpu` in a virtual
  environment. This selects the PyTorch 2.6.0 CPU build used by [CI](../.github/workflows/tests.yml).
- For a preconfigured worker, including CUDA, use `bash install.sh existing`.
  Set PYTHON to the desired interpreter if python3 points elsewhere.

## Optional components

- For report figures, run `python -m pip install matplotlib`.
- NVIDIA energy counters require `nvidia-ml-py` and a driver exposing NVML.
  CUDA FlashAttention paths also require a compatible build of `flash-attn`.
- Ascend hosts need matching CANN, torch and torch_npu installations. Load the
  vendor environment first. TorchAir is needed only for its compilation path.
- GPTQ loading and the earlier single/multi-draft benchmarks import `auto_gptq`.

  The older HumanEval script imports `ipdb`. Keep these in a separate benchmark
  environment if their pins conflict with the serving stack.
- Use the [baseline guide](../baselines/README.md) for external services and SpecEdge.

## Choose an entry point

| Goal | Tool |
| --- | --- |
| Plan and run distributed experiments | [Campaign guide](zjh_ab/GUIDE.md) |
| Prepare canonical workloads and compare outputs | [eval_suite.py](eval_suite.py) |
| Generate evaluation combinations | [make_evaluation_matrix.py](make_evaluation_matrix.py) |
| Inspect CPU capacity before launch | [preflight_cpu.py](preflight_cpu.py) |
| Sample GPU power independently | [monitor_gpu_power.py](monitor_gpu_power.py) |
| Launch a FastSD variant with a supplied config | [run_specedge_scheduler.py](run_specedge_scheduler.py) |
| Run CPU regressions and compile local helpers | [run_tests.py](run_tests.py) |

The evaluation suite takes an external configuration. Older examples referencing
a local configs/evaluation directory require those configuration files separately.
