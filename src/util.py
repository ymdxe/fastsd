import os
import random
import argparse
import json
import math
import torch
import torch.nn.functional as F
import numpy as np

from .attention_backend import BACKENDS

def seed_everything(seed: int):
    "set all random seed for reproducible results."
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

def model_zoo(args):
    # Names used by the final four-condition campaign.  Values are local path
    # conventions only; the runner never downloads or resolves a Hub id.
    model_aliases = {
        "qwen3-8b": "Qwen3-8B",
        "qwen3-32b": "Qwen3-32B",
        "qwen3-0.6b": "Qwen3-0.6B",
        "qwen3-0.6b-base": "Qwen3-0.6B-Base",
        "qwen3-1.7b": "Qwen3-1.7B",
        "qwen3-1.7b-base": "Qwen3-1.7B-Base",
        "qwen3-1.7b-fp8": "Qwen3-1.7B-FP8",
        "llama-2-7b": "Llama-2-7B",
        "tinyllama-1.1b-chat-v1.0": "TinyLlama-1.1B-Chat-v1.0-GPTQ",
        "tinyllama-1.1b-python-v0.1": "TinyLlama-1.1B-Python-v0.1",
        "tinyllama-1.1b-1t-openorca": "TinyLlama-1.1B-1T-OpenOrca",
        "deepseek-coder-6.7b": "DeepSeek-Coder-6.7B",
        "deepseek-coder-1.3b-base": "DeepSeek-Coder-1.3B-Base",
        "deepseek-coder-1.3b-instruct": "DeepSeek-Coder-1.3B-Instruct",
    }
    # Keep the historical lower-case spellings as aliases too.
    for key, folder in list(model_aliases.items()):
        model_aliases.setdefault(folder.lower(), folder)
    vocab_size = {
        "codellama-7b": 32000,
        "codellama-34b": 32000,
        "codellama-70b": 32000,
        "tinyllama-1.1b-chat-v1.0": 32000,
        "tinyllama-1.1b-python-v0.1": 32000,
        "tinyllama-1.1b-1t-openorca": 32000,
        "TinyLlama-1.1B-Chat-v1.0-GPTQ": 32000,
        "llama-2-7b": 32000,
        "llama-2-70b": 32000,
        # "deepseek-1.3b": 32256,
        # "deepseek-6.7b": 32256,
        "deepseek-1.3b": 32256,
        "deepseek-coder-1.3b-base-GGUF": 32256,
        "deepseek-coder-6.7b": 32256,
        "deepseek-coder-1.3b-base": 32256,
        "deepseek-coder-1.3b-instruct": 32256,
        "deepseek-6.7b": 32256,
        "deepseek-33b": 32256,
        "qwen3-0.6b": 151936,
        "qwen3-0.6b-base": 151936,
        "qwen3-8b": 151936,
        "qwen3-32b": 151936,
        "qwen3-1.7b": 151936,
        "qwen3-1.7b-base": 151936,
        "qwen3-1.7b-fp8": 151936,
        "qwen2.5-0.5b": 151936,
        "qwen2.5-7b": 151936,
    }
    
    zoo = {
        "codellama-7b": "{REPLACE THIS WITH THE MODEL PATH IN YOUR ENVIRONMENT}",
        "codellama-34b": "{REPLACE THIS WITH THE MODEL PATH IN YOUR ENVIRONMENT}",
        "codellama-70b": "{REPLACE THIS WITH THE MODEL PATH IN YOUR ENVIRONMENT}",
        "TinyLlama-1.1B-Chat-v1.0-GPTQ": "../models/tinyllama-1.1b",
        "llama-2-7b": "../models/llama2-7b",
        "llama-2-70b": "{REPLACE THIS WITH THE MODEL PATH IN YOUR ENVIRONMENT}",
        # "deepseek-1.3b": "{REPLACE THIS WITH THE MODEL PATH IN YOUR ENVIRONMENT}",
        "deepseek-6.7b": "../models/deepseek-coder-6.7b",
        # "deepseek-6.7b": "/home/jianhongbai/gyq/FastSD/deepseek-1.3b",
        # "deepseek-33b": "{REPLACE THIS WITH THE MODEL PATH IN YOUR ENVIRONMENT}",
        "deepseek-1.3b": "../models/deepseek-coder-1.3b",
        "deepseek-coder-1.3b-base-GGUF": "/home/jianhongbai/gyq/FastSD/deepseek-coder-1.3b-base-GGUF",
        "deepseek-33b": "deepseek-ai/deepseek-coder-33b-base",
        "qwen3-0.6b": "../models/qwen3_0.6b",
        "qwen3-0.6b-base": "../models/qwen3_0.6b_base",
        "qwen3-8b": "../models/qwen3_8b",
        "qwen3-32b": "../models/qwen3_32b",
        "qwen3-1.7b": "../models/qwen3_1.7b",
        "qwen3-1.7b-base": "../models/qwen3_1.7b_base",
        "qwen3-1.7b-fp8": "../models/qwen3_1.7b_fp8",
        "llama-2-7b": "../models/llama2-7b",
        "tinyllama-1.1b-chat-v1.0": "../models/tinyllama-1.1b-chat-v1.0",
        "tinyllama-1.1b-python-v0.1": "../models/tinyllama-1.1b-python-v0.1",
        "tinyllama-1.1b-1t-openorca": "../models/tinyllama-1.1b-1t-openorca",
        "deepseek-coder-6.7b": "../models/deepseek-coder-6.7b",
        "deepseek-coder-1.3b-base": "../models/deepseek-coder-1.3b-base",
        "deepseek-coder-1.3b-instruct": "../models/deepseek-coder-1.3b-instruct",
        "qwen2.5-0.5b": "../models/qwen2.5-0.5b",
        "qwen2.5-7b": "../models/qwen2.5-7b",
    }
    for alias, folder in model_aliases.items():
        if alias not in zoo:
            # Prefer the historical path when it exists in the table; otherwise
            # expose a predictable local directory name for this alias.
            source_key = next((key for key, value in model_aliases.items() if value == folder and key in zoo), None)
            zoo[alias] = zoo.get(source_key, os.path.join("../models", folder))

    draft_name = str(args.draft_model).lower()
    target_name = str(args.target_model).lower()
    if draft_name in model_aliases:
        args.draft_model = zoo.get(draft_name, os.path.join("../models", model_aliases[draft_name]))
    if target_name in model_aliases:
        args.target_model = zoo.get(target_name, os.path.join("../models", model_aliases[target_name]))

    if draft_name in vocab_size:
        args.vocab_size = vocab_size[draft_name]
    else:
        args.vocab_size = 32000

    # Preserve exact historical keys and permit case-insensitive names.
    if args.draft_model in zoo:
        args.draft_model = zoo[args.draft_model]
    if args.target_model in zoo:
        args.target_model = zoo[args.target_model]

    # Absolute/local model paths are common in cloud-edge deployments.  Infer
    # the vocabulary size from the checkpoint config instead of falling back to
    # the historical Llama default of 32000.
    config_path = os.path.join(args.draft_model, "config.json")
    if os.path.isfile(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                config_vocab_size = json.load(f).get("vocab_size")
            if config_vocab_size is not None:
                args.vocab_size = int(config_vocab_size)
        except (OSError, ValueError, TypeError):
            pass

def parse_arguments(*, target_tokenizer_only=False):
    """Specified arguments for running scripts."""
    parser = argparse.ArgumentParser(description='args for this file')

    # parser.add_argument('--dataset', type=str, default="humaneval")
    # parser.add_argument('--dataset', type=str, default="gsm8k")
    parser.add_argument('--dataset', type=str, default="mt_bench")

    # gsm8k data path
    # parser.add_argument('--data_path', type=str, default="/home/jianhongbai/gyq/FastSD/ParallelSpeculativeDecoding-main/data/gsm8k.jsonl")
    # humaneval data path
    parser.add_argument('--data_path', type=str, default="./data")
    parser.add_argument(
        '--dataset_file',
        type=str,
        default=None,
        help='canonical evaluation JSONL generated by scripts/eval_suite.py',
    )
    parser.add_argument(
        '--mt_bench_turns', type=int,
        default=int(os.environ.get('MT_BENCH_TURNS', '1')),
        choices=[1, 2],
        help='MT-Bench turns per sample: 1 (80) or 2 (160)',
    )
    parser.add_argument('--workload_hash', type=str, default=None)
    # mt_bench data path
    # parser.add_argument('--data_path', type=str, default="/home/jianhongbai/gyq/FastSD/ParallelSpeculativeDecoding-main/data/mt_bench.jsonl")

    # parser.add_argument('--draft_model', type=str, default="deepseek-1.3b")
    # parser.add_argument('--target_model', type=str, default="deepseek-6.7b")
    parser.add_argument('--draft_model', type=str, default="TinyLlama-1.1B-Chat-v1.0-GPTQ")
    parser.add_argument('--target_model', type=str, default="llama-2-7b")
    
    parser.add_argument('--exp_name', '-e', type=str, default="test", help='folder name for storing results.')
    parser.add_argument('--eval_mode', type=str, default="sd", choices=["small", "large", "sd", "para_sd", "para_sd_wo_1", "para_sd_wo_2"], help='eval mode.')
    parser.add_argument('--num_samples_per_task', '-n', type=int, default=1, help='num_samples for a task (prompt) in humaneval dataset.')
    parser.add_argument('--seed', '-s', type=int, default=1234, help='set a random seed, which can makes the result reproducible')
    parser.add_argument('--max_tokens', type=int, default=400, help='max token number generated.')
    parser.add_argument(
        '--warmup_requests',
        type=int,
        default=0,
        help='completed warmup requests per process; excluded from measured JSONL',
    )
    parser.add_argument('--temp', type=float, default=0, help='temperature for generating new tokens.')
    parser.add_argument('--top_k', type=int, default=0, help='top_k for ungreedy sampling strategy.')
    parser.add_argument('--top_p', type=float, default=0.95, help='top_p for ungreedy sampling strategy.')
    parser.add_argument(
        '--verify_method',
        type=str,
        default='rejection',
        choices=['greedy', 'rejection'],
        help='speculative verification rule; rejection preserves target sampling distribution',
    )
    parser.add_argument('--validate_chain', action='store_true',
                        help='single-chain /validate: prompt, bridge and drafts')
    parser.add_argument('--validate_batch_wait_ms', type=float, default=24.0,
                        help='FastSD-Validate oldest-ready wait cap in ms (0 disables)')
    parser.add_argument('--validate_min_batch_size', type=int, default=8,
                        help='FastSD-Validate wait target, capped by batch_size (1 disables)')
    parser.add_argument(
        '--draft_top_k',
        type=int,
        default=64,
        help='complete sparse support used by the rejection-mode draft distribution',
    )
    parser.add_argument('--gamma', type=int, help='draft depth (default 6, or 4 for specedge and Validate)')
    parser.add_argument('--draft_device', type=str, default='cuda:1')
    parser.add_argument('--target_device', type=str, default='cuda:0')
    parser.add_argument(
        '--target_tp_size', type=int,
        default=int(os.environ.get('TARGET_TP_SIZE', '1')),
        help='explicit target tensor-parallel world size; 1 keeps the single-GPU path',
    )
    parser.add_argument(
        '--target_tp_gpus', type=str,
        default=os.environ.get('TARGET_TP_GPUS', ''),
        help='comma-separated CUDA ordinals reserved by target TP, for example 0,1',
    )
    parser.add_argument(
        '--draft_dtype',
        type=str,
        default='auto',
        choices=['auto', 'float32', 'float16', 'bfloat16', 'fp32', 'fp16', 'bf16'],
        help='draft dtype; auto resolves to float32 on CPU and bfloat16 on CUDA',
    )
    parser.add_argument(
        '--target_dtype',
        type=str,
        default='bfloat16',
        choices=['float32', 'float16', 'bfloat16', 'fp32', 'fp16', 'bf16'],
        help='target dtype; the cloud target defaults to bfloat16',
    )
    parser.add_argument(
        '--edge_use_cpu',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='run the stateful EdgeClient draft loop on CPU',
    )
    parser.add_argument(
        '--overlap_prefill_first_draft',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='overlap cloud Prefill with the first local Draft on the Edge',
    )
    parser.add_argument(
        '--enable_latency_priority',
        action=argparse.BooleanOptionalAction,
        default=None,
        help='enable FastSD timing-ready protocol and latency-aware priority scoring',
    )
    parser.add_argument(
        '--timing_max_clock_uncertainty_ms',
        type=float,
        default=10.0,
        help='reject timing-aware runs when NTP-style clock uncertainty exceeds this value; <=0 disables the gate',
    )
    parser.add_argument(
        '--edge_threads',
        type=int,
        help='CPU threads per engine; default divides the PyTorch thread budget between CPU engines',
    )
    parser.add_argument(
        '--edge_batch_size',
        type=int,
        help='shared draft micro-batch size (CPU: 16); 1 selects a legacy worker per slot',
    )
    parser.add_argument(
        '--edge_batch_wait_ms',
        type=float,
        help='maximum coalescing delay in ms (CPU: 0, accelerator: 5)',
    )
    parser.add_argument(
        '--edge_batch_workers',
        type=int,
        default=0,
        help='number of shared edge draft engine processes when --edge_batch_size > 1 (0 uses 1)',
    )
    parser.add_argument(
        '--edge_batch_token_budget',
        type=int,
        default=2048,
        help='maximum total residual tokens per batched edge draft forward',
    )
    parser.add_argument(
        '--edge_max_inflight_per_slot',
        type=int,
        help='hard per-slot request limit (batched CPU: 4); lanes beyond two refill Verify stalls',
    )
    parser.add_argument(
        '--edge_pin_numa',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='pin each shared CPU edge draft engine process to a local NUMA node before loading weights (Linux only)',
    )
    parser.add_argument(
        '--stop_policy',
        type=str,
        default='dataset',
        choices=['dataset', 'eos'],
        help='dataset uses legacy benchmark stop markers; eos uses one shared cross-method policy',
    )
    parser.add_argument("--num_drafts", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--token_budget", type=int, default=512)
    # Accept launch commands generated by earlier workbench versions.
    parser.add_argument("--min_prefill_chunk_tokens", type=int, help=argparse.SUPPRESS)
    parser.add_argument(
        "--prefill_chunk_quantum",
        type=int,
        default=128,
        help="maximum prompt tokens per native AR iteration",
    )
    parser.add_argument(
        "--max_tasks_per_draft",
        type=int,
        default=10,
        help="max number of tasks each draft process will execute; <= 0 runs its full shard",
    )
    parser.add_argument(
        "--arrival_distribution",
        type=str,
        default="immediate",
        choices=["immediate", "poisson", "staggered_rr", "staggered_poisson"],
        help="dataset request arrival process at the edge",
    )
    parser.add_argument(
        "--arrival_rate",
        type=float,
        default=1.0,
        help="aggregate arrival rate in requests/second across all draft workers",
    )
    parser.add_argument(
        "--arrival_seed",
        type=int,
        default=1234,
        help="seed for the global arrival timeline",
    )
    parser.add_argument(
        "--arrival_min_gap_s",
        type=float,
        default=0.0,
        help="minimum global gap in seconds between consecutive paced arrivals",
    )
    parser.add_argument(
        "--arrival_min_gap_ratio",
        type=float,
        default=None,
        help="minimum global gap as a fraction of 1/arrival_rate (default depends on paced mode)",
    )
    parser.add_argument(
        "--arrival_jitter_ratio",
        type=float,
        default=0.0,
        help="bounded uniform jitter fraction in [0, 0.25] for staggered_rr arrivals",
    )
    parser.add_argument(
        "--measure_energy",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="enable cloud-side GPU energy measurement service",
    )
    parser.add_argument(
        "--energy_api_host",
        type=str,
        default="127.0.0.1",
        help="FastAPI host for energy control endpoints",
    )
    parser.add_argument(
        "--energy_api_port",
        type=int,
        default=18080,
        help="FastAPI port for energy control endpoints",
    )
    parser.add_argument(
        "--energy_sample_interval_ms",
        type=int,
        default=50,
        help="power sampling interval in milliseconds",
    )
    parser.add_argument(
        "--energy_api_timeout_s",
        type=float,
        default=3.0,
        help="HTTP timeout for energy control requests",
    )
    parser.add_argument(
        "--server_sched_mode",
        type=str,
        default="fastsd",
        choices=["fastsd", "prefetch_driven", "standard_sd", "pipeline", "vanilla", "specedge"],
        help="cloud scheduler: FastSD, prefetch-driven FastSD, standard SD, singleton FCFS, or SpecEdge",
    )
    parser.add_argument("--specedge_max_context", type=int,
                        help="enable single-chain SpecEdge drafting on the standard SD runtime with this context limit")
    parser.add_argument(
        "--target_attention_backend",
        default="sdpa_per_sequence",
        choices=BACKENDS,
        help="target attention kernel (packed: flash-attn 2.8.3 on CUDA or torch_npu fused attention on Ascend)",
    )
    parser.add_argument(
        "--target_compile",
        default="eager",
        choices=["eager", "torchair", "inductor"],
        help="compile the varlen decoder MLP with TorchAir (Ascend) or Inductor (CUDA)",
    )
    parser.add_argument(
        "--kv_batch_mode",
        type=str,
        default="varlen",
        choices=["varlen", "padded"],
        help="cloud KV batch forward: varlen uses padding-free batching; padded keeps the legacy pad-to-max path",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default="custom",
        choices=["custom", "vanilla", "proactive_only", "pipeline_only", "both"],
        help="ablation profile shortcut for vanilla/proactive/pipeline combinations",
    )
    parser.add_argument(
        "--enable_proactive_draft",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable proactive drafting while waiting verify response",
    )
    parser.add_argument(
        "--enable_pipeline",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable pipeline protocol (tail-only verify + gamma feedback)",
    )
    parser.add_argument(
        "--pipeline_gamma_adapt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable server-side gamma suggestion in pipeline mode",
    )
    parser.add_argument(
        "--pipeline_gamma_min",
        type=int,
        default=1,
        help="min gamma allowed by pipeline adaptation",
    )
    parser.add_argument(
        "--pipeline_gamma_max",
        type=int,
        default=16,
        help="max gamma allowed by pipeline adaptation",
    )
    parser.add_argument(
        "--pipeline_gamma_step",
        type=int,
        default=2,
        help="maximum gamma change per round during pipeline adaptation",
    )
    parser.add_argument(
        "--pipeline_ema_alpha",
        type=float,
        default=0.2,
        help="EMA factor for pipeline timing estimators",
    )
    parser.add_argument(
        "--debug_pipeline",
        action="store_true",
        help="print pipeline-mode adaptation diagnostics on edge/cloud",
    )
    parser.add_argument(
        "--debug_verify_tokens",
        action="store_true",
        help="print draft/target token comparison during verify stage",
    )
    parser.add_argument(
        "--debug_max_print_steps",
        type=int,
        default=8,
        help="max token comparison steps to print per verify request",
    )
    parser.add_argument("--session_idle_timeout", type=float, default=0.0,
                        help="release inactive sessions after this many seconds; 0 disables expiry")
    parser.add_argument("--ahead_max_tokens", type=int,
                        help="cap including bridge (FastSD-Validate: 0/omitted follows gamma+1; otherwise 4)")
    parser.add_argument("--ahead_beta", type=float, default=0.2,
                        help="FastSD-Validate cost weight for unused work hidden by the RPC")
    parser.add_argument("--kv_headroom_mb", type=float, default=512.0,
                        help="free CUDA memory reserve for prefetch and pressure diagnostics; "
                             "emergency KV eviction uses a separate fixed 256 MiB threshold")
    parser.add_argument("--async_kv_transfer", action=argparse.BooleanOptionalAction, default=True,
                        help="use event-fenced CUDA copies and pinned CPU buffers")
    parser.add_argument("--pinned_pool_mb", type=int, default=128,
                        help="maximum retained reusable pinned CPU memory in MiB")
    parser.add_argument("--scheduler_policy", choices=("legacy", "fifo", "rr", "fcfs", "progress"), default="legacy",
                        help="legacy: full WRR/softfill; fifo: joint queue/scheduling ablation; "
                             "rr: equal six-queue RR without WRR/softfill; fcfs/progress: diagnostic policies")
    parser.add_argument("--batch_planner", choices=("standard_sd_fifo",),
                        help="use Standard SD's FIFO batch admission for FastSD execution and lookahead")
    parser.add_argument("--scheduler_max_wait_s", type=float, default=1.0)
    parser.add_argument("--predicted_pool", "--predicted-pool", action="store_true",
                        help="FastSD continuous batching from per-phase pools with frozen priority scores")
    parser.add_argument("--freeze_prefetch_batch", action="store_true",
                        help="admit the FastSD lookahead batch without re-ranking after prediction")
    parser.add_argument("--prefetch_session_lookahead", action="store_true",
                        help="extend H1 KV lookahead with likely sessions and admit from the live queue")
    parser.add_argument("--kv_transfer_gbps", type=float, default=10.0,
                        help="initial exposed-transfer cost estimate; calibrate for the host")
    parser.add_argument("--kv_prefetch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--kv_prefetch_implementation", choices=("h1", "legacy"),
                        default=os.environ.get("KV_PREFETCH_IMPLEMENTATION", "h1"),
                        help="h1: one completed next-verify candidate, no arena or pending-copy waits; "
                             "legacy: ticket/coordinator/arena fallback")
    parser.add_argument("--kv_prefetch_mode", choices=("overlap", "cpu_prepare"),
                        default="overlap",
                        help="overlap: predicted copies may run during Target compute; "
                             "cpu_prepare: prediction only, no speculative GPU DMA")
    parser.add_argument("--kv_residency_budget_mb", type=int, default=0,
                        help="explicit GPU budget for target KV caches in MiB. 0 keeps every "
                             "cache on the GPU and never runs offload/prefetch machinery")
    parser.add_argument(
        "--kv_residency_activation",
        choices=("eager", "bypass"),
        default=os.environ.get("KV_RESIDENCY_ACTIVATION", "eager").strip().lower(),
        help="track KV immediately when a positive budget is configured, or bypass residency",
    )
    parser.add_argument("--kv_residency_reclaim_policy", choices=("budget",), default="budget",
                        help="reclaim just enough space for the upcoming KV")
    parser.add_argument(
        "--kv_residency_victim_policy",
        choices=("lru", "cost_minus_idle_descending", "random"),
        default=os.environ.get("KV_RESIDENCY_VICTIM_POLICY"),
        help="GPU KV eviction policy (defaults to lru for standard SD, cost_minus_idle_descending for FastSD)",
    )
    parser.add_argument("--measure_forward_gpu", action=argparse.BooleanOptionalAction, default=False,
                        help="record forward GPU events; requires a stream synchronize per batch")
    parser.add_argument("--kv_overlap_auto_fallback", action=argparse.BooleanOptionalAction, default=True,
                        help="let measured forward disturbance throttle or disable overlap (default on)")
    parser.add_argument("--kv_prefetch_online_fraction", type=float, default=1.0,
                        help="without a calibration file, speculative compute-window DMA runs at this "
                             "fraction of the idle rate; 1.0 uses the configured rate")
    parser.add_argument("--kv_overlap_max_slowdown", type=float, default=0.1,
                        help="fall back after three overlap forwards exceed a measured same-shape baseline")
    parser.add_argument("--kv_prefetch_mb", type=int,
                        help="device budget for speculative KV restores in MiB (H1: 1024, legacy: 64)")
    parser.add_argument("--kv_prefetch_chunk_kb", type=int, default=int(os.environ.get("KV_PREFETCH_CHUNK_KB", "4096")))
    parser.add_argument("--kv_prefetch_speculative_chunk_kb", type=int,
                        default=int(os.environ.get("KV_PREFETCH_SPECULATIVE_CHUNK_KB", "4096")),
                        help="maximum per-ticket speculative KV chunk; lower values preserve finer overlap granularity")
    parser.add_argument("--kv_prefetch_rate_mb_s", type=float, default=float(os.environ.get("KV_PREFETCH_RATE_MB_S", "0")),
                        help="maximum speculative compute-window submission rate in MiB/s; 0 means unlimited")
    parser.add_argument("--kv_prefetch_idle_rate_mb_s", type=float, default=float(os.environ.get("KV_PREFETCH_IDLE_RATE_MB_S", "0")),
                        help="maximum speculative submission rate while compute is idle in MiB/s; 0 means unlimited")
    parser.add_argument("--kv_prefetch_event_pool_size", type=int, default=256,
                        help="CUDA transfer events prepared before execution")
    parser.add_argument("--kv_prefetch_calibration", default=None,
                        help="paired-replay calibration JSON; unknown contexts pause compute-window DMA")
    parser.add_argument("--gamma_policy", choices=("legacy", "progress"), default="progress")
    args = parser.parse_args()
    if args.edge_batch_size is None:
        cpu_batch = args.edge_use_cpu and os.environ.get("FASTSD_COW_DRAFT") != "1" and not os.environ.get("FASTSD_WORKER_DEVICES")
        args.edge_batch_size = 16 if cpu_batch else 1
    batched_cpu = args.edge_use_cpu and args.edge_batch_size > 1
    if args.edge_max_inflight_per_slot is None:
        args.edge_max_inflight_per_slot = 4 if batched_cpu else 1
    if args.edge_batch_wait_ms is None:
        args.edge_batch_wait_ms = 0.0 if args.edge_use_cpu else 5.0
    if args.edge_threads is None:
        workers = max(1, min(args.num_drafts, args.edge_batch_workers))
        args.edge_threads = max(1, torch.get_num_threads() // workers) if batched_cpu else 1
    if args.kv_prefetch_mb is None:
        args.kv_prefetch_mb = 1024 if args.kv_prefetch_implementation == "h1" else 64
    if args.gamma is None:
        args.gamma = 4 if args.validate_chain or args.server_sched_mode == "specedge" else 6
    if args.gamma < 1:
        parser.error("--gamma must be positive")
    if args.kv_prefetch_implementation not in {"h1", "legacy"}:
        parser.error("--kv_prefetch_implementation must be h1 or legacy")
    if args.arrival_distribution == "poisson" and args.arrival_rate <= 0:
        parser.error("--arrival_rate must be positive for Poisson arrivals")
    if args.batch_size <= 0:
        parser.error("--batch_size must be positive")
    if args.edge_threads <= 0:
        parser.error("--edge_threads must be positive")
    if args.draft_top_k <= 0:
        parser.error("--draft_top_k must be positive")
    if args.warmup_requests < 0:
        parser.error("--warmup_requests must be non-negative")
    if args.token_budget <= 0:
        parser.error("--token_budget must be positive")
    if args.prefill_chunk_quantum <= 0:
        parser.error("--prefill_chunk_quantum must be positive")
    if args.server_sched_mode in {"standard_sd", "prefetch_driven"} and args.token_budget < 2:
        parser.error(f"{args.server_sched_mode} requires --token_budget >= 2 for a bridge and a draft token")
    fast_validate = args.validate_chain and args.server_sched_mode == 'fastsd'
    if args.ahead_max_tokens is None:
        args.ahead_max_tokens = 0 if fast_validate else 4
    if not 0 <= args.ahead_beta <= 1:
        parser.error("--ahead_beta must be in [0, 1]")
    if not 0 <= args.validate_batch_wait_ms <= 1000 or args.validate_min_batch_size < 1:
        parser.error("Validate batch wait must be in [0, 1000] ms and minimum batch size positive")
    if args.session_idle_timeout < 0 or args.ahead_max_tokens < 0:
        parser.error("session timeout and ahead limit must be non-negative")
    for name in ("session_idle_timeout", "kv_headroom_mb", "scheduler_max_wait_s", "kv_transfer_gbps", "kv_overlap_max_slowdown"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{name} must be finite and non-negative")
    if (args.kv_prefetch_mb < 0 or args.kv_prefetch_chunk_kb <= 0
            or args.kv_prefetch_speculative_chunk_kb <= 0):
        parser.error("prefetch budget must be non-negative; chunk size must be positive")
    if (not all(math.isfinite(value) and value >= 0 for value in (
            args.kv_prefetch_rate_mb_s, args.kv_prefetch_idle_rate_mb_s))
            or args.kv_prefetch_event_pool_size < 2):
        parser.error("prefetch rates must be finite and non-negative; event pool must contain at least two events")
    if args.pinned_pool_mb < 0 or args.kv_transfer_gbps == 0 or args.scheduler_max_wait_s == 0:
        parser.error("pinned pool must be non-negative; transfer bandwidth and maximum wait must be positive")
    if args.kv_residency_budget_mb < 0:
        parser.error("residency budget must be non-negative")
    if args.kv_residency_activation not in {"eager", "bypass"}:
        parser.error("--kv_residency_activation / KV_RESIDENCY_ACTIVATION must be eager or bypass")
    if args.target_tp_size < 1:
        parser.error("--target_tp_size must be positive")
    tp_gpus = [part.strip() for part in str(args.target_tp_gpus).split(',') if part.strip()]
    if args.target_tp_size == 1 and tp_gpus and len(tp_gpus) != 1:
        parser.error("TARGET_TP_GPUS must name exactly one GPU when TARGET_TP_SIZE=1")
    if args.target_tp_size > 1 and len(tp_gpus) != args.target_tp_size:
        parser.error("TARGET_TP_GPUS count must equal TARGET_TP_SIZE; TP is explicit")
    if not (0.0 <= args.kv_prefetch_online_fraction <= 1.0):
        parser.error("--kv_prefetch_online_fraction must be within [0, 1]")
    if args.pipeline_gamma_min < 1:
        parser.error("--pipeline_gamma_min must be positive")
    if args.pipeline_gamma_max < args.pipeline_gamma_min:
        parser.error("--pipeline_gamma_max must be >= --pipeline_gamma_min")
    if args.pipeline_gamma_step <= 0:
        parser.error("--pipeline_gamma_step must be positive")
    if args.timing_max_clock_uncertainty_ms < 0:
        parser.error("--timing_max_clock_uncertainty_ms must be non-negative")
    if args.validate_chain:
        if args.server_sched_mode not in {"fastsd", "specedge"} or args.profile != "custom":
            parser.error("--validate_chain requires the custom fastsd or specedge scheduler")
        if args.verify_method != "rejection" or args.kv_batch_mode != "varlen":
            parser.error("--validate_chain requires rejection sampling and varlen KV batching")
        if not args.enable_pipeline or args.overlap_prefill_first_draft:
            parser.error("--validate_chain requires pipeline and has no separate Prefill to overlap")
        if args.token_budget < args.gamma + 1:
            parser.error("--validate_chain token budget must fit the bridge and all draft tokens")
        if args.server_sched_mode == "fastsd" and args.kv_prefetch and args.kv_prefetch_implementation != "h1":
            parser.error("FastSD-Validate requires H1 when prefetch is enabled")
        fifo_ablation = fast_validate and args.scheduler_policy == "fifo" and args.kv_prefetch
        if args.batch_planner or args.freeze_prefetch_batch or not (args.scheduler_policy == "legacy" or fifo_ablation):
            parser.error("--validate_chain requires native WRR/SpecEdge or FastSD FIFO with H1")
        args.pipeline_gamma_adapt = False
    if args.kv_residency_victim_policy is None:
        args.kv_residency_victim_policy = ("lru" if args.server_sched_mode in {"standard_sd", "specedge"}
                                           else "cost_minus_idle_descending")
    if args.kv_residency_victim_policy not in {"lru", "cost_minus_idle_descending", "random"}:
        parser.error("invalid KV_RESIDENCY_VICTIM_POLICY")
    if args.server_sched_mode == "specedge":
        if args.kv_residency_budget_mb and args.kv_residency_activation == "bypass":
            parser.error("SpecEdge positive KV budget requires eager activation")
        args.pipeline_gamma_adapt = False
        args.kv_residency_victim_policy = "lru"
    if args.server_sched_mode == "standard_sd":
        args.pipeline_gamma_adapt = False
    if args.specedge_max_context is not None:
        if args.server_sched_mode != "standard_sd":
            parser.error("--specedge_max_context requires the standard SD runtime")
        if args.specedge_max_context < args.max_tokens + args.gamma + 2:
            parser.error("SPECEDGE_MAX_CONTEXT must fit gamma, output budget, and a prompt")
    if args.predicted_pool:
        if (args.server_sched_mode != "fastsd" or not (args.scheduler_policy == "legacy" or
                (args.validate_chain and args.scheduler_policy == "fifo"))
                or args.batch_planner or args.freeze_prefetch_batch or args.prefetch_session_lookahead):
            parser.error("--predicted_pool requires FastSD WRR or Validate FIFO without other lookahead modes")
        if args.kv_prefetch and args.kv_prefetch_implementation != "h1":
            parser.error("--predicted_pool uses H1 for KV prefetch")
        args.validate_batch_wait_ms = 0.0
    if args.freeze_prefetch_batch and (args.server_sched_mode != "fastsd" or not args.kv_prefetch):
        parser.error("--freeze_prefetch_batch requires the FastSD scheduler with prefetch enabled")
    if args.prefetch_session_lookahead and (args.server_sched_mode != "fastsd" or not args.kv_prefetch
                                          or args.freeze_prefetch_batch or args.batch_planner):
        parser.error("--prefetch_session_lookahead requires live FastSD admission with KV prefetch enabled")
    if args.batch_planner and (args.server_sched_mode != "fastsd" or args.freeze_prefetch_batch):
        parser.error("--batch_planner standard_sd_fifo requires FastSD without frozen batches")
    if args.server_sched_mode == "prefetch_driven":
        if (not args.kv_prefetch or args.kv_prefetch_mb <= 0 or not args.async_kv_transfer
                or args.kv_prefetch_implementation != "h1" or args.kv_prefetch_mode != "overlap"
                or args.kv_residency_budget_mb <= 0 or args.kv_residency_activation == "bypass"):
            parser.error("prefetch_driven requires async H1 prefetch in overlap mode and positive KV budgets")
        args.kv_residency_activation = "eager"
    fastsd_protocol = args.server_sched_mode in {"fastsd", "prefetch_driven"}
    if args.enable_latency_priority is None:
        args.enable_latency_priority = fastsd_protocol
    if args.enable_latency_priority and not fastsd_protocol:
        parser.error("--enable_latency_priority is FastSD-only")
    if args.profile != "custom":
        # Baseline profiles must not be mixed with FastSD scheduler.
        if fastsd_protocol:
            raise ValueError(
                f"profile='{args.profile}' is a baseline setting and cannot be used with "
                f"server_sched_mode='{args.server_sched_mode}'. Use --profile custom for FastSD runs."
            )
        if args.profile == "vanilla":
            args.enable_proactive_draft = False
            args.enable_pipeline = False
        elif args.profile == "proactive_only":
            args.enable_proactive_draft = True
            args.enable_pipeline = False
        elif args.profile == "pipeline_only":
            args.enable_proactive_draft = False
            args.enable_pipeline = True
        elif args.profile == "both":
            args.enable_proactive_draft = True
            args.enable_pipeline = True
    args.exp_name = os.path.join(os.getcwd(), "exp", args.exp_name)
    os.makedirs(args.exp_name, exist_ok=True)
    model_zoo(args)
    model_hint = os.path.basename(os.path.normpath(str(args.target_model))).lower()
    if not target_tokenizer_only and args.target_tp_size == 1 and any(
            token in model_hint for token in ('32b', '32-b')):
        parser.error(
            'Qwen3-32B requires explicit TARGET_TP_SIZE=2; refusing a TP=1 launch'
        )
    return args

def top_k_top_p_filter(logits: torch.Tensor, top_k: int = 0, top_p: float = 0.0):
    """

    Args:
        logits (torch.Tensorpe_): 2D tensor with shape (batch, vocab)
        top_k (int, optional): top_k. Defaults to 0.
        top_p (float, optional): top_p. Defaults to 0.0.

    Returns:
        torch.Tensor: a renormalized logits
    """
    if top_k > 0:
        filter = torch.topk(logits, min(top_k, logits.size(-1)))[0]
        logits[logits < filter[:, [-1]]] = float('-inf')
    if top_p > 0.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(
            F.softmax(sorted_logits, dim=-1), dim=-1)
        filter = cumulative_probs > top_p
        filter[..., 1:] = filter[..., :-1].clone()
        filter[..., 0] = 0
        indices_to_remove = filter.scatter(1, sorted_indices, filter)
        logits[indices_to_remove] = float('-inf')
    return logits

def norm_logits(
    logits: torch.Tensor,
    temperature: float,
    top_k: float,
    top_p: float,
    exact_top_k: bool = False,
) -> torch.Tensor:
    """

    Args:
        logits (torch.Tensor): shape (1, vocab)
        temperature (float): temperature
        top_k (float): top_k
        top_p (float): top_p

    Returns:
        torch.Tensor: next token with shape as (batch,  1)
    """
    assert logits.dim() == 2
    if temperature == 0:
        idx = logits.argmax(dim=1)
        new_logits = torch.zeros_like(logits, device=logits.device)
        new_logits.scatter_(1, idx.unsqueeze(1), 1)
        return new_logits.float()
    logits = logits / temperature
    if exact_top_k and top_k > 0:
        k = min(int(top_k), logits.shape[-1])
        values, indices = torch.topk(logits, k=k, dim=-1)
        # Rejection-mode draft distributions deliberately omit top-p.  Running
        # softmax only over the k surviving entries avoids exponentiating tens
        # of thousands of -inf positions on CPU.
        if top_p == 0.0:
            top_probs = F.softmax(values.float(), dim=-1).to(dtype=logits.dtype)
            probs = torch.zeros_like(logits)
            probs.scatter_(1, indices, top_probs)
            return probs
        exact = torch.full_like(logits, float("-inf"))
        exact.scatter_(1, indices, values)
        logits = top_k_top_p_filter(exact, top_k=0, top_p=top_p)
    else:
        logits = top_k_top_p_filter(logits, top_k=top_k, top_p=top_p)
    probs = F.softmax(logits, dim=1)
    return probs

def sample(
    probs: torch.Tensor,
    num_samples: int = 1,
    generator: torch.Generator | None = None,
):
    idx_next = torch.multinomial(probs, num_samples=num_samples, generator=generator)
    return idx_next

def max_fn(x):
    """
        norm(max (x, 0))
    """
    x_max = torch.where(x > 0, x, torch.zeros_like(x))
    x_max_sum = torch.sum(x_max, dim=1, keepdim=True) 
    return x_max / x_max_sum
