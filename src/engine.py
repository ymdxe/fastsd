import os
import sys
import json
from dataclasses import dataclass, field
from contextlib import contextmanager, nullcontext
import torch
import transformers
import warnings
transformers.utils.logging.set_verbosity(40)
warnings.filterwarnings("ignore")
from transformers import AutoModelForCausalLM, AutoTokenizer
try:
    from auto_gptq import AutoGPTQForCausalLM
except ImportError:  # pragma: no cover - optional dependency on some servers
    AutoGPTQForCausalLM = None
from abc import ABC, abstractmethod
from accelerate import Accelerator
from .kvcache import KVCacheModel
from .kvcache_batching import KVCacheModel_batching
from .kvcache_varlen import varlen_generate, supports_varlen_model, require_full_attention
from .kvcache4RC import KVCacheModel as KVCache2Model
from .cache_offload_policy import should_offload_target_cache, target_cache_offload_disabled
from .cache_residency import (
    CPU_RESIDENT,
    EVICTION_PENDING,
    GPU_RESIDENT,
    PREFETCH_PENDING,
    RESTORE_PENDING,
    ResidencyManager,
)
from .standard_sd_planner import plan_standard_sd
from .prefetch_driven import revalidate_batch
from .predicted_pool import PredictedPools
from .experiment_methods import fastsd_method
from .session_lifecycle import SessionLifecycle
from .cache_transfer import CacheTransferManager
from .cache_protocol import CacheSnapshot, PrefetchTarget
from .common_metrics import IO_STALL_NOT_APPLICABLE, IOStall
from .minimal_prefetch import CudaH1Copy, H1Prefetcher
from .progress_control import AcceptanceProfile, BatchCostModel, GammaController, choose_gamma, draft_seconds_per_token
from .util import seed_everything, norm_logits, sample, max_fn
from .runtime import accelerator_runtime, check_npu_kv_transport, device_type, is_accelerator, resolve_dtype, synchronize
from .run_artifacts import replace_json
from .speculative_sampling import (
    decode_sparse_block,
    greedy_accept_count,
    make_generator,
    rejection_sample,
    seeded_sampling_device,
    slice_sparse_block,
    sparse_block_from_dense,
    validate_candidate_support,
)
from transformers.cache_utils import DynamicCache
import queue
from collections import defaultdict, deque
import math
import random
import time
from diagnostic_trace import trace as DIAG, request_meta as diag_req, item_meta as diag_item, queue_rows as diag_queues, backlog as diag_backlog
import threading
import requests

from .energy_meter import EnergyControlService, EnergyServiceConfig
from .gpu_device_mapping import resolve_target_nvml_gpu_indices
from .tp_runtime import uses_process_tp, configured_tp, init_process_group_if_needed, target_npu_indices, target_tp_metrics
from .fastsd_scheduler import (
    AdmissionPlan,
    cost_features,
    FASTSD_DEFAULT_R1,
    FASTSD_DEFAULT_R2,
    FASTSD_DYNAMIC_WINDOW,
    WAIT_LAMBDA_DEFAULT,
    WAIT_LINEAR_UNTIL_S,
    WAIT_LINEAR_ALPHA,
    build_fixed_wrr_order as _build_fixed_wrr_order,
    compute_priority_score as _compute_priority_score,
    full_prefix_bridge_tokens,
    length_category as _length_category,
    predict_next_verify_proc_ids as _predict_next_verify_proc_ids,
    WorkItem,
    TaskLengthClassifier,
    abort_admission_plan,
    commit_admission_plan,
    plan_iteration,
    predict_next_plan,
    project_after_plan,
    reserve_admission_plan,
    should_switch_to_prefill as _should_switch_to_prefill,
    update_length_thresholds as _update_length_thresholds,
    verify_logit_position,
)
from .request_validation import canonicalize_request

# Prediction depth is independent of transfer depth. Deeper predictions are
# still measured, but consume no arena/DMA budget unless explicitly enabled.
PREFETCH_LOOKAHEAD_ROUNDS = max(
    1, int(os.environ.get("KV_PREFETCH_LOOKAHEAD_ROUNDS", "1"))
)
PREFETCH_HORIZON_LIMIT = max(0, int(os.environ.get("KV_PREFETCH_HORIZON_LIMIT", "1")))
PREFETCH_H2_MAX_PIDS = max(0, int(os.environ.get("KV_PREFETCH_H2_MAX_PIDS", "4")))
PREFETCH_BEFORE_SUBMIT = os.environ.get("KV_PREFETCH_BEFORE_SUBMIT", "0").lower() in {
    "1", "true", "yes", "on",
}
from .scheduler_runtime import (
    CacheResidency,
    ExecutionOutcome,
    IngressRelay,
    KVPrefetchWorker,
    PrefetchCoordinator,
    SchedulerQueues,
    ShutdownRequested,
    SinglePlanExecutor,
    TargetSchedulerRuntime,
    ValidateBatchWindow,
    cancel_prefill_work_items,
    commit_admission_progress,
    make_forward_batch_runner,
    make_forward_job_runner,
    set_thread_device,
    terminate_pending_work_items,
)


@dataclass
class _ExecutionJob:
    """One admitted plan handed from the control owner to the executor."""

    plan: AdmissionPlan
    item_by_id: dict
    batch: list
    reserved_pids: set
    completed: set = field(default_factory=set)
    progress: dict = field(default_factory=dict)
    cache_tickets: dict = field(default_factory=dict)
    ready_at: float = field(default_factory=time.monotonic)
    forward_started: bool = False
    forward_finished: bool = False
    prediction_started: bool = False


class Decoding(ABC):
    def __init__(self, args, *, service_worker=False):
        self.args = args
        self.accelerator = None if service_worker else Accelerator()
        
        seed_everything(self.args.seed)
        self.seed = self.args.seed
        self.seed_set = set()
        
        # ! only parallel speculative decoding can use 2 processes
        assert service_worker or (self.accelerator.num_processes == 1 and args.eval_mode in ["small", "large", "sd"]) or (self.accelerator.num_processes == 2 and args.eval_mode in ["para_sd", "para_sd_wo_1", "para_sd_wo_1", "rc_para_sd"])

        # record metrics for report
        self.draft_forward_times = 0
        self.target_forward_times = 0
        self.num_acc_tokens = []
        self.last_generation_metrics = {}

    def _load_model_on_device(
        self,
        model_path: str,
        device: str,
        dtype: str | torch.dtype | None = None,
    ):
        runtime = accelerator_runtime(device)
        if runtime is not None:
            runtime.set_device(device)
        quant_config = os.path.join(model_path, "quantize_config.json")
        if os.path.exists(quant_config):
            if device_type(device) == "npu":
                raise ValueError("AutoGPTQ target loading is unavailable on NPU")
            if AutoGPTQForCausalLM is None:
                raise RuntimeError(
                    f"auto_gptq is required for quantized model loading: {model_path}"
                )
            return AutoGPTQForCausalLM.from_quantized(
                model_path,
                device=device,
                use_safetensors=True,
                trust_remote_code=True,
                use_triton=False,
            ).eval()
        return AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map={"": device},
            torch_dtype=resolve_dtype(dtype, device),
            trust_remote_code=True,
        ).eval()
    
    def load_model(self):
        # * load models according to different evaluation methods.
        self.color_print(f"Loading models:\n{self.args.draft_model}\n{self.args.target_model}", 3)
        if self.args.eval_mode == "small":
            self.draft_model = self._load_model_on_device(
                self.args.draft_model,
                self.args.draft_device,
                getattr(self.args, "draft_dtype", "auto"),
            )
        elif self.args.eval_mode == "large":
            self.target_model = AutoModelForCausalLM.from_pretrained(self.args.target_model, device_map="auto", torch_dtype=torch.bfloat16, trust_remote_code=True).eval()
        elif self.args.eval_mode == "sd":
            self.draft_model = self._load_model_on_device(
                self.args.draft_model,
                self.args.draft_device,
                getattr(self.args, "draft_dtype", "auto"),
            )
            self.target_model = self._load_model_on_device(
                self.args.target_model,
                self.args.target_device,
                getattr(self.args, "target_dtype", "bfloat16"),
            )

        elif self.args.eval_mode in ["para_sd", "para_sd_wo_1", "para_sd_wo_1"]:
            if self.accelerator.is_main_process:
                self.draft_model = AutoModelForCausalLM.from_pretrained(self.args.draft_model, device_map="cuda:0", torch_dtype=torch.bfloat16, trust_remote_code=True).eval()
            else:
                self.target_model = AutoModelForCausalLM.from_pretrained(self.args.target_model, device_map="balanced_low_0", torch_dtype=torch.bfloat16, trust_remote_code=True).eval()
        
        elif self.args.eval_mode == "rc_para_sd":
            if self.accelerator.is_main_process:
                self.draft_model = AutoModelForCausalLM.from_pretrained(self.args.draft_model, device_map="cuda:0", torch_dtype=torch.bfloat16, trust_remote_code=True).eval()
                self.draft_model_2 = AutoModelForCausalLM.from_pretrained(self.args.draft_model, device_map=f"cuda:{torch.cuda.device_count()-1}", torch_dtype=torch.bfloat16, trust_remote_code=True).eval()
            else:
                self.target_model = AutoModelForCausalLM.from_pretrained(self.args.target_model, device_map="auto", torch_dtype=torch.bfloat16, trust_remote_code=True).eval()
        
        self.vocab_size = self.args.vocab_size

    def _load_target_model_for_service(self, model_path: str, device: str):
        tp_size, tp_gpus = configured_tp(self.args)
        runtime = accelerator_runtime(device)
        process_tp = uses_process_tp(tp_size, device)
        if runtime is not None and not process_tp:
            runtime.set_device(device)
        quant_config = os.path.join(model_path, "quantize_config.json")
        if os.path.exists(quant_config):
            if tp_size > 1:
                raise ValueError("AutoGPTQ target loading does not support FastSD TP")
            if device_type(device) == "npu":
                raise ValueError("AutoGPTQ target loading is unavailable on NPU")
            if AutoGPTQForCausalLM is None:
                raise RuntimeError(
                    f"auto_gptq is required for quantized model loading: {model_path}"
                )
            return AutoGPTQForCausalLM.from_quantized(
                model_path,
                device=device,
                use_safetensors=True,
                trust_remote_code=True,
                use_triton=False,
            )

        if tp_size > 1 and not process_tp:
            from .npu_tensor_parallel import NpuQwen3TensorParallel

            if getattr(self.args, "kv_batch_mode", "varlen") != "varlen":
                raise ValueError("NPU tensor parallelism requires --kv_batch_mode varlen")
            if (getattr(self.args, "kv_residency_budget_mb", 0) > 0 and getattr(self.args, "kv_prefetch", False)
                    and getattr(self.args, "kv_prefetch_implementation", "h1") != "h1"):
                raise ValueError("NPU tensor parallelism requires H1 for asynchronous prefetch")
            model = AutoModelForCausalLM.from_pretrained(
                model_path, device_map={"": "cpu"}, low_cpu_mem_usage=True,
                torch_dtype=resolve_dtype(getattr(self.args, "target_dtype", "bfloat16"), device),
                trust_remote_code=True,
            ).eval()
            parallel = NpuQwen3TensorParallel(model, [f"npu:{index}" for index in tp_gpus])
            parallel.generation_config = model.generation_config
            parallel.probe()
            return parallel
        if tp_size > 1:
            from .attention_backend import PAGED_BACKENDS
            from .cuda_tp_service import CudaTPService

            if getattr(self.args, "kv_batch_mode", "varlen") != "varlen":
                raise ValueError("Process TP requires --kv_batch_mode varlen")
            if (getattr(self.args, "kv_residency_budget_mb", 0) > 0 and getattr(self.args, "kv_prefetch", False)
                    and getattr(self.args, "kv_prefetch_implementation", "h1") != "h1"):
                raise ValueError("Process TP requires H1 for asynchronous KV prefetch")
            if device_type(device) == "npu" and (
                getattr(self.args, "target_attention_backend", None) in PAGED_BACKENDS
                or getattr(self.args, "target_compile", "eager") != "eager"
                or getattr(self.args, "server_sched_mode", None) == "prefetch_driven"
            ):
                raise ValueError("HCCL TP requires eager varlen without prefetch_driven. "
                                 "Set FASTSD_NPU_TP_TRANSFER=sync for single-process TP.")
            local_rank = init_process_group_if_needed(tp_size, tp_gpus, device=device)
            local_device = f"{device_type(device)}:{tp_gpus[local_rank]}"
            # Some supported Transformers versions silence nonzero ranks
            # during TP loading. Restore streams for actionable worker errors.
            stdout, stderr = sys.stdout, sys.stderr
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    model_path, tp_plan="auto",
                    torch_dtype=resolve_dtype(getattr(self.args, "target_dtype", "bfloat16"), local_device),
                    trust_remote_code=True,
                ).eval()
            finally:
                sys.stdout, sys.stderr = stdout, stderr
            if (not supports_varlen_model(model) or model.device != torch.device(local_device)
                    or model.config.num_attention_heads % tp_size or model.config.num_key_value_heads % tp_size):
                raise ValueError("Process TP needs a supported full-attention model with evenly divisible Q and KV heads")
            attention = model.model.layers[0].self_attn
            for projection, total_heads in ((attention.q_proj, model.config.num_attention_heads),
                                            (attention.k_proj, model.config.num_key_value_heads)):
                weight = projection.weight
                local_weight = weight.to_local() if hasattr(weight, "to_local") else weight
                if local_weight.shape[0] * tp_size != total_heads * attention.head_dim:
                    raise RuntimeError("Transformers did not shard the attention projections for Process TP")
            model._fastsd_cuda_tp_size = tp_size
            self._cuda_tp = CudaTPService(model)
            return model

        return AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map={"": device},
            torch_dtype=resolve_dtype(
                getattr(self.args, "target_dtype", "bfloat16"), device
            ),
            trust_remote_code=True,
        ).eval()

    def _service_target_device(self) -> str:
        # Priority: explicit --target_device argument (non-default) >
        # FASTSD_TARGET_DEVICE environment variable > cuda:0.
        target_device = getattr(self.args, "target_device", None)
        if target_device and str(target_device) != "cuda:0":
            return str(target_device)
        return os.environ.get("FASTSD_TARGET_DEVICE", "cuda:0")

    def load_tokenizer(self):
        # * load tokenizers
        self.color_print(f"Loading tokenizer of {self.args.draft_model}...", 3)
        self.tokenizer = AutoTokenizer.from_pretrained(self.args.draft_model, trust_remote_code=True)
        self.tokenizer.padding_side = "right"
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is None:
                raise ValueError("Tokenizer must define either pad_token_id or eos_token_id")
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def load_service_tokenizer(self):
        """Load the tokenizer paired with the target service model.

        AR target-only requests must not load or depend on a draft checkpoint.
        """
        comparison_path = os.environ.get("FASTSD_COMPARISON_TOKENIZER")
        if comparison_path:
            from baselines.specedge.integration.modeling import load_tokenizer, model_config

            architecture = model_config(self.args.target_model)
            chat = architecture.model_type == "qwen3"
            prompt_tokenizer, signature = load_tokenizer(
                self.args.target_model, comparison_path, architecture, chat=chat,
            )
            self.tokenizer = prompt_tokenizer.tokenizer
            self.args.eos_token_ids = signature["eos"]["effective"]
            self.args.ar_add_special_tokens = prompt_tokenizer.add_special_tokens
            return
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.args.target_model, trust_remote_code=True
        )
        self.tokenizer.padding_side = "right"
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is None:
                raise ValueError("Tokenizer must define either pad_token_id or eos_token_id")
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _energy_api_url(self, action: str) -> str:
        return f"http://{self.args.energy_api_host}:{self.args.energy_api_port}/measure/{action}"

    def _post_energy_event(self, action: str, payload: dict, retries: int = 1):
        url = self._energy_api_url(action)
        last_error = None
        for _ in range(max(1, retries)):
            try:
                resp = requests.post(
                    url,
                    json=payload,
                    timeout=float(self.args.energy_api_timeout_s),
                )
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:
                last_error = exc
                time.sleep(0.2)
        raise RuntimeError(f"failed to call energy endpoint {url}: {last_error}") from last_error

    def _maybe_start_energy_service(self):
        if not getattr(self.args, "measure_energy", False):
            return None

        if device_type(self._service_target_device()) == "npu":
            self.color_print("[ENERGY] NPU campaign sampling uses scripts/monitor_gpu_power.py --backend npu", 2)
            return None
        target_tp_size, target_tp_gpus = configured_tp(self.args)
        raw_tp_gpus = getattr(self.args, "target_tp_gpus", "")
        gpu_indices = resolve_target_nvml_gpu_indices(
            target_device=self._service_target_device(),
            target_tp_size=target_tp_size,
            target_tp_gpus=(target_tp_gpus if target_tp_size > 1 or str(raw_tp_gpus).strip() else None),
        )
        if not gpu_indices:
            self.color_print("[ENERGY] skipped: target runs on CPU; no NVML GPU sampled", 2)
            return None
        output_path = os.path.join(self.args.exp_name, "energy_metrics.json")
        cfg = EnergyServiceConfig(
            gpu_indices=gpu_indices,
            host=self.args.energy_api_host,
            port=int(self.args.energy_api_port),
            sample_interval_ms=int(self.args.energy_sample_interval_ms),
            output_path=output_path,
        )
        service = EnergyControlService(cfg)
        service.start()
        self.color_print(
            f"[ENERGY] sampling physical GPU(s) {list(gpu_indices)} at "
            f"{self.args.energy_api_host}:{self.args.energy_api_port}",
            2,
        )
        return service

    def _start_energy_campaign(self, energy_service, *, metadata=None) -> bool:
        """Start the measurement window owned by this target benchmark.

        The cloud target runs in its own worker process, so it cannot rely on
        the draft-process lifecycle to start the campaign.  Keep the HTTP
        control call here, after the local FastAPI service is ready and just
        before entering the target request loop.
        """
        if energy_service is None:
            return False
        payload_metadata = {
            "role": "target",
            "event": "benchmark_start",
        }
        if metadata:
            payload_metadata.update(metadata)
        self._post_energy_event(
            "start",
            {
                "exp_id": str(self.args.exp_name),
                "metadata": payload_metadata,
            },
            retries=60,
        )
        self.color_print("[ENERGY] START_MEASURE sent (target benchmark)", 2)
        return True

    def _stop_energy_campaign(self, energy_service, started: bool, *, metadata=None) -> None:
        """Stop the target-owned campaign before shutting down its service."""
        if energy_service is None or not started:
            return
        payload_metadata = {
            "role": "target",
            "event": "benchmark_exit",
        }
        if metadata:
            payload_metadata.update(metadata)
        try:
            result = self._post_energy_event(
                "stop",
                {
                    "exp_id": str(self.args.exp_name),
                    "total_tasks": None,
                    "metadata": payload_metadata,
                },
                retries=10,
            )
            campaign = result.get("result_b_campaign_window", {})
            self.color_print(
                f"[ENERGY] STOP_MEASURE sent (target benchmark), "
                f"campaign={float(campaign.get('energy_j', 0.0)):.4f}J",
                2,
            )
        except Exception as exc:  # pragma: no cover - diagnostics must not mask shutdown
            self.color_print(f"[ENERGY] STOP_MEASURE failed during target shutdown: {exc}", 1)

    @abstractmethod
    def load_data(self):
        pass
    
    @abstractmethod
    def preprocess(self, input_text):
        pass
    
    @abstractmethod
    def postprocess(self, input_text, output_text):
        pass
    
    @torch.no_grad()
    def autoregressive_sampling(self, prefix, *, request_start=None):
        generation_start = time.perf_counter() if request_start is None else request_start
        if self.args.eval_mode == "small":
            model = self.draft_model
        elif self.args.eval_mode == "large":
            model = self.target_model
        else:
            raise RuntimeError("Auto-Regressive Decoding can be used only in small / large eval mode!")
        
        prefix = prefix.to(model.device)
        first_token_time = None

        prefix_len = prefix.shape[1]
        max_tokens = prefix_len + self.args.max_tokens
        
        x = prefix
        past_key_values = None
        while x.shape[1] < max_tokens:
            if past_key_values:
                last_ids = x[:, -1]
                if last_ids.dim() == 1:
                    last_ids = last_ids.unsqueeze(0)
                outputs = model(last_ids, past_key_values = past_key_values, use_cache = True)
            else:
                outputs = model(x)

            if self.accelerator.is_main_process:
                if self.args.eval_mode == "small":
                    self.draft_forward_times += 1
                elif self.args.eval_mode == "large":
                    self.target_forward_times += 1

            last_p = norm_logits(outputs.logits[::, -1, :], self.args.temp, self.args.top_k, self.args.top_p)
            past_key_values = outputs.past_key_values
            idx_next = sample(last_p)
            x = torch.cat((x, idx_next), dim=1)
            if first_token_time is None:
                synchronize(model.device)
                first_token_time = time.perf_counter()
        synchronize(model.device)
        completion_time = time.perf_counter()
        generated_tokens = int(x.shape[1] - prefix_len)
        self.last_generation_metrics = {
            "ttft_ms": (first_token_time - generation_start) * 1000.0,
            "tpot_ms": (
                (completion_time - first_token_time) * 1000.0 / (generated_tokens - 1)
                if generated_tokens > 1
                else 0.0
            ),
            "e2e_ms": (completion_time - generation_start) * 1000.0,
            "generated_tokens": generated_tokens,
            "first_token_time_s": first_token_time,
            "completion_time_s": completion_time,
        }
        return x

    @torch.no_grad()
    def speculative_decoding(self, prefix, *, request_start=None):
        generation_start = time.perf_counter() if request_start is None else request_start
        original_prefix_len = prefix.shape[1]
        max_tokens = original_prefix_len + self.args.max_tokens
        first_token_time = None
        
        draft_device = self.draft_model.device
        target_device = self.target_model.device
        
        verify_method = str(getattr(self.args, "verify_method", "rejection")).lower()
        draft_top_k = int(getattr(self.args, "draft_top_k", 64))
        draft_generator = make_generator(self.seed, draft_device)
        verify_generator = make_generator(self.seed + 1, target_device)
        draft_cache_top_k = draft_top_k if verify_method == "rejection" else self.args.top_k
        draft_cache_top_p = 0.0 if verify_method == "rejection" else self.args.top_p
        approx_model_cache = KVCacheModel(
            self.draft_model,
            self.args.temp,
            draft_cache_top_k,
            draft_cache_top_p,
            generator=draft_generator,
            exact_top_k=(verify_method == "rejection"),
        )
        approx_model_cache.vocab_size = self.vocab_size
        target_model_cache = KVCacheModel(self.target_model, self.args.temp, self.args.top_k, self.args.top_p)
        target_model_cache.vocab_size = self.vocab_size

        while prefix.shape[1] < max_tokens:
            prefix_len = prefix.shape[1]
            if verify_method == "rejection":
                x, draft_rows = approx_model_cache.generate_with_probs(
                    prefix.to(draft_device), self.args.gamma
                )
            else:
                x = approx_model_cache.generate(prefix.to(draft_device), self.args.gamma)
                draft_rows = None
            _ = target_model_cache.generate(x.to(target_device), 1, sample_next=False)
            if self.accelerator.is_main_process:
                self.draft_forward_times += self.args.gamma
                self.target_forward_times += 1
            target_history = target_model_cache._prob_history[:, :, :self.vocab_size]
            target_start = prefix_len - 1
            target_rows = target_history[:, target_start:target_start + self.args.gamma + 1, :]
            draft_tokens = x[:, prefix_len:prefix_len + self.args.gamma]

            if verify_method == "rejection":
                sparse_ids, sparse_probs = sparse_block_from_dense(
                    draft_rows, draft_top_k
                )
                accepted_cnt, t = rejection_sample(
                    draft_tokens,
                    target_rows[0],
                    sparse_ids,
                    sparse_probs,
                    generator=verify_generator,
                )
            else:
                accepted_cnt = greedy_accept_count(draft_tokens, target_rows)
                correction_row = target_rows[0, accepted_cnt]
                t = torch.argmax(correction_row, dim=-1).reshape(1)

            accepted_len = prefix_len + accepted_cnt
            self.num_acc_tokens.append(accepted_cnt)
            prefix = x[:, :accepted_len]

            approx_model_cache.rollback(accepted_len)
            t = t.to(draft_device).reshape(1, 1)
            # The target cache contains one extra row only when all draft
            # tokens were accepted and its next-token row is retained.
            target_model_cache.rollback(
                accepted_len + 1 if accepted_cnt == self.args.gamma else accepted_len
            )
            prefix = torch.cat((prefix, t), dim=1)
            prefix = prefix[:, :max_tokens]
            if first_token_time is None:
                synchronize(draft_device)
                first_token_time = time.perf_counter()
        synchronize(draft_device)
        completion_time = time.perf_counter()
        generated_tokens = int(prefix.shape[1] - original_prefix_len)
        self.last_generation_metrics = {
            "ttft_ms": (first_token_time - generation_start) * 1000.0,
            "tpot_ms": (
                (completion_time - first_token_time) * 1000.0 / (generated_tokens - 1)
                if generated_tokens > 1
                else 0.0
            ),
            "e2e_ms": (completion_time - generation_start) * 1000.0,
            "generated_tokens": generated_tokens,
            "first_token_time_s": first_token_time,
            "completion_time_s": completion_time,
        }
        return prefix

    @torch.no_grad()
    def run_draft_process(
        self,
        tokenizer,
        request_queue,
        response_queues,
        proc_id,
        measure_started,
        completed_tasks,
        control_lock,
        total_tasks,
    ):
        """
        每个 Draft 模型独立读取 HumanEval 样本，不断向 target 请求推理验证
        """
        # self.color_print(f"Loading models:\n{self.args.draft_model}", 3)
        gpu_id = (proc_id % 7) + 1  # proc_id=0 对应 cuda:1, ..., proc_id=6 对应 cuda:7
        device = f"cuda:{gpu_id}"
        self.color_print(f"[Draft {proc_id}] Loading model on {device}", 3)

        draft_model = AutoGPTQForCausalLM.from_quantized(
            self.args.draft_model,
            device=device,
            use_safetensors=True,
            trust_remote_code=True,
            use_triton=False,
        )

        seed_everything(42 + proc_id)
        # approx_model_cache = KVCacheModel(draft_model, self.args.temp, self.args.top_k, self.args.top_p)
        # approx_model_cache.vocab_size = tokenizer.vocab_size

        with open(self.args.data_path, "r") as f:
            samples = [eval(l) for l in f.readlines()]  # each line is a dict: {"task_id":..., "prompt":...}

        samples = samples[: self.args.max_tasks_per_draft]
        task_type_flag = 0
        for idx, sample in enumerate(samples):
            approx_model_cache = KVCacheModel(draft_model, self.args.temp, self.args.top_k, self.args.top_p)
            approx_model_cache.vocab_size = self.vocab_size

            if self.args.dataset == "gsm8k":
                input_text = sample["question"].strip() # for gsm8k dataset
            else:
                input_text = sample["prompt"].strip()
            sample.setdefault("task_id", sample.get("sample_id", idx))

            input_ids = tokenizer.encode(input_text, return_tensors="pt").to(draft_model.device)
            prefix = input_ids.clone()
            self.color_print(f"[Draft {proc_id}] Loop {idx}: Finished {sample['task_id']} ({prefix.shape[1]} tokens)",3)

            if getattr(self.args, "measure_energy", False):
                should_start = False
                with control_lock:
                    if not bool(measure_started.value):
                        measure_started.value = 1
                        should_start = True
                if should_start:
                    self._post_energy_event(
                        "start",
                        {
                            "exp_id": self.args.exp_name,
                            "metadata": {"trigger_proc_id": int(proc_id)},
                        },
                        retries=60,
                    )
                    self.color_print("[ENERGY] START_MEASURE sent", 2)

            while prefix.shape[1] < self.args.max_tokens:
                prefix_len = prefix.shape[1]

                draft_comp_start_time = time.time()
                x = approx_model_cache.generate(prefix, self.args.gamma)
                draft_comp_time = time.time() - draft_comp_start_time
                request = {
                    "task_id": sample["task_id"],
                    "draft_output": x.cpu(),
                    "draft_cache": approx_model_cache._prob_history[:, prefix_len:, :].cpu(),
                    "prefix_len": prefix_len,
                    "proc_id": proc_id,
                    "lag": draft_comp_time,
                    "current_time": time.time(),
                    "task_type": "prefill" if task_type_flag == 0 else "verify",
                }
                request_queue.put(request)
                # response = response_queue.get()
                response = response_queues[proc_id].get()

                accepted = response["accepted"]
                final_token = response["final_token"]
                prefix = torch.cat((x[:, :accepted], final_token.to(x.device)), dim=1)

                approx_model_cache.rollback(accepted)  # 更新 Draft 的 cache 状态

                task_type_flag += 1

            task_type_flag = 0
            print(f"[Draft {proc_id}] Finished {sample['task_id']} ({prefix.shape[1]} tokens)\n")

            if getattr(self.args, "measure_energy", False):
                should_stop = False
                finished = 0
                with control_lock:
                    completed_tasks.value += 1
                    finished = int(completed_tasks.value)
                    if finished == int(total_tasks):
                        should_stop = True
                if should_stop:
                    result = self._post_energy_event(
                        "stop",
                        {
                            "exp_id": self.args.exp_name,
                            "total_tasks": finished,
                            "metadata": {"trigger_proc_id": int(proc_id)},
                        },
                        retries=10,
                    )
                    self.color_print(
                        f"[ENERGY] STOP_MEASURE sent, campaign={result['result_b_campaign_window']['energy_j']:.4f}J",
                        2,
                    )

    @torch.no_grad()
    def _gamma_controller(self):
        return GammaController(policy=getattr(self.args, "gamma_policy", "progress"),
            adaptive=getattr(self.args, "pipeline_gamma_adapt", True),
            minimum=int(getattr(self.args, "pipeline_gamma_min", 1)),
            maximum=int(getattr(self.args, "pipeline_gamma_max", 16)),
            step=int(getattr(self.args, "pipeline_gamma_step", 2)),
            alpha=float(getattr(self.args, "pipeline_ema_alpha", 0.2)))

    @torch.no_grad()
    def run_target_process(self, tokenizer, request_queue, response_queues):
        self.color_print(f"Loading models:\n{self.args.target_model}", 3)
        target_model = self._load_target_model_for_service(
            self.args.target_model, self._service_target_device()
        )
        self.vocab_size = self.args.vocab_size
        energy_service = self._maybe_start_energy_service()
        energy_campaign_started = False

        require_full_attention(target_model)
        gamma_control = self._gamma_controller()
        target_model_caches = {}
        sampling_generators = {}
        sampling_device = seeded_sampling_device(target_model.device)
        accept_stats = defaultdict(lambda: [0, 1])  # [accepted_sum, total_sum], avoid div0

        def move_dynamic_cache_to(cache, device, *, io_stall=None):
            legacy_cache = cache.to_legacy_cache()
            current_device = legacy_cache[0][0].device
            if str(current_device) == device:
                return cache

            measure_restore = (io_stall is not None and current_device.type == "cpu"
                               and is_accelerator(device))
            started = time.perf_counter() if measure_restore else None
            new_cache = []
            for k, v in legacy_cache:
                new_cache.append((k.to(device), v.to(device)))
            moved = DynamicCache.from_legacy_cache(new_cache)
            if started is not None:
                io_stall.record((time.perf_counter() - started) * 1000.0, restored=True)
            return moved

        # 两组队列
        task_queues = {
            "prefill": {"short": queue.Queue(), "mid": queue.Queue(), "long": queue.Queue()},
            "verify": {"short": queue.Queue(), "mid": queue.Queue(), "long": queue.Queue()},
        }

        def get_length_category(seq_len):
            if seq_len <= 128:
                return "short"
            elif seq_len <= 512:
                return "mid"
            else:
                return "long"

        def handle_request(request):
            x = request["draft_output"].to(target_model.device)
            prefix_len = request["prefix_len"]
            proc_id = request["proc_id"]
            tail_only = request.get("tail_only", False)
            has_bridge_token = request.get("has_bridge_token", False)
            io_stall = IOStall()
            self.color_print(f"processing request from draft {proc_id}", 3)

            # if proc_id not in target_model_caches or request["task_type"] == "prefill":
            if request["task_type"] == "prefill":
                cache = KVCacheModel(target_model, self.args.temp, self.args.top_k, self.args.top_p)
                cache.vocab_size = self.vocab_size
                target_model_caches[proc_id] = cache
            else:
                cache = target_model_caches[proc_id]
                cache._past_key_values = move_dynamic_cache_to(
                    cache._past_key_values, target_model.device, io_stall=io_stall)

            x_for_target = x
            if request["task_type"] == "verify" and tail_only:
                # edge tail_only 请求只带尾部 token，这里补齐一个虚拟前缀长度，
                # 让 KVCacheModel 内部按 cached_len 正确截取 residual tokens。
                cached_len = cache._past_key_values.get_seq_length()
                pad = torch.full(
                    (1, cached_len),
                    tokenizer.pad_token_id,
                    dtype=x.dtype,
                    device=x.device,
                )
                x_for_target = torch.cat((pad, x), dim=1)

            synchronize(target_model.device)
            compute_started = time.perf_counter()
            _ = cache.generate(x_for_target, 1, sample_next=False)
            synchronize(target_model.device)
            verify_s = time.perf_counter() - compute_started

            if request["task_type"] == "prefill":
                # prefill 仅用于初始化目标侧 cache，需要回滚到 prefix 长度
                cache.rollback(prefix_len)
                if should_offload_target_cache("prefill", pid=proc_id):
                    cache._past_key_values = move_dynamic_cache_to(cache._past_key_values, "cpu")
                response_queues[proc_id].put({
                    "status": "prefill_ok",
                    **io_stall.fields(),
                })
                print(f"Finished prefill for draft {proc_id}, prefix length {prefix_len}")
                return

            req_gamma = max(1, int(request.get("gamma", self.args.gamma)))
            verify_method = str(
                request.get("verify_method", getattr(self.args, "verify_method", "rejection"))
            ).lower()
            if tail_only:
                tail_offset = 1 if has_bridge_token else 0
                draft_tokens = x[:, tail_offset:tail_offset + req_gamma]
            else:
                draft_tokens = x[:, prefix_len:prefix_len + req_gamma]
            target_rows = torch.cat(
                [
                    cache._prob_history[:, prefix_len + i - 1, :self.vocab_size]
                    for i in range(req_gamma)
                ]
                + [cache._prob_history[:, -1, :self.vocab_size]],
                dim=0,
            ).float()
            if verify_method == "rejection":
                sparse_ids, sparse_probs = decode_sparse_block(
                    request.get("draft_prob_block"),
                    device=target_model.device,
                    vocab_size=self.vocab_size,
                )
                generator = sampling_generators.get(proc_id)
                if generator is None:
                    generator = make_generator(
                        int(request.get("sampling_seed", getattr(self, "seed", 0))),
                        sampling_device,
                    )
                    sampling_generators[proc_id] = generator
                accepted_cnt, new_token = rejection_sample(
                    draft_tokens,
                    target_rows,
                    sparse_ids,
                    sparse_probs,
                    generator=generator,
                )
            elif verify_method == "greedy":
                accepted_cnt = greedy_accept_count(draft_tokens, target_rows[:-1])
                new_token = torch.argmax(target_rows[accepted_cnt], dim=-1).reshape(1)
            else:
                raise ValueError(f"unknown verify_method: {verify_method!r}")
            accepted_len = prefix_len + accepted_cnt
            new_token = new_token.reshape(1, 1)

            # Keep only accepted prefix in target cache.
            # final_token will be consumed in the next verify call together with new draft tokens.
            cache.rollback(accepted_len)
            if should_offload_target_cache("verify", pid=proc_id):
                cache._past_key_values = move_dynamic_cache_to(cache._past_key_values, "cpu")

            response_queues[proc_id].put({
                "accepted": accepted_len,
                "final_token": int(new_token.item()),
                "verify_ms": verify_s * 1000,
                **io_stall.fields(),
                **gamma_control.finish(proc_id, accepted=accepted_cnt,
                    proposed=req_gamma, request=request, verify_s=verify_s),
            })

            # Update accept statistics
            accept_stats[proc_id][0] += accepted_len - prefix_len
            accept_stats[proc_id][1] += req_gamma

        def schedule_tasks(task_type):
            schedule = ["short"] * 3 + ["mid"] * 2 + ["long"]
            for category in schedule:
                batch = []
                while len(batch) < 1 and not task_queues[task_type][category].empty():
                    batch.append(task_queues[task_type][category].get())
                for req in batch:
                    if energy_service is not None:
                        energy_service.enter_active()
                    try:
                        handle_request(req)
                    finally:
                        if energy_service is not None:
                            energy_service.exit_active()

        def compute_priority(req, accept_stats, alpha=1, beta=1):
            proc_id = req["proc_id"]
            lag = req["lag"]
            elapsed = time.time() - req["current_time"]

            if req["task_type"] == "prefill":
                lamda = 0.01
            else:
                lamda = 0.001

            # 防止除以0
            if proc_id not in accept_stats or accept_stats[proc_id][1] == 0:
                accept_prob = 1.0
            else:
                accept_prob = accept_stats[proc_id][0] / accept_stats[proc_id][1]
            if accept_prob <= 0:
                accept_prob = 1.0

            return (-alpha * (lag + self.args.gamma * random.uniform(1e-10, 1.0)) / accept_prob +
                    beta * (math.exp(lamda * elapsed) - 1))

        # 时间监控
        last_prefill_time = time.time()

        try:
            energy_campaign_started = self._start_energy_campaign(
                energy_service,
                metadata={"worker_mode": "legacy_target"},
            )
            while True:
                try:
                    while True:
                        request = request_queue.get(timeout=0.01)
                        if request is None:
                            return
                        category = get_length_category(request["prefix_len"])
                        # task_type = request.get("type", "verify")
                        task_type = request["task_type"]
                        task_queues[task_type][category].put(request)
                except queue.Empty:
                    pass

                # Priority-based sorting before scheduling
                for task_type in ["verify", "prefill"]:
                    for category in task_queues[task_type]:
                        items = []
                        while not task_queues[task_type][category].empty():
                            items.append(task_queues[task_type][category].get())
                        items.sort(key=lambda req: compute_priority(req, accept_stats), reverse=True)
                        for item in items:
                            task_queues[task_type][category].put(item)

                has_verify = any(not q.empty() for q in task_queues["verify"].values())
                has_prefill = any(not q.empty() for q in task_queues["prefill"].values())

                # 若仅有 verify 任务，必须始终可调度；否则会在启动超过 10s 后饿死 verify。
                if has_verify and ((time.time() - last_prefill_time) < 10 or not has_prefill):
                    schedule_tasks("verify")
                    last_prefill_time = time.time()
                elif has_prefill:
                    schedule_tasks("prefill")
                    last_prefill_time = time.time()
                else:
                    time.sleep(0.01)
        finally:
            self._stop_energy_campaign(
                energy_service,
                energy_campaign_started,
                metadata={"worker_mode": "legacy_target"},
            )
            if energy_service is not None:
                energy_service.shutdown()

    # ----------------------------------------------------------------------
    # Target-side process – batch prefill / verify 版本
    # ----------------------------------------------------------------------
    def persist_target_metrics(self, status, *, error=None):
        metrics_dir = getattr(self.args, "exp_name", None)
        if not metrics_dir:
            return
        payload = dict(self.last_generation_metrics)
        scheduler = dict(payload.get("fastsd_scheduler", {}))
        device = self._service_target_device()
        scheduler.update(target_backend=device_type(device), metrics_status=status)
        if error is not None:
            scheduler["worker_error"] = f"{type(error).__name__}: {error}"
        payload["fastsd_scheduler"] = scheduler
        try:
            replace_json(os.path.join(metrics_dir, "scheduler_metrics.json"), payload)
        except (OSError, RuntimeError, ValueError) as exc:
            self.color_print(f"[FASTSD] failed to persist scheduler metrics: {exc}", 2)

    @torch.no_grad()
    def run_target_process_autoregressive(self, tokenizer, request_queue, response_queues):
        """Run continuous batches of prompt chunks and one-token AR decode steps."""
        from .attention_backend import PAGED_BACKENDS, probe_paged_attention, require_attention_backend
        from .paged_kv import make_paged_pool

        batch_size = int(self.args.batch_size)
        token_budget = int(self.args.token_budget)
        chunk_size = int(self.args.prefill_chunk_quantum)
        if min(batch_size, token_budget, chunk_size) <= 0:
            raise ValueError("AR batch size, token budget and prefill chunk size must be positive")
        self.color_print(f"Loading AR target model: {self.args.target_model}", 3)
        target_model = self._load_target_model_for_service(
            self.args.target_model, self._service_target_device()
        )
        tp_devices = getattr(target_model, "tp_devices", ())
        cuda_tp = getattr(self, "_cuda_tp", None)
        model_device = target_model.device if tp_devices or cuda_tp else next(target_model.parameters()).device
        use_varlen = bool(tp_devices or cuda_tp or supports_varlen_model(target_model))
        attention_backend = self.args.target_attention_backend
        tp_size, tp_gpus = configured_tp(self.args)
        paged = attention_backend in PAGED_BACKENDS
        activation_mode = getattr(self.args, "kv_residency_activation", None) or "eager"
        if target_cache_offload_disabled():
            activation_mode = "bypass"
        if not use_varlen:
            require_full_attention(target_model)
        if paged:
            if not use_varlen or cuda_tp or int(self.args.kv_residency_budget_mb) <= 0 or activation_mode == "bypass":
                raise ValueError("AR paged attention requires single-process execution and an active KV budget")
            require_attention_backend(attention_backend, device=model_device, dtype=target_model.dtype)
            config = target_model.config
            for device in tp_devices or (model_device,):
                probe_paged_attention(
                    attention_backend, device=device, dtype=target_model.dtype,
                    query_heads=config.num_attention_heads // tp_size,
                    kv_heads=config.num_key_value_heads // tp_size,
                    head_dim=getattr(target_model.model.layers[0].self_attn, "head_dim",
                                     config.hidden_size // config.num_attention_heads),
                )
        cache = KVCacheModel_batching(target_model,
                                     temperature=getattr(self.args, "temp", 0.0),
                                     top_k=getattr(self.args, "top_k", 0),
                                     top_p=getattr(self.args, "top_p", 1.0),
                                     attention_backend=self.args.target_attention_backend)
        kv_budget_bytes = int(getattr(self.args, "kv_residency_budget_mb", 0)) * 1024 ** 2
        paged_pool = make_paged_pool(target_model, self.args, tp_size=tp_size) if paged else None
        if paged_pool is not None:
            cache.paged_pool = paged_pool
            cache._attention_backend_checked = True
            kv_budget_bytes = paged_pool.capacity * paged_pool.block_bytes
        residency = ResidencyManager(
            budget_bytes=kv_budget_bytes,
            headroom_bytes=int(float(getattr(self.args, "kv_headroom_mb", 512.0)) * 1024 ** 2),
            victim_policy="lru",
            activation_mode=activation_mode,
        )
        kv_bytes_per_token = None
        if residency.enabled:
            cfg = target_model.config
            layers = int(getattr(cfg, "num_hidden_layers", 0) or 0)
            kv_heads = int(getattr(cfg, "num_key_value_heads", 0) or getattr(cfg, "num_attention_heads", 1))
            head_dim = int(getattr(cfg, "head_dim", 0) or (cfg.hidden_size // cfg.num_attention_heads))
            dtype_bytes = torch.finfo(target_model.dtype).bits // 8
            kv_bytes_per_token = (paged_pool.bytes_per_token if paged_pool is not None
                                  else 2 * layers * kv_heads * head_dim * dtype_bytes)

        def kv_bytes_for(tokens):
            return paged_pool.rounded_bytes(tokens) if paged_pool is not None else tokens * kv_bytes_per_token
        cache.bounded_probabilities = True
        cache.greedy_ar = getattr(self.args, "temp", 0.0) == 0
        cache.vocab_size = target_model.config.vocab_size
        forward_varlen = cuda_tp.forward if cuda_tp else varlen_generate
        max_default = int(self.args.max_tokens)
        eos_ids = getattr(self.args, "eos_token_ids", None) or tokenizer.eos_token_id
        eos_set = {int(eos_ids)} if isinstance(eos_ids, int) else set(eos_ids or [])
        tokenize_options = {}
        if hasattr(self.args, "ar_add_special_tokens"):
            tokenize_options["add_special_tokens"] = self.args.ar_add_special_tokens
        runtime = accelerator_runtime(model_device) if is_accelerator(model_device) else None
        stream = runtime.current_stream(model_device) if runtime is not None else None
        transfers = CacheTransferManager(
            model_device, enabled=bool(getattr(self.args, "async_kv_transfer", True)),
            pinned_pool_bytes=int(getattr(self.args, "pinned_pool_mb", 128)) * 1024 ** 2,
            chunk_bytes=int(getattr(self.args, "kv_prefetch_chunk_kb", 4096)) * 1024,
            warmup_pool=False,
        ) if residency.enabled else None
        energy_service = self._maybe_start_energy_service()
        energy_metadata = {"worker_mode": "autoregressive_target"}
        energy_campaign_started = self._start_energy_campaign(energy_service, metadata=energy_metadata)
        metrics = self.last_generation_metrics["fastsd_scheduler"] = {
            "target_mode": "ar", "target_runtime": "cloud_service", "target_model": str(self.args.target_model),
            "ar_scheduler": "fifo_continuous_batching", "batch_size": batch_size,
            "scheduler": "fifo", "batch_planner": "fifo", "continuous_batching": True,
            "token_budget": token_budget, "ar_prefill_chunk_tokens": chunk_size,
            "kv_batch_mode": "paged" if paged_pool is not None else "varlen" if use_varlen else "padded",
            "ar_forward_count": 0, "ar_multi_request_forwards": 0, "ar_mixed_forwards": 0,
            "ar_prefill_tokens": 0, "ar_decode_tokens": 0, "ar_peak_batch_size": 0,
            "ar_peak_batch_tokens": 0, "campaign_start_monotonic_s": time.monotonic(),
            "kv_residency_budget_mb": int(getattr(self.args, "kv_residency_budget_mb", 0)),
            "kv_bytes_per_token": kv_bytes_per_token,
            "ar_sampling": "greedy" if cache.greedy_ar else "multinomial", "kv_eos_releases": 0,
            "peak_cache_sessions": 0,
            "target_attention_backend": self.args.target_attention_backend if use_varlen else None,
            "target_device": str(model_device), "target_dtype": str(target_model.dtype),
            "target_npu_indices": target_npu_indices(model_device, tp_devices, tp_gpus),
        }
        if paged_pool is not None:
            metrics.update(kv_block_tokens=paged_pool.block_tokens, kv_pool_bytes=kv_budget_bytes,
                           kv_budget_effective_bytes=kv_budget_bytes, target_attention_preflight_passed=True)
        metrics["kv_residency"] = residency.stats()
        self.persist_target_metrics("running")
        ready_callback = getattr(self, "_service_ready_callback", None)
        window_round = bool(DIAG.final_dir) or os.environ.get("FASTSD_WINDOW_ROUND") == "1"
        cancel_path = (os.path.join(self.args.exp_name, "window-cancel")
                       if os.environ.get("FASTSD_WINDOW_ROUND") == "1" else None)
        if window_round:
            DIAG.start_kv_io_trace()
            DIAG.gpu_init(torch, model_device)

        @dataclass
        class RequestState:
            key: str
            prompt: torch.Tensor
            limit: int
            stream_first_token: bool
            enqueued_ns: int | None
            task_id: str = ""
            offset: int = 0
            output_ids: list[int] = field(default_factory=list)
            started_ns: int | None = None
            first_token_ns: int | None = None
            last_kv_use: float = 0.0
            last_kv_tick: int = -1
            stream_tokens: bool = False

            @property
            def queue_wait_ms(self):
                if self.started_ns is not None and self.enqueued_ns is not None:
                    return (self.started_ns - self.enqueued_ns) / 1e6
                return None

        def send_error(key, exc, wait_ms=None):
            response_queues[key].put({
                "status": "error", "success": False, "error": f"{type(exc).__name__}: {exc}",
                "queue_wait_ms": wait_ms, **IO_STALL_NOT_APPLICABLE,
            })

        def release_cache(key, *, eos=False):
            cache.reset(key)
            record = residency.release(key)
            if eos:
                metrics["kv_eos_releases"] += 1
                if window_round:
                    DIAG.emit("window_kv_activity", reason="eos", releases=1,
                              released_gpu_bytes=record.gpu_nbytes if record and record.state == GPU_RESIDENT else 0)
            if transfers is not None:
                transfers.release_cache(owner=key)
            if cuda_tp is not None and not cuda_tp.failed:
                cuda_tp.send("drop", key)

        tick = 0

        def record_cache(state):
            current = cache._past_key_values[state.key]
            record = residency.note_created(
                state.key, valid_len=int(current.get_seq_length()), bytes_per_token=kv_bytes_per_token,
                version=state.last_kv_tick, cache=current,
            )
            residency.note_used(state.key, state.last_kv_tick)
            record.last_used_time = state.last_kv_use

        def evict_cache(pid):
            record = residency.get(pid)
            reclaimed_bytes = record.gpu_nbytes
            current = cache._past_key_values[pid]
            snapshot = CacheSnapshot.capture(current, content_version=record.version, owner=pid)
            residency.transition(pid, EVICTION_PENDING)
            try:
                transfers.mark_computed(current, producer_stream=stream)
                moved = transfers.submit_d2h(snapshot).destination_cache
            except Exception:
                residency.force_state(pid, GPU_RESIDENT)
                metrics["kv_residency_eviction_errors"] = metrics.get("kv_residency_eviction_errors", 0) + 1
                return 0
            if cuda_tp is not None:
                cuda_tp.send("evict", pid, record.valid_len, id(moved))
            cache._past_key_values[pid] = moved
            transfers.retain_cache(moved, owner=pid)
            cache._prob_history.pop(pid, None)  # AR only consumes this forward's last logit.
            cache._prob_start.pop(pid, None)
            record.cpu_cache = moved
            record.gpu_cache = None
            residency.transition(pid, CPU_RESIDENT)
            residency.counters["evictions"] += 1
            if window_round:
                DIAG.emit("window_kv_activity", evictions=1, evicted_bytes=record.nbytes,
                          reason="demand_budget")
            return reclaimed_bytes

        def prepare_residency(batch):
            selected = {state.key for state, _ in batch}
            extra = 0
            for state, residual in batch:
                record = residency.get(state.key)
                current = cache._past_key_values.get(state.key)
                cached = int(current.get_seq_length()) if current is not None else 0
                before = kv_bytes_for(cached)
                if record is not None and record.state == CPU_RESIDENT:
                    before = 0
                extra += kv_bytes_for(cached + residual.numel()) - before
            # The paged pool is preallocated. Device free memory does not
            # represent how many of its slots can be reused.
            free = None
            if runtime is not None and paged_pool is None:
                devices = tp_gpus if cuda_tp else tp_devices or (model_device,)
                free = len(devices) * min(runtime.mem_get_info(device)[0] for device in devices)
            residency.mark_started()
            residency.update_pressure(residency.used_bytes(), guard_free_bytes=free)
            needed = residency.deficit_bytes(extra, guard_free_bytes=free)
            if needed > 0:
                for pid in residency.rank_victims(tick, exclude=selected):
                    needed -= evict_cache(pid)
                    if needed <= 0:
                        break
            if paged_pool is not None and paged_pool.available_bytes() < extra:
                transfers.drain_paged_offloads(paged_pool)

        def ar_forward(callback, *args, **kwargs):
            if not DIAG.kv_io_traced or stream is None:
                return callback(*args, **kwargs)
            start = runtime.Event(enable_timing=True)
            end = runtime.Event(enable_timing=True)
            start.record(stream)
            result = callback(*args, **kwargs)
            end.record(stream)
            DIAG.gpu_span("target_forward", start, end)
            return result

        def record_forward(rows, tokens, started):
            metrics["peak_cache_sessions"] = max(metrics["peak_cache_sessions"], len(cache._past_key_values))
            decode_rows = sum(bool(state.output_ids) for state, _ in rows)
            prefill_rows = len(rows) - decode_rows
            prefill_tokens = sum(residual.numel() for state, residual in rows if not state.output_ids)
            metrics["ar_forward_count"] += 1
            metrics["ar_multi_request_forwards"] += int(len(rows) > 1)
            metrics["ar_mixed_forwards"] += int(bool(decode_rows and prefill_rows))
            metrics["ar_peak_batch_size"] = max(metrics["ar_peak_batch_size"], len(rows))
            metrics["ar_peak_batch_tokens"] = max(metrics["ar_peak_batch_tokens"], tokens)
            metrics["ar_prefill_tokens"] += prefill_tokens
            metrics["ar_decode_tokens"] += decode_rows
            if window_round:
                DIAG.emit("window_forward_done", batch_size=len(rows), batch_tokens=tokens,
                          ar_decode_rows=decode_rows, ar_prefill_rows=prefill_rows,
                          ar_prefill_tokens=prefill_tokens,
                          forward_host_ms=(time.perf_counter() - started) * 1000)

        active = deque()
        closing = False
        last_metrics_persist = time.monotonic()
        try:
            if ready_callback is not None:
                ready_callback()
            while active or not closing:
                if cancel_path and os.path.isfile(cancel_path):
                    break
                while not closing and len(active) < batch_size:
                    try:
                        req = request_queue.get_nowait() if active else request_queue.get()
                    except queue.Empty:
                        break
                    if req is None:
                        closing = True
                        if cancel_path and os.path.isfile(cancel_path):
                            active.clear()
                        break
                    key = req.get("response_key", req.get("proc_id"))
                    try:
                        prompt = tokenizer(str(req.get("prompt", "")), return_tensors="pt",
                                           **tokenize_options)["input_ids"].reshape(-1)
                        if prompt.numel() == 0:
                            raise ValueError("prompt must contain at least one token")
                        limit = max(1, int(req.get("max_tokens", max_default)))
                        if max_default > 0:
                            limit = min(limit, max_default)
                        if paged_pool is not None and kv_bytes_for(prompt.numel() + limit - 1) > kv_budget_bytes:
                            raise ValueError("AR prompt plus requested generation exceeds the paged KV capacity")
                        active.append(RequestState(key, prompt, limit, bool(req.get("stream_first_token")),
                                                   req.get("_ar_enqueued_monotonic_ns"), req.get("task_id", ""),
                                                   stream_tokens=bool(req.get("stream_tokens"))))
                    except Exception as exc:
                        send_error(key, exc)
                if not active:
                    continue

                # Admit only a prefix of the arrival queue. A smaller row
                # cannot bypass the head when padded or KV capacity runs out.
                batch = []
                tick += 1
                remaining = token_budget
                remaining_kv = kv_budget_bytes
                # Padded fresh and cached rows are separate forwards. Track
                # each group's maximum query width when reserving tokens.
                padded_shapes = {}
                while active and remaining:
                    state = active[0]
                    decode = bool(state.output_ids)
                    count = 1 if decode else min(chunk_size, remaining, state.prompt.numel() - state.offset)
                    fresh = state.offset == 0
                    if not use_varlen:
                        rows, width = padded_shapes.get(fresh, (0, 0))
                        max_width = (remaining + rows * width) // (rows + 1)
                        if max_width < max(1, width):
                            break
                        count = min(count, max_width)
                    if residency.enabled and kv_bytes_per_token:
                        current = cache._past_key_values.get(state.key)
                        cached = int(current.get_seq_length()) if current is not None else 0
                        if paged_pool is not None:
                            room = remaining_kv // paged_pool.block_bytes * paged_pool.block_tokens - cached
                        else:
                            room = remaining_kv // kv_bytes_per_token - cached
                        if room < 1 and batch:
                            break
                        # Keep the existing single-sequence escape hatch for
                        # a nonpaged request larger than its residency budget.
                        count = min(count, max(1, room))
                        remaining_kv -= kv_bytes_for(cached + count)
                    residual = (state.prompt.new_tensor([state.output_ids[-1]]) if decode
                                else state.prompt[state.offset:state.offset + count])
                    batch.append((active.popleft(), residual))
                    if use_varlen:
                        remaining -= count
                    else:
                        new_width = max(width, count)
                        remaining -= (rows + 1) * new_width - rows * width
                        padded_shapes[fresh] = (rows + 1, new_width)

                started_ns = time.monotonic_ns()
                for state, _ in batch:
                    if state.started_ns is None:
                        state.started_ns = started_ns
                if energy_service is not None:
                    energy_service.enter_active()
                leases = []

                try:
                    if residency.enabled:
                        prepare_residency(batch)
                        for pid in residency.pending_restore([state.key for state, _ in batch]):
                            record = residency.get(pid)
                            snapshot = CacheSnapshot.capture(record.cpu_cache, content_version=record.version, owner=pid)
                            residency.transition(pid, RESTORE_PENDING)
                            ticket = transfers.submit_h2d(snapshot, purpose="demand")
                            lease = transfers.bind_to_consumer(ticket, compute_stream=stream)
                            leases.append(lease)
                            cache._past_key_values[pid] = lease.cache
                            transfers.retain_cache(lease.cache, owner=pid)
                            record.gpu_cache = lease.cache
                            record.cpu_cache = None
                            residency.transition(pid, GPU_RESIDENT)
                            residency.counters["restores"] += 1
                            if window_round:
                                DIAG.emit("window_kv_activity", restores=1)
                    if use_varlen:
                        # All AR steps need just the final-position logits for
                        # each row, including when decode and prefill share a batch.
                        forward_start = time.perf_counter()
                        sequences = ar_forward(
                            forward_varlen, cache, target_model, [residual for _, residual in batch],
                            [state.key for state, _ in batch], None, is_prefill=True,
                            sample_next=not cache.greedy_ar,
                        )
                        tokens = torch.stack([sequence[-1] for sequence in sequences]).tolist()
                        record_forward(batch, token_budget - remaining, forward_start)
                    else:
                        # The padded backend accepts full prefixes and executes
                        # fresh and cached rows in separate model forwards.
                        tokens = [None] * len(batch)
                        for fresh in (False, True):
                            rows = [i for i, (state, _) in enumerate(batch)
                                    if (state.offset == 0) == fresh]
                            if not rows:
                                continue
                            prefixes = []
                            for i in rows:
                                state, residual = batch[i]
                                prefix = (torch.cat((state.prompt, state.prompt.new_tensor(state.output_ids)))
                                          if state.output_ids else state.prompt[:state.offset + residual.numel()])
                                prefixes.append(prefix)
                            padded = torch.nn.utils.rnn.pad_sequence(
                                prefixes, batch_first=True, padding_value=tokenizer.pad_token_id,
                            ).to(model_device)
                            forward_start = time.perf_counter()
                            sequences = ar_forward(
                                cache.generate, padded, 1, [batch[i][0].key for i in rows], tokenizer.pad_token_id,
                                is_prefill=fresh, input_lens=[prefix.numel() for prefix in prefixes],
                                sample_next=not cache.greedy_ar,
                            )
                            for i, token in zip(rows, torch.stack([seq[-1] for seq in sequences]).tolist(), strict=True):
                                tokens[i] = token
                            selected = [batch[i] for i in rows]
                            record_forward(selected, len(rows) * max(residual.numel() for _, residual in selected),
                                           forward_start)
                except Exception as exc:
                    if cuda_tp is not None and cuda_tp.failed:
                        raise
                    for state, _ in batch:
                        release_cache(state.key)
                        send_error(state.key, exc, state.queue_wait_ms)
                    continue
                finally:
                    for lease in leases:
                        transfers.release_consumer(lease, compute_stream=stream)
                    if energy_service is not None:
                        energy_service.exit_active()

                if residency.enabled:
                    now = time.monotonic()
                    for state, _ in batch:
                        state.last_kv_use = now
                        state.last_kv_tick = tick
                        if residency.active:
                            record_cache(state)
                    if residency.active:
                        used_bytes = residency.used_bytes()
                        transfers.collect()
                    else:
                        used_bytes = sum(int(value.get_seq_length()) for value in cache._past_key_values.values()) * kv_bytes_per_token
                    metrics["max_gpu_resident_kv_bytes"] = max(metrics.get("max_gpu_resident_kv_bytes", 0), used_bytes)
                    metrics["kv_residency"] = residency.stats()
                    if time.monotonic() - last_metrics_persist >= 2.0:
                        self.persist_target_metrics("running")
                        last_metrics_persist = time.monotonic()
                first_token_ns = time.monotonic_ns()
                completed = []
                unfinished = []
                for (state, residual), token in zip(batch, tokens, strict=True):
                    if not state.output_ids:
                        state.offset += residual.numel()
                        if state.offset < state.prompt.numel():
                            unfinished.append(state)
                            continue
                        state.first_token_ns = first_token_ns
                        if state.stream_first_token:
                            response_queues[state.key].put({"event": "ar_first_token", "token_id": token})
                    state.output_ids.append(token)
                    if state.stream_tokens:
                        output_event = {"event": "ar_token", "position": len(state.output_ids), "token_id": token}
                        if len(state.output_ids) == 1:
                            output_event["input_token_count"] = state.prompt.numel()
                        response_queues[state.key].put(output_event)
                    if token in eos_set or len(state.output_ids) >= state.limit:
                        completed.append(state)
                    else:
                        unfinished.append(state)
                # Partial prompts and decoders keep their original positions
                # ahead of the unserved suffix and newly arriving requests.
                active.extendleft(reversed(unfinished))
                # Publish all first-token notifications before decoding text or
                # freeing the KV cache for completed requests in this batch.
                for state in completed:
                    try:
                        result = {
                            "status": "ok", "success": True, "output_token_ids": state.output_ids,
                            "output_tokens": len(state.output_ids), "generated_tokens": len(state.output_ids),
                            "input_token_count": state.prompt.numel(),
                            "output_text": tokenizer.decode(state.output_ids, skip_special_tokens=True),
                            "queue_wait_ms": state.queue_wait_ms, "target_tp_size": tp_size,
                            "stop_reason": "eos" if state.output_ids[-1] in eos_set else "max_tokens",
                            "target_tp_gpus": tp_gpus, **IO_STALL_NOT_APPLICABLE,
                        }
                        if not (state.stream_first_token or state.stream_tokens):
                            ttft_ms = (state.first_token_ns - state.started_ns) / 1e6
                            e2e_ms = (first_token_ns - state.started_ns) / 1e6
                            result.update(ttft_ms=ttft_ms, e2e_ms=e2e_ms, request_e2e_ms=e2e_ms,
                                          tpot_ms=(e2e_ms - ttft_ms) / max(1, len(state.output_ids) - 1),
                                          tok_per_s=1000 * len(state.output_ids) / e2e_ms if e2e_ms > 0 else 0.0)
                        if window_round:
                            DIAG.emit("window_target_request_done", task_id=state.task_id)
                        response_queues[state.key].put(result)
                    except Exception as exc:
                        send_error(state.key, exc, state.queue_wait_ms)
                    finally:
                        release_cache(state.key, eos=state.output_ids[-1] in eos_set)
        finally:
            for key in list(cache._past_key_values):
                release_cache(key)
            if transfers is not None:
                transfers.close()
            self._stop_energy_campaign(energy_service, energy_campaign_started, metadata=energy_metadata)
            if energy_service is not None:
                energy_service.shutdown()
        metrics.update(
            campaign_end_monotonic_s=time.monotonic(),
            target_tp=target_tp_metrics(target_model, tp_size, tp_gpus),
            kv_residency=residency.stats(), cache_transfers=dict(transfers.metrics) if transfers is not None else {},
        )
        if paged_pool is not None:
            metrics["kv_peak_pages"] = paged_pool.peak_pages
        if window_round:
            DIAG.close()
        self.persist_target_metrics("draining" if cuda_tp else "complete")

    @torch.no_grad()
    def run_target_process_batching(self, tokenizer,
                                    request_queue,  # Draft → Target 公共队列
                                    response_queues):  # proc_id → Queue

        sched_mode = getattr(self.args, "server_sched_mode", "fastsd")
        fifo_baseline = sched_mode in {"standard_sd", "specedge"}
        fifo_planner = fifo_baseline or getattr(self.args, "batch_planner", None) == "standard_sd_fifo"
        prefetch_driven = sched_mode == "prefetch_driven"
        freeze_prefetch_batch = bool(getattr(self.args, "freeze_prefetch_batch", False))
        pools = None
        if getattr(self.args, "predicted_pool", False):
            pools = PredictedPools(self.args.batch_size, fifo=self.args.scheduler_policy == "fifo")
        activation_mode = getattr(self.args, "kv_residency_activation", None) or "eager"
        if target_cache_offload_disabled():
            activation_mode = "bypass"
        window_round = bool(DIAG.final_dir) or os.environ.get("FASTSD_WINDOW_ROUND") == "1"
        if window_round:
            DIAG.start_kv_io_trace()
        snapshot_cancel_path = (os.path.join(self.args.exp_name, "window-cancel")
                                if window_round and os.environ.get("FASTSD_TOKEN_SNAPSHOT") == "1" else None)

        def snapshot_stop_requested():
            return snapshot_cancel_path is not None and os.path.isfile(snapshot_cancel_path)

        if sched_mode not in {"fastsd", "prefetch_driven", "standard_sd", "specedge", "pipeline", "vanilla"}:
            raise ValueError(f"unknown server scheduler: {sched_mode}")
        validate_chain = getattr(self.args, "validate_chain", False)
        fast_validate = validate_chain and sched_mode == "fastsd"
        self.color_print(f"Loading target model: {self.args.target_model}", 3)
        target_model = self._load_target_model_for_service(
            self.args.target_model, self._service_target_device()
        )
        require_full_attention(target_model)
        tp_size, tp_gpus = configured_tp(self.args)
        tp_devices = getattr(target_model, "tp_devices", ())
        cuda_tp = getattr(self, "_cuda_tp", None)
        if prefetch_driven and cuda_tp is not None:
            raise ValueError("inline KV prefetch supports Ascend TP and single-device CUDA")
        eos_ids = getattr(self.args, "eos_token_ids", None)
        if eos_ids is None:
            generation_config = getattr(target_model, "generation_config", None)
            eos_ids = getattr(generation_config, "eos_token_id", None)
        if eos_ids is None:
            eos_ids = getattr(tokenizer, "eos_token_id", None)
        eos_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or ())
        compute_stream = None
        target_runtime = accelerator_runtime(target_model.device)
        from .attention_backend import (
            PACKED_BACKENDS, PAGED_BACKENDS, probe_npu_fused_attention,
            probe_paged_attention, require_attention_backend,
        )
        from .cache_views import transfer_views
        from .paged_kv import PagedAdmissionBudget, make_paged_pool
        from .target_compile import configure_target_compile
        attention_backend = getattr(self.args, "target_attention_backend", "sdpa_per_sequence")
        requested_kv_batch_mode = getattr(self.args, "kv_batch_mode", "varlen")
        paged = attention_backend in PAGED_BACKENDS
        if paged and (int(getattr(self.args, "kv_residency_budget_mb", 0)) <= 0 or activation_mode == "bypass"):
            raise ValueError("paged attention requires an active KV residency budget")
        if paged and cuda_tp is not None:
            raise ValueError("paged attention currently supports single-process targets, including Ascend TP")
        if paged and (sched_mode in {"fastsd", "prefetch_driven"} and getattr(self.args, "kv_prefetch", True)
                      and getattr(self.args, "kv_prefetch_implementation", "h1") != "h1"):
            raise ValueError("paged attention requires H1 when FastSD prefetch is enabled")
        if attention_backend in (*PACKED_BACKENDS, *PAGED_BACKENDS) and requested_kv_batch_mode != "varlen":
            raise ValueError(f"{attention_backend} requires --kv_batch_mode varlen")
        if requested_kv_batch_mode == "varlen" and not supports_varlen_model(target_model):
            raise ValueError(
                "--kv_batch_mode varlen requires a supported decoder layout (such as Llama); "
                "this model would require padding. Choose a compatible checkpoint "
                "or explicitly select --kv_batch_mode padded."
            )
        attention_info = require_attention_backend(attention_backend, device=target_model.device, dtype=target_model.dtype)
        for device in tp_devices or (target_model.device,):
            if paged or attention_backend == "npu_fused_varlen":
                config = target_model.config
                head_dim = getattr(target_model.model.layers[0].self_attn, "head_dim",
                                   config.hidden_size // config.num_attention_heads)
                probe_args = dict(device=device, dtype=target_model.dtype,
                                  query_heads=config.num_attention_heads // tp_size,
                                  kv_heads=config.num_key_value_heads // tp_size, head_dim=head_dim)
                if paged:
                    probe_paged_attention(attention_backend, **probe_args)
                else:
                    probe_npu_fused_attention(**probe_args)
                attention_info["target_attention_preflight_passed"] = True
            if (device.type == "npu"
                    and int(getattr(self.args, "kv_residency_budget_mb", 0)) > 0
                    and cuda_tp is None):
                if tp_devices:
                    # Peer preflight may leave the calling thread on the peer.
                    check_npu_kv_transport(device, primary_device=target_model.device)
                    target_runtime.set_device(target_model.device)
                else:
                    check_npu_kv_transport(device)
        paged_pool = make_paged_pool(target_model, self.args, tp_size=tp_size) if paged else None
        compile_mode = getattr(self.args, "target_compile", "eager")
        if compile_mode != "eager" and (requested_kv_batch_mode != "varlen" or cuda_tp is not None):
            raise ValueError("target compilation requires single-process varlen execution")
        compiled_mlp = configure_target_compile(compile_mode, target_model.device)
        if target_runtime is not None:
            if DIAG.kv_io_traced:
                DIAG.gpu_init(torch, target_model.device)
            compute_stream = target_runtime.Stream(device=target_model.device)
            compute_stream.wait_stream(target_runtime.current_stream(target_model.device))
        self.vocab_size = self.args.vocab_size
        energy_service = self._maybe_start_energy_service()
        energy_campaign_started = False

        # 批处理版 KVCache 管理器
        kv_cache_manager = KVCacheModel_batching(target_model,
                                        temperature=self.args.temp,
                                        top_k=self.args.top_k,
                                        top_p=self.args.top_p,
                                        attention_backend=attention_backend)
        kv_cache_manager.vocab_size = self.vocab_size
        kv_cache_manager.bounded_probabilities = True
        kv_cache_manager._attention_backend_checked = True
        kv_cache_manager.paged_pool = paged_pool
        kv_cache_manager.compiled_mlp = compiled_mlp
        # --------------------------- 队列与统计 ---------------------------
        # One control owner (this thread) mutates queues/WorkItems/scheduler
        # state; one executor thread runs forwards; one worker thread moves
        # KV caches.  See src/scheduler_runtime.py for the ownership contract.
        scheduler_state = {"wrr_cursor": 0, "current_cycle": 0}
        scheduler_metrics = {
            "target_runtime": "cloud_service",
            "iterations": 0,
            "used_tokens": 0,
            "plans": 0,
            "verify_slices": 0,
            "prefill_slices": 0,
            "partial_verify": 0,
            "partial_prefill": 0,
            "prefetch_ready_hit": 0,
            "prefetch_pending_hit": 0,
            "prefetch_demand_miss": 0,
            "prefetch_wasted": 0,
            "prefetch_fallback_to_demand": 0,
            # Track readiness and demand restores per task type in mixed plans.
            "prefetch_verify_ready_hit": 0,
            "prefetch_verify_pending_hit": 0,
            "prefetch_verify_demand_miss": 0,
            "prefetch_prefill_ready_hit": 0,
            "prefetch_prefill_pending_hit": 0,
            "prefetch_prefill_demand_miss": 0,
            "prefetch_claim_lead_ms_sum": 0.0,
            "prefetch_claim_lead_ms_max": 0.0,
            "prefetch_claims": 0,
            "prefetch_ready_by_horizon": {},
            "prefetch_pending_by_horizon": {},
            "prefetch_demand_miss_by_horizon": {},
            "prefetch_prefill_ready_by_horizon": {},
            "prefetch_prefill_pending_by_horizon": {},
            "prefetch_prediction_plans": 0,
            "prefetch_prediction_predicted": 0,
            "prefetch_prediction_actual": 0,
            "prefetch_prediction_hits": 0,
            "prefetch_prediction_misses": 0,
            "prefetch_prediction_wasted": 0,
            "batch_compute_samples": 0,
            "batch_compute_total_s": 0.0,
            "batch_compute_avg_s": 0.0,
            "prefetch_lookahead_rounds": PREFETCH_LOOKAHEAD_ROUNDS,
            "prefetch_prediction_by_horizon": {},
            "prefetch_refresh_count": 0,
            "lookahead_build_count": 0,
            "prediction_snapshots_consumed": 0,
            "actual_plans": 0,
            "prefetch_skipped_horizon": {},
            "prefetch_horizon_limit": PREFETCH_HORIZON_LIMIT,
            "prefetch_h2_max_pids": PREFETCH_H2_MAX_PIDS,
            "prefetch_before_submit": PREFETCH_BEFORE_SUBMIT,
            "wait_priority_config": {
                "formula": "piecewise" if WAIT_LINEAR_UNTIL_S > 0 else "exp",
                "lambda": WAIT_LAMBDA_DEFAULT,
                "linear_until_s": WAIT_LINEAR_UNTIL_S,
                "linear_alpha": WAIT_LINEAR_ALPHA,
            },
            "prefetch_plans": 0,
            "prefetch_hits": 0,
            "prefetch_misses": 0,
            "prefetch_evictions": 0,
            "prefetch_reserved_excluded": 0,
            "prefetch_empty_desired": 0,
            "prefetch_no_verify_candidates": 0,
            "prefetch_desired_unchanged": 0,
            "prefetch_intent_inflight": 0,
            "prefetch_retry": 0,
            "prefetch_retry_throttled": 0,
            "prefetch_noop": 0,
            "prefetch_async_submitted": 0,
            "prefetch_async_dropped": 0,
            "prefetch_async_completed": 0,
            "prefetch_async_moved": 0,
            "prefetch_async_failed": 0,
            "prefetch_async_skipped_stale": 0,
            "prefetch_async_superseded": 0,
            "prefetch_async_missing_cache": 0,
            "prefetch_pending_underflow": 0,
            "prefetch_async_last_error": None,
            "max_batch_kv_bytes": 0,
            "max_gpu_resident_kv_bytes": 0,
            "max_total_kv_plus_prefetch_bytes": 0,
            "max_prefetch_reserved_bytes": 0,
            "residency_pressure_samples": 0,
            "residency_pressure_guard_trips": 0,
            "residency_used_bytes_sum": 0,
            "residency_used_bytes_max": 0,
            "max_active_batch_sequences": 0,
            "finished_work_items_removed": 0,
            "empty_plans": 0,
            "empty_plans_with_live_work": 0,
            "idle_waits": 0,
            "incoming_during_forward": 0,
            "shutdown_inflight_timeout": 0,
            "shutdown_drained_plans": 0,
            "shutdown_terminated_work_items": 0,
            "timing_updates": 0,
            "timing_ready_prefill_forwards": 0,
            "prefill_cancels": 0,
            "prefill_cancels_deferred": 0,
        }
        self.last_generation_metrics["fastsd_scheduler"] = scheduler_metrics
        sampling_device = seeded_sampling_device(target_model.device)
        scheduler_metrics["sampling_device"] = str(sampling_device)
        scheduler_metrics["target_device"] = str(target_model.device)
        scheduler_metrics["target_dtype"] = str(target_model.dtype)
        scheduler_metrics.update(attention_info, target_compile=compile_mode)
        if paged:
            scheduler_metrics.update(kv_block_tokens=paged_pool.block_tokens,
                                     kv_pool_bytes=paged_pool.capacity * paged_pool.block_bytes)
        scheduler_metrics["target_npu_indices"] = target_npu_indices(target_model.device, tp_devices, tp_gpus)
        scheduler_metrics["target_model"] = str(self.args.target_model)
        task_queues = SchedulerQueues(scheduler_metrics)
        work_items = {}
        pending_prefill_timing = {}
        pending_prefill_cancel = set()
        accept_stats = defaultdict(lambda: [0, 1])  # {proc_id: [accepted_sum, total_sum]}
        # The executor updates acceptance statistics while the control owner
        # may be planning a lookahead; the planner always reads a copy.
        accept_stats_lock = threading.Lock()
        accept_stats_version = [0]
        committed_prefix_tokens = {}  # {proc_id: List[int]} for debug context display
        sampling_generators = {}  # session/proc id -> target-side rejection RNG
        gamma_control = None if sched_mode == "specedge" else self._gamma_controller()
        batch_cost = BatchCostModel()
        batch_cost_lock = threading.RLock()
        length_classifier = (TaskLengthClassifier()
                             if not fifo_planner and (sched_mode == "fastsd" or prefetch_driven) else None)
        residency = CacheResidency()
        # Explicit-budget placement policy.  budget_bytes == 0 keeps every
        # cache on the GPU and never runs the transfer machinery at all.
        residency_manager = ResidencyManager(
            budget_bytes=int(getattr(self.args, "kv_residency_budget_mb", 0)) * 1024 ** 2,
            headroom_bytes=int(float(getattr(self.args, "kv_headroom_mb", 512.0)) * 1024 ** 2),
            victim_policy=getattr(
                self.args, "kv_residency_victim_policy",
                "lru" if fifo_baseline else "cost_minus_idle_descending"
            ),
            activation_mode=activation_mode,
            seed=self.args.seed,
        )
        if prefetch_driven and not residency_manager.active:
            raise ValueError("prefetch_driven requires a positive residency budget and KV offloading")
        plan_sequence = {"tick": 0}
        validate_fifo = fast_validate and self.args.scheduler_policy == "fifo"
        decision_samples = {"plan_ms": [], "lookahead_ms": []}
        prefetch_requested = bool(getattr(self.args, "kv_prefetch", True))
        pool_ready_first = prefetch_requested and pools is not None and not pools.fifo
        fastsd_prefetch = (sched_mode == "fastsd" or prefetch_driven) and prefetch_requested
        scheduler_metrics["kv_prefetch_requested"] = prefetch_requested
        if fifo_planner or sched_mode == "fastsd":
            scheduler_metrics["batch_planner"] = "standard_sd_fifo" if fifo_planner else ("fifo" if validate_fifo else "robin")
        if not prefetch_requested:
            scheduler_metrics.update(kv_prefetch_effective_mode="disabled", predictive_kv_prefetch=False)
        prefetch_implementation = (
            getattr(self.args, "kv_prefetch_implementation", "h1")
            if fastsd_prefetch else "disabled"
        )
        use_h1_prefetch = (fastsd_prefetch and prefetch_implementation == "h1"
                           and (not prefetch_driven or is_accelerator(target_model.device)))
        # Distributed CUDA H1 submits copies through the rank coordinator.
        local_budget_prefetch = use_h1_prefetch and cuda_tp is None and not prefetch_driven
        async_pool_budget = local_budget_prefetch and pool_ready_first
        # Paged destinations share physical blocks with demand. Varlen H1
        # has its own allocation cap, independent of the live KV budget.
        separate_h1 = async_pool_budget and not paged
        # A single non-paged consumer stream can depend directly on the H1 fence.
        # Paged reclaim and TP need host-visible completion on every shard.
        # Forward admission never fences the compute stream on an unfinished
        # speculative copy.  A pending candidate is retired by ``claim`` and
        # the normal demand-restore path supplies the cache synchronously.
        stream_wait_h1 = False
        session_lookahead_requested = bool(getattr(self.args, "prefetch_session_lookahead", False))
        session_lookahead = session_lookahead_requested and local_budget_prefetch and residency_manager.active
        scheduler_metrics.update(prefetch_session_lookahead_requested=session_lookahead_requested,
                                 prefetch_session_lookahead=session_lookahead,
                                 prefetch_session_predictions=0, prefetch_session_copies=0,
                                 prefetch_session_hits=0, device_ready_overdue_cold=0,
                                 prefetch_skipped_residency=0)
        h1_prefetch = None
        prefetch_reclaim = {"required_free": 0}
        budget_reclaim_lock = threading.Lock()
        forward_preempt_event = threading.Event()
        @contextmanager
        def forward_budget_context(proc_ids):
            """Admit forward without waiting behind speculative reclaim.

            Prefetch is speculative.  If its budget section is occupied when a
            ready forward arrives, discard unclaimed tickets and continue with
            the forward path immediately.  In-flight DMA remains fenced by the
            prefetcher and is reclaimed by its normal collector.
            """
            forward_preempt_event.set()
            if budget_reclaim_lock.acquire(blocking=False):
                try:
                    yield True
                finally:
                    budget_reclaim_lock.release()
                    forward_preempt_event.clear()
                return
            if h1_prefetch is not None:
                abandoned = h1_prefetch.abandon_unclaimed(keep_ready=proc_ids)
                if abandoned:
                    scheduler_metrics["prefetch_forward_abandons"] = (
                        scheduler_metrics.get("prefetch_forward_abandons", 0) + 1)
                    scheduler_metrics["prefetch_forward_abandoned_bytes"] = (
                        scheduler_metrics.get("prefetch_forward_abandoned_bytes", 0) + abandoned)
            scheduler_metrics["prefetch_forward_lock_contentions"] = (
                scheduler_metrics.get("prefetch_forward_lock_contentions", 0) + 1)
            # No lock is returned on contention.  Callers skip rebalance work
            # in this case, avoiding concurrent eviction with the prefetcher.
            try:
                yield False
            finally:
                if not budget_reclaim_lock.locked():
                    forward_preempt_event.clear()
        scheduler_metrics["kv_prefetch_implementation"] = prefetch_implementation
        if use_h1_prefetch:
            scheduler_metrics.update(prefetch_lookahead_rounds=1, prefetch_horizon_limit=1,
                                     prefetch_h2_max_pids=0, prefetch_before_submit=False,
                                     kv_prefetch_budget_mib=self.args.kv_prefetch_mb)
        cache_lock = residency.lock
        eviction_settled = threading.Condition(cache_lock)
        preloaded_gpu_pids = residency.resident
        # pids whose cache is currently owned by the executing batch (forward +
        # rollback window) or by an admitted-but-not-yet-forwarded plan. The
        # async prefetch worker must never touch these.
        active_pids = residency.active
        in_flight = {"plan": None, "job": None}
        eos_releases = set()
        batch_window = None
        if fast_validate and pools is None and self.args.validate_batch_wait_ms and self.args.validate_min_batch_size > 1:
            batch_window = ValidateBatchWindow(wait_ms=self.args.validate_batch_wait_ms,
                target=min(self.args.validate_min_batch_size, self.args.batch_size), token_budget=self.args.token_budget)

        def cancel_session(pid):
            if batch_window is not None:
                batch_window.expected.pop(pid, None)
            removed = set()
            for work_id, item in list(work_items.items()):
                if item.proc_id != pid or item.finished:
                    continue
                item.cancel_pending = True
                removed.add(work_id)
                work_items.pop(work_id, None)
                response_queues[item.response_key or pid].put({"error": "session released"})
            if removed:
                task_queues.remove_work_ids(removed)

        single_session = (sched_mode == "standard_sd") and self.args.batch_size == 1
        active_single_pid = None

        def cleanup_session(pid):
            """Discard a terminal session without copying its KV to the CPU."""
            nonlocal active_single_pid
            if pid == active_single_pid:
                active_single_pid = None
            with cache_lock:
                ticket = residency.retire_session_locked(pid)
                kv_cache_manager.reset(pid)
                transfers.release_cache(owner=pid)
                record = residency_manager.release(pid)
                if record is not None and record.state == EVICTION_PENDING:
                    eviction_settled.notify_all()
            if pid in eos_releases:
                eos_releases.remove(pid)
                scheduler_metrics["kv_eos_releases"] += 1
                if window_round:
                    DIAG.emit("window_kv_activity", reason="eos", releases=1,
                              released_gpu_bytes=record.gpu_nbytes if record and record.state == GPU_RESIDENT else 0)
            if cuda_tp is not None and not cuda_tp.failed:
                cuda_tp.send("drop", pid)
            if ticket is not None:
                if h1_prefetch is not None:
                    h1_prefetch.retire(ticket)
                else:
                    transfers.retire(ticket)
            with accept_stats_lock:
                accept_stats.pop(pid, None)
            for store in (committed_prefix_tokens, sampling_generators, pending_prefill_timing):
                store.pop(pid, None)
            if gamma_control is not None:
                gamma_control.forget(pid)
            pending_prefill_cancel.discard(pid)

        lifecycle = SessionLifecycle(
            cleanup=cleanup_session, cancel=cancel_session,
            protected=residency.protected_snapshot,
            busy=lambda: {item.proc_id for item in work_items.values() if not item.finished},
            reply=lambda key, payload: response_queues[key].put(payload),
            idle_timeout=float(getattr(self.args, "session_idle_timeout", 0.0)),
        )

        def update_session_metrics():
            scheduler_metrics["released_sessions"] = lifecycle.released
            scheduler_metrics["cache_sessions"] = len(kv_cache_manager._past_key_values)
            scheduler_metrics["probability_sessions"] = len(kv_cache_manager._prob_history)
            scheduler_metrics["peak_cache_sessions"] = max(
                scheduler_metrics.get("peak_cache_sessions", 0),
                scheduler_metrics["cache_sessions"],
            )

        def flush_session_releases():
            # BYPASS must not touch the transfer registry at all.
            if residency_manager.active:
                transfers.collect()
                if h1_prefetch is not None:
                    h1_prefetch.collect()
            lifecycle.sweep()
            update_session_metrics()

        def _safe_float(value, default=0.0) -> float:
            """Sanitize a request-sourced float: JSON can carry inf/NaN or
            non-numeric types, which must never reach arithmetic downstream."""
            try:
                f = float(value)
            except (TypeError, ValueError, OverflowError):
                return float(default)
            if not math.isfinite(f):
                return float(default)
            return f

        def _safe_int(value, default=0) -> int:
            """Sanitize a request-sourced integer field (gamma / prefix_len):
            bare int() on crafted values (1e999, 'abc') would crash the worker."""
            if isinstance(value, bool):
                return int(value)
            try:
                f = float(value)
            except (TypeError, ValueError, OverflowError):
                return int(default)
            if not math.isfinite(f) or abs(f) > 1e12:
                return int(default)
            return int(f)

        def _sampling_generator(pid, seed):
            """Return one persistent target RNG per logical decode session."""

            generator = sampling_generators.get(pid)
            if generator is None:
                # Do not replay the draft RNG stream for acceptance and correction.
                target_seed = int(seed) ^ 0x5A17C0DE if validate_chain or fifo_baseline else int(seed)
                generator = make_generator(target_seed, sampling_device)
                sampling_generators[pid] = generator
            return generator

        def _strict_duration(value, field: str) -> float:
            """Validate timing control values; never turn bad telemetry into RTT/2."""

            try:
                parsed = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{field} must be finite and non-negative") from exc
            if not math.isfinite(parsed) or parsed < 0.0:
                raise ValueError(f"{field} must be finite and non-negative")
            return parsed

        def apply_prefill_timing(control: dict) -> bool:
            """Atomically unlock the queued Prefill for one session."""

            pid = control.get("proc_id")
            local_prefill_s = _strict_duration(control.get("local_prefill_s"), "local_prefill_s")
            local_decode_s = _strict_duration(
                control.get("local_decode_per_token_s"), "local_decode_per_token_s"
            )
            gamma = _safe_int(control.get("prefill_gamma", control.get("m_i", 0)), default=0)
            if gamma <= 0 or gamma > int(getattr(self.args, "max_tokens", 400) or 400):
                raise ValueError("prefill timing gamma must be positive and within max_tokens")
            push_s = _strict_duration(control.get("push_s"), "push_s")
            update = {
                "local_prefill_s": local_prefill_s,
                "local_decode_per_token_s": local_decode_s,
                "prefill_gamma": gamma,
                "m_i": gamma,
                "push_s": push_s,
                "timing_ready": True,
                "timing_required": True,
            }
            target = next(
                (
                    item
                    for item in work_items.values()
                    if item.proc_id == pid and item.task_type == "prefill" and not item.finished
                ),
                None,
            )
            if target is None:
                # Queue FIFO normally means the initial request is already
                # present.  Keep an update that races ingress so it is applied
                # exactly once when that WorkItem is created.
                pending_prefill_timing[pid] = update
                scheduler_metrics["timing_updates"] += 1
                return False
            updated_request = dict(target.request)
            updated_request.update(update)
            target.request = updated_request
            scheduler_metrics["timing_updates"] += 1
            return True

        def apply_prefill_cancel(control: dict) -> bool:
            """Discard one failed timing-gated Prefill before it can execute.

            A cancel that matches a WorkItem already admitted into the running
            plan cannot tear down the in-flight forward.  It is deferred: the
            item is removed from the queues immediately, and the completion
            path drops its response after the executor returns.
            """

            pid = control.get("proc_id")
            task_id = str(control.get("task_id", ""))
            pending_prefill_timing.pop(pid, None)
            removed_ids, deferred = cancel_prefill_work_items(
                work_items=work_items,
                queues=task_queues,
                proc_id=pid,
                task_id=task_id,
            )
            if removed_ids:
                scheduler_metrics["prefill_cancels"] += len(removed_ids)
                scheduler_metrics["prefill_cancels_deferred"] += deferred
                return True

            # The cancel can race ahead of initial request ingress.  Remember
            # it once, and the ingress path below will drop exactly that
            # matching Prefill rather than creating an unexecutable WorkItem.
            pending_prefill_cancel.add(pid)
            scheduler_metrics["prefill_cancels"] += 1
            return False

        def token_repr(token_id: int) -> str:
            tok_id = int(token_id)
            piece = tokenizer.convert_ids_to_tokens(tok_id)
            if piece is None:
                piece = "<None>"
            # Human-readable view (escaped), e.g. '\n', '    ', '('
            text = tokenizer.decode([tok_id], skip_special_tokens=False)
            text_repr = repr(text)
            return f"{tok_id}(text={text_repr}, piece={piece})"

        def ids_text_repr(token_ids: list[int]) -> str:
            if not token_ids:
                return "''"
            text = tokenizer.decode(token_ids, skip_special_tokens=False)
            return repr(text)

        def target_free_memory():
            devices = tp_gpus if cuda_tp else tp_devices or (target_model.device,)
            # Every KV shard has the same number of heads. Express allocatable
            # KV as total bytes limited by the least-free device.
            return len(devices) * min(target_runtime.mem_get_info(device)[0] for device in devices)

        transfers = CacheTransferManager(
            target_model.device,
            enabled=bool(getattr(self.args, "async_kv_transfer", True)),
            pinned_pool_bytes=int(getattr(self.args, "pinned_pool_mb", 128)) * 1024 ** 2,
            mode=getattr(self.args, "kv_prefetch_mode", "overlap"),
            prefetch_bytes=self.args.kv_prefetch_mb * 1024 ** 2,
            chunk_bytes=int(getattr(self.args, "kv_prefetch_chunk_kb", 4096)) * 1024,
            speculative_chunk_bytes=int(getattr(self.args, "kv_prefetch_speculative_chunk_kb", 4096)) * 1024,
            headroom_bytes=int(getattr(self.args, "kv_headroom_mb", 512)) * 1024 ** 2,
            disturbance_budget=float(getattr(self.args, "kv_overlap_max_slowdown", 0.1)),
            adaptive_fallback=bool(getattr(self.args, "kv_overlap_auto_fallback", False)),
            rate_bytes_per_second=(
                float("inf") if float(getattr(self.args, "kv_prefetch_rate_mb_s", 0)) <= 0
                else float(getattr(self.args, "kv_prefetch_rate_mb_s")) * 1024 ** 2
            ),
            idle_rate_bytes_per_second=(
                float("inf") if float(getattr(self.args, "kv_prefetch_idle_rate_mb_s", 0)) <= 0
                else float(getattr(self.args, "kv_prefetch_idle_rate_mb_s")) * 1024 ** 2
            ),
            online_fraction=float(getattr(self.args, "kv_prefetch_online_fraction", 1.0)),
            event_pool_size=int(getattr(self.args, "kv_prefetch_event_pool_size", 256)),
            warmup_pool=False,
        )
        # The prefetch arena, pinned pool and copy streams are created only
        # when the residency manager enters ACTIVE; BYPASS allocates nothing.
        calibration_path = getattr(self.args, "kv_prefetch_calibration", None)
        if calibration_path and not (fifo_baseline or prefetch_driven) and not use_h1_prefetch:
            if target_model.device.type != "cuda":
                raise ValueError("legacy CUDA transfer calibration requires a CUDA target")
            gpu_uuid = (str(torch.cuda.get_device_properties(target_model.device).uuid)
                        if target_model.device.type == "cuda" else "cpu")
            transfers.load_calibration(calibration_path, context={
                "gpu_uuid": gpu_uuid,
                "model": os.path.realpath(str(self.args.target_model)),
                "dtype": str(target_model.dtype),
                "attention_backend": str(getattr(self.args, "target_attention_backend", "sdpa_per_sequence")),
                "forward_primitive": ("varlen_generate" if requested_kv_batch_mode == "varlen"
                                      else "KVCacheModel_batching"),
                "kv_batch_mode": requested_kv_batch_mode,
            })
        phase_leases = []
        phase_prefetch_tickets = []

        def acquire_cache(req):
            pid = req["proc_id"]
            if not residency_manager.active:
                # Management off: the cache is always on the GPU.
                with cache_lock:
                    return kv_cache_manager._past_key_values[pid]
            record = residency_manager.get(pid)
            if record is None or record.state == GPU_RESIDENT:
                # Resident fast path: one dict lookup, no ticket/event/lease.
                residency_manager.note_used(pid, plan_sequence["tick"])
                with cache_lock:
                    return kv_cache_manager._past_key_values[pid]
            with cache_lock:
                cache = kv_cache_manager._past_key_values[pid]
                snapshot = residency.snapshot_locked(pid, cache)
                ticket = req.pop("_cache_ticket", None)
            record = residency_manager.get(pid)
            if h1_prefetch is not None and (req.get("task_type") == "verify" or req.get("_planned_h1")):
                pending_before = scheduler_metrics["prefetch_pending_hit"]
                ticket = h1_prefetch.claim(pid, snapshot, stream_wait=stream_wait_h1)
                if scheduler_metrics["prefetch_pending_hit"] > pending_before:
                    kind = req["task_type"]
                    scheduler_metrics[f"prefetch_{kind}_pending_hit"] += 1
                    horizon_key = ("prefetch_pending_by_horizon" if kind == "verify"
                                   else "prefetch_prefill_pending_by_horizon")
                    bucket = scheduler_metrics[horizon_key].setdefault("1", {"pending": 0})
                    bucket["pending"] += 1
                if ticket is not None:
                    ready_cache = h1_prefetch.consume(ticket, compute_stream)
                    phase_prefetch_tickets.append(ticket)
                    if getattr(ticket, "_trace_id", None) is not None:
                        req["_final_prefetch_ticket"] = ticket
                    req["_io_restore_covered"] = True
                    with cache_lock:
                        kv_cache_manager._past_key_values[pid] = ready_cache
                        transfers.retain_cache(ready_cache, owner=pid)
                    residency_manager.transition(pid, RESTORE_PENDING)
                    record.gpu_cache = ready_cache
                    record.cpu_cache = None
                    residency_manager.transition(pid, GPU_RESIDENT)
                    if separate_h1:
                        h1_prefetch.promote(ticket)
                    residency_manager.note_used(pid, plan_sequence["tick"])
                    residency_manager.counters["restores"] += 1
                    if window_round:
                        DIAG.emit("window_kv_activity", restores=1)
                    residency_manager.counters["prefetch_claimed"] += 1
                    if ticket.wait_on_consume:
                        scheduler_metrics["validate_stream_waits"] += 1
                        return ready_cache
                    kind = req["task_type"]
                    key = f"prefetch_{kind}_ready_hit"
                    scheduler_metrics[key] += 1
                    horizon_key = ("prefetch_ready_by_horizon" if kind == "verify"
                                   else "prefetch_prefill_ready_by_horizon")
                    bucket = scheduler_metrics[horizon_key].setdefault("1", {"ready": 0})
                    bucket["ready"] += 1
                    return ready_cache
            if ticket is not None and not ticket.matches(snapshot):
                transfers.retire(ticket)
                ticket = None
            restored = record is not None and record.state != GPU_RESIDENT
            if ticket is None:
                if record is not None and record.state == EVICTION_PENDING:
                    # Planning must exclude these; never install a half-moved
                    # cache into a forward.
                    raise RuntimeError(f"session {pid!r} is being evicted")
                ticket = transfers.submit_h2d(snapshot, purpose="demand")
                if restored:
                    miss_key = ("prefetch_verify_demand_miss"
                                if req.get("task_type") == "verify"
                                else "prefetch_prefill_demand_miss")
                    scheduler_metrics[miss_key] = scheduler_metrics.get(miss_key, 0) + 1
                    # Keep the historical aggregate for report consumers.
                    scheduler_metrics["prefetch_demand_miss"] = (
                        scheduler_metrics.get("prefetch_demand_miss", 0) + 1)
                    if h1_prefetch is not None:
                        scheduler_metrics["prefetch_fallback_to_demand"] = (
                            scheduler_metrics.get("prefetch_fallback_to_demand", 0) + 1)
                horizon = req.get("_prediction_horizon")
                if horizon is not None:
                    bucket = scheduler_metrics["prefetch_demand_miss_by_horizon"].setdefault(
                        str(horizon), {"demand_miss": 0})
                    bucket["demand_miss"] += 1
            elif ticket.purpose == "prefetch":
                residency_manager.counters["prefetch_claimed"] += 1
            if record is not None and record.state in (CPU_RESIDENT, PREFETCH_PENDING):
                residency_manager.transition(pid, RESTORE_PENDING)
            lease = transfers.bind_to_consumer(ticket, compute_stream=compute_stream)
            req["_io_restore_lease"] = lease
            # Establish only this PID's dependency before any cache mutation.
            transfers.protect_source_write(lease.cache, producer_stream=compute_stream)
            phase_leases.append(lease)
            with cache_lock:
                kv_cache_manager._past_key_values[pid] = lease.cache
                transfers.retain_cache(lease.cache, owner=pid)
            residency_manager.note_used(pid, plan_sequence["tick"])
            if record is not None:
                record.gpu_cache = lease.cache
                record.cpu_cache = None
                if record.state in (RESTORE_PENDING,):
                    residency_manager.transition(pid, GPU_RESIDENT)
                    residency_manager.counters["restores"] += 1
                    if window_round:
                        DIAG.emit("window_kv_activity", restores=1)
            return lease.cache

        forward_measurements = []
        current_batch = []

        measure_forward_gpu = bool(getattr(self.args, "measure_forward_gpu", False))

        def timed_forward(callback, *args, **kwargs):
            start = end = None
            if compute_stream is not None and (measure_forward_gpu or DIAG.final_dir):
                # Event timing requires a host/device rendezvous.  It is opt-in
                # because the synchronize itself serializes the control loop.
                if measure_forward_gpu:
                    compute_stream.synchronize()
                start, end = target_runtime.Event(enable_timing=True), target_runtime.Event(enable_timing=True)
                start.record(compute_stream)
            launched = time.monotonic()
            diag_forward_id = time.monotonic_ns()
            DIAG.emit("forward_host_start", forward_id=diag_forward_id, requests=[diag_req(r) for r in current_batch])
            for req in current_batch:
                req["_batch_start_delay_ms"] = (launched - req.get("_plan_ready_at", launched)) * 1000.0
            spec_before = transfers.metrics["speculative_submitted_bytes"]
            spec_active = (transfers.speculative_inflight()
                           if residency_manager.active else False)
            if pools is not None and not in_flight["job"].forward_started:
                # The executor only signals. The control owner advances the
                # pools and can drain new arrivals while this kernel runs.
                in_flight["job"].forward_started = True
                wake_event.set()
            if cuda_tp is not None:
                assert callback is varlen_generate
                result = cuda_tp.forward(*args, **kwargs,
                    prefetched={ticket.pid: ticket.tp_ticket_id for ticket in phase_prefetch_tickets})
            else:
                result = callback(*args, **kwargs)
            if end is not None:
                end.record(compute_stream)
                DIAG.gpu_span("target_forward", start, end, forward_id=diag_forward_id, requests=[diag_req(r) for r in current_batch])
                if measure_forward_gpu:
                    end.synchronize()
                    elapsed_gpu = start.elapsed_time(end)
                    forward_measurements.append(elapsed_gpu)
                    shape = forward_shape(current_batch)
                    transfers.observe_forward(shape, elapsed_gpu, speculative=spec_active or
                        transfers.metrics["speculative_submitted_bytes"] > spec_before)
            DIAG.emit("forward_host_end", forward_id=diag_forward_id)
            if window_round:
                shape = forward_shape(current_batch)
                DIAG.emit("window_forward_done", batch_size=len(current_batch), batch_tokens=sum(shape[2]),
                          task_type=shape[0], forward_host_ms=(time.monotonic() - launched) * 1000)
            return result

        residency_cache = {"bytes_per_token": 0}

        def cache_bytes_per_token():
            """O(1) size estimate, measured once from a live cache."""

            if paged:
                return paged_pool.bytes_per_token
            if residency_cache["bytes_per_token"]:
                return residency_cache["bytes_per_token"]
            for cache in list(kv_cache_manager._past_key_values.values()):
                try:
                    length = int(cache.get_seq_length())
                    legacy = cache.to_legacy_cache()
                except Exception:
                    continue
                if legacy and length > 0:
                    total = sum(t.numel() * t.element_size() for layer in legacy for t in layer)
                    if cuda_tp is not None:
                        total *= tp_size
                    residency_cache["bytes_per_token"] = max(1, total // length)
                    return residency_cache["bytes_per_token"]
            # Estimate the first prefill before a measured cache exists.
            config = target_model.config
            heads = getattr(config, "num_key_value_heads", None) or config.num_attention_heads
            head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
            dtype_bytes = torch.empty(0, dtype=target_model.dtype, device="cpu").element_size()
            return 2 * config.num_hidden_layers * heads * head_dim * dtype_bytes

        validate_kv_budget = 0
        if validate_chain and residency_manager.active:
            validate_kv_budget = (paged_pool.capacity * paged_pool.block_bytes if paged
                                  else residency_manager.budget_bytes)
            validate_bytes_per_token = cache_bytes_per_token()

        def ensure_cache_management():
            """Seed live sessions and start transfer resources on the first plan."""

            if not residency_manager.active:
                return False
            if not residency_manager.mark_started():
                return False
            per_token = cache_bytes_per_token()
            for pid, cache in list(kv_cache_manager._past_key_values.items()):
                try:
                    length = int(cache.get_seq_length())
                except Exception:
                    continue
                residency_manager.note_created(
                    pid, valid_len=length, bytes_per_token=per_token,
                    cache=cache, version=residency.version(pid),
                    epoch=getattr(residency, "epochs", {}).get(pid, 0))
            if prefetch_enabled:
                if not use_h1_prefetch:
                    transfers.warmup_prefetch_pool()
                    prefetch_worker.start()
                elif transfers.enabled and transfers.mode == "overlap":
                    prefetch_worker.start()
            scheduler_metrics["kv_residency_activations"] = (
                scheduler_metrics.get("kv_residency_activations", 0) + 1)
            return True

        def observe_memory():
            """One budget sample per plan; never inside a per-request path."""

            if not residency_manager.active:
                return False
            guard_free = None
            if is_accelerator(target_model.device):
                guard_free = target_free_memory()
            used = residency_manager.used_bytes()
            pressure = residency_manager.update_pressure(
                used, guard_free_bytes=guard_free)
            scheduler_metrics["residency_pressure_samples"] += 1
            scheduler_metrics["residency_used_bytes_sum"] += int(used)
            scheduler_metrics["residency_used_bytes_max"] = max(
                scheduler_metrics.get("residency_used_bytes_max", 0), int(used)
            )
            scheduler_metrics["residency_pressure_guard_trips"] = int(
                residency_manager.counters.get("pressure_guard_trips", 0)
            )
            return pressure

        def prepare_plan_boundary():
            if residency_manager.active:
                ensure_cache_management()
                observe_memory()

        def finish_cache_phase(batch):
            if not residency_manager.active:
                # Residency default: no events, no copies, no bookkeeping.
                return
            per_token = cache_bytes_per_token()
            for req in batch:
                pid = req["proc_id"]
                with cache_lock:
                    cache = kv_cache_manager._past_key_values[pid]
                if compute_stream is not None:
                    transfers.mark_computed(cache, producer_stream=compute_stream)
                residency.bump_locked(pid)
                try:
                    length = int(cache.get_seq_length())
                except Exception:
                    length = 0
                record = residency_manager.get(pid)
                if record is None:
                    residency_manager.note_created(
                        pid, valid_len=length, bytes_per_token=per_token,
                        cache=cache, version=residency.version(pid),
                        epoch=getattr(residency, "epochs", {}).get(pid, 0))
                else:
                    residency_manager.note_mutated(
                        pid, version=residency.version(pid), valid_len=length)
                    record.gpu_cache = cache
                    record.in_transfer = False
                    if record.state == RESTORE_PENDING:
                        residency_manager.transition(pid, GPU_RESIDENT)
                # Fresh prefills had no record when acquire_cache() ran.
                # Register their recency after creation as well, so new KV
                # does not appear older than every previously used session.
                residency_manager.note_used(pid, plan_sequence["tick"])
                if ((residency_manager.victim_policy != "lru" or session_lookahead)
                        and req.get("task_type") in {"prefill", "verify"}):
                    # Older Validate clients included prefill in lag. Only an
                    # explicit per-token decode observation is usable at round 0.
                    if fast_validate and req["prompt"] is not None:
                        draft_cost = (draft_seconds_per_token(req) * req["gamma"]
                                      if req.get("local_decode_per_token_s") is not None else 0.0)
                    else:
                        draft_cost = req.get("lag", 0.0)
                    residency_manager.note_request_cost(
                        pid, draft_total_time=draft_cost,
                        transport_rtt=req.get("transport_rtt", 0.0))
                if is_accelerator(target_model.device):
                    preloaded_gpu_pids.add(pid)
            scheduler_metrics["max_gpu_resident_kv_bytes"] = max(
                scheduler_metrics.get("max_gpu_resident_kv_bytes", 0),
                residency_manager.used_bytes(),
            )
            prefetch_reserved = (
                h1_prefetch.reserved_bytes if h1_prefetch is not None else
                int(transfers.metrics.get("prefetch_reserved_bytes", 0) or 0)
            )
            scheduler_metrics["max_prefetch_reserved_bytes"] = max(
                scheduler_metrics.get("max_prefetch_reserved_bytes", 0), prefetch_reserved
            )
            scheduler_metrics["max_total_kv_plus_prefetch_bytes"] = max(
                scheduler_metrics.get("max_total_kv_plus_prefetch_bytes", 0),
                residency_manager.used_bytes() + prefetch_reserved,
            )

        def budget_deficit(extra, guard_free, *, placed_bytes=0):
            h1_bytes = placed_bytes if separate_h1 else (h1_prefetch.reserved_bytes if h1_prefetch is not None else 0)
            needed = residency_manager.deficit_bytes(
                extra, guard_free_bytes=None if paged else guard_free,
                physical_extra_bytes=0 if paged else extra - h1_bytes)
            if paged:
                needed = max(needed, residency_manager.used_bytes() + extra
                             - paged_pool.capacity * paged_pool.block_bytes)
            return needed

        def rebalance_cache_memory(batch_pids, *, min_free_bytes=0, offload_pids=None,
                                   budget_extra_bytes=0, prefetch_room=False, lock_wait_ms=None,
                                   cancelled=None, placed_bytes=0):
            """Evict unprotected caches to cover the active policy's deficit."""

            if not residency_manager.active:
                return 0
            trace_rebalance = bool(getattr(DIAG, "final_dir", None))
            started = time.perf_counter() if trace_rebalance else None
            reason = ("batch_end" if offload_pids is not None else
                      "prefetch_budget" if prefetch_room else "demand_budget")
            pressure_check = offload_pids is None
            guard_free = (target_free_memory() if pressure_check and not paged
                          and is_accelerator(target_model.device) else None)
            needed = None
            extra_bytes = None
            protected = None
            shared = async_pool_budget and pressure_check
            wait_ns = credited = 0

            def emit_rebalance(victims, evicted, freed_bytes):
                if not trace_rebalance:
                    return
                DIAG.emit("kv_rebalance", reason=reason, duration_ms=(time.perf_counter() - started) * 1000,
                          lock_wait_ms=lock_wait_ms, batch_sequences=len(batch_pids),
                          protected_count=len(protected) if protected is not None else None,
                          eligible_victim_count=victims, deficit_bytes=needed, extra_bytes=extra_bytes,
                          residual_deficit_bytes=residual if shared else (
                              max(0, needed - freed_bytes) if needed is not None else None),
                          committed_dependency_bytes=credited, claim_wait_ns=wait_ns,
                          guard_free_bytes=guard_free, evictions=evicted, evicted_bytes=freed_bytes)

            if pressure_check:
                extra_bytes = budget_extra_bytes
                needed = budget_deficit(extra_bytes, guard_free, placed_bytes=placed_bytes)
                if guard_free is not None:
                    needed = max(needed, min_free_bytes - guard_free)
                residual = needed
                if needed <= 0:
                    emit_rebalance(None, 0, 0)
                    return 0
            emergency = (guard_free is not None
                         and guard_free < residency_manager.emergency_free_bytes)
            if emergency:
                residency_manager.counters["emergency_eviction_rounds"] += 1
            if shared:
                limit = residency_manager.budget_bytes
                physical = 0
                if paged:
                    limit = min(limit, paged_pool.capacity * paged_pool.block_bytes)
                elif guard_free is not None:
                    physical = max(min_free_bytes, residency_manager.emergency_free_bytes
                                   + max(0, extra_bytes - placed_bytes)) - guard_free
                protected = set(batch_pids)
                skipped = set()
                eligible = None
            elif offload_pids is not None:
                # Called by the executor after rollback and version update.
                victims = offload_pids
            else:
                protected = set(batch_pids) | residency.protected_snapshot()
                victims = residency_manager.rank_victims(plan_sequence["tick"], exclude=protected)
            evicted = 0
            freed_bytes = 0
            if not shared:
                remaining = iter(victims)
                eligible = len(victims)
            while True:
                if not shared:
                    if needed is not None and freed_bytes >= needed:
                        break
                    pid = next(remaining, None)
                    if pid is None:
                        break
                if not should_offload_target_cache("verify", memory_pressure=True):
                    break
                with eviction_settled:
                    if shared:
                        record, dependency, count = residency_manager.claim_eviction(
                            plan_sequence["tick"], extra=extra_bytes, limit=limit,
                            physical_shortfall=physical - freed_bytes,
                            exclude=protected | residency.protected_snapshot() | skipped,
                            cancelled=cancelled)
                        if eligible is None:
                            eligible = count
                        if record is None:
                            credited = max(credited, dependency)
                            if dependency and not prefetch_room:
                                # Only a missing live reservation can block admission.
                                # Release the metadata lock until submit or rollback.
                                before = time.perf_counter_ns()
                                eviction_settled.wait()
                                wait_ns += time.perf_counter_ns() - before
                                continue
                            break
                        pid = record.pid
                        skipped.add(pid)
                    else:
                        if cancelled is not None and cancelled():
                            break
                        record = residency_manager.get(pid)
                        if record is None or record.state != GPU_RESIDENT:
                            continue
                        residency_manager.transition(pid, EVICTION_PENDING)
                    cache = kv_cache_manager._past_key_values.get(pid)
                    if cache is None:
                        residency_manager.force_state(pid, CPU_RESIDENT)
                        continue
                    victim_bytes = record.gpu_nbytes
                    snapshot = residency.snapshot_locked(pid, cache) if DIAG.final_dir else cache
                try:
                    # Prefetch-room victims belong to earlier plans and
                    # already carry those plans' producer fences.
                    if not prefetch_room:
                        transfers.mark_computed(cache, producer_stream=compute_stream)
                    ticket = transfers.submit_d2h(snapshot)
                except BaseException as exc:
                    # Staying over budget is recoverable; a half-moved cache
                    # is not.  Restore the durable state and skip this victim.
                    with eviction_settled:
                        if residency_manager.get(pid) is record:
                            residency_manager.force_state(pid, GPU_RESIDENT)
                        eviction_settled.notify_all()
                    scheduler_metrics["kv_residency_eviction_errors"] = (
                        scheduler_metrics.get("kv_residency_eviction_errors", 0) + 1)
                    scheduler_metrics["kv_residency_last_error"] = str(exc)
                    if offload_pids is not None:
                        raise
                    continue
                moved = ticket.destination_cache
                with eviction_settled:
                    if residency_manager.get(pid) is not record:
                        continue
                    if kv_cache_manager._past_key_values.get(pid) is not cache:
                        residency_manager.force_state(pid, GPU_RESIDENT)
                        eviction_settled.notify_all()
                        continue
                    kv_cache_manager._past_key_values[pid] = moved
                    transfers.retain_cache(moved, owner=pid)
                    residency.bump_locked(pid)
                    record.cpu_cache = moved
                    record.gpu_cache = None
                    try:
                        record.valid_len = int(moved.get_seq_length())
                    except Exception:
                        pass
                    record.cpu_valid_len = record.valid_len
                    record.version = residency.version(pid)
                    if cuda_tp is not None:
                        cuda_tp.send("evict", pid, record.valid_len, id(moved))
                    residency_manager.transition(pid, CPU_RESIDENT)
                    preloaded_gpu_pids.discard(pid)
                    eviction_settled.notify_all()
                evicted += 1
                freed_bytes += victim_bytes
            if evicted:
                residency_manager.counters["evictions"] += evicted
                if window_round:
                    DIAG.emit("window_kv_activity", evictions=evicted, evicted_bytes=freed_bytes,
                              reclaim_requested_bytes=needed, reason=reason)
                if emergency:
                    residency_manager.counters["emergency_evictions"] += evicted
                scheduler_metrics["kv_residency_evictions"] = (
                    scheduler_metrics.get("kv_residency_evictions", 0) + evicted)
            elif emergency:
                residency_manager.counters["emergency_blocked_rounds"] += 1
            if shared:
                residual = max(0, residency_manager.used_bytes() + extra_bytes - limit,
                               physical - freed_bytes)
            emit_rebalance(eligible, evicted, freed_bytes)
            return evicted

        def budget_extra_for(rows, *, count_pending=False):
            """Charge promoted rows to live KV, never unrelated H1 staging."""
            with cache_lock:
                extra = h1_prefetch.reserved_bytes if h1_prefetch is not None and not separate_h1 else 0
                per_token = cache_bytes_per_token()
                for req in rows:
                    pid = req["proc_id"]
                    record = residency_manager.get(pid)
                    cached = record.nbytes if record is not None else 0
                    if validate_chain:
                        peak = req["validate_kv_bytes"]
                    elif req["task_type"] == "prefill" and not req.get("_prefill_continuation", False):
                        peak = req["draft_output"].shape[1] * per_token
                    elif req.get("tail_only", False):
                        peak = cached + req["draft_output"].shape[1] * per_token
                    else:
                        peak = max(cached, req["draft_output"].shape[1] * per_token)
                    if paged and per_token:
                        peak = paged_pool.rounded_bytes(peak // per_token)
                    covered = 0
                    if record is not None and record.state == GPU_RESIDENT:
                        covered = record.gpu_nbytes
                    elif h1_prefetch is not None and not separate_h1:
                        cache = kv_cache_manager._past_key_values.get(pid)
                        if cache is not None:
                            ticket = h1_prefetch.matching_candidate(pid, residency.snapshot_locked(pid, cache))
                            if ticket is not None and (count_pending or stream_wait_h1 or h1_prefetch.driver.ready(ticket)):
                                covered = ticket.nbytes
                    extra += max(0, peak - covered)
                return extra

        def discard_conflicting_prefetch(batch, extra, guard_free):
            """Give live work priority over destinations predicted for other sessions."""
            if not (session_lookahead or fast_validate or pools is not None) or h1_prefetch is None or not h1_prefetch.reserved_bytes:
                return extra
            deficit = budget_deficit(extra, guard_free)
            if paged:
                deficit = max(deficit, extra - h1_prefetch.reserved_bytes - paged_pool.available_bytes())
            if deficit <= 0:
                return extra
            device_ready_only = async_pool_budget or bool(batch[0].get("_device_ready_plan"))
            with cache_lock:
                protected = residency.protected_snapshot()
                unneeded = {pid for pid, ticket in h1_prefetch.tickets.items()
                            if pid not in protected and (not device_ready_only or h1_prefetch.driver.ready(ticket))}
            discarded = h1_prefetch.discard_candidates(unneeded, wait=not device_ready_only, max_bytes=deficit)
            if discarded:
                return budget_extra_for(batch)
            return extra

        # --------------------- 批量处理（Prefill / Verify） ----------------
        def batch_kind(kinds):
            kinds = set(kinds)
            return next(iter(kinds)) if len(kinds) == 1 else "mixed"

        def forward_shape(batch):
            return (
                batch_kind(req["task_type"] for req in batch), len(batch),
                tuple(int(cost_features(req)[1]) for req in batch),
                tuple(int(req.get("_cached_context", 0)) for req in batch),
                str(target_model.dtype),
                str(getattr(self.args, "target_attention_backend", "sdpa_per_sequence")),
            )

        def handle_request_batch(batch: list[dict], return_responses: bool = False):
            proc_ids = [req["proc_id"] for req in batch]
            DIAG.emit("batch_start", batch_id=time.monotonic_ns(), requests=[diag_req(r) for r in batch])
            if residency_manager.active:
                batch_kv_bytes = sum(
                    int(record.nbytes)
                    for record in (residency_manager.get(pid) for pid in proc_ids)
                    if record is not None
                )
                scheduler_metrics["max_batch_kv_bytes"] = max(
                    scheduler_metrics.get("max_batch_kv_bytes", 0), batch_kv_bytes
                )
                scheduler_metrics["max_active_batch_sequences"] = max(
                    scheduler_metrics.get("max_active_batch_sequences", 0), len(proc_ids)
                )
            residency.activate(proc_ids)
            phase_leases.clear()
            phase_prefetch_tickets.clear()
            forward_measurements.clear()
            current_batch[:] = batch
            try:
                launch_ns = time.monotonic_ns()
                launched_at = launch_ns / 1_000_000_000
                started = time.perf_counter()
                # Evict before touching this batch: victims are chosen outside
                # the active/reserved set and never include a batch pid.
                if (h1_prefetch is not None and residency_manager.active
                        and (paged or local_budget_prefetch)
                        and not batch[0].get("_device_ready_plan")):
                    # A previous-round copy is speculative.  Unpublish it
                    # without waiting so forward can use demand restore now.
                    h1_prefetch.abandon_unclaimed(keep_ready=proc_ids)
                if paged:
                    lock_started = time.perf_counter()
                    with forward_budget_context(proc_ids) as budget_owned:
                        lock_wait_ms = (time.perf_counter() - lock_started) * 1000
                        extra = budget_extra_for(batch)
                        if budget_owned:
                            extra = discard_conflicting_prefetch(batch, extra, None)
                            with cache_lock:
                                reserved = h1_prefetch.reserved_bytes if h1_prefetch is not None else 0
                                demand = max(0, extra - reserved)
                                paged_pool.protect_demand(demand)
                            rebalance_cache_memory(proc_ids, budget_extra_bytes=extra, lock_wait_ms=lock_wait_ms)
                            if paged_pool.available_bytes() < demand:
                                transfers.drain_paged_offloads(paged_pool)
                                if h1_prefetch is not None and paged_pool.available_bytes(wait=True) < demand:
                                    h1_prefetch.reclaim_paged_candidates(paged_pool, demand, proc_ids)
                elif residency_manager.active:
                    lock_started = time.perf_counter()
                    with forward_budget_context(proc_ids) as budget_owned:
                        lock_wait_ms = (time.perf_counter() - lock_started) * 1000
                        extra = budget_extra_for(batch)
                        if separate_h1:
                            # Ready promotions need residency but no second allocation.
                            reserved = sum(t.nbytes for pid in proc_ids
                                           if (t := matching_h1_candidate(pid)) is not None
                                           and h1_prefetch.driver.ready(t))
                        elif budget_owned and (session_lookahead or fast_validate or pools is not None) and h1_prefetch is not None and h1_prefetch.reserved_bytes:
                            extra = discard_conflicting_prefetch(batch, extra, target_free_memory())
                            reserved = h1_prefetch.reserved_bytes
                        else:
                            reserved = 0
                        with cache_lock:
                            required_free = prefetch_reclaim["required_free"]
                            prefetch_reclaim["required_free"] = 0
                        evicted = (rebalance_cache_memory(proc_ids, budget_extra_bytes=extra,
                                                          min_free_bytes=required_free, lock_wait_ms=lock_wait_ms,
                                                          placed_bytes=reserved)
                                   if budget_owned else 0)
                        if budget_owned and evicted and is_accelerator(target_model.device) and (
                                target_free_memory() < extra - reserved + residency_manager.emergency_free_bytes):
                            transfers.drain_offloads()
                for req in batch:
                    with cache_lock:
                        existing = kv_cache_manager._past_key_values.get(req["proc_id"])
                        req["_cached_context"] = (int(existing.get_seq_length()) if existing is not None
                            and (req["task_type"] != "prefill" or req.get("_prefill_continuation", False)) else 0)
                if residency_manager.active:
                    transfers.begin_execution(shape=forward_shape(batch))
                with target_runtime.stream(compute_stream) if compute_stream is not None else nullcontext():
                    result = _handle_request_batch_inner(batch, proc_ids)
                    gpu_ms = sum(forward_measurements)
                    for req in batch:
                        io_stall = IOStall()
                        lease = req.pop("_io_restore_lease", None)
                        h1_consumed = req.pop("_final_prefetch_ticket", None)
                        if req.pop("_io_restore_covered", False):
                            io_stall.record(0.0, restored=True)
                        elif lease is not None and lease.ticket.direction == "h2d" and lease.ticket.bytes_reserved:
                            io_stall.record(lease.io_stall_ms(wait=True), restored=True)
                        payload = result.get(req["proc_id"])
                        if payload is not None:
                            payload.update(forward_gpu_ms=gpu_ms,
                                batch_start_delay_ms=req.get("_batch_start_delay_ms", 0.0))
                            payload.update(io_stall.fields())
                            if DIAG.final_dir:
                                queued_ns = req.get("_diag_http_queue_mono_ns")
                                wait_ms = max(0, launch_ns - queued_ns) / 1_000_000 if queued_ns is not None else None
                                if sched_mode in {"vanilla", "pipeline"}:
                                    payload["target_queue_wait_ms"] = wait_ms
                                DIAG.emit("target_queue", task_id=req.get("task_id"),
                                          cache_owner=req["proc_id"], work_id=req.get("work_id"),
                                          rpc_id=req.get("response_key"), task_type=req["task_type"],
                                          enqueued_ns=queued_ns, launched_ns=launch_ns, wait_ms=wait_ms)
                                used_ticket = h1_consumed or (lease.ticket if lease is not None else None)
                                consumed = DIAG.ticket_fields(used_ticket) if used_ticket is not None else None
                                cache_outcome = ("prefetch_hit" if h1_consumed else "demand_restore" if lease else
                                                 "resident_hit" if req.get("_cached_context") else "new_cache")
                                if consumed and "error" not in payload:
                                    DIAG.emit("kv_consumed", **consumed, task_id=req.get("task_id"),
                                              exposed_stall_ms=lease.io_stall_ms() if lease else 0.0)
                                DIAG.emit("kv_state", task_id=req.get("task_id"), cache_owner=req["proc_id"],
                                          outcome=cache_outcome, residency_active=residency_manager.active)
                            scheduler_metrics["demand_restore_stall_ms"] += io_stall.total_ms
                            scheduler_metrics["exposed_h2d_stall_ms"] += io_stall.exposed_h2d_ms
                    if not fifo_baseline:
                        rows = [cost_features(req) for req in batch]
                        with batch_cost_lock:
                            batch_cost.observe(batch_kind(req["task_type"] for req in batch), rows,
                                gpu_ms / 1000 if compute_stream is not None else time.perf_counter() - started)
                if not return_responses:
                    for req in batch:
                        payload = result.get(req["proc_id"])
                        if payload is not None:
                            if req["task_type"] == "verify":
                                enqueued = req.get("server_enqueue_monotonic", launched_at)
                                elapsed = max(0.0, time.monotonic() - enqueued)
                                service = float(payload.get("forward_gpu_ms", 0) if compute_stream is not None
                                                else payload.get("verify_ms", 0)) / 1000.0
                                if gamma_control is not None:
                                    payload.update(gamma_control.finish(req["proc_id"],
                                        accepted=int(payload["accepted"]) - int(req["prefix_len"]),
                                        proposed=int(req["gamma"]), request=req,
                                        verify_s=service, queue_s=max(0, elapsed - service)))
                                    scheduler_metrics["gamma_rounds"] = gamma_control.rounds
                                if DIAG.final_dir:
                                    DIAG.emit("logical_verify", task_id=req.get("task_id"), prefix_len=req["prefix_len"],
                                              accepted_tokens=int(payload["accepted"]) - int(req["prefix_len"]),
                                              proposed_tokens=int(req["gamma"]))
                                payload["request_e2e_ms"] = elapsed * 1000.0
                                if payload.get("stop_reason") == "eos":
                                    eos_releases.add(req["proc_id"])
                                    lifecycle.release(req["proc_id"])
                            response_queues[req.get("response_key", req["proc_id"])].put(payload)
                if DIAG.final_dir:
                    DIAG.emit("target_batch_done", start_ns=launch_ns, end_ns=time.monotonic_ns(),
                              batch_size=len(batch), requests=[diag_req(r) for r in batch],
                              gpu_kv_bytes=residency_manager.used_bytes() if residency_manager.active else None,
                              h1_reserved_bytes=h1_prefetch.reserved_bytes if h1_prefetch is not None else None)
                return result if return_responses else None
            finally:
                if paged:
                    paged_pool.protect_demand(0)
                for lease in phase_leases:
                    transfers.release_consumer(lease, compute_stream=compute_stream)
                for ticket in phase_prefetch_tickets:
                    h1_prefetch.retire(ticket)
                phase_leases.clear()
                phase_prefetch_tickets.clear()
                if residency_manager.active:
                    transfers.end_execution(compute_stream=compute_stream)
                residency.deactivate(proc_ids)

        def prefill_validate_prompts(batch):
            # One admission, one KV reservation and one reply per chain. Never
            # schedule the prefix independently or consume its bridge twice.
            chunk = self.args.token_budget
            for req in batch:
                if req["prompt"] is None:
                    continue
                pid = req["proc_id"]
                committed_prefix_tokens[pid] = req["prompt"].copy()
                if fast_validate and req["validate_tokens"] <= chunk:
                    # Keep the wire tail intact for rejection and committed-token accounting.
                    req["_fused_input"] = torch.cat((
                        req["draft_output"].new_tensor(req["prompt"][:-1]).view(1, -1), req["draft_output"]), dim=1)
                    continue
                if fast_validate:
                    scheduler_metrics["validate_chunked_prompts"] += 1
                prefix = torch.tensor(req["prompt"][:-1], dtype=torch.long, device=target_model.device)
                for offset in range(0, prefix.numel(), chunk):
                    part = prefix[offset:offset + chunk]
                    end = offset + part.numel()
                    current_batch[:] = [dict(req, task_type="prefill", prefix_len=end, gamma=0,
                                            draft_output=prefix[:end].view(1, -1), _cached_context=offset,
                                            tail_only=False, has_bridge_token=False)]
                    timed_forward(varlen_generate, kv_cache_manager, target_model, [part.view(1, -1)],
                                  [pid], tokenizer.pad_token_id, is_prefill=True, sample_next=False,
                                  cache_only=True)
                    scheduler_metrics["prefill_forwards"] += 1
                    scheduler_metrics["query_tokens"] += part.numel()
                    scheduler_metrics["max_validate_query_tokens"] = max(
                        scheduler_metrics["max_validate_query_tokens"], part.numel())
                req["_cached_context"] = req["prefix_len"] - 1
            current_batch[:] = batch

        def _handle_request_batch_inner(batch, proc_ids):
            collected_responses = {}
            prefill_rows = [req["task_type"] == "prefill" for req in batch]
            fresh = [prefill and not req.get("_prefill_continuation", False)
                     for req, prefill in zip(batch, prefill_rows)]
            with cache_lock:
                preloaded_gpu_pids.difference_update(proc_ids)
                for pid, reset in zip(proc_ids, fresh):
                    if reset:
                        kv_cache_manager.reset(pid)
                        transfers.release_cache(owner=pid)

            if validate_chain:
                scheduler_metrics["max_validate_batch_size"] = max(scheduler_metrics["max_validate_batch_size"], len(batch))
                scheduler_metrics["max_validate_kv_bytes"] = max(
                    scheduler_metrics["max_validate_kv_bytes"], sum(r["validate_kv_bytes"] for r in batch))
                prefill_validate_prompts(batch)
            residuals = []
            for req, prefill, reset in zip(batch, prefill_rows, fresh):
                if validate_chain and req["prompt"] is not None:
                    # A single-token prompt has no KV until the bridge forward.
                    cached_len = req["_cached_context"]
                else:
                    cached_len = 0 if reset else int(acquire_cache(req).get_seq_length())
                tokens = req.get("_fused_input", req["draft_output"])
                if prefill:
                    tokens = tokens[:, cached_len:req["prefix_len"]]
                elif not req.get("tail_only", False):
                    tokens = tokens[:, cached_len:]
                residuals.append(tokens.to(target_model.device))

            verify_start = time.perf_counter()
            if requested_kv_batch_mode == "varlen":
                projection = {}
                if fast_validate:
                    projection["logit_lengths"] = [req["gamma"] + 1 for req in batch]
                timed_forward(varlen_generate, kv_cache_manager, target_model, residuals, proc_ids,
                              tokenizer.pad_token_id, is_prefill=prefill_rows, sample_next=False, **projection)
            else:
                timed_forward(kv_cache_manager.forward_residuals, residuals, proc_ids,
                              tokenizer.pad_token_id, prefill_rows, sample_next=False)
            # timed_forward already measures this exact call when --measure_forward_gpu is set.
            verify_gpu_ms = forward_measurements[-1] if forward_measurements and not all(prefill_rows) else None
            verify_elapsed = time.perf_counter() - verify_start
            if validate_chain:
                scheduler_metrics["verify_forwards"] += 1
                scheduler_metrics["verify_rows"] += len(batch)
                query_tokens = sum(row.numel() for row in residuals)
                scheduler_metrics["query_tokens"] += query_tokens
                scheduler_metrics["max_validate_query_tokens"] = max(scheduler_metrics["max_validate_query_tokens"], query_tokens)
                fused = sum("_fused_input" in req for req in batch)
                if fused:
                    scheduler_metrics["fused_validate_forwards"] += 1
                    scheduler_metrics["fused_validate_rows"] += fused

            # ---------- 逐样本接受 / 采样 ---------------------------------
            for req in batch:
                pid = req["proc_id"]
                prefix_len = req["prefix_len"]
                if req["task_type"] == "prefill":
                    # prefill 仅初始化 cache，回滚到 prefix 长度供下一轮 verify 使用
                    kv_cache_manager.rollback(pid, prefix_len)
                    committed_prefix_tokens[pid] = req["draft_output"][0, :prefix_len].tolist()
                    collected_responses[pid] = {"status": "prefill_ok" if req.get("_prefill_final", True) else "prefill_partial"}
                    continue

                tail_only = req.get("tail_only", False) or req.get("_chunked_internal", False)
                # Inspect the original wire tokens, not a fused residual with a prompt prefix.
                x = req["draft_output"]
                has_bridge_token = req.get("has_bridge_token", False)
                req_gamma = min(
                    int(getattr(self.args, "max_tokens", 400) or 400),
                    max(1, _safe_int(req.get("gamma", self.args.gamma), default=self.args.gamma)),
                )

                # Verify either with the legacy strict-match rule or with the
                # exact sparse rejection sampler.  ``target_rows`` contains
                # one row per draft token plus the row used for an all-accept
                # correction token.
                verify_method = str(
                    req.get("verify_method", getattr(self.args, "verify_method", "rejection"))
                ).lower()
                mismatch_pos = None
                if tail_only:
                    tail_offset = 1 if has_bridge_token else 0
                    draft_tokens = x[:, tail_offset:tail_offset + req_gamma]
                else:
                    draft_tokens = x[:, prefix_len:prefix_len + req_gamma]
                row_start = verify_logit_position(prefix_len, 0)
                target_rows = kv_cache_manager.probability_rows(
                    pid, row_start, row_start + req_gamma + 1
                )[0, :, :self.vocab_size].float()

                debug_enabled = getattr(self.args, "debug_verify_tokens", False)
                debug_max_steps = max(0, int(getattr(self.args, "debug_max_print_steps", 8)))
                if debug_enabled:
                    if pid in committed_prefix_tokens:
                        ctx_ids = committed_prefix_tokens[pid][max(0, len(committed_prefix_tokens[pid]) - 20):]
                        ctx_src = "committed_prefix_tail20"
                    else:
                        start = max(0, prefix_len - 20)
                        ctx_ids = x[0, start:prefix_len].tolist()
                        ctx_src = "request_prefix_tail20_fallback"
                    self.color_print(
                        f"[VERIFY-CONTEXT][pid={pid}] src={ctx_src} "
                        f"prefix_len={prefix_len} ctx_ids={ctx_ids} ctx_text={ids_text_repr(ctx_ids)}",
                        3,
                    )
                if verify_method == "rejection":
                    if validate_chain:
                        sparse_ids, sparse_probs, validated_q = req["_draft_distribution"]
                    else:
                        sparse_ids, sparse_probs = decode_sparse_block(
                            req.get("draft_prob_block"), device=target_model.device, vocab_size=self.vocab_size,
                        )
                    accepted_cnt, new_token = rejection_sample(
                        draft_tokens,
                        target_rows,
                        sparse_ids,
                        sparse_probs,
                        generator=_sampling_generator(
                            pid, req.get("sampling_seed", getattr(self, "seed", 0))
                        ),
                        sample_correction=not bool(req.get("_internal_chunk_nonfinal", False)),
                        validated_q=validated_q if validate_chain else None,
                    )
                    if accepted_cnt < req_gamma:
                        mismatch_pos = prefix_len + accepted_cnt
                elif verify_method == "greedy":
                    accepted_cnt = greedy_accept_count(draft_tokens, target_rows[:-1])
                    new_token = (
                        torch.argmax(target_rows[accepted_cnt], dim=-1).reshape(1)
                        if accepted_cnt < req_gamma
                        or not bool(req.get("_internal_chunk_nonfinal", False))
                        else None
                    )
                    if accepted_cnt < req_gamma:
                        mismatch_pos = prefix_len + accepted_cnt
                else:
                    raise ValueError(f"unknown verify_method: {verify_method!r}")

                if debug_enabled:
                    for i in range(min(req_gamma, debug_max_steps)):
                        draft_token_id = int(draft_tokens[0, i].item())
                        target_token_id = int(torch.argmax(target_rows[i]).item())
                        match_flag = "MATCH" if draft_token_id == target_token_id else "MISMATCH"
                        self.color_print(
                            f"[VERIFY][pid={pid}] step={i} pos={prefix_len + i} "
                            f"draft={token_repr(draft_token_id)} "
                            f"target={token_repr(target_token_id)} {match_flag}",
                            6,
                        )

                accepted_len = prefix_len + accepted_cnt
                if new_token is not None:
                    new_token = new_token.reshape(1, 1)

                # Keep only accepted prefix in target cache.
                # final_token will be consumed in the next verify call together with new draft tokens.
                kv_cache_manager.rollback(pid, accepted_len)

                # 更新统计并回传
                with accept_stats_lock:
                    accept_stats[pid][0] += accepted_len - prefix_len
                    accept_stats[pid][1] += req_gamma
                    accept_stats_version[0] += 1
                final_token = int(new_token.item()) if new_token is not None else None
                if pid in committed_prefix_tokens:
                    if tail_only:
                        req_tokens = x[0].tolist()
                        draft_start_idx = 1 if has_bridge_token else 0
                        accepted_draft_tokens = req_tokens[draft_start_idx:draft_start_idx + accepted_cnt]
                        committed_prefix_tokens[pid].extend(accepted_draft_tokens)
                else:
                    committed_prefix_tokens[pid] = x[0, :accepted_len].tolist()
                if final_token is not None:
                    committed_prefix_tokens[pid].append(final_token)
                if debug_enabled:
                    accepted_cnt = accepted_len - prefix_len
                    mismatch_info = mismatch_pos if mismatch_pos is not None else "none"
                    self.color_print(
                        f"[VERIFY][pid={pid}] prefix_len={prefix_len} accepted={accepted_cnt}/{req_gamma} "
                        f"accepted_len={accepted_len} mismatch_pos={mismatch_info} "
                        f"new_token={token_repr(final_token) if final_token is not None else '<deferred>'}",
                        2,
                    )

                response_payload = {
                    "accepted": accepted_len,
                    "final_token": final_token,
                    "verify_ms": verify_elapsed * 1000.0,
                    "verify_gpu_ms": verify_gpu_ms,
                }
                if eos_ids:
                    suffix = draft_tokens[0, :accepted_cnt].tolist()
                    if final_token is not None:
                        suffix.append(final_token)
                    for offset, token in enumerate(suffix):
                        if token in eos_ids:
                            # Keep the wire contract: accepted prefix plus a
                            # final token, even inside an all-accepted chunk.
                            response_payload.update(accepted=prefix_len + offset,
                                                    final_token=token, stop_reason="eos")
                            break
                collected_responses[pid] = response_payload

            finish_cache_phase(batch)
            return collected_responses

        def accept_stats_snapshot():
            with accept_stats_lock:
                return {
                    pid: (values[0], values[1])
                    for pid, values in accept_stats.items()
                }

        def _sort_queues_if_dirty(now=None):
            # Wait times use the cloud monotonic clock; only re-sort when
            # ingress/completion actually changed the queues.
            priority = ((lambda request, stats, now: 0.0)
                        if getattr(self.args, "scheduler_policy", "legacy") == "fifo"
                        else lambda request, stats, now: _compute_priority_score(
                            request, stats, now=now,
                            latency_priority=bool(getattr(self.args, "enable_latency_priority", True))))
            task_queues.sort(
                accept_stats_snapshot(),
                now=time.monotonic() if now is None else now,
                category_for=length_classifier.category,
                priority=priority,
            )

        # ---- 异步 KV 预取：后台线程执行 CPU<->GPU 搬移 ----
        # The control owner only computes the latest residency intent; the
        # daemon worker performs the copies.  Execution re-derives
        # stale/load sets and refuses to touch active or reserved pids.
        prefetch_enabled = (
            sched_mode == "fastsd" and fastsd_prefetch and not target_cache_offload_disabled()
        )

        def _cache_get(pid):
            return kv_cache_manager._past_key_values.get(pid)

        def _cache_set(pid, cache):
            kv_cache_manager._past_key_values[pid] = cache
            transfers.retain_cache(cache, owner=pid)

        def _bind_target_device():
            # CUDA's current device is per-thread; executor/prefetch threads
            # must bind it explicitly (CPU returns without touching CUDA).
            set_thread_device(target_model.device)

        # H1 prefetch submits speculative allocations; the
        # executor consumes their reclaim requests at the next safe boundary.
        def request_prefetch_reclaim(required_free):
            with cache_lock:
                prefetch_reclaim["required_free"] = max(
                    prefetch_reclaim["required_free"], required_free)

        prefetch_worker = None
        if use_h1_prefetch:
            if residency_manager.active and local_budget_prefetch:
                if not callable(getattr(H1Prefetcher, "budget_source", None)):
                    raise RuntimeError(
                        "FastSD budget prefetch requires H1Prefetcher.budget_source. "
                        "Sync src/minimal_prefetch.py and src/engine.py from the same checkout."
                    )
            if cuda_tp is not None:
                from .cuda_tp_service import DistributedH1Copy
                copy_driver = DistributedH1Copy(target_model.device, cuda_tp)
            else:
                copy_driver = CudaH1Copy(target_model.device, devices=tp_devices)
            h1_prefetch = H1Prefetcher(
                residency=residency, manager=residency_manager, get_cache=_cache_get,
                driver=copy_driver, metrics=scheduler_metrics,
                max_bytes=self.args.kv_prefetch_mb * 1024 ** 2 // (tp_size if cuda_tp else 1),
                tick=lambda: plan_sequence["tick"], reclaim=request_prefetch_reclaim,
                thread_setup=_bind_target_device,
                on_ready=(lambda: wake_event.set()) if session_lookahead or pools is not None else None)
            prefetch_worker = prefetch_coordinator = h1_prefetch
        elif sched_mode == "fastsd" and prefetch_requested:
            prefetch_worker = KVPrefetchWorker(
                residency=residency,
                get_cache=_cache_get,
                set_cache=_cache_set,
                move_cache=transfers.move,
                transfers=transfers,
                gpu_device=target_model.device,
                metrics=scheduler_metrics,
                on_error=lambda message: self.color_print(
                    f"[KV-PREFETCH-FAILED] {message}", 2
                ),
                thread_setup=_bind_target_device,
            )
            prefetch_coordinator = PrefetchCoordinator(
                submit=prefetch_worker.submit,
                resident_snapshot=residency.available_snapshot,
                protected_snapshot=residency.protected_snapshot,
                metrics=scheduler_metrics,
                pending_snapshot=prefetch_worker.has_pending,
            )

        def _slice_request(item: WorkItem, sl):
            req = dict(item.request)
            if prefetch_driven or local_budget_prefetch:
                req["_planned_h1"] = True
            if req.get("validate_chain"):
                return req  # atomic bridge + gamma, including the original sparse q rows
            source = req["draft_output"]
            req["_forward_tokens"] = sl.forward_token_count
            req["_cost_features"] = cost_features(item, sl)
            if item.task_type == "prefill":
                end = sl.offset + sl.draft_token_count
                req["draft_output"] = source[:, :end]
                req["prefix_len"] = end
                req["_prefill_continuation"] = sl.offset > 0
                req["_prefill_final"] = end >= item.total_tokens
                return req

            req_gamma = sl.draft_token_count
            base_prefix = item.base_prefix_len + item.accepted_so_far
            tail_only = bool(req.get("tail_only", False))
            bridge_token = getattr(item, "internal_bridge_token", None)
            # Internally every chunk is represented as a tail-only residual:
            # this gives the executor one unambiguous bridge-token convention
            # even when the external request used full-prefix mode.
            original_bridge = bool(req.get("has_bridge_token", False))
            draft_start = 1 if original_bridge else 0
            if original_bridge:
                draft_base = 1
            elif req.get("tail_only", False):
                # Pipeline Edge sends only gamma drafts on the first round;
                # the logical prefix lives in the target KV cache, not in
                # this HTTP payload.
                draft_base = 0
            else:
                draft_base = item.base_prefix_len
            draft_tokens = source[:, draft_base + sl.offset:draft_base + sl.offset + req_gamma]
            if str(req.get("verify_method", getattr(self.args, "verify_method", "rejection"))).lower() == "rejection":
                block = req.get("draft_prob_block")
                if not block:
                    raise ValueError("rejection verify request is missing draft_prob_block")
                req["draft_prob_block"] = slice_sparse_block(block, sl.offset, req_gamma)
            if bridge_token is None and original_bridge and sl.offset == 0:
                # The first internal slice must carry the bridge supplied by
                # Edge.  Subsequent slices use the correction token returned
                # by the preceding target forward.
                bridge_token = int(source[0, 0].item())
            elif bridge_token is None and item.bridge_pending and sl.offset == 0:
                if int(item.bridge_pending) != 1:
                    raise ValueError(
                        f"unsupported full-prefix bridge count: {item.bridge_pending}"
                    )
                bridge_token = int(source[0, item.base_prefix_len - 1].item())
            if bridge_token is not None:
                bridge = torch.tensor([[int(bridge_token)]], dtype=source.dtype, device=source.device)
                req["draft_output"] = torch.cat((bridge, draft_tokens), dim=1)
                req["has_bridge_token"] = True
            else:
                req["draft_output"] = draft_tokens
                req["has_bridge_token"] = False
            req["prefix_len"] = base_prefix
            req["logical_gamma"] = int(item.total_tokens)
            req["gamma"] = req_gamma
            req["tail_only"] = True
            req["_chunked_internal"] = True
            req["_internal_chunk_nonfinal"] = (
                sl.offset + req_gamma < int(item.total_tokens)
            )
            return req

        default_profile = AcceptanceProfile()

        def candidate_value(item, sl, selected, items):
            rows = [cost_features(items[s.work_id], s) for s in selected]
            kind = batch_kind([item.task_type, *(s.task_type for s in selected)])
            features = cost_features(item, sl)
            with batch_cost_lock:
                diag_raw_marginal = batch_cost.estimate(kind, rows + [features]) - batch_cost.estimate(kind, rows)
                marginal = max(1e-6, diag_raw_marginal)
            if diag_raw_marginal <= 0 and DIAG.enabled and getattr(DIAG.context,"plan_kind","") == "admission":
                DIAG.emit("nonpositive_cost_increment", plan_id=getattr(DIAG.context,"plan_id",None), work_id=item.work_id, raw_seconds=diag_raw_marginal)
            with cache_lock:
                cache = kv_cache_manager._past_key_values.get(item.proc_id)
                ticket = residency.candidates.get(item.proc_id)
                ready = (cache is not None and ticket is not None
                         and ticket.matches(residency.snapshot_locked(item.proc_id, cache))
                         and ticket.ready())
            legacy = transfer_views(cache) if cache is not None else ()
            if legacy and legacy[0][0].device != target_model.device and not ready:
                nbytes = sum(t.numel() * t.element_size() for layer in legacy for t in layer)
                if ticket is not None:
                    nbytes = max(0, nbytes - ticket.submitted_bytes)
                marginal += nbytes / max(1.0, float(getattr(self.args, "kv_transfer_gbps", 10)) * 1e9)
            if item.task_type == "prefill":
                wait = max(0.0, time.monotonic() - item.request.get("server_enqueue_monotonic", time.monotonic()))
                return (1.0 + wait) / max(1e-6, marginal * item.remaining_tokens / max(1, sl.draft_token_count))
            profile = gamma_control.profiles.get(item.proc_id, default_profile)
            final = sl.offset + sl.draft_token_count >= item.total_tokens
            return profile.slice_progress(item.accepted_so_far, sl.draft_token_count, final) / marginal

        def category_for(item):
            return length_classifier.category(item)

        def paged_admission():
            return PagedAdmissionBudget(paged_pool).admit if paged_pool is not None else None

        def build_standard_sd_plan(*, lookahead=False, projected_plan=None):
            started = time.perf_counter()
            if not lookahead:
                prepare_plan_boundary()
            boundary_done = time.perf_counter()
            # Insertion order is worker ingress order, even across task types.
            pending = work_items.values()
            cycle = scheduler_state["current_cycle"]
            queues = None
            if lookahead:
                queues = getattr(projected_plan, "_prediction_queues", None)
                if queues is None:
                    queues = task_queues.snapshot()
                if projected_plan is not None:
                    queues = project_after_plan(queues, projected_plan)
                    cycle = projected_plan.next_cycle
                    projected_items = {item.work_id: item for categories in queues.values()
                                       for items in categories.values() for item in items}
                    pending = (projected_items[key] for key in work_items if key in projected_items)
            stats = {}
            # Keep other sessions queued between the owner's verify RPCs.
            if active_single_pid is not None:
                pending = (item for item in pending if item.proc_id == active_single_pid)
            plan = plan_standard_sd(
                pending, batch_size=self.args.batch_size,
                token_budget=self.args.token_budget, cycle=cycle,
                strict_fifo=fifo_baseline, validate_kv_budget=validate_kv_budget,
                admit_kv=None if validate_chain else paged_admission(),
                stats=stats if DIAG.final_dir or DIAG.enabled else None,
            )
            if lookahead:
                plan._prediction_queues = queues
            metric = "lookahead_ms" if lookahead else "plan_ms"
            value = (time.perf_counter() - started) * 1000.0
            scheduler_metrics[metric + "_total"] = scheduler_metrics.get(metric + "_total", 0) + value
            scheduler_metrics[metric + "_count"] = scheduler_metrics.get(metric + "_count", 0) + 1
            scheduler_metrics[metric + "_max"] = max(scheduler_metrics.get(metric + "_max", 0), value)
            plan.ready_at = time.monotonic()
            plan._diag_id = time.monotonic_ns()
            DIAG.emit("plan_built", plan_id=plan._diag_id,
                      plan_kind="lookahead" if lookahead else "standard_sd_admission",
                      batch_planner="standard_sd_fifo", source_plan_id=getattr(projected_plan, "_diag_id", None),
                      duration_ms=value, boundary_ms=(boundary_done - started) * 1000,
                      queue_sort_ms=0.0, queue_count=len(work_items),
                      selected=plan.selected_work_ids, used_tokens=plan.used_tokens, **stats)
            return plan

        def matching_h1_candidate(pid):
            with cache_lock:
                cache = kv_cache_manager._past_key_values.get(pid)
                if cache is None:
                    return None
                return h1_prefetch.matching_candidate(pid, residency.snapshot_locked(pid, cache))

        def device_ready(item):
            if not residency_manager.active:
                return True
            if (item.task_type == "prefill" and item.cursor == 0) or item.request.get("prompt") is not None:
                return True
            with cache_lock:
                state = residency_manager.state_of(item.proc_id)
                if state == GPU_RESIDENT:
                    return True
                ticket = matching_h1_candidate(item.proc_id) if state == CPU_RESIDENT and h1_prefetch is not None else None
                return ticket is not None and h1_prefetch.driver.ready(ticket)

        def record_decision(metric, started, count):
            value = (time.perf_counter() - started) * 1000.0
            if fast_validate:
                decision_samples[metric].append((time.time_ns(), value, in_flight["job"] is not None, count))
            scheduler_metrics[metric + "_total"] = scheduler_metrics.get(metric + "_total", 0) + value
            scheduler_metrics[metric + "_count"] = scheduler_metrics.get(metric + "_count", 0) + 1
            scheduler_metrics[metric + "_max"] = max(scheduler_metrics.get(metric + "_max", 0), value)
            return value

        def build_plan(reserved_work_ids=(), cycle=None, cursor=None, projected_plan=None,
                       diagnostic_kind=None, excluded_proc_ids=(), planning_time=None, *,
                       device_ready_only=False, max_num_seqs=None):
            started = time.perf_counter()
            planning_time = time.monotonic() if planning_time is None else planning_time
            lookahead = diagnostic_kind in {"lookahead", "lookahead_prefetch_driven"}
            if not lookahead:
                # Residency activation and the free-memory guard happen at the
                # plan boundary, before the planner can hand work to the
                # executor.  Lookahead plans are diagnostic only and must not
                # sample or activate anything.
                try:
                    boundary_prepare = prepare_plan_boundary
                except NameError:  # lightweight AST-based planner tests
                    boundary_prepare = None
                if boundary_prepare is not None:
                    boundary_prepare()
                else:
                    # Older AST fixtures provide the two eager callbacks but
                    # not the full lazy boundary closure.
                    try:
                        eager_prepare = ensure_cache_management
                    except NameError:
                        eager_prepare = None
                    if eager_prepare is not None:
                        eager_prepare()
                    try:
                        sample_pressure = observe_memory
                    except NameError:
                        sample_pressure = None
                    if sample_pressure is not None:
                        sample_pressure()
            boundary_done = time.perf_counter()
            if projected_plan is None and not lookahead:
                _sort_queues_if_dirty(now=planning_time)
            sort_done = time.perf_counter()
            projected_queues = getattr(projected_plan, "_prediction_queues", None)
            queues = projected_queues if projected_queues is not None else task_queues.snapshot()
            thresholds = dict(length_classifier.thresholds)
            frozen_category = lambda item: _length_category(
                item.scheduling_tokens, *thresholds[item.task_type])
            items = {item.work_id: item for cats in queues.values() for rows in cats.values() for item in rows}
            cold_ready = {}
            overdue = None
            if device_ready_only or (lookahead and fast_validate and session_lookahead):
                ready = [item for item in items.values() if item.state == "ready" and not item.finished
                         and item.timing_ready and item.remaining_tokens > 0 and not getattr(item, "cancel_pending", False)]
                # A steady supply of hot rows must not starve a CPU-only session.
                # Force just the oldest slot after two typical batches (1..5 s);
                # preserve WRR and the device-ready filter for the remaining slots.
                if fast_validate and ready:
                    arrival = lambda item: item.request["server_enqueue_monotonic"]
                    oldest = min(ready, key=arrival)
                    limit = max(self.args.scheduler_max_wait_s, min(5., 2 * (forward_time_state["seconds"] or 0.)))
                    if planning_time - arrival(oldest) >= limit:
                        overdue = oldest.work_id
                if device_ready_only:
                    cold_ready = {item.work_id: item.proc_id for item in ready if not device_ready(item)}
                    reserved_work_ids = set(reserved_work_ids) | (cold_ready.keys() - {overdue})
            DIAG.context.plan_kind = diagnostic_kind or ("lookahead" if projected_plan is not None else "admission")
            DIAG.context.plan_id = time.monotonic_ns()
            kwargs = dict(
                token_budget=int(self.args.token_budget),
                current_cycle=scheduler_state["current_cycle"] if cycle is None else cycle,
                wrr_cursor=scheduler_state["wrr_cursor"] if cursor is None else cursor,
                max_num_seqs=int(self.args.batch_size) if max_num_seqs is None else max_num_seqs,
                accept_stats=accept_stats_snapshot(),
                reserved_work_ids=reserved_work_ids,
                excluded_proc_ids=excluded_proc_ids,
                selection_policy=getattr(self.args, "scheduler_policy", "legacy"),
                latency_priority=bool(getattr(self.args, "enable_latency_priority", True)),
                candidate_value=lambda item, sl, selected: candidate_value(item, sl, selected, items),
                max_wait_s=float(getattr(self.args, "scheduler_max_wait_s", 1.0)))
            if overdue is not None:
                kwargs["oldest_first"] = True
            if device_ready_only:
                kwargs["backfill"] = True
            if validate_chain:
                kwargs["backfill"] = True
                kwargs["validate_kv_budget"] = validate_kv_budget
            elif getattr(self.args, "target_attention_backend", "sdpa_per_sequence").endswith("_paged"):
                kwargs["admit_kv"] = paged_admission()
            if lookahead or projected_plan is not None:
                plan = predict_next_plan(
                    queues, projected_plan, category_for=frozen_category,
                    planning_time=planning_time, **kwargs)
            else:
                plan = plan_iteration(queues, now=planning_time, **kwargs)
            metric = "lookahead_ms" if DIAG.context.plan_kind.startswith("lookahead") else "plan_ms"
            # Time queue sort, snapshot, projection and selection, never KV boundary I/O.
            value = record_decision(metric, boundary_done, len(plan.selected_work_ids))
            plan.ready_at = time.monotonic()
            plan._diag_id = DIAG.context.plan_id
            if overdue in cold_ready:
                scheduler_metrics["device_ready_overdue_cold"] += 1
            plan._device_ready_plan = device_ready_only and overdue not in cold_ready
            plan._cold_ready_pids = set(cold_ready.values())
            if diagnostic_kind != "lookahead_prefetch_driven" or plan.selected_work_ids:
                ready_count = None
                if getattr(DIAG, "final_dir", None) and not lookahead:
                    reserved = set(reserved_work_ids)
                    excluded = set(excluded_proc_ids)
                    ready_count = sum(
                        item.state == "ready" and not item.finished and not getattr(item, "cancel_pending", False)
                        and item.timing_ready and item.remaining_tokens > 0 and work_id not in reserved
                        and item.proc_id not in excluded
                        for work_id, item in items.items()
                    )
                DIAG.emit("plan_built", plan_id=plan._diag_id, plan_kind=DIAG.context.plan_kind, duration_ms=value,
                          source_plan_id=getattr(projected_plan, "_diag_id", None),
                          boundary_ms=(boundary_done - started) * 1000,
                          queue_sort_ms=(sort_done - boundary_done) * 1000, queue_count=len(items),
                          selected=plan.selected_work_ids, used_tokens=plan.used_tokens, pending_ready_count=ready_count,
                          device_ready_only=device_ready_only,
                          cpu_kv_deferred=len(cold_ready),
                          budget_left=plan.remaining_tokens, selected_count=len(plan.selected_work_ids),
                          selected_verify_count=len(plan.verify_slices), selected_prefill_count=len(plan.prefill_slices),
                          seal_reason=plan.seal_reason)
            return plan

        last_prediction = {"signature": None}
        prediction_compare_state = {"pids": set()}
        # source plan number -> ordered [pid set for +1, +2, ...] snapshots.
        # A snapshot is consumed by actual plans, not by the wall-clock tick.
        prediction_snapshots = {}
        # Earliest predicted horizon for each pid; used to label ready/pending
        # claims with 1/3/5/10-step prefetch lead time.
        prediction_horizon_by_pid = {}
        # Service EWMA drives lookahead timing and FastSD-Validate batch waits.
        forward_time_state = {"seconds": None, "samples": 0}
        prediction_state = {"batch": None}
        last_pool_prefetch_signature = None
        pool_epoch = 0

        def observe_forward_duration(duration_s):
            duration = max(0.001, min(float(duration_s), 10.0))
            if forward_time_state["samples"] == 0:
                forward_time_state["seconds"] = duration
            else:
                forward_time_state["seconds"] = (
                    0.8 * float(forward_time_state["seconds"]) + 0.2 * duration
                )
            forward_time_state["samples"] += 1
            scheduler_metrics["batch_compute_samples"] += 1
            scheduler_metrics["batch_compute_total_s"] += duration
            scheduler_metrics["batch_compute_avg_s"] = (
                scheduler_metrics["batch_compute_total_s"] /
                scheduler_metrics["batch_compute_samples"])

        def prepare_budget_prefetch(plan, job, session_hints=(), *, pool_items=None, epoch=None):
            """Prefetch predicted restores within the H1 and residency budgets."""
            incremental = pool_items is not None
            if (not incremental and plan is None) or h1_prefetch is None or not is_accelerator(target_model.device):
                return False
            slices = pool_items if incremental else plan.ordered_slices
            current_pids = set(job.reserved_pids) if job is not None else set()
            current_rows = job.batch if job is not None else ()
            protected = current_pids | (set(slices) if incremental else {sl.proc_id for sl in slices})

            def cancelled():
                return (forward_preempt_event.is_set() or
                        (incremental and (epoch != pool_epoch or (job is not None and job.forward_finished))))

            allow_reclaim_wait = False
            started = time.perf_counter()
            # The single H1 worker serializes forecasts. Live admission can
            # cancel one between victims without waiting for its host copies.
            with nullcontext() if async_pool_budget else budget_reclaim_lock:
                if cancelled():
                    return False
                lock_wait_ms = (time.perf_counter() - started) * 1000
                h1_prefetch.collect()
                candidates = {}
                required = set()
                unavailable = set()
                capacity_skips = 0
                residency_skips = 0
                growth = 0
                if separate_h1:
                    # Reserve enough physical headroom to fill the live pool
                    # even if every outstanding H1 prediction is wrong.
                    headroom = max(0, residency_manager.budget_bytes - residency_manager.used_bytes())
                    stage_free = target_free_memory() - residency_manager.emergency_free_bytes - headroom
                with cache_lock:
                    per_token = cache_bytes_per_token()
                    reclaimable = {
                        pid: ticket.nbytes for pid, ticket in h1_prefetch.tickets.items()
                        if pid not in protected and ticket.state != "claimed"
                        and (allow_reclaim_wait or h1_prefetch.driver.ready(ticket))
                    }
                    prefetch_spare = h1_prefetch.max_bytes - h1_prefetch.reserved_bytes + sum(reclaimable.values())
                    # Live admission can pick a subset of the forecast. Do not
                    # evict for an impossible pair of full long-context batches.
                    partial = incremental or (fast_validate and session_lookahead and not paged)
                    if separate_h1:
                        spare = stage_free
                    elif partial:
                        tick = plan_sequence["tick"]
                        held = protected | residency.protected_snapshot()
                        fixed = residency_manager.non_evictable_bytes(tick, held)
                        capacity = residency_manager.budget_bytes
                        if paged:
                            capacity = min(capacity, paged_pool.capacity * paged_pool.block_bytes)
                        spare = (capacity - fixed
                                 - budget_extra_for(current_rows, count_pending=True) + sum(reclaimable.values()))
                    for sl in slices:
                        if cancelled():
                            return False
                        pid = sl if incremental else sl.proc_id
                        record = residency_manager.get(pid)
                        if incremental:
                            # A pool reserves only the restore. A later ready
                            # subset pays for KV growth at real admission.
                            if record is None or record.state != CPU_RESIDENT or pid in current_pids:
                                continue
                            fresh = False
                        else:
                            fresh = (sl.task_type == "prefill" and sl.offset == 0) or (validate_chain and record is None)
                        if paged and not incremental:
                            if fresh or pid in current_pids:
                                growth += paged_pool.rounded_bytes(sl.forward_token_count)
                            else:
                                length = record.valid_len if record is not None else 0
                                growth += (paged_pool.rounded_bytes(length + sl.forward_token_count)
                                           - paged_pool.rounded_bytes(length))
                        elif not partial:
                            growth += sl.forward_token_count * per_token
                        # A projected continuation of an in-flight row will
                        # inherit that row's GPU KV once its forward completes.
                        if fresh or pid in current_pids or (record is not None and record.state == GPU_RESIDENT):
                            continue
                        if pid in required:
                            continue
                        required.add(pid)
                        source, size = h1_prefetch.budget_source(pid)
                        if source is None:
                            unavailable.add(pid)
                        elif size > prefetch_spare:
                            capacity_skips += 1
                        elif size:
                            if partial:
                                # Reserve growth only for selected restores. Other
                                # rows are re-budgeted before every real forward.
                                increase = 0 if incremental else sl.forward_token_count * per_token
                                if size + increase > spare:
                                    residency_skips += 1
                                    continue
                                spare -= size + increase
                                growth += increase
                            candidates[pid] = (source, size)
                            prefetch_spare -= size
                scheduler_metrics["prefetch_skipped_residency"] += residency_skips
                scheduler_metrics["prefetch_skipped_no_memory"] += capacity_skips
                if not required and not session_hints:
                    return False

                def extra_bytes():
                    return budget_extra_for(current_rows, count_pending=True) + growth + restore_bytes

                restore_bytes = sum(size for _, size in candidates.values())
                extra = None
                residual = None
                evicted = 0
                submitted = []
                outcome = "complete"
                if partial and not candidates and (capacity_skips or residency_skips or unavailable):
                    outcome = "no_admissible_copy"
                elif unavailable and not partial:
                    outcome = "source_unavailable"
                elif candidates:
                    extra = extra_bytes()
                    # Give up stale forecasts only when their reservations
                    # would otherwise compete for residency or H1 capacity.
                    deficit = h1_prefetch.reserved_bytes + restore_bytes - h1_prefetch.max_bytes
                    if not separate_h1:
                        deficit = max(budget_deficit(extra, target_free_memory()), deficit)
                    with cache_lock:
                        if cancelled():
                            return False
                        if deficit > 0:
                            h1_prefetch.discard_candidates(reclaimable, wait=allow_reclaim_wait,
                                                           max_bytes=deficit, demand=False)
                            extra = extra_bytes()
                    if not separate_h1:
                        evicted = rebalance_cache_memory(protected, budget_extra_bytes=extra, prefetch_room=True,
                                                         lock_wait_ms=lock_wait_ms, cancelled=cancelled)

                    def remaining_deficit():
                        free = target_free_memory()
                        extra = extra_bytes()
                        deficit = budget_deficit(extra, free)
                        if paged:
                            deficit = max(deficit, residency_manager.emergency_free_bytes - free,
                                          extra - h1_prefetch.reserved_bytes - paged_pool.available_bytes())
                        return deficit

                    residual = 0 if separate_h1 else remaining_deficit()
                    # Speculative prefetch never waits for unrelated D2H
                    # drains while holding the reclaim lock.  Forward owns
                    # the next budget decision.
                    if incremental and residual and residual < restore_bytes:
                        # Some evicted storage may still be behind D2H fences.
                        # Submit whatever already fits without synchronizing.
                        available = restore_bytes - residual
                        for pid, (_, size) in list(candidates.items()):
                            if size <= available:
                                available -= size
                            else:
                                del candidates[pid]
                                restore_bytes -= size
                                residency_skips += 1
                                scheduler_metrics["prefetch_skipped_residency"] += 1
                        extra = extra_bytes()
                        residual = remaining_deficit()
                    if residual or not candidates:
                        outcome = "insufficient_space"
                    else:
                        for pid, (source, _) in candidates.items():
                            if cancelled():
                                outcome = "forward_preempted"
                                break
                            if incremental:
                                # Yield to admission between copies. On an idle
                                # device the first completed restore can run now.
                                if job is None and submitted:
                                    first = matching_h1_candidate(submitted[0])
                                    if first is not None and h1_prefetch.driver.ready(first):
                                        outcome = "ready_to_dispatch"
                                        break
                            if not h1_prefetch.prepare(pid, wait_for_source=True, budget_source=source,
                                                       cancelled=cancelled):
                                outcome = "forward_preempted" if cancelled() else "submit_failed"
                                if incremental:
                                    continue
                                break
                            submitted.append(pid)
                        if separate_h1 and job is not None and submitted and not cancelled():
                            # Copies already run independently. Prepare only for
                            # their possible promotion, never evict to stage H1.
                            promoted = sum(candidates[pid][1] for pid in submitted)
                            extra = budget_extra_for(current_rows) + promoted
                            evicted = rebalance_cache_memory(protected, budget_extra_bytes=extra,
                                                             prefetch_room=True, cancelled=cancelled,
                                                             lock_wait_ms=lock_wait_ms, placed_bytes=promoted)
                            if cancelled():
                                outcome = "forward_preempted"
                        if outcome != "complete" and not incremental:
                            h1_prefetch.discard_candidates([*submitted, pid])
                elapsed_ms = (time.perf_counter() - started) * 1000
                if required:
                    scheduler_metrics["kv_prefetch_budget_checks"] += 1
                    scheduler_metrics["kv_prefetch_budget_ms_total"] += elapsed_ms
                    outcomes = scheduler_metrics.setdefault("kv_prefetch_budget_outcomes", {})
                    outcomes[outcome] = outcomes.get(outcome, 0) + 1
                    if window_round or DIAG.final_dir:
                        DIAG.emit("window_kv_activity", reason="prefetch_budget_check", duration_ms=elapsed_ms,
                                  plan_id=getattr(plan, "_diag_id", None), outcome=outcome,
                                  required_copies=len(required), capacity_skips=capacity_skips, residency_skips=residency_skips,
                                  reused_copies=len(required) - len(candidates) - len(unavailable) - capacity_skips - residency_skips,
                                  submitted_copies=len(submitted), required_proc_ids=sorted(required),
                                  submitted_proc_ids=submitted, unavailable_proc_ids=sorted(unavailable),
                                  restore_bytes=restore_bytes, extra_bytes=extra, residual_deficit_bytes=residual,
                                  evicted=evicted, used_bytes=residency_manager.used_bytes(),
                                  budget_bytes=residency_manager.budget_bytes)
                if incremental:
                    return bool(submitted)
                if outcome != "complete":
                    return False

                hinted_copies = []
                if session_hints:
                    # Primary restores are now accounted for in reserved_bytes.
                    # Additional forecasts use only spare capacity after both
                    # batches' known growth. They never initiate eviction.
                    reserved = h1_prefetch.reserved_bytes
                    extra = budget_extra_for(current_rows, count_pending=True) + growth
                    future_allocations = max(0, extra - reserved)
                    free = target_free_memory() - residency_manager.emergency_free_bytes
                    spare = min(residency_manager.budget_bytes - residency_manager.used_bytes() - extra,
                                free if paged else free - future_allocations, h1_prefetch.max_bytes - reserved)
                    if paged:
                        spare = min(spare, paged_pool.available_bytes() - future_allocations)
                    for pid in session_hints:
                        if spare <= 0:
                            break
                        source, size = h1_prefetch.budget_source(pid)
                        if source is None or not 0 < size <= spare:
                            continue
                        reserved_before = h1_prefetch.reserved_bytes
                        if h1_prefetch.prepare(pid, budget_source=source, session_hint=True):
                            hinted_copies.append(pid)
                        # A failed submission can retain a destination while DMA drains.
                        spare -= max(0, h1_prefetch.reserved_bytes - reserved_before)
                    if hinted_copies:
                        scheduler_metrics["prefetch_session_copies"] = (
                            scheduler_metrics.get("prefetch_session_copies", 0) + len(hinted_copies))
                        DIAG.emit("window_kv_activity", reason="session_lookahead_prefetch",
                                  plan_id=getattr(plan, "_diag_id", None), submitted_proc_ids=hinted_copies,
                                  submitted_copies=len(hinted_copies))
                return bool(submitted or hinted_copies)

        def refresh_prefetch():
            """Plan future KV copies. Only the frozen experiment reuses the plan for admission."""
            frozen = getattr(self.args, "freeze_prefetch_batch", False)
            if snapshot_stop_requested() or not prefetch_enabled or not getattr(self.args, "kv_prefetch", True):
                return
            overlap_enabled = not use_h1_prefetch or (transfers.enabled and transfers.mode == "overlap")
            if not overlap_enabled and not frozen:
                return
            job = in_flight["job"]
            if frozen and (job is None or prediction_state["batch"] is not None):
                return
            can_prefetch_kv = (overlap_enabled and residency_manager.active
                               and residency_manager.cpu_resident_count() > 0)
            if not can_prefetch_kv and not frozen:
                # Nothing is offloaded, so there is nothing to prefetch.
                return
            # O(1) signature: queue version + acceptance version + plan tick.
            signature = (
                task_queues.version,
                accept_stats_version[0],
                plan_sequence["tick"],
            )
            if signature == last_prediction["signature"]:
                return
            scheduler_metrics["prefetch_refresh_count"] += 1
            now = time.monotonic()
            estimate = forward_time_state["seconds"]
            planning_time = now
            horizon_ms = 0.0
            if job is not None and estimate is not None:
                elapsed = max(0.0, now - float(job.ready_at))
                remaining = max(0.0, float(estimate) - elapsed)
                planning_time = now + remaining
                horizon_ms = remaining * 1000.0
            scheduler_metrics["forward_estimate_s"] = (
                float(estimate) if estimate is not None else 0.0
            )
            scheduler_metrics["lookahead_horizon_ms"] = horizon_ms
            predicted_plans = []
            projected = in_flight["plan"]
            step_gap = float(estimate) if estimate is not None else 0.0
            prediction_tick = plan_sequence["tick"]
            lookahead_rounds = 1 if use_h1_prefetch else PREFETCH_LOOKAHEAD_ROUNDS
            for step in range(1, lookahead_rounds + 1):
                if fifo_planner:
                    lookahead = build_standard_sd_plan(lookahead=True, projected_plan=projected)
                else:
                    lookahead = build_plan(
                        projected_plan=projected,
                        diagnostic_kind="lookahead_prefetch_driven" if frozen else "lookahead",
                        planning_time=planning_time + step_gap * (step - 1),
                    )
                scheduler_metrics["lookahead_build_count"] += 1
                predicted_plans.append(lookahead)
                projected = lookahead
                if not lookahead.verify_proc_ids:
                    break

            first_lookahead = predicted_plans[0] if predicted_plans else None
            if frozen and first_lookahead is not None and first_lookahead.selected_work_ids:
                prediction_state["batch"] = first_lookahead
                scheduler_metrics["prefetch_driven_predictions"] += 1
            if not can_prefetch_kv:
                last_prediction["signature"] = signature
                return

            session_hints = []
            if session_lookahead and job is not None and first_lookahead is not None:
                # Real queued work has priority. Use the remaining forecast
                # slots for likely future proposals from known sessions.
                excluded = {item.proc_id for item in first_lookahead._all_items}
                excluded.update(item.proc_id for item in task_queues.iter_items()
                                if (validate_fifo or item.task_type == "prefill") and not item.finished)
                excluded.update(lifecycle.pending)
                excluded.update(eos_releases)
                forecast = residency_manager.predict_sessions(
                    first_lookahead.max_num_seqs - first_lookahead.slots_consumed,
                    now=now, next_forward_at=planning_time, in_flight=job.reserved_pids, exclude=excluded,
                    cpu_only=fast_validate, fifo=validate_fifo)
                session_hints = [pid for pid in forecast if pid not in job.reserved_pids
                                 and residency_manager.state_of(pid) == CPU_RESIDENT]
                scheduler_metrics["prefetch_session_predictions"] += len(session_hints)
                forecast_size = first_lookahead.slots_consumed + len(forecast)
                scheduler_metrics["prefetch_session_forecast_peak"] = max(
                    scheduler_metrics.get("prefetch_session_forecast_peak", 0), forecast_size)
                if forecast:
                    DIAG.emit("window_kv_activity", reason="session_lookahead_prediction",
                              plan_id=getattr(first_lookahead, "_diag_id", None),
                              forecast_size=forecast_size, forecast_proc_ids=forecast, cpu_hint_count=len(session_hints))

            # Preserve planner order across all projected rounds; the worker
            # treats this sequence as its transfer priority.
            ordered_pids = []
            horizons = {}
            seen_pids = set()
            for horizon, predicted in enumerate(predicted_plans, 1):
                for pid in predicted.verify_proc_ids:
                    if pid not in seen_pids:
                        seen_pids.add(pid)
                        ordered_pids.append(pid)
                        horizons[pid] = horizon

            prediction_compare_state["pids"] = set(
                first_lookahead.verify_proc_ids if first_lookahead is not None else ())
            # A prediction made at tick T for tick T+step is consumed when that
            # future plan is actually admitted.  Keeping it keyed by tick lets
            # us report accuracy separately for 1/3/5/10-step horizons.
            # prediction_tick is the next plan number: the in-flight plan has
            # already consumed its tick.  Horizon 1 therefore occupies
            # prediction_tick itself, horizon 2 the following tick, etc.
            prediction_snapshots[prediction_tick] = [
                set(predicted.verify_proc_ids) for predicted in predicted_plans
            ]
            for stale in [tick for tick in prediction_snapshots
                          if tick < prediction_tick - lookahead_rounds]:
                prediction_snapshots.pop(stale, None)
            prediction_horizon_by_pid.clear()
            prediction_horizon_by_pid.update(horizons)
            scheduler_metrics["prefetch_lookahead_effective_rounds"] = max(
                scheduler_metrics.get("prefetch_lookahead_effective_rounds", 0),
                len(predicted_plans))

            protected = residency.protected_snapshot()
            # Only a CPU-resident cache can be prefetched; issuing for a cache
            # already on the GPU would mint an empty ticket every plan.
            safe_pids = []
            h2_count = 0
            for pid in ordered_pids:
                horizon = horizons[pid]
                if not use_h1_prefetch and (horizon > PREFETCH_HORIZON_LIMIT or
                        (horizon == 2 and h2_count >= PREFETCH_H2_MAX_PIDS)):
                    skipped = scheduler_metrics["prefetch_skipped_horizon"]
                    key = str(horizon)
                    skipped[key] = skipped.get(key, 0) + 1
                    continue
                if pid not in protected and residency_manager.state_of(pid) == CPU_RESIDENT:
                    safe_pids.append(PrefetchTarget(pid, horizon, prediction_tick))
                    h2_count += int(horizon == 2)
            on_gpu = sum(1 for pid in ordered_pids
                         if residency_manager.state_of(pid) == GPU_RESIDENT)
            if on_gpu:
                scheduler_metrics["prefetch_skipped_on_gpu"] = (
                    scheduler_metrics.get("prefetch_skipped_on_gpu", 0) + on_gpu)
            if first_lookahead is not None:
                DIAG.emit("prefetch_prediction", plan_id=getattr(first_lookahead, "_diag_id", None),
                          protected_proc_ids=sorted(protected), ordered_verify_pids=ordered_pids,
                          transfer_proc_ids=[target.pid for target in safe_pids],
                          transfer_horizons={str(target.pid): target.horizon for target in safe_pids},
                          assumptions=getattr(first_lookahead, "prediction_assumptions", ()),
                          next_cursor=first_lookahead.next_wrr_cursor,
                          next_cycle=first_lookahead.next_cycle,
                          policy=getattr(self.args, "scheduler_policy", "legacy"))
            if not ordered_pids and not task_queues.has_live_task("verify"):
                scheduler_metrics["prefetch_no_verify_candidates"] += 1
            if local_budget_prefetch:
                submitted = prepare_budget_prefetch(first_lookahead, job, session_hints)
            else:
                submitted = prefetch_coordinator.refresh(safe_pids, prediction_tick=prediction_tick)
            if submitted:
                scheduler_metrics["prefetch_intents_issued"] = (
                    scheduler_metrics.get("prefetch_intents_issued", 0) + 1)
            reserved_prefetch = (
                h1_prefetch.reserved_bytes if h1_prefetch is not None else
                int(transfers.metrics.get("prefetch_reserved_bytes", 0) or 0)
            )
            scheduler_metrics["max_prefetch_reserved_bytes"] = max(
                scheduler_metrics.get("max_prefetch_reserved_bytes", 0), reserved_prefetch
            )
            scheduler_metrics["max_total_kv_plus_prefetch_bytes"] = max(
                scheduler_metrics.get("max_total_kv_plus_prefetch_bytes", 0),
                residency_manager.used_bytes() + reserved_prefetch,
            )
            last_prediction["signature"] = signature
            scheduler_metrics["prefetch_prediction_versions"] = scheduler_metrics.get("prefetch_prediction_versions", 0) + 1

        def extend_pools(job):
            started = time.perf_counter()
            cursor = job.plan.next_wrr_cursor if job else scheduler_state["wrr_cursor"]
            added = pools.refresh(
                work_items, cursor=cursor, now=time.monotonic(), accept_stats=accept_stats_snapshot(),
                category_for=category_for, latency_priority=self.args.enable_latency_priority,
                reserved_pids=job.reserved_pids if job else ())
            elapsed = record_decision("lookahead_ms", started, len(added))
            scheduler_metrics["lookahead_build_count"] += 1
            for member in added:
                kind = member.generation.phase
                scheduler_metrics["pool_" + kind + "_admissions"] += 1
                if member.slot == 1:
                    scheduler_metrics["pool_" + kind + "_generations"] += 1
            if DIAG.active:
                DIAG.emit("plan_built", plan_kind="lookahead_pool", plan_id=time.monotonic_ns(),
                          source_plan_id=job.plan._diag_id if job else None, duration_ms=elapsed,
                          selected=[m.item.work_id for m in added], selected_count=len(added),
                          pool_entries=[(m.item.work_id, m.generation.phase, m.generation.number,
                                         m.slot, m.item.category, m.score) for m in added])

        def issue_pool_copies(job, pids, epoch):
            if prepare_budget_prefetch(job.plan if job else None, job, pool_items=pids, epoch=epoch):
                scheduler_metrics["prefetch_intents_issued"] += 1
            record_pool_reservations()

        def record_pool_reservations():
            reserved = h1_prefetch.reserved_bytes
            scheduler_metrics["max_prefetch_reserved_bytes"] = max(
                scheduler_metrics["max_prefetch_reserved_bytes"], reserved)
            scheduler_metrics["max_total_kv_plus_prefetch_bytes"] = max(
                scheduler_metrics["max_total_kv_plus_prefetch_bytes"], residency_manager.used_bytes() + reserved)

        def prefetch_pool(job, items=None):
            nonlocal last_pool_prefetch_signature
            if (not prefetch_enabled or not residency_manager.active or not transfers.enabled
                    or transfers.mode != "overlap" or not residency_manager.cpu_resident_count()):
                return
            if items is None:
                items = pools.available()
            if not items:
                return
            pids = tuple(item.proc_id for item in items
                         if not (item.task_type == "prefill" and item.cursor == 0)
                         and item.request.get("prompt") is None)
            if not pids:
                return
            signature = (task_queues.version, plan_sequence["tick"], job is None, pids,
                         h1_prefetch.reserved_bytes if h1_prefetch is not None else 0)
            if signature == last_pool_prefetch_signature:
                return
            last_pool_prefetch_signature = signature
            scheduler_metrics["prefetch_refresh_count"] += 1
            if async_pool_budget:
                # Never pass mutable WorkItems to the worker. An idle, all-cold
                # frontier also runs here so new hot ingress can bypass it.
                epoch = pool_epoch
                h1_prefetch.submit_budget(lambda: issue_pool_copies(job, pids, epoch))
            elif local_budget_prefetch:
                issue_pool_copies(job, pids, pool_epoch)
            else:
                # CUDA process TP uses the existing rank-coordinated worker.
                if h1_prefetch.submit([pid for pid in pids
                                       if residency_manager.state_of(pid) == CPU_RESIDENT
                                       and matching_h1_candidate(pid) is None]):
                    scheduler_metrics["prefetch_intents_issued"] += 1
                record_pool_reservations()

        def refresh_pool():
            job = in_flight["job"]
            if snapshot_stop_requested() or job is None or not job.forward_started:
                return
            if not job.prediction_started:
                pools.started(job.plan)
                job.prediction_started = True
            extend_pools(job)
            if prefetch_enabled and not job.forward_finished:
                prefetch_pool(job)

        def mark_cold_plan(plan, pids):
            # Only pending copies in an executable frontier can block admission.
            # A ready ticket or an empty queue is not an I/O dependency.
            if not DIAG.kv_io_traced or h1_prefetch is None:
                return
            pending = []
            with cache_lock:
                for pid in pids:
                    ticket = matching_h1_candidate(pid)
                    if ticket is not None:
                        if h1_prefetch.driver.ready(ticket):
                            return
                        pending.append(DIAG.ticket_fields(ticket)["ticket_id"])
            plan._kv_wait_tickets = pending

        def build_pool_plan(*, draining=False):
            nonlocal pool_epoch
            prepare_plan_boundary()
            extend_pools(None)
            started = time.perf_counter()
            items = pools.available()
            frontiers = pools.current_ids()
            current = set().union(*frontiers.values())
            with cache_lock:
                ready = [item for item in items if device_ready(item)]
                if async_pool_budget and (draining or ready):
                    pool_epoch += 1
            # Without H1 a cold row cannot become ready until it wins a
            # normal WRR visit. FIFO always competes by arrival time.
            candidates = ready if pool_ready_first else items
            fallback = False
            heads = []
            if pool_ready_first and items and not ready:
                heads = [item for item in items if item.work_id in current
                         and residency_manager.state_of(item.proc_id) != EVICTION_PENDING]
                if not draining:
                    io_start = time.perf_counter()
                    prefetch_pool(None, heads)
                    started += time.perf_counter() - io_start
                    if not async_pool_budget:
                        ready = [item for item in items if device_ready(item)]
                        candidates = ready
                pending = async_pool_budget and h1_prefetch.budget_work is not None
                if heads and (draining or not pending) and not ready and (
                        draining or h1_prefetch is None or not any(
                            matching_h1_candidate(item.proc_id) is not None for item in heads)):
                    fallback = True
                    candidates = heads
                    scheduler_metrics["device_ready_idle_demand_plans"] += 1
            DIAG.context.plan_kind = "admission"
            DIAG.context.plan_id = time.monotonic_ns()
            plan = pools.plan(
                work_items, candidates, cursor=scheduler_state["wrr_cursor"],
                cycle=scheduler_state["current_cycle"], token_budget=self.args.token_budget,
                demand=fallback, validate_kv_budget=validate_kv_budget,
                admit_kv=paged_admission() if not validate_chain else None)
            if not plan.selected_work_ids and heads and not fallback and not draining:
                mark_cold_plan(plan, (item.proc_id for item in heads))
            if not pool_ready_first:
                plan._device_ready_plan = False
            ready_ids = {item.work_id for item in ready}
            selected_ids = set(plan.selected_work_ids)
            backfilled = 0
            if pool_ready_first and selected_ids - current:
                for phase, keys in frontiers.items():
                    if keys - ready_ids:
                        backfilled += sum(pools.members[key].generation.phase == phase
                                          for key in selected_ids - current)
            demand_rows = sum(key not in ready_ids for key in plan.selected_work_ids)
            overdue_rows = sum(item.is_overdue_prefill for item in plan._selected_items)
            scheduler_metrics["pool_overdue_prefill_selected"] += overdue_rows
            plan.ready_at = time.monotonic()
            plan._diag_id = DIAG.context.plan_id
            elapsed = record_decision("plan_ms", started, len(plan.selected_work_ids))
            DIAG.emit("plan_built", plan_kind="admission", plan_id=plan._diag_id, duration_ms=elapsed,
                      queue_count=len(work_items), pending_ready_count=len(ready), pool_count=len(items),
                      cpu_kv_deferred=len(items) - len(ready) - demand_rows, pool_demand=bool(demand_rows),
                      pool_demand_rows=demand_rows, device_ready_only=plan._device_ready_plan,
                      pool_overdue_prefill_selected=overdue_rows,
                      pool_ready_deferred=len(ready_ids - current - selected_ids),
                      pool_next_selected=len(selected_ids - current), pool_cold_backfill=backfilled,
                      pool_selected_generations=[(key, pools.members[key].generation.phase,
                                                  pools.members[key].generation.number)
                                                 for key in plan.selected_work_ids],
                      pool_prefill_selected=sum(pools.members[key].generation.phase == "prefill"
                                                for key in plan.selected_work_ids),
                      selected=plan.selected_work_ids, selected_count=len(plan.selected_work_ids),
                      selected_verify_count=len(plan.verify_slices), selected_prefill_count=len(plan.prefill_slices),
                      used_tokens=plan.used_tokens, budget_left=plan.remaining_tokens, seal_reason=plan.seal_reason)
            return plan

        def build_device_ready_plan():
            plan = build_plan(device_ready_only=True)
            if plan.selected_work_ids or not plan._cold_ready_pids:
                return plan

            # With no runnable device KV, try H1 before admitting a demand
            # restore. A completed ticket wakes the idle control loop.
            refresh_prefetch()
            if any(matching_h1_candidate(pid) is not None for pid in plan._cold_ready_pids):
                mark_cold_plan(plan, plan._cold_ready_pids)
                return plan

            # Guarantee progress when a CPU source cannot be prefetched or
            # the forecast does not fit. Never do this alongside ready rows.
            scheduler_metrics["device_ready_idle_demand_plans"] = (
                scheduler_metrics.get("device_ready_idle_demand_plans", 0) + 1)
            return build_plan(max_num_seqs=1)

        def predict_prefetch_driven_batch():
            job = in_flight["job"]
            if snapshot_stop_requested() or job is None or prediction_state["batch"] is not None:
                return
            now = time.monotonic()
            estimate = forward_time_state["seconds"]
            remaining = max(0.0, estimate - max(0.0, now - job.ready_at)) if estimate is not None else 0.0
            plan = build_plan(
                projected_plan=job.plan, diagnostic_kind="lookahead_prefetch_driven",
                planning_time=now + remaining,
            )
            if not plan.selected_work_ids:
                return
            prediction_state["batch"] = plan
            scheduler_metrics["prefetch_driven_predictions"] += 1
            if h1_prefetch is None:
                return
            # Protect growth for both batches as well as GPU sources still
            # retained by D2H. H1 independently checks device free memory.
            growth = (job.plan.used_tokens + plan.used_tokens) * cache_bytes_per_token()
            overlap_budget = residency_manager.budget_bytes - growth
            for sl in plan.ordered_slices:
                # A projected continuation can be selected, but its source
                # may still be changing in the current plan.
                if sl.proc_id in job.reserved_pids:
                    continue
                record = residency_manager.get(sl.proc_id)
                if (record is None or record.state != CPU_RESIDENT
                        or (sl.task_type == "prefill" and sl.offset == 0)):
                    continue
                with residency_manager.lock:
                    # The executor may not have restored the current batch's
                    # CPU-resident rows yet. Reserve their full restore footprint.
                    restore_bytes = sum(current.nbytes for pid in job.reserved_pids
                                        if (current := residency_manager.get(pid)) is not None
                                        and current.state == CPU_RESIDENT)
                    used_bytes = residency_manager.used_bytes()
                peak_bytes = (used_bytes + restore_bytes + transfers.pending_d2h_bytes()
                              + h1_prefetch.reserved_bytes + record.nbytes)
                if peak_bytes <= overlap_budget and h1_prefetch.prepare(sl.proc_id, wait_for_source=True):
                    scheduler_metrics["prefetch_driven_submitted_copies"] += 1

        def build_prefetch_driven_plan():
            frozen = prediction_state["batch"]
            prediction_state["batch"] = None
            if frozen is None:
                return build_plan()

            started = time.perf_counter()
            plan = revalidate_batch(frozen, work_items)
            scheduler_metrics["prefetch_driven_invalidated_slices"] += (
                frozen.slots_consumed - plan.slots_consumed
            )
            if not plan.selected_work_ids:
                return build_plan()

            prepare_plan_boundary()
            # Charge the original WRR visits for a dispatched plan, even
            # when a slice became invalid. Do not backfill from the queue.
            prediction_id = frozen._diag_id
            scheduler_metrics["prefetch_driven_dispatches"] += 1
            duration_ms = (time.perf_counter() - started) * 1000
            scheduler_metrics["plan_ms_total"] += duration_ms
            scheduler_metrics["plan_ms_count"] += 1
            scheduler_metrics["plan_ms_max"] = max(scheduler_metrics["plan_ms_max"], duration_ms)
            plan._diag_id = time.monotonic_ns()
            plan.prediction_id = prediction_id
            plan.ready_at = time.monotonic()
            DIAG.emit("plan_built", plan_id=plan._diag_id, plan_kind="prefetch_driven_admission",
                      duration_ms=duration_ms, prediction_id=prediction_id,
                      selected=plan.selected_work_ids, used_tokens=plan.used_tokens,
                      budget_left=plan.remaining_tokens, selected_count=len(plan.selected_work_ids),
                      selected_verify_count=len(plan.verify_slices), selected_prefill_count=len(plan.prefill_slices))
            return plan

        def submit_plan(plan):
            """Atomically admit the whole plan, then hand it to the executor."""
            nonlocal active_single_pid

            item_by_id = {item.work_id: item for item in plan._selected_items}
            batch = [_slice_request(item_by_id[sl.work_id], sl) for sl in plan.ordered_slices]
            if getattr(plan, "_device_ready_plan", False):
                for req in batch:
                    req["_device_ready_plan"] = True
            reserved_pids = {req["proc_id"] for req in batch}
            actual_verify_pids = {sl.proc_id for sl in plan.verify_slices}
            predicted_pids = set(prediction_compare_state.get("pids") or ())
            if predicted_pids:
                prediction_hits = predicted_pids & actual_verify_pids
                prediction_misses = actual_verify_pids - predicted_pids
                prediction_wasted = predicted_pids - actual_verify_pids
                scheduler_metrics["prefetch_prediction_plans"] += 1
                scheduler_metrics["prefetch_prediction_predicted"] += len(predicted_pids)
                scheduler_metrics["prefetch_prediction_actual"] += len(actual_verify_pids)
                scheduler_metrics["prefetch_prediction_hits"] += len(prediction_hits)
                scheduler_metrics["prefetch_prediction_misses"] += len(prediction_misses)
                scheduler_metrics["prefetch_prediction_wasted"] += len(prediction_wasted)
                prediction_compare_state["pids"] = set()

            current_tick = plan_sequence["tick"]
            snapshots = list(prediction_snapshots.items())
            for source_tick, horizon_plans in snapshots:
                delta = current_tick - source_tick + 1
                if delta < 1:
                    continue
                if delta > len(horizon_plans):
                    prediction_snapshots.pop(source_tick, None)
                    continue
                horizon_pids = horizon_plans[delta - 1]
                bucket = scheduler_metrics["prefetch_prediction_by_horizon"].setdefault(
                    str(delta),
                    {"plans": 0, "predicted": 0, "actual": 0,
                     "hits": 0, "misses": 0, "wasted": 0},
                )
                bucket["plans"] += 1
                scheduler_metrics["prediction_snapshots_consumed"] += 1
                bucket["predicted"] += len(horizon_pids)
                bucket["actual"] += len(actual_verify_pids)
                bucket["hits"] += len(horizon_pids & actual_verify_pids)
                bucket["misses"] += len(actual_verify_pids - horizon_pids)
                bucket["wasted"] += len(horizon_pids - actual_verify_pids)
            ready_at = getattr(plan, "ready_at", time.monotonic())
            DIAG.emit("plan_submitted", plan_id=getattr(plan,"_diag_id",None), ready_at=ready_at, selected=[diag_req(r) for r in batch])
            reserve_admission_plan(plan)
            dispatched_ns = time.monotonic_ns()
            for item in item_by_id.values():
                enqueued_ns = item.request.get("_diag_http_queue_mono_ns")
                if enqueued_ns is None and fifo_baseline:
                    enqueued_ns = round(item.request["server_enqueue_monotonic"] * 1e9)
                if enqueued_ns is not None and not hasattr(item, "target_queue_wait_ms"):
                    item.target_queue_wait_ms = max(0, dispatched_ns - enqueued_ns) / 1_000_000
            plan_sequence["tick"] += 1
            if getattr(plan, "prediction_id", None) is not None:
                DIAG.emit("prefetch_driven_dispatch", plan_id=plan._diag_id,
                          prediction_id=plan.prediction_id, selected=plan.selected_work_ids)
            tickets = {}
            if residency_manager.active:
                transfers.admit()
                with cache_lock:
                    residency.reserve(reserved_pids)
                    for req in batch:
                        pid = req["proc_id"]
                        req["_plan_ready_at"] = ready_at
                        req["_prediction_horizon"] = prediction_horizon_by_pid.get(pid)
                        cache = kv_cache_manager._past_key_values.get(pid)
                        if cache is not None and not use_h1_prefetch:
                            ticket = residency.claim_locked(pid, cache, id(plan))
                            if ticket is not None:
                                ready = ticket.ready()
                                is_verify = req.get("task_type") == "verify"
                                detail_key = (
                                    "prefetch_verify_ready_hit" if ready else "prefetch_verify_pending_hit"
                                ) if is_verify else (
                                    "prefetch_prefill_ready_hit" if ready else "prefetch_prefill_pending_hit"
                                )
                                scheduler_metrics[detail_key] = scheduler_metrics.get(detail_key, 0) + 1
                                if is_verify:
                                    key = "prefetch_ready_hit" if ready else "prefetch_pending_hit"
                                    scheduler_metrics[key] = scheduler_metrics.get(key, 0) + 1
                                    scheduler_metrics["prefetch_claims"] = scheduler_metrics.get("prefetch_claims", 0) + 1
                                    intent_at = getattr(ticket, "intent_at", None)
                                    claimed_at = getattr(ticket, "claimed_at", None)
                                    if intent_at is not None and claimed_at is not None:
                                        lead_ms = max(0.0, (claimed_at - intent_at) * 1000.0)
                                        scheduler_metrics["prefetch_claim_lead_ms_sum"] = (
                                            scheduler_metrics.get("prefetch_claim_lead_ms_sum", 0.0) + lead_ms
                                        )
                                        scheduler_metrics["prefetch_claim_lead_ms_max"] = max(
                                            scheduler_metrics.get("prefetch_claim_lead_ms_max", 0.0), lead_ms
                                        )
                                horizon = ticket.horizon
                                if horizon is not None:
                                    state_name = "ready" if ready else "pending"
                                    if is_verify:
                                        horizon_key = (
                                            "prefetch_ready_by_horizon" if ready
                                            else "prefetch_pending_by_horizon"
                                        )
                                    else:
                                        horizon_key = (
                                            "prefetch_prefill_ready_by_horizon" if ready
                                            else "prefetch_prefill_pending_by_horizon"
                                        )
                                    bucket = scheduler_metrics[horizon_key].setdefault(
                                        str(horizon), {state_name: 0}
                                    )
                                    bucket[state_name] += 1
                                tickets[pid] = req["_cache_ticket"] = ticket
            else:
                for req in batch:
                    req["_plan_ready_at"] = ready_at
            job = _ExecutionJob(
                plan=plan, item_by_id=item_by_id, batch=batch, reserved_pids=reserved_pids,
                cache_tickets=tickets, ready_at=ready_at)
            in_flight["plan"] = plan
            in_flight["job"] = job
            scheduler_metrics["iterations"] += 1
            try:
                if PREFETCH_BEFORE_SUBMIT and not use_h1_prefetch:
                    refresh_prefetch()
                executor.submit(job)
                if single_session and active_single_pid is None:
                    active_single_pid = batch[0]["proc_id"]
                scheduler_metrics["actual_plans"] += 1
            except BaseException:
                in_flight["plan"] = None
                in_flight["job"] = None
                if residency_manager.active:
                    residency.release(reserved_pids)
                    transfers.release_admission()
                    for ticket in tickets.values():
                        transfers.retire(ticket)
                abort_admission_plan(plan)
                raise

        def run_target_batch(batch):
            result = handle_request_batch(batch, return_responses=True)
            if pools is not None:
                in_flight["job"].forward_finished = True
            if prefetch_driven and compute_stream is not None:
                continuing = [pid for pid, response in result.items() if response.get("stop_reason") != "eos"]
                if continuing:
                    scheduler_metrics["batch_end_kv_offloads"] += rebalance_cache_memory((), offload_pids=continuing)
            return result

        run_job = make_forward_job_runner(
            make_forward_batch_runner(
                run_target_batch,
                on_batch_start=(
                    energy_service.enter_active if energy_service is not None else None
                ),
                on_batch_end=(
                    energy_service.exit_active if energy_service is not None else None
                ),
            ),
            stop_requested=snapshot_stop_requested if snapshot_cancel_path else None,
        )

        def run_prefetch_driven_job(job):
            # Fence all successful H1 candidates before the forward. The
            # normal restore path covers any rows with no candidate.
            if h1_prefetch is not None and not snapshot_stop_requested():
                for sl in job.plan.ordered_slices:
                    if snapshot_stop_requested():
                        break
                    wait_started = time.monotonic()
                    wait_epoch_ns = time.time_ns()
                    if h1_prefetch.wait_for_candidate(sl.proc_id):
                        scheduler_metrics["prefetch_driven_wait_ms"] += (time.monotonic() - wait_started) * 1000
                        if DIAG.kv_io_traced:
                            DIAG.kv_io_host_wait(wait_epoch_ns, "h2d", "prefetch_ready")
            return run_job(job)

        def _retire_finished(job, completed):
            finished = set(completed)
            for item in job.item_by_id.values():
                if (
                    item.finished
                    or item.remaining_tokens <= 0
                    or getattr(item, "cancel_pending", False)
                ):
                    finished.add(item.work_id)
            removed = task_queues.remove_work_ids(finished)
            for work_id in finished:
                item = work_items.pop(work_id, None)
                if item is not None:
                    lifecycle.touch(item.proc_id)
            scheduler_metrics["finished_work_items_removed"] += removed
            # Also drop any item that terminated outside this plan.
            task_queues.prune_finished()

        def accumulate_io_stall(item, response):
            if not hasattr(item, "io_stall"):
                item.io_stall = IOStall()
            item.io_stall.add(response)

        def finish_logical_verify(item, response):
            if DIAG.final_dir:
                DIAG.emit("logical_verify", task_id=item.request.get("task_id"), prefix_len=item.base_prefix_len,
                          accepted_tokens=item.accepted_so_far, proposed_tokens=item.total_tokens)
            service = (getattr(item, "forward_gpu_ms_total", 0.0) if compute_stream is not None
                       else item.verify_ms_total) / 1000.0
            elapsed = max(0.0, time.monotonic() - item.request.get("server_enqueue_monotonic", time.monotonic()))
            if gamma_control is not None:
                response.update(gamma_control.finish(item.proc_id,
                    accepted=item.accepted_so_far, proposed=item.total_tokens,
                    request=item.request, verify_s=service, queue_s=max(0, elapsed - service)))
                scheduler_metrics["gamma_rounds"] = gamma_control.rounds
            response["verify_ms"] = item.verify_ms_total
            if getattr(item, "verify_gpu_ms_total", None) is not None:
                response["verify_gpu_ms"] = item.verify_gpu_ms_total
            for metric in ("forward_gpu_ms", "batch_start_delay_ms"):
                response[metric] = getattr(item, metric + "_total", 0.0)
            response.update(item.io_stall.fields())
            if hasattr(item, "target_queue_wait_ms"):
                response["target_queue_wait_ms"] = item.target_queue_wait_ms
            response["request_e2e_ms"] = elapsed * 1000.0
            return response

        def _apply_verify(job, verify_responses):
            """Commit Verify progress and return responses to callers."""

            plan = job.plan
            for sl in plan.verify_slices:
                item = job.item_by_id[sl.work_id]
                if getattr(item, "cancel_pending", False):
                    item.finished = True
                    job.completed.add(item.work_id)
                    continue
                response = verify_responses.get(item.proc_id)
                if response is None:
                    raise RuntimeError(f"missing verify response for {item.work_id}")
                item.verify_ms_total = getattr(item, "verify_ms_total", 0.0) + float(response.get("verify_ms", 0.0))
                if response.get("verify_gpu_ms") is not None:
                    item.verify_gpu_ms_total = getattr(item, "verify_gpu_ms_total", 0.0) + float(response["verify_gpu_ms"])
                for metric in ("forward_gpu_ms", "batch_start_delay_ms"):
                    setattr(item, metric + "_total", getattr(item, metric + "_total", 0.0) + float(response.get(metric, 0.0)))
                accumulate_io_stall(item, response)
                accepted = int(response["accepted"])
                current_prefix = item.base_prefix_len + item.accepted_so_far
                accepted_chunk = max(0, accepted - current_prefix)
                item.cursor += accepted_chunk
                item.accepted_so_far += accepted_chunk
                job.progress[item.work_id] = accepted_chunk
                target_eos = response.get("stop_reason") == "eos"
                if target_eos or accepted_chunk < sl.draft_token_count or item.cursor >= item.total_tokens:
                    item.finished = True
                    job.completed.add(item.work_id)
                    response = dict(response)
                    response["accepted"] = item.base_prefix_len + item.accepted_so_far
                    response = finish_logical_verify(item, response)
                    if target_eos:
                        eos_releases.add(item.proc_id)
                        lifecycle.release(item.proc_id)
                    elif batch_window is not None:
                        decode_s = draft_seconds_per_token(item.request) * item.original_gamma
                        if decode_s > 0:
                            rtt = _safe_float(item.request.get("transport_rtt"))
                            batch_window.expected[item.proc_id] = time.monotonic() + decode_s + rtt
                    response_queues[item.response_key or item.proc_id].put(response)
                else:
                    # An all-accepted internal chunk is still one logical
                    # speculative round.  Do not insert the target's
                    # provisional next token between d_k and d_{k+1};
                    # the correction/final token is used only when the
                    # complete round finishes or a mismatch occurs.
                    item.internal_bridge_token = None
                    item.bridge_pending = 0
                    if item.proc_id in committed_prefix_tokens:
                        committed_prefix_tokens[item.proc_id] = committed_prefix_tokens[item.proc_id][:current_prefix + accepted_chunk]
                    scheduler_metrics["partial_verify"] += 1

        def _apply_prefill(job, prefill_responses):
            plan = job.plan
            for sl in plan.prefill_slices:
                item = job.item_by_id[sl.work_id]
                item.cursor = sl.offset + sl.draft_token_count
                response = prefill_responses[item.proc_id]
                for metric in ("forward_gpu_ms", "batch_start_delay_ms"):
                    setattr(item, metric + "_total", getattr(item, metric + "_total", 0.0) + float(response.get(metric, 0.0)))
                accumulate_io_stall(item, response)
                scheduler_metrics["timing_ready_prefill_forwards"] += 1
                if getattr(item, "cancel_pending", False):
                    # The cancel arrived after admission; the forward is not
                    # interruptible, but its response is suppressed.
                    item.finished = True
                    item.state = "finished"
                    job.completed.add(item.work_id)
                    continue
                if item.cursor >= item.total_tokens:
                    item.finished = True
                    job.completed.add(item.work_id)
                    for metric in ("forward_gpu_ms", "batch_start_delay_ms"):
                        response[metric] = getattr(item, metric + "_total", 0.0)
                    response.update(item.io_stall.fields())
                    if hasattr(item, "target_queue_wait_ms"):
                        response["target_queue_wait_ms"] = item.target_queue_wait_ms
                    response_queues[item.response_key or item.proc_id].put(response)
                else:
                    scheduler_metrics["partial_prefill"] += 1
            for sl in plan.prefill_slices:
                job.progress[sl.work_id] = sl.draft_token_count

        def apply_outcome(outcome):
            """Apply every row, then commit the admitted plan once."""
            job = outcome.job
            plan = job.plan
            committed = False
            try:
                if outcome.error is not None:
                    raise outcome.error

                if outcome.cancelled:
                    abort_admission_plan(plan)
                    _retire_finished(job, job.completed)
                    return

                if pools is not None and not job.prediction_started:
                    # Very short forwards may complete before the start wakeup.
                    pools.started(plan)
                _apply_verify(job, outcome.responses)
                _apply_prefill(job, outcome.responses)
                if fifo_planner:
                    commit_admission_plan(plan, completed_work_ids=job.completed, progress=job.progress)
                else:
                    commit_admission_progress(
                        plan,
                        task_queues,
                        lambda plan, **kwargs: commit_admission_plan(plan,
                            all_items=work_items.values(), category_for=category_for, **kwargs),
                        completed_work_ids=job.completed,
                        progress=job.progress,
                    )
                committed = True

                scheduler_state["wrr_cursor"] = plan.next_wrr_cursor
                scheduler_state["current_cycle"] = plan.next_cycle
                scheduler_metrics["plans"] += 1
                scheduler_metrics["used_tokens"] += plan.used_tokens
                if fifo_baseline and not validate_chain:
                    scheduler_metrics["query_tokens"] = scheduler_metrics.get("query_tokens", 0) + plan.used_tokens
                scheduler_metrics["verify_slices"] += len(plan.verify_slices)
                scheduler_metrics["prefill_slices"] += len(plan.prefill_slices)
                _retire_finished(job, job.completed)
            except BaseException:
                if not committed:
                    abort_admission_plan(plan)
                raise
            finally:
                if committed:
                    observe_forward_duration(time.monotonic() - job.ready_at)
                in_flight["plan"] = None
                in_flight["job"] = None
                residency.release(job.reserved_pids)
                if residency_manager.active:
                    transfers.release_admission()
                    for ticket in job.cache_tickets.values():
                        transfers.retire(ticket)

        # ---------------------- 主循环 -------------------------------

        def tensorize_draft_output(req: dict) -> dict:
            draft_output = req.get("draft_output")
            if not torch.is_tensor(draft_output):
                draft_output = torch.tensor(draft_output, dtype=torch.long)
                if draft_output.dim() == 1:
                    draft_output = draft_output.unsqueeze(0)
                if draft_output.dim() != 2:
                    raise ValueError(
                        "draft_output must be a flat token list or a 2-D tensor"
                    )
                req["draft_output"] = draft_output
            return req

        def check_validate_session(req):
            pid, prompt = req["proc_id"], req["prompt"]
            if req["gamma"] + 1 > self.args.token_budget:
                raise ValueError("Validate bridge + gamma exceeds the forward token budget")
            bridge = int(req["draft_output"][0, 0])
            with cache_lock:
                cache = kv_cache_manager._past_key_values.get(pid)
                if prompt is not None:
                    if cache is not None:
                        raise ValueError("Validate prompt is only allowed on the first round")
                    if min(prompt) < 0 or max(prompt) >= self.vocab_size:
                        raise ValueError("Validate prompt token outside target vocabulary")
                elif cache is None or cache.get_seq_length() != req["prefix_len"] - 1:
                    raise ValueError("Validate continuation requires KV of length prefix_len - 1")
                elif committed_prefix_tokens[pid][-1] != bridge:
                    raise ValueError("Validate bridge must equal the preceding final_token")
            peak = 0
            if validate_kv_budget:
                tokens = req["prefix_len"] + req["gamma"]
                peak = paged_pool.rounded_bytes(tokens) if paged else tokens * validate_bytes_per_token
                if peak > validate_kv_budget:
                    raise ValueError("Validate chain exceeds the target KV budget")
            req["validate_kv_bytes"] = peak

        def canonicalize_ingress(req: dict):
            """Validate one queue message without allowing worker termination."""
            try:
                req = tensorize_draft_output(req)
                req = canonicalize_request(
                    req,
                    max_tokens=int(getattr(self.args, "max_tokens", 400) or 400),
                )
                if bool(req.get("validate_chain")) != validate_chain:
                    raise ValueError("request does not match the target verification protocol")
                if validate_chain:
                    check_validate_session(req)
                elif req["task_type"] == "verify" and req["proc_id"] not in kv_cache_manager._past_key_values:
                    raise ValueError("session has no target cache; prefill required")
                if req.get("task_type") == "verify" and req.get("verify_method") == "rejection":
                    sparse_ids, sparse_probs = decode_sparse_block(
                        req.get("draft_prob_block"),
                        device="cpu",
                        vocab_size=self.vocab_size,
                    )
                    gamma = int(req["gamma"])
                    if int(sparse_ids.shape[0]) != gamma:
                        raise ValueError(
                            "draft probability block row count must equal gamma"
                        )
                    draft_output = req["draft_output"]
                    if req.get("tail_only", False):
                        offset = 1 if req.get("has_bridge_token", False) else 0
                        draft_tokens = draft_output[:, offset:offset + gamma]
                    else:
                        draft_tokens = draft_output[:, req["prefix_len"]:req["prefix_len"] + gamma]
                    q = validate_candidate_support(draft_tokens, sparse_ids, sparse_probs)
                    if validate_chain:
                        req["_draft_distribution"] = sparse_ids, sparse_probs, q
                return req
            except (TypeError, ValueError, KeyError) as exc:
                response_key = req.get("response_key", req.get("proc_id")) if isinstance(req, dict) else None
                response_queue = None
                if response_key is not None:
                    try:
                        response_queue = response_queues[response_key]
                    except (KeyError, TypeError, AttributeError):
                        response_queue = None
                if response_queue is not None:
                    response_queue.put({"error": str(exc)})
                self.color_print(f"[REQUEST-REJECTED] {exc}", 2)
                return None

        def process_ingress_message(req) -> None:
            """Apply one inbound request/control on the control-owner thread."""

            if isinstance(req, dict) and req.get("control_type") == "session_release":
                lifecycle.release(req.get("proc_id"), req.get("response_key"))
                flush_session_releases()
                return
            if isinstance(req, dict):
                lifecycle.touch(req.get("proc_id"))
            if isinstance(req, dict) and req.get("control_type") == "prefill_timing":
                try:
                    apply_prefill_timing(req)
                except (TypeError, ValueError, KeyError) as exc:
                    self.color_print(f"[TIMING-REJECTED] {exc}", 2)
                return
            if isinstance(req, dict) and req.get("control_type") == "prefill_cancel":
                try:
                    apply_prefill_cancel(req)
                    lifecycle.release(req.get("proc_id"))
                except (TypeError, ValueError, KeyError) as exc:
                    self.color_print(f"[PREFILL-CANCEL-REJECTED] {exc}", 2)
                return
            if (
                isinstance(req, dict)
                and req.get("task_type") == "prefill"
                and req.get("proc_id") in pending_prefill_cancel
            ):
                # A cancel control may arrive before the initial /prefill
                # request reaches worker ingress.
                pending_prefill_cancel.discard(req.get("proc_id"))
                return
            req = canonicalize_ingress(req)
            if req is None:
                return
            work_id = str(req.get("work_id", f"{req['proc_id']}:{time.monotonic_ns()}"))
            req["work_id"] = work_id
            req["response_key"] = req.get("response_key", req["proc_id"])
            # FastSD arrival-gated Prefill records its cloud arrival before the
            # token upload.  Keep that timestamp as the scheduler wait origin;
            # falling back to worker ingress preserves the legacy request path.
            arrival_monotonic = req.get("arrival_monotonic_s")
            if fast_validate and "_diag_http_queue_mono_ns" in req:
                # Include ingress and sparse decoding time in the oldest-ready cap.
                arrival_monotonic = req["_diag_http_queue_mono_ns"] / 1e9
            try:
                arrival_monotonic = float(arrival_monotonic)
            except (TypeError, ValueError, OverflowError):
                arrival_monotonic = None
            if arrival_monotonic is None or not math.isfinite(arrival_monotonic):
                arrival_monotonic = time.monotonic()
            req["server_enqueue_monotonic"] = arrival_monotonic
            if batch_window is not None:
                batch_window.expected.pop(req["proc_id"], None)
            # Priority scores use wall-clock ``current_time``; keep the
            # monotonic timestamp separately for queue latency diagnostics.
            req["current_time"] = time.time()
            if req["task_type"] == "verify" and not req.get("tail_only", False):
                with cache_lock:
                    cached_len = kv_cache_manager._past_key_values[
                        req["proc_id"]
                    ].get_seq_length()
                req["bridge_tokens"] = full_prefix_bridge_tokens(
                    req["prefix_len"], cached_len
                )
            item = WorkItem.from_request(
                req,
                category="short",
                cycle=scheduler_state["current_cycle"],
                work_id=work_id,
            )
            if length_classifier is not None:
                item.category = length_classifier.observe(item)
                DIAG.emit("length_classification", work_id=work_id, task_type=item.task_type,
                          task_tokens=item.total_tokens, category=item.category,
                          thresholds=length_classifier.thresholds[item.task_type])
            update = pending_prefill_timing.pop(req["proc_id"], None)
            if update is not None:
                req = dict(req)
                req.update(update)
                item.request = req
            work_items[work_id] = item
            task_queues.enqueue(item)
            DIAG.emit("scheduler_enqueue", **diag_item(item), queue_depth=len(work_items))

        def poll_ingress(timeout):
            """Drain bounded ingress; ``timeout=None`` is an event wait.

            This runs on the control owner even while the executor is inside
            a forward, which is what makes newly arrived verify requests
            visible to lookahead prefetch before the current batch finishes.
            """

            changed = 0
            limit = max(1, int(self.args.batch_size) * 10)
            next_timeout = timeout
            while changed < limit:
                if snapshot_stop_requested():
                    raise ShutdownRequested
                try:
                    if next_timeout is None:
                        req = request_queue.get()
                    elif next_timeout <= 0:
                        req = request_queue.get_nowait()
                    else:
                        req = request_queue.get(timeout=next_timeout)
                except queue.Empty:
                    break
                next_timeout = 0
                if req is None:  # 终止信号
                    raise ShutdownRequested
                changed += 1
                if executor is not None and executor.busy():
                    scheduler_metrics["incoming_during_forward"] += 1
                process_ingress_message(req)
            return changed

        def terminate_pending_work() -> int:
            """Explicitly finish accepted work that can never run at shutdown."""

            removed = terminate_pending_work_items(
                work_items=work_items,
                queues=task_queues,
                response_queues=response_queues,
                log=lambda message: self.color_print(message, 2),
            )
            pending_prefill_timing.clear()
            pending_prefill_cancel.clear()
            return removed

        # Pipeline baseline: strict FCFS, single-request handling only.
        # No queue categorization, no batching, no preload, no priority scheduling.
        executor = None
        ingress_relay = None
        wake_event = threading.Event()
        last_snapshot_at = 0.0
        runtime_error = None

        def snapshot_scheduler(status="running", *, force=False):
            nonlocal last_snapshot_at
            now = time.monotonic()
            if force or now - last_snapshot_at >= 15.0:
                last_snapshot_at = now
                scheduler_metrics["cache_transfers"] = dict(transfers.metrics)
                scheduler_metrics["kv_residency"] = residency_manager.stats()
                scheduler_metrics["attention_calls"] = kv_cache_manager.attention_calls
                update_session_metrics()
                workspace = kv_cache_manager._attention_workspace
                if workspace is not None:
                    shards = [item.snapshot() for item in workspace] if tp_devices else [workspace.snapshot()]
                    scheduler_metrics["packed_attention"] = {
                        key: sum(shard[key] for shard in shards) for key in shards[0]
                    }
                    if paged:
                        scheduler_metrics["kv_peak_pages"] = paged_pool.peak_pages
                    if tp_devices:
                        scheduler_metrics["packed_attention_by_device"] = dict(zip(map(str, tp_devices), shards))
                self.persist_target_metrics(status)

        def batch_deadline():
            ready = [item for item in task_queues.iter_items() if item.state == "ready" and not item.finished]
            deadline = batch_window.deadline(ready, time.monotonic(), forward_time_state["seconds"] or 0.0)
            if (deadline and h1_prefetch is not None and residency_manager.active
                    and transfers.enabled and transfers.mode == "overlap"):
                # Only queue a worker intent. No lookahead, reclamation or copy waits
                # on the scheduler thread while the accelerator is idle.
                spare = validate_kv_budget - residency_manager.used_bytes() - h1_prefetch.reserved_bytes
                cold = []
                for item in ready:
                    record = residency_manager.get(item.proc_id)
                    if record is not None and record.state == CPU_RESIDENT and record.nbytes <= spare:
                        cold.append(item.proc_id)
                        spare -= record.nbytes
                if cold and h1_prefetch.submit(cold):
                    scheduler_metrics["validate_wait_prefetch_intents"] += 1
            return deadline

        def maintain_scheduler():
            if async_pool_budget and h1_prefetch.budget_error is not None:
                raise h1_prefetch.budget_error
            flush_session_releases()
            job = in_flight["job"]
            if pools is not None and job and job.forward_started and not job.prediction_started:
                refresh_pool()
            snapshot_scheduler()

        try:
            energy_campaign_started = self._start_energy_campaign(
                energy_service,
                metadata={
                    "worker_mode": "target_batching",
                    "scheduler_mode": getattr(self.args, "server_sched_mode", None),
                },
            )
            scheduler_metrics["campaign_start_monotonic_s"] = time.monotonic()
            scheduler_metrics["kv_eos_releases"] = 0
            scheduler_metrics.setdefault("demand_restore_stall_ms", 0.0)
            scheduler_metrics.setdefault("exposed_h2d_stall_ms", 0.0)
            if validate_chain:
                validate_config = dict(method=f"{sched_mode}_validate", verify_method="rejection",
                    scheduler="fifo" if validate_fifo or fifo_baseline else "wrr",
                    prediction_policy=self.args.scheduler_policy if fastsd_prefetch else "disabled",
                    prefill_protocol="validate_chain",
                    phase_order="fused_validate" if fast_validate else "serial_cache_only_then_batched_verify",
                    admission_limit="batch_tokens_kv", effective_token_budget=self.args.token_budget,
                    validate_kv_budget_bytes=validate_kv_budget,
                    batch_size=self.args.batch_size, enable_latency_priority=self.args.enable_latency_priority,
                    gamma_adaptation=False, draft_structure="single_chain")
                scheduler_metrics.update(validate_config, prefill_forwards=0, max_validate_batch_size=0,
                                         max_validate_query_tokens=0, max_validate_kv_bytes=0,
                                         verify_forwards=0, verify_rows=0, query_tokens=0)
                if fast_validate:
                    scheduler_metrics.update(fused_validate_forwards=0, fused_validate_rows=0,
                                             plan_ms_total=0.0, plan_ms_count=0, plan_ms_max=0.0,
                                             lookahead_ms_total=0.0, lookahead_ms_count=0, lookahead_ms_max=0.0,
                                             validate_chunked_prompts=0, validate_batch_waits=0,
                                             validate_batch_timeouts=0, validate_batch_wait_ms_total=0.0,
                                             validate_wait_prefetch_intents=0, validate_stream_waits=0,
                                             validate_batch_wait_ms=self.args.validate_batch_wait_ms,
                                             validate_min_batch_size=self.args.validate_min_batch_size)
            if residency_manager.active and not prefetch_driven:
                scheduler_metrics["kv_offload_policy"] = "budget"
            if local_budget_prefetch:
                scheduler_metrics.update(kv_prefetch_budget_checks=0, kv_prefetch_budget_ms_total=0.0)
            if pools is not None:
                pool_method = fastsd_method(self.args) if validate_chain else "fastsd_predicted_pool"
                if not prefetch_requested:
                    if not validate_chain:
                        pool_method += "_no_prefetch"
                    scheduler_metrics.update(prefetch_copy_count=0, prefetch_bytes=0, prefetch_lookahead_rounds=0)
                scheduler_metrics.update(
                    method=pool_method,
                    kv_restore_mode="h1" if prefetch_requested else "demand_only",
                    scheduler="fifo" if pools.fifo else "wrr", continuous_batching=True, predicted_pool=True,
                    h1_separate_budget=separate_h1,
                    batch_size=self.args.batch_size, effective_token_budget=self.args.token_budget,
                    pool_ready_first=pool_ready_first, pool_overdue_prefill_selected=0,
                    pool_capacity=pools.capacity, pool_prefill_admissions=0, pool_verify_admissions=0,
                    pool_prefill_generations=0, pool_verify_generations=0, device_ready_idle_demand_plans=0,
                    prefetch_intents_issued=0, validate_batch_wait_ms=0)
            if freeze_prefetch_batch:
                scheduler_metrics.update(method="fastsd_frozen_batch", scheduler="frozen_batch",
                                         prefetch_driven_predictions=0, prefetch_driven_dispatches=0,
                                         prefetch_driven_invalidated_slices=0,
                                         plan_ms_count=0, plan_ms_total=0.0, plan_ms_max=0.0)
            if prefetch_driven:
                scheduler_metrics.update(
                    method="fastsd_prefetch_driven", scheduler="prefetch_driven",
                    batch_size=self.args.batch_size, effective_token_budget=self.args.token_budget,
                    kv_offload_policy="batch_end", prefetch_lookahead_rounds=1,
                    prefetch_horizon_limit=1, prefetch_before_submit=False,
                    prefetch_driven_predictions=0, prefetch_driven_dispatches=0,
                    prefetch_driven_invalidated_slices=0, prefetch_driven_submitted_copies=0,
                    prefetch_driven_wait_ms=0.0, batch_end_kv_offloads=0,
                    lookahead_ms_count=0, lookahead_ms_total=0.0,
                    plan_ms_count=0, plan_ms_total=0.0, plan_ms_max=0.0,
                )
            if fifo_baseline:
                scheduler_metrics.update(
                    method="specedge_validate" if validate_chain else sched_mode,
                    scheduler="standard_sd" if single_session else "fifo",
                    continuous_batching=not single_session,
                    predicted_pool=False,
                    batch_size=self.args.batch_size,
                    single_active_session=single_session,
                    effective_token_budget=self.args.token_budget, predictive_kv_prefetch=False,
                    kv_prefetch_effective_mode="disabled", prefetch_lookahead_rounds=0,
                    prefetch_horizon_limit=0, prefetch_h2_max_pids=0, prefetch_before_submit=False,
                )
            snapshot_scheduler(force=True)
            ready_callback = getattr(self, "_service_ready_callback", None)
            if ready_callback is not None:
                ready_callback()
            if sched_mode in {"pipeline", "vanilla"}:
                while True:
                    snapshot_scheduler()
                    try:
                        req = request_queue.get(timeout=0.01)
                        if req is None or snapshot_stop_requested():
                            return
                        if isinstance(req, dict) and req.get("control_type") == "prefill_timing":
                            # A timing update is meaningful only to FastSD;
                            # baselines never send this control message.
                            continue
                        if isinstance(req, dict) and req.get("control_type") == "session_release":
                            lifecycle.release(req.get("proc_id"), req.get("response_key"))
                            flush_session_releases()
                            continue
                        if isinstance(req, dict):
                            lifecycle.touch(req.get("proc_id"))
                        req = canonicalize_ingress(req)
                        if req is None:
                            continue
                        if req["task_type"] == "verify" and req["proc_id"] not in kv_cache_manager._past_key_values:
                            response_queues[req.get("response_key", req["proc_id"])].put({"error": "session has no target cache; prefill required"})
                            continue
                        if energy_service is not None:
                            energy_service.enter_active()
                        try:
                            req["_plan_ready_at"] = time.monotonic()
                            # FCFS bypasses submit_plan(), so it must advance
                            # the same recency clock and sample the same budget
                            # itself. A frozen tick protects every previously
                            # used cache forever and silently defeats eviction.
                            plan_sequence["tick"] += 1
                            try:
                                boundary_prepare = prepare_plan_boundary
                            except NameError:  # lightweight AST-based FCFS tests
                                boundary_prepare = None
                            if boundary_prepare is not None:
                                boundary_prepare()
                            else:
                                ensure_cache_management()
                                observe_memory()
                            if DIAG.final_dir:
                                DIAG.emit("plan_built", plan_kind="singleton_fcfs", queue_count=None,
                                          duration_ms=(time.monotonic() - req["_plan_ready_at"]) * 1000,
                                          selected=[req.get("task_id")])
                            handle_request_batch([req])
                            if eos_releases:
                                flush_session_releases()
                        finally:
                            if energy_service is not None:
                                energy_service.exit_active()
                    except queue.Empty:
                        flush_session_releases()
                return

            # The shared batching runtime drains ingress while the single
            # executor runs forwards. FastSD can also use this time to prefetch.
            ingress_relay = IngressRelay(request_queue, wake_event)
            request_queue = ingress_relay.queue
            ingress_relay.start()
            executor = SinglePlanExecutor(
                run_prefetch_driven_job if prefetch_driven else run_job,
                name="fastsd-target-executor",
                thread_setup=_bind_target_device,
                wake_event=wake_event,
            )
            executor.start()
            if pools is not None:
                admission_planner = build_pool_plan
                prefetch_callback = refresh_pool
            elif prefetch_driven:
                admission_planner = build_prefetch_driven_plan
                prefetch_callback = predict_prefetch_driven_batch
            else:
                # FIFO must not let a hot row overtake a cold head.
                admission_planner = (build_standard_sd_plan if fifo_planner else
                                     build_prefetch_driven_plan if freeze_prefetch_batch else
                                     build_device_ready_plan if session_lookahead and not validate_fifo else build_plan)
                prefetch_callback = refresh_prefetch
            # The KV prefetch thread is started lazily by the residency
            # manager, on the first BYPASS -> ACTIVE transition.
            runtime = TargetSchedulerRuntime(
                executor=executor,
                queues=task_queues,
                poll_ingress=poll_ingress,
                build_plan=lambda: None if snapshot_stop_requested() else admission_planner(),
                submit_plan=submit_plan,
                apply_outcome=apply_outcome,
                refresh_prefetch=prefetch_callback,
                metrics=scheduler_metrics,
                terminate_unrunnable=terminate_pending_work,
                wake_event=wake_event,
                maintenance=maintain_scheduler,
                batch_deadline=batch_deadline if batch_window is not None else None,
                build_shutdown_plan=(lambda: None if snapshot_stop_requested() else
                                     build_pool_plan(draining=True) if pools is not None else build_plan())
                if session_lookahead or pools is not None else None,
            )
            runtime.run()
        except BaseException as error:
            runtime_error = error
            raise
        finally:
            if async_pool_budget:
                with cache_lock:
                    pool_epoch += 1
                h1_prefetch.stop()
                h1_prefetch.join()
            scheduler_metrics["campaign_end_monotonic_s"] = time.monotonic()
            snapshot_scheduler("draining" if runtime_error is None else "partial", force=True)
            # Make the diagnostic trace durable before any blocking cleanup.
            # Without this the controller can stop the worker in a late join
            # before DIAG.close(), leaving io_stall_s uncomputable.
            if DIAG.final_dir:
                DIAG.close()
            shutdown_started = time.monotonic()

            def shutdown_mark(step):
                print(f"[FASTSD] shutdown {step} +{time.monotonic() - shutdown_started:.1f}s", flush=True)

            shutdown_mark("begin")
            # Stop worker threads before declaring cleanup complete.  A model
            # forward and a cache copy are not interruptible, so wait for the
            # actual call to return rather than releasing its cache leases
            # after a forced timeout.  Normal shutdown drains first; a fatal
            # stop only skips subsequent phases, so the wait is bounded by
            # the current (already-running) call.
            if executor is not None:
                executor.stop()
                executor.join()
                shutdown_mark("executor_joined")
            if prefetch_worker is not None and not async_pool_budget:
                prefetch_worker.stop()
                prefetch_worker.join()
                shutdown_mark("prefetch_joined")
            if ingress_relay is not None:
                ingress_relay.close()
                shutdown_mark("ingress_closed")
            for pid in list(lifecycle.last_seen):
                lifecycle.release(pid)
            flush_session_releases()
            shutdown_mark("sessions_flushed")
            if h1_prefetch is not None:
                h1_prefetch.close()
                shutdown_mark("h1_closed")
            transfers.close()
            shutdown_mark("transfers_closed")
            if h1_prefetch is not None:
                # Include whole-ticket H2D in the same totals as demand/D2H;
                # otherwise the paired report would hide speculative traffic.
                # NOPREFETCH still reaches this block on some code paths with a
                # prefetch object present but no prefetch counters initialized.
                # Missing counters mean zero speculative traffic, not a fatal
                # metrics error.
                copied = int(scheduler_metrics.get("prefetch_bytes", 0) or 0)
                copies = int(scheduler_metrics.get("prefetch_copy_count", 0) or 0)
                transfers.metrics["h2d_bytes"] += copied
                transfers.metrics["copies"] += copies
                transfers.metrics["speculative_submitted_bytes"] += copied
                transfers.metrics["prefetch_bytes_by_horizon"] = {"1": copied}
                transfers.metrics["speculative_bytes_by_horizon"] = {"1": copied}
                transfers.metrics["prefetch_reserved_bytes_peak"] = int(
                    scheduler_metrics.get("prefetch_reserved_bytes_peak", 0) or 0)
                transfers.metrics["kv_transfer_prefetch_avg_s"] = (
                    float(scheduler_metrics.get("prefetch_copy_ms", 0.0) or 0.0) / copies / 1000
                    if copies else 0.0)
            if fifo_baseline:
                scheduler_metrics["prefetch_bytes"] = transfers.metrics["speculative_submitted_bytes"]
                scheduler_metrics["demand_restore_bytes"] = transfers.metrics["h2d_bytes"]
            if fast_validate:
                # Sort once at shutdown. Raw samples permit exact window/drain separation.
                scheduler_metrics["decision_samples"] = decision_samples
                scheduler_metrics["decision_fields"] = ["end_ns", "ms", "in_flight", "selected"]
                for metric, samples in decision_samples.items():
                    durations = sorted(row[1] for row in samples)
                    scheduler_metrics[metric + "_p95"] = durations[(95 * len(durations) - 1) // 100] if durations else None
            scheduler_metrics["cache_transfers"] = dict(transfers.metrics)
            scheduler_metrics["prefetch_bytes_by_horizon"] = dict(transfers.metrics["prefetch_bytes_by_horizon"])
            scheduler_metrics["kv_residency"] = residency_manager.stats()
            # Stable aliases for transfer reports.
            for transfer_key in ("h2d_bytes", "d2h_bytes", "copies"):
                scheduler_metrics[transfer_key] = int(
                    transfers.metrics.get(transfer_key, 0) or 0
                )
            scheduler_metrics["prefetch_ready"] = scheduler_metrics.get("prefetch_ready_hit", 0)
            scheduler_metrics["prefetch_candidates"] = scheduler_metrics.get("prefetch_candidates", 0)
            scheduler_metrics["kv_overlap_controller"] = transfers.controller_status()
            scheduler_metrics["kv_prefetch_effective_mode"] = (
                "disabled" if not prefetch_requested or fifo_baseline else transfers.mode
            )
            actual_plans = scheduler_metrics["actual_plans"]
            ready = scheduler_metrics["prefetch_ready_hit"]
            scheduler_metrics["ready_per_actual_plan"] = ready / actual_plans if actual_plans else None
            scheduler_metrics["prefetch_verify_ready_per_claim"] = (
                scheduler_metrics.get("prefetch_verify_ready_hit", 0) / claims
                if (claims := scheduler_metrics.get("prefetch_claims", 0)) else None
            )
            scheduler_metrics["prefetch_verify_pending_per_claim"] = (
                scheduler_metrics.get("prefetch_verify_pending_hit", 0) / claims
                if claims else None
            )
            scheduler_metrics["prefetch_verify_miss_per_claim"] = (
                scheduler_metrics.get("prefetch_verify_demand_miss", 0) / claims
                if claims else None
            )
            scheduler_metrics["prefetch_claim_lead_ms_avg"] = (
                scheduler_metrics.get("prefetch_claim_lead_ms_sum", 0.0) / claims
                if claims else None
            )
            scheduler_metrics["prefetch_arena_bytes"] = int(
                transfers.metrics.get("prefetch_pool_gpu_bytes", 0) or 0
            )
            pressure_samples = scheduler_metrics.get("residency_pressure_samples", 0)
            scheduler_metrics["residency_used_bytes_avg"] = (
                scheduler_metrics.get("residency_used_bytes_sum", 0) / pressure_samples
                if pressure_samples else None
            )
            scheduler_metrics["prefetch_reserved_bytes_peak"] = int(
                transfers.metrics.get("prefetch_reserved_bytes_peak", 0) or 0
            )
            scheduler_metrics["h2d_bytes_per_ready"] = transfers.metrics["h2d_bytes"] / ready if ready else None
            scheduler_metrics["copies_per_ready"] = transfers.metrics["copies"] / ready if ready else None
            for bucket in scheduler_metrics["prefetch_prediction_by_horizon"].values():
                bucket["precision"] = bucket["hits"] / bucket["predicted"] if bucket["predicted"] else None
                bucket["recall"] = bucket["hits"] / bucket["actual"] if bucket["actual"] else None
                bucket["coverage_per_actual_plan"] = bucket["plans"] / actual_plans if actual_plans else None
                bucket["hits_per_actual_plan"] = bucket["hits"] / actual_plans if actual_plans else None
            scheduler_metrics["batch_cost_profiles"] = {str(k): v for k, v in batch_cost.table.items()}
            scheduler_metrics["target_tp"] = target_tp_metrics(target_model, tp_size, tp_gpus)
            self.persist_target_metrics("draining" if runtime_error is None else "partial", error=runtime_error)
            self._stop_energy_campaign(
                energy_service,
                energy_campaign_started,
                metadata={
                    "worker_mode": "target_batching",
                    "scheduler_mode": getattr(self.args, "server_sched_mode", None),
                },
            )
            if energy_service is not None:
                energy_service.shutdown()

            if DIAG.final_dir:
                DIAG.close()
            final_status = "partial" if runtime_error is not None else "draining" if cuda_tp else "complete"
            self.persist_target_metrics(final_status, error=runtime_error)


    @torch.no_grad()
    def parallel_speculative_decoding(self, prefix):
        # parallel speculative decoding
        if self.accelerator.is_main_process:
            model = KVCacheModel(self.draft_model, self.args.temp, self.args.top_k, self.args.top_p)
            model.vocab_size = self.vocab_size
            device = self.draft_model.device
        else:
            model = KVCacheModel(self.target_model, self.args.temp, self.args.top_k, self.args.top_p)
            model.vocab_size = self.vocab_size
            device = self.target_model.device

        max_tokens = prefix.shape[1] + self.args.max_tokens
        
        # this flag is used to determine the current verify mode.
        cur_mode = True
        num_acc_token = 0

        while prefix.shape[1] < max_tokens:
            prefix_len = prefix.shape[1]
            
            input_ids = prefix.to(device)
            if self.accelerator.is_main_process:
                x = model.generate(input_ids, self.args.gamma)
                prob = model._prob_history[:, prefix_len-self.args.gamma-1:prefix_len, :self.vocab_size].to(torch.float32)
                prob[:, 0, 0] = -1
                prob[:, 0, 1:self.args.gamma*2] = x[:, prefix_len-self.args.gamma+1:prefix_len+self.args.gamma]
                self.draft_forward_times += self.args.gamma
            else:
                x = model.generate(input_ids, 1)
                prob = model._prob_history[:, prefix_len-self.args.gamma-1:prefix_len, :self.vocab_size].to(torch.float32)
                prob = prob.to("cuda:1")
                self.target_forward_times += 1
            
            self.accelerator.wait_for_everyone()

            # verification
            all_prob = self.accelerator.gather(prob).to(device)
            draft_ids = all_prob[0, [0], 1:self.args.gamma*2].int()
            draft_prob = all_prob[[0], 1:, :]
            target_prob = all_prob[[1], 1:, :]
            if cur_mode:
                first_token = draft_ids[:, -self.args.gamma]
                torch.manual_seed(self.seed + prefix_len)

                r = torch.rand(1, device=device)
                if  r > target_prob[:, -1, first_token] / draft_prob[:, -1, first_token]:
                    # reject the first token
                    t = sample(max_fn(target_prob[:, -1, :] - draft_prob[:, -1, :]))
                    prefix = torch.cat((input_ids, t), dim=1)
                    
                    # record the number of accepted tokens
                    self.num_acc_tokens.append(num_acc_token)
                    num_acc_token = 0
                    
                    if self.accelerator.is_main_process:
                        # rollback the small model kv cache
                        model.rollback(prefix_len)
                else:
                    # accept the first token, change the mode
                    cur_mode = False
                    prefix = torch.cat((input_ids, draft_ids[:, -self.args.gamma:]), dim=1)
                    num_acc_token += 1

            else:
                n = self.args.gamma
                for i in range(self.args.gamma):
                    token = draft_ids[:, i]
                    torch.manual_seed(self.seed + prefix_len - self.args.gamma + i)
                    r = torch.rand(1, device=device)
                    if r > target_prob[:, i, token] / draft_prob[:, i, token]:
                        n = i
                        break
                if n == self.args.gamma:
                    # accept all guess tokens
                    prefix = torch.cat((input_ids, draft_ids[:, -self.args.gamma:]), dim=1)
                    num_acc_token += self.args.gamma
                else:
                    # reject someone, change the mode
                    assert n < self.args.gamma
                    cur_mode = True
                    t = sample(max_fn(target_prob[:, n, :] - draft_prob[:, n, :]))
                    
                    prefix = torch.cat((input_ids[:, :prefix_len-self.args.gamma + n + 1], t), dim=1)
                    self.num_acc_tokens.append(num_acc_token + n)
                    num_acc_token = 0
                    # rollback both the large model and the small model kv cache
                    model.rollback(prefix_len - self.args.gamma +n+1)
            
        return prefix

    @torch.no_grad()
    def parallel_speculative_decoding_RC(self, prefix):
        # parallel speculative decoding
        if self.accelerator.is_main_process:
            model = KVCache2Model(self.draft_model, self.draft_model_2, self.args.temp, self.args.top_k, self.args.top_p)
            model.vocab_size = self.vocab_size
            device = torch.device("cuda:0")
        else:
            model = KVCacheModel(self.target_model, self.args.temp, self.args.top_k, self.args.top_p)
            model.vocab_size = self.vocab_size
            device = torch.device("cuda:1")

        max_tokens = prefix.shape[1] + self.args.max_tokens
        
        # this flag is used to determine the current verify mode.
        cur_mode = True
        num_acc_token = 0

        while prefix.shape[1] < max_tokens:
            prefix_len = prefix.shape[1]
            
            input_ids = prefix.to(device)
            if self.accelerator.is_main_process:
                x = model.generate(input_ids, self.args.gamma)
                prob = model._prob_history[:, prefix_len-self.args.gamma-1:prefix_len, :self.vocab_size]
                prob[:, 0, 0] = -1
                prob[:, 0, 1:self.args.gamma*2] = x[:, prefix_len-self.args.gamma+1:prefix_len+self.args.gamma]
                self.draft_forward_times += self.args.gamma
            else:
                x = model.generate(input_ids, 1)
                prob = model._prob_history[:, prefix_len-self.args.gamma-1:prefix_len, :self.vocab_size]
                # ! the prob of the target model should be moved to a different device of the draft device to avoid deadlock
                prob = prob.to("cuda:1")
                self.target_forward_times += 1
            
            self.accelerator.wait_for_everyone()

            # verification
            all_prob = self.accelerator.gather(prob).to(device)
            draft_ids = all_prob[0, [0], 1:self.args.gamma*2].int()
            draft_prob = all_prob[[0], 1:, :]
            target_prob = all_prob[[1], 1:, :]

            if cur_mode:
                first_token = draft_ids[:, -self.args.gamma]
                torch.manual_seed(self.seed + prefix_len)

                r = torch.rand(1, device=device)
                if  r > target_prob[:, -1, first_token] / draft_prob[:, -1, first_token]:
                    # reject the first token
                    t = sample(max_fn(target_prob[:, -1, :] - draft_prob[:, -1, :]))
                    prefix = torch.cat((input_ids, t), dim=1)
                    
                    # record the number of accepted tokens
                    self.num_acc_tokens.append(num_acc_token)
                    num_acc_token = 0
                    
                    if self.accelerator.is_main_process:
                        # rollback the small model kv cache
                        model.rollback(prefix_len)
                else:
                    # accept the first token, change the mode
                    cur_mode = False
                    prefix = torch.cat((input_ids, draft_ids[:, -self.args.gamma:]), dim=1)
                    num_acc_token += 1

            else:
                n = self.args.gamma
                for i in range(self.args.gamma):
                    token = draft_ids[:, i]
                    torch.manual_seed(self.seed + prefix_len - self.args.gamma + i)
                    r = torch.rand(1, device=device)
                    if r > target_prob[:, i, token] / draft_prob[:, i, token]:
                        n = i
                        break
                if n == self.args.gamma:
                    # accept all guess tokens
                    prefix = torch.cat((input_ids, draft_ids[:, -self.args.gamma:]), dim=1)
                    num_acc_token += self.args.gamma
                else:
                    # reject someone, change the mode
                    assert n < self.args.gamma
                    cur_mode = True
                    t = sample(max_fn(target_prob[:, n, :] - draft_prob[:, n, :]))
                    
                    prefix = torch.cat((input_ids[:, :prefix_len-self.args.gamma + n + 1], t), dim=1)
                    self.num_acc_tokens.append(num_acc_token + n)
                    num_acc_token = 0
                    # rollback both the large model and the small model kv cache
                    model.rollback(prefix_len - self.args.gamma +n+1)
            
            self.accelerator.wait_for_everyone()
            
        return prefix

    @torch.no_grad()
    def parallel_speculative_decoding_without_strategy_1(self, prefix):
        # parallel speculative decoding
        if self.accelerator.is_main_process:
            model = KVCacheModel(self.draft_model, self.args.temp, self.args.top_k, self.args.top_p)
            model.vocab_size = self.vocab_size
            device = self.draft_model.device
        else:
            model = KVCacheModel(self.target_model, self.args.temp, self.args.top_k, self.args.top_p)
            model.vocab_size = self.vocab_size
            device = self.target_model.device

        max_tokens = prefix.shape[1] + self.args.max_tokens

        # this flag is used to determine whether to use the strategy 2
        cur_mode = False

        while prefix.shape[1] < max_tokens:
            prefix_len = prefix.shape[1]

            input_ids = prefix.to(device)
            if self.accelerator.is_main_process:
                x = model.generate(input_ids, self.args.gamma)
                prob = model._prob_history[:, prefix_len-self.args.gamma-2:prefix_len, :self.vocab_size].to(torch.float32)
                prob[:, 0, 0] = -1
                prob[:, 0, 1:self.args.gamma*2+1] = x[:, prefix_len-self.args.gamma:prefix_len+self.args.gamma]
                self.draft_forward_times += self.args.gamma
            else:
                x = model.generate(input_ids, 1)
                prob = model._prob_history[:, prefix_len-self.args.gamma-2:prefix_len, :self.vocab_size].to(torch.float32)
                self.target_forward_times += 1

            self.accelerator.wait_for_everyone()

            all_prob = self.accelerator.gather(prob).to(device)

            assert all_prob[0, 0, 0] == -1
            draft_ids = all_prob[0, [0], 1:self.args.gamma*2+1].int()
            draft_prob = all_prob[[0], 1:, :]
            target_prob = all_prob[[1], 1:, :]

            if cur_mode:
                n = self.args.gamma + 1
                for i in range(self.args.gamma + 1):
                    token = draft_ids[:, i]
                    torch.manual_seed(self.seed + prefix_len - self.args.gamma-1 + i)
                    r = torch.rand(1, device=device)
                    if r > target_prob[:, i, token] / draft_prob[:, i, token]:
                        n = i
                        break
                if n == self.args.gamma + 1:
                    # accept all guess tokens
                    prefix = torch.cat((input_ids, draft_ids[:, -self.args.gamma:]), dim=1)
                else:
                    # reject someone, change the mode
                    assert n < self.args.gamma + 1
                    cur_mode = False
                    t = sample(max_fn(target_prob[:, n, :] - draft_prob[:, n, :]))

                    prefix = torch.cat((input_ids[:, :prefix_len-self.args.gamma + n], t), dim=1)
                    # rollback both the large model and the small model kv cache
                    model.rollback(prefix_len - self.args.gamma +n)

            else:
                prefix = torch.cat((input_ids, draft_ids[:, -self.args.gamma:]), dim=1)
                cur_mode = True

        return prefix

    @torch.no_grad()
    def parallel_speculative_decoding_without_strategy_2(self, prefix):
        # parallel speculative decoding
        if self.accelerator.is_main_process:
            model = KVCacheModel(self.draft_model, self.args.temp, self.args.top_k, self.args.top_p)
            model.vocab_size = self.vocab_size
            device = self.draft_model.device
        else:
            model = KVCacheModel(self.target_model, self.args.temp, self.args.top_k, self.args.top_p)
            model.vocab_size = self.vocab_size
            device = self.target_model.device

        max_tokens = prefix.shape[1] + self.args.max_tokens
        
        # this flag is used to determine whether to use the strategy 1
        cur_mode = True

        while prefix.shape[1] < max_tokens:
            prefix_len = prefix.shape[1]
            
            input_ids = prefix.to(device)
            if self.accelerator.is_main_process:
                x = model.generate(input_ids, self.args.gamma)
                prob = model._prob_history[:, prefix_len-self.args.gamma-1:prefix_len, :self.vocab_size]
                prob[:, 0, 0] = -1
                prob[:, 0, 1:self.args.gamma*2] = x[:, prefix_len-self.args.gamma+1:prefix_len+self.args.gamma]
                self.draft_forward_times += self.args.gamma
            else:
                x = model.generate(input_ids, 1)
                prob = model._prob_history[:, prefix_len-self.args.gamma-1:prefix_len, :self.vocab_size]
                self.target_forward_times += 1
            
            self.accelerator.wait_for_everyone()
            
            all_prob = self.accelerator.gather(prob)
            
            assert all_prob[0, 0, 0] == -1
            draft_ids = all_prob[0, [0], 1:self.args.gamma*2].int()
            draft_prob = all_prob[[0], 1:, :]
            target_prob = all_prob[[1], 1:, :]
            
            if cur_mode:
                first_token = draft_ids[:, -self.args.gamma]
                torch.manual_seed(self.seed + prefix_len)
                r = torch.rand(1, device=device)
                if  r > target_prob[:, -1, first_token] / draft_prob[:, -1, first_token]:
                    # reject the first token
                    t = sample(max_fn(target_prob[:, -1, :] - draft_prob[:, -1, :]))
                    prefix = torch.cat((input_ids, t), dim=1)
                    
                    if self.accelerator.is_main_process:
                        # rollback the small model kv cache
                        model.rollback(prefix_len)
                else:
                    # accept the first token, change the mode
                    cur_mode = False
                    prefix = torch.cat((input_ids, draft_ids[:, -self.args.gamma:]), dim=1)

            else:
                n = self.args.gamma-1
                for i in range(self.args.gamma-1):
                    token = draft_ids[:, i]
                    torch.manual_seed(self.seed + prefix_len - self.args.gamma + i)
                    r = torch.rand(1, device=device)
                    if r > target_prob[:, i, token] / draft_prob[:, i, token]:
                        n = i
                        break

                cur_mode = True
                if n == self.args.gamma -1:
                    t = sample(target_prob[:, n, :])
                else:
                    t = sample(max_fn(target_prob[:, n, :] - draft_prob[:, n, :]))
                
                prefix = torch.cat((input_ids[:, :prefix_len-self.args.gamma + n + 1], t), dim=1)
                # rollback both the large model and the small model kv cache
                model.rollback(prefix_len - self.args.gamma +n+1)
            
        return prefix
    
    @abstractmethod
    def eval(self):
        pass

    def color_print(self, content: str, color_number: int=4):
        """print content with color. Some color numbers are listed: Gray: 0, Red: 1, Green: 2, Yellow: 3, Blue: 4."""
        if self.accelerator is None or self.accelerator.is_main_process:
            print(f"\033[9{color_number}m{content}\033[0m")
