"""Shared configuration and provenance for SpecEdge experiment variants."""

import math
import os
import re
import subprocess
from pathlib import Path


OFFICIAL_REVISION = "1edcaf02ffc41a7b57726450c5357ed216a3b9bc"
OFFICIAL = "specedge_official"
OFFICIAL_OOM = "specedge_official_oom"
ADAPTED = "specedge_adapted"
SINGLE_CHAIN = "specedge_single_chain_adapted"
OFFLOAD = "specedge_offload_adapted_lru"
METHODS = (OFFICIAL, OFFICIAL_OOM, ADAPTED, SINGLE_CHAIN, OFFLOAD)
SAMPLING = (0.7, 0.8, 0)
RESULT_FIELDS = (
    "method", "instances", "model_pair", "dataset", "draft_structure", "gamma",
    "max_n_beams", "max_len", "batch_size", "prealloc_kv_bytes", "prealloc_clamped",
    "temperature", "top_p", "top_k", "seed", "ttft_fallback_to_e2e", "target_tp_size",
    "target_backend", "target_devices", "target_gpu_uuids", "target_runtime", "sampling_device",
    "tp_collective_strategy",
    "target_model", "draft_model", "tokenizer", "draft_tokenizer",
    "target_dtype", "draft_dtype", "draft_device", "accept_rate", "accept_length",
    "draft_tokens", "accepted_tokens", "verify_steps", "acceptance_rate", "verify_method",
    "client_count", "arrival_distribution", "arrival_rate", "arrival_seed", "workload_hash",
    "max_tokens", "offload", "cuda_graph", "status", "oom", "requested_batch", "effective_batch", "gpu_slots",
    "draft_top_k",
)


def method_for(structure, offload=False, draft_tokens=None):
    if structure not in {"tree", "single_chain"}:
        raise ValueError(f"invalid draft_structure: {structure}")
    if offload:
        return OFFLOAD
    if structure == "single_chain":
        return SINGLE_CHAIN if draft_tokens is None else f"{SINGLE_CHAIN}_draft{draft_tokens}"
    return ADAPTED


def check_official_checkout(root):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=str(root), text=True).strip()

    if (Path(git("rev-parse", "--show-toplevel")).resolve() != root.resolve()
            or git("rev-parse", "HEAD") != OFFICIAL_REVISION
            or git("status", "--porcelain", "--untracked-files=no")):
        raise RuntimeError(f"official/ must be clean and pinned to {OFFICIAL_REVISION}")


def is_method(method):
    return method in METHODS or (isinstance(method, str) and method.startswith(f"{SINGLE_CHAIN}_draft")
                                 and method.removeprefix(f"{SINGLE_CHAIN}_draft").isdigit())


def runtime_options(structure, draft_tokens, *, offload=False, policy="lru", environ=None):
    env = os.environ if environ is None else environ
    value = env.get("SPECEDGE_KV_OFFLOAD", "1" if offload is True else "0")
    if value not in {"0", "1"} or not isinstance(offload, bool):
        raise ValueError("SPECEDGE_KV_OFFLOAD must be 0 or 1")
    if env.get("SPECEDGE_KV_OFFLOAD_POLICY", policy) != "lru":
        raise ValueError("SpecEdge supports only LRU offload")
    structure = env.get("SPECEDGE_DRAFT_STRUCTURE", structure)
    tokens = int(env.get("SPECEDGE_DRAFT_TOKENS", draft_tokens))
    if structure not in {"tree", "single_chain"} or tokens < 0 or (structure == "tree" and tokens == 0):
        raise ValueError("draft_tokens must be nonnegative and draft0 requires single_chain")
    return structure, tokens, value == "1"


def check_comparison_sampling(temperature, top_p, top_k, verify_method):
    if (float(temperature), float(top_p), int(top_k)) != SAMPLING or verify_method != "rejection":
        raise ValueError("SpecEdge comparison requires temperature=0.7, top_p=0.8, top_k=0, verify_method=rejection")


def apply_runtime_options(config):
    names = {"SPECEDGE_KV_OFFLOAD", "SPECEDGE_KV_OFFLOAD_POLICY", "SPECEDGE_DRAFT_STRUCTURE", "SPECEDGE_DRAFT_TOKENS"}
    if config.get("integration", {}).get("campaign") or not names.intersection(os.environ):
        return config
    from copy import deepcopy

    config = deepcopy(config)
    client, server = config["client"], config["server"]
    original_method = validate_config(config)[0]
    structure, tokens, offload = runtime_options(
        client.get("draft_structure", "tree"), client["max_beam_len"], offload=server.get("offload", False),
        policy=server.get("offload_policy", "lru"),
    )
    server.update(offload=offload, offload_policy="lru")
    client.update(draft_structure=structure, max_beam_len=tokens, draft_tokens=tokens)
    if structure == "single_chain":
        client.update(max_n_beams=1, max_branch_width=1, max_budget=tokens)
        client["proactive"]["type"] = "disabled"
    elif "SPECEDGE_DRAFT_TOKENS" in os.environ:
        raise ValueError("SPECEDGE_DRAFT_TOKENS controls single_chain only")
    method = method_for(structure, offload, tokens)
    if original_method == OFFICIAL and not offload and structure == "tree":
        method = OFFICIAL
    if "integration" in config:
        config["integration"]["method"] = method
    elif method != OFFICIAL:
        raise ValueError("adapted modes require integration.dataset_file and completion_dir")
    return config


def check_sampling(temperature, top_p, top_k):
    if not math.isfinite(temperature) or temperature < 0 or not 0 < top_p <= 1 or top_k < 0:
        raise ValueError("sampling requires temperature >= 0, 0 < top_p <= 1, and top_k >= 0")


def validate_context_fit(max_len, max_new_tokens, verifier_budget, prompt_tokens=2):
    if prompt_tokens < 2 or prompt_tokens + verifier_budget + max_new_tokens > max_len:
        raise ValueError(f"prompt={prompt_tokens}, gamma={verifier_budget}, max_tokens={max_new_tokens} "
                         f"must fit SPECEDGE_MAX_CONTEXT={max_len} with at least two prompt tokens")


def validate_config(config):
    server, client, base = (config[name] for name in ("server", "client", "base"))
    integration = config.get("integration", {})
    structure = client.get("draft_structure", "tree")
    tokens = int(client.get("draft_tokens", client["max_beam_len"]))
    offload = server.get("offload", False)
    runtime_options(structure, tokens, offload=offload, policy=server.get("offload_policy", "lru"), environ={})
    method = method_for(structure, offload, tokens if "draft_tokens" in client else None)
    expected = integration.get("method", OFFICIAL if not integration and not offload else method)
    if expected != method and not (expected == OFFICIAL and not offload and structure == "tree"):
        raise ValueError(f"configured SpecEdge method {expected!r} does not match {method!r}")
    check_sampling(float(server["temperature"]), float(server.get("top_p", 0.8)), int(server.get("top_k", 0)))
    devices = list(server.get("target_devices", [server["device"]]))
    if len(devices) not in {1, 2} or len(set(devices)) != len(devices) or devices[0] != server["device"]:
        raise ValueError("target_devices must contain one or two distinct devices, primary first")
    if any(re.fullmatch(r"(?:cuda|npu):(?:0|[1-9][0-9]*)", str(device)) is None for device in devices):
        raise ValueError("SpecEdge target requires explicit cuda:N or npu:N devices")
    backend = devices[0].split(":", 1)[0]
    if any(device.split(":", 1)[0] != backend for device in devices):
        raise ValueError("SpecEdge TP devices must use the same backend")
    if backend == "npu" and expected == OFFICIAL:
        raise ValueError("SpecEdge NPU target requires an adapted method")
    if expected == OFFICIAL and (len(devices) != 1 or server.get("allow_memory_clamp", False)
                                 or (float(server['temperature']), float(server.get("top_p", 0.8)), int(server.get("top_k", 0))) != SAMPLING):
        raise ValueError("native SpecEdge uses one GPU, official sampling, and no memory clamp")
    if offload and server.get("allow_memory_clamp", False):
        raise ValueError("SpecEdge LRU requires a fixed requested batch")
    if server.get("kv_layout", "slots") not in {"slots", "paged"}:
        raise ValueError("SpecEdge KV layout must be slots or paged")
    if paged_kv_enabled(config):
        if not offload or structure != "single_chain" or tokens < 1:
            raise ValueError("paged SpecEdge KV requires the LRU single-chain verifier")
        if int(server.get("kv_budget_bytes", 0)) <= 0:
            raise ValueError("paged SpecEdge KV requires a positive KV budget")
        if int(server.get("kv_block_tokens", 16)) <= 0:
            raise ValueError("SpecEdge KV block size must be positive")
    elif offload and not 1 <= gpu_slots(config) <= int(server["num_clients"]):
        raise ValueError("gpu_slots must be between 1 and num_clients")
    if isinstance(server.get("allow_memory_clamp", False), bool) is False:
        raise ValueError("allow_memory_clamp must be a boolean")
    if base["dtype"] not in {"bf16", "fp16"} or client.get("dtype", base["dtype"]) not in {"bf16", "fp16", "fp32"}:
        raise ValueError("unsupported SpecEdge dtype")
    if int(client["max_new_tokens"]) < 1 or int(base["max_len"]) < 1:
        raise ValueError("max_new_tokens and max_len must be positive")
    if int(client.get("draft_top_k", 0)) < 0:
        raise ValueError("draft_top_k must be nonnegative")
    if min(int(client[key]) for key in ("max_n_beams", "max_branch_width")) < 1:
        raise ValueError("beam width and branch width must be positive")
    if structure == "tree" and min(int(client["max_budget"]), int(client["max_beam_len"])) < 1:
        raise ValueError("tree beam length and verifier budget must be positive")
    if structure == "single_chain" and (
        client["max_n_beams"] != 1 or client["max_branch_width"] != 1
        or client["max_budget"] != tokens or client["max_beam_len"] != tokens or client["proactive"]["type"] != "disabled"
    ):
        raise ValueError("single_chain requires one beam, one child, budget=gamma, and proactive disabled")
    if integration.get("campaign"):
        if structure != "single_chain" or tokens < 1:
            raise ValueError("SpecEdge campaign requires a positive-depth single_chain")
        if not offload or int(server.get("kv_budget_bytes", 0)) <= 0:
            raise ValueError("SpecEdge campaign requires a positive KV budget for LRU offload")
    if structure == "single_chain":
        validate_context_fit(int(base["max_len"]), int(client["max_new_tokens"]), tokens)
    verify_method = server.get("verify_method", "rejection")
    if structure == "single_chain" and verify_method not in {"rejection", "greedy"}:
        raise ValueError("single_chain supports rejection or greedy verification")
    if integration and server.get("cache_prefill", False):
        raise ValueError("adapted SpecEdge requires runtime prefill")
    if integration and server.get("batch_type") != "dynamic":
        raise ValueError("adapted SpecEdge requires dynamic batching")
    if expected == OFFICIAL and server.get("cache_prefill", False):
        raise ValueError("specedge_official no-offload baseline requires cache_prefill=false")
    if expected == OFFICIAL and (base["dtype"] != "fp16" or client.get("dtype", "fp16") != "fp16"):
        raise ValueError("native SpecEdge raw NumPy wire encoding requires fp16; use the adapter for bf16")
    return expected, devices


def paged_kv_enabled(config):
    return config["server"].get("kv_layout", "slots") == "paged"


def gpu_slots(config):
    server = config["server"]
    instances = int(server["num_clients"])
    return int(server.get("gpu_slots", min(int(server["max_batch_size"]), max(1, instances // 2)))) if server.get("offload") else instances


def verify_method_for(config, method):
    if config["client"].get("draft_structure") != "single_chain" or method == OFFICIAL:
        return "target_sample_match"
    if not int(config["client"]["max_beam_len"]):
        return "target_only"
    return config["server"].get("verify_method", "rejection")


def result_metadata(config, budget):
    server, client, base = (config[name] for name in ("server", "client", "base"))
    method, devices = validate_config(config)
    integration = config.get("integration", {})
    backend = devices[0].split(":", 1)[0]
    return {
        "method": method,
        "status": "ok", "oom": False,
        "requested_batch": budget["requested_batch_size"], "effective_batch": budget["batch_size"],
        "offload": server.get("offload", False),
        "cuda_graph": backend == "cuda" and not server.get("offload", False) and len(devices) == 1,
        "target_backend": backend,
        "gpu_slots": None if paged_kv_enabled(config) else gpu_slots(config),
        "kv_layout": "paged" if paged_kv_enabled(config) else "slots",
        "kv_block_tokens": int(server.get("kv_block_tokens", 16)) if paged_kv_enabled(config) else None,
        "kv_budget_effective_bytes": budget.get("effective_kv_bytes"),
        "instances": int(server["num_clients"]),
        "client_count": int(server["num_clients"]),
        "arrival_distribution": integration.get("arrival_distribution"),
        "arrival_rate": integration.get("arrival_rate"),
        "arrival_seed": integration.get("arrival_seed"),
        "workload_hash": integration.get("workload_hash"),
        "max_tokens": int(client["max_new_tokens"]),
        "draft_tokens": int(client["max_beam_len"]) if client.get("draft_structure") == "single_chain" else None,
        "draft_top_k": client.get("draft_top_k") if method != OFFICIAL else None,
        "verify_method": verify_method_for(config, method),
        "model_pair": config.get("integration", {}).get("model_pair") or {
            "target": server["target_model"], "draft": client["draft_model"],
        },
        "draft_structure": client.get("draft_structure", "tree"),
        "gamma": int(client["max_beam_len"]),
        "max_n_beams": int(client["max_n_beams"]),
        "tree_budget": int(client["max_budget"]),
        "max_len": int(base["max_len"]),
        "batch_size": budget["batch_size"],
        "prealloc_kv_bytes": budget["prealloc_kv_bytes"],
        "prealloc_clamped": budget["prealloc_clamped"],
        "temperature": float(server["temperature"]),
        "top_p": float(server.get("top_p", 0.8)),
        "top_k": int(server.get("top_k", 0)),
        "seed": int(base["seed"]),
        "target_tp_size": len(devices),
        "target_devices": devices,
        "tp_collective_strategy": "peer_copy_add" if len(devices) > 1 else None,
        "target_model": server["target_model"],
        "draft_model": client["draft_model"],
        "tokenizer": server.get("tokenizer", server["target_model"]),
        "draft_tokenizer": client.get("tokenizer", client["draft_model"]),
        "target_dtype": base["dtype"],
        "draft_dtype": client.get("dtype", base["dtype"]),
    }
