"""Padding-free batched forward for the FastSD cloud target.

Replaces the pad-to-max dense path of ``KVCacheModel_batching.generate`` with a
variable-length forward that never feeds padding tokens into the model:

- linear layers (layernorm, projections, MLP) run once over the concatenation
  of all real tokens;
- attention uses each sequence's own query and KV lengths, with either
  per-sequence SDPA or a packed variable-length kernel;
- per-proc KV caches and prob history keep exactly the semantics of
  ``KVCacheModel_batching``: ``_past_key_values`` and ``_prob_history`` are
  retain the same semantics and the returned list matches ``generate``.

Callers (``engine.handle_request_batch``) are responsible for slicing each
sequence to its *residual* (the tokens not yet covered by that proc's cache):

- prefill fresh        -> full prompt (cache empty / reset)
- prefill continuation -> the new chunk (``x[:, cached_len:]``)
- verify tail-only     -> the received tail segment as-is
- verify full-prefix   -> tokens beyond the cached length (``x[:, cached_len:]``)

The padded implementation remains available in ``kvcache_batching.py`` and is
selected with ``--kv_batch_mode padded``.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from .util import norm_logits, sample
from .speculative_sampling import sample_with_generator
from .cache_views import dynamic_cache_from_views, reusable_cache_buffers
from .attention_backend import (
    PACKED_BACKENDS, PAGED_BACKENDS, PackedAttentionWorkspace, PagedAttentionWorkspace,
    PhaseTimer, require_attention_backend,
)
from .paged_kv import PagedBatch, PagedKVCache



def sliding_attention_layers(model):
    """Inspect effective layer types, not a dormant sliding_window setting."""
    config = getattr(model, "config", None)
    types = getattr(config, "layer_types", None)
    enabled = getattr(config, "use_sliding_window", None)
    found = []
    for index, layer in enumerate(getattr(getattr(model, "model", None), "layers", ())):
        attention = getattr(layer, "self_attn", None)
        layer_type = getattr(attention, "attention_type", getattr(layer, "attention_type", None))
        declared = types[index] if types is not None and index < len(types) else None
        actual_window = getattr(attention, "sliding_window", None)
        # Effective per-layer settings take precedence over a disabled global
        # default: mixed checkpoints may explicitly instantiate sliding layers.
        active = (layer_type == "sliding_attention" or declared == "sliding_attention"
                  or (actual_window is not None and actual_window > 0))
        if not active and declared != "full_attention" and layer_type != "full_attention" and enabled:
            window = getattr(config, "sliding_window", None)
            max_layers = getattr(config, "max_window_layers", None)
            active = bool(window and (max_layers is None or index < max_layers))
        if active:
            found.append(index)
    return found


def require_full_attention(model):
    if sliding_attention_layers(model):
        raise ValueError("FastSD KV backends currently support full causal attention only; "
                         "this checkpoint enables sliding_attention layers. Sliding mask, "
                         "cache logical lengths and rollback are not supported.")


def supports_varlen_model(model) -> bool:
    """Recognize the decoder layout used by Llama and the existing Qwen3 path.

    Inspect the loaded modules as well as model_type: quantization wrappers
    and custom remote-code models need not expose the same decoder layout.
    Dynamic RoPE changes cached-key semantics and is not supported here.
    """
    if sliding_attention_layers(model):
        return False
    config = getattr(model, "config", None)
    model_type = getattr(config, "model_type", None)
    decoder = getattr(model, "model", None)
    layers = getattr(decoder, "layers", ())
    rope = getattr(config, "rope_scaling", None) or {}
    if model_type not in {"llama", "qwen3"} or not layers:
        return False
    if rope.get("rope_type", rope.get("type", "default")) not in {"default", "linear"}:
        return False
    if not all(hasattr(decoder, name) for name in ("embed_tokens", "norm", "rotary_emb")):
        return False
    if not hasattr(model, "lm_head"):
        return False
    for layer in layers:
        if not all(hasattr(layer, name) for name in (
            "self_attn", "input_layernorm", "post_attention_layernorm", "mlp"
        )):
            return False
        names = ["q_proj", "k_proj", "v_proj", "o_proj"]
        if model_type == "qwen3":
            names += ["q_norm", "k_norm"]
        if not all(hasattr(layer.self_attn, name) for name in names):
            return False
    return True


def _varlen_generate(
    kv_manager,
    model,
    residuals,      # list[Tensor]: each (1, r_i) on the model device
    proc_ids,       # list[Any] aligned with residuals
    pad_token_id,   # signature parity with KVCacheModel_batching.generate; unused
    is_prefill: bool | Sequence[bool] = False,
    input_lens=None,  # signature parity; unused (no padding in this path)
    sample_next: bool | Sequence[bool] = True,
    return_results: bool = True,
    cache_only: bool = False,
    logit_lengths: Sequence[int] | None = None,
    generators: Sequence[torch.Generator | None] | None = None,
    cpu_draft=None,
):
    """Padding-free forward for one mixed batch.

    Mirrors ``KVCacheModel_batching.generate``: appends per-proc logits to
    ``_prob_history`` (with per-position ``norm_logits``), appends the new K/V
    to each proc's ``DynamicCache``, and returns the per-proc extended
    sequences (input + sampled token), identical in structure to ``generate``.
    """
    del pad_token_id, input_lens  # no padding / no flag split in this path
    if len(residuals) != len(proc_ids):
        raise ValueError("residuals and proc_ids must be aligned")
    if not residuals:
        return []
    if not supports_varlen_model(model):
        raise ValueError("varlen requires a supported Llama/Qwen3 decoder with default or linear RoPE")
    if len(set(proc_ids)) != len(proc_ids):
        raise ValueError("proc_ids must be unique within a varlen batch")
    if any(res.numel() == 0 for res in residuals):
        raise ValueError("each varlen residual must contain at least one token")
    if isinstance(sample_next, bool):
        sample_flags = [sample_next] * len(proc_ids)
    else:
        sample_flags = [bool(flag) for flag in sample_next]
        if len(sample_flags) != len(proc_ids):
            raise ValueError("sample_next must match proc_ids length")
    if generators is None:
        row_generators = [None] * len(proc_ids)
    else:
        row_generators = list(generators)
        if len(row_generators) != len(proc_ids):
            raise ValueError("generators must match proc_ids length")

    vocab_size = kv_manager.vocab_size
    temperature = kv_manager._temperature
    top_k = kv_manager._top_k
    top_p = kv_manager._top_p
    device = model.device
    backend = getattr(kv_manager, 'attention_backend', 'sdpa_per_sequence')
    if not getattr(kv_manager, '_attention_backend_checked', False):
        require_attention_backend(backend, device=device, dtype=model.dtype)
        kv_manager._attention_backend_checked = True
    paged = backend in PAGED_BACKENDS
    paged_caches = []
    timer = getattr(kv_manager, 'diagnostic_timer', None) or PhaseTimer(False)

    # ---- 1. per-seq cached lengths & flattened input ----------------------
    cached_lens = []
    flat_parts = []
    old_caches = []
    old_buffers = []
    for pid, res in zip(proc_ids, residuals):
        cache = kv_manager._past_key_values.get(pid)
        # A missing cache means fresh prefill: the engine resets (pops) the
        # entry before admission, exactly like the padded path.
        cached_lens.append(0 if cache is None else int(cache.get_seq_length()))
        if paged:
            if cache is None:
                cache = PagedKVCache(kv_manager.paged_pool)
            if not isinstance(cache, PagedKVCache):
                raise ValueError("paged attention requires device-resident KV pages")
            paged_caches.append(cache)
        elif cpu_draft is None:
            old_caches.append(cache.to_legacy_cache() if cache is not None else None)
            old_buffers.append(reusable_cache_buffers(cache))
        flat_parts.append(res.to(device).reshape(-1))
    flat_ids = torch.cat(flat_parts, dim=0)  # (total,)

    seq_ranges = []
    start = 0
    for res, cached_len in zip(residuals, cached_lens):
        length = int(res.numel())
        seq_ranges.append((start, start + length, cached_len))
        start += length

    # ---- 2. layer-by-layer forward -----------------------------------------
    tp_devices = getattr(model, "tp_devices", (device,))
    tp_size = len(tp_devices)
    parallel = tp_size > 1
    head_shards = getattr(model, "_fastsd_cuda_tp_size", tp_size)
    n_heads = model.config.num_attention_heads // head_shards
    n_kv_heads = model.config.num_key_value_heads // head_shards
    head_dim = getattr(model.model.layers[0].self_attn, "head_dim", model.config.hidden_size // model.config.num_attention_heads)
    workspace = None
    if paged:
        kv_manager._paged_in_use = paged_caches
        page_batch = PagedBatch(paged_caches, seq_ranges)
        if kv_manager._attention_workspace is None:
            workspaces = [PagedAttentionWorkspace(backend) for _ in tp_devices]
            kv_manager._attention_workspace = workspaces if parallel else workspaces[0]
        workspaces = kv_manager._attention_workspace if parallel else [kv_manager._attention_workspace]
        for workspace, shard_device in zip(workspaces, tp_devices):
            workspace.prepare(page_batch, shard_device)
    elif backend in PACKED_BACKENDS:
        if kv_manager._attention_workspace is None:
            workspaces = [PackedAttentionWorkspace(backend) for _ in tp_devices]
            kv_manager._attention_workspace = workspaces if parallel else workspaces[0]
        workspaces = kv_manager._attention_workspace if parallel else [kv_manager._attention_workspace]
        for workspace, shard_device in zip(workspaces, tp_devices):
            workspace.prepare(seq_ranges, device=shard_device, dtype=model.dtype,
                              query_heads=n_heads, kv_heads=n_kv_heads, head_dim=head_dim)
    else:
        workspaces = [None] * tp_size

    hidden_states = model.model.embed_tokens(flat_ids)

    # Positions and continuation masks are invariant across decoder layers.
    positions = torch.cat([
        torch.arange(cached_len, cached_len + e - s, device=device)
        for s, e, cached_len in seq_ranges
    ]).unsqueeze(0)
    cos, sin = model.model.rotary_emb(hidden_states.unsqueeze(0), positions)
    masks = []
    for s, e, cached_len in seq_ranges:
        length = e - s
        masks.append(
            (torch.arange(length, device=device)[:, None] + cached_len
             >= torch.arange(cached_len + length, device=device)[None, :])
             if backend not in (*PACKED_BACKENDS, *PAGED_BACKENDS) and cached_len and length > 1 else None
        )

    # Retain the very same full K/V used by attention for cache writeback.
    # Do not concatenate the entire history a second time after the forward.
    new_kv_per_layer = []
    buffers_per_layer = []
    block_size = max(1, int(os.environ.get("FASTSD_KV_BLOCK_TOKENS", "128")))
    if cpu_draft is not None:
        cpu_draft.prepare(kv_manager._past_key_values, proc_ids, seq_ranges, positions, block_size)
    native_gqa = "enable_gqa" in (F.scaled_dot_product_attention.__doc__ or "")
    native_gqa = (native_gqa and hidden_states.device.type != "npu"
                  and os.environ.get("FASTSD_NATIVE_GQA", "1") != "0")
    use_fresh_kv = backend == 'npu_fused_varlen' and not any(cached_lens)

    rotary = [(model.transfer(cos, shard_device), model.transfer(sin, shard_device))
              for shard_device in tp_devices] if parallel else [(cos, sin)]
    local_masks = [[model.transfer(mask, shard_device) if mask is not None else None
                    for mask in masks] for shard_device in tp_devices] if parallel else [masks]
    run_mlp = getattr(kv_manager, 'compiled_mlp', None)
    if run_mlp is None:
        def run_mlp(mlp, states):
            return mlp(states)

    for layer_idx, layer in enumerate(model.model.layers):
        normed = layer.input_layernorm(hidden_states)
        contributions = []
        shards = layer.shards if parallel else (layer,)
        # NPU peer transfer fences both streams. Distribute before launching
        # either shard, otherwise copying rank 1's input drains rank 0's work.
        inputs = [model.transfer(normed, d) for d in tp_devices] if parallel else (normed,)
        projections = []
        for rank, (shard, local_normed) in enumerate(zip(shards, inputs, strict=True)):
            attn = shard.self_attn
            local_cos, local_sin = rotary[rank]
            if layer_idx == 0 and os.environ.get("FASTSD_DEBUG_TP") == "1":
                print(
                    "[TPDBG]",
                    f"rank={rank}",
                    f"input={type(local_normed).__name__}",
                    f"input_placements={getattr(local_normed, 'placements', None)}",
                    f"q_plan={getattr(attn.q_proj, '_hf_tp_plan', None)}",
                    f"q_prehooks={len(attn.q_proj._forward_pre_hooks)}",
                    f"weight={type(attn.q_proj.weight).__name__}",
                    f"weight_placements={getattr(attn.q_proj.weight, 'placements', None)}",
                    flush=True,
                )
            q = attn.q_proj(local_normed).view(-1, n_heads, head_dim)
            k = attn.k_proj(local_normed).view(-1, n_kv_heads, head_dim)
            v = attn.v_proj(local_normed).view(-1, n_kv_heads, head_dim)
            if model.config.model_type == "qwen3":
                q = attn.q_norm(q)
                k = attn.k_norm(k)
            q, k = apply_rotary_pos_emb(
                q.unsqueeze(0).transpose(1, 2),
                k.unsqueeze(0).transpose(1, 2), local_cos, local_sin,
            )

            projections.append((q, k, v))

        # Queue both projections before the per-request KV loop on either card.
        for rank, (shard, shard_device, workspace) in enumerate(zip(shards, tp_devices, workspaces, strict=True)):
            cache_index = layer_idx * tp_size + rank
            attn = shard.self_attn
            local_normed = inputs[rank]
            q, k, v = projections[rank]
            if cpu_draft is not None:
                keys, values = cpu_draft.layer(cache_index, k)
            if cpu_draft is not None and cpu_draft.decode:
                with timer.measure("attention", device=shard_device):
                    attn_out = cpu_draft.attend(keys, values, q, k, v,
                                                getattr(attn, "scaling", head_dim ** -0.5), native_gqa)
                kv_manager.attention_calls += len(cpu_draft.groups)
            elif paged:
                attn_out = workspace.attend(q, k, v, cache_index, timer=timer,
                                            scale=getattr(attn, 'scaling', head_dim ** -0.5))
                kv_manager.attention_calls = getattr(kv_manager, 'attention_calls', 0) + 1
            else:
                attn_out = local_normed.new_empty((flat_ids.numel(), n_heads * head_dim)) if workspace is None else None
                new_kv_layer = []
                buffer_layer = []
                for i, (s, e, cached_len) in enumerate(seq_ranges):
                    seq_len = e - s
                    qi = q[:, :, s:e, :]
                    ki = k[:, :, s:e, :]
                    vi = v[s:e].unsqueeze(0).transpose(1, 2)
                    required = cached_len + seq_len
                    if cpu_draft is not None:
                        row = cpu_draft.rows[i]
                        k_buffer, v_buffer = keys[row:row + 1], values[row:row + 1]
                    elif old_buffers[i] is not None and old_buffers[i][cache_index][0].shape[-2] >= required:
                        k_buffer, v_buffer = old_buffers[i][cache_index]
                    else:
                        capacity = ((required + block_size - 1) // block_size) * block_size
                        shape = (1, n_kv_heads, capacity, head_dim)
                        k_buffer, v_buffer = ki.new_empty(shape), vi.new_empty(shape)
                        if cached_len:
                            k_old, v_old = old_caches[i][cache_index]
                            k_buffer[:, :, :cached_len].copy_(k_old)
                            v_buffer[:, :, :cached_len].copy_(v_old)
                    k_buffer[:, :, cached_len:required].copy_(ki)
                    v_buffer[:, :, cached_len:required].copy_(vi)
                    k_full, v_full = k_buffer[:, :, :required], v_buffer[:, :, :required]
                    buffer_layer.append((k_buffer, v_buffer))

                    # Use the native GQA path where supported; older PyTorch keeps
                    # the explicit expansion fallback. Stored KV always uses KV heads.
                    n_groups = n_heads // n_kv_heads

                    # Causal masking by *global* position: query global position
                    # (cached_len + i) may attend key global positions <= itself.
                    # ``is_causal`` uses local indices and is only correct for a
                    # fresh prefill; multi-query cached continuations need a mask.
                    # A single last-position query may attend the entire KV history.
                    if workspace is None:
                        k_exp = k_full.repeat_interleave(n_groups, dim=1) if n_groups > 1 and not native_gqa else k_full
                        v_exp = v_full.repeat_interleave(n_groups, dim=1) if n_groups > 1 and not native_gqa else v_full
                        with timer.measure('attention', device=shard_device):
                            o = F.scaled_dot_product_attention(
                                qi, k_exp, v_exp, attn_mask=local_masks[rank][i],
                                is_causal=cached_len == 0,
                                scale=getattr(attn, "scaling", head_dim ** -0.5),
                                **({"enable_gqa": True} if native_gqa and n_groups > 1 else {}),
                            )
                        kv_manager.attention_calls = getattr(kv_manager, 'attention_calls', 0) + 1
                        attn_out[s:e] = o.transpose(1, 2).reshape(seq_len, -1)
                    new_kv_layer.append((k_full, v_full))

                if workspace is not None:
                    fresh_kv = (k.squeeze(0).transpose(0, 1), v) if use_fresh_kv else None
                    attn_out = workspace.attend(q, new_kv_layer,
                                               scale=getattr(attn, 'scaling', head_dim ** -0.5), timer=timer,
                                               fresh_kv=fresh_kv)
                    kv_manager.attention_calls = getattr(kv_manager, 'attention_calls', 0) + 1
            contributions.append(attn.o_proj(attn_out))
            if not paged and cpu_draft is None:
                new_kv_per_layer.append(new_kv_layer)
                buffers_per_layer.append(buffer_layer)
        del projections, inputs
        hidden_states = hidden_states + (model.reduce(contributions) if parallel else contributions[0])
        normed = layer.post_attention_layernorm(hidden_states)
        if parallel:
            inputs = [model.transfer(normed, d) for d in tp_devices]
            contributions = [run_mlp(shard.mlp, states)
                             for shard, states in zip(shards, inputs, strict=True)]
            del inputs
            hidden_states = hidden_states + model.reduce(contributions)
        else:
            hidden_states = hidden_states + run_mlp(layer.mlp, normed)

    # Validate Prefill builds KV only. The following bridge supplies the
    # first distribution, so no rank needs final normalization or the LM head.
    for i, pid in enumerate(proc_ids):
        s, e, cached_len = seq_ranges[i]
        seq_len = e - s

        if cpu_draft is not None:
            kv_manager._past_key_values[pid].length = cached_len + seq_len
        elif paged:
            paged_caches[i].length = cached_len + seq_len
            kv_manager._past_key_values[pid] = paged_caches[i]
        else:
            new_legacy = [layer[i] for layer in new_kv_per_layer]
            kv_manager._past_key_values[pid] = dynamic_cache_from_views(
                new_legacy, buffers=[layer[i] for layer in buffers_per_layer],
                devices=tp_devices if parallel else ())
    if cache_only:
        return []

    # Normalize and retain probabilities in FP32 even when the model runs in
    # BF16/FP16; this is the representation used by rejection residual math.
    # Prefill needs only the final boundary distribution for each sequence.
    # Avoid materializing total_prompt_tokens x vocabulary FP32 logits.
    prefill_rows = [is_prefill] * len(proc_ids) if isinstance(is_prefill, bool) else is_prefill
    if kv_manager.bounded_probabilities and logit_lengths is not None:
        # Only fused Validate slices before the final norm as well as the head.
        head_lengths = list(logit_lengths)
        if sum(head_lengths) < hidden_states.shape[0]:
            hidden_states = torch.cat([hidden_states[e - n:e]
                                       for (_, e, _), n in zip(seq_ranges, head_lengths, strict=True)])
        head_input = model.model.norm(hidden_states)
    else:
        head_input = model.model.norm(hidden_states)
        head_lengths = [1 if prefill and kv_manager.bounded_probabilities else e - s
                        for (s, e, _), prefill in zip(seq_ranges, prefill_rows, strict=True)]
        if sum(head_lengths) < hidden_states.shape[0]:
            positions = [pos for (_, e, _), n in zip(seq_ranges, head_lengths) for pos in range(e - n, e)]
            head_input = head_input[positions]
    logits = model.lm_head(head_input)
    greedy_ar = (kv_manager.bounded_probabilities and all(prefill_rows) and not any(sample_flags)
                 and getattr(kv_manager, 'greedy_ar', False))
    if not return_results:
        # Peer ranks participate in the LM head collective and retain KV only.
        return []
    logits = logits[:, :vocab_size]
    if greedy_ar:
        next_tokens = logits.argmax(dim=-1)
    else:
        logits = logits.float()
        if cpu_draft is not None:
            logits = norm_logits(logits, temperature, top_k, top_p, exact_top_k=kv_manager._exact_top_k)
        logits_by_row = logits.split(head_lengths)

    # ---- 3. write back per-proc probability history -----------------------
    exact_top_k = bool(getattr(kv_manager, "_exact_top_k", False))
    new_x = []
    for i, pid in enumerate(proc_ids):
        s, e, cached_len = seq_ranges[i]
        seq_len = e - s
        if greedy_ar:
            new_x.append(torch.cat([flat_parts[i], next_tokens[i:i + 1]], dim=0))
            continue
        logits_i = logits_by_row[i]
        if cpu_draft is None:
            logits_i = norm_logits(logits_i, temperature, top_k, top_p, exact_top_k=exact_top_k)
        logits_i = logits_i.unsqueeze(0)
        row_start = cached_len + seq_len - head_lengths[i]
        kv_manager.store_probabilities(pid, logits_i, row_start, prefill=prefill_rows[i])

        if sample_flags[i]:
            gen = row_generators[i]
            sampled = (
                sample_with_generator(logits_i[0, -1:, :], generator=gen)
                if gen is not None
                else sample(logits_i[0, -1:, :])
            )
        else:
            sampled = torch.argmax(logits_i[0, -1:, :], dim=-1, keepdim=True)
        next_tokens_1d = sampled.reshape(-1)
        new_x.append(torch.cat([flat_parts[i], next_tokens_1d], dim=0))

    return new_x


@torch.no_grad()
def varlen_generate(kv_manager, model, residuals, proc_ids, pad_token_id,
                    is_prefill=False, input_lens=None, sample_next=True, return_results=True,
                    cache_only=False, logit_lengths=None, generators=None, cpu_draft=None):
    # The executor owns a manager exclusively. Fence even a partially failed
    # forward before scratch can be reused or released on another stream.
    try:
        return _varlen_generate(kv_manager, model, residuals, proc_ids, pad_token_id,
                                is_prefill, input_lens, sample_next, return_results, cache_only,
                                logit_lengths, generators=generators, cpu_draft=cpu_draft)
    finally:
        paged_caches = getattr(kv_manager, '_paged_in_use', ())
        if paged_caches:
            events = kv_manager.paged_pool.fence()
            for cache in paged_caches:
                cache.events = events
                # Release extensions from a partially failed forward.
                cache.crop(cache.length)
            kv_manager._paged_in_use = ()
        workspace = getattr(kv_manager, '_attention_workspace', None)
        if isinstance(workspace, list):
            for shard in workspace:
                shard.record_consumed()
        elif workspace is not None:
            workspace.record_consumed()
