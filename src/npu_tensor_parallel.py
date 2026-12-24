"""Single-host Qwen3 tensor parallelism for the FastSD NPU varlen executor."""
from __future__ import annotations

import os
from types import SimpleNamespace

import torch
from torch import nn

from .qwen3_tp_weights import SHARDED_PROJECTIONS, check_tp, split_block
from .runtime import accelerator_runtime


class NpuQwen3TensorParallel:
    """One scheduler controls all shards. Embedding/norm/head live on NPU 0."""

    def __init__(self, model, devices):
        from .kvcache_varlen import supports_varlen_model

        if model.config.model_type != "qwen3" or not supports_varlen_model(model):
            raise ValueError("NPU tensor parallelism requires a dense Qwen3 checkpoint with full attention")
        self.tp_devices = tuple(map(torch.device, devices))
        self.device = self.tp_devices[0]
        self.config = model.config
        self.dtype = model.dtype
        self.runtime = accelerator_runtime(self.device)
        self.transfer_mode = os.environ.get("FASTSD_NPU_TP_TRANSFER", "event")
        if self.transfer_mode not in ("event", "sync"):
            raise ValueError("FASTSD_NPU_TP_TRANSFER must be event or sync")
        check_tp(self.config, len(devices))
        tied_embeddings = model.lm_head.weight is model.model.embed_tokens.weight
        self.model = SimpleNamespace(
            embed_tokens=model.model.embed_tokens.to(self.device),
            norm=model.model.norm.to(self.device), rotary_emb=model.model.rotary_emb.to(self.device),
            layers=[],
        )
        if tied_embeddings:
            model.lm_head.weight = self.model.embed_tokens.weight
        self.lm_head = model.lm_head.to(self.device)
        for index, layer in enumerate(model.model.layers):
            attention = split_block(layer.self_attn, SHARDED_PROJECTIONS["self_attn"], self.tp_devices)
            mlp = split_block(layer.mlp, SHARDED_PROJECTIONS["mlp"], self.tp_devices)
            shards = [SimpleNamespace(self_attn=attn, mlp=ffn) for attn, ffn in zip(attention, mlp)]
            self.model.layers.append(SimpleNamespace(
                input_layernorm=layer.input_layernorm.to(self.device),
                post_attention_layernorm=layer.post_attention_layernorm.to(self.device),
                self_attn=shards[0].self_attn, mlp=shards[0].mlp, shards=shards,
            ))
            # Release each CPU layer as soon as its weight slices are resident.
            model.model.layers[index] = nn.Identity()

    def transfer(self, tensor, device):
        if tensor.device == device:
            return tensor
        runtime = self.runtime
        target_device = torch.device(device)
        if self.transfer_mode == "event":
            producer = runtime.current_stream(tensor.device)
            consumer = runtime.current_stream(target_device)
            # torch_npu orders the peer copy on the current streams. Fence
            # source-side work after submission, before any consuming op.
            # Never make the producer wait on the consumer in this transfer.
            result = tensor.to(target_device, non_blocking=True)
            done = runtime.Event()
            done.record(producer)
            consumer.wait_event(done)
            tensor.record_stream(producer)
            result.record_stream(consumer)
            return result

        # Compatibility mode for stacks with unreliable cross-device events.
        current_device = torch.device("npu", runtime.current_device())
        for stream_device in {current_device, tensor.device, target_device}:
            runtime.current_stream(stream_device).synchronize()
        result = tensor.to(target_device, non_blocking=False)
        runtime.current_stream(target_device).synchronize()
        runtime.current_stream(current_device).synchronize()
        return result

    def reduce(self, contributions):
        combined = contributions[0]
        for partial in contributions[1:]:
            combined = combined + self.transfer(partial, self.device)
        return combined

    def probe(self):
        # Match the service's dedicated primary compute stream and its peer
        # current stream when checking a dependent copy in each direction.
        device = self.tp_devices[1]
        compute = self.runtime.Stream(device=self.device)
        with self.runtime.stream(compute):
            source = torch.arange(16, dtype=torch.float32, device=self.device)
            # Queue dependent round trips without a host read in the loop.
            # Reuse allocator storage and exercise both directions as in reduce.
            result = source
            rounds = 32 if self.transfer_mode == "event" else 1
            for _ in range(rounds):
                peer = self.transfer(result, device)
                result = self.reduce([result + 1, peer + 2]) * 0.5
            if not torch.equal(result, source + 1.5 * rounds):
                raise RuntimeError(
                    f"NPU TP {self.transfer_mode} peer probe failed for {device}. "
                    "Retry with FASTSD_NPU_TP_TRANSFER=sync")
        print(f"[NPU TP] transfer={self.transfer_mode} probe_rounds={rounds}", flush=True)
