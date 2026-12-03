"""Single-host Qwen3 tensor parallelism for the FastSD NPU varlen executor."""
from __future__ import annotations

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
        # Explicit fences keep peer copies ordered with the executor stream on
        # the primary device and the current stream on the peer device.
        producer = self.runtime.current_stream(tensor.device)
        consumer = self.runtime.current_stream(device)
        ready = self.runtime.Event()
        ready.record(producer)
        consumer.wait_event(ready)
        result = tensor.to(device, non_blocking=True)
        source_done = self.runtime.Event()
        destination_done = self.runtime.Event()
        source_done.record(producer)
        destination_done.record(consumer)
        # A peer copy can be enqueued on either stream. Retain the source and
        # make the result visible only after both possible enqueue points.
        consumer.wait_event(source_done)
        producer.wait_event(destination_done)
        tensor.record_stream(producer)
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
            roundtrip = self.transfer(self.transfer(source, device) + 1, self.device)
            if not torch.equal(roundtrip, source + 1):
                raise RuntimeError(f"NPU TP peer copy or cross-device event probe failed for {device}")
