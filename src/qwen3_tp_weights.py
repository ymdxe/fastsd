"""Qwen3 projection sharding shared by the FastSD and SpecEdge executors."""

from copy import copy, deepcopy

from torch import nn


SHARDED_PROJECTIONS = {
    "self_attn": {"q_proj": 0, "k_proj": 0, "v_proj": 0, "o_proj": 1},
    "mlp": {"gate_proj": 0, "up_proj": 0, "down_proj": 1},
}


def check_tp(config, size):
    if size == 1:
        return
    if size != 2 or config.model_type != "qwen3" or getattr(config, "use_sliding_window", False):
        raise ValueError("adapted TP supports two accelerator devices and dense Qwen3 only")
    if any(getattr(config, name) % size for name in (
        "num_attention_heads", "num_key_value_heads", "intermediate_size",
    )):
        raise ValueError("attention heads, KV heads and MLP width must divide target TP size")


def shard_linear(linear, dim, rank, devices):
    device = devices[rank]
    weight = linear.weight.detach().chunk(len(devices), dim=dim)[rank].to(device, copy=True)
    bias = linear.bias
    if bias is not None:
        bias = bias.detach().chunk(len(devices))[rank] if dim == 0 else (bias.detach() if rank == 0 else None)
    model = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None, device="meta")
    model.weight = nn.Parameter(weight, requires_grad=False)
    if bias is not None:
        model.bias = nn.Parameter(bias.to(device, copy=True), requires_grad=False)
    return model


def split_block(block, projections, devices):
    shards = []
    for rank, device in enumerate(devices):
        shard = copy(block)
        shard._modules = {
            name: shard_linear(layer, projections[name], rank, devices)
            if name in projections else deepcopy(layer).to(device)
            for name, layer in block.named_children()
        }
        shards.append(shard)
    return nn.ModuleList(shards)
