"""Config 2: a two-device Qwen target and the CPU reference for its FP8 draft."""
import json
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class SplitMLP(nn.Module):
    def __init__(self, mlp, split):
        super().__init__()
        self.act = mlp.act_fn
        for i, s in enumerate((slice(None, split), slice(split, None))):
            device = torch.device('npu', i)
            for name in ('gate_proj', 'up_proj', 'down_proj'):
                linear = getattr(mlp, name)
                if linear.bias is not None:
                    raise ValueError('this partition requires bias-free Qwen MLPs')
                w = linear.weight.detach()
                shard = w[:, s] if name == 'down_proj' else w[s]
                self.register_buffer(name + str(i), shard.to(device).contiguous())

    def forward(self, x):
        # On gpunode2 direct peer copies of BF16 activations returned zeros even
        # when CUDA advertised peer access. Keep this transport fixed across pairs.
        other = x.cpu().to(self.gate_proj1.device)
        b = F.linear(self.act(F.linear(other, self.gate_proj1)) * F.linear(other, self.up_proj1), self.down_proj1)
        a = F.linear(self.act(F.linear(x, self.gate_proj0)) * F.linear(x, self.up_proj0), self.down_proj0)
        return a + b.cpu().to(a.device)


def load_split_target(path):
    from transformers import AutoModelForCausalLM
    if torch.npu.device_count() != 2:
        raise ValueError('expected exactly the two GPUs granted to this job')
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
              device_map={'': 'cpu'}, local_files_only=True).eval()
    if model.config.model_type != 'qwen3':
        raise ValueError('the two-device experiment is defined for Qwen3')
    total = sum(x.numel() * x.element_size() for x in model.parameters())
    width = model.config.intermediate_size
    layers = model.model.layers
    bytes_per_channel = len(layers) * 3 * model.config.hidden_size * 2
    secondary = max(128, min(width-128, round(total / (2 * bytes_per_channel * 128)) * 128))
    split = width - secondary
    mlps = [layer.mlp for layer in layers]
    for layer in layers:
        layer.mlp = nn.Identity()
    model.to('npu:0')
    for i, layer in enumerate(layers):
        layer.mlp = SplitMLP(mlps[i], split)
        mlps[i] = None
    sizes = [sum(t.numel()*t.element_size() for t in (*model.parameters(), *model.buffers())
                 if t.device == torch.device('npu', i)) for i in (0, 1)]
    result = dict(strategy='single_process_ffn_tensor_partition', inter_gpu_transport='synchronous_via_host', ffn_channels=[split, secondary],
                  model=path, weights_and_buffers_bytes=sizes, attention_and_kv_device=0,
                  logical_devices=[0, 1], ascend_mask=os.environ['ASCEND_RT_VISIBLE_DEVICES'])
    if min(sizes) <= 0:
        raise RuntimeError('target weights did not land on both devices')
    (Path(os.environ['FORMAL_DIR'])/'target-layout.json').write_text(json.dumps(result)+'\n')
    print('target layout:', result, flush=True)
    return model


class CPUBlockFP8(nn.Module):
    def __init__(self, qweight, scales):
        super().__init__()
        outdim, indim = qweight.shape
        blocks = qweight.reshape(outdim//128, 128, indim//128, 128).float()
        self.register_buffer('weight', (blocks * scales.float()[:, None, :, None]).reshape(outdim, indim))

    def forward(self, x):
        groups = x.float().reshape(*x.shape[:-1], -1, 128)
        scale = groups.abs().amax(dim=-1, keepdim=True) / 448.0
        q = (groups / torch.where(scale == 0, 1.0, scale)).to(torch.float8_e4m3fn)
        return F.linear((q.float() * scale).reshape(x.shape), self.weight).to(x.dtype)


def load_cpu_fp8(path):
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    qcfg = cfg.quantization_config
    if (qcfg['quant_method'], qcfg['fmt'], qcfg['activation_scheme'], qcfg['weight_block_size']) != ('fp8', 'e4m3', 'dynamic', [128, 128]):
        raise ValueError('unsupported checkpoint quantization: '+str(qcfg))
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
    with safe_open(str(Path(path)/'model.safetensors'), framework='pt') as f:
        keys = set(f.keys()); modules = {n.removesuffix('.weight_scale_inv') for n in keys if n.endswith('.weight_scale_inv')}
        if len(modules) != 7*cfg.num_hidden_layers:
            raise ValueError('incomplete Qwen3 FP8 checkpoint')
        for name in sorted(modules):
            w=f.get_tensor(name+'.weight'); scale=f.get_tensor(name+'.weight_scale_inv')
            if w.dtype != torch.float8_e4m3fn:
                raise ValueError('expected E4M3 weight for '+name)
            model.set_submodule(name, CPUBlockFP8(w, scale))
        for name in keys - {m+s for m in modules for s in ('.weight','.weight_scale_inv')}:
            set_module_tensor_to_device(model, name, 'cpu', value=f.get_tensor(name))
    if any(p.is_meta for p in model.parameters()):
        raise ValueError('incomplete materialization of CPU draft')
    print('CPU2: E4M3 checkpoint and dynamic E4M3 activations; CPU FP32 reference accumulation',flush=True)
    return model.eval()
