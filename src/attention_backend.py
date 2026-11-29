"""Explicit target attention selection and reusable packed accelerator workspaces."""
from contextlib import contextmanager
import importlib
from itertools import accumulate
import math
import time
import torch
from .runtime import accelerator_runtime, device_type

PACKED_BACKENDS = ('flash_attn_varlen', 'npu_fused_varlen')
BACKENDS = ('sdpa_per_sequence', *PACKED_BACKENDS)
_flash_kernel = None
_npu_kernel = None
_NPU_MASK_SIZE = 2048


def validate_attention_backend(name):
    if name not in BACKENDS:
        raise ValueError('Unknown target attention backend: ' + str(name))
    return name


def require_attention_backend(name, *, device=None, dtype=None):
    """Fail explicitly; production never silently substitutes another backend."""
    global _flash_kernel, _npu_kernel
    validate_attention_backend(name)
    if name == 'sdpa_per_sequence':
        return {'target_attention_backend': name, 'flash_attn_version': None}
    if name == 'npu_fused_varlen':
        if device is not None and device_type(device) != 'npu':
            raise ValueError('npu_fused_varlen requires an Ascend NPU')
        if dtype is not None and dtype not in (torch.float16, torch.bfloat16):
            raise ValueError('npu_fused_varlen requires FP16 or BF16 tensors')
        module = importlib.import_module('torch_npu')
        _npu_kernel = getattr(module, 'npu_fused_infer_attention_score', None)
        if not callable(_npu_kernel):
            raise RuntimeError('npu_fused_varlen requires torch_npu.npu_fused_infer_attention_score')
        return {'target_attention_backend': name, 'torch_npu_version': getattr(module, '__version__', None),
                'target_attention_op': 'npu_fused_infer_attention_score'}
    if device is not None and device_type(device) != "cuda":
        raise ValueError('flash_attn_varlen requires CUDA')
    module = importlib.import_module('flash_attn')
    if module.__version__ != '2.8.3':
        raise RuntimeError('Expected flash-attn 2.8.3, found ' + module.__version__)
    importlib.import_module('flash_attn_2_cuda')
    _flash_kernel = module.flash_attn_varlen_func
    if device is not None:
        device = torch.device(device)
        if device.type != 'cuda':
            raise ValueError('flash_attn_varlen requires CUDA')
        if torch.cuda.get_device_capability(device)[0] < 8:
            raise ValueError('flash_attn_varlen requires an Ampere-or-newer device')
    if dtype is not None and dtype not in (torch.float16, torch.bfloat16):
        raise ValueError('flash_attn_varlen requires FP16 or BF16 tensors')
    return {'target_attention_backend': name, 'flash_attn_version': module.__version__}


class PhaseTimer:
    """Opt-in diagnostic timing; disabled in formal experiments."""
    def __init__(self, enabled=False):
        self.enabled = bool(enabled)
        self.wall_ms = {}
        self.events = []

    @contextmanager
    def measure(self, phase, *, device="cuda"):
        if not self.enabled:
            yield
            return
        runtime = accelerator_runtime(device)
        start = runtime.Event(enable_timing=True) if runtime is not None else None
        end = runtime.Event(enable_timing=True) if runtime is not None else None
        began = time.perf_counter()
        if start is not None:
            start.record()
        try:
            yield
        finally:
            if end is not None:
                end.record()
                self.events.append((phase, start, end))
            self.wall_ms[phase] = self.wall_ms.get(phase, 0.0) + (time.perf_counter() - began) * 1000

    def collect(self):
        result = {'host_wall_ms': dict(self.wall_ms), 'stream_elapsed_ms': {}}
        if self.events:
            self.events[-1][2].synchronize()
        for phase, start, end in self.events:
            result['stream_elapsed_ms'][phase] = result['stream_elapsed_ms'].get(phase, 0.0) + start.elapsed_time(end)
        self.events.clear()
        self.wall_ms.clear()
        return result


class PackedAttentionWorkspace:
    """Single-compute-owner scratch, reused across layers and forwards.

    Source caches retain their own storage and transfer lifecycle. Scratch
    contains only the current layer's valid prefixes and is not a residency
    copy of the per-session cache. A stream fence protects subsequent reuse.
    """
    def __init__(self, backend='flash_attn_varlen'):
        if backend not in PACKED_BACKENDS:
            raise ValueError(f'{backend} is not a packed attention backend')
        self.backend = backend
        self.q = self.k = self.v = None
        self.cu_q = self.cu_k = None
        self.npu_mask = None
        self.signature = None
        self.last_event = None
        self.last_stream = None
        self.stats = {'attention_calls': 0, 'workspace_allocations': 0,
                      'packed_query_tokens': 0, 'packed_kv_tokens': 0, 'kv_pack_bytes': 0}

    def prepare(self, ranges, *, device, dtype, query_heads, kv_heads, head_dim):
        if query_heads % kv_heads:
            raise ValueError('Query heads must be divisible by KV heads')
        npu = self.backend == 'npu_fused_varlen'
        expected_device = 'npu' if npu else 'cuda'
        if device_type(device) != expected_device:
            raise ValueError(f'{self.backend} workspace requires {expected_device}')
        self.runtime = accelerator_runtime(device)
        device = torch.device(device)
        stream = self.runtime.current_stream(device)
        if self.last_event is not None and self.last_stream != stream:
            if self.signature[0] == str(device):
                stream.wait_event(self.last_event)
            else:
                self.last_event.synchronize()
        self.query_lengths = [end - start for start, end, cached in ranges]
        self.key_lengths = [cached + end - start for start, end, cached in ranges]
        if not ranges or any(x <= 0 for x in self.query_lengths) or any(x < 0 for _, _, x in ranges):
            raise ValueError('Packed attention requires positive queries and nonnegative history')
        self.total_q, self.total_k = sum(self.query_lengths), sum(self.key_lengths)
        if max(self.total_q, self.total_k) >= 2 ** 31:
            raise ValueError('Packed lengths exceed int32 bounds')
        signature = (str(device), dtype, query_heads, kv_heads, head_dim)
        if self.signature != signature:
            self.q = self.k = self.v = None
            self.cu_q = self.cu_k = None
            self.npu_mask = None
            self.signature = signature
        self.last_stream = stream
        self.kv_shape = (kv_heads, head_dim)
        self.ends_q = tuple(accumulate(self.query_lengths))
        self.ends_k = tuple(accumulate(self.key_lengths))
        if npu:
            if self.npu_mask is None:
                self.npu_mask = torch.ones((_NPU_MASK_SIZE, _NPU_MASK_SIZE), dtype=torch.bool).triu_(1).to(device)
                self.stats['workspace_allocations'] += 1
            self.npu_mask.record_stream(stream)
        else:
            if self.q is None or self.q.shape[0] < self.total_q:
                q_capacity = math.ceil(self.total_q / 128) * 128
                self.q = torch.empty((q_capacity, query_heads, head_dim), device=device, dtype=dtype)
                self.stats['workspace_allocations'] += 1
            self.q.record_stream(stream)
            size = len(ranges) + 1
            if self.cu_q is None or self.cu_q.numel() < size:
                self.cu_q = torch.empty(size, device=device, dtype=torch.int32)
                self.cu_k = torch.empty_like(self.cu_q)
                self.stats['workspace_allocations'] += 2
            self.cu_q[:size].copy_(torch.tensor((0, *self.ends_q), dtype=torch.int32))
            self.cu_k[:size].copy_(torch.tensor((0, *self.ends_k), dtype=torch.int32))
            self.cu_q.record_stream(stream)
            self.cu_k.record_stream(stream)

    def pack_cached_kv(self, caches, query):
        if self.k is None or self.k.shape[0] < self.total_k:
            capacity = math.ceil(self.total_k / 128) * 128
            self.k = query.new_empty((capacity, *self.kv_shape))
            self.v = torch.empty_like(self.k)
            self.stats['workspace_allocations'] += 2
        self.k.record_stream(self.last_stream)
        self.v.record_stream(self.last_stream)
        offset = 0
        for (key, value), end in zip(caches, self.ends_k):
            if key.shape[-2] != end - offset or value.shape[-2] != end - offset:
                raise ValueError('Cache includes invalid or missing tokens')
            self.k[offset:end].copy_(key.squeeze(0).transpose(0, 1))
            self.v[offset:end].copy_(value.squeeze(0).transpose(0, 1))
            offset = end
        self.stats['kv_pack_bytes'] += 2 * self.total_k * math.prod(self.kv_shape) * self.k.element_size()
        return self.k[:self.total_k], self.v[:self.total_k]

    def attend(self, q, caches, *, scale, timer=None, fresh_kv=None):
        npu = self.backend == 'npu_fused_varlen'
        kernel = _npu_kernel if npu else _flash_kernel
        if kernel is None:
            raise RuntimeError(f'{self.backend} capability check was not performed')
        if len(caches) != len(self.key_lengths):
            raise ValueError('Packed cache count differs from query count')
        timer = timer or PhaseTimer(False)
        token_major_q = q.squeeze(0).transpose(0, 1)
        with timer.measure('kv_pack', device=q.device):
            if npu:
                query = token_major_q.contiguous()
            else:
                query = self.q[:self.total_q]
                query.copy_(token_major_q)
            if npu and fresh_kv is not None and self.total_q == self.total_k:
                key, value = (tensor.contiguous() for tensor in fresh_kv)
            else:
                key, value = self.pack_cached_kv(caches, query)
        with timer.measure('attention', device=query.device):
            if npu:
                output, _ = kernel(
                    query, key, value, input_layout='TND', num_heads=query.shape[1],
                    num_key_value_heads=key.shape[1], scale=scale, atten_mask=self.npu_mask,
                    actual_seq_lengths=self.ends_q, actual_seq_lengths_kv=self.ends_k,
                    sparse_mode=3, pre_tokens=2147483647, next_tokens=0,
                )
            else:
                size = len(self.ends_q) + 1
                output = kernel(query, key, value, self.cu_q[:size], self.cu_k[:size],
                    max(self.query_lengths), max(self.key_lengths),
                    dropout_p=0.0, softmax_scale=scale, causal=True)
        self.stats['attention_calls'] += 1
        self.stats['packed_query_tokens'] += self.total_q
        self.stats['packed_kv_tokens'] += self.total_k
        return output.reshape(self.total_q, -1)

    def record_consumed(self):
        if self.last_stream is not None:
            self.last_event = self.runtime.Event()
            self.last_event.record(self.last_stream)

    def snapshot(self):
        tensors = [self.q, self.k, self.v, self.cu_q, self.cu_k, self.npu_mask]
        return {**self.stats, 'workspace_bytes': sum(t.numel() * t.element_size() for t in tensors if t is not None)}


@torch.no_grad()
def probe_npu_fused_attention(*, device, dtype, query_heads, kv_heads, head_dim):
    """Verify TND GQA and right-aligned causality before serving requests."""
    workspace = PackedAttentionWorkspace('npu_fused_varlen')
    workspace.prepare([(0, 2, 3), (2, 3, 1)], device=device, dtype=dtype,
                      query_heads=query_heads, kv_heads=kv_heads, head_dim=head_dim)
    query = torch.zeros((3, query_heads, head_dim), device=device, dtype=dtype).transpose(0, 1).unsqueeze(0)
    first_keys = torch.zeros((1, kv_heads, 5, head_dim), device=device, dtype=dtype)
    second_keys = torch.zeros((1, kv_heads, 2, head_dim), device=device, dtype=dtype)
    first_values = torch.arange(1, 6, dtype=dtype).view(1, 1, 5, 1).to(device).expand_as(first_keys)
    second_values = torch.full_like(second_keys, 99)
    output = workspace.attend(query, [(first_keys, first_values), (second_keys, second_values)],
                              scale=head_dim ** -0.5)
    expected = torch.tensor([2.5, 3.0, 99.0]).view(3, 1).expand(3, query_heads * head_dim)
    torch.testing.assert_close(output.float().cpu(), expected, rtol=0, atol=1e-2,
                               msg=lambda detail: f'NPU fused TND attention failed the cached causal preflight\n{detail}')
