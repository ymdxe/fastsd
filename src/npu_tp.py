"""Two NPU ranks, one FastSD scheduler. The local pipes carry metadata only."""

from collections import Counter
from datetime import timedelta
import multiprocessing as mp
import os
from pathlib import Path
import signal
import threading

import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM

from .cache_protocol import CacheSnapshot
from .cache_residency import EMERGENCY_FREE_BYTES
from .cache_transfer import CacheTransferManager
from .gpu_device_mapping import npu_smi_chip_map
from .kvcache_batching import KVCacheModel_batching
from .kvcache_varlen import varlen_generate
from .minimal_prefetch import CudaH1Copy
from .run_artifacts import replace_json
from .runtime import accelerator_runtime, resolve_dtype
from .tp_runtime import memory_snapshot


GROUP_TIMEOUT = timedelta(minutes=3)


def _load(args, rank, port, *, store=None):
    mask = [int(x) for x in os.environ['ASCEND_RT_VISIBLE_DEVICES'].split(',')]
    chip_map = npu_smi_chip_map()
    physical = [chip_map[logic][0] for logic in mask]
    if ','.join(map(str, physical)) != os.environ['FASTSD_TARGET_PHYSICAL_CARDS']:
        raise ValueError('NPU mapping changed before the TP worker started')
    runtime = accelerator_runtime('npu')
    device = torch.device('npu', rank)
    runtime.set_device(device)
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE='2')
    if store is None:
        store = dist.TCPStore('127.0.0.1', port, 2, False, timeout=GROUP_TIMEOUT)
    dist.init_process_group('hccl', store=store, rank=rank, world_size=2, timeout=GROUP_TIMEOUT)
    mesh = dist.init_device_mesh('npu', (2,))
    model = AutoModelForCausalLM.from_pretrained(
        args.target_model, local_files_only=True, tp_plan='auto', device_mesh=mesh,
        dtype=resolve_dtype(args.target_dtype, device),
    ).eval()
    if model.config.model_type not in ('qwen3','llama'):
        raise ValueError('local_hccl requires a supported dense Qwen3 or Llama decoder with sharded linear projections')

    # Evaluate the unmodified native TP model on both ranks before replacing its projections.
    with torch.inference_mode():
        probe = torch.tensor([[11, 29, 17, 7]], device=device)
        native = model(input_ids=probe,use_cache=False).logits[0,-1].float()
        if hasattr(native, 'full_tensor'):
            native = native.full_tensor()
        if rank==0:
            model._console_reference = native.detach().clone()

    def reduce_output(_module, _inputs, output):
        dist.all_reduce(output)
        return output

    for layer in model.model.layers:
        for block, names in ((layer.self_attn, ('q_proj', 'k_proj', 'v_proj', 'o_proj')),
                             (layer.mlp, ('gate_proj', 'up_proj', 'down_proj'))):
            for name in names:
                original = getattr(block, name)
                if original.bias is not None:
                    raise ValueError(f'{name}: expected a bias-free Qwen3 projection')
                weight = original.weight.to_local()
                projection = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False,
                                             device='meta', dtype=weight.dtype)
                projection.weight = torch.nn.Parameter(weight, requires_grad=False)
                if name in ('o_proj', 'down_proj'):
                    projection.register_forward_hook(reduce_output)
                setattr(block, name, projection)

    first = model.model.layers[0]
    config = model.config
    head_dim = first.self_attn.head_dim
    heads = (config.num_attention_heads // 2, config.num_key_value_heads // 2)
    shapes = [list(proj.weight.shape) for proj in
              (first.self_attn.q_proj, first.self_attn.k_proj, first.mlp.gate_proj)]
    expected = [[heads[0] * head_dim, config.hidden_size],
                [heads[1] * head_dim, config.hidden_size],
                [config.intermediate_size // 2, config.hidden_size]]
    tensors = (*model.parameters(), *model.buffers())
    if shapes != expected or not all(t.device == device for t in tensors):
        raise RuntimeError(f'rank {rank}: Qwen3 TP shards do not match {expected}: {shapes}')
    model._fastsd_local_heads = heads
    layout = dict(rank=rank, pid=os.getpid(), device=str(device), physical_card=physical[rank],
                  weights_and_buffers_bytes=sum(t.nbytes for t in tensors), q_local_shape=shapes[0],
                  k_local_shape=shapes[1], ffn_gate_local_shape=shapes[2],
                  query_heads=heads[0], kv_heads=heads[1], head_dim=head_dim,
                  embedding_shape=list(model.model.embed_tokens.weight.shape),
                  lm_head_shape=list(model.lm_head.weight.shape), layers=len(model.model.layers))
    return model, layout


class NpuTensorParallel:
    """Rank 0 drives the forward order and owns all sampling and placement policy."""

    def __init__(self, args):
        self.args = args
        self.metrics = Counter(prefill_batches=0, verify_batches=0, mixed_residual_batches=0,
                               rollback_rows=0)
        self.control_lock = threading.Lock()

    def __enter__(self):
        ctx = mp.get_context('spawn')
        self.compute, child_compute = ctx.Pipe()
        self.control, child_control = ctx.Pipe()
        self.store = dist.TCPStore('127.0.0.1', 0, 2, True, timeout=GROUP_TIMEOUT, wait_for_workers=False)
        self.peer = ctx.Process(target=_peer, args=(self.args, self.store.port, child_compute, child_control),
                                name='fastsd-npu-tp-rank1')
        self.peer.start()
        child_compute.close()
        child_control.close()
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                self.call('close')
                self.compute.send(None)
                self._receive(self.compute)
                dist.destroy_process_group()
                self.peer.join(15)
                if self.peer.exitcode != 0:
                    raise RuntimeError(f'FastSD TP rank 1 did not exit cleanly: {self.peer.exitcode}')
        finally:
            self.control.close()
            self.compute.close()
            if self.peer.is_alive():
                self.peer.kill()
                self.peer.join()
            if dist.is_initialized():
                dist.destroy_process_group()

    @staticmethod
    def _receive(pipe):
        if not pipe.poll(GROUP_TIMEOUT.total_seconds()):
            raise TimeoutError('FastSD TP rank 1 did not respond')
        return pipe.recv()

    def load(self):
        model, local_layout = _load(self.args, 0, self.store.port, store=self.store)
        peer_layout = self._receive(self.compute)
        self.layout = dict(implementation='local_hccl', size=2, backend=dist.get_backend(),
                           layer_collective='all_reduce', all_reduces_per_layer=2,
                           partitioned_components=['attention', 'mlp', 'kv_heads'],
                           embedding_lm_head='replicated', logits_rank=0,
                           ascend_mask=os.environ['ASCEND_RT_VISIBLE_DEVICES'],
                           kv_budget_bytes_total=self.args.kv_residency_budget_mb * 1024**2,
                           kv_budget_bytes_per_rank=self.args.kv_residency_budget_mb * 1024**2 // 2,
                           h1_budget_bytes_per_rank=self.args.kv_prefetch_mb * 1024**2 // 2,
                           ranks=[local_layout, peer_layout])
        self.layout['weights_and_buffers_bytes'] = [row['weights_and_buffers_bytes'] for row in self.layout['ranks']]
        replace_json(Path(self.args.exp_name) / 'target-layout.json', self.layout)
        # Same serving forward, including rank-1 KV and both per-layer collectives.
        manager = KVCacheModel_batching(model, attention_backend=self.args.target_attention_backend)
        observed = []
        hook = model.lm_head.register_forward_hook(lambda module, args, out: observed.append(out[-1].detach().float()))
        try:
            self.forward(manager, model,[torch.tensor([[11,29,17,7]],device=model.device)],[-1],None,
                         is_prefill=True,sample_next=False)
        finally:
            hook.remove()
        actual = observed[0].reshape(-1)
        ref = model._console_reference.reshape(-1)
        cosine = torch.nn.functional.cosine_similarity(ref,actual,dim=0).item()
        same_top1 = ref.argmax().item()==actual.argmax().item()
        replace_json(Path(self.args.exp_name)/'tp-output-proof.json',dict(reference='native_tp',cosine=cosine,same_top1=same_top1))
        if not cosine >= .999 or not same_top1:
            raise RuntimeError('local HCCL serving logits differ from native TP reference')
        self.call('reset',[-1])
        del model._console_reference
        return model

    def call(self, op, *args):
        # Only the small control messages are serialized. The forward pipe
        # and HCCL remain independent of the speculative copy worker.
        with self.control_lock:
            self.control.send((op, args))
            return self._receive(self.control)

    def forward(self, manager, model, residuals, pids, pad_token_id, *, is_prefill, sample_next, cache_only=False):
        lengths = [manager._past_key_values[pid].get_seq_length() if pid in manager._past_key_values else 0
                   for pid in pids]
        ids = [row[0].tolist() for row in residuals]
        self.compute.send((pids, ids, lengths, is_prefill))
        result = varlen_generate(manager, model, residuals, pids, pad_token_id,
                                 is_prefill=is_prefill, sample_next=sample_next, cache_only=cache_only)
        self._receive(self.compute)
        self.metrics['prefill_batches' if is_prefill else ('decode_batches' if os.environ['FASTSD_TARGET_MODE']=='ar' else 'verify_batches')] += 1
        self.metrics['mixed_residual_batches'] += len({len(row) for row in ids}) > 1
        return result


def _peer(args, port, compute, control):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    model, layout = _load(args, 1, port)
    device = model.device
    runtime = torch.npu
    stream = runtime.Stream(device=device)
    stream.wait_stream(runtime.current_stream(device))
    manager = KVCacheModel_batching(model, attention_backend=args.target_attention_backend)
    caches = manager._past_key_values
    copies = CudaH1Copy(device)
    transfers = CacheTransferManager(device, enabled=args.async_kv_transfer, mode='cpu_prepare',
                                     pinned_pool_bytes=args.pinned_pool_mb * 1024**2,
                                     chunk_bytes=args.kv_prefetch_chunk_kb * 1024,
                                     headroom_bytes=args.kv_headroom_mb * 1024**2, warmup_pool=False)
    h1 = {}
    stats = Counter(prefill_batches=0, verify_batches=0, mixed_residual_batches=0, rollback_rows=0,
                    evictions=0, demand_restores=0, h1_submitted=0, h1_consumed=0, peak_sessions=0)

    def transfer_loop():
        runtime.set_device(device)
        try:
            while True:
                op, payload = control.recv()
                reply = None
                if op == 'reset':
                    for pid in payload[0]:
                        caches.pop(pid, None)
                        transfers.release_cache(owner=pid)
                elif op == 'rollback':
                    for pid, length in payload[0]:
                        caches[pid].crop(length)
                    stats['rollback_rows'] += len(payload[0])
                elif op == 'evict':
                    pid, = payload
                    cache = caches[pid]
                    transfers.mark_computed(cache, producer_stream=stream)
                    caches[pid] = transfers.submit_d2h(cache).destination_cache
                    transfers.retain_cache(caches[pid], owner=pid)
                    stats['evictions'] += 1
                elif op == 'restore':
                    pid, = payload
                    ticket = transfers.submit_h2d(CacheSnapshot.capture(caches[pid]), purpose='demand')
                    lease = transfers.bind_to_consumer(ticket, compute_stream=stream)
                    caches[pid] = lease.cache
                    transfers.retain_cache(lease.cache, owner=pid)
                    transfers.release_consumer(lease, compute_stream=stream)
                    stats['demand_restores'] += 1
                elif op == 'free':
                    reply = copies.free_bytes()
                elif op == 'h1_submit':
                    tag, pid = payload
                    cache = caches[pid]
                    size = copies.describe(cache)
                    if not size or not copies.source_ready(cache):
                        reply = 'source_pending'
                    elif copies.free_bytes() < size + EMERGENCY_FREE_BYTES:
                        reply = 'no_memory'
                    else:
                        try:
                            ticket = copies.allocate(pid, CacheSnapshot.capture(cache), size, 0)
                        except RuntimeError as exc:
                            if not copies.is_oom(exc):
                                raise
                            reply = 'allocation_oom'
                        else:
                            copies.submit(ticket)
                            h1[tag] = ticket
                            stats['h1_submitted'] += 1
                            reply = 'submitted'
                elif op == 'h1_ready':
                    reply = copies.ready(h1[payload[0]])
                elif op == 'h1_consume':
                    ticket = h1[payload[0]]
                    caches[ticket.pid] = copies.consume(ticket, stream)
                    transfers.retain_cache(caches[ticket.pid], owner=ticket.pid)
                    stats['h1_consumed'] += 1
                elif op == 'h1_finish':
                    copies.finish(h1[payload[0]])
                elif op == 'h1_release':
                    ticket = h1.pop(payload[0])
                    copies.release(ticket)
                elif op == 'close':
                    for ticket in h1.values():
                        copies.finish(ticket)
                        copies.release(ticket)
                    transfers.close()
                    control.send(None)
                    return
                else:
                    raise ValueError(f'unrecognized FastSD TP cache opcode: {op}')
                transfers.poll_completed()
                control.send(reply)
        finally:
            control.close()

    thread = threading.Thread(target=transfer_loop, name='fastsd-tp-rank1-kv', daemon=True)
    thread.start()
    compute.send(layout)
    try:
        while (job := compute.recv()) is not None:
            pids, ids, lengths, is_prefill = job
            actual = [caches[pid].get_seq_length() if pid in caches else 0 for pid in pids]
            if actual != lengths:
                raise RuntimeError(f'FastSD TP shard lengths diverged: primary={lengths}, peer={actual}')
            with runtime.stream(stream):
                residuals = [torch.tensor([row], dtype=torch.long, device=device) for row in ids]
                varlen_generate(manager, model, residuals, pids, None, cache_only=True)
            stats['prefill_batches' if is_prefill else ('decode_batches' if os.environ['FASTSD_TARGET_MODE']=='ar' else 'verify_batches')] += 1
            stats['mixed_residual_batches'] += len({len(row) for row in ids}) > 1
            stats['peak_sessions'] = max(stats['peak_sessions'], len(caches))
            compute.send(None)
        thread.join()
        stream.synchronize()
        layout.update(status='complete', metrics=dict(stats), memory=memory_snapshot([1], device=device))
        replace_json(Path(args.exp_name) / 'target-tp-rank1.json', layout)
        compute.send(None)
    finally:
        dist.destroy_process_group()
