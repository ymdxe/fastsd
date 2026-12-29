import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch.nn import functional as F

from scripts.monitor_gpu_power import write_npu_campaign_energy
from src.gpu_device_mapping import npu_smi_chip_map, resolve_npu_indices, resolve_nvml_gpu_indices
from src.gpu_energy import read_npu_metric
from src.runtime import accelerator_runtime, is_device_oom, synchronize
from src.scheduler_runtime import set_thread_device
from src.tp_runtime import configured_tp, init_process_group_if_needed, target_npu_indices, uses_process_tp


class NPUAttentionContractTests(unittest.TestCase):
    def test_packed_gqa_passes_cumulative_lengths_and_isolates_requests(self):
        from src.attention_backend import PackedAttentionWorkspace

        def fused(query, key, value, **options):
            self.assertEqual(options['input_layout'], 'TND')
            self.assertEqual((options['num_heads'], options['num_key_value_heads']), (4, 2))
            self.assertEqual(options['sparse_mode'], 3)
            self.assertEqual(options['actual_seq_lengths'], (2, 3))
            self.assertEqual(options['actual_seq_lengths_kv'], (5, 7))
            self.assertEqual(options['atten_mask'].shape, (2048, 2048))
            self.assertEqual(options['atten_mask'][:2, :2].tolist(), [[False, True], [False, False]])
            self.assertTrue(query.is_contiguous() and key.is_contiguous() and value.is_contiguous())
            outputs = []
            query_start = key_start = 0
            for query_end, key_end in zip(options['actual_seq_lengths'], options['actual_seq_lengths_kv']):
                query_len = query_end - query_start
                key_len = key_end - key_start
                mask = torch.arange(query_len)[:, None] + key_len - query_len >= torch.arange(key_len)[None, :]
                query_rows = query[query_start:query_end].transpose(0, 1)
                key_rows = key[key_start:key_end].transpose(0, 1).repeat_interleave(2, dim=0)
                value_rows = value[key_start:key_end].transpose(0, 1).repeat_interleave(2, dim=0)
                outputs.append(F.scaled_dot_product_attention(query_rows, key_rows, value_rows,
                                                              attn_mask=mask, scale=options['scale']).transpose(0, 1))
                query_start, key_start = query_end, key_end
            return torch.cat(outputs), None

        packed_query = torch.zeros(3, 4, 8)
        query = packed_query.transpose(0, 1).unsqueeze(0)
        caches = [
            (torch.zeros(1, 2, 5, 8), torch.arange(1., 6.).view(1, 1, 5, 1).expand(1, 2, 5, 8)),
            (torch.zeros(1, 2, 2, 8), torch.full((1, 2, 2, 8), 99.)),
        ]
        workspace = PackedAttentionWorkspace('npu_fused_varlen')
        runtime = Mock()
        with patch('src.attention_backend.device_type', return_value='npu'), \
                patch('src.attention_backend.accelerator_runtime', return_value=runtime), \
                patch('src.attention_backend._npu_kernel', side_effect=fused) as kernel, \
                patch.object(torch.Tensor, 'record_stream'):
            workspace.prepare([(0, 2, 3), (2, 3, 1)], device='cpu', dtype=query.dtype,
                              query_heads=4, kv_heads=2, head_dim=8)
            output = workspace.attend(query, caches, scale=8 ** -0.5)
            workspace.record_consumed()
        torch.testing.assert_close(output, torch.tensor([2.5, 3., 99.])[:, None].expand(3, 32))
        kernel.assert_called_once()
        self.assertEqual(kernel.call_args.args[0].data_ptr(), packed_query.data_ptr())
        runtime.Event.return_value.record.assert_called_once_with(runtime.current_stream.return_value)
        self.assertEqual(workspace.snapshot()['kv_pack_bytes'], 2 * 7 * 2 * 8 * 4)
        self.assertIsNone(workspace.cu_q)
        self.assertIsNone(workspace.q)

    def test_fresh_prefill_reuses_projected_kv(self):
        from src.attention_backend import PackedAttentionWorkspace

        packed_query = torch.zeros(5, 4, 8)
        key = torch.rand(5, 2, 8)
        value = torch.rand_like(key)
        caches = [(key[start:end].transpose(0, 1).unsqueeze(0),
                   value[start:end].transpose(0, 1).unsqueeze(0)) for start, end in [(0, 2), (2, 5)]]
        workspace = PackedAttentionWorkspace('npu_fused_varlen')
        with patch('src.attention_backend.device_type', return_value='npu'), \
                patch('src.attention_backend.accelerator_runtime', return_value=Mock()), \
                patch('src.attention_backend._npu_kernel', return_value=(packed_query, None)) as kernel, \
                patch.object(torch.Tensor, 'record_stream'):
            workspace.prepare([(0, 2, 0), (2, 5, 0)], device='cpu', dtype=key.dtype,
                              query_heads=4, kv_heads=2, head_dim=8)
            workspace.attend(packed_query.transpose(0, 1).unsqueeze(0), caches,
                             scale=8 ** -0.5, fresh_kv=(key, value))

        self.assertEqual(kernel.call_args.kwargs['actual_seq_lengths_kv'], (2, 5))
        self.assertIs(kernel.call_args.args[1], key)
        self.assertIs(kernel.call_args.args[2], value)
        self.assertEqual(workspace.snapshot()['kv_pack_bytes'], 0)
        self.assertIsNone(workspace.k)

    def test_preflight_rejects_incorrect_causal_output(self):
        from src.attention_backend import PackedAttentionWorkspace, probe_npu_fused_attention

        with patch.object(PackedAttentionWorkspace, 'prepare'), \
                patch.object(PackedAttentionWorkspace, 'attend', return_value=torch.zeros(3, 32)):
            with self.assertRaisesRegex(AssertionError, 'cached causal preflight'):
                probe_npu_fused_attention(device='cpu', dtype=torch.float16, query_heads=4, kv_heads=2, head_dim=8)

    def test_fused_backend_validates_device_dtype_and_operator(self):
        from src.attention_backend import require_attention_backend

        with self.assertRaisesRegex(ValueError, 'Ascend NPU'):
            require_attention_backend('npu_fused_varlen', device='cpu', dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, 'FP16 or BF16'):
            require_attention_backend('npu_fused_varlen', device='npu:0', dtype=torch.float32)
        with patch('src.attention_backend.importlib.import_module', return_value=SimpleNamespace()):
            with self.assertRaisesRegex(RuntimeError, 'npu_fused_infer_attention_score'):
                require_attention_backend('npu_fused_varlen', device='npu:0', dtype=torch.float16)


class NPURuntimeTests(unittest.TestCase):
    def test_tp_events_order_both_directions_without_host_wait(self):
        from src.npu_tensor_parallel import NpuQwen3TensorParallel

        model = NpuQwen3TensorParallel.__new__(NpuQwen3TensorParallel)
        model.transfer_mode = "event"
        devices = (torch.device("cuda:0"), torch.device("cuda:1"))
        streams = {d: Mock() for d in devices}
        model.runtime = Mock()
        model.runtime.current_stream.side_effect = streams.__getitem__
        events = [Mock(), Mock()]
        model.runtime.Event.side_effect = events
        for i, device in enumerate(devices):
            other = devices[1 - i]
            source = Mock(device=device)
            dest = Mock(device=other)
            source.to.return_value = dest
            self.assertIs(model.transfer(source, device), source)
            source.to.assert_not_called()
            trace = Mock()
            trace.attach_mock(source.to, "copy")
            trace.attach_mock(events[i].record, "record")
            trace.attach_mock(streams[other].wait_event, "wait")
            self.assertIs(model.transfer(source, other), dest)
            self.assertEqual([c[0] for c in trace.method_calls], ["copy", "record", "wait"])
            source.to.assert_called_once_with(other, non_blocking=True)
            events[i].record.assert_called_once_with(streams[device])
            streams[other].wait_event.assert_called_once_with(events[i])
            source.record_stream.assert_called_once_with(streams[device])
            dest.record_stream.assert_called_once_with(streams[other])
            events[i].synchronize.assert_not_called()
        for stream in streams.values():
            stream.synchronize.assert_not_called()


    def test_tp2_dispatch_order_and_cached_qwen3_parity(self):
        from copy import deepcopy
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from src.kvcache_batching import KVCacheModel_batching
        from src.kvcache_varlen import varlen_generate
        from src.npu_tensor_parallel import NpuQwen3TensorParallel

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = Qwen3ForCausalLM(Qwen3Config(
                num_hidden_layers=2, hidden_size=64, head_dim=16, num_attention_heads=4,
                num_key_value_heads=2, intermediate_size=128, vocab_size=128)).eval()
        # CPU devices simulate both shards. Observe the dispatch order, not timing.
        tp = NpuQwen3TensorParallel(deepcopy(model), ["cpu", "cpu"])
        trace = []
        transfer = tp.transfer

        def record_transfer(tensor, device):
            trace.append("copy")
            return transfer(tensor, device)

        tp.transfer = record_transfer
        for layer in tp.model.layers:
            for rank, shard in enumerate(layer.shards):
                for label, module in (("q", shard.self_attn.q_proj), ("out", shard.self_attn.o_proj),
                                      ("mlp", shard.mlp.gate_proj)):
                    module.register_forward_pre_hook(
                        lambda mod, args, name=f"{label}{rank}": trace.append(name))
        managers = [KVCacheModel_batching(m) for m in (model, tp)]
        for manager in managers:
            manager.vocab_size = 128
        for step, rows in enumerate(([[1, 2, 3], [4, 5]], [[6], [7, 8]], [[9], [10]])):
            trace.clear()
            for manager in managers:
                if step == 2:
                    for pid in (0, 1):
                        manager.rollback(pid, 3)
                varlen_generate(manager, manager._model, [torch.tensor(row) for row in rows],
                                [0, 1], None, is_prefill=step == 0, sample_next=False)
            layer_trace = ["copy", "copy", "q0", "q1", "out0", "out1", "copy",
                           "copy", "copy", "mlp0", "mlp1", "copy"]
            self.assertEqual(trace[-2 * len(layer_trace):], layer_trace * 2)
            for pid in (0, 1):
                torch.testing.assert_close(managers[0]._prob_history[pid], managers[1]._prob_history[pid],
                                           atol=1e-7, rtol=1e-5)
                self.assertEqual(managers[0].cached_length(pid), managers[1].cached_length(pid))

    def test_probe_uses_explicit_primary_when_current_is_peer(self):
        from src.runtime import check_npu_kv_transport

        runtime = Mock()
        runtime.current_device.return_value = 1
        runtime.Stream.side_effect = RuntimeError("stop before device allocation")
        # Use registered device names so this test runs without torch_npu.
        with patch("src.runtime.accelerator_runtime", return_value=runtime):
            with self.assertRaisesRegex(RuntimeError, "shard=cuda:1 primary=cuda:0"):
                check_npu_kv_transport("cuda:1", primary_device="cuda:0")
        runtime.Stream.assert_called_once_with(device=torch.device("cuda:0"))
        self.assertEqual([c.args[0] for c in runtime.set_device.call_args_list],
                         [torch.device("cuda:0"), 1])

    def test_peer_host_dma_uses_primary_and_joins_peer(self):
        from contextlib import nullcontext
        from src.cache_devices import kv_copy_group, kv_copy_stream

        primary = Mock()
        peer = Mock()
        # No torch_npu registration is required for this routing test.
        primary.device = SimpleNamespace(type="npu", index=0)
        peer.device = SimpleNamespace(type="npu", index=1)
        runtime = Mock()
        runtime.current_stream.return_value = peer
        runtime.stream.side_effect = lambda stream: nullcontext()
        shard = Mock(device=peer.device)
        host = Mock(device=torch.device("cpu"))
        staging = Mock(device=primary.device)
        self.assertIs(kv_copy_stream(runtime, primary, {}, peer.device), primary)
        with patch("src.cache_devices.torch.empty", return_value=staging) as allocate:
            with kv_copy_group(runtime, primary, {}, sharded=True) as copy:
                copy(shard, host)
                copy(host, shard)
        self.assertEqual(allocate.call_count, 2)
        for call in allocate.call_args_list:
            self.assertEqual(call.kwargs["device"], primary.device)
        host.copy_.assert_called_once_with(staging, non_blocking=True)
        shard.copy_.assert_called_once_with(staging, non_blocking=True)
        self.assertEqual([c.args[0] for c in staging.copy_.call_args_list], [shard, host])
        self.assertEqual(primary.wait_event.call_count, 2)
        self.assertEqual(peer.wait_event.call_count, 2)
        runtime.Stream.assert_not_called()
        for call in runtime.stream.call_args_list:
            self.assertIs(call.args[0], primary)

    def test_cpu_never_loads_accelerator_and_npu_dispatches_explicitly(self):
        backend = Mock()
        with patch("src.runtime.importlib.import_module") as load, patch.object(torch, "npu", backend, create=True):
            synchronize("cpu")
            self.assertFalse(set_thread_device("cpu"))
            load.assert_not_called()
            synchronize("npu:1")
            set_thread_device("npu:1")
            backend.synchronize.assert_called_once_with("npu:1")
            backend.set_device.assert_called_once_with("npu:1")
            backend.OutOfMemoryError = torch.OutOfMemoryError
            self.assertTrue(is_device_oom(RuntimeError("NPU out of memory"), "npu:1"))

    def test_hbm_and_power_share_one_snapshot_across_logical_ranks(self):
        from scripts.monitor_gpu_power import _query_npu
        table = """| 5  910B3 | OK | 102.0 47 0 / 0 |
| 0 | 0000:02:00.0 | 15 0 / 0 3427 / 65536 |
| 6  910B3 | OK | 93.5 44 0 / 0 |
| 0 | 0000:41:00.0 | 12 0 / 0 33426/65536 |"""
        with patch("scripts.monitor_gpu_power.subprocess.run", return_value=SimpleNamespace(stdout=table)) as query:
            rows, errors, _ = _query_npu("npu-smi", 3, {0: (5, 0), 1: (6, 0)})
        self.assertFalse(errors)
        self.assertEqual(query.call_count, 1)
        self.assertEqual([(r.index, r.power_w, r.utilization_pct, r.memory_used_mib) for r in rows],
                         [(0, 102, 15, 3427), (1, 93.5, 12, 33426)])
        self.assertEqual(rows[0].wall_time, rows[1].wall_time)

    def test_visibility_and_chip_mapping(self):
        self.assertEqual(resolve_npu_indices("npu:1", env={"ASCEND_RT_VISIBLE_DEVICES": "3,7"}), (7,))
        self.assertEqual(resolve_nvml_gpu_indices("npu:0"), ())
        mapping = "NPU ID  Chip ID  Chip Logic ID  Chip Name\n2 0 6 Ascend\n2 1 7 Ascend\n"
        with patch("src.gpu_device_mapping.subprocess.run", return_value=SimpleNamespace(stdout=mapping)):
            self.assertEqual(npu_smi_chip_map(), {6: (2, 0), 7: (2, 1)})
        with patch("src.gpu_energy.subprocess.run", return_value=SimpleNamespace(stdout="Aicore Usage Rate(%) : 81\n")) as run:
            self.assertEqual(read_npu_metric(2, 1, "usages"), 81)
            self.assertEqual(run.call_args.args[0], ["npu-smi", "info", "-t", "usages", "-i", "2", "-c", "1"])

    def test_npu_tp_uses_npu_runtime_without_cuda_probe(self):
        arguments = SimpleNamespace(target_device="npu:0", target_tp_size=2, target_tp_gpus="0,1")
        backend = Mock()
        backend.is_available.return_value = True
        backend.device_count.return_value = 2
        with patch.object(torch.cuda, "is_available", side_effect=AssertionError("CUDA queried")), patch(
                "src.tp_runtime.accelerator_runtime", return_value=backend):
            self.assertEqual(configured_tp(arguments), (2, [0, 1]))
            backend.device_count.return_value = 1
            with self.assertRaisesRegex(RuntimeError, "outside the visible NPU device set"):
                configured_tp(arguments)

    def test_npu_tp_defaults_to_hccl_and_maps_both_ranks(self):
        with patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "5,7"}, clear=True):
            self.assertTrue(uses_process_tp(2, "npu:0"))
            self.assertFalse(uses_process_tp(1, "npu:0"))
            self.assertEqual(target_npu_indices("npu:0", gpus=[0, 1]), [5, 7])
            for mode in ("event", "sync"):
                os.environ["FASTSD_NPU_TP_TRANSFER"] = mode
                self.assertFalse(uses_process_tp(2, "npu:0"))
                self.assertTrue(uses_process_tp(2, "cuda:0"))
            os.environ["FASTSD_NPU_TP_TRANSFER"] = "invalid"
            with self.assertRaises(ValueError):
                uses_process_tp(2, "npu:0")

    def test_npu_peer_loads_native_tp_plan_on_its_own_device(self):
        from src import engine

        worker = SimpleNamespace(args=SimpleNamespace(target_attention_backend="npu_fused_varlen"))
        attn = SimpleNamespace(head_dim=8, q_proj=torch.nn.Linear(32, 16), k_proj=torch.nn.Linear(32, 8))
        model = SimpleNamespace(device="npu:1", model=SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)]),
                                config=SimpleNamespace(num_attention_heads=4, num_key_value_heads=2))
        with (patch.dict(os.environ, FASTSD_NPU_TP_TRANSFER="hccl"),
              patch.object(engine, "configured_tp", return_value=(2, [0, 1])),
              patch.object(engine, "accelerator_runtime") as runtime,
              patch.object(engine, "init_process_group_if_needed", return_value=1) as init,
              patch.object(engine, "supports_varlen_model", return_value=True),
              patch.object(engine, "torch", device=str),
              patch.object(engine.AutoModelForCausalLM, "from_pretrained") as load,
              patch("src.cuda_tp_service.CudaTPService") as service):
            load.return_value.eval.return_value = model
            result = engine.Decoding._load_target_model_for_service(worker, "/mock-model", "npu:0")
            init.assert_called_once_with(2, [0, 1], device="npu:0")
            runtime.return_value.set_device.assert_not_called()
            self.assertEqual(load.call_args.kwargs["tp_plan"], "auto")
            self.assertNotIn("device_map", load.call_args.kwargs)
            service.assert_called_once_with(model)
            self.assertEqual(result._fastsd_cuda_tp_size, 2)

    def test_hccl_runtime_binds_local_rank_and_checks_world_size(self):
        backend = Mock()
        distributed = Mock()
        distributed.is_initialized.return_value = False
        distributed.get_backend.return_value = "hccl"
        distributed.get_world_size.return_value = 2
        distributed.get_rank.return_value = 1
        launcher = dict(MASTER_ADDR="127.0.0.1", MASTER_PORT="29500", RANK="1", LOCAL_RANK="1", WORLD_SIZE="2")
        with patch.dict(os.environ, launcher), patch.object(torch, "distributed", distributed), patch(
                "src.tp_runtime.accelerator_runtime", return_value=backend):
            self.assertEqual(init_process_group_if_needed(2, [0, 1], device="npu:0"), 1)
            backend.set_device.assert_called_once_with(1)
            self.assertEqual(distributed.init_process_group.call_args.kwargs["backend"], "hccl")

    def test_power_window_limits_integration_and_excludes_missing_readings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            scheduler, samples, output = (path / name for name in ("scheduler.json", "samples.csv", "energy.json"))
            scheduler.write_text(json.dumps({"fastsd_scheduler": {
                "campaign_start_monotonic_s": 10.5, "campaign_end_monotonic_s": 14.5,
            }}), encoding="utf-8")
            with samples.open("w", encoding="utf-8") as stream:
                stream.write("# interval_ms=1000\n")
                writer = csv.writer(stream)
                for timestamp, power, util in [(10, 50, 10), (11, 150, 80), (12, 150, 90),
                                               (13, None, None), (14, 50, 70), (15, 50, 20)]:
                    writer.writerow(["", timestamp, 0, 7, "npu", power, util, "", "", ""])
            write_npu_campaign_energy(samples, scheduler, output)
            energy = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(energy["system_energy_j"], 237.5)
            self.assertEqual(energy["system_sampled_duration_s"], 2.0)
            self.assertEqual(energy["sampled_gpu_indices"], [7])
            self.assertEqual(energy["gpu_util_avg"], 80.0)

            scheduler.write_text('{"fastsd_scheduler":{"metrics_status":"partial"}}', encoding="utf-8")
            write_npu_campaign_energy(samples, scheduler, output)
            energy = json.loads(output.read_text(encoding="utf-8"))
            self.assertIsNone(energy["system_energy_j"])
            self.assertEqual(energy["measurement_status"], "unavailable_npu")

    def test_worker_startup_error_persists_partial_metrics(self):
        from cloud import cloud_service
        from src.engine import Decoding

        with tempfile.TemporaryDirectory() as directory:
            arguments = SimpleNamespace(exp_name=directory, target_device="npu:0")
            worker = SimpleNamespace(args=arguments, last_generation_metrics={}, color_print=Mock(),
                                     load_tokenizer=Mock(side_effect=RuntimeError("load failed")))
            worker._service_target_device = lambda: arguments.target_device
            worker.persist_target_metrics = Decoding.persist_target_metrics.__get__(worker)
            with patch.object(cloud_service, "CloudTargetWorker", return_value=worker), patch.object(
                    cloud_service.signal, "signal"), patch.dict(os.environ, FASTSD_TARGET_MODE="speculative"):
                with self.assertRaisesRegex(RuntimeError, "load failed"):
                    cloud_service._worker_entry(arguments, None, None)
            payload = json.loads((Path(directory) / "scheduler_metrics.json").read_text(encoding="utf-8"))
            scheduler = payload["fastsd_scheduler"]
            self.assertEqual(scheduler["metrics_status"], "partial")
            self.assertEqual(scheduler["target_backend"], "npu")
            self.assertIn("load failed", scheduler["worker_error"])

    def test_worker_signal_preserves_checkpoint_counters_and_marks_partial(self):
        from cloud import cloud_service

        with tempfile.TemporaryDirectory() as directory:
            metrics = Path(directory) / "scheduler_metrics.json"
            metrics.write_text(json.dumps({"fastsd_scheduler": {"metrics_status": "running",
                                                                  "target_backend": "npu", "cache_sessions": 12}}))
            with patch.object(cloud_service, "_metrics_dir", directory), patch.object(
                    cloud_service, "worker_proc", SimpleNamespace(exitcode=-9, pid=123, is_alive=lambda: False)):
                cloud_service.health()
            scheduler = json.loads(metrics.read_text())["fastsd_scheduler"]
            self.assertEqual(scheduler["metrics_status"], "partial")
            self.assertEqual(scheduler["worker_exitcode"], -9)
            self.assertEqual(scheduler["cache_sessions"], 12)


@unittest.skipUnless(os.environ.get("FASTSD_TEST_NPU") == "1", "requires Ascend NPU")
class NPUHardwareTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("WORLD_SIZE") == "2", "requires two torchrun ranks")
    def test_hccl_all_reduce(self):
        rank = init_process_group_if_needed(2, [0, 1], device="npu:0")
        try:
            value = torch.full((1,), rank + 1, device=f"npu:{rank}", dtype=torch.float32)
            torch.distributed.all_reduce(value)
            self.assertEqual(value.item(), 3.0)
        finally:
            torch.distributed.destroy_process_group()

    @unittest.skipUnless(os.environ.get("TARGET_TP_SIZE") == "2", "requires two visible NPUs")
    def test_tp2_event_roundtrips(self):
        from src.npu_tensor_parallel import NpuQwen3TensorParallel

        model = NpuQwen3TensorParallel.__new__(NpuQwen3TensorParallel)
        model.runtime = accelerator_runtime("npu:0")
        model.tp_devices = (torch.device("npu:0"), torch.device("npu:1"))
        model.device = model.tp_devices[0]
        model.runtime.set_device(model.device)
        for mode in ("sync", "event"):
            model.transfer_mode = mode
            model.probe()
            # Check repeated copies and reductions with BF16 activation sizes.
            reference = torch.arange(8192, dtype=torch.float32).remainder(13).bfloat16()
            for tokens in (1, 32, 128):
                expected = reference.expand(tokens, -1).contiguous()
                actual = expected.to(model.device)
                for _ in range(32):
                    peer = model.transfer(actual, model.tp_devices[1])
                    actual = model.reduce([actual + 1, peer + 1]) * 0.5
                torch.testing.assert_close(actual.cpu(), expected + 32, rtol=0, atol=0)

    def test_valid_kv_demand_restore_and_h1_roundtrip(self):
        self._roundtrip(())

    @unittest.skipUnless(os.environ.get("TARGET_TP_SIZE") == "2", "requires two visible NPUs")
    def test_tp2_kv_demand_restore_and_h1_roundtrip(self):
        accelerator_runtime("npu:0").set_device("npu:0")
        for enabled in (True, False):
            with self.subTest(async_transfer=enabled):
                self._roundtrip((torch.device("npu:0"), torch.device("npu:1")), enabled)

    def _roundtrip(self, devices, enabled=True):
        from src.cache_protocol import CacheSnapshot
        from src.cache_transfer import CacheTransferManager
        from src.cache_views import dynamic_cache_from_views
        from src.minimal_prefetch import CudaH1Copy
        from src.runtime import check_npu_kv_transport

        device = "npu:0"
        backend = accelerator_runtime(device)
        backend.set_device(device)
        check_npu_kv_transport(device)
        if devices:
            check_npu_kv_transport(devices[1], primary_device=devices[0])
        transfers = CacheTransferManager(device, enabled=enabled)
        stream = backend.Stream(device=device)
        driver = CudaH1Copy(device, devices=devices)
        try:
            with backend.stream(stream):
                storage = torch.arange(128, device=device, dtype=torch.float32).reshape(1, 2, 16, 4)
                valid = storage[:, :, :7, :]
                pairs = [(valid, valid + 1)]
                if devices:
                    peer = (storage + 10).to(devices[1])[:, :, :7, :]
                    pairs.append((peer, (valid + 11).to(devices[1])))
                cache = dynamic_cache_from_views(pairs, devices=devices)
                transfers.mark_computed(cache, producer_stream=stream)
                offload = transfers.submit_d2h(cache)
                if enabled:
                    offload.copy_done.synchronize()
                demand = transfers.submit_h2d(offload.destination_cache)
                lease = transfers.bind_to_consumer(demand, compute_stream=stream)
                torch.testing.assert_close(lease.cache.to_legacy_cache()[0][0], valid)
                if devices:
                    key = lease.cache.to_legacy_cache()[1][0]
                    self.assertEqual(key.device, devices[1])
                    torch.testing.assert_close(key.to(device), valid + 10)
                self.assertGreaterEqual(lease.io_stall_ms(wait=True), 0.0)
                transfers.release_consumer(lease, compute_stream=stream)
                if not enabled:
                    self.assertEqual(transfers.metrics["d2h_bytes"], offload.bytes_reserved)
                    self.assertEqual(transfers.metrics["h2d_bytes"], demand.bytes_reserved)
                    transfers.retire(offload)
                    return
                cpu_cache = offload.destination_cache
                size = driver.describe(cpu_cache)
                self.assertEqual(size, len(pairs) * 2 * valid.numel() * valid.element_size())
                ticket = driver.allocate("session", CacheSnapshot.capture(cpu_cache), size, 0.0)
                driver.submit(ticket)
                driver.finish(ticket)
                self.assertTrue(driver.ready(ticket))
                restored = driver.consume(ticket, stream)
                torch.testing.assert_close(restored.to_legacy_cache()[0][1], valid + 1)
                if devices:
                    value = restored.to_legacy_cache()[1][1]
                    self.assertEqual(value.device, devices[1])
                    torch.testing.assert_close(value.to(device), valid + 11)
                    self.assertEqual(ticket.submitted_bytes, size)
                    self.assertEqual(transfers.metrics["d2h_bytes"], size)
                    self.assertEqual(transfers.metrics["h2d_bytes"], size)
                driver.release(ticket)
                transfers.retire(offload)
            self.assertEqual(offload.bytes_reserved, size)
            self.assertEqual(demand.bytes_reserved, size)
        finally:
            stream.synchronize()
            transfers.close()

    def test_qwen3_varlen_sdpa_matches_dense_for_cached_continuation(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from src.kvcache_batching import KVCacheModel_batching
        from src.kvcache_varlen import varlen_generate

        device = "npu:0"
        accelerator_runtime(device).set_device(device)
        config = Qwen3Config(vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=16)
        config._attn_implementation = "sdpa"
        torch.manual_seed(7)
        model = Qwen3ForCausalLM(config).to(device=device, dtype=torch.bfloat16).eval()
        caches = KVCacheModel_batching(model, temperature=1.0, top_k=0, top_p=1.0)
        caches.vocab_size = config.vocab_size
        caches.bounded_probabilities = True
        sequences = [torch.tensor([entry], device=device) for entry in ([5, 8, 13, 21, 34], [1, 3, 9, 27])]
        split = [3, 2]
        pids = ["first", "second"]
        with torch.inference_mode():
            varlen_generate(caches, model, [seq[:, :size] for seq, size in zip(sequences, split)], pids, 0,
                            is_prefill=True, sample_next=False)
            varlen_generate(caches, model, [seq[:, size:] for seq, size in zip(sequences, split)], pids, 0,
                            sample_next=False)
            for seq, pid, size in zip(sequences, pids, split):
                expected = model(seq).logits[:, size - 1:].float().softmax(-1)
                actual = caches.probability_rows(pid, size - 1, seq.shape[-1])
                torch.testing.assert_close(actual.float().cpu(), expected.cpu(), atol=3e-3, rtol=6e-2)

    def test_fused_qwen3_matches_sdpa_after_chunked_prefill_and_verify_rollback(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from src.attention_backend import probe_npu_fused_attention, require_attention_backend
        from src.kvcache_batching import KVCacheModel_batching
        from src.kvcache_varlen import varlen_generate

        device = 'npu:0'
        accelerator_runtime(device).set_device(device)
        config = Qwen3Config(vocab_size=64, hidden_size=128, intermediate_size=256, num_hidden_layers=1,
                             num_attention_heads=32, num_key_value_heads=8, head_dim=128)
        torch.manual_seed(37)
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype), torch.inference_mode():
                require_attention_backend('npu_fused_varlen', device=device, dtype=dtype)
                probe_npu_fused_attention(device=device, dtype=dtype, query_heads=32, kv_heads=8, head_dim=128)
                model = Qwen3ForCausalLM(config).to(device=device, dtype=dtype).eval()
                reference, fused = [KVCacheModel_batching(model, attention_backend=backend)
                                    for backend in ('sdpa_per_sequence', 'npu_fused_varlen')]
                for manager in (reference, fused):
                    manager.vocab_size = config.vocab_size
                pids = ['long', 'short']
                for step, lengths in enumerate(((7, 4), (5, 2), (8, 4), (4, 8))):
                    tokens = [torch.randint(0, config.vocab_size, (1, length)).to(device) for length in lengths]
                    for manager in (reference, fused):
                        varlen_generate(manager, model, tokens, pids, 0, is_prefill=step < 2, sample_next=False)
                    for pid in pids:
                        torch.testing.assert_close(fused._prob_history[pid].cpu(), reference._prob_history[pid].cpu(),
                                                   atol=4e-3, rtol=8e-2)
                    if step == 0:
                        self.assertEqual(fused._attention_workspace.snapshot()['kv_pack_bytes'], 0)
                    if step == 2:
                        for manager in (reference, fused):
                            manager.rollback('long', 14)
                            manager.rollback('short', 7)
                self.assertEqual(reference.attention_calls, 8)
                self.assertEqual(fused.attention_calls, 4)
                self.assertGreater(fused._attention_workspace.snapshot()['kv_pack_bytes'], 0)
