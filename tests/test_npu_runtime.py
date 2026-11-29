import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from scripts.monitor_gpu_power import write_npu_campaign_energy
from src.gpu_device_mapping import npu_smi_chip_map, resolve_npu_indices, resolve_nvml_gpu_indices
from src.gpu_energy import read_npu_metric
from src.runtime import accelerator_runtime, is_device_oom, synchronize
from src.scheduler_runtime import set_thread_device
from src.tp_runtime import configured_tp, init_process_group_if_needed


class NPURuntimeTests(unittest.TestCase):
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

    def test_visibility_and_chip_mapping(self):
        self.assertEqual(resolve_npu_indices("npu:1", env={"ASCEND_RT_VISIBLE_DEVICES": "3,7"}), (7,))
        self.assertEqual(resolve_nvml_gpu_indices("npu:0"), ())
        mapping = "NPU ID  Chip ID  Chip Logic ID  Chip Name\n2 0 6 Ascend\n2 1 7 Ascend\n"
        with patch("src.gpu_device_mapping.subprocess.run", return_value=SimpleNamespace(stdout=mapping)):
            self.assertEqual(npu_smi_chip_map(), {6: (2, 0), 7: (2, 1)})
        with patch("src.gpu_energy.subprocess.run", return_value=SimpleNamespace(stdout="Aicore Usage Rate(%) : 81\n")) as run:
            self.assertEqual(read_npu_metric(2, 1, "usages"), 81)
            self.assertEqual(run.call_args.args[0], ["npu-smi", "info", "-t", "usages", "-i", "2", "-c", "1"])

    def test_npu_tp_request_fails_before_cuda_probe(self):
        arguments = SimpleNamespace(target_device="npu:0", target_tp_size=2, target_tp_gpus="0,1")
        with patch.object(torch.cuda, "is_available", side_effect=AssertionError("CUDA queried")):
            with self.assertRaisesRegex(ValueError, "HCCL"):
                configured_tp(arguments)

    def test_hccl_runtime_binds_local_rank_and_checks_world_size(self):
        backend = Mock()
        distributed = Mock()
        distributed.is_initialized.return_value = False
        distributed.get_backend.return_value = "hccl"
        distributed.get_world_size.return_value = 2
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

    def test_valid_kv_demand_restore_and_h1_roundtrip(self):
        from src.cache_protocol import CacheSnapshot
        from src.cache_transfer import CacheTransferManager
        from src.cache_views import dynamic_cache_from_views
        from src.minimal_prefetch import CudaH1Copy
        from src.runtime import check_npu_kv_transport

        device = "npu:0"
        backend = accelerator_runtime(device)
        backend.set_device(device)
        check_npu_kv_transport(device)
        transfers = CacheTransferManager(device)
        stream = backend.Stream(device=device)
        driver = CudaH1Copy(device)
        try:
            with backend.stream(stream):
                storage = torch.arange(128, device=device, dtype=torch.float32).reshape(1, 2, 16, 4)
                valid = storage[:, :, :7, :]
                cache = dynamic_cache_from_views([(valid, valid + 1)])
                transfers.mark_computed(cache, producer_stream=stream)
                offload = transfers.submit_d2h(cache)
                offload.copy_done.synchronize()
                demand = transfers.submit_h2d(offload.destination_cache)
                lease = transfers.bind_to_consumer(demand, compute_stream=stream)
                torch.testing.assert_close(lease.cache.to_legacy_cache()[0][0], valid)
                self.assertGreaterEqual(lease.io_stall_ms(wait=True), 0.0)
                transfers.release_consumer(lease, compute_stream=stream)
                cpu_cache = offload.destination_cache
                size = driver.describe(cpu_cache)
                self.assertEqual(size, 2 * valid.numel() * valid.element_size())
                ticket = driver.allocate("session", CacheSnapshot.capture(cpu_cache), size, 0.0)
                driver.submit(ticket)
                driver.finish(ticket)
                self.assertTrue(driver.ready(ticket))
                restored = driver.consume(ticket, stream)
                torch.testing.assert_close(restored.to_legacy_cache()[0][1], valid + 1)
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
