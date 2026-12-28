"""CPU contracts for persistent storage, rollback and explicit backends."""
import gc
from queue import Queue
from types import SimpleNamespace
import unittest
import weakref
from unittest import mock

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from src.attention_backend import require_attention_backend, validate_attention_backend
from src.cache_views import dynamic_cache_from_views, reusable_cache_buffers
from src.kvcache_batching import KVCacheModel_batching
from src.kvcache_varlen import varlen_generate
from src.paged_kv import PageCapacityError, PagedAdmissionBudget, PagedKVPool
from src.fastsd_scheduler import WorkItem, plan_iteration
from src.standard_sd_planner import plan_standard_sd


class ResidentCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        cls.model = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=97, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, max_position_embeddings=512, attention_dropout=0.0,
        )).eval()

    def manager(self):
        manager = KVCacheModel_batching(self.model, temperature=0.7, top_p=1)
        manager.vocab_size = 97
        return manager

    def forward(self, manager, ids, pid='a'):
        return varlen_generate(manager, self.model, [torch.tensor([ids])], [pid], 0,
                               sample_next=False)[0]

    def test_paged_continuation_rollback_and_host_roundtrip(self):
        paged, dense = self.manager(), self.manager()
        paged.attention_backend = 'npu_fused_paged'
        paged._attention_backend_checked = True
        pool = PagedKVPool(layers=2, devices=(torch.device('cpu'),), heads=2, head_dim=16,
                           dtype=torch.float32, budget_bytes=64 * 1024, block_tokens=4)
        paged.paged_pool = pool

        def reference_kernel(q, k, v, *, block_table, block_size, actual_seq_lengths,
                             actual_seq_lengths_kv, num_heads, num_key_value_heads, scale, **_):
            result = []
            start = 0
            for blocks, end, length in zip(block_table, actual_seq_lengths, actual_seq_lengths_kv):
                count = pool.block_count(length)
                def dense_kv(tensor):
                    return (tensor[blocks[:count].long()].reshape(-1, num_key_value_heads, q.shape[-1])
                            [:length].transpose(0, 1).repeat_interleave(num_heads // num_key_value_heads, 0))
                mask = torch.arange(length)[None, :] <= torch.arange(length - (end - start), length)[:, None]
                out = torch.nn.functional.scaled_dot_product_attention(
                    q[start:end].transpose(0, 1), dense_kv(k), dense_kv(v), attn_mask=mask, scale=scale)
                result.append(out.transpose(0, 1))
                start = end
            return torch.cat(result), None

        with mock.patch('src.attention_backend._npu_kernel', reference_kernel):
            for manager in (paged, dense):
                self.forward(manager, [2, 3, 4, 5, 6, 7, 8, 9, 10])
                manager.rollback('a', 5)
            cache = paged._past_key_values.pop('a')
            host = cache.host_copy([(k.clone(), v.clone()) for k, v in cache.transfer_views()])
            del cache
            self.assertEqual(pool.available_bytes(), pool.capacity * pool.block_bytes)
            restored = pool.create(host.get_seq_length())
            self.assertEqual(len(restored.blocks), 2)
            self.assertEqual(sum(k.shape[0] for k, _ in host.transfer_views()), 5 * 2)
            for sources, targets in zip(host.transfer_views(), restored.transfer_views(), strict=True):
                for src, dst in zip(sources, targets, strict=True):
                    dst.copy_(src)
            paged._past_key_values['a'] = restored
            inputs = [torch.tensor([[20, 21, 22, 23]]), torch.tensor([[42, 43]])]
            for manager in (paged, dense):
                varlen_generate(manager, self.model, inputs, ['a', 'b'], 0, sample_next=False)
            for pid in ('a', 'b'):
                torch.testing.assert_close(paged._prob_history[pid], dense._prob_history[pid], atol=1e-6, rtol=1e-5)

    def test_planners_include_cached_prefix_in_paged_admission(self):
        pool = PagedKVPool(layers=1, devices=(torch.device('cpu'),), heads=1, head_dim=4,
                           dtype=torch.float32, budget_bytes=384, block_tokens=4)
        rows = [WorkItem(str(i), i, 'verify', 'short', total_tokens=2, base_prefix_len=5,
                         request={'task_type': 'verify', 'proc_id': i, 'W_i': 0})
                for i in range(2)]
        ro = plan_iteration({'verify': {'short': rows}}, token_budget=32, max_num_seqs=4,
                            admit_kv=PagedAdmissionBudget(pool).admit)
        baseline = plan_standard_sd(rows, batch_size=4, token_budget=32,
                                    admit_kv=PagedAdmissionBudget(pool).admit)
        self.assertEqual(len(ro.verify_slices), 1)
        self.assertEqual(ro.seal_reason, "kv_page_budget")
        self.assertEqual(len(baseline.verify_slices), 1)

    def test_paged_reservation_and_event_fence(self):
        pool = PagedKVPool(layers=1, devices=(torch.device('cpu'),), heads=1, head_dim=4,
                           dtype=torch.float32, budget_bytes=64, block_tokens=2)
        pool.protect_demand(pool.block_bytes)
        with self.assertRaises(PageCapacityError):
            pool.create(2, speculative=True)
        cache = pool.create(2)
        event = mock.Mock()
        event.query.return_value = False
        cache.events = (event,)
        cache.crop(0)
        self.assertEqual(pool.available_bytes(), 0)
        event.query.return_value = True
        self.assertEqual(pool.available_bytes(), pool.block_bytes)

    def test_capacity_reuse_and_128_token_growth(self):
        m = self.manager()
        ids = [x % 96 for x in range(127)]
        self.forward(m, ids)
        cache = m._past_key_values['a']
        buffers = reusable_cache_buffers(cache)
        ptrs = [k.data_ptr() for k, v in buffers]
        prefix = [k.clone() for k, v in cache.to_legacy_cache()]
        self.assertTrue(all(k.shape[-2] == 128 for k, v in buffers))
        self.forward(m, [23])
        self.assertEqual(ptrs, [k.data_ptr() for k, v in reusable_cache_buffers(m._past_key_values['a'])])
        self.forward(m, [24])
        grown = m._past_key_values['a']
        self.assertEqual(grown.get_seq_length(), 129)
        self.assertTrue(all(k.shape[-2] == 256 for k, v in reusable_cache_buffers(grown)))
        self.assertTrue(all(k.data_ptr() != p for (k, v), p in zip(reusable_cache_buffers(grown), ptrs)))
        for expected, (key, value) in zip(prefix, grown.to_legacy_cache()):
            torch.testing.assert_close(expected, key[..., :127, :], atol=0, rtol=0)

    def test_rollback_overwrites_rejected_tokens_without_reading_capacity(self):
        m, reference = self.manager(), self.manager()
        prefix = [1, 7, 11, 19, 27, 31]
        self.forward(m, prefix + [80, 81, 82, 83, 84, 85, 86, 87])
        ptrs = [k.data_ptr() for k, v in reusable_cache_buffers(m._past_key_values['a'])]
        m.rollback('a', len(prefix))
        for key, value in reusable_cache_buffers(m._past_key_values['a']):
            key[..., len(prefix):, :] = float('nan')
            value[..., len(prefix):, :] = float('nan')
        actual = self.forward(m, [3, 4, 5, 6])
        expected = self.forward(reference, prefix + [3, 4, 5, 6])
        self.assertEqual(actual[-1].item(), expected[-1].item())
        torch.testing.assert_close(m._prob_history['a'][:, -4:], reference._prob_history['a'][:, -4:],
                                   atol=1e-5, rtol=1e-5)
        self.assertEqual(ptrs, [k.data_ptr() for k, v in reusable_cache_buffers(m._past_key_values['a'])])
        self.assertEqual(m._past_key_values['a'].get_seq_length(), 10)

    def test_chunked_prefill_and_multi_request_isolation(self):
        a, b = [1, 2, 3, 7, 9], [83, 70, 42]
        m, ref = self.manager(), self.manager()
        varlen_generate(m, self.model, [torch.tensor([a[:2]]), torch.tensor([b])], ['a', 'b'], 0,
                        sample_next=False)
        actual = self.forward(m, a[2:])
        expected = self.forward(ref, a)
        self.assertEqual(actual[-1].item(), expected[-1].item())
        torch.testing.assert_close(m._prob_history['a'][:, -3:], ref._prob_history['a'][:, -3:],
                                   atol=1e-5, rtol=1e-5)
        self.assertEqual(m._past_key_values['b'].get_seq_length(), len(b))

    def test_ar_fifo_keeps_earlier_request_first_with_one_token_budget(self):
        from src.engine import Decoding
        tokenizer = mock.Mock(eos_token_id=None)
        tokenizer.return_value = {"input_ids": torch.tensor([[1]])}
        ingress, replies = Queue(), {}
        for key in ("decode", "waiting"):
            replies[key] = Queue()
            ingress.put(dict(response_key=key, prompt=key, max_tokens=5 if key == "decode" else 1))
        ingress.put(None)
        worker = mock.Mock(last_generation_metrics={}, args=SimpleNamespace(
            target_model="tiny", target_device="cpu", target_tp_size=1, target_tp_gpus="0",
            target_attention_backend="sdpa_per_sequence", max_tokens=5, batch_size=2,
            token_budget=1, prefill_chunk_quantum=1, kv_residency_budget_mb=0))
        worker._load_target_model_for_service.return_value = self.model
        worker._maybe_start_energy_service.return_value = None
        worker._start_energy_campaign.return_value = False
        worker._cuda_tp = None
        with mock.patch("src.engine.varlen_generate", wraps=varlen_generate) as forward:
            Decoding.run_target_process_autoregressive(worker, tokenizer, ingress, replies)
        self.assertEqual([list(c.args[3]) for c in forward.call_args_list],
                         [["decode"]] * 5 + [["waiting"]])
        self.assertEqual(worker.last_generation_metrics["fastsd_scheduler"]["ar_scheduler"], "fifo_continuous_batching")

    def test_native_ar_fifo_preserves_partial_prompt_before_decode_and_refills(self):
        from src.engine import Decoding

        prompts = {"long": [1, 2, 3, 4, 5, 6, 7, 8], "short": [10], "new": [11]}
        limits = {"long": 2, "short": 2, "new": 1}

        def request(key):
            return dict(response_key=key, task_id=key, prompt=key, max_tokens=limits[key], stream_tokens=True)

        class Tokenizer:
            eos_token_id = None

            def __call__(self, prompt, **options):
                return {"input_ids": torch.tensor(prompts[prompt])}

            def decode(self, ids, **options):
                return str(ids)

        ingress = Queue()
        ingress.put(request("long"))
        ingress.put(request("short"))
        responses = {key: Queue() for key in prompts}
        worker = SimpleNamespace(
            args=SimpleNamespace(target_model="tiny-qwen3", target_device="cpu", target_tp_size=1,
                                 target_tp_gpus="0", target_attention_backend="sdpa_per_sequence", max_tokens=2,
                                 temp=0, top_k=0, top_p=1, batch_size=2, token_budget=4,
                                 prefill_chunk_quantum=3, kv_residency_budget_mb=0),
            last_generation_metrics={}, color_print=mock.Mock(), persist_target_metrics=mock.Mock(),
            _maybe_start_energy_service=mock.Mock(return_value=None),
            _start_energy_campaign=mock.Mock(return_value=False), _stop_energy_campaign=mock.Mock(),
            _load_target_model_for_service=mock.Mock(return_value=self.model),
            _service_target_device=mock.Mock(return_value="cpu"),
        )
        calls = []
        managers = []

        def forward(manager, model, residuals, keys, *args, **kwargs):
            calls.append(list(zip(keys, [part.numel() for part in residuals])))
            managers.append(manager)
            self.assertLessEqual(sum(part.numel() for part in residuals), 4)
            if len(calls) == 2:
                ingress.put(request("new"))
                ingress.put(None)
            if len(calls) == 3:
                self.assertNotIn("short", manager._past_key_values)
            return varlen_generate(manager, model, residuals, keys, *args, **kwargs)

        with mock.patch.dict("os.environ", {"FASTSD_WINDOW_ROUND": "0"}), mock.patch("src.engine.varlen_generate", forward):
            Decoding.run_target_process_autoregressive(worker, Tokenizer(), ingress, responses)
        self.assertEqual(calls[:3], [[("long", 3), ("short", 1)],
                                     [("long", 3), ("short", 1)],
                                     [("long", 2), ("new", 1)]])
        self.assertEqual(worker.last_generation_metrics["fastsd_scheduler"]["ar_mixed_forwards"], 1)
        self.assertFalse(managers[-1]._past_key_values)
        self.assertFalse(managers[-1]._prob_history)
        for key, prompt in prompts.items():
            expected = []
            with torch.inference_mode():
                for _ in range(limits[key]):
                    logits = self.model(input_ids=torch.tensor([prompt + expected]), use_cache=False).logits
                    expected.append(int(logits[0, -1].argmax()))
            queue = responses[key]
            stream = [queue.get_nowait() for _ in expected]
            self.assertEqual([event["token_id"] for event in stream], expected)
            self.assertEqual(queue.get_nowait()["output_token_ids"], expected)
            self.assertTrue(queue.empty())

        # With one slot even a partial prefill retains ownership through decode.
        calls.clear()
        worker.args.batch_size = 1
        worker.args.temp, worker.args.top_p = 0.7, 0.8
        ingress.put(request("long"))
        ingress.put(request("short"))
        with mock.patch("src.engine.varlen_generate", forward):
            Decoding.run_target_process_autoregressive(worker, Tokenizer(), ingress, responses)
        self.assertEqual(calls, [[("long", 3)], [("long", 3)], [("long", 2)], [("long", 1)],
                                 [("short", 1)], [("short", 1)], [("new", 1)]])
        self.assertEqual(worker.last_generation_metrics["fastsd_scheduler"]["peak_cache_sessions"], 1)

    def test_reset_releases_storage_and_probability_state(self):
        m = self.manager()
        self.forward(m, [2, 3, 4])
        buffer_ref = weakref.ref(reusable_cache_buffers(m._past_key_values['a'])[0][0])
        m.reset('a')
        gc.collect()
        self.assertIsNone(buffer_ref())
        self.assertFalse(m._past_key_values)
        self.assertFalse(m._prob_history)
        self.assertFalse(m._prob_start)

    def test_transfer_copy_drops_old_buffer_references(self):
        m = self.manager()
        self.forward(m, [2, 3, 4])
        original = m._past_key_values['a']
        moved = dynamic_cache_from_views([(k.clone(), v.clone()) for k, v in original.to_legacy_cache()])
        self.assertFalse(hasattr(moved, '_fastsd_buffers'))
        # Simulate a stale cache-version attachment: reject it immediately.
        moved._fastsd_buffers = original._fastsd_buffers
        self.assertIsNone(reusable_cache_buffers(moved))
        self.assertFalse(hasattr(moved, '_fastsd_buffers'))


class BackendContractTests(unittest.TestCase):
    def test_legacy_default_and_invalid_values(self):
        self.assertEqual(KVCacheModel_batching(None).attention_backend, 'sdpa_per_sequence')
        self.assertEqual(require_attention_backend('sdpa_per_sequence')['flash_attn_version'], None)
        with self.assertRaises(ValueError):
            validate_attention_backend('auto')

    def test_missing_dependency_and_wrong_version_never_fallback(self):
        with mock.patch('src.attention_backend.importlib.import_module', side_effect=ImportError('missing')):
            with self.assertRaises(ImportError):
                require_attention_backend('flash_attn_varlen')
        module = mock.Mock(__version__='2.7.0')
        with mock.patch('src.attention_backend.importlib.import_module', return_value=module):
            with self.assertRaises(RuntimeError):
                require_attention_backend('flash_attn_varlen')


if __name__ == '__main__':
    unittest.main()
