"""Run the production target with a seeded in-memory Llama, no weights download."""
from collections import defaultdict
from contextlib import ExitStack
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from cloud.cloud_service import CloudTargetWorker
from src import engine
from src.cache_residency import CPU_RESIDENT, ResidencyManager
from src.fastsd_scheduler import WorkItem, predict_next_plan
from src.minimal_prefetch import H1Prefetcher, H1Ticket
from src.prefetch_driven import revalidate_batch
from src.scheduler_runtime import CacheResidency
from src.util import parse_arguments


class LauncherIntegration(unittest.TestCase):
    def test_shared_plan_preserves_workload_sampling_and_instance_count(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            run_dir = Path(temp) / "run"
            workload = Path(temp) / "sample.jsonl"
            workload.write_text('{"sample_id":"1","prompt":"hello"}\n')
            config = Path(temp) / "config.json"
            config.write_text(json.dumps(dict(num_drafts=4, kv_residency_budget_mb=128, kv_residency_activation="eager",
                draft_top_k=64, kv_batch_mode="varlen", token_budget=512, temp=0.7, top_p=0.8, top_k=0)))
            common = [
                sys.executable, str(root / "scripts/run_specedge_scheduler.py"),
                "--role", "cloud", "--target-model", "target", "--draft-model", "draft",
                "--workload", str(workload), "--config", str(config), "--gamma", "16",
                "--run-dir", str(run_dir), "--instances", "128", "--target-device", "npu:0",
                "--print-only",
            ]
            plans = {}
            for method in ("fastsd", "fastsd_lru", "fastsd_noprefetch", "fastsd_lru_noprefetch", "fastsd_fifo"):
                plan = json.loads(subprocess.check_output([*common, "--method", method], text=True))
                plans[method] = plan
            self.assertFalse(run_dir.exists())
            inputs = set()
            for method, plan in plans.items():
                with patch.object(sys, "argv", ["test", *plan["argv"][3:]]):
                    args = parse_arguments()
                self.assertEqual((plan["instances"], args.num_drafts), (128, 128))
                self.assertEqual(args.gamma, 16)
                self.assertEqual(args.target_device, "npu:0")
                self.assertEqual((args.verify_method, args.temp, args.top_p, args.top_k), ("rejection", 0.7, 0.8, 0))
                self.assertEqual(args.kv_prefetch, not method.endswith("_noprefetch"))
                self.assertEqual(args.server_sched_mode, "fastsd")
                self.assertTrue(args.predicted_pool and args.validate_chain)
                self.assertEqual(args.scheduler_policy, "fifo" if method == "fastsd_fifo" else "legacy")
                self.assertEqual(plan["workload_sha256"], args.workload_hash)
                inputs.add((args.workload_hash, args.max_tokens, args.arrival_seed))
            for method in ("ar", "standard_sd", "specedge", "specedge_validate"):
                for role in ("cloud", "edge"):
                    plan = json.loads(subprocess.check_output(
                        [*common, "--method", method, "--role", role], text=True))
                    argv = plan["argv"][3:]
                    mode = "vanilla" if method == "ar" else "standard_sd" if method == "standard_sd" else "specedge"
                    self.assertEqual(argv[argv.index("--server_sched_mode") + 1], mode)
                    self.assertNotIn("--predicted_pool", argv)
                    self.assertEqual("--validate_chain" in argv, mode == "specedge")
                    self.assertIn("--no-kv_prefetch", argv)
                    if role == "cloud":
                        with patch.object(sys, "argv", ["test", *argv]):
                            self.assertEqual(parse_arguments().server_sched_mode, mode)
            self.assertEqual(len(inputs), 1)


class TargetIntegration(unittest.TestCase):
    def test_h1_budget_admits_long_kv_and_caps_total_reservations(self):
        mib = 1024 ** 2
        size = 875 * mib
        for override, expected_mib, expected_copies in ((64, 64, 0), (None, 1024, 1), (2048, 2048, 2)):
            with self.subTest(prefetch_mib=override), tempfile.TemporaryDirectory() as temp:
                argv = ["test", "--exp_name", temp]
                if override is not None:
                    argv.extend(("--kv_prefetch_mb", str(override)))
                with patch.object(sys, "argv", argv):
                    args = parse_arguments()
                self.assertEqual(args.kv_prefetch_mb, expected_mib)

                manager = ResidencyManager(budget_bytes=4096 * mib)
                caches = {pid: SimpleNamespace(get_seq_length=lambda: 1750) for pid in ("a", "b")}
                for pid in caches:
                    manager.note_created(pid, nbytes=size, valid_len=1750)
                    manager.force_state(pid, CPU_RESIDENT)
                driver = Mock()
                driver.describe.return_value = size
                driver.source_ready.return_value = True
                driver.free_bytes.return_value = 4096 * mib
                driver.allocate.side_effect = lambda pid, snapshot, nbytes, at: H1Ticket(
                    pid, snapshot, None, None, None, nbytes, at)
                metrics = {}
                prefetch = H1Prefetcher(residency=CacheResidency(), manager=manager, get_cache=caches.__getitem__,
                                        driver=driver, metrics=metrics, max_bytes=args.kv_prefetch_mb * mib)
                for pid in caches:
                    source, _ = prefetch.budget_source(pid)
                    prefetch.prepare(pid, wait_for_source=True, budget_source=source)
                self.assertEqual(metrics["prefetch_bytes"], expected_copies * size)
                self.assertEqual(metrics["prefetch_reserved_bytes_peak"], expected_copies * size)
                self.assertEqual(metrics["prefetch_skipped_no_memory"], len(caches) - expected_copies)

    def test_single_chain_edge_reuses_probability_rows_only_after_complete_alignment(self):
        from edge.edge import EdgeRunner
        from src.speculative_sampling import decode_sparse_block

        for accepted, bonus, expected_reuse in ((4, 7, True), (4, 8, False), (3, 7, False)):
            with self.subTest(accepted=accepted, bonus=bonus), tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
                stack.enter_context(patch.object(sys, 'argv', ['test', '--server_sched_mode', 'specedge',
                    '--specedge_max_context', '32', '--gamma', '4', '--max_tokens', '9', '--draft_top_k', '1',
                    '--dataset', 'humaneval', '--verify_method', 'rejection', '--exp_name', temp, '--edge_threads', '1']))
                stack.enter_context(patch.dict(os.environ, {'FASTSD_FINAL_METRICS': '0', 'FASTSD_WORKER_GAMMAS': ''}))
                args = parse_arguments()
                args.edge_use_cpu = True
                args.vocab_size = 32
                args.server_url = 'http://localhost:8003'
                args.request_timeout = 10
                model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                    num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)).eval()
                drafted_ahead = threading.Event()
                forwards = []

                def draft_logits(_layer, _inputs, logits):
                    logits = torch.zeros_like(logits)
                    logits[..., 7] = 20
                    forwards.append(1)
                    if len(forwards) == 8:
                        drafted_ahead.set()
                    return logits

                model.lm_head.register_forward_hook(draft_logits)
                client = Mock()
                client.health.return_value = {'status': 'ok'}
                client.prefill.return_value = {'status': 'prefill_ok'}
                client.snapshot_transport_stats.return_value = dict.fromkeys(
                    ('request_bytes', 'response_bytes', 'rpc_count', 'retry_count', 'replayed_count'), 0)

                def verify(**request):
                    gamma = request['gamma']
                    ids, _ = decode_sparse_block(request['draft_prob_block'], vocab_size=32)
                    self.assertEqual(ids.reshape(-1).tolist(), [7] * gamma)
                    if not request['has_bridge_token']:
                        self.assertTrue(drafted_ahead.wait(5), 'the edge must draft before Verify returns')
                        return dict(accepted=request['prefix_len'] + accepted, final_token=bonus,
                                    verify_ms=10000, cloud_total_ms=20), .02
                    self.assertEqual(request['draft_output'], [bonus] + [7] * gamma)
                    return dict(accepted=request['prefix_len'], final_token=31, stop_reason='eos'), .02

                client.verify.side_effect = verify
                stack.enter_context(patch('edge.edge.EdgeClient', return_value=client))
                stack.enter_context(patch('edge.edge.configure_torch_threads'))
                runner = object.__new__(EdgeRunner)
                runner.args = args
                runner._load_draft_model = lambda *_: model
                runner._load_worker_samples = lambda _: [{}]
                runner._assigned_samples = lambda *_: [(0, {})]
                runner._scheduled_offsets = lambda *_: None
                runner._sample_prompt = lambda *_: ('prompt', 'test-task')
                runner.color_print = lambda *_: None
                tokenizer = SimpleNamespace(eos_token_id=31, encode=lambda *_a, **_kw: torch.tensor([[1, 2]]),
                                            decode=lambda *_a, **_kw: 'completion')
                runner.run_draft_process_http(tokenizer, 0)
                self.assertEqual(client.verify.call_count, 2)
                row = json.loads(Path(runner._metrics_path(0)).read_text())
                self.assertEqual(row['ahead_reused_tokens'] > 0, expected_reuse)
                self.assertEqual(row['output_token_ids'], [7] * accepted + [bonus, 31])
                self.assertEqual(row['specedge_implementation'], 'standard_sd_single_chain')

    def test_frozen_batch_rejects_a_stale_h1_worker_before_ready(self):
        model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)).eval()
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", ["test", "--server_sched_mode", "fastsd",
                "--freeze_prefetch_batch", "--kv_residency_reclaim_policy", "budget",
                "--kv_residency_budget_mb", "1", "--kv_prefetch_implementation", "h1",
                "--target_device", "cpu", "--exp_name", temp]))
            args = parse_arguments()
            args.vocab_size = 32
            worker = CloudTargetWorker(args)
            stack.enter_context(patch.object(worker, "_load_target_model_for_service", return_value=model))
            stack.enter_context(patch.object(worker, "_maybe_start_energy_service", return_value=None))
            stack.enter_context(patch.object(engine, "H1Prefetcher", object))
            ready = stack.enter_context(patch.object(worker, "_service_ready_callback", create=True))
            with self.assertRaisesRegex(RuntimeError, r"H1Prefetcher\.budget_source"):
                worker.run_target_process_batching(SimpleNamespace(pad_token_id=0), queue.Queue(), {})
            ready.assert_not_called()

    @torch.no_grad()
    def test_ar_budget_lru_discards_kv_at_eos(self):
        model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)).eval()
        eos = int(model(torch.tensor([[1, 2]])).logits[0, -1].argmax())

        class Tokenizer:
            eos_token_id = eos
            pad_token_id = 0

            def __call__(self, text, **kwargs):
                return {"input_ids": torch.tensor([[1, 2]])}

            def decode(self, ids, **kwargs):
                return ""

        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", ["test", "--server_sched_mode", "vanilla",
                "--kv_residency_reclaim_policy", "budget", "--kv_residency_victim_policy", "lru",
                "--no-kv_prefetch", "--kv_residency_budget_mb", "1", "--target_device", "cpu",
                "--exp_name", temp]))
            worker = CloudTargetWorker(parse_arguments())
            stack.enter_context(patch.object(worker, "_load_target_model_for_service", return_value=model))
            stack.enter_context(patch.object(worker, "_maybe_start_energy_service", return_value=None))
            source = queue.Queue()
            source.put(dict(proc_id=0, prompt="example", max_tokens=2))
            source.put(None)
            replies = defaultdict(queue.Queue)
            worker.run_target_process_autoregressive(Tokenizer(), source, replies)
            self.assertEqual(replies[0].get_nowait()["stop_reason"], "eos")
            stats = worker.last_generation_metrics["fastsd_scheduler"]
            self.assertEqual(stats["kv_eos_releases"], 1)
            self.assertNotIn("kv_idle_offload_s", stats)
            self.assertEqual(stats["kv_residency"]["victim_policy"], "lru")
            self.assertEqual(stats["kv_residency"]["reclaim_policy"], "budget")
            self.assertEqual(stats["kv_residency"]["used_bytes"], 0)

    def test_baseline_lru_reclaims_only_the_upcoming_shortfall(self):
        model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)).eval()
        # Each float32 KV token is 64 bytes. The third prompt brings the
        # working set to 256 bytes, so it must evict exactly one old token.
        for mode in ("standard_sd", "specedge"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
                stack.enter_context(patch.object(sys, "argv", ["test", "--server_sched_mode", mode,
                    "--kv_residency_reclaim_policy", "budget", "--kv_residency_victim_policy", "lru",
                    "--no-kv_prefetch", "--kv_residency_budget_mb", "1", "--target_device", "cpu",
                    "--batch_size", "2", "--token_budget", "2", "--exp_name", temp]))
                args = parse_arguments()
                args.vocab_size = 32
                worker = CloudTargetWorker(args)
                stack.enter_context(patch.object(worker, "_load_target_model_for_service", return_value=model))
                stack.enter_context(patch.object(worker, "_maybe_start_energy_service", return_value=None))
                residency = ResidencyManager(budget_bytes=200, victim_policy="lru")
                stack.enter_context(patch.object(engine, "ResidencyManager", return_value=residency))
                submit = stack.enter_context(patch.object(engine.CacheTransferManager, "submit_d2h",
                    autospec=True, side_effect=engine.CacheTransferManager.submit_d2h))
                stack.enter_context(patch.object(engine.DIAG, "final_dir", temp))
                source = queue.Queue()
                for pid, tokens in enumerate(([1], [2], [3, 4])):
                    source.put(dict(proc_id=pid, task_type="prefill", draft_output=tokens, prefix_len=len(tokens)))
                source.put(None)
                replies = defaultdict(queue.Queue)
                worker.run_target_process_batching(SimpleNamespace(pad_token_id=0), source, replies)
                self.assertEqual([replies[i].get_nowait()["status"] for i in range(3)], ["prefill_ok"] * 3)
                self.assertEqual([call.args[1].owner for call in submit.call_args_list], [0])

    def test_fifo_restores_cold_head_before_resident_verify(self):
        model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)).eval()
        for mode in ("standard_sd", "specedge"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
                stack.enter_context(patch.object(sys, "argv", ["test", "--server_sched_mode", mode,
                    "--target_device", "cpu", "--batch_size", "1", "--kv_residency_budget_mb", "1",
                    "--no-kv_prefetch", "--exp_name", temp]))
                args = parse_arguments()
                args.vocab_size = 32
                worker = CloudTargetWorker(args)
                worker._load_target_model_for_service = lambda *_: model
                worker._maybe_start_energy_service = lambda: None
                manager = ResidencyManager(budget_bytes=200, victim_policy="lru")
                stack.enter_context(patch.object(engine, "ResidencyManager", return_value=manager))
                forwards = stack.enter_context(patch.object(engine, "varlen_generate", wraps=engine.varlen_generate))
                source = queue.Queue()
                for pid, prompt in enumerate(([1], [2], [3, 4])):
                    source.put(dict(proc_id=pid, task_type="prefill", draft_output=prompt, prefix_len=len(prompt)))
                class Routes:
                    def __getitem__(self, pid):
                        return SimpleNamespace(put=lambda reply: on_reply(pid, reply))
                def on_reply(pid, reply):
                    if "error" in reply:
                        raise AssertionError(reply)
                    if pid == 2 and reply.get("status") == "prefill_ok":
                        self.assertEqual(manager.state_of(0), CPU_RESIDENT)
                        self.assertEqual(manager.state_of(1), engine.GPU_RESIDENT)
                        for key in (0, 1):
                            source.put(dict(proc_id=key, task_type="verify", prefix_len=1,
                                            draft_output=[5], gamma=1, tail_only=True, verify_method="greedy"))
                        source.put(None)
                worker.run_target_process_batching(SimpleNamespace(pad_token_id=0), source, Routes())
                self.assertEqual([list(c.args[3]) for c in forwards.call_args_list], [[0], [1], [2], [0], [1]])
                stats = worker.last_generation_metrics["fastsd_scheduler"]
                self.assertEqual((stats["method"], stats["scheduler"]), (mode, "fifo"))

    def test_real_varlen_batch_and_ar_parity(self):
        torch.manual_seed(42)
        model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=32, intermediate_size=48,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2)).eval()
        prompts = [[2,3,4], [7,6], [5,8,9,3]]
        depths = [4, 8, 16]
        proposals, expected = [], []
        with torch.no_grad():
            for i, (prompt, depth) in enumerate(zip(prompts, depths)):
                ids = list(prompt)
                for _ in range(depth + 1):
                    ids.append(int(model(torch.tensor([ids])).logits[0,-1].argmax()))
                suffix = ids[len(prompt):]
                accepted = (0, 1, depth)[i]  # zero, partial, all
                proposed = suffix[:depth]
                if accepted < depth:
                    proposed[accepted] = (proposed[accepted] + 1) % 32
                proposals.append(proposed)
                expected.append((len(prompt) + accepted, suffix[accepted]))

        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            stack.enter_context(patch.object(sys, 'argv', ['test', '--server_sched_mode','specedge',
                '--exp_name', temp, '--batch_size','3', '--token_budget','32',
                '--target_device','cpu','--kv_residency_budget_mb','1', '--target_dtype','float32', '--gamma','16']))
            args = parse_arguments()
            args.vocab_size = 32
            self.assertFalse(args.pipeline_gamma_adapt)
            worker = CloudTargetWorker(args)
            stack.enter_context(patch.object(worker, '_load_target_model_for_service', return_value=model))
            stack.enter_context(patch.object(worker, '_maybe_start_energy_service', return_value=None))
            for name in ['plan_iteration','TaskLengthClassifier','KVPrefetchWorker','H1Prefetcher','GammaController']:
                stack.enter_context(patch.object(engine, name, side_effect=AssertionError(name)))
            # Synchronous test publisher drives the production destination at exact RPC boundaries.
            inbox = None
            def publish(relay):
                nonlocal inbox
                inbox = relay.queue
                for i, prompt in enumerate(prompts):
                    inbox.put(dict(proc_id=i, task_type='prefill', draft_output=prompt, prefix_len=len(prompt)))
            stack.enter_context(patch.object(engine.IngressRelay, 'start', publish))
            stack.enter_context(patch.object(engine.IngressRelay, 'close'))
            batches = stack.enter_context(patch.object(engine, 'varlen_generate', wraps=engine.varlen_generate))
            replies = defaultdict(list)
            def reply(pid, payload):
                replies[pid].append(payload)
                if payload.get('prefill_ok') or payload.get('status') == 'prefill_ok':
                    inbox.put(dict(proc_id=pid, task_type='verify', tail_only=True, prefix_len=len(prompts[pid]),
                                   gamma=depths[pid], draft_output=proposals[pid]))
                    if pid == 2:
                        inbox.put(dict(proc_id='bad',task_type='verify',prefix_len=1,gamma=0,draft_output=[1]))
                        inbox.put(None)
            class Routes:
                def __getitem__(self, key):
                    return SimpleNamespace(put=lambda payload: reply(key, payload))
            worker.run_target_process_batching(SimpleNamespace(pad_token_id=0), queue.Queue(), Routes())
            self.assertEqual([list(call.args[3]) for call in batches.call_args_list], [[0,1,2],[0,1,2]])
            for i, pair in enumerate(expected):
                result = replies[i][-1]
                self.assertEqual((result['accepted'], result['final_token']), pair)
                self.assertNotIn('suggested_gamma', result)
                for response in replies[i]:
                    self.assertGreaterEqual(response['target_queue_wait_ms'], 0)
                    self.assertTrue(response['io_stall_available'])
                    self.assertEqual(response['io_stall_ms_total'], 0)
            self.assertIn('error', replies['bad'][0])
            metrics = worker.last_generation_metrics['fastsd_scheduler']
            self.assertEqual(metrics['kv_residency']['victim_policy'], 'lru')
            self.assertEqual(metrics['query_tokens'], sum(map(len, prompts)) + sum(depths))
            self.assertEqual([metrics[k] for k in ['prefetch_candidates','lookahead_build_count','prefetch_bytes','cache_sessions']], [0]*4)
    def test_fastsd_mixes_whole_prompt_and_verify_in_one_forward(self):
        torch.manual_seed(42)
        model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=32, intermediate_size=48,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2)).eval()
        prompt_a, prompt_b = [2, 3], [5, 0, 4, 6, 7, 8] * 25
        def greedy(prompt, count):
            ids = list(prompt)
            with torch.no_grad():
                for _ in range(count):
                    ids.append(int(model(torch.tensor([ids])).logits[0, -1].argmax()))
            return ids[len(prompt):]

        a, b = greedy(prompt_a, 4), greedy(prompt_b, 2)
        long_prompt = prompt_b + prompt_a * 3
        for mode in ("padded", "varlen"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
                stack.enter_context(patch.object(sys, "argv", ["test", "--exp_name", temp,
                    "--server_sched_mode", "fastsd", "--target_device", "cpu", "--kv_batch_mode", mode,
                    "--scheduler_policy", "fifo", "--prefetch_session_lookahead", "--kv_residency_budget_mb", "1",
                    "--batch_size", "2", "--token_budget", "152", "--no-enable_latency_priority"]))
                args = parse_arguments()
                args.vocab_size, args.eos_token_ids = 32, []
                worker = CloudTargetWorker(args)
                stack.enter_context(patch.object(worker, "_load_target_model_for_service", return_value=model))
                stack.enter_context(patch.object(worker, "_maybe_start_energy_service", return_value=None))
                # Record the real decoder input for each forward, including physical padding.
                shapes = []
                stack.enter_context(model.model.layers[0].self_attn.q_proj.register_forward_pre_hook(
                    lambda module, inputs: shapes.append(tuple(inputs[0].shape[:-1]))))
                inbox = None

                def put(pid, key, kind, tokens, prefix_len, **kwargs):
                    inbox.put(dict(proc_id=pid, response_key=key, task_type=kind, draft_output=tokens,
                                   prefix_len=prefix_len, **kwargs))

                def publish(relay):
                    nonlocal inbox
                    inbox = relay.queue
                    put(1, "start", "prefill", prompt_a, len(prompt_a))

                replies = {}
                def reply(key, payload):
                    replies[key] = payload
                    if key == "start":
                        put(2, "prompt", "prefill", prompt_b, len(prompt_b))
                        put(1, "accept", "verify", prompt_a + a[:2], len(prompt_a), gamma=2)
                    elif key == "accept":
                        put(1, "reject", "verify", [a[2], (a[3] + 1) % 32], len(prompt_a) + 3,
                            gamma=1, tail_only=True, has_bridge_token=True)
                    elif key == "prompt":
                        put(2, "check", "verify", b[:1], len(prompt_b), gamma=1, tail_only=True)
                    elif key == "check":
                        put(3, "long_prompt", "prefill", long_prompt, len(long_prompt))
                    elif key == "long_prompt":
                        inbox.put(None)

                class Routes:
                    def __getitem__(self, key):
                        return SimpleNamespace(put=lambda payload: reply(key, payload))

                stack.enter_context(patch.object(engine.IngressRelay, "start", publish))
                stack.enter_context(patch.object(engine.IngressRelay, "close"))
                worker.run_target_process_batching(SimpleNamespace(pad_token_id=0), queue.Queue(), Routes())
                self.assertTrue(worker.last_generation_metrics["fastsd_scheduler"]["prefetch_session_lookahead"])
                self.assertEqual(shapes, [(2,), (152,), (3,), (len(long_prompt),)] if mode == "varlen"
                                 else [(1, 2), (2, 150), (2, 2), (1, len(long_prompt))])
                self.assertEqual(replies["prompt"]["status"], "prefill_ok")
                self.assertEqual(replies["long_prompt"]["status"], "prefill_ok")
                for key, expected in (("accept", (4, a[2])), ("reject", (5, a[3])), ("check", (151, b[1]))):
                    self.assertEqual((replies[key]["accepted"], replies[key]["final_token"]), expected)

    def test_existing_schedulers(self):
        model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)).eval()
        for mode in ('fastsd', 'vanilla', 'pipeline'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
                stack.enter_context(patch.object(sys, 'argv', ['test','--server_sched_mode',mode,
                    '--exp_name',temp,'--target_device','cpu','--no-enable_latency_priority','--no-kv_prefetch']))
                args = parse_arguments()
                args.vocab_size = 32
                worker = CloudTargetWorker(args)
                stack.enter_context(patch.object(worker,'_load_target_model_for_service',return_value=model))
                stack.enter_context(patch.object(worker,'_maybe_start_energy_service', return_value=None))
                planner = stack.enter_context(patch.object(engine,'plan_iteration',wraps=engine.plan_iteration))
                forwards = stack.enter_context(patch.object(engine,'varlen_generate',wraps=engine.varlen_generate))
                source, replies = queue.Queue(), defaultdict(queue.Queue)
                for pid in range(2):
                    source.put(dict(proc_id=pid, task_type='prefill', draft_output=[1,2],prefix_len=2))
                if mode == 'vanilla':
                    source.put(dict(proc_id=0, control_type='session_release', response_key='release'))
                    source.put(dict(proc_id=0, task_type='verify', draft_output=[1, 2, 3],
                                    prefix_len=2, gamma=1, response_key='verify_after_release'))
                source.put(None)
                worker.run_target_process_batching(SimpleNamespace(pad_token_id=0), source, replies)
                self.assertEqual([replies[i].get_nowait()['status'] for i in range(2)], ['prefill_ok']*2)
                self.assertEqual(planner.called, mode == 'fastsd')
                if mode != 'fastsd':
                    self.assertEqual([list(call.args[3]) for call in forwards.call_args_list], [[0],[1]])
                if mode == 'vanilla':
                    self.assertEqual(replies['release'].get_nowait()['status'], 'released')
                    self.assertEqual(replies['verify_after_release'].get_nowait()['error'],
                                     'session has no target cache; prefill required')

    def test_fastsd_ablation_planners_and_restores(self):
        device = os.environ.get("FASTSD_ABLATION_TEST_DEVICE", "cpu")
        model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)).to(device).eval()
        worker_ids = (3, 1, 4, 0, 5, 2)
        for method, flags in (("no_prefetch", ["--no-kv_prefetch"]),
                              ("no_robin", ["--batch_planner", "standard_sd_fifo", "--kv_prefetch"])):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
                stack.enter_context(patch.object(sys, "argv", ["test", *flags, "--exp_name", temp,
                    "--target_device", device, "--kv_residency_budget_mb", "1", "--batch_size", "2",
                    "--gamma", "4"]))
                args = parse_arguments()
                args.vocab_size = 32
                worker = CloudTargetWorker(args)
                stack.enter_context(patch.object(worker, "_load_target_model_for_service", return_value=model))
                stack.enter_context(patch.object(worker, "_maybe_start_energy_service", return_value=None))
                residency = ResidencyManager(budget_bytes=2200)
                stack.enter_context(patch.object(engine, "ResidencyManager", return_value=residency))
                robin = stack.enter_context(patch.object(engine, "plan_iteration", wraps=engine.plan_iteration))
                fifo = stack.enter_context(patch.object(engine, "plan_standard_sd", wraps=engine.plan_standard_sd))
                batches = stack.enter_context(patch.object(engine.SinglePlanExecutor, "submit", autospec=True,
                    side_effect=engine.SinglePlanExecutor.submit))
                trace = stack.enter_context(patch.object(engine.DIAG, "emit"))
                inbox = None
                prompt = [1, 3] * 5

                def publish(relay):
                    nonlocal inbox
                    inbox = relay.queue
                    for pid in worker_ids:
                        inbox.put(dict(proc_id=pid, task_type="prefill", draft_output=prompt, prefix_len=len(prompt)))

                stack.enter_context(patch.object(engine.IngressRelay, "start", publish))
                stack.enter_context(patch.object(engine.IngressRelay, "close"))
                prefilled, verified = [], []

                def reply(pid, payload):
                    if payload.get("status") == "prefill_ok":
                        prefilled.append(pid)
                        if len(prefilled) == len(worker_ids):
                            for client in worker_ids:
                                inbox.put(dict(proc_id=client, task_type="verify", tail_only=True, gamma=4,
                                               prefix_len=len(prompt), draft_output=[3, 4, 5, 6]))
                    else:
                        verified.append((pid, payload))
                        if len(verified) == len(worker_ids):
                            inbox.put(None)

                class Routes:
                    def __getitem__(self, pid):
                        return SimpleNamespace(put=lambda payload: reply(pid, payload))

                worker.run_target_process_batching(SimpleNamespace(pad_token_id=0), queue.Queue(), Routes())
                self.assertEqual(len(verified), len(worker_ids))
                self.assertTrue(all("final_token" in payload for _, payload in verified), verified)
                metrics = worker.last_generation_metrics["fastsd_scheduler"]
                if method == "no_prefetch":
                    self.assertTrue(robin.called)
                    self.assertFalse(fifo.called)
                    self.assertEqual(metrics["kv_prefetch_effective_mode"], "disabled")
                    self.assertEqual(metrics["lookahead_build_count"], 0)
                    if device != "cpu":
                        self.assertGreater(metrics["h2d_bytes"], 0)
                        self.assertEqual(metrics["cache_transfers"]["speculative_submitted_bytes"], 0)
                else:
                    self.assertTrue(fifo.called)
                    self.assertFalse(robin.called)
                    verify_batches = [tuple(call.args[1].plan.verify_proc_ids) for call in batches.call_args_list
                                      if call.args[1].plan.verify_slices]
                    self.assertEqual(verify_batches, [(3, 1), (4, 0), (5, 2)])
                    fifo_lookaheads = [call.kwargs for call in trace.call_args_list if call.args == ("plan_built",)
                                       and call.kwargs["plan_kind"] == "lookahead"]
                    if device != "cpu":
                        self.assertTrue(fifo_lookaheads)
                    self.assertTrue(all(row["batch_planner"] == "standard_sd_fifo" for row in fifo_lookaheads))

    def test_rejection_and_eos(self):
        from edge.edge import EdgeRunner
        from src.speculative_sampling import rejection_sample
        ids = torch.tensor([[0],[1]])
        probabilities = torch.ones((2,1))
        for accepted in range(3):
            rows = torch.eye(3)
            if accepted < 2:
                rows[accepted] = torch.tensor([0.,0.,1.])
            count, token = rejection_sample([0,1], rows, ids, probabilities,
                generator=torch.Generator().manual_seed(600 + accepted), uniforms=[0.5,0.5])
            self.assertEqual((count,token.item()), (accepted,2))
        truncated, hit = EdgeRunner._truncate_at_eos(torch.tensor([[2,5,2,4]]), 2, 1)
        self.assertTrue(hit)
        self.assertEqual(truncated.tolist(), [[2,5,2]])



class PrefetchDrivenTests(unittest.TestCase):
    def test_revalidation_binds_live_items_and_drops_invalid_slices(self):
        pending = {str(pid): WorkItem(str(pid), pid, "verify", "short",
                                     request={"task_type": "verify", "proc_id": pid},
                                     total_tokens=4, bridge_pending=1)
                   for pid in range(3)}
        plan = predict_next_plan({"verify": {"short": list(pending.values())}},
                                 max_num_seqs=3, token_budget=20)
        self.assertEqual(plan.selected_work_ids, ["0", "1", "2"])
        self.assertIsNot(plan._selected_items[1], pending["1"])
        pending.pop("0")
        pending["2"].bridge_pending = 0
        pending["3"] = WorkItem("3", 3, "verify", "short", total_tokens=4)
        valid = revalidate_batch(plan, pending)
        self.assertEqual(valid.selected_work_ids, ["1"])
        self.assertEqual(valid.used_tokens, 5)
        self.assertIs(valid._selected_items[0], pending["1"])
        self.assertIsNone(valid._prediction_queues)
        self.assertEqual((valid.next_wrr_cursor, valid.next_cycle), (plan.next_wrr_cursor, plan.next_cycle))

    def test_worker_freezes_robin_prediction_before_higher_priority_ingress(self):
        for mode in ("prefetch_driven", "frozen_batch"):
            with self.subTest(mode=mode):
                self.assert_worker_freezes_robin_prediction(mode)

    def assert_worker_freezes_robin_prediction(self, mode):
        model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)).eval()
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            flags = ["--freeze_prefetch_batch"] if mode == "frozen_batch" else ["--server_sched_mode", mode]
            stack.enter_context(patch.object(sys, "argv", ["test", *flags,
                "--exp_name", temp, "--target_device", "cpu", "--kv_residency_budget_mb", "1", "--batch_size", "2"]))
            args = parse_arguments()
            args.vocab_size = 32
            worker = CloudTargetWorker(args)
            stack.enter_context(patch.object(worker, "_load_target_model_for_service", return_value=model))
            stack.enter_context(patch.object(worker, "_maybe_start_energy_service", return_value=None))
            admission = stack.enter_context(patch.object(engine, "plan_iteration", wraps=engine.plan_iteration))
            stack.enter_context(patch.object(engine, "plan_standard_sd", side_effect=AssertionError("FIFO planner")))

            replies = defaultdict(queue.Queue)
            inbox = None

            def prefill(pid, wait_s):
                return dict(proc_id=pid, task_type="prefill", draft_output=[1, 2],
                            prefix_len=2, W_i=wait_s)

            def publish(relay):
                nonlocal inbox
                inbox = relay.queue
                for pid in (3, 0, 2, 1):
                    inbox.put(prefill(pid, 10 - pid))

            stack.enter_context(patch.object(engine.IngressRelay, "start", publish))
            stack.enter_context(patch.object(engine.IngressRelay, "close"))
            predictions = []

            def predict(*args, **kwargs):
                plan = predict_next_plan(*args, **kwargs)
                self.assertEqual(kwargs["selection_policy"], "legacy")
                if plan.selected_work_ids:
                    predictions.append(plan.prefill_proc_ids)
                    if len(predictions) == 1:
                        # This request is published after the prediction, with
                        # more queue wait than either frozen member.
                        inbox.put(prefill(4, 100))
                return plan

            stack.enter_context(patch.object(engine, "predict_next_plan", side_effect=predict))
            original_submit = engine.SinglePlanExecutor.submit
            dispatched = []

            def submit(executor, job):
                dispatched.append((job.plan.prefill_proc_ids, getattr(job.plan, "prediction_id", None),
                                   admission.call_count))
                original_submit(executor, job)
                if sum(len(pids) for pids, _, _ in dispatched) >= 5:
                    inbox.put(None)

            stack.enter_context(patch.object(engine.SinglePlanExecutor, "submit", submit))
            forwards = stack.enter_context(patch.object(engine, "varlen_generate", wraps=engine.varlen_generate))
            worker.run_target_process_batching(SimpleNamespace(pad_token_id=0), queue.Queue(), replies)
            self.assertEqual(predictions, [[2, 3], [4]])
            self.assertEqual([list(call.args[3]) for call in forwards.call_args_list], [[0, 1], [2, 3], [4]])
            self.assertIsNone(dispatched[0][1])
            self.assertIsNotNone(dispatched[1][1])
            self.assertIsNotNone(dispatched[2][1])
            self.assertEqual([call_count for _, _, call_count in dispatched], [1, 1, 1])
            self.assertTrue(all(replies[i].get_nowait()["status"] == "prefill_ok" for i in range(5)))
            metrics = json.loads((Path(temp) / "scheduler_metrics.json").read_text())["fastsd_scheduler"]
            self.assertEqual(metrics["metrics_status"], "complete")
            self.assertEqual(metrics["scheduler"], mode)
            self.assertEqual(metrics["prefetch_driven_predictions"], 2)
            self.assertEqual(metrics["prefetch_driven_dispatches"], 2)

    def test_budget_mode_reclaims_only_shortfall(self):
        m = ResidencyManager(budget_bytes=1000, clock=lambda: 1.0)
        m.note_created("large", nbytes=900)
        m.note_created("slow", nbytes=50)
        m.note_request_cost("large", draft_total_time=1)
        m.note_request_cost("slow", draft_total_time=2)
        self.assertFalse(m.update_pressure(m.used_bytes()))
        self.assertEqual(m.deficit_bytes(50), 0)
        self.assertEqual(m.deficit_bytes(85), 35)
        self.assertEqual(m.select_victims(35, 1), ["slow"])
        self.assertEqual(m.select_victims(35, 1, exclude={"slow"}), ["large"])
        self.assertEqual(m.deficit_bytes(85, guard_free_bytes=m.emergency_free_bytes + 20), 65)

    def test_releases_on_eos_in_a_nonfinal_verify_chunk(self):
        for mode, victim in (
            ("fastsd", "cost_minus_idle_descending"),
            ("fastsd", "lru"),
            ("fastsd", "random"),
            ("standard_sd", "lru"),
            ("standard_sd", "cost_minus_idle_descending"),
            ("standard_sd", "random"),
            ("specedge", "lru"),
        ):
            with self.subTest(mode=mode, victim=victim):
                self._check_eos_release(mode, victim)

    def _check_eos_release(self, mode, victim):
        model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, eos_token_id=5)).eval()
        baseline_args = [] if mode == "fastsd" else ["--no-kv_prefetch"]
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", ["test", "--server_sched_mode", mode,
                "--kv_residency_victim_policy", victim, *baseline_args,
                "--exp_name", temp, "--target_device", "cpu", "--kv_residency_budget_mb", "1",
                "--batch_size", "1", "--token_budget", "2", "--verify_method", "greedy"]))
            args = parse_arguments()
            args.vocab_size = 32
            worker = CloudTargetWorker(args)
            stack.enter_context(patch.object(worker, "_load_target_model_for_service", return_value=model))
            stack.enter_context(patch.object(worker, "_maybe_start_energy_service", return_value=None))
            accepted = stack.enter_context(patch.object(engine, "greedy_accept_count", return_value=2))
            inbox = None

            def publish(relay):
                nonlocal inbox
                inbox = relay.queue
                inbox.put(dict(proc_id=0, task_type="prefill", draft_output=[1, 2], prefix_len=2))

            stack.enter_context(patch.object(engine.IngressRelay, "start", publish))
            stack.enter_context(patch.object(engine.IngressRelay, "close"))
            replies = defaultdict(list)

            def reply(key, payload):
                replies[key].append(payload)
                if payload.get("status") == "prefill_ok":
                    inbox.put(dict(proc_id=0, task_type="verify", prefix_len=2, gamma=4,
                                   draft_output=[5, 6, 7, 8], tail_only=True, verify_method="greedy"))
                elif "final_token" in payload:
                    inbox.put(dict(proc_id=0, task_type="verify", prefix_len=3, gamma=1, draft_output=[6],
                                   tail_only=True, verify_method="greedy", response_key="after_eos"))
                    inbox.put(None)
                elif key == 0:
                    inbox.put(None)

            class Routes:
                def __getitem__(self, key):
                    return SimpleNamespace(put=lambda payload: reply(key, payload))

            worker.run_target_process_batching(SimpleNamespace(pad_token_id=0), queue.Queue(), Routes())
            self.assertEqual(len(replies[0]), 2)
            self.assertEqual((replies[0][1]["accepted"], replies[0][1]["final_token"]), (2, 5))
            self.assertEqual(replies[0][1]["stop_reason"], "eos")
            self.assertIn("no target cache", replies["after_eos"][0]["error"])
            self.assertEqual(accepted.call_count, 1)
            metrics = worker.last_generation_metrics["fastsd_scheduler"]
            self.assertEqual(metrics["kv_eos_releases"], 1)
            self.assertEqual(metrics["kv_residency"]["reclaim_policy"], "budget")
            self.assertEqual(metrics["kv_residency"]["victim_policy"], victim)
            if baseline_args:
                self.assertEqual(metrics["kv_prefetch_effective_mode"], "disabled")
            else:
                self.assertEqual(metrics["kv_offload_policy"], "budget")


class HttpSessionIntegration(unittest.IsolatedAsyncioTestCase):
    async def test_first_validate_carries_prefill_duration_to_scheduler(self):
        from unittest.mock import AsyncMock
        from cloud import cloud_service as cloud
        from edge.edge import EdgeClient

        client = EdgeClient("http://target")
        self.addCleanup(client.close)
        enqueue = AsyncMock(return_value={"accepted": 2, "final_token": 3})
        with patch.object(client, "_post", return_value={}) as post, patch.object(client, "_attach_pull"), \
                patch.object(client, "_ensure_clock", return_value=False), \
                patch.object(cloud, "request_queue", object()), patch.object(cloud, "_validate_chain", True), \
                patch.object(cloud, "_enqueue_and_wait", enqueue):
            for prompt in ([1, 2], None):
                client.verify(session_id="s", task_id="t", draft_output=[2, 3], prefix_len=2,
                              lag=0., current_time=0., gamma=1, tail_only=True, has_bridge_token=True,
                              validate_chain=True, prompt=prompt, local_prefill_s=0.25, draft_prob_block="q")
                route, payload = post.call_args.args
                self.assertEqual(route, "/validate")
                await cloud._verify(cloud.ValidateRequest(**payload))
                request = enqueue.await_args.args[0]
                self.assertEqual(request.get("local_prefill_s"), 0.25 if prompt else None)

    async def test_ar_done_preserves_queue_and_service_timing_for_both_streams(self):
        import asyncio
        from cloud import cloud_service as cloud

        messages = asyncio.Queue()
        with patch.dict(os.environ, FASTSD_TARGET_MODE="ar"), patch.object(
                cloud, "request_queue", SimpleNamespace(put=messages.put_nowait)):
            for stream_tokens in (False, True):
                response = await cloud.generate_stream(cloud.GenerateRequest(
                    session_id="ar-test", task_id="task", prompt="p", stream_tokens=stream_tokens))
                events = response.body_iterator
                first = asyncio.create_task(anext(events))
                request = await asyncio.wait_for(messages.get(), 2)
                key = request["response_key"]
                token = dict(event="ar_token", position=1, token_id=4) if stream_tokens else dict(
                    event="ar_first_token", token_id=4)
                cloud._dispatch_worker_result(dict(request_id=key, payload=token))
                cloud._dispatch_worker_result(dict(request_id=key, payload=dict(
                    status="ok", output_token_ids=[4], queue_wait_ms=0.5)))
                try:
                    self.assertEqual(json.loads(await asyncio.wait_for(first, 2)), token)
                    frame = json.loads(await asyncio.wait_for(anext(events), 2))
                    self.assertEqual(frame["event"], "done")
                    result = frame["result"]
                    self.assertEqual(result["output_token_ids"], [4])
                    self.assertEqual(result["queue_wait_ms"], 0.5)
                    self.assertEqual(result["target_queue_wait_ms"], 0.5)
                    self.assertGreaterEqual(result["target_service_ms"], 0)
                    self.assertGreaterEqual(result["cloud_send_time_ns"], result["cloud_enqueue_time_ns"])
                    self.assertTrue({"ttft_ms", "tpot_ms", "e2e_ms"}.isdisjoint(result))
                    self.assertNotIn(key, cloud._pending)
                finally:
                    await events.aclose()

    async def test_concurrent_replay_and_conflicting_session(self):
        import asyncio
        import json
        from cloud import cloud_service as cloud
        from fastapi import HTTPException
        from src.idempotency import IdempotencyCache

        published = asyncio.Event()
        messages = []
        def publish(message):
            messages.append(message)
            published.set()

        def request(seq):
            key = json.dumps(['POST','/prefill','session','task',seq], separators=(',',':'))
            return cloud.PrefillRequest(session_id='session', task_id='task', request_seq=seq,
                request_id=key, draft_output=[1,2], prefix_len=2, lag=0, current_time=0)

        with patch.object(cloud, 'request_queue', SimpleNamespace(put=publish)), \
                patch.object(cloud, '_idempotency_cache', IdempotencyCache()):
            first = asyncio.create_task(cloud.prefill(request(1)))
            await asyncio.wait_for(published.wait(), timeout=2)
            replay = asyncio.create_task(cloud.prefill(request(1)))
            with self.assertRaises(HTTPException) as conflict:
                await cloud.prefill(request(2))
            self.assertEqual(conflict.exception.status_code, 409)
            self.assertEqual(len(messages), 1)
            cloud._dispatch_worker_result(dict(request_id=messages[0]['response_key'], payload={'status':'prefill_ok'}))
            first_result, replay_result = await asyncio.gather(first, replay)
            self.assertFalse(first_result['replayed'])
            self.assertTrue(replay_result['replayed'])
            self.assertNotIn('session', cloud._pending_sessions)
