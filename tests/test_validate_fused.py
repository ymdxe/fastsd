"""Offline, seeded production Edge/Target runs. Only the wire and model loading are local."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import queue
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from cloud.cloud_service import CloudTargetWorker
from edge.edge import EdgeRunner
from src import engine
from src.fastsd_scheduler import WorkItem, plan_iteration
from src.minimal_prefetch import H1Prefetcher, H1Ticket
from src.progress_control import AheadController
from src.scheduler_runtime import ValidateBatchWindow
from src.speculative_sampling import decode_sparse_block, encode_sparse_block
from src.util import parse_arguments


def llama():
    return LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)).eval()


def arguments(mode, temp, gamma, *, predicted_pool=False, prefetch=True, fifo=False):
    flags = ['--validate_chain', '--enable_pipeline', '--enable_proactive_draft'] if mode != 'standard_sd' else [
        '--profile', 'vanilla', '--scheduler_policy', 'fcfs']
    flags += ['--kv_prefetch' if mode == 'fastsd' and prefetch else '--no-kv_prefetch']
    if fifo:
        flags += ['--scheduler_policy', 'fifo']
    if mode == 'fastsd':
        flags += ['--predicted_pool' if predicted_pool else '--prefetch_session_lookahead']
    with patch.object(sys, 'argv', ['test', '--server_sched_mode', mode, '--exp_name', temp,
            '--gamma', str(gamma), '--target_device', 'cpu', '--edge_threads', '1', '--seed', '111',
            '--max_tokens', str(8 * (gamma + 1)), '--dataset', 'humaneval', '--batch_size', '32',
            '--token_budget', '64', '--kv_residency_budget_mb', '1', '--kv_residency_activation', 'eager',
            '--verify_method', 'rejection', '--temp', '1', '--top_p', '0', '--top_k', '2',
            '--draft_top_k', '2', '--no-overlap_prefill_first_draft', *flags]):
        args = parse_arguments()
    args.edge_use_cpu, args.vocab_size, args.eos_token_ids = True, 32, []
    args.server_url, args.request_timeout = 'http://localhost', 10
    return args


class ValidateIntegration(unittest.TestCase):
    def run_pair(self, mode, gamma, length, *, predicted_pool=False, prefetch=True, fifo=False):
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {'FASTSD_FINAL_METRICS': '0', 'FASTSD_WORKER_GAMMAS': ''}))
            args = arguments(mode, temp, gamma, predicted_pool=predicted_pool, prefetch=prefetch, fifo=fifo)
            torch.manual_seed(31)
            draft, target = llama(), llama()
            # A stochastic, high-overlap pair: two possible proposals, both
            # corrections and full acceptance, and nontrivial causal attention.
            def bias(module, inputs, logits):
                logits[..., 7] += 5
                logits[..., 8] += 4
                return logits
            for model in (draft, target):
                model.lm_head.register_forward_hook(bias)
            worker = CloudTargetWorker(args)
            worker._load_target_model_for_service = lambda *_: target
            worker._maybe_start_energy_service = lambda: None
            worker.color_print = lambda *_: None
            source, replies = queue.Queue(), defaultdict(queue.Queue)
            prompt = [1 + i % 12 for i in range(length)]
            tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=31,
                encode=lambda *_a, **_kw: torch.tensor([prompt]), decode=lambda *_a, **_kw: 'completion')
            client = Mock()
            client.health.return_value = dict(status='ok', validate_chain=args.validate_chain, server_sched_mode=mode)
            client.synchronize_clock.return_value = dict(clock_uncertainty_ns=0)
            client.snapshot_transport_stats.return_value = dict.fromkeys(
                ('request_bytes', 'response_bytes', 'rpc_count', 'retry_count', 'replayed_count'), 0)
            rounds = []

            def rpc(kind, request):
                source.put(dict(request, proc_id=0, task_type=kind))
                response = replies[0].get(timeout=10)
                self.assertNotIn('error', response)
                response.update(cloud_arrival_time_ns=1, cloud_send_time_ns=2)
                return response

            def verify(**request):
                response = rpc('verify', request)
                rounds.append((request, response))
                return response, 1.0

            client.verify.side_effect = verify
            client.prefill.side_effect = lambda **kw: rpc('prefill', kw)
            stack.enter_context(patch('edge.edge.EdgeClient', return_value=client))
            stack.enter_context(patch('edge.edge.configure_torch_threads'))
            if args.validate_chain:
                # Deliver each reply after the allowed ahead window, without wall-clock races.
                def delayed(executor, fn, *a, **kw):
                    return SimpleNamespace(done=lambda: False, result=lambda: fn(*a, **kw))
                stack.enter_context(patch('edge.edge._submit_http_call', delayed))
            runner = object.__new__(EdgeRunner)
            runner.args = args
            runner._load_draft_model = lambda *_: draft
            runner._load_worker_samples = lambda _: [{}]
            runner._assigned_samples = lambda *_: [(0, {})]
            runner._scheduled_offsets = lambda *_: None
            runner._sample_prompt = lambda *_: ('prompt', 'test-task')
            runner.color_print = lambda *_: None
            with ThreadPoolExecutor(1) as pool:
                cloud = pool.submit(worker.run_target_process_batching, tokenizer, source, replies)
                try:
                    runner.run_draft_process_http(tokenizer, 0)
                finally:
                    source.put(None)
                    cloud.result(timeout=10)
            metrics = json.loads(Path(runner._metrics_path(0)).read_text())
            if mode == 'fastsd':
                first = rounds[0][0]
                self.assertEqual(first['lag'], gamma * first['local_decode_per_token_s'])
                self.assertGreaterEqual(first['local_prefill_s'], 0.)
                self.assertTrue(all(req['local_prefill_s'] is None for req, _ in rounds[1:]))
                self.assertEqual(metrics['ahead_max_tokens'], gamma + 1)
            return metrics, worker.last_generation_metrics['fastsd_scheduler'], [
                (r['draft_output'][-r['gamma']:], r['draft_prob_block'], s['accepted'], s['final_token'])
                for r, s in rounds]

    def test_logical_verify_trace_counts_each_reply_once(self):
        import csv
        from diagnostic_trace import DiagnosticTrace
        for mode in ("fastsd", "specedge", "standard_sd"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                with patch.dict(os.environ, {"FASTSD_FINAL_TRACE_DIR": directory}):
                    trace = DiagnosticTrace()
                with patch.object(engine, "DIAG", trace):
                    metrics, _, rounds = self.run_pair(mode, 4, 17, predicted_pool=mode == "fastsd")
                trace.close()
                with trace.path.open(encoding="utf-8") as stream:
                    events = [json.loads(row["raw_json"]) for row in csv.DictReader(stream) if row["kind"] == "logical_verify"]
                self.assertEqual(len(events), len(rounds))
                self.assertEqual(sum(e["accepted_tokens"] for e in events), metrics["accepted_total"])
                self.assertEqual(sum(e["proposed_tokens"] for e in events), metrics["drafted_total"])

    def test_standard_sd_one_slot_holds_session_between_rpcs(self):
        with tempfile.TemporaryDirectory() as temp:
            args = arguments('standard_sd', temp, 2)
            args.batch_size = 1
            model = llama()
            worker = CloudTargetWorker(args)
            worker._load_target_model_for_service = lambda *_: model
            worker._maybe_start_energy_service = lambda: None
            source, replies = queue.Queue(), defaultdict(queue.Queue)
            for pid in (0, 1, 2):
                source.put(dict(proc_id=pid, task_type='prefill', draft_output=[1, 2], prefix_len=2))
            with ThreadPoolExecutor(1) as pool:
                cloud = pool.submit(worker.run_target_process_batching, SimpleNamespace(pad_token_id=0),
                                    source, replies)
                try:
                    self.assertEqual(replies[0].get(timeout=10)['status'], 'prefill_ok')
                    source.put(dict(proc_id=0, task_type='verify', prefix_len=2, gamma=1,
                                    draft_output=[7], tail_only=True, verify_method='greedy'))
                    self.assertIn('final_token', replies[0].get(timeout=10))
                    for pid in (1, 2):
                        self.assertTrue(replies[pid].empty())
                        source.put(dict(proc_id=pid - 1, control_type='session_release'))
                        self.assertEqual(replies[pid].get(timeout=10)['status'], 'prefill_ok')
                finally:
                    source.put(None)
                    cloud.result(timeout=10)
            self.assertEqual(worker.last_generation_metrics['fastsd_scheduler']['peak_cache_sessions'], 1)

    def test_specedge_validate_forwards_run_on_bound_executor(self):
        bound, forwards = set(), set()
        bind = engine.set_thread_device
        generate = engine.varlen_generate

        def record_binding(device):
            bind(device)
            bound.add(threading.current_thread())

        def record_forward(*args, **kwargs):
            forwards.add(threading.current_thread())
            return generate(*args, **kwargs)

        with patch.object(engine, 'set_thread_device', record_binding), patch.object(
                engine, 'varlen_generate', record_forward):
            self.run_pair('specedge', 4, 17)
        self.assertEqual(len(forwards), 1)
        self.assertIn(next(iter(forwards)).name, {'fastsd-target-executor', 'specedge-target-executor'})
        self.assertTrue(forwards <= bound)

    def test_predicted_pool_preserves_seeded_atomic_validate(self):
        for length in (17, 139):
            base, _, reference = self.run_pair("fastsd", 4, length)
            row, stats, proposals = self.run_pair("fastsd", 4, length, predicted_pool=True)
            self.assertEqual((row["output_token_ids"], proposals), (base["output_token_ids"], reference))
            fifo, metrics, fifo_proposals = self.run_pair("fastsd", 4, length, predicted_pool=True, fifo=True)
            self.assertEqual((fifo["output_token_ids"], fifo_proposals), (base["output_token_ids"], reference))
            self.assertEqual((metrics["method"], metrics["batch_planner"], metrics["scheduler"]),
                             ("fastsd_fifo", "fifo", "fifo"))
            self.assertTrue(metrics["continuous_batching"])
            self.assertEqual((row["method"], fifo["method"]), ("fastsd", "fastsd_fifo"))
            self.assertEqual(stats["pool_prefill_admissions"], 1)
            self.assertEqual(stats["pool_verify_admissions"], len(reference) - 1)
            self.assertEqual(stats["validate_batch_waits"], 0)
            self.assertEqual(stats["validate_chunked_prompts"], int(length == 139))
            control, disabled, rounds = self.run_pair("fastsd", 4, length, predicted_pool=True, prefetch=False)
            self.assertEqual((control["output_token_ids"], rounds), (base["output_token_ids"], reference))
            self.assertEqual(disabled["method"], "fastsd_noprefetch")
            self.assertEqual(disabled["kv_prefetch_implementation"], "disabled")
            self.assertEqual(disabled["pool_verify_admissions"], stats["pool_verify_admissions"])

    def test_cold_continuation_before_new_prompt_across_methods(self):
        for method in ("fastsd", "fastsd_lru", "fastsd_noprefetch", "fastsd_lru_noprefetch",
                       "fastsd_fifo", "specedge_validate"):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
                specedge = method == "specedge_validate"
                fifo = method == "fastsd_fifo"
                args = arguments("specedge" if specedge else "fastsd", temp, 4,
                                 predicted_pool=not specedge, fifo=fifo, prefetch=not method.endswith("noprefetch"))
                # A single available slot forces the cold continuation to
                # compete with fresh prompts even as another arrives.
                args.token_budget = 12
                if "lru" in method:
                    args.kv_residency_victim_policy = "lru"
                worker = CloudTargetWorker(args)
                model = llama()
                worker._load_target_model_for_service = lambda *_: model
                worker._maybe_start_energy_service = lambda: None
                manager = engine.ResidencyManager(budget_bytes=2**20, victim_policy=args.kv_residency_victim_policy)
                stack.enter_context(patch.object(engine, "ResidencyManager", return_value=manager))
                inbox, replies = None, []
                block = encode_sparse_block(torch.full((4, 1), 7), torch.ones(4, 1))

                def send(pid, bridge, length, first):
                    inbox.put(dict(proc_id=pid, task_type="verify", tail_only=True, has_bridge_token=True,
                        validate_chain=True, prefix_len=length, prompt=[bridge]*length if first else None,
                        local_prefill_s=float(pid) if first else None,
                        draft_output=[bridge]+[7]*4, gamma=4, sampling_seed=pid, verify_method="rejection",
                        draft_prob_block=block))

                def publish(relay):
                    nonlocal inbox
                    inbox = relay.queue
                    send(1, 3, 8, True)

                def reply(pid, response):
                    self.assertNotIn("error", response)
                    replies.append(pid)
                    if len(replies) == 1:
                        manager.force_state(1, engine.CPU_RESIDENT)
                        manager.unprotect(1)
                        send(1, response["final_token"], response["accepted"]+1, False)
                        send(2, 4, 8, True)
                    if len(replies) == 2:
                        send(3, 5, 8, True)
                    if len(replies) == 4:
                        inbox.put(None)

                class Routes:
                    def __getitem__(self, pid):
                        return SimpleNamespace(put=lambda response: reply(pid, response))

                stack.enter_context(patch.object(engine.IngressRelay, "start", publish))
                stack.enter_context(patch.object(engine.IngressRelay, "close"))
                worker.run_target_process_batching(SimpleNamespace(pad_token_id=0), queue.Queue(), Routes())
                metrics = worker.last_generation_metrics["fastsd_scheduler"]
                self.assertEqual(metrics["method"], method)
                ready_first = method in {"fastsd", "fastsd_lru"}
                self.assertEqual(replies, [1, 2, 3, 1] if ready_first else [1, 1, 2, 3])
                self.assertEqual(metrics["prefetch_demand_miss"], 1)
                if not specedge:
                    self.assertEqual(metrics["pool_ready_first"], ready_first)

    def test_lru_labels_match_on_both_endpoints(self):
        with patch.dict(os.environ, {"KV_RESIDENCY_VICTIM_POLICY": "lru"}):
            for enabled, name in ((True, "fastsd_lru"), (False, "fastsd_lru_noprefetch")):
                row, stats, _ = self.run_pair("fastsd", 4, 17, predicted_pool=True, prefetch=enabled)
                self.assertEqual((row["method"], stats["method"]), (name, name))

    def test_fastsd_validate_victim_policies_preserve_seeded_output(self):
        expected = None
        for policy in ("cost_minus_idle_descending", "lru", "random"):
            with self.subTest(policy=policy), patch.dict(os.environ, {"KV_RESIDENCY_VICTIM_POLICY": policy}):
                row, scheduler, proposals = self.run_pair("fastsd", 4, 17)
                self.assertEqual(scheduler["kv_residency"]["victim_policy"], policy)
                output = (row["output_token_ids"], proposals)
                if expected is None:
                    expected = output
                else:
                    self.assertEqual(output, expected)

    def test_seeded_three_method_token_and_proposal_parity(self):
        hits = misses = 0
        for gamma, length in [(4, 17), (8, 56), (16, 139)]:
            with self.subTest(gamma=gamma):
                baseline, _, proposals = self.run_pair('standard_sd', gamma, length)
                for mode in ('specedge', 'fastsd'):
                    row, scheduler, actual = self.run_pair(mode, gamma, length)
                    self.assertEqual(row['output_token_ids'], baseline['output_token_ids'])
                    self.assertEqual(len(row['output_token_ids']), 8 * (gamma + 1))
                    for (ids, q, accepted, correction), reference in zip(actual, proposals, strict=True):
                        self.assertEqual((ids, accepted, correction), (reference[0], reference[2], reference[3]))
                        # Different KV rollback lengths can change FP32 GEMM rounding by a few ULPs.
                        torch.testing.assert_close(decode_sparse_block(q), decode_sparse_block(reference[1]),
                                                   rtol=1e-6, atol=1e-7)
                    if mode == 'fastsd':
                        hits += row['ahead_reused_tokens']
                        if row['ahead_generated_tokens'] and not row['ahead_reused_tokens']:
                            misses += 1
                        self.assertTrue(scheduler['prefetch_session_lookahead'])
                        self.assertEqual(scheduler['phase_order'], 'fused_validate')
                        self.assertEqual(scheduler['prefill_forwards'], 3 if length == 139 else 0)
                        self.assertEqual(scheduler['fused_validate_rows'], int(length != 139))
                        self.assertLessEqual(scheduler['max_validate_query_tokens'], 64)
                    else:
                        self.assertEqual(scheduler['phase_order'], 'serial_cache_only_then_batched_verify')
        self.assertGreater(hits, 0)
        self.assertGreater(misses, 0)

    def test_mixed_fusion_deadline_and_first_round_kv_cost(self):
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            args = arguments('fastsd', temp, 4)
            args.validate_min_batch_size, args.validate_batch_wait_ms = 3, 60
            model = llama()
            worker = CloudTargetWorker(args)
            worker._load_target_model_for_service = lambda *_: model
            worker._maybe_start_energy_service = lambda: None
            projections, norms, forwards = [], [], []
            for module, counts in [(model.lm_head, projections), (model.model.norm, norms),
                                   (model.model.layers[0].self_attn.q_proj, forwards)]:
                module.register_forward_pre_hook(lambda _, x, rows=counts: rows.append(len(x[0])))
            manager = engine.ResidencyManager(budget_bytes=2**20, activation_mode='eager')
            stack.enter_context(patch.object(engine, 'ResidencyManager', return_value=manager))
            costs = stack.enter_context(patch.object(manager, 'note_request_cost', wraps=manager.note_request_cost))
            inbox, replies = None, defaultdict(list)

            def send(pid, gamma, length, bridge, first=True):
                inbox.put(dict(proc_id=pid, task_type='verify', tail_only=True, has_bridge_token=True,
                    validate_chain=True, prefix_len=length, prompt=[bridge] * length if first else None,
                    lag=99., local_decode_per_token_s=.001, draft_timing_valid=True, fresh_decode_tokens=gamma-1,
                    draft_output=[bridge] + [7] * gamma, gamma=gamma, sampling_seed=pid, verify_method='rejection',
                    draft_prob_block=encode_sparse_block(torch.full((gamma, 1), 7), torch.ones(gamma, 1))))

            def publish(relay):
                nonlocal inbox
                inbox = relay.queue
                send(1, 4, 8, 3)
                send(2, 4, 9, 4)

            def reply(pid, response):
                self.assertNotIn('error', response)
                replies[pid].append(response)
                count = sum(map(len, replies.values()))
                if count in (2, 5):
                    last = replies[1][-1]
                    send(1, 4, last['accepted'] + 1, last['final_token'], False)
                elif count == 6:
                    inbox.put(None)

            class Routes:
                def __getitem__(self, pid):
                    return SimpleNamespace(put=lambda response: reply(pid, response))

            original_deadline = ValidateBatchWindow.deadline
            def arrive(window, ready, now, batch_s):
                until = original_deadline(window, ready, now, batch_s)
                if until and len(replies[1]) == 1:
                    # A producer sets the real wake_event while admission is between drain and wait.
                    send(3, 8, 20, 5)
                    send(4, 16, 14, 6)
                return until

            run = engine.TargetSchedulerRuntime.run
            def monitor(runtime):
                refresh = runtime._refresh_prefetch
                def check_busy():
                    self.assertTrue(runtime.executor.busy(), 'synchronous idle refresh before submit')
                    refresh()
                runtime._refresh_prefetch = check_busy
                run(runtime)

            stack.enter_context(patch.object(engine.IngressRelay, 'start', publish))
            stack.enter_context(patch.object(engine.IngressRelay, 'close'))
            stack.enter_context(patch.object(ValidateBatchWindow, 'deadline', arrive))
            stack.enter_context(patch.object(engine.TargetSchedulerRuntime, 'run', monitor))
            worker.run_target_process_batching(SimpleNamespace(pad_token_id=0), queue.Queue(), Routes())
            stats = worker.last_generation_metrics['fastsd_scheduler']
            self.assertEqual(forwards, [25, 63, 5])  # mixed: 5 + (20+8) + (14+16)
            self.assertEqual(norms, [10, 31, 5])
            self.assertEqual(projections, norms)
            self.assertEqual(stats['fused_validate_forwards'], 2)
            self.assertEqual(stats['fused_validate_rows'], 4)
            self.assertEqual(stats['max_validate_batch_size'], 3)
            self.assertGreaterEqual(stats['validate_batch_waits'], 2)
            self.assertEqual(stats['validate_batch_timeouts'], 1)
            self.assertEqual(costs.call_args_list[0].kwargs['draft_total_time'], .004)

    def test_backfill_uses_all_slots_without_oversubscribing_kv(self):
        rows = [WorkItem.from_request(dict(proc_id=i, task_type='verify', gamma=4, has_bridge_token=True,
                    validate_chain=True, validate_tokens=tokens, validate_kv_bytes=peak,
                    server_enqueue_monotonic=i), 'short')
                for i, (tokens, peak) in enumerate([(5, 10), (160, 10), (5, 320)] + [(5, 10)] * 31)]
        plan = plan_iteration({'verify': {'short': rows}}, 160, max_num_seqs=32, selection_policy='fifo',
                              validate_kv_budget=320, backfill=True)
        self.assertEqual(list(plan.verify_proc_ids), [0, *range(3, 34)])
        self.assertEqual(plan.used_tokens, 160)

    def test_forecast_and_oldest_escape_under_kv_pressure(self):
        manager = engine.ResidencyManager(budget_bytes=100, clock=lambda: 0.)
        for pid, size in [(1, 40), (2, 32), (3, 24), (4, 16)]:
            manager.note_created(pid, nbytes=size, valid_len=4)
            manager.note_used(pid, 1)
        manager.note_used(2, 2)
        manager.force_state(4, engine.CPU_RESIDENT)
        manager.note_request_cost(4, draft_total_time=.5)
        # Hot sessions must not consume the only available prediction slot.
        self.assertEqual(manager.predict_sessions(1, now=.1, next_forward_at=.2, cpu_only=True), [4])
        self.assertEqual(manager.non_evictable_bytes(2, {1}), 72)
        rows = [WorkItem.from_request(dict(proc_id=i, task_type='verify', gamma=4, has_bridge_token=True,
                    validate_chain=True, validate_tokens=5, validate_kv_bytes=40, lag=10 if i==4 else 0,
                    server_enqueue_monotonic=0 if i==4 else 4), 'short') for i in range(1, 5)]
        plan = plan_iteration({'verify': {'short': rows}}, 100, now=5, oldest_first=True,
                              validate_kv_budget=100, backfill=True)
        self.assertEqual(list(plan.verify_proc_ids), [4, 1])

    def test_ahead_requires_decode_history_and_accounts_for_stall(self):
        controller = AheadController()
        def start(wait):
            controller.begin_round(cap=5, expected_wait_s=wait, draft_s=.01)
            return controller.allow(steps=0, cap=5, elapsed_s=0, expected_wait_s=wait, draft_s=.01)
        self.assertFalse(start(controller.wait_s))
        self.assertFalse(start(.022))
        controller.observe_decode_wait(.1)
        controller.observe_decode_wait(.05)
        self.assertAlmostEqual(controller.wait_s, .09)
        self.assertTrue(start(controller.wait_s))
        controller.observe(2, 1, .01, 0)
        for _ in range(4):
            controller.observe(5, 2, .01, .001)
        self.assertEqual(controller.state, 'enabled')
        for _ in range(4):
            controller.observe(5, 0, .01, .03)
        self.assertEqual(controller.state, 'cooldown')
        self.assertFalse(start(.1))

    def test_h1_pending_stream_claim_and_reclaim_lock(self):
        residency = engine.CacheResidency()
        cache = SimpleNamespace(get_seq_length=lambda: 4)
        driver = Mock()
        driver.ready.side_effect = lambda t: t.copy_done.is_set()
        driver.copy_ms.return_value = 1.
        prefetch = H1Prefetcher(residency=residency, manager=None, get_cache=lambda pid: cache,
                                driver=driver, max_bytes=128, metrics={})
        for pid in (1, 2):
            snapshot = residency.snapshot_locked(pid, cache)
            ticket = H1Ticket(pid, snapshot, object(), threading.Event(), None, 64, time.perf_counter(),
                              state='copying', fenced=True)
            prefetch.tickets[pid] = residency.candidates[pid] = ticket
            prefetch.reserved_bytes += 64
        pending = prefetch.claim(1, prefetch.tickets[1].snapshot, stream_wait=True)
        dependencies = []
        with patch("src.minimal_prefetch.DIAG", kv_io_traced=True) as diag:
            diag.ticket_fields.return_value = {"ticket_id": 12}
            prefetch.consume(pending, SimpleNamespace(wait_event=dependencies.append))
            diag.gpu_span.assert_called_once_with("kv_io_wait", driver.runtime.Event.return_value,
                                                  driver.runtime.Event.return_value, direction="h2d",
                                                  stage="h1_consume", ticket_id=12)
            driver.runtime.Event.return_value.synchronize.assert_not_called()
        self.assertEqual(dependencies, [pending.copy_done])
        prefetch.retire(pending)
        self.assertEqual(prefetch.reserved_bytes, 128)
        pending.copy_done.set()

        def finish(ticket):
            # Completing another PID must not require this DMA to finish first.
            with ThreadPoolExecutor(1) as pool:
                def collect():
                    if not residency.lock.acquire(timeout=2):
                        self.fail('cache lock held across driver.finish')
                    try:
                        prefetch.collect()
                    finally:
                        residency.lock.release()
                pool.submit(collect).result(timeout=3)
            self.assertEqual(prefetch.reserved_bytes, 64)
            self.assertNotIn(ticket.pid, residency.candidates)
            ticket.copy_done.set()
        driver.finish.side_effect = finish
        prefetch.discard_candidates([2], wait=True)
        self.assertEqual(prefetch.reserved_bytes, 0)
        self.assertFalse(prefetch.tickets)

    def test_h1_forward_abandonment_is_nonblocking_and_keeps_claimed_ticket(self):
        residency = engine.CacheResidency()
        cache = SimpleNamespace(get_seq_length=lambda: 4)
        driver = Mock()
        driver.ready.side_effect = lambda ticket: ticket.copy_done.is_set()
        driver.copy_ms.return_value = 1.
        prefetch = H1Prefetcher(residency=residency, manager=None, get_cache=lambda pid: cache,
                                driver=driver, max_bytes=192, metrics={})
        for pid in (1, 2, 3):
            snapshot = residency.snapshot_locked(pid, cache)
            ticket = H1Ticket(pid, snapshot, object(), threading.Event(), None, 64,
                              time.perf_counter(), state='copying', fenced=True)
            prefetch.tickets[pid] = residency.candidates[pid] = ticket
            prefetch.reserved_bytes += 64
        prefetch.tickets[1].copy_done.set()
        abandoned = prefetch.abandon_unclaimed(keep_ready=(1,))
        self.assertEqual(abandoned, 128)
        self.assertIn(1, residency.candidates)
        claimed = prefetch.claim(1, prefetch.tickets[1].snapshot)
        self.assertIsNotNone(claimed)
        self.assertEqual(prefetch.tickets[1].state, 'claimed')
        self.assertNotIn(2, residency.candidates)
        self.assertNotIn(3, residency.candidates)
        self.assertEqual(prefetch.tickets[2].state, 'draining')
        prefetch.tickets[2].copy_done.set()
        prefetch.retire(prefetch.tickets[2])
        prefetch.tickets[3].copy_done.set()
        prefetch.retire(prefetch.tickets[3])
        self.assertEqual(prefetch.reserved_bytes, 64)
