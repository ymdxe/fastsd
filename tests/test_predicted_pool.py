"""Prediction, WRR admission and real CPU target forward boundaries."""

from contextlib import ExitStack
from types import SimpleNamespace
import queue
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from src.fastsd_scheduler import (
    WorkItem, commit_admission_plan, plan_iteration, reserve_admission_plan,
)
from src.predicted_pool import PredictedPools


def make(key, kind="verify", category="short", tokens=4, lag=0, **kwargs):
    req = dict(task_type=kind, proc_id=key, gamma=tokens, prompt_len=tokens,
               server_enqueue_monotonic=1., lag=lag, **kwargs)
    return WorkItem.from_request(req, category, work_id=key)


def refresh(pool, *items, **kw):
    pending = {item.work_id: item for item in items}
    return pool.refresh(pending, cursor=0, now=2, accept_stats={}, category_for=lambda i: i.category, **kw)


def schedule(pool, budget=128, ready=None, cursor=0, **kw):
    available = pool.available()
    return pool.plan({i.work_id: i for i in available}, available if ready is None else ready,
                     cursor=cursor, cycle=0, token_budget=budget, **kw)


class PoolTests(unittest.TestCase):
    def test_fifo_pool_uses_arrival_at_both_boundaries(self):
        pool = PredictedPools(2, fifo=True)
        a, b, c = make("a"), make("b", category="long"), make("c")
        b.request["server_enqueue_monotonic"] = 0.5
        with patch("src.predicted_pool.compute_priority_score", side_effect=AssertionError("rescored")):
            refresh(pool, c, a, b)
            self.assertEqual(pool.available(), [b, a])
            self.assertEqual(schedule(pool, ready=[a, b]).selected_work_ids, ["b", "a"])
            plan = schedule(pool, budget=4)
            pool.started(plan)
            b.finished = True
            refresh(pool, a, c)
            self.assertEqual(schedule(pool, ready=[c]).selected_work_ids, [])
            self.assertEqual(schedule(pool).selected_work_ids, ["a", "c"])

    def test_history_includes_finished_cancelled_and_late_arrivals(self):
        pool = PredictedPools(3)
        a, b, c, d, e, f, g = [make(key) for key in "abcdefg"]
        refresh(pool, a, b)
        plan = schedule(pool, budget=4)
        reserve_admission_plan(plan)
        self.assertEqual(plan.selected_work_ids, ["a"])
        self.assertEqual([m.item for m in refresh(pool, a, b, c, d)], [c])
        pool.started(plan)
        commit_admission_plan(plan)
        b.cancel_pending = True
        newly = refresh(pool, b, c, d, e, f, g)
        self.assertEqual([m.item for m in newly], [d, e, f])
        self.assertEqual([m.slot for m in newly], [1, 2, 3])
        self.assertEqual(pool.tail["verify"].number, 2)
        self.assertEqual(pool.members["c"].generation.admitted, 3)
        self.assertEqual(schedule(pool, ready=[c, d, e]).selected_work_ids, ["c", "d", "e"])

    def test_two_generations_only_and_rollover_at_forward_start(self):
        pool = PredictedPools(3)
        a, b, c = make("a"), make("b", lag=5), make("c", category="long")
        refresh(pool, a, b, c)
        first = schedule(pool, budget=4)
        reserve_admission_plan(first)
        pool.started(first)
        d, e, f = make("d", lag=.2), make("e"), make("f", lag=.4)
        g, h, i = (make(k) for k in "ghi")
        rows = [a, b, c, d, e, f]
        refresh(pool, *rows)
        commit_admission_plan(first)
        rows.extend([g, h, i])
        self.assertEqual(refresh(pool, *rows), [])
        # Neither a much higher score nor a preferred WRR bucket jumps
        # ahead of the old generation, even across a bucket boundary.
        second = schedule(pool)
        self.assertEqual(second.selected_work_ids, ["b", "c", "e"])
        reserve_admission_plan(second)
        self.assertEqual(refresh(pool, *rows), [])
        self.assertEqual(pool.tail["verify"].number, 2)
        pool.started(second)
        self.assertEqual([m.item for m in refresh(pool, *rows)], [g, h, i])
        self.assertEqual({m.generation.number for m in pool.members.values()}, {2, 3})
        self.assertEqual(pool.current_ids()["verify"], {"d", "f"})
        commit_admission_plan(second)
        self.assertEqual(schedule(pool).selected_work_ids, ["d", "f", "g"])

    def test_cold_head_allows_ready_successors_but_keeps_priority_on_return(self):
        pool = PredictedPools(2)
        a, b = make("a"), make("b", lag=5)
        refresh(pool, a, b)
        first = schedule(pool, budget=4)
        pool.started(first)
        commit_admission_plan(first)
        c, d, p = make("c"), make("d"), make("p", "prefill")
        refresh(pool, b, c, d, p)
        self.assertEqual(schedule(pool, ready=[c, d]).selected_work_ids, ["c", "d"])
        self.assertEqual(schedule(pool, admit_kv=lambda item, sl: item is not b).selected_work_ids, ["p"])
        self.assertEqual(schedule(pool, demand=True).selected_work_ids, ["b"])
        second = schedule(pool, budget=1)
        pool.started(second)
        commit_admission_plan(second)
        refresh(pool, b, c, d, p)
        self.assertEqual(pool.current_ids()["verify"], {"b"})
        self.assertEqual(schedule(pool, ready=[c, d]).selected_work_ids, ["c", "d"])
        self.assertEqual(schedule(pool, ready=[b, c, d]).selected_work_ids, ["b", "c"])
        second = schedule(pool, ready=[c], budget=4)
        pool.started(second)
        commit_admission_plan(second)
        self.assertEqual(refresh(pool, b, d, p, make("e")), [])
        self.assertEqual(schedule(pool, ready=[d, b]).selected_work_ids, ["b", "d"])

    def test_no_successor_prediction_if_last_row_uses_remaining_budget(self):
        pool = PredictedPools(2)
        a, b, c, d, e = [make(key) for key in "abcde"]
        refresh(pool, a, b)
        first = schedule(pool, budget=4)
        pool.started(first)
        commit_admission_plan(first)
        refresh(pool, b, c, d, e)
        last = schedule(pool, budget=4)
        self.assertEqual(last.selected_work_ids, ["b"])
        reserve_admission_plan(last)
        pool.started(last)
        self.assertEqual(refresh(pool, b, c, d, e), [])
        self.assertNotIn("e", pool.members)
        commit_admission_plan(last)
        next_plan = schedule(pool, budget=4)
        self.assertEqual(next_plan.selected_work_ids, ["c"])
        reserve_admission_plan(next_plan)
        pool.started(next_plan)
        self.assertEqual([m.item for m in refresh(pool, c, d, e)], [e])

    def test_cancelled_lookahead_does_not_skip_a_live_generation(self):
        pool = PredictedPools(2)
        a, b, c, d, e = [make(key) for key in "abcde"]
        refresh(pool, a, b)
        first = schedule(pool, budget=4)
        pool.started(first)
        commit_admission_plan(first)
        refresh(pool, b, c, d)
        c.cancel_pending = d.cancel_pending = True
        self.assertEqual(refresh(pool, b, c, d, e), [])
        self.assertEqual(pool.tail["verify"].number, 2)
        last = schedule(pool)
        reserve_admission_plan(last)
        pool.started(last)
        self.assertEqual([m.item for m in refresh(pool, b, e)], [e])
        self.assertEqual(pool.tail["verify"].number, 3)

    def test_fused_validate_gates_follow_pool_phase_not_execution_type(self):
        pool = PredictedPools(2)
        a, b, c, d = [make(k, validate_chain=True, prompt=[1], validate_tokens=5,
                           validate_kv_bytes=10) for k in "abcd"]
        v = make("v", validate_chain=True, validate_tokens=5, validate_kv_bytes=5)
        refresh(pool, a, b)
        first = schedule(pool, budget=5)
        pool.started(first)
        commit_admission_plan(first)
        refresh(pool, b, c, d, v)
        # Without a ready P predecessor the frozen WRR scores decide.
        self.assertEqual(schedule(pool, ready=[c, d, v]).selected_work_ids, ["c", "d"])
        self.assertEqual(schedule(pool, ready=[b, c, d]).selected_work_ids, ["b", "c"])
        self.assertEqual(schedule(pool, ready=[b, c, d, v], validate_kv_budget=15).selected_work_ids,
                         ["b", "v"])

    def test_underfull_started_tail_fills_historical_slots_first(self):
        pool = PredictedPools(3)
        a, b, c, d = [make(key) for key in "abcd"]
        refresh(pool, a)
        plan = schedule(pool)
        pool.started(plan)
        commit_admission_plan(plan)
        self.assertEqual([(m.generation.number, m.slot) for m in refresh(pool, b, c, d)],
                         [(1, 2), (1, 3), (2, 1)])
        self.assertEqual(pool.tail["verify"].admitted, 1)

    def test_cancellation_timing_and_session_reuse(self):
        pool = PredictedPools(1)
        a = make("a", "prefill", timing_required=True)
        b = make("b", "prefill")
        self.assertEqual(refresh(pool, a), [])
        a.request["timing_ready"] = True
        refresh(pool, a, b)
        self.assertEqual(pool.available(), [a])
        a.cancel_pending = True
        refresh(pool, a, b)
        self.assertEqual(pool.available(), [b])
        self.assertEqual(pool.tail["prefill"].number, 2)
        other = make("other")
        other.proc_id = b.proc_id
        self.assertEqual(refresh(pool, b, other), [])
        self.assertEqual(refresh(pool, other, reserved_pids={b.proc_id}), [])
        self.assertEqual([m.item for m in refresh(pool, other)], [other])

    def test_freeze_skip_cold_and_partial_bridge(self):
        pool = PredictedPools(3)
        cold, hot, low = make("c"), make("h", lag=.2, has_bridge_token=True), make("l", lag=.8)
        refresh(pool, cold, hot, low)
        hot.request["lag"] = 10
        with patch("src.predicted_pool.compute_priority_score", side_effect=AssertionError("rescored pool")), \
             patch("src.fastsd_scheduler.compute_priority_score", side_effect=AssertionError("rescored dispatch")):
            refresh(pool, cold, hot, low)
            plan = schedule(pool, budget=3, ready=[low, hot])
            self.assertEqual(plan.selected_work_ids, ["h"])
            self.assertEqual(plan.verify_slices[0].draft_token_count, 2)
            reserve_admission_plan(plan)
            pool.started(plan)
            refresh(pool, cold, hot, low)
            self.assertNotIn(hot, pool.available())
            commit_admission_plan(plan)
            refresh(pool, cold, hot, low)
            nxt = schedule(pool)
            self.assertEqual(nxt.selected_work_ids, ["c", "h", "l"])
            self.assertEqual((nxt.verify_slices[1].offset, nxt.verify_slices[1].forward_token_count), (2, 2))
            self.assertEqual(pool.members["h"].slot, 2)

    def test_first_validate_overrides_higher_scored_verifies_after_two_wrr_cycles(self):
        pool = PredictedPools(10)
        prompt = make("p", validate_chain=True, prompt=[1]*8, validate_tokens=12,
                      has_bridge_token=True, local_prefill_s=1)
        cursor = cycle = 0
        for round_id in range(3):
            rows = [prompt] + [make(f"{round_id}-{i}", validate_chain=True, prompt=None,
                                    validate_tokens=5, has_bridge_token=True) for i in range(10)]
            refresh(pool, *rows)
            plan = pool.plan({x.work_id: x for x in rows}, pool.available(),
                             cursor=cursor, cycle=cycle, token_budget=128)
            if round_id < 2:
                self.assertNotIn("p", plan.selected_work_ids)
            else:
                self.assertEqual(plan.selected_work_ids[0], "p")
                self.assertFalse(plan.prefill_slices)
                self.assertEqual(plan.verify_slices[0].forward_token_count, 12)
            pool.started(plan)
            commit_admission_plan(plan)
            cursor, cycle = plan.next_wrr_cursor, plan.next_cycle
            self.assertEqual(prompt.missed_cycles, (1, 2, 0)[round_id])
            self.assertTrue(all(x.missed_cycles == 0 for x in rows[1:]))
        self.assertTrue(prompt.finished)

    def test_overdue_long_validate_keeps_visit_when_remaining_budget_is_short(self):
        for budget, kv in ((64, 0), (256, 100)):
            pool = PredictedPools(10)
            prompt = make("p", category="long", validate_chain=True, prompt=[1]*128,
                          validate_tokens=132, validate_kv_bytes=80, lag=1)
            prompt.missed_cycles = 2
            rows = [make(str(i), validate_chain=True, validate_tokens=5, validate_kv_bytes=5)
                    for i in range(10)]
            refresh(pool, prompt, *rows)
            plan = schedule(pool, budget=budget, validate_kv_budget=kv)
            self.assertEqual(plan.next_wrr_cursor, 9)
            self.assertEqual(plan.slots_consumed, 9)
            pool.started(plan)
            commit_admission_plan(plan)
            retry = schedule(pool, budget=budget, validate_kv_budget=kv, cursor=plan.next_wrr_cursor)
            self.assertEqual(retry.selected_work_ids[0], "p")

    def test_fifo_does_not_backfill_around_an_older_prompt(self):
        pool = PredictedPools(3, fifo=True)
        a, b, c = [make(key, validate_chain=True, validate_tokens=n,
                        prompt=[1]*8 if key == "b" else None) for key, n in zip("abc", (5, 12, 5))]
        refresh(pool, a, b, c)
        self.assertEqual(schedule(pool, budget=10).selected_work_ids, ["a"])

    def test_wrr_matches_original_overdue_and_backfill(self):
        pool = PredictedPools(10)
        rows = [make(f"{kind}{cat}{k}", kind, cat, lag=k / 10)
                for kind in ("prefill", "verify") for cat in ("short", "mid", "long") for k in range(4)]
        rows[0].missed_cycles = 2
        refresh(pool, *rows)
        self.assertEqual(len(pool.available()), 20)
        queues = {"prefill": {}, "verify": {}}
        for item in pool.available():
            queues[item.task_type].setdefault(item.category, []).append(item)
        for cursor in range(10):
            expected = plan_iteration(queues, 21, max_num_seqs=10, wrr_cursor=cursor, now=2, backfill=True)
            actual = pool.plan({r.work_id: r for r in rows}, pool.available(), cursor=cursor, cycle=0, token_budget=21)
            self.assertEqual(actual.ordered_slices, expected.ordered_slices)
            self.assertEqual(actual.next_wrr_cursor, expected.next_wrr_cursor)
        self.assertEqual(schedule(pool).selected_work_ids[0], rows[0].work_id)

    def test_capacity_in_requests_and_real_kv_budget(self):
        pool = PredictedPools(128)
        rows = [make(str(i), tokens=16) for i in range(256)]
        refresh(pool, *rows)
        self.assertEqual(len(pool.available()), 128)
        self.assertEqual(schedule(pool, budget=32).slots_consumed, 2)
        self.assertEqual(schedule(pool, budget=4096).slots_consumed, 128)
        self.assertEqual(schedule(pool, demand=True).slots_consumed, 1)
        plan = schedule(pool, budget=32, admit_kv=lambda item, sl: item.work_id != "1")
        self.assertEqual(plan.selected_work_ids, ["0", "2"])

    def test_validate_keeps_atomic_rows_and_two_pools(self):
        pool = PredictedPools(2)
        first, a, b = [make(key, validate_chain=True, prompt=[2]*8 if key == "p" else None,
                             validate_tokens=12 if key == "p" else 5, validate_kv_bytes=cost)
                       for key, cost in (("p", 10), ("a", 20), ("b", 5))]
        refresh(pool, first, a, b)
        self.assertEqual(pool.tail["prefill"].admitted, 1)
        self.assertEqual(pool.tail["verify"].admitted, 2)
        plan = schedule(pool, budget=17, validate_kv_budget=15)
        self.assertEqual(plan.selected_work_ids, ["p", "b"])
        self.assertEqual(len(plan.verify_slices), 2)
        self.assertEqual(plan.used_tokens, 17)


class ReportingTests(unittest.TestCase):
    def test_pool_events_and_target_verification(self):
        from scripts.zjh_ab.final_report import check_target_scheduler, pool_window_metrics

        spec = dict(method="fastsd_validate_predicted_pool", predicted_pool=True, batch_size=4,
                    prefill_protocol="validate_chain", verify_method="rejection",
                    kv_victim_policy="cost_minus_idle_descending")
        observed = dict(spec, continuous_batching=True, pool_capacity=4, batch_planner="robin",
                        kv_residency={"victim_policy": "cost_minus_idle_descending"})
        self.assertFalse(check_target_scheduler(spec, observed))
        self.assertTrue(check_target_scheduler(spec, dict(observed, pool_capacity=2)))
        off = dict(spec, method=spec["method"] + "_no_prefetch", kv_restore_mode="demand_only")
        disabled = dict(observed, **off, kv_prefetch_requested=False, kv_prefetch_implementation="disabled",
                        prefetch_intents_issued=0, prefetch_ready_hit=0, prefetch_copy_count=0, prefetch_bytes=0)
        self.assertFalse(check_target_scheduler(off, disabled))
        self.assertTrue(check_target_scheduler(off, dict(disabled, prefetch_bytes=1024)))
        self.assertTrue(check_target_scheduler(off, dict(disabled, kv_prefetch_requested=True)))
        for victim in ("lru", "random"):
            pool_variant = dict(spec, method=f"fastsd_validate_predicted_pool_{victim}",
                                kv_victim_policy=victim)
            pool_actual = dict(observed, kv_residency={"victim_policy": victim})
            self.assertFalse(check_target_scheduler(pool_variant, pool_actual))
            self.assertTrue(check_target_scheduler(pool_variant, dict(pool_actual, method=pool_variant["method"])))
        fastsd_spec = dict(spec, method="fastsd")
        fastsd_actual = dict(observed, method="fastsd")
        self.assertFalse(check_target_scheduler(fastsd_spec, fastsd_actual))
        self.assertTrue(check_target_scheduler(fastsd_spec, dict(fastsd_actual, prefill_protocol="x")))
        events = [
            dict(kind="plan_built", plan_kind="lookahead_pool",
                 pool_entries=[["a", "prefill", 1, 1, "long", 1.], ["b", "verify", 2, 1, "short", .7]]),
            dict(kind="plan_built", plan_kind="admission", pool_prefill_selected=1, selected_count=2,
                 pool_demand=False, pool_cold_backfill=1),
            dict(kind="target_batch_done", start_ns=0, end_ns=10, requests=[]),
            dict(kind="target_queue", enqueued_ns=12, launched_ns=30),
            dict(kind="target_queue", enqueued_ns=18, launched_ns=30),
            dict(kind="kv_rebalance", reason="prefetch_budget", mono_ns=35, duration_ms=20e-6),
            dict(kind="target_batch_done", start_ns=30, end_ns=40, requests=[]),
        ]
        stats = pool_window_metrics(events, True)
        self.assertEqual(stats["window_pool_mixed_batches"], 1)
        self.assertEqual(stats["window_pool_verify_admissions"], 1)
        self.assertEqual(stats["window_pool_prefill_admissions"], 1)
        self.assertEqual(stats["window_pool_demand_batches"], 0)
        self.assertEqual(stats["window_pool_cold_backfill_rows"], 1)
        self.assertEqual(stats["window_queued_gap_s"], 18e-9)
        self.assertEqual(stats["window_queued_gap_prefetch_s"], 15e-9)
        self.assertEqual(stats["window_batches_during_prefetch"], 1)
        self.assertIsNone(pool_window_metrics(events, False)["window_pool_mixed_batches"])


class TargetPoolTests(unittest.TestCase):
    def test_ingress_while_forward_running_and_mixed_dispatch(self):
        from cloud.cloud_service import CloudTargetWorker
        from src import engine
        from src.util import parse_arguments
        from transformers import LlamaConfig, LlamaForCausalLM

        with tempfile.TemporaryDirectory() as root, ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", ["test", "--exp_name", root,
                "--server_sched_mode", "fastsd", "--target_device", "cpu", "--predicted_pool",
                "--batch_size", "2", "--token_budget", "32", "--no-enable_latency_priority"]))
            args = parse_arguments()
            args.vocab_size, args.eos_token_ids = 32, []
            worker = CloudTargetWorker(args)
            model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)).eval()
            worker._load_target_model_for_service = lambda *_: model
            worker._maybe_start_energy_service = lambda: None
            inbox = queue.Queue()
            arrivals = threading.Event()
            forwards, responses = [], {}
            original = PredictedPools.refresh
            forward = engine.varlen_generate

            def observe(self, pending, **kw):
                members = original(self, pending, **kw)
                if any(m.item.proc_id == 3 for m in members):
                    arrivals.set()
                return members

            def send(pid):
                inbox.put(dict(proc_id=pid, task_type="prefill", draft_output=[1, 2], prefix_len=2))

            def run(*args, **kw):
                forwards.append(list(args[3]))
                if len(forwards) == 1:
                    self.assertEqual(len(args[3]), 2)
                    send(3)
                    self.assertTrue(arrivals.wait(5), "new pool not opened during forward")
                return forward(*args, **kw)

            def publish(relay):
                nonlocal inbox
                inbox = relay.queue
                send(1)
                send(2)

            def reply(key, payload):
                self.assertNotIn("error", payload)
                self.assertNotIn(key, responses)
                responses[key] = payload
                if key == 1:
                    inbox.put(dict(proc_id=1, response_key="v", task_type="verify", draft_output=[1, 2, 3],
                                   prefix_len=2, gamma=1))
                if len(responses) == 4:
                    inbox.put(None)

            class Routes:
                def __getitem__(self, key):
                    return SimpleNamespace(put=lambda payload: reply(key, payload))

            stack.enter_context(patch.object(engine.IngressRelay, "start", publish))
            stack.enter_context(patch.object(engine.IngressRelay, "close"))
            stack.enter_context(patch.object(PredictedPools, "refresh", observe))
            stack.enter_context(patch.object(engine, "varlen_generate", run))
            worker.run_target_process_batching(SimpleNamespace(pad_token_id=0), inbox, Routes())
            self.assertEqual(forwards, [[1, 2], [1, 3]])
            metrics = worker.last_generation_metrics["fastsd_scheduler"]
            self.assertEqual(metrics["pool_prefill_generations"], 2)
            self.assertEqual(metrics["pool_prefill_admissions"], 3)
            self.assertEqual(metrics["pool_verify_admissions"], 1)
            self.assertEqual(metrics["device_ready_idle_demand_plans"], 0)

    def test_incremental_h1_dispatches_before_slowest_copy(self):
        self.check_h1(all_cold=False)

    def test_ready_forward_bypasses_blocked_h1_submission(self):
        self.check_h1(all_cold=False, block_submit=True)

    def test_all_cold_starts_first_copy_before_submitting_the_rest(self):
        self.check_h1(all_cold=True)

    def test_no_prefetch_admits_cold_rows_with_hot_peers_and_when_all_cold(self):
        for cold in (False, True):
            with self.subTest(all_cold=cold):
                self.check_h1(all_cold=cold, prefetch=False)

    def check_h1(self, *, all_cold, prefetch=True, block_submit=False):
        """Real CPU forwards and H1 tickets, with controlled DMA completion."""
        from unittest.mock import MagicMock, Mock
        from cloud.cloud_service import CloudTargetWorker
        from src import engine
        from src.minimal_prefetch import H1Ticket
        from src.util import parse_arguments
        from transformers import LlamaConfig, LlamaForCausalLM

        with tempfile.TemporaryDirectory() as root, ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", ["test", "--exp_name", root,
                "--server_sched_mode", "fastsd", "--target_device", "cpu", "--predicted_pool",
                "--batch_size", "3", "--token_budget", "32", "--no-enable_latency_priority",
                "--kv_residency_budget_mb", "1", "--kv_prefetch_mb", "1",
                "--kv_prefetch" if prefetch else "--no-kv_prefetch"]))
            args = parse_arguments()
            args.vocab_size, args.eos_token_ids = 32, []
            worker = CloudTargetWorker(args)
            model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)).eval()
            worker._load_target_model_for_service = lambda *_: model
            worker._maybe_start_energy_service = lambda: None
            manager = engine.ResidencyManager(budget_bytes=2**20)
            runtime = MagicMock()
            runtime.mem_get_info.return_value = (2**30, 2**30)
            transfers = engine.CacheTransferManager(model.device)
            if prefetch:
                transfers.enabled, transfers.runtime = True, runtime
                stack.enter_context(patch.object(engine, "accelerator_runtime", return_value=runtime))
                stack.enter_context(patch.object(engine, "is_accelerator", return_value=True))
            else:
                stack.enter_context(patch.object(engine, "H1Prefetcher", side_effect=AssertionError("H1 enabled")))
                stack.enter_context(patch.object(engine, "KVPrefetchWorker", side_effect=AssertionError("legacy enabled")))
            stack.enter_context(patch.object(engine, "CacheTransferManager", return_value=transfers))
            stack.enter_context(patch.object(engine, "ResidencyManager", return_value=manager))
            driver = Mock()
            driver.describe.return_value = 128
            driver.allocate.side_effect = lambda pid, snapshot, size, at: H1Ticket(
                pid, snapshot, snapshot.cache, threading.Event(), None, size, at)
            driver.ready.side_effect = lambda ticket: ticket.copy_done.is_set()
            driver.copy_ms.return_value = 1.
            driver.consume.side_effect = lambda ticket, stream: ticket.destination_cache
            submitted, responses, forwards = {}, {}, []
            second_ready = threading.Event()
            next_forward = threading.Event()
            slow = 2 if all_cold else 1
            fast = 3 if all_cold else 2

            def submit(ticket, **kwargs):
                self.assertNotIn(ticket.pid, submitted)
                submitted[ticket.pid] = ticket
                if ticket.pid != slow:
                    ticket.copy_done.set()
                if block_submit and ticket.pid == slow:
                    second_ready.set()
                    self.assertTrue(next_forward.wait(5), "scheduler waited for speculative submission")
                elif not block_submit and ticket.pid == fast:
                    second_ready.set()
            driver.submit.side_effect = submit
            stack.enter_context(patch.object(engine, "CudaH1Copy", return_value=driver))
            forward = engine.varlen_generate

            def run(*args, **kw):
                forwards.append(list(args[3]))
                if prefetch and len(forwards) == 2:
                    self.assertTrue(second_ready.wait(5), "missing overlap with current forward")
                if prefetch and len(forwards) == 3:
                    self.assertEqual(forwards[-1], [fast])
                    self.assertFalse(submitted[slow].copy_done.is_set())
                    next_forward.set()
                    submitted[slow].copy_done.set()
                return forward(*args, **kw)

            inbox = queue.Queue()

            def publish(relay):
                nonlocal inbox
                inbox = relay.queue
                for pid in (1, 2, 3):
                    inbox.put(dict(proc_id=pid, task_type="prefill", draft_output=[1, 2], prefix_len=2))

            def reply(key, payload):
                self.assertNotIn("error", payload)
                responses[key] = payload
                if len(responses) == 3:
                    for pid in ((1, 2, 3) if all_cold else (1, 2)):
                        # Simulate an older evicted cache. A just-used row is
                        # otherwise protected through its own execution tick.
                        manager.force_state(pid, engine.CPU_RESIDENT)
                        manager.unprotect(pid)
                    for pid in ((2, 1, 3) if block_submit else (1, 2, 3)):
                        inbox.put(dict(proc_id=pid, response_key=f"v{pid}", task_type="verify",
                                       draft_output=[1, 2, 3], prefix_len=2, gamma=1))
                if len(responses) == 6:
                    inbox.put(None)

            class Routes:
                def __getitem__(self, key):
                    return SimpleNamespace(put=lambda payload: reply(key, payload))

            stack.enter_context(patch.object(engine.IngressRelay, "start", publish))
            stack.enter_context(patch.object(engine.IngressRelay, "close"))
            stack.enter_context(patch.object(engine, "varlen_generate", run))
            worker.run_target_process_batching(SimpleNamespace(pad_token_id=0), inbox, Routes())
            metrics = worker.last_generation_metrics["fastsd_scheduler"]
            if not prefetch:
                self.assertEqual(forwards, [[1, 2, 3], [1, 2, 3]])
                self.assertFalse(metrics["pool_ready_first"])
                self.assertEqual(metrics["device_ready_idle_demand_plans"], 0)
                self.assertEqual(metrics["method"], "fastsd_predicted_pool_no_prefetch")
                self.assertEqual(metrics["prefetch_demand_miss"], 3 if all_cold else 2)
                self.assertEqual(metrics["kv_restore_mode"], "demand_only")
                self.assertEqual(metrics["prefetch_intents_issued"], 0)
                driver.submit.assert_not_called()
                return
            self.assertEqual(forwards, [[1, 2, 3], [1 if all_cold else 3], [fast], [slow]])
            self.assertEqual(metrics["prefetch_ready_hit"], 3 if all_cold else 2)
            self.assertEqual(metrics["prefetch_demand_miss"], 0)
            self.assertEqual(metrics["prefetch_copy_count"], 3 if all_cold else 2)
            self.assertTrue(metrics["h1_separate_budget"])
            self.assertEqual(metrics["prefetch_async_failed"], 0)
            driver.finish.assert_not_called()
