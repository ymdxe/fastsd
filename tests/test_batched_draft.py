"""Offline unit and integration tests for the work-conserving batched edge draft engine."""

from __future__ import annotations

from collections import defaultdict
import concurrent.futures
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
from unittest.mock import patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM

try:
    from transformers import Qwen3Config, Qwen3ForCausalLM
except ImportError:  # older transformers without Qwen3
    Qwen3Config = None
    Qwen3ForCausalLM = None

from cloud.cloud_service import CloudTargetWorker
from edge.edge import EdgeRunner, _timed_local_draft_generate
from src.arrival import (
    effective_min_gap_s,
    interleaved_slot_order,
    paced_arrival_schedule,
    paced_series_offsets,
)
from src.batched_draft import (
    BatchedDraftEngine,
    BatchedKVCacheProxy,
    SharedSlotStream,
    parse_cpulist,
    partition_proc_ids,
    pin_worker_numa,
)
from src.kvcache import KVCacheModel
from src.kvcache_varlen import supports_varlen_model
from src.speculative_sampling import (
    draft_distribution,
    encode_sparse_block,
    make_generator,
    sparse_block_from_dense,
    validate_candidate_support,
)
from src.util import norm_logits, parse_arguments


def _tiny_llama(seed: int = 7) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            pad_token_id=0,
            eos_token_id=31,
        )
    ).eval()


def _tiny_qwen3(seed: int = 11):
    torch.manual_seed(seed)
    return Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            pad_token_id=0,
            eos_token_id=31,
        )
    ).eval()


class _OpaqueWrapper(torch.nn.Module):
    """Wrapper hidden from supports_varlen_model to exercise the padded fallback."""

    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__()
        self.inner = inner
        self.config = inner.config

    @property
    def device(self) -> torch.device:
        return self.inner.device

    @property
    def dtype(self) -> torch.dtype:
        return self.inner.dtype

    def forward(self, *args, **kwargs):
        return self.inner(*args, **kwargs)


class _DummyEdgeClient:
    """In-memory per-lane client mirroring EdgeClient's clock/session contract."""

    def __init__(self, rpc_fn, tracker, *, timing_priority: bool = True) -> None:
        self._rpc = rpc_fn
        self._tracker = tracker
        self.timing_priority = timing_priority
        self._clock_lock = threading.RLock()
        self.clock_offset_ns = 0
        self.clock_uncertainty_ns = 0
        self._clock_calibrated_at = None
        self._last_clock_calibration: dict = {}

    def health(self) -> dict:
        return {"status": "ok", "validate_chain": True, "server_sched_mode": "fastsd"}

    def synchronize_clock(self, samples: int = 5) -> dict:
        del samples
        with self._clock_lock:
            self._clock_calibrated_at = time.monotonic()
            self._last_clock_calibration = {"clock_offset_ns": 0, "clock_uncertainty_ns": 0}
        return {"clock_uncertainty_ns": 0, "clock_offset_ns": 0}

    def copy_clock_calibration_from(self, other: _DummyEdgeClient) -> bool:
        with other._clock_lock:
            if other._clock_calibrated_at is None:
                return False
            self.clock_offset_ns = other.clock_offset_ns
            self.clock_uncertainty_ns = other.clock_uncertainty_ns
            self._clock_calibrated_at = other._clock_calibrated_at
        return True

    def reset_transport_stats(self) -> None:
        return None

    def snapshot_transport_stats(self) -> dict:
        return {
            "request_bytes": 0,
            "response_bytes": 0,
            "rpc_count": 0,
            "retry_count": 0,
            "replayed_count": 0,
            "last_error": None,
        }

    def init_session(self) -> str:
        return self._tracker.open_session()

    def release_session(self, session_id: str) -> dict:
        self._tracker.close_session(session_id)
        return self._rpc(session_id, {"control_type": "session_release"})

    def verify(self, **request):
        resp = self._rpc(request["session_id"], dict(request, task_type="verify"))
        resp.update(cloud_arrival_time_ns=1, cloud_send_time_ns=2)
        return resp, 0.02

    def close(self) -> None:
        return None


class _SessionTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next = 0
        self.active: set[str] = set()
        self.max_concurrent = 0
        self.total_opened = 0

    def open_session(self) -> str:
        with self._lock:
            sid = f"sess-{self._next}"
            self._next += 1
            self.active.add(sid)
            self.total_opened += 1
            self.max_concurrent = max(self.max_concurrent, len(self.active))
            return sid

    def close_session(self, sid: str) -> None:
        with self._lock:
            self.active.discard(sid)


class BatchedDraftTests(unittest.TestCase):
    def _assert_matches_unbatched(self, model: torch.nn.Module, *, expect_varlen: bool) -> None:
        prompts = [
            torch.tensor([[1, 2, 3]], dtype=torch.long),
            torch.tensor([[4, 5, 6, 7, 8, 9, 10]], dtype=torch.long),
            torch.tensor([[2, 9, 4, 11, 3]], dtype=torch.long),
            torch.tensor([[6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11]], dtype=torch.long),
        ]
        seeds = [101, 202, 303, 404]
        gamma = 4
        temp, top_k = 0.9, 4

        refs = []
        for prompt, seed in zip(prompts, seeds):
            ref_cache = KVCacheModel(
                model, temp, top_k, 0.0,
                generator=make_generator(seed, "cpu"),
                exact_top_k=True,
                bounded_probabilities=True,
            )
            ref_cache.vocab_size = 32
            out, rows = ref_cache.generate_with_probs(prompt.clone(), gamma)
            refs.append((out, rows))

        barrier = threading.Barrier(len(prompts))
        results: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(prompts)
        errors: list[BaseException] = []

        with BatchedDraftEngine(
            model,
            vocab_size=32,
            temperature=temp,
            top_k=top_k,
            top_p=0.0,
            exact_top_k=True,
            max_batch_size=len(prompts),
            wait_ms=80.0,
            token_budget=256,
        ) as engine:
            self.assertEqual(engine.use_varlen, expect_varlen)

            def worker(idx: int) -> None:
                try:
                    proxy = BatchedKVCacheProxy(
                        engine, f"slot-{idx}", generator=make_generator(seeds[idx], "cpu")
                    )
                    barrier.wait(timeout=5.0)
                    out, rows = proxy.generate_with_probs(prompts[idx].clone(), gamma)
                    results[idx] = (out, rows)
                    proxy.reset()
                except BaseException as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(prompts))]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=15.0)
            stats = engine.stats()

        self.assertEqual(errors, [])
        self.assertGreaterEqual(stats["max_observed_batch"], 2)
        for idx, (ref_out, ref_rows) in enumerate(refs):
            got = results[idx]
            self.assertIsNotNone(got)
            out, rows = got
            self.assertEqual(out.tolist(), ref_out.tolist(), f"token mismatch on slot {idx}")
            torch.testing.assert_close(rows, ref_rows, atol=1e-4, rtol=1e-4)
            # Exact top-k support must hold at most top_k nonzero probabilities per row.
            self.assertTrue(((rows > 0).sum(dim=-1) <= top_k).all())
            sparse_ids, sparse_probs = sparse_block_from_dense(rows, top_k)
            encoded = encode_sparse_block(sparse_ids, sparse_probs)
            self.assertTrue(encoded)
            prompt_len = prompts[idx].shape[1]
            validate_candidate_support(out[0, prompt_len:], sparse_ids, sparse_probs)

    def test_varlen_equivalence_llama(self) -> None:
        model = _tiny_llama()
        self.assertTrue(supports_varlen_model(model))
        self._assert_matches_unbatched(model, expect_varlen=True)

    @unittest.skipIf(Qwen3ForCausalLM is None, "transformers build has no Qwen3ForCausalLM")
    def test_varlen_equivalence_qwen3(self) -> None:
        model = _tiny_qwen3()
        self.assertTrue(supports_varlen_model(model))
        self._assert_matches_unbatched(model, expect_varlen=True)

    def test_padded_fallback_equivalence(self) -> None:
        wrapped = _OpaqueWrapper(_tiny_llama(seed=19))
        self.assertFalse(supports_varlen_model(wrapped))
        self._assert_matches_unbatched(wrapped, expect_varlen=False)

    def test_mixed_sample_next_rollback_and_cached_boundary(self) -> None:
        model = _tiny_llama(seed=23)
        p0 = torch.tensor([[1, 3, 5, 7]], dtype=torch.long)
        p1 = torch.tensor([[2, 4, 6, 8, 10]], dtype=torch.long)

        ref0 = KVCacheModel(model, 0.8, 3, 0.0, generator=make_generator(77, "cpu"), exact_top_k=True, bounded_probabilities=True)
        ref0.vocab_size = 32
        ref_out0, _ = _timed_local_draft_generate(ref0, p0.clone(), 4)
        ref_rows0 = ref0.probability_rows(p0.shape[1] - 1, p0.shape[1] + 3)[0].clone()
        # Roll back two speculative tokens, keep accepted boundary, and continue.
        ref0.rollback(5)
        ref_cont0, ref_cont_rows0 = ref0.generate_with_probs(ref_out0[:, :6].clone(), 2)
        # Cached-boundary query (cached_len == input_len == 7).
        ref_hit0, _ = ref0.generate_with_probs(ref_cont0[:, :7].clone(), 1)

        with BatchedDraftEngine(
            model, vocab_size=32, temperature=0.8, top_k=3, top_p=0.0,
            exact_top_k=True, max_batch_size=4, wait_ms=30.0, token_budget=64,
        ) as engine:
            gen1 = make_generator(88, "cpu")
            gen1_before = gen1.get_state()
            proxy0 = BatchedKVCacheProxy(engine, "s0", generator=make_generator(77, "cpu"))
            proxy1 = BatchedKVCacheProxy(engine, "s1", generator=gen1)

            got_out0, timing0 = _timed_local_draft_generate(proxy0, p0.clone(), 4)
            # Windows monotonic_ns() ticks in ~15.6 ms quanta, so a tiny forward can report 0.0.
            self.assertGreaterEqual(timing0["local_prefill_s"], 0.0)
            self.assertGreaterEqual(timing0["local_decode_per_token_s"], 0.0)
            got_rows0 = proxy0.probability_rows(p0.shape[1] - 1, p0.shape[1] + 3)[0]
            self.assertEqual(got_out0.tolist(), ref_out0.tolist())
            torch.testing.assert_close(got_rows0, ref_rows0, atol=1e-4, rtol=1e-4)

            # Mix sample_next=True on s0 and sample_next=False (greedy) on s1.
            proxy0.rollback(5)
            barrier = threading.Barrier(2)
            out_holder: dict[str, object] = {}

            def run_s0():
                barrier.wait(timeout=5.0)
                out_holder["s0"] = proxy0.generate_with_probs(got_out0[:, :6].clone(), 2)

            def run_s1():
                barrier.wait(timeout=5.0)
                out_holder["s1"] = proxy1.generate_with_probs(p1.clone(), 1, sample_next=False)

            t0 = threading.Thread(target=run_s0)
            t1 = threading.Thread(target=run_s1)
            t0.start(); t1.start(); t0.join(timeout=10.0); t1.join(timeout=10.0)

            got_cont0, got_cont_rows0 = out_holder["s0"]
            got_out1, got_rows1 = out_holder["s1"]
            self.assertEqual(got_cont0.tolist(), ref_cont0.tolist())
            torch.testing.assert_close(got_cont_rows0, ref_cont_rows0, atol=1e-4, rtol=1e-4)
            # Greedy branch must pick argmax without consuming gen1 RNG state.
            self.assertEqual(int(got_out1[0, -1].item()), int(got_rows1[0].argmax().item()))
            self.assertTrue(torch.equal(gen1.get_state(), gen1_before))

            # Cached boundary hit when cached_len == input_len.
            before_hits = engine.stats()["cache_hits"]
            got_hit0, _ = proxy0.generate_with_probs(got_cont0[:, :7].clone(), 1)
            self.assertEqual(engine.stats()["cache_hits"], before_hits + 1)
            self.assertEqual(got_hit0.tolist(), ref_hit0.tolist())

            proxy0.retain_probabilities(6)
            with self.assertRaises(ValueError):
                proxy0.probability_rows(5, 6)
            proxy0.reset()
            proxy1.reset()

    def test_work_conserving_dispatches_immediately_for_single_active_lane(self) -> None:
        model = _tiny_llama(seed=5)
        prompt = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        with BatchedDraftEngine(
            model, vocab_size=32, temperature=0.0, top_k=0, top_p=0.0,
            max_batch_size=16, wait_ms=400.0, token_budget=256,
        ) as engine:
            proxy = BatchedKVCacheProxy(engine, "only")
            # Warm first call so Python/torch setup does not skew timing.
            out = proxy.generate(prompt, 1)
            started = time.monotonic()
            proxy.generate(out, 1)
            elapsed_ms = (time.monotonic() - started) * 1000.0
            proxy.reset()
        self.assertLess(elapsed_ms, 180.0, f"expected immediate dispatch, took {elapsed_ms:.1f} ms")

    def test_normal_priority_over_proactive_and_cancel_drop(self) -> None:
        model = _tiny_llama(seed=29)
        in_gate = threading.Event()
        release_gate = threading.Event()
        first_call = {"seen": False}

        def gate_hook(_mod, _inp, out):
            if not first_call["seen"]:
                first_call["seen"] = True
                in_gate.set()
                release_gate.wait(timeout=5.0)
            return out

        handle = model.lm_head.register_forward_hook(gate_hook)
        try:
            with BatchedDraftEngine(
                model, vocab_size=32, temperature=0.0, top_k=0, top_p=0.0,
                max_batch_size=1, wait_ms=0.0, token_budget=256,
            ) as engine:
                f_blocker = engine.submit_step("blocker", torch.tensor([[1, 2]]), cached_len_hint=0)
                self.assertTrue(in_gate.wait(timeout=5.0))

                cancel_flag = {"done": False}
                f_pro_keep = engine.submit_step("pro_keep", torch.tensor([[1, 2]]), cached_len_hint=0, proactive=True)
                f_pro_drop = engine.submit_step(
                    "pro_drop", torch.tensor([[1, 2]]), cached_len_hint=0,
                    proactive=True, cancel_check=lambda: cancel_flag["done"],
                )
                f_normal = engine.submit_step("normal", torch.tensor([[1, 2]]), cached_len_hint=0, proactive=False)

                order: list[str] = []
                order_lock = threading.Lock()
                for name, fut in (("pro_keep", f_pro_keep), ("normal", f_normal)):
                    fut.add_done_callback(lambda _f, n=name: (order_lock.acquire(), order.append(n), order_lock.release()))

                cancel_flag["done"] = True
                self.assertEqual(engine.notify_cancel(), 1)
                self.assertTrue(f_pro_drop.cancelled())

                release_gate.set()
                f_blocker.result(timeout=5.0)
                f_normal.result(timeout=5.0)
                f_pro_keep.result(timeout=5.0)
                stats = engine.stats()
            self.assertEqual(order, ["normal", "pro_keep"])
            self.assertGreaterEqual(stats["proactive_cancelled"], 1)
        finally:
            handle.remove()

    def test_oversized_prefill_and_anti_starvation(self) -> None:
        model = _tiny_llama(seed=37)
        with BatchedDraftEngine(
            model, vocab_size=32, temperature=0.0, top_k=0, top_p=0.0,
            max_batch_size=4, wait_ms=0.0, token_budget=3, max_decode_only_streak=2,
        ) as engine:
            # Prompt of length 7 exceeds token_budget=3; must still be admitted without deadlock.
            f = engine.submit_step("big", torch.tensor([[1, 2, 3, 4, 5, 6, 7]]), cached_len_hint=0)
            tok, q, new_len, ran, *_ = f.result(timeout=5.0)
            self.assertEqual(new_len, 7)
            self.assertEqual(ran, 7)
            self.assertEqual(q.shape, (1, 32))
            self.assertEqual(tok.shape, (1, 1))

    def test_partition_and_shared_slot_stream(self) -> None:
        slices = partition_proc_ids(32, 3)
        self.assertEqual([len(s) for s in slices], [11, 11, 10])
        self.assertEqual([pid for s in slices for pid in s], list(range(32)))
        self.assertEqual(partition_proc_ids(4, 10), [[0], [1], [2], [3]])

        stream = SharedSlotStream((i, {"sample_id": f"r{i}"}) for i in range(40))
        seen: list[int] = []
        lock = threading.Lock()

        def pull():
            for idx, _row in stream:
                with lock:
                    seen.append(idx)

        threads = [threading.Thread(target=pull) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
        self.assertTrue(stream.exhausted)
        self.assertEqual(sorted(seen), list(range(40)))

    def test_rpc_body_bytes_survive_inflight_and_http_failure(self):
        from edge.edge import EdgeClient
        import requests
        with tempfile.TemporaryDirectory() as folder:
            client = EdgeClient("http://localhost", rpc_directory=folder)
            log = next(Path(folder).glob("rpc-*.jsonl"))
            def fail(url, data, **kwargs):
                sent = json.loads(log.read_text())
                self.assertEqual((sent["kind"], sent["request_bytes"]), ("send", len(data)))
                response = requests.Response()
                response.status_code, response._content = 422, b"bad KV"
                return response
            with patch.object(client.session, "post", side_effect=fail), self.assertRaises(requests.HTTPError):
                client._post("/verify", {"task_id": "x"})
            client.close()
            sent, received = map(json.loads, log.read_text().splitlines())
            self.assertEqual(sent["request_id"], received["request_id"])
            self.assertEqual((received["response_bytes"], received["status"]), (6, 422))

    def test_eval_argument_guards(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(sys, "argv", ["test", "--exp_name", temp, "--edge_batch_size", "1", "--edge_max_inflight_per_slot", "2"]):
                args = parse_arguments()
            runner = object.__new__(EdgeRunner)
            runner.args = args
            runner.is_target_only_ar = False
            runner.tokenizer = None
            with self.assertRaises(ValueError):
                runner.eval()

            with patch.object(sys, "argv", ["test", "--exp_name", temp, "--edge_batch_size", "4"]):
                args2 = parse_arguments()
            runner.args = args2
            with patch.dict(os.environ, {"FASTSD_COW_DRAFT": "1"}):
                with self.assertRaises(ValueError):
                    runner.eval()

    def test_end_to_end_batched_multi_inflight_validate(self) -> None:
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {"FASTSD_FINAL_METRICS": "0", "FASTSD_WORKER_GAMMAS": ""}))
            with patch.object(sys, "argv", [
                "test", "--server_sched_mode", "fastsd", "--exp_name", temp,
                "--gamma", "3", "--target_device", "cpu", "--edge_use_cpu", "--edge_threads", "2",
                "--edge_batch_size", "4", "--edge_batch_wait_ms", "15", "--edge_batch_token_budget", "128",
                "--edge_max_inflight_per_slot", "2", "--num_drafts", "2",
                "--seed", "55", "--max_tokens", "8", "--dataset", "humaneval",
                "--batch_size", "16", "--token_budget", "128",
                "--kv_residency_budget_mb", "0", "--kv_residency_activation", "eager",
                "--verify_method", "rejection", "--temp", "0.9", "--top_p", "0", "--top_k", "4",
                "--draft_top_k", "4", "--validate_chain", "--enable_pipeline",
                "--enable_proactive_draft", "--no-overlap_prefill_first_draft", "--no-kv_prefetch",
            ]):
                args = parse_arguments()
            args.vocab_size = 32
            args.eos_token_ids = [31]
            args.server_url = "http://localhost"
            args.request_timeout = 10.0

            draft_model = _tiny_llama(seed=41)
            target_model = _tiny_llama(seed=42)
            for m in (draft_model, target_model):
                def _bias(_mod, _inp, logits):
                    logits[..., 5] += 4.0
                    logits[..., 6] += 3.0
                    return logits
                m.lm_head.register_forward_hook(_bias)

            worker = CloudTargetWorker(args)
            worker._load_target_model_for_service = lambda *_: target_model
            worker._maybe_start_energy_service = lambda: None
            worker.color_print = lambda *_: None

            source: queue.Queue = queue.Queue()
            replies: dict[str, queue.Queue] = defaultdict(queue.Queue)
            replies_lock = threading.Lock()
            tracker = _SessionTracker()

            def reply_queue(sid: str) -> queue.Queue:
                with replies_lock:
                    return replies[sid]

            class _RespMap:
                def get(self, key, default=None):
                    return reply_queue(key)

                def __getitem__(self, key):
                    return reply_queue(key)

            ended = set()

            def rpc(sid: str, payload: dict) -> dict:
                self.assertNotIn(sid, ended, "continued a target-released session")
                if payload.get("task_type") == "verify":
                    # Brief delay lets sibling lanes overlap concurrently.
                    time.sleep(0.015)
                q = reply_queue(sid)
                source.put(dict(payload, proc_id=sid))
                resp = q.get(timeout=15.0)
                self.assertNotIn("error", resp, f"cloud error: {resp}")
                if payload.get("task_id") == "s0-0":
                    # A target-only EOS differs from the draft EOS (31).
                    resp.update(stop_reason="eos", final_token=30)
                    ended.add(sid)
                return resp

            tokenizer = SimpleNamespace(
                pad_token_id=0,
                eos_token_id=31,
                encode=lambda text, **_kw: torch.tensor([[1 + (ord(c) % 10) for c in text]], dtype=torch.long),
                decode=lambda ids, **_kw: "ok",
            )
            worker.tokenizer = tokenizer
            worker_thread = threading.Thread(
                target=worker.run_target_process_batching,
                args=(tokenizer, source, _RespMap()),
                daemon=True,
            )
            worker_thread.start()

            samples_by_slot = {
                0: [{"sample_id": f"s0-{i}", "prompt": f"abc{i}"} for i in range(4)],
                1: [{"sample_id": f"s1-{i}", "prompt": f"xyz{i}"} for i in range(4)],
            }
            runner = object.__new__(EdgeRunner)
            runner.args = args
            runner.is_target_only_ar = False
            runner.tokenizer = tokenizer
            runner.color_print = lambda *_a, **_kw: None
            runner._load_draft_model = lambda *_a, **_kw: draft_model
            runner._load_worker_samples = lambda pid, **_kw: samples_by_slot[pid]
            runner._sample_prompt = lambda sample, _pid, _idx: (sample["prompt"], sample["sample_id"])
            runner._assigned_samples = lambda samples, _pid: list(enumerate(samples))
            runner._scheduled_offsets = lambda *_a, **_kw: None

            created_engines: list[BatchedDraftEngine] = []
            real_engine_cls = BatchedDraftEngine

            def tracking_engine(*a, **kw):
                eng = real_engine_cls(*a, **kw)
                created_engines.append(eng)
                return eng

            stack.enter_context(patch("edge.edge.BatchedDraftEngine", side_effect=tracking_engine))
            stack.enter_context(
                patch("edge.edge.EdgeClient", side_effect=lambda *_a, **_kw: _DummyEdgeClient(rpc, tracker))
            )
            stack.enter_context(patch("edge.edge.configure_torch_threads"))

            try:
                runner.run_draft_engine_process(tokenizer, 0, [0, 1])
            finally:
                source.put(None)
                worker_thread.join(timeout=10.0)

            self.assertEqual(len(created_engines), 1)
            self.assertEqual(created_engines[0]._kv._past_key_values, {}, "KV leaked in batched engine")
            self.assertEqual(tracker.total_opened, 8)
            self.assertEqual(len(ended), 1)
            self.assertGreaterEqual(tracker.max_concurrent, 3, "expected >1 inflight lane per slot")

            for pid in (0, 1):
                rows = [
                    json.loads(line)
                    for line in (Path(temp) / f"edge_metrics_proc{pid}.jsonl").read_text(encoding="utf-8").splitlines()
                ]
                self.assertEqual(sorted(r["task_id"] for r in rows), [f"s{pid}-{i}" for i in range(4)])
                self.assertTrue(all(r["generated_tokens"] > 0 for r in rows))
                self.assertTrue(all("draft_avg_batch_size" in r for r in rows))

            stats = json.loads((Path(temp) / "edge_batch_stats_worker0.json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(stats["max_observed_batch"], 2)
            self.assertGreater(stats["batches_run"], 0)
            self.assertGreater(stats["rounds_run"], 0)
            self.assertGreaterEqual(stats["busy_ratio"], 0.0)
            self.assertLessEqual(stats["busy_ratio"], 1.0)
            self.assertEqual(stats["max_inflight_per_slot"], 2)

    def test_submit_round_mid_round_continuous_join_and_cache_hit(self) -> None:
        model = _tiny_llama(seed=61)
        p_a = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        p_b = torch.tensor([[5, 6, 7]], dtype=torch.long)

        ref_a = KVCacheModel(model, 0.85, 4, 0.0, generator=make_generator(111, "cpu"), exact_top_k=True, bounded_probabilities=True)
        ref_b = KVCacheModel(model, 0.85, 4, 0.0, generator=make_generator(222, "cpu"), exact_top_k=True, bounded_probabilities=True)
        ref_a.vocab_size = ref_b.vocab_size = 32
        ref_out_a, ref_rows_a = ref_a.generate_with_probs(p_a.clone(), 4)
        ref_out_b, ref_rows_b = ref_b.generate_with_probs(p_b.clone(), 2)
        # Cached boundary multi-token round: cached_len == 7 == len(ref_out_a[:, :7]), generate 3 tokens.
        ref_a_hit, ref_a_hit_rows = ref_a.generate_with_probs(ref_out_a[:, :7].clone(), 3)

        in_step0 = threading.Event()
        release_step0 = threading.Event()
        calls = {"n": 0}

        def hook(_mod, _inp, out):
            calls["n"] += 1
            if calls["n"] == 1:
                in_step0.set()
                release_step0.wait(timeout=5.0)
            return out

        handle = model.lm_head.register_forward_hook(hook)
        samples = []
        try:
            with BatchedDraftEngine(
                model, vocab_size=32, temperature=0.85, top_k=4, top_p=0.0,
                on_samples=lambda *counts: samples.append(counts),
                exact_top_k=True, max_batch_size=4, wait_ms=0.0, token_budget=256,
            ) as engine:
                proxy_a = BatchedKVCacheProxy(engine, "a", generator=make_generator(111, "cpu"))
                proxy_b = BatchedKVCacheProxy(engine, "b", generator=make_generator(222, "cpu"))

                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    fa = pool.submit(proxy_a.generate_with_probs, p_a.clone(), 4)
                    self.assertTrue(in_step0.wait(timeout=5.0))
                    # Submit B while A is inside step 0 of its 4-token round.
                    fb = pool.submit(proxy_b.generate_with_probs, p_b.clone(), 2)
                    # Wait briefly until B is queued inside the engine.
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline:
                        if engine.has_pending_normal():
                            break
                        time.sleep(0.005)
                    release_step0.set()
                    got_out_a, got_rows_a = fa.result(timeout=10.0)
                    got_out_b, got_rows_b = fb.result(timeout=10.0)

                self.assertEqual(got_out_a.tolist(), ref_out_a.tolist())
                self.assertEqual(got_out_b.tolist(), ref_out_b.tolist())
                torch.testing.assert_close(got_rows_a, ref_rows_a, atol=1e-4, rtol=1e-4)
                torch.testing.assert_close(got_rows_b, ref_rows_b, atol=1e-4, rtol=1e-4)

                stats_mid = engine.stats(timeout=1.0)
                self.assertIsNotNone(stats_mid)
                # 4 steps for A + 2 steps for B = 6 steps across <= 5 batches means B joined mid-round.
                self.assertEqual(stats_mid["steps_run"], 6)
                self.assertEqual(stats_mid["rounds_run"], 2)
                self.assertLessEqual(stats_mid["batches_run"], 5)
                self.assertGreaterEqual(stats_mid["max_observed_batch"], 2)
                self.assertEqual(stats_mid["coalesce_wait_s"], 0.0)

                # Multi-token round beginning on a cached boundary (cached_len == seq_len == 7).
                hits_before = engine.stats()["cache_hits"]
                got_hit, got_hit_rows = proxy_a.generate_with_probs(got_out_a[:, :7].clone(), 3)
                self.assertEqual(engine.stats()["cache_hits"], hits_before + 1)
                self.assertEqual(got_hit.tolist(), ref_a_hit.tolist())
                torch.testing.assert_close(got_hit_rows, ref_a_hit_rows, atol=1e-4, rtol=1e-4)

                # gamma == 0 is a no-op.
                same_x, empty_rows = proxy_b.generate_with_probs(got_out_b, 0)
                self.assertEqual(same_x.tolist(), got_out_b.tolist())
                self.assertEqual(empty_rows.shape, (0, 32))
                proxy_b.generate_with_probs(got_out_b, 1, proactive=True, sample_next=False)
                proxy_a.generate_with_probs(got_hit, 1, proactive=True)
                self.assertEqual(tuple(map(sum, zip(*samples))), (9, 1, 1))
                proxy_a.reset()
                proxy_b.reset()
        finally:
            handle.remove()

    def test_exact_top_k_fast_norm_logits_matches_draft_distribution(self) -> None:
        torch.manual_seed(99)
        logits = torch.randn(4, 257, dtype=torch.float32)
        got = norm_logits(logits.clone(), temperature=0.7, top_k=8, top_p=0.0, exact_top_k=True)
        ref = draft_distribution(logits.clone(), temperature=0.7, top_k=8)
        self.assertEqual(got.dtype, torch.float32)
        torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-6)
        self.assertTrue(((got > 0).sum(dim=-1) == 8).all())

        # bfloat16 preserves dtype and stays close to fp32 reference.
        logits_bf16 = logits.to(torch.bfloat16)
        got_bf16 = norm_logits(logits_bf16.clone(), temperature=0.7, top_k=8, top_p=0.0, exact_top_k=True)
        ref_bf16 = draft_distribution(logits_bf16.float(), temperature=0.7, top_k=8)
        self.assertEqual(got_bf16.dtype, torch.bfloat16)
        torch.testing.assert_close(got_bf16.float(), ref_bf16, atol=2e-2, rtol=2e-2)

    def test_arrival_interleaving_and_pacing(self) -> None:
        groups = [1, 1, 2, 2, 3, 3, 3, 3]
        rates = [0.02] * 8  # global_rps = 0.16, dt = 6.25 s
        order = interleaved_slot_order(rates, 64, slot_groups=groups)
        node_seq = [groups[s] for s in order]
        # No two adjacent arrivals hit the same node for a 2/2/4 split.
        self.assertTrue(all(a != b for a, b in zip(node_seq, node_seq[1:])), node_seq[:24])
        # Every 8-arrival cycle visits all 8 distinct slots.
        self.assertEqual(sorted(order[:8]), list(range(8)))
        self.assertEqual(node_seq.count(1), 16)
        self.assertEqual(node_seq.count(2), 16)
        self.assertEqual(node_seq.count(3), 32)

        rr = paced_arrival_schedule(rates, 900.0, mode="staggered_rr", seed=1234, slot_groups=groups)
        self.assertEqual(len(rr), 144)  # 900 * 0.16 = 144 in [0, 900)
        self.assertEqual(rr[0][0], 0.0)
        self.assertLess(rr[-1][0], 900.0)
        gaps = [b[0] - a[0] for a, b in zip(rr, rr[1:])]
        self.assertTrue(all(abs(g - 6.25) < 1e-9 for g in gaps))
        # Per-slot sequence numbers are strictly 0, 1, 2, ...
        per_slot: dict[int, list[int]] = defaultdict(list)
        for _t, slot, seq in rr:
            per_slot[slot].append(seq)
        for slot in range(8):
            self.assertEqual(per_slot[slot], list(range(18)))

        # staggered_rr with jitter respects effective_min_gap_s.
        rr_j = paced_arrival_schedule(
            rates, 300.0, mode="staggered_rr", seed=7, slot_groups=groups, jitter_ratio=0.2
        )
        eff_rr_j = effective_min_gap_s(0.16, mode="staggered_rr", jitter_ratio=0.2)
        self.assertAlmostEqual(eff_rr_j, 0.6 / 0.16)
        self.assertTrue(all(b[0] - a[0] >= eff_rr_j - 1e-9 for a, b in zip(rr_j, rr_j[1:])))

        # staggered_poisson enforces global anti-burst gap, starts at 0, deterministic.
        sp1 = paced_arrival_schedule(rates, 900.0, mode="staggered_poisson", seed=1234, slot_groups=groups)
        sp2 = paced_arrival_schedule(rates, 900.0, mode="staggered_poisson", seed=1234, slot_groups=groups)
        self.assertEqual(sp1, sp2)
        self.assertEqual(sp1[0][0], 0.0)
        self.assertLess(sp1[-1][0], 900.0)
        eff_sp = effective_min_gap_s(0.16, mode="staggered_poisson")
        self.assertAlmostEqual(eff_sp, 3.125)
        self.assertTrue(all(b[0] - a[0] >= eff_sp - 1e-9 for a, b in zip(sp1, sp1[1:])))

        # Standalone series helper & EdgeRunner CLI wiring.
        series = paced_series_offsets(20, 2.0, mode="staggered_poisson", seed=42, num_drafts=4, min_gap_ratio=0.5)
        self.assertEqual(len(series), 20)
        self.assertTrue(all(b - a >= 0.25 - 1e-9 for a, b in zip(series, series[1:])))
        with patch.object(sys, "argv", [
            "test", "--arrival_distribution", "staggered_rr", "--arrival_rate", "4.0",
            "--arrival_seed", "9", "--num_drafts", "4", "--arrival_min_gap_s", "0.2", "--edge_pin_numa",
        ]):
            args = parse_arguments()
        self.assertTrue(args.edge_pin_numa)
        runner = object.__new__(EdgeRunner)
        runner.args = args
        self.assertTrue(runner._uses_timed_arrivals())
        samples = [{"prompt": f"p{i}"} for i in range(8)]
        offs = runner._scheduled_offsets(samples, list(enumerate(samples)))
        self.assertEqual(offs, [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75])

    def test_parse_cpulist_and_pin_worker_numa(self) -> None:
        self.assertEqual(parse_cpulist("0-3,8,10-11"), [0, 1, 2, 3, 8, 10, 11])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "node0").mkdir(); (root / "node0" / "cpulist").write_text("0-19,40-59\n", encoding="utf-8")
            (root / "node1").mkdir(); (root / "node1" / "cpulist").write_text("20-39,60-79\n", encoding="utf-8")
            pinned_sets: list[set[int]] = []

            def fake_set(pid: int, cpus: set[int]) -> None:
                self.assertEqual(pid, 0)
                pinned_sets.append(set(cpus))

            allowed = set(range(80))
            with (
                patch.object(os, "sched_getaffinity", create=True, return_value=allowed),
                patch.object(os, "sched_setaffinity", create=True, side_effect=fake_set),
            ):
                # 2 workers on 2 NUMA nodes -> 1 worker per node keeps full node mask.
                info0 = pin_worker_numa(0, 2, 18, node_root=root)
                info1 = pin_worker_numa(1, 2, 18, node_root=root)
                self.assertTrue(info0["pinned"] and info1["pinned"])
                self.assertEqual((info0["numa_node"], info1["numa_node"]), (0, 1))
                self.assertEqual(info0["cpu_count"], 40)
                self.assertEqual(info1["cpu_count"], 40)
                self.assertTrue(pinned_sets[0].isdisjoint(pinned_sets[1]))

                # 4 workers on 2 NUMA nodes with 16 threads -> disjoint 20-CPU slices on each node.
                pinned_sets.clear()
                infos = [pin_worker_numa(w, 4, 16, node_root=root) for w in range(4)]
                self.assertEqual([i["cpu_count"] for i in infos], [20, 20, 20, 20])
                self.assertTrue(pinned_sets[0].isdisjoint(pinned_sets[2]))
                self.assertTrue(pinned_sets[1].isdisjoint(pinned_sets[3]))

                # If num_threads > slice size, fall back to full node instead of oversubscribing.
                info_wide = pin_worker_numa(0, 4, 32, node_root=root)
                self.assertEqual(info_wide["cpu_count"], 40)

    def test_sigterm_flushes_stats_without_failing_live_slots(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(sys, "argv", [
                "test", "--exp_name", temp, "--edge_use_cpu", "--edge_threads", "1",
                "--edge_batch_size", "4", "--edge_batch_wait_ms", "0", "--num_drafts", "1",
                "--verify_method", "rejection", "--temp", "0.7", "--top_p", "0", "--top_k", "4",
                "--draft_top_k", "4",
            ]):
                args = parse_arguments()
            args.vocab_size = 32
            draft_model = _tiny_llama(seed=73)
            slot_started = threading.Event()
            release_slot = threading.Event()
            slot_errors: list[BaseException] = []

            class _SigtermExit(BaseException):
                pass

            runner = object.__new__(EdgeRunner)
            runner.args = args
            runner.color_print = lambda *_a, **_kw: None
            runner._load_draft_model = lambda *_a, **_kw: draft_model

            def fake_slot(_tok, _pid, *_a, draft_engine=None, **_kw):
                slot_started.set()
                try:
                    fut = draft_engine.submit_round("s0", torch.tensor([[1, 2, 3]]), 2)
                    fut.result(timeout=5.0)
                    release_slot.wait(timeout=5.0)
                except BaseException as exc:
                    slot_errors.append(exc)

            runner.run_draft_process_http = fake_slot
            captured_handlers: dict[int, object] = {}

            def fake_signal(sig, handler):
                prev = captured_handlers.get(sig, lambda *_a: None)
                captured_handlers[sig] = handler
                return prev

            def trigger_sigterm():
                self.assertTrue(slot_started.wait(timeout=5.0))
                time.sleep(0.05)
                handler = captured_handlers.get(getattr(sys.modules["signal"], "SIGTERM", 15))
                if callable(handler):
                    handler(15, None)

            t = threading.Thread(target=trigger_sigterm, daemon=True)
            t.start()
            with (
                patch("edge.edge.configure_torch_threads"),
                patch("edge.edge.signal.getsignal", return_value=lambda *_a: None),
                patch("edge.edge.signal.signal", side_effect=fake_signal),
                patch("edge.edge.os._exit", side_effect=_SigtermExit),
            ):
                with self.assertRaises(_SigtermExit):
                    runner.run_draft_engine_process(None, 0, [0])
            release_slot.set()
            t.join(timeout=5.0)

            stats = json.loads((Path(temp) / "edge_batch_stats_worker0.json").read_text(encoding="utf-8"))
            self.assertTrue(stats["terminated_by_signal"])
            self.assertGreaterEqual(stats["rounds_run"], 1)
            self.assertEqual(slot_errors, [])
            self.assertEqual(list(Path(temp).glob("failed_requests_proc*.jsonl")), [])


if __name__ == "__main__":
    unittest.main()
