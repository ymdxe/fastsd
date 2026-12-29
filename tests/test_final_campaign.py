from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from scripts.zjh_ab.final_campaign import ROOT, METHODS, build_plan, launcher_environment
from scripts.zjh_ab.final_report import METRICS, calibrate, collect, collect_io_stall, csv_write, goodput, json_lines, read_csv, transfer_rows
from scripts.zjh_ab.final_workload import replicate, shard
from src.draft_work_queue import DraftWorkQueue
from src.experiment_datasets import resolve_placement, worker_dataset
from src.experiment_devices import configured_worker_devices, parse_node4_draft_layout
from src.final_metrics import TTFT_BASIS, TokenRecorder, record_request, record_worker_gamma, validate_window
from src.specedge_scheduler import WorkerInbox, run_dynamic_fifo


class FinalCampaignTests(unittest.TestCase):
    def test_reaudit_rejects_hidden_failure_missing_gamma_rank_and_oversized_batch(self):
        from scripts.zjh_ab.final_report import audit_window
        summary = dict(stage="four_methods", method="fastsd", n_planned=3, run_id="r",
                       window_start_epoch_s=10, window_stop_epoch_s=20, target_trace_complete=True,
                       draft_split=[1], worker_gamma_map={"node1": {"0": 2}}, runtime_env={"TARGET_TP_SIZE": "2"},
                       batch_size=1, token_budget=8192, target_peak_batch_size=2, kv_budget_mib=1536,
                       h1_prefetch_mib=2048)
        failure = dict(sample_id="bad", status="cancelled", completion_epoch_s=19,
                       raw_json=json.dumps({"status": "failed", "error": "HTTP 422"}))
        audit_window(summary, [failure, dict(failure, completion_epoch_s=20),
                               dict(status="cancelled", stop_reason="snapshot_reached")], [], {}, [])
        self.assertEqual(summary["failed_count"], 1)
        self.assertIn("HTTP 422", summary["first_hard_error"])
        for error in ("gamma mismatch", "TP2", "batch exceeds"):
            self.assertIn(error, str(summary["validation_errors"]))

    def setUp(self):
        self.config = dict(models_root="/models", priority_workloads=["M2", "M4"], mechanism_drafts=128,
            workloads={f"M{i}": dict(target=target, draft=draft, dataset=dataset, main_requests=164)
                       for i, (target, draft, dataset) in enumerate([
                           ("Qwen3-8B", "Qwen3-0.6B", "gsm8k"), ("Qwen3-32B", "Qwen3-1.7B", "sharegpt"),
                           ("Llama-2-7B", "TinyLlama-1.1B", "longbench"),
                           ("deepseek-coder-6.7b-instruct", "deepseek-coder-1.3b-instruct", "humaneval")], 1)},
            draft_splits={"8": [2,2,4,0], "128": [30,8,90,0], "256": [60,16,180,0]},
            cpu_profiles={str(i): dict(node=i, drafts=8, gamma=4, cpu_model=str(i)) for i in (1,2,3)},
            base_rate_rps=1.6, edge_threads=2, max_tokens=400, warmup_requests=1, repetitions=3,
            seed=1234, kv_budget_mib={"low": 4096, "high": 2048})
        self.config["workloads"]["M2"]["npu_launcher_env"] = dict(TARGET_TP_SIZE=2, TARGET_TP_GPUS="0,1")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.config_path = Path(temp.name) / "config.json"
        self.config_path.write_text(json.dumps(self.config))

    def test_staggered_rr_global_identity_100_offers_and_shared_slot(self):
        import queue
        import time
        from src.final_metrics import issue_open_loop
        config = dict(self.config, arrival_distribution="staggered_rr", duration_s=600, warmup_s=0, base_rate_rps=1/6)
        reference = None
        for n in (8, 16, 32):
            config["mechanism_drafts"] = n
            split = [n//4, n//4, n//2, 0]
            config["draft_splits"][str(n)] = split
            plans, _ = build_plan(config, "four_methods", ["M1"], method_filter=["fastsd", "standard_sd"])
            for row in plans:
                self.assertEqual(row["request_split"], [25, 25, 50, 0])
                env = launcher_environment(config, row, self.config_path.parent, self.config_path, "test")
                self.assertEqual([env[f"N{i}_EDGE_BATCH_WORKERS"] for i in (1, 2, 3)], ["4", "4", "8"])
                self.assertEqual(env["EDGE_MAX_INFLIGHT_PER_SLOT"], "1" if row["method"] == "standard_sd" else "2")
                self.assertEqual((env["EDGE_BATCH_TOKEN_BUDGET"], env["EDGE_PIN_NUMA"]), ("4096", "1"))
            directory = self.config_path.parent / str(n)
            replicate("gsm8k", Path(row["dataset_source"]), directory, 1/6, 2026, split, rr_duration=600)
            manifest = json_lines(directory / "all/gsm8k.jsonl")
            self.assertEqual([r["scheduled_arrival_s"] for r in manifest], list(range(0, 600, 6)))
            identity = [{k:v for k,v in r.items() if k != "final_proc_id"} for r in manifest]
            if reference is None:
                reference = identity
            self.assertEqual(identity, reference)
            self.assertEqual(len({r["question_sha256"] for r in manifest}), 100)
        items = list(enumerate([dict(r, scheduled_arrival_s=0) for r in manifest]))
        channel = queue.SimpleQueue()
        turns = threading.Event(), threading.Event()
        turns[0].set()
        origin = time.monotonic()
        a = issue_open_loop(directory, 0, items, origin, channel=channel, consumers=2, turns=turns)
        b = issue_open_loop(directory, 0, items, origin, channel=channel, consumers=2, turns=turns[::-1], primary=False)
        self.assertEqual(next(a)[0], 0)
        with ThreadPoolExecutor(2) as pool:
            second = pool.submit(list, b)
            deadline = time.monotonic() + 3
            while channel.qsize() < 101 and time.monotonic() < deadline:
                time.sleep(.005)
            self.assertFalse(second.done())
            self.assertEqual(len(json_lines(directory / "issued-0.jsonl")), 100)
            first = list(a)
            self.assertEqual([i for i,_ in first], list(range(2,100,2)))
            self.assertEqual([i for i,_ in second.result()], list(range(1,100,2)))

    def test_shared_slot_lanes_publish_one_header_per_stream(self):
        start = threading.Barrier(8)
        directory = self.config_path.parent

        def finish(sample_id):
            sample = dict(sample_id=sample_id, scheduled_arrival_s=0, dataset="longbench")
            recorder = TokenRecorder(directory, 0, sample, 1000, worker_start=1000)
            start.wait()
            recorder.record(1001, 3)
            record_request(directory, 0, sample)

        with patch.dict(os.environ, FASTSD_FINAL_RUN_ID="trial", FASTSD_FINAL_NODE="node1"), ThreadPoolExecutor(8) as pool:
            list(pool.map(finish, range(8)))
        for stream in ("tokens", "requests"):
            rows = read_csv(directory / f"{stream}-0.csv")
            self.assertCountEqual([row["sample_id"] for row in rows], list(map(str, range(8))))

    def test_central_queue_replays_claims_and_shares_the_static_trace(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            source = run / "humaneval.jsonl"
            source.write_text('{"task_id":"original","prompt":"example"}\n')
            split = [1, 1, 0, 0]
            replicate("humaneval", source, run / "static", 1.6, 1234, split)
            replicate("humaneval", source, run / "central", 1.6, 1234, split, central=True)
            manifest = run / "central/all/humaneval.jsonl"
            plan = json_lines(manifest)
            static = json_lines(run / "static/all/humaneval.jsonl")
            self.assertEqual(plan, [{k: v for k, v in row.items() if k not in {"final_node", "final_proc_id"}}
                                    for row in static])
            gate = run / "gate"
            claims = run / "claims.csv"
            queue = DraftWorkQueue("run", manifest, gate, claims, split)
            self.assertEqual(queue.claim("run", "node2", 0, 1)["status"], "wait")
            gate.write_text("1000\n1900\n")
            with patch("src.draft_work_queue.time.time", return_value=1000):
                self.assertEqual(queue.claim("run", "node2", 0, 1)["status"], "wait")
            with patch("src.draft_work_queue.time.time", return_value=1100), ThreadPoolExecutor(4) as pool:
                jobs = [pool.submit(queue.claim, "run", node, 0, 1) for node in ("node1", "node2") * 2]
                first, second, retry_first, retry_second = [job.result() for job in jobs]
                self.assertEqual((first, second), (retry_first, retry_second))
                self.assertNotEqual(first["request"]["sample_id"], second["request"]["sample_id"])
                self.assertEqual(queue.claim("run", "node2", 0, 2)["status"], "done")
            self.assertEqual([row["sample_id"] for row in read_csv(claims)], [row["sample_id"] for row in plan])
            with patch("src.draft_work_queue.time.time", return_value=1900):
                self.assertEqual(queue.claim("run", "node2", 0, 1)["status"], "done")

    def test_snapshot_uses_the_actual_central_queue_claimant(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            spec = dict(run_id="fixture", config_id="snapshot", method="fastsd_central_queue",
                        dataset_assignment="central", draft_split=[1, 1, 0, 0], requests=2,
                        duration_s=900, warmup_s=60, grace_s=0, max_round_s=1800, snapshot_lookback_s=30)
            plan = [dict(sample_id=sample_id, request_id=sample_id, scheduled_arrival_s=offset)
                    for sample_id, offset in [("humaneval-node1-d000-s000000", 860), ("unclaimed", 950)]]
            (run / "measurement-start").write_text("1000")
            (run / "window-stop-epoch").write_text("1900")
            (run / "snapshot-stop-triggered").touch()
            trace = run / "target/final_trace"
            trace.mkdir(parents=True)
            (trace / "trace-summary-fixture.json").write_text('{"written": 0}')
            (run / "target/scheduler_metrics.json").write_text('{"fastsd_scheduler":{"metrics_status":"complete"}}')
            owner = dict(run_id="fixture", node="node2", proc_id=0, sample_id=plan[0]["sample_id"])
            csv_write(run / "target/draft_claims.csv", [{**owner, "claim_seq": 1, "claimed_epoch_s": 1860}])
            csv_write(run / "raw/node2/tokens-0.csv", [
                {**owner, "elapsed_s": 875, "output_position": 2, "output_tokens": 2, "ttft_ms": 15000},
            ])
            (run / "raw/node2/starts-0.jsonl").write_text(json.dumps({**owner, "started_epoch_s": 1860}) + "\n")
            self.assertEqual(collect(run, spec, plan), 0)
            claimed, unclaimed = read_csv(run / "csv/requests.csv")
            self.assertEqual((claimed["node"], claimed["status"]), ("node2", "cancelled"))
            self.assertEqual((unclaimed["node"], unclaimed["status"]), ("", "missing"))
            idle, active = read_csv(run / "csv/draft_dispatch.csv")
            self.assertEqual((idle["n_claimed"], active["n_claimed"], active["n_started"]), ("0", "1", "1"))
            summary = json.loads((run / "window_summary.json").read_text())
            self.assertEqual((summary["n_claimed"], summary["n_unclaimed"], summary["n_snapshot_tokens"]), (1, 1, 2))

    def test_final_config_uses_shared_sampling_and_fixed_token_budget(self):
        rows, _ = build_plan(self.config, "main", ["M1"])
        for row in rows:
            self.assertEqual(row["token_budget"], 4096)
            self.assertEqual(row["kv_budget_mib"], self.config["kv_budget_mib"][row["pressure"]])
            env = launcher_environment(self.config, row, Path("/report"), Path("/spec.json"), "test")
            self.assertEqual(env["DIAG_KV_BUDGET_MB"], str(row["kv_budget_mib"]))
            self.assertEqual((env["VERIFY_METHOD"], env["TEMPERATURE"], env["ARRIVAL_SCOPE"]), ("rejection", "0.7", "total"))
            self.assertEqual(env["DIAG_BUDGET"], str(row["token_budget"]))
        self.config.update(gamma=8, token_budget=192, temperature=0.3)
        row = build_plan(self.config, "smoke", ["M1"])[0][0]
        self.assertEqual((row["gamma"], row["token_budget"], row["temperature"]), (8, 192, 0.3))

    def test_cpu_matrix_and_unsupported_256_are_explicit(self):
        rows, skipped = build_plan(self.config, "main")
        self.assertEqual(len(rows), 36)
        self.assertFalse(skipped)
        for row in rows:
            self.assertEqual(sum(row["draft_split"]), row["drafts"])
            self.assertEqual(sum(bool(value) for value in row["draft_split"]), 1)
        split = self.config["draft_splits"].pop("256")
        self.assertEqual(build_plan(self.config, "calibrate")[0], [])
        self.config["draft_splits"]["256"] = split
        calibration, skipped = build_plan(self.config, "calibrate")
        self.assertEqual(len(calibration), 12)
        self.assertTrue(all(row["drafts"] == 256 for row in calibration))
        self.assertFalse(skipped)

    def test_single_arrival_trace_survives_repartitioning(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = directory / "sample.jsonl"
            source.write_text('{"question_id": 1, "question": "first"}\n'
                              '{"question_id": 1, "question": "second"}\n')
            one = shard("gsm8k", source, directory / "one", 2.0, 12, [4, 0, 0, 0])
            two = shard("gsm8k", source, directory / "two", 2.0, 12, [2, 0, 2, 0])
            self.assertEqual(len({row["sample_id"] for row in one}), 4)
            self.assertEqual([row["scheduled_arrival_s"] for row in one],
                             [row["scheduled_arrival_s"] for row in two])
            self.assertEqual([row["question"] for row in two], ["first", "second", "first", "second"])
            self.assertFalse((directory / "two" / "node2").exists())

    def test_full_plan_never_arms_snapshot_or_round_timeout(self):
        self.config.update(measurement_mode="full", warmup_requests=2, duration_s=5, snapshot_lookback_s=600)
        rows, skipped = build_plan(self.config, "four_methods")
        self.assertFalse(skipped)
        with patch.dict(os.environ, DURATION_S="900", SNAPSHOT_LOOKBACK_S="300", FASTSD_ROUND_HARD_EPOCH="123",
                        FASTSD_WINDOW_DURATION_S="100", ROUND_TIMEOUT="30", FASTSD_REPORT_DURATION_S="1200"):
            for row in rows:
                self.assertEqual(row["requests"], row["drafts"] * 164)
                self.assertEqual(row["warmup_requests_per_worker"], 2)
                self.assertNotIn("duration_s", row)
                self.assertNotIn("snapshot_lookback_s", row)
                env = launcher_environment(self.config, row, ROOT, ROOT / "spec", "fixture")
                self.assertEqual(env["MEASUREMENT_MODE"], "full")
                self.assertEqual(env["DURATION_S"], "5")
                self.assertEqual(env["WARMUP_S"], "60")
                self.assertEqual(env["GRACE_S"], "0")
                self.assertEqual(env["MAX_ROUND_S"], "3600")
                for key in ("SNAPSHOT_LOOKBACK_S", "FASTSD_WINDOW_DURATION_S",
                            "FASTSD_ROUND_HARD_EPOCH", "FASTSD_REPORT_DURATION_S"):
                    self.assertNotIn(key, env)
                env["LOCAL_PY"] = sys.executable
                result = subprocess.run(["bash", "scripts/zjh_ab/runall_five.sh", "--plan"], cwd=ROOT,
                                        env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("round_timeout=0", result.stdout)
                self.assertIn("measurement_mode=full", result.stdout)
                self.assertNotIn("snapshot_at_s", result.stdout)

    def test_full_counts_last_completion_and_rejects_partial(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            spec = dict(run_id="fixture", config_id="all", method="fastsd", dataset_assignment="replicate",
                        measurement_mode="full", requests=2, duration_s=900, snapshot_lookback_s=30)
            plan = [dict(sample_id=name, final_node="node1", final_proc_id=i,
                         scheduled_arrival_s=i, campaign_index=i) for i, name in enumerate(("a", "b"))]
            self.assertEqual(collect(run, spec, plan), 1)
            self.assertIsNone(json.loads((run / "window_summary.json").read_text())["throughput_tok_s"])
            (run / "measurement-start").write_text("1000")
            (run / "window-stop-epoch").write_text("1900")
            (run / "target").mkdir()
            (run / "target/scheduler_metrics.json").write_text('{"fastsd_scheduler":{"metrics_status":"complete"}}')
            for i, end in enumerate((1002, 6000)):
                row = dict(sample_id=plan[i]["sample_id"], run_id="fixture", node="node1", proc_id=i,
                           status="ok", success=True, generated_tokens=3, ttft_ms=10 + i, tpot_ms=4,
                           e2e_ms=50, completion_epoch_s=end, raw_json='{"io_stall_ms_total": 500}')
                csv_write(run / f"raw/node1/requests-{i}.csv", [row])
                csv_write(run / f"raw/node1/tokens-{i}.csv", [
                    dict(row, output_tokens=3, output_position=3, elapsed_s=end - 1000)])
                self.assertEqual(collect(run, spec, plan), 1 - i)
                summary = json.loads((run / "window_summary.json").read_text())
                self.assertEqual(summary["n_missing"], 1 - i)
                self.assertEqual(summary["round_failed"], not i)
                self.assertIsNone(summary["io_stall_s"])
            self.assertEqual(summary["duration_s"], 5000)
            self.assertEqual(summary["n_ok"], 2)
            self.assertEqual(summary["client_completed_requests"], 2)
            self.assertEqual(summary["client_delivered_tokens"], 6)
            self.assertEqual(summary["throughput_tok_s"], 6 / 5000)
            self.assertEqual(summary["goodput_s"], 6 / 5000)
            self.assertEqual(summary["ttft_avg_ms"], 10.5)
            self.assertNotIn("snapshot_at_s", summary)
            self.assertFalse(summary["truncated"])
            self.assertEqual(subprocess.run([sys.executable, str(ROOT / "scripts/zjh_ab/accept.py"),
                                             str(run), "--full"], capture_output=True).returncode, 0)
            trace = run / "target/final_trace"
            trace.mkdir()
            events = [dict(kind="window_kv_io_start", stall_basis="forward_blocked_v1"),
                      dict(kind="gpu_clock_origin", origin_epoch_ns=1000 * 10**9),
                      dict(kind="cuda_span", operation="target_forward", start_ms=1000, end_ms=2000),
                      dict(kind="kv_io_host_wait", stage="demand_reclaim",
                           start_epoch_ns=999 * 10**9, end_epoch_ns=1003 * 10**9)]
            csv_write(trace / "events-test.csv", [dict(raw_json=json.dumps(dict(
                event, pid=1, epoch_ns=1003 * 10**9))) for event in events])
            (trace / "trace-summary-test.json").write_text(json.dumps({"written": len(events)}))
            self.assertEqual(collect(run, spec, plan), 0)
            summary = json.loads((run / "window_summary.json").read_text())
            self.assertEqual(summary["io_stall_s"], 2)
            self.assertEqual([float(row["io_stall_s"]) for row in read_csv(run / "csv/io_stall_intervals.csv")],
                             [1, 1])
            (run / "round_failure").write_text("edge_failed")
            self.assertEqual(collect(run, spec, plan), 1)

    def test_io_stall_only_exposed_forward_waits(self):
        ns = 10**9
        def host(lo, hi, stage, **fields):
            return dict(kind="kv_io_host_wait", pid=1, start_epoch_ns=lo * ns, end_epoch_ns=hi * ns,
                        stage=stage, **fields)

        def device(lo, hi, operation, **fields):
            return dict(kind="cuda_span", pid=1, start_ms=lo * 1000, end_ms=hi * 1000,
                        operation=operation, **fields)

        events = [dict(kind="window_kv_io_start", stall_basis="forward_blocked_v1"),
                  dict(kind="gpu_clock_origin", pid=1, origin_epoch_ns=0),
                  host(0, 12, "submit"), host(0, 12, "bind"), host(0, 12, "budget_prefetch_reclaim"),
                  host(0, 4, "prefetch_ready"), device(3, 7, "kv_io_wait"),
                  device(2, 5, "target_forward"), device(4, 6, "target_forward"),
                  host(8, 12, "admission_wait", ticket_ids=[5, 6]),
                  device(7, 9, "kv_copy", ticket_id=5), device(9, 11, "kv_copy", ticket_id=6),
                  host(10, 13, "demand_reclaim")]
        segments = []
        waits, seconds = collect_io_stall(events, [{}], True, 1, 11, exposed=segments)
        self.assertEqual(segments, [(lo * ns, hi * ns) for lo, hi in ((1, 2), (6, 7), (8, 9), (10, 11))])
        # [1,2], [6,7], [8,9], [10,11]; no wait for the second H1 ticket.
        self.assertEqual(seconds, 4)
        self.assertEqual(len(waits), 4)
        self.assertEqual(collect_io_stall(events[:5], [{}], True, 1, 11)[1], 0)
        self.assertIsNone(collect_io_stall(events, [{}], False, 1, 11)[1])
        self.assertIsNone(collect_io_stall(events, [{"kv_io_wait_drops": 1}], True, 1, 11)[1])
        self.assertIsNone(collect_io_stall(events[1:], [{}], True, 1, 11)[1])

    def test_three_minute_formal_baselines(self):
        validate_window(180, 0, 0, 600)
        with self.assertRaises(ValueError):
            validate_window(179, 0, 0, 600)
        self.config.update(duration_s=180, warmup_s=0, max_round_s=600, batch_size=16)
        rows, _ = build_plan(self.config, "four_methods", method_filter=METHODS[:4])
        self.assertEqual([r["batch_size"] for r in rows], [1, 1, 16, 16])
        self.assertEqual({(r["snapshot_lookback_s"], r["max_tokens"]) for r in rows}, {(180, 400)})

    def test_four_methods_share_full_dataset_per_draft_and_run_once(self):
        rows, skipped = build_plan(self.config, "four_methods")
        self.assertFalse(skipped)
        self.assertEqual([row["method"] for row in rows], list(METHODS))
        counts = rows[0]["draft_split"]
        self.assertEqual({(r["requests"], r["dataset_assignment"], r["repetition"]) for r in rows},
                         {(164 * sum(counts), "replicate", 1)})
        self.assertEqual({tuple(r["request_split"]) for r in rows}, {tuple(164 * count for count in counts)})
        self.assertEqual({(r["duration_s"], r["snapshot_lookback_s"], r["max_round_s"]) for r in rows}, {(2400, 600, 3600)})
        self.assertEqual({r["grace_s"] for r in rows}, {0})
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "load"
            source = ROOT / "data/humaneval.jsonl"
            replicate("humaneval", source, output, 1.6, rows[0]["seed"], counts)
            manifest = json_lines(output / "all/humaneval.jsonl")
            self.assertEqual(len({entry["request_id"] for entry in manifest}), rows[0]["requests"])
            by_worker = defaultdict(list)
            for entry in manifest:
                by_worker[entry["final_node"], entry["final_proc_id"]].append(entry)
            self.assertEqual(len(by_worker), sum(counts))
            for (node, worker), entries in by_worker.items():
                self.assertEqual([entry["source_index"] for entry in entries], list(range(164)))
                self.assertEqual(json.loads((output / node / f"arrivals-{worker}.json").read_text()),
                                 [[entry["campaign_index"], entry["scheduled_arrival_s"]] for entry in entries])
            source_bytes = source.read_bytes()
            for node, count in enumerate(counts, 1):
                if count:
                    self.assertEqual((output / f"node{node}/humaneval.jsonl").read_bytes(), source_bytes)

    def test_dataset_placement_shares_arrival_order_and_request_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases = {"humaneval": (1, {"prompt": "write code"}), "sharegpt": (2, {"prompt": "solve"}),
                     "longbench": (3, {"prompt": "continue"}), "gsm8k": (4, {"question": "count"})}
            sources = {}
            for name, (count, sample) in cases.items():
                path = root / f"{name}.jsonl"
                path.write_text("".join(json.dumps(dict(sample, task_id=i, sample_id=str(i))) + "\n" for i in range(count)))
                sources[name] = str(path)
            placement = dict(default="humaneval", nodes={"node2": "sharegpt", "node4": "gsm8k"},
                             workers={"node4": {"0-0": "longbench"}}, sources=sources)
            split = [1, 1, 0, 2]
            self.config.update(dataset_placement=placement, mechanism_drafts=4)
            self.config["draft_splits"]["4"] = split
            self.config["workloads"]["M4"]["dataset_source"] = sources["humaneval"]
            runs, skipped = build_plan(self.config, "four_methods")
            self.assertEqual([r["method"] for r in runs], list(METHODS))
            self.assertFalse(skipped)
            source = Path(sources["humaneval"])
            expected = None
            for row in runs:
                self.assertEqual(row["request_split"], [1, 2, 0, 7])
                self.assertEqual(row["worker_dataset_map"]["node4"], ["longbench", "gsm8k"])
                output = root / row["method"]
                replicate("humaneval", source, output, row["offered_rate_rps"], row["seed"], split, placement=placement)
                manifest = json_lines(output / "all/humaneval.jsonl")
                if expected is None:
                    expected = manifest
                self.assertEqual(manifest, expected)
                self.assertEqual(len({item["sample_id"] for item in manifest}), 10)
                for node, names in row["worker_dataset_map"].items():
                    for worker, name in enumerate(names):
                        self.assertEqual(worker_dataset(output / node, "humaneval", worker, len(names)), name)
                        entries = [item for item in manifest if (item["final_node"], item["final_proc_id"]) == (node, worker)]
                        self.assertEqual([item["source_index"] for item in entries], list(range(cases[name][0])))
                        self.assertTrue(all(item["dataset"] == name for item in entries))
                        self.assertEqual((output / node / f"{name}.jsonl").read_bytes(), Path(sources[name]).read_bytes())
                        self.assertEqual(json.loads((output / node / f"arrivals-{worker}.json").read_text()),
                                         [[item["campaign_index"], item["scheduled_arrival_s"]] for item in entries])
            with self.assertRaisesRegex(ValueError, "overlapping"):
                resolve_placement("humaneval", source, split, dict(workers={"node4": {"0": "sharegpt", "0-1": "gsm8k"}}))

    def test_four_methods_pass_node_gammas_and_measure_active_depth(self):
        self.config.update(gamma=8, batch_size=32, token_budget=None)
        self.config["draft_splits"][str(self.config["mechanism_drafts"])] = [30, 8, 90, 0]
        uniform, _ = build_plan(self.config, "four_methods")
        self.config["node_gammas"] = {"node1": 4, "node2": 6, "node3": 12, "node4": 16}
        mixed, _ = build_plan(self.config, "four_methods")
        for before, after in zip(uniform, mixed):
            self.assertNotEqual(before["config_id"], after["config_id"])
            self.assertEqual(before["target_gamma"], 8)
            self.assertEqual(after["target_gamma"], 12)
            self.assertEqual(after["token_budget"], 4096)
            env = launcher_environment(self.config, after, Path("/report"), Path("/spec.json"), "test")
            self.assertEqual([env[f"N{node}_GAMMA"] for node in range(1, 5)], ["4", "6", "12", "16"])

    def test_worker_gamma_drives_campaign_and_target_plan(self):
        self.config.update(mechanism_drafts=72, node_gammas={"node3": 12}, runall_controller="npu")
        self.config["draft_splits"]["72"] = [0, 0, 72, 0]
        legacy, _ = build_plan(self.config, "four_methods", method_filter=["fastsd"])
        self.config["gamma_policy"] = {
            "mode": "node_worker_length", "default": 6, "nodes": {"node3": 16},
            "workers": {"node3": {"0-35": 8, "36-71": 6, "72": 16}, "node4": {"0": 16}},
        }
        for method in METHODS:
            with self.subTest(method=method):
                rows, _ = build_plan(self.config, "four_methods", method_filter=[method])
                row, = rows
                self.assertEqual(row["target_gamma"], 8)
                self.assertEqual(row["node_gamma_map"]["node3"], 16)
                self.assertEqual(row["effective_gamma_histogram"], {"6": 36, "8": 36})
                self.assertEqual(row["worker_gamma_map"]["node3"]["35"], 8)
                self.assertEqual(row["worker_gamma_map"]["node3"]["36"], 6)
                self.assertEqual(row["token_budget"], 4096)
        row, = build_plan(self.config, "four_methods", method_filter=["fastsd"])[0]
        self.assertNotEqual(row["config_id"], legacy[0]["config_id"])
        env = launcher_environment(self.config, row, Path("/report"), Path("/spec.json"), "test")
        env["LOCAL_PY"] = "python3"
        launch = subprocess.check_output(["bash", "scripts/zjh_ab/runall_five.sh", "--plan"], cwd=ROOT, env=env, text=True)
        assignment = next(line for line in launch.splitlines() if line.startswith("gamma_assignment="))
        self.assertEqual(json.loads(assignment.split("=", 1)[1])["worker_gamma_map"], row["worker_gamma_map"])
        self.assertIn("target_gamma=8", launch)
        self.config["token_budget"] = 16
        self.config["gamma_policy"]["workers"]["node3"]["0-35"] = 16
        with self.assertRaisesRegex(ValueError, "maximum active gamma"):
            build_plan(self.config, "four_methods", method_filter=["fastsd"])
        self.config["token_budget"] = 4096
        self.config["gamma_policy"]["workers"]["node3"]["35"] = 6
        with self.assertRaisesRegex(ValueError, "overlapping worker gamma"):
            build_plan(self.config, "four_methods")

    def test_m2_npu_campaign_plan_matches_runall_five(self):
        scripts = ROOT / "scripts/zjh_ab"
        env = {"PATH": os.environ["PATH"], "RUNALL_CONTROLLER": "npu", "LOCAL_PY": "python3"}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, env, clear=True):
            output = Path(directory) / "results"
            command = ["bash", str(scripts / "runall_final_experiments.sh"), "four_methods", "--config", str(self.config_path),
                       "--plan", "--output", str(output), "--workload", "M2", "--draft-split", "1,1,1,1",
                       "--n4-draft-devices", "2", "--batch-size", "32", "--gamma", "8",
                       "--n1-gamma", "4", "--n2-gamma", "6", "--n3-gamma", "12", "--n4-gamma", "16"]
            plan = subprocess.check_output(command, cwd=ROOT, env=env, text=True, timeout=15)
            rows = [json.loads(line) for line in plan.splitlines()]
            self.assertFalse(output.exists())
            self.assertEqual([row["method"] for row in rows], list(METHODS))
            for row in rows:
                with self.subTest(method=row["method"]):
                    launch_env = launcher_environment(self.config, row, output, output / "spec.json", "test")
                    self.assertNotIn("N4_TARGET_URL", launch_env)
                    launch = subprocess.check_output(["bash", str(scripts / "runall_five.sh"), "--plan"],
                                                     cwd=ROOT, env=launch_env, text=True, timeout=15)
                    self.assertIn("gpu=0,1 tp=2", launch)
                    self.assertIn("gamma=8 token_budget=4096 target_backend=npu", launch)
                    self.assertIn("target_gamma=16 n1_gamma=4 n2_gamma=6 n3_gamma=12 n4_gamma=16", launch)
                    self.assertNotIn("target_launch_blocked=", launch)
            override = json.loads(subprocess.check_output(command + ["--method", "fastsd", "--token-budget", "2048"],
                                                          cwd=ROOT, env=env, text=True, timeout=15))
            self.assertEqual(override["token_budget"], 2048)

    def test_snapshot_accepts_both_fastsd_ablations(self):
        scripts = ROOT / "scripts/zjh_ab"
        env = {"PATH": os.environ["PATH"], "RUNALL_CONTROLLER": "npu", "LOCAL_PY": "python3"}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, env, clear=True):
            output = Path(directory) / "results"
            command = ["bash", str(scripts / "runall_final_experiments.sh"), "four_methods", "--config", str(self.config_path), "--plan",
                       "--output", str(output), "--workload", "M4", "--method", "fastsd_noprefetch", "--method", "fastsd_fifo"]
            plans = subprocess.check_output(command, cwd=ROOT, env=env, text=True, timeout=15)
            no_prefetch, no_robin = [json.loads(line) for line in plans.splitlines()]
            expected = [(no_prefetch, "fastsd_noprefetch fastsd_noprefetch disabled", "robin", "demand_only"),
                        (no_robin, "fastsd_fifo fastsd_fifo h1", "fifo", "h1")]
            for row, round_name, planner, restore in expected:
                self.assertEqual((row["batch_planner"], row["kv_restore_mode"]), (planner, restore))
                launch_env = launcher_environment(self.config, row, output, output / "spec.json", "ablation-test")
                launch = subprocess.check_output(["bash", str(scripts / "runall_five.sh"), "--plan"],
                                                 cwd=ROOT, env=launch_env, text=True, timeout=15)
                self.assertIn(round_name, launch.splitlines())
                self.assertIn(f"batch_planner={planner} kv_restore_mode={restore}", launch.splitlines())
                self.assertNotIn("target_launch_blocked=", launch)
            self.assertFalse(output.exists())

    def test_node4_layout_combines_cpu_and_exact_physical_card_counts(self):
        scripts = ROOT / "scripts/zjh_ab"
        env = dict(PATH=os.environ["PATH"], RUNALL_CONTROLLER="npu", LOCAL_PY=sys.executable)
        layout = "cpu=40,5=8,6=9,7=9"
        _, cards, physical, logical = parse_node4_draft_layout(layout, 66)
        self.assertEqual(cards, ["5", "6", "7"])
        self.assertEqual(physical, ["cpu"] * 40 + ["npu:5"] * 8 + ["npu:6"] * 9 + ["npu:7"] * 9)
        self.assertEqual(logical, ["cpu"] * 40 + ["npu:0"] * 8 + ["npu:1"] * 9 + ["npu:2"] * 9)
        with patch.dict(os.environ, FASTSD_WORKER_DEVICES=json.dumps(logical), ASCEND_RT_VISIBLE_DEVICES="5,6,7"):
            self.assertEqual(configured_worker_devices(66), logical)
            self.assertEqual(configured_worker_devices(66, visible_cards=cards), logical)
        with self.assertRaisesRegex(ValueError, "expected 66"):
            parse_node4_draft_layout("cpu=40,5=8", 66)

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, env, clear=True):
            output = Path(directory) / "results"
            command = ["bash", str(scripts / "runall_final_experiments.sh"), "four_methods", "--config", str(self.config_path), "--plan",
                       "--output", str(output), "--workload", "M2", "--draft-split", "10,10,40,66",
                       "--n4-draft-layout", layout]
            rows = [json.loads(line) for line in subprocess.check_output(command, cwd=ROOT, env=env, text=True).splitlines()]
            self.assertEqual([row["method"] for row in rows], list(METHODS))
            for row in rows:
                self.assertEqual(row["drafts"], 126)
                self.assertEqual(row["n4_worker_device_map"], physical)
                launch_env = launcher_environment(self.config, row, output, output / "spec.json", "mixed-devices")
                result = subprocess.check_output(["bash", str(scripts / "runall_five.sh"), "--plan"],
                                                 cwd=ROOT, env=launch_env, text=True)
                self.assertIn("gpu=0,1 tp=2", result)
                self.assertIn("draft_cpu=node4 workers=40\ndraft_npu=5 workers=8\ndraft_npu=6 workers=9\ndraft_npu=7 workers=9", result)
            self.assertFalse(output.exists())

    def test_m4_npu_plan_runs_five_fast_sd_variants(self):
        scripts = ROOT / "scripts/zjh_ab"
        env = {"PATH": os.environ["PATH"], "RUNALL_CONTROLLER": "npu", "LOCAL_PY": "python3",
               "TARGET_TP_SIZE": "2", "TARGET_TP_GPUS": "0,1"}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, env, clear=True):
            output = Path(directory) / "results"
            command = ["bash", str(scripts / "runall_final_experiments.sh"), "four_methods", "--config", str(self.config_path), "--plan",
                       "--output", str(output), "--workload", "M4", "--draft-split", "1,1,1,1",
                       "--n4-draft-devices", "2",
                       "--n1-gamma", "4", "--n2-gamma", "6", "--n3-gamma", "12", "--n4-gamma", "16",
                       "--specedge-max-context", "1536",
                       "--ar-prefill-chunk-tokens", "96"]
            plan = subprocess.check_output(command, cwd=ROOT, env=env, text=True, timeout=15)
            rows = [json.loads(line) for line in plan.splitlines()]
            self.assertFalse(output.exists())
            self.assertEqual([row["method"] for row in rows], list(METHODS))
            self.assertEqual({(row["dataset"], row["max_tokens"], row["token_budget"]) for row in rows},
                             {("humaneval", 400, 4096)})
            self.config["workloads"]["M4"].update(kv_budget_mib=5120, h1_prefetch_mib=1024)
            self.config_path.write_text(json.dumps(self.config))
            for budget in (0, 2048):
                override = json.loads(subprocess.check_output(
                    command + ["--method", "fastsd", "--kv-budget-mb", str(budget)], cwd=ROOT, env=env, text=True))
                self.assertEqual(override["kv_budget_mib"], budget)
                launch = launcher_environment(self.config, override, output, output / "spec.json", "override")
                self.assertEqual((launch["DIAG_KV_BUDGET_MB"], launch["KV_PREFETCH_MB"]), (str(budget), "1024"))
            for row in rows:
                with self.subTest(method=row["method"]):
                    launch_env = launcher_environment(self.config, row, output, output / "spec.json", "m4-test")
                    launch = subprocess.check_output(["bash", str(scripts / "runall_five.sh"), "--plan"],
                                                     cwd=ROOT, env=launch_env, text=True, timeout=15)
                    self.assertIn("target_model=/models/deepseek-coder-6.7b-instruct", launch)
                    self.assertIn("n4_draft_model=/models/deepseek-coder-1.3b-instruct", launch)
                    self.assertIn("dataset=humaneval", launch)
                    self.assertIn("max_tokens=400", launch)
                    self.assertIn("gpu=0,1 tp=2", launch)
                    self.assertIn("target_gamma=16 n1_gamma=4 n2_gamma=6 n3_gamma=12 n4_gamma=16", launch)
                    self.assertIn(f"continuous_batching={int(row['continuous_batching'])} "
                                  f"predicted_pool={int(row['predicted_pool'])}", launch)
                    self.assertIn(f"batch_planner={row['batch_planner']} kv_restore_mode={row['kv_restore_mode']}", launch)
                    self.assertNotIn("target_launch_blocked=", launch)

            for option, value, message in (("--token-budget", "16", "bridge"),
                                           ("--kv-budget-mb", "-1", "nonnegative budget")):
                invalid = subprocess.run(command + ["--method", "fastsd", option, value], cwd=ROOT, env=env,
                                         text=True, capture_output=True, timeout=15)
                self.assertNotEqual(invalid.returncode, 0)
                self.assertIn(message, invalid.stderr)

    def test_window_uses_qualified_completions_and_preserves_unfinished_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            spec = dict(run_id="fixture", config_id="window", method="ar", dataset_assignment="assign",
                        duration_s=900, warmup_s=60, grace_s=120, max_round_s=1800, requests=7)
            plan = [dict(sample_id=str(i), request_id=str(i), final_node="node1", final_proc_id=0,
                         scheduled_arrival_s=i, campaign_index=i) for i in range(7)]
            raw = run / "raw/node1"
            raw.mkdir(parents=True)
            (run / "measurement-start").write_text("1000")
            (run / "window-stop-epoch").write_text("1800")
            (run / "window-drain-epoch").write_text("1850")
            (raw / "starts-0.jsonl").write_text(json.dumps(dict(sample_id="5", node="node1", proc_id=0,
                                                               started_epoch_s=1750)) + "\n")
            csv_write(raw / "requests-0.csv", [dict(run_id="fixture", node="node1", proc_id=0, sample_id=str(i),
                       status="timeout" if i == 4 else "ok", success=i != 4, generated_tokens=10,
                       completion_epoch_s=epoch, ttft_ms=10, tpot_ms=2, e2e_ms=28)
                       for i, epoch in enumerate([1059, 1060, 1799, 1800, 1700])])
            trace = run / "target/final_trace"
            trace.mkdir(parents=True)
            (run / "target/scheduler_metrics.json").write_text('{"fastsd_scheduler": {"metrics_status": "complete"}}')
            (trace / "trace-summary-1.json").write_text('{"written": 1}')
            csv_write(trace / "events-1.csv", [dict(raw_json=json.dumps(dict(kind="window_forward_done",
                       epoch_ns=1100 * 10**9, batch_size=2, batch_tokens=12)))])
            self.assertEqual(collect(run, spec, plan), 1)
            summary = json.loads((run / "window_summary.json").read_text())
            self.assertEqual(summary["failed_count"], 1)
            self.assertIn("request_timeout", summary["first_hard_error"])
            self.assertEqual((summary["n_ok"], summary["n_missing"], summary["n_timeout"], summary["n_cancelled"]), (2, 1, 1, 1))
            self.assertEqual(summary["throughput_tok_s"], 20 / 840)
            self.assertEqual(summary["target_peak_batch_tokens"], 12)
            self.assertTrue(summary["truncated"])
            self.assertEqual(summary["truncate_reason"], "max_round_reached")

    def test_formal_open_loop_inflight_telemetry(self):
        root = self.config_path.parent
        raw = root / "raw/node1"
        raw.mkdir(parents=True)
        trace = root / "target/final_trace"
        trace.mkdir(parents=True)
        spec = dict(stage="four_methods", arrival_distribution="staggered_rr", dataset_assignment="replicate",
                    run_id="test", config_id="x", method="standard_sd", duration_s=600, warmup_s=0, grace_s=20,
                    max_round_s=1800, requests=1, snapshot_lookback_s=600, draft_split=[1,0,0,0],
                    worker_gamma_map={"node1":{"0":2}}, batch_size=1, token_budget=8192, kv_budget_mib=1536,
                    h1_prefetch_mib=512, edge_threads=8, n1_edge_workers=1, n1_edge_threads=8, pin_numa=1,
                    edge_max_inflight_per_slot=1, edge_token_budget=4096)
        plan = [dict(sample_id="a", request_id="a", final_node="node1", final_proc_id=0, campaign_index=0,
                     scheduled_arrival_s=0, question_sha256="a")]
        key = dict(sample_id="a", proc_id=0, node="node1", run_id="test")
        (root / "measurement-start").write_text("1000")
        (root / "window-stop-epoch").write_text("1600")
        (root / "snapshot-stop-triggered").touch()
        (raw / "issued-0.jsonl").write_text(json.dumps(dict(key, issued_s=.01, campaign_index=0)))
        (raw / "starts-0.jsonl").write_text(json.dumps(dict(key, started_epoch_s=1001)))
        csv_write(raw / "worker-gamma-0.csv", [dict(key, worker_gamma=2)])
        (raw / "edge_batch_stats_worker0.json").write_text(json.dumps(dict(worker_idx=0, threads=8, batches_run=1,
            token_budget=4096, max_inflight_per_slot=1, pin_info={"pinned":True})))
        csv_write(raw / "tokens-0.csv", [dict(key, elapsed_s=2, output_position=1, output_tokens=1, ttft_ms=1000)])
        csv_write(raw / "host_samples.csv", [dict(timestamp_epoch_s=x, draft_processes=1, draft_cpu_s=y)
                                               for x,y in [(1001,3),(1002,7)]])
        csv_write(raw / "draft-samples-0.csv", [dict(timestamp_epoch_s=t,engine=0,regular_tokens=2,
                                                      proactive_tokens=1,greedy_probes=1) for t in (1002,1600)])
        (raw / "rpc-one.jsonl").write_text("\n".join(json.dumps(dict(timestamp_epoch_s=t, kind=k,
            request_bytes=u, response_bytes=v, status=200)) for t,k,u,v in [(1002,"send",50,0),(1600,"response",0,10)]))
        (trace / "trace-summary-1.json").write_text('{"written":1}')
        csv_write(trace / "events-1.csv", [dict(raw_json=json.dumps(dict(kind="logical_verify",
            epoch_ns=1002*10**9,accepted_tokens=1,proposed_tokens=2)))])
        (root / "target/scheduler_metrics.json").write_text('{"fastsd_scheduler":{"metrics_status":"complete"}}')
        self.assertEqual(collect(root, spec, plan), 0)
        result = json.loads((root / "window_summary.json").read_text())
        self.assertEqual((result["n_issued"],result["n_ok"],result["window_accepted_tokens"]), (1,0,1))
        node, = [r for r in read_csv(root / "csv/diagnostic_nodes.csv") if r["node"] == "node1"]
        self.assertEqual((node["request_bytes"],node["response_bytes"]), ("50","0"))
        self.assertEqual((float(node["draft_cpu_quota_ratio"]), float(node["edge_new_tok_s"])), (.5,3/600))

    def test_snapshot_measures_inflight_output_and_excludes_drain(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            spec = dict(run_id="fixture", config_id="snapshot", method="fastsd", dataset_assignment="replicate",
                        duration_s=900, warmup_s=60, grace_s=0, max_round_s=1800, requests=1,
                        snapshot_lookback_s=30)
            raw = run / "raw/node1"
            raw.mkdir(parents=True)
            with patch.dict(os.environ, FASTSD_FINAL_RUN_ID="fixture", FASTSD_FINAL_NODE="node1"):
                record_worker_gamma(raw, 0, 8)
            plan = [dict(sample_id="0", request_id="0", final_node="node1", final_proc_id=0,
                         scheduled_arrival_s=860, campaign_index=0)]
            (run / "measurement-start").write_text("1000")
            stop = run / "window-stop-epoch"
            stop.write_text("1900")
            drain = run / "window-drain-epoch"
            drain.write_text("1900")
            trigger = run / "snapshot-stop-triggered"
            trigger.touch()
            trace = run / "target/final_trace"
            trace.mkdir(parents=True)
            (trace / "trace-summary-fixture.json").write_text('{"written": 5}')
            trace_rows = [
                dict(kind="window_forward_done", epoch_ns=1500 * 10**9, batch_size=120, batch_tokens=4096),
                dict(kind="window_forward_done", epoch_ns=1876 * 10**9, batch_size=42, batch_tokens=512),
                dict(kind="plan_built", plan_kind="admission", epoch_ns=1875 * 10**9, duration_ms=4),
                dict(kind="plan_built", plan_kind="lookahead", epoch_ns=1877 * 10**9, duration_ms=10),
                dict(kind="kv_rebalance", epoch_ns=1875 * 10**9, duration_ms=2, protected_count=38,
                     deficit_bytes=1024, residual_deficit_bytes=1024, eligible_victim_count=0),
            ]
            csv_write(trace / "events-fixture.csv", [dict(raw_json=json.dumps(row)) for row in trace_rows])
            (run / "target/scheduler_metrics.json").write_text('{"fastsd_scheduler":{"metrics_status":"complete"}}')
            key = dict(run_id="fixture", node="node1", proc_id=0, sample_id="0")
            csv_write(run / "raw/node1/tokens-0.csv", [
                {**key, "elapsed_s": 875, "output_position": 1, "output_tokens": 1, "ttft_ms": 15000},
                {**key, "elapsed_s": 876, "output_position": 5, "output_tokens": 4, "output_gap_ms": 1000},
                {**key, "elapsed_s": 900, "output_position": 8, "output_tokens": 3, "output_gap_ms": 24000},
            ])
            (run / "raw/node1/starts-0.jsonl").write_text(json.dumps(
                dict(sample_id="0", node="node1", proc_id=0, started_epoch_s=1872)) + "\n")
            (run / "cpu_preflight.txt").write_text("CPU preflight node=node1 host=fixture nproc=8 load1=3.50 status=ok\n")
            csv_write(run / "raw/node1/host_samples.csv", [dict(timestamp_epoch_s=1500, cpu_util_pct=100),
                                                          dict(timestamp_epoch_s=1872, cpu_util_pct=40)])
            self.assertEqual(collect(run, spec, plan), 0)
            summary = json.loads((run / "window_summary.json").read_text())
            self.assertEqual(summary["n_ok"], 0)
            self.assertEqual(summary["observed_worker_gamma_histogram"], {"8": 1})
            worker, = read_csv(run / "csv/worker_gammas.csv")
            self.assertEqual((worker["node"], worker["proc_id"], worker["worker_gamma"]), ("node1", "0", "8"))
            self.assertEqual(summary["n_cancelled"], 1)
            request, = read_csv(run / "csv/requests.csv")
            self.assertEqual((request["status"], request["stop_reason"]), ("cancelled", "snapshot_reached"))
            self.assertEqual(summary["n_snapshot_tokens"], 5)
            self.assertEqual(summary["target_peak_batch_size"], 120)
            self.assertEqual(summary["diagnostic_peak_batch_size"], 42)
            self.assertEqual(summary["diagnostic_forward_count"], 1)
            self.assertEqual(summary["diagnostic_plan_ms_p95"], 4)
            self.assertEqual(summary["diagnostic_lookahead_ms_p95"], 10)
            self.assertEqual(summary["diagnostic_rebalance_no_victim_count"], 1)
            node, = [row for row in read_csv(run / "csv/diagnostic_nodes.csv") if row["node"] == "node1"]
            self.assertEqual((node["preflight_load1"], node["cpu_util_avg_pct"], node["n_started"], node["n_completed"]),
                             ("3.5", "40.0", "1", ""))
            self.assertEqual(summary["throughput_tok_s"], 5 / 30)
            self.assertEqual((summary["goodput_s"], summary["goodput_tok_s"]), (5 / 30, 5 / 30))
            self.assertNotIn("goodput_req_s", summary)
            window_row, = read_csv(run / "window_summary.csv")
            self.assertEqual(float(window_row["goodput_s"]), 5 / 30)
            self.assertEqual((summary["ttft_p95_ms"], summary["tpot_p95_ms"]), (None, 250))
            self.assertEqual(summary["n_ttft_samples"], 0)
            self.assertEqual(summary["snapshot_first_event_ttft_avg_ms"], 15000)
            self.assertIsNone(summary["e2e_p95_ms"])
            self.assertEqual([r["snapshot_included"] for r in read_csv(run / "csv/token_events.csv")],
                             ["True", "True", "False"])
            (run / "round_failure").write_text("cleanup_failed\n")
            collect(run, spec, plan)
            summary = json.loads((run / "window_summary.json").read_text())
            self.assertTrue(summary["snapshot_reached"])
            self.assertTrue(summary["round_failed"])
            self.assertEqual(summary["throughput_tok_s"], 5 / 30)
            self.assertEqual(summary["goodput_s"], 5 / 30)
            stop.write_text("1890")
            drain.write_text("1890")
            (run / "round_failure").write_text("max_round_reached\n")
            self.assertEqual(collect(run, spec, plan), 1)
            summary = json.loads((run / "window_summary.json").read_text())
            self.assertFalse(summary["snapshot_reached"])
            self.assertIsNone(summary["throughput_tok_s"])
            self.assertIsNone(summary["goodput_s"])
            self.assertIsNone(summary["goodput_tok_s"])
            request, = read_csv(run / "csv/requests.csv")
            self.assertEqual(request["stop_reason"], "max_round_reached")

    def test_completion_and_snapshot_use_separate_latency_and_token_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            spec = dict(run_id="fixture", config_id="dual", method="fastsd", dataset_assignment="replicate",
                        duration_s=2400, warmup_s=60, grace_s=0, max_round_s=3600, requests=4,
                        snapshot_lookback_s=600, ttft_basis=TTFT_BASIS)
            schedule = {"early": 10, "boundary": 1790, "cutoff": 2398, "inflight": 1700}
            starts = {"early": 60, "boundary": 1795, "cutoff": 2398, "inflight": 1800}
            plan = [dict(sample_id=name, request_id=name, final_node="node1", final_proc_id=worker,
                         scheduled_arrival_s=arrival, campaign_index=worker)
                    for worker, (name, arrival) in enumerate(schedule.items())]
            (run / "measurement-start").write_text("1000")
            (run / "window-stop-epoch").write_text("3400")
            (run / "window-drain-epoch").write_text("3400")
            (run / "snapshot-stop-triggered").touch()
            trace = run / "target/final_trace"
            trace.mkdir(parents=True)
            (run / "target/scheduler_metrics.json").write_text('{"fastsd_scheduler":{"metrics_status":"complete"}}')
            (trace / "trace-summary-test.json").write_text('{"written":1}')
            csv_write(trace / "events-test.csv", [dict(raw_json=json.dumps(dict(kind="window_forward_done",
                       epoch_ns=2800 * 10**9, batch_size=2, batch_tokens=4)))])

            for worker, (name, first, last, completion) in enumerate((
                ("early", 90, 100, 110), ("boundary", 1799, 1800, 1800),
                ("cutoff", 2399, 2400, 2400), ("inflight", 1801, 1802, None),
            )):
                key = dict(run_id="fixture", node="node1", proc_id=worker, sample_id=name)
                later_tokens = 2 if completion is None else 1
                raw = run / "raw/node1"
                raw.mkdir(parents=True, exist_ok=True)
                with patch.dict(os.environ, FASTSD_FINAL_RUN_ID="fixture", FASTSD_FINAL_NODE="node1"):
                    recorder = TokenRecorder(raw, worker, plan[worker], 1000, worker_start=1000 + starts[name])
                    recorder.record(1000 + first, 1)
                    recorder.record(1000 + last, 1 + later_tokens)
                    if name == "inflight":
                        recorder.progress("input", 2800.5, input_token_count=100)
                        recorder.rpc("verify", 2801, {"target_queue_wait_ms": 7, "target_service_ms": 10},
                                     ahead_generated_tokens=3, ahead_reused_tokens=1, ahead_discarded_tokens=1,
                                     ahead_forward_ms=4, response_ready_to_consumed_ms=2)
                ttft = (first - starts[name]) * 1000
                measured = read_csv(raw / f"tokens-{worker}.csv")[0]
                self.assertEqual(float(measured["ttft_ms"]), ttft)
                self.assertEqual(float(measured["arrival_ttft_ms"]), (first - schedule[name]) * 1000)
                if completion is not None:
                    e2e = (completion - schedule[name]) * 1000
                    csv_write(run / f"raw/node1/requests-{worker}.csv", [
                        dict(key, status="ok", success=True, generated_tokens=2, completion_epoch_s=1000 + completion,
                             ttft_ms=ttft, ttft_basis=TTFT_BASIS, tpot_ms=(completion - first) * 1000, e2e_ms=e2e),
                    ])
                else:
                    (run / f"raw/node1/starts-{worker}.jsonl").write_text(
                        json.dumps(dict(key, started_epoch_s=2800)) + "\n")

            self.assertEqual(collect(run, spec, plan), 0)
            summary = json.loads((run / "window_summary.json").read_text())
            self.assertEqual((summary["n_ok"], summary["n_snapshot_completed"], summary["n_snapshot_tokens"]), (2, 1, 5))
            self.assertEqual(summary["completion_throughput_tok_s"], 4 / 2340)
            self.assertEqual(summary["snapshot_throughput_tok_s"], 5 / 600)
            self.assertEqual(summary["client_delivery_throughput_tok_s"], 8 / 2340)
            self.assertEqual(summary["client_tokens_from_unfinished_requests"], 4)
            self.assertEqual(summary["client_target_queue_wait_p95_ms"], 7)
            node, = read_csv(run / "csv/client_nodes.csv")
            self.assertEqual((node["client_delivered_tokens"], node["client_input_tokens_mean"],
                              node["client_observed_ahead_discarded_tokens"]), ("8", "100.0", "1.0"))
            self.assertEqual(summary["completion_ttft_avg_ms"], 17000)
            self.assertEqual(summary["completion_tpot_avg_ms"], 10500)
            self.assertEqual(summary["completion_e2e_avg_ms"], 55000)
            self.assertEqual(summary["snapshot_ttft_avg_ms"], 4000)  # boundary request only
            self.assertEqual(summary["snapshot_first_event_ttft_avg_ms"], 1000)  # inflight request
            self.assertEqual(summary["n_ttft_samples"], 1)
            self.assertAlmostEqual(summary["snapshot_tpot_avg_ms"], 2000 / 3)
            self.assertEqual(summary["snapshot_e2e_p95_ms"], 10000)
            self.assertEqual(summary["e2e_p95_ms"], summary["snapshot_e2e_p95_ms"])
            requests = {row["sample_id"]: row for row in read_csv(run / "csv/requests.csv")}
            self.assertEqual([key for key, row in requests.items() if row["snapshot_e2e_included"] == "True"], ["boundary"])

    def test_vllm_snapshot_uses_native_metrics_without_fastsd_trace(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            target = run / "target"
            target.mkdir()
            spec = dict(run_id="ar", config_id="vllm", method="ar", dataset_assignment="replicate",
                        duration_s=2400, warmup_s=60, grace_s=0, max_round_s=3600, requests=1,
                        snapshot_lookback_s=600)
            plan = [dict(sample_id="s1", final_node="node1", final_proc_id=0, campaign_index=0,
                         scheduled_arrival_s=1799)]
            (run / "measurement-start").write_text("1000")
            (run / "window-stop-epoch").write_text("3400")
            (run / "window-drain-epoch").write_text("3400")
            (run / "snapshot-stop-triggered").touch()
            (target / "scheduler_metrics.json").write_text(json.dumps(dict(fastsd_scheduler=dict(
                target_runtime="vllm", telemetry_source="vllm_prometheus", metrics_status="complete"))))
            csv_write(target / "vllm_metrics.csv", [dict(run_id="ar", timestamp_epoch_s=2801,
                                                       metric="generation_tokens_total", value=2)])
            key = dict(run_id="ar", node="node1", proc_id=0, sample_id="s1")
            csv_write(run / "raw/node1/tokens-0.csv", [
                dict(key, elapsed_s=1800, output_position=1, output_tokens=1, ttft_ms=1000),
                dict(key, elapsed_s=1801, output_position=2, output_tokens=1, output_gap_ms=1000),
            ])
            self.assertEqual(collect(run, spec, plan), 0)
            summary = json.loads((run / "window_summary.json").read_text())
            self.assertEqual(summary["target_runtime"], "vllm")
            self.assertTrue(summary["target_metrics_complete"])
            self.assertEqual(summary["snapshot_throughput_tok_s"], 2 / 600)
            self.assertIsNone(summary["target_forward_count"])
            self.assertIsNone(summary["io_stall_s"])
            metric, = read_csv(run / "csv/vllm_metrics.csv")
            self.assertEqual(metric["config_id"], "vllm")
            self.assertEqual(collect(run, {**spec, "run_id": "other"}, plan), 1)

    def test_specedge_snapshot_releases_a_sealed_batch_without_forward(self):
        inbox = WorkerInbox()
        inbox.put(dict(proc_id=4, task_type="verify"))
        reserved, released, errors = [], [], []
        sealed = False

        def seal(*args):
            nonlocal sealed
            sealed = True

        run_dynamic_fifo(inbox, 1, admit=lambda req: req,
                         execute=lambda _: self.fail("forward after cutoff"),
                         reserve=reserved.extend, release=released.extend,
                         reject=lambda req, err: errors.append((req["proc_id"], err)),
                         control=lambda _: None, maintenance=lambda: None,
                         sealed=seal, phase_done=lambda *args: None, stop_requested=lambda: sealed)
        self.assertEqual(reserved, [4])
        self.assertEqual(released, [4])
        self.assertEqual(errors, [(4, "target worker stopped at snapshot cutoff")])

    def test_failed_and_undefined_requests_do_not_pass_joint_slo(self):
        result = goodput([
            {"success": True, "ttft_ms": 10, "tpot_ms": 2, "e2e_ms": 12},
            {"success": True, "ttft_ms": 10, "tpot_ms": None, "e2e_ms": 10},
            {"success": False, "ttft_ms": 0, "tpot_ms": 0, "e2e_ms": 0},
        ], 4, {key: 20 for key in METRICS})
        self.assertEqual(result["ttft_ms_satisfied"], 2)
        self.assertEqual(result["joint_satisfaction_ratio"], 1 / 3)
        self.assertEqual(result["joint_goodput_rps"], .25)

    def test_lock_uses_only_complete_256_requests_and_is_immutable(self):
        with tempfile.TemporaryDirectory() as temporary:
            report = Path(temporary)
            for repeat in (1, 2, 3):
                directory = report / "rounds" / f"run{repeat}" / "conditions" / "csv"
                csv_write(directory / "runs.csv", [dict(run_id=f"run{repeat}", stage="calibrate",
                    method="fastsd", drafts=256, status="complete", workload="M2", repetition=repeat)])
                csv_write(directory / "requests.csv", [dict(success=True, ttft_ms=11, tpot_ms=2.1, e2e_ms=81),
                    dict(success=False, ttft_ms=5000, tpot_ms=100, e2e_ms=5000)])
            lock = report / "slo_thresholds.csv"
            steps = dict(ttft_ms=10, tpot_ms=1, e2e_ms=100)
            calibrate(report, steps, 3, ["M2"])
            row, = read_csv(lock)
            self.assertEqual([row[key] for key in METRICS], ["20.0", "3.0", "100.0"])
            original = lock.read_bytes()
            calibrate(report, {key: 1 for key in METRICS}, 3, ["M2"])
            self.assertEqual(lock.read_bytes(), original)

    def test_kv_copy_classification_uses_matching_consumption(self):
        common = dict(pid=1, cache_owner="s", session_epoch=1, content_version=2,
                      valid_len=4, chunk_end=1, bytes=32)
        copies = [
            {**common, "kind": "kv_copy_submit", "ticket_id": 1, "mono_ns": 100,
             "direction": "d2h", "destination_identity": 900, "purpose": "offload"},
            {**common, "kind": "kv_copy_submit", "ticket_id": 2, "mono_ns": 200,
             "direction": "h2d", "source_identity": 900, "purpose": "prefetch"},
            {**common, "kind": "kv_copy_submit", "ticket_id": 3, "mono_ns": 300,
             "direction": "h2d", "source_identity": 900, "purpose": "demand"},
        ]
        spans = [dict(kind="cuda_span", operation="kv_copy", pid=1, ticket_id=index, chunk_end=1,
                      start_ms=index, end_ms=index + 1) for index in (1, 2, 3)]
        consume = dict(kind="kv_consumed", pid=1, ticket_id=3, mono_ns=400)
        forward = dict(kind="cuda_span", operation="target_forward", start_ms=2.5, end_ms=3.5)
        result = transfer_rows([*copies, *spans, consume, forward], True)
        self.assertEqual([row["useful"] for row in result], [True, False, True])
        self.assertEqual([row["repeated_block"] for row in result], [False, False, True])
        self.assertEqual([row["device_compute_overlap_ms"] for row in result], [0, .5, .5])
        self.assertIsNone(transfer_rows([*copies, *spans, consume], False)[1]["useful"])
