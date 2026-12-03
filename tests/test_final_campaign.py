from collections import defaultdict
import json
from pathlib import Path
import tempfile
import unittest

from scripts.zjh_ab.final_campaign import ROOT, build_plan, launcher_environment
from scripts.zjh_ab.final_report import METRICS, calibrate, collect, csv_write, goodput, json_lines, read_csv, transfer_rows
from scripts.zjh_ab.final_workload import replicate, shard
from src.specedge_scheduler import WorkerInbox, run_dynamic_fifo


class FinalCampaignTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "configs/evaluation/fastsd_final.example.json").read_text())

    def test_final_config_uses_shared_sampling_and_automatic_token_budget(self):
        rows, _ = build_plan(self.config, "main", ["M1"])
        for row in rows:
            self.assertEqual(row["token_budget"], row["batch_size"] * (row["target_gamma"] + 1))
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
            one = shard("mgsm", source, directory / "one", 2.0, 12, [4, 0, 0, 0])
            two = shard("mgsm", source, directory / "two", 2.0, 12, [2, 0, 2, 0])
            self.assertEqual(len({row["sample_id"] for row in one}), 4)
            self.assertEqual([row["scheduled_arrival_s"] for row in one],
                             [row["scheduled_arrival_s"] for row in two])
            self.assertEqual([row["question"] for row in two], ["first", "second", "first", "second"])
            self.assertFalse((directory / "two" / "node2").exists())

    def test_four_methods_share_full_dataset_per_draft_and_run_once(self):
        rows, skipped = build_plan(self.config, "four_methods")
        self.assertFalse(skipped)
        self.assertEqual([row["method"] for row in rows], ["ar", "standard_sd", "specedge", "fastsd"])
        counts = rows[0]["draft_split"]
        self.assertEqual({(r["requests"], r["dataset_assignment"], r["repetition"]) for r in rows},
                         {(164 * sum(counts), "replicate", 1)})
        self.assertEqual({tuple(r["request_split"]) for r in rows}, {tuple(164 * count for count in counts)})
        self.assertEqual({r["snapshot_lookback_s"] for r in rows}, {30})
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

    def test_four_methods_pass_node_gammas_and_size_budget_for_active_nodes(self):
        self.config.update(gamma=8, batch_size=32, token_budget=None)
        self.config["draft_splits"][str(self.config["mechanism_drafts"])] = [30, 8, 90, 0]
        uniform, _ = build_plan(self.config, "four_methods")
        self.config["node_gammas"] = {"node1": 4, "node3": 16, "node4": 32}
        mixed, _ = build_plan(self.config, "four_methods")
        for before, after in zip(uniform, mixed):
            self.assertNotEqual(before["config_id"], after["config_id"])
            self.assertEqual(after["target_gamma"], 16)
            self.assertEqual(after["token_budget"], 32 * (16 + 1))
            env = launcher_environment(self.config, after, Path("/report"), Path("/spec.json"), "test")
            self.assertEqual([env[f"N{node}_GAMMA"] for node in range(1, 5)], ["4", "8", "16", "32"])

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
            self.assertEqual(collect(run, spec, plan), 0)
            summary = json.loads((run / "window_summary.json").read_text())
            self.assertEqual((summary["n_ok"], summary["n_missing"], summary["n_timeout"], summary["n_cancelled"]), (2, 1, 1, 1))
            self.assertEqual(summary["throughput_tok_s"], 20 / 840)
            self.assertEqual(summary["target_peak_batch_tokens"], 12)
            self.assertTrue(summary["truncated"])
            self.assertEqual(summary["truncate_reason"], "max_round_reached")

    def test_snapshot_measures_inflight_output_and_excludes_drain(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            spec = dict(run_id="fixture", config_id="snapshot", method="fastsd", dataset_assignment="replicate",
                        duration_s=900, warmup_s=60, grace_s=0, max_round_s=1800, requests=1,
                        snapshot_lookback_s=30)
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
            (trace / "trace-summary-fixture.json").write_text('{"written": 0}')
            (run / "target/scheduler_metrics.json").write_text('{"fastsd_scheduler":{"metrics_status":"complete"}}')
            key = dict(run_id="fixture", node="node1", proc_id=0, sample_id="0")
            csv_write(run / "raw/node1/tokens-0.csv", [
                {**key, "elapsed_s": 875, "output_position": 1, "output_tokens": 1, "ttft_ms": 15000},
                {**key, "elapsed_s": 876, "output_position": 5, "output_tokens": 4, "output_gap_ms": 1000},
                {**key, "elapsed_s": 900, "output_position": 8, "output_tokens": 3, "output_gap_ms": 24000},
            ])
            (run / "raw/node1/starts-0.jsonl").write_text(json.dumps(
                dict(sample_id="0", node="node1", proc_id=0, started_epoch_s=1860)) + "\n")
            self.assertEqual(collect(run, spec, plan), 0)
            summary = json.loads((run / "window_summary.json").read_text())
            self.assertEqual(summary["n_ok"], 0)
            self.assertEqual(summary["n_cancelled"], 1)
            request, = read_csv(run / "csv/requests.csv")
            self.assertEqual((request["status"], request["stop_reason"]), ("cancelled", "snapshot_reached"))
            self.assertEqual(summary["n_snapshot_tokens"], 5)
            self.assertEqual(summary["throughput_tok_s"], 5 / 30)
            self.assertEqual((summary["goodput_s"], summary["goodput_tok_s"]), (5 / 30, 5 / 30))
            self.assertNotIn("goodput_req_s", summary)
            window_row, = read_csv(run / "window_summary.csv")
            self.assertEqual(float(window_row["goodput_s"]), 5 / 30)
            self.assertEqual((summary["ttft_p95_ms"], summary["tpot_p95_ms"]), (15000, 250))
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
