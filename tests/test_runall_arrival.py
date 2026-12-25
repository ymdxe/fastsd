import argparse
import contextlib
import io
import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.zjh_ab import runall_arrival as arrival
from scripts.zjh_ab import runall_lambda as lambda_sweep


class ArrivalSweepTests(unittest.TestCase):
    def arguments(self, directory, rates):
        return SimpleNamespace(reports_dir=directory / "reports", rates=rates, plan=False,
                               port_base=42003, tunnel_base=42004, ttft_p95_limit_ms=None)

    def test_rate_parser_and_default_grid(self):
        self.assertEqual(arrival.parse_rates("1.6, 2.4,3.2,4.0"), [1.6, 2.4, 3.2, 4.0])
        self.assertEqual(arrival.parse_rates(arrival.DEFAULT_RATES), [0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0])
        for invalid in ("", "0", "-0.1", "nan", "inf", "1.6,", "1.6,1.60", "bad"):
            with self.subTest(invalid=invalid), self.assertRaises(argparse.ArgumentTypeError):
                arrival.parse_rates(invalid)

    def test_shell_plan_uses_fresh_ids_without_io_side_effects(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            marker = directory / "called"
            for name in ("ssh", "nvidia-smi"):
                executable = directory / name
                executable.write_text(f'#!/bin/sh\ntouch "{marker}"\nexit 1\n')
                executable.chmod(0o700)
            command = ["bash", str(arrival.ROOT / "scripts/zjh_ab/runall_arrival.sh"), "--plan", "--rates", "1.6,2.4",
                       "--port-base", "42003", "--tunnel-base", "42004",
                       "--reports-dir", str(directory / "reports")]
            environment = {**os.environ, "DATASET_ASSIGNMENT": "shard", "PATH": f"{directory}:{os.environ['PATH']}",
                           "SSH_CONTROL_DIR": str(directory / "ssh-control")}
            first = subprocess.check_output(command, cwd=directory, env=environment, text=True)
            second = subprocess.check_output(command, cwd=directory, env=environment, text=True)
            self.assertIn("instances=128 split=20/16/44/48 threads=4 requests=31/31/51/51", first)
            self.assertIn("runall_humaneval_128.sh", first)
            self.assertNotIn("runall_compare.py", first)
            self.assertEqual(first.count("\nfastsd_h1_A1 fastsd h1\n"), 2)
            self.assertEqual(len(re.findall(r"^rate=.* run_tag=", first, re.M)), 2)
            self.assertNotEqual(re.findall(r"^rate=.* run_tag=(\S+)", first, re.M),
                                re.findall(r"^rate=.* run_tag=(\S+)", second, re.M))
            for rates, total in zip(re.findall(r"node_arrival_rates=(\S+)", first), [1.6, 2.4]):
                node_rates = list(map(float, rates.split("/")))
                self.assertEqual(len(node_rates), 4)
                for actual, requests in zip(node_rates, (31, 31, 51, 51)):
                    self.assertAlmostEqual(actual, total * requests / 164)
            self.assertEqual(re.findall(r"port_base=(\d+) tunnel_base=(\d+)", first),
                             [("42003", "42004"), ("42005", "42006")])
            self.assertFalse((directory / "reports").exists())
            self.assertFalse((directory / "ssh-control").exists())
            self.assertFalse(marker.exists())

    def test_sweep_uses_node_split_and_threads_from_environment(self):
        topology = dict(DATASET_ASSIGNMENT="shard", TOTAL_DRAFTS="120", N1_DRAFTS="18", N2_DRAFTS="14", N3_DRAFTS="42", N4_DRAFTS="46",
                        N1_REQUESTS="30", N2_REQUESTS="32", N3_REQUESTS="50", N4_REQUESTS="52", EDGE_THREADS="3")
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, topology):
            _, report, rounds = arrival.build_plan(self.arguments(Path(temporary), [1.6]))
            plan = arrival.plan_text(report, rounds)
        self.assertIn("instances=120 split=18/14/42/46 threads=3 requests=30/32/50/52", plan)

    def test_oom_and_collision_do_not_stop_later_rates(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            directory = Path(temporary)
            args = self.arguments(directory, [1.6, 1.8, 2.0])
            fixed_rate, report, rounds = arrival.build_plan(args)
            occupied = rounds[1][2] / rounds[1][1]
            sentinel = occupied / "rounds.json"
            invoked = []

            def execute(command, log):
                self.assertEqual(command[-2:], ["bash", str(arrival.RUNNER)])
                actual = dict(part.split("=", 1) for part in command[1:-2])
                invoked.append(actual)
                if actual["ARRIVAL_RATE"] == "1.6":
                    log.write_text("RuntimeError: NPU out of memory\n")
                    occupied.mkdir(parents=True)
                    sentinel.write_text("previous run")
                else:
                    log.write_text("WARN: edge failed for trial\n")
                return 1

            with (patch.object(arrival, "build_plan", return_value=(fixed_rate, report, rounds)),
                  patch.object(arrival, "execute_rate", side_effect=execute)):
                self.assertEqual(arrival.run(args), 1)
            self.assertEqual([row["ARRIVAL_RATE"] for row in invoked], ["1.6", "2.0"])
            self.assertEqual([row["PORT_BASE"] for row in invoked], ["42003", "42007"])
            self.assertEqual(sentinel.read_text(), "previous run")
            results = arrival.load_json(report / "arrival_summary.json")
            self.assertEqual([row["status"] for row in results["runs"]], ["oom", "failed", "edge_failure"])
            self.assertIsNone(results["runs"][0]["io_stall_ms"])
            self.assertIsNone(results["selection"]["best_rate"])
            self.assertEqual((report / "arrival_summary.tsv").read_text().splitlines()[0].split("\t"), list(arrival.FIELDS))

    def test_lambda_plan_and_values(self):
        self.assertEqual(lambda_sweep.parse_lambdas(lambda_sweep.DEFAULT_LAMBDAS), [step / 400 for step in range(13)])
        for invalid in ("-0.001", "nan", "0,-0.0", "0.01,1e-2"):
            with self.subTest(invalid=invalid), self.assertRaises(argparse.ArgumentTypeError):
                lambda_sweep.parse_lambdas(invalid)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            command = ["bash", str(arrival.ROOT / "scripts/zjh_ab/runall_lambda.sh"), "--plan", "--lambdas", "0,0.01",
                       "--arrival-rate", "2.4", "--reports-dir", str(directory / "reports")]
            plan = subprocess.check_output(command, cwd=directory, text=True)
            self.assertEqual(plan.count("arrival_distribution=poisson fastsd_rate=2.4"), 2)
            self.assertIn("aging=exp(lambda * wait_s)", plan)
            self.assertEqual(len(re.findall(r"^lambda=.* run_tag=", plan, re.M)), 2)
            self.assertFalse((directory / "reports").exists())

    def test_lambda_sweep_reports_effective_coefficient_and_continues_on_mismatch(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            directory = Path(temporary)
            args = self.arguments(directory, None)
            args.arrival_rate, args.lambdas = 2.4, [0.0, 0.01]
            fixed_rate, report, rounds = arrival.build_plan(args, sweep="lambda")
            actual_configs = []

            def execute(command, log):
                actual_configs.append(dict(part.split("=", 1) for part in command[1:-2]))
                return 0

            measured = {"complete": True, "status": "complete", "wait_priority_config": {
                "lambda": 0.01, "formula": "exp", "linear_until_s": 0,
            }}
            with (patch.object(arrival, "execute_rate", side_effect=execute),
                  patch.object(arrival, "summarize", side_effect=[dict(measured), dict(measured)])):
                self.assertEqual(arrival.run_sweep(args, report, rounds, sweep="lambda", fixed_rate=fixed_rate), 1)
            self.assertEqual([actual["ARRIVAL_RATE"] for actual in actual_configs], ["2.4", "2.4"])
            self.assertEqual([actual["WAIT_LAMBDA"] for actual in actual_configs], ["0.0", "0.01"])
            self.assertEqual([actual["WAIT_LINEAR_UNTIL_S"] for actual in actual_configs], ["0", "0"])
            summary = arrival.load_json(report / "lambda_summary.json")
            self.assertEqual([row["status"] for row in summary["runs"]], ["lambda_unverified", "complete"])
            self.assertEqual([row["lambda_verified"] for row in summary["runs"]], [False, True])
            self.assertEqual([row["effective_lambda"] for row in summary["runs"]], [0.01, 0.01])
            self.assertTrue((report / "lambda_summary.tsv").is_file())

    def test_port_overlap_and_overflow_fail_before_launch(self):
        args = self.arguments(Path("unused"), [1.6, 2.4])
        for port, tunnel in ((42003, 42005), (65534, 65535)):
            args.port_base, args.tunnel_base = port, tunnel
            with self.subTest(port=port, tunnel=tunnel), self.assertRaisesRegex(ValueError, "port"):
                arrival.build_plan(args)

    def test_queue_trend_and_selection(self):
        stable = [{"scheduled_arrival_s": index, "target_prefill_queue_wait_ms": 10} for index in range(12)]
        growing = [{**row, "target_prefill_queue_wait_ms": index * 20} for index, row in enumerate(stable)]
        self.assertEqual(arrival.queue_trend(stable), (False, [10, 10, 10]))
        self.assertTrue(arrival.queue_trend(growing)[0])
        self.assertIsNone(arrival.queue_trend([{}] * 12)[0])

        fallback = dict(rate=1.6, run_id="slow", complete=True, oom=False, status="complete", ttft_p95=20,
                        queue_wait_growing=False, gpu_util_avg=65, goodput_tok_s=110)
        target = {**fallback, "rate": 1.8, "run_id": "target", "gpu_util_avg": 85, "goodput_tok_s": 100}
        tail = {**target, "rate": 2.0, "goodput_tok_s": 130, "ttft_p95": 100}
        queue = {**target, "rate": 2.2, "goodput_tok_s": 150, "queue_wait_growing": True}
        result = arrival.select_best([fallback, target, tail, queue], None)
        self.assertEqual(result["best_run_id"], "target")
        self.assertEqual(result["ttft_p95_limit_ms"], 60)
        self.assertEqual(tail["selection_exclusion"], "ttft_p95_missing_or_above_limit")
        self.assertEqual(queue["selection_exclusion"], "queue_wait_growing")

    def test_gpu_samples_use_target_epoch_window(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "gpu_samples.csv"
            output.write_text("# monitor\n"
                              "1970-01-01T00:00:00+00:00,10,0,1,GPU,200,5,7000,80,20\n"
                              "1970-01-01T00:00:01+00:00,11,1,1,GPU,200,70,7000,80,20\n"
                              "1970-01-01T00:00:02+00:00,12,2,1,GPU,200,90,7000,80,20\n"
                              "1970-01-01T00:00:03+00:00,13,3,1,GPU,200,0,7000,80,20\n")
            window = arrival.target_measurement_window([dict(target_arrival_epoch_ns=1_000_000_000,
                                                             target_completion_epoch_ns=2_000_000_000)])
            self.assertEqual(arrival.gpu_utilization(output, window), (80, 2, [1]))

    def test_summary_reads_target_artifacts_and_preserves_missing_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = Path(temporary)
            edge = result / "test_fastsd_h1_A1" / "edge"
            target = result / "target"
            edge.mkdir(parents=True)
            target.mkdir()
            record = dict(task_id="HumanEval/0", queue_wait_ms=4, ttft_ms=20, tpot_ms=10, e2e_ms=40,
                          generated_tokens=3, actual_arrival_s=1, completion_s=1.04,
                          io_stall_ms_total=0.0, io_stall_count=0, exposed_h2d_stall_ms=0.0,
                          io_stall_available=True)
            (edge / "edge_metrics_proc0.jsonl").write_text(json.dumps(record) + "\n")
            arrival.write_json(result / "report.json", [{"complete": True, "expected_requests": 1, "span_s": 0.04}])
            arrival.write_json(target / "energy_metrics.json", {"system_energy_j": 57})
            arrival.write_json(target / "scheduler_metrics.json", {"fastsd_scheduler": {"cache_transfers": {"h2d_bytes": 0}}})
            row = arrival.summarize(1.6, "test", result, result / "runner.log", 0)
            self.assertTrue(row["complete"])
            self.assertEqual(row["target_queue_wait_p50"], 4)
            self.assertEqual(row["ttft_p95"], 20)
            self.assertAlmostEqual(row["tok_s"], 75)
            self.assertAlmostEqual(row["goodput_tok_s"], 75)
            self.assertEqual(row["io_stall_ms"], 0)
            self.assertEqual(row["h2d_bytes"], 0)
            self.assertEqual(row["energy_j"], 57)
            self.assertIsNone(row["evictions"])
            self.assertIsNone(row["gpu_util_avg"])

if __name__ == "__main__":
    unittest.main()
