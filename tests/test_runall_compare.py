import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.zjh_ab import runall_compare
from scripts.zjh_ab.latency_percentiles import write_report


class RunallCompareTests(unittest.TestCase):
    def test_methods_share_workload_and_use_expected_scheduler(self):
        root = runall_compare.ROOT
        config_file = root / "baselines/specedge/integration/qwen3.comparison.example.json"
        config = json.loads(config_file.read_text())
        config["repo_path_linux"] = str(root)
        config["dataset"]["name"] = "gsm8k"
        layout = runall_compare.eval_suite.output_layout(config)
        manifest = {"instances": 128, "workload_hash": "test-workload"}

        for method in runall_compare.METHODS:
            target, edge, _, _ = runall_compare.build_commands(config, layout, manifest, method, 600)
            self.assertEqual(edge[edge.index("--dataset") + 1], "gsm8k")
            self.assertEqual(edge[edge.index("--num_drafts") + 1], "128")
            self.assertIn(str(layout["canonical"]), edge)
            self.assertIn("test-workload", edge)
            fastsd = method.startswith("fastsd")
            mode = {"ar": "vanilla", "standard_sd": "standard_sd", "specedge_validate": "specedge"}.get(method, "fastsd")
            for command in (target, edge):
                self.assertEqual(command[command.index("--server_sched_mode") + 1], mode)
                self.assertEqual("--kv_prefetch" in command, fastsd and not method.endswith("_noprefetch"))
                self.assertEqual("--validate_chain" in command, fastsd or method == "specedge_validate")
                self.assertEqual("--predicted_pool" in command, fastsd)
                if method == "ar":
                    self.assertEqual(command[command.index("--scheduler_policy") + 1], "fifo")
                if fastsd:
                    self.assertEqual(command[command.index("--scheduler_policy") + 1],
                                     "fifo" if method == "fastsd_fifo" else "legacy")

    def test_wait_lambda_reaches_only_the_fastsd_target(self):
        config_file = runall_compare.ROOT / "baselines/specedge/integration/qwen3.comparison.example.json"
        config = json.loads(config_file.read_text())
        config["topology"]["wait_lambda"] = 0.0
        layout = runall_compare.eval_suite.output_layout(config)
        manifest = {"instances": 128, "workload_hash": "test-workload"}
        target, edge, _, _ = runall_compare.build_commands(config, layout, manifest, "fastsd", 600)
        self.assertIn("FASTSD_WAIT_LAMBDA=0.0", target)
        self.assertIn("FASTSD_WAIT_LINEAR_UNTIL_S=0", target)
        self.assertIn("FASTSD_WAIT_LINEAR_ALPHA=", target)
        self.assertFalse(any(arg.startswith("FASTSD_WAIT_") for arg in edge))
        standard, _, _, _ = runall_compare.build_commands(config, layout, manifest, "standard_sd", 600)
        self.assertFalse(any(arg.startswith("FASTSD_WAIT_") for arg in standard))

    def test_round_waits_for_owned_listener_then_collects_before_port_check(self):
        root = runall_compare.ROOT
        args = SimpleNamespace(target_ssh=None, startup_timeout=2, timeout=2)
        config = {"topology": {}}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            layout = {"local_root": output, "node2_root": output,
                      "execution": {"node2_repo": str(root), "node2_target_python": "python"}}
            commands = (["target"], ["edge"], output / "ar" / "target", 18001)
            actions = []

            def run_command(command, **kwargs):
                action = command[2] if command[0] != "curl" else command[-1].rsplit("/", 1)[-1]
                actions.append(action)
                output = "running" if action == "status" else '{"worker_alive": false}' if action == "health" else ""
                return SimpleNamespace(stdout=output, returncode=0)

            with (patch.object(runall_compare.subprocess, "run", side_effect=run_command),
                  patch.object(runall_compare.subprocess, "check_output", return_value="0"),
                  patch.object(runall_compare.urllib.request, "urlopen", return_value=BytesIO(b'{"status": "ok"}'))):
                runall_compare.execute_round(args, config, layout, "ar", commands, [])

            self.assertEqual(actions, ["check-port", "start", "status", "owns-port", "start",
                                       "owns-port", "exit", "health", "stop", "stop", "check-port"])

    def test_report_uses_valid_samples_and_records_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "run_manifest.json").write_text(json.dumps({
                "run_id": "smoke", "workload_hash": "test-workload", "instances": 2, "num_requests": 3,
                "dataset": {"name": "humaneval", "arrival_distribution": "poisson", "arrival_rate_rps": 1.6, "arrival_seed": 42},
            }))
            edge = root / "ar" / "edge"
            edge.mkdir(parents=True)
            records = [
                {"generated_tokens": 3, "request_e2e_ms": 30, "ttft_ms": 10, "tpot_ms": 10},
                {"generated_tokens": 1, "e2e_ms": 60, "ttft_ms": 60, "tpot_ms": 0, "ttft_fallback_to_e2e": True},
                {"generated_tokens": 2, "e2e_ms": 1000, "ttft_ms": 90, "tpot_ms": 910, "success": False},
            ]
            (edge / "edge_metrics_proc0.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
            text = write_report(root).read_text()
            self.assertIn("successful=2 failed=1 TTFT_fallback=1", text)
            header, e2e = next(
                (header.split("\t"), row.split("\t"))
                for header, row in zip(text.splitlines(), text.splitlines()[1:]) if row.startswith("e2e_ms\t")
            )
            self.assertEqual(e2e[header.index("p50")], "45.000")
            self.assertEqual(e2e[header.index("p99.9")], "59.970")
            self.assertIn("tpot_ms\t1\t1\t10.000", text)
            self.assertIn("queue_wait_ms\t0\t2\tn/a", text)
