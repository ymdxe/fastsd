"""The offload comparison changes only victim choice within each scheduler."""

import os
from pathlib import Path
import random
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts.zjh_ab.final_campaign import ROOT, KV_VICTIM_METHODS, VALIDATE_VICTIM_METHODS, POOL_METHODS, build_plan, launcher_environment
from src.cache_residency import CPU_RESIDENT, EVICTION_PENDING, ResidencyManager
from src.util import parse_arguments


class KVVictimPolicyTests(unittest.TestCase):
    def test_random_victims_are_seeded_and_ignore_recency_and_cost(self):
        def populated(seed, reverse_cost):
            m = ResidencyManager(budget_bytes=1000, victim_policy="random", seed=seed)
            for i in range(10):
                m.note_created(i, nbytes=100 + i)
                m.note_used(i, 9 - i if reverse_cost else i)
                m.note_request_cost(i, draft_total_time=100 * (9 - i if reverse_cost else i))
            return m

        first, second = populated(1234, False), populated(1234, True)
        expected_rng = random.Random(1234)
        global_state = random.getstate()
        for _ in range(4):
            expected = list(range(10))
            expected_rng.shuffle(expected)
            self.assertEqual(first.rank_victims(20), expected)
            self.assertEqual(second.rank_victims(20), expected)
        self.assertEqual(random.getstate(), global_state)
        self.assertEqual(first.stats()["victim_policy"], "random")

    def test_random_keeps_protection_and_reclaims_only_deficit(self):
        m = ResidencyManager(budget_bytes=1000, victim_policy="random", seed=12)
        for pid in ("a", "b", "c", "protected", "excluded", "cpu", "transferring"):
            m.note_created(pid, nbytes=100)
        m.note_created("empty", nbytes=0)
        m.protect("protected", 10)
        m.transition("cpu", EVICTION_PENDING)
        m.transition("cpu", CPU_RESIDENT)
        m.transition("transferring", EVICTION_PENDING)
        self.assertEqual(set(m.rank_victims(10, exclude={"excluded"})), {"a", "b", "c"})
        selected = m.select_victims(150, 10, exclude={"excluded"})
        self.assertEqual(len(selected), 2)
        self.assertEqual(len(set(selected)), 2)
        self.assertTrue(set(selected) <= {"a", "b", "c"})
        self.assertEqual(m.select_victims(0, 10), [])
        self.assertEqual(set(m.select_victims(1000, 10, exclude={"excluded"})), {"a", "b", "c"})

    def test_cli_defaults_and_overrides(self):
        def parse(*args):
            with patch.object(sys, "argv", ["test", *args]):
                return parse_arguments()

        with patch.dict(os.environ, {}, clear=True):
            for mode, default in (("standard_sd", "lru"), ("fastsd", "cost_minus_idle_descending")):
                self.assertEqual(parse("--server_sched_mode", mode).kv_residency_victim_policy, default)
                for policy in ("lru", "cost_minus_idle_descending", "random"):
                    with self.subTest(mode=mode, policy=policy):
                        args = parse("--server_sched_mode", mode, "--kv_residency_victim_policy", policy)
                        self.assertEqual(args.kv_residency_victim_policy, policy)
        with patch.dict(os.environ, {"KV_RESIDENCY_VICTIM_POLICY": "random"}):
            self.assertEqual(parse("--server_sched_mode", "standard_sd").kv_residency_victim_policy, "random")
            self.assertEqual(parse("--server_sched_mode", "specedge").kv_residency_victim_policy, "lru")


class KVVictimExperimentTests(unittest.TestCase):
    def setUp(self):
        # Independent of deployment-specific config files and model weights.
        self.config = dict(
            workloads={"M4": dict(dataset="humaneval", target="deepseek-coder-6.7b-instruct",
                                  draft="deepseek-coder-1.3b-instruct", main_requests=164)},
            models_root="/models", priority_workloads=["M4"], mechanism_drafts=8,
            draft_splits={"8": [2, 2, 4, 0]}, base_rate_rps=1.6, edge_threads=2,
            max_tokens=400, warmup_requests=0, repetitions=3, seed=1234,
            kv_budget_mib={"low": 4096, "high": 2048}, no_offload={"low": False, "high": False},
            runall_controller="npu",
        )

    def test_six_matched_methods_and_low_high_pressure(self):
        rows, skipped = build_plan(self.config, "four_methods", method_filter=KV_VICTIM_METHODS)
        self.assertFalse(skipped)
        self.assertEqual([r["method"] for r in rows], list(KV_VICTIM_METHODS))
        self.assertEqual(len({r["config_id"] for r in rows}), 6)
        for group in ("fastsd", "standard_sd"):
            group_rows = [r for r in rows if r["method"].startswith(group)]
            self.assertEqual({r["kv_victim_policy"] for r in group_rows},
                             {"random", "lru", "cost_minus_idle_descending"})
            shared = [{k: v for k, v in r.items() if k not in {"method", "config_id", "kv_victim_policy"}}
                      for r in group_rows]
            self.assertEqual(shared, [shared[0]] * 3)
        pressure_rows, _ = build_plan(self.config, "kv")
        for pressure in ("low", "high"):
            subset = [r for r in pressure_rows if r["pressure"] == pressure]
            self.assertEqual(len(subset), 18)
            self.assertEqual({r["method"] for r in subset}, set(KV_VICTIM_METHODS))
        self.assertEqual([r["method"] for r in build_plan(self.config, "four_methods")[0]],
                         ["ar", "standard_sd", "specedge", "fastsd"])

    def test_fastsd_uses_latest_predicted_pool(self):
        rows, skipped = build_plan(self.config, "four_methods", method_filter=["fastsd"])
        self.assertFalse(skipped)
        row = rows[0]
        self.assertTrue(row["predicted_pool"])
        self.assertTrue(row["continuous_batching"])
        self.assertEqual(row["prefill_protocol"], "validate_chain")
        self.assertEqual(row["kv_restore_mode"], "h1")
        self.assertEqual(row["batch_planner"], "robin")
        self.assertFalse(row["prefetch_session_lookahead"])
        self.assertEqual(row["kv_victim_policy"], "cost_minus_idle_descending")

    def test_validate_preserves_fused_protocol(self):
        rows, skipped = build_plan(self.config, "four_methods", method_filter=VALIDATE_VICTIM_METHODS)
        self.assertFalse(skipped)
        self.assertEqual([r["method"] for r in rows], list(VALIDATE_VICTIM_METHODS))
        self.assertEqual({r["prefill_protocol"] for r in rows}, {"validate_chain"})
        shared = [{k: v for k, v in r.items() if k not in {"method", "config_id", "kv_victim_policy"}}
                  for r in rows]
        self.assertEqual(shared, [shared[0]] * 3)

    def test_zero_budget_rejected(self):
        self.config["kv_budget_mib"]["low"] = 0
        for method in KV_VICTIM_METHODS:
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, "positive KV budget"):
                build_plan(self.config, "four_methods", method_filter=[method])
        for method in ("fastsd_validate_predicted_pool_lru", "fastsd_validate_predicted_pool_random",
                       "fastsd_predicted_pool_lru", "fastsd_predicted_pool_random",
                       "fastsd_validate_predicted_pool_no_prefetch_lru",
                       "fastsd_validate_predicted_pool_no_prefetch_random",
                       "fastsd_predicted_pool_no_prefetch_lru",
                       "fastsd_predicted_pool_no_prefetch_random"):
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, "positive KV budget"):
                build_plan(self.config, "four_methods", method_filter=[method])

    def test_pool_ablation_matched_by_protocol_and_pressure(self):
        def partner(method):
            if "_no_prefetch" in method:
                return method.replace("_no_prefetch", "", 1)
            if method.endswith("_lru"):
                return method[:-len("_lru")] + "_no_prefetch_lru"
            if method.endswith("_random"):
                return method[:-len("_random")] + "_no_prefetch_random"
            return method + "_no_prefetch"

        def victim(method):
            return ("lru" if method.endswith("_lru") else
                    "random" if method.endswith("_random") else
                    "cost_minus_idle_descending")

        for stage in ("four_methods", "ablation"):
            rows, skipped = build_plan(self.config, stage, method_filter=POOL_METHODS)
            self.assertFalse(skipped)
            self.assertEqual(len(rows), len(POOL_METHODS) if stage == "four_methods" else len(POOL_METHODS) * 6)
            for row in rows:
                method = row["method"]
                prefetch_on = "_no_prefetch" not in method
                self.assertEqual(row["kv_restore_mode"], "h1" if prefetch_on else "demand_only")
                self.assertEqual(row["kv_victim_policy"], victim(method))
                control, = [other for other in rows if other["method"] == partner(method)
                            and other["pressure"] == row["pressure"] and other["seed"] == row["seed"]]
                self.assertNotEqual(row["method"], control["method"])
                self.assertEqual(row["kv_victim_policy"], control["kv_victim_policy"])
                self.assertEqual({key for key in row.keys() | control.keys() if row.get(key) != control.get(key)},
                                 {"method", "kv_restore_mode", "config_id"})

    def test_runall_plan_and_actual_target_arguments(self):
        scripts = ROOT / "scripts/zjh_ab"
        base_env = dict(PATH=os.environ["PATH"], RUNALL_CONTROLLER="npu", LOCAL_PY=sys.executable)
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, base_env, clear=True):
            output = Path(directory)
            methods = [*KV_VICTIM_METHODS, *VALIDATE_VICTIM_METHODS, *POOL_METHODS]
            rows, _ = build_plan(self.config, "four_methods", method_filter=methods)
            # The real scripts require a deployment-local params.env, which is
            # intentionally not tracked. Supply an isolated test fixture.
            launch_dir = output / "launcher"
            launch_dir.mkdir()
            for name in ("serve.sh", "client.sh"):
                shutil.copyfile(scripts / name, launch_dir / name)
            (launch_dir / "params.env").write_text("""
EXP_ROOT="${EXP_ROOT:-/tmp}"
RUN_NAME=test
DATASET=humaneval
MT_BENCH_TURNS=1
TARGET_MODEL=target
TARGET_MODEL_NODE2=target
DRAFT_MODEL=draft
N2_DRAFT_MODEL=draft
NODE2_PY=/bin/echo
NODE3_PY=/bin/echo
TARGET_GPU=0
TARGET_TP_SIZE=1
TARGET_TP_GPUS=
CLOUD_SERVICE_HOST=127.0.0.1
CLOUD_SERVICE_PORT=40003
TARGET_URL=http://127.0.0.1:40003
DRAFT_GPU=0
BATCH_SIZE=32
TOKEN_BUDGET=4096
INSTANCES=8
GAMMA=8
MAX_TOKENS=400
SEED=1234
TEMPERATURE=0.7
TOP_K=0
TOP_P=1
EDGE_THREADS=2
KV_RESIDENCY_BUDGET_MB=4096
KV_PREFETCH_ONLINE_FRACTION=1
KV_PREFETCH_MB=256
SLO_TTFT_MS=
SLO_TPOT_MS=
SLO_E2E_MS=
DRY_RUN=1
REQUESTS=164
RUN_TIMEOUT_S=3600
""")
            shared_args = {}
            for row in rows:
                method = row["method"]
                fastsd = method.startswith("fastsd")
                with self.subTest(method=method):
                    env = launcher_environment(self.config, row, output, output / "spec.json", "test")
                    plan = subprocess.check_output(["bash", str(scripts / "runall_five.sh"), "--plan"],
                                                   cwd=ROOT, env=env, text=True, timeout=15)
                    validate = method.startswith("fastsd_validate")
                    prefetch = fastsd and "_no_prefetch" not in method
                    case = method if validate else method.replace("_", "-")
                    self.assertIn(f"{method} {case} {'h1' if prefetch else 'disabled'}", plan.splitlines())
                    self.assertIn(f"kv_reclaim_policy=budget kv_victim_policy={row['kv_victim_policy']}",
                                  plan.splitlines())
                    self.assertNotIn("target_launch_blocked=", plan)
                    # Echo the exact serve.sh argv instead of loading a model.
                    target_env = {**base_env, "NODE2_PY": "/bin/echo", "TARGET_BACKEND": "npu",
                                  "EXP_ROOT": directory, "RUN_NAME": "test", "KV_RESIDENCY_BUDGET_MB": "4096",
                                  "FASTSD_FINAL_METRICS": "0", "POWER_MONITOR": "0",
                                  "KV_RESIDENCY_VICTIM_POLICY": "lru"}
                    launch = subprocess.check_output(["bash", str(launch_dir / "serve.sh"), case],
                                                     cwd=ROOT, env=target_env, text=True, timeout=15)
                    args = shlex.split(launch)
                    self.assertEqual(args.count("--kv_residency_victim_policy"), 1)
                    position = args.index("--kv_residency_victim_policy")
                    self.assertEqual(args[position + 1], row["kv_victim_policy"])
                    mode = "fastsd" if fastsd else "standard_sd"
                    self.assertEqual(args[args.index("--server_sched_mode") + 1], mode)
                    self.assertIn("--kv_prefetch" if prefetch else "--no-kv_prefetch", args)
                    self.assertNotIn("--no-kv_prefetch" if prefetch else "--kv_prefetch", args)
                    self.assertEqual("--validate_chain" in args, validate)
                    self.assertEqual("--predicted_pool" in args, method in POOL_METHODS)
                    del args[position:position+2]
                    if method in POOL_METHODS:
                        self.assertTrue(row["continuous_batching"])
                        self.assertEqual(row["pool_capacity"], row["batch_size"])
                        self.assertIn("continuous_batching=1 predicted_pool=1", plan)
                        self.assertIn(f"batch_planner=robin kv_restore_mode={row['kv_restore_mode']}", plan)
                        self.assertNotIn("--prefetch_session_lookahead", args)
                        args.remove("--predicted_pool")
                        if not prefetch:
                            args[args.index("--no-kv_prefetch")] = "--kv_prefetch"
                    self.assertEqual(args, shared_args.setdefault((mode, validate), args))
                    if validate or method in POOL_METHODS:
                        edge_launch = subprocess.check_output(["bash", str(launch_dir / "client.sh"), case],
                                                             cwd=ROOT, env=target_env, text=True, timeout=15)
                        self.assertEqual("--validate_chain" in edge_launch, validate)
                        self.assertEqual("--no-kv_prefetch" in edge_launch, not prefetch)
                        if validate:
                            self.assertIn("--server_sched_mode fastsd --validate_chain", edge_launch)
                            self.assertIn("--no-overlap_prefill_first_draft", edge_launch)


if __name__ == "__main__":
    unittest.main()
