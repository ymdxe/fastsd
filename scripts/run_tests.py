"""Run CPU regressions and compile local helpers. Upstream checks are opt-in."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def run(label: str, command: list[str]) -> bool:
    print(f"\n== {label} ==", flush=True)
    completed = subprocess.run(command, cwd=REPO_ROOT, check=False)
    if completed.returncode:
        print(f"[FAIL] {label} exited with {completed.returncode}", flush=True)
        return False
    print(f"[PASS] {label}", flush=True)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict-official",
        action="store_true",
        help="require Python 3.14 and compile the complete official SpecEdge source",
    )
    parser.add_argument(
        "--test-python",
        default=sys.executable,
        help="interpreter with the FastSD CPU test dependencies installed",
    )
    parser.add_argument(
        "--test-pattern",
        action="append",
        help="repeatable unittest discovery pattern (default: test*.py)",
    )
    args = parser.parse_args(argv)

    if args.strict_official and sys.version_info[:2] != (3, 14):
        print(
            "[FAIL] --strict-official requires Python 3.14; "
            f"current interpreter is {sys.version.split()[0]}"
        )
        return 2

    checks = [
        (
            f"FastSD unit tests ({pattern})",
            [args.test_python, "-m", "unittest", "discover", "-s", "tests", "-p", pattern, "-v"],
        )
        for pattern in args.test_pattern or ["test*.py"]
    ]
    checks += [
        (
            "FastSD SpecEdge integration helper compilation",
            [
                args.test_python,
                "-m",
                "compileall",
                "-q",
                "baselines/specedge/repro.py",
                "baselines/specedge/integration",
                "benchmark/eval_draft_pool.py",
                "benchmark/eval_target_only.py",
                "benchmark/eval_unified.py",
                "scripts/eval_suite.py",
                "scripts/preflight_cpu.py",
                "scripts/make_evaluation_matrix.py",
                "src/evaluation.py",
                "src/common_metrics.py",
                "src/parity.py",
                "src/run_artifacts.py",
                "src/runtime.py",
                "src/specedge_scheduler.py",
                "scripts/run_specedge_scheduler.py",
                "baselines/specedge/integration/cpu_adapter.py",
                "baselines/specedge/integration/wire_codec.py",
            ],
        ),
    ]
    if args.strict_official:
        checks.append((
            "Optional upstream revision and configuration checks",
            [sys.executable, "baselines/specedge/repro.py", "doctor"],
        ))
        checks.append(
            (
                "Official SpecEdge Python 3.14 source compilation",
                [
                    sys.executable,
                    "-m",
                    "compileall",
                    "-q",
                    "baselines/specedge/official/src",
                ],
            )
        )
    passed = True
    for label, command in checks:
        passed = run(label, command) and passed

    print("\nRESULT: " + ("all integration checks passed" if passed else "checks failed"))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
