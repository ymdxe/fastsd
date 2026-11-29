"""Sweep the FastSD priority aging coefficient at a fixed HumanEval arrival rate."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.zjh_ab.runall_arrival import add_sweep_arguments, build_plan, launch_sweep, parse_values, run_sweep


DEFAULT_LAMBDAS = ",".join(f"{step / 400:g}" for step in range(13))


def parse_lambdas(text):
    return parse_values(text, "lambdas", allow_zero=True)


def run(args):
    rate, report, rounds = build_plan(args, sweep="lambda")
    return run_sweep(args, report, rounds, sweep="lambda", fixed_rate=rate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_sweep_arguments(parser)
    parser.add_argument("--lambdas", type=parse_lambdas, default=DEFAULT_LAMBDAS, help=f"default: {DEFAULT_LAMBDAS}")
    parser.add_argument("--arrival-rate", type=float, help="fixed Poisson rate in req/s, defaults to ARRIVAL_RATE or 1.6")
    return launch_sweep(parser, run, sweep="lambda")


if __name__ == "__main__":
    raise SystemExit(main())
