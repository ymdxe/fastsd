#!/usr/bin/env python3
"""Validate the FastSD CUDA/NPU TP HTTP path with a deterministic local Qwen3."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, ProxyHandler, Request

ROOT = Path(__file__).resolve().parents[2]


def write_checkpoint(path):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(1234)
    config = Qwen3Config(vocab_size=256, hidden_size=128, intermediate_size=256,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=32, eos_token_id=1, pad_token_id=0)
    Qwen3ForCausalLM(config).save_pretrained(path)
    tokenizer = Tokenizer(WordLevel({f"t{i}": i for i in range(config.vocab_size)}, unk_token="t2"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="t0", eos_token="t1",
                            unk_token="t2").save_pretrained(path)


def request(port, route, data=None, timeout=60):
    body = json.dumps(data).encode() if data is not None else None
    http = Request(f"http://127.0.0.1:{port}/{route}", body,
                   {"Content-Type": "application/json"})
    try:
        with build_opener(ProxyHandler({})).open(http, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"/{route} returned {exc.code}: {exc.read().decode()}") from exc


@contextmanager
def serve(output, size, batch, physical, cpu_test, backend, mode="fastsd-kv-budget", budget=0):
    run = output / f"{mode}-tp{size}-batch{batch}-kv{budget}"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, NODE2_PY=sys.executable, TARGET_TP_SIZE=str(size),
               TARGET_TP_GPUS=",".join(physical[:size]), TARGET_BACKEND=backend,
               FASTSD_TARGET_DEVICE=f"{backend}:0", TARGET_ATTENTION_BACKEND="sdpa_per_sequence",
               TARGET_MODEL_NODE2=str(output / "model"), DRAFT_MODEL=str(output / "model"),
               EXP_ROOT=str(output), RUN_NAME=run.name, FASTSD_FINAL_METRICS="0",
               FASTSD_FINAL_TRACE_DIR=str(run / "target" / "final_trace"),
               FASTSD_FINAL_RUN_ID=run.name, POWER_MONITOR="0",
               MEASURE_ENERGY="0", TARGET_DTYPE="float32", VERIFY_METHOD="greedy",
               TEMPERATURE="0", BATCH_SIZE=str(batch), TOKEN_BUDGET=str(batch * 32),
               GAMMA="2", MAX_TOKENS="40", KV_RESIDENCY_BUDGET_MB=str(budget),
               KV_PREFETCH_IMPLEMENTATION="h1", CLOUD_SERVICE_HOST="127.0.0.1",
               CLOUD_SERVICE_PORT=str(port), OMP_NUM_THREADS="1",
               TP_MASTER_PORT=os.environ.get("TP_MASTER_PORT", "0"))
    if backend == "npu":
        env.update(ASCEND_RT_VISIBLE_DEVICES=env["TARGET_TP_GPUS"], FASTSD_NPU_TP_TRANSFER="hccl")
    if cpu_test:
        # Keep the launcher unchanged. These shims substitute the CPU test
        # entry for the model process, including the torchrun spawn workers.
        commands = output / "cpu-shims"
        commands.mkdir(exist_ok=True)
        fixture = ROOT / "tests" / "cuda_tp_cpu_entry.py"
        python = commands / "python"
        torchrun = commands / "torchrun"
        python.write_text('#!/usr/bin/env bash\nexec "$FASTSD_CHECK_PY" "$FASTSD_CHECK_ENTRY" "${@:2}"\n')
        torchrun.write_text('''#!/usr/bin/env bash
args=()
for arg in "$@"; do
  if [[ "$arg" == cloud/cloud_service.py ]]; then arg="$FASTSD_CHECK_ENTRY"; fi
  args+=("$arg")
done
export PYTHON_EXEC="$FASTSD_CHECK_PY"
exec "$PYTHON_EXEC" -m torch.distributed.run "${args[@]}"
''')
        python.chmod(0o755)
        torchrun.chmod(0o755)
        env.update(NODE2_PY=str(python), FASTSD_CHECK_PY=sys.executable,
                   FASTSD_CHECK_ENTRY=str(fixture))
    log = output / f"{run.name}.log"
    with log.open("w") as stream:
        proc = subprocess.Popen(["bash", "scripts/zjh_ab/serve.sh", mode], cwd=ROOT,
                                env=env, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline and proc.poll() is None:
                try:
                    health = request(port, "health", timeout=1)
                    if health["status"] == "failed":
                        raise RuntimeError(f"Worker failed: {health}")
                    if health["model_ready"]:
                        assert health["target_tp_size"] == size, health
                        assert health["target_tp_gpus"] == ",".join(map(str, range(size))), health
                        break
                except (URLError, TimeoutError):
                    pass
                time.sleep(0.2)
            else:
                raise RuntimeError(f"Target did not become ready. See {log}")
            yield port, run / "target"
            assert request(port, "exit", {})["status"] == "sent"
            if size == 2:
                assert proc.wait(timeout=30) == 0, log
            else:
                deadline = time.monotonic() + 20
                while request(port, "health")["worker_alive"] and time.monotonic() < deadline:
                    time.sleep(0.1)
                assert not request(port, "health")["worker_alive"], log
            text = log.read_text()
            assert text.count("Uvicorn running on") == 1, log
            assert "address already in use" not in text.lower(), log
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def speculative_request(port, session, prompt, first_draft=None):
    common = {"session_id": session, "task_id": session, "lag": 0, "current_time": 0}
    prefix = len(prompt)
    response = request(port, "prefill", dict(common, prefix_len=prefix, draft_output=prompt,
                                              gamma=2, edge_send_time_ns=time.time_ns()))
    assert response["status"] == "prefill_ok", response
    results = []
    produced = 0
    for step in range(3):
        bridge = [results[-1][1]] if results else []
        prefix += len(bridge)
        draft = [first_draft, 15] if step == 0 and first_draft is not None else [11 + step, 15 + step]
        response = request(port, "verify", dict(common, prefix_len=prefix, tail_only=True,
                           has_bridge_token=bool(bridge), draft_output=bridge + draft,
                           gamma=2, verify_method="greedy", edge_send_time_ns=time.time_ns()))
        accepted = response["accepted"]
        assert prefix <= accepted <= prefix + 2, response
        produced += accepted - prefix + 1
        prefix = accepted
        results.append((accepted, response["final_token"]))
    request(port, "session/release", {"session_id": session})
    return results, produced


def scheduler_metrics(target):
    data = json.loads((target / "scheduler_metrics.json").read_text())["fastsd_scheduler"]
    assert data["metrics_status"] == "complete", data["metrics_status"]
    return data


def largest_batch(target):
    sizes = []
    for path in (target / "final_trace").glob("events-*.csv"):
        with path.open() as stream:
            for row in csv.DictReader(stream):
                if row["kind"] == "target_batch_done":
                    sizes.append(int(json.loads(row["raw_json"])["batch_size"]))
    return max(sizes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default="2,3", help="two physical GPU indices on one host")
    parser.add_argument("--output", required=True, type=Path, help="new results directory")
    parser.add_argument("--waves", type=int, default=3, help="measured waves per batch size")
    parser.add_argument("--cpu-test", action="store_true", help="exercise the test-only Gloo adapter")
    parser.add_argument("--backend", choices=("cuda", "npu"), default="cuda")
    args = parser.parse_args()
    if args.cpu_test and args.backend != "cuda":
        parser.error("--cpu-test uses the CUDA test adapter")
    collective = "gloo" if args.cpu_test else ("hccl" if args.backend == "npu" else "nccl")
    physical = args.gpus.split(",")
    if len(physical) != 2 or len(set(physical)) != 2 or not all(p.isdecimal() for p in physical):
        parser.error("--gpus must contain two distinct physical GPU indices")
    if args.waves <= 0:
        parser.error("--waves must be positive")
    if args.backend == "npu":
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = args.gpus
        import torch
        import torch_npu
        if torch.npu.device_count() != 2:
            parser.error("two visible Ascend NPUs required")
    elif not args.cpu_test:
        os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=args.gpus)
        import torch
        if torch.cuda.device_count() != 2:
            parser.error("the two selected CUDA GPUs must be available to this host")
        if not torch.distributed.is_nccl_available():
            parser.error("this PyTorch installation does not support NCCL")
    output = args.output.absolute()
    output.mkdir(parents=True)
    write_checkpoint(output / "model")
    prompt = [3, 5, 7, 9] * 5
    with serve(output, 1, 16, physical, args.cpu_test, args.backend) as (port, _):
        reference, _ = speculative_request(port, "reference", prompt)
        accepted_reference, _ = speculative_request(port, "accepted", prompt, first_draft=reference[0][1])
        assert accepted_reference[0][0] > len(prompt)
    fields = ("backend", "tp_size", "batch_size", "wave", "requests", "generated_tokens", "seconds",
              "requests_per_s", "output_tokens_per_s", "largest_scheduled_batch", "peer_forwards")
    with (output / "throughput.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for batch in (16, 32):
            measurements = []
            with serve(output, 2, batch, physical, args.cpu_test, args.backend) as (port, target):
                assert speculative_request(port, "reference", prompt)[0] == reference
                assert speculative_request(port, "accepted", prompt, first_draft=reference[0][1])[0] == accepted_reference
                offered = 2 * batch
                with ThreadPoolExecutor(offered) as pool:
                    for wave in range(args.waves):
                        started = time.monotonic()
                        jobs = [pool.submit(speculative_request, port, f"{wave}-{i}", prompt)
                                for i in range(offered)]
                        responses = [job.result() for job in jobs]
                        elapsed = time.monotonic() - started
                        assert all(result == reference for result, _ in responses)
                        tokens = sum(count for _, count in responses)
                        measurements.append(dict(backend=collective,
                            tp_size=2, batch_size=batch, wave=wave, requests=offered, generated_tokens=tokens,
                            seconds=elapsed, requests_per_s=offered / elapsed, output_tokens_per_s=tokens / elapsed))
            tp = scheduler_metrics(target)["target_tp"]
            peer, = tp["worker_ranks"]
            assert peer["rank"] == 1 and peer["forwards"] == tp["rank0_forwards"] >= 8, tp
            assert tp["startup_collective"] == {"backend": collective,
                                                "all_reduce_sum": 2}, tp
            max_batch = largest_batch(target)
            print(f"TP=2 batch cap {batch}, largest scheduled batch {max_batch}, peer forwards {peer['forwards']}")
            for row in measurements:
                writer.writerow(dict(row, largest_scheduled_batch=max_batch, peer_forwards=peer["forwards"]))
            stream.flush()
    print(f"Verified TP=1/2 prefill and verify parity: {reference}. Results: {output}")


if __name__ == "__main__":
    main()
