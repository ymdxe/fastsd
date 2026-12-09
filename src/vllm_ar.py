"""Streaming AR client and target telemetry for the managed vLLM baseline."""
import csv
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import requests


SERVED_MODEL = "fastsd-ar"
COUNTERS = {"generation_tokens_total", "prompt_tokens_total", "request_success_total"}
GAUGES = {"num_requests_running", "num_requests_waiting", "kv_cache_usage_perc", "gpu_cache_usage_perc"}
METRIC_FIELDS = ("run_id", "timestamp_epoch_s", "metric", "labels", "value")


class VLLMARClient:
    def __init__(self, url, *, timeout, temperature, top_k, top_p):
        self.url = url.rstrip("/") + "/v1/completions"
        self.timeout = timeout
        self.session = requests.Session()
        self.session.trust_env = False
        self.sampling = dict(temperature=temperature, top_k=top_k or -1, top_p=top_p)

    def close(self):
        self.session.close()

    def generate(self, *, prompt, max_tokens, seed, on_token=None):
        payload = dict(self.sampling, model=SERVED_MODEL, prompt=prompt, max_tokens=max_tokens,
                       seed=seed, n=1, stream=True, stream_options={"include_usage": True},
                       return_token_ids=True)
        first = finished = finish_reason = usage = None
        output_ids, output_text = [], []
        with self.session.post(self.url, json=payload, stream=True, timeout=self.timeout) as response:
            response.raise_for_status()
            if not response.headers.get("Content-Type", "").lower().startswith("text/event-stream"):
                raise RuntimeError("vLLM completions must return an SSE stream")
            chunk_size = None if response.headers.get("Transfer-Encoding", "").lower() == "chunked" else 1
            for line in response.iter_lines(chunk_size=chunk_size):
                at = time.monotonic()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise RuntimeError(f"vLLM generation failed: {event['error']}")
                if event.get("usage") is not None:
                    usage = event["usage"]
                for choice in event.get("choices", ()):
                    text = choice.get("text") or ""
                    ids = choice.get("token_ids")
                    if ids is None and text:
                        raise RuntimeError("vLLM must support streamed return_token_ids")
                    if ids:
                        output_ids.extend(ids)
                        if first is None:
                            first = at
                        if on_token is not None:
                            on_token(at, len(output_ids))
                    output_text.append(text)
                    if choice.get("finish_reason") is not None:
                        finish_reason, finished = choice["finish_reason"], at
            else:
                raise RuntimeError("vLLM disconnected before the end of its SSE stream")
        count = (usage or {}).get("completion_tokens")
        if finish_reason not in {"length", "stop"} or type(count) is not int or count != len(output_ids):
            raise RuntimeError("vLLM final usage does not match streamed completion token IDs")
        return dict(status="ok", finish_reason=finish_reason, generated_tokens=count,
                    input_token_count=usage.get("prompt_tokens"), output_token_ids=output_ids,
                    output_text="".join(output_text), requested_seed=seed,
                    edge_first_token_monotonic_s=first, edge_completion_monotonic_s=finished)


def metric_rows(text, run_id, epoch):
    for line in text.splitlines():
        match = re.fullmatch(r"vllm:(\w+)(\{.*\})?\s+(\S+)(?:\s+\d+)?", line)
        if not match:
            continue
        metric, labels, value = match.groups()
        if metric not in COUNTERS | GAUGES:
            continue
        try:
            value = float(value)
        except ValueError:
            continue
        if math.isfinite(value):
            yield dict(run_id=run_id, timestamp_epoch_s=epoch, metric=metric, labels=labels, value=value)


def sample_target(directory, parent_pid, url, metadata):
    destination = directory / "vllm_metrics.csv"
    status = directory / "scheduler_metrics.json"
    pending = status.with_suffix(".tmp")
    with requests.Session() as session, destination.open("x", newline="", encoding="utf-8") as handle:
        session.trust_env = False
        writer = csv.DictWriter(handle, METRIC_FIELDS)
        writer.writeheader()
        handle.flush()
        ready = False
        while os.getppid() == parent_pid:
            try:
                response = session.get(url + "/metrics", timeout=2)
                response.raise_for_status()
            except requests.RequestException:
                time.sleep(1)
                continue
            rows = list(metric_rows(response.text, os.environ.get("FASTSD_FINAL_RUN_ID"), time.time()))
            writer.writerows(rows)
            handle.flush()
            if not ready and any(row["metric"] == "generation_tokens_total" for row in rows):
                pending.write_text(json.dumps({"fastsd_scheduler": {**metadata, "metrics_status": "complete"}}))
                pending.replace(status)
                ready = True
            time.sleep(1)


if __name__ == "__main__":
    directory, parent, url, backend, devices, tp, batch, tokens, kv_per_rank, offload, context = sys.argv[1:]
    metadata = dict(target_runtime="vllm", telemetry_source="vllm_prometheus", target_backend=backend,
                    target_tp_size=int(tp), target_max_num_seqs=int(batch), target_max_num_batched_tokens=int(tokens),
                    vllm_max_model_len=int(context), vllm_kv_cache_bytes_per_rank=int(kv_per_rank) or None,
                    vllm_kv_offloading_gib=float(offload) if offload else None)
    metadata["target_npu_indices" if backend == "npu" else "target_gpu_indices"] = [int(i) for i in devices.split(",")]
    sample_target(Path(directory), int(parent), url, metadata)
