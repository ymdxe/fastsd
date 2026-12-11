"""SpecEdge client adapter for FastSD canonical datasets and arrival schedules."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

import torch

INTEGRATION_ROOT = Path(__file__).resolve().parent
SPECEDGE_ROOT = INTEGRATION_ROOT.parent / "official"
FASTSD_ROOT = INTEGRATION_ROOT.parents[2]
sys.path.insert(0, str(FASTSD_ROOT))
sys.path.insert(0, str(SPECEDGE_ROOT / "src"))

from python_compat import client_log_config, load_official_compat

load_official_compat(SPECEDGE_ROOT / "src")

import grpc

import log
import util
from config import SpecEdgeClientConfig as config


from specedge.client.specexec import SpecExecClient
from specedge.engine.graph import GraphEngine
from specedge_grpc import specedge_pb2, specedge_pb2_grpc
from src.evaluation import token_ids_hash
from src.runtime import configure_torch_threads
from src.metrics import request_latency
from src import final_metrics
from src.benchmark_prompts import gsm8k_demo_text
from npu_adapter import EagerNpuDraftEngine, load_npu_runtime, npu_sampling_device, npu_timing

from cpu_adapter import (
    CPUCompatibleSpecEdgeEngine,
    cpu_timing_adapter,
)
from dataset_adapter import ADAPTERS, DatasetAdapter
from linear import TargetOnlyClient, grow_single_chain
from modeling import compare_token_signatures, load_model, load_tokenizer, model_config, validate_model_context
from settings import validate_context_fit
from tree_order import order_tree_compaction_indices
from wire_codec import ExplicitSpecEdgeGrpcClient, read_trailing_metadata
from sampling import probabilities
from offload import empty_stats


class IntegratedSpecExecClient(SpecExecClient):
    """Keep official cycles, but enforce the suite's exact output-token budget."""

    def __init__(self, *args, eos_ids, wire_dtype, sampling, seed, native=False, draft_top_k=None,
                 verify_method="rejection", verifier_budget=None, sampling_device=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.draft_structure = os.environ.get("SPECEDGE_DRAFT_STRUCTURE", "tree")
        self._single_chain = not native and self.draft_structure == "single_chain"
        self._verify_method = verify_method
        # The official client constructs its controller internally. Replace
        # only the transport object with the explicit repository adapter; the
        # official Tree/SpecExec/proactive logic remains the execution core.
        if not native:
            self._validator = ExplicitSpecEdgeGrpcClient(
                config.host, self._device, wire_mask_dtype=wire_dtype,
                channel=self._validator._channel, verifier_budget=self._max_budget,
                single_chain=self._single_chain, draft_top_k=draft_top_k,
            )
        self.first_token_time = None
        self.eos_ids = torch.tensor(eos_ids, device=self._device)
        self.drafted_tokens = 0
        self.accepted_tokens = 0
        self.verify_steps = 0
        self.native = native
        self.sampling = sampling if draft_top_k is None else (sampling[0], 1.0, int(draft_top_k))
        self._sampling_device = sampling_device or self._device
        if self._single_chain and verify_method == "rejection":
            self.random = torch.Generator(device=self._sampling_device).manual_seed(seed)
        cache_budget = self._max_budget if verifier_budget is None else verifier_budget
        validate_context_fit(self._max_len, self._max_new_tokens, cache_budget, self._num_original_tokens)

    def _grow_tree(self, prefill):
        if self._single_chain:
            rows = []

            def propose(logits):
                if self._verify_method == "greedy":
                    token = logits.argmax(dim=-1)
                    return logits.new_zeros(token.shape), token
                row = probabilities(logits, *self.sampling).to(self._sampling_device)
                rows.append(row)
                token = torch.multinomial(row, 1, generator=self.random)
                return (row.gather(-1, token).log().squeeze(-1).to(self._device),
                        token.squeeze(-1).to(self._device))

            result = grow_single_chain(self._tree, self._process_candidates, self._max_beam_len, prefill, propose=propose)
            self._validator.draft_probabilities = torch.cat(rows) if rows else None
            return result
        return super()._grow_tree(prefill)

    async def _validate_tree(self, req_idx, prefill=False):
        draft_status = self._tree.status[self._tree.prefix_len : self._tree.end]
        proposed = int((draft_status >= self._tree.PROCESSED).sum().item())
        if self._single_chain:
            fresh, stats = await self._validate_single_chain(req_idx, prefill, proposed)
        else:
            fresh, stats = await super()._validate_tree(req_idx, prefill)
        self.drafted_tokens += proposed
        self.accepted_tokens += fresh.numel() - 1
        self.verify_steps += 1
        return fresh, stats

    async def _validate_single_chain(self, req_idx, prefill, proposed):
        tree = self._tree
        with util.Timing(device=self._device, mode=self._target_time_mode) as preprocess:
            if proposed != tree.end - tree.prefix_len:
                raise RuntimeError("single-chain verifier requires all proposals to have draft KV")
            root = tree.prefix_len - 1
            chain = slice(root, tree.end)
            slots = torch.arange(root, tree.end, device=self._device)
            mask = tree.amask[..., chain, :]
        with util.Timing(device=self._device, mode=self._target_time_mode) as wait:
            selection, prefill_count = await self._validator.request(
                client_idx=self._client_idx, req_idx=req_idx, input_ids=tree.tokens[chain].unsqueeze(0),
                position_ids=tree.positions[chain].unsqueeze(0), cache_seq_indices=slots,
                parent_indices=tree.parents[tree.prefix_len:tree.end], attention_mask=mask,
                prefill=prefill, prefix=self._prompt if prefill else None,
            )
        with util.Timing(device=self._device, mode=self._target_time_mode) as postprocess:
            accepted = int(selection[0].item())
            if not 0 <= accepted <= proposed:
                raise ValueError("invalid accepted prefix length from SpecEdge verifier")
            next_token = selection[1:]
            fresh = torch.cat((tree.tokens[tree.prefix_len:tree.prefix_len + accepted], next_token)).unsqueeze(0)
            self._reorder_by_sequence(mask[0, 0, accepted].bool().clone())
            parent = tree.positions.new_tensor([tree.end - 1])
            tree.add(token_ids=next_token, token_positions=tree.positions[parent] + 1,
                     parent_indices=parent, logprobs=tree.logprobs.new_zeros(1))
            tree.prefix_len = tree.end
        return fresh, dict(preprocess_t=preprocess.elapsed, wait_t=wait.elapsed, postprocess_t=postprocess.elapsed,
                           num_accepted_tokens=fresh.numel(), prefill=prefill_count,
                           proactive=False, previous_proactive=False)

    def _trim_by_budget(self):
        if self.native:
            return super()._trim_by_budget()
        """Compact selected nodes without breaking the official tree topology.

        The official selection uses ``sorted=False`` because candidate ranking
        is unrelated to storage order.  ``Tree.gather`` is topology-sensitive,
        however: it remaps parents using the source/destination pairing.  Keep
        the selected set unchanged but restore the append order before that
        remap, so official path validation remains lossless and path-ordered.
        """

        src_indices = (
            self._tree.logprobs[self._tree.prefix_len : self._tree.end]
            .topk(k=self._max_budget, sorted=False)
            .indices
            + self._tree.prefix_len
        )
        src_indices = order_tree_compaction_indices(src_indices)
        dest_indices = torch.arange(
            self._tree.prefix_len,
            self._tree.prefix_len + src_indices.size(-1),
            device=self._device,
        )

        self._tree.gather(src_indices, dest_indices)
        self._engine.gather(src_indices, dest_indices)

    async def _cycle(self, req_idx: int, step_idx: int, prefill=False):
        if self._device.type == "cpu":
            with cpu_timing_adapter():
                fresh_tokens = await super()._cycle(req_idx, step_idx, prefill=prefill)
        elif self._device.type == "npu":
            with npu_timing(torch.npu, (self._device,)):
                fresh_tokens = await super()._cycle(req_idx, step_idx, prefill=prefill)
        else:
            fresh_tokens = await super()._cycle(req_idx, step_idx, prefill=prefill)
        return fresh_tokens

    async def generate_exact(self, req_idx: int, on_token=None):
        generated = 0
        try:
            for step_idx in range(self._max_new_tokens):
                fresh = await self._cycle(req_idx, step_idx, prefill=step_idx == 0)
                fresh = fresh[..., : self._max_new_tokens - generated]
                eos_positions = torch.isin(fresh, self.eos_ids).nonzero()
                if eos_positions.numel():
                    fresh = fresh[..., : int(eos_positions[0, -1].item()) + 1]
                self._prefix_tokens = torch.cat((self._prefix_tokens, fresh), dim=-1)
                generated += fresh.numel()
                if fresh.numel():
                    at = time.monotonic()
                    if self.first_token_time is None:
                        self.first_token_time = at
                    if on_token is not None:
                        on_token(at, generated)
                if eos_positions.numel() or generated >= self._max_new_tokens:
                    break
        finally:
            try:
                if not self.native and self._validator.io_stall.get("io_stall_available"):
                    await self._validator.release(config.client_idx, req_idx)
            finally:
                await self._validator._channel.close()


def load_shard() -> list[dict]:
    dataset_file = Path(os.environ["FASTSD_EVAL_DATASET_FILE"])
    with dataset_file.open("r", encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    num_clients = int(os.environ["FASTSD_EVAL_NUM_CLIENTS"])
    if "FASTSD_SPECEDGE_CAMPAIGN_WORKER" in os.environ:
        return records
    return records[config.client_idx :: num_clients]


async def warmup_specedge(records, new_client) -> int:
    """Run official SpecExec cycles before the timed workload.

    The official result logger records these cycles with negative request IDs;
    the suite normalizer excludes those IDs.  Completion JSONL is only opened
    after this function returns, so warmups cannot enter request-level metrics.
    """

    count = int(os.environ.get("FASTSD_EVAL_WARMUP_REQUESTS", "0"))
    if count < 0:
        raise ValueError("FASTSD_EVAL_WARMUP_REQUESTS must be non-negative")
    if count == 0 or not records:
        return 0
    original_max_new_tokens = int(config.max_new_tokens)
    config.max_new_tokens = 1
    try:
        for warmup_idx in range(count):
            warmup_client = new_client(records[0], ())
            await warmup_client.generate_exact(-1 - warmup_idx)
    finally:
        config.max_new_tokens = original_max_new_tokens
    return count


async def main():
    logger = log.get_logger()
    records = load_shard()
    campaign_worker = os.environ.get("FASTSD_SPECEDGE_CAMPAIGN_WORKER")
    campaign = campaign_worker is not None
    if campaign:
        campaign_worker = int(campaign_worker)
    if os.environ.get("SPECEDGE_DEVICE", "").startswith("npu:"):
        load_npu_runtime().set_device(os.environ["SPECEDGE_DEVICE"])
    util.set_seed(config.seed + config.client_idx)

    if config.device.type == "cpu":
        configure_torch_threads(int(os.environ.get("SPECEDGE_THREADS", "1")))
    tokenizer_path = os.environ.get("SPECEDGE_DRAFT_TOKENIZER", config.draft_model)
    logger.info("Loading draft model=%s tokenizer=%s dtype=%s device=%s", config.draft_model, tokenizer_path, config.dtype, config.device)
    native = os.environ["FASTSD_EVAL_METHOD"] == "specedge_official"
    target_only = config.max_budget == 0
    architecture = None if target_only else model_config(config.draft_model)
    if architecture is not None:
        validate_model_context(architecture, config.max_len)
    draft_model = None if target_only else load_model(config.draft_model, architecture, config.device, config.dtype)
    if target_only:
        engine = None
    elif config.device.type == "cpu":
        engine = CPUCompatibleSpecEdgeEngine(
            model=draft_model,
            max_len=config.max_len,
            max_n_beams=config.max_n_beams,
        )
    else:
        engine_cls = EagerNpuDraftEngine if config.device.type == "npu" else GraphEngine
        engine = engine_cls(model=draft_model, max_len=config.max_len, max_n_beams=config.max_n_beams)
    async with grpc.aio.insecure_channel(config.host) as channel:
        stub = specedge_pb2_grpc.SpecEdgeServiceStub(channel)
        call = stub.Sync(specedge_pb2.SyncRequest(), wait_for_ready=True, timeout=300)
        await call
        metadata = await read_trailing_metadata(call)
        handshake = json.loads(metadata["specedge-run-bin"])
    run = handshake["run"]
    if run["method"] != os.environ["FASTSD_EVAL_METHOD"]:
        raise ValueError(f"client/server method mismatch: {run['method']}")
    expected = dict(instances=int(os.environ["FASTSD_EVAL_NUM_CLIENTS"]), max_len=config.max_len,
                    gamma=config.max_beam_len, max_n_beams=config.max_n_beams, seed=config.seed, tree_budget=config.max_budget,
                    workload_hash=os.environ["FASTSD_EVAL_WORKLOAD_HASH"], max_tokens=config.max_new_tokens)
    if campaign:
        # Each worker proposes its local depth. The target reserves for the largest.
        expected.pop("gamma")
        expected.pop("tree_budget")
        expected.update(draft_structure="single_chain",
                        verify_method=os.environ.get("VERIFY_METHOD", "rejection"),
                        draft_top_k=int(os.environ.get("DRAFT_TOP_K", "64")))
        if not 1 <= config.max_budget <= int(run.get("tree_budget", 0)):
            raise ValueError("worker gamma exceeds the SpecEdge verifier budget")
    differences = [key for key, value in expected.items() if run.get(key) != value]
    if differences:
        raise ValueError(f"client/server config mismatch: {', '.join(differences)}")
    chat = os.environ["SPECEDGE_DATASET"] == "mt_bench" if campaign else handshake["chat"]
    if target_only:
        tokenizer_path = run["tokenizer"]
        architecture = model_config(run["target_model"])
    canonical_prompt = os.environ.get("FASTSD_EVAL_CANONICAL_PROMPT") == "1"
    tokenizer, signature = load_tokenizer(run["target_model"] if target_only else config.draft_model,
                                          tokenizer_path, architecture, chat=chat and (target_only or not canonical_prompt))
    compare_token_signatures(handshake["token_signature"], signature)
    if canonical_prompt and not target_only:
        # Target and draft hosts can mount the same checkpoint at different paths.
        prompt_model = os.environ["TARGET_MODEL"] if campaign else run["target_model"]
        prompt_tokenizer = prompt_model if campaign else run["tokenizer"]
        tokenizer, prompt_signature = load_tokenizer(prompt_model, prompt_tokenizer, model_config(prompt_model), chat=chat)
        compare_token_signatures(handshake["token_signature"], prompt_signature)
    if campaign and os.environ["SPECEDGE_DATASET"] == "humaneval":
        # M4 uses raw code prompts. Check the longest tokenizer output before
        # releasing the measurement gate, with padding for the largest node gamma.
        longest = max((len(tokenizer.encode(record["prompt"])) for record in records), default=None)
        if longest is not None:
            validate_context_fit(config.max_len, config.max_new_tokens, run["tree_budget"], longest)
    run.update(draft_model=config.draft_model, draft_tokenizer=tokenizer_path,
               draft_dtype=str(config.dtype).removeprefix("torch."), draft_device=str(config.device))
    sampling_device = (npu_sampling_device(config.device)
                       if config.device.type == "npu" and run["verify_method"] == "rejection" else config.device)

    def new_client(record, history):
        adapter: DatasetAdapter = ADAPTERS[record["dataset"]]
        prompt = adapter.build_prompt(record, tokenizer, chat=chat, history=history)
        wire_dtype = util.convert_dtype(run["target_dtype"])
        if target_only:
            validator = ExplicitSpecEdgeGrpcClient(config.host, torch.device("cpu"), wire_mask_dtype=wire_dtype, verifier_budget=0)
            return TargetOnlyClient(tokenizer, prompt, signature["eos"]["effective"], validator,
                                    client_idx=config.client_idx, max_len=config.max_len, max_new_tokens=config.max_new_tokens)
        return IntegratedSpecExecClient(
            engine=engine, tokenizer=tokenizer, prompt=prompt, native=native,
            max_len=config.max_len, eos_ids=signature["eos"]["effective"], wire_dtype=wire_dtype,
            sampling=(run["temperature"], run["top_p"], run["top_k"]),
            draft_top_k=run.get("draft_top_k"),
            verify_method=run["verify_method"], verifier_budget=run["tree_budget"], sampling_device=sampling_device,
            seed=config.seed + int(record["global_index"]),
        )

    if campaign and os.environ["SPECEDGE_DATASET"] == "gsm8k":
        examples = gsm8k_demo_text()
        for record in records:
            record["prompt"] = examples + "Q: " + record["prompt"] + "\nA:"
    warmup_count = await warmup_specedge(records, new_client)
    completion_dir = Path(os.environ["FASTSD_EVAL_COMPLETION_DIR"])
    if campaign:
        final_metrics.record_worker_gamma(completion_dir, campaign_worker, int(config.max_budget))
        origin = final_metrics.await_measurement(completion_dir, campaign_worker)
        start_epoch = time.time() + origin - time.monotonic()
    elif os.environ.get("FASTSD_EVAL_ARRIVAL_DISTRIBUTION") == "poisson":
        async with grpc.aio.insecure_channel(config.host) as channel:
            stub = specedge_pb2_grpc.SpecEdgeServiceStub(channel)
            call = stub.Sync(specedge_pb2.SyncRequest(), timeout=300, metadata=(("specedge-stage", "arrivals"),))
            await call
            metadata = await read_trailing_metadata(call)
            start_epoch = float(metadata["specedge-arrival-epoch"])
    else:
        start_epoch = float(os.environ["FASTSD_EVAL_START_EPOCH"])
    # A slow model warmup must not shift the scheduled workload origin.
    delay = start_epoch - time.time()
    if delay > 0:
        await asyncio.sleep(delay)
    completion_dir.mkdir(parents=True, exist_ok=True)
    output_path = completion_dir / f"client_{config.client_idx}_requests.jsonl"
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite SpecEdge completion output: {output_path}")

    with output_path.open("w", encoding="utf-8") as output:
        for record in records:
            scheduled = float(record.get("scheduled_arrival_s", 0.0))
            if campaign and not final_metrics.window_arrival_allowed(origin, scheduled):
                break
            if campaign or os.environ.get("FASTSD_EVAL_ARRIVAL_DISTRIBUTION") == "poisson":
                remaining = start_epoch + scheduled - time.time()
                if remaining > 0:
                    await asyncio.sleep(remaining)
                actual_arrival = max(0.0, time.time() - start_epoch)
            else:
                actual_arrival = 0.0

            request_start = time.monotonic()
            started_epoch = time.time()
            if campaign and not final_metrics.begin_window_request(completion_dir, campaign_worker, record, origin,
                                                                  started_epoch=started_epoch):
                break
            processing_start_s = request_start - origin if campaign else started_epoch - start_epoch
            recorder = (final_metrics.TokenRecorder(completion_dir, campaign_worker, record, origin,
                                                    worker_start=request_start)
                        if campaign else None)
            adapter = ADAPTERS[record["dataset"]]
            completions = []
            output_token_ids = []
            turn_results = []
            drafted_tokens = accepted_tokens = verify_steps = 0
            first_token_time = None
            transport_stats = dict(request_bytes=0, response_bytes=0, rpc_count=0)
            io_stats = empty_stats()
            turn_count = adapter.turn_count(record)
            if os.environ.get("SPECEDGE_MT_BENCH_TURN_POLICY") == "first_turn_only":
                turn_count = 1
            for turn in range(turn_count):
                client = new_client(record, completions)
                prompt_ids = client._prefix_tokens[0].tolist()
                preceding_tokens = len(output_token_ids)
                if recorder is None:
                    await client.generate_exact(int(record["global_index"]))
                else:
                    recorder.progress("input", time.monotonic(), input_token_count=len(prompt_ids))
                    await client.generate_exact(int(record["global_index"]),
                                                on_token=lambda at, n: recorder.record(at, preceding_tokens + n))
                if first_token_time is None:
                    first_token_time = client.first_token_time
                ids = client._prefix_tokens[0, client._num_original_tokens :].tolist()
                completion = DatasetAdapter.extract_answer(adapter, tokenizer.decode(ids, skip_special_tokens=True)) if record["dataset"] == "mt_bench" else tokenizer.decode(ids, skip_special_tokens=True)
                completions.append(completion)
                prompt_hash = token_ids_hash(prompt_ids)
                turn_results.append(dict(turn_index=turn, output_text=completion, output_token_ids=ids,
                                         input_ids_sha256=prompt_hash, input_token_count=len(prompt_ids)))
                output_token_ids.extend(ids)
                drafted_tokens += client.drafted_tokens
                accepted_tokens += client.accepted_tokens
                verify_steps += client.verify_steps
                if not native:
                    for key, value in client._validator.snapshot_stats().items():
                        transport_stats[key] += value
                    if run["offload"] and not client._validator.io_stall.get("io_stall_available"):
                        raise RuntimeError("missing SpecEdge offload metrics")
                    for key, value in client._validator.io_stall.items():
                        if key != "io_stall_available":
                            io_stats[key] += value
            completion_time = time.monotonic()
            request_e2e_ms = (completion_time - request_start) * 1000.0
            generated_tokens = len(output_token_ids)
            ttft_ms, tpot_ms, ttft_fallback = request_latency(
                request_e2e_ms, (first_token_time - request_start) * 1000.0 if first_token_time is not None else None,
                generated_tokens,
                fallback_to_e2e=False,
            )
            payload = {
                **run,
                "sample_id": record["sample_id"],
                "global_index": int(record["global_index"]),
                "client_idx": int(config.client_idx),
                "dataset": record["dataset"],
                "scheduled_arrival_s": scheduled,
                "actual_arrival_s": actual_arrival,
                "processing_start_s": processing_start_s,
                "completion_s": processing_start_s + request_e2e_ms / 1000.0,
                "processing_start_epoch_s": started_epoch,
                "completion_epoch_s": started_epoch + completion_time - request_start,
                "arrival_lag_ms": max(0.0, (actual_arrival - scheduled) * 1000.0),
                "latency_basis": "request_processing_start",
                "e2e_ms": request_e2e_ms,
                "request_e2e_ms": request_e2e_ms,
                "generated_tokens": generated_tokens,
                "input_token_count": sum(turn["input_token_count"] for turn in turn_results),
                **io_stats,
                "io_stall_restore_count": io_stats["restores"],
                "request_throughput_tok_s": generated_tokens / (request_e2e_ms / 1000.0) if request_e2e_ms > 0 else None,
                "ttft_ms": ttft_ms,
                "ttft_basis": final_metrics.TTFT_BASIS,
                "ttft_fallback_to_e2e": ttft_fallback,
                "tpot_ms": tpot_ms,
                "output_text": completions[0] if len(completions) == 1 else "\n\n".join(completions),
                "output_token_ids": output_token_ids,
                "turns": turn_results,
                "drafted_tokens": drafted_tokens,
                "accepted_tokens": accepted_tokens,
                "verify_steps": verify_steps,
                "acceptance_rate": accepted_tokens / drafted_tokens if drafted_tokens else 0.0,
                "input_ids_sha256": turn_results[0]["input_ids_sha256"],
                "eos_token_ids": signature["eos"]["effective"],
                "stop_policy": "eos",
                "accept_rate": accepted_tokens / drafted_tokens if drafted_tokens else 0.0,
                "accept_length": accepted_tokens / verify_steps if verify_steps else 0.0,
                "reference": record.get("reference"),
                "prompt": record["prompt"],
                "workload_hash": os.environ.get("FASTSD_EVAL_WORKLOAD_HASH"),
                "engine_adapter": (
                    "specedge_cpu_adapted"
                    if config.device.type == "cpu"
                    else "official_graph_engine"
                ),
                "warmup_requests_per_client": warmup_count,
                "warmup_included_in_metrics": False,
                "request_bytes": transport_stats["request_bytes"],
                "response_bytes": transport_stats["response_bytes"],
                "rpc_count": transport_stats["rpc_count"],
                "transport_bytes_definition": (
                    "application-layer protobuf request/response ByteSize; excludes gRPC framing, "
                    "TCP/IP, and SSH encapsulation"
                ),
            }
            if campaign:
                payload["worker_gamma"] = int(config.max_budget)
                lag = max(0.0, (processing_start_s - scheduled) * 1000.0)
                payload.update(proc_id=campaign_worker, task_id=record["sample_id"], status="ok", success=True,
                               draft_proposed_tokens=drafted_tokens, latency_basis="offered_arrival",
                               gamma=config.max_beam_len, e2e_ms=request_e2e_ms + lag,
                               arrival_ttft_ms=ttft_ms + lag if ttft_ms is not None else None,
                               arrival_lag_ms=lag,
                               service_e2e_ms=request_e2e_ms, service_ttft_ms=ttft_ms,
                               stop_reason="eos" if output_token_ids and output_token_ids[-1] in signature["eos"]["effective"] else "length")
                final_metrics.record_request(completion_dir, campaign_worker, payload)
            output.write(json.dumps(payload, ensure_ascii=False) + "\n")
            output.flush()


if __name__ == "__main__":
    result_path = Path(config.result_path) / config.exp_name
    log_config = client_log_config(log, result_path, config.process_name)
    log.configure_logging(log_config)
    log.log_unexpected_exception()
    asyncio.run(main())
