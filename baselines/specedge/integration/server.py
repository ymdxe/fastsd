"""Launch the official SpecEdge server on a configurable loopback port."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import multiprocessing as mp
import os
import signal
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import yaml

INTEGRATION_ROOT = Path(__file__).resolve().parent
SPECEDGE_ROOT = INTEGRATION_ROOT.parent / "official"
sys.path.insert(0, str(INTEGRATION_ROOT.parents[2]))
sys.path.insert(0, str(SPECEDGE_ROOT / "src"))
sys.path.insert(0, str(SPECEDGE_ROOT / "src" / "script"))

from python_compat import load_official_compat

load_official_compat(SPECEDGE_ROOT / "src")

import batch_server as official_server
import log
import util
from strategy.server_verify.specexec import grpc as verifier

from memory import BudgetExceeded, DeviceBudget, cache_bytes, plan_budget, plan_paged_budget
from modeling import load_model, load_tokenizer, model_class, model_config, validate_model_context
from npu_adapter import EagerBatchEngine, check_npu_peer_copy, load_npu_runtime, npu_sampling_device, npu_timing
from sampling import probabilities, select_tokens
from offload import BatchResponses, LRUSlots, SlotView, empty_stats
from paged_cache import PagedBatchEngine, PagedKVStore
from settings import OFFICIAL, OFFICIAL_OOM, OFFICIAL_REVISION, apply_runtime_options, check_official_checkout, gpu_slots, paged_kv_enabled, result_metadata, validate_config, verify_method_for
from tp import ShardedSlots, TPBatchEngine, check_tp, parameter_bytes, shard_model
from wire_codec import SpecEdgeWireCodec, pad_verifier_inputs
from src.run_artifacts import replace_json
from src.speculative_sampling import decode_sparse_block, greedy_accept_count, rejection_sample


def budget_for(config, architecture, devices):
    server, base, client = (config[key] for key in ("server", "base", "client"))
    validate_model_context(architecture, int(base["max_len"]))
    size = len(devices)
    paged = paged_kv_enabled(config)
    if server.get("kv_budget_bytes") and not paged:
        slot_bytes = cache_bytes(architecture, int(base["max_len"]), 2)
        max_slots = server["kv_budget_bytes"] // slot_bytes
        if max_slots < 1:
            raise ValueError(f"KV budget must fit a SpecEdge slot ({slot_bytes} bytes); adjust SPECEDGE_MAX_CONTEXT")
        server["gpu_slots"] = min(int(server["num_clients"]), max_slots)
    check_tp(architecture, size)
    with torch.device("meta"):
        estimates = parameter_bytes(model_class(architecture)(architecture), 2, size)
    rows = []
    for rank, device in enumerate(devices):
        backend = load_npu_runtime() if str(device).startswith("npu:") else torch.cuda
        with backend.device(device):
            free, total = backend.mem_get_info(device)
            supports_bf16 = getattr(backend, "is_bf16_supported", None)
            if base["dtype"] == "bf16" and supports_bf16 is not None and not supports_bf16():
                raise ValueError(f"bf16 unsupported on {device}")
        logits_bytes = (int(client["max_budget"]) + 1) * architecture.vocab_size * 16 if rank == 0 else 0
        tokens = int(server.get("kv_block_tokens", 16)) if paged else int(base["max_len"])
        rows.append(DeviceBudget(str(device), total, free, estimates[rank], cache_bytes(architecture, tokens, 2, size), logits_bytes))
    if paged:
        return plan_paged_budget(rows, batch_size=int(server["max_batch_size"]),
                                 page_bytes=sum(row.kv_per_req for row in rows),
                                 kv_budget_bytes=int(server["kv_budget_bytes"]),
                                 reserve_bytes=int(server.get("reserve_bytes", 2 * 1024**3)))
    return plan_budget(
        rows, instances=int(server["num_clients"]), batch_size=int(server["max_batch_size"]),
        max_len=int(base["max_len"]), max_n_beams=int(client["max_n_beams"]), verifier_width=int(client["max_budget"]) + 1,
        reserve_bytes=int(server.get("reserve_bytes", 2 * 1024**3)), element_size=2,
        allow_memory_clamp=server.get("allow_memory_clamp", False),
        resident_slots=gpu_slots(config),
    )


class CampaignTelemetry:
    def __init__(self, directory):
        self.directory = directory
        self.run_id = os.environ.get("FASTSD_FINAL_RUN_ID")

    def write(self, name, **values):
        row = dict(run_id=self.run_id, timestamp_epoch_s=time.time(), **values)
        with (self.directory / f"specedge_{name}.csv").open("a", newline="") as output:
            writer = csv.DictWriter(output, row)
            if not output.tell():
                writer.writeheader()
            writer.writerow(row)

    def copy(self, direction, client, index, nbytes, started, elapsed):
        self.write("transfers", direction=direction, client_idx=client, campaign_index=index,
                   bytes=nbytes, start_epoch_ns=started, duration_ms=elapsed, purpose="demand" if direction == "h2d" else "offload")


class AdaptedController(verifier.InferenceController):
    def __init__(self, config, recv_queue, resp_queue, npu_runtime=None, devices=None):
        server = config["server"]
        instances = int(server["num_clients"])
        self.verify_method = verify_method_for(config, validate_config(config)[0])
        self.single_chain = self.verify_method in {"rejection", "greedy"}
        self.sampling = (float(server["temperature"]), float(server.get("top_p", 0.8)), int(server.get("top_k", 0)))
        self.seed = int(config["base"]["seed"])
        self.generators = {}
        self.chains = {}
        self.slots = None
        base = config["base"]
        self.telemetry = (CampaignTelemetry(Path(base["result_path"]) / base["exp_name"])
                          if config.get("integration", {}).get("campaign") else None)
        self.responses = BatchResponses(resp_queue) if server.get("offload") else None
        super().__init__(0 if self.responses else instances, recv_queue, self.responses or resp_queue)
        self.sampling_device = self._device
        if npu_runtime is not None and self.verify_method in {"rejection", "target_only"}:
            self.sampling_device = npu_sampling_device(self._device)
        if self.responses:
            shape = (self.k_cache.shape[0], *self.k_cache.shape[2:])
            devices = tuple(devices or [self._device])
            samples = tuple(self.k_cache.new_empty(shape, device=device) for device in devices)
            backend = npu_runtime if npu_runtime is not None else torch.cuda

            def synchronize():
                for device in devices:
                    backend.current_stream(device).synchronize()

            self.slots = LRUSlots(samples, gpu_slots(config), synchronize=synchronize,
                                  observe_copy=self.telemetry.copy if self.telemetry else None)
            self.k_cache, self.v_cache = SlotView(self.slots, 0), SlotView(self.slots, 1)
            self._num_clients = instances
            self._iter_idx = torch.zeros(instances, device=self._device, dtype=torch.long)

    def _chain_metadata(self, request):
        codec = SpecEdgeWireCodec
        width, remainder = divmod(len(request.input_ids), 8)
        length = width - 1
        if remainder or not 1 <= length <= self._max_budget:
            raise ValueError("invalid SpecEdge chain length")

        def decode(payload, shape, dtype=torch.long):
            return codec.decode(payload, device="cpu", dtype=dtype, shape=shape)

        parents = decode(request.parent_indices[:length * 8], length)
        slots = decode(request.cache_seq_indices, width)
        if not torch.equal(parents, slots[:-1]) or not torch.equal(slots, slots[0] + torch.arange(width)):
            raise ValueError("SpecEdge single-chain proposals must have contiguous parents")

        support = None
        if self.verify_method == "rejection":
            support = decode_sparse_block(request.parent_indices[length * 8:].decode("ascii"),
                                          device=self.sampling_device, vocab_size=self._model.config.vocab_size)
            if support[0].size(0) != length:
                raise ValueError("draft probabilities must match the actual chain length")

        return length, support, parents, slots

    def _prepare_chain(self, request):
        """Keep actual proposals separate from the official verifier's fixed-width buffers."""
        codec = SpecEdgeWireCodec
        length, support, parents, slots = self._chain_metadata(request)
        width = length + 1

        def decode(payload, shape, dtype=torch.long):
            return codec.decode(payload, device="cpu", dtype=dtype, shape=shape)

        if length < self._max_budget:
            inputs = pad_verifier_inputs(
                decode(request.input_ids, (1, width)), decode(request.position_ids, (1, width)), slots,
                decode(request.attention_mask, (1, 1, width, self._max_len), self._dtype), parents, self._max_budget,
            )
            (request.input_ids, request.position_ids, request.cache_seq_indices,
             request.attention_mask, request.parent_indices) = map(codec.encode, inputs)
        else:
            request.parent_indices = request.parent_indices[:length * 8]
        return request.client_idx, length, support

    @torch.inference_mode()
    def _inference(self, batch):
        if self.slots is not None:
            active = []
            # Terminal releases use a reserved, empty Validate payload. Process
            # them in the same queue as KV writes so slots cannot be freed mid-forward.
            for request in batch:
                if request.input_ids:
                    active.append(request)
                elif self.slots.release(request.client_idx, request.req_idx):
                    self.generators.pop(request.client_idx, None)
                    if self.telemetry:
                        self.telemetry.write("releases", client_idx=request.client_idx, campaign_index=request.req_idx)
            batch = active
            if not batch:
                return 0.0, []
            self.slots.begin(batch)
        for row, request in enumerate(batch):
            if self.verify_method in {"rejection", "target_only"} and request.prefill:
                self.generators[request.client_idx] = torch.Generator(device=self.sampling_device).manual_seed(self.seed + request.req_idx)
            if self.single_chain:
                self.chains[row] = self._prepare_chain(request)
        result = super()._inference(batch)
        if self.telemetry:
            self.telemetry.write("batches", batch_size=len(batch), executed_batch_size=self._batch_size,
                                 batch_tokens=self._input_ids.numel(),
                                 unpadded_batch_tokens=sum(length + 1 for _, length, _ in self.chains.values()) if self.single_chain else None,
                                 prefill_count=len(result[1]),
                                 forward_ms=result[0], evictions=sum(row["evictions"] for row in self.slots.stats.values()),
                                 restores=sum(row["restores"] for row in self.slots.stats.values()))
        self.chains.clear()
        if self.responses is not None:
            self.responses.flush(self.slots.stats)
        return result

    def sample(self, logits, temperature):
        if self.single_chain:
            # The official response transports arbitrary selection bytes. A chain
            # returns [accepted_prefix_length, next_token] instead of tree choices.
            selections = self._input_ids.new_zeros((self._input_ids.size(0), 2))
            for row, (client, length, support) in self.chains.items():
                rows = logits[row, :length + 1]
                proposed = self._input_ids[row, 1:length + 1]
                if self.verify_method == "rejection":
                    target = probabilities(rows, *self.sampling).to(self.sampling_device)
                    accepted, next_token = rejection_sample(proposed.to(self.sampling_device), target, *support,
                                                            generator=self.generators[client])
                else:
                    accepted = greedy_accept_count(proposed, rows[:-1])
                    next_token = rows[accepted].argmax().reshape(1)
                selections[row, 0] = accepted
                selections[row, 1:].copy_(next_token)
            return selections
        if self.verify_method == "target_only":
            selections = torch.zeros_like(self._input_ids)
            for row, client in enumerate(self._client_indices.tolist()):
                if client >= 0:
                    probs = probabilities(logits[row], *self.sampling).to(self.sampling_device)
                    selections[row].copy_(torch.multinomial(probs, 1, generator=self.generators[client]).squeeze(-1))
            return selections
        return select_tokens(logits, *self.sampling)

    def _reorder_kv_cache(self, selection):
        if self.slots is not None:
            self.slots.writing = True
        if self._max_budget and not self.single_chain:
            return super()._reorder_kv_cache(selection)
        for batch_idx, client_idx in enumerate(self._client_indices.tolist()):
            if client_idx < 0:
                continue
            if self.single_chain:
                accepted = int(selection[batch_idx, 0].item())
                source = torch.where(self._attention_mask[batch_idx, 0, accepted])[0]
                destination = torch.arange(source.numel(), device=self._device)
                self._engine.gather(batch_idx, source, destination)
                if self.slots is not None:
                    self.slots.commit_length(client_idx, source.numel())
            cache = self._engine._past_key_values
            self.k_cache[:, client_idx, ...].copy_(cache.k_cache[:, batch_idx, ...])
            self.v_cache[:, client_idx, ...].copy_(cache.v_cache[:, batch_idx, ...])


class PagedController(AdaptedController):
    """Run the official batch loop and sampling over live single-chain pages."""

    def __init__(self, config, model, tokenizer, devices, recv_queue, resp_queue, *, budget, npu_runtime):
        server, base = config["server"], config["base"]
        self._logger = log.get_logger()
        self._result_logger = log.get_result_logger()
        self._model, self._tokenizer = model, tokenizer
        self._device, self._dtype = devices[0], model.dtype
        self._recv_queue, self._resp_queue = recv_queue, resp_queue
        self._request_batches = []
        self._batch_type = server["batch_type"]
        self._batch_size = int(server["max_batch_size"])
        self._max_budget = int(config["client"]["max_budget"])
        self._max_len = int(base["max_len"])
        self._client_indices = torch.empty(self._batch_size, dtype=torch.long, device=self._device)
        self.single_chain = True
        self.verify_method = verify_method_for(config, validate_config(config)[0])
        self.sampling = (float(server["temperature"]), float(server.get("top_p", 0.8)), int(server.get("top_k", 0)))
        self.seed = int(base["seed"])
        self.generators = {}
        self.sampling_device = (npu_sampling_device(self._device)
                                if npu_runtime is not None and self.verify_method == "rejection" else self._device)
        self.telemetry = (CampaignTelemetry(Path(base["result_path"]) / base["exp_name"])
                          if config.get("integration", {}).get("campaign") else None)
        effective = int(server["kv_budget_bytes"])
        if budget is not None:
            backend = npu_runtime if npu_runtime is not None else torch.cuda
            free = min(backend.mem_get_info(device)[0] for device in devices)
            effective = min(effective, len(devices) * (free - budget["reserve_bytes"]))
        block_tokens = int(server.get("kv_block_tokens", 16))
        self.slots = PagedKVStore(model.config, devices, model.dtype, block_tokens, effective,
                                 observe_copy=self.telemetry.copy if self.telemetry else None)
        if budget is not None:
            budget["effective_kv_bytes"] = self.slots.capacity * self.slots.page_bytes
        self._engine = PagedBatchEngine(model, devices, block_tokens)

    def _read_chain(self, request):
        length, support, _, slots = self._chain_metadata(request)
        width, start = length + 1, int(slots[0])
        end = start + width
        if start < 0 or end > self._max_len:
            raise ValueError("SpecEdge chain exceeds its context limit")
        codec = SpecEdgeWireCodec
        tokens = codec.decode(request.input_ids, device="cpu", dtype=torch.long, shape=(width,))
        positions = codec.decode(request.position_ids, device="cpu", dtype=torch.long, shape=(width,))
        mask = codec.decode(request.attention_mask, device="cpu", dtype=self._dtype, shape=(width, self._max_len))
        if not torch.equal(mask.ne(0), torch.arange(self._max_len) <= slots[:, None]):
            raise ValueError("SpecEdge single-chain mask must be contiguous and causal")
        prefix = None
        if request.prefill:
            if not request.prefix:
                raise ValueError("SpecEdge runtime prefill requires a prompt")
            prefix = self._tokenizer.encode(request.prefix, return_tensors="pt")
            if prefix.size(-1) != start + 1 or int(prefix[0, -1]) != int(tokens[0]):
                raise ValueError("SpecEdge target prompt does not match the draft chain")
        else:
            session = self.slots.sessions.get(request.client_idx)
            if session is None or session.request_id != request.req_idx or session.length != start:
                raise ValueError("SpecEdge chain does not match the committed KV prefix")
        return start, width, support, tokens, positions, mask[..., :end], prefix

    def _fail_request(self, request, status, message):
        self._resp_queue.put(((b"", 0, {"error": message, "status": status}), request.client_idx))

    @torch.inference_mode()
    def _inference(self, batch):
        forward_ms, prefills = 0.0, []
        group, used_pages = [], 0

        def flush():
            nonlocal group, used_pages, forward_ms
            duration, completed_prefills = self._verify_group(group)
            forward_ms += duration
            prefills.extend(completed_prefills)
            group, used_pages = [], 0

        for request in batch:
            client = request.client_idx
            if not request.input_ids:
                # A cancelled client can enqueue release while its last verify is pending.
                if any(pending.client_idx == client for pending, _ in group):
                    flush()
                if self.slots.release(client, request.req_idx):
                    self.generators.pop(client, None)
                    if self.telemetry:
                        self.telemetry.write("releases", client_idx=client, campaign_index=request.req_idx)
                continue
            try:
                row = self._read_chain(request)
            except (ValueError, RuntimeError) as error:
                if isinstance(error, torch.OutOfMemoryError) or "out of memory" in str(error).lower():
                    raise
                self._fail_request(request, "INVALID_ARGUMENT", str(error))
                continue
            pages = self.slots.page_count(row[0] + row[1])
            if pages > self.slots.capacity:
                self.slots.release(client, request.req_idx)
                self.generators.pop(client, None)
                self._fail_request(request, "RESOURCE_EXHAUSTED", "SpecEdge chain exceeds the live KV budget")
                continue
            if used_pages + pages > self.slots.capacity:
                flush()
            group.append((request, row))
            used_pages += pages
        if group:
            flush()
        return forward_ms, prefills

    def _verify_group(self, group):
        stats = {request.client_idx: empty_stats() for request, _ in group}
        lengths = {}
        for request, (start, width, *_unused) in group:
            client = request.client_idx
            if request.prefill:
                self.slots.create(client, request.req_idx)
                if self.verify_method == "rejection":
                    self.generators[client] = torch.Generator(device=self.sampling_device).manual_seed(self.seed + request.req_idx)
            lengths[client] = start + width
        self.slots.reserve(lengths, stats)

        rows, prefills, chains = [], [], {}
        batch_size = len(group)
        max_width = max(row[1] for _, row in group)
        max_length = max(lengths.values())
        tokens = torch.zeros((batch_size, max_width), dtype=torch.long)
        positions = torch.zeros_like(tokens)
        mask = torch.zeros((batch_size, 1, max_width, max_length), dtype=self._dtype)
        for index, (request, (start, width, support, ids, pos, allowed, prefix)) in enumerate(group):
            client = request.client_idx
            session = self.slots.sessions[client]
            if request.prefill:
                prefills.append((index, request.req_idx))
                if start:
                    prefill_positions = torch.arange(start, device=self._device)
                    prefill_mask = (prefill_positions[:, None] >= prefill_positions).to(self._dtype)[None, None]
                    with util.Timing(device=self._device, mode="event") as prefill_timing:
                        self._engine.forward([(session, 0, start)], prefix[..., :-1].to(self._device),
                                             prefill_positions[None], prefill_mask, prefill=True)
                    self._record_forward("prefill", 1, start, start, prefill_timing.elapsed)
            tokens[index, :width] = ids
            positions[index, :width] = pos
            mask[index, 0, :width, :start + width] = allowed
            if width < max_width:
                mask[index, 0, width:, :start + width] = allowed[0]
            rows.append((session, start, width))
            chains[index] = (client, width - 1, support)

        self._input_ids = tokens.to(self._device)
        self.chains = chains
        try:
            with util.Timing(device=self._device, mode="event") as forward:
                logits = self._engine.forward(rows, self._input_ids, positions.to(self._device), mask.to(self._device))
            self._record_forward("verify", batch_size, batch_size * max_width, sum(row[2] for row in rows),
                                 forward.elapsed, prefill_count=len(prefills),
                                 evictions=sum(row["evictions"] for row in stats.values()),
                                 restores=sum(row["restores"] for row in stats.values()))
            selections = self.sample(logits, self.sampling[0])
            for index, (request, (start, *_unused)) in enumerate(group):
                client = request.client_idx
                self.slots.commit(client, start + int(selections[index, 0]) + 1)
                self._resp_queue.put(((SpecEdgeWireCodec.encode(selections[index]), len(prefills), stats[client]), client))
        finally:
            self.chains = {}
        return forward.elapsed, prefills

    def _record_forward(self, stage, batch_size, batch_tokens, unpadded, elapsed, *,
                        prefill_count=0, evictions=0, restores=0):
        if self.telemetry:
            self.telemetry.write("batches", stage=stage, batch_size=batch_size, executed_batch_size=batch_size,
                                 batch_tokens=batch_tokens, unpadded_batch_tokens=unpadded,
                                 prefill_count=prefill_count, forward_ms=elapsed, evictions=evictions, restores=restores,
                                 kv_resident_bytes=self.slots.used_pages * self.slots.page_bytes,
                                 kv_peak_pages=self.slots.peak_pages,
                                 kv_peak_bytes=self.slots.peak_pages * self.slots.page_bytes)


def init_adapted(config, architecture, devices, recv_queue, resp_queue, npu_runtime=None, budget=None):
    server = config["server"]
    dtype = official_server.config.dtype
    integration = config["integration"]
    chat = integration.get("dataset") == "mt_bench" or (architecture.model_type == "qwen3" and not integration.get("campaign"))
    tokenizer, signature = load_tokenizer(server["target_model"], server.get("tokenizer", server["target_model"]), architecture, chat=chat)
    model = load_model(server["target_model"], architecture, devices[0] if len(devices) == 1 else "cpu", dtype)
    if paged_kv_enabled(config):
        if len(devices) == 2:
            if npu_runtime is not None:
                check_npu_peer_copy(devices, dtype)
            shard_model(model, devices)
        controller = PagedController(config, model, tokenizer, devices, recv_queue, resp_queue,
                                     budget=budget, npu_runtime=npu_runtime)
        return controller, {"token_signature": signature, "chat": chat}
    original_engine = verifier.BatchGraphEngine
    original_heads = model.config.num_key_value_heads
    if npu_runtime is not None:
        verifier.BatchGraphEngine = EagerBatchEngine
    elif server.get("offload"):
        verifier.BatchGraphEngine = lambda **kwargs: original_engine(**kwargs, use_cuda_graph=False)
    if len(devices) == 2:
        if npu_runtime is not None:
            check_npu_peer_copy(devices, dtype)
        shard_model(model, devices)

        def engine(**kwargs):
            result = TPBatchEngine(**kwargs, devices=devices, invert_mask=util.invert_mask)
            model.config.num_key_value_heads = original_heads // len(devices)
            return result

        verifier.BatchGraphEngine = engine

    original_loaders = (util.load_dataset, util.load_tokenizer, util.load_graph_model)
    util.load_dataset = lambda *_args, **_kwargs: []
    util.load_tokenizer = lambda _path: tokenizer
    util.load_graph_model = lambda **_kwargs: model
    try:
        controller = AdaptedController(config, recv_queue, resp_queue, npu_runtime=npu_runtime, devices=devices)
    finally:
        util.load_dataset, util.load_tokenizer, util.load_graph_model = original_loaders
        verifier.BatchGraphEngine = original_engine
        model.config.num_key_value_heads = original_heads

    if len(devices) == 2 and not server.get("offload"):
        for name in ("k_cache", "v_cache"):
            primary = getattr(controller, name)
            setattr(controller, name, ShardedSlots((primary, torch.zeros_like(primary, device=devices[1]))))
    if not config["client"]["max_budget"]:
        decode = util.decode
        util.decode = lambda payload, device, dtype, shape: (
            decode(payload, device, dtype, shape) if payload else torch.empty(0, device=device, dtype=dtype))
    util.sampler_from_logits = controller.sample
    return controller, {"token_signature": signature, "chat": chat}


def inference_worker(config_path, config, devices, method, recv_queue, resp_queue, startup):
    budget = None
    try:
        path = Path(config["base"]["result_path"]) / config["base"]["exp_name"] / "specedge_run.json"
        if path.exists():
            raise FileExistsError(f"result directory already contains {path.name}: {path.parent}")
        npu_runtime = load_npu_runtime() if devices[0].startswith("npu:") else None
        if npu_runtime is not None:
            npu_runtime.set_device(devices[0])
        official_server._load_config(Path(config_path))
        os.environ["SPECEDGE_MAX_BUDGET"] = str(config["client"]["max_budget"])
        os.environ["SPECEDGE_MAX_N_BEAMS"] = str(config["client"]["max_n_beams"])
        official_server.util.set_seed(int(config["base"]["seed"]))
        logger = log.get_logger()
        server = config["server"]
        architecture = model_config(server["target_model"])
        devices = [torch.device(device) for device in devices]
        budget = budget_for(config, architecture, devices)
        logger.info("SpecEdge startup budget: %s", json.dumps(budget))
        official_server.config.max_batch_size = budget["batch_size"]
        if method == OFFICIAL:
            original_loaders = util.load_dataset, util.load_tokenizer, util.load_graph_model
            handshake = {}
            if config.get("integration"):
                integration = config["integration"]
                chat = integration.get("dataset") == "mt_bench" or (architecture.model_type == "qwen3" and not integration.get("campaign"))
                tokenizer, signature = load_tokenizer(server["target_model"], server.get("tokenizer", server["target_model"]), architecture, chat=chat)
                util.load_dataset = lambda *_args, **_kwargs: []
                util.load_tokenizer = lambda _path: tokenizer
                util.load_graph_model = lambda name, device, dtype: load_model(name, architecture, device, dtype)
                handshake = {"token_signature": signature, "chat": chat}
            try:
                controller = verifier.InferenceController(int(server["num_clients"]), recv_queue, resp_queue)
            finally:
                util.load_dataset, util.load_tokenizer, util.load_graph_model = original_loaders
        else:
            controller, handshake = init_adapted(config, architecture, devices, recv_queue, resp_queue,
                                                 npu_runtime=npu_runtime, budget=budget)
        metadata = result_metadata(config, budget)
        metadata["target_model_type"] = architecture.model_type
        metadata["official_revision"] = OFFICIAL_REVISION
        metadata["dataset"] = config.get("integration", {}).get("dataset", config["client"]["dataset"])
        paged = paged_kv_enabled(config)
        metadata["target_runtime"] = ("eager_paged_lru" if paged else "eager_lru" if server.get("offload") else
                                      "eager_npu_tp" if len(devices) == 2 and npu_runtime is not None else
                                      "eager_npu" if npu_runtime is not None else
                                      "eager_tp" if len(devices) == 2 else "official_graph_engine")
        if npu_runtime is not None:
            metadata["sampling_device"] = str(controller.sampling_device)
            metadata["target_gpu_uuids"] = []
        else:
            metadata["target_gpu_uuids"] = [str(getattr(torch.cuda.get_device_properties(device), "uuid", "")) or None for device in devices]
        logger.info("SpecEdge target: %s", json.dumps(metadata))
        with path.open("x", encoding="utf-8") as output:
            json.dump({**metadata, "memory_budget": budget}, output, indent=2)
        if config.get("integration", {}).get("campaign"):
            physical = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
            replace_json(path.parent / "scheduler_metrics.json", {"fastsd_scheduler": {
                **metadata, "metrics_status": "complete", "telemetry_source": "specedge_campaign_csv",
                "target_npu_indices": [int(card) for card in physical if card] if npu_runtime is not None else [],
                "kv_residency": {"reclaim_policy": "budget", "victim_policy": "lru"},
                "kv_budget_bytes": server.get("kv_budget_bytes"),
                "kv_pool_bytes": 0 if paged else None,
                "persistent_slot_bytes": 0 if paged else sum(row["actual_kv_per_slot"] for row in budget["devices"]) * gpu_slots(config),
                "verifier_scratch_kv_bytes": None if paged else sum(row["actual_kv_per_slot"] for row in budget["devices"]) * budget["batch_size"],
                "target_attention_backend": "official_sdpa_paged_storage" if paged else None,
                "offload_transfer_granularity": "valid_page_prefix" if paged else "valid_prefix",
            }})
        startup.put((None, {**handshake, "run": metadata}))
    except Exception as error:
        if method == OFFICIAL and isinstance(error, (BudgetExceeded, torch.cuda.OutOfMemoryError)):
            if budget is None:
                budget = {"devices": error.devices} if isinstance(error, BudgetExceeded) else None
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8") as output:
                json.dump(oom_record(config, error, budget), output, indent=2)
        startup.put((f"{type(error).__name__}: {error}", None))
        raise
    try:
        with npu_timing(npu_runtime, devices) if npu_runtime is not None else nullcontext():
            controller.loop()
    except torch.cuda.OutOfMemoryError as error:
        if method == OFFICIAL:
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(oom_record(config, error, budget), indent=2), encoding="utf-8")
            temporary.replace(path)
        raise


class IntegratedServer(official_server.SpecExecBatchServer):
    def __init__(self, config_path, config, devices, method, shutdown_event):
        self.config_path = config_path
        self.config = config
        self.devices = devices
        self.method = method
        self.startup = mp.Queue()
        self.handshake = None
        self.arrival_epoch = None
        super().__init__(shutdown_event=shutdown_event)

    def _init_inference_loop(self):
        self._inference_process = mp.Process(
            target=inference_worker,
            args=(self.config_path, self.config, self.devices, self.method, self._recv_queue, self._resp_queue, self.startup),
        )
        self._inference_process.start()

    async def wait_ready(self):
        from queue import Empty

        while not self._shutdown_event.is_set():
            try:
                error, self.handshake = self.startup.get_nowait()
            except Empty:
                if not self._inference_process.is_alive():
                    raise RuntimeError("SpecEdge inference process exited before startup")
                await asyncio.sleep(0.1)
            else:
                if error:
                    raise RuntimeError(error)
                return True
        return False

    async def Sync(self, request, context):
        response = await super().Sync(request, context)
        if dict(context.invocation_metadata()).get("specedge-stage") == "arrivals":
            if self.arrival_epoch is None:
                self.arrival_epoch = time.time() + 2.0
            context.set_trailing_metadata((("specedge-arrival-epoch", str(self.arrival_epoch)),))
            return response
        if self.method != OFFICIAL or self.config.get("integration"):
            context.set_trailing_metadata((("specedge-run-bin", json.dumps(self.handshake).encode()),))
        return response

    async def Validate(self, request, context):
        if not self.config["server"].get("offload"):
            return await super().Validate(request, context)
        if not 0 <= request.client_idx < int(self.config["server"]["num_clients"]):
            await context.abort(official_server.grpc.StatusCode.INVALID_ARGUMENT, "invalid client slot")
        release = dict(context.invocation_metadata()).get("specedge-stage") == "release"
        if release and not request.input_ids:
            self._recv_queue.put(request.SerializeToString())
            return verifier.specedge_pb2.ValidateResponse()
        if not request.input_ids:
            await context.abort(official_server.grpc.StatusCode.INVALID_ARGUMENT, "empty validation input")
        future = asyncio.get_running_loop().create_future()
        with self._resp_lock:
            busy = request.client_idx in self._resp_futures
            if not busy:
                self._resp_futures[request.client_idx] = future
        if busy:
            await context.abort(official_server.grpc.StatusCode.FAILED_PRECONDITION, "client slot already has a verify")

        def remove_pending(done):
            with self._resp_lock:
                if self._resp_futures.get(request.client_idx) is done:
                    del self._resp_futures[request.client_idx]

        # A disconnected client does not stop a queued forward. Keep its slot
        # locked until the reply is drained so it cannot complete a newer RPC.
        future.add_done_callback(remove_pending)
        self._recv_queue.put(request.SerializeToString())
        timeout = float(os.environ.get("FASTSD_REQUEST_TIMEOUT_S", "86400"))
        selection, prefill, stats = await asyncio.wait_for(asyncio.shield(future), timeout=timeout)
        if "error" in stats:
            await context.abort(getattr(official_server.grpc.StatusCode, stats["status"]), stats["error"])
        context.set_trailing_metadata((("specedge-io-bin", json.dumps(stats).encode()),))
        return verifier.specedge_pb2.ValidateResponse(selection=selection, prefill=prefill)



async def serve(config_path, config, devices, method, host: str, port: int) -> None:
    official_server.shutdown_event = asyncio.Event()
    official_server.config.num_clients = int(config["server"]["num_clients"])
    controller = IntegratedServer(config_path, config, devices, method, official_server.shutdown_event)
    server = official_server.grpc.aio.server(options=(("grpc.max_receive_message_length", 128 * 1024**2),))
    official_server.specedge_pb2_grpc.add_SpecEdgeServiceServicer_to_server(
        controller, server
    )
    try:
        if not await controller.wait_ready():
            return
        if server.add_insecure_port(f"{host}:{port}") == 0:
            raise RuntimeError(f"failed to bind SpecEdge gRPC server to {host}:{port}")
        await server.start()
        while not official_server.shutdown_event.is_set():
            if not controller._inference_process.is_alive():
                raise RuntimeError("SpecEdge inference process exited during the run")
            await asyncio.sleep(0.5)
    finally:
        await server.stop(grace=2.0)
        await controller.cleanup()
        controller.startup.close()


def oom_record(config, error, budget):
    batch = int(config["server"]["max_batch_size"])
    integration = config.get("integration", {})
    server = config["server"]
    return dict(status="oom", method=OFFICIAL_OOM, attempted_method=OFFICIAL,
                requested_batch=batch, effective_batch=batch, oom=True, offload=False,
                workload_hash=integration.get("workload_hash"), dataset=integration.get("dataset"),
                client_count=int(server["num_clients"]), arrival_seed=integration.get("arrival_seed"),
                temperature=float(server["temperature"]), top_p=float(server.get("top_p", 0.8)),
                top_k=int(server.get("top_k", 0)), seed=int(config["base"]["seed"]),
                verify_method="target_sample_match", official_revision=OFFICIAL_REVISION,
                memory_budget=budget, error=str(error))


def main(config_path: str, host: str, port: int, budget_only=False) -> int:
    check_official_checkout(SPECEDGE_ROOT)
    with Path(config_path).open(encoding="utf-8") as handle:
        config = apply_runtime_options(yaml.safe_load(handle))
    method, devices = validate_config(config)
    if method == OFFICIAL and sys.version_info[:2] != (3, 14):
        raise RuntimeError("run native SpecEdge server with its Python 3.14 environment")
    if budget_only:
        architecture = model_config(config["server"]["target_model"])
        try:
            print(json.dumps(budget_for(config, architecture, devices), indent=2))
        except BudgetExceeded as error:
            if method != OFFICIAL:
                raise
            record = json.dumps(oom_record(config, error, {"devices": error.devices}), indent=2)
            path = Path(config["base"]["result_path"]) / config["base"]["exp_name"] / "specedge_run.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8") as output:
                output.write(record)
            print(record)
            return 1
        return 0
    mp.set_start_method("spawn")
    logging.basicConfig(level=logging.INFO)
    signal.signal(signal.SIGINT, official_server.signal_handler)
    signal.signal(signal.SIGTERM, official_server.signal_handler)
    asyncio.run(serve(config_path, config, devices, method, host, port))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18000)
    parser.add_argument("--budget-only", action="store_true")
    args = parser.parse_args()
    raise SystemExit(main(args.config, args.host, args.port, args.budget_only))
