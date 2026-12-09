import asyncio
import csv
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import torch

from .dataset_adapter import ADAPTERS
from .linear import TargetOnlyClient, grow_single_chain
from .memory import BudgetExceeded, DeviceBudget, cache_bytes, plan_budget, plan_paged_budget
from .modeling import compare_token_signatures, token_signature
from .offload import LRUSlots
from .python_compat import load_official_compat
from .sampling import select_tokens
from .settings import ADAPTED, OFFICIAL, OFFLOAD, SINGLE_CHAIN, check_comparison_sampling, method_for, result_metadata, runtime_options, validate_config
from .tp import TPBatchEngine, ShardedCache, check_tp, parameter_bytes, shard_model
from src.common_metrics import IOStall
from src.metrics import request_latency


class DatasetTests(unittest.TestCase):
    def test_humaneval(self):
        record = dict(prompt="def inc(value):\n", reference=dict(entry_point="inc", test="def check(fn):\n    assert fn(3) == 4"))
        adapter = ADAPTERS["humaneval"]
        self.assertEqual(adapter.build_prompt(record, None, chat=False), record["prompt"])
        self.assertIsNone(adapter.evaluate(record, "    return value + 1")["score"])
        program = adapter.program(record, adapter.extract_answer("```python\n    return value + 1\n```"))
        exec(program, {})
        self.assertEqual(adapter.evaluate(record, "    return value + 1", executor=lambda code: code == program)["score"], 1)

    def test_mbpp(self):
        adapter = ADAPTERS["mbpp"]
        record = dict(prompt="Increment an integer", reference=dict(test_list=["assert inc(3) == 4"]))
        self.assertEqual(adapter.build_prompt(record, None, chat=False), record["prompt"])
        program = adapter.program(record, adapter.extract_answer("```python\ndef inc(value):\n    return value + 1\n```"))
        exec(program, {})
        self.assertEqual(adapter.evaluate(record, "def inc(value): return value + 1", executor=lambda code: "assert inc(3) == 4" in code)["score"], 1)

    def test_gsm8k(self):
        adapter = ADAPTERS["gsm8k"]
        self.assertEqual(adapter.evaluate({"reference": "3+4\n#### 7"}, "step 1: \\boxed{7.0}")["score"], 1)

    def test_mgsm(self):
        adapter = ADAPTERS["mgsm"]
        self.assertEqual(adapter.evaluate({"reference": "1,204"}, "答案：1204</s> 枝:10")["score"], 1)
        self.assertEqual(adapter.evaluate({"reference": "3"}, "unknown")["score"], 0)

    def test_mt_bench_history_uses_observed_reply(self):
        adapter = ADAPTERS["mt_bench"]
        record = dict(reference=dict(turns=["first?", "second?"]))
        calls = []
        tokenizer = SimpleNamespace(apply_chat_template=lambda messages, **kwargs: calls.append((messages, kwargs)))
        adapter.build_prompt(record, tokenizer, chat=True, history=["actual answer"])
        messages, options = calls[0]
        self.assertEqual([message["content"] for message in messages], ["first?", "actual answer", "second?"])
        self.assertFalse(options["enable_thinking"])
        self.assertEqual(adapter.evaluate(record, ["a", "b"], judge=lambda _record, _outputs: 7)["score"], 7)


class ConfigTests(unittest.TestCase):
    def test_paged_startup_checks_model_and_one_page_without_clamping_batch(self):
        devices = [DeviceBudget("npu:0", 6400, 6400, 1000, 100), DeviceBudget("npu:1", 6400, 3000, 1000, 100)]
        with self.assertRaises(BudgetExceeded):
            plan_budget(devices, instances=128, batch_size=32, max_len=2048, max_n_beams=1,
                        verifier_width=17, reserve_bytes=100, element_size=2)
        plan = plan_paged_budget(devices, batch_size=32, page_bytes=200, kv_budget_bytes=4000, reserve_bytes=100)
        self.assertEqual((plan["batch_size"], plan["prealloc_kv_bytes"], plan["effective_kv_bytes"]), (32, 0, 3800))

    def test_strict_budget_and_clamp_on_every_card(self):
        common = dict(instances=3, batch_size=3, max_len=10, max_n_beams=2,
                      verifier_width=4, reserve_bytes=100, element_size=2)
        devices = [DeviceBudget("cuda:0", 10000, 10000, 1000, 300), DeviceBudget("cuda:1", 10000, 4600, 1000, 300)]
        with self.assertRaisesRegex(MemoryError, r"cuda:1"):
            plan_budget(devices, **common)
        plan = plan_budget(devices, **common, allow_memory_clamp=True)
        self.assertTrue(plan["prealloc_clamped"])
        self.assertEqual(plan["batch_size"], 2)
        self.assertEqual(plan["prealloc_kv_bytes"], 2 * (3 + 2) * 300)
        self.assertEqual(plan["devices"][1]["kv_per_req"], 600)
        required = plan["devices"][1]["estimated_required_bytes"]
        with self.assertRaises(MemoryError):
            plan_budget([DeviceBudget("cuda:1", required + 100, required + 100, 1000, 300)], **{**common, "batch_size": 2})

    def test_qwen_token_signature_and_special_tokens(self):
        config = SimpleNamespace(vocab_size=151936, eos_token_id=151645, bos_token_id=None, pad_token_id=151643)
        generation = SimpleNamespace(eos_token_id=[151645, 151643], pad_token_id=151643)
        tokenizer = SimpleNamespace(get_vocab=lambda: {"<|im_end|>": 151645, "<|endoftext|>": 151643, "hello": 17},
                                    eos_token_id=151645, pad_token_id=151643, bos_token_id=None)
        signature = token_signature(tokenizer, config, generation)
        self.assertEqual(signature["eos"]["effective"], [151643, 151645])
        compare_token_signatures(signature, token_signature(tokenizer, config, generation))
        swapped = deepcopy(tokenizer)
        swapped.get_vocab = lambda: {**tokenizer.get_vocab(), "hello": 18}
        with self.assertRaisesRegex(ValueError, "vocab_sha256"):
            compare_token_signatures(signature, token_signature(swapped, config, generation))
        with self.assertRaisesRegex(ValueError, "pad_token_id"):
            token_signature(tokenizer, config, SimpleNamespace(eos_token_id=[151645, 151643], pad_token_id=151645))
        with self.assertRaisesRegex(ValueError, "bos"):
            compare_token_signatures(signature, token_signature(tokenizer, config, SimpleNamespace(bos_token_id=17)))

    def test_selection_and_method_labels(self):
        logits = torch.tensor([[[0.0, 3.0, 1.0], [4.0, 2.0, 1.0]]])
        for args in [(0, 1, 0), (0.7, 1, 1), (0.7, 0.01, 0)]:
            torch.testing.assert_close(select_tokens(logits, *args), torch.tensor([[1, 0]]))
        self.assertEqual(method_for("tree"), ADAPTED)
        self.assertEqual(method_for("single_chain"), SINGLE_CHAIN)
        self.assertEqual(method_for("tree", offload=True), OFFLOAD)

    def test_adapted_chain_config_supports_tp_offload(self):
        config = {
            "base": dict(dtype="bf16", max_len=64),
            "server": dict(device="cuda:0", target_devices=["cuda:0", "cuda:1"], batch_type="dynamic", temperature=0.7,
                           num_clients=2, max_batch_size=1),
            "client": dict(draft_structure="single_chain", max_beam_len=4, max_n_beams=1, max_branch_width=1,
                           max_budget=4, max_new_tokens=8, proactive=dict(type="disabled")),
            "integration": dict(method=SINGLE_CHAIN),
        }
        self.assertEqual(validate_config(config), (SINGLE_CHAIN, ["cuda:0", "cuda:1"]))
        config["server"]["offload"] = True
        config["integration"]["method"] = OFFLOAD
        self.assertEqual(validate_config(config), (OFFLOAD, ["cuda:0", "cuda:1"]))
        config["server"]["target_devices"] = ["cuda:0"]
        self.assertEqual(validate_config(config), (OFFLOAD, ["cuda:0"]))
        config["integration"]["method"] = OFFICIAL
        with self.assertRaisesRegex(ValueError, "does not match"):
            validate_config(config)

    def test_runtime_switches_and_sampling(self):
        self.assertEqual(runtime_options("single_chain", 4, environ={}), ("single_chain", 4, False))
        for tokens in (0, 4):
            structure, count, offload = runtime_options("single_chain", 4, environ={"SPECEDGE_DRAFT_TOKENS": str(tokens)})
            self.assertEqual(method_for(structure, offload, count), f"{SINGLE_CHAIN}_draft{tokens}")
        self.assertEqual(runtime_options("single_chain", 4, environ={"SPECEDGE_KV_OFFLOAD": "1"}), ("single_chain", 4, True))
        with self.assertRaisesRegex(ValueError, "only LRU"):
            runtime_options("single_chain", 4, environ={"SPECEDGE_KV_OFFLOAD_POLICY": "fifo"})
        check_comparison_sampling(0.7, 0.8, 0, "rejection")
        for sampling in ((0, 0.8, 0, "rejection"), (0.7, 1, 0, "rejection"), (0.7, 0.8, 1, "rejection"), (0.7, 0.8, 0, "greedy")):
            with self.assertRaises(ValueError):
                check_comparison_sampling(*sampling)

    def test_npu_uses_adapted_method_with_graphs_disabled(self):
        config = {
            "base": dict(dtype="bf16", max_len=64, seed=12),
            "server": dict(device="npu:0", batch_type="dynamic", temperature=0.7,
                           num_clients=2, max_batch_size=1, target_model="target"),
            "client": dict(draft_model="draft", draft_structure="single_chain", draft_tokens=4, max_beam_len=4,
                           max_n_beams=1, max_branch_width=1, max_budget=4, max_new_tokens=8,
                           proactive=dict(type="disabled")),
            "integration": dict(method=f"{SINGLE_CHAIN}_draft4"),
        }
        budget = plan_budget([DeviceBudget("npu:0", 50000, 50000, 1000, 128)], instances=2,
                             batch_size=1, max_len=64, max_n_beams=1, verifier_width=5,
                             reserve_bytes=1024, element_size=2)
        metadata = result_metadata(config, budget)
        self.assertEqual(metadata["method"], f"{SINGLE_CHAIN}_draft4")
        self.assertEqual(metadata["target_backend"], "npu")
        self.assertFalse(metadata["cuda_graph"])

        config["server"]["target_devices"] = ["npu:0", "npu:1"]
        self.assertEqual(validate_config(config)[1], ["npu:0", "npu:1"])
        self.assertEqual(result_metadata(config, budget)["tp_collective_strategy"], "peer_copy_add")
        config["server"]["target_devices"] = ["npu:0", "cuda:1"]
        with self.assertRaisesRegex(ValueError, "same backend"):
            validate_config(config)
        config["server"]["target_devices"] = ["npu:0"]
        config["client"]["draft_structure"] = "tree"
        config["integration"]["method"] = OFFICIAL
        with self.assertRaisesRegex(ValueError, "requires an adapted method"):
            validate_config(config)

    def test_native_oom_uses_requested_batch(self):
        device = DeviceBudget("cuda:0", 10_000, 10_000, 3000, 2000)
        with self.assertRaises(BudgetExceeded) as failure:
            plan_budget([device], instances=2, batch_size=4, max_len=8, max_n_beams=1,
                        verifier_width=5, reserve_bytes=1000, element_size=2)
        self.assertEqual(failure.exception.requested_batch, 4)
        self.assertEqual(failure.exception.devices[0]["batch"], 4)

    def test_lru_evict_and_restore_preserves_both_kv_tensors(self):
        self._exercise_lru(torch.device("cpu"), lambda: None)

    @unittest.skipUnless(os.environ.get("SPECEDGE_TEST_CUDA") == "1" and torch.cuda.is_available(), "requires CUDA")
    def test_lru_transfers_both_kv_tensors_over_cuda(self):
        self._exercise_lru(torch.device("cuda:0"), lambda: torch.cuda.current_stream().synchronize())

    @unittest.skipUnless(os.environ.get("SPECEDGE_TEST_NPU") == "1", "enable NPU smoke")
    def test_lru_transfers_both_kv_tensors_over_npu(self):
        from torch_npu import npu

        device = torch.device("npu:0")
        self._exercise_lru(device, lambda: npu.current_stream(device).synchronize())

    def _exercise_lru(self, device, synchronize):
        slots = LRUSlots(torch.empty(2, 3, device=device), 1, synchronize=synchronize)
        first = SimpleNamespace(client_idx=0, prefill=True, req_idx=11)
        second = SimpleNamespace(client_idx=1, prefill=True, req_idx=12)
        slots.begin([first])
        slots.writing = True
        expected = torch.arange(12, dtype=torch.float32, device=device).reshape(2, 2, 3)
        slots.slot(0)[0].copy_(expected)
        slots.commit_length(0, 1)
        self.assertEqual(slots.stats[0]["io_stall_count"], 0)
        slots.begin([second])
        slots.writing = True
        slots.slot(1)[0].fill_(19)
        self.assertEqual(slots.stats[1]["evictions"], 1)
        self.assertEqual(slots.stats[1]["d2h_bytes"], slots.slot_bytes // 2)
        first.prefill = False
        slots.begin([first])
        torch.testing.assert_close(slots.slot(0)[0][..., :1, :], expected[..., :1, :])
        for _component in range(2):
            slots.slot(0)
        stats = slots.stats[0]
        self.assertEqual(stats["restores"], 1)
        self.assertEqual(stats["io_stall_count"], 2)  # victim offload plus demand restore
        self.assertEqual(stats["h2d_bytes"], slots.slot_bytes // 2)
        self.assertGreater(stats["exposed_h2d_stall_ms"], 0)

    def test_latency_fallback_and_zero_stall_denominator(self):
        self.assertEqual(request_latency(16.0, None, 5), (16.0, 0.0, True))
        self.assertEqual(request_latency(16.0, 4.0, 5), (4.0, 3.0, False))
        stall = IOStall()
        stall.record(6.0, restored=True)
        stall.record(0.0, restored=True)
        self.assertEqual(stall.summary(), dict(total_ms=6, count=1, avg_ms=3))


class TargetOnlyTests(unittest.IsolatedAsyncioTestCase):
    async def test_draft0_sends_only_target_tokens_and_stops_at_eos(self):
        requests = []

        async def request(**payload):
            requests.append(payload)
            return torch.tensor([8 if len(requests) == 1 else 9]), 0

        async def close():
            pass

        tokenizer = SimpleNamespace(encode=lambda *_args, **_kwargs: torch.tensor([[2, 3]]))
        vendor = SimpleNamespace(request=request, close=close)
        client = TargetOnlyClient(tokenizer, "prompt", [9], vendor, client_idx=3, max_len=12, max_new_tokens=4)
        await client.generate_exact(11)
        self.assertEqual(client._prefix_tokens.tolist(), [[2, 3, 8, 9]])
        self.assertEqual((client.drafted_tokens, client.accepted_tokens, client.verify_steps), (0, 0, 2))
        self.assertEqual([item["prefill"] for item in requests], [True, False])
        self.assertTrue(all(item["parent_indices"].numel() == 0 and item["input_ids"].numel() == 1 for item in requests))


class OfficialRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = str(Path(__file__).resolve().parents[1] / "official" / "src")
        sys.path.insert(0, cls.source)
        cls.addClassCleanup(sys.path.remove, cls.source)
        load_official_compat(Path(cls.source))

    def test_bf16_wire_codec_preserves_raw_bits(self):
        from wire_codec import SpecEdgeWireCodec

        # Positive and negative zero, a finite value, signed infinities, and a NaN payload.
        payload = struct.pack("=6H", 0x0000, 0x8000, 0x3F80, 0x7F80, 0xFF80, 0x7FC1)
        bits = torch.frombuffer(bytearray(payload), dtype=torch.int16).reshape(2, 3)
        self.assertEqual(SpecEdgeWireCodec.encode(bits.view(torch.bfloat16)), payload)

        decoded = SpecEdgeWireCodec.decode(payload, device="cpu", dtype=torch.bfloat16, shape=(2, 3))
        torch.testing.assert_close(decoded.view(torch.int16), bits)

    def test_trailing_metadata_keeps_binary_and_text_fields(self):
        from grpc.aio import Metadata
        from wire_codec import read_trailing_metadata

        pairs = (("specedge-run-bin", b'{"chat": false}'), ("specedge-arrival-epoch", "123.5"))
        for metadata, expected in ((Metadata(*pairs), dict(pairs)), (pairs, dict(pairs)), (None, {})):
            with self.subTest(metadata=metadata):
                call = SimpleNamespace(trailing_metadata=AsyncMock(return_value=metadata))
                self.assertEqual(asyncio.run(read_trailing_metadata(call)), expected)

    def test_campaign_launches_each_single_chain_worker_with_its_own_depth(self):
        import campaign

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = dict(TARGET_URL="http://127.0.0.1:5000", TARGET_MODEL="target", DRAFT_MODEL="draft",
                       SPECEDGE_CAMPAIGN_CLIENTS="2", SPECEDGE_CAMPAIGN_WORKLOAD="fixture", BATCH_SIZE="2",
                       SEED="17", GAMMA="16", SPECEDGE_CLIENT_OFFSET="0", INSTANCES="2", DATA_PATH=directory,
                       DATASET="humaneval", FASTSD_FINAL_NODE="node3", DATASET_ASSIGNMENT="replicate",
                       MAX_TOKENS="400", TEMPERATURE="0.7", TOP_P="1", TOP_K="0", FASTSD_WORKER_GAMMAS="[8,6]")
            with (patch.dict(os.environ, env, clear=True),
                  patch.object(campaign, "read_records", return_value=[]),
                  patch.object(campaign.subprocess, "Popen", return_value=Mock(poll=Mock(return_value=0))) as start):
                config = campaign.configuration(root, target=False)
                self.assertEqual(config["client"]["max_budget"], 8)
                self.assertEqual(campaign.run_edges(root, config), 0)
            clients = [call.kwargs["env"] for call in start.call_args_list if "env" in call.kwargs]
            self.assertEqual([(client["SPECEDGE_MAX_BEAM_LEN"], client["SPECEDGE_MAX_BUDGET"], client["SPECEDGE_MAX_N_BEAMS"])
                              for client in clients], [("8", "8", "1"), ("6", "6", "1")])

    @staticmethod
    def _save_deepseek_fixture(path, output_id):
        from tokenizers import Tokenizer, models, pre_tokenizers, processors
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

        config = LlamaConfig(vocab_size=32256, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                             max_position_embeddings=16384, rope_theta=100000,
                             rope_scaling={"type": "linear", "factor": 4.0}, bos_token_id=32013,
                             pad_token_id=32014, eos_token_id=32021)
        model = LlamaForCausalLM(config).eval()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.model.embed_tokens.weight[:, 0] = 1
            model.model.norm.weight.fill_(1)
            model.lm_head.weight[output_id, 0] = 1
        model.save_pretrained(path)
        # Exercise the older rope_scaling spelling in the actual M4 checkpoints.
        config_file = path / "config.json"
        saved = json.loads(config_file.read_text())
        saved["rope_scaling"] = {"type": "linear", "factor": 4.0}
        config_file.write_text(json.dumps(saved))

        special = {0: "<unk>", 32013: "<|begin▁of▁sentence|>", 32014: "<|end▁of▁sentence|>", 32021: "<|EOT|>"}
        words = {1: "def", 2: "inc(x):", 3: "return"}
        vocab = {special.get(i, words.get(i, f"unused_{i}")): i for i in range(config.vocab_size)}
        backend = Tokenizer(models.WordLevel(vocab, unk_token=special[0]))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        backend.post_processor = processors.TemplateProcessing(single=f"{special[32013]} $A",
                                                                special_tokens=[(special[32013], 32013)])
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token=special[0],
                                            bos_token=special[32013], pad_token=special[32014], eos_token=special[32021],
                                            chat_template="{{ 'chat: ' + messages[0]['content'] }}")
        tokenizer.save_pretrained(path)
        return model

    def test_m4_loads_both_deepseek_checkpoints_and_tokenizers(self):
        from model.llama import LlamaForCausalLM
        from .modeling import load_model, load_tokenizer, model_config, validate_model_context

        with tempfile.TemporaryDirectory() as directory:
            signatures = []
            for size, output in (("6.7b", 32021), ("1.3b", 3)):
                with self.subTest(size=size):
                    path = Path(directory) / f"deepseek-coder-{size}-instruct"
                    reference = self._save_deepseek_fixture(path, output)
                    config = model_config(path)
                    self.assertEqual(config.model_type, "llama")
                    with self.assertRaisesRegex(ValueError, "max_position_embeddings"):
                        validate_model_context(config, 16385)
                    loaded = load_model(path, config, "cpu", torch.float32)
                    self.assertIs(type(loaded), LlamaForCausalLM)
                    torch.testing.assert_close(loaded.state_dict(), reference.state_dict())
                    self.assertEqual(loaded.model.rotary_emb.rope_type, "linear")
                    torch.testing.assert_close(loaded.model.rotary_emb.inv_freq, reference.model.rotary_emb.inv_freq)
                    tokenizer, signature = load_tokenizer(path, path, config)
                    self.assertEqual(signature["eos"]["effective"], [32021])
                    self.assertEqual(tokenizer.eos_token, "<|EOT|>")
                    self.assertEqual(tokenizer.encode("def inc(x):\n"), [32013, 1, 2])
                    self.assertTrue(tokenizer.chat_template)
                    signatures.append(signature)
            compare_token_signatures(*signatures)

    def test_m4_single_chain_prefills_verifies_and_releases(self):
        from grpc.aio import Metadata

        from campaign import configuration
        from client_host import _client_environment
        import client
        import server
        from specedge.client import specexec
        from specedge_grpc import specedge_pb2
        from wire_codec import specedge_pb2_grpc
        from .modeling import load_model, load_tokenizer, model_config

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target, draft = (root / f"deepseek-coder-{size}-instruct" for size in ("6.7b", "1.3b"))
            self._save_deepseek_fixture(target, 32021)
            self._save_deepseek_fixture(draft, 3)
            env = dict(TARGET_BACKEND="npu", TARGET_TP_SIZE="1", TARGET_DTYPE="bfloat16",
                       TARGET_MODEL_NODE2=str(target), TARGET_MODEL=str(target), DRAFT_MODEL=str(draft),
                       SPECEDGE_CAMPAIGN_CLIENTS="1", SPECEDGE_CAMPAIGN_WORKLOAD="m4-fixture",
                       BATCH_SIZE="1", SEED="17", GAMMA="16", TEMPERATURE="0", TOP_P="1", TOP_K="0",
                       VERIFY_METHOD="rejection", KV_RESIDENCY_BUDGET_MB="4", MAX_TOKENS="400",
                       DATASET="humaneval", SPECEDGE_MAX_CONTEXT="512")
            with patch.dict(os.environ, env):
                target_config = configuration(root, target=True)
            with patch.dict(os.environ, {**env, "GAMMA": "6"}):
                draft_config = configuration(root, target=False)

            for section, field, value, message in (
                ("base", "max_len", 418, None),
                ("base", "max_len", 417, "SPECEDGE_MAX_CONTEXT"),
                ("server", "kv_budget_bytes", 0, "positive KV budget"),
                ("client", "max_n_beams", 2, "one beam"),
                ("client", "max_branch_width", 2, "one child"),
            ):
                cfg = deepcopy(target_config)
                cfg[section][field] = value
                if message:
                    with self.assertRaisesRegex(ValueError, message):
                        validate_config(cfg)
                else:
                    self.assertEqual(validate_config(cfg)[0], OFFLOAD)

            cpu = torch.device("cpu")
            responses = Queue()
            runtime = Mock()
            source_config = SimpleNamespace(dtype=torch.bfloat16, device=cpu, temperature=0.0,
                                            max_batch_size=1, max_budget=16, max_len=512, batch_type="dynamic",
                                            dataset="humaneval", target_model=str(target), cache_prefill=False)
            requests = []

            class LocalValidateCall:
                def __init__(self, response, stats):
                    self.response = response
                    self.stats = stats

                def __await__(self):
                    return self.result().__await__()

                async def result(self):
                    return self.response

                async def trailing_metadata(self):
                    return Metadata(("specedge-io-bin", json.dumps(self.stats).encode()))

            def validate(request, metadata=()):
                request = specedge_pb2.ValidateRequest.FromString(request.SerializeToString())
                requests.append((len(request.input_ids) // 8, request.prefill, request.prefix, metadata))
                controller._inference([request])
                if not request.input_ids:
                    return LocalValidateCall(specedge_pb2.ValidateResponse(), {})
                (selection, prefill, stats), client_idx = responses.get_nowait()
                self.assertEqual(client_idx, 0)
                response = specedge_pb2.ValidateResponse(selection=selection, prefill=prefill)
                response = specedge_pb2.ValidateResponse.FromString(response.SerializeToString())
                return LocalValidateCall(response, stats)

            channel = SimpleNamespace(close=AsyncMock())
            draft_config["client"]["host"] = "unused"
            draft_env = _client_environment(draft_config, 0, "cpu", 0)
            # Use a fresh official config class so its lazy state stays test-local.
            config_type = type(client.config)("FixtureClientConfig", (), {"_initialize": client.config.__dict__["_initialize"]})

            async def decode():
                architecture = model_config(draft)
                draft_model = load_model(draft, architecture, cpu, torch.float32)
                _, signature = load_tokenizer(draft, draft, architecture)
                compare_token_signatures(handshake["token_signature"], signature)
                tokenizer = controller._tokenizer
                prompt = ADAPTERS["humaneval"].build_prompt({"prompt": "def inc(x):\n"}, tokenizer, chat=handshake["chat"])
                engine = client.CPUCompatibleSpecEdgeEngine(model=draft_model, max_len=config_type.max_len, max_n_beams=1)
                decoder = client.IntegratedSpecExecClient(engine, tokenizer, prompt, config_type.max_len,
                                                          eos_ids=signature["eos"]["effective"], wire_dtype=torch.bfloat16,
                                                          sampling=(0.0, 1.0, 0), seed=17, draft_top_k=64, verifier_budget=16)
                await decoder.generate_exact(0)
                self.assertEqual(decoder._prefix_tokens.tolist(), [[32013, 1, 2, 32021]])
                self.assertEqual((decoder.drafted_tokens, decoder.accepted_tokens, decoder.verify_steps), (6, 0, 1))
                self.assertTrue(decoder._validator.io_stall["io_stall_available"])

            with (patch.object(server.official_server, "config", source_config),
                  patch.object(server.verifier, "config", source_config),
                  patch.object(server.util, "sampler_from_logits"),
                  patch.object(client, "config", config_type),
                  patch.object(specexec, "config", config_type),
                  patch.object(specexec, "GrpcClientController", return_value=SimpleNamespace(_channel=channel)),
                  patch.object(specedge_pb2_grpc, "SpecEdgeServiceStub", return_value=SimpleNamespace(Validate=validate)),
                  patch.dict(os.environ, draft_env)):
                controller, handshake = server.init_adapted(target_config, model_config(target), [cpu], Queue(), responses,
                                                            npu_runtime=runtime)
                self.assertIsInstance(controller, server.PagedController)
                self.assertEqual(controller.slots.used_pages, 0)
                with server.npu_timing(runtime, [cpu]):
                    asyncio.run(decode())
                self.assertFalse(handshake["chat"])
            self.assertEqual(requests, [(7, True, "def inc(x):\n", ()), (0, False, "", (("specedge-stage", "release"),))])
            self.assertFalse(controller.slots.resident)
            self.assertEqual(controller.slots.used_pages, 0)
            with (root / "specedge_batches.csv").open(newline="") as stream:
                prefill, verify = list(csv.DictReader(stream))
            self.assertEqual([(row["stage"], row["batch_tokens"]) for row in (prefill, verify)],
                             [("prefill", "2"), ("verify", "7")])
            channel.close.assert_awaited_once()

    def test_paged_worker_splits_a_ready_batch_and_rejects_only_an_oversized_chain(self):
        from server import PagedController

        controller = object.__new__(PagedController)
        controller.slots = Mock(capacity=3, page_count=lambda length: (length + 3) // 4)
        controller.generators = {}
        controller._read_chain = lambda request: (0, request.width)
        controller._verify_group = Mock(return_value=(1.0, []))
        controller._resp_queue = Queue()
        requests = [SimpleNamespace(client_idx=i, req_idx=i, input_ids=b"chain", width=width)
                    for i, width in enumerate((8, 5, 16, 4))]
        self.assertEqual(controller._inference(requests), (2.0, []))
        groups = [[request.client_idx for request, _ in call.args[0]] for call in controller._verify_group.call_args_list]
        self.assertEqual(groups, [[0], [1, 3]])
        (_, _, status), client = controller._resp_queue.get_nowait()
        self.assertEqual((status["status"], client), ("RESOURCE_EXHAUSTED", 2))

    @torch.inference_mode()
    def test_paged_logits_match_dense_for_mixed_widths_after_eviction_and_restore(self):
        from model.llama import LlamaForCausalLM
        from transformers import LlamaConfig
        from npu_adapter import EagerBatchEngine
        from offload import empty_stats
        from paged_cache import PagedBatchEngine, PagedKVStore

        config = LlamaConfig(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2)
        model = LlamaForCausalLM(config).eval()
        devices = (torch.device("cpu"),)
        block_tokens = 4
        page_bytes = cache_bytes(config, block_tokens, 4)
        stats = {idx: empty_stats() for idx in range(3)}
        cache = PagedKVStore(config, devices, torch.float32, block_tokens, 6 * page_bytes)
        engine = PagedBatchEngine(model, devices, block_tokens)
        dense = EagerBatchEngine(model, max_len=16, max_batch_size=1, max_n_beams=1)

        def reference(tokens):
            length = len(tokens)
            positions = torch.arange(length)
            mask = (positions[:, None] >= torch.arange(16)).float()[None, None]
            with dense._past_key_values.prefill_context(length, 0):
                return dense.forward(torch.tensor([tokens]), positions[None], torch.zeros_like(positions), positions, mask)[0]

        def prefill(session, tokens):
            positions = torch.arange(len(tokens))
            mask = (positions[:, None] >= positions).float()[None, None]
            engine.forward([(session, 0, len(tokens))], torch.tensor([tokens]), positions[None], mask, prefill=True)

        first = cache.create(0, 10)
        second = cache.create(1, 11)
        cache.reserve({0: 10, 1: 4}, stats)
        prefill(first, [1, 2, 3])
        prefill(second, [11])
        starts = torch.tensor([3, 1])
        steps = torch.arange(7)
        positions = starts[:, None] + steps
        mask = (torch.arange(10) <= positions[:, :, None]).float().unsqueeze(1)
        mask[1, :, 3:, 4:] = 0
        logits = engine.forward([(first, 3, 7), (second, 1, 3)],
                                torch.tensor([[4, 5, 6, 7, 8, 9, 10], [12, 13, 14, 0, 0, 0, 0]]), positions, mask)
        torch.testing.assert_close(logits[0], reference(list(range(1, 11)))[3:])
        torch.testing.assert_close(logits[1, :3], reference([11, 12, 13, 14])[1:])

        cache.commit(0, 5)
        cache.commit(1, 4)
        self.assertEqual(cache.used_pages, 3)
        cache.create(2, 12)
        cache.reserve({2: 20}, stats)
        cache.commit(2, 20)
        self.assertEqual(stats[2]["d2h_bytes"], 5 * page_bytes // block_tokens)
        self.assertEqual([page[0].shape[-2] for page in first.pages], [4, 1])
        cache.reserve({0: 7}, stats)
        self.assertEqual(stats[0]["h2d_bytes"], stats[2]["d2h_bytes"])
        positions = torch.arange(5, 7)
        mask = (torch.arange(7) <= positions[:, None]).float()[None, None]
        logits = engine.forward([(first, 5, 2)], torch.tensor([[20, 21]]), positions[None], mask)
        torch.testing.assert_close(logits[0], reference([1, 2, 3, 4, 5, 20, 21])[5:])
        self.assertFalse(cache.release(0, 99))
        self.assertTrue(cache.release(0, 10))
        self.assertEqual(cache.used_pages, 0)

    def test_npu_timer_synchronizes_and_restores_official_timer(self):
        import util
        from .npu_adapter import npu_timing

        runtime = Mock()
        original = util.Timing
        with npu_timing(runtime):
            with util.Timing(device="npu:0", mode="event") as timer:
                pass
            self.assertGreater(timer.elapsed, 0)
            with util.Timing(device="npu:0", mode="no-sync"):
                pass
        self.assertEqual(runtime.synchronize.call_count, 2)
        runtime.synchronize.assert_called_with("npu:0")
        self.assertIs(util.Timing, original)

    def test_npu_seeded_sampling_fallback_preserves_allocation_errors(self):
        from .npu_adapter import npu_sampling_device

        with patch.object(torch, "Generator", side_effect=RuntimeError("Generator unavailable")):
            self.assertEqual(npu_sampling_device("npu:0"), torch.device("cpu"))
        with patch.object(torch, "Generator", side_effect=RuntimeError("NPU out of memory")):
            with self.assertRaisesRegex(RuntimeError, "NPU out of memory"):
                npu_sampling_device("npu:0")

    @torch.inference_mode()
    def test_eager_verifier_reuses_official_qwen_forward_and_cache(self):
        from model.qwen3 import Qwen3ForCausalLM
        from transformers import Qwen3Config
        from .npu_adapter import EagerBatchEngine

        device = torch.device("cpu")
        if os.environ.get("SPECEDGE_TEST_NPU") == "1":
            from .npu_adapter import load_npu_runtime, npu_sampling_device
            load_npu_runtime()
            device = torch.device("npu:0")
            sampling_device = npu_sampling_device(device)
            generator = torch.Generator(device=sampling_device).manual_seed(12)
            probs = torch.tensor([0.0, 1.0], device=sampling_device)
            self.assertEqual(torch.multinomial(probs, 1, generator=generator).item(), 1)
        dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
        config = Qwen3Config(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                             num_attention_heads=2, num_key_value_heads=1, head_dim=16)
        reference = Qwen3ForCausalLM(config).eval()
        model = deepcopy(reference).to(device=device, dtype=dtype)
        reference_engine = EagerBatchEngine(reference, max_len=8, max_batch_size=1, max_n_beams=2)
        with patch.object(torch.cuda.graphs, "graph_pool_handle", side_effect=AssertionError("CUDA pool accessed")):
            engine = EagerBatchEngine(model, max_len=8, max_batch_size=1, max_n_beams=2)

        def verify(candidate, candidate_device, candidate_dtype):
            prefix = torch.tensor([[1, 2]], device=candidate_device)
            positions = torch.arange(2, device=candidate_device)
            mask = torch.ones((1, 1, 2, 8), dtype=candidate_dtype, device=candidate_device)
            mask[..., 2:] = 0
            mask[..., 0, 1] = 0
            candidate.prefill(prefix, positions.unsqueeze(0), 0, positions, mask)
            mask[..., 2:4] = 1
            mask[..., 0, 3] = 0
            return candidate.forward(prefix, (positions + 2).unsqueeze(0), torch.zeros_like(positions), positions + 2, mask)

        torch.testing.assert_close(verify(engine, device, dtype).cpu().float(),
                                   verify(reference_engine, torch.device("cpu"), torch.float32), rtol=0.03, atol=0.01)

    @unittest.skipUnless(sys.version_info[:2] in {(3, 10), (3, 11)}, "legacy Python only")
    def test_legacy_util_and_queue_logging(self):
        script = """
import json
import logging
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

source = Path(sys.argv[1])
sys.path[:0] = [str(source.parents[1] / 'integration'), str(source)]
from python_compat import load_official_compat

load_official_compat(source)
import log
import util

with patch.object(util.subprocess, 'run') as run, patch('builtins.input', return_value='y'), patch('builtins.print') as notice:
    run.return_value.stdout = 'first\\nsecond\\n'
    util.warn_not_commit()
    assert 'first\\n  second\\n  ' in notice.call_args.args[0]

with tempfile.TemporaryDirectory() as directory:
    path = Path(directory)
    log.configure_logging(log.get_default_log_config(path, 'compat'))
    log.get_logger().info('queued message')
    log.get_result_logger().log({'queued_result': True})
    for logger in (logging.getLogger(), logging.getLogger('custom_log_result')):
        for handler in logger.handlers:
            handler.listener._cleanup()
            for destination in handler.listener.handlers:
                destination.close()
            handler.queue.close()
            handler.queue.join_thread()
    assert 'queued message' in (path / 'compat.log').read_text()
    assert json.loads((path / 'compat.jsonl').read_text())['queued_result'] is True
"""
        result = subprocess.run([sys.executable, "-c", script, self.source], capture_output=True, text=True, timeout=45)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_official_tree_has_a_single_contiguous_path(self):
        from specedge.tree import Tree

        tree = Tree(torch.tensor([[8, 9]]), torch.device("cpu"), torch.float32, 12)
        warmups = []

        def candidates(prefill):
            warmups.append(prefill)
            parent = torch.where(tree.status[:tree.end] == tree.CANDIDATE)[0]
            tree.status[parent] = tree.PROCESSED
            return torch.tensor([[0.0, 3.0]]), parent, tree.positions[parent], tree.logprobs[parent], 0.0

        def propose(logits):
            return torch.log_softmax(logits, dim=-1).max(dim=-1)

        grow_single_chain(tree, candidates, 4, True, propose=propose)
        self.assertEqual(warmups, [True, False, False, False, False])
        self.assertEqual(tree.end - tree.prefix_len, 4)
        self.assertEqual(tree.parents[tree.prefix_len:tree.end].tolist(), [1, 2, 3, 4])
        self.assertEqual(tree.tokens[tree.prefix_len:tree.end].tolist(), [1] * 4)

    def test_campaign_single_chain_round_trip_with_mixed_depths(self):
        import asyncio
        import importlib.util

        if importlib.util.find_spec("grpc") is None:
            self.skipTest("SpecEdge gRPC dependencies required")
        from campaign import dimensions
        from client import IntegratedSpecExecClient
        from server import AdaptedController
        from specedge.tree import Tree
        from specedge_grpc import specedge_pb2
        from wire_codec import ExplicitSpecEdgeGrpcClient, SpecEdgeWireCodec

        controller = object.__new__(AdaptedController)
        controller.single_chain = True
        controller._max_budget = 16
        controller._max_len = 32
        controller._dtype = torch.bfloat16
        controller._model = SimpleNamespace(config=SimpleNamespace(vocab_size=4))
        controller.sampling_device = torch.device("cpu")
        controller.sampling = (0.0, 1.0, 0)
        controller.generators = {0: torch.Generator().manual_seed(7)}

        async def verify(request):
            # Use the pinned protobuf types across the client/target boundary.
            request = specedge_pb2.ValidateRequest.FromString(request.SerializeToString())
            controller.chains = {0: controller._prepare_chain(request)}
            length = controller.chains[0][1]
            controller._input_ids = SpecEdgeWireCodec.decode(request.input_ids, device="cpu", dtype=torch.long, shape=(1, 17))
            self.assertEqual(length, depth)
            logits = torch.zeros(1, 17, 4)
            logits[..., 1] = 1
            logits[:, length, 2] = 2
            # Reject at row one even when the correction equals the proposal.
            # Subsequent proposals must not enter the committed prefix.
            if force_rejection:
                with patch("src.speculative_sampling._random_uniform", side_effect=[torch.tensor(0.0), torch.tensor(1.0)]):
                    selection = controller.sample(logits, 0.0)
            else:
                selection = controller.sample(logits, 0.0)
            response = specedge_pb2.ValidateResponse(selection=SpecEdgeWireCodec.encode(selection[0]), prefill=1)
            return specedge_pb2.ValidateResponse.FromString(response.SerializeToString())

        cases = [("rejection", depth, False) for depth in (4, 6, 8, 12, 16)]
        cases.extend([("rejection", 4, True), ("greedy", 12, False)])
        for method, depth, force_rejection in cases:
            with self.subTest(method=method, depth=depth):
                controller.verify_method = method
                with patch("wire_codec.specedge_pb2_grpc.SpecEdgeServiceStub", return_value=SimpleNamespace(Validate=verify)):
                    validator = ExplicitSpecEdgeGrpcClient("unused", torch.device("cpu"), channel=object(),
                                                          single_chain=True, draft_top_k=2)
                decode = object.__new__(IntegratedSpecExecClient)
                tree = decode._tree = Tree(torch.tensor([[3, 3]]), torch.device("cpu"), torch.float32, 32)
                decode._engine = SimpleNamespace(gather=torch.testing.assert_close)
                decode._validator = validator
                decode._device = torch.device("cpu")
                decode._target_time_mode = "no-sync"
                decode._client_idx = 0
                decode._prompt = "prompt"
                with patch.dict(os.environ, {"GAMMA": str(depth)}):
                    shape = dimensions()
                self.assertEqual((shape["max_n_beams"], shape["max_branch_width"], shape["max_budget"],
                                  shape["proactive"]["type"]), (1, 1, depth, "disabled"))
                decode._max_beam_len = shape["max_beam_len"]
                decode._single_chain = True
                decode._verify_method = method
                decode._sampling_device = torch.device("cpu")
                decode.sampling = (0.0, 1.0, 0)
                decode.random = torch.Generator().manual_seed(7)

                def candidates(_prefill):
                    parent = torch.where(tree.status[:tree.end] == tree.CANDIDATE)[0]
                    tree.status[parent] = tree.PROCESSED
                    return torch.tensor([[0.0, 1.0, 0.0, 0.0]]), parent, tree.positions[parent], tree.logprobs[parent], 0.0

                decode._process_candidates = candidates
                decode._grow_tree(prefill=True)
                self.assertEqual(tree.end - tree.prefix_len, depth)
                tokens, _ = asyncio.run(decode._validate_single_chain(0, True, depth))
                expected = [1, 1] if force_rejection else [1] * depth + [2]
                self.assertEqual(tokens.tolist(), [expected])
                self.assertEqual(tree.prefix_len, len(expected) + 2)
                self.assertEqual(tree.status[tree.end - 1], tree.CANDIDATE)

    def _exercise_tp(self, devices, dtype, *, architecture="qwen3"):
        from paged_cache import PagedBatchEngine, PagedKVStore
        from offload import empty_stats
        from model.llama import LlamaForCausalLM
        from model.qwen3 import Qwen3ForCausalLM
        from model.cache import KVCache
        from transformers import LlamaConfig, Qwen3Config

        def invert_mask(mask):
            return mask.eq(0).to(mask.dtype) * torch.finfo(mask.dtype).min

        torch.manual_seed(8)
        config_type, model_type = (Qwen3Config, Qwen3ForCausalLM) if architecture == "qwen3" else (LlamaConfig, LlamaForCausalLM)
        config = config_type(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=4, attention_bias=True)
        full = model_type(config).to(devices[0], dtype=dtype).eval()
        parallel = shard_model(deepcopy(full).cpu(), devices)
        engine = TPBatchEngine(parallel, 10, 2, 3, devices, invert_mask=invert_mask)
        reference_kv = KVCache(config, 3, 10, devices[0], dtype, 2)
        estimates = parameter_bytes(full, torch.empty((), dtype=dtype).element_size(), 2)
        self.assertLess(estimates[1], estimates[0])
        self.assertEqual(engine._past_key_values.shards[1].k_cache.size(2), 1)
        self.assertEqual(sum(cache.k_cache.numel() * cache.k_cache.element_size() * 2 for cache in engine._past_key_values.shards), 2 * cache_bytes(config, 10, torch.empty((), dtype=dtype).element_size()))
        for slot in range(2):
            prefill = dict(input_ids=torch.tensor([[1, 2]], device=devices[0]),
                           position_ids=torch.arange(2, device=devices[0]).unsqueeze(0),
                           cache_seq_indices=torch.arange(2, device=devices[0]),
                           attention_mask=torch.nn.functional.pad(torch.ones((1, 1, 2, 2), device=devices[0], dtype=dtype).tril(), (0, 8)))
            engine.prefill(slot, **prefill)
            with reference_kv.prefill_context(2, slot):
                full(**{**prefill, "attention_mask": invert_mask(prefill["attention_mask"])},
                     cache_batch_indices=torch.zeros(2, device=devices[0], dtype=torch.long), past_key_values=reference_kv)
        kwargs = dict(input_ids=torch.tensor([[3, 4, 5], [6, 7, 8]], device=devices[0]),
                      position_ids=torch.arange(2, 5, device=devices[0]).expand(2, -1),
                      cache_batch_indices=torch.arange(2, device=devices[0]).repeat_interleave(3),
                      cache_seq_indices=torch.arange(2, 5, device=devices[0]).repeat(2),
                      attention_mask=torch.nn.functional.pad(torch.ones((2, 1, 3, 5), device=devices[0], dtype=dtype).tril(diagonal=2), (0, 5)))
        expected = full(**{**kwargs, "attention_mask": invert_mask(kwargs["attention_mask"])}, past_key_values=reference_kv)[0]
        actual = engine.forward(**kwargs)
        torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.02)
        torch.testing.assert_close(actual.argmax(-1), expected.argmax(-1))
        page_bytes = cache_bytes(config, 4, dtype.itemsize)
        paged = PagedKVStore(config, devices, dtype, block_tokens=4, budget_bytes=4 * page_bytes)
        paged_engine = PagedBatchEngine(parallel, devices, block_tokens=4)
        sessions = [paged.create(slot, slot) for slot in range(2)]
        paged.reserve({0: 5, 1: 5}, {slot: empty_stats() for slot in range(2)})
        for session in sessions:
            paged_engine.forward([(session, 0, 2)], prefill["input_ids"], prefill["position_ids"],
                                 prefill["attention_mask"][..., :2], prefill=True)
        paged_logits = paged_engine.forward([(session, 2, 3) for session in sessions], kwargs["input_ids"],
                                            kwargs["position_ids"], kwargs["attention_mask"][..., :5])
        torch.testing.assert_close(paged_logits, expected, atol=0.002, rtol=0.02)
        indices = torch.tensor([0, 2, 4], device=devices[0])
        destinations = torch.arange(3, device=devices[0])
        reference_kv.gather(1, indices, destinations)
        engine.gather(1, indices, destinations)
        session = ShardedCache(config, 10, 3, 2, devices, dtype)
        session.k_cache[:, 0, ...].copy_(engine._past_key_values.k_cache[:, 1, ...])
        session.v_cache[:, 0, ...].copy_(engine._past_key_values.v_cache[:, 1, ...])
        for name in ("k_cache", "v_cache"):
            combined = torch.cat([getattr(cache, name)[:, 0].to(devices[0]) for cache in session.shards], dim=1)
            torch.testing.assert_close(combined, getattr(reference_kv, name)[:, 1], atol=0.002, rtol=0.02)

    @torch.inference_mode()
    def test_shards_match_official_prefill_forward_gather_and_session_copy_on_cpu(self):
        for architecture in ("qwen3", "llama"):
            with self.subTest(architecture=architecture):
                self._exercise_tp([torch.device("cpu"), torch.device("cpu")], torch.float32, architecture=architecture)

    @unittest.skipUnless(os.environ.get("SPECEDGE_TEST_CUDA") == "1", "enable explicit two-GPU smoke")
    @torch.inference_mode()
    def test_two_cuda_cards(self):
        if torch.cuda.device_count() < 2:
            self.skipTest("two visible CUDA GPUs required")
        self._exercise_tp([torch.device("cuda:0"), torch.device("cuda:1")], torch.bfloat16)

    @unittest.skipUnless(os.environ.get("SPECEDGE_TEST_NPU_TP") == "1", "requires two NPUs")
    @torch.inference_mode()
    def test_two_npu_cards(self):
        from .npu_adapter import check_npu_peer_copy, load_npu_runtime

        runtime = load_npu_runtime()
        self.assertGreaterEqual(runtime.device_count(), 2)
        devices = [torch.device("npu:0"), torch.device("npu:1")]
        runtime.set_device(devices[0])
        check_npu_peer_copy(devices, torch.bfloat16)
        self._exercise_tp(devices, torch.bfloat16)

    @unittest.skipUnless(os.environ.get("SPECEDGE_TEST_CUDA") == "1", "enable CUDA smoke")
    @torch.inference_mode()
    def test_cuda_math_with_one_card(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        self._exercise_tp([torch.device("cuda:0")] * 2, torch.bfloat16)

    def test_tp_rejects_nondivisible_heads(self):
        config = SimpleNamespace(model_type="qwen3", num_attention_heads=4, num_key_value_heads=3, intermediate_size=16)
        with self.assertRaisesRegex(ValueError, "divide"):
            check_tp(config, 2)
