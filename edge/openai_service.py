"""OpenAI-compatible HTTP entry point for the existing FastSD draft workers."""

import asyncio
from contextlib import asynccontextmanager
import itertools
import json
import logging
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
import time
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse


class CompletionJob:
    def __init__(self, loop, prompt_ids, max_tokens, seed):
        self.loop = loop
        self.prompt_ids = prompt_ids
        self.max_tokens = max_tokens
        self.seed = seed
        self.cancelled = Event()
        self.events = asyncio.Queue()

    def _publish(self, kind, payload):
        if not self.cancelled.is_set() and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self.events.put_nowait, (kind, payload))

    def emit(self, token_ids):
        if token_ids:
            self._publish("tokens", token_ids)

    def finish(self, text, token_ids, reason):
        self._publish("done", (text, token_ids, "length" if reason == "max_tokens" else "stop"))

    def fail(self, error):
        self._publish("error", str(error))


def build_app(runner):
    args = runner.args
    tokenizer = runner.tokenizer
    model = args.served_model_name or Path(args.target_model).name
    queue = Queue(maxsize=4 * args.num_drafts)
    sequence = itertools.count()
    ready = [Event() for _ in range(args.num_drafts)]
    stop = Event()

    def work(proc_id):
        ready[proc_id].set()
        while not stop.is_set():
            try:
                item = queue.get(timeout=0.5)
            except Empty:
                continue
            yield item

    batched_cpu = args.edge_use_cpu and args.edge_batch_size > 1
    if batched_cpu:
        from src.batched_draft import partition_proc_ids

        shards = partition_proc_ids(args.num_drafts, runner._effective_edge_batch_workers())
    else:
        shards = [[pid] for pid in range(args.num_drafts)]

    def draft_worker(worker_idx, proc_ids):
        try:
            if batched_cpu:
                runner.run_draft_engine_process(tokenizer, worker_idx, proc_ids, online_work=work)
            else:
                runner.run_draft_process_http(tokenizer, proc_ids[0], online_work=work)
        except Exception:
            logging.getLogger(__name__).exception("draft worker %d exited", worker_idx)
        finally:
            for pid in proc_ids:
                ready[pid].clear()

    @asynccontextmanager
    async def lifespan(_app):
        for idx, proc_ids in enumerate(shards):
            Thread(target=draft_worker, args=(idx, proc_ids), daemon=True, name=f"draft-{idx}").start()
        try:
            yield
        finally:
            stop.set()

    app = FastAPI(title="FastSD completions", lifespan=lifespan)

    @app.get("/health")
    async def health():
        count = sum(worker.is_set() for worker in ready)
        if count == 0:
            raise HTTPException(503, "draft workers are unavailable")
        return {"status": "ok", "ready_drafts": count}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model, "object": "model", "owned_by": "fastsd"}]}

    def parse_prompt(body, is_chat):
        if is_chat:
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages or any(
                not isinstance(message, dict) or message.get("role") not in {"system", "user", "assistant"}
                or not isinstance(message.get("content"), str) for message in messages
            ):
                raise HTTPException(400, "messages must contain roles with text content")
            try:
                return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                     enable_thinking=False, return_dict=False)
            except (ValueError, TypeError) as error:
                raise HTTPException(400, str(error)) from error
        prompt = body.get("prompt")
        if isinstance(prompt, str):
            return tokenizer.encode(prompt)
        if isinstance(prompt, list) and all(type(token) is int and 0 <= token < args.vocab_size for token in prompt):
            return prompt
        raise HTTPException(400, "prompt must be text or a list of token IDs")

    async def complete(request, *, is_chat):
        if not any(worker.is_set() for worker in ready):
            raise HTTPException(503, "draft workers are unavailable")
        try:
            body = await request.json()
        except (UnicodeError, ValueError) as error:
            raise HTTPException(400, "completion request must be valid JSON") from error
        if not isinstance(body, dict):
            raise HTTPException(400, "completion request must be a JSON object")
        stream_options = body.get("stream_options")
        if stream_options is not None and not isinstance(stream_options, dict):
            raise HTTPException(400, "stream_options must be an object")
        if body.get("model", model) != model:
            raise HTTPException(404, "requested model is unavailable")
        if body.get("n", 1) != 1 or body.get("stop") or body.get("tools") or body.get("logprobs") or body.get("echo"):
            raise HTTPException(400, "this endpoint supports a single text completion with EOS stopping")
        for key, configured in (("temperature", args.temp), ("top_p", args.top_p), ("top_k", args.top_k)):
            if body.get(key, configured) != configured:
                raise HTTPException(400, f"{key} is fixed by the target configuration")
        limit = body.get("max_completion_tokens", body.get("max_tokens", args.max_tokens))
        if type(limit) is not int or not 1 <= limit <= args.max_tokens:
            raise HTTPException(400, f"max_tokens must be between 1 and {args.max_tokens}")
        seed = body.get("seed")
        if seed is not None and (type(seed) is not int or not -(1 << 63) <= seed < (1 << 63)):
            raise HTTPException(400, "seed must be a signed 64-bit integer")
        prompt_ids = parse_prompt(body, is_chat)
        if not prompt_ids:
            raise HTTPException(400, "prompt must contain at least one token")
        context_limit = getattr(tokenizer, "model_max_length", None)
        if isinstance(context_limit, int) and len(prompt_ids) + limit > context_limit:
            raise HTTPException(400, "prompt and output budget exceed the tokenizer context length")
        key = ("chatcmpl-" if is_chat else "cmpl-") + uuid.uuid4().hex
        kind = "chat.completion" if is_chat else "text_completion"
        common = {"id": key, "model": model, "created": int(time.time())}
        job = CompletionJob(asyncio.get_running_loop(), prompt_ids, limit, seed)
        try:
            queue.put_nowait((next(sequence), {"sample_id": key, "prompt": "", "online_request": job}))
        except Full as error:
            raise HTTPException(503, "draft queue is full") from error

        def usage(token_ids):
            return {"prompt_tokens": len(prompt_ids), "completion_tokens": len(token_ids),
                    "total_tokens": len(prompt_ids) + len(token_ids)}

        def choice(text, reason=None, *, stream=False, ids=None):
            result = {"index": 0, "finish_reason": reason}
            if is_chat:
                result["delta" if stream else "message"] = ({"content": text} if stream else
                                                            {"role": "assistant", "content": text})
            else:
                result["text"] = text
            if body.get("return_token_ids"):
                result["token_ids"] = ids or []
            return result

        if not body.get("stream"):
            try:
                while True:
                    event, data = await job.events.get()
                    if event == "error":
                        raise HTTPException(500, data)
                    if event == "done":
                        text, ids, reason = data
                        return {**common, "object": kind, "choices": [choice(text, reason, ids=ids)], "usage": usage(ids)}
            finally:
                job.cancelled.set()

        def sse(choices, **extra):
            return "data: " + json.dumps({**common, "object": "chat.completion.chunk" if is_chat else kind,
                                          "choices": choices, **extra}, ensure_ascii=False) + "\n\n"

        async def stream():
            emitted = ""
            output_ids = []
            try:
                if is_chat:
                    yield sse([{"index": 0, "finish_reason": None, "delta": {"role": "assistant"}}])
                while True:
                    event, data = await job.events.get()
                    if event == "error":
                        yield sse([], error={"message": data})
                        break
                    if event == "done":
                        _, ids, reason = data
                        final_text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                        yield sse([choice(final_text[len(emitted):], reason, stream=True)])
                        if (stream_options or {}).get("include_usage"):
                            yield sse([], usage=usage(ids))
                        break
                    output_ids.extend(data)
                    text = tokenizer.decode(output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    # A byte-fallback token may end with an incomplete UTF-8 codepoint.
                    text = text.rstrip("\ufffd")
                    if text.startswith(emitted):
                        yield sse([choice(text[len(emitted):], stream=True, ids=data)])
                        emitted = text
                    elif body.get("return_token_ids"):
                        yield sse([choice("", stream=True, ids=data)])
                yield "data: [DONE]\n\n"
            finally:
                job.cancelled.set()

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.post("/v1/completions")
    async def completions(request: Request):
        return await complete(request, is_chat=False)

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        return await complete(request, is_chat=True)

    return app


def serve(runner):
    import uvicorn

    args = runner.args
    if runner.is_target_only_ar or args.specedge_comparison or args.stop_policy != "eos" or args.num_drafts < 1:
        raise ValueError("OpenAI serving requires at least one FastSD or standard SD draft worker and --stop_policy eos")
    Path(args.exp_name).mkdir(parents=True, exist_ok=True)
    uvicorn.run(build_app(runner), host=args.openai_host, port=args.openai_port, workers=1)
