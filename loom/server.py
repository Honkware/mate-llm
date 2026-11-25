"""Stdlib OpenAI-compatible HTTP server and interactive chat engine for loom."""
from __future__ import annotations

from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
import sys
import threading
import time
from typing import Any, Iterator
from urllib.parse import urlsplit
import uuid

import torch

from .hf_cache import (
    IsoQuantHFCache,
    _cache_kwarg_name,
    _infer_model_device,
    enable_fast_e8_attention,
)


@dataclass(slots=True)
class StreamChunk:
    text: str
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tok_per_sec: float = 0.0
    kv_compression_ratio: float = 0.0


def _sample_next_token(logits: torch.Tensor, temperature: float, top_p: float) -> int:
    vec = logits.detach().to(dtype=torch.float32)
    if temperature <= 0.0:
        return int(torch.argmax(vec).item())

    scaled = vec / float(temperature)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        keep = (cumprobs - probs) < top_p
        keep[0] = True
        filtered = torch.where(keep, probs, torch.zeros_like(probs))
        filtered = filtered / filtered.sum().clamp_min(1e-12)
        pick = int(torch.multinomial(filtered, 1).item())
        return int(sorted_idx[pick].item())

    probs = torch.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, 1).item())


def _is_eos(token_id: int, eos_token_id: Any) -> bool:
    if eos_token_id is None:
        return False
    if isinstance(eos_token_id, (list, tuple, set)):
        return token_id in eos_token_id
    return token_id == int(eos_token_id)


def _extract_past_kv(output: Any) -> Any:
    if hasattr(output, "cache") and output.cache is not None:
        return output.cache
    if hasattr(output, "past_key_values") and output.past_key_values is not None:
        return output.past_key_values
    return None


def _forward_step(model: Any, input_ids: torch.Tensor, kv_cache: Any) -> Any:
    target = model.forward if hasattr(model, "forward") else model
    try:
        sig = inspect.signature(target)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params = {}
        has_var_kw = True

    kwargs: dict[str, Any] = {}
    if has_var_kw or "use_cache" in params:
        kwargs["use_cache"] = True
    if kv_cache is not None:
        cache_key = _cache_kwarg_name(target, model)
        if has_var_kw or cache_key in params:
            kwargs[cache_key] = kv_cache
        elif "past_key_values" in params:
            kwargs["past_key_values"] = kv_cache
        elif "cache" in params:
            kwargs["cache"] = kv_cache

    return model(input_ids=input_ids, **kwargs) if (has_var_kw or "input_ids" in params) else model(input_ids, **kwargs)


def _format_chat_fallback(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user"))
        content = str(msg.get("content", ""))
        parts.append(f"{role}: {content}")
    parts.append("assistant:")
    return "\n".join(parts)


class LoomEngine:
    """Thread-safe local inference wrapper with optional 3-bit IsoQuant KV caching."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        model_name: str,
        use_isoquant_kv: bool = True,
        max_seq_len: int = 4096,
        kv_backend: str = "isoquant",
        e8_rate: str = "3.375",
        speculative: str | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.use_isoquant_kv = use_isoquant_kv
        self.max_seq_len = max_seq_len
        self.kv_backend = kv_backend
        self.e8_rate = e8_rate
        self.speculative = speculative
        self._zero_copy_e8 = bool(
            use_isoquant_kv and kv_backend == "e8" and enable_fast_e8_attention(model)
        )
        self._lock = threading.Lock()
        self._created = int(time.time())

    def _make_kv_cache(self) -> IsoQuantHFCache | None:
        if not self.use_isoquant_kv:
            return None
        return IsoQuantHFCache(
            max_seq_len=self.max_seq_len,
            backend=self.kv_backend,
            e8_rate=self.e8_rate,
            zero_copy_decode=self._zero_copy_e8,
        )

    def format_chat(self, messages: list[dict[str, Any]]) -> str:
        apply_fn = getattr(self.tokenizer, "apply_chat_template", None)
        if callable(apply_fn):
            try:
                rendered = apply_fn(messages, tokenize=False, add_generation_prompt=True)
                if isinstance(rendered, str):
                    return rendered
            except (ValueError, NotImplementedError, AttributeError, TypeError):
                pass
        return _format_chat_fallback(messages)

    def _stream_via_generate_fallback(
        self,
        input_ids: torch.Tensor,
        max_tokens: int,
        temperature: float,
        top_p: float,
        stop_seqs: list[str],
    ) -> Iterator[StreamChunk]:
        prompt_tokens = int(input_ids.shape[1])
        kv_cache = self._make_kv_cache()
        gen_kwargs: dict[str, Any] = {"max_new_tokens": max_tokens, "use_cache": True}
        if temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            if 0.0 < top_p < 1.0:
                gen_kwargs["top_p"] = top_p
        else:
            gen_kwargs["do_sample"] = False
        if kv_cache is not None:
            gen_kwargs[_cache_kwarg_name(self.model.generate, self.model)] = kv_cache

        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = self.model.generate(input_ids, **gen_kwargs)
        elapsed = max(1e-9, time.perf_counter() - t0)

        new_ids = out_ids[0, prompt_tokens:].tolist()
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        finish_reason = "length"
        if new_ids and _is_eos(int(new_ids[-1]), eos_id):
            new_ids = new_ids[:-1]
            finish_reason = "stop"
        elif len(new_ids) < max_tokens:
            finish_reason = "stop"

        emitted = ""
        kept_ids: list[int] = []
        for tid in new_ids:
            kept_ids.append(int(tid))
            full_text = self.tokenizer.decode(kept_ids, skip_special_tokens=True)
            hit = [full_text.find(s) for s in stop_seqs if s in full_text]
            if hit:
                clipped = full_text[: min(hit)]
                delta = clipped[len(emitted) :]
                if delta:
                    yield StreamChunk(text=delta)
                emitted = clipped
                finish_reason = "stop"
                break
            delta = full_text[len(emitted) :]
            if delta:
                yield StreamChunk(text=delta)
                emitted = full_text

        n_comp = len(kept_ids)
        kv_ratio = kv_cache.memory_stats()["compression_ratio"] if kv_cache is not None else 1.0
        yield StreamChunk(
            text="",
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=n_comp,
            tok_per_sec=n_comp / elapsed,
            kv_compression_ratio=kv_ratio,
        )

    def stream_generate(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | str | None = None,
    ) -> Iterator[StreamChunk]:
        if isinstance(stop, str):
            stop_seqs = [stop] if stop else []
        elif stop:
            stop_seqs = [s for s in stop if s]
        else:
            stop_seqs = []

        device = _infer_model_device(self.model)
        encoded = self.tokenizer(prompt, return_tensors="pt")
        input_ids = encoded["input_ids"].to(device)
        prompt_tokens = int(input_ids.shape[1])

        if max_tokens <= 0:
            yield StreamChunk(
                text="",
                finish_reason="length",
                prompt_tokens=prompt_tokens,
                completion_tokens=0,
                tok_per_sec=0.0,
                kv_compression_ratio=0.0,
            )
            return

        if self.speculative is not None and callable(self.model):
            from .speculative import SpeculativeConfig, SpeculativeDecoder

            decoder = getattr(self, "_spec_decoder", None)
            if decoder is None or decoder.config.mode != self.speculative:
                decoder = SpeculativeDecoder.from_engine(
                    self, config=SpeculativeConfig(mode=self.speculative)
                )
                self._spec_decoder = decoder
            with self._lock:
                for chunk in decoder.stream_generate(
                    prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop=stop,
                ):
                    yield StreamChunk(
                        text=chunk.text,
                        finish_reason=chunk.finish_reason,
                        prompt_tokens=chunk.prompt_tokens,
                        completion_tokens=chunk.completion_tokens,
                        tok_per_sec=chunk.tok_per_sec,
                        kv_compression_ratio=chunk.kv_compression_ratio,
                    )
            return

        with self._lock:
            if not callable(self.model):
                yield from self._stream_via_generate_fallback(
                    input_ids, max_tokens, temperature, top_p, stop_seqs
                )
                return

            kv_cache = self._make_kv_cache()
            eos_id = getattr(self.tokenizer, "eos_token_id", None)
            holdback = max((len(s) - 1 for s in stop_seqs), default=0)

            t0 = time.perf_counter()
            with torch.no_grad():
                out = _forward_step(self.model, input_ids, kv_cache)

            if not hasattr(out, "logits"):
                yield from self._stream_via_generate_fallback(
                    input_ids, max_tokens, temperature, top_p, stop_seqs
                )
                return

            past_kv = kv_cache if kv_cache is not None else _extract_past_kv(out)
            generated_ids: list[int] = []
            emitted_text = ""
            full_text = ""
            finish_reason = "length"
            cur_ids = input_ids

            for step in range(max_tokens):
                next_id = _sample_next_token(out.logits[0, -1, :], temperature, top_p)
                if _is_eos(next_id, eos_id):
                    finish_reason = "stop"
                    break

                generated_ids.append(next_id)
                full_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)

                if stop_seqs:
                    hits = [full_text.find(s) for s in stop_seqs if s in full_text]
                    if hits:
                        clipped = full_text[: min(hits)]
                        delta = clipped[len(emitted_text) :]
                        if delta:
                            yield StreamChunk(text=delta)
                        emitted_text = clipped
                        finish_reason = "stop"
                        break
                    safe_end = max(len(emitted_text), len(full_text) - holdback)
                    delta = full_text[len(emitted_text) : safe_end]
                    if delta:
                        yield StreamChunk(text=delta)
                        emitted_text = full_text[:safe_end]
                else:
                    delta = full_text[len(emitted_text) :]
                    if delta:
                        yield StreamChunk(text=delta)
                        emitted_text = full_text

                if step + 1 >= max_tokens:
                    break

                next_tok = torch.tensor([[next_id]], dtype=torch.long, device=device)
                with torch.no_grad():
                    if past_kv is not None:
                        out = _forward_step(self.model, next_tok, past_kv)
                        if kv_cache is None:
                            past_kv = _extract_past_kv(out)
                    else:
                        cur_ids = torch.cat([cur_ids, next_tok], dim=1)
                        out = _forward_step(self.model, cur_ids, None)

            if finish_reason != "stop" and len(emitted_text) < len(full_text):
                tail = full_text[len(emitted_text) :]
                if tail:
                    yield StreamChunk(text=tail)

            elapsed = max(1e-9, time.perf_counter() - t0)
            n_comp = len(generated_ids)
            kv_ratio = kv_cache.memory_stats()["compression_ratio"] if kv_cache is not None else 1.0
            yield StreamChunk(
                text="",
                finish_reason=finish_reason,
                prompt_tokens=prompt_tokens,
                completion_tokens=n_comp,
                tok_per_sec=n_comp / elapsed,
                kv_compression_ratio=kv_ratio,
            )

    def generate(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | str | None = None,
    ) -> dict[str, Any]:
        parts: list[str] = []
        last: StreamChunk | None = None
        for chunk in self.stream_generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
        ):
            if chunk.text:
                parts.append(chunk.text)
            last = chunk

        assert last is not None
        return {
            "text": "".join(parts),
            "finish_reason": last.finish_reason or "stop",
            "prompt_tokens": last.prompt_tokens,
            "completion_tokens": last.completion_tokens,
            "total_tokens": last.prompt_tokens + last.completion_tokens,
            "tok_per_sec": last.tok_per_sec,
            "kv_compression_ratio": last.kv_compression_ratio,
        }

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | str | None = None,
    ) -> Iterator[StreamChunk]:
        prompt = self.format_chat(messages)
        yield from self.stream_generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | str | None = None,
    ) -> dict[str, Any]:
        prompt = self.format_chat(messages)
        return self.generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
        )


class LoomHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        engine: LoomEngine,
        verbose: bool = False,
    ) -> None:
        self.engine = engine
        self.verbose = verbose
        super().__init__(server_address, handler_cls)


class _LoomRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: LoomHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        if self.server.verbose:
            super().log_message(format, *args)

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: int, message: str, err_type: str = "invalid_request_error") -> None:
        self._send_json(status, {"error": {"message": message, "type": err_type}})

    def _start_sse(self) -> None:
        self.send_response(200)
        self._send_cors_headers()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

    def _write_sse(self, data: str | dict[str, Any]) -> None:
        text = data if isinstance(data, str) else json.dumps(data)
        self.wfile.write(f"data: {text}\n\n".encode("utf-8"))
        self.wfile.flush()

    def _read_json_body(self) -> dict[str, Any] | None:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            self._send_error_json(400, "missing Content-Length header")
            return None
        try:
            n_bytes = int(raw_len)
        except ValueError:
            self._send_error_json(400, "invalid Content-Length header")
            return None
        raw = self.rfile.read(max(0, n_bytes))
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_error_json(400, f"invalid JSON body: {exc}")
            return None
        if not isinstance(obj, dict):
            self._send_error_json(400, "JSON body must be an object")
            return None
        return obj

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        engine = self.server.engine
        if path == "/health":
            self._send_json(200, {"status": "ok", "model": engine.model_name, "backend": "loom"})
            return
        if path == "/v1/models":
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": engine.model_name,
                            "object": "model",
                            "created": engine._created,
                            "owned_by": "loom",
                        }
                    ],
                },
            )
            return
        self._send_error_json(404, f"unknown route: {path}")

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path == "/v1/completions":
            self._handle_completions()
            return
        if path == "/v1/chat/completions":
            self._handle_chat_completions()
            return
        self._send_error_json(404, f"unknown route: {path}")

    def _handle_completions(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        raw_prompt = body.get("prompt")
        if isinstance(raw_prompt, list):
            prompt = "".join(str(p) for p in raw_prompt)
        elif isinstance(raw_prompt, str):
            prompt = raw_prompt
        else:
            self._send_error_json(400, "field 'prompt' must be a string or list of strings")
            return

        engine = self.server.engine
        model_id = str(body.get("model") or engine.model_name)
        max_tokens = int(body.get("max_tokens", 128))
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 1.0))
        stop = body.get("stop")
        stream = bool(body.get("stream", False))

        req_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if not stream:
            res = engine.generate(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop,
            )
            self._send_json(
                200,
                {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "text": res["text"],
                            "logprobs": None,
                            "finish_reason": res["finish_reason"],
                        }
                    ],
                    "usage": {
                        "prompt_tokens": res["prompt_tokens"],
                        "completion_tokens": res["completion_tokens"],
                        "total_tokens": res["total_tokens"],
                    },
                    "loom_stats": {
                        "tok_per_sec": round(res["tok_per_sec"], 3),
                        "kv_compression_ratio": round(res["kv_compression_ratio"], 3),
                    },
                },
            )
            return

        self._start_sse()
        try:
            for chunk in engine.stream_generate(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop,
            ):
                if chunk.finish_reason is None:
                    self._write_sse(
                        {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "text": chunk.text,
                                    "logprobs": None,
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
                else:
                    self._write_sse(
                        {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "text": "",
                                    "logprobs": None,
                                    "finish_reason": chunk.finish_reason,
                                }
                            ],
                            "usage": {
                                "prompt_tokens": chunk.prompt_tokens,
                                "completion_tokens": chunk.completion_tokens,
                                "total_tokens": chunk.prompt_tokens + chunk.completion_tokens,
                            },
                            "loom_stats": {
                                "tok_per_sec": round(chunk.tok_per_sec, 3),
                                "kv_compression_ratio": round(chunk.kv_compression_ratio, 3),
                            },
                        }
                    )
            self._write_sse("[DONE]")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _handle_chat_completions(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            self._send_error_json(400, "field 'messages' must be a non-empty list")
            return

        engine = self.server.engine
        model_id = str(body.get("model") or engine.model_name)
        max_tokens = int(body.get("max_tokens", 128))
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 1.0))
        stop = body.get("stop")
        stream = bool(body.get("stream", False))

        req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if not stream:
            res = engine.chat(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop,
            )
            self._send_json(
                200,
                {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": res["text"]},
                            "finish_reason": res["finish_reason"],
                        }
                    ],
                    "usage": {
                        "prompt_tokens": res["prompt_tokens"],
                        "completion_tokens": res["completion_tokens"],
                        "total_tokens": res["total_tokens"],
                    },
                    "loom_stats": {
                        "tok_per_sec": round(res["tok_per_sec"], 3),
                        "kv_compression_ratio": round(res["kv_compression_ratio"], 3),
                    },
                },
            )
            return

        self._start_sse()
        sent_role = False
        try:
            for chunk in engine.stream_chat(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop,
            ):
                if chunk.finish_reason is None:
                    delta: dict[str, str] = {"content": chunk.text}
                    if not sent_role:
                        delta["role"] = "assistant"
                        sent_role = True
                    self._write_sse(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                    )
                else:
                    if not sent_role:
                        self._write_sse(
                            {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [
                                    {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
                                ],
                            }
                        )
                        sent_role = True
                    self._write_sse(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": chunk.finish_reason}],
                            "usage": {
                                "prompt_tokens": chunk.prompt_tokens,
                                "completion_tokens": chunk.completion_tokens,
                                "total_tokens": chunk.prompt_tokens + chunk.completion_tokens,
                            },
                            "loom_stats": {
                                "tok_per_sec": round(chunk.tok_per_sec, 3),
                                "kv_compression_ratio": round(chunk.kv_compression_ratio, 3),
                            },
                        }
                    )
            self._write_sse("[DONE]")
        except (BrokenPipeError, ConnectionResetError):
            pass


def create_server(
    engine: LoomEngine,
    host: str = "127.0.0.1",
    port: int = 8000,
    verbose: bool = False,
) -> LoomHTTPServer:
    """Create a ThreadingHTTPServer serving OpenAI-compatible endpoints for engine."""
    return LoomHTTPServer((host, port), _LoomRequestHandler, engine=engine, verbose=verbose)


def _resolve_dtype(dtype: str, device: torch.device) -> torch.dtype:
    if dtype == "auto":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    mapping = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
    }
    if dtype.lower() not in mapping:
        raise ValueError(f"unsupported dtype {dtype!r}; expected auto, fp32, fp16, or bf16")
    return mapping[dtype.lower()]


def _load_model_and_tokenizer(
    model_id_or_path: str,
    quantize_bits: int | None = None,
    checkpoint: str | None = None,
    device: str | None = None,
    dtype: str = "auto",
) -> tuple[Any, Any]:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "transformers is required to load Hugging Face models (install loom-quant[hf])"
        ) from exc

    target_dev = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = _resolve_dtype(dtype, target_dev)
    tokenizer = AutoTokenizer.from_pretrained(model_id_or_path)
    model = AutoModelForCausalLM.from_pretrained(model_id_or_path, dtype=torch_dtype)
    if checkpoint is not None:
        from .hf import _set_submodule
        from .linear import TrellisLinear
        from .quantize import load_checkpoint

        qms, extra, _ = load_checkpoint(checkpoint)
        for name, qm in qms.items():
            bias = extra.get(f"{name}.bias")
            _set_submodule(model, name, TrellisLinear(qm, bias=bias))
    elif quantize_bits is not None:
        from .hf import quantize_model
        from .moe import RoleQuantPolicy

        quantize_model(model, policy=RoleQuantPolicy(dense_bits=quantize_bits), mode="mse")
    model.to(target_dev)
    model.eval()
    return model, tokenizer


def serve_model(
    model_id_or_path: str,
    host: str = "127.0.0.1",
    port: int = 8000,
    use_isoquant_kv: bool = True,
    max_seq_len: int = 4096,
    quantize_bits: int | None = None,
    checkpoint: str | None = None,
    device: str | None = None,
    dtype: str = "auto",
    verbose: bool = True,
    kv_backend: str = "isoquant",
    e8_rate: str = "3.375",
) -> None:
    """Load a Hugging Face model (or loom checkpoint) and serve OpenAI-compatible HTTP endpoints."""
    model, tokenizer = _load_model_and_tokenizer(
        model_id_or_path,
        quantize_bits=quantize_bits,
        checkpoint=checkpoint,
        device=device,
        dtype=dtype,
    )
    engine = LoomEngine(
        model=model,
        tokenizer=tokenizer,
        model_name=model_id_or_path,
        use_isoquant_kv=use_isoquant_kv,
        max_seq_len=max_seq_len,
        kv_backend=kv_backend,
        e8_rate=e8_rate,
    )
    server = create_server(engine, host=host, port=port, verbose=verbose)
    bound_host, bound_port = server.server_address[:2]
    print(
        f"serving {model_id_or_path} on http://{bound_host}:{bound_port} "
        f"(kv_cache={use_isoquant_kv}, backend={kv_backend}, max_seq_len={max_seq_len})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def run_interactive_chat(
    engine: LoomEngine,
    system_prompt: str | None = None,
    max_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.95,
) -> None:
    """Run an interactive terminal chat session against a LoomEngine."""
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    print(
        f"loom chat ({engine.model_name}, isoquant_kv={engine.use_isoquant_kv}). "
        "Type /clear to reset or /exit to quit.",
        flush=True,
    )
    while True:
        try:
            user_text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text:
            continue
        if user_text in ("/exit", "/quit"):
            break
        if user_text in ("/clear", "/reset"):
            messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
            print("history cleared", flush=True)
            continue

        messages.append({"role": "user", "content": user_text})
        reply_parts: list[str] = []
        last_chunk: StreamChunk | None = None
        for chunk in engine.stream_chat(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        ):
            if chunk.text:
                sys.stdout.write(chunk.text)
                sys.stdout.flush()
                reply_parts.append(chunk.text)
            last_chunk = chunk
        sys.stdout.write("\n")
        if last_chunk is not None:
            print(
                f"[{last_chunk.completion_tokens} tok, {last_chunk.tok_per_sec:.1f} tok/s, "
                f"kv {last_chunk.kv_compression_ratio:.2f}x]",
                flush=True,
            )
        messages.append({"role": "assistant", "content": "".join(reply_parts)})
