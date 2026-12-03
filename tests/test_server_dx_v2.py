"""Unit tests for DX v2 HTTP server, engine telemetry, samplers, agentic chat, hot swap, and REPL."""

from __future__ import annotations

import io
import json
import threading
import time
from types import SimpleNamespace
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
import torch

from mate import _sampling as sampling_mod
from mate import server as server_mod
from mate.server import (
    MateEngine,
    StreamChunk,
    _MateRequestHandler,
    create_server,
    run_interactive_chat,
)


class _WordTokenizer:
    vocab_size = 256
    eos_token_id = 0
    chat_template = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"

    def __init__(self, *, support_tools: bool = False, ignore_tools: bool = False) -> None:
        self._support_tools = support_tools
        self._ignore_tools = ignore_tools
        self._vocab: dict[str, int] = {"<eos>": 0}
        self._rev: dict[int, str] = {0: "<eos>"}

    def _tok_id(self, piece: str) -> int:
        if piece not in self._vocab:
            idx = len(self._vocab)
            self._vocab[piece] = idx
            self._rev[idx] = piece
        return self._vocab[piece]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [self._tok_id(w) for w in text.split()] if text.strip() else []

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        del return_tensors
        ids = self.encode(text) or [1]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        out: list[str] = []
        for t in token_ids:
            if skip_special_tokens and int(t) == 0:
                continue
            out.append(self._rev.get(int(t), f"tok{int(t)}"))
        return " ".join(out)

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
    ) -> str:
        del tokenize, enable_thinking, reasoning_effort
        if tools is not None and not self._support_tools and not self._ignore_tools:
            raise TypeError("apply_chat_template() got an unexpected keyword argument 'tools'")
        lines = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages]
        if tools is not None and self._support_tools and not self._ignore_tools:
            names = [t.get("function", {}).get("name", t.get("name", "")) for t in tools]
            lines.insert(0, f"NATIVE_TOOLS:{','.join(names)}")
        if add_generation_prompt:
            lines.append("assistant:")
        return "\n".join(lines)


class _DummyCausalModel:
    """Minimal causal LM returning deterministic logits."""

    def __init__(self, vocab_size: int = 256, fixed_token: int = 7) -> None:
        self.vocab_size = vocab_size
        self.fixed_token = fixed_token
        self.config = SimpleNamespace(vocab_size=vocab_size, eos_token_id=0)

    def __call__(self, input_ids: torch.Tensor, **kwargs: Any) -> Any:
        del kwargs
        bsz, seqlen = input_ids.shape
        logits = torch.full((bsz, seqlen, self.vocab_size), -10.0)
        logits[:, :, self.fixed_token] = 10.0
        return SimpleNamespace(logits=logits, past_key_values=None)


class _StubEngine:
    """Fast stub engine for HTTP endpoint tests."""

    def __init__(
        self,
        *,
        model_name: str = "stub-model",
        max_seq_len: int = 8192,
        tokenizer: Any = None,
        reply_text: str = "<think>step one two</think>final answer",
        cached_tokens: int = 16,
    ) -> None:
        self.model_name = model_name
        self.max_seq_len = max_seq_len
        self.use_isoquant_kv = True
        self.tokenizer = tokenizer or _WordTokenizer()
        self.model = SimpleNamespace(config=SimpleNamespace(vocab_size=256))
        self.scheduler = SimpleNamespace(max_batch_size=32)
        self._created = 1700000000
        self._unloaded = False
        self._last_activity = time.monotonic()
        self.reply_text = reply_text
        self.cached_tokens = cached_tokens
        self.last_prompt: str | None = None
        self.last_kwargs: dict[str, Any] = {}
        self.unload_calls = 0
        self.reload_calls: list[dict[str, Any]] = []

    def format_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> str:
        del tools, enable_thinking, reasoning_effort, chat_template_kwargs
        return "\n".join(f"{m.get('role')}: {m.get('content')}" for m in messages) + "\nassistant:"

    def generate(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        self._last_activity = time.monotonic()
        if self._unloaded:
            self.reload(self.model_name)
        self.last_prompt = prompt
        self.last_kwargs = dict(kwargs)
        return {
            "text": self.reply_text,
            "finish_reason": "stop",
            "stop_sequence": None,
            "prompt_tokens": 24,
            "completion_tokens": 8,
            "total_tokens": 32,
            "tok_per_sec": 80.0,
            "kv_compression_ratio": 4.0,
            "cached_tokens": self.cached_tokens,
            "prompt_ms": 12.5,
            "predicted_ms": 100.0,
            "reasoning_tokens": 0,
        }

    def stream_generate(self, prompt: str, **kwargs: Any):
        self._last_activity = time.monotonic()
        if self._unloaded:
            self.reload(self.model_name)
        self.last_prompt = prompt
        self.last_kwargs = dict(kwargs)
        yield StreamChunk(text=self.reply_text)
        yield StreamChunk(
            text="",
            finish_reason="stop",
            prompt_tokens=24,
            completion_tokens=8,
            tok_per_sec=80.0,
            kv_compression_ratio=4.0,
            cached_tokens=self.cached_tokens,
            prompt_ms=12.5,
            predicted_ms=100.0,
        )

    def stream_chat(self, messages: list[dict[str, Any]], **kwargs: Any):
        prompt = self.format_chat(messages)
        yield from self.stream_generate(prompt, **kwargs)

    def unload(self) -> dict[str, Any]:
        self.unload_calls += 1
        self._unloaded = True
        return {"status": "unloaded", "model": self.model_name}

    def reload(self, model_id: str | None = None, **kwargs: Any) -> dict[str, Any]:
        self.reload_calls.append({"model_id": model_id, "kwargs": kwargs})
        if model_id:
            self.model_name = model_id
        self._unloaded = False
        self._last_activity = time.monotonic()
        return {"status": "loaded", "model": self.model_name}

    def stats(self) -> dict[str, Any]:
        return {"completed_requests": 1}

    def metrics_prometheus(self) -> str:
        return "mate_up 1\n"

    def close(self) -> None:
        pass


def _start_test_server(
    engine: Any,
    *,
    api_key: str | None = None,
    idle_unload_seconds: float = 0.0,
) -> tuple[Any, str, threading.Thread]:
    srv = create_server(
        engine,
        host="127.0.0.1",
        port=0,
        verbose=False,
        api_key=api_key,
        idle_unload_seconds=idle_unload_seconds,
    )
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, f"http://127.0.0.1:{port}", thread


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = dict(headers or {})
    if data is not None:
        req_headers.setdefault("Content-Type", "application/json")
    req = Request(url, data=data, headers=req_headers, method=method)
    try:
        with urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _http_sse(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
) -> list[Any]:
    data = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", **(headers or {})}
    req = Request(url, data=data, headers=req_headers, method="POST")
    events: list[Any] = []
    with urlopen(req, timeout=5.0) as resp:
        raw = resp.read().decode("utf-8")
    for line in raw.splitlines():
        if line.startswith("data: "):
            val = line[6:].strip()
            if val == "[DONE]":
                events.append("[DONE]")
            else:
                events.append(json.loads(val))
    return events


def test_telemetry_timings_usage_details_and_stream_include_usage() -> None:
    engine = _StubEngine(cached_tokens=16, reply_text="<think>a b c</think>hello")
    srv, base, t = _start_test_server(engine)
    try:
        # Non-streaming chat completion
        st, body = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            payload={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
        )
        assert st == 200
        assert body["usage"]["prompt_tokens_details"] == {"cached_tokens": 16}
        assert body["usage"]["completion_tokens_details"]["reasoning_tokens"] == 3
        timings = body["timings"]
        assert timings["cache_n"] == 16
        assert timings["prompt_n"] == 8
        assert timings["prompt_ms"] == 12.5
        assert timings["predicted_n"] == 8
        assert timings["predicted_ms"] == 100.0
        assert timings["predicted_per_second"] == 80.0
        assert "mate_stats" in body

        # Streaming chat completion with stream_options.include_usage = True
        events = _http_sse(
            f"{base}/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 16,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        assert events[-1] == "[DONE]"
        usage_chunk = events[-2]
        assert usage_chunk["choices"] == []
        assert usage_chunk["usage"]["prompt_tokens_details"] == {"cached_tokens": 16}
        assert usage_chunk["usage"]["completion_tokens_details"]["reasoning_tokens"] == 3
        assert usage_chunk["timings"]["cache_n"] == 16

        # Non-streaming text completion
        st2, cbody = _http_json(
            f"{base}/v1/completions",
            method="POST",
            payload={"prompt": "hello", "max_tokens": 8},
        )
        assert st2 == 200
        assert cbody["usage"]["prompt_tokens_details"] == {"cached_tokens": 16}
        assert cbody["timings"]["cache_n"] == 16
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


def test_models_metadata_props_and_token_utility_endpoints() -> None:
    tok = _WordTokenizer()
    engine = _StubEngine(model_name="qwen-test", max_seq_len=16384, tokenizer=tok)
    srv, base, t = _start_test_server(engine)
    try:
        st, models = _http_json(f"{base}/v1/models")
        assert st == 200
        entry = models["data"][0]
        assert entry["max_model_len"] == 16384
        assert entry["context_length"] == 16384
        assert entry["meta"] == {"n_ctx": 16384, "n_vocab": 256}

        st, props = _http_json(f"{base}/props")
        assert st == 200
        assert props["default_generation_settings"]["n_ctx"] == 16384
        assert props["total_slots"] == 32
        assert props["model_alias"] == "qwen-test"
        assert "messages" in props["chat_template"]

        # /v1/token/encode & /tokenize
        st, enc1 = _http_json(
            f"{base}/v1/token/encode", method="POST", payload={"content": "hello world"}
        )
        assert st == 200
        assert enc1["count"] == 2
        assert len(enc1["tokens"]) == 2

        st, enc2 = _http_json(f"{base}/tokenize", method="POST", payload={"content": "hello world"})
        assert st == 200
        assert enc2["tokens"] == enc1["tokens"]

        # /v1/token/decode & /detokenize
        st, dec1 = _http_json(
            f"{base}/v1/token/decode", method="POST", payload={"tokens": enc1["tokens"]}
        )
        assert st == 200
        assert dec1["content"] == "hello world"
        assert dec1["text"] == "hello world"

        st, dec2 = _http_json(
            f"{base}/detokenize", method="POST", payload={"tokens": enc1["tokens"]}
        )
        assert st == 200
        assert dec2["content"] == "hello world"

        # /v1/apply-template
        st, tmpl = _http_json(
            f"{base}/v1/apply-template",
            method="POST",
            payload={"messages": [{"role": "developer", "content": "sys"}, {"role": "user", "content": "hi"}]},
        )
        assert st == 200
        assert "system: sys" in tmpl["prompt"]
        assert "user: hi" in tmpl["prompt"]
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


def test_api_key_auth_enforcement() -> None:
    engine = _StubEngine()
    srv, base, t = _start_test_server(engine, api_key="secret-xyz")
    try:
        # /health remains public
        st, health = _http_json(f"{base}/health")
        assert st == 200
        assert health["status"] == "ok"

        # /v1/models without key -> 401
        st, err = _http_json(f"{base}/v1/models")
        assert st == 401
        assert err["error"]["type"] == "authentication_error"

        # Wrong key -> 401
        st, _ = _http_json(f"{base}/v1/models", headers={"Authorization": "Bearer wrong"})
        assert st == 401

        # Valid Authorization: Bearer -> 200
        st, ok = _http_json(f"{base}/v1/models", headers={"Authorization": "Bearer secret-xyz"})
        assert st == 200
        assert ok["object"] == "list"

        # Valid x-api-key -> 200
        st, ok2 = _http_json(f"{base}/v1/models", headers={"x-api-key": "secret-xyz"})
        assert st == 200
        assert ok2["object"] == "list"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


def test_parse_sampling_params_extended_fields() -> None:
    errors: list[tuple[int, str]] = []
    handler = _MateRequestHandler.__new__(_MateRequestHandler)
    handler.server = SimpleNamespace(engine=SimpleNamespace(max_seq_len=4096))  # type: ignore[assignment]
    handler._send_error_json = lambda status, msg, err_type="invalid_request_error": errors.append((status, msg))  # type: ignore[method-assign]

    parsed = handler._parse_sampling_params(
        {
            "max_tokens": 64,
            "temperature": 0.7,
            "top_p": 0.9,
            "min_p": 0.05,
            "top_k": 40,
            "seed": 12345,
            "repetition_penalty": 1.15,
            "presence_penalty": 0.2,
            "frequency_penalty": 0.3,
            "dry_multiplier": 0.8,
            "dry_base": 1.75,
            "dry_allowed_length": 3,
            "dry_sequence_breakers": ["\n", ":"],
            "loop_detect": False,
            "response_format": {"type": "json_object"},
        }
    )
    assert parsed is not None
    assert not errors
    assert parsed["min_p"] == 0.05
    assert parsed["top_k"] == 40
    assert parsed["seed"] == 12345
    assert parsed["repetition_penalty"] == 1.15
    assert parsed["presence_penalty"] == 0.2
    assert parsed["frequency_penalty"] == 0.3
    assert parsed["dry_multiplier"] == 0.8
    assert parsed["dry_base"] == 1.75
    assert parsed["dry_allowed_length"] == 3
    assert parsed["dry_sequence_breakers"] == ["\n", ":"]
    assert parsed["loop_detect"] is False
    assert parsed["response_format"] == {"type": "json_object"}

    # Defaults check
    defaults = handler._parse_sampling_params({})
    assert defaults is not None
    assert defaults["loop_detect"] is True
    assert defaults["response_format"] is None
    assert defaults["min_p"] == 0.0
    assert defaults["top_k"] == 0

    # Validation failure
    bad = handler._parse_sampling_params({"min_p": 1.5})
    assert bad is None
    assert errors and errors[-1][0] == 400


def test_normalize_chat_messages_developer_and_reasoning_content() -> None:
    handler = _MateRequestHandler.__new__(_MateRequestHandler)
    handler._send_error_json = lambda *a, **kw: None  # type: ignore[method-assign]
    msgs = handler._normalize_chat_messages(
        [
            {"role": "developer", "content": "Be concise."},
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "content": "4", "reasoning_content": "2 plus 2 equals 4"},
        ]
    )
    assert msgs is not None
    assert msgs[0]["role"] == "system"
    assert msgs[0]["content"] == "Be concise."
    assert msgs[2]["reasoning_content"] == "2 plus 2 equals 4"


def test_tool_choice_none_and_native_vs_fallback_tool_templates() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ]

    # 1) Native template supports tools
    eng_native = _StubEngine(tokenizer=_WordTokenizer(support_tools=True))
    srv, base, t = _start_test_server(eng_native)
    try:
        st, _ = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            payload={"messages": [{"role": "user", "content": "weather?"}], "tools": tools},
        )
        assert st == 200
        assert eng_native.last_prompt is not None
        assert "NATIVE_TOOLS:get_weather" in eng_native.last_prompt

        # tool_choice == "none" suppresses tool injection completely
        st, _ = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            payload={
                "messages": [{"role": "user", "content": "weather?"}],
                "tools": tools,
                "tool_choice": "none",
            },
        )
        assert st == 200
        assert eng_native.last_prompt is not None
        assert "NATIVE_TOOLS" not in eng_native.last_prompt
        assert "get_weather" not in eng_native.last_prompt
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)

    # 2) Template ignores tools -> falls back to format_tools_system_prompt
    eng_fb = _StubEngine(tokenizer=_WordTokenizer(ignore_tools=True))
    srv2, base2, t2 = _start_test_server(eng_fb)
    try:
        st, _ = _http_json(
            f"{base2}/v1/chat/completions",
            method="POST",
            payload={"messages": [{"role": "user", "content": "weather?"}], "tools": tools},
        )
        assert st == 200
        assert eng_fb.last_prompt is not None
        assert "get_weather" in eng_fb.last_prompt
        assert "NATIVE_TOOLS" not in eng_fb.last_prompt
    finally:
        srv2.shutdown()
        srv2.server_close()
        t2.join(timeout=2.0)


def test_online_loop_detector_triggers_repetition_finish_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeLoopDetector:
        def __init__(self) -> None:
            self.count = 0

        def update(self, token_id: int) -> bool:
            del token_id
            self.count += 1
            return self.count >= 3

    monkeypatch.setattr(sampling_mod, "OnlineLoopDetector", _FakeLoopDetector, raising=False)
    tok = _WordTokenizer()
    model = _DummyCausalModel(vocab_size=256, fixed_token=5)
    engine = MateEngine(
        model=model,
        tokenizer=tok,
        model_name="loop-test",
        use_isoquant_kv=False,
        speculative=None,
        enable_continuous_batching=True,
    )
    try:
        res = engine.generate("hello world", max_tokens=20, temperature=0.0, loop_detect=True)
        assert res["finish_reason"] == "repetition"
        assert res["completion_tokens"] == 3
        assert res["prompt_ms"] >= 0.0
        assert res["predicted_ms"] >= 0.0
    finally:
        engine.close()


def test_model_unload_load_lifecycle_and_idle_watchdog() -> None:
    tok = _WordTokenizer()
    model1 = _DummyCausalModel(vocab_size=256, fixed_token=5)
    model2 = _DummyCausalModel(vocab_size=256, fixed_token=6)

    engine = MateEngine(
        model=model1,
        tokenizer=tok,
        model_name="model-v1",
        use_isoquant_kv=False,
        speculative=None,
    )
    srv, base, t = _start_test_server(engine)
    try:
        # Unload via HTTP
        st, ures = _http_json(f"{base}/v1/model/unload", method="POST", payload={})
        assert st == 200
        assert ures["status"] == "unloaded"
        assert engine._unloaded is True
        assert engine.model is None

        # Patch loader for /v1/model/load
        orig_loader = server_mod._load_model_and_tokenizer
        server_mod._load_model_and_tokenizer = lambda mid, **kw: (model2, tok)  # type: ignore[assignment]
        try:
            st, lres = _http_json(
                f"{base}/v1/model/load", method="POST", payload={"model": "model-v2"}
            )
            assert st == 200
            assert lres == {"status": "loaded", "model": "model-v2"}
            assert engine._unloaded is False
            assert engine.model is model2
            assert engine.model_name == "model-v2"
        finally:
            server_mod._load_model_and_tokenizer = orig_loader
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)

    # Idle watchdog test with stub engine
    stub = _StubEngine()
    srv2, base2, t2 = _start_test_server(stub, idle_unload_seconds=0.15)
    try:
        deadline = time.monotonic() + 2.0
        while not stub._unloaded and time.monotonic() < deadline:
            time.sleep(0.05)
        assert stub._unloaded is True
        assert stub.unload_calls >= 1

        # Next request transparently reloads
        st, resp = _http_json(
            f"{base2}/v1/completions",
            method="POST",
            payload={"prompt": "wake up", "max_tokens": 4},
        )
        assert st == 200
        assert stub._unloaded is False
        assert len(stub.reload_calls) >= 1
    finally:
        srv2.shutdown()
        srv2.server_close()
        t2.join(timeout=2.0)


def test_responses_route_returns_501_when_module_absent() -> None:
    engine = _StubEngine()
    srv, base, t = _start_test_server(engine)
    try:
        st, body = _http_json(
            f"{base}/v1/responses",
            method="POST",
            payload={"input": "hello"},
        )
        # Either 501 (module not yet merged) or 200 (if Agent B has merged responses_api.py)
        assert st in (200, 501)
        if st == 501:
            assert body["error"]["type"] == "not_implemented_error"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


def test_run_interactive_chat_commands_multiline_and_thinking(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    engine = _StubEngine(reply_text="<think>plan</think>answer", cached_tokens=42)
    scripted = iter(
        [
            "/help",
            "/think",
            "/effort high",
            "/temp 0.3",
            "/system You are terse.",
            '"""',
            "line one",
            'line two"""',
            "/stats",
            "/clear",
            "/nothink",
            "/exit",
        ]
    )
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(scripted))
    run_interactive_chat(engine, max_tokens=16, temperature=0.7)
    out = capsys.readouterr().out
    assert "Commands:" in out
    assert "thinking enabled" in out
    assert "reasoning_effort=high" in out
    assert "temperature=0.3" in out
    assert "system prompt updated" in out
    assert "\x1b[2m[thinking]" in out
    assert "answer" in out
    assert "[80.0 tok/s | cached: 42]" in out
    assert "turns=1" in out
    assert "history cleared" in out
    assert "thinking disabled" in out


def test_think_loop_escape_injects_close_tag_and_continues(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When OnlineLoopDetector triggers inside <think>, inject </think> and continue once."""
    resets: list[int] = []

    class _EscapeLoopDetector:
        def __init__(self) -> None:
            self.count = 0

        def reset(self) -> None:
            resets.append(self.count)
            self.count = 0

        def update(self, token_id: int) -> bool:
            del token_id
            self.count += 1
            return self.count >= 3

    monkeypatch.setattr(sampling_mod, "OnlineLoopDetector", _EscapeLoopDetector, raising=False)
    tok = _WordTokenizer()
    # Pre-register tokens so decode produces readable words
    think_tok = tok._tok_id("hmm")
    ans_tok = tok._tok_id("answer")
    close_tok = tok._tok_id("</think>")

    class _SwitchAfterCloseModel:
        def __init__(self) -> None:
            self.vocab_size = 256
            self.config = SimpleNamespace(vocab_size=256, eos_token_id=0)
            self.saw_close = False

        def __call__(self, input_ids: torch.Tensor, **kwargs: Any) -> Any:
            del kwargs
            if (input_ids == close_tok).any().item():
                self.saw_close = True
            bsz, seqlen = input_ids.shape
            logits = torch.full((bsz, seqlen, self.vocab_size), -10.0)
            logits[:, :, ans_tok if self.saw_close else think_tok] = 10.0
            return SimpleNamespace(logits=logits, past_key_values=None)

    engine = MateEngine(
        model=_SwitchAfterCloseModel(),
        tokenizer=tok,
        model_name="think-escape-test",
        use_isoquant_kv=False,
        speculative=None,
        enable_continuous_batching=True,
    )
    try:
        # Prompt ends with <think>; loop triggers on token 3 -> injects </think>, resets detector,
        # model then emits "answer", and if loop triggers a 2nd time outside <think>, stops with "repetition".
        res = engine.generate("user: solve\nassistant:\n<think>", max_tokens=10, temperature=0.0)
        assert len(resets) == 1
        assert "</think>" in res["text"]
        assert "answer" in res["text"]
        assert res["finish_reason"] == "repetition"
    finally:
        engine.close()


def test_run_interactive_chat_interrupt_resets_ansi_and_max_tokens_updates(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen_calls: list[dict[str, Any]] = []

    class _InterruptThenReplyEngine(_StubEngine):
        def __init__(self) -> None:
            super().__init__(reply_text="clean reply", cached_tokens=7)
            self.turn = 0

        def stream_chat(
            self,
            messages: list[dict[str, Any]],
            *,
            max_tokens: int = 256,
            temperature: float = 0.7,
            top_p: float = 0.95,
            **kwargs: Any,
        ):
            self.turn += 1
            seen_calls.append({"messages": [dict(m) for m in messages], "max_tokens": max_tokens})
            if self.turn == 1:
                yield SimpleNamespace(text="<think>halfway", tok_per_sec=0.0, cached_tokens=0, completion_tokens=0)
                raise KeyboardInterrupt()
            yield SimpleNamespace(text=self.reply_text, tok_per_sec=55.0, cached_tokens=7, completion_tokens=2)

    engine = _InterruptThenReplyEngine()
    scripted = iter(
        [
            "/max-tokens 64",
            "first prompt interrupted",
            "/stats",
            "second prompt succeeds",
            "/exit",
        ]
    )
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(scripted))
    run_interactive_chat(engine, max_tokens=256, temperature=0.7)
    out = capsys.readouterr().out
    assert "max_tokens=64" in out
    assert "\x1b[2m[thinking]\nhalfway\x1b[0m\n[interrupted]" in out
    assert "max_tokens=64" in out
    assert "turns=0" in out
    assert "clean reply" in out
    assert len(seen_calls) == 2
    assert seen_calls[1]["max_tokens"] == 64
    assert seen_calls[1]["messages"] == [{"role": "user", "content": "second prompt succeeds"}]
