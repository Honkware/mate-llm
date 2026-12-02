"""Tests for multi-model thinking tags and provider API styles (Qwen/DashScope, Gemini/Gemma, Ollama, Anthropic, OpenAI)."""
from __future__ import annotations

import json
import threading
import time
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from mate.anthropic_api import handle_anthropic_messages
from mate.server import StreamChunk, create_server
from mate.stream_parser import StreamParser, detect_prompt_thinking_state, parse_text


def _http_req(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, bytes]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = Request(url, data=data, headers=req_headers, method=method)
    try:
        with urlopen(req, timeout=5.0) as resp:
            return int(resp.status), resp.read()
    except HTTPError as exc:
        return int(exc.code), exc.read()


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    st, raw = _http_req(url, method=method, payload=payload, headers=headers)
    return st, json.loads(raw.decode("utf-8"))


class _TemplateTokenizer:
    def __init__(self, style: str = "qwen") -> None:
        self.style = style
        self.vocab_size = 32000
        self.last_enable_thinking: bool | None = None
        self.last_reasoning_effort: str | None = None
        if style == "gemma4":
            self.chat_template = "{% if enable_thinking %}<|channel>thought\n{% endif %}"
        elif style == "inkling":
            self.chat_template = "{% set effort = reasoning_effort if reasoning_effort is defined else 'medium' %}"
        else:
            self.chat_template = "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% else %}<think>\n{% endif %}"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [i + 1 for i, _ in enumerate(text.split())]

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> str:
        del tokenize, tools, kwargs
        self.last_enable_thinking = enable_thinking
        self.last_reasoning_effort = reasoning_effort
        body = "\n".join(f"{m.get('role')}:{m.get('content', '')}" for m in messages)
        if not add_generation_prompt:
            return body
        if self.style == "gemma4":
            if enable_thinking:
                return f"{body}\n<|turn>model\n<|channel>thought\n"
            return f"{body}\n<|turn>model\n"
        if self.style == "inkling":
            eff = reasoning_effort or "medium"
            return f"<|effort:{eff}|>{body}\n<think>\n" if eff != "none" else f"<|effort:none|>{body}\n"
        if enable_thinking is False:
            return f"{body}\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return f"{body}\n<|im_start|>assistant\n<think>\n"


class _StubMultiModelEngine:
    def __init__(
        self,
        *,
        model_name: str,
        style: str,
        reply_text: str,
        stream_chunks: list[str] | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_seq_len = 8192
        self._created = int(time.time())
        self.tokenizer = _TemplateTokenizer(style=style)
        self.reply_text = reply_text
        self.stream_chunks = stream_chunks or [reply_text]
        self.default_enable_thinking: bool | None = None
        self.default_reasoning_effort: str | None = None
        self.last_prompt: str | None = None
        self.last_enable_thinking: bool | None = None
        self.last_reasoning_effort: str | None = None

    def format_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> str:
        ctk = dict(chat_template_kwargs or {})
        eff_re = reasoning_effort if reasoning_effort is not None else ctk.get("reasoning_effort")
        eff_et = enable_thinking if enable_thinking is not None else ctk.get("enable_thinking")
        if eff_re == "none" and eff_et is None:
            eff_et = False
        elif eff_re in ("minimal", "low", "medium", "high", "xhigh") and eff_et is None:
            eff_et = True
        elif eff_et is False and eff_re is None:
            eff_re = "none"
        self.last_enable_thinking = eff_et
        self.last_reasoning_effort = eff_re
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=eff_et,
            reasoning_effort=eff_re,
            tools=tools,
        )

    def generate(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        self.last_prompt = prompt
        return {
            "text": self.reply_text,
            "finish_reason": "stop",
            "prompt_tokens": 12,
            "completion_tokens": 8,
            "total_tokens": 20,
            "tok_per_sec": 100.0,
            "kv_compression_ratio": 4.5,
        }

    def stream_generate(self, prompt: str, **kwargs: Any):
        del kwargs
        self.last_prompt = prompt
        for idx, piece in enumerate(self.stream_chunks):
            is_last = idx == len(self.stream_chunks) - 1
            yield StreamChunk(
                text=piece,
                finish_reason="stop" if is_last else None,
                prompt_tokens=12,
                completion_tokens=idx + 1,
                tok_per_sec=100.0,
                kv_compression_ratio=4.5,
            )

    def close(self) -> None:
        pass


def _start_server(engine: Any, api_key: str | None = None):
    srv = create_server(engine, host="127.0.0.1", port=0, verbose=False, api_key=api_key)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}", t


@pytest.mark.parametrize(
    "open_tag,close_tag",
    [
        ("<think>", "</think>"),
        ("<|channel>thought", "<channel|>"),
        ("<thought>", "</thought>"),
        ("<|thought|>", "<|/thought|>"),
        ("<|thought|>", "</|thought|>"),
        ("<thinking>", "</thinking>"),
        ("<|begin_of_thought|>", "<|end_of_thought|>"),
        ("<|channel|>analysis<|message|>", "<|end|>"),
    ],
)
def test_stream_parser_multimodel_thinking_tags_chunk_split(open_tag: str, close_tag: str) -> None:
    full = f"pre {open_tag}step one + step two{close_tag}final answer"
    parser = StreamParser()
    events = []
    # Feed 1 character at a time to verify chunk-boundary safety across all tag families.
    for ch in full:
        events.extend(parser.feed(ch))
    events.extend(parser.flush())

    text = "".join(ev.text for ev in events if ev.__class__.__name__ == "TextDelta")
    think = "".join(ev.text for ev in events if ev.__class__.__name__ == "ThinkDelta")
    assert think == "step one + step two"
    assert text == "pre final answer"

    # Also verify prompt start-in-thinking detection + close tag pairing.
    prompt = f"<|turn>model\n{open_tag}\n"
    started, matched = detect_prompt_thinking_state(prompt)
    assert started is True
    assert matched == open_tag
    res = parse_text(
        f"internal reasoning{close_tag}42",
        start_in_thinking=started,
        initial_think_tag=matched,
    )
    assert res.reasoning == "internal reasoning"
    assert res.text == "42"


def test_qwen_dashscope_compatible_and_native_api_styles() -> None:
    engine = _StubMultiModelEngine(
        model_name="Qwen/Qwen3.8-27B",
        style="qwen",
        reply_text="let me think carefully</think>42",
        stream_chunks=["let me ", "think</think>", "42"],
    )
    srv, base, t = _start_server(engine)
    try:
        # /v1/models and /compatible-mode/v1/models expose Qwen API style & thinking capability
        for path in ("/v1/models", "/compatible-mode/v1/models"):
            st, models = _http_json(f"{base}{path}")
            assert st == 200
            m = models["data"][0]
            assert m["api_style"] == "qwen"
            assert "qwen" in m["api_styles"]
            assert "dashscope" in m["api_styles"]
            assert m["capabilities"]["thinking"] is True
            assert "enable_thinking" in m["supported_parameters"]
            assert "thinking_budget" in m["supported_parameters"]

        # Compatible-mode chat completions with enable_thinking=False
        st, resp = _http_json(
            f"{base}/compatible-mode/v1/chat/completions",
            method="POST",
            payload={
                "model": "Qwen/Qwen3.8-27B",
                "messages": [{"role": "user", "content": "6*7?"}],
                "enable_thinking": False,
            },
        )
        assert st == 200
        assert engine.last_enable_thinking is False
        assert engine.last_reasoning_effort == "none"

        # OpenAI /v1/chat/completions accepts extra_body, thinking dict, think bool, reasoning dict
        st, resp = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            payload={
                "model": "Qwen/Qwen3.8-27B",
                "messages": [{"role": "user", "content": "6*7?"}],
                "extra_body": {"enable_thinking": True, "thinking_budget": 128},
            },
        )
        assert st == 200
        assert engine.last_enable_thinking is True
        assert resp["choices"][0]["message"]["reasoning_content"] == "let me think carefully"
        assert resp["choices"][0]["message"]["content"] == "42"

        # Native DashScope endpoint (non-streaming)
        st, ds = _http_json(
            f"{base}/api/v1/services/aigc/text-generation/generation",
            method="POST",
            payload={
                "model": "Qwen/Qwen3.8-27B",
                "input": {"messages": [{"role": "user", "content": "6*7?"}]},
                "parameters": {
                    "enable_thinking": True,
                    "thinking_budget": 256,
                    "result_format": "message",
                },
            },
        )
        assert st == 200
        assert engine.last_enable_thinking is True
        msg = ds["output"]["choices"][0]["message"]
        assert msg["reasoning_content"] == "let me think carefully"
        assert msg["content"] == "42"
        assert ds["usage"]["output_tokens_details"]["reasoning_tokens"] > 0

        # Native DashScope endpoint (SSE streaming with X-DashScope-SSE: enable)
        st, raw_sse = _http_req(
            f"{base}/api/v1/services/aigc/text-generation/generation",
            method="POST",
            headers={"X-DashScope-SSE": "enable"},
            payload={
                "model": "Qwen/Qwen3.8-27B",
                "input": {"messages": [{"role": "user", "content": "6*7?"}]},
                "parameters": {"enable_thinking": True, "incremental_output": True},
            },
        )
        assert st == 200
        frames = [
            json.loads(line[len("data:") :].strip())
            for line in raw_sse.decode("utf-8").splitlines()
            if line.startswith("data:")
        ]
        assert frames
        think_stream = "".join(
            f["output"]["choices"][0]["message"].get("reasoning_content", "") for f in frames
        )
        content_stream = "".join(
            f["output"]["choices"][0]["message"].get("content", "") for f in frames
        )
        assert think_stream == "let me think"
        assert content_stream == "42"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


def test_gemma4_gemini_anthropic_responses_and_ollama_styles() -> None:
    engine = _StubMultiModelEngine(
        model_name="google/gemma-4-12b-it",
        style="gemma4",
        reply_text="2+2=4\n<channel|>The answer is 4.",
        stream_chunks=["2+2=", "4\n<channel|>", "The answer is 4."],
    )
    srv, base, t = _start_server(engine)
    try:
        # /v1/models reports Gemma 4 tags & gemini native_api_style
        st, models = _http_json(f"{base}/v1/models")
        assert st == 200
        m = models["data"][0]
        assert m["api_style"] == "gemini"
        assert m["capabilities"]["thinking"] is True
        assert m["thinking_tags"] == ["<|channel>thought", "<channel|>"]

        # OpenAI /v1/chat/completions with reasoning_effort="high" activates Gemma 4 enable_thinking=True
        st, oai = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            payload={
                "model": "google/gemma-4-12b-it",
                "messages": [{"role": "user", "content": "2+2?"}],
                "reasoning_effort": "high",
            },
        )
        assert st == 200
        assert engine.last_enable_thinking is True
        assert oai["choices"][0]["message"]["reasoning_content"] == "2+2=4\n"
        assert oai["choices"][0]["message"]["content"] == "The answer is 4."

        # Gemini /v1beta/models + :generateContent with thinkingConfig
        st, gmodels = _http_json(f"{base}/v1beta/models")
        assert st == 200
        assert gmodels["models"][0]["thinking"] is True

        st, gem = _http_json(
            f"{base}/v1beta/models/gemma-4-12b-it:generateContent",
            method="POST",
            payload={
                "contents": [{"role": "user", "parts": [{"text": "2+2?"}]}],
                "generationConfig": {
                    "thinkingConfig": {
                        "thinkingLevel": "HIGH",
                        "includeThoughts": True,
                    }
                },
            },
        )
        assert st == 200
        assert engine.last_enable_thinking is True
        parts = gem["candidates"][0]["content"]["parts"]
        assert parts[0] == {"text": "2+2=4\n", "thought": True}
        assert parts[1] == {"text": "The answer is 4."}
        assert gem["usageMetadata"]["thoughtsTokenCount"] > 0

        # Gemini :generateContent with thinkingBudget=0 disables thinking
        st, _ = _http_json(
            f"{base}/v1beta/models/gemma-4-12b-it:generateContent",
            method="POST",
            payload={
                "contents": [{"role": "user", "parts": [{"text": "2+2?"}]}],
                "generationConfig": {"thinkingConfig": {"thinkingBudget": 0}},
            },
        )
        assert st == 200
        assert engine.last_enable_thinking is False

        # Anthropic /v1/messages with Gemma 4 <|channel>thought...<channel|>
        anth = handle_anthropic_messages(
            engine,
            {
                "model": "google/gemma-4-12b-it",
                "max_tokens": 128,
                "thinking": {"type": "enabled", "budget_tokens": 100},
                "messages": [{"role": "user", "content": "2+2?"}],
            },
        )
        assert anth["content"][0]["type"] == "thinking"
        assert anth["content"][0]["thinking"] == "2+2=4\n"
        assert anth["content"][1]["type"] == "text"
        assert anth["content"][1]["text"] == "The answer is 4."

        # OpenAI /v1/responses with Gemma 4 <|channel>thought...<channel|>
        st, r_obj = _http_json(
            f"{base}/v1/responses",
            method="POST",
            payload={
                "model": "google/gemma-4-12b-it",
                "input": "2+2?",
                "reasoning": {"effort": "high"},
            },
        )
        assert st == 200
        assert r_obj["output"][0]["type"] == "reasoning"
        assert r_obj["output"][0]["summary"][0]["text"] == "2+2=4\n"
        assert r_obj["output_text"] == "The answer is 4."

        # Ollama /api/show + /api/chat (non-streaming & streaming NDJSON)
        st, show = _http_json(f"{base}/api/show", method="POST", payload={"model": "gemma-4-12b-it"})
        assert st == 200
        assert "thinking" in show["capabilities"]

        st, ol = _http_json(
            f"{base}/api/chat",
            method="POST",
            payload={
                "model": "gemma-4-12b-it",
                "messages": [{"role": "user", "content": "2+2?"}],
                "think": True,
                "stream": False,
            },
        )
        assert st == 200
        assert ol["message"]["thinking"] == "2+2=4\n"
        assert ol["message"]["content"] == "The answer is 4."

        st, raw_nd = _http_req(
            f"{base}/api/chat",
            method="POST",
            payload={
                "model": "gemma-4-12b-it",
                "messages": [{"role": "user", "content": "2+2?"}],
                "think": "high",
                "stream": True,
            },
        )
        assert st == 200
        lines = [json.loads(ln) for ln in raw_nd.decode("utf-8").splitlines() if ln.strip()]
        assert "".join(x["message"].get("thinking", "") for x in lines) == "2+2=4\n"
        assert "".join(x["message"].get("content", "") for x in lines) == "The answer is 4."
        assert lines[-1]["done"] is True
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


def test_inkling_disable_thinking_maps_to_effort_none() -> None:
    engine = _StubMultiModelEngine(
        model_name="thinkingmachines/Inkling-2-Mini",
        style="inkling",
        reply_text="direct answer",
    )
    srv, base, t = _start_server(engine)
    try:
        st, resp = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            payload={
                "model": "thinkingmachines/Inkling-2-Mini",
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "disabled"},
            },
        )
        assert st == 200
        assert engine.last_enable_thinking is False
        assert engine.last_reasoning_effort == "none"
        assert engine.last_prompt is not None
        assert "<|effort:none|>" in engine.last_prompt
        assert resp["choices"][0]["message"]["content"] == "direct answer"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)
