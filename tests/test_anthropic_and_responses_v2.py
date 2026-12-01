"""Unit tests for Anthropic /v1/messages hardening and OpenAI /v1/responses adapter."""
from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest

from mate.anthropic_api import (
    THINKING_SIGNATURE,
    ThinkingBudgetEnforcer,
    format_anthropic_message_response,
    format_anthropic_message_start,
    format_anthropic_ping_event,
    handle_anthropic_messages,
    stream_anthropic_messages,
)
from mate.responses_api import (
    ResponsesRequestError,
    ResponsesStreamEmitter,
    build_responses_object,
    format_responses_sse_event,
    parse_responses_request,
)
from mate.server import StreamChunk
from mate.stream_parser import StreamParser


class _MiniTokenizer:
    eos_token_id = 2

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool | None = None,
    ) -> str:
        del tokenize, enable_thinking
        lines = [f"<|{m['role']}|>{m['content']}" for m in messages]
        if add_generation_prompt:
            lines.append("<|assistant|>")
        return "\n".join(lines)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [10 + i for i, _ in enumerate(text.split())] or [10]

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, Any]:
        del return_tensors
        return {"input_ids": [self.encode(text)]}


class _MiniEngine:
    def __init__(
        self,
        chunks: list[str],
        *,
        cached_tokens: int = 0,
        cache_creation_input_tokens: int = 0,
    ) -> None:
        self.model_name = "mate-test-model"
        self.tokenizer = _MiniTokenizer()
        self._chunks = list(chunks)
        self._cached_tokens = cached_tokens
        self._cache_creation = cache_creation_input_tokens

    def format_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        enable_thinking: bool | None = None,
    ) -> str:
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

    def generate(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | str | None = None,
        *,
        tenant_id: str = "",
        adapter_id: str = "",
        session_id: str | None = None,
    ) -> dict[str, Any]:
        del max_tokens, temperature, top_p, stop, tenant_id, adapter_id, session_id
        prompt_tokens = len(self.tokenizer.encode(prompt))
        return {
            "text": "".join(self._chunks),
            "finish_reason": "stop",
            "stop_sequence": None,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": max(1, len(self._chunks)),
            "cached_tokens": self._cached_tokens,
            "cache_creation_input_tokens": self._cache_creation,
        }

    def stream_generate(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | str | None = None,
        *,
        tenant_id: str = "",
        adapter_id: str = "",
        session_id: str | None = None,
    ) -> Iterator[StreamChunk]:
        del max_tokens, temperature, top_p, stop, tenant_id, adapter_id, session_id
        prompt_tokens = len(self.tokenizer.encode(prompt))
        for piece in self._chunks:
            if piece:
                yield StreamChunk(text=piece)
        yield StreamChunk(
            text="",
            finish_reason="stop",
            prompt_tokens=prompt_tokens,
            completion_tokens=max(1, len(self._chunks)),
        )


# ---------------------------------------------------------------------------
# Anthropic /v1/messages Hardening Tests
# ---------------------------------------------------------------------------


def test_anthropic_prefix_cache_telemetry_defaults_and_explicit() -> None:
    default_resp = format_anthropic_message_response(
        model="claude-local",
        content_blocks=[{"type": "text", "text": "ok"}],
        stop_reason="end_turn",
        input_tokens=42,
        output_tokens=7,
    )
    assert default_resp["usage"] == {
        "input_tokens": 42,
        "output_tokens": 7,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    }

    cached_resp = format_anthropic_message_response(
        model="claude-local",
        content_blocks=[{"type": "text", "text": "ok"}],
        stop_reason="end_turn",
        input_tokens=100,
        output_tokens=20,
        cache_read_input_tokens=80,
        cache_creation_input_tokens=15,
    )
    assert cached_resp["usage"]["cache_read_input_tokens"] == 80
    assert cached_resp["usage"]["cache_creation_input_tokens"] == 15

    ev_name, start_payload = format_anthropic_message_start(
        model="claude-local",
        input_tokens=100,
        cache_read_input_tokens=64,
        cache_creation_input_tokens=12,
    )
    assert ev_name == "message_start"
    assert start_payload["message"]["usage"] == {
        "input_tokens": 100,
        "output_tokens": 0,
        "cache_read_input_tokens": 64,
        "cache_creation_input_tokens": 12,
    }

    engine = _MiniEngine(
        ["<think>inspect</think>done"],
        cached_tokens=30,
        cache_creation_input_tokens=5,
    )
    resp = handle_anthropic_messages(
        engine,
        {"model": "claude-local", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 32},
    )
    assert resp["usage"]["cache_read_input_tokens"] == 30
    assert resp["usage"]["cache_creation_input_tokens"] == 5

    stream_events = list(
        stream_anthropic_messages(
            engine,
            {"model": "claude-local", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 32},
            cache_read_input_tokens=25,
            cache_creation_input_tokens=4,
        )
    )
    assert stream_events[0][0] == "message_start"
    assert stream_events[0][1]["message"]["usage"]["cache_read_input_tokens"] == 25
    assert stream_events[0][1]["message"]["usage"]["cache_creation_input_tokens"] == 4


def test_anthropic_thinking_signature_sync_and_streaming_delta() -> None:
    engine = _MiniEngine(["<think>step 1 ", "step 2</think>final answer"])
    body = {
        "model": "claude-local",
        "messages": [{"role": "user", "content": "solve"}],
        "max_tokens": 64,
        "thinking": {"type": "enabled", "budget_tokens": 32},
    }

    # Non-streaming thinking block carries deterministic signature.
    resp = handle_anthropic_messages(engine, body)
    assert [b["type"] for b in resp["content"]] == ["thinking", "text"]
    assert resp["content"][0]["thinking"] == "step 1 step 2"
    assert resp["content"][0]["signature"] == THINKING_SIGNATURE

    # Streaming thinking block emits signature_delta immediately before content_block_stop.
    events = list(stream_anthropic_messages(engine, body))
    stop_indices = [
        i
        for i, (name, payload) in enumerate(events)
        if name == "content_block_stop" and payload["index"] == 0
    ]
    assert len(stop_indices) == 1
    stop_pos = stop_indices[0]
    prev_name, prev_payload = events[stop_pos - 1]
    assert prev_name == "content_block_delta"
    assert prev_payload["index"] == 0
    assert prev_payload["delta"] == {
        "type": "signature_delta",
        "signature": THINKING_SIGNATURE,
    }


def test_anthropic_ping_keepalive_event() -> None:
    frame = format_anthropic_ping_event()
    assert frame == b'event: ping\ndata: {"type": "ping"}\n\n'


def test_thinking_budget_enforcer_unit_and_stream_enforcement() -> None:
    unlimited = ThinkingBudgetEnforcer(None)
    assert unlimited.remaining is None
    assert unlimited.consume_reasoning("long thought", n_tokens=100) is False
    assert unlimited.exceeded is False

    enforcer = ThinkingBudgetEnforcer(3)
    assert enforcer.remaining == 3
    assert enforcer.consume_reasoning("a", n_tokens=1) is False
    assert enforcer.remaining == 2
    assert enforcer.consume_reasoning("bc", n_tokens=1) is False
    assert enforcer.remaining == 1
    assert enforcer.consume_reasoning("def", n_tokens=1) is True
    assert enforcer.exceeded is True
    assert enforcer.tokens_used == 3
    assert enforcer.chars_used == 6
    assert enforcer.remaining == 0

    enforcer.reset()
    assert enforcer.tokens_used == 0
    assert enforcer.chars_used == 0
    assert enforcer.exceeded is False

    zero_budget = ThinkingBudgetEnforcer(0)
    assert zero_budget.consume_reasoning("x", n_tokens=1) is True

    # Verify streaming enforces thinking_budget_tokens by closing the thinking block early
    # while still delivering the answer text block cleanly.
    engine = _MiniEngine(["<think>t1 ", "t2 ", "t3 ", "t4</think>answer"])
    events = list(
        stream_anthropic_messages(
            engine,
            {
                "model": "claude-local",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 64,
                "thinking": {"type": "enabled", "budget_tokens": 2},
            },
        )
    )
    think_deltas = [
        p["delta"]["thinking"]
        for n, p in events
        if n == "content_block_delta" and p["delta"]["type"] == "thinking_delta"
    ]
    sig_deltas = [
        p["delta"]["signature"]
        for n, p in events
        if n == "content_block_delta" and p["delta"]["type"] == "signature_delta"
    ]
    text_deltas = [
        p["delta"]["text"]
        for n, p in events
        if n == "content_block_delta" and p["delta"]["type"] == "text_delta"
    ]
    assert think_deltas == ["t1 ", "t2 "]
    assert sig_deltas == [THINKING_SIGNATURE]
    assert "".join(text_deltas) == "answer"


# ---------------------------------------------------------------------------
# OpenAI /v1/responses Adapter Tests
# ---------------------------------------------------------------------------


def test_parse_responses_request_string_and_defaults() -> None:
    parsed = parse_responses_request(
        {
            "instructions": "You are a concise coding assistant.",
            "input": "Explain KV caching.",
            "max_output_tokens": 256,
            "temperature": 0.2,
            "top_p": 0.9,
            "reasoning": {"effort": "HIGH"},
            "stream": True,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "summary",
                    "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
                    "strict": True,
                }
            },
        },
        default_model="mate-default",
    )
    assert parsed["model"] == "mate-default"
    assert parsed["messages"] == [
        {"role": "system", "content": "You are a concise coding assistant."},
        {"role": "user", "content": "Explain KV caching."},
    ]
    assert parsed["max_tokens"] == 256
    assert parsed["temperature"] == pytest.approx(0.2)
    assert parsed["top_p"] == pytest.approx(0.9)
    assert parsed["reasoning_effort"] == "high"
    assert parsed["stream"] is True
    assert parsed["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "summary",
            "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
            "strict": True,
        },
    }


def test_parse_responses_request_multiturn_items_and_tools() -> None:
    parsed = parse_responses_request(
        {
            "model": "gpt-local",
            "instructions": "Use tools when needed.",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Read foo.py"}],
                },
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "Need to read foo.py"}],
                },
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "read_file",
                    "arguments": '{"path": "foo.py"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "print('hi')\n",
                },
                {"type": "output_text", "text": "It prints hi."},
                {"type": "input_text", "text": "Thanks!"},
            ],
            "tools": [
                {
                    "type": "function",
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                }
            ],
            "tool_choice": "auto",
            "text": {"format": {"type": "json_object"}},
        },
        default_model="fallback",
    )
    assert parsed["model"] == "gpt-local"
    assert parsed["messages"] == [
        {"role": "system", "content": "Use tools when needed."},
        {"role": "user", "content": "Read foo.py"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "foo.py"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "print('hi')\n"},
        {"role": "assistant", "content": "It prints hi."},
        {"role": "user", "content": "Thanks!"},
    ]
    assert parsed["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        }
    ]
    assert parsed["tool_choice"] == "auto"
    assert parsed["response_format"] == {"type": "json_object"}


def test_parse_responses_request_validation_errors() -> None:
    with pytest.raises(ResponsesRequestError) as exc_info:
        parse_responses_request({}, default_model="m")
    assert exc_info.value.status_code == 400
    assert exc_info.value.to_payload()["error"]["type"] == "invalid_request_error"

    with pytest.raises(ResponsesRequestError):
        parse_responses_request({"input": "hi", "max_output_tokens": 0}, default_model="m")

    with pytest.raises(ResponsesRequestError):
        parse_responses_request({"input": "hi", "text": {"format": {"type": "xml"}}}, default_model="m")


def test_build_responses_object_full_output_and_usage() -> None:
    obj = build_responses_object(
        model="mate-qwen3",
        reasoning="Check the path first.",
        text="Reading file now.",
        tool_calls=[
            {
                "id": "call_abc",
                "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
            }
        ],
        input_tokens=120,
        output_tokens=45,
        cached_tokens=96,
        reasoning_tokens=18,
    )
    assert obj["id"].startswith("resp_")
    assert obj["object"] == "response"
    assert obj["status"] == "completed"
    assert obj["model"] == "mate-qwen3"
    assert obj["output_text"] == "Reading file now."
    assert [item["type"] for item in obj["output"]] == ["reasoning", "message", "function_call"]
    assert obj["output"][0]["summary"] == [{"type": "summary_text", "text": "Check the path first."}]
    assert obj["output"][1]["content"] == [
        {"type": "output_text", "text": "Reading file now.", "annotations": []}
    ]
    assert obj["output"][2]["call_id"] == "call_abc"
    assert obj["output"][2]["name"] == "read_file"
    assert obj["output"][2]["arguments"] == '{"path": "a.py"}'
    assert obj["usage"] == {
        "input_tokens": 120,
        "input_tokens_details": {"cached_tokens": 96},
        "output_tokens": 45,
        "output_tokens_details": {"reasoning_tokens": 18},
        "total_tokens": 165,
    }


def test_responses_stream_emitter_full_lifecycle_and_stream_parser_bridge() -> None:
    emitter = ResponsesStreamEmitter(model="mate-qwen3", response_id="resp_test123", created_at=1700000000)
    parser = StreamParser(call_id_factory=lambda idx: f"call_stream_{idx}")

    chunks = [
        "<think>plan ",
        "step</think>",
        "Calling ",
        "tool.",
        '<tool_call>{"name": "grep", "arguments": {"q": "MATE"}}</tool_call>',
    ]

    all_events: list[tuple[str, dict[str, Any]]] = []
    all_events.extend(emitter.start())
    for ch in chunks:
        all_events.extend(emitter.feed_stream_events(parser.feed(ch)))
    all_events.extend(emitter.feed_stream_events(parser.flush()))
    all_events.extend(
        emitter.complete(
            input_tokens=200,
            output_tokens=50,
            cached_tokens=150,
            reasoning_tokens=12,
        )
    )

    event_types = [ev_type for ev_type, _ in all_events]
    assert event_types[0] == "response.created"
    assert event_types[1] == "response.in_progress"
    assert event_types[-1] == "response.completed"
    assert "response.output_item.added" in event_types
    assert "response.reasoning_summary_text.delta" in event_types
    assert "response.output_text.delta" in event_types
    assert "response.function_call_arguments.delta" in event_types
    assert event_types.count("response.output_item.done") == 3

    # Sequence numbers must be strictly monotonic starting at 0.
    seqs = [payload["sequence_number"] for _, payload in all_events]
    assert seqs == list(range(len(all_events)))

    reasoning_joined = "".join(
        p["delta"] for t, p in all_events if t == "response.reasoning_summary_text.delta"
    )
    text_joined = "".join(
        p["delta"] for t, p in all_events if t == "response.output_text.delta"
    )
    fn_args_joined = "".join(
        p["delta"] for t, p in all_events if t == "response.function_call_arguments.delta"
    )
    assert reasoning_joined == "plan step"
    assert text_joined == "Calling tool."
    assert json.loads(fn_args_joined) == {"q": "MATE"}

    completed = all_events[-1][1]["response"]
    assert completed["id"] == "resp_test123"
    assert completed["status"] == "completed"
    assert completed["output_text"] == "Calling tool."
    assert [item["type"] for item in completed["output"]] == ["reasoning", "message", "function_call"]
    assert completed["usage"] == {
        "input_tokens": 200,
        "input_tokens_details": {"cached_tokens": 150},
        "output_tokens": 50,
        "output_tokens_details": {"reasoning_tokens": 12},
        "total_tokens": 250,
    }

    # Verify SSE wire encoding format.
    frames = emitter.encode_events(all_events[:2])
    assert frames[0] == format_responses_sse_event(*all_events[0])
    assert frames[0].startswith(b"event: response.created\ndata: ")
    assert frames[0].endswith(b"\n\n")
