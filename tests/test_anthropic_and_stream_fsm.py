"""Tests for the zero-torch StreamParser FSM, Anthropic /v1/messages API, and /v1/chat/completions extensions."""
from __future__ import annotations

import ast
from collections.abc import Iterator
import json
from pathlib import Path
import threading
import urllib.error
import urllib.request
from typing import Any

import pytest

from mate.anthropic_api import (
    AnthropicRequestError,
    count_anthropic_tokens,
    handle_anthropic_messages,
    index_tool_results,
    stream_anthropic_messages,
    translate_anthropic_request,
)
from mate.server import MateEngine, StreamChunk, create_server
from mate.speculative import AgSpecIndex, UnifiedSpeculatorRouter
from mate.stream_parser import (
    StreamEvent,
    StreamParser,
    TextDelta,
    ThinkDelta,
    ToolCallDelta,
    ToolCallEnd,
    ToolCallEvent,
    ToolCallStart,
    parse_text,
)


def _deterministic_id_factory(index: int) -> str:
    return f"toolu_test_{index}"


def _run_chunked(
    text: str,
    chunk_sizes: list[int] | int,
    *,
    parse_thinking: bool = True,
    parse_tool_calls: bool = True,
    parse_fenced_tool_calls: bool = True,
    start_in_thinking: bool = False,
) -> list[StreamEvent]:
    parser = StreamParser(
        parse_thinking=parse_thinking,
        parse_tool_calls=parse_tool_calls,
        parse_fenced_tool_calls=parse_fenced_tool_calls,
        start_in_thinking=start_in_thinking,
        call_id_factory=_deterministic_id_factory,
    )
    events: list[StreamEvent] = []
    if isinstance(chunk_sizes, int):
        for i in range(0, len(text), chunk_sizes):
            events.extend(parser.feed(text[i : i + chunk_sizes]))
    else:
        pos = 0
        idx = 0
        while pos < len(text):
            step = chunk_sizes[idx % len(chunk_sizes)]
            events.extend(parser.feed(text[pos : pos + step]))
            pos += step
            idx += 1
    events.extend(parser.flush())
    return events


def _summarize_events(events: list[StreamEvent]) -> dict[str, Any]:
    text_parts: list[str] = []
    think_parts: list[str] = []
    starts: list[tuple[int, str, str]] = []
    deltas_by_idx: dict[int, list[str]] = {}
    ends: list[tuple[int, str, str, dict[str, Any], str]] = []

    for ev in events:
        if isinstance(ev, TextDelta):
            text_parts.append(ev.text)
        elif isinstance(ev, ThinkDelta):
            think_parts.append(ev.text)
        elif isinstance(ev, ToolCallStart):
            assert isinstance(ev, ToolCallEvent)
            starts.append((ev.index, ev.id, ev.name))
            deltas_by_idx.setdefault(ev.index, [])
        elif isinstance(ev, ToolCallDelta):
            assert isinstance(ev, ToolCallEvent)
            deltas_by_idx.setdefault(ev.index, []).append(ev.arguments_delta)
        elif isinstance(ev, ToolCallEnd):
            assert isinstance(ev, ToolCallEvent)
            ends.append((ev.index, ev.id, ev.name, ev.arguments, ev.raw_arguments))

    streamed_args = {idx: "".join(parts) for idx, parts in deltas_by_idx.items()}
    return {
        "text": "".join(text_parts),
        "reasoning": "".join(think_parts),
        "starts": starts,
        "streamed_args": streamed_args,
        "ends": ends,
    }


def test_stream_parser_is_zero_torch() -> None:
    parser_path = Path(__file__).resolve().parents[1] / "mate" / "stream_parser.py"
    tree = ast.parse(parser_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "torch" not in imported
    assert "numpy" not in imported


@pytest.mark.parametrize(
    "sample,expected_reasoning,expected_text,expected_calls",
    [
        (
            "<think>check 1 < 2 and x</think>Final answer.",
            "check 1 < 2 and x",
            "Final answer.",
            [],
        ),
        (
            "Prefix <think>step A</think> mid <think>step B</think> suffix",
            "step Astep B",
            "Prefix  mid  suffix",
            [],
        ),
        (
            '<think>plan</think>Calling tool.\n<tool_call>{"name": "read_file", "arguments": {"path": "mate/server.py", "lines": [1, 20]}}</tool_call>',
            "plan",
            "Calling tool.\n",
            [("read_file", {"path": "mate/server.py", "lines": [1, 20]})],
        ),
        (
            '<tool_call>{"name": "patch", "arguments": {"code": "if (a) { return \\"}\\"; }", "nested": {"k": "v"}}}</tool_call>',
            "",
            "",
            [("patch", {"code": 'if (a) { return "}"; }', "nested": {"k": "v"}})],
        ),
        (
            '<think>inside thought<tool_call>{"name": "ls", "arguments": {"dir": "."}}</tool_call>',
            "inside thought",
            "",
            [("ls", {"dir": "."})],
        ),
        (
            '<tool_call>{"arguments": {"n": 3}, "name": "reverse_order"}</tool_call>',
            "",
            "",
            [("reverse_order", {"n": 3})],
        ),
        (
            '```json\n{"name": "write_file", "arguments": {"path": "doc.md", "body": "```py\\nx = 1\\n```"}}\n```',
            "",
            "",
            [("write_file", {"path": "doc.md", "body": "```py\nx = 1\n```"})],
        ),
        (
            '```tool_call\n{"name": "search", "arguments": {"q": "mate"}}\n```\nDone.',
            "",
            "\nDone.",
            [("search", {"q": "mate"})],
        ),
        (
            '```python\nprint("<think>not a tag</think>")\n```\nAfter code.',
            "",
            '```python\nprint("<think>not a tag</think>")\n```\nAfter code.',
            [],
        ),
        (
            '```json\n{"city": "NYC", "temp": 72}\n```\nRegular json.',
            "",
            '```json\n{"city": "NYC", "temp": 72}\n```\nRegular json.',
            [],
        ),
        (
            "<think>unclosed reasoning trailing <",
            "unclosed reasoning trailing <",
            "",
            [],
        ),
        (
            '<tool_call>{"name": "a", "arguments": {"x": 1}}</tool_call><tool_call>{"name": "b", "arguments": {"y": 2}}</tool_call>',
            "",
            "",
            [("a", {"x": 1}), ("b", {"y": 2})],
        ),
        (
            '<tool_call>[{"name": "a", "arguments": {"x": 1}}, {"name": "b", "arguments": {"y": 2}}]</tool_call>',
            "",
            "",
            [("a", {"x": 1}), ("b", {"y": 2})],
        ),
    ],
)
def test_stream_parser_chunk_boundary_invariance(
    sample: str,
    expected_reasoning: str,
    expected_text: str,
    expected_calls: list[tuple[str, dict[str, Any]]],
) -> None:
    baseline = _summarize_events(_run_chunked(sample, len(sample) or 1))
    assert baseline["reasoning"] == expected_reasoning
    assert baseline["text"] == expected_text
    assert [(e[2], e[3]) for e in baseline["ends"]] == expected_calls

    # Fuzz across 1-char, 2-char, 3-char, 4-char, and alternating chunk sizes.
    for chunk_spec in (1, 2, 3, 4, [1, 2, 3], [3, 1, 2], [2, 5, 1]):
        got = _summarize_events(_run_chunked(sample, chunk_spec))
        assert got["reasoning"] == baseline["reasoning"]
        assert got["text"] == baseline["text"]
        assert got["starts"] == baseline["starts"]
        assert got["ends"] == baseline["ends"]
        assert got["streamed_args"] == baseline["streamed_args"]
        for idx, _cid, _name, args_dict, raw_args in got["ends"]:
            assert got["streamed_args"][idx] == raw_args
            assert json.loads(raw_args) == args_dict

    # Fuzz every single 2-part split offset across the full string.
    for offset in range(1, len(sample)):
        parser = StreamParser(call_id_factory=_deterministic_id_factory)
        evs = parser.feed(sample[:offset])
        evs.extend(parser.feed(sample[offset:]))
        evs.extend(parser.flush())
        got = _summarize_events(evs)
        assert got == baseline


def test_stream_parser_incremental_tool_call_streaming_before_close_tag() -> None:
    parser = StreamParser(call_id_factory=_deterministic_id_factory)
    ev1 = parser.feed('<tool_call>{"name": "read_file", "arguments": {"path": "a')
    assert any(isinstance(e, ToolCallStart) and e.name == "read_file" for e in ev1)
    deltas_1 = [e.arguments_delta for e in ev1 if isinstance(e, ToolCallDelta)]
    assert "".join(deltas_1) == '{"path": "a'
    assert not any(isinstance(e, ToolCallEnd) for e in ev1)

    ev2 = parser.feed('.py"}}</tool_call>')
    deltas_2 = [e.arguments_delta for e in ev2 if isinstance(e, ToolCallDelta)]
    assert "".join(deltas_2) == '.py"}'
    ends = [e for e in ev2 if isinstance(e, ToolCallEnd)]
    assert len(ends) == 1
    assert ends[0].name == "read_file"
    assert ends[0].arguments == {"path": "a.py"}
    assert ends[0].raw_arguments == '{"path": "a.py"}'


def test_stream_parser_utf8_byte_splitting_and_unclosed_tool_fallback() -> None:
    text = '<think>\u4f60\u597d\U0001f680</think><tool_call>{"name": "echo", "arguments": {"msg": "\u65e5\u672c\u8a9e"}}</tool_call>ok'
    raw = text.encode("utf-8")
    parser = StreamParser(call_id_factory=_deterministic_id_factory)
    events: list[StreamEvent] = []
    for i in range(len(raw)):
        events.extend(parser.feed_bytes(raw[i : i + 1]))
    events.extend(parser.flush())
    summary = _summarize_events(events)
    assert summary["reasoning"] == "\u4f60\u597d\U0001f680"
    assert summary["text"] == "ok"
    assert len(summary["ends"]) == 1
    assert summary["ends"][0][2] == "echo"
    assert summary["ends"][0][3] == {"msg": "\u65e5\u672c\u8a9e"}

    # Unclosed non-JSON tool call must flush without losing characters.
    res = parse_text("<tool_call>not valid json")
    assert res.text == "<tool_call>not valid json"
    assert res.tool_calls == []


class _MockTokenizer:
    """Simple whitespace tokenizer that supports optional enable_thinking."""

    def __init__(self) -> None:
        self.eos_token_id = 2
        self.last_enable_thinking: bool | None = None
        self.last_messages: list[dict[str, Any]] | None = None

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool | None = None,
    ) -> str:
        del tokenize
        self.last_messages = list(messages)
        self.last_enable_thinking = enable_thinking
        lines = [f"<|{m['role']}|>{m['content']}" for m in messages]
        if add_generation_prompt:
            lines.append("<|assistant|>")
        return "\n".join(lines)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [10 + (abs(hash(w)) % 1000) for w in text.split()] or [10]

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, Any]:
        del return_tensors
        ids = self.encode(text)
        return {"input_ids": [ids]}


class _ScriptedEngine:
    """Lightweight MateEngine duck-type emitting deterministic scripted chunks."""

    def __init__(
        self,
        chunks: list[str],
        *,
        model_name: str = "mate-qwen3-test",
        finish_reason: str = "stop",
        stop_sequence: str | None = None,
        speculator: Any = None,
        step_backend: Any = None,
    ) -> None:
        self.model_name = model_name
        self.tokenizer = _MockTokenizer()
        self._chunks = list(chunks)
        self._finish_reason = finish_reason
        self._stop_sequence = stop_sequence
        self._created = 1700000000
        self.speculator = speculator
        self.step_backend = step_backend
        self._step_spec_router = None
        self.last_prompt: str = ""
        self.last_stop: Any = None
        self.last_max_tokens: int = 0

    def format_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool | None = None,
    ) -> str:
        del tools
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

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
        fsm: Any = None,
    ) -> Iterator[StreamChunk]:
        del temperature, top_p, tenant_id, adapter_id, session_id, fsm
        self.last_prompt = prompt
        self.last_stop = stop
        self.last_max_tokens = max_tokens
        prompt_tokens = len(self.tokenizer.encode(prompt))

        stop_seqs = [stop] if isinstance(stop, str) else list(stop or [])
        full = "".join(self._chunks)
        matched_stop = self._stop_sequence
        eff_finish = self._finish_reason

        if stop_seqs:
            hits = [(full.find(s), s) for s in stop_seqs if s in full]
            if hits:
                pos, seq = min(hits, key=lambda p: p[0])
                full = full[:pos]
                matched_stop = seq
                eff_finish = "stop"
                chunks_to_emit = [full[i : i + 3] for i in range(0, len(full), 3)]
            else:
                chunks_to_emit = list(self._chunks)
        else:
            chunks_to_emit = list(self._chunks)

        for piece in chunks_to_emit:
            if piece:
                yield StreamChunk(text=piece)

        yield StreamChunk(
            text="",
            finish_reason=eff_finish,
            prompt_tokens=prompt_tokens,
            completion_tokens=max(1, len(chunks_to_emit)),
            tok_per_sec=120.0,
            kv_compression_ratio=4.5,
            stop_sequence=matched_stop,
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
        fsm: Any = None,
    ) -> dict[str, Any]:
        parts: list[str] = []
        last: StreamChunk | None = None
        for ch in self.stream_generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            tenant_id=tenant_id,
            adapter_id=adapter_id,
            session_id=session_id,
            fsm=fsm,
        ):
            if ch.text:
                parts.append(ch.text)
            last = ch
        assert last is not None
        return {
            "text": "".join(parts),
            "finish_reason": last.finish_reason or "stop",
            "stop_sequence": last.stop_sequence,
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
        *,
        tenant_id: str = "",
        adapter_id: str = "",
        session_id: str | None = None,
        fsm: Any = None,
    ) -> Iterator[StreamChunk]:
        prompt = self.format_chat(messages)
        yield from self.stream_generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            tenant_id=tenant_id,
            adapter_id=adapter_id,
            session_id=session_id,
            fsm=fsm,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | str | None = None,
        *,
        tenant_id: str = "",
        adapter_id: str = "",
        session_id: str | None = None,
        fsm: Any = None,
    ) -> dict[str, Any]:
        prompt = self.format_chat(messages)
        return self.generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            tenant_id=tenant_id,
            adapter_id=adapter_id,
            session_id=session_id,
            fsm=fsm,
        )

    def stats(self) -> dict[str, Any]:
        return {"ok": True}

    def metrics_prometheus(self) -> str:
        return ""

    def close(self) -> None:
        return None


def _http_json(
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any], dict[str, str]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8")
            body = json.loads(raw) if raw else {}
            return resp.status, body, dict(resp.headers.items())
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8")
        body = json.loads(raw) if raw else {}
        return err.code, body, dict(err.headers.items())


def _http_anthropic_sse(
    url: str,
    payload: dict[str, Any],
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, str, list[tuple[str, dict[str, Any]]]]:
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=10) as resp:
        ctype = resp.headers.get("Content-Type", "")
        raw = resp.read().decode("utf-8")
        events: list[tuple[str, dict[str, Any]]] = []
        for block in raw.split("\n\n"):
            block = block.strip()
            if not block:
                continue
            ev_name = ""
            ev_data = ""
            for line in block.splitlines():
                if line.startswith("event: "):
                    ev_name = line[len("event: ") :].strip()
                elif line.startswith("data: "):
                    ev_data = line[len("data: ") :].strip()
            if ev_name and ev_data:
                events.append((ev_name, json.loads(ev_data)))
        return resp.status, ctype, events


def _http_openai_sse(url: str, payload: dict[str, Any]) -> tuple[int, str, list[str]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        ctype = resp.headers.get("Content-Type", "")
        raw = resp.read().decode("utf-8")
        events: list[str] = []
        for block in raw.split("\n\n"):
            line = block.strip()
            if line.startswith("data: "):
                events.append(line[len("data: ") :])
        return resp.status, ctype, events


def test_anthropic_messages_http_non_streaming_and_streaming_roundtrip() -> None:
    # Split tags mid-delimiter across chunks to exercise real HTTP streaming FSM.
    scripted = [
        "<th",
        "ink>check ",
        "file path</th",
        "ink>Reading now.",
        "<tool_",
        'call>{"name": "read_file", "arguments": {"path": "mate/',
        'server.py", "limit": 40}}</tool_',
        "call>",
    ]

    class _ObserverSpeculator:
        def __init__(self) -> None:
            self.observed: list[str] = []

        def observe_text(self, text: str) -> None:
            self.observed.append(text)

    class _ContextIndexerRunner:
        def __init__(self) -> None:
            self.indexed: list[str] = []

        def index_context_text(self, text: str) -> None:
            self.indexed.append(text)

    obs_spec = _ObserverSpeculator()
    idx_runner = _ContextIndexerRunner()
    engine = _ScriptedEngine(scripted, speculator=obs_spec, step_backend=idx_runner)

    server = create_server(engine, host="127.0.0.1", port=0)  # type: ignore[arg-type]
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # CORS preflight exposes Anthropic headers.
        status, _, cors_headers = _http_json(f"{base_url}/v1/messages", method="OPTIONS")
        assert status == 204
        allow_headers = cors_headers.get("Access-Control-Allow-Headers", "").lower()
        assert "x-api-key" in allow_headers
        assert "anthropic-version" in allow_headers
        assert "anthropic-beta" in allow_headers

        request_body: dict[str, Any] = {
            "model": "claude-sonnet-4-local",
            "system": [
                {"type": "text", "text": "You are a coding agent.", "cache_control": {"type": "ephemeral"}},
            ],
            "messages": [
                {"role": "user", "content": "Inspect server.py"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Need to list files first."},
                        {
                            "type": "tool_use",
                            "id": "toolu_prev_1",
                            "name": "list_dir",
                            "input": {"path": "mate"},
                        },
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_prev_1",
                            "content": [{"type": "text", "text": "server.py\nstream_parser.py\n"}],
                        }
                    ],
                },
            ],
            "tools": [
                {
                    "name": "read_file",
                    "description": "Read lines from a repository file.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "limit": {"type": "integer"},
                        },
                        "required": ["path"],
                    },
                }
            ],
            "max_tokens": 256,
            "temperature": 0.0,
            "thinking": {"type": "enabled", "budget_tokens": 128},
            # Leniently ignored Claude Code fields:
            "context_management": {"edits": []},
            "metadata": {"user_id": "test-user"},
        }
        anthropic_headers = {
            "x-api-key": "sk-ant-local-test",
            "anthropic-version": "2023-06-01",
            "anthropic-beta": "interleaved-thinking-2025-05-14",
        }

        # POST /v1/messages/count_tokens
        status, tok_resp, _ = _http_json(
            f"{base_url}/v1/messages/count_tokens",
            method="POST",
            payload=request_body,
            extra_headers=anthropic_headers,
        )
        assert status == 200
        assert tok_resp["input_tokens"] > 0

        # Non-streaming POST /v1/messages
        status, resp, _ = _http_json(
            f"{base_url}/v1/messages",
            method="POST",
            payload=request_body,
            extra_headers=anthropic_headers,
        )
        assert status == 200
        assert resp["type"] == "message"
        assert resp["id"].startswith("msg_")
        assert resp["role"] == "assistant"
        assert resp["model"] == "claude-sonnet-4-local"
        assert resp["stop_reason"] == "tool_use"
        assert resp["stop_sequence"] is None
        assert resp["usage"]["input_tokens"] > 0
        assert resp["usage"]["output_tokens"] > 0

        # Verify tool schema prompt injection and thinking flag propagation.
        assert "read_file" in engine.last_prompt
        assert '"required": ["path"]' in engine.last_prompt
        assert engine.tokenizer.last_enable_thinking is True

        # Verify tool_result auto-indexing hooks fired on both speculator and runner.
        assert obs_spec.observed == ["server.py\nstream_parser.py\n"]
        assert idx_runner.indexed == ["server.py\nstream_parser.py\n"]

        blocks = resp["content"]
        assert [b["type"] for b in blocks] == ["thinking", "text", "tool_use"]
        assert blocks[0]["thinking"] == "check file path"
        assert blocks[1]["text"] == "Reading now."
        assert blocks[2]["id"].startswith("toolu_")
        assert blocks[2]["name"] == "read_file"
        assert blocks[2]["input"] == {"path": "mate/server.py", "limit": 40}

        # Streaming SSE POST /v1/messages
        status, ctype, sse_events = _http_anthropic_sse(
            f"{base_url}/v1/messages",
            dict(request_body, stream=True),
            extra_headers=anthropic_headers,
        )
        assert status == 200
        assert "text/event-stream" in ctype

        event_names = [name for name, _ in sse_events]
        assert event_names[0] == "message_start"
        assert event_names[-2] == "message_delta"
        assert event_names[-1] == "message_stop"

        msg_start = sse_events[0][1]["message"]
        assert msg_start["type"] == "message"
        assert msg_start["role"] == "assistant"
        assert msg_start["content"] == []
        assert msg_start["usage"]["input_tokens"] > 0

        starts = [p for n, p in sse_events if n == "content_block_start"]
        stops = [p for n, p in sse_events if n == "content_block_stop"]
        deltas = [p for n, p in sse_events if n == "content_block_delta"]
        assert [s["content_block"]["type"] for s in starts] == ["thinking", "text", "tool_use"]
        assert [s["index"] for s in starts] == [0, 1, 2]
        assert [s["index"] for s in stops] == [0, 1, 2]

        thinking_joined = "".join(
            d["delta"]["thinking"]
            for d in deltas
            if d["delta"]["type"] == "thinking_delta"
        )
        text_joined = "".join(
            d["delta"]["text"]
            for d in deltas
            if d["delta"]["type"] == "text_delta"
        )
        json_joined = "".join(
            d["delta"]["partial_json"]
            for d in deltas
            if d["delta"]["type"] == "input_json_delta"
        )
        assert thinking_joined == "check file path"
        assert text_joined == "Reading now."
        assert json.loads(json_joined) == {"path": "mate/server.py", "limit": 40}

        msg_delta = sse_events[-2][1]
        assert msg_delta["delta"]["stop_reason"] == "tool_use"
        assert msg_delta["usage"]["output_tokens"] > 0

        # Invalid requests return HTTP 400 with Anthropic error envelope for both sync and stream.
        for is_stream in (False, True):
            err_status, err_body, _ = _http_json(
                f"{base_url}/v1/messages",
                method="POST",
                payload={"model": "m", "messages": [], "max_tokens": 16, "stream": is_stream},
            )
            assert err_status == 400
            assert err_body["type"] == "error"
            assert err_body["error"]["type"] == "invalid_request_error"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_anthropic_stop_reasons_and_thinking_disabled() -> None:
    # stop_sequence
    eng_stop = _ScriptedEngine(["Hello ", "world STOP tail"])
    resp_stop = handle_anthropic_messages(
        eng_stop,
        {
            "model": "mate-test",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 64,
            "stop_sequences": ["STOP"],
        },
    )
    assert resp_stop["stop_reason"] == "stop_sequence"
    assert resp_stop["stop_sequence"] == "STOP"
    assert resp_stop["content"] == [{"type": "text", "text": "Hello world "}]

    # max_tokens
    eng_len = _ScriptedEngine(["truncated output"], finish_reason="length")
    resp_len = handle_anthropic_messages(
        eng_len,
        {
            "model": "mate-test",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
        },
    )
    assert resp_len["stop_reason"] == "max_tokens"

    # thinking disabled suppresses thinking block parsing
    eng_nothink = _ScriptedEngine(["<think>raw</think>plain"])
    resp_nothink = handle_anthropic_messages(
        eng_nothink,
        {
            "model": "mate-test",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 32,
            "thinking": {"type": "disabled"},
        },
    )
    assert eng_nothink.tokenizer.last_enable_thinking is False
    assert resp_nothink["content"] == [{"type": "text", "text": "<think>raw</think>plain"}]
    assert resp_nothink["stop_reason"] == "end_turn"


def test_anthropic_tool_result_auto_feeds_real_agspec_index() -> None:
    agspec = AgSpecIndex(min_match_len=2, init_cap=6, max_cap=12)
    router = UnifiedSpeculatorRouter(agspec_index=agspec)
    engine = _ScriptedEngine(["done"])
    engine._step_spec_router = router

    code_snippet = "def compute_delta(alpha, beta, gamma):\n    return alpha + beta + gamma\n"
    req_body = {
        "model": "mate-test",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_diff_1",
                        "content": code_snippet,
                    }
                ],
            }
        ],
        "max_tokens": 32,
    }
    resp = handle_anthropic_messages(engine, req_body)
    assert resp["stop_reason"] == "end_turn"
    assert agspec._indexed_docs == 1

    # Verify the suffix automaton inside AgSpecIndex can draft directly from the indexed tool output.
    toks = engine.tokenizer.encode(code_snippet)
    draft, match_len = agspec.propose(toks[:3], max_draft=4)
    assert match_len >= 2
    assert draft[: len(toks[3:6])] == toks[3:6]

    # Re-sending the exact same tool_result is deduplicated for static AgSpecIndex.
    handle_anthropic_messages(engine, req_body)
    assert agspec._indexed_docs == 1


def test_openai_chat_completions_optional_reasoning_and_tool_calls_http() -> None:
    # Case 1: reasoning + tool_call over /v1/chat/completions (sync and SSE).
    scripted = [
        "<thi",
        "nk>plan step</thi",
        "nk>Let me check.",
        '<tool_call>{"name": "grep", "arguments": {"pattern": "MateEngine"}}</tool_call>',
    ]
    engine = _ScriptedEngine(scripted)
    server = create_server(engine, host="127.0.0.1", port=0)  # type: ignore[arg-type]
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        payload = {
            "model": "mate-qwen3-test",
            "messages": [{"role": "user", "content": "Find MateEngine"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "grep",
                        "description": "Search code",
                        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}},
                    },
                }
            ],
            "max_tokens": 64,
            "stream": False,
        }
        status, resp, _ = _http_json(f"{base_url}/v1/chat/completions", method="POST", payload=payload)
        assert status == 200
        choice = resp["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        msg = choice["message"]
        assert msg["role"] == "assistant"
        assert msg["content"] == "Let me check."
        assert msg["reasoning_content"] == "plan step"
        assert len(msg["tool_calls"]) == 1
        tc = msg["tool_calls"][0]
        assert tc["id"].startswith("call_")
        assert tc["type"] == "function"
        assert tc["function"]["name"] == "grep"
        assert json.loads(tc["function"]["arguments"]) == {"pattern": "MateEngine"}

        # Streaming SSE /v1/chat/completions
        status, ctype, raw_events = _http_openai_sse(
            f"{base_url}/v1/chat/completions",
            dict(payload, stream=True),
        )
        assert status == 200
        assert "text/event-stream" in ctype
        assert raw_events[-1] == "[DONE]"
        chunks = [json.loads(ev) for ev in raw_events[:-1]]
        reasoning_stream = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks)
        content_stream = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        tool_arg_stream = ""
        tool_name = ""
        for c in chunks:
            for td in c["choices"][0]["delta"].get("tool_calls", []):
                fn = td.get("function", {})
                if fn.get("name"):
                    tool_name = fn["name"]
                if fn.get("arguments"):
                    tool_arg_stream += fn["arguments"]
        assert reasoning_stream == "plan step"
        assert content_stream == "Let me check."
        assert tool_name == "grep"
        assert json.loads(tool_arg_stream) == {"pattern": "MateEngine"}
        assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_stream_parser_unclosed_started_tool_call_emits_matching_end() -> None:
    parser = StreamParser(call_id_factory=_deterministic_id_factory)
    events = parser.feed('<tool_call>{"name": "read", "arguments": {"path": "foo')
    events.extend(parser.flush())
    starts = [e for e in events if isinstance(e, ToolCallStart)]
    ends = [e for e in events if isinstance(e, ToolCallEnd)]
    assert len(starts) == 1
    assert len(ends) == 1
    assert starts[0].id == ends[0].id
    assert ends[0].name == "read"
    assert ends[0].raw_arguments == '{"path": "foo'


def test_real_mate_engine_anthropic_messages_e2e_and_stop_sequence() -> None:
    from types import SimpleNamespace
    import torch
    import torch.nn as nn

    vocab = [
        "<pad>",
        "<bos>",
        "<eos>",
        "<think>",
        "plan",
        "</think>",
        "hello",
        "world",
        "STOP",
        "tail",
    ]

    class _VocabTok:
        eos_token_id = 2

        def __init__(self) -> None:
            self._w2i = {w: i for i, w in enumerate(vocab)}

        def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
            del return_tensors
            toks = [1] + [self._w2i.get(w, 6) for w in text.split()]
            ids = torch.tensor([toks], dtype=torch.long)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

        def decode(self, token_ids: Any, skip_special_tokens: bool = True) -> str:
            ids = token_ids.tolist() if isinstance(token_ids, torch.Tensor) else list(token_ids)
            out = []
            for tid in ids:
                w = vocab[int(tid) % len(vocab)]
                if skip_special_tokens and w in ("<pad>", "<bos>", "<eos>"):
                    continue
                out.append(w)
            return " ".join(out)

    class _StubModel(nn.Module):
        def __init__(self, out_ids: list[int]) -> None:
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(1))
            self._out_ids = list(out_ids)

        def forward(self, input_ids: torch.Tensor, past_key_values=None, cache=None, use_cache: bool = True):
            del use_cache
            b_sz, seq_len = input_ids.shape
            kv = cache if cache is not None else past_key_values
            step_idx = 0 if kv is None else int(kv)
            nxt = self._out_ids[step_idx] if step_idx < len(self._out_ids) else 2
            logits = torch.full((b_sz, seq_len, len(vocab)), -10.0)
            logits[:, -1, nxt] = 10.0
            return SimpleNamespace(logits=logits, past_key_values=step_idx + 1)

    # Emits: "<think> plan </think> hello world STOP tail <eos>"
    model = _StubModel([3, 4, 5, 6, 7, 8, 9, 2])
    engine = MateEngine(
        model=model,
        tokenizer=_VocabTok(),
        model_name="mate-real-e2e",
        use_isoquant_kv=False,
    )
    server = create_server(engine, host="127.0.0.1", port=0)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # Real MateEngine + ForeSparkBatchScheduler non-streaming /v1/messages with stop_sequences
        status, resp, _ = _http_json(
            f"{base_url}/v1/messages",
            method="POST",
            payload={
                "model": "mate-real-e2e",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 16,
                "stop_sequences": ["STOP"],
            },
        )
        assert status == 200
        assert resp["stop_reason"] == "stop_sequence"
        assert resp["stop_sequence"] == "STOP"
        assert [b["type"] for b in resp["content"]] == ["thinking", "text"]
        assert "plan" in resp["content"][0]["thinking"]
        assert "hello world" in resp["content"][1]["text"]
        assert "tail" not in resp["content"][1]["text"]

        # Real MateEngine + ForeSparkBatchScheduler streaming SSE /v1/messages
        status, ctype, sse_events = _http_anthropic_sse(
            f"{base_url}/v1/messages",
            {
                "model": "mate-real-e2e",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 16,
                "stream": True,
            },
        )
        assert status == 200
        assert "text/event-stream" in ctype
        assert sse_events[0][0] == "message_start"
        assert sse_events[-2][0] == "message_delta"
        assert sse_events[-2][1]["delta"]["stop_reason"] == "end_turn"
        assert sse_events[-1][0] == "message_stop"
        thinking_txt = "".join(
            p["delta"]["thinking"]
            for n, p in sse_events
            if n == "content_block_delta" and p["delta"]["type"] == "thinking_delta"
        )
        body_txt = "".join(
            p["delta"]["text"]
            for n, p in sse_events
            if n == "content_block_delta" and p["delta"]["type"] == "text_delta"
        )
        assert "plan" in thinking_txt
        assert "hello world STOP tail" in body_txt
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

