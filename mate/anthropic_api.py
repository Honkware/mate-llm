"""Anthropic Messages API (/v1/messages) translator over MATE's inference engine."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
import hashlib
import inspect
import json
from typing import Any
import uuid

from .stream_parser import (
    StreamEvent,
    StreamParser,
    TextDelta,
    ThinkDelta,
    ToolCallDelta,
    ToolCallEnd,
    ToolCallStart,
    detect_prompt_thinking_state,
)


class AnthropicRequestError(ValueError):
    """Structured error matching the Anthropic API error envelope."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 400,
        error_type: str = "invalid_request_error",
    ) -> None:
        super().__init__(message)
        self.message = str(message)
        self.status_code = int(status_code)
        self.error_type = str(error_type)

    def to_payload(self) -> dict[str, Any]:
        return {
            "type": "error",
            "error": {
                "type": self.error_type,
                "message": self.message,
            },
        }


@dataclass(slots=True)
class TranslatedAnthropicRequest:
    """Normalized Anthropic /v1/messages request ready for MATE generation."""

    model: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] = field(default_factory=list)
    tool_result_texts: list[str] = field(default_factory=list)
    max_tokens: int = 1024
    temperature: float = 0.0
    top_p: float = 1.0
    stop_sequences: list[str] = field(default_factory=list)
    stream: bool = False
    enable_thinking: bool | None = None
    thinking_budget_tokens: int | None = None
    reasoning_effort: str | None = None
    tenant_id: str = ""
    adapter_id: str = ""
    session_id: str | None = None


def _extract_text_from_blocks(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return str(content)


def _normalize_tool_definition(tool: Any) -> dict[str, Any] | None:
    if not isinstance(tool, dict):
        return None
    if isinstance(tool.get("function"), dict) and "name" not in tool:
        fn = tool["function"]
        name = fn.get("name")
        description = fn.get("description", "")
        schema = fn.get("parameters", {"type": "object", "properties": {}})
    else:
        name = tool.get("name")
        description = tool.get("description", "")
        schema = tool.get("input_schema", tool.get("parameters", {"type": "object", "properties": {}}))
    if not isinstance(name, str) or not name.strip():
        return None
    return {
        "name": name.strip(),
        "description": str(description or ""),
        "input_schema": schema if isinstance(schema, dict) else {"type": "object", "properties": {}},
    }


def format_tools_system_prompt(
    tools: list[dict[str, Any]],
    tool_choice: Any = None,
) -> str:
    """Render Anthropic tool JSON schemas into a system-prompt instruction block."""
    normalized: list[dict[str, Any]] = []
    for raw in tools:
        entry = _normalize_tool_definition(raw)
        if entry is not None:
            normalized.append(entry)
    if not normalized:
        return ""

    choice_type = "auto"
    forced_name: str | None = None
    if isinstance(tool_choice, str):
        choice_type = tool_choice.strip().lower()
    elif isinstance(tool_choice, dict):
        choice_type = str(tool_choice.get("type", "auto")).strip().lower()
        if choice_type == "tool" and isinstance(tool_choice.get("name"), str):
            forced_name = tool_choice["name"].strip()
        elif choice_type == "function":
            fn_spec = tool_choice.get("function")
            if isinstance(fn_spec, dict) and isinstance(fn_spec.get("name"), str):
                forced_name = fn_spec["name"].strip()
                choice_type = "tool"
            elif isinstance(tool_choice.get("name"), str):
                forced_name = tool_choice["name"].strip()
                choice_type = "tool"

    if choice_type == "none":
        return ""

    lines = [
        "You have access to the following tools.",
        "When you invoke a tool, wrap a JSON object with \"name\" and \"arguments\" inside <tool_call> and </tool_call> tags:",
        "<tool_call>{\"name\": \"tool_name\", \"arguments\": {\"key\": \"value\"}}</tool_call>",
        "",
        "Available tools:",
    ]
    for tool in normalized:
        schema_json = json.dumps(tool["input_schema"], ensure_ascii=False, sort_keys=True)
        desc = f" - {tool['description']}" if tool["description"] else ""
        lines.append(f"- {tool['name']}{desc}\n  input_schema: {schema_json}")

    if choice_type in ("any", "required"):
        lines.append("")
        lines.append("You must call at least one of the available tools in your response.")
    elif choice_type == "tool" and forced_name:
        lines.append("")
        lines.append(f"You must call the tool \"{forced_name}\" in your response.")

    return "\n".join(lines)


def _parse_system_field(raw_system: Any) -> str:
    if raw_system is None:
        return ""
    if isinstance(raw_system, str):
        return raw_system
    if isinstance(raw_system, list):
        parts: list[str] = []
        for item in raw_system:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type", "text") == "text":
                    text = item.get("text")
                    if isinstance(text, str):
                        parts.append(text)
            else:
                raise AnthropicRequestError("system list entries must be strings or text blocks")
        return "\n\n".join(p for p in parts if p)
    raise AnthropicRequestError("field 'system' must be a string or list of text blocks")


def _parse_thinking_config(raw_thinking: Any) -> tuple[bool | None, int | None]:
    if raw_thinking is None:
        return None, None
    if not isinstance(raw_thinking, dict):
        raise AnthropicRequestError("field 'thinking' must be an object")
    t_type = str(raw_thinking.get("type", "enabled")).strip().lower()
    if t_type == "disabled":
        return False, None
    if t_type == "adaptive":
        return True, None
    if t_type != "enabled":
        raise AnthropicRequestError(
            f"unsupported thinking.type {t_type!r}; expected 'enabled', 'adaptive', or 'disabled'"
        )
    raw_budget = raw_thinking.get("budget_tokens")
    if raw_budget is None:
        return True, None
    if isinstance(raw_budget, bool) or not isinstance(raw_budget, int) or raw_budget < 0:
        raise AnthropicRequestError("field 'thinking.budget_tokens' must be a non-negative integer")
    return True, int(raw_budget)


def _format_anthropic_message(
    msg: dict[str, Any],
    tool_result_texts: list[str],
) -> dict[str, str]:
    role = msg.get("role")
    if not isinstance(role, str) or not role.strip():
        raise AnthropicRequestError("each message must include a non-empty string 'role'")
    role = role.strip()

    content = msg.get("content", "")
    if isinstance(content, str):
        return {"role": role, "content": content}

    if not isinstance(content, list):
        raise AnthropicRequestError("message 'content' must be a string or list of content blocks")

    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
            continue
        if not isinstance(block, dict):
            raise AnthropicRequestError("content blocks must be objects")
        btype = str(block.get("type", "")).strip()
        if btype == "text":
            text = block.get("text", "")
            if isinstance(text, str) and text:
                parts.append(text)
        elif btype == "thinking":
            thinking_text = block.get("thinking", "")
            if isinstance(thinking_text, str) and thinking_text:
                parts.append(f"<think>{thinking_text}</think>")
        elif btype == "tool_use":
            name = str(block.get("name", ""))
            tool_input = block.get("input", {})
            if not isinstance(tool_input, dict):
                tool_input = {}
            payload = json.dumps({"name": name, "arguments": tool_input}, ensure_ascii=False)
            parts.append(f"<tool_call>{payload}</tool_call>")
        elif btype == "tool_result":
            tool_use_id = str(block.get("tool_use_id", ""))
            is_error = bool(block.get("is_error", False))
            result_text = _extract_text_from_blocks(block.get("content"))
            if result_text:
                tool_result_texts.append(result_text)
            err_attr = ' is_error="true"' if is_error else ""
            parts.append(
                f'<tool_result tool_use_id="{tool_use_id}"{err_attr}>\n{result_text}\n</tool_result>'
            )
        # Unknown Anthropic block types (e.g. redacted_thinking) are ignored leniently.

    return {"role": role, "content": "\n".join(parts)}


def translate_anthropic_request(
    body: dict[str, Any],
    *,
    default_model: str,
    default_tenant_id: str = "",
) -> TranslatedAnthropicRequest:
    """Validate and translate an Anthropic /v1/messages JSON payload."""
    if not isinstance(body, dict):
        raise AnthropicRequestError("request body must be a JSON object")

    raw_messages = body.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise AnthropicRequestError("field 'messages' must be a non-empty list")

    model = str(body.get("model") or default_model)

    raw_max_tokens = body.get("max_tokens", 1024)
    if isinstance(raw_max_tokens, bool) or not isinstance(raw_max_tokens, (int, float)):
        raise AnthropicRequestError("field 'max_tokens' must be a positive integer")
    max_tokens = int(raw_max_tokens)
    if max_tokens <= 0:
        raise AnthropicRequestError("field 'max_tokens' must be greater than 0")

    raw_temp = body.get("temperature", 0.0)
    if isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float)):
        raise AnthropicRequestError("field 'temperature' must be a number")
    temperature = float(raw_temp)

    raw_top_p = body.get("top_p", 1.0)
    if isinstance(raw_top_p, bool) or not isinstance(raw_top_p, (int, float)):
        raise AnthropicRequestError("field 'top_p' must be a number")
    top_p = float(raw_top_p)

    raw_stops = body.get("stop_sequences")
    stop_sequences: list[str] = []
    if raw_stops is not None:
        if isinstance(raw_stops, str):
            if raw_stops:
                stop_sequences = [raw_stops]
        elif isinstance(raw_stops, list):
            for seq in raw_stops:
                if not isinstance(seq, str):
                    raise AnthropicRequestError("field 'stop_sequences' entries must be strings")
                if seq:
                    stop_sequences.append(seq)
        else:
            raise AnthropicRequestError("field 'stop_sequences' must be a list of strings")

    stream = bool(body.get("stream", False))
    enable_thinking, thinking_budget_tokens = _parse_thinking_config(body.get("thinking"))

    reasoning_effort: str | None = None
    raw_output_cfg = body.get("output_config")
    if isinstance(raw_output_cfg, dict) and raw_output_cfg.get("effort") is not None:
        eff_val = str(raw_output_cfg["effort"]).strip().lower()
        if eff_val in ("off", "disabled", "none"):
            reasoning_effort = "none"
            if enable_thinking is None:
                enable_thinking = False
        elif eff_val == "max":
            reasoning_effort = "xhigh"
            if enable_thinking is None:
                enable_thinking = True
        elif eff_val in ("minimal", "low", "medium", "high", "xhigh"):
            reasoning_effort = eff_val
            if enable_thinking is None:
                enable_thinking = True
    if enable_thinking is False and reasoning_effort is None:
        reasoning_effort = "none"

    system_text = _parse_system_field(body.get("system"))

    raw_tools = body.get("tools")
    tools: list[dict[str, Any]] = []
    if raw_tools is not None:
        if not isinstance(raw_tools, list):
            raise AnthropicRequestError("field 'tools' must be a list")
        for item in raw_tools:
            norm = _normalize_tool_definition(item)
            if norm is not None:
                tools.append(norm)

    tool_prompt = format_tools_system_prompt(tools, body.get("tool_choice"))
    if tool_prompt:
        system_text = f"{system_text}\n\n{tool_prompt}" if system_text else tool_prompt

    messages: list[dict[str, Any]] = []
    if system_text:
        messages.append({"role": "system", "content": system_text})

    tool_result_texts: list[str] = []
    for raw_msg in raw_messages:
        if not isinstance(raw_msg, dict):
            raise AnthropicRequestError("each entry in 'messages' must be an object")
        messages.append(_format_anthropic_message(raw_msg, tool_result_texts))

    tenant_id = str(body.get("tenant_id") or default_tenant_id or "")
    adapter_id = str(body.get("adapter_id") or "")
    raw_session = body.get("session_id")
    session_id = str(raw_session) if raw_session is not None else None

    return TranslatedAnthropicRequest(
        model=model,
        messages=messages,
        tools=tools,
        tool_result_texts=tool_result_texts,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        stop_sequences=stop_sequences,
        stream=stream,
        enable_thinking=enable_thinking,
        thinking_budget_tokens=thinking_budget_tokens,
        reasoning_effort=reasoning_effort,
        tenant_id=tenant_id,
        adapter_id=adapter_id,
        session_id=session_id,
    )


def _make_encode_fn(tokenizer: Any) -> Callable[[str], list[int]] | None:
    if tokenizer is None:
        return None

    def _encode(text: str) -> list[int]:
        encode_attr = getattr(tokenizer, "encode", None)
        if callable(encode_attr):
            try:
                ids = encode_attr(text, add_special_tokens=False)
                return [int(t) for t in ids]
            except TypeError:
                ids = encode_attr(text)
                return [int(t) for t in ids]
        encoded = tokenizer(text, return_tensors="pt")
        input_ids = encoded["input_ids"]
        if hasattr(input_ids, "detach"):
            return [int(t) for t in input_ids[0].detach().cpu().tolist()]
        if isinstance(input_ids, list) and input_ids and isinstance(input_ids[0], list):
            return [int(t) for t in input_ids[0]]
        return [int(t) for t in input_ids]

    return _encode


def _collect_index_targets(engine: Any) -> list[Any]:
    roots = [
        engine,
        getattr(engine, "speculator", None),
        getattr(engine, "_step_spec_router", None),
        getattr(engine, "_spec_decoder", None),
        getattr(engine, "step_backend", None),
        getattr(engine, "scheduler", None),
    ]
    queue: list[Any] = [obj for obj in roots if obj is not None]
    seen: set[int] = set()
    targets: list[Any] = []
    sub_attrs = (
        "agspec_index",
        "speculator",
        "router",
        "_draft_router",
        "_default_draft_router",
        "_spec_router",
    )
    while queue:
        obj = queue.pop(0)
        oid = id(obj)
        if oid in seen:
            continue
        seen.add(oid)
        targets.append(obj)
        for attr in sub_attrs:
            child = getattr(obj, attr, None)
            if child is not None and id(child) not in seen:
                queue.append(child)
    return targets


def index_tool_results(engine: Any, tool_result_texts: list[str]) -> int:
    """Feed tool_result text blocks into active suffix/AgSpec indexers when available."""
    if not tool_result_texts:
        return 0

    targets = _collect_index_targets(engine)
    tokenizer = getattr(engine, "tokenizer", None)
    encode_fn: Callable[[str], list[int]] | None = None
    indexed_calls = 0

    for obj in targets:
        index_ctx_fn = getattr(obj, "index_context_text", None)
        observe_fn = getattr(obj, "observe_text", None)
        add_ws_fn = getattr(obj, "add_workspace_text", None)

        if callable(index_ctx_fn):
            for text in tool_result_texts:
                if text:
                    index_ctx_fn(text)
                    indexed_calls += 1
        elif callable(observe_fn):
            for text in tool_result_texts:
                if text:
                    observe_fn(text)
                    indexed_calls += 1
        elif callable(add_ws_fn):
            if encode_fn is None:
                encode_fn = _make_encode_fn(tokenizer)
            if encode_fn is None:
                continue
            dedup: set[str] = getattr(obj, "_mate_indexed_hashes", None)
            if dedup is None:
                dedup = set()
                try:
                    setattr(obj, "_mate_indexed_hashes", dedup)
                except Exception:
                    dedup = set()
            eos_id = getattr(tokenizer, "eos_token_id", None)
            sep_tok = int(eos_id) if isinstance(eos_id, int) else None
            for text in tool_result_texts:
                if not text:
                    continue
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                if digest in dedup:
                    continue
                add_ws_fn(
                    text,
                    encode_fn,
                    emit_diff_variants=True,
                    separator_token=sep_tok,
                )
                if len(dedup) < 4096:
                    dedup.add(digest)
                indexed_calls += 1

    return indexed_calls


def _render_prompt(engine: Any, req: TranslatedAnthropicRequest) -> str:
    fmt = engine.format_chat
    try:
        sig = inspect.signature(fmt)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        kwargs: dict[str, Any] = {}
        if req.enable_thinking is not None and (has_var_kw or "enable_thinking" in params):
            kwargs["enable_thinking"] = req.enable_thinking
        if req.reasoning_effort is not None and (has_var_kw or "reasoning_effort" in params):
            kwargs["reasoning_effort"] = req.reasoning_effort
        if kwargs:
            return fmt(req.messages, **kwargs)
    except (ValueError, TypeError):
        pass
    return fmt(req.messages)


def _count_prompt_tokens(engine: Any, prompt: str) -> int:
    tokenizer = getattr(engine, "tokenizer", None)
    if tokenizer is None:
        return 0
    try:
        encoded = tokenizer(prompt, return_tensors="pt")
        input_ids = encoded["input_ids"]
        if hasattr(input_ids, "shape") and len(input_ids.shape) >= 2:
            return int(input_ids.shape[1])
        if isinstance(input_ids, list):
            if input_ids and isinstance(input_ids[0], list):
                return len(input_ids[0])
            return len(input_ids)
    except Exception:
        pass
    encode_fn = getattr(tokenizer, "encode", None)
    if callable(encode_fn):
        try:
            return len(encode_fn(prompt))
        except Exception:
            pass
    return 0


def count_anthropic_tokens(
    engine: Any,
    body: dict[str, Any],
    *,
    default_tenant_id: str = "",
) -> dict[str, int]:
    """Handle POST /v1/messages/count_tokens without running inference."""
    req = translate_anthropic_request(
        body,
        default_model=getattr(engine, "model_name", "mate"),
        default_tenant_id=default_tenant_id,
    )
    prompt = _render_prompt(engine, req)
    return {"input_tokens": _count_prompt_tokens(engine, prompt)}


def _map_stop_reason(
    finish_reason: str | None,
    *,
    has_tool_use: bool,
    stop_sequence: str | None,
) -> tuple[str, str | None]:
    if has_tool_use:
        return "tool_use", None
    if stop_sequence is not None:
        return "stop_sequence", stop_sequence
    if finish_reason == "length":
        return "max_tokens", None
    return "end_turn", None


THINKING_SIGNATURE = "mate-think-v1"


def format_anthropic_ping_event() -> bytes:
    """Return an Anthropic SSE ping keepalive frame for long prefills."""
    return b'event: ping\ndata: {"type": "ping"}\n\n'


class ThinkingBudgetEnforcer:
    """Stateful helper that tracks reasoning tokens against thinking.budget_tokens."""

    def __init__(self, budget_tokens: int | None) -> None:
        self.budget_tokens: int | None = (
            None if budget_tokens is None else max(0, int(budget_tokens))
        )
        self.tokens_used: int = 0
        self.chars_used: int = 0
        self.exceeded: bool = False

    def consume_reasoning(self, text: str, n_tokens: int = 1) -> bool:
        """Consume reasoning text/tokens and return True once the budget is reached."""
        if text:
            self.chars_used += len(text)
        if n_tokens > 0:
            self.tokens_used += int(n_tokens)
        if self.budget_tokens is not None and self.tokens_used >= self.budget_tokens:
            self.exceeded = True
        return self.exceeded

    @property
    def remaining(self) -> int | None:
        if self.budget_tokens is None:
            return None
        return max(0, self.budget_tokens - self.tokens_used)

    def reset(self) -> None:
        self.tokens_used = 0
        self.chars_used = 0
        self.exceeded = False


def _events_to_content_blocks(events: list[StreamEvent]) -> tuple[list[dict[str, Any]], bool]:
    blocks: list[dict[str, Any]] = []
    has_tool_use = False
    for ev in events:
        if isinstance(ev, ThinkDelta):
            if not ev.text:
                continue
            if blocks and blocks[-1]["type"] == "thinking":
                blocks[-1]["thinking"] += ev.text
            else:
                blocks.append(
                    {
                        "type": "thinking",
                        "thinking": ev.text,
                        "signature": THINKING_SIGNATURE,
                    }
                )
        elif isinstance(ev, TextDelta):
            if not ev.text:
                continue
            if blocks and blocks[-1]["type"] == "text":
                blocks[-1]["text"] += ev.text
            else:
                blocks.append({"type": "text", "text": ev.text})
        elif isinstance(ev, ToolCallEnd):
            has_tool_use = True
            blocks.append(
                {
                    "type": "tool_use",
                    "id": ev.id,
                    "name": ev.name,
                    "input": ev.arguments,
                }
            )
    if not blocks:
        blocks.append({"type": "text", "text": ""})
    return blocks, has_tool_use


def _make_anthropic_call_id(index: int) -> str:
    del index
    return f"toolu_{uuid.uuid4().hex[:24]}"


def format_anthropic_message_response(
    *,
    model: str,
    content_blocks: list[dict[str, Any]],
    stop_reason: str | None,
    stop_sequence: str | None = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read_input_tokens: int = 0,
    cache_creation_input_tokens: int = 0,
    message_id: str | None = None,
) -> dict[str, Any]:
    """Build a spec-compliant Anthropic /v1/messages response payload."""
    return {
        "id": message_id or f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message",
        "role": "assistant",
        "content": content_blocks,
        "model": model,
        "stop_reason": stop_reason,
        "stop_sequence": stop_sequence,
        "usage": {
            "input_tokens": int(input_tokens),
            "output_tokens": int(output_tokens),
            "cache_read_input_tokens": int(cache_read_input_tokens),
            "cache_creation_input_tokens": int(cache_creation_input_tokens),
        },
    }


def format_anthropic_message_start(
    *,
    model: str,
    input_tokens: int = 0,
    cache_read_input_tokens: int = 0,
    cache_creation_input_tokens: int = 0,
    message_id: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build the Anthropic SSE message_start event pair."""
    return (
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": message_id or f"msg_{uuid.uuid4().hex[:24]}",
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": model,
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {
                    "input_tokens": int(input_tokens),
                    "output_tokens": 0,
                    "cache_read_input_tokens": int(cache_read_input_tokens),
                    "cache_creation_input_tokens": int(cache_creation_input_tokens),
                },
            },
        },
    )


def handle_anthropic_messages(
    engine: Any,
    body: dict[str, Any],
    *,
    default_tenant_id: str = "",
    cache_read_input_tokens: int = 0,
    cache_creation_input_tokens: int = 0,
) -> dict[str, Any]:
    """Execute a non-streaming POST /v1/messages request against MateEngine."""
    req = translate_anthropic_request(
        body,
        default_model=getattr(engine, "model_name", "mate"),
        default_tenant_id=default_tenant_id,
    )
    index_tool_results(engine, req.tool_result_texts)
    prompt = _render_prompt(engine, req)

    res = engine.generate(
        prompt,
        max_tokens=req.max_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        stop=req.stop_sequences or None,
        tenant_id=req.tenant_id,
        adapter_id=req.adapter_id,
        session_id=req.session_id,
    )

    start_in_thinking, initial_think_tag = detect_prompt_thinking_state(prompt)
    parser = StreamParser(
        parse_thinking=(req.enable_thinking is not False),
        parse_tool_calls=True,
        parse_fenced_tool_calls=True,
        start_in_thinking=start_in_thinking,
        initial_think_tag=initial_think_tag,
        call_id_factory=_make_anthropic_call_id,
    )
    events = parser.feed(str(res.get("text", "")))
    events.extend(parser.flush())
    content_blocks, has_tool_use = _events_to_content_blocks(events)

    stop_reason, stop_seq = _map_stop_reason(
        res.get("finish_reason"),
        has_tool_use=has_tool_use,
        stop_sequence=res.get("stop_sequence"),
    )
    eff_cache_read = int(
        cache_read_input_tokens
        if cache_read_input_tokens
        else res.get("cache_read_input_tokens", res.get("cached_tokens", 0)) or 0
    )
    eff_cache_create = int(
        cache_creation_input_tokens
        if cache_creation_input_tokens
        else res.get("cache_creation_input_tokens", 0) or 0
    )
    return format_anthropic_message_response(
        model=req.model,
        content_blocks=content_blocks,
        stop_reason=stop_reason,
        stop_sequence=stop_seq,
        input_tokens=int(res.get("prompt_tokens", 0)),
        output_tokens=int(res.get("completion_tokens", 0)),
        cache_read_input_tokens=eff_cache_read,
        cache_creation_input_tokens=eff_cache_create,
    )


def stream_anthropic_messages(
    engine: Any,
    body: dict[str, Any],
    *,
    default_tenant_id: str = "",
    cache_read_input_tokens: int = 0,
    cache_creation_input_tokens: int = 0,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Stream Anthropic SSE (event_name, payload_dict) pairs from MateEngine."""
    req = translate_anthropic_request(
        body,
        default_model=getattr(engine, "model_name", "mate"),
        default_tenant_id=default_tenant_id,
    )
    index_tool_results(engine, req.tool_result_texts)
    prompt = _render_prompt(engine, req)
    input_tokens = _count_prompt_tokens(engine, prompt)

    yield format_anthropic_message_start(
        model=req.model,
        input_tokens=input_tokens,
        cache_read_input_tokens=cache_read_input_tokens,
        cache_creation_input_tokens=cache_creation_input_tokens,
    )

    start_in_thinking, initial_think_tag = detect_prompt_thinking_state(prompt)
    parser = StreamParser(
        parse_thinking=(req.enable_thinking is not False),
        parse_tool_calls=True,
        parse_fenced_tool_calls=True,
        start_in_thinking=start_in_thinking,
        initial_think_tag=initial_think_tag,
        call_id_factory=_make_anthropic_call_id,
    )
    budget_enforcer = ThinkingBudgetEnforcer(req.thinking_budget_tokens)

    open_block_type: str | None = None
    open_block_index = -1
    next_block_index = 0
    has_tool_use = False
    finish_reason: str | None = None
    matched_stop_seq: str | None = None
    output_tokens = 0

    def _close_open_block() -> list[tuple[str, dict[str, Any]]]:
        nonlocal open_block_type
        if open_block_type is None:
            return []
        idx = open_block_index
        prev_type = open_block_type
        open_block_type = None
        closed: list[tuple[str, dict[str, Any]]] = []
        if prev_type == "thinking":
            closed.append(
                (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {
                            "type": "signature_delta",
                            "signature": THINKING_SIGNATURE,
                        },
                    },
                )
            )
        closed.append(("content_block_stop", {"type": "content_block_stop", "index": idx}))
        return closed

    def _emit_parser_events(
        parsed_events: list[StreamEvent],
    ) -> list[tuple[str, dict[str, Any]]]:
        nonlocal open_block_type, open_block_index, next_block_index, has_tool_use
        out: list[tuple[str, dict[str, Any]]] = []
        for ev in parsed_events:
            if isinstance(ev, ThinkDelta):
                if not ev.text or budget_enforcer.exceeded:
                    continue
                if open_block_type != "thinking":
                    out.extend(_close_open_block())
                    open_block_index = next_block_index
                    next_block_index += 1
                    open_block_type = "thinking"
                    out.append(
                        (
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": open_block_index,
                                "content_block": {"type": "thinking", "thinking": ""},
                            },
                        )
                    )
                out.append(
                    (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": open_block_index,
                            "delta": {"type": "thinking_delta", "thinking": ev.text},
                        },
                    )
                )
                if budget_enforcer.consume_reasoning(ev.text, n_tokens=1):
                    out.extend(_close_open_block())
            elif isinstance(ev, TextDelta):
                if not ev.text:
                    continue
                if open_block_type != "text":
                    out.extend(_close_open_block())
                    open_block_index = next_block_index
                    next_block_index += 1
                    open_block_type = "text"
                    out.append(
                        (
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": open_block_index,
                                "content_block": {"type": "text", "text": ""},
                            },
                        )
                    )
                out.append(
                    (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": open_block_index,
                            "delta": {"type": "text_delta", "text": ev.text},
                        },
                    )
                )
            elif isinstance(ev, ToolCallStart):
                out.extend(_close_open_block())
                has_tool_use = True
                open_block_index = next_block_index
                next_block_index += 1
                open_block_type = "tool_use"
                out.append(
                    (
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": open_block_index,
                            "content_block": {
                                "type": "tool_use",
                                "id": ev.id,
                                "name": ev.name,
                                "input": {},
                            },
                        },
                    )
                )
            elif isinstance(ev, ToolCallDelta):
                if not ev.arguments_delta:
                    continue
                out.append(
                    (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": open_block_index,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": ev.arguments_delta,
                            },
                        },
                    )
                )
            elif isinstance(ev, ToolCallEnd):
                has_tool_use = True
                out.extend(_close_open_block())
        return out

    gen = engine.stream_generate(
        prompt,
        max_tokens=req.max_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        stop=req.stop_sequences or None,
        tenant_id=req.tenant_id,
        adapter_id=req.adapter_id,
        session_id=req.session_id,
    )
    try:
        for chunk in gen:
            if chunk.text:
                for sse_pair in _emit_parser_events(parser.feed(chunk.text)):
                    yield sse_pair
            if chunk.finish_reason is not None:
                finish_reason = chunk.finish_reason
                matched_stop_seq = getattr(chunk, "stop_sequence", None)
                output_tokens = int(chunk.completion_tokens)
    finally:
        if hasattr(gen, "close"):
            gen.close()

    for sse_pair in _emit_parser_events(parser.flush()):
        yield sse_pair
    for sse_pair in _close_open_block():
        yield sse_pair

    stop_reason, stop_seq = _map_stop_reason(
        finish_reason,
        has_tool_use=has_tool_use,
        stop_sequence=matched_stop_seq,
    )
    yield (
        "message_delta",
        {
            "type": "message_delta",
            "delta": {
                "stop_reason": stop_reason,
                "stop_sequence": stop_seq,
            },
            "usage": {
                "output_tokens": output_tokens,
            },
        },
    )
    yield ("message_stop", {"type": "message_stop"})
