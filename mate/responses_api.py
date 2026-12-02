"""Stateless OpenAI Responses API (/v1/responses) adapter for MATE."""
from __future__ import annotations

import json
import time
import uuid
from typing import Any

from .stream_parser import (
    StreamEvent,
    TextDelta,
    ThinkDelta,
    ToolCallDelta,
    ToolCallEnd,
    ToolCallStart,
)


class ResponsesRequestError(ValueError):
    """Structured error matching the OpenAI API error envelope."""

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
            "error": {
                "message": self.message,
                "type": self.error_type,
                "param": None,
                "code": None,
            }
        }


def _extract_item_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                ptype = str(part.get("type", "")).strip()
                if ptype in ("input_text", "output_text", "text", "summary_text", ""):
                    text = part.get("text")
                    if isinstance(text, str):
                        parts.append(text)
        return "\n".join(parts)
    return str(content)


def _normalize_tool(tool: Any) -> dict[str, Any] | None:
    if not isinstance(tool, dict):
        return None
    tool_type = str(tool.get("type", "function")).strip()
    if tool_type != "function":
        return None
    if isinstance(tool.get("function"), dict):
        fn = tool["function"]
        name = fn.get("name")
        description = fn.get("description", "")
        parameters = fn.get("parameters", {"type": "object", "properties": {}})
        strict = fn.get("strict")
    else:
        name = tool.get("name")
        description = tool.get("description", "")
        parameters = tool.get("parameters", {"type": "object", "properties": {}})
        strict = tool.get("strict")

    if not isinstance(name, str) or not name.strip():
        return None

    fn_obj: dict[str, Any] = {
        "name": name.strip(),
        "description": str(description or ""),
        "parameters": parameters if isinstance(parameters, dict) else {"type": "object", "properties": {}},
    }
    if strict is not None:
        fn_obj["strict"] = bool(strict)
    return {"type": "function", "function": fn_obj}


def _normalize_response_format(raw_text_cfg: Any) -> dict[str, Any] | None:
    if raw_text_cfg is None:
        return None
    if not isinstance(raw_text_cfg, dict):
        raise ResponsesRequestError("field 'text' must be an object")
    raw_fmt = raw_text_cfg.get("format")
    if raw_fmt is None:
        return None
    if not isinstance(raw_fmt, dict):
        raise ResponsesRequestError("field 'text.format' must be an object")

    fmt_type = str(raw_fmt.get("type", "text")).strip()
    if fmt_type == "text":
        return {"type": "text"}
    if fmt_type == "json_object":
        return {"type": "json_object"}
    if fmt_type == "json_schema":
        if isinstance(raw_fmt.get("json_schema"), dict):
            return {"type": "json_schema", "json_schema": dict(raw_fmt["json_schema"])}
        schema_spec: dict[str, Any] = {}
        if "name" in raw_fmt:
            schema_spec["name"] = str(raw_fmt["name"])
        if "description" in raw_fmt:
            schema_spec["description"] = str(raw_fmt["description"])
        if "schema" in raw_fmt:
            schema_spec["schema"] = raw_fmt["schema"]
        if "strict" in raw_fmt:
            schema_spec["strict"] = bool(raw_fmt["strict"])
        return {"type": "json_schema", "json_schema": schema_spec}

    raise ResponsesRequestError(f"unsupported text.format.type {fmt_type!r}")


def parse_responses_request(
    body: dict[str, Any],
    default_model: str,
) -> dict[str, Any]:
    """Translate an OpenAI /v1/responses request payload into MATE engine kwargs."""
    if not isinstance(body, dict):
        raise ResponsesRequestError("request body must be a JSON object")

    model = str(body.get("model") or default_model)

    messages: list[dict[str, Any]] = []
    instructions = body.get("instructions")
    if instructions is not None:
        if not isinstance(instructions, str):
            raise ResponsesRequestError("field 'instructions' must be a string")
        if instructions:
            messages.append({"role": "system", "content": instructions})

    if "input" not in body or body["input"] is None:
        raise ResponsesRequestError("field 'input' is required")
    raw_input = body["input"]

    if isinstance(raw_input, str):
        messages.append({"role": "user", "content": raw_input})
    elif isinstance(raw_input, list):
        for item in raw_input:
            if isinstance(item, str):
                messages.append({"role": "user", "content": item})
                continue
            if not isinstance(item, dict):
                raise ResponsesRequestError("each entry in 'input' must be an object or string")

            item_type = str(item.get("type", "")).strip()
            if item_type == "message" or (not item_type and "role" in item):
                role = str(item.get("role", "user")).strip() or "user"
                if role == "developer":
                    role = "system"
                text = _extract_item_text(item.get("content", ""))
                messages.append({"role": role, "content": text})
            elif item_type in ("input_text", "text"):
                messages.append({"role": "user", "content": str(item.get("text", ""))})
            elif item_type == "output_text":
                messages.append({"role": "assistant", "content": str(item.get("text", ""))})
            elif item_type == "function_call":
                call_id = str(item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:24]}")
                name = str(item.get("name", ""))
                raw_args = item.get("arguments", "{}")
                args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
                tc_entry = {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": args_str},
                }
                if (
                    messages
                    and messages[-1].get("role") == "assistant"
                    and isinstance(messages[-1].get("tool_calls"), list)
                    and not messages[-1].get("content")
                ):
                    messages[-1]["tool_calls"].append(tc_entry)
                else:
                    messages.append({"role": "assistant", "content": "", "tool_calls": [tc_entry]})
            elif item_type == "function_call_output":
                call_id = str(item.get("call_id") or "")
                output_val = item.get("output", "")
                output_str = (
                    output_val if isinstance(output_val, str) else json.dumps(output_val, ensure_ascii=False)
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": output_str,
                    }
                )
            elif item_type == "reasoning":
                # Replayed reasoning summaries are skipped when constructing the next prompt.
                continue
            else:
                # Unknown item types are ignored leniently unless they carry text.
                text = item.get("text")
                if isinstance(text, str) and text:
                    messages.append({"role": "user", "content": text})
    else:
        raise ResponsesRequestError("field 'input' must be a string or list of items")

    if not messages:
        raise ResponsesRequestError("field 'input' must contain at least one message or item")

    raw_max_tokens = body.get("max_output_tokens", body.get("max_tokens", 1024))
    if raw_max_tokens is None:
        max_tokens = 1024
    else:
        if isinstance(raw_max_tokens, bool) or not isinstance(raw_max_tokens, (int, float)):
            raise ResponsesRequestError("field 'max_output_tokens' must be a positive integer")
        max_tokens = int(raw_max_tokens)
        if max_tokens <= 0:
            raise ResponsesRequestError("field 'max_output_tokens' must be greater than 0")

    raw_temp = body.get("temperature", 0.0)
    if raw_temp is None:
        temperature = 0.0
    else:
        if isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float)):
            raise ResponsesRequestError("field 'temperature' must be a number")
        temperature = float(raw_temp)

    raw_top_p = body.get("top_p", 1.0)
    if raw_top_p is None:
        top_p = 1.0
    else:
        if isinstance(raw_top_p, bool) or not isinstance(raw_top_p, (int, float)):
            raise ResponsesRequestError("field 'top_p' must be a number")
        top_p = float(raw_top_p)

    merged_body: dict[str, Any] = dict(body)
    raw_extra_body = body.get("extra_body")
    if isinstance(raw_extra_body, dict):
        for ek, ev in raw_extra_body.items():
            if ek not in merged_body or merged_body[ek] is None:
                merged_body[ek] = ev

    reasoning_effort: str | None = None
    enable_thinking: bool | None = None
    thinking_budget: int | None = None
    chat_template_kwargs: dict[str, Any] | None = None

    raw_ctk = merged_body.get("chat_template_kwargs")
    if raw_ctk is not None:
        if not isinstance(raw_ctk, dict):
            raise ResponsesRequestError("field 'chat_template_kwargs' must be an object")
        chat_template_kwargs = dict(raw_ctk)
        if isinstance(chat_template_kwargs.get("enable_thinking"), bool):
            enable_thinking = chat_template_kwargs["enable_thinking"]
        if isinstance(chat_template_kwargs.get("reasoning_effort"), str):
            reasoning_effort = chat_template_kwargs["reasoning_effort"].strip().lower()

    raw_reasoning = merged_body.get("reasoning")
    if raw_reasoning is not None:
        if not isinstance(raw_reasoning, dict):
            raise ResponsesRequestError("field 'reasoning' must be an object")
        effort = raw_reasoning.get("effort")
        if effort is not None:
            if not isinstance(effort, str) or not effort.strip():
                raise ResponsesRequestError("field 'reasoning.effort' must be a non-empty string")
            eff_norm = effort.strip().lower()
            if eff_norm in ("off", "disabled"):
                eff_norm = "none"
            elif eff_norm == "max":
                eff_norm = "xhigh"
            reasoning_effort = eff_norm
        r_enabled = raw_reasoning.get("enabled")
        if isinstance(r_enabled, bool):
            enable_thinking = r_enabled
        r_max = raw_reasoning.get("max_tokens")
        if isinstance(r_max, int) and not isinstance(r_max, bool) and r_max >= 0:
            thinking_budget = int(r_max)

    raw_enable = merged_body.get("enable_thinking")
    if raw_enable is not None:
        if not isinstance(raw_enable, bool):
            raise ResponsesRequestError("field 'enable_thinking' must be a boolean")
        enable_thinking = raw_enable

    raw_thinking = merged_body.get("thinking")
    if raw_thinking is not None:
        if isinstance(raw_thinking, bool):
            enable_thinking = raw_thinking
        elif isinstance(raw_thinking, dict):
            tt = str(raw_thinking.get("type", "enabled")).strip().lower()
            if tt in ("disabled", "none", "off"):
                enable_thinking = False
            elif tt in ("enabled", "adaptive"):
                enable_thinking = True
            bt = raw_thinking.get("budget_tokens")
            if isinstance(bt, int) and not isinstance(bt, bool) and bt >= 0:
                thinking_budget = int(bt)

    raw_budget = merged_body.get("thinking_budget")
    if raw_budget is not None:
        if isinstance(raw_budget, bool) or not isinstance(raw_budget, int) or raw_budget < 0:
            raise ResponsesRequestError("field 'thinking_budget' must be a non-negative integer")
        thinking_budget = int(raw_budget)
        if enable_thinking is None:
            enable_thinking = thinking_budget > 0

    if reasoning_effort == "none" and enable_thinking is None:
        enable_thinking = False
    elif reasoning_effort in ("minimal", "low", "medium", "high", "xhigh") and enable_thinking is None:
        enable_thinking = True
    elif enable_thinking is False and reasoning_effort is None:
        reasoning_effort = "none"

    tools: list[dict[str, Any]] = []
    raw_tools = body.get("tools")
    if raw_tools is not None:
        if not isinstance(raw_tools, list):
            raise ResponsesRequestError("field 'tools' must be a list")
        for raw_tool in raw_tools:
            norm = _normalize_tool(raw_tool)
            if norm is not None:
                tools.append(norm)

    tool_choice = body.get("tool_choice")
    response_format = _normalize_response_format(body.get("text"))
    stream = bool(body.get("stream", False))

    return {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "reasoning_effort": reasoning_effort,
        "enable_thinking": enable_thinking,
        "thinking_budget": thinking_budget,
        "chat_template_kwargs": chat_template_kwargs,
        "tools": tools,
        "tool_choice": tool_choice,
        "response_format": response_format,
        "stream": stream,
    }


def _build_usage_dict(
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cached_tokens: int = 0,
    reasoning_tokens: int = 0,
) -> dict[str, Any]:
    in_tok = int(input_tokens)
    out_tok = int(output_tokens)
    return {
        "input_tokens": in_tok,
        "input_tokens_details": {
            "cached_tokens": int(cached_tokens),
        },
        "output_tokens": out_tok,
        "output_tokens_details": {
            "reasoning_tokens": int(reasoning_tokens),
        },
        "total_tokens": in_tok + out_tok,
    }


def build_responses_object(
    *,
    model: str,
    text: str = "",
    reasoning: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cached_tokens: int = 0,
    reasoning_tokens: int = 0,
    response_id: str | None = None,
    status: str = "completed",
    created_at: int | None = None,
    incomplete_details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a spec-compliant OpenAI /v1/responses JSON object."""
    output_items: list[dict[str, Any]] = []

    if reasoning:
        output_items.append(
            {
                "id": f"rs_{uuid.uuid4().hex[:24]}",
                "type": "reasoning",
                "status": status,
                "summary": [{"type": "summary_text", "text": reasoning}],
            }
        )

    if text or (not tool_calls and not reasoning):
        output_items.append(
            {
                "id": f"msg_{uuid.uuid4().hex[:24]}",
                "type": "message",
                "status": status,
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": text,
                        "annotations": [],
                    }
                ],
            }
        )

    if tool_calls:
        for tc in tool_calls:
            if isinstance(tc.get("function"), dict):
                fn = tc["function"]
                name = str(fn.get("name", ""))
                raw_args = fn.get("arguments", "{}")
                call_id = str(tc.get("call_id") or tc.get("id") or f"call_{uuid.uuid4().hex[:24]}")
            else:
                name = str(tc.get("name", ""))
                raw_args = tc.get("arguments", "{}")
                call_id = str(tc.get("call_id") or tc.get("id") or f"call_{uuid.uuid4().hex[:24]}")
            args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
            item_id = str(tc.get("item_id") or f"fc_{uuid.uuid4().hex[:24]}")
            output_items.append(
                {
                    "id": item_id,
                    "type": "function_call",
                    "status": status,
                    "call_id": call_id,
                    "name": name,
                    "arguments": args_str,
                }
            )

    return {
        "id": response_id or f"resp_{uuid.uuid4().hex[:24]}",
        "object": "response",
        "created_at": int(created_at if created_at is not None else time.time()),
        "status": status,
        "model": model,
        "output": output_items,
        "output_text": text,
        "usage": _build_usage_dict(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            reasoning_tokens=reasoning_tokens,
        ),
        "incomplete_details": incomplete_details,
        "error": None,
    }


def format_responses_sse_event(event_type: str, payload: dict[str, Any]) -> bytes:
    """Encode a Responses API (event_type, payload) pair as an SSE frame."""
    return f"event: {event_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()


class ResponsesStreamEmitter:
    """Stateful SSE event emitter for the OpenAI /v1/responses streaming protocol."""

    def __init__(
        self,
        model: str,
        *,
        response_id: str | None = None,
        created_at: int | None = None,
    ) -> None:
        self.model = model
        self.response_id = response_id or f"resp_{uuid.uuid4().hex[:24]}"
        self.created_at = int(created_at if created_at is not None else time.time())
        self._seq = 0
        self._started = False
        self._completed = False

        self._output_items: list[dict[str, Any]] = []
        self._active_type: str | None = None
        self._active_output_index: int = -1
        self._active_item_id: str = ""
        self._active_call_id: str = ""
        self._active_fn_name: str = ""
        self._active_buffer: list[str] = []
        self._text_parts: list[str] = []

    def _next_seq(self) -> int:
        seq = self._seq
        self._seq += 1
        return seq

    def _envelope(self, status: str, *, usage: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "id": self.response_id,
            "object": "response",
            "created_at": self.created_at,
            "status": status,
            "model": self.model,
            "output": list(self._output_items),
            "output_text": "".join(self._text_parts),
            "usage": usage,
            "incomplete_details": None,
            "error": None,
        }

    def start(self) -> list[tuple[str, dict[str, Any]]]:
        """Emit response.created and response.in_progress events."""
        if self._started:
            return []
        self._started = True
        return [
            (
                "response.created",
                {
                    "type": "response.created",
                    "sequence_number": self._next_seq(),
                    "response": self._envelope("in_progress"),
                },
            ),
            (
                "response.in_progress",
                {
                    "type": "response.in_progress",
                    "sequence_number": self._next_seq(),
                    "response": self._envelope("in_progress"),
                },
            ),
        ]

    def _ensure_started(self) -> list[tuple[str, dict[str, Any]]]:
        return [] if self._started else self.start()

    def _close_active_item(self) -> list[tuple[str, dict[str, Any]]]:
        if self._active_type is None:
            return []

        idx = self._active_output_index
        item_id = self._active_item_id
        joined = "".join(self._active_buffer)

        if self._active_type == "reasoning":
            done_item: dict[str, Any] = {
                "id": item_id,
                "type": "reasoning",
                "status": "completed",
                "summary": [{"type": "summary_text", "text": joined}],
            }
        elif self._active_type == "message":
            done_item = {
                "id": item_id,
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": joined,
                        "annotations": [],
                    }
                ],
            }
        else:
            done_item = {
                "id": item_id,
                "type": "function_call",
                "status": "completed",
                "call_id": self._active_call_id,
                "name": self._active_fn_name,
                "arguments": joined,
            }

        self._output_items[idx] = done_item
        self._active_type = None
        self._active_output_index = -1
        self._active_item_id = ""
        self._active_call_id = ""
        self._active_fn_name = ""
        self._active_buffer = []

        return [
            (
                "response.output_item.done",
                {
                    "type": "response.output_item.done",
                    "sequence_number": self._next_seq(),
                    "output_index": idx,
                    "item": done_item,
                },
            )
        ]

    def emit_reasoning_delta(self, delta: str) -> list[tuple[str, dict[str, Any]]]:
        if not delta:
            return []
        out = self._ensure_started()
        if self._active_type != "reasoning":
            out.extend(self._close_active_item())
            item_id = f"rs_{uuid.uuid4().hex[:24]}"
            idx = len(self._output_items)
            item: dict[str, Any] = {
                "id": item_id,
                "type": "reasoning",
                "status": "in_progress",
                "summary": [],
            }
            self._output_items.append(item)
            self._active_type = "reasoning"
            self._active_output_index = idx
            self._active_item_id = item_id
            self._active_buffer = []
            out.append(
                (
                    "response.output_item.added",
                    {
                        "type": "response.output_item.added",
                        "sequence_number": self._next_seq(),
                        "output_index": idx,
                        "item": item,
                    },
                )
            )

        self._active_buffer.append(delta)
        out.append(
            (
                "response.reasoning_summary_text.delta",
                {
                    "type": "response.reasoning_summary_text.delta",
                    "sequence_number": self._next_seq(),
                    "item_id": self._active_item_id,
                    "output_index": self._active_output_index,
                    "summary_index": 0,
                    "delta": delta,
                },
            )
        )
        return out

    def emit_text_delta(self, delta: str) -> list[tuple[str, dict[str, Any]]]:
        if not delta:
            return []
        out = self._ensure_started()
        if self._active_type != "message":
            out.extend(self._close_active_item())
            item_id = f"msg_{uuid.uuid4().hex[:24]}"
            idx = len(self._output_items)
            item: dict[str, Any] = {
                "id": item_id,
                "type": "message",
                "status": "in_progress",
                "role": "assistant",
                "content": [],
            }
            self._output_items.append(item)
            self._active_type = "message"
            self._active_output_index = idx
            self._active_item_id = item_id
            self._active_buffer = []
            out.append(
                (
                    "response.output_item.added",
                    {
                        "type": "response.output_item.added",
                        "sequence_number": self._next_seq(),
                        "output_index": idx,
                        "item": item,
                    },
                )
            )

        self._active_buffer.append(delta)
        self._text_parts.append(delta)
        out.append(
            (
                "response.output_text.delta",
                {
                    "type": "response.output_text.delta",
                    "sequence_number": self._next_seq(),
                    "item_id": self._active_item_id,
                    "output_index": self._active_output_index,
                    "content_index": 0,
                    "delta": delta,
                },
            )
        )
        return out

    def start_function_call(
        self,
        name: str,
        *,
        call_id: str | None = None,
        item_id: str | None = None,
    ) -> list[tuple[str, dict[str, Any]]]:
        out = self._ensure_started()
        out.extend(self._close_active_item())
        cid = call_id or f"call_{uuid.uuid4().hex[:24]}"
        iid = item_id or f"fc_{uuid.uuid4().hex[:24]}"
        idx = len(self._output_items)
        item: dict[str, Any] = {
            "id": iid,
            "type": "function_call",
            "status": "in_progress",
            "call_id": cid,
            "name": name,
            "arguments": "",
        }
        self._output_items.append(item)
        self._active_type = "function_call"
        self._active_output_index = idx
        self._active_item_id = iid
        self._active_call_id = cid
        self._active_fn_name = name
        self._active_buffer = []
        out.append(
            (
                "response.output_item.added",
                {
                    "type": "response.output_item.added",
                    "sequence_number": self._next_seq(),
                    "output_index": idx,
                    "item": item,
                },
            )
        )
        return out

    def emit_function_call_arguments_delta(self, delta: str) -> list[tuple[str, dict[str, Any]]]:
        if not delta or self._active_type != "function_call":
            return []
        self._active_buffer.append(delta)
        return [
            (
                "response.function_call_arguments.delta",
                {
                    "type": "response.function_call_arguments.delta",
                    "sequence_number": self._next_seq(),
                    "item_id": self._active_item_id,
                    "output_index": self._active_output_index,
                    "delta": delta,
                },
            )
        ]

    def end_function_call(self) -> list[tuple[str, dict[str, Any]]]:
        if self._active_type != "function_call":
            return []
        return self._close_active_item()

    def feed_stream_events(self, events: list[StreamEvent]) -> list[tuple[str, dict[str, Any]]]:
        """Translate MATE StreamParser events directly into Responses SSE events."""
        out: list[tuple[str, dict[str, Any]]] = []
        for ev in events:
            if isinstance(ev, ThinkDelta):
                out.extend(self.emit_reasoning_delta(ev.text))
            elif isinstance(ev, TextDelta):
                out.extend(self.emit_text_delta(ev.text))
            elif isinstance(ev, ToolCallStart):
                out.extend(self.start_function_call(ev.name, call_id=ev.id))
            elif isinstance(ev, ToolCallDelta):
                out.extend(self.emit_function_call_arguments_delta(ev.arguments_delta))
            elif isinstance(ev, ToolCallEnd):
                out.extend(self.end_function_call())
        return out

    def complete(
        self,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cached_tokens: int = 0,
        reasoning_tokens: int = 0,
        status: str = "completed",
    ) -> list[tuple[str, dict[str, Any]]]:
        """Finalize any open item and emit response.completed with full usage telemetry."""
        if self._completed:
            return []
        out = self._ensure_started()
        out.extend(self._close_active_item())
        self._completed = True
        usage = _build_usage_dict(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            reasoning_tokens=reasoning_tokens,
        )
        out.append(
            (
                "response.completed",
                {
                    "type": "response.completed",
                    "sequence_number": self._next_seq(),
                    "response": self._envelope(status, usage=usage),
                },
            )
        )
        return out

    @staticmethod
    def encode_events(events: list[tuple[str, dict[str, Any]]]) -> list[bytes]:
        return [format_responses_sse_event(ev_type, payload) for ev_type, payload in events]
