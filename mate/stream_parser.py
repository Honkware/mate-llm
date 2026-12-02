"""Pure zero-torch streaming FSM for reasoning tags and structured tool calls."""
from __future__ import annotations

import codecs
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
import json
import re
from typing import Any
import uuid


@dataclass(slots=True)
class ThinkDelta:
    """Incremental chunk of reasoning content emitted inside <think>...</think>."""

    text: str


@dataclass(slots=True)
class TextDelta:
    """Incremental chunk of regular assistant text outside tags."""

    text: str


@dataclass(slots=True)
class ToolCallEvent:
    """Base event for structured tool calls."""

    index: int
    id: str


@dataclass(slots=True)
class ToolCallStart(ToolCallEvent):
    """Emitted when a structured tool call begins and its name is known."""

    name: str


@dataclass(slots=True)
class ToolCallDelta(ToolCallEvent):
    """Emitted with an incremental JSON fragment of a tool call's arguments."""

    arguments_delta: str


@dataclass(slots=True)
class ToolCallEnd(ToolCallEvent):
    """Emitted when a structured tool call completes."""

    name: str
    arguments: dict[str, Any]
    raw_arguments: str


StreamEvent = ThinkDelta | TextDelta | ToolCallStart | ToolCallDelta | ToolCallEnd


@dataclass(slots=True)
class ParsedStreamResult:
    """Aggregated output produced by running StreamParser over a full string."""

    text: str
    reasoning: str
    tool_calls: list[ToolCallEnd]


class _State(Enum):
    TEXT = "text"
    THINK = "think"
    TOOL_TAG = "tool_tag"
    FENCE = "fence"
    PASSTHROUGH_FENCE = "passthrough_fence"


_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_THINK_TAG_PAIRS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("<think>", ("</think>",)),
    ("<|channel>thought", ("<channel|>",)),
    ("<thought>", ("</thought>",)),
    ("<|thought|>", ("<|/thought|>", "</|thought|>")),
    ("<thinking>", ("</thinking>",)),
    ("<|begin_of_thought|>", ("<|end_of_thought|>",)),
    ("<|channel|>analysis<|message|>", ("<|end|>",)),
)
_THINK_OPEN_TO_CLOSE: dict[str, tuple[str, ...]] = dict(_THINK_TAG_PAIRS)
_THINK_OPEN_DELIMS: tuple[str, ...] = tuple(open_tag for open_tag, _ in _THINK_TAG_PAIRS)
_DEFAULT_START_THINK_CLOSES: tuple[str, ...] = (
    "</think>",
    "<channel|>",
    "</thought>",
    "<|/thought|>",
    "</|thought|>",
    "</thinking>",
    "<|end_of_thought|>",
)
_TOOL_OPEN = "<tool_call>"
_TOOL_CLOSE = "</tool_call>"
_FENCE_MARK = "```"
_ALLOWED_FENCE_LANGS = frozenset(("", "json", "tool_call", "tool", "function_call"))


def detect_prompt_thinking_state(prompt: str) -> tuple[bool, str | None]:
    """Return ``(start_in_thinking, matched_open_tag)`` for a rendered prompt.

    Recognizes Qwen/DeepSeek ``<think>``, Gemma 4 ``<|channel>thought``,
    ``<thought>``, ``<|thought|>``, ``<thinking>``, ``<|begin_of_thought|>``,
    and Harmony ``<|channel|>analysis<|message|>``.
    """
    stripped = prompt.rstrip()
    if not stripped:
        return False, None
    for open_tag, _ in _THINK_TAG_PAIRS:
        if stripped.endswith(open_tag):
            return True, open_tag
    return False, None

# Fast-path matcher for streaming JSON arguments inside <tool_call> when "name"
# precedes an object-valued "arguments" (or "parameters") field.
_STREAM_TOOL_HEADER_RE = re.compile(
    r'^\s*\{\s*"name"\s*:\s*("(?:[^"\\]|\\.)*")\s*,\s*"(?:arguments|parameters)"\s*:\s*(\{)'
)


def _default_call_id(index: int) -> str:
    del index
    return f"toolu_{uuid.uuid4().hex[:24]}"


def _longest_suffix_prefix(text: str, delimiters: tuple[str, ...]) -> int:
    """Return length of the longest suffix of text that is a strict prefix of any delimiter."""
    if not text or not delimiters:
        return 0
    max_possible = min(len(text), max(len(d) - 1 for d in delimiters))
    for k in range(max_possible, 0, -1):
        suffix = text[-k:]
        for delim in delimiters:
            if k < len(delim) and delim.startswith(suffix):
                return k
    return 0


def _find_earliest_delimiter(text: str, delimiters: tuple[str, ...]) -> tuple[int, str] | None:
    best_idx = -1
    best_delim = ""
    for delim in delimiters:
        idx = text.find(delim)
        if idx != -1 and (
            best_idx == -1
            or idx < best_idx
            or (idx == best_idx and len(delim) > len(best_delim))
        ):
            best_idx = idx
            best_delim = delim
    if best_idx == -1:
        return None
    return best_idx, best_delim


def _extract_single_tool_call(
    item: Any,
    *,
    require_arguments_key: bool,
) -> tuple[str, dict[str, Any], str] | None:
    if not isinstance(item, dict):
        return None

    # Support OpenAI-style wrapper {"type": "function", "function": {...}}.
    if isinstance(item.get("function"), dict) and "name" not in item:
        inner = item["function"]
        name_raw = inner.get("name")
        has_args_key = "arguments" in inner or "parameters" in inner
        args_raw = inner.get("arguments", inner.get("parameters"))
    else:
        name_raw = item.get("name")
        has_args_key = "arguments" in item or "parameters" in item
        args_raw = item.get("arguments", item.get("parameters"))

    if not isinstance(name_raw, str) or not name_raw.strip():
        return None
    if require_arguments_key and not has_args_key:
        return None

    if args_raw is None:
        args_dict: dict[str, Any] = {}
        raw_args = "{}"
    elif isinstance(args_raw, dict):
        args_dict = args_raw
        raw_args = json.dumps(args_dict, ensure_ascii=False)
    elif isinstance(args_raw, str):
        try:
            parsed = json.loads(args_raw)
        except json.JSONDecodeError:
            return None
        if not isinstance(parsed, dict):
            return None
        args_dict = parsed
        raw_args = args_raw
    else:
        return None

    return name_raw, args_dict, raw_args


def _parse_tool_call_payload(
    raw: str,
    *,
    require_arguments_key: bool,
) -> list[tuple[str, dict[str, Any], str]] | None:
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        return None

    if isinstance(obj, dict):
        one = _extract_single_tool_call(obj, require_arguments_key=require_arguments_key)
        return [one] if one is not None else None

    if isinstance(obj, list) and obj:
        results: list[tuple[str, dict[str, Any], str]] = []
        for entry in obj:
            one = _extract_single_tool_call(entry, require_arguments_key=require_arguments_key)
            if one is None:
                return None
            results.append(one)
        return results

    return None


class StreamParser:
    """Chunk-boundary-safe incremental FSM for <think> and tool-call tags.

    Processes arbitrarily split text (or UTF-8 byte) deltas and yields typed
    ThinkDelta, TextDelta, ToolCallStart, ToolCallDelta, and ToolCallEnd events.
    """

    def __init__(
        self,
        *,
        parse_thinking: bool = True,
        parse_tool_calls: bool = True,
        parse_fenced_tool_calls: bool = True,
        start_in_thinking: bool = False,
        initial_think_tag: str | None = None,
        call_id_factory: Callable[[int], str] | None = None,
    ) -> None:
        self.parse_thinking = bool(parse_thinking)
        self.parse_tool_calls = bool(parse_tool_calls)
        self.parse_fenced_tool_calls = bool(parse_fenced_tool_calls)
        self.start_in_thinking = bool(start_in_thinking)
        self.initial_think_tag = initial_think_tag
        self._call_id_factory = call_id_factory or _default_call_id
        self._utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.reset()

    def reset(self) -> None:
        self._state = (
            _State.THINK if (self.start_in_thinking and self.parse_thinking) else _State.TEXT
        )
        if self._state is _State.THINK:
            self._active_think_close: tuple[str, ...] = (
                _THINK_OPEN_TO_CLOSE.get(self.initial_think_tag, _DEFAULT_START_THINK_CLOSES)
                if self.initial_think_tag is not None
                else _DEFAULT_START_THINK_CLOSES
            )
        else:
            self._active_think_close = (_THINK_CLOSE,)
        self._buf = ""
        self._next_tool_index = 0
        self._utf8_decoder.reset()
        self._reset_tool_state()
        self._reset_fence_state()

    def _reset_tool_state(self) -> None:
        self._tool_buf = ""
        self._tool_started = False
        self._tool_active_index = 0
        self._tool_active_id = ""
        self._tool_active_name = ""
        self._tool_args_cursor = 0
        self._tool_args_depth = 0
        self._tool_args_in_str = False
        self._tool_args_escape = False
        self._tool_args_done = False
        self._tool_args_parts: list[str] = []

    def _reset_fence_state(self) -> None:
        self._fence_header_done = False
        self._fence_header = ""
        self._fence_body = ""
        self._fence_in_str = False
        self._fence_escape = False

    @property
    def state(self) -> str:
        return self._state.value

    @property
    def has_tool_calls(self) -> bool:
        return self._next_tool_index > 0

    def _text_open_delimiters(self) -> tuple[str, ...]:
        delims: list[str] = []
        if self.parse_thinking:
            delims.extend(_THINK_OPEN_DELIMS)
        if self.parse_tool_calls:
            delims.append(_TOOL_OPEN)
            if self.parse_fenced_tool_calls:
                delims.append(_FENCE_MARK)
        return tuple(delims)

    def _think_close_delimiters(self) -> tuple[str, ...]:
        if self.parse_tool_calls:
            return (*self._active_think_close, _TOOL_OPEN)
        return self._active_think_close

    def _alloc_tool_call(self) -> tuple[int, str]:
        idx = self._next_tool_index
        self._next_tool_index += 1
        return idx, str(self._call_id_factory(idx))

    def _emit_buffered_tool_calls(
        self,
        calls: list[tuple[str, dict[str, Any], str]],
        events: list[StreamEvent],
    ) -> None:
        for name, args_dict, raw_args in calls:
            idx, call_id = self._alloc_tool_call()
            events.append(ToolCallStart(index=idx, id=call_id, name=name))
            if raw_args:
                events.append(ToolCallDelta(index=idx, id=call_id, arguments_delta=raw_args))
            events.append(
                ToolCallEnd(
                    index=idx,
                    id=call_id,
                    name=name,
                    arguments=args_dict,
                    raw_arguments=raw_args,
                )
            )

    def _advance_incremental_tool_call(self, events: list[StreamEvent]) -> None:
        if not self._tool_started:
            match = _STREAM_TOOL_HEADER_RE.match(self._tool_buf)
            if match is None:
                return
            try:
                name = json.loads(match.group(1))
            except json.JSONDecodeError:
                return
            if not isinstance(name, str) or not name.strip():
                return
            idx, call_id = self._alloc_tool_call()
            self._tool_started = True
            self._tool_active_index = idx
            self._tool_active_id = call_id
            self._tool_active_name = name
            self._tool_args_cursor = match.start(2)
            self._tool_args_depth = 0
            self._tool_args_in_str = False
            self._tool_args_escape = False
            self._tool_args_done = False
            self._tool_args_parts = []
            events.append(ToolCallStart(index=idx, id=call_id, name=name))

        if self._tool_args_done:
            return

        i = self._tool_args_cursor
        n = len(self._tool_buf)
        while i < n:
            ch = self._tool_buf[i]
            if self._tool_args_in_str:
                if self._tool_args_escape:
                    self._tool_args_escape = False
                elif ch == "\\":
                    self._tool_args_escape = True
                elif ch == '"':
                    self._tool_args_in_str = False
            else:
                if ch == '"':
                    self._tool_args_in_str = True
                elif ch == "{":
                    self._tool_args_depth += 1
                elif ch == "}":
                    self._tool_args_depth -= 1
                    if self._tool_args_depth == 0:
                        i += 1
                        self._tool_args_done = True
                        break
            i += 1

        if i > self._tool_args_cursor:
            fragment = self._tool_buf[self._tool_args_cursor : i]
            self._tool_args_cursor = i
            self._tool_args_parts.append(fragment)
            events.append(
                ToolCallDelta(
                    index=self._tool_active_index,
                    id=self._tool_active_id,
                    arguments_delta=fragment,
                )
            )

    def _finalize_tool_tag(self, events: list[StreamEvent], *, closed: bool) -> None:
        self._advance_incremental_tool_call(events)
        if self._tool_started:
            raw_args = "".join(self._tool_args_parts)
            args_dict: dict[str, Any] = {}
            try:
                parsed = json.loads(raw_args)
                if isinstance(parsed, dict):
                    args_dict = parsed
            except json.JSONDecodeError:
                fallback = _parse_tool_call_payload(self._tool_buf, require_arguments_key=False)
                if fallback:
                    args_dict = fallback[0][1]
            events.append(
                ToolCallEnd(
                    index=self._tool_active_index,
                    id=self._tool_active_id,
                    name=self._tool_active_name,
                    arguments=args_dict,
                    raw_arguments=raw_args,
                )
            )
        else:
            parsed_calls = _parse_tool_call_payload(self._tool_buf, require_arguments_key=False)
            if parsed_calls is not None:
                self._emit_buffered_tool_calls(parsed_calls, events)
            else:
                raw_fallback = _TOOL_OPEN + self._tool_buf + (_TOOL_CLOSE if closed else "")
                if raw_fallback:
                    events.append(TextDelta(raw_fallback))
        self._reset_tool_state()

    def _process(self, events: list[StreamEvent]) -> None:
        while self._buf:
            if self._state is _State.TEXT:
                delims = self._text_open_delimiters()
                if not delims:
                    events.append(TextDelta(self._buf))
                    self._buf = ""
                    return

                found = _find_earliest_delimiter(self._buf, delims)
                if found is not None:
                    idx, delim = found
                    if idx > 0:
                        events.append(TextDelta(self._buf[:idx]))
                    self._buf = self._buf[idx + len(delim) :]
                    if delim in _THINK_OPEN_TO_CLOSE:
                        self._active_think_close = _THINK_OPEN_TO_CLOSE[delim]
                        self._state = _State.THINK
                    elif delim == _TOOL_OPEN:
                        self._reset_tool_state()
                        self._state = _State.TOOL_TAG
                    else:
                        self._reset_fence_state()
                        self._state = _State.FENCE
                    continue

                hold = _longest_suffix_prefix(self._buf, delims)
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    events.append(TextDelta(self._buf[:emit_len]))
                    self._buf = self._buf[emit_len:]
                return

            if self._state is _State.THINK:
                delims = self._think_close_delimiters()
                found = _find_earliest_delimiter(self._buf, delims)
                if found is not None:
                    idx, delim = found
                    if idx > 0:
                        events.append(ThinkDelta(self._buf[:idx]))
                    self._buf = self._buf[idx + len(delim) :]
                    if delim in self._active_think_close:
                        self._state = _State.TEXT
                    else:
                        self._reset_tool_state()
                        self._state = _State.TOOL_TAG
                    continue

                hold = _longest_suffix_prefix(self._buf, delims)
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    events.append(ThinkDelta(self._buf[:emit_len]))
                    self._buf = self._buf[emit_len:]
                return

            if self._state is _State.TOOL_TAG:
                idx = self._buf.find(_TOOL_CLOSE)
                if idx != -1:
                    self._tool_buf += self._buf[:idx]
                    self._buf = self._buf[idx + len(_TOOL_CLOSE) :]
                    self._finalize_tool_tag(events, closed=True)
                    self._state = _State.TEXT
                    continue

                hold = _longest_suffix_prefix(self._buf, (_TOOL_CLOSE,))
                safe_len = len(self._buf) - hold
                if safe_len > 0:
                    self._tool_buf += self._buf[:safe_len]
                    self._buf = self._buf[safe_len:]
                    self._advance_incremental_tool_call(events)
                return

            if self._state is _State.FENCE:
                if not self._fence_header_done:
                    nl_idx = self._buf.find("\n")
                    if nl_idx != -1:
                        self._fence_header += self._buf[: nl_idx + 1]
                        self._buf = self._buf[nl_idx + 1 :]
                        lang = self._fence_header.strip().lower()
                        if lang in _ALLOWED_FENCE_LANGS and _FENCE_MARK not in self._fence_header:
                            self._fence_header_done = True
                        else:
                            closed_inline = _FENCE_MARK in self._fence_header
                            events.append(TextDelta(_FENCE_MARK + self._fence_header))
                            self._reset_fence_state()
                            self._state = (
                                _State.TEXT if closed_inline else _State.PASSTHROUGH_FENCE
                            )
                        continue

                    self._fence_header += self._buf
                    self._buf = ""
                    if _FENCE_MARK in self._fence_header:
                        events.append(TextDelta(_FENCE_MARK + self._fence_header))
                        self._reset_fence_state()
                        self._state = _State.TEXT
                    elif len(self._fence_header) > 32:
                        events.append(TextDelta(_FENCE_MARK + self._fence_header))
                        self._reset_fence_state()
                        self._state = _State.PASSTHROUGH_FENCE
                    return

                i = 0
                n = len(self._buf)
                closed_fence = False
                held_back = False
                while i < n:
                    if not self._fence_in_str:
                        if self._buf.startswith(_FENCE_MARK, i):
                            self._buf = self._buf[i + len(_FENCE_MARK) :]
                            parsed_calls = _parse_tool_call_payload(
                                self._fence_body, require_arguments_key=True
                            )
                            if parsed_calls is not None:
                                self._emit_buffered_tool_calls(parsed_calls, events)
                            else:
                                events.append(
                                    TextDelta(
                                        _FENCE_MARK
                                        + self._fence_header
                                        + self._fence_body
                                        + _FENCE_MARK
                                    )
                                )
                            self._reset_fence_state()
                            self._state = _State.TEXT
                            closed_fence = True
                            break

                        rem = self._buf[i:]
                        if len(rem) < len(_FENCE_MARK) and _FENCE_MARK.startswith(rem):
                            self._buf = rem
                            held_back = True
                            break

                    ch = self._buf[i]
                    self._fence_body += ch
                    if self._fence_in_str:
                        if self._fence_escape:
                            self._fence_escape = False
                        elif ch == "\\":
                            self._fence_escape = True
                        elif ch == '"' or ch == "\n":
                            self._fence_in_str = False
                    elif ch == '"':
                        self._fence_in_str = True
                    i += 1

                if closed_fence:
                    continue
                if held_back:
                    return
                self._buf = ""
                return

            if self._state is _State.PASSTHROUGH_FENCE:
                idx = self._buf.find(_FENCE_MARK)
                if idx != -1:
                    events.append(TextDelta(self._buf[: idx + len(_FENCE_MARK)]))
                    self._buf = self._buf[idx + len(_FENCE_MARK) :]
                    self._state = _State.TEXT
                    continue

                hold = _longest_suffix_prefix(self._buf, (_FENCE_MARK,))
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    events.append(TextDelta(self._buf[:emit_len]))
                    self._buf = self._buf[emit_len:]
                return

    def feed(self, chunk: str) -> list[StreamEvent]:
        """Feed a text chunk into the FSM and return all newly emitted events."""
        if not chunk:
            return []
        self._buf += chunk
        events: list[StreamEvent] = []
        self._process(events)
        return events

    def feed_bytes(self, data: bytes) -> list[StreamEvent]:
        """Feed raw UTF-8 bytes (safe across multi-byte codepoint splits)."""
        if not data:
            return []
        decoded = self._utf8_decoder.decode(data, final=False)
        return self.feed(decoded) if decoded else []

    def flush(self) -> list[StreamEvent]:
        """Flush buffered state cleanly on EOS without losing trailing text."""
        events: list[StreamEvent] = []
        tail = self._utf8_decoder.decode(b"", final=True)
        if tail:
            self._buf += tail
            self._process(events)

        if self._state is _State.TEXT or self._state is _State.PASSTHROUGH_FENCE:
            if self._buf:
                events.append(TextDelta(self._buf))
                self._buf = ""
            self._state = _State.TEXT
        elif self._state is _State.THINK:
            if self._buf:
                events.append(ThinkDelta(self._buf))
                self._buf = ""
            self._state = _State.TEXT
        elif self._state is _State.TOOL_TAG:
            if self._buf:
                self._tool_buf += self._buf
                self._buf = ""
            self._finalize_tool_tag(events, closed=False)
            self._state = _State.TEXT
        elif self._state is _State.FENCE:
            if self._buf:
                if self._fence_header_done:
                    self._fence_body += self._buf
                else:
                    self._fence_header += self._buf
                self._buf = ""
            raw_fence = _FENCE_MARK + self._fence_header + self._fence_body
            if raw_fence:
                events.append(TextDelta(raw_fence))
            self._reset_fence_state()
            self._state = _State.TEXT

        return events


def parse_text(
    text: str,
    *,
    parse_thinking: bool = True,
    parse_tool_calls: bool = True,
    parse_fenced_tool_calls: bool = True,
    start_in_thinking: bool = False,
    initial_think_tag: str | None = None,
    call_id_factory: Callable[[int], str] | None = None,
) -> ParsedStreamResult:
    """Convenience helper that runs StreamParser over a complete string."""
    parser = StreamParser(
        parse_thinking=parse_thinking,
        parse_tool_calls=parse_tool_calls,
        parse_fenced_tool_calls=parse_fenced_tool_calls,
        start_in_thinking=start_in_thinking,
        initial_think_tag=initial_think_tag,
        call_id_factory=call_id_factory,
    )
    events = parser.feed(text)
    events.extend(parser.flush())

    text_parts: list[str] = []
    think_parts: list[str] = []
    tool_calls: list[ToolCallEnd] = []
    for ev in events:
        if isinstance(ev, TextDelta):
            text_parts.append(ev.text)
        elif isinstance(ev, ThinkDelta):
            think_parts.append(ev.text)
        elif isinstance(ev, ToolCallEnd):
            tool_calls.append(ev)
    return ParsedStreamResult(
        text="".join(text_parts),
        reasoning="".join(think_parts),
        tool_calls=tool_calls,
    )
