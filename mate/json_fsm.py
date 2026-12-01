"""Zero-dependency incremental JSON and JSON-Schema finite-state machines.

Implements the exact BitsetFSM interface expected by ``mate.server``
(``allowed_bitset``, ``allowed_tokens``, ``advance``, ``snapshot``, ``restore``,
``is_complete``, and ``finished``) with cached per-tokenizer vocabulary
classification so per-step logit masking runs in microseconds.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Sequence
import importlib.util
from typing import Any
import weakref

import numpy as np

# Parser modes
_S_START = 0
_S_OBJ_OPEN = 1
_S_OBJ_KEY = 2
_S_OBJ_COLON = 3
_S_VALUE = 4
_S_ARR_OPEN = 5
_S_AFTER_VALUE = 6
_S_IN_STRING = 7
_S_IN_NUMBER = 8
_S_IN_LITERAL = 9
_S_DONE = 10

# Number sub-stages
_N_SIGN = 0
_N_ZERO = 1
_N_INT = 2
_N_DOT = 3
_N_FRAC = 4
_N_EXP = 5
_N_EXP_SIGN = 6
_N_EXP_DIG = 7

_NUM_COMPLETE_STAGES = frozenset((_N_ZERO, _N_INT, _N_FRAC, _N_EXP_DIG))
_WS_CHARS = frozenset((" ", "\t", "\r", "\n"))
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
_ESC_SIMPLE = frozenset(('"', "\\", "/", "b", "f", "n", "r", "t"))
_DIGITS = frozenset("0123456789")
_POS_DIGITS = frozenset("123456789")
_LIT_REMS = ("rue", "ue", "e", "alse", "lse", "se", "ull", "ll", "l")

# Compact immutable state:
# (mode, stack, in_escape, unicode_rem, is_key, num_stage, lit_rem)
_JsonState = tuple[int, tuple[str, ...], bool, int, bool, int, str]


def _pack_bitset(token_ids: Iterable[int], vocab_size: int) -> np.ndarray:
    """Pack token IDs into a little-endian uint8 bitset matching mate.server."""
    v = max(0, int(vocab_size))
    n_bytes = max(1, (v + 7) // 8)
    bs = np.zeros((n_bytes,), dtype=np.uint8)
    for raw_tid in token_ids:
        tid = int(raw_tid)
        if 0 <= tid < v:
            bs[tid >> 3] |= np.uint8(1 << (tid & 7))
    return bs


def _fit_bitset(bitset: np.ndarray, vocab_size: int | None) -> np.ndarray:
    if vocab_size is None:
        return bitset
    v = max(0, int(vocab_size))
    n_bytes = max(1, (v + 7) // 8)
    if bitset.size == n_bytes:
        return bitset
    if bitset.size > n_bytes:
        return np.ascontiguousarray(bitset[:n_bytes])
    padded = np.zeros((n_bytes,), dtype=np.uint8)
    padded[: bitset.size] = bitset
    return padded


def _step_json_char(
    state: _JsonState,
    ch: str,
    *,
    int_only: bool = False,
) -> _JsonState | None:
    """Advance an RFC 8259 JSON parser state by one character, or return None if invalid."""
    mode, stack, in_esc, uni_rem, is_key, num_stage, lit_rem = state

    if mode == _S_IN_STRING:
        if uni_rem > 0:
            if ch not in _HEX_CHARS:
                return None
            return (_S_IN_STRING, stack, False, uni_rem - 1, is_key, 0, "")
        if in_esc:
            if ch == "u":
                return (_S_IN_STRING, stack, False, 4, is_key, 0, "")
            if ch in _ESC_SIMPLE:
                return (_S_IN_STRING, stack, False, 0, is_key, 0, "")
            return None
        if ch == '"':
            if is_key:
                return (_S_OBJ_COLON, stack, False, 0, False, 0, "")
            nxt_mode = _S_AFTER_VALUE if stack else _S_DONE
            return (nxt_mode, stack, False, 0, False, 0, "")
        if ch == "\\":
            return (_S_IN_STRING, stack, True, 0, is_key, 0, "")
        if ord(ch) < 0x20:
            return None
        return state

    if mode == _S_IN_NUMBER:
        if num_stage == _N_SIGN:
            if ch == "0":
                return (_S_IN_NUMBER, stack, False, 0, False, _N_ZERO, "")
            if ch in _POS_DIGITS:
                return (_S_IN_NUMBER, stack, False, 0, False, _N_INT, "")
            return None
        if num_stage == _N_ZERO:
            if not int_only and ch == ".":
                return (_S_IN_NUMBER, stack, False, 0, False, _N_DOT, "")
            if not int_only and ch in ("e", "E"):
                return (_S_IN_NUMBER, stack, False, 0, False, _N_EXP, "")
            # Fall through to terminate number
        elif num_stage == _N_INT:
            if ch in _DIGITS:
                return state
            if not int_only and ch == ".":
                return (_S_IN_NUMBER, stack, False, 0, False, _N_DOT, "")
            if not int_only and ch in ("e", "E"):
                return (_S_IN_NUMBER, stack, False, 0, False, _N_EXP, "")
        elif num_stage == _N_DOT:
            if ch in _DIGITS:
                return (_S_IN_NUMBER, stack, False, 0, False, _N_FRAC, "")
            return None
        elif num_stage == _N_FRAC:
            if ch in _DIGITS:
                return state
            if ch in ("e", "E"):
                return (_S_IN_NUMBER, stack, False, 0, False, _N_EXP, "")
        elif num_stage == _N_EXP:
            if ch in ("+", "-"):
                return (_S_IN_NUMBER, stack, False, 0, False, _N_EXP_SIGN, "")
            if ch in _DIGITS:
                return (_S_IN_NUMBER, stack, False, 0, False, _N_EXP_DIG, "")
            return None
        elif num_stage == _N_EXP_SIGN:
            if ch in _DIGITS:
                return (_S_IN_NUMBER, stack, False, 0, False, _N_EXP_DIG, "")
            return None
        elif num_stage == _N_EXP_DIG:
            if ch in _DIGITS:
                return state

        # Number must terminate here on delimiter or whitespace
        if num_stage in _NUM_COMPLETE_STAGES:
            term_mode = _S_AFTER_VALUE if stack else _S_DONE
            return _step_json_char((term_mode, stack, False, 0, False, 0, ""), ch)
        return None

    if mode == _S_IN_LITERAL:
        if not lit_rem or ch != lit_rem[0]:
            return None
        rem = lit_rem[1:]
        if not rem:
            nxt_mode = _S_AFTER_VALUE if stack else _S_DONE
            return (nxt_mode, stack, False, 0, False, 0, "")
        return (_S_IN_LITERAL, stack, False, 0, False, 0, rem)

    # All remaining structural modes ignore whitespace
    if ch in _WS_CHARS:
        return state

    if mode == _S_START:
        if ch == "{":
            return (_S_OBJ_OPEN, stack + ("{",), False, 0, False, 0, "")
        return None

    if mode == _S_OBJ_OPEN:
        if ch == "}":
            new_stack = stack[:-1]
            nxt_mode = _S_AFTER_VALUE if new_stack else _S_DONE
            return (nxt_mode, new_stack, False, 0, False, 0, "")
        if ch == '"':
            return (_S_IN_STRING, stack, False, 0, True, 0, "")
        return None

    if mode == _S_OBJ_KEY:
        if ch == '"':
            return (_S_IN_STRING, stack, False, 0, True, 0, "")
        return None

    if mode == _S_OBJ_COLON:
        if ch == ":":
            return (_S_VALUE, stack, False, 0, False, 0, "")
        return None

    if mode == _S_ARR_OPEN:
        if ch == "]":
            new_stack = stack[:-1]
            nxt_mode = _S_AFTER_VALUE if new_stack else _S_DONE
            return (nxt_mode, new_stack, False, 0, False, 0, "")
        # Otherwise expect a value
        mode = _S_VALUE

    if mode == _S_VALUE:
        if ch == "{":
            return (_S_OBJ_OPEN, stack + ("{",), False, 0, False, 0, "")
        if ch == "[":
            return (_S_ARR_OPEN, stack + ("[",), False, 0, False, 0, "")
        if ch == '"':
            return (_S_IN_STRING, stack, False, 0, False, 0, "")
        if ch == "-":
            return (_S_IN_NUMBER, stack, False, 0, False, _N_SIGN, "")
        if ch == "0":
            return (_S_IN_NUMBER, stack, False, 0, False, _N_ZERO, "")
        if ch in _POS_DIGITS:
            return (_S_IN_NUMBER, stack, False, 0, False, _N_INT, "")
        if ch == "t":
            return (_S_IN_LITERAL, stack, False, 0, False, 0, "rue")
        if ch == "f":
            return (_S_IN_LITERAL, stack, False, 0, False, 0, "alse")
        if ch == "n":
            return (_S_IN_LITERAL, stack, False, 0, False, 0, "ull")
        return None

    if mode == _S_AFTER_VALUE:
        if not stack:
            return None
        top = stack[-1]
        if ch == ",":
            nxt = _S_OBJ_KEY if top == "{" else _S_VALUE
            return (nxt, stack, False, 0, False, 0, "")
        if ch == "}" and top == "{":
            new_stack = stack[:-1]
            nxt_mode = _S_AFTER_VALUE if new_stack else _S_DONE
            return (nxt_mode, new_stack, False, 0, False, 0, "")
        if ch == "]" and top == "[":
            new_stack = stack[:-1]
            nxt_mode = _S_AFTER_VALUE if new_stack else _S_DONE
            return (nxt_mode, new_stack, False, 0, False, 0, "")
        return None

    # _S_DONE: only whitespace (already handled above)
    return None


def _step_json_text(
    state: _JsonState,
    text: str,
    *,
    int_only: bool = False,
) -> _JsonState | None:
    cur: _JsonState | None = state
    for ch in text:
        if cur is None:
            return None
        cur = _step_json_char(cur, ch, int_only=int_only)
    return cur


def _extract_tokenizer_vocab(tokenizer: Any) -> tuple[int, list[str], frozenset[int]]:
    """Extract (vocab_size, token_texts, eos_ids) from HF, tiktoken, or mock tokenizers."""
    eos_ids: set[int] = set()
    raw_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(raw_eos, (list, tuple, set)):
        for item in raw_eos:
            if isinstance(item, int) and not isinstance(item, bool) and item >= 0:
                eos_ids.add(int(item))
    elif isinstance(raw_eos, int) and not isinstance(raw_eos, bool) and raw_eos >= 0:
        eos_ids.add(int(raw_eos))

    special_ids: set[int] = set(eos_ids)
    for attr in ("bos_token_id", "pad_token_id", "unk_token_id", "sep_token_id", "cls_token_id"):
        val = getattr(tokenizer, attr, None)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            special_ids.add(int(val))
    all_special = getattr(tokenizer, "all_special_ids", None)
    if isinstance(all_special, (list, tuple, set)):
        for item in all_special:
            if isinstance(item, int) and not isinstance(item, bool) and item >= 0:
                special_ids.add(int(item))

    vocab_dict: dict[str, int] | None = None
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if callable(get_vocab):
        try:
            raw_v = get_vocab()
            if isinstance(raw_v, dict):
                vocab_dict = raw_v
        except Exception:
            vocab_dict = None

    vocab_size = 0
    raw_vs = getattr(tokenizer, "vocab_size", None)
    if isinstance(raw_vs, int) and raw_vs > 0:
        vocab_size = max(vocab_size, raw_vs)
    try:
        vocab_size = max(vocab_size, int(len(tokenizer)))
    except Exception:
        pass
    if vocab_dict:
        for tid in vocab_dict.values():
            if isinstance(tid, int) and tid + 1 > vocab_size:
                vocab_size = tid + 1

    texts = [""] * vocab_size
    decode_fn = getattr(tokenizer, "decode", None)
    use_direct_decode = callable(decode_fn) and vocab_size <= 8192

    if vocab_dict and not use_direct_decode:
        for tok_str, raw_tid in vocab_dict.items():
            if not isinstance(raw_tid, int) or not (0 <= raw_tid < vocab_size):
                continue
            if raw_tid in special_ids or not isinstance(tok_str, str):
                continue
            # Normalize common GPT-2/Llama/SentencePiece BPE whitespace markers.
            if "\u0120" in tok_str or "\u010a" in tok_str or "\u0109" in tok_str:
                norm = tok_str.replace("\u0120", " ").replace("\u010a", "\n").replace("\u0109", "\t")
            elif "\u2581" in tok_str:
                norm = tok_str.replace("\u2581", " ")
            else:
                norm = tok_str
            texts[raw_tid] = norm
    elif callable(decode_fn):
        accepts_skip = True
        for tid in range(vocab_size):
            if tid in special_ids:
                continue
            try:
                if accepts_skip:
                    try:
                        s = decode_fn([tid], skip_special_tokens=False)
                    except TypeError:
                        accepts_skip = False
                        s = decode_fn([tid])
                else:
                    s = decode_fn([tid])
                if isinstance(s, str):
                    texts[tid] = s
            except Exception:
                continue
    elif vocab_dict:
        for tok_str, raw_tid in vocab_dict.items():
            if isinstance(raw_tid, int) and 0 <= raw_tid < vocab_size and raw_tid not in special_ids:
                if isinstance(tok_str, str):
                    texts[raw_tid] = tok_str

    return vocab_size, texts, frozenset(eos_ids)


class _VocabIndex:
    """Pre-classified tokenizer vocabulary with cached token sets and uint8 bitsets."""

    __slots__ = (
        "vocab_size",
        "texts",
        "eos_ids",
        "eos_bs",
        "ws_ids",
        "ws_bs",
        "done_ids",
        "done_bs",
        "str_body_ids",
        "str_body_bs",
        "str_key_ids",
        "str_key_bs",
        "str_val_ids",
        "str_val_bs",
        "esc_ids",
        "esc_bs",
        "hex_ids",
        "hex_bs",
        "start_obj_ids",
        "start_obj_bs",
        "obj_open_key_ids",
        "obj_open_key_bs",
        "obj_open_close_ids",
        "obj_open_close_bs",
        "obj_key_ids",
        "obj_key_bs",
        "obj_colon_ids",
        "obj_colon_bs",
        "arr_close_ids",
        "arr_close_bs",
        "after_obj_comma_ids",
        "after_obj_comma_bs",
        "after_obj_close_ids",
        "after_obj_close_bs",
        "after_arr_comma_ids",
        "after_arr_comma_bs",
        "after_arr_close_ids",
        "after_arr_close_bs",
        "val_type_ids",
        "val_type_bs",
        "val_any_ids",
        "val_any_bs",
        "num_ids",
        "num_bs",
        "lit_ids",
        "lit_bs",
        "str_by_first",
        "quote_open_by_first",
    )

    def __init__(self, tokenizer: Any) -> None:
        vocab_size, texts, eos_ids = _extract_tokenizer_vocab(tokenizer)
        self.vocab_size = vocab_size
        self.texts = texts
        self.eos_ids = eos_ids
        self.eos_bs = _pack_bitset(eos_ids, vocab_size)

        ws_list: list[int] = []
        str_body_list: list[int] = []
        str_special_cands: list[int] = []
        esc_cands: list[int] = []
        hex_cands: list[int] = []
        by_stripped_first: dict[str, list[int]] = {}
        str_by_first: dict[str, list[int]] = {}

        for tid, s in enumerate(texts):
            if not s:
                continue
            if all(c in _WS_CHARS for c in s):
                ws_list.append(tid)
                continue

            has_ctrl = False
            has_q_or_bs = False
            for ch in s:
                o = ord(ch)
                if o < 0x20:
                    has_ctrl = True
                    break
                if ch == '"' or ch == "\\":
                    has_q_or_bs = True

            if not has_ctrl:
                if not has_q_or_bs:
                    str_body_list.append(tid)
                    str_by_first.setdefault(s[0], []).append(tid)
                else:
                    str_special_cands.append(tid)
                    str_by_first.setdefault(s[0], []).append(tid)

            ch0 = s[0]
            if ch0 in _ESC_SIMPLE or ch0 == "u":
                esc_cands.append(tid)
            if ch0 in _HEX_CHARS:
                hex_cands.append(tid)

            stripped = s.lstrip(" \t\r\n")
            if stripped:
                by_stripped_first.setdefault(stripped[0], []).append(tid)

        self.str_by_first = str_by_first
        self.ws_ids = frozenset(ws_list)
        self.ws_bs = _pack_bitset(ws_list, vocab_size)
        self.done_ids = self.ws_ids | self.eos_ids
        self.done_bs = np.bitwise_or(self.ws_bs, self.eos_bs)
        self.str_body_ids = frozenset(str_body_list)
        self.str_body_bs = _pack_bitset(str_body_list, vocab_size)

        def _filter(
            state: _JsonState,
            cands: Iterable[int],
            *,
            include_ws: bool = False,
            int_only: bool = False,
        ) -> tuple[frozenset[int], np.ndarray]:
            out: list[int] = list(ws_list) if include_ws else []
            for tid in cands:
                if _step_json_text(state, texts[tid], int_only=int_only) is not None:
                    out.append(tid)
            fs = frozenset(out)
            return fs, _pack_bitset(fs, vocab_size)

        def _cands_for(chars: str) -> list[int]:
            out: list[int] = []
            for ch in chars:
                out.extend(by_stripped_first.get(ch, ()))
            return out

        # String states
        key_str_st: _JsonState = (_S_IN_STRING, ("{",), False, 0, True, 0, "")
        key_spec_ids, key_spec_bs = _filter(key_str_st, str_special_cands)
        self.str_key_ids = self.str_body_ids | key_spec_ids
        self.str_key_bs = np.bitwise_or(self.str_body_bs, key_spec_bs)

        self.str_val_ids: dict[str, frozenset[int]] = {}
        self.str_val_bs: dict[str, np.ndarray] = {}
        for ctx, st_stack in (("{", ("{",)), ("[", ("[",)), ("", ())):
            st: _JsonState = (_S_IN_STRING, st_stack, False, 0, False, 0, "")
            sp_ids, sp_bs = _filter(st, str_special_cands)
            self.str_val_ids[ctx] = self.str_body_ids | sp_ids
            self.str_val_bs[ctx] = np.bitwise_or(self.str_body_bs, sp_bs)

        esc_st: _JsonState = (_S_IN_STRING, ("{",), True, 0, False, 0, "")
        self.esc_ids, self.esc_bs = _filter(esc_st, esc_cands)

        self.hex_ids: dict[int, frozenset[int]] = {}
        self.hex_bs: dict[int, np.ndarray] = {}
        for rem in (1, 2, 3, 4):
            hst: _JsonState = (_S_IN_STRING, ("{",), False, rem, False, 0, "")
            self.hex_ids[rem], self.hex_bs[rem] = _filter(hst, hex_cands)

        # Structural states
        start_st: _JsonState = (_S_START, (), False, 0, False, 0, "")
        self.start_obj_ids, self.start_obj_bs = _filter(start_st, _cands_for("{"), include_ws=True)

        obj_open_st: _JsonState = (_S_OBJ_OPEN, ("{",), False, 0, False, 0, "")
        self.obj_open_key_ids, self.obj_open_key_bs = _filter(
            obj_open_st, _cands_for('"'), include_ws=True
        )
        self.obj_open_close_ids, self.obj_open_close_bs = _filter(
            obj_open_st, _cands_for("}"), include_ws=True
        )

        obj_key_st: _JsonState = (_S_OBJ_KEY, ("{",), False, 0, False, 0, "")
        self.obj_key_ids, self.obj_key_bs = _filter(obj_key_st, _cands_for('"'), include_ws=True)

        # Index quote-opening tokens by first character after the opening quote for schema key/enum checks
        q_by_first: dict[str, list[int]] = {}
        for tid in self.obj_key_ids:
            if tid in self.ws_ids:
                continue
            s = texts[tid].lstrip(" \t\r\n")
            if s.startswith('"'):
                after_q = s[1:]
                key_ch = after_q[0] if after_q else ""
                q_by_first.setdefault(key_ch, []).append(tid)
        self.quote_open_by_first = q_by_first

        obj_colon_st: _JsonState = (_S_OBJ_COLON, ("{",), False, 0, False, 0, "")
        self.obj_colon_ids, self.obj_colon_bs = _filter(
            obj_colon_st, _cands_for(":"), include_ws=True
        )

        arr_open_st: _JsonState = (_S_ARR_OPEN, ("[",), False, 0, False, 0, "")
        self.arr_close_ids, self.arr_close_bs = _filter(
            arr_open_st, _cands_for("]"), include_ws=True
        )

        after_obj_st: _JsonState = (_S_AFTER_VALUE, ("{",), False, 0, False, 0, "")
        self.after_obj_comma_ids, self.after_obj_comma_bs = _filter(
            after_obj_st, _cands_for(","), include_ws=True
        )
        self.after_obj_close_ids, self.after_obj_close_bs = _filter(
            after_obj_st, _cands_for("}"), include_ws=True
        )

        after_arr_st: _JsonState = (_S_AFTER_VALUE, ("[",), False, 0, False, 0, "")
        self.after_arr_comma_ids, self.after_arr_comma_bs = _filter(
            after_arr_st, _cands_for(","), include_ws=True
        )
        self.after_arr_close_ids, self.after_arr_close_bs = _filter(
            after_arr_st, _cands_for("]"), include_ws=True
        )

        # Value start buckets by (json_type, container_ctx)
        self.val_type_ids: dict[tuple[str, str], frozenset[int]] = {}
        self.val_type_bs: dict[tuple[str, str], np.ndarray] = {}
        self.val_any_ids: dict[str, frozenset[int]] = {}
        self.val_any_bs: dict[str, np.ndarray] = {}

        type_lead_chars: dict[str, str] = {
            "object": "{",
            "array": "[",
            "string": '"',
            "number": "-0123456789",
            "integer": "-0123456789",
            "boolean": "tf",
            "null": "n",
        }
        for ctx, st_stack in (("{", ("{",)), ("[", ("[",)), ("", ())):
            val_st: _JsonState = (_S_VALUE, st_stack, False, 0, False, 0, "")
            any_ids: set[int] = set(ws_list)
            any_bs = self.ws_bs.copy()
            for jtype, lead in type_lead_chars.items():
                t_ids, t_bs = _filter(
                    val_st,
                    _cands_for(lead),
                    include_ws=True,
                    int_only=(jtype == "integer"),
                )
                self.val_type_ids[(jtype, ctx)] = t_ids
                self.val_type_bs[(jtype, ctx)] = t_bs
                if jtype != "integer":
                    any_ids.update(t_ids)
                    np.bitwise_or(any_bs, t_bs, out=any_bs)
            self.val_any_ids[ctx] = frozenset(any_ids)
            self.val_any_bs[ctx] = any_bs

        # Number continuation buckets by (num_stage, ctx, int_only)
        self.num_ids: dict[tuple[int, str, bool], frozenset[int]] = {}
        self.num_bs: dict[tuple[int, str, bool], np.ndarray] = {}
        num_cand_chars_by_stage = {
            _N_SIGN: "0123456789",
            _N_ZERO: ".eE,}]",
            _N_INT: "0123456789.eE,}]",
            _N_DOT: "0123456789",
            _N_FRAC: "0123456789eE,}]",
            _N_EXP: "+-0123456789",
            _N_EXP_SIGN: "0123456789",
            _N_EXP_DIG: "0123456789,}]",
        }
        for stage, lead in num_cand_chars_by_stage.items():
            # Tokens starting directly (no leading ws) vs whitespace for terminating numbers
            direct_cands: list[int] = []
            for ch in lead:
                for tid in by_stripped_first.get(ch, ()):
                    if texts[tid] and texts[tid][0] == ch:
                        direct_cands.append(tid)
            can_term = stage in _NUM_COMPLETE_STAGES
            for ctx, st_stack in (("{", ("{",)), ("[", ("[",)), ("", ())):
                nst: _JsonState = (_S_IN_NUMBER, st_stack, False, 0, False, stage, "")
                for int_only in (False, True):
                    if int_only and stage in (_N_DOT, _N_FRAC, _N_EXP, _N_EXP_SIGN, _N_EXP_DIG):
                        continue
                    n_ids, n_bs = _filter(
                        nst,
                        direct_cands,
                        include_ws=can_term,
                        int_only=int_only,
                    )
                    if can_term and ctx == "":
                        n_ids = n_ids | self.eos_ids
                        n_bs = np.bitwise_or(n_bs, self.eos_bs)
                    self.num_ids[(stage, ctx, int_only)] = n_ids
                    self.num_bs[(stage, ctx, int_only)] = n_bs

        # Literal continuation buckets by (lit_rem, ctx)
        self.lit_ids: dict[tuple[str, str], frozenset[int]] = {}
        self.lit_bs: dict[tuple[str, str], np.ndarray] = {}
        for rem in _LIT_REMS:
            ch0 = rem[0]
            direct_cands = [
                tid
                for tid in by_stripped_first.get(ch0, ())
                if texts[tid] and texts[tid][0] == ch0
            ]
            for ctx, st_stack in (("{", ("{",)), ("[", ("[",)), ("", ())):
                lst: _JsonState = (_S_IN_LITERAL, st_stack, False, 0, False, 0, rem)
                self.lit_ids[(rem, ctx)], self.lit_bs[(rem, ctx)] = _filter(lst, direct_cands)


# Bounded LRU cache keyed by (id(tokenizer), vocab_size) with weakref liveness check.
_VOCAB_INDEX_CACHE: OrderedDict[tuple[int, int], tuple[Any, _VocabIndex]] = OrderedDict()
_VOCAB_INDEX_CACHE_MAX = 16


def _get_vocab_index(tokenizer: Any) -> _VocabIndex:
    raw_vs = getattr(tokenizer, "vocab_size", 0)
    if not isinstance(raw_vs, int) or raw_vs <= 0:
        try:
            raw_vs = int(len(tokenizer))
        except Exception:
            raw_vs = 0
    key = (id(tokenizer), int(raw_vs))
    cached = _VOCAB_INDEX_CACHE.get(key)
    if cached is not None:
        ref, idx = cached
        if ref is None or ref() is tokenizer:
            _VOCAB_INDEX_CACHE.move_to_end(key)
            return idx
        del _VOCAB_INDEX_CACHE[key]

    idx = _VocabIndex(tokenizer)
    try:
        ref: Any = weakref.ref(tokenizer)
    except TypeError:
        ref = None
    _VOCAB_INDEX_CACHE[key] = (ref, idx)
    while len(_VOCAB_INDEX_CACHE) > _VOCAB_INDEX_CACHE_MAX:
        _VOCAB_INDEX_CACHE.popitem(last=False)
    return idx


class JsonObjectFSM:
    """Zero-dependency incremental JSON object FSM compatible with mate.server.BitsetFSM."""

    def __init__(self, tokenizer: Any, root_type: str = "object") -> None:
        self._idx = _get_vocab_index(tokenizer)
        self.vocab_size = self._idx.vocab_size
        self._root_type = root_type
        if root_type == "object":
            self._state: _JsonState = (_S_START, (), False, 0, False, 0, "")
        else:
            self._state = (_S_VALUE, (), False, 0, False, 0, "")

    @property
    def finished(self) -> bool:
        return self.is_complete()

    def is_complete(self) -> bool:
        mode, stack, _, _, _, num_stage, _ = self._state
        if mode == _S_DONE:
            return True
        if mode == _S_IN_NUMBER and not stack and num_stage in _NUM_COMPLETE_STAGES:
            return True
        return False

    def snapshot(self) -> Any:
        return self._state

    def restore(self, saved_state: Any) -> None:
        self._state = saved_state

    def _ctx(self) -> str:
        stack = self._state[1]
        return stack[-1] if stack else ""

    def _allowed_pair(self) -> tuple[frozenset[int], np.ndarray]:
        mode, stack, in_esc, uni_rem, is_key, num_stage, lit_rem = self._state
        idx = self._idx
        ctx = stack[-1] if stack else ""

        if mode == _S_START:
            return idx.start_obj_ids, idx.start_obj_bs
        if mode == _S_OBJ_OPEN:
            return (
                idx.obj_open_key_ids | idx.obj_open_close_ids,
                np.bitwise_or(idx.obj_open_key_bs, idx.obj_open_close_bs),
            )
        if mode == _S_OBJ_KEY:
            return idx.obj_key_ids, idx.obj_key_bs
        if mode == _S_OBJ_COLON:
            return idx.obj_colon_ids, idx.obj_colon_bs
        if mode == _S_VALUE:
            return idx.val_any_ids[ctx], idx.val_any_bs[ctx]
        if mode == _S_ARR_OPEN:
            return (
                idx.val_any_ids["["] | idx.arr_close_ids,
                np.bitwise_or(idx.val_any_bs["["], idx.arr_close_bs),
            )
        if mode == _S_AFTER_VALUE:
            if ctx == "{":
                return (
                    idx.after_obj_comma_ids | idx.after_obj_close_ids,
                    np.bitwise_or(idx.after_obj_comma_bs, idx.after_obj_close_bs),
                )
            return (
                idx.after_arr_comma_ids | idx.after_arr_close_ids,
                np.bitwise_or(idx.after_arr_comma_bs, idx.after_arr_close_bs),
            )
        if mode == _S_IN_STRING:
            if uni_rem > 0:
                return idx.hex_ids[uni_rem], idx.hex_bs[uni_rem]
            if in_esc:
                return idx.esc_ids, idx.esc_bs
            if is_key:
                return idx.str_key_ids, idx.str_key_bs
            return idx.str_val_ids[ctx], idx.str_val_bs[ctx]
        if mode == _S_IN_NUMBER:
            return idx.num_ids[(num_stage, ctx, False)], idx.num_bs[(num_stage, ctx, False)]
        if mode == _S_IN_LITERAL:
            return idx.lit_ids[(lit_rem, ctx)], idx.lit_bs[(lit_rem, ctx)]
        return idx.done_ids, idx.done_bs

    def allowed_tokens(self) -> frozenset[int]:
        ids, _ = self._allowed_pair()
        return ids

    def allowed_bitset(self, vocab_size: int | None = None) -> np.ndarray:
        _, bs = self._allowed_pair()
        return _fit_bitset(bs, vocab_size)

    def advance(self, token_id: int) -> None:
        tid = int(token_id)
        if tid in self._idx.eos_ids:
            if self.is_complete():
                self._state = (_S_DONE, (), False, 0, False, 0, "")
            return
        if not (0 <= tid < self.vocab_size):
            return
        text = self._idx.texts[tid]
        if not text:
            return
        nxt = _step_json_text(self._state, text)
        if nxt is not None:
            self._state = nxt


class JsonSchemaFSM(JsonObjectFSM):
    """JSON-Schema constrained FSM enforcing object keys, required fields, types, and enums."""

    def __init__(self, tokenizer: Any, schema: dict[str, Any]) -> None:
        self._schema = dict(schema) if isinstance(schema, dict) else {}
        raw_root = self._schema.get("type", "object")
        root_type = raw_root if isinstance(raw_root, str) else "object"
        super().__init__(tokenizer, root_type=root_type)

        raw_props = self._schema.get("properties")
        self._properties: dict[str, dict[str, Any]] = (
            {str(k): (v if isinstance(v, dict) else {}) for k, v in raw_props.items()}
            if isinstance(raw_props, dict)
            else {}
        )
        raw_req = self._schema.get("required")
        self._required: frozenset[str] = (
            frozenset(str(k) for k in raw_req)
            if isinstance(raw_req, (list, tuple, set))
            else frozenset()
        )
        self._restrict_keys: bool = bool(self._properties) and (
            self._schema.get("additionalProperties") is not True
        )

        # Schema tracking state (immutable fields for O(1) snapshot/restore)
        self._seen_keys: frozenset[str] = frozenset()
        self._current_key: str | None = None
        self._cur_str: str = ""
        self._prefix_cache: dict[tuple[Any, ...], tuple[frozenset[int], np.ndarray]] = {}

    def snapshot(self) -> Any:
        return (self._state, self._seen_keys, self._current_key, self._cur_str)

    def restore(self, saved_state: Any) -> None:
        self._state, self._seen_keys, self._current_key, self._cur_str = saved_state

    def is_complete(self) -> bool:
        if not super().is_complete():
            return False
        if self._root_type == "object" and self._required:
            return self._required.issubset(self._seen_keys)
        return True

    def _remaining_keys(self) -> tuple[str, ...]:
        if not self._restrict_keys:
            return ()
        return tuple(k for k in self._properties if k not in self._seen_keys)

    def _active_prop_schema(self) -> dict[str, Any] | None:
        if len(self._state[1]) == 1 and self._state[1][0] == "{" and self._current_key is not None:
            return self._properties.get(self._current_key)
        return None

    def _active_allowed_types(self, prop: dict[str, Any] | None) -> tuple[str, ...]:
        if not prop:
            return ()
        if "enum" in prop and isinstance(prop["enum"], list) and prop["enum"]:
            types: list[str] = []
            for val in prop["enum"]:
                if isinstance(val, bool):
                    t = "boolean"
                elif val is None:
                    t = "null"
                elif isinstance(val, int):
                    t = "integer"
                elif isinstance(val, float):
                    t = "number"
                elif isinstance(val, str):
                    t = "string"
                elif isinstance(val, list):
                    t = "array"
                elif isinstance(val, dict):
                    t = "object"
                else:
                    continue
                if t not in types:
                    types.append(t)
            return tuple(types)
        raw_t = prop.get("type")
        if isinstance(raw_t, str):
            return (raw_t,)
        if isinstance(raw_t, list):
            return tuple(str(x) for x in raw_t if isinstance(x, str))
        return ()

    def _active_string_enum(self, prop: dict[str, Any] | None) -> tuple[str, ...] | None:
        if not prop or "enum" not in prop or not isinstance(prop["enum"], list):
            return None
        strs = tuple(v for v in prop["enum"] if isinstance(v, str))
        return strs if strs else None

    def _filter_quote_open_for_strings(
        self,
        targets: tuple[str, ...],
        state: _JsonState,
        include_ws: bool = True,
    ) -> tuple[frozenset[int], np.ndarray]:
        cache_key = ("qopen", targets, state[0], state[1], include_ws)
        cached = self._prefix_cache.get(cache_key)
        if cached is not None:
            return cached

        idx = self._idx
        target_set = set(targets)
        first_chars = {""} | {t[0] for t in targets if t}
        cands: list[int] = []
        for ch in first_chars:
            cands.extend(idx.quote_open_by_first.get(ch, ()))

        out: list[int] = list(idx.ws_ids) if include_ws else []
        for tid in cands:
            s = idx.texts[tid]
            stripped = s.lstrip(" \t\r\n")
            if not stripped.startswith('"'):
                continue
            body = stripped[1:]
            # Walk string body until closing quote or end of token
            q_pos = body.find('"')
            if q_pos < 0:
                if "\\" in body:
                    continue
                if any(t.startswith(body) for t in targets):
                    if _step_json_text(state, s) is not None:
                        out.append(tid)
            else:
                literal_str = body[:q_pos]
                if literal_str in target_set and _step_json_text(state, s) is not None:
                    out.append(tid)

        fs = frozenset(out)
        pair = (fs, _pack_bitset(fs, self.vocab_size))
        self._prefix_cache[cache_key] = pair
        return pair

    def _filter_in_string_for_targets(
        self,
        targets: tuple[str, ...],
        cur_str: str,
        state: _JsonState,
    ) -> tuple[frozenset[int], np.ndarray]:
        cache_key = ("instr", targets, cur_str, state[4], state[1])
        cached = self._prefix_cache.get(cache_key)
        if cached is not None:
            return cached

        idx = self._idx
        target_set = set(targets)
        next_chars: set[str] = set()
        for t in targets:
            if t.startswith(cur_str) and len(t) > len(cur_str):
                next_chars.add(t[len(cur_str)])
        if cur_str in target_set:
            next_chars.add('"')

        out: list[int] = []
        for ch in next_chars:
            for tid in idx.str_by_first.get(ch, ()):
                s = idx.texts[tid]
                q_pos = s.find('"')
                if q_pos < 0:
                    if "\\" in s:
                        continue
                    nxt_str = cur_str + s
                    if any(t.startswith(nxt_str) for t in targets):
                        if _step_json_text(state, s) is not None:
                            out.append(tid)
                else:
                    final_str = cur_str + s[:q_pos]
                    if final_str in target_set and _step_json_text(state, s) is not None:
                        out.append(tid)

        fs = frozenset(out)
        pair = (fs, _pack_bitset(fs, self.vocab_size))
        self._prefix_cache[cache_key] = pair
        return pair

    def _forbid_early_root_close(
        self,
        ids: frozenset[int],
        bs: np.ndarray,
        int_only: bool = False,
    ) -> tuple[frozenset[int], np.ndarray]:
        idx = self._idx
        state = self._state
        removed: list[int] = []
        for tid in ids:
            s = idx.texts[tid]
            if "}" not in s:
                continue
            nxt = _step_json_text(state, s, int_only=int_only)
            if nxt is None or not nxt[1]:
                removed.append(tid)
        if not removed:
            return ids, bs
        new_ids = ids - frozenset(removed)
        return new_ids, _pack_bitset(new_ids, self.vocab_size)

    def _allowed_pair(self) -> tuple[frozenset[int], np.ndarray]:
        mode, stack, in_esc, uni_rem, is_key, num_stage, lit_rem = self._state
        idx = self._idx
        at_root_obj = len(stack) == 1 and stack[0] == "{"

        if not stack and mode == _S_VALUE and (self._root_type, "") in idx.val_type_ids:
            return idx.val_type_ids[(self._root_type, "")], idx.val_type_bs[(self._root_type, "")]

        if at_root_obj:
            can_close = self._required.issubset(self._seen_keys)
            rem_keys = self._remaining_keys()
            can_add_key = (not self._restrict_keys) or bool(rem_keys)

            if mode == _S_OBJ_OPEN:
                ids: set[int] = set(idx.ws_ids)
                bs = idx.ws_bs.copy()
                if can_add_key:
                    if self._restrict_keys:
                        k_ids, k_bs = self._filter_quote_open_for_strings(rem_keys, self._state)
                    else:
                        k_ids, k_bs = idx.obj_open_key_ids, idx.obj_open_key_bs
                    ids.update(k_ids)
                    np.bitwise_or(bs, k_bs, out=bs)
                if can_close:
                    ids.update(idx.obj_open_close_ids)
                    np.bitwise_or(bs, idx.obj_open_close_bs, out=bs)
                return frozenset(ids), bs

            if mode == _S_OBJ_KEY:
                if self._restrict_keys:
                    return self._filter_quote_open_for_strings(rem_keys, self._state)
                return idx.obj_key_ids, idx.obj_key_bs

            if mode == _S_AFTER_VALUE:
                ids = set(idx.ws_ids)
                bs = idx.ws_bs.copy()
                if can_add_key:
                    ids.update(idx.after_obj_comma_ids)
                    np.bitwise_or(bs, idx.after_obj_comma_bs, out=bs)
                if can_close:
                    ids.update(idx.after_obj_close_ids)
                    np.bitwise_or(bs, idx.after_obj_close_bs, out=bs)
                return frozenset(ids), bs

            if mode == _S_IN_STRING and is_key and self._restrict_keys and not in_esc and uni_rem == 0:
                return self._filter_in_string_for_targets(rem_keys, self._cur_str, self._state)

            prop = self._active_prop_schema()
            allowed_types = self._active_allowed_types(prop)
            str_enum = self._active_string_enum(prop)
            int_only = allowed_types == ("integer",)

            if prop is not None:
                if mode == _S_VALUE and allowed_types:
                    ids = set(idx.ws_ids)
                    bs = idx.ws_bs.copy()
                    for jtype in allowed_types:
                        if jtype == "string" and str_enum is not None:
                            e_ids, e_bs = self._filter_quote_open_for_strings(
                                str_enum, self._state
                            )
                            ids.update(e_ids)
                            np.bitwise_or(bs, e_bs, out=bs)
                        elif (jtype, "{") in idx.val_type_ids:
                            ids.update(idx.val_type_ids[(jtype, "{")])
                            np.bitwise_or(bs, idx.val_type_bs[(jtype, "{")], out=bs)
                    res_ids, res_bs = frozenset(ids), bs
                    if not can_close:
                        return self._forbid_early_root_close(res_ids, res_bs, int_only=int_only)
                    return res_ids, res_bs

                if mode == _S_IN_STRING and not is_key and str_enum is not None and not in_esc and uni_rem == 0:
                    res_ids, res_bs = self._filter_in_string_for_targets(
                        str_enum, self._cur_str, self._state
                    )
                    if not can_close:
                        return self._forbid_early_root_close(res_ids, res_bs)
                    return res_ids, res_bs

                if mode == _S_IN_NUMBER and int_only:
                    res_ids = idx.num_ids[(num_stage, "{", True)]
                    res_bs = idx.num_bs[(num_stage, "{", True)]
                    if not can_close:
                        return self._forbid_early_root_close(res_ids, res_bs, int_only=True)
                    return res_ids, res_bs

            if not can_close and mode in (_S_VALUE, _S_IN_STRING, _S_IN_NUMBER, _S_IN_LITERAL):
                res_ids, res_bs = super()._allowed_pair()
                return self._forbid_early_root_close(res_ids, res_bs, int_only=int_only)

        return super()._allowed_pair()

    def advance(self, token_id: int) -> None:
        tid = int(token_id)
        if tid in self._idx.eos_ids:
            if self.is_complete():
                self._state = (_S_DONE, (), False, 0, False, 0, "")
            return
        if not (0 <= tid < self.vocab_size):
            return
        text = self._idx.texts[tid]
        if not text:
            return

        prop = self._active_prop_schema()
        int_only = self._active_allowed_types(prop) == ("integer",)

        state = self._state
        seen_keys = self._seen_keys
        current_key = self._current_key
        cur_str = self._cur_str

        for ch in text:
            prev_mode, prev_stack, prev_esc, prev_uni, prev_is_key, _, _ = state
            nxt = _step_json_char(state, ch, int_only=int_only)
            if nxt is None:
                return
            nxt_mode, nxt_stack, _, _, nxt_is_key, _, _ = nxt

            # Track top-level key & string value characters
            if prev_mode != _S_IN_STRING and nxt_mode == _S_IN_STRING:
                cur_str = ""
            elif prev_mode == _S_IN_STRING and nxt_mode == _S_IN_STRING:
                if not prev_esc and prev_uni == 0 and ch != "\\":
                    cur_str += ch
            elif prev_mode == _S_IN_STRING and nxt_mode != _S_IN_STRING:
                if prev_is_key and len(prev_stack) == 1 and prev_stack[0] == "{":
                    current_key = cur_str
                    seen_keys = seen_keys | {cur_str}
                    prop = self._properties.get(current_key)
                    int_only = self._active_allowed_types(prop) == ("integer",)
                cur_str = ""

            if nxt_mode in (_S_OBJ_OPEN, _S_OBJ_KEY, _S_DONE) and len(nxt_stack) <= 1:
                current_key = None
                int_only = False

            state = nxt

        self._state = state
        self._seen_keys = seen_keys
        self._current_key = current_key
        self._cur_str = cur_str


def _try_build_llguidance_fsm(schema: dict[str, Any], tokenizer: Any) -> Any | None:
    """Optional llguidance backend when installed and compatible with the tokenizer."""
    if importlib.util.find_spec("llguidance") is None:
        return None
    try:
        import json
        import llguidance  # type: ignore[import-not-found]
        from llguidance.hf import from_tokenizer  # type: ignore[import-not-found]

        ll_tok = from_tokenizer(tokenizer)
        grammar = llguidance.LLMatcher.grammar_from_json_schema(json.dumps(schema))
        matcher = llguidance.LLMatcher(ll_tok, grammar)
    except Exception:
        return None

    class _LLGuidanceFSM:
        def __init__(self, m: Any, v_size: int) -> None:
            self._m = m
            self.vocab_size = int(v_size)
            self._history: list[int] = []

        @property
        def finished(self) -> bool:
            return self.is_complete()

        def is_complete(self) -> bool:
            return bool(self._m.is_stopped())

        def allowed_bitset(self, vocab_size: int | None = None) -> np.ndarray:
            v = self.vocab_size if vocab_size is None else int(vocab_size)
            raw = self._m.compute_bitmask()
            bs = np.frombuffer(raw, dtype=np.uint8).copy()
            return _fit_bitset(bs, v)

        def allowed_tokens(self) -> frozenset[int]:
            bs = self.allowed_bitset(self.vocab_size)
            unpacked = np.unpackbits(bs, bitorder="little")[: self.vocab_size]
            return frozenset(int(i) for i in np.flatnonzero(unpacked).tolist())

        def advance(self, token_id: int) -> None:
            tid = int(token_id)
            if self._m.consume_token(tid):
                self._history.append(tid)

        def snapshot(self) -> tuple[int, ...]:
            return tuple(self._history)

        def restore(self, saved_state: Sequence[int]) -> None:
            self._m.reset()
            self._history = []
            for tid in saved_state:
                if self._m.consume_token(int(tid)):
                    self._history.append(int(tid))

    return _LLGuidanceFSM(matcher, ll_tok.vocab_size)


def build_response_format_fsm(
    response_format: dict[str, Any] | None,
    tokenizer: Any,
) -> Any | None:
    """Build a constrained JSON/JSON-Schema FSM from an OpenAI response_format dict."""
    if not response_format or not isinstance(response_format, dict):
        return None
    fmt_type = str(response_format.get("type", "")).strip().lower()
    if fmt_type in ("", "text"):
        return None
    if fmt_type == "json_object":
        return JsonObjectFSM(tokenizer)
    if fmt_type == "json_schema":
        js_spec = response_format.get("json_schema")
        if isinstance(js_spec, dict) and isinstance(js_spec.get("schema"), dict):
            schema = js_spec["schema"]
        elif isinstance(response_format.get("schema"), dict):
            schema = response_format["schema"]
        else:
            return JsonObjectFSM(tokenizer)

        llg = _try_build_llguidance_fsm(schema, tokenizer)
        if llg is not None:
            return llg
        return JsonSchemaFSM(tokenizer, schema)
    return None
