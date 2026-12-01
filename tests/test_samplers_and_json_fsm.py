"""Unit tests for upgraded samplers, OnlineLoopDetector, and zero-dep JSON/JSON-Schema FSM."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest
import torch

from mate._sampling import OnlineLoopDetector, _logits_to_probs, _sample_next_token
from mate.json_fsm import (
    JsonObjectFSM,
    JsonSchemaFSM,
    _get_vocab_index,
    build_response_format_fsm,
)
from mate.server import apply_fsm_logits_mask


class _MockTokenizer:
    """Minimal BPE-like tokenizer with both single-char and multi-char tokens."""

    def __init__(self, tokens: list[str], eos_token_id: int = 0) -> None:
        self._tokens = list(tokens)
        self.vocab_size = len(self._tokens)
        self.eos_token_id = eos_token_id
        self._vocab = {tok: i for i, tok in enumerate(self._tokens)}

    def __len__(self) -> int:
        return self.vocab_size

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        parts: list[str] = []
        for tid in ids:
            if skip_special_tokens and tid == self.eos_token_id:
                continue
            if 0 <= tid < self.vocab_size:
                parts.append(self._tokens[tid])
        return "".join(parts)

    def id_of(self, token: str) -> int:
        return self._vocab[token]


def _make_json_tokenizer() -> _MockTokenizer:
    tokens = [
        "<|eos|>",  # 0 (EOS)
        "Hello",
        "world",
        "bogus",
        " ",
        "\n",
        "{",
        "}",
        "[",
        "]",
        ":",
        ",",
        '"',
        "\\",
        "n",
        "u",
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
        "-",
        ".",
        "e",
        "+",
        "a",
        "b",
        "c",
        "d",
        "f",
        "k",
        "o",
        "r",
        "s",
        "t",
        "v",
        "A",
        "true",
        "false",
        "null",
        "status",
        "count",
        "active",
        "ok",
        "error",
        "bad",
        '": ',
        '", ',
        '"}',
        "42}",
        '{"',
        "status",
    ]
    # Deduplicate while preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for t in tokens:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    return _MockTokenizer(uniq, eos_token_id=0)


# ---------------------------------------------------------------------------
# Sampler tests
# ---------------------------------------------------------------------------


def test_top_k_filters_lower_logits() -> None:
    logits = torch.tensor([1.0, 5.0, 4.0, 2.0, 3.0], dtype=torch.float32)
    probs = _logits_to_probs(logits, temperature=1.0, top_p=1.0, top_k=2)
    assert probs[1] > 0.0 and probs[2] > 0.0
    assert float(probs[0]) == 0.0
    assert float(probs[3]) == 0.0
    assert float(probs[4]) == 0.0
    assert abs(float(probs.sum()) - 1.0) < 1e-5

    for seed in range(20):
        tok = _sample_next_token(logits, temperature=1.0, top_p=1.0, top_k=2, seed=seed)
        assert tok in (1, 2)


def test_min_p_filters_tail_tokens_on_cpu() -> None:
    # Token 0 has logit 10.0, token 1 has 9.5, tokens 2..4 have 0.0 (prob << 0.1 * max_prob)
    logits = torch.tensor([10.0, 9.5, 0.0, 0.0, 0.0], dtype=torch.float32)
    probs = _logits_to_probs(logits, temperature=1.0, top_p=1.0, min_p=0.1)
    assert probs[0] > 0.0 and probs[1] > 0.0
    assert float(probs[2]) == 0.0
    assert float(probs[3]) == 0.0
    assert float(probs[4]) == 0.0

    for seed in range(25):
        tok = _sample_next_token(logits, temperature=1.0, top_p=1.0, min_p=0.1, seed=seed)
        assert tok in (0, 1)

    # min_p=1.0 must still keep the argmax token
    probs_strict = _logits_to_probs(logits, temperature=1.0, top_p=1.0, min_p=1.0)
    assert float(probs_strict[0]) == pytest.approx(1.0)


def test_seed_determinism() -> None:
    logits = torch.tensor([0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2], dtype=torch.float32)
    draws_a = [_sample_next_token(logits, temperature=1.0, top_p=1.0, seed=12345) for _ in range(10)]
    assert len(set(draws_a)) == 1

    draws_seq_1 = [
        _sample_next_token(logits, temperature=1.0, top_p=1.0, seed=100 + i) for i in range(20)
    ]
    draws_seq_2 = [
        _sample_next_token(logits, temperature=1.0, top_p=1.0, seed=100 + i) for i in range(20)
    ]
    assert draws_seq_1 == draws_seq_2
    assert len(set(draws_seq_1)) > 1


def test_repetition_presence_and_frequency_penalties() -> None:
    # Repetition penalty: positive logit divided, negative logit multiplied
    logits = torch.tensor([4.0, 3.0, -2.0], dtype=torch.float32)
    tok = _sample_next_token(
        logits,
        temperature=0.0,
        top_p=1.0,
        repetition_penalty=2.0,
        generated_ids=[0],
    )
    # Token 0 becomes 4.0 / 2.0 = 2.0 < 3.0 -> token 1 wins
    assert tok == 1

    # Presence penalty: flat deduction regardless of repeat count
    logits_p = torch.tensor([5.0, 4.5, 4.0], dtype=torch.float32)
    tok_p = _sample_next_token(
        logits_p,
        temperature=0.0,
        top_p=1.0,
        presence_penalty=1.0,
        generated_ids=[0, 0, 0, 1],
    )
    # 0 -> 4.0, 1 -> 3.5, 2 -> 4.0 (tie broken to lowest index 0; bump 2 slightly to verify)
    assert tok_p in (0, 2)
    logits_p2 = torch.tensor([5.0, 4.5, 4.2], dtype=torch.float32)
    assert (
        _sample_next_token(
            logits_p2,
            temperature=0.0,
            top_p=1.0,
            presence_penalty=1.0,
            generated_ids=[0, 1],
        )
        == 2
    )

    # Frequency penalty: scales linearly with token count
    logits_f = torch.tensor([6.0, 5.0, 3.5], dtype=torch.float32)
    # token 0 appears 3x (-3.0 -> 3.0), token 1 appears 1x (-1.0 -> 4.0), token 2 appears 0x (3.5)
    tok_f = _sample_next_token(
        logits_f,
        temperature=0.0,
        top_p=1.0,
        frequency_penalty=1.0,
        generated_ids=[0, 0, 0, 1],
    )
    assert tok_f == 1


def test_dry_penalty_and_sequence_breakers() -> None:
    # History ends with [1, 2, 3], which previously led to token 4 (match length = 3 >= 2)
    history = [1, 2, 3, 4, 9, 1, 2, 3]
    logits = torch.zeros((10,), dtype=torch.float32)
    logits[4] = 5.0
    logits[5] = 4.0

    # DRY penalty on token 4 = 1.0 * (2.0 ** (3 - 2)) = 2.0 -> 5.0 - 2.0 = 3.0 < 4.0
    tok = _sample_next_token(
        logits,
        temperature=0.0,
        top_p=1.0,
        generated_ids=history,
        dry_multiplier=1.0,
        dry_base=2.0,
        dry_allowed_length=2,
    )
    assert tok == 5

    # With token 2 as a sequence breaker, match length stops at 1 < allowed_length(2) -> no penalty
    tok_broken = _sample_next_token(
        logits,
        temperature=0.0,
        top_p=1.0,
        generated_ids=history,
        dry_multiplier=1.0,
        dry_base=2.0,
        dry_allowed_length=2,
        dry_sequence_breaker_ids=[2],
    )
    assert tok_broken == 4


# ---------------------------------------------------------------------------
# OnlineLoopDetector tests
# ---------------------------------------------------------------------------


def test_online_loop_detector_catches_12_token_loop() -> None:
    det = OnlineLoopDetector(min_span=8, max_span=64, max_repeats=4)
    span = list(range(100, 112))  # 12 distinct tokens
    # First 3 repeats must not trigger
    for _ in range(3):
        for tid in span:
            assert det.push(tid) is False
    # 4th repeat triggers on its final token
    triggered = False
    for idx, tid in enumerate(span):
        res = det.push(tid)
        if idx < len(span) - 1:
            assert res is False
        else:
            triggered = res
    assert triggered is True

    det.reset()
    assert det.push(100) is False


def test_online_loop_detector_catches_single_token_stutter() -> None:
    det = OnlineLoopDetector(min_span=8, max_span=64, max_repeats=4)
    for _ in range(31):
        assert det.push(42) is False
    assert det.push(42) is True


def test_online_loop_detector_no_false_positive_on_varied_tokens() -> None:
    det = OnlineLoopDetector(min_span=8, max_span=64, max_repeats=4)
    rng = np.random.default_rng(7)
    # 500 varied tokens from a 200-token vocabulary should never trigger
    for tid in rng.integers(0, 200, size=500).tolist():
        assert det.push(int(tid)) is False


# ---------------------------------------------------------------------------
# JSON / JSON-Schema FSM tests
# ---------------------------------------------------------------------------


def test_build_response_format_fsm_dispatch() -> None:
    tok = _make_json_tokenizer()
    assert build_response_format_fsm(None, tok) is None
    assert build_response_format_fsm({"type": "text"}, tok) is None
    assert isinstance(build_response_format_fsm({"type": "json_object"}, tok), JsonObjectFSM)
    assert isinstance(
        build_response_format_fsm(
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "resp",
                    "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
                },
            },
            tok,
        ),
        JsonSchemaFSM,
    )
    # Vocab index cache reuse
    assert _get_vocab_index(tok) is _get_vocab_index(tok)


def test_json_object_fsm_masks_invalid_leading_tokens_and_snapshot_restore() -> None:
    tok = _make_json_tokenizer()
    fsm = build_response_format_fsm({"type": "json_object"}, tok)
    assert fsm is not None
    assert not fsm.is_complete()
    assert not fsm.finished

    allowed = fsm.allowed_tokens()
    assert tok.id_of("{") in allowed
    assert tok.id_of('{"') in allowed
    assert tok.id_of(" ") in allowed
    assert tok.id_of("Hello") not in allowed
    assert tok.id_of("world") not in allowed
    assert tok.id_of("]") not in allowed
    assert tok.id_of("}") not in allowed

    # Verify allowed_bitset matches allowed_tokens bit-for-bit
    bs = fsm.allowed_bitset(tok.vocab_size)
    unpacked = np.unpackbits(bs, bitorder="little")[: tok.vocab_size]
    assert set(np.flatnonzero(unpacked).tolist()) == set(allowed)

    # Verify apply_fsm_logits_mask masks out "Hello"
    logits = torch.zeros((tok.vocab_size,), dtype=torch.float32)
    masked = apply_fsm_logits_mask(logits, bs)
    assert float(masked[tok.id_of("Hello")]) == float("-inf")
    assert float(masked[tok.id_of("{")]) == 0.0

    # Snapshot, advance through a complete object, verify complete, then restore
    snap = fsm.snapshot()
    for t in ("{", '"', "a", '"', ":", "1", "}"):
        tid = tok.id_of(t)
        assert tid in fsm.allowed_tokens()
        fsm.advance(tid)
    assert fsm.is_complete()
    assert fsm.finished
    assert tok.eos_token_id in fsm.allowed_tokens()
    assert tok.id_of("Hello") not in fsm.allowed_tokens()

    fsm.restore(snap)
    assert not fsm.is_complete()
    assert fsm.allowed_tokens() == allowed


def test_json_object_fsm_guided_generation_produces_valid_json() -> None:
    tok = _make_json_tokenizer()
    fsm = build_response_format_fsm({"type": "json_object"}, tok)
    assert fsm is not None

    gen_ids: list[int] = []
    # Guide generation with random logits; once complete, bias EOS strongly
    for step in range(48):
        logits = torch.randn((tok.vocab_size,), generator=torch.Generator().manual_seed(step + 1))
        if fsm.is_complete():
            logits[tok.eos_token_id] = 100.0
        elif step > 20:
            # Gently encourage closing structures so the test finishes quickly
            for closer in ("}", "]", '"', '"}'):
                logits[tok.id_of(closer)] += 4.0
        bs = fsm.allowed_bitset(tok.vocab_size)
        masked = apply_fsm_logits_mask(logits, bs)
        nxt = _sample_next_token(masked, temperature=0.8, top_p=0.95, seed=step + 99)
        assert nxt in fsm.allowed_tokens()
        if nxt == tok.eos_token_id:
            break
        gen_ids.append(nxt)
        fsm.advance(nxt)

    # Ensure completion if random walk hadn't closed yet
    assert fsm.is_complete()
    text = tok.decode(gen_ids, skip_special_tokens=True)
    parsed = json.loads(text)
    assert isinstance(parsed, dict)


def test_json_schema_fsm_enforces_keys_required_types_and_enum() -> None:
    tok = _make_json_tokenizer()
    schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["ok", "error"]},
            "count": {"type": "integer"},
            "active": {"type": "boolean"},
        },
        "required": ["status", "count"],
        "additionalProperties": False,
    }
    fsm = build_response_format_fsm(
        {"type": "json_schema", "json_schema": {"name": "check", "schema": schema}},
        tok,
    )
    assert isinstance(fsm, JsonSchemaFSM)

    # Step 1: open object
    fsm.advance(tok.id_of("{"))
    # Cannot close empty object because "status" and "count" are required
    assert tok.id_of("}") not in fsm.allowed_tokens()

    # Step 2: start key "status"
    fsm.advance(tok.id_of('"'))
    allowed_key_start = fsm.allowed_tokens()
    assert tok.id_of("status") in allowed_key_start
    assert tok.id_of("count") in allowed_key_start
    assert tok.id_of("bogus") not in allowed_key_start

    fsm.advance(tok.id_of("status"))
    fsm.advance(tok.id_of('": '))

    # Step 3: value of "status" must be a string in ["ok", "error"]
    allowed_val_start = fsm.allowed_tokens()
    assert tok.id_of('"') in allowed_val_start
    assert tok.id_of("true") not in allowed_val_start
    assert tok.id_of("1") not in allowed_val_start

    fsm.advance(tok.id_of('"'))
    allowed_enum = fsm.allowed_tokens()
    assert tok.id_of("ok") in allowed_enum
    assert tok.id_of("error") in allowed_enum
    assert tok.id_of("bad") not in allowed_enum

    fsm.advance(tok.id_of("ok"))
    # Cannot close object yet via '"}' because "count" is still required
    assert tok.id_of('"}') not in fsm.allowed_tokens()
    fsm.advance(tok.id_of('", '))

    # Step 4: key "count" (integer)
    fsm.advance(tok.id_of('"'))
    assert tok.id_of("status") not in fsm.allowed_tokens()  # already emitted
    assert tok.id_of("count") in fsm.allowed_tokens()
    fsm.advance(tok.id_of("count"))
    fsm.advance(tok.id_of('": '))

    # Value of "count" must be integer (no strings, no booleans)
    assert tok.id_of("4") in fsm.allowed_tokens()
    assert tok.id_of('"') not in fsm.allowed_tokens()
    assert tok.id_of("true") not in fsm.allowed_tokens()

    fsm.advance(tok.id_of("4"))
    # Integer forbids decimal point '.' and exponent 'e'
    assert tok.id_of(".") not in fsm.allowed_tokens()
    assert tok.id_of("e") not in fsm.allowed_tokens()
    assert tok.id_of("2") in fsm.allowed_tokens()
    fsm.advance(tok.id_of("2"))

    # Both required keys ("status", "count") are now present -> closing '}' is allowed
    assert tok.id_of("}") in fsm.allowed_tokens()
    fsm.advance(tok.id_of("}"))

    assert fsm.is_complete()
    assert fsm.finished
    parsed = json.loads('{"status": "ok", "count": 42}')
    assert parsed == {"status": "ok", "count": 42}
