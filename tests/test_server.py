"""Unit tests for incremental speculative SSE streaming, branchless sampling, and Inkling op cache."""
from __future__ import annotations

import threading
import types

import torch

from mate._sampling import (
    _logits_to_probs,
    _sample_from_probs,
    _sample_next_token,
    _sample_with_generator,
)
from mate.cuda_ext import _ops_inkling
from mate.server import MateEngine, StreamChunk


class _WordTokenizer:
    eos_token_id = 0

    def __init__(self, vocab: dict[int, str]):
        self._id_to_tok = dict(vocab)
        self._tok_to_id = {v: k for k, v in vocab.items()}

    def __call__(self, text: str, return_tensors: str = "pt"):
        ids = [1, 2]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        out = []
        for i in ids:
            ii = int(i)
            if skip_special_tokens and ii == self.eos_token_id:
                continue
            out.append(self._id_to_tok.get(ii, ""))
        return "".join(out)


def test_step_backend_stream_generate_yields_incrementally_before_completion():
    tok = _WordTokenizer({1: "p", 2: "q", 3: "hello", 4: " ", 5: "world"})
    gate = threading.Event()
    yielded_second = False

    class _StreamingBackend:
        def prefill(self, input_ids):
            return None

        def stream_generate(self, input_ids, max_new_tokens=8, temperature=0.0, top_p=1.0, speculator=None):
            nonlocal yielded_second
            yield {"token_id": 3}
            assert gate.is_set(), "first chunk must be delivered before second token is produced"
            yielded_second = True
            yield {"token_ids": [4, 5], "drafted_tokens": 2, "accepted_tokens": 2, "kv_compression_ratio": 4.0}

    engine = MateEngine(
        model=None,
        tokenizer=tok,
        model_name="test-model",
        backend=_StreamingBackend(),
        speculative="suffix",
        enable_continuous_batching=False,
    )
    gen = engine.stream_generate("hi", max_tokens=8, temperature=0.0)
    first = next(gen)
    assert first.text == "hello"
    assert first.finish_reason is None
    assert not yielded_second

    gate.set()
    rest = list(gen)
    full_text = first.text + "".join(c.text for c in rest)
    assert full_text == "hello world"
    assert rest[-1].finish_reason == "stop"
    assert rest[-1].completion_tokens == 3
    assert rest[-1].kv_compression_ratio == 4.0
    snap = engine.telemetry.snapshot()
    assert snap["spec_drafted_tokens"] == 2
    assert snap["spec_accepted_tokens"] == 2


def test_step_backend_stream_generate_honors_stop_sequence():
    tok = _WordTokenizer({1: "p", 2: "q", 3: "abc", 4: "END", 5: "xyz"})

    class _StopStreamingBackend:
        def prefill(self, input_ids):
            return None

        def stream_generate(self, input_ids, max_new_tokens=8, temperature=0.0, speculator=None):
            yield 3
            yield 4
            yield 5

    engine = MateEngine(
        model=None,
        tokenizer=tok,
        model_name="test-model",
        backend=_StopStreamingBackend(),
        speculative="suffix",
        enable_continuous_batching=False,
    )
    chunks = list(engine.stream_generate("hi", max_tokens=8, temperature=0.0, stop=["END"]))
    assert "".join(c.text for c in chunks) == "abc"
    assert chunks[-1].finish_reason == "stop"
    assert chunks[-1].stop_sequence == "END"


def test_step_backend_generate_token_callback_streams_before_generate_returns():
    tok = _WordTokenizer({1: "p", 2: "q", 3: "alpha", 4: "-", 5: "beta"})
    gate = threading.Event()
    finished = threading.Event()

    class _CallbackBackend:
        def prefill(self, input_ids):
            return None

        def generate(
            self,
            input_ids,
            max_new_tokens=8,
            temperature=0.0,
            top_p=1.0,
            speculator=None,
            on_token=None,
        ):
            if on_token is not None:
                on_token(3)
            gate.wait(timeout=5.0)
            if on_token is not None:
                on_token([4, 5])
            finished.set()
            return {
                "token_ids": [3, 4, 5],
                "text": "alpha-beta",
                "drafted_tokens": 3,
                "accepted_tokens": 2,
                "kv_compression_ratio": 2.5,
            }

    engine = MateEngine(
        model=None,
        tokenizer=tok,
        model_name="test-model",
        backend=_CallbackBackend(),
        speculative="suffix",
        enable_continuous_batching=False,
    )
    gen = engine.stream_generate("hi", max_tokens=8, temperature=0.0)
    first = next(gen)
    assert first.text == "alpha"
    assert not finished.is_set(), "first chunk should arrive while generate() is still running"

    gate.set()
    rest = list(gen)
    assert first.text + "".join(c.text for c in rest) == "alpha-beta"
    assert rest[-1].finish_reason == "stop"
    assert rest[-1].completion_tokens == 3
    assert rest[-1].kv_compression_ratio == 2.5


def test_step_backend_blocking_generate_fallback_remains_compatible():
    tok = _WordTokenizer({1: "p", 2: "q", 3: "ok"})

    class _LegacyBackend:
        def prefill(self, input_ids):
            return None

        def generate(self, input_ids, max_new_tokens=8, temperature=0.0, speculator=None):
            return {
                "token_ids": [3],
                "text": "ok",
                "kv_compression_ratio": 3.0,
            }

    engine = MateEngine(
        model=None,
        tokenizer=tok,
        model_name="test-model",
        backend=_LegacyBackend(),
        speculative="suffix",
        enable_continuous_batching=False,
    )
    chunks = list(engine.stream_generate("hi", max_tokens=8, temperature=0.0))
    assert "".join(c.text for c in chunks) == "ok"
    assert chunks[-1].finish_reason == "stop"
    assert chunks[-1].completion_tokens == 1
    assert chunks[-1].kv_compression_ratio == 3.0


def test_branchless_sampling_edge_cases():
    # All-NaN logits -> uniform finite probs and valid sampled id.
    nan_logits = torch.full((8,), float("nan"))
    p_nan = _logits_to_probs(nan_logits, temperature=1.0)
    assert torch.isfinite(p_nan).all()
    assert abs(float(p_nan.sum().item()) - 1.0) < 1e-5
    assert 0 <= _sample_next_token(nan_logits, temperature=1.0, top_p=0.9) < 8

    # valid_vocab_size masks padding to exact zero even when all valid logits are NaN.
    p_masked = _logits_to_probs(nan_logits, temperature=1.0, valid_vocab_size=3)
    assert float(p_masked[3:].sum().item()) == 0.0
    assert abs(float(p_masked[:3].sum().item()) - 1.0) < 1e-5

    # temperature=0 returns exact one-hot on argmax within valid_vocab_size.
    logits = torch.tensor([1.0, 5.0, 2.0, 99.0])
    p_greedy = _logits_to_probs(logits, temperature=0.0, valid_vocab_size=3)
    assert torch.equal(p_greedy, torch.tensor([0.0, 1.0, 0.0, 0.0]))
    assert _sample_with_generator(logits, temperature=0.0, top_p=1.0, valid_vocab_size=3) == 1

    # Negative, all-zero, NaN, +inf probabilities sanitize cleanly to valid distributions.
    rng_a = torch.Generator().manual_seed(42)
    rng_b = torch.Generator().manual_seed(42)
    bad_probs = torch.tensor([-1.0, float("nan"), 0.0, float("inf")])
    tok_a = _sample_from_probs(bad_probs, rng=rng_a)
    tok_b = _sample_from_probs(torch.full((4,), 0.25), rng=rng_b)
    assert tok_a == tok_b

    mixed_probs = torch.tensor([-5.0, 0.0, 3.0, 0.0])
    for _ in range(10):
        assert _sample_from_probs(mixed_probs) == 2

    # Tiny temperature overflow stays finite and picks argmax.
    tiny_t = _logits_to_probs(torch.tensor([1.0, 3.0, 2.0]), temperature=1e-40, top_p=0.9)
    assert torch.isfinite(tiny_t).all()
    assert abs(float(tiny_t.sum().item()) - 1.0) < 1e-5


def test_has_inkling_engine_ops_caches_per_ext_object(monkeypatch):
    getattr_calls = 0

    class _FakeExt:
        def __init__(self, complete: bool):
            self._complete = complete

        def __getattr__(self, name: str):
            nonlocal getattr_calls
            getattr_calls += 1
            if self._complete and name in _ops_inkling._INKLING_OP_NAMES:
                return lambda *a, **kw: None
            raise AttributeError(name)

    ext1 = _FakeExt(complete=True)
    ext2 = _FakeExt(complete=False)
    cur = {"ext": ext1}

    monkeypatch.setattr(_ops_inkling, "is_available", lambda: True)
    monkeypatch.setattr(_ops_inkling, "get_cuda_ext", lambda: cur["ext"])
    monkeypatch.setattr(_ops_inkling, "_CACHED_EXT_OBJ", _ops_inkling._UNSET)
    monkeypatch.setattr(_ops_inkling, "_CACHED_HAS_INKLING_OPS", False)

    assert _ops_inkling.has_inkling_engine_ops() is True
    first_count = getattr_calls
    assert first_count == len(_ops_inkling._INKLING_OP_NAMES)

    for _ in range(500):
        assert _ops_inkling.has_inkling_engine_ops() is True
    assert getattr_calls == first_count, "cached ext object must not re-run hasattr"

    # Switching ext object invalidates cache cleanly.
    cur["ext"] = ext2
    assert _ops_inkling.has_inkling_engine_ops() is False
    assert getattr_calls > first_count
