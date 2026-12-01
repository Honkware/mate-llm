"""Wave 2C unit tests: hybrid GDN prefix caching, auto_fit MTP spec_mode, and include_mtp/Inkling-2 wiring."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from mate import auto_fit, hf as hf_mod, server as server_mod
from mate.auto_fit import (
    HardwareInfo,
    ModelInfo,
    VALID_SPEC_MODES,
    _select_spec_mode,
    plan_model_fit,
)
from mate.server import (
    KVProvenance,
    MateEngine,
    RadixPrefixCache,
    _is_inkling2_checkpoint_dir,
    _load_model_and_tokenizer,
    _try_prefill_with_gdn_prefix_cache,
)


class _SimpleTokenizer:
    eos_token_id = 0

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        ids = [int(tok) for tok in text.strip().split()]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(t) for t in token_ids)


class _MockHybridGdnRunner:
    """Mock HybridFastDecodeRunner exposing duck-typed GDN checkpoint export/restore hooks."""

    def __init__(self, vocab_size: int = 128, *, fail_restore: bool = False, evict_kv: bool = False) -> None:
        self.vocab_size = vocab_size
        self.fail_restore = fail_restore
        self.evict_kv = evict_kv
        self.kv_seq_len = 0
        self.prefill_calls: list[dict[str, Any]] = []
        self.export_calls: list[dict[str, Any]] = []
        self.restore_calls: list[Any] = []
        self.reset_calls: int = 0
        self._state_vec = torch.zeros(16, dtype=torch.float32)

    def reset_cache(self) -> None:
        self.reset_calls += 1
        self.kv_seq_len = 0
        self._state_vec.zero_()

    def prefill(
        self,
        input_ids: torch.Tensor,
        *,
        start_pos: int = 0,
        reset_cache: bool = True,
    ) -> torch.Tensor:
        if reset_cache:
            self.kv_seq_len = 0
            self._state_vec.zero_()
        ids = [int(t) for t in input_ids[0].tolist()]
        self.prefill_calls.append(
            {
                "ids": ids,
                "start_pos": int(start_pos),
                "reset_cache": bool(reset_cache),
            }
        )
        self.kv_seq_len = int(start_pos) + len(ids)
        self._state_vec = self._state_vec + float(sum(ids))
        logits = torch.full((1, self.vocab_size), -10.0)
        # Deterministic next token based on final seq len (non-EOS).
        logits[0, (self.kv_seq_len % (self.vocab_size - 2)) + 1] = 10.0
        return logits

    def decode_one(self, token_ids: torch.Tensor, pos: int) -> torch.Tensor:
        tok = int(token_ids.reshape(-1)[0].item())
        self.kv_seq_len = int(pos) + 1
        self._state_vec = self._state_vec + float(tok)
        logits = torch.full((1, self.vocab_size), -10.0)
        logits[0, ((self.kv_seq_len + tok) % (self.vocab_size - 2)) + 1] = 10.0
        return logits

    def export_gdn_checkpoint(self, *, to_cpu_pinned: bool = True) -> dict[str, Any]:
        self.export_calls.append({"to_cpu_pinned": bool(to_cpu_pinned), "seq_len": self.kv_seq_len})
        return {
            "seq_len": int(self.kv_seq_len),
            "state": self._state_vec.clone(),
        }

    def restore_gdn_checkpoint(self, ckpt: dict[str, Any]) -> bool:
        self.restore_calls.append(ckpt)
        if self.fail_restore:
            return False
        self._state_vec = ckpt["state"].clone()
        self.kv_seq_len = 0 if self.evict_kv else int(ckpt["seq_len"])
        return True


def test_hybrid_gdn_prefix_cache_multiturn_suffix_only() -> None:
    """Turn 2 reuses Turn 1's GDN checkpoint and prefills only the uncached suffix."""
    runner = _MockHybridGdnRunner(vocab_size=128)
    tok = _SimpleTokenizer()
    engine = MateEngine(
        model=None,
        tokenizer=tok,
        model_name="mock-hybrid-gdn",
        backend=runner,
        speculative=None,
        chunk_size=16,
    )
    try:
        assert engine.enable_frontier_replay is True
        assert engine.prefix_cache.max_ssm_checkpoints == 8

        # Turn 1: 24 tokens (non-chunk-aligned to verify mid-chunk frontier matching too).
        turn1_ids = list(range(10, 34))
        out1 = engine.generate(" ".join(str(x) for x in turn1_ids), max_tokens=2, temperature=0.0)
        assert out1["completion_tokens"] == 2
        assert len(runner.prefill_calls) == 1
        assert runner.prefill_calls[0]["ids"] == turn1_ids
        assert runner.prefill_calls[0]["reset_cache"] is True
        assert len(runner.export_calls) >= 1
        assert runner.export_calls[0]["to_cpu_pinned"] is True

        # Turn 2: extends Turn 1 prompt with 6 new tokens.
        suffix = [91, 92, 93, 94, 95, 96]
        turn2_ids = turn1_ids + suffix
        out2 = engine.generate(" ".join(str(x) for x in turn2_ids), max_tokens=1, temperature=0.0)
        assert out2["completion_tokens"] == 1
        assert len(runner.restore_calls) == 1
        assert len(runner.prefill_calls) == 2
        assert runner.prefill_calls[1]["ids"] == suffix
        assert runner.prefill_calls[1]["start_pos"] == len(turn1_ids)
        assert runner.prefill_calls[1]["reset_cache"] is False
    finally:
        engine.close()


def test_hybrid_gdn_prefix_cache_falls_back_safely_on_evicted_kv_or_restore_failure() -> None:
    """Restore failure or evicted KV cleanly falls back to full prefill with zero errors."""
    cache = RadixPrefixCache(capacity_pages=64, chunk_size=16, enable_frontier_replay=True)
    prov = KVProvenance(model_id="mock-hybrid")
    prefix = list(range(1, 33))
    leaf = cache.insert_prefix(prefix, prov, session_id="s1")
    assert leaf is not None
    cache.attach_ssm_checkpoint(
        leaf, {"seq_len": 32, "state": torch.ones(8)}, nbytes=32, is_frontier=True
    )

    full_prompt = prefix + [77, 78, 79]
    input_ids = torch.tensor([full_prompt], dtype=torch.long)

    # Case 1: restore_gdn_checkpoint returns False.
    runner_fail = _MockHybridGdnRunner(fail_restore=True)
    logits, matched = _try_prefill_with_gdn_prefix_cache(
        runner_fail, cache, full_prompt, input_ids, prov
    )
    assert logits is None and matched == 0
    assert runner_fail.prefill_calls == []

    # Case 2: KV cache was evicted (kv_seq_len < matched_len).
    runner_evicted = _MockHybridGdnRunner(evict_kv=True)
    logits2, matched2 = _try_prefill_with_gdn_prefix_cache(
        runner_evicted, cache, full_prompt, input_ids, prov
    )
    assert logits2 is None and matched2 == 0
    assert runner_evicted.prefill_calls == []

    # Case 3: runner without GDN checkpoint hooks.
    plain_runner = SimpleNamespace(prefill=lambda ids: torch.zeros(1, 16))
    logits3, matched3 = _try_prefill_with_gdn_prefix_cache(
        plain_runner, cache, full_prompt, input_ids, prov
    )
    assert logits3 is None and matched3 == 0


def test_radix_prefix_cache_lru_checkpoint_count_and_byte_caps() -> None:
    """LRU eviction enforces max_ssm_checkpoints and max_ssm_checkpoint_bytes caps."""
    cache = RadixPrefixCache(
        capacity_pages=128,
        chunk_size=16,
        enable_frontier_replay=True,
        max_ssm_checkpoints=3,
    )
    prov = KVProvenance(model_id="cap-test")
    nodes = []
    for i in range(5):
        toks = [i * 100 + j for j in range(16)]
        leaf = cache.insert_prefix(toks, prov, session_id=f"s{i}")
        assert leaf is not None
        cache.attach_ssm_checkpoint(leaf, {"id": i}, nbytes=64, is_frontier=True)
        nodes.append(leaf)

    st = cache.stats()
    assert st["ssm_checkpoint_count"] == 3
    assert st["frontier_checkpoint_nodes"] == 3
    # Oldest 2 evicted, newest 3 retained.
    assert nodes[0].ssm_checkpoint is None
    assert nodes[1].ssm_checkpoint is None
    assert nodes[2].ssm_checkpoint == {"id": 2}
    assert nodes[3].ssm_checkpoint == {"id": 3}
    assert nodes[4].ssm_checkpoint == {"id": 4}


def test_auto_fit_spec_mode_native_mtp_and_inkling_mtp(tmp_path: Path) -> None:
    """auto_fit recognizes native_mtp & inkling_mtp and detects local mtp_drafter.safetensors."""
    assert "native_mtp" in VALID_SPEC_MODES
    assert "inkling_mtp" in VALID_SPEC_MODES

    # Direct _select_spec_mode checks.
    qwen_mtp = ModelInfo(
        name="Qwen3.5-35B-A3B",
        arch_family="moe_hybrid",
        model_type="qwen3_5_moe",
        has_native_mtp=True,
    )
    assert _select_spec_mode(qwen_mtp, backend="fast", weight_mode="cptc_4b", free_margin_gb=0.45) == (
        "native_mtp",
        None,
    )
    assert _select_spec_mode(qwen_mtp, backend="fast", weight_mode="cptc_4b", free_margin_gb=0.2) == (
        "suffix",
        None,
    )

    inkling = ModelInfo(
        name="Inkling-2-Mini",
        arch_family="inkling_loop_moe",
        model_type="inkling2_loop",
        has_native_mtp=True,
    )
    assert _select_spec_mode(inkling, backend="fast", weight_mode="cptc_4b", free_margin_gb=0.4) == (
        "inkling_mtp",
        None,
    )
    assert _select_spec_mode(inkling, backend="fast", weight_mode="cptc_4b", free_margin_gb=0.2) == (
        "suffix",
        None,
    )

    # Local repo with mtp_drafter.safetensors -> plan_model_fit picks native_mtp.
    repo_dir = tmp_path / "local-mtp-model"
    repo_dir.mkdir()
    (repo_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "hidden_size": 2048,
                "intermediate_size": 5632,
                "num_hidden_layers": 24,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "vocab_size": 32000,
                "max_position_embeddings": 32768,
            }
        ),
        encoding="utf-8",
    )
    from safetensors.torch import save_file as _st_save_file

    _st_save_file({"mtp.weight": torch.zeros((4, 4), dtype=torch.float16)}, str(repo_dir / "mtp_drafter.safetensors"))

    hw = HardwareInfo(
        has_cuda=True,
        gpu_name="RTX 4090",
        gpu_count=1,
        vram_total_gb=24.0,
        vram_free_gb=24.0,
        compute_capability="8.9",
        cc_major=8,
        cc_minor=9,
        ram_total_gb=64.0,
        ram_avail_gb=60.0,
    )
    plan = plan_model_fit(repo_dir, hw_info=hw, target_ctx=4096, offline=True)
    assert plan.spec_mode == "native_mtp"


def test_load_model_and_tokenizer_propagates_include_mtp(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """_load_model_and_tokenizer propagates include_mtp and speculative flag to load_quantized_model."""
    repo_dir = tmp_path / "mate-repo"
    repo_dir.mkdir()
    captured: list[dict[str, Any]] = []

    monkeypatch.setattr(hf_mod, "is_mate_repo", lambda *a, **kw: True)

    def _fake_load_quantized(repo_id: str, **kw: Any) -> tuple[str, str]:
        captured.append({"repo_id": repo_id, **kw})
        return "fake_model", "fake_tok"

    monkeypatch.setattr(hf_mod, "load_quantized_model", _fake_load_quantized)

    _load_model_and_tokenizer(str(repo_dir), device="cpu", dtype="fp32", include_mtp=True)
    assert captured[-1]["include_mtp"] is True

    _load_model_and_tokenizer(str(repo_dir), device="cpu", dtype="fp32", speculative="auto")
    assert captured[-1]["include_mtp"] is True

    _load_model_and_tokenizer(str(repo_dir), device="cpu", dtype="fp32", speculative="off")
    assert captured[-1]["include_mtp"] is False

    _load_model_and_tokenizer(str(repo_dir), device="cpu", dtype="fp32", speculative="none")
    assert captured[-1]["include_mtp"] is False

    # Default backward-compatible call keeps include_mtp=False.
    _load_model_and_tokenizer(str(repo_dir), device="cpu", dtype="fp32")
    assert captured[-1]["include_mtp"] is False


def test_inkling2_checkpoint_detection(tmp_path: Path) -> None:
    """_is_inkling2_checkpoint_dir detects Inkling-2 config.json and slab checkpoints."""
    d1 = tmp_path / "ink1"
    d1.mkdir()
    (d1 / "config.json").write_text(json.dumps({"model_type": "inkling2"}), encoding="utf-8")
    is_ink1, p1 = _is_inkling2_checkpoint_dir(str(d1))
    assert is_ink1 is True and p1 == d1

    d2 = tmp_path / "ink2"
    d2.mkdir()
    (d2 / "inkling_buffers.safetensors").write_bytes(b"")
    is_ink2, p2 = _is_inkling2_checkpoint_dir(str(d2))
    assert is_ink2 is True and p2 == d2

    d3 = tmp_path / "llama"
    d3.mkdir()
    (d3 / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    is_ink3, _ = _is_inkling2_checkpoint_dir(str(d3))
    assert is_ink3 is False
