"""Unit tests for Sprint 1 Agent C: NariQ loss masking, LFQ CE/LM-head FP32 guard, VaSE KV, and overthinking penalty."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from mate.fused_proj import BandedLMHeadLinear, quantize_lm_head
from mate.linear import TrellisLinear
from mate.scale_tune import (
    DEFAULT_OVERTHINKING_MARKERS,
    apply_overthinking_penalty,
    build_overthinking_logit_bias,
    cache_reference_logits,
    tune_quantized_scales,
)
from mate.sparse_kv import SparseR4KVCache, score_vase_eviction


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 32, hidden: int = 64, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.embed = nn.Embedding(vocab_size, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, hidden, bias=False)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)
        with torch.no_grad():
            self.embed.weight.normal_(0.0, 0.5, generator=g)
            self.fc1.weight.normal_(0.0, 0.25, generator=g)
            self.fc2.weight.normal_(0.0, 0.25, generator=g)
            self.lm_head.weight.normal_(0.0, 0.25, generator=g)
        self.config = SimpleNamespace(use_cache=True)

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        h = self.embed(input_ids)
        h = self.norm(h)
        h = torch.relu(self.fc1(h))
        h = self.fc2(h)
        return SimpleNamespace(logits=self.lm_head(h))


def _quantize_tiny_lm(ref_model: _TinyCausalLM, bits: int = 2) -> _TinyCausalLM:
    q_model = copy.deepcopy(ref_model)
    q_model.fc1 = TrellisLinear.from_linear(q_model.fc1, bits=bits, seed=1)
    q_model.fc2 = TrellisLinear.from_linear(q_model.fc2, bits=bits, seed=2)
    return q_model


def test_nariq_dict_loss_mask_and_explicit_loss_masks() -> None:
    torch.manual_seed(0)
    ref = _TinyCausalLM(vocab_size=32, hidden=64, seed=7)
    q_dict = _quantize_tiny_lm(ref, bits=2)
    q_arg = copy.deepcopy(q_dict)

    ids = torch.randint(0, 32, (2, 10), dtype=torch.long)
    mask = torch.zeros((2, 10), dtype=torch.float32)
    mask[:, 5:] = 1.0  # assistant tokens only

    dict_batches = [{"input_ids": ids, "loss_mask": mask}]
    plain_batches = [{"input_ids": ids}]

    # cache_reference_logits must ignore the extra "loss_mask" key cleanly.
    ref_lp_dict = cache_reference_logits(ref, dict_batches, top_k=16)
    ref_lp_plain = cache_reference_logits(ref, plain_batches, top_k=16)
    assert torch.allclose(ref_lp_dict[0], ref_lp_plain[0])

    # Corrupt prompt positions (mask == 0) in ref_lp; masked KL must be completely unaffected.
    corrupted_ref_lp = [ref_lp_dict[0].clone()]
    corrupted_ref_lp[0][:, :5, :] = torch.log_softmax(
        torch.randn_like(corrupted_ref_lp[0][:, :5, :], dtype=torch.float32), dim=-1
    ).to(torch.float16)

    rep_dict = tune_quantized_scales(
        q_dict,
        dict_batches,
        ref_log_probs=corrupted_ref_lp,
        steps=6,
        lr=2e-2,
    )
    rep_arg = tune_quantized_scales(
        q_arg,
        plain_batches,
        ref_log_probs=ref_lp_plain,
        loss_masks=[mask],
        steps=6,
        lr=2e-2,
    )

    assert rep_dict.kl_end < rep_dict.kl_start
    assert abs(rep_dict.kl_start - rep_arg.kl_start) < 1e-5
    assert abs(rep_dict.kl_end - rep_arg.kl_end) < 1e-5
    assert torch.allclose(q_dict.fc1.tile_scales, q_arg.fc1.tile_scales, atol=1e-5)

    with pytest.raises(ValueError, match="at most one"):
        tune_quantized_scales(
            q_arg,
            plain_batches,
            ref_log_probs=ref_lp_plain,
            assistant_masks=[mask],
            loss_masks=[mask],
            steps=1,
        )


def test_lfq_ce_weight_combined_and_pure_ce() -> None:
    torch.manual_seed(11)
    ref = _TinyCausalLM(vocab_size=32, hidden=64, seed=11)
    q_comb = _quantize_tiny_lm(ref, bits=2)
    q_pure_ce = copy.deepcopy(q_comb)

    ids = torch.randint(0, 32, (2, 12), dtype=torch.long)
    mask = torch.zeros((2, 12), dtype=torch.float32)
    mask[:, 4:] = 1.0
    batches = [{"input_ids": ids, "loss_mask": mask}]

    rep_comb = tune_quantized_scales(
        q_comb,
        batches,
        ref_model=ref,
        steps=8,
        lr=3e-2,
        ce_weight=0.3,
    )
    assert rep_comb.kl_start > 0.0
    assert rep_comb.ce_start > 0.0
    assert rep_comb.kl_end < rep_comb.kl_start
    assert rep_comb.ce_end < rep_comb.ce_start

    # Pure CE mode (ce_weight=1.0) works without ref_model or ref_log_probs.
    rep_ce = tune_quantized_scales(
        q_pure_ce,
        batches,
        steps=8,
        lr=3e-2,
        ce_weight=1.0,
    )
    assert rep_ce.kl_start == 0.0
    assert rep_ce.kl_end == 0.0
    assert rep_ce.ce_start > 0.0
    assert rep_ce.ce_end < rep_ce.ce_start

    with pytest.raises(ValueError, match="ce_weight"):
        tune_quantized_scales(q_comb, batches, ref_model=ref, steps=1, ce_weight=-0.1)
    with pytest.raises(ValueError, match="ce_weight"):
        tune_quantized_scales(q_comb, batches, ref_model=ref, steps=1, ce_weight=1.5)
    with pytest.raises(ValueError, match="integer input_ids"):
        tune_quantized_scales(
            q_comb.fc1,
            [torch.randn(4, 64)],
            ref_model=ref.fc1,
            steps=1,
            ce_weight=0.25,
        )


def test_quantize_lm_head_fp32_accum_guard() -> None:
    torch.manual_seed(3)
    m_guard = _TinyCausalLM(vocab_size=64, hidden=64, seed=3)
    m_int8 = copy.deepcopy(m_guard)
    m_banded_guard = copy.deepcopy(m_guard)
    m_banded_int8 = copy.deepcopy(m_guard)

    # Default fp32_accum=True must enforce compute_mode="fp32" even if caller passes "int8".
    repl_guard = quantize_lm_head(m_guard, mode="trellis4", compute_mode="int8")
    assert isinstance(repl_guard, TrellisLinear)
    assert repl_guard.compute_mode == "fp32"
    assert m_guard.lm_head is repl_guard

    # Explicit fp32_accum=False allows int8 compute_mode.
    repl_int8 = quantize_lm_head(m_int8, mode="trellis4", compute_mode="int8", fp32_accum=False)
    assert isinstance(repl_int8, TrellisLinear)
    assert repl_int8.compute_mode == "int8"

    # Banded LM head respects fp32_accum guard across all TrellisLinear bands.
    repl_b_guard = quantize_lm_head(
        m_banded_guard,
        mode="banded",
        compute_mode="int8",
        n_bands=2,
        min_bits=3,
        max_bits=4,
    )
    assert isinstance(repl_b_guard, BandedLMHeadLinear)
    trellis_bands_guard = [b for b in repl_b_guard.bands if isinstance(b, TrellisLinear)]
    assert trellis_bands_guard
    assert all(b.compute_mode == "fp32" for b in trellis_bands_guard)

    repl_b_int8 = quantize_lm_head(
        m_banded_int8,
        mode="banded",
        compute_mode="int8",
        n_bands=2,
        min_bits=3,
        max_bits=4,
        fp32_accum=False,
    )
    assert isinstance(repl_b_int8, BandedLMHeadLinear)
    trellis_bands_int8 = [b for b in repl_b_int8.bands if isinstance(b, TrellisLinear)]
    assert trellis_bands_int8
    assert all(b.compute_mode == "int8" for b in trellis_bands_int8)

    # Forward pass produces finite logits.
    x = torch.randint(0, 64, (1, 4))
    out = m_guard(x).logits
    assert out.shape == (1, 4, 64)
    assert torch.isfinite(out).all()


def test_score_vase_eviction_protects_high_value_norm_tokens() -> None:
    # 1D and 2D: token 2 has slightly lower attention score than token 1,
    # but 10x larger Value L2 norm so VaSE boosts token 2 above token 1.
    attn_2d = torch.tensor([[0.50, 0.40, 0.35, 0.10]], dtype=torch.float32)
    v_2d = torch.ones((1, 4, 8), dtype=torch.float32)
    v_2d[:, 2, :] = 10.0

    no_mod = score_vase_eviction(attn_2d, v_2d, value_norm_weight=0.0)
    assert torch.allclose(no_mod, attn_2d)

    mod = score_vase_eviction(attn_2d, v_2d, value_norm_weight=0.25)
    assert mod.shape == attn_2d.shape
    assert float(mod[0, 2]) > float(mod[0, 1])
    assert float(mod[0, 2]) > float(mod[0, 0])

    # GQA 4D [B, H_q=4, Q=2, S=6] with V [B, H_kv=2, S=6, D=8] and -inf masked entry.
    attn_4d = torch.tensor(
        [[[[0.2, 0.3, 0.25, 0.1, float("-inf"), float("-inf")]]]],
        dtype=torch.float32,
    ).expand(1, 4, 2, 6).clone()
    v_4d = torch.ones((1, 2, 6, 8), dtype=torch.float32)
    v_4d[:, :, 2, :] = 8.0
    mod_4d = score_vase_eviction(attn_4d, v_4d, value_norm_weight=0.25)
    assert mod_4d.shape == attn_4d.shape
    assert torch.isneginf(mod_4d[..., 4:]).all()
    assert torch.isfinite(mod_4d[..., :4]).all()
    assert (mod_4d[..., 2] > mod_4d[..., 1]).all()

    # Zero Value states must not produce NaN.
    mod_zero = score_vase_eviction(attn_2d, torch.zeros_like(v_2d), value_norm_weight=0.25)
    assert torch.isfinite(mod_zero).all()

    with pytest.raises(ValueError, match="value_norm_weight"):
        score_vase_eviction(attn_2d, v_2d, value_norm_weight=-0.1)


def test_sparse_r4kv_cache_vase_block_selection() -> None:
    cache = SparseR4KVCache(
        num_layers=1,
        n_kv_heads=2,
        head_dim=64,
        max_seq_len=64,
        page_size=4,
        top_k_blocks=4,
        n_sink_blocks=1,
        n_local_blocks=1,
        h_idx_k=1,
        d_idx=64,
        device="cpu",
        vase_value_norm_weight=0.0,
    )

    # 10 blocks (40 tokens). Sink=block 0, Local=block 9, 2 middle slots from blocks 1..8.
    n_blocks = 10
    seq_len = n_blocks * 4
    k = torch.zeros((1, 2, seq_len, 64), dtype=torch.float32)
    v = torch.ones((1, 2, seq_len, 64), dtype=torch.float32) * 0.25

    # Query aligns with dim 0. Give blocks 4 and 5 strong K match, block 3 slightly weaker K match,
    # but give block 3 a 20x higher Value L2 norm.
    for blk in range(n_blocks):
        lo, hi = blk * 4, (blk + 1) * 4
        if blk in (4, 5):
            k[:, :, lo:hi, 0] = 2.0
        elif blk == 3:
            k[:, :, lo:hi, 0] = 1.6
            v[:, :, lo:hi, :] = 5.0
        else:
            k[:, :, lo:hi, 0] = 0.2

    cache.write_range(0, k, v, start_pos=0)
    assert float(cache.v_blk_norm[0][0, 3]) > 10.0 * float(cache.v_blk_norm[0][0, 4])

    q_idx = torch.zeros((1, 1, 1, 64), dtype=torch.float32)
    q_idx[:, :, :, 0] = 1.0

    # Baseline (vase_value_norm_weight=0.0): picks sink 0, top middle {4, 5}, local 9 (evicts 3).
    sel_base, _ = cache.select_blocks(0, q_idx)
    base_list = sel_base.reshape(-1).tolist()
    assert base_list == [0, 4, 5, 9]

    # VaSE enabled: protects high Value-norm block 3 while keeping sink 0 and local 9.
    sel_vase, _ = cache.select_blocks(0, q_idx, vase_value_norm_weight=0.5)
    vase_list = sel_vase.reshape(-1).tolist()
    assert 0 in vase_list
    assert 9 in vase_list
    assert 3 in vase_list

    # write_one_gpu updates v_blk_norm and crop/reset clear it.
    cache.ensure_blocks(0, 41)
    k_one = torch.ones((1, 2, 1, 64), dtype=torch.float32)
    v_one = torch.ones((1, 2, 1, 64), dtype=torch.float32) * 3.0
    cache.write_one_gpu(0, torch.tensor([40], dtype=torch.int64), k_one, v_one)
    expected_norm = float(torch.linalg.vector_norm(v_one[0, 0, 0], ord=2).item())
    assert abs(float(cache.v_blk_norm[0][0, 10]) - expected_norm) < 1e-4

    cache.crop(16)
    assert float(cache.v_blk_norm[0][0, 4:].abs().sum().item()) == 0.0
    cache.reset()
    assert float(cache.v_blk_norm[0].abs().sum().item()) == 0.0


def test_build_and_apply_overthinking_logit_bias() -> None:
    class _MockTokenizer:
        def __init__(self) -> None:
            self.vocab = {
                "Wait": [5],
                " Wait": [15],
                "Hmm": [7],
                " Hmm": [1, 7],  # multi-token space split: token 1 (space) must NOT be penalized
                "Alternatively": [9],
                "Let me double check": [11, 12, 13, 14],
            }

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return list(self.vocab.get(text, []))

    tok = _MockTokenizer()
    assert "Wait" in DEFAULT_OVERTHINKING_MARKERS
    assert "Hmm" in DEFAULT_OVERTHINKING_MARKERS
    assert "Alternatively" in DEFAULT_OVERTHINKING_MARKERS
    assert "Let me double check" in DEFAULT_OVERTHINKING_MARKERS

    bias = build_overthinking_logit_bias(tok, penalty=-0.35)
    assert bias == {5: -0.35, 15: -0.35, 7: -0.35, 9: -0.35, 11: -0.35}
    assert 1 not in bias

    logits = torch.zeros((2, 20), dtype=torch.float32)
    penalized = apply_overthinking_penalty(logits, bias)
    assert torch.allclose(logits, torch.zeros_like(logits))  # non-mutating by default
    for tid in (5, 15, 7, 9, 11):
        assert torch.allclose(penalized[:, tid], torch.full((2,), -0.35))
    assert torch.allclose(penalized[:, 1], torch.zeros(2))

    # Sequence / tensor token_ids API with explicit scalar penalty and out-of-range filtering.
    pen_seq = apply_overthinking_penalty(logits, [5, 7, 999, -1], penalty=-0.5)
    assert torch.allclose(pen_seq[:, 5], torch.full((2,), -0.5))
    assert torch.allclose(pen_seq[:, 7], torch.full((2,), -0.5))
    assert torch.allclose(pen_seq[:, 9], torch.zeros(2))

    pen_t = apply_overthinking_penalty(
        logits.clone(), torch.tensor([5, 5, 9], dtype=torch.long), penalty=-0.25, in_place=True
    )
    assert torch.allclose(pen_t[:, 5], torch.full((2,), -0.25))
    assert torch.allclose(pen_t[:, 9], torch.full((2,), -0.25))

    with pytest.raises(ValueError, match="penalty"):
        build_overthinking_logit_bias(tok, penalty=0.25)
    with pytest.raises(ValueError, match="penalty"):
        apply_overthinking_penalty(logits, [5], penalty=0.1)
