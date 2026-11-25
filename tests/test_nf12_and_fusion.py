"""Tests for NF12 lossless BF16 compression, FusedTrellisProjection, and quantized lm_head."""
from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

from loom.fused_proj import (
    BandedLMHeadLinear,
    FusedTrellisProjection,
    can_fuse,
    quantize_lm_head,
)
from loom.hf import quantize_model
from loom.linear import TrellisLinear, _fwht_torch_subspace
from loom.moe import RoleQuantPolicy
from loom.nf12 import NF12Embedding, NF12Linear, nf12_pack, nf12_unpack


# ---------------------------------------------------------------------------
# 1. NF12 Lossless 12-Bit BF16 Compression Tests
# ---------------------------------------------------------------------------


def test_nf12_exhaustive_all_65536_bf16_bit_patterns() -> None:
    """Every single one of the 65,536 possible BF16 bit patterns must roundtrip bit-exact."""
    all_u16 = torch.arange(65536, dtype=torch.int32).to(torch.uint16)
    orig = all_u16.view(torch.bfloat16).reshape(256, 256)
    packed = nf12_pack(orig)
    unpacked = nf12_unpack(packed)
    assert unpacked.dtype == torch.bfloat16
    assert unpacked.shape == orig.shape
    assert torch.equal(unpacked.view(torch.uint16), orig.view(torch.uint16))


def test_nf12_special_values_outliers_and_sentinel_collision() -> None:
    """Verify bit-exact roundtrip on -0.0, subnormals, Inf, NaN payloads, outliers, and meta==0."""
    special_bits = torch.tensor(
        [
            0x0000,  # +0.0
            0x8000,  # -0.0
            0x0001,  # smallest positive subnormal
            0x007F,  # largest positive subnormal
            0x8001,  # smallest negative subnormal
            0x807F,  # largest negative subnormal
            0x7F80,  # +Inf
            0xFF80,  # -Inf
            0x7FC0,  # canonical quiet NaN
            0x7FC1,  # quiet NaN with payload
            0x7F81,  # signaling NaN with payload
            0xFFFF,  # negative NaN with all-ones payload
            0x0080,  # smallest positive normal
            0x7F7F,  # largest finite positive BF16
            0xFF7F,  # largest finite negative BF16
            0x3F80,  # +1.0
        ],
        dtype=torch.int32,
    ).to(torch.uint16)

    torch.manual_seed(7)
    normal_w = (torch.randn(16, 64) * 0.02).to(torch.bfloat16)
    # Inject special bit patterns and extreme outliers across rows.
    w_bits = normal_w.view(torch.uint16).clone()
    w_bits[0, :16] = special_bits
    w_bits[1, 0] = torch.tensor(0x8000, dtype=torch.uint16)  # isolated -0.0
    w_bits[2, 7] = torch.tensor(0x7F80, dtype=torch.uint16)  # isolated +Inf
    w_bits[3, 3] = torch.tensor(0x7FC5, dtype=torch.uint16)  # isolated NaN payload
    w = w_bits.view(torch.bfloat16)

    packed = nf12_pack(w)
    unpacked = nf12_unpack(packed)
    assert torch.equal(unpacked.view(torch.uint16), w.view(torch.uint16))

    # All +1.0 tensor: optimal exp_base shifts below 63 so meta != 0 and escapes == 0.
    ones = torch.ones((8, 64), dtype=torch.bfloat16)
    p_ones = nf12_pack(ones)
    assert p_ones.n_escapes == 0
    assert torch.equal(nf12_unpack(p_ones).view(torch.uint16), ones.view(torch.uint16))

    # Forcing exp_base=63 on all +1.0 produces meta==0 for every group -> all escaped, bit-exact.
    p_forced = nf12_pack(ones, exp_base=63)
    assert p_forced.n_escapes == 8 * 8
    assert torch.equal(nf12_unpack(p_forced).view(torch.uint16), ones.view(torch.uint16))


def test_nf12_normal_weights_compression_and_non_mult8_shapes() -> None:
    """Realistic normal LLM weights compress near 12.0 bpw; non-multiple-of-8 K stays bit-exact."""
    torch.manual_seed(11)
    w = (torch.randn(256, 512) * 0.02).to(torch.bfloat16)
    packed = nf12_pack(w)
    unpacked = nf12_unpack(packed)
    assert torch.equal(unpacked.view(torch.uint16), w.view(torch.uint16))
    # In-window fraction on Gaussian weights should yield > 1.25x lossless compression (max 1.333x).
    assert packed.compression_ratio() > 1.25
    assert packed.effective_bpw() < 12.8
    assert packed.escape_rate < 0.06

    for k in (1, 3, 7, 9, 13, 125):
        w_odd = (torch.randn(11, k) * 0.05).to(torch.bfloat16)
        p_odd = nf12_pack(w_odd)
        u_odd = nf12_unpack(p_odd)
        assert u_odd.shape == (11, k)
        assert torch.equal(u_odd.view(torch.uint16), w_odd.view(torch.uint16))


def test_nf12_linear_zero_diff_and_tied_embedding() -> None:
    """NF12Linear matches nn.Linear with 0.0 max diff; NF12Embedding + as_tied_linear share buffers."""
    torch.manual_seed(23)
    for in_f, out_f, row_chunk, use_bias in [
        (128, 256, 512, True),
        (128, 300, 64, True),   # exercises multi-chunk row unpack path
        (61, 95, 32, False),    # non-multiple-of-8 in_features + chunking
    ]:
        lin = nn.Linear(in_f, out_f, bias=use_bias).to(torch.bfloat16)
        nf12_lin = NF12Linear.from_linear(lin, row_chunk=row_chunk)
        x = torch.randn(3, 5, in_f, dtype=torch.bfloat16)
        ref = lin(x)
        got = nf12_lin(x)
        assert got.shape == ref.shape
        assert got.dtype == ref.dtype
        assert (got - ref).abs().max().item() == 0.0
        assert nf12_lin.weight_bytes() < lin.weight.numel() * 2
        assert nf12_lin.compression_ratio() > 1.0

    # Tied NF12Embedding + as_tied_linear sharing the exact same compressed buffers.
    vocab, hidden = 256, 128
    emb = nn.Embedding(vocab, hidden).to(torch.bfloat16)
    head = nn.Linear(hidden, vocab, bias=False).to(torch.bfloat16)
    head.weight = emb.weight

    nf12_emb = NF12Embedding.from_embedding(emb)
    tied_head = nf12_emb.as_tied_linear(row_chunk=64)

    # Verify exact buffer sharing (zero memory duplication).
    assert tied_head.low_bytes.data_ptr() == nf12_emb.low_bytes.data_ptr()
    assert tied_head.meta.data_ptr() == nf12_emb.meta.data_ptr()
    assert tied_head.escapes.data_ptr() == nf12_emb.escapes.data_ptr()
    assert nf12_emb.compression_ratio() > 1.25

    ids = torch.randint(0, vocab, (2, 17))
    emb_ref = emb(ids)
    emb_got = nf12_emb(ids)
    assert torch.equal(emb_got.view(torch.uint16), emb_ref.view(torch.uint16))

    h = torch.randn(2, 17, hidden, dtype=torch.bfloat16)
    head_ref = head(h)
    head_got = tied_head(h)
    assert (head_got - head_ref).abs().max().item() == 0.0


# ---------------------------------------------------------------------------
# 2. FusedTrellisProjection (QKV and Gate+Up) + hf.py Shared Signs Tests
# ---------------------------------------------------------------------------


def test_fused_trellis_projection_qkv_and_gate_up_parity() -> None:
    """Fused QKV & Gate+Up match separate TrellisLinear layers (<1e-6) for shared & distinct signs."""
    torch.manual_seed(31)
    in_f = 128

    # QKV with shared signs_in and biases (GQA-like shapes: 128, 64, 64).
    q_lin = nn.Linear(in_f, 128, bias=True)
    k_lin = nn.Linear(in_f, 64, bias=True)
    v_lin = nn.Linear(in_f, 64, bias=True)
    q_t = TrellisLinear.from_linear(q_lin, bits=3, trellis_depth=8, seed=100)
    k_t = TrellisLinear.from_linear(k_lin, bits=3, trellis_depth=8, seed=100)
    v_t = TrellisLinear.from_linear(v_lin, bits=3, trellis_depth=8, seed=100)

    assert can_fuse([q_t, k_t, v_t])
    assert FusedTrellisProjection.can_fuse([q_t, k_t, v_t], require_shared_signs=True)

    fused_qkv = FusedTrellisProjection.from_trellis_linears([q_t, k_t, v_t])
    assert fused_qkv.shared_signs is True
    assert fused_qkv.fused_linear is not None
    assert fused_qkv.out_sizes == (128, 64, 64)
    assert fused_qkv.out_features == 256

    x = torch.randn(2, 5, in_f)
    ref_q, ref_k, ref_v = q_t(x), k_t(x), v_t(x)
    got_q, got_k, got_v = fused_qkv(x)

    # Zero-copy split views share the exact same underlying storage.
    assert got_q.untyped_storage().data_ptr() == got_k.untyped_storage().data_ptr()
    assert got_k.untyped_storage().data_ptr() == got_v.untyped_storage().data_ptr()

    assert (got_q - ref_q).abs().max().item() < 1e-6
    assert (got_k - ref_k).abs().max().item() < 1e-6
    assert (got_v - ref_v).abs().max().item() < 1e-6

    # Pre-rotated forward_from_rotated(x_rot) parity (as fed by rmsnorm_fwht).
    x_rot = _fwht_torch_subspace(x, fused_qkv.signs_in, fused_qkv.subspace_dim, inverse=False)
    rot_q, rot_k, rot_v = fused_qkv.forward_from_rotated(x_rot, out_dtype=x.dtype)
    assert rot_q.untyped_storage().data_ptr() == rot_k.untyped_storage().data_ptr()
    assert (rot_q - ref_q).abs().max().item() < 1e-6
    assert (rot_k - ref_k).abs().max().item() < 1e-6
    assert (rot_v - ref_v).abs().max().item() < 1e-6

    # Gate+Up with shared signs_in (no bias).
    gate_t = TrellisLinear.from_linear(nn.Linear(in_f, 192, bias=False), bits=4, trellis_depth=8, seed=200)
    up_t = TrellisLinear.from_linear(nn.Linear(in_f, 192, bias=False), bits=4, trellis_depth=8, seed=200)
    fused_gu = FusedTrellisProjection.from_trellis_linears([gate_t, up_t])
    assert fused_gu.shared_signs is True
    g_ref, u_ref = gate_t(x), up_t(x)
    g_got, u_got = fused_gu(x)
    assert (g_got - g_ref).abs().max().item() < 1e-6
    assert (u_got - u_ref).abs().max().item() < 1e-6

    x_rot_gu = _fwht_torch_subspace(x, fused_gu.signs_in, fused_gu.subspace_dim, inverse=False)
    g_rot, u_rot = fused_gu.forward_from_rotated(x_rot_gu, out_dtype=x.dtype)
    assert (g_rot - g_ref).abs().max().item() < 1e-6
    assert (u_rot - u_ref).abs().max().item() < 1e-6

    # Legacy checkpoint fallback: distinct signs_in (shared_signs=False).
    q_leg = TrellisLinear.from_linear(q_lin, bits=3, trellis_depth=8, seed=10)
    k_leg = TrellisLinear.from_linear(k_lin, bits=3, trellis_depth=8, seed=11)
    v_leg = TrellisLinear.from_linear(v_lin, bits=3, trellis_depth=8, seed=12)
    assert can_fuse([q_leg, k_leg, v_leg])
    assert not can_fuse([q_leg, k_leg, v_leg], require_shared_signs=True)

    fused_leg = FusedTrellisProjection.from_trellis_linears([q_leg, k_leg, v_leg])
    assert fused_leg.shared_signs is False
    assert fused_leg.fused_linear is None
    lq, lk, lv = fused_leg(x)
    assert (lq - q_leg(x)).abs().max().item() < 1e-6
    assert (lk - k_leg(x)).abs().max().item() < 1e-6
    assert (lv - v_leg(x)).abs().max().item() < 1e-6

    x_rot_leg = _fwht_torch_subspace(x, fused_leg.signs_in, fused_leg.subspace_dim, inverse=False)
    rlq, rlk, rlv = fused_leg.forward_from_rotated(x_rot_leg, out_dtype=x.dtype)
    assert (rlq - q_leg(x)).abs().max().item() < 1e-6
    assert (rlk - k_leg(x)).abs().max().item() < 1e-6
    assert (rlv - v_leg(x)).abs().max().item() < 1e-6

    # Incompatible bitwidths cannot fuse.
    bad_bits = TrellisLinear.from_linear(k_lin, bits=4, trellis_depth=8, seed=100)
    assert not can_fuse([q_t, bad_bits])
    with pytest.raises(ValueError):
        FusedTrellisProjection.from_trellis_linears([q_t, bad_bits])

    # Non-tile-aligned out_features (odd rows with subspace_dim=128 -> tile_rows=2).
    a_odd = TrellisLinear.from_linear(nn.Linear(128, 13, bias=True), bits=3, trellis_depth=8, seed=55)
    b_odd = TrellisLinear.from_linear(nn.Linear(128, 9, bias=False), bits=3, trellis_depth=8, seed=55)
    fused_odd = FusedTrellisProjection.from_trellis_linears([a_odd, b_odd])
    oa, ob = fused_odd(x)
    assert (oa - a_odd(x)).abs().max().item() < 1e-6
    assert (ob - b_odd(x)).abs().max().item() < 1e-6


class _TinyTransformerBlock(nn.Module):
    def __init__(self, hidden: int = 128, kv_dim: int = 64, inter: int = 192) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.k_proj = nn.Linear(hidden, kv_dim, bias=False)
        self.self_attn.v_proj = nn.Linear(hidden, kv_dim, bias=False)
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.mlp.up_proj = nn.Linear(hidden, inter, bias=False)
        self.mlp.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.self_attn.q_proj(x)
        k = self.self_attn.k_proj(x)
        v = self.self_attn.v_proj(x)
        h = x + self.self_attn.o_proj(q + k.repeat(1, 1, 2) * 0.1 + v.repeat(1, 1, 2) * 0.1)
        g = self.mlp.gate_proj(h)
        u = self.mlp.up_proj(h)
        return h + self.mlp.down_proj(torch.nn.functional.silu(g) * u)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 128, hidden: int = 128, n_layers: int = 2, tie: bool = False) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_TinyTransformerBlock(hidden=hidden) for _ in range(n_layers)])
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        if tie:
            self.lm_head.weight = self.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for blk in self.layers:
            h = blk(h)
        return self.lm_head(h)


def test_hf_quantize_model_assigns_shared_sibling_signs_in() -> None:
    """quantize_model assigns identical signs_in to {q,k,v} and {gate,up} within each layer."""
    torch.manual_seed(41)
    model = _TinyCausalLM(vocab=128, hidden=128, n_layers=2)
    rep = quantize_model(
        model,
        policy=RoleQuantPolicy(dense_bits=3, trellis_depth=8),
        mode="mse",
        seed=7,
    )
    assert rep.layers_quantized == 14
    assert isinstance(model.lm_head, nn.Linear)  # default lm_head_mode="skip"

    for blk in model.layers:
        q = blk.self_attn.q_proj
        k = blk.self_attn.k_proj
        v = blk.self_attn.v_proj
        g = blk.mlp.gate_proj
        u = blk.mlp.up_proj
        assert isinstance(q, TrellisLinear) and isinstance(k, TrellisLinear) and isinstance(v, TrellisLinear)
        assert isinstance(g, TrellisLinear) and isinstance(u, TrellisLinear)

        # Siblings share exact signs_in.
        assert torch.equal(q.signs_in, k.signs_in)
        assert torch.equal(q.signs_in, v.signs_in)
        assert torch.equal(g.signs_in, u.signs_in)

        # Directly fusible with shared_signs=True and exact parity.
        fused_qkv = FusedTrellisProjection.from_trellis_linears([q, k, v])
        fused_gu = FusedTrellisProjection.from_trellis_linears([g, u])
        assert fused_qkv.shared_signs is True
        assert fused_gu.shared_signs is True

        x = torch.randn(2, 4, 128)
        fq, fk, fv = fused_qkv(x)
        assert (fq - q(x)).abs().max().item() < 1e-6
        assert (fk - k(x)).abs().max().item() < 1e-6
        assert (fv - v(x)).abs().max().item() < 1e-6

        fg, fu = fused_gu(x)
        assert (fg - g(x)).abs().max().item() < 1e-6
        assert (fu - u(x)).abs().max().item() < 1e-6

    # Different layers still receive distinct signs_in seeds.
    assert not torch.equal(
        model.layers[0].self_attn.q_proj.signs_in,
        model.layers[1].self_attn.q_proj.signs_in,
    )
    assert not torch.equal(
        model.layers[0].mlp.gate_proj.signs_in,
        model.layers[1].mlp.gate_proj.signs_in,
    )


# ---------------------------------------------------------------------------
# 3. quantize_lm_head & quantize_model(..., lm_head_mode=...) Tests
# ---------------------------------------------------------------------------


def test_quantize_lm_head_nf12_trellis4_and_banded() -> None:
    """Verify quantize_lm_head across nf12 (tied & untied), trellis4, and banded modes."""
    torch.manual_seed(53)
    vocab, hidden = 128, 128
    ids = torch.randint(0, vocab, (2, 6))

    # 3a. NF12 tied embed_tokens + lm_head (exact 0.0 diff vs BF16 reference).
    m_tied = _TinyCausalLM(vocab=vocab, hidden=hidden, n_layers=1, tie=True).to(torch.bfloat16)
    with torch.no_grad():
        ref_tied_logits = m_tied(ids)
    nf12_head = quantize_lm_head(m_tied, mode="nf12", tie_embeddings=True)
    assert isinstance(nf12_head, NF12Linear)
    assert isinstance(m_tied.embed_tokens, NF12Embedding)
    assert isinstance(m_tied.lm_head, NF12Linear)
    assert m_tied.lm_head.low_bytes.data_ptr() == m_tied.embed_tokens.low_bytes.data_ptr()
    with torch.no_grad():
        got_tied_logits = m_tied(ids)
    assert (got_tied_logits - ref_tied_logits).abs().max().item() == 0.0

    # 3b. Trellis4 lm_head (~4x smaller, accurate logits).
    m_t4 = _TinyCausalLM(vocab=vocab, hidden=hidden, n_layers=1, tie=False)
    with torch.no_grad():
        ref_t4 = m_t4(ids)
    t4_head = quantize_lm_head(m_t4, mode="trellis4", trellis_depth=8, seed=9)
    assert isinstance(t4_head, TrellisLinear)
    assert t4_head.bits == 4
    assert t4_head.weight_bytes() < (vocab * hidden * 2) / 3.0
    with torch.no_grad():
        got_t4 = m_t4(ids)
    assert got_t4.shape == ref_t4.shape
    assert torch.isfinite(got_t4).all()
    rel_err_t4 = (got_t4 - ref_t4).norm() / ref_t4.norm().clamp(min=1e-6)
    assert rel_err_t4.item() < 0.15

    # 3c. Banded lm_head with explicit heavy-tailed token probabilities.
    m_band = _TinyCausalLM(vocab=vocab, hidden=hidden, n_layers=1, tie=False)
    ranks = torch.arange(1, vocab + 1, dtype=torch.float32)
    probs = (1.0 / (ranks ** 1.5))
    probs = probs / probs.sum()
    with torch.no_grad():
        ref_band = m_band(ids)
    band_head = quantize_lm_head(
        m_band,
        mode="banded",
        token_probs=probs,
        target_bpw=2.75,
        n_bands=8,
        min_bits=2,
        max_bits=4,
        trellis_depth=8,
        seed=13,
    )
    assert isinstance(band_head, BandedLMHeadLinear)
    # Hot tokens get higher bitwidth than tail tokens.
    assert band_head.plan.band_bits[0] > band_head.plan.band_bits[-1]
    assert max(band_head.band_bits) == 4
    assert min(band_head.band_bits) == 2
    assert band_head.compression_ratio() > 4.0
    with torch.no_grad():
        got_band = m_band(ids)
    assert got_band.shape == ref_band.shape
    assert torch.isfinite(got_band).all()
    # Hot tokens (top 16) have lower relative error than tail tokens.
    hot_err = (got_band[..., :16] - ref_band[..., :16]).pow(2).mean().item()
    assert hot_err < 0.05

    # 3d. Banded lm_head with hot_precision="bf16" keeps hottest band in lossless BF16.
    m_hot = _TinyCausalLM(vocab=vocab, hidden=hidden, n_layers=1, tie=False)
    hot_head = quantize_lm_head(
        m_hot,
        mode="banded",
        token_probs=probs,
        target_bpw=2.75,
        n_bands=8,
        min_bits=2,
        max_bits=4,
        trellis_depth=8,
        hot_precision="bf16",
    )
    assert isinstance(hot_head, BandedLMHeadLinear)
    assert 16 in hot_head.band_bits
    assert any(b <= 3 for b in hot_head.band_bits)
    with torch.no_grad():
        out_hot = m_hot(ids)
    assert out_hot.shape == ref_band.shape
    assert torch.isfinite(out_hot).all()


def test_quantize_model_lm_head_mode_wiring() -> None:
    """quantize_model supports lm_head_mode in ('skip', 'nf12', 'trellis4', 'banded')."""
    torch.manual_seed(67)
    base = _TinyCausalLM(vocab=128, hidden=128, n_layers=1, tie=False)
    cal = [torch.randint(0, 128, (2, 6))]
    pol = RoleQuantPolicy(dense_bits=3, trellis_depth=8)

    m_skip = copy.deepcopy(base)
    r_skip = quantize_model(m_skip, policy=pol, lm_head_mode="skip")
    assert isinstance(m_skip.lm_head, nn.Linear)
    assert r_skip.layers_quantized == 7
    assert "head" not in r_skip.by_role

    m_nf12 = copy.deepcopy(base)
    r_nf12 = quantize_model(m_nf12, policy=pol, lm_head_mode="nf12")
    assert isinstance(m_nf12.lm_head, NF12Linear)
    assert r_nf12.layers_quantized == 8
    assert r_nf12.by_role.get("head") == 1

    m_t4 = copy.deepcopy(base)
    r_t4 = quantize_model(m_t4, policy=pol, lm_head_mode="trellis4")
    assert isinstance(m_t4.lm_head, TrellisLinear)
    assert m_t4.lm_head.bits == 4
    assert r_t4.layers_quantized == 8
    assert r_t4.by_role.get("head") == 1

    m_band = copy.deepcopy(base)
    r_band = quantize_model(m_band, policy=pol, calibration_batches=cal, lm_head_mode="banded")
    assert isinstance(m_band.lm_head, BandedLMHeadLinear)
    assert r_band.layers_quantized == 8
    assert r_band.by_role.get("head") == 1
    with torch.no_grad():
        logits = m_band(cal[0])
    assert logits.shape == (2, 6, 128)
    assert torch.isfinite(logits).all()

    with pytest.raises(ValueError):
        quantize_model(copy.deepcopy(base), policy=pol, lm_head_mode="invalid")
