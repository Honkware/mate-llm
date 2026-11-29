"""Tests for v2-M3 Frontier MoE parity helpers (Qwen3.8-Flash-Next, Hy4-Flash) and CPTC/TQIR upgrades."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mate.cptc import (
    DEFAULT_A0,
    DEFAULT_A1,
    HALF_TABLE_LEN,
    cptc_effective_depth,
    decode_e2m5_unsigned,
    decode_state_table,
    fit_empirical_cptc_lut,
    make_codebook,
    make_tqir_int4_codebook,
    shifted_multipliers,
    triangular_gaussian_lut,
)
from mate.engram import (
    HY4_FLASH_ENGRAM_LAYER_IDS,
    HY4_FLASH_ENGRAM_LAYER_IDS_1BASED,
    HY4_FLASH_ENGRAM_SEED_STRIDE,
    QWEN38_FLASH_NEXT_CONV_DILATION,
    QWEN38_FLASH_NEXT_CONV_KERNEL,
    QWEN38_FLASH_NEXT_ENGRAM_LAYER_ID,
    QWEN38_FLASH_NEXT_EOS_TOKEN_ID,
    QWEN38_FLASH_NEXT_IM_END_TOKEN_ID,
    Qwen38EngramLayer1,
    engram_rmsnorm_fp32,
    hash_ngrams,
    hy4_engram_hash_multipliers,
    hy4_engram_layer_seed,
    resolve_hy4_engram_layer_ids,
)
from mate.hybrid_decode import (
    DFly2DrafterHooks,
    apply_gdn_output_gate,
    hy4_clamped_swiglu,
    hy4_hyper_head,
    hy4_ihc_expand,
    hy4_ihc_read,
    hy4_rmsnorm,
    qwen4_gated_residual_final_mix,
    qwen4_gated_residual_read,
    qwen4_gated_residual_scatter,
)
from mate.quantize import CPTCTQIRCodec


def test_hy4_flash_engram_zero_based_layers_and_seed_stride() -> None:
    assert HY4_FLASH_ENGRAM_LAYER_IDS == (1, 11, 21, 31)
    assert resolve_hy4_engram_layer_ids() == (1, 11, 21, 31)
    assert resolve_hy4_engram_layer_ids(HY4_FLASH_ENGRAM_LAYER_IDS_1BASED, one_based=True) == (
        1,
        11,
        21,
        31,
    )
    assert resolve_hy4_engram_layer_ids([1, 11, 21, 31], one_based=False) == (1, 11, 21, 31)

    base_seed = 42
    for lid in HY4_FLASH_ENGRAM_LAYER_IDS:
        assert hy4_engram_layer_seed(base_seed, lid) == base_seed + 10007 * (lid + 1)

    tokens = np.array([101, 202, 303, 404, 505], dtype=np.int64)
    # Backwards-compatible call without layer_idx uses seed verbatim.
    h_direct = hash_ngrams(tokens, table_size=4096, seed=base_seed + HY4_FLASH_ENGRAM_SEED_STRIDE * 2)
    h_layer1 = hash_ngrams(tokens, table_size=4096, seed=base_seed, layer_idx=1)
    h_layer11 = hash_ngrams(tokens, table_size=4096, seed=base_seed, layer_idx=11)
    assert np.array_equal(h_direct, h_layer1)
    assert not np.array_equal(h_layer1, h_layer11)

    mults_a = hy4_engram_hash_multipliers(base_seed, layer_idx=1, num_multipliers=8, vocab_bound=120832)
    mults_b = hy4_engram_hash_multipliers(base_seed, layer_idx=11, num_multipliers=8, vocab_bound=120832)
    assert mults_a.shape == (8,)
    assert np.all((mults_a & 1) == 1)
    assert np.all((mults_a >= 1) & (mults_a < 120832))
    assert not np.array_equal(mults_a, mults_b)


def test_qwen38_flash_next_engram_eos_cut_and_dilation3_conv_parity() -> None:
    assert QWEN38_FLASH_NEXT_ENGRAM_LAYER_ID == 1
    assert QWEN38_FLASH_NEXT_EOS_TOKEN_ID == 248044
    assert QWEN38_FLASH_NEXT_IM_END_TOKEN_ID == 248046
    assert QWEN38_FLASH_NEXT_CONV_KERNEL == 4
    assert QWEN38_FLASH_NEXT_CONV_DILATION == 3

    eos = QWEN38_FLASH_NEXT_EOS_TOKEN_ID
    im_end = QWEN38_FLASH_NEXT_IM_END_TOKEN_ID
    seq_a = np.array([11, 22, eos, 33, 44], dtype=np.int64)
    seq_b = np.array([99, 88, eos, 33, 44], dtype=np.int64)
    # EOS=248044 cuts prior history, so suffixes after EOS hash identically.
    ha = hash_ngrams(seq_a, table_size=8192, min_order=2, max_order=3, num_heads=4, eos_token_id=eos)
    hb = hash_ngrams(seq_b, table_size=8192, min_order=2, max_order=3, num_heads=4, eos_token_id=eos)
    assert np.array_equal(ha[3:], hb[3:])

    # <|im_end|>=248046 does NOT cut n-gram history.
    seq_c = np.array([11, 22, im_end, 33, 44], dtype=np.int64)
    seq_d = np.array([99, 88, im_end, 33, 44], dtype=np.int64)
    hc = hash_ngrams(seq_c, table_size=8192, min_order=2, max_order=3, num_heads=4, eos_token_id=eos)
    hd = hash_ngrams(seq_d, table_size=8192, min_order=2, max_order=3, num_heads=4, eos_token_id=eos)
    assert not np.array_equal(hc[3:], hd[3:])

    # Verify plain FP32 Engram norm (no +1 offset by default) and dilation=3 sequence vs step parity.
    torch.manual_seed(7)
    bsz, seq_len, n_streams, dim = 2, 13, 4, 16
    x_probe = torch.randn(bsz, n_streams, dim, dtype=torch.bfloat16)
    w_probe = torch.randn(n_streams, dim, dtype=torch.bfloat16) * 0.5 + 0.25
    norm_out = engram_rmsnorm_fp32(x_probe, w_probe, eps=1e-6)
    assert norm_out.dtype == torch.float32
    ref_norm = (
        x_probe.float()
        * torch.rsqrt((x_probe.float() ** 2).mean(dim=-1, keepdim=True) + 1e-6)
        * w_probe.float()
    )
    assert torch.allclose(norm_out, ref_norm, atol=1e-6, rtol=1e-6)

    layer1 = Qwen38EngramLayer1(
        key_proj_weight=torch.randn(n_streams * dim, dim) * 0.1,
        value_proj_weight=torch.randn(dim, dim) * 0.1,
        norm_key_weight=torch.randn(n_streams, dim) * 0.2 + 1.0,
        norm_query_weight=torch.randn(n_streams, dim) * 0.2 + 1.0,
        norm_conv_weight=torch.randn(n_streams, dim) * 0.2 + 1.0,
        conv1d_weight=torch.randn(n_streams * dim, 4) * 0.2,
    )
    streams = torch.randn(bsz, seq_len, n_streams, dim, dtype=torch.float32)
    emb = torch.randn(bsz, seq_len, dim, dtype=torch.float32)

    out_seq = layer1.forward_sequence(streams, emb, update_ring=False)
    layer1.reset_state()
    step_outs = [layer1.forward_step(streams[:, t], emb[:, t]) for t in range(seq_len)]
    out_steps = torch.stack(step_outs, dim=1)
    assert torch.allclose(out_seq, out_steps, atol=1e-5, rtol=1e-5)

    # Confirm dilation=3 taps lag 9 (t=0 influences t=9) rather than lag 1..2.
    emb_alt = emb.clone()
    emb_alt[:, 0] += 3.0
    out_alt = layer1.forward_sequence(streams, emb_alt, update_ring=False)
    assert float((out_alt[:, 9] - out_seq[:, 9]).abs().max().item()) > 1e-3
    assert float((out_alt[:, 1] - out_seq[:, 1]).abs().max().item()) == 0.0
    assert float((out_alt[:, 2] - out_seq[:, 2]).abs().max().item()) == 0.0


def test_qwen4_gated_residual_and_gdn_sigmoid_vs_silu_gate() -> None:
    torch.manual_seed(11)
    bsz, seq_len, n_streams, hidden, rank = 2, 3, 4, 32, 8
    streams = torch.randn(bsz, seq_len, n_streams, hidden, dtype=torch.float32)
    hc_norm_w = torch.randn(n_streams, hidden, dtype=torch.float32) * 0.1
    w_down = torch.randn(rank, n_streams * hidden, dtype=torch.float32) * 0.05
    w_up = torch.randn(n_streams * hidden, rank, dtype=torch.float32) * 0.05
    w_inj_proj = torch.randn(n_streams, n_streams * hidden, dtype=torch.float32) * 0.05
    sublayer_out = torch.randn(bsz, seq_len, hidden, dtype=torch.float32)

    mixed, w_inj = qwen4_gated_residual_read(
        streams, hc_norm_w, w_down, w_up, block_inject_weight=w_inj_proj, eps=1e-6
    )
    assert w_inj is not None
    r_next = qwen4_gated_residual_scatter(streams, sublayer_out, w_inj)

    # Independent reference implementing exact qwen4_exp GatedResidual equations.
    xn = torch.empty_like(streams)
    for c in range(n_streams):
        rc = streams[:, :, c, :]
        xn[:, :, c, :] = rc * torch.rsqrt((rc * rc).mean(dim=-1, keepdim=True) + 1e-6) * (1.0 + hc_norm_w[c])
    xn_flat = xn.reshape(bsz, seq_len, n_streams * hidden)
    lo = F.silu(F.linear(xn_flat, w_down) / 4.0)
    gate = torch.sigmoid(F.linear(lo, w_up)).reshape(bsz, seq_len, n_streams, hidden)
    ref_mixed = 0.25 * (gate * xn).sum(dim=-2)
    ref_winj = 2.0 * torch.sigmoid(F.linear(xn_flat, w_inj_proj) / 4.0)
    ref_next = streams + sublayer_out.unsqueeze(-2) * ref_winj.unsqueeze(-1)

    assert torch.allclose(mixed, ref_mixed, atol=1e-6, rtol=1e-6)
    assert torch.allclose(w_inj, ref_winj, atol=1e-6, rtol=1e-6)
    assert torch.allclose(r_next, ref_next, atol=1e-6, rtol=1e-6)

    # Final mixer runs read without block_inject_weight and without any final model.norm.
    final_out = qwen4_gated_residual_final_mix(streams, hc_norm_w, w_down, w_up, eps=1e-6)
    assert torch.allclose(final_out, ref_mixed, atol=1e-6, rtol=1e-6)

    # GDN output gate: sigmoid vs silu, preserving plain * w (no 1+w) on linear_attn.norm.weight.
    out = torch.randn(1, 4, 16, dtype=torch.float32)
    norm_w = torch.full((16,), 0.5, dtype=torch.float32)
    z = torch.randn(1, 4, 16, dtype=torch.float32)
    y_sig = apply_gdn_output_gate(out, norm_w, z, norm_eps=1e-6, output_gate_type="sigmoid")
    y_silu = apply_gdn_output_gate(out, norm_w, z, norm_eps=1e-6, output_gate_type="silu")
    base_norm = out * torch.rsqrt((out * out).mean(dim=-1, keepdim=True) + 1e-6) * norm_w
    assert torch.allclose(y_sig, base_norm * torch.sigmoid(z), atol=1e-6, rtol=1e-6)
    assert torch.allclose(y_silu, base_norm * F.silu(z), atol=1e-6, rtol=1e-6)
    assert not torch.allclose(y_sig, y_silu)
    with pytest.raises(ValueError):
        apply_gdn_output_gate(out, norm_w, z, output_gate_type="gelu")


def test_hy4_flash_fp32_ihc_hyper_head_clamped_swiglu_and_dfly2_hooks() -> None:
    torch.manual_seed(19)
    bsz, n_streams, hidden = 2, 4, 32
    streams = torch.randn(bsz, n_streams, hidden, dtype=torch.bfloat16)
    hc_fn = torch.randn(2 * n_streams, n_streams * hidden, dtype=torch.float32) * 0.05
    hc_base = torch.randn(2 * n_streams, dtype=torch.float32) * 0.1
    hc_scale = torch.tensor([0.5, 0.75], dtype=torch.float32)

    collapsed, post_w = hy4_ihc_read(
        streams, hc_fn, hc_base, hc_scale, norm_eps=1e-6, hc_eps=1e-4, hc_magnitude=2.0
    )
    assert collapsed.dtype == torch.bfloat16
    assert post_w.dtype == torch.float32
    sub_out = torch.randn(bsz, hidden, dtype=torch.bfloat16)
    streams_next = hy4_ihc_expand(streams, sub_out, post_w)
    assert streams_next.dtype == torch.float32

    # Zero sublayer output leaves FP32 streams strictly unchanged (identity residual, no Sinkhorn).
    unchanged = hy4_ihc_expand(streams, torch.zeros_like(sub_out), post_w)
    assert torch.allclose(unchanged, streams.float(), atol=0.0, rtol=0.0)

    # HYV4FlashHyperHead + plain final model.norm (FP32 normalize -> cast -> multiply).
    head_w = torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=torch.float32)
    final_nw = torch.randn(hidden, dtype=torch.bfloat16) * 0.2 + 1.0
    head_out = hy4_hyper_head(
        streams_next, head_w, final_norm_weight=final_nw, final_norm_eps=1e-6, out_dtype=torch.bfloat16
    )
    ref_collapsed = (streams_next * 0.25).sum(dim=-2).to(torch.bfloat16)
    ref_head = hy4_rmsnorm(ref_collapsed, final_nw, eps=1e-6)
    assert torch.allclose(head_out, ref_head, atol=0.0, rtol=0.0)

    # Clamped SwiGLU applies ONLY to routed experts; shared/dense remain unclamped.
    gate = torch.tensor([-10.0, 2.0, 12.0], dtype=torch.float32)
    up = torch.tensor([-15.0, 3.0, 15.0], dtype=torch.float32)
    routed_y = hy4_clamped_swiglu(gate, up, swiglu_limit=7.0, is_routed=True)
    shared_y = hy4_clamped_swiglu(gate, up, swiglu_limit=7.0, is_routed=False)
    ref_routed = F.silu(gate.clamp(max=7.0)) * up.clamp(min=-7.0, max=7.0)
    ref_shared = F.silu(gate) * up
    assert torch.allclose(routed_y, ref_routed, atol=1e-6)
    assert torch.allclose(shared_y, ref_shared, atol=1e-6)
    assert not torch.allclose(routed_y, shared_y)

    # DFly2 5-layer drafter KV Share + Index Share hooks.
    hooks = DFly2DrafterHooks(num_layers=5, target_sparse_layer_map=(0, 1, 5, 9, 13), max_topk=2048)
    assert hooks.extra_kv_bytes() == 0
    assert not hooks.should_run(is_prefill=True)
    assert hooks.should_run(is_prefill=False)

    kv_sentinel = torch.zeros(1, 32, 576)
    idx_wide = torch.arange(4096, dtype=torch.int32).unsqueeze(0)
    hooks.bind_target_kv(5, kv_sentinel)
    hooks.publish_target_indices(5, idx_wide)
    assert hooks.get_shared_kv(2) is kv_sentinel
    shared_idx = hooks.get_shared_indices(2)
    assert shared_idx is not None and shared_idx.shape == (1, 2048)
    hooks.clear_indices()
    assert hooks.get_shared_indices(2) is None


def test_cptc_effective_depth_empirical_lut_and_tqir_int4_codebook() -> None:
    # Unmasked 16-bit window coefficient invariant: L = 16 - ctz(a0 | a1).
    for depth in range(6, 17):
        sa0, sa1 = shifted_multipliers(depth, DEFAULT_A0, DEFAULT_A1)
        assert cptc_effective_depth(sa0, sa1) == depth
    with pytest.raises(ValueError):
        cptc_effective_depth(0, 0)

    # Bimodal rotated distribution: empirical LUT must beat fixed standard-normal LUT.
    rng = np.random.default_rng(2026)
    n_tiles, tile_len = 16, 256
    signs = rng.choice([-1.0, 1.0], size=(n_tiles, tile_len))
    bimodal = (signs * 1.0 + rng.normal(0.0, 0.12, size=(n_tiles, tile_len))).astype(np.float32)

    emp_lut = fit_empirical_cptc_lut(bimodal, bits=2, trellis_depth=10)
    std_lut = triangular_gaussian_lut()
    assert emp_lut.shape == (HALF_TABLE_LEN,)
    assert emp_lut.dtype == np.float32
    assert float(emp_lut[-1]) == 0.0
    assert np.all(emp_lut <= 0.0)

    codec_std = CPTCTQIRCodec(bits=2, trellis_depth=10)
    p_std, s_std = codec_std.encode_tiles(bimodal)
    d_std = codec_std.decode_tiles(p_std, s_std)
    mse_std = float(np.mean((bimodal - d_std) ** 2))

    # Build a codebook with the swappable 64-byte empirical LUT (0% runtime overhead).
    cb_std = make_codebook(bits=2, trellis_depth=10)
    codec_emp = CPTCTQIRCodec(bits=2, trellis_depth=10)
    codec_emp.codebook = type(cb_std)(
        bits=cb_std.bits,
        trellis_depth=cb_std.trellis_depth,
        a0=cb_std.a0,
        a1=cb_std.a1,
        lut_f32=emp_lut,
        lut_i8=cb_std.lut_i8,
        lut_e2m5=cb_std.lut_e2m5,
        i8_scale=cb_std.i8_scale,
    )
    codec_emp._state_vals = decode_state_table(codec_emp.codebook)
    p_emp, s_emp = codec_emp.encode_tiles(bimodal)
    d_emp = codec_emp.decode_tiles(p_emp, s_emp)
    mse_emp = float(np.mean((bimodal - d_emp) ** 2))
    assert mse_emp < mse_std * 0.7, f"expected empirical LUT MSE ({mse_emp:.5f}) << std ({mse_std:.5f})"

    # Heavy-tailed Student-t(df=3) distribution: empirical LUT also reduces MSE.
    heavy = rng.standard_t(df=3.0, size=(n_tiles, tile_len)).astype(np.float32)
    emp_heavy = fit_empirical_cptc_lut(heavy, bits=2, trellis_depth=10)
    p_hs, s_hs = codec_std.encode_tiles(heavy)
    mse_h_std = float(np.mean((heavy - codec_std.decode_tiles(p_hs, s_hs)) ** 2))

    codec_emp.codebook = type(cb_std)(
        bits=cb_std.bits,
        trellis_depth=cb_std.trellis_depth,
        a0=cb_std.a0,
        a1=cb_std.a1,
        lut_f32=emp_heavy,
        lut_i8=cb_std.lut_i8,
        lut_e2m5=cb_std.lut_e2m5,
        i8_scale=cb_std.i8_scale,
    )
    codec_emp._state_vals = decode_state_table(codec_emp.codebook)
    p_he, s_he = codec_emp.encode_tiles(heavy)
    mse_h_emp = float(np.mean((heavy - codec_emp.decode_tiles(p_he, s_he)) ** 2))
    assert mse_h_emp < mse_h_std

    # TQIR Table VI FP-encoded INT4 codebook maps cleanly onto integer grid [-7..7] (< 1e-6 error).
    for bits in (2, 3):
        cb_i4 = make_tqir_int4_codebook(bits=bits, trellis_depth=12)
        assert cb_i4.i8_scale == 1.0
        assert float(cb_i4.lut_f32[-1]) == 0.0
        assert float(cb_i4.lut_f32[0]) == -7.0
        assert np.allclose(-decode_e2m5_unsigned(cb_i4.lut_e2m5), cb_i4.lut_f32, atol=1e-6)
        state_vals = decode_state_table(cb_i4)
        grid_err = float(np.max(np.abs(state_vals - np.rint(state_vals))))
        assert grid_err < 1e-6
        assert float(np.min(state_vals)) == -7.0
        assert float(np.max(state_vals)) == 7.0
        assert set(np.unique(np.rint(state_vals).astype(np.int32)).tolist()) == set(range(-7, 8))
