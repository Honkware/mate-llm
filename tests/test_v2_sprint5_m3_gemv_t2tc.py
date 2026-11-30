"""Sprint 5 S5-M3 tests: U16 FWHT/CODA, CurveTQ + XOR-Trellis 2b, and SplitE2M1-T2TC."""
from __future__ import annotations

import inspect
from pathlib import Path
import re

import numpy as np
import pytest
import torch

from mate.cptc import decode_state_table, make_codebook
from mate.cuda_ext._ops_gemv import (
    SPLIT_E2M1_SFA_HI,
    SPLIT_E2M1_SFA_LO,
    TILE_FLAG_CURVETQ_START,
    TILE_FLAG_XOR_TRELLIS_2B,
    XOR_TRELLIS_DEFAULT_MASKS,
    decode_tile_curvetq_xor2b_ref,
    e2m1_nibble_to_f32,
    f32_to_e2m1_nibble,
    pack_tile_meta,
    split_e2m1_bake_lut,
    split_e2m1_dequant_lut,
    trellis_gemm_t2tc,
    u16_coda_epilogue_ref,
    u16_fused_gemv_coda_ref,
    u16_fwht_quant_prologue_ref,
    ue4m3_to_f32,
    unpack_tile_meta,
    xor_trellis_2b_idx,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
GEMV_V3_CUH = REPO_ROOT / "mate" / "csrc" / "mate_gemv_v3.cuh"
OPS_GEMV_PY = REPO_ROOT / "mate" / "cuda_ext" / "_ops_gemv.py"
THIS_TEST = Path(__file__).resolve()


# ---------------------------------------------------------------------------
# 1. SplitE2M1-T2TC Numerical Parity & Accuracy
# ---------------------------------------------------------------------------

def test_split_e2m1_ue4m3_exact_scales() -> None:
    assert ue4m3_to_f32(0x38) == 1.0
    assert ue4m3_to_f32(0x20) == 0.125
    assert SPLIT_E2M1_SFA_HI == 0x38383838
    assert SPLIT_E2M1_SFA_LO == 0x20202020


def test_split_e2m1_dual_plane_accuracy_vs_single_plane() -> None:
    cb = make_codebook(bits=3, trellis_depth=10)
    state_vals = decode_state_table(cb).astype(np.float32)

    pair_lut, w_fp4_scale = split_e2m1_bake_lut(state_vals)
    assert pair_lut.dtype == np.uint8
    assert pair_lut.shape == (1024,)

    # Reconstruct via exact dual-plane MMA scales (1.0 and 2^-3 = 0.125)
    dual_recon = split_e2m1_dequant_lut(pair_lut, w_fp4_scale, sfa_hi_byte=0x38, sfa_lo_byte=0x20)

    # Single-plane E2M1 reconstruction (a_i only)
    single_recon = np.array(
        [e2m1_nibble_to_f32(int(p) & 0xF) * w_fp4_scale for p in pair_lut],
        dtype=np.float32,
    )

    rmse_single = float(np.sqrt(np.mean((state_vals - single_recon) ** 2)))
    rmse_dual = float(np.sqrt(np.mean((state_vals - dual_recon) ** 2)))
    assert rmse_dual < rmse_single * 0.25, (
        f"Expected SplitE2M1 RMSE ({rmse_dual:.6f}) to be <25% of single-plane E2M1 ({rmse_single:.6f})"
    )


def test_split_e2m1_sequential_two_pass_gemm_parity() -> None:
    rng = np.random.default_rng(2026)
    state_vals = rng.standard_normal(1024).astype(np.float32)
    pair_lut, w_fp4_scale = split_e2m1_bake_lut(state_vals)

    # Synthetic tile indices [N=16, K=64]
    idx = rng.integers(0, 1024, size=(16, 64), dtype=np.int32)
    x = rng.standard_normal((8, 64)).astype(np.float32)

    # Reference fused dual-plane weights
    w_dual = split_e2m1_dequant_lut(pair_lut, w_fp4_scale)[idx]
    y_ref = x @ w_dual.T

    # Sequential two-pass accumulation reusing tmp_f with SFA_HI=0x38 and SFA_LO=0x20
    a_hi = np.vectorize(lambda p: e2m1_nibble_to_f32(int(p) & 0xF), otypes=[np.float32])(pair_lut[idx])
    a_lo = np.vectorize(lambda p: e2m1_nibble_to_f32((int(p) >> 4) & 0xF), otypes=[np.float32])(pair_lut[idx])
    tmp_f = (x @ a_hi.T) * ue4m3_to_f32(0x38)
    tmp_f = tmp_f + (x @ a_lo.T) * ue4m3_to_f32(0x20)
    y_seq = tmp_f * w_fp4_scale

    np.testing.assert_allclose(y_seq, y_ref, rtol=1e-5, atol=1e-5)


def test_trellis_gemm_t2tc_exposes_opt_in_split_e2m1_flag() -> None:
    sig = inspect.signature(trellis_gemm_t2tc)
    assert "split_e2m1" in sig.parameters
    assert sig.parameters["split_e2m1"].default is False


# ---------------------------------------------------------------------------
# 2. CurveTQ tile_meta & XOR-Trellis 2b Decode Parity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("scale_in", [0.00390625, 0.125, 1.0, 3.75, 16.5])
@pytest.mark.parametrize("start_state", [0, 1, 255, 1023, 4095])
@pytest.mark.parametrize("flags", [0x0, TILE_FLAG_CURVETQ_START, TILE_FLAG_XOR_TRELLIS_2B, 0x3])
def test_curvetq_tile_meta_pack_unpack_roundtrip(
    scale_in: float, start_state: int, flags: int
) -> None:
    meta = pack_tile_meta(scale_in, start_state=start_state, flags=flags)
    assert 0 <= meta <= 0xFFFFFFFF
    scale_out, start_out, flags_out = unpack_tile_meta(meta)
    assert scale_out == float(np.float16(scale_in))
    assert start_out == start_state
    assert flags_out == flags


@pytest.mark.parametrize("trellis_depth", [8, 9, 10, 11, 12])
def test_xor_trellis_2b_default_masks_full_gf2_rank(trellis_depth: int) -> None:
    n_states = 1 << trellis_depth
    counts = np.zeros(16, dtype=np.int64)
    for q in range(n_states):
        idx = xor_trellis_2b_idx(q, masks=XOR_TRELLIS_DEFAULT_MASKS, trellis_depth=trellis_depth)
        assert 0 <= idx < 16
        counts[idx] += 1
    # Full GF(2) rank 4 implies exact uniform partition of all 2^L states across 16 buckets.
    assert np.all(counts == (n_states // 16)), f"Non-uniform bucket counts for L={trellis_depth}: {counts}"


def _pack_symbols_le(syms: np.ndarray, bits: int) -> np.ndarray:
    total_bits = len(syms) * bits
    out = np.zeros(total_bits // 8, dtype=np.uint8)
    for t, sym in enumerate(syms):
        bp = t * bits
        byte_i = bp >> 3
        bit_off = bp & 7
        shifted = int(sym) << bit_off
        out[byte_i] |= shifted & 0xFF
        if bit_off + bits > 8:
            out[byte_i + 1] |= (shifted >> 8) & 0xFF
    return out


def test_curvetq_explicit_start_state_and_xor2b_decode_parity() -> None:
    rng = np.random.default_rng(42)
    bits = 2
    trellis_depth = 10
    m_bits = trellis_depth - bits
    m_mask = (1 << m_bits) - 1
    u_mask = (1 << trellis_depth) - 1

    syms = rng.integers(0, 1 << bits, size=256, dtype=np.int32)
    packed = _pack_symbols_le(syms, bits)
    palette = np.linspace(-2.0, 2.0, 16, dtype=np.float32)
    state_vals = np.array(
        [palette[xor_trellis_2b_idx(q, trellis_depth=trellis_depth)] for q in range(1 << trellis_depth)],
        dtype=np.float32,
    )

    # Choose explicit start_state different from wrapped tail state
    tail_state = 0
    for j in range(m_bits // bits):
        tail_state |= int(syms[256 - (m_bits // bits) + j]) << (j * bits)
    explicit_start = (tail_state ^ 0xA5) & m_mask
    scale_f = 0.5

    # 1) Legacy tail-biting (flags=0)
    meta_legacy = pack_tile_meta(scale_f, start_state=0, flags=0)
    dec_legacy = decode_tile_curvetq_xor2b_ref(
        packed, meta_legacy, bits, trellis_depth, state_vals=state_vals
    )

    # 2) CurveTQ explicit start-state (flags=0x1)
    meta_curvetq = pack_tile_meta(scale_f, start_state=explicit_start, flags=TILE_FLAG_CURVETQ_START)
    dec_curvetq = decode_tile_curvetq_xor2b_ref(
        packed, meta_curvetq, bits, trellis_depth, state_vals=state_vals
    )

    # 3) CurveTQ + XOR-Trellis 2b (flags=0x3)
    meta_both = pack_tile_meta(
        scale_f,
        start_state=explicit_start,
        flags=TILE_FLAG_CURVETQ_START | TILE_FLAG_XOR_TRELLIS_2B,
    )
    dec_both = decode_tile_curvetq_xor2b_ref(
        packed, meta_both, bits, trellis_depth, palette_16=palette
    )

    # Linear state machine verification for CurveTQ
    expected_curvetq = np.empty(256, dtype=np.float32)
    state = explicit_start
    for t in range(256):
        q = (state | (int(syms[t]) << m_bits)) & u_mask
        expected_curvetq[t] = scale_f * state_vals[q]
        state = (q >> bits) & m_mask

    np.testing.assert_allclose(dec_curvetq, expected_curvetq, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(dec_both, expected_curvetq, rtol=1e-6, atol=1e-6)
    # After t >= m_bits // bits, legacy and CurveTQ histories converge identically
    np.testing.assert_allclose(dec_legacy[m_bits // bits :], dec_curvetq[m_bits // bits :], rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. U16 FWHT Prologue + CODA Residual/RMSNorm Epilogue Numerical Parity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("subspace_dim", [64, 128])
@pytest.mark.parametrize("rmsnorm_offset", [0.0, 1.0])
def test_u16_fwht_prologue_and_coda_epilogue_parity(
    subspace_dim: int, rmsnorm_offset: float
) -> None:
    torch.manual_seed(7)
    in_features = subspace_dim * 2 - 11  # non-multiple to test zero-padding
    padded_in = subspace_dim * 2
    out_features = 96

    x = torch.randn(1, in_features, dtype=torch.float32)
    signs_in = torch.where(torch.randn(padded_in) >= 0, 1.0, -1.0)
    w_rot = torch.randn(out_features, padded_in, dtype=torch.float32) * 0.1
    svh = torch.rand(out_features, dtype=torch.float32) + 0.5
    residual = torch.randn(1, out_features, dtype=torch.float32)
    rmsnorm_w = torch.randn(out_features, dtype=torch.float32) * 0.25 + 1.0
    eps = 1e-6

    x_i8, x_scales, x_bias = u16_fwht_quant_prologue_ref(
        x, signs_in=signs_in, subspace_dim=subspace_dim
    )
    assert x_i8.shape == (1, padded_in)
    assert x_i8.dtype == torch.int8
    assert x_scales.shape == (1, padded_in // subspace_dim)
    assert x_bias.shape == (1, padded_in // 64)

    # Verify x_bias matches exact -255 * sum_64(x_i8) formula
    expected_bias = -255 * x_i8.reshape(1, padded_in // 64, 64).to(torch.int32).sum(dim=-1)
    assert torch.equal(x_bias, expected_bias)

    # Verify end-to-end fused U16 GEMV + CODA matches explicit dequant + svh + residual + RMSNorm
    y_fused = u16_fused_gemv_coda_ref(
        x,
        w_rot,
        signs_in=signs_in,
        subspace_dim=subspace_dim,
        svh=svh,
        residual=residual,
        rmsnorm_w=rmsnorm_w,
        rmsnorm_eps=eps,
        rmsnorm_offset=rmsnorm_offset,
    )
    x_deq = (x_i8.reshape(1, -1, subspace_dim).to(torch.float32) * x_scales.unsqueeze(-1)).reshape(1, padded_in)
    acc = x_deq @ w_rot.t()
    y_manual = acc * svh + residual
    inv_rms = torch.rsqrt(y_manual.pow(2).mean(dim=-1, keepdim=True) + eps)
    y_manual = (y_manual * inv_rms) * (rmsnorm_w + rmsnorm_offset)

    torch.testing.assert_close(y_fused, y_manual, rtol=1e-6, atol=1e-6)

    # Verify CODA epilogue without RMSNorm matches svh * acc + residual
    y_no_norm = u16_coda_epilogue_ref(acc, svh=svh, residual=residual)
    torch.testing.assert_close(y_no_norm, acc * svh + residual, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. Source-Level Verification: sm_120a Guards, Zero Weight cvt.e2m1x2, U16 & CurveTQ
# ---------------------------------------------------------------------------

def test_gemv_v3_cuh_s5_m3_source_contracts_and_sm120a_hygiene() -> None:
    src = GEMV_V3_CUH.read_text(encoding="ascii")

    # Canonical sm_120a PTX feature guard
    assert "#define MATE_V3_HAS_SM120A_PTX 1" in src
    for macro in (
        "__CUDA_ARCH_FEAT_SM120_ALL",
        "__CUDA_ARCH_FEAT_SM121_ALL",
        "__CUDA_ARCH_FAMILY_SPECIFIC__",
        "MATE_ARCH_SM120A",
    ):
        assert macro in src, f"Missing canonical sm_120a guard macro: {macro}"

    # STRICT sm_120a invariants: NO tcgen05, NO wgmma, NO TMEM, NO TMA multicast
    for forbidden in ("tcgen05", "wgmma", "TMEM", "tmem", "multicast"):
        assert forbidden not in src, f"Forbidden sm_120a token found in mate_gemv_v3.cuh: {forbidden}"

    # SplitE2M1-T2TC required symbols & constants
    for sym in (
        "state_e2m1_pair[1024]",
        "v3_t2tc_extract_oct_e2m1_plane_smem",
        "bool SPLIT_E2M1 = false",
        "SFA_HI = 0x38383838u",
        "SFA_LO = 0x20202020u",
        "v3_t2tc_split_e2m1_env",
    ):
        assert sym in src, f"Missing SplitE2M1 symbol in mate_gemv_v3.cuh: {sym}"

    # Verify v3_t2tc_extract_oct_e2m1_plane_smem has ZERO runtime cvt.e2m1x2 on weights
    m_plane = re.search(
        r"v3_t2tc_extract_oct_e2m1_plane_smem\s*\(.*?\n\}",
        src,
        flags=re.DOTALL,
    )
    assert m_plane is not None, "Could not locate v3_t2tc_extract_oct_e2m1_plane_smem body"
    plane_body = m_plane.group(0)
    assert "cvt.rn.satfinite.e2m1x2" not in plane_body
    assert "v3_f32x2_to_e2m1x2" not in plane_body

    # CurveTQ + XOR-Trellis 2b compile-time template specializations
    for sym in (
        "v3_unpack_tile_meta",
        "v3_xor_trellis_2b_idx",
        "v3_xor_trellis_2b_lookup_i8",
        "bool CURVETQ_META = false, bool XOR_TRELLIS_2B = false",
        "if constexpr (CURVETQ_META)",
        "if constexpr (XOR_TRELLIS_2B",
        "__byte_perm",
        "trellis_gemv_v3_i8_xor2b_curvetq_kernel",
    ):
        assert sym in src, f"Missing CurveTQ/XOR-Trellis symbol in mate_gemv_v3.cuh: {sym}"

    # U16 FWHT prologue + CODA epilogue + rho-aware dispatch
    for sym in (
        "v3_itq3s_fwht_quant_prologue",
        "v3_coda_epilogue_store",
        "rho_avoid_1warp_cliff = (dev_major == 8 || dev_major == 9)",
        "pair_row_threshold",
    ):
        assert sym in src, f"Missing U16 symbol in mate_gemv_v3.cuh: {sym}"


def test_s5_m3_files_ascii_and_repo_hygiene() -> None:
    forbidden_word = "pre" + "set"
    for path in (GEMV_V3_CUH, OPS_GEMV_PY, THIS_TEST):
        raw = path.read_bytes()
        non_ascii = [b for b in raw if b >= 128]
        assert not non_ascii, f"Non-ASCII byte(s) found in {path}"
        text = raw.decode("ascii")
        assert forbidden_word not in text.lower(), f"Forbidden word found in {path}"
