from __future__ import annotations

import numpy as np
import torch

from mate._bridge import get_lib, np_ptr
from mate.cptc import (
    decode_e2m5_unsigned,
    decode_state_table,
    effective_bits_from_mse,
    encode_e2m5_unsigned,
    make_codebook,
    triangular_gaussian_lut,
)
from mate.quantize import CPTCTQIRCodec, SUBSPACE_DIM, dequantize_matrix, quantize_matrix


def test_triangular_lut_matches_paper_outer_tail_and_zero_center():
    lut = triangular_gaussian_lut()
    assert lut.shape == (64,)
    assert abs(float(lut[0]) - (-3.7392)) < 1e-3
    assert float(lut[63]) == 0.0
    assert np.all(np.diff(lut) > 0.0)


def test_e2m5_unsigned_roundtrip_preserves_lut_magnitudes():
    mags = -triangular_gaussian_lut()
    codes = encode_e2m5_unsigned(mags)
    rec = decode_e2m5_unsigned(codes)
    assert codes.dtype == np.uint8
    assert float(np.max(np.abs(rec - mags))) < 0.07
    assert rec[63] == 0.0


def test_subspace_fwht_is_self_inverse_and_norm_preserving():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((16, 256), dtype=np.float32)
    y = x.copy()
    lib = get_lib()
    lib.mate_fwht_rows(np_ptr(y), 16, 256, SUBSPACE_DIM)
    assert np.allclose(np.linalg.norm(y, axis=1), np.linalg.norm(x, axis=1), atol=1e-4)
    lib.mate_fwht_rows(np_ptr(y), 16, 256, SUBSPACE_DIM)
    assert np.allclose(y, x, atol=1e-4)


def test_signed_fwht_inverse_recovers_original_matrix():
    rng = np.random.default_rng(13)
    x = np.ascontiguousarray(rng.standard_normal((8, 256)), dtype=np.float32)
    signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=256)
    rot = np.empty_like(x)
    rec = np.empty_like(x)
    lib = get_lib()
    lib.mate_signed_fwht_rows(np_ptr(x), np_ptr(signs), np_ptr(rot), 8, 256, SUBSPACE_DIM, 0)
    lib.mate_signed_fwht_rows(np_ptr(rot), np_ptr(signs), np_ptr(rec), 8, 256, SUBSPACE_DIM, 1)
    assert np.allclose(rec, x, atol=1e-4)


def test_cptc_trellis_beats_scalar_lloyd_max_ceiling_on_gaussian():
    rng = np.random.default_rng(42)
    tiles = rng.standard_normal((32, 256)).astype(np.float32)

    # Scalar 4-bit Lloyd-Max ceiling is 3.36 effective bits; CPTC at L=12 must clear 3.75+.
    codec_4 = CPTCTQIRCodec(bits=4, trellis_depth=12)
    packed, scales = codec_4.encode_tiles(tiles)
    rec = codec_4.decode_tiles(packed, scales)
    mse = float(np.mean((tiles - rec) ** 2))
    eff_4 = effective_bits_from_mse(mse, float(np.var(tiles)))
    assert eff_4 > 3.75, f"expected >3.75 effective bits at K=4 L=12, got {eff_4:.3f}"

    # Scalar 2-bit Lloyd-Max ceiling is ~1.58 effective bits; CPTC at L=12 must clear 1.80+.
    codec_2 = CPTCTQIRCodec(bits=2, trellis_depth=12)
    p2, s2 = codec_2.encode_tiles(tiles)
    r2 = codec_2.decode_tiles(p2, s2)
    eff_2 = effective_bits_from_mse(float(np.mean((tiles - r2) ** 2)), float(np.var(tiles)))
    assert eff_2 > 1.80, f"expected >1.80 effective bits at K=2 L=12, got {eff_2:.3f}"


def test_cptc_int8_decode_matches_float_decode_times_scale():
    rng = np.random.default_rng(9)
    tiles = rng.standard_normal((8, 256)).astype(np.float32)
    codec = CPTCTQIRCodec(bits=3, trellis_depth=10, quantize_lut_to_i8=True)
    packed, scales = codec.encode_tiles(tiles)
    dec_f32 = codec.decode_tiles(packed, scales)

    dec_i8 = np.empty((8, 256), dtype=np.int8)
    cb = codec.codebook
    get_lib().mate_cptc_decode_tiles_i8(
        np_ptr(packed), np_ptr(cb.lut_i8), np_ptr(dec_i8),
        8, 256, cb.bits, cb.trellis_depth, cb.a0, cb.a1,
    )
    rebuilt = dec_i8.astype(np.float32) * cb.i8_scale * scales[:, None]
    assert np.allclose(dec_f32, rebuilt, atol=1e-5)


def test_beam_pruned_viterbi_encodes_depth_14_cleanly():
    rng = np.random.default_rng(19)
    tiles = rng.standard_normal((4, 256)).astype(np.float32)
    codec = CPTCTQIRCodec(bits=3, trellis_depth=14, beam_width=256)
    packed, scales = codec.encode_tiles(tiles)
    rec = codec.decode_tiles(packed, scales)
    eff = effective_bits_from_mse(float(np.mean((tiles - rec) ** 2)), float(np.var(tiles)))
    assert eff > 2.65


def test_ldlq_hessian_quantization_reduces_output_error_on_anisotropic_inputs():
    torch.manual_seed(5)
    w = torch.randn(64, 256) * 0.05
    # Strongly anisotropic input covariance: first 32 channels carry 10x larger activations.
    scales = torch.ones(256)
    scales[:32] = 10.0
    x_cal = torch.randn(512, 256) * scales
    hessian = (x_cal.T @ x_cal) / x_cal.shape[0]

    qm_mse = quantize_matrix(w, bits=2, trellis_depth=10, mode="mse", seed=1)
    qm_ldlq = quantize_matrix(w, bits=2, trellis_depth=10, mode="ldlq", hessian=hessian, seed=1)

    y_ref = x_cal @ w.T
    err_mse = float(torch.mean((y_ref - x_cal @ dequantize_matrix(qm_mse).T) ** 2))
    err_ldlq = float(torch.mean((y_ref - x_cal @ dequantize_matrix(qm_ldlq).T) ** 2))
    assert err_ldlq <= err_mse * 1.02


def test_state_table_is_zero_centered_across_trellis_depths():
    for depth in (8, 10, 12):
        cb = make_codebook(bits=3, trellis_depth=depth)
        st = decode_state_table(cb)
        assert abs(float(st.mean())) < 0.05
        assert 0.90 < float(st.std()) < 1.10


def test_multithreaded_tile_encode_and_decode_are_bit_exact(monkeypatch):
    rng = np.random.default_rng(77)
    tiles = rng.standard_normal((320, 256)).astype(np.float32)
    codec = CPTCTQIRCodec(bits=3, trellis_depth=10)

    monkeypatch.setenv("MATE_NUM_THREADS", "1")
    p1, s1 = codec.encode_tiles(tiles)
    d1 = codec.decode_tiles(p1, s1)

    monkeypatch.setenv("MATE_NUM_THREADS", "4")
    p4, s4 = codec.encode_tiles(tiles)
    d4 = codec.decode_tiles(p4, s4)

    assert np.array_equal(p1, p4)
    assert np.array_equal(s1, s4)
    assert np.array_equal(d1, d4)


def test_collect_hessians_deduplicates_shared_inputs():
    from mate.hf import collect_hessians

    class SharedInputBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(64, 64, bias=False)
            self.k_proj = torch.nn.Linear(64, 64, bias=False)
            self.v_proj = torch.nn.Linear(64, 64, bias=False)
            self.o_proj = torch.nn.Linear(64, 64, bias=False)

        def forward(self, x):
            y = self.q_proj(x) + self.k_proj(x) + self.v_proj(x)
            return self.o_proj(y)

    torch.manual_seed(3)
    mod = SharedInputBlock()
    batches = [torch.randn(2, 8, 64) for _ in range(3)]
    hs = collect_hessians(mod, batches, {"q_proj", "k_proj", "v_proj", "o_proj"})
    assert hs["q_proj"] is hs["k_proj"]
    assert hs["q_proj"] is hs["v_proj"]
    assert hs["o_proj"] is not hs["q_proj"]

    x_all = torch.cat([b.reshape(-1, 64) for b in batches], dim=0)
    expected = (x_all.T @ x_all) / x_all.shape[0]
    assert torch.allclose(hs["q_proj"], expected, atol=1e-5, rtol=1e-5)


def test_register_fwht_matches_exact_hadamard_across_block_sizes():
    from mate._hadamard import _hadamard_matrix

    rng = np.random.default_rng(123)
    lib = get_lib()
    for block_size in (2, 4, 8, 16, 32, 64, 128, 256):
        cols = max(block_size * 2, 256)
        x = np.ascontiguousarray(rng.standard_normal((8, cols)), dtype=np.float32)
        y = x.copy()
        lib.mate_fwht_rows(np_ptr(y), 8, cols, block_size)

        h = np.asarray(_hadamard_matrix(block_size), dtype=np.float32)
        ref = (x.reshape(-1, block_size) @ h).reshape(x.shape)
        max_err = float(np.max(np.abs(y - ref)))
        assert max_err < 1e-5, f"FWHT mismatch at B={block_size}: max_err={max_err}"

    for block_size in (64, 128, 256):
        x = np.ascontiguousarray(rng.standard_normal((4, 512)), dtype=np.float32)
        signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=512)
        rot = np.empty_like(x)
        rec = np.empty_like(x)
        lib.mate_signed_fwht_rows(np_ptr(x), np_ptr(signs), np_ptr(rot), 4, 512, block_size, 0)
        lib.mate_signed_fwht_rows(np_ptr(rot), np_ptr(signs), np_ptr(rec), 4, 512, block_size, 1)
        assert float(np.max(np.abs(rec - x))) < 1e-5


def test_ih4_cpu_gemv_large_in_k_pool_matches_1t():
    from mate._bridge import (
        build_ih4_u7_luts,
        cpu_fwht_quant_i16_xsum,
        cpu_pool_create,
        cpu_pool_destroy,
        ih4_cpu_gemv_r8,
        ih4_cpu_gemv_u7,
        repack_cptc_r8,
        repack_cptc_u7_rows,
    )
    from mate.cptc import IH4_DP4A_A0, IH4_DP4A_A1, IH4_DP4A_INV_SCALE

    rng = np.random.default_rng(321)
    out_n, in_k, sub_dim, bits, depth = 32, 18944, 128, 3, 10
    n_blocks = out_n // (256 // sub_dim)
    n_groups = in_k // sub_dim
    packed_w = rng.integers(0, 256, size=(n_blocks, n_groups, 32 * bits), dtype=np.uint8)
    ts = rng.uniform(0.01, 0.05, size=(n_blocks, n_groups)).astype(np.float32)
    signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=in_k)
    r8 = repack_cptc_r8(packed_w, n_blocks, n_groups, bits, depth)
    u7 = repack_cptc_u7_rows(packed_w, n_blocks, n_groups, bits, depth)
    luts = build_ih4_u7_luts(IH4_DP4A_A0, IH4_DP4A_A1)

    pool = cpu_pool_create(2)
    try:
        for batch_m in (1, 4):
            x = rng.standard_normal((batch_m, in_k)).astype(np.float32)
            x_i16, x_sc, x_sum = cpu_fwht_quant_i16_xsum(x, signs, subspace_dim=sub_dim)

            y_r8_1t = ih4_cpu_gemv_r8(
                r8, ts, x_i16, x_sc, x_sum, out_n, in_k, bits, depth,
                a0=IH4_DP4A_A0, a1=IH4_DP4A_A1, inv_scale=IH4_DP4A_INV_SCALE,
                subspace_dim=sub_dim, pool_ptr=0, num_threads=1,
            )
            y_r8_2t = ih4_cpu_gemv_r8(
                r8, ts, x_i16, x_sc, x_sum, out_n, in_k, bits, depth,
                a0=IH4_DP4A_A0, a1=IH4_DP4A_A1, inv_scale=IH4_DP4A_INV_SCALE,
                subspace_dim=sub_dim, pool_ptr=pool,
            )
            np.testing.assert_array_equal(y_r8_1t, y_r8_2t)

            y_u7_1t = ih4_cpu_gemv_u7(
                u7, ts, x_i16, x_sc, x_sum, out_n, in_k, bits, depth,
                a0=IH4_DP4A_A0, a1=IH4_DP4A_A1, inv_scale=IH4_DP4A_INV_SCALE,
                subspace_dim=sub_dim, pool_ptr=0, num_threads=1, luts=luts,
            )
            y_u7_2t = ih4_cpu_gemv_u7(
                u7, ts, x_i16, x_sc, x_sum, out_n, in_k, bits, depth,
                a0=IH4_DP4A_A0, a1=IH4_DP4A_A1, inv_scale=IH4_DP4A_INV_SCALE,
                subspace_dim=sub_dim, pool_ptr=pool, luts=luts,
            )
            np.testing.assert_array_equal(y_u7_1t, y_u7_2t)
    finally:
        cpu_pool_destroy(pool)


