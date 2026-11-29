"""Unit tests for v2-M1a GPTAQ LDLQ, curvature-Schur Viterbi, SignRot, svh, and L=11/12 FP32 LUT."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from mate._hadamard import _hadamard_matrix
from mate.cptc import decode_state_table, make_codebook, triangular_gaussian_lut
from mate.quantize import (
    CPTCTQIRCodec,
    TILE_LEN,
    compute_gptaq_cross_hessian,
    compute_svh_scales,
    curvature_schur_viterbi_encode,
    dequantize_matrix,
    diagonal_curvature_viterbi_encode,
    load_checkpoint,
    optimize_signrot_signs,
    quantize_matrix,
    quantize_matrix_ldlq,
    save_checkpoint,
)


def _make_correlated_block_hessian(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((dim, dim)).astype(np.float64)
    scales = np.exp(np.linspace(-1.5, 1.5, dim))
    h = (a * scales[None, :]).T @ (a * scales[None, :]) / float(dim)
    h += 0.05 * np.eye(dim, dtype=np.float64)
    return h


def test_gptaq_ldlq_reduces_asymmetric_output_error_under_activation_drift():
    torch.manual_seed(17)
    out_features, in_features, n_tokens = 32, 256, 512
    w = torch.randn(out_features, in_features, dtype=torch.float32) * 0.08
    x_fp = torch.randn(n_tokens, in_features, dtype=torch.float32)

    # Simulate upstream quantization drift: structured channel shrinkage plus cross-channel mix.
    drift_scale = torch.linspace(0.75, 1.15, in_features, dtype=torch.float32)
    x_q = x_fp * drift_scale + 0.12 * torch.roll(x_fp, shifts=1, dims=1) + 0.03 * torch.randn_like(x_fp)

    h_q = (x_q.T @ x_q) / float(n_tokens)
    dx_x = compute_gptaq_cross_hessian(x_fp, x_q)
    assert dx_x.shape == (in_features, in_features)

    qm_std = quantize_matrix_ldlq(w, h_q, bits=3, trellis_depth=10, seed=5)
    qm_gptaq = quantize_matrix_ldlq(
        w, h_q, bits=3, trellis_depth=10, dX_X=dx_x, gptaq_alpha=0.5, seed=5
    )

    y_fp = x_fp @ w.T
    err_std = float(torch.linalg.norm(y_fp - x_q @ dequantize_matrix(qm_std).T))
    err_gptaq = float(torch.linalg.norm(y_fp - x_q @ dequantize_matrix(qm_gptaq).T))
    assert err_gptaq < err_std * 0.90

    # Also verify Schur-replay LDLQ path with GPTAQ.
    qm_schur_std = quantize_matrix_ldlq(
        w, h_q, bits=2, trellis_depth=8, schur_replay=True, seed=5
    )
    qm_schur_gptaq = quantize_matrix_ldlq(
        w, h_q, bits=2, trellis_depth=8, schur_replay=True, dX_X=dx_x, gptaq_alpha=0.5, seed=5
    )
    err_schur_std = float(torch.linalg.norm(y_fp - x_q @ dequantize_matrix(qm_schur_std).T))
    err_schur_gptaq = float(torch.linalg.norm(y_fp - x_q @ dequantize_matrix(qm_schur_gptaq).T))
    assert err_schur_gptaq < err_schur_std * 0.90


def test_curvature_schur_viterbi_valid_bitstream_and_beats_single_pass():
    rng = np.random.default_rng(29)
    n_tiles = 12
    subspace_dim = 128
    tile_rows = TILE_LEN // subspace_dim
    tiles = rng.standard_normal((n_tiles, TILE_LEN)).astype(np.float32)

    s_gg = _make_correlated_block_hessian(subspace_dim, seed=31)
    d_col = np.diag(s_gg).astype(np.float32)
    h_out = np.tile(np.array([1.0, 9.0], dtype=np.float32), n_tiles)

    cb = make_codebook(bits=2, trellis_depth=8)
    codec = CPTCTQIRCodec(bits=2, trellis_depth=8)

    # Single-pass without grid search or Schur feedback.
    p_1p, s_1p = diagonal_curvature_viterbi_encode(
        tiles,
        d_col,
        cb,
        scale_iters=1,
        init_scale_grid=(1.0,),
        h_out=h_out,
        subspace_dim=subspace_dim,
    )
    dec_1p = codec.decode_tiles(p_1p, s_1p)

    # Multi-pass curvature-weighted Viterbi + 5-point scale search + 16-col Schur feedback.
    p_mp, s_mp = curvature_schur_viterbi_encode(
        tiles,
        d_col,
        cb,
        schur_hessian=s_gg,
        schur_block=16,
        h_out=h_out,
        scale_iters=3,
        subspace_dim=subspace_dim,
    )
    dec_mp = codec.decode_tiles(p_mp, s_mp)

    # Identical CPTC packed format and decode path.
    assert p_mp.shape == p_1p.shape
    assert p_mp.dtype == np.uint8
    assert s_mp.shape == s_1p.shape
    assert np.all(np.isfinite(dec_mp))

    row_w = h_out.reshape(n_tiles, tile_rows).astype(np.float64)

    def _block_hess_loss(rec: np.ndarray) -> float:
        err = (tiles - rec).reshape(n_tiles, tile_rows, subspace_dim).astype(np.float64)
        es = np.einsum("nrk,kj->nrj", err, s_gg)
        return float(np.sum(row_w[:, :, None] * err * es))

    loss_1p = _block_hess_loss(dec_1p)
    loss_mp = _block_hess_loss(dec_mp)
    assert loss_mp < loss_1p

    # Also verify pure diagonal weighted MSE improves from 1-pass to 3-pass + 5-pt grid.
    col_w = np.tile(d_col, tile_rows)[None, :] * np.repeat(row_w.astype(np.float32), subspace_dim, axis=1)
    p_3p, s_3p = diagonal_curvature_viterbi_encode(
        tiles,
        d_col,
        cb,
        scale_iters=3,
        h_out=h_out,
        subspace_dim=subspace_dim,
    )
    dec_3p = codec.decode_tiles(p_3p, s_3p)
    wmse_1p = float(np.mean(col_w * (tiles - dec_1p) ** 2))
    wmse_3p = float(np.mean(col_w * (tiles - dec_3p) ** 2))
    assert wmse_3p < wmse_1p


def test_optimize_signrot_signs_reduces_kurtosis_and_crest_factor():
    rng = np.random.default_rng(41)
    n_tokens, k_dim = 64, 256
    x = rng.standard_normal((n_tokens, k_dim)).astype(np.float32) * 0.25
    # Inject strong correlated outlier channels in each 128-wide Hadamard block.
    spike = rng.standard_normal((n_tokens, 1)).astype(np.float32)
    for blk in (0, 128):
        x[:, blk + 0] += 14.0 * spike[:, 0]
        x[:, blk + 1] += 12.0 * spike[:, 0]
        x[:, blk + 2] += 10.0 * spike[:, 0]
        x[:, blk + 3] += 9.0 * spike[:, 0]

    rand_signs = np.random.default_rng(7).choice(np.array([-1, 1], dtype=np.int8), size=k_dim)
    opt_signs = optimize_signrot_signs(x, subspace_dim=128, n_passes=2, seed=7)

    assert opt_signs.dtype == np.int8
    assert opt_signs.shape == (k_dim,)
    assert set(np.unique(opt_signs).tolist()).issubset({-1, 1})

    h128 = np.asarray(_hadamard_matrix(128), dtype=np.float32)

    def _kurtosis_and_crest(signs: np.ndarray) -> tuple[float, float]:
        xb = (x * signs[None, :].astype(np.float32)).reshape(n_tokens, 2, 128)
        yb = np.einsum("ngk,kj->ngj", xb, h128)
        kurt = float(np.mean(yb ** 4) / (np.mean(yb ** 2) ** 2))
        crest = float(np.max(np.abs(yb)) / np.sqrt(np.mean(yb ** 2)))
        return kurt, crest

    k_rand, c_rand = _kurtosis_and_crest(rand_signs)
    k_opt, c_opt = _kurtosis_and_crest(opt_signs)
    assert k_opt < k_rand
    assert c_opt <= c_rand

    # Verify 1D Hessian diagonal input also returns valid signs.
    h_diag = np.mean(x * x, axis=0)
    signs_1d = optimize_signrot_signs(h_diag, subspace_dim=128, n_passes=2, seed=7)
    assert signs_1d.shape == (k_dim,)
    assert signs_1d.dtype == np.int8
    assert set(np.unique(signs_1d).tolist()).issubset({-1, 1})


def test_compute_svh_scales_improves_imbalanced_two_row_tile_mse(tmp_path: Path):
    torch.manual_seed(53)
    out_features, in_features = 32, 256
    w = torch.randn(out_features, in_features, dtype=torch.float32) * 0.05
    # Create strong 2-row tile imbalance: even rows 20x larger than odd rows.
    w[0::2] *= 20.0

    svh = compute_svh_scales(w)
    assert svh.dtype == np.float32
    assert svh.shape == (out_features,)
    assert np.all(svh > 0.0)
    assert float(np.mean(svh[0::2])) > float(np.mean(svh[1::2]))

    qm_base = quantize_matrix(w, bits=2, trellis_depth=10, mode="mse", seed=3)
    qm_svh = quantize_matrix(w, bits=2, trellis_depth=10, mode="mse", seed=3, svh=svh)

    w_base = dequantize_matrix(qm_base)
    w_svh = dequantize_matrix(qm_svh)
    mse_base = float(torch.mean((w - w_base) ** 2))
    mse_svh = float(torch.mean((w - w_svh) ** 2))
    mse_odd_base = float(torch.mean((w[1::2] - w_base[1::2]) ** 2))
    mse_odd_svh = float(torch.mean((w[1::2] - w_svh[1::2]) ** 2))
    assert mse_svh < mse_base * 0.95
    assert mse_odd_svh < mse_odd_base * 0.50

    # Verify YAQA h_out weighting lowers h_out-weighted error on odd rows when odd rows are critical.
    h_out = np.ones((out_features,), dtype=np.float32)
    h_out[1::2] = 100.0
    svh_yaqa = compute_svh_scales(w, h_out=h_out)
    qm_yaqa = quantize_matrix(w, bits=2, trellis_depth=10, mode="mse", seed=3, svh=svh_yaqa)
    h_t = torch.from_numpy(h_out)[:, None]
    w_err_base = float(torch.mean(h_t * (w - dequantize_matrix(qm_base)) ** 2))
    w_err_yaqa = float(torch.mean(h_t * (w - dequantize_matrix(qm_yaqa)) ** 2))
    assert w_err_yaqa < w_err_base * 0.50

    # Verify checkpoint round-trip preserves svh and signs_in.
    ckpt_path = tmp_path / "svh_roundtrip.safetensors"
    save_checkpoint(ckpt_path, {"proj": qm_svh})
    loaded, _, _ = load_checkpoint(ckpt_path)
    assert loaded["proj"].svh is not None
    assert torch.allclose(loaded["proj"].svh, qm_svh.svh)
    assert torch.allclose(dequantize_matrix(loaded["proj"]), dequantize_matrix(qm_svh))


def test_trellis_depth_11_12_and_fp32_lut_default():
    cb11 = make_codebook(bits=3, trellis_depth=11)
    cb12 = make_codebook(bits=4, trellis_depth=12)
    cb12_i8 = make_codebook(bits=4, trellis_depth=12, quantize_lut_to_i8=True)

    raw_lut = triangular_gaussian_lut()
    assert np.allclose(cb11.lut_f32, raw_lut, atol=1e-6)
    assert np.allclose(cb12.lut_f32, raw_lut, atol=1e-6)
    # Unquantized FP32 LUT avoids the INT8 LUT quantization floor.
    assert float(np.max(np.abs(cb12.lut_f32 - raw_lut))) < float(np.max(np.abs(cb12_i8.lut_f32 - raw_lut)))

    st11 = decode_state_table(cb11)
    st12 = decode_state_table(cb12)
    assert st11.shape == (1 << 11,)
    assert st12.shape == (1 << 12,)

    rng = np.random.default_rng(61)
    tiles = rng.standard_normal((4, TILE_LEN)).astype(np.float32)
    col_w = np.ones((128,), dtype=np.float32)
    p11, s11 = diagonal_curvature_viterbi_encode(tiles, col_w, cb11, scale_iters=2)
    dec11 = CPTCTQIRCodec(bits=3, trellis_depth=11).decode_tiles(p11, s11)
    assert float(np.mean((tiles - dec11) ** 2)) < 0.04


def test_cuda_kernel_source_has_curvature_and_multipass_support():
    cu_path = Path(__file__).resolve().parent.parent / "mate" / "csrc" / "mate_cuda_kernels.cu"
    src = cu_path.read_text(encoding="utf-8")
    assert "kScaleGrid[5]" in src
    assert "d_col_mode" in src
    assert "h_out_mode" in src
    assert 'py::arg("d_col") = c10::nullopt' in src
    assert 'py::arg("h_out") = c10::nullopt' in src
    assert 'py::arg("scale_iters") = 3' in src
