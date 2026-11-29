"""Unit tests for Sprint 1 quantizer upgrades: KronQ H_G x S_gg refit, JARQ, G^2PTQ, and SignRot."""
from __future__ import annotations

import numpy as np
import torch

from mate._hadamard import _hadamard_matrix
from mate.quantize import (
    CPTCTQIRCodec,
    TILE_LEN,
    _ldlq_group_quantize_gpu,
    compute_signrot_down_proj_signs,
    compute_svh_scales,
    dequantize_matrix,
    optimize_signrot_signs,
    quantize_matrix_ldlq,
    schur_replay_block_scales,
)


class _CPUAdapterCodec(CPTCTQIRCodec):
    """Test adapter letting _ldlq_group_quantize_gpu run on CPU tensors when CUDA is absent."""

    def encode_tiles_gpu(
        self,
        tiles: torch.Tensor,
        *,
        d_col: torch.Tensor | None = None,
        h_out: torch.Tensor | None = None,
        subspace_dim: int = 128,
        n_groups: int = 1,
        scale_iters: int = 3,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p_np, s_np = self.encode_tiles(tiles.detach().cpu().numpy())
        return (
            torch.from_numpy(p_np).to(device=tiles.device),
            torch.from_numpy(s_np).to(device=tiles.device),
        )

    def decode_tiles_gpu(self, packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        dec_np = self.decode_tiles(packed.detach().cpu().numpy(), scales.detach().cpu().numpy())
        return torch.from_numpy(dec_np).to(device=scales.device, dtype=torch.float32)


def _make_correlated_hessian(dim: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((dim, dim)).astype(np.float64)
    # Strong eigenvalue spread and off-diagonal correlation.
    scales = np.exp(np.linspace(-2.0, 2.0, dim))
    h = (a * scales[None, :]).T @ (a * scales[None, :]) / float(dim)
    h += 0.02 * np.eye(dim, dtype=np.float64)
    return torch.from_numpy(h.astype(np.float32))


def _kronecker_hess_loss(
    w_ref: torch.Tensor,
    w_rec: torch.Tensor,
    h_mat: torch.Tensor,
    h_out: torch.Tensor | None = None,
) -> float:
    err = (w_ref - w_rec).to(dtype=torch.float64)
    eh = err @ h_mat.to(dtype=torch.float64)
    row_loss = (err * eh).sum(dim=1)
    if h_out is not None:
        row_loss = row_loss * h_out.to(dtype=torch.float64)
    return float(row_loss.sum().item())


def test_kronq_h_out_weighted_sgg_refit_lowers_kronecker_distortion():
    torch.manual_seed(11)
    out_n, dim = 32, 128
    w_rot = torch.randn(out_n, dim, dtype=torch.float32) * 0.25
    # Create strong per-row magnitude asymmetry within each 2-row tile.
    w_rot[0::2] *= 4.0
    w_rot[1::2] *= 0.35

    h_rot = _make_correlated_hessian(dim, seed=13)
    # Strongly emphasize the odd rows in each 2-row tile via h_out.
    h_out = torch.ones(out_n, dtype=torch.float32)
    h_out[1::2] = 250.0

    codec = _CPUAdapterCodec(bits=2, trellis_depth=8)
    p_unw, s_unw = _ldlq_group_quantize_gpu(
        w_rot, h_rot, codec, subspace_dim=128, damp=0.01, energy_ordering=False, h_out=None
    )
    p_w, s_w = _ldlq_group_quantize_gpu(
        w_rot, h_rot, codec, subspace_dim=128, damp=0.01, energy_ordering=False, h_out=h_out
    )

    dec_unw = codec.decode_tiles_gpu(p_unw, s_unw).reshape(out_n, dim)
    dec_w = codec.decode_tiles_gpu(p_w, s_w).reshape(out_n, dim)

    loss_unw = _kronecker_hess_loss(w_rot, dec_unw, h_rot, h_out=h_out)
    loss_w = _kronecker_hess_loss(w_rot, dec_w, h_rot, h_out=h_out)
    assert loss_w < loss_unw * 0.90

    # Also verify schur_replay_block_scales with h_out lowers Kronecker distortion.
    u_blk = (dec_unw.reshape(out_n // 2, 2, dim) / s_unw[:, None, None]).reshape(out_n, dim).numpy()
    s_np_unw = schur_replay_block_scales(w_rot.numpy(), u_blk, h_rot.numpy(), 128, fallback_scales=s_unw.numpy())
    s_np_w = schur_replay_block_scales(
        w_rot.numpy(), u_blk, h_rot.numpy(), 128, fallback_scales=s_unw.numpy(), h_out=h_out.numpy()
    )
    rec_np_unw = torch.from_numpy((u_blk.reshape(out_n // 2, 2, dim) * s_np_unw[:, None, None]).reshape(out_n, dim))
    rec_np_w = torch.from_numpy((u_blk.reshape(out_n // 2, 2, dim) * s_np_w[:, None, None]).reshape(out_n, dim))
    assert _kronecker_hess_loss(w_rot, rec_np_w, h_rot, h_out=h_out) < _kronecker_hess_loss(
        w_rot, rec_np_unw, h_rot, h_out=h_out
    )


def test_jarq_alternating_refit_monotonic_and_improves_sgg_distortion():
    torch.manual_seed(23)
    out_n, dim = 24, 128
    w_rot = torch.randn(out_n, dim, dtype=torch.float32) * 0.3
    h_rot = _make_correlated_hessian(dim, seed=29)
    h_out = torch.linspace(1.0, 20.0, out_n, dtype=torch.float32)
    codec = _CPUAdapterCodec(bits=2, trellis_depth=8)

    p1, s1 = _ldlq_group_quantize_gpu(
        w_rot, h_rot, codec, subspace_dim=128, damp=0.01, energy_ordering=False, h_out=h_out, jarq_iters=1
    )
    p2, s2 = _ldlq_group_quantize_gpu(
        w_rot, h_rot, codec, subspace_dim=128, damp=0.01, energy_ordering=False, h_out=h_out, jarq_iters=2
    )
    p3, s3 = _ldlq_group_quantize_gpu(
        w_rot, h_rot, codec, subspace_dim=128, damp=0.01, energy_ordering=False, h_out=h_out, jarq_iters=3
    )

    dec1 = codec.decode_tiles_gpu(p1, s1).reshape(out_n, dim)
    dec2 = codec.decode_tiles_gpu(p2, s2).reshape(out_n, dim)
    dec3 = codec.decode_tiles_gpu(p3, s3).reshape(out_n, dim)

    # Compute exact damped S_gg (matching internal damp=0.01 * diag_mean) for per-tile monotonicity check.
    h_damp = h_rot.clone()
    diag_mean = float(h_damp.diagonal().mean().item())
    h_damp[torch.arange(dim), torch.arange(dim)] += 0.01 * diag_mean

    def _tile_losses(dec: torch.Tensor) -> torch.Tensor:
        err = (w_rot - dec).to(dtype=torch.float64)
        es = err @ h_damp.to(dtype=torch.float64)
        return (h_out.to(dtype=torch.float64)[:, None] * err * es).reshape(out_n // 2, 2, dim).sum(dim=(1, 2))

    tl1 = _tile_losses(dec1)
    tl2 = _tile_losses(dec2)
    tl3 = _tile_losses(dec3)
    assert torch.all(tl2 <= tl1 + 1e-6)
    assert torch.all(tl3 <= tl2 + 1e-6)
    assert float(tl2.sum().item()) <= float(tl1.sum().item())

    # End-to-end quantize_matrix_ldlq with jarq_iters=2 also stays monotonic on single-group matrix.
    qm1 = quantize_matrix_ldlq(w_rot, h_rot, bits=2, trellis_depth=8, seed=3, jarq_iters=1, skip_input_rotation=True)
    qm2 = quantize_matrix_ldlq(w_rot, h_rot, bits=2, trellis_depth=8, seed=3, jarq_iters=2, skip_input_rotation=True)
    loss_qm1 = _kronecker_hess_loss(w_rot, dequantize_matrix(qm1), h_damp)
    loss_qm2 = _kronecker_hess_loss(w_rot, dequantize_matrix(qm2), h_damp)
    assert loss_qm2 <= loss_qm1 + 1e-6


def test_g2ptq_trust_region_grad_compensation_lowers_quadratic_objective_and_stays_bounded():
    torch.manual_seed(37)
    out_n, in_n, n_tokens = 32, 200, 512  # Non-multiple of 128 to exercise column padding too.
    w = torch.randn(out_n, in_n, dtype=torch.float32) * 0.2
    x = torch.randn(n_tokens, in_n, dtype=torch.float32)
    h = (x.T @ x) / float(n_tokens)
    grad_w = torch.randn(out_n, in_n, dtype=torch.float32) * 0.08

    def _quad_obj(q: torch.Tensor) -> float:
        diff = (q - w).to(dtype=torch.float64)
        xd = x.to(dtype=torch.float64)
        # 0.5 * (1/N) ||(Q - W) X^T||_F^2 + <G, Q - W>
        quad = 0.5 * float(((diff @ xd.T) ** 2).sum().item()) / float(n_tokens)
        lin = float((grad_w.to(dtype=torch.float64) * diff).sum().item())
        return quad + lin

    qm_base = quantize_matrix_ldlq(w, h, bits=3, trellis_depth=10, seed=5)
    qm_g2 = quantize_matrix_ldlq(w, h, bits=3, trellis_depth=10, seed=5, grad_w=grad_w, tr_alpha=0.25)

    obj_base = _quad_obj(dequantize_matrix(qm_base))
    obj_g2 = _quad_obj(dequantize_matrix(qm_g2))
    assert obj_g2 < obj_base

    # Also test with svh scaling enabled.
    svh = compute_svh_scales(w)
    qm_svh_base = quantize_matrix_ldlq(w, h, bits=3, trellis_depth=10, seed=5, svh=svh)
    qm_svh_g2 = quantize_matrix_ldlq(w, h, bits=3, trellis_depth=10, seed=5, svh=svh, grad_w=grad_w, tr_alpha=0.25)
    assert _quad_obj(dequantize_matrix(qm_svh_g2)) < _quad_obj(dequantize_matrix(qm_svh_base))

    # Verify trust-region clamping never explodes even under massive gradients (1e8 and 1e20).
    for scale in (1e8, 1e20):
        huge_g = grad_w * scale
        qm_huge = quantize_matrix_ldlq(w, h, bits=3, trellis_depth=10, seed=5, grad_w=huge_g, tr_alpha=0.25)
        w_rec = dequantize_matrix(qm_huge)
        assert torch.all(torch.isfinite(w_rec))
        row_delta = torch.linalg.vector_norm(w_rec - w, dim=1)
        row_base = torch.linalg.vector_norm(w, dim=1)
        # Trust region bounds the Newton shift to 0.25 * ||w_i||_2 plus small 3-bit quantization error.
        assert torch.all(row_delta <= 0.65 * row_base + 1e-3)

    # Also exercise _ldlq_group_quantize_gpu directly with grad_w and huge grad_w.
    w_256 = torch.randn(16, 256, dtype=torch.float32) * 0.2
    h_256 = _make_correlated_hessian(256, seed=43)
    g_256 = torch.randn(16, 256, dtype=torch.float32) * 0.08
    codec = _CPUAdapterCodec(bits=3, trellis_depth=10)

    p0, s0 = _ldlq_group_quantize_gpu(w_256, h_256, codec, subspace_dim=128, energy_ordering=True)
    p1, s1 = _ldlq_group_quantize_gpu(
        w_256, h_256, codec, subspace_dim=128, energy_ordering=True, grad_w=g_256, tr_alpha=0.25
    )
    p_huge, s_huge = _ldlq_group_quantize_gpu(
        w_256, h_256, codec, subspace_dim=128, energy_ordering=True, grad_w=g_256 * 1e18, tr_alpha=0.25
    )

    def _unpack_256(p: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        dec = codec.decode_tiles_gpu(p, s).reshape(8, 2, 2, 128)
        return dec.permute(0, 2, 1, 3).reshape(16, 256)

    q0 = _unpack_256(p0, s0)
    q1 = _unpack_256(p1, s1)
    q_huge = _unpack_256(p_huge, s_huge)
    assert torch.all(torch.isfinite(q_huge))
    assert torch.all(torch.linalg.vector_norm(q_huge - w_256, dim=1) <= 0.65 * torch.linalg.vector_norm(w_256, dim=1) + 1e-3)

    def _quad_h(q: torch.Tensor) -> float:
        d = (q - w_256).to(dtype=torch.float64)
        return 0.5 * float((d * (d @ h_256.to(dtype=torch.float64))).sum().item()) + float(
            (g_256.to(dtype=torch.float64) * d).sum().item()
        )

    assert _quad_h(q1) < _quad_h(q0)


def test_signrot_down_proj_outlier_unify_reduces_post_fwht_peak_magnitude():
    rng = np.random.default_rng(71)
    # Use >256 rows with massive outliers concentrated in sparse rows to also verify outlier-preserving subsampling.
    out_n, in_n = 512, 256
    w = rng.standard_normal((out_n, in_n)).astype(np.float32) * 0.15
    outlier_rows = np.array([17, 131, 389], dtype=np.int64)
    for blk in (0, 64, 128, 192):
        for r in outlier_rows:
            w[r, blk + 0] = 28.0
            w[r, blk + 1] = 25.0
            w[r, blk + 2] = 22.0
            w[r, blk + 3] = 20.0

    signs_unify = compute_signrot_down_proj_signs(w, subspace_dim=64)
    assert signs_unify.dtype == np.int8
    assert signs_unify.shape == (in_n,)
    assert set(np.unique(signs_unify).tolist()).issubset({-1, 1})

    # Verify flag form matches helper.
    signs_flag = optimize_signrot_signs(w, subspace_dim=64, n_passes=1, seed=0, down_proj_outlier_unify=True)
    assert np.array_equal(signs_unify, signs_flag)

    h64 = np.asarray(_hadamard_matrix(64), dtype=np.float32)

    def _post_fwht_max_abs(signs: np.ndarray) -> float:
        wb = (w * signs[None, :].astype(np.float32)).reshape(out_n, in_n // 64, 64)
        yb = np.einsum("ngk,kj->ngj", wb, h64)
        return float(np.max(np.abs(yb)))

    ones_signs = np.ones((in_n,), dtype=np.int8)
    rand_signs = np.random.default_rng(9).choice(np.array([-1, 1], dtype=np.int8), size=in_n)

    peak_ones = _post_fwht_max_abs(ones_signs)
    peak_rand = _post_fwht_max_abs(rand_signs)
    peak_unify = _post_fwht_max_abs(signs_unify)

    assert peak_unify < peak_ones * 0.65
    assert peak_unify < peak_rand
