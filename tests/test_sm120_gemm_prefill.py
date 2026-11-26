"""Tests for T2TC GEMM prefill dispatch, fused head_sample, Schur Replay / CurveTQ PTQ, and Minima GDN policy."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from mate import _trellis_dispatch, cuda_ext
from mate.cptc import make_codebook
from mate.cuda_ext import _ops_gemv
from mate.quantize import (
    CPTCTQIRCodec,
    TILE_LEN,
    dequantize_matrix,
    diagonal_curvature_viterbi_encode,
    quantize_matrix,
    schur_replay_block_scales,
)
from mate.sensitivity import (
    LayerSpec,
    apply_minima_gdn_policy,
    compute_minima_aligned_gdn_scales,
    is_gdn_gate_projection,
    is_gdn_projection,
    minima_gdn_policy,
)


def _make_correlated_hessian(dim: int, seed: int = 7) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((dim, dim)).astype(np.float64)
    q, _ = np.linalg.qr(a)
    # Steep spectrum spanning 3 orders of magnitude to stress Hessian-aware PTQ.
    eigs = np.geomspace(100.0, 0.05, dim)
    h = (q * eigs[None, :]) @ q.T
    h = 0.5 * (h + h.T)
    return torch.from_numpy(h.astype(np.float32))


def _hessian_distortion(w_ref: torch.Tensor, w_hat: torch.Tensor, h: torch.Tensor) -> float:
    err = (w_ref - w_hat).to(torch.float64)
    h64 = h.to(torch.float64)
    return float(torch.trace(err @ h64 @ err.T).item())


# ---------------------------------------------------------------------------
# 1. Dispatch routing for M = 1, 2, 8, 64, 512 (CPU mock of CUDA path)
# ---------------------------------------------------------------------------


def test_quantize_rotated_group_i8_roundtrip_and_zero_row():
    torch.manual_seed(0)
    x = torch.randn(5, 256, dtype=torch.float32)
    x[2].zero_()
    x_i8, x_sc = _trellis_dispatch.quantize_rotated_group_i8(x, subspace_dim=128)
    assert x_i8.dtype == torch.int8
    assert x_i8.shape == (5, 256)
    assert x_sc.dtype == torch.float32
    assert x_sc.shape == (5, 2)
    assert torch.all(x_i8[2] == 0)
    assert torch.all(x_sc[2] == 1.0)
    x_rec = (x_i8.float().reshape(5, 2, 128) * x_sc.unsqueeze(-1)).reshape(5, 256)
    max_err = float((x - x_rec).abs().max().item())
    assert max_err < 0.03


@pytest.mark.parametrize("batch_m", [1, 2, 8, 16, 64, 512])
def test_trellis_dispatch_routes_m_ge_2_to_t2tc(monkeypatch, batch_m: int):
    calls: list[tuple[str, tuple[int, ...], dict[str, object]]] = []

    def fake_v3_i8(x_rot, *args, **kwargs):
        calls.append(("v3_i8", tuple(x_rot.shape), dict(kwargs)))
        out_f = int(args[3])
        return torch.zeros((x_rot.shape[0], out_f), dtype=kwargs.get("out_dtype", torch.float32))

    def fake_v3(x_rot, *args, **kwargs):
        calls.append(("v3", tuple(x_rot.shape), dict(kwargs)))
        out_f = int(args[3])
        return torch.zeros((x_rot.shape[0], out_f), dtype=kwargs.get("out_dtype", torch.float32))

    def fake_t2tc(x_i8, x_sc, packed, tile_scales, lut_f32, out_features, padded_in, *args, **kwargs):
        assert x_i8.dtype == torch.int8
        assert x_sc.dtype == torch.float32
        assert x_i8.shape == (batch_m, padded_in)
        assert x_sc.shape == (batch_m, padded_in // kwargs["subspace_dim"])
        calls.append(("t2tc", tuple(x_i8.shape), dict(kwargs)))
        return torch.zeros((batch_m, out_features), dtype=kwargs.get("out_dtype", torch.float32))

    def fake_prefill(*args, **kwargs):
        raise AssertionError("M >= 2 inference must not fall back to _gpu_cuda_prefill_fwd")

    class _FakeCudaTensor(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda", 0)

    x_rot = torch.randn(batch_m, 128, dtype=torch.float32).as_subclass(_FakeCudaTensor)
    packed = torch.zeros(32 * 96, dtype=torch.uint8)
    tile_scales = torch.ones(32, dtype=torch.float32)
    lut_f32 = torch.zeros(64, dtype=torch.float32)

    monkeypatch.setattr(cuda_ext, "is_available", lambda: True)
    monkeypatch.setattr(cuda_ext, "trellis_gemv_v3_i8", fake_v3_i8)
    monkeypatch.setattr(cuda_ext, "trellis_gemv_v3", fake_v3)
    monkeypatch.setattr(_ops_gemv, "trellis_gemm_t2tc", fake_t2tc)
    if hasattr(cuda_ext, "trellis_gemm_t2tc"):
        monkeypatch.setattr(cuda_ext, "trellis_gemm_t2tc", fake_t2tc)
    monkeypatch.setattr(_trellis_dispatch, "_gpu_cuda_prefill_fwd", fake_prefill)
    monkeypatch.setattr(_trellis_dispatch, "_USE_GEMV_V1", False)
    monkeypatch.setattr(_trellis_dispatch, "_USE_GEMV_V2", False)
    monkeypatch.setattr(_trellis_dispatch, "_USE_TC_V3", False)

    out = _trellis_dispatch.trellis_linear_rotated_fwd(
        x_rot,
        packed,
        tile_scales,
        lut_f32,
        out_features=64,
        padded_in=128,
        bits=3,
        trellis_depth=10,
        a0=46513,
        a1=5718,
        subspace_dim=128,
        out_dtype=torch.bfloat16,
        use_nvfp4_sm120a=True,
        deterministic=True,
    )
    assert out.shape == (batch_m, 64)
    assert len(calls) == 1
    if batch_m == 1:
        assert calls[0][0] == "v3_i8"
    else:
        assert calls[0][0] == "t2tc"
        assert calls[0][1] == (batch_m, 128)
        assert calls[0][2]["use_nvfp4_sm120a"] is True
        assert calls[0][2]["deterministic"] is True


def test_custom_op_fake_registrations_on_meta():
    x_i8 = torch.empty((16, 256), dtype=torch.int8, device="meta")
    x_sc = torch.empty((16, 2), dtype=torch.float32, device="meta")
    packed = torch.empty((64 * 96,), dtype=torch.uint8, device="meta")
    scales = torch.empty((64,), dtype=torch.float32, device="meta")
    lut = torch.empty((64,), dtype=torch.float32, device="meta")
    seeds = torch.empty((16,), dtype=torch.int64, device="meta")

    y = torch.ops.mate.trellis_gemm_t2tc(
        x_i8, x_sc, packed, scales, lut, None,
        64, 256, 128, 3, 10, 46513, 5718, 2, False, True,
    )
    assert y.shape == (16, 64)
    assert y.dtype == torch.bfloat16

    toks, probs = torch.ops.mate.head_sample_trellis(
        x_i8, x_sc, packed, scales, lut,
        128, 256, 128, 3, 10, 46513, 5718, 0.7, 32, 0.9, seeds,
    )
    assert toks.shape == (16,)
    assert toks.dtype == torch.int64
    assert probs.shape == (16,)
    assert probs.dtype == torch.float32


# ---------------------------------------------------------------------------
# 2. Schur Replay & CurveTQ rotated-space PTQ tests (CPU)
# ---------------------------------------------------------------------------


def test_diagonal_curvature_viterbi_improves_weighted_mse():
    rng = np.random.default_rng(11)
    n_tiles = 16
    tiles = rng.standard_normal((n_tiles, TILE_LEN)).astype(np.float32)
    # Strongly non-uniform diagonal curvature inside rotated space.
    col_w = np.ones((TILE_LEN,), dtype=np.float32)
    col_w[:32] = 40.0
    col_w[128:160] = 40.0

    cb = make_codebook(bits=2, trellis_depth=8)
    codec = CPTCTQIRCodec(bits=2, trellis_depth=8)

    p_iso, s_iso = codec.encode_tiles(tiles)
    dec_iso = codec.decode_tiles(p_iso, s_iso)
    loss_iso = float(np.mean(col_w[None, :] * (tiles - dec_iso) ** 2))

    p_curv, s_curv = diagonal_curvature_viterbi_encode(tiles, col_w, cb, scale_iters=2)
    dec_curv = codec.decode_tiles(p_curv, s_curv)
    loss_curv = float(np.mean(col_w[None, :] * (tiles - dec_curv) ** 2))

    assert p_curv.shape == p_iso.shape
    assert s_curv.shape == s_iso.shape
    assert loss_curv < loss_iso * 0.90


def test_schur_replay_block_scales_reduces_block_hessian_loss():
    rng = np.random.default_rng(19)
    subspace_dim = 128
    tile_rows = TILE_LEN // subspace_dim
    n_blocks = 8
    w_block = rng.standard_normal((n_blocks * tile_rows, subspace_dim)).astype(np.float32)
    u_block = np.sign(w_block + 0.15 * rng.standard_normal(w_block.shape)).astype(np.float32)
    s_gg = _make_correlated_hessian(subspace_dim, seed=23).numpy().astype(np.float64)

    # Isotropic least-squares scale vs Schur block-Hessian optimal scale.
    w_t = w_block.reshape(n_blocks, TILE_LEN)
    u_t = u_block.reshape(n_blocks, TILE_LEN)
    s_iso = (np.sum(w_t * u_t, axis=1) / np.sum(u_t * u_t, axis=1)).astype(np.float32)
    s_opt = schur_replay_block_scales(w_block, u_block, s_gg, subspace_dim)

    def _blk_loss(scales: np.ndarray) -> float:
        rec = (u_block.reshape(n_blocks, tile_rows, subspace_dim) * scales[:, None, None]).reshape(
            n_blocks * tile_rows, subspace_dim
        )
        err = (w_block - rec).astype(np.float64)
        return float(np.trace(err @ s_gg @ err.T))

    assert _blk_loss(s_opt) <= _blk_loss(s_iso) + 1e-6
    assert _blk_loss(s_opt) < _blk_loss(s_iso)


def test_quantize_matrix_schur_replay_and_curvetq_keep_h128_and_reduce_distortion():
    torch.manual_seed(42)
    w = torch.randn(32, 256, dtype=torch.float32)
    h = _make_correlated_hessian(256, seed=42)

    qm_mse = quantize_matrix(w, bits=2, trellis_depth=8, mode="mse", seed=3)
    qm_schur = quantize_matrix(
        w, bits=2, trellis_depth=8, mode="ldlq", hessian=h, seed=3, schur_replay=True
    )
    qm_curv = quantize_matrix(
        w,
        bits=2,
        trellis_depth=8,
        mode="ldlq",
        hessian=h,
        seed=3,
        schur_replay=True,
        curvature_weight=True,
    )

    # H_128 subspace and signs_in invariants must remain identical.
    assert qm_schur.subspace_dim == 128
    assert qm_curv.subspace_dim == 128
    assert torch.equal(qm_mse.signs_in, qm_schur.signs_in)
    assert torch.equal(qm_mse.signs_in, qm_curv.signs_in)

    d_mse = _hessian_distortion(w, dequantize_matrix(qm_mse), h)
    d_schur = _hessian_distortion(w, dequantize_matrix(qm_schur), h)
    d_curv = _hessian_distortion(w, dequantize_matrix(qm_curv), h)

    assert d_schur < d_mse
    assert d_curv < d_mse


# ---------------------------------------------------------------------------
# 3. Minima GDN all-4b policy tests (CPU)
# ---------------------------------------------------------------------------


def test_minima_gdn_policy_classification_allocation_and_scale_alignment():
    assert is_gdn_projection("model.layers.0.linear_attn.in_proj_qkv")
    assert is_gdn_projection("model.layers.0.linear_attn.in_proj_a")
    assert is_gdn_projection("model.layers.0.linear_attn.out_proj")
    assert is_gdn_gate_projection("model.layers.0.linear_attn.in_proj_a")
    assert is_gdn_gate_projection("model.layers.0.linear_attn.dt_proj")
    assert not is_gdn_projection("model.layers.3.self_attn.v_proj")
    assert not is_gdn_projection("model.layers.3.mlp.down_proj")

    specs = [
        LayerSpec("model.layers.0.linear_attn.in_proj_qkv", 2048, 1024, "dense", 2.0e6),
        LayerSpec("model.layers.0.linear_attn.in_proj_a", 256, 1024, "dense", 0.3e6),
        LayerSpec("model.layers.0.linear_attn.in_proj_b", 256, 1024, "dense", 0.3e6),
        LayerSpec("model.layers.0.linear_attn.out_proj", 1024, 1024, "dense", 1.8e6),
        LayerSpec("model.layers.1.self_attn.v_proj", 1024, 1024, "dense", 2.2e6),
        LayerSpec("model.layers.1.self_attn.o_proj", 1024, 1024, "dense", 2.1e6),
        LayerSpec("model.layers.1.mlp.gate_proj", 2048, 1024, "dense", 1.4e6),
        LayerSpec("model.layers.1.mlp.down_proj", 1024, 2048, "dense", 3.2e6),
    ]

    pol = minima_gdn_policy()
    plan_4b = apply_minima_gdn_policy(specs, target_bpw=4.0, policy=pol, candidate_bits=(2, 3, 4))
    for s in specs:
        if is_gdn_projection(s.name):
            assert plan_4b.bits_by_layer[s.name] == 4

    # Under a tight 3.0 bpw hybrid budget, Minima protects softmax v_proj/down_proj
    # while capping GDN projections <= 4 bits.
    plan_3b = apply_minima_gdn_policy(
        specs, target_bpw=3.0, policy=pol, candidate_bits=(2, 3, 4, 5), max_bits=5
    )
    for s in specs:
        if is_gdn_projection(s.name):
            assert plan_3b.bits_by_layer[s.name] <= 4
    assert plan_3b.bits_by_layer["model.layers.1.self_attn.v_proj"] >= 3
    assert plan_3b.bits_by_layer["model.layers.1.mlp.down_proj"] >= 3

    # Aligned global scale multipliers equalize sibling RMS inside a GDN block.
    torch.manual_seed(5)
    weights = {
        "model.layers.0.linear_attn.in_proj_qkv": torch.randn(64, 64) * 0.25,
        "model.layers.0.linear_attn.in_proj_a": torch.randn(16, 64) * 2.0,
        "model.layers.0.linear_attn.out_proj": torch.randn(64, 64) * 0.5,
        "model.layers.1.self_attn.v_proj": torch.randn(64, 64) * 3.0,
    }
    scales = compute_minima_aligned_gdn_scales(weights)
    assert "model.layers.1.self_attn.v_proj" not in scales
    aligned_rms = [
        float(((weights[k] * scales[k]) ** 2).mean().sqrt().item()) for k in scales
    ]
    assert max(aligned_rms) - min(aligned_rms) < 1e-5


# ---------------------------------------------------------------------------
# 4. CUDA source invariant checks (CPU)
# ---------------------------------------------------------------------------


def test_gemv_v3_cuda_source_invariants():
    root = Path(__file__).resolve().parent.parent / "mate" / "csrc"
    cuh = (root / "mate_gemv_v3.cuh").read_text(encoding="ascii")
    cu = (root / "mate_gemv_v3.cu").read_text(encoding="ascii") + (root / "mate_t2tc.cu").read_text(encoding="ascii")

    for required in (
        "mate_cuda_trellis_gemm_t2tc",
        "mate_cuda_head_sample_trellis",
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32",
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3",
        "MATE_ARCH_SM120A",
        "L2::256B",
        "v3_splitmix64_uniform",
    ):
        assert required in cuh, f"missing {required} in mate_gemv_v3.cuh"

    assert "mate_cuda_trellis_gemm_t2tc" in cu
    assert "mate_cuda_head_sample_trellis" in cu
    assert "roundf(" not in cuh


# ---------------------------------------------------------------------------
# 5. Live GPU parity & determinism tests (skipped on CPU-only boxes)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
@pytest.mark.parametrize("batch_m", [2, 4, 8, 16, 64, 512])
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_gpu_t2tc_gemm_parity_and_determinism(batch_m: int, bits: int):
    if not cuda_ext.is_available():
        pytest.skip("nvcc CUDA extension unavailable")
    device = torch.device("cuda")
    torch.manual_seed(100 + batch_m + bits)
    out_features, in_features = 128, 256
    w = torch.randn(out_features, in_features, dtype=torch.float32) * 0.05
    qm = quantize_matrix(w, bits=bits, trellis_depth=10, mode="mse", seed=7)
    w_deq = dequantize_matrix(qm).to(device)

    x_rot = torch.randn(batch_m, qm.padded_in, dtype=torch.float32, device=device)
    x_i8, x_sc = _trellis_dispatch.quantize_rotated_group_i8(x_rot, subspace_dim=qm.subspace_dim)
    x_deq = (
        x_i8.float().reshape(batch_m, -1, qm.subspace_dim) * x_sc.unsqueeze(-1)
    ).reshape(batch_m, qm.padded_in)
    # Reference in rotated space: reconstruct rotated weights via inverse signs+FWHT parity.
    signs_f = qm.signs_in.to(device=device, dtype=torch.float32)
    w_rot_ref = _trellis_dispatch._fwht_torch_subspace(w_deq, signs_f, qm.subspace_dim, inverse=False)
    ref = x_deq @ w_rot_ref.T

    y = _ops_gemv.trellis_gemm_t2tc(
        x_i8,
        x_sc,
        qm.packed.to(device),
        qm.tile_scales.to(device),
        qm.lut_f32.to(device),
        out_features,
        qm.padded_in,
        qm.bits,
        qm.trellis_depth,
        qm.a0,
        qm.a1,
        subspace_dim=qm.subspace_dim,
        out_dtype=torch.float32,
        deterministic=True,
    )
    assert y.shape == (batch_m, out_features)
    max_err = float((y - ref).abs().max().item())
    assert max_err < 4e-2

    if batch_m == 8 and bits == 4:
        y_m1 = _ops_gemv.trellis_gemm_t2tc(
            x_i8[:1].contiguous(),
            x_sc[:1].contiguous(),
            qm.packed.to(device),
            qm.tile_scales.to(device),
            qm.lut_f32.to(device),
            out_features,
            qm.padded_in,
            qm.bits,
            qm.trellis_depth,
            qm.a0,
            qm.a1,
            subspace_dim=qm.subspace_dim,
            out_dtype=torch.float32,
            deterministic=True,
        )
        # Strict 0-bit diff between M=1 and M=8 row 0 in deterministic mode.
        assert torch.equal(y_m1[0], y[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_gpu_head_sample_trellis_greedy_and_seeded():
    if not cuda_ext.is_available():
        pytest.skip("nvcc CUDA extension unavailable")
    device = torch.device("cuda")
    torch.manual_seed(99)
    vocab_size, in_features, batch_m = 512, 256, 4
    w = torch.randn(vocab_size, in_features, dtype=torch.float32) * 0.2
    qm = quantize_matrix(w, bits=4, trellis_depth=10, mode="mse", seed=11)

    x_rot = torch.randn(batch_m, qm.padded_in, dtype=torch.float32, device=device)
    x_i8, x_sc = _trellis_dispatch.quantize_rotated_group_i8(x_rot, subspace_dim=qm.subspace_dim)

    dense_logits = _ops_gemv.trellis_gemm_t2tc(
        x_i8,
        x_sc,
        qm.packed.to(device),
        qm.tile_scales.to(device),
        qm.lut_f32.to(device),
        vocab_size,
        qm.padded_in,
        qm.bits,
        qm.trellis_depth,
        qm.a0,
        qm.a1,
        subspace_dim=qm.subspace_dim,
        out_dtype=torch.float32,
        deterministic=True,
    )
    ref_greedy = dense_logits.argmax(dim=-1)

    seeds = torch.tensor([11, 22, 33, 44], dtype=torch.int64, device=device)
    toks, probs = _ops_gemv.head_sample_trellis(
        x_i8,
        x_sc,
        qm.packed.to(device),
        qm.tile_scales.to(device),
        qm.lut_f32.to(device),
        vocab_size,
        qm.padded_in,
        qm.bits,
        qm.trellis_depth,
        qm.a0,
        qm.a1,
        subspace_dim=qm.subspace_dim,
        temperature=0.0,
        top_k=0,
        top_p=1.0,
        rng_seeds_i64=seeds,
    )
    assert torch.equal(toks, ref_greedy)
    assert torch.allclose(probs, torch.ones_like(probs))

    # Stochastic sampling with fixed seeds must be bitwise reproducible.
    t1, p1 = _ops_gemv.head_sample_trellis(
        x_i8,
        x_sc,
        qm.packed.to(device),
        qm.tile_scales.to(device),
        qm.lut_f32.to(device),
        vocab_size,
        qm.padded_in,
        qm.bits,
        qm.trellis_depth,
        qm.a0,
        qm.a1,
        subspace_dim=qm.subspace_dim,
        temperature=0.8,
        top_k=32,
        top_p=0.9,
        rng_seeds_i64=seeds,
    )
    t2, p2 = _ops_gemv.head_sample_trellis(
        x_i8,
        x_sc,
        qm.packed.to(device),
        qm.tile_scales.to(device),
        qm.lut_f32.to(device),
        vocab_size,
        qm.padded_in,
        qm.bits,
        qm.trellis_depth,
        qm.a0,
        qm.a1,
        subspace_dim=qm.subspace_dim,
        temperature=0.8,
        top_k=32,
        top_p=0.9,
        rng_seeds_i64=seeds,
    )
    assert torch.equal(t1, t2)
    assert torch.equal(p1, p2)
    assert torch.all((p1 > 0.0) & (p1 <= 1.0))
