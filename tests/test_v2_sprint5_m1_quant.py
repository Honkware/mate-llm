"""Unit, numerical-parity, source-verification, and hygiene tests for Sprint 5 M1."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from mate.cptc import (
    XOR_TRELLIS_DEFAULT_MASKS,
    decode_state_table,
    decode_xor_trellis_2b_state_table,
    extract_xor_trellis_2b_masks,
    is_ih4_dp4a_lut,
    is_xor_trellis_2b_codebook,
    make_codebook,
    make_xor_trellis_2b_codebook,
    xor_trellis_2b_index,
)
from mate.double_hadamard import DoubleHadamardTrellisLinear
from mate.hf import collect_yaqa_kl_hessians, quantize_model
from mate.quantize import (
    MATE_TILE_FLAG_CURVETQ_START,
    MATE_TILE_FLAG_XOR_TRELLIS_2B,
    CPTCTQIRCodec,
    _ldlq_group_quantize_gpu,
    curvetq_viterbi_encode,
    decode_tiles_curvetq_np,
    dequantize_matrix,
    df_viterbi_encode,
    diagonal_curvature_viterbi_encode,
    load_checkpoint,
    pack_tile_meta,
    quantize_matrix,
    quantize_matrix_ldlq,
    reversed_cholesky_schur,
    save_checkpoint,
    unpack_tile_meta,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_correlated_spd(dim: int, rho: float = 0.85, seed: int = 0) -> np.ndarray:
    idx = np.arange(dim, dtype=np.float64)
    toeplitz = np.power(rho, np.abs(idx[:, None] - idx[None, :]))
    rng = np.random.default_rng(seed)
    scale = np.exp(rng.uniform(-0.7, 0.7, size=(dim,)))
    mat = (scale[:, None] * toeplitz * scale[None, :]) + 0.05 * np.eye(dim, dtype=np.float64)
    return 0.5 * (mat + mat.T)


def _schur_distortion(
    tiles: np.ndarray,
    dec: np.ndarray,
    s_gg: np.ndarray,
    subspace_dim: int,
) -> float:
    n_tiles = tiles.shape[0]
    tile_rows = 256 // subspace_dim
    err = (tiles - dec).reshape(n_tiles, tile_rows, subspace_dim).astype(np.float64)
    es = np.einsum("nrk,kj->nrj", err, s_gg)
    return float(np.sum(err * es))


def test_reversed_cholesky_schur_exact_factorization() -> None:
    for dim in (64, 128):
        s_gg = _make_correlated_spd(dim, rho=0.85, seed=dim)
        m_lower, d_rev = reversed_cholesky_schur(s_gg)

        assert m_lower.shape == (dim, dim)
        assert d_rev.shape == (dim,)
        assert np.all(d_rev > 0.0)
        # Unit lower-triangular check.
        assert np.allclose(np.diag(m_lower), 1.0, atol=1e-12)
        assert np.allclose(np.triu(m_lower, k=1), 0.0, atol=1e-12)

        recon = m_lower.T @ (d_rev[:, None] * m_lower)
        max_err = float(np.max(np.abs(recon - s_gg)))
        assert max_err < 1e-10, f"M^T D_rev M mismatch for dim={dim}: max_err={max_err}"

        # Verify causal quadratic identity: e^T S_gg e == sum_t d_rev[t] * (e_t + sum_{j<t} M[t,j] e_j)^2.
        rng = np.random.default_rng(123 + dim)
        e = rng.standard_normal((dim,))
        lhs = float(e @ s_gg @ e)
        me = m_lower @ e
        rhs = float(np.sum(d_rev * (me * me)))
        assert abs(lhs - rhs) < 1e-10


def test_df_viterbi_beats_standard_viterbi_on_correlated_sgg() -> None:
    rng = np.random.default_rng(42)
    subspace_dim = 64
    s_gg = _make_correlated_spd(subspace_dim, rho=0.88, seed=7)
    tiles = rng.standard_normal((8, 256)).astype(np.float32) * 0.25
    cb = make_codebook(bits=3, trellis_depth=9)
    codec = CPTCTQIRCodec(bits=3, trellis_depth=9)

    p_std, s_std = diagonal_curvature_viterbi_encode(
        tiles,
        np.diag(s_gg).astype(np.float32),
        cb,
        scale_iters=2,
        subspace_dim=subspace_dim,
    )
    dec_std = codec.decode_tiles(p_std, s_std)
    loss_std = _schur_distortion(tiles, dec_std, s_gg, subspace_dim)

    p_df, s_df = df_viterbi_encode(
        tiles,
        s_gg,
        cb,
        scale_iters=2,
        subspace_dim=subspace_dim,
        curvetq_start=False,
    )
    dec_df = codec.decode_tiles(p_df, s_df)
    loss_df = _schur_distortion(tiles, dec_df, s_gg, subspace_dim)

    assert np.isfinite(loss_df) and np.isfinite(loss_std)
    assert loss_df <= loss_std, f"DF-Viterbi loss {loss_df:.6f} > standard Viterbi loss {loss_std:.6f}"


def test_df_viterbi_wiring_in_ldlq_and_gpu_adapter() -> None:
    torch.manual_seed(11)
    w = torch.randn(32, 128, dtype=torch.float32) * 0.1
    x = torch.randn(64, 128, dtype=torch.float32)
    h = (x.T @ x) / 64.0 + 0.05 * torch.eye(128)

    qm = quantize_matrix_ldlq(
        w,
        h,
        bits=3,
        trellis_depth=9,
        subspace_dim=64,
        df_viterbi=True,
        seed=5,
    )
    w_rec = dequantize_matrix(qm)
    assert w_rec.shape == w.shape
    assert torch.isfinite(w_rec).all()
    rel_err = float(torch.linalg.norm(w - w_rec) / torch.linalg.norm(w))
    assert rel_err < 0.35

    # Exercise _ldlq_group_quantize_gpu df_viterbi=True wiring with a CPU adapter codec.
    class _CPUAdapterCodec(CPTCTQIRCodec):
        def encode_tiles_gpu(self, tiles, **kwargs):
            p, s = self.encode_tiles(tiles.detach().cpu().numpy())
            return torch.from_numpy(p), torch.from_numpy(s)

        def decode_tiles_gpu(self, packed, scales):
            d = self.decode_tiles(packed.detach().cpu().numpy(), scales.detach().cpu().numpy())
            return torch.from_numpy(d)

    adapter = _CPUAdapterCodec(bits=3, trellis_depth=9)
    p_gpu, s_gpu = _ldlq_group_quantize_gpu(
        w, h, adapter, subspace_dim=64, df_viterbi=True, jarq_iters=1
    )
    assert p_gpu.dtype == torch.uint8
    assert s_gpu.dtype == torch.float32
    assert torch.isfinite(s_gpu).all()


def test_bi_ldlq_2d_fixes_double_hadamard_hg_blind_spot() -> None:
    torch.manual_seed(19)
    out_dim, in_dim = 64, 128
    w = torch.randn(out_dim, in_dim, dtype=torch.float32) * 0.2
    x = torch.randn(128, in_dim, dtype=torch.float32)
    h_x = (x.T @ x) / 128.0 + 0.05 * torch.eye(in_dim)

    # Strong non-isotropic output Hessian H_G: first 8 output rows have 200x higher importance.
    h_g_diag = torch.ones(out_dim, dtype=torch.float32)
    h_g_diag[:8] = 200.0

    # Baseline 1D LDLQ inside DoubleHadamard (blind to H_G because diag(U H_G U^T) ~= const).
    layer_1d = DoubleHadamardTrellisLinear.from_weight(
        w,
        bits=2,
        trellis_depth=9,
        mode="ldlq",
        hessian=h_x,
        subspace_dim_in=64,
        subspace_dim_out=64,
        seed=3,
    )
    # 2D Kronecker Bi-LDLQ with explicit rotated H_G.
    layer_2d = DoubleHadamardTrellisLinear.from_weight(
        w,
        bits=2,
        trellis_depth=9,
        mode="ldlq",
        hessian=h_x,
        h_g=h_g_diag,
        subspace_dim_in=64,
        subspace_dim_out=64,
        seed=3,
    )

    def _eval_kronecker_loss(layer: DoubleHadamardTrellisLinear) -> float:
        y_ref = x @ w.T
        with torch.no_grad():
            y_q = layer(x)
        diff = (y_ref - y_q).double()
        return float(((diff * diff) * h_g_diag.double().unsqueeze(0)).mean())

    loss_1d = _eval_kronecker_loss(layer_1d)
    loss_2d = _eval_kronecker_loss(layer_2d)
    assert np.isfinite(loss_1d) and np.isfinite(loss_2d)
    assert loss_2d < loss_1d, f"2D Bi-LDLQ loss {loss_2d:.6f} should beat 1D LDLQ {loss_1d:.6f}"

    # Also verify 2D dense and 3D block-diagonal FastKron h_g inputs work cleanly.
    h_g_dense = torch.diag(h_g_diag)
    layer_dense = DoubleHadamardTrellisLinear.from_weight(
        w, bits=2, trellis_depth=9, hessian=h_x, h_g=h_g_dense, subspace_dim_in=64, subspace_dim_out=64, seed=3
    )
    h_g_blk = h_g_dense.unsqueeze(0)  # [1, 64, 64]
    layer_blk = DoubleHadamardTrellisLinear.from_weight(
        w, bits=2, trellis_depth=9, hessian=h_x, h_g=h_g_blk, subspace_dim_in=64, subspace_dim_out=64, seed=3
    )
    with torch.no_grad():
        assert torch.allclose(layer_dense(x), layer_blk(x), atol=1e-4)


def test_u13_yaqa_kl_hessians_fastkron_shapes_psd_and_quantize_model() -> None:
    torch.manual_seed(29)

    class _TinyLM(nn.Module):
        def __init__(self, vocab: int = 96, hidden: int = 128, inter: int = 256):
            super().__init__()
            self.embed = nn.Embedding(vocab, hidden)
            self.fc1 = nn.Linear(hidden, inter, bias=False)
            self.fc2 = nn.Linear(inter, hidden, bias=False)
            self.lm_head = nn.Linear(hidden, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = self.embed(input_ids)
            h = torch.relu(self.fc1(h))
            h = self.fc2(h)
            return self.lm_head(h)

    model = _TinyLM()
    batches = [torch.randint(0, 96, (2, 8)) for _ in range(3)]
    targets = {"fc1", "fc2"}

    # 1. Block-diagonal FastKron mode (fastkron_rank=0).
    res_blk = collect_yaqa_kl_hessians(
        model, batches, targets, top_k_logits=32, fastkron_rank=0, block_size=64, n_probes=2, seed=7
    )
    assert set(res_blk.keys()) == targets
    assert res_blk["fc1"]["diag"].shape == (256,)
    assert res_blk["fc1"]["blocks"].shape == (4, 64, 64)
    assert res_blk["fc2"]["diag"].shape == (128,)
    assert res_blk["fc2"]["blocks"].shape == (2, 64, 64)
    for name in targets:
        d = res_blk[name]["diag"]
        blk = res_blk[name]["blocks"]
        assert torch.all(d >= 0.0) and torch.isfinite(d).all()
        assert torch.allclose(blk, blk.transpose(-1, -2), atol=1e-6)
        eigvals = torch.linalg.eigvalsh(blk)
        assert float(eigvals.min()) >= -1e-5
    # FastKron O(m * B) memory strictly smaller than dense O(m^2) for fc1 (256 > 64).
    assert res_blk["fc1"]["blocks"].numel() < 256 * 256

    # 2. Low-rank FastKron mode (fastkron_rank=8).
    res_lr = collect_yaqa_kl_hessians(
        model, batches, targets, top_k_logits=32, fastkron_rank=8, n_probes=2, seed=7
    )
    assert res_lr["fc1"]["low_rank"].shape == (256, 8)
    assert res_lr["fc2"]["low_rank"].shape == (128, 8)
    assert res_lr["fc1"]["low_rank"].numel() < 256 * 256

    # Verify original requires_grad flags were restored.
    for p in model.parameters():
        assert p.requires_grad is True

    # 3. End-to-end quantize_model(..., yaqa_kl_hessian=True).
    report = quantize_model(
        model,
        mode="ldlq",
        calibration_batches=batches,
        bits=3,
        subspace_dim=64,
        yaqa_kl_hessian=True,
        double_hadamard=True,
    )
    assert report.layers_quantized == 2
    with torch.no_grad():
        logits = model(batches[0])
    assert logits.shape == (2, 8, 96)
    assert torch.isfinite(logits).all()


def test_curvetq_tile_meta_bitpacking_1pass_parity_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    # Exact bit-packing contract verification.
    scales = np.array([0.125, 1.5, 0.03125, 3.25], dtype=np.float32)
    starts = np.array([0, 17, 1023, 4095], dtype=np.uint32)
    flags = np.array(
        [
            0,
            MATE_TILE_FLAG_CURVETQ_START,
            MATE_TILE_FLAG_XOR_TRELLIS_2B,
            MATE_TILE_FLAG_CURVETQ_START | MATE_TILE_FLAG_XOR_TRELLIS_2B,
        ],
        dtype=np.uint32,
    )
    meta = pack_tile_meta(scales, starts, flags)
    assert isinstance(meta, np.ndarray) and meta.dtype == np.uint32
    sc_u, st_u, fl_u = unpack_tile_meta(meta)
    assert np.allclose(sc_u, scales.astype(np.float16).astype(np.float32), atol=0.0)
    assert np.array_equal(st_u, starts)
    assert np.array_equal(fl_u, flags)

    # Scalar pack/unpack check.
    m_sc = pack_tile_meta(0.75, 2731, MATE_TILE_FLAG_CURVETQ_START)
    assert isinstance(m_sc, int)
    s0, st0, fl0 = unpack_tile_meta(m_sc)
    assert s0 == pytest.approx(0.75, abs=1e-3)
    assert st0 == 2731
    assert fl0 == MATE_TILE_FLAG_CURVETQ_START

    # 1-pass CurveTQ encode/decode parity (standalone & DF-Viterbi).
    rng = np.random.default_rng(77)
    tiles = rng.standard_normal((6, 256)).astype(np.float32) * 0.2
    cb = make_codebook(bits=3, trellis_depth=10)
    p_cq, s_cq, m_cq = curvetq_viterbi_encode(tiles, cb, subspace_dim=64)
    dec_cq = decode_tiles_curvetq_np(p_cq, m_cq, cb)
    assert dec_cq.shape == tiles.shape
    rel_err = float(np.linalg.norm(tiles - dec_cq) / np.linalg.norm(tiles))
    assert rel_err < 0.25

    s_gg = _make_correlated_spd(64, rho=0.8, seed=9)
    p_dfq, s_dfq, m_dfq = df_viterbi_encode(tiles, s_gg, cb, subspace_dim=64, curvetq_start=True)
    dec_dfq = decode_tiles_curvetq_np(p_dfq, m_dfq, cb)
    assert dec_dfq.shape == tiles.shape
    assert float(np.linalg.norm(tiles - dec_dfq) / np.linalg.norm(tiles)) < 0.25

    # Full matrix quantize + checkpoint save/load roundtrip with tile_meta.
    torch.manual_seed(88)
    w = torch.randn(16, 128, dtype=torch.float32) * 0.15
    qm_cq = quantize_matrix(w, bits=3, trellis_depth=10, subspace_dim=64, curvetq_start=True, seed=4)
    assert qm_cq.tile_meta is not None
    assert qm_cq.tile_meta.dtype == torch.int32
    assert qm_cq.tile_meta.shape == qm_cq.tile_scales.shape
    w_rec_before = dequantize_matrix(qm_cq)
    assert float(torch.linalg.norm(w - w_rec_before) / torch.linalg.norm(w)) < 0.25

    # Legacy matrix without tile_meta.
    qm_legacy = quantize_matrix(w, bits=3, trellis_depth=10, subspace_dim=64, curvetq_start=False, seed=4)
    assert qm_legacy.tile_meta is None

    ckpt = tmp_path / "curvetq_roundtrip.safetensors"
    save_checkpoint(ckpt, {"layer_cq": qm_cq, "layer_legacy": qm_legacy})
    loaded, _, _ = load_checkpoint(ckpt)
    assert loaded["layer_cq"].tile_meta is not None
    assert torch.equal(loaded["layer_cq"].tile_meta, qm_cq.tile_meta)
    assert loaded["layer_legacy"].tile_meta is None
    w_rec_after = dequantize_matrix(loaded["layer_cq"])
    assert torch.equal(w_rec_before, w_rec_after)


def test_xor_trellis_2b_full_rank_gf2_and_encode_decode_parity() -> None:
    # Full-rank GF(2) verification for L in [8, 12]: every palette index 0..15 hit equally.
    for depth in range(8, 13):
        n_states = 1 << depth
        q = np.arange(n_states, dtype=np.uint32)
        idx = xor_trellis_2b_index(q, masks=XOR_TRELLIS_DEFAULT_MASKS, trellis_depth=depth)
        assert isinstance(idx, np.ndarray)
        counts = np.bincount(idx, minlength=16)
        assert np.all(counts == (n_states // 16)), f"Non-uniform GF(2) coverage at L={depth}: {counts}"

        # Scalar vs vectorized exact parity on sample states.
        for s_val in (0, 1, 17, 133, n_states - 1):
            assert xor_trellis_2b_index(s_val, masks=XOR_TRELLIS_DEFAULT_MASKS, trellis_depth=depth) == int(idx[s_val])

    cb = make_xor_trellis_2b_codebook(trellis_depth=10)
    assert cb.bits == 2
    assert cb.trellis_depth == 10
    assert float(cb.lut_f32[0]) < 0.0
    assert not is_ih4_dp4a_lut(cb.lut_f32)
    assert is_xor_trellis_2b_codebook(cb)
    assert extract_xor_trellis_2b_masks(cb.lut_e2m5) == XOR_TRELLIS_DEFAULT_MASKS

    sv = decode_state_table(cb)
    sv_direct = decode_xor_trellis_2b_state_table(cb)
    assert sv.shape == (1024,)
    assert np.array_equal(sv, sv_direct)

    # Custom masks roundtrip through lut_e2m5[16..23].
    custom_masks = (0x0111, 0x0222, 0x0444, 0x0888)
    cb_custom = make_xor_trellis_2b_codebook(trellis_depth=10, masks=custom_masks)
    assert extract_xor_trellis_2b_masks(cb_custom.lut_e2m5) == custom_masks

    # End-to-end quantize + dequantize with xor_trellis_2b=True (both tail-biting and CurveTQ).
    torch.manual_seed(91)
    w = torch.randn(16, 128, dtype=torch.float32) * 0.2
    for use_cq in (False, True):
        qm = quantize_matrix(
            w,
            bits=2,
            trellis_depth=10,
            subspace_dim=64,
            xor_trellis_2b=True,
            curvetq_start=use_cq,
            seed=2,
        )
        assert qm.tile_meta is not None
        _, _, fl = unpack_tile_meta(qm.tile_meta)
        assert np.all((fl & MATE_TILE_FLAG_XOR_TRELLIS_2B) != 0)
        if use_cq:
            assert np.all((fl & MATE_TILE_FLAG_CURVETQ_START) != 0)
        w_rec = dequantize_matrix(qm)
        assert w_rec.shape == w.shape
        assert torch.isfinite(w_rec).all()
        rel_err = float(torch.linalg.norm(w - w_rec) / torch.linalg.norm(w))
        assert rel_err < 0.45


def test_cuda_source_verification_s5_m1() -> None:
    src = (REPO_ROOT / "mate/csrc/mate_cuda_kernels.cu").read_text(encoding="ascii")
    required_symbols = [
        "MATE_TILE_FLAG_CURVETQ_START",
        "MATE_TILE_FLAG_XOR_TRELLIS_2B",
        "cptc_pack_tile_meta",
        "cptc_unpack_tile_meta",
        "cptc_read_bits_linear",
        "cptc_df_viterbi_encode_tiles_kernel",
        "mate_cuda_cptc_df_viterbi_encode_tiles",
        "cptc_decode_tiles_curvetq_kernel",
        "mate_cuda_cptc_decode_tiles_curvetq",
        "cudaFuncAttributeMaxDynamicSharedMemorySize",
        '"mate_cuda_cptc_df_viterbi_encode_tiles"',
        '"mate_cuda_cptc_decode_tiles_curvetq"',
    ]
    for sym in required_symbols:
        assert sym in src, f"Missing required CUDA symbol/binding: {sym}"


def test_repo_hygiene_ascii_and_forbidden_terms_s5_m1() -> None:
    owned_files = [
        "mate/cptc.py",
        "mate/quantize.py",
        "mate/double_hadamard.py",
        "mate/hf.py",
        "mate/csrc/mate_cuda_kernels.cu",
        "tests/test_v2_sprint5_m1_quant.py",
    ]
    forbidden = "pre" + "set"
    for rel in owned_files:
        raw = (REPO_ROOT / rel).read_bytes()
        non_ascii = [b for b in raw if b >= 128]
        assert not non_ascii, f"Non-ASCII bytes found in {rel}: count={len(non_ascii)}"
        text = raw.decode("ascii").lower()
        assert forbidden not in text, f"Forbidden token found in {rel}"
