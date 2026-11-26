"""Tests for fused hyper-residual CUDA kernels and PyTorch references (_ops_hyper.py).

Covers all 4 frontier hyper-residual families:
  - HYPER_GR4 (Qwen3.8-Flash-Next 4-branch Gated Residual, rank r=320)
  - HYPER_IHC4 (Hy4-Flash 4-branch implicit Hyper-Connections, Sinkhorn/convex)
  - HYPER_MEGA_MHC (DeepSeek-V4.1 Single-Pass Mega-mHC, doubly-stochastic Sinkhorn)
  - HYPER_INKLING_CTRL (Inkling-2-Mini 6-layer Block Attn Res + 4x rank-64 non-FMA controllers)
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from mate.cuda_ext import _build
from mate.cuda_ext import _ops_hyper as hyper


_REPO_ROOT = Path(__file__).resolve().parent.parent
_CUH_PATH = _REPO_ROOT / "mate" / "csrc" / "mate_hyper_res.cuh"
_CU_PATH = _REPO_ROOT / "mate" / "csrc" / "mate_hyper_res.cu"
_PY_PATH = _REPO_ROOT / "mate" / "cuda_ext" / "_ops_hyper.py"


def _independent_fwht_i8(
    x: torch.Tensor,
    signs_in: torch.Tensor,
    padded_in: int,
    subspace_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent Hadamard matrix reference for FWHT-INT8 parity checks."""
    h_mat = torch.tensor([[1.0]], dtype=torch.float32, device=x.device)
    while h_mat.shape[0] < subspace_dim:
        top = torch.cat((h_mat, h_mat), dim=1)
        bot = torch.cat((h_mat, -h_mat), dim=1)
        h_mat = torch.cat((top, bot), dim=0)
    h_mat = h_mat / math.sqrt(float(subspace_dim))

    d = x.shape[-1]
    x_f = x.to(torch.float32)
    if padded_in > d:
        pad = torch.zeros((*x_f.shape[:-1], padded_in - d), dtype=torch.float32, device=x.device)
        x_f = torch.cat((x_f, pad), dim=-1)
    x_s = x_f * signs_in.to(torch.float32)
    n_groups = padded_in // subspace_dim
    x_blk = x_s.reshape(*x_f.shape[:-1], n_groups, subspace_dim)
    y_rot = torch.matmul(x_blk, h_mat.t())
    amax = y_rot.abs().amax(dim=-1)
    valid = amax > 1e-8
    scales = torch.where(valid, amax * (1.0 / 127.0), torch.ones_like(amax))
    inv = torch.where(valid, 127.0 / amax.clamp_min(1e-30), torch.zeros_like(amax))
    q = torch.round(y_rot * inv.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    return q.reshape(*x_f.shape[:-1], padded_in), scales


def _make_signs(padded_in: int, dtype: torch.dtype = torch.int8, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    bits = torch.randint(0, 2, (padded_in,), generator=g)
    s = bits * 2 - 1
    return s.to(dtype)


# ---------------------------------------------------------------------------
# 1. Static CUDA source verification (ASCII, braces, zero roundf, no-FMA)
# ---------------------------------------------------------------------------


def test_hyper_res_cuda_source_ascii_braces_and_invariants() -> None:
    for path in (_CUH_PATH, _CU_PATH, _PY_PATH, Path(__file__).resolve()):
        assert path.is_file(), f"missing owned file: {path}"
        raw = path.read_bytes()
        non_ascii = [(idx, b) for idx, b in enumerate(raw) if b >= 128]
        assert not non_ascii, f"non-ASCII byte in {path}: {non_ascii[:5]}"

    for cuda_path in (_CUH_PATH, _CU_PATH):
        text = cuda_path.read_text(encoding="ascii")
        stripped = _build._strip_cpp_comments_and_strings(text)
        assert "roundf(" not in stripped, f"found roundf() in {cuda_path}; use rintf()"

        pairs = {"{": "}", "(": ")", "[": "]"}
        closing = set(pairs.values())
        stack: list[tuple[str, int]] = []
        line_no = 1
        for ch in stripped:
            if ch == "\n":
                line_no += 1
            elif ch in pairs:
                stack.append((pairs[ch], line_no))
            elif ch in closing:
                assert stack and stack[-1][0] == ch, f"unbalanced {ch!r} at {cuda_path}:{line_no}"
                stack.pop()
        assert not stack, f"unclosed delimiter {stack[-1]} in {cuda_path}"

    cu_text = _CU_PATH.read_text(encoding="ascii")
    required_symbols = (
        "namespace mate_hyper",
        "register_hyper_res_ops",
        "HYPER_GR4",
        "HYPER_IHC4",
        "HYPER_MEGA_MHC",
        "HYPER_INKLING_CTRL",
        "mate_cuda_hyper_gr4",
        "mate_cuda_hyper_ihc4",
        "mate_cuda_hyper_mega_mhc",
        "mate_cuda_inkling_block_attn_res",
        "mate_cuda_inkling_ctrl",
        "__launch_bounds__",
        "__shfl_xor_sync",
        "rintf(",
        "__fmul_rn",
        "__fadd_rn",
        "__fsub_rn",
    )
    for sym in required_symbols:
        assert sym in cu_text, f"missing required symbol {sym!r} in mate_hyper_res.cu"

    # Inkling controller kernel must not use fmaf() so IEEE-754 non-FMA parity holds.
    ctrl_start = cu_text.index("void inkling_ctrl_kernel(")
    ctrl_end = cu_text.index("static inline torch::Tensor resolve_out_tensor(", ctrl_start)
    ctrl_body = cu_text[ctrl_start:ctrl_end]
    assert "fmaf(" not in ctrl_body, "inkling_ctrl_kernel must not call fmaf()"
    assert "nofma_mul(" in ctrl_body and "nofma_add(" in ctrl_body and "nofma_sub(" in ctrl_body


# ---------------------------------------------------------------------------
# 2. HYPER_GR4 (Qwen3.8-Flash-Next 4-branch Gated Residual, rank r=320)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("subspace_dim", [64, 128])
@pytest.mark.parametrize("flat_proj", [False, True])
def test_hyper_gr4_parity_and_fwht_i8(
    dtype: torch.dtype,
    subspace_dim: int,
    flat_proj: bool,
) -> None:
    torch.manual_seed(11)
    m, n, d, rank_r = 3, 4, 192, 64
    padded_in = ((d + subspace_dim - 1) // subspace_dim) * subspace_dim
    d_in = n * d if flat_proj else d
    n_gates = 2 * n + n * n

    h_state = torch.randn((m, n, d), dtype=dtype) * 0.5
    sub_out = torch.randn((m, d), dtype=dtype) * 0.25
    w_down = torch.randn((rank_r, d_in), dtype=dtype) * (1.0 / math.sqrt(d_in))
    w_up = torch.randn((n_gates, rank_r), dtype=dtype) * (1.0 / math.sqrt(rank_r))
    b_pre = torch.randn((n,), dtype=dtype) * 0.1
    b_post = torch.randn((n,), dtype=dtype) * 0.1
    b_res = torch.randn((n, n), dtype=dtype) * 0.1
    alpha_scales = torch.tensor([0.5, 0.4, 0.3], dtype=torch.float32)
    norm_w = torch.ones((d,), dtype=dtype) + 0.1 * torch.randn((d,), dtype=dtype)
    signs_in = _make_signs(padded_in, dtype=torch.int8, seed=7)

    gates_buf = torch.empty((m, n_gates), dtype=torch.float32)
    h_out, x_norm, x_i8, x_sc = hyper.hyper_gr4(
        h_state, w_down, w_up, b_pre, b_post, b_res, alpha_scales, norm_w,
        sublayer_out=sub_out, signs_in=signs_in, eps=1e-6, weight_offset=0.0,
        padded_in=padded_in, subspace_dim=subspace_dim, gate_act=2,
        combine_after_update=True, gates_out_opt=gates_buf,
    )

    # Independent reference
    h_f = h_state.float()
    u = h_f.reshape(m, n * d) if flat_proj else h_f.mean(dim=1)
    inv_rms_s = torch.rsqrt(u.square().mean(dim=-1, keepdim=True) + 1e-6)
    z = torch.nn.functional.silu((u @ w_down.float().t()) * inv_rms_s)
    raw = z @ w_up.float().t()
    gp = torch.sigmoid(0.5 * raw[:, :n] + b_pre.float())
    go = 2.0 * torch.sigmoid(0.4 * raw[:, n : 2 * n] + b_post.float())
    mr = torch.eye(n).unsqueeze(0) + torch.tanh(0.3 * raw[:, 2 * n :].reshape(m, n, n) + b_res.float())
    h_new = torch.einsum("mij,mjd->mid", mr, h_f) + go.unsqueeze(-1) * sub_out.float().unsqueeze(1)
    x_comb = (gp.unsqueeze(-1) * h_new).sum(dim=1)
    x_norm_ref = x_comb * torch.rsqrt(x_comb.square().mean(dim=-1, keepdim=True) + 1e-6) * norm_w.float()
    i8_ref, sc_ref = _independent_fwht_i8(x_norm_ref, signs_in, padded_in, subspace_dim)

    assert (h_out.float() - h_new.to(dtype).float()).abs().max().item() < 5e-5
    assert (x_norm.float() - x_norm_ref.to(dtype).float()).abs().max().item() < 5e-5
    assert (x_sc - sc_ref).abs().max().item() < 5e-5
    assert (x_i8.int() - i8_ref.int()).abs().max().item() <= 1
    assert torch.allclose(gates_buf[:, :n], gp, atol=1e-5)
    assert torch.allclose(gates_buf[:, n : 2 * n], go, atol=1e-5)
    assert torch.allclose(gates_buf[:, 2 * n :].reshape(m, n, n), mr, atol=1e-5)


def test_hyper_gr4_qwen38_flash_next_shape_and_prealloc_inplace() -> None:
    torch.manual_seed(19)
    # Exact Qwen3.8-Flash-Next shape: N=4, D=2560, rank r=320
    m, n, d, rank_r = 1, 4, 2560, 320
    n_gates = 2 * n + n * n
    h_state = torch.randn((m, n, d), dtype=torch.bfloat16)
    h_orig = h_state.clone()
    w_down = torch.randn((rank_r, d), dtype=torch.bfloat16) * 0.02
    w_up = torch.randn((n_gates, rank_r), dtype=torch.bfloat16) * 0.02
    b_pre = torch.zeros((n,), dtype=torch.float32)
    b_post = torch.zeros((n,), dtype=torch.float32)
    b_res = torch.zeros((n, n), dtype=torch.float32)
    alpha_scales = torch.zeros((3,), dtype=torch.float32)  # identity init test
    norm_w = torch.ones((d,), dtype=torch.bfloat16)
    signs_in = _make_signs(d, dtype=torch.int8, seed=3)

    x_norm_buf = torch.empty((m, d), dtype=torch.bfloat16)
    x_i8_buf = torch.empty((m, d), dtype=torch.int8)
    x_sc_buf = torch.empty((m, d // 128), dtype=torch.float32)
    gates_buf = torch.empty((m, n_gates), dtype=torch.float32)

    h_out, x_norm, x_i8, x_sc = hyper.hyper_gr4(
        h_state, w_down, w_up, b_pre, b_post, b_res, alpha_scales, norm_w,
        sublayer_out=None, signs_in=signs_in, padded_in=d, subspace_dim=128,
        h_state_out_opt=h_state, x_norm_out_opt=x_norm_buf,
        x_i8_out_opt=x_i8_buf, x_scales_out_opt=x_sc_buf, gates_out_opt=gates_buf,
    )
    assert h_out.data_ptr() == h_state.data_ptr()
    assert x_norm.data_ptr() == x_norm_buf.data_ptr()
    assert x_i8.data_ptr() == x_i8_buf.data_ptr()
    assert x_sc.data_ptr() == x_sc_buf.data_ptr()
    # At alpha=0, b_res=0, sublayer_out=None -> M_res == I -> state unchanged
    assert torch.allclose(gates_buf[0, 2 * n :].reshape(n, n), torch.eye(n), atol=1e-6)
    assert torch.allclose(h_out.float(), h_orig.float(), atol=1e-5)


# ---------------------------------------------------------------------------
# 3. HYPER_IHC4 (Hy4-Flash 4-branch implicit Hyper-Connections)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sinkhorn_iters", [0, 20])
@pytest.mark.parametrize("convex_pre", [True, False])
@pytest.mark.parametrize("subspace_dim", [64, 128])
def test_hyper_ihc4_sinkhorn_convex_and_fwht_i8(
    sinkhorn_iters: int,
    convex_pre: bool,
    subspace_dim: int,
) -> None:
    torch.manual_seed(23)
    m, n, d = 2, 4, 256
    n_gates = 2 * n + n * n
    h_state = torch.randn((m, n, d), dtype=torch.float32) * 0.6
    sub_out = torch.randn((m, d), dtype=torch.float32) * 0.3
    phi_width = torch.randn((d, n), dtype=torch.float32) * 0.05
    phi_pre = torch.randn((d,), dtype=torch.float32) * 0.05
    phi_post = torch.randn((d,), dtype=torch.float32) * 0.05
    b_width = torch.randn((n, n), dtype=torch.float32) * 0.3
    b_pre = torch.randn((n,), dtype=torch.float32) * 0.2
    b_post = torch.randn((n,), dtype=torch.float32) * 0.2
    alpha_scales = torch.tensor([0.7, 0.6, 0.8], dtype=torch.float32)
    norm_w = torch.ones((d,), dtype=torch.float32) + 0.05 * torch.randn((d,))
    signs_in = _make_signs(d, dtype=torch.float32, seed=9)
    gates_buf = torch.empty((m, n_gates), dtype=torch.float32)

    h_out, x_norm, x_i8, x_sc = hyper.hyper_ihc4(
        h_state, phi_width, phi_pre, phi_post, b_width, b_pre, b_post,
        alpha_scales, norm_w, sublayer_out=sub_out, signs_in=signs_in,
        sinkhorn_iters=sinkhorn_iters, sinkhorn_eps=1e-6, convex_pre=convex_pre,
        padded_in=d, subspace_dim=subspace_dim, gates_out_opt=gates_buf,
    )

    gp = gates_buf[:, :n]
    go = gates_buf[:, n : 2 * n]
    m_mat = gates_buf[:, 2 * n :].reshape(m, n, n)
    assert (go > 0.0).all() and (go < 2.0).all()
    assert (m_mat >= 0.0).all()
    assert torch.allclose(m_mat.sum(dim=-1), torch.ones((m, n)), atol=1e-4)
    if sinkhorn_iters > 0:
        assert torch.allclose(m_mat.sum(dim=-2), torch.ones((m, n)), atol=1e-4)
    if convex_pre:
        assert torch.allclose(gp.sum(dim=-1), torch.ones((m,)), atol=1e-5)

    # Parity vs independent FWHT-INT8
    i8_ref, sc_ref = _independent_fwht_i8(x_norm, signs_in, d, subspace_dim)
    assert (x_sc - sc_ref).abs().max().item() < 5e-5
    assert (x_i8.int() - i8_ref.int()).abs().max().item() <= 1
    assert h_out.shape == (m, n, d)


# ---------------------------------------------------------------------------
# 4. HYPER_MEGA_MHC (DeepSeek-V4.1 Single-Pass Mega-mHC)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_branches", [2, 4, 6])
@pytest.mark.parametrize("flat_phi", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_hyper_mega_mhc_doubly_stochastic_and_parity(
    n_branches: int,
    flat_phi: bool,
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(31)
    m, d = 3, 256
    d_in = n_branches * d if flat_phi else d
    n_gates = 2 * n_branches + n_branches * n_branches

    h_state = torch.randn((m, n_branches, d), dtype=dtype) * 0.5
    sub_out = torch.randn((m, d), dtype=dtype) * 0.25
    phi_all = torch.randn((n_gates, d_in), dtype=dtype) * (1.0 / math.sqrt(d_in))
    phi_rms_w = torch.ones((d_in,), dtype=dtype) + 0.05 * torch.randn((d_in,), dtype=dtype)
    b_pre = torch.randn((n_branches,), dtype=dtype) * 0.2
    b_post = torch.randn((n_branches,), dtype=dtype) * 0.2
    b_res = torch.randn((n_branches, n_branches), dtype=dtype) * 0.5
    alpha_scales = torch.tensor([0.5, 0.5, 0.7], dtype=torch.float32)
    norm_w = torch.ones((d,), dtype=dtype)
    signs_in = _make_signs(d, dtype=torch.int8, seed=13)
    gates_buf = torch.empty((m, n_gates), dtype=torch.float32)

    h_out, x_norm, x_i8, x_sc = hyper.hyper_mega_mhc(
        h_state, phi_all, b_pre, b_post, b_res, alpha_scales, norm_w,
        sublayer_out=sub_out, phi_rms_weight=phi_rms_w, signs_in=signs_in,
        sinkhorn_iters=20, sinkhorn_eps=1e-6, padded_in=d, subspace_dim=128,
        combine_after_update=True, gates_out_opt=gates_buf,
    )

    gp = gates_buf[:, :n_branches]
    go = gates_buf[:, n_branches : 2 * n_branches]
    m_mat = gates_buf[:, 2 * n_branches :].reshape(m, n_branches, n_branches)

    # Birkhoff polytope checks: non-negative, row sums == 1, col sums == 1, spectral norm <= 1
    assert (gp > 0.0).all() and (gp < 1.0).all()
    assert (go > 0.0).all() and (go < 2.0).all()
    assert (m_mat >= 0.0).all()
    assert torch.allclose(m_mat.sum(dim=-1), torch.ones((m, n_branches)), atol=1e-4)
    assert torch.allclose(m_mat.sum(dim=-2), torch.ones((m, n_branches)), atol=1e-4)
    svals = torch.linalg.svdvals(m_mat)
    assert svals.max().item() <= 1.0 + 1e-4

    # Global additive shift invariance of Sinkhorn projection (in FP32 so BF16
    # rounding of +7.5 does not quantize the input bias tensor itself)
    gates_shifted = torch.empty((m, n_gates), dtype=torch.float32)
    hyper.hyper_mega_mhc(
        h_state, phi_all, b_pre, b_post, b_res.float() + 7.5, alpha_scales, norm_w,
        sublayer_out=sub_out, phi_rms_weight=phi_rms_w, signs_in=None,
        sinkhorn_iters=20, sinkhorn_eps=1e-6, gates_out_opt=gates_shifted,
    )
    m_shifted = gates_shifted[:, 2 * n_branches :].reshape(m, n_branches, n_branches)
    assert (m_mat - m_shifted).abs().max().item() < 1e-5

    # FWHT-INT8 parity
    i8_ref, sc_ref = _independent_fwht_i8(x_norm, signs_in, d, 128)
    assert (x_sc - sc_ref).abs().max().item() < 5e-5
    assert (x_i8.int() - i8_ref.int()).abs().max().item() <= 1
    assert h_out.shape == (m, n_branches, d)


# ---------------------------------------------------------------------------
# 5. HYPER_INKLING_CTRL (6-layer Block Attn Res + 4x rank-64 non-FMA ctrl)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("subspace_dim", [64, 128])
def test_inkling_block_attn_res_parity(dtype: torch.dtype, subspace_dim: int) -> None:
    torch.manual_seed(41)
    m, k_hist, d = 2, 6, 256
    depth_hist = torch.randn((m, k_hist, d), dtype=dtype) * 0.5
    q_proj = torch.randn((d,), dtype=dtype) * 0.1
    key_norm_w = torch.ones((d,), dtype=dtype) + 0.1 * torch.randn((d,), dtype=dtype)
    out_norm_w = torch.ones((d,), dtype=dtype) + 0.1 * torch.randn((d,), dtype=dtype)
    signs_in = _make_signs(d, dtype=torch.int8, seed=17)
    aw_buf = torch.empty((m, k_hist), dtype=torch.float32)

    h_res, x_norm, x_i8, x_sc = hyper.inkling_block_attn_res(
        depth_hist, q_proj, key_norm_weight=key_norm_w, out_norm_weight=out_norm_w,
        signs_in=signs_in, attn_scale=1.0 / math.sqrt(d), eps=1e-6,
        padded_in=d, subspace_dim=subspace_dim, attn_weights_out_opt=aw_buf,
    )

    # Independent reference
    hf = depth_hist.float()
    kn = hf * torch.rsqrt(hf.square().mean(dim=-1, keepdim=True) + 1e-6) * key_norm_w.float()
    logits = torch.einsum("mkd,d->mk", kn, q_proj.float()) / math.sqrt(d)
    aw_ref = torch.softmax(logits, dim=-1)
    h_ref = torch.einsum("mk,mkd->md", aw_ref, hf)
    xn_ref = h_ref * torch.rsqrt(h_ref.square().mean(dim=-1, keepdim=True) + 1e-6) * out_norm_w.float()
    i8_ref, sc_ref = _independent_fwht_i8(xn_ref, signs_in, d, subspace_dim)

    assert torch.allclose(aw_buf, aw_ref, atol=1e-5)
    assert torch.allclose(aw_buf.sum(dim=-1), torch.ones((m,)), atol=1e-5)
    assert (h_res.float() - h_ref.to(dtype).float()).abs().max().item() < 5e-5
    assert (x_norm.float() - xn_ref.to(dtype).float()).abs().max().item() < 5e-5
    assert (x_sc - sc_ref).abs().max().item() < 5e-5
    assert (x_i8.int() - i8_ref.int()).abs().max().item() <= 1


@pytest.mark.parametrize("concat_xm", [False, True])
@pytest.mark.parametrize("fuse_hist", [False, True])
def test_inkling_4x_rank64_controllers_and_fused_block_res(
    concat_xm: bool,
    fuse_hist: bool,
) -> None:
    torch.manual_seed(53)
    # Inkling-2-Mini controller parameters: 4 controllers, rank 64
    m, c, r, d, k_hist = 2, 4, 64, 256, 6
    d_in = 2 * d if concat_xm else d

    depth_hist = torch.randn((m, k_hist, d), dtype=torch.float32) * 0.4
    q_proj = torch.randn((d,), dtype=torch.float32) * 0.1
    x_in = None if fuse_hist else torch.randn((m, d), dtype=torch.float32) * 0.5
    m_in = torch.randn((m, c, d), dtype=torch.float32) * 0.5

    w_f_down = torch.randn((c, r, d_in), dtype=torch.float32) * (1.0 / math.sqrt(d_in))
    w_f_up = torch.randn((c, r, d), dtype=torch.float32) * (1.0 / math.sqrt(r))
    w_g_down = torch.randn((c, r, d_in), dtype=torch.float32) * (1.0 / math.sqrt(d_in))
    w_g_up = torch.randn((c, r, d), dtype=torch.float32) * (1.0 / math.sqrt(r))
    b_f_down = torch.randn((c, r), dtype=torch.float32) * 0.05
    b_f_up = torch.randn((c, d), dtype=torch.float32) * 0.05
    b_g_down = torch.randn((c, r), dtype=torch.float32) * 0.05
    b_g_up = torch.randn((c, d), dtype=torch.float32) * 0.05
    out_norm_w = torch.ones((c, d), dtype=torch.float32) + 0.05 * torch.randn((c, d))
    signs_in = torch.stack([_make_signs(d, dtype=torch.int8, seed=20 + i) for i in range(c)], dim=0)

    y_ctrl, x_norm, x_i8, x_sc = hyper.inkling_ctrl(
        m_in, w_f_down, w_f_up, w_g_down, w_g_up,
        x_in=x_in,
        b_f_down=b_f_down, b_f_up=b_f_up, b_g_down=b_g_down, b_g_up=b_g_up,
        depth_hist=depth_hist if fuse_hist else None,
        q_proj=q_proj if fuse_hist else None,
        out_norm_weight=out_norm_w, signs_in=signs_in,
        padded_in=d, subspace_dim=128,
    )

    if fuse_hist:
        x_eff = hyper.inkling_block_attn_res(depth_hist, q_proj)[0]
    else:
        assert x_in is not None
        x_eff = x_in

    # Independent step-by-step non-FMA verification
    for bi in range(m):
        for ci in range(c):
            inp = torch.cat((x_eff[bi], m_in[bi, ci]), dim=-1) if concat_xm else x_eff[bi]
            uf = inp @ w_f_down[ci].t() + b_f_down[ci]
            ug = inp @ w_g_down[ci].t() + b_g_down[ci]
            fv = uf @ w_f_up[ci] + b_f_up[ci]
            gv = ug @ w_g_up[ci] + b_g_up[ci]
            y_ref = torch.add(
                torch.mul(torch.sub(1.0, torch.tanh(fv)), x_eff[bi]),
                torch.mul(torch.tanh(gv), m_in[bi, ci]),
            )
            assert (y_ctrl[bi, ci] - y_ref).abs().max().item() < 5e-5
            xn_ref = y_ref * torch.rsqrt(y_ref.square().mean() + 1e-6) * out_norm_w[ci]
            assert (x_norm[bi, ci] - xn_ref).abs().max().item() < 5e-5
            i8_ref, sc_ref = _independent_fwht_i8(xn_ref.unsqueeze(0), signs_in[ci], d, 128)
            assert (x_sc[bi, ci] - sc_ref[0]).abs().max().item() < 5e-5
            assert (x_i8[bi, ci].int() - i8_ref[0].int()).abs().max().item() <= 1


def test_inkling_exact_non_fma_ieee754_behavior() -> None:
    """Verify exact two-rounding IEEE-754 non-FMA semantics vs single-rounding FMA."""
    # Construct inputs where (1 - tanh(f)) * x + tanh(g) * m exhibits exact
    # non-FMA cancellation (zero ULP drift against separate FP32 mul + add)
    # while fused FMA produces a non-zero residual.
    x_val = torch.tensor([1.0 + 2.0**-13, 1.0 + 3.0 * 2.0**-14, -1.0 - 2.0**-13], dtype=torch.float32)
    m_val = -x_val.clone()
    f_val = torch.zeros_like(x_val)  # 1 - tanh(0) == 1.0 exactly
    # Choose g so tanh(g) == 1.0 - 2^-13 -> (1 - 2^-13) * (-(1 + 2^-13)) = -(1 - 2^-26),
    # whose 2^-26 bit falls below the 24-bit FP32 mantissa: non-FMA rounds term_m to -1.0
    # before adding +x, whereas single-rounding FMA retains the +2^-26 residual.
    tg_target = torch.tensor([1.0 - 2.0**-13, 1.0 - 2.0**-13, 1.0 - 2.0**-13], dtype=torch.float32)
    g_val = torch.atanh(tg_target)

    y_nofma = hyper.inkling_recurrence_nofma_ref(f_val, g_val, x_val, m_val)

    # Verify bit-exact IEEE-754 non-FMA match against scalar two-rounding float32
    for i in range(x_val.numel()):
        tf_s = float(torch.tanh(f_val[i]).item())
        tg_s = float(torch.tanh(g_val[i]).item())
        one_m_tf = torch.tensor(1.0, dtype=torch.float32) - torch.tensor(tf_s, dtype=torch.float32)
        tx = one_m_tf * x_val[i]
        tm = torch.tensor(tg_s, dtype=torch.float32) * m_val[i]
        expected_nofma = (tx + tm).item()
        assert y_nofma[i].item() == expected_nofma

        # Contrast against exact single-rounding FP32 FMA via Decimal
        # confirming this test case strictly distinguishes FMA from non-FMA.
        from decimal import Decimal

        exact_fma = (
            Decimal.from_float(float(tg_s)) * Decimal.from_float(float(m_val[i].item()))
            + Decimal.from_float(float(tx.item()))
        )
        fused_fma_f32 = torch.tensor(float(exact_fma), dtype=torch.float32).item()
        assert fused_fma_f32 != expected_nofma

    # Also verify full inkling_ctrl matches bit-for-bit on zero-weight / explicit-bias setup
    d = 64
    x_full = x_val[0].expand(1, d).contiguous()
    m_full = m_val[0].expand(1, 1, d).contiguous()
    zeros_d = torch.zeros((1, 4, d), dtype=torch.float32)
    b_f = f_val[0].expand(1, d).contiguous()
    b_g = g_val[0].expand(1, d).contiguous()
    y_ctrl, _, _, _ = hyper.inkling_ctrl(
        m_full, zeros_d, zeros_d, zeros_d, zeros_d,
        x_in=x_full, b_f_up=b_f, b_g_up=b_g,
    )
    assert torch.equal(y_ctrl[0, 0], y_nofma[0].expand(d))


# ---------------------------------------------------------------------------
# 6. Unified mode dispatcher, FakeTensor tracing & optional CUDA parity
# ---------------------------------------------------------------------------


def test_unified_hyper_res_forward_and_fake_tensor() -> None:
    torch.manual_seed(67)
    m, n, d, r = 2, 4, 128, 32
    n_gates = 2 * n + n * n
    h = torch.randn((m, n, d), dtype=torch.float32)
    wd = torch.randn((r, d), dtype=torch.float32) * 0.05
    wu = torch.randn((n_gates, r), dtype=torch.float32) * 0.05
    bp = torch.zeros((n,), dtype=torch.float32)
    bo = torch.zeros((n,), dtype=torch.float32)
    br = torch.zeros((n, n), dtype=torch.float32)
    alpha = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32)
    nw = torch.ones((d,), dtype=torch.float32)
    signs = _make_signs(d, dtype=torch.int8, seed=29)

    out_gr = hyper.hyper_res_forward(
        hyper.HYPER_GR4,
        h_state=h, w_down=wd, w_up=wu, b_pre=bp, b_post=bo, b_res=br,
        alpha_scales=alpha, norm_weight=nw, signs_in=signs, padded_in=d, subspace_dim=128,
    )
    assert out_gr[0].shape == (m, n, d)
    assert out_gr[2].shape == (m, d) and out_gr[2].dtype == torch.int8

    phi_all = torch.randn((n_gates, d), dtype=torch.float32) * 0.05
    out_mhc = hyper.hyper_res_forward(
        hyper.HYPER_MEGA_MHC,
        h_state=h, phi_all=phi_all, b_pre=bp, b_post=bo, b_res=br,
        alpha_scales=alpha, norm_weight=nw, signs_in=signs, padded_in=d, subspace_dim=128,
    )
    assert out_mhc[0].shape == (m, n, d)

    with FakeTensorMode():
        fh = torch.empty((m, n, d), dtype=torch.bfloat16)
        fwd = torch.empty((r, d), dtype=torch.bfloat16)
        fwu = torch.empty((n_gates, r), dtype=torch.bfloat16)
        fbp = torch.empty((n,), dtype=torch.bfloat16)
        fbo = torch.empty((n,), dtype=torch.bfloat16)
        fbr = torch.empty((n, n), dtype=torch.bfloat16)
        fa = torch.empty((3,), dtype=torch.float32)
        fnw = torch.empty((d,), dtype=torch.bfloat16)
        fs = torch.empty((d,), dtype=torch.int8)
        f_out = torch.ops.mate.hyper_gr4(
            fh, None, fwd, fwu, fbp, fbo, fbr, fa, fnw, fs,
            1e-6, 0.0, d, 128, 2, True,
        )
        assert f_out[0].shape == (m, n, d)
        assert f_out[1].shape == (m, d)
        assert f_out[2].shape == (m, d) and f_out[2].dtype == torch.int8
        assert f_out[3].shape == (m, 1) and f_out[3].dtype == torch.float32

        fphi = torch.empty((n_gates, d), dtype=torch.bfloat16)
        fm_out = torch.ops.mate.hyper_mega_mhc(
            fh, None, fphi, fbp, fbo, fbr, fa, None, fnw, fs,
            1e-6, 0.0, 20, 1e-6, d, 128, True,
        )
        assert fm_out[0].shape == (m, n, d)
        assert fm_out[2].shape == (m, d)

    with pytest.raises(ValueError, match="unsupported hyper_res mode"):
        hyper.hyper_res_forward(99)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and hyper.has_hyper_res_ops()),
    reason="requires CUDA GPU and compiled mate_hyper_res extension",
)
def test_cuda_parity_all_four_families() -> None:
    torch.manual_seed(101)
    dev = torch.device("cuda")
    m, n, d, r = 2, 4, 256, 64
    n_gates = 2 * n + n * n
    signs = _make_signs(d, dtype=torch.int8, seed=42).to(dev)

    # 1. GR4
    h = torch.randn((m, n, d), device=dev, dtype=torch.float32) * 0.5
    sub = torch.randn((m, d), device=dev, dtype=torch.float32) * 0.25
    wd = torch.randn((r, d), device=dev, dtype=torch.float32) * 0.05
    wu = torch.randn((n_gates, r), device=dev, dtype=torch.float32) * 0.05
    bp = torch.randn((n,), device=dev) * 0.1
    bo = torch.randn((n,), device=dev) * 0.1
    br = torch.randn((n, n), device=dev) * 0.1
    alpha = torch.tensor([0.5, 0.5, 0.5], device=dev)
    nw = torch.ones((d,), device=dev)

    cu_gr = hyper.hyper_gr4(h, wd, wu, bp, bo, br, alpha, nw, sublayer_out=sub, signs_in=signs, padded_in=d)
    ref_gr = hyper.hyper_gr4_ref(h, sub, wd, wu, bp, bo, br, alpha, nw, signs_in=signs, padded_in=d)
    assert (cu_gr[0] - ref_gr[0]).abs().max().item() < 5e-5
    assert (cu_gr[1] - ref_gr[1]).abs().max().item() < 5e-5
    assert (cu_gr[3] - ref_gr[3]).abs().max().item() < 5e-5
    assert (cu_gr[2].int() - ref_gr[2].int()).abs().max().item() <= 1

    # 2. iHC4
    pw = torch.randn((d, n), device=dev) * 0.05
    pp = torch.randn((d,), device=dev) * 0.05
    po = torch.randn((d,), device=dev) * 0.05
    cu_ihc = hyper.hyper_ihc4(h, pw, pp, po, br, bp, bo, alpha, nw, sublayer_out=sub, signs_in=signs, padded_in=d)
    ref_ihc = hyper.hyper_ihc4_ref(h, sub, pw, pp, po, br, bp, bo, alpha, nw, signs_in=signs, padded_in=d)
    assert (cu_ihc[0] - ref_ihc[0]).abs().max().item() < 5e-5
    assert (cu_ihc[1] - ref_ihc[1]).abs().max().item() < 5e-5

    # 3. Mega-mHC
    phi_all = torch.randn((n_gates, n * d), device=dev) * (1.0 / math.sqrt(n * d))
    cu_mhc = hyper.hyper_mega_mhc(h, phi_all, bp, bo, br, alpha, nw, sublayer_out=sub, signs_in=signs, padded_in=d)
    ref_mhc = hyper.hyper_mega_mhc_ref(h, sub, phi_all, bp, bo, br, alpha, None, nw, signs_in=signs, padded_in=d)
    assert (cu_mhc[0] - ref_mhc[0]).abs().max().item() < 5e-5
    assert (cu_mhc[1] - ref_mhc[1]).abs().max().item() < 5e-5

    # 4. Inkling Block Attn Res + 4x rank-64 non-FMA controllers
    hist = torch.randn((m, 6, d), device=dev) * 0.4
    q_proj = torch.randn((d,), device=dev) * 0.1
    m_in = torch.randn((m, 4, d), device=dev) * 0.4
    wfd = torch.randn((4, 64, 2 * d), device=dev) * 0.02
    wfu = torch.randn((4, 64, d), device=dev) * 0.02
    wgd = torch.randn((4, 64, 2 * d), device=dev) * 0.02
    wgu = torch.randn((4, 64, d), device=dev) * 0.02
    cu_ink = hyper.inkling_ctrl(
        m_in, wfd, wfu, wgd, wgu, depth_hist=hist, q_proj=q_proj,
        out_norm_weight=nw, signs_in=signs, padded_in=d,
    )
    ref_ink = hyper.inkling_ctrl_ref(
        None, m_in, wfd, wfu, wgd, wgu, depth_hist=hist, q_proj=q_proj,
        out_norm_weight=nw, signs_in=signs, padded_in=d,
    )
    assert (cu_ink[0] - ref_ink[0]).abs().max().item() < 5e-5
    assert (cu_ink[1] - ref_ink[1]).abs().max().item() < 5e-5
