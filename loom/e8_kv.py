"""8D E8 nested-lattice KV cache quantization (E8 / q*E8 with SO(4) + FWHT rotation).

Combines orthogonal Walsh-Hadamard + block-diagonal SO(4) outlier spreading with
8-dimensional E8 nested-lattice vector quantization (Conway & Sloane nearest-point
decoder + per-block quantized radial scale selector). Supports CPU and GPU-resident
storage without host-device round-trips during decode attention.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import cuda_ext
from ._bridge import get_lib, get_max_gpu_ops, np_ptr
from .kv_cache import _next_pow2, random_so4_quaternions

_E8_HADAMARD_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def _get_e8_hadamard(dim: int, device: torch.device) -> torch.Tensor:
    key = (dim, str(device))
    mat = _E8_HADAMARD_CACHE.get(key)
    if mat is None:
        h = torch.tensor([[1.0]], dtype=torch.float32)
        while h.shape[0] < dim:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        mat = (h * (1.0 / math.sqrt(float(dim)))).to(device=device).contiguous()
        _E8_HADAMARD_CACHE[key] = mat
    return mat


# Lower-triangular E8 lattice generator matrix (rows are basis vectors, det(G) = 1).
_E8_G_CPU = torch.tensor(
    [
        [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0],
        [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
    ],
    dtype=torch.float32,
)
_E8_G_INV_CPU = torch.linalg.inv(_E8_G_CPU.to(torch.float64)).to(torch.float32)


@dataclass(frozen=True, slots=True)
class E8RateConfig:
    """Rate configuration for E8 / q*E8 nested-lattice quantization."""

    name: str
    q: int
    bits_per_block: int  # packed bits per 8 coordinates (coset + beta index)
    betas: tuple[float, ...]

    @property
    def bpw(self) -> float:
        return self.bits_per_block / 8.0


# Zero-overload radial scale codebooks tuned on unit-variance i.i.d. Gaussian N(0, I_8).
# Measured Gaussian rate-distortion gap R - R* (lower is better):
#   e8_2b   (q=4,  16b/8v = 2.000 bpw): MSE=0.1052, SQNR= 9.78 dB, R-R*=0.376
#   e8_2p4b (q=4,  19b/8v = 2.375 bpw): MSE=0.0706, SQNR=11.51 dB, R-R*=0.463
#   e8_3b   (q=6,  24b/8v = 3.000 bpw): MSE=0.0289, SQNR=15.39 dB, R-R*=0.403 raw / 0.443 packed
#   e8_3p4b (q=8,  27b/8v = 3.375 bpw): MSE=0.0157, SQNR=18.05 dB, R-R*=0.376
#   e8_4b   (q=12, 32b/8v = 4.000 bpw): MSE=0.0069, SQNR=21.63 dB, R-R*=0.367 raw / 0.407 packed
E8_RATE_CONFIGS: dict[str, E8RateConfig] = {
    "2.0": E8RateConfig(
        name="2.0",
        q=4,
        bits_per_block=16,
        betas=(1.04318,),
    ),
    "2.375": E8RateConfig(
        name="2.375",
        q=4,
        bits_per_block=19,
        betas=(0.63104, 0.77252, 0.90768, 1.03686, 1.17752, 1.33884, 1.58904, 2.01790),
    ),
    "3.0": E8RateConfig(
        name="3.0",
        q=6,
        bits_per_block=24,
        betas=(0.37712, 0.46839, 0.58680, 0.71820, 0.85883, 1.00673, 1.16071, 1.31993),
    ),
    "3.375": E8RateConfig(
        name="3.375",
        q=8,
        bits_per_block=27,
        betas=(0.30052, 0.36726, 0.45384, 0.54993, 0.65276, 0.76092, 0.87352, 0.98995),
    ),
    "4.0": E8RateConfig(
        name="4.0",
        q=12,
        bits_per_block=32,
        betas=(0.20035, 0.24484, 0.30256, 0.36662, 0.43518, 0.50728, 0.58235, 0.65997),
    ),
}


def _e8_bytes_per_vec(n_blocks: int, bits_per_block: int) -> int:
    """Return packed byte stride per rotated vector for the given E8 rate layout."""
    if bits_per_block == 16:
        return n_blocks * 2
    if bits_per_block == 19:
        n_beta_groups = (n_blocks + 7) // 8
        return n_blocks * 2 + n_beta_groups * 3
    if bits_per_block == 24:
        return n_blocks * 3
    if bits_per_block == 27:
        n_beta_groups = (n_blocks + 7) // 8
        return n_blocks * 3 + n_beta_groups * 3
    if bits_per_block == 32:
        return n_blocks * 4
    raise ValueError(f"unsupported bits_per_block={bits_per_block}")


def quantize_d8(x: torch.Tensor) -> torch.Tensor:
    """Exact nearest-point decoder for the D8 checkerboard lattice (even integer sum)."""
    z = torch.round(x)
    odd = (z.to(torch.int64).sum(dim=-1) & 1) != 0
    if bool(odd.any()):
        diff = x - z
        idx = diff.abs().argmax(dim=-1, keepdim=True)
        d_sel = diff.gather(-1, idx)
        step = torch.where(d_sel >= 0.0, torch.ones_like(d_sel), -torch.ones_like(d_sel))
        step = torch.where(odd.unsqueeze(-1), step, torch.zeros_like(step))
        z = z.scatter_add(-1, idx, step)
    return z


def quantize_e8(x: torch.Tensor) -> torch.Tensor:
    """Exact Conway & Sloane nearest-point decoder for E8 = D8 U (D8 + 1/2)."""
    p0 = quantize_d8(x)
    p1 = quantize_d8(x - 0.5) + 0.5
    d0 = ((x - p0) ** 2).sum(dim=-1, keepdim=True)
    d1 = ((x - p1) ** 2).sum(dim=-1, keepdim=True)
    return torch.where(d0 <= d1, p0, p1)


def _d8_coset_residual(u: torch.Tensor, q: int) -> torch.Tensor:
    """Exact residual u - q * Q_D8(u / q) using exact half-integer diffs (zero FP32 rounding drift)."""
    q_f = float(q)
    z = torch.round(u / q_f)
    odd = (z.to(torch.int64).sum(dim=-1) & 1) != 0
    if bool(odd.any()):
        diff = u - q_f * z
        idx = diff.abs().argmax(dim=-1, keepdim=True)
        d_sel = diff.gather(-1, idx)
        step = torch.where(d_sel >= 0.0, torch.ones_like(d_sel), -torch.ones_like(d_sel))
        step = torch.where(odd.unsqueeze(-1), step, torch.zeros_like(step))
        z = z.scatter_add(-1, idx, step)
    return u - q_f * z


def _e8_coset_residual(w: torch.Tensor, q: int) -> torch.Tensor:
    """Exact E8/qE8 coset representative w - q * Q_E8(w / q) with exact quarter-integer distances."""
    r0 = _d8_coset_residual(w, q)
    r1 = _d8_coset_residual(w - 0.5 * float(q), q)
    d0 = (r0 * r0).sum(dim=-1, keepdim=True)
    d1 = (r1 * r1).sum(dim=-1, keepdim=True)
    return torch.where(d0 <= d1, r0, r1)


def _fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Normalized Walsh-Hadamard transform along the power-of-2 last dimension."""
    orig_shape = x.shape
    dim = orig_shape[-1]
    if x.device.type != "cpu" and dim <= 256:
        h_mat = _get_e8_hadamard(dim, x.device)
        return (x.reshape(-1, dim) @ h_mat).reshape(orig_shape)
    y = x.reshape(-1, dim)
    h = 1
    while h < dim:
        y = y.reshape(-1, dim // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, dim)
        h <<= 1
    return (y * (1.0 / math.sqrt(float(dim)))).reshape(orig_shape)


def _apply_so4(x: torch.Tensor, quats: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Apply block-diagonal SO(4) quaternion sandwich q_L * v * conj(q_R) on [..., H, S, D]."""
    b_sz, n_h, seq_len, dim = x.shape
    n_blocks = dim // 4
    q_view = quats.reshape(1, n_h, 1, n_blocks, 8)
    l0, l1, l2, l3 = q_view[..., 0], q_view[..., 1], q_view[..., 2], q_view[..., 3]
    r0, r1, r2, r3 = q_view[..., 4], q_view[..., 5], q_view[..., 6], q_view[..., 7]
    if inverse:
        l1, l2, l3 = -l1, -l2, -l3
    else:
        r1, r2, r3 = -r1, -r2, -r3

    v = x.reshape(b_sz, n_h, seq_len, n_blocks, 4)
    v0, v1, v2, v3 = v[..., 0], v[..., 1], v[..., 2], v[..., 3]

    t0 = l0 * v0 - l1 * v1 - l2 * v2 - l3 * v3
    t1 = l0 * v1 + l1 * v0 + l2 * v3 - l3 * v2
    t2 = l0 * v2 - l1 * v3 + l2 * v0 + l3 * v1
    t3 = l0 * v3 + l1 * v2 - l2 * v1 + l3 * v0

    o0 = t0 * r0 - t1 * r1 - t2 * r2 - t3 * r3
    o1 = t0 * r1 + t1 * r0 + t2 * r3 - t3 * r2
    o2 = t0 * r2 - t1 * r3 + t2 * r0 + t3 * r1
    o3 = t0 * r3 + t1 * r2 - t2 * r1 + t3 * r0

    return torch.stack((o0, o1, o2, o3), dim=-1).reshape(b_sz, n_h, seq_len, dim)


def _rotate_forward(x: torch.Tensor, quats: torch.Tensor) -> torch.Tensor:
    return _apply_so4(_fwht_last_dim(x), quats, inverse=False)


def _rotate_inverse(x: torch.Tensor, quats: torch.Tensor) -> torch.Tensor:
    return _fwht_last_dim(_apply_so4(x, quats, inverse=True))


def _rotate_forward_fast(x: torch.Tensor, quats: torch.Tensor) -> torch.Tensor:
    if (
        x.device.type == "cuda"
        and x.shape[-1] in (64, 128, 256)
        and cuda_ext.is_available()
        and hasattr(cuda_ext, "e8_rotate")
    ):
        return cuda_ext.e8_rotate(x, quats, inverse=False)
    return _rotate_forward(x, quats)


def _rotate_inverse_fast(x: torch.Tensor, quats: torch.Tensor) -> torch.Tensor:
    if (
        x.device.type == "cuda"
        and x.shape[-1] in (64, 128, 256)
        and cuda_ext.is_available()
        and hasattr(cuda_ext, "e8_rotate")
    ):
        return cuda_ext.e8_rotate(x, quats, inverse=True)
    return _rotate_inverse(x, quats)


def fit_nova_key_preconditioner(
    q_samples: torch.Tensor,
    k_samples: torch.Tensor | None = None,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Fit NOVA-KV closed-form per-head key preconditioner R_K = M_q^{1/2} E.

    Minimizes expected attention-logit quantization MSE tr(R_K^T M_k R_K) * tr(R_K^{-1} M_q R_K^{-T})
    under isotropic E8 lattice quantization while preserving inner products identically via
    k' = k @ R_K and q' = q @ inv(R_K).T.

    Args:
        q_samples: Calibration queries of shape [N, D], [N, H_q, D], or [B, S, H_q, D].
        k_samples: Optional calibration keys of shape [N, D], [N, H_kv, D], or [B, S, H_kv, D].
            When H_q is a multiple of H_kv (GQA), grouped query heads are pooled per KV head.
            If omitted, assumes isotropic key covariance M_k = I_D.
        eps: Positive ridge regularization fraction for numerical stability.

    Returns:
        Invertible per-head preconditioner R_K of shape [H_kv, D, D] (float32).
    """
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")

    def _to_nhd(t: torch.Tensor, name: str) -> torch.Tensor:
        if t.ndim == 2:
            return t.unsqueeze(1)
        if t.ndim == 3:
            return t
        if t.ndim == 4:
            return t.reshape(t.shape[0] * t.shape[1], t.shape[2], t.shape[3])
        raise ValueError(f"{name} must be 2D, 3D, or 4D, got shape {tuple(t.shape)}")

    q_nhd = _to_nhd(q_samples.detach(), "q_samples")
    n_q_samp, n_q_heads, head_dim = q_nhd.shape
    if n_q_samp < 1 or head_dim < 1:
        raise ValueError(f"q_samples must be non-empty, got shape {tuple(q_samples.shape)}")

    if k_samples is not None:
        k_nhd = _to_nhd(k_samples.detach(), "k_samples")
        n_k_samp, n_kv_heads, k_dim = k_nhd.shape
        if n_k_samp < 1 or k_dim != head_dim:
            raise ValueError(
                f"k_samples head_dim={k_dim} does not match q_samples head_dim={head_dim}"
            )
        if n_q_heads % n_kv_heads != 0:
            raise ValueError(
                f"n_q_heads={n_q_heads} must be divisible by n_kv_heads={n_kv_heads}"
            )
        gqa = n_q_heads // n_kv_heads
        if gqa > 1:
            q_nhd = (
                q_nhd.reshape(n_q_samp, n_kv_heads, gqa, head_dim)
                .permute(0, 2, 1, 3)
                .reshape(n_q_samp * gqa, n_kv_heads, head_dim)
            )
    else:
        k_nhd = None
        n_kv_heads = n_q_heads

    eye = torch.eye(head_dim, dtype=torch.float64)
    target_norm = math.sqrt(float(head_dim))
    mats: list[torch.Tensor] = []

    for h in range(n_kv_heads):
        qh = q_nhd[:, h, :].to(device="cpu", dtype=torch.float64)
        mq = (qh.T @ qh) / float(qh.shape[0])
        mq = 0.5 * (mq + mq.T)
        tr_q = float(torch.trace(mq).item())
        mq_reg = mq + (eps * (tr_q / float(head_dim) + 1e-8)) * eye
        evals_q, evecs_q = torch.linalg.eigh(mq_reg)
        evals_q = evals_q.clamp_min(eps * 1e-4)
        mq_half = (evecs_q * evals_q.sqrt()) @ evecs_q.T

        if k_nhd is not None:
            kh = k_nhd[:, h, :].to(device="cpu", dtype=torch.float64)
            mk = (kh.T @ kh) / float(kh.shape[0])
            mk = 0.5 * (mk + mk.T)
            tr_k = float(torch.trace(mk).item())
            mk_reg = mk + (eps * (tr_k / float(head_dim) + 1e-8)) * eye
        else:
            mk_reg = eye

        s_mat = mq_half @ mk_reg @ mq_half
        s_mat = 0.5 * (s_mat + s_mat.T)
        evals_s, evecs_s = torch.linalg.eigh(s_mat)
        evals_s = evals_s.clamp_min(eps * 1e-4)
        e_mat = (evecs_s * evals_s.pow(-0.25)) @ evecs_s.T
        r_k = mq_half @ e_mat
        frob = float(torch.linalg.norm(r_k).item())
        if frob > 1e-12:
            r_k = r_k * (target_norm / frob)
        mats.append(r_k.to(dtype=torch.float32))

    return torch.stack(mats, dim=0).to(device=q_samples.device).contiguous()


def _encode_e8_blocks(
    x_blocks: torch.Tensor,
    cfg: E8RateConfig,
    g_mat: torch.Tensor,
    g_inv: torch.Tensor,
    betas_t: torch.Tensor,
    chunk_blocks: int = 32768,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode normalized [..., 8] blocks into (coset_idx int32, beta_idx uint8)."""
    q = cfg.q
    flat = x_blocks.reshape(-1, 8).to(torch.float32)
    n = flat.shape[0]
    dev = flat.device

    n_betas = betas_t.shape[0]
    inv_betas = (1.0 / betas_t).view(1, n_betas, 1)
    betas_view = betas_t.view(1, n_betas, 1)
    q_f = float(q)
    inv_q = 1.0 / q_f
    q_pows = torch.tensor([q**i for i in range(8)], dtype=torch.int64, device=dev)
    b_max_idx = int(torch.argmax(betas_t).item())
    b_max = betas_t[b_max_idx]
    inv_b_max = 1.0 / b_max

    if n == 0:
        out_shape = x_blocks.shape[:-1]
        return (
            torch.empty(out_shape, dtype=torch.int32, device=dev),
            torch.empty(out_shape, dtype=torch.uint8, device=dev),
        )

    code_out = torch.empty((n,), dtype=torch.int32, device=dev)
    beta_out = torch.empty((n,), dtype=torch.uint8, device=dev)

    for s0 in range(0, n, chunk_blocks):
        s1 = min(n, s0 + chunk_blocks)
        sub = flat[s0:s1]  # [M, 8]
        m = sub.shape[0]
        scaled = sub.unsqueeze(1) * inv_betas  # [M, B, 8]
        v = quantize_e8(scaled)
        c_mod = torch.remainder(torch.round(v @ g_inv).to(torch.int64), q)
        w = c_mod.to(torch.float32) @ g_mat
        v_hat = _e8_coset_residual(w, q)
        mse = ((sub.unsqueeze(1) - v_hat * betas_view) ** 2).mean(dim=-1)  # [M, B]
        best_mse, best_bi = mse.min(dim=1)  # [M], ties break to lowest index
        row_idx = torch.arange(m, device=dev)
        best_c = c_mod[row_idx, best_bi]  # [M, 8]

        # Radial overload clamping: when all beta scales wrap modulo q*E8, shrink radially
        # against the widest scale into V(q*E8) instead of wrapping to the opposite face.
        ov_all = ((v - v_hat).abs().amax(dim=-1) > 1e-4).all(dim=1)
        if bool(ov_all.any()):
            ov_idx = torch.nonzero(ov_all, as_tuple=False).squeeze(-1)
            sub_ov = sub[ov_idx]
            sc_ov = sub_ov * inv_b_max
            lo = torch.zeros((sub_ov.shape[0], 1), dtype=torch.float32, device=dev)
            hi = torch.ones((sub_ov.shape[0], 1), dtype=torch.float32, device=dev)
            ov_best_mse = best_mse[ov_idx].clone()
            ov_best_c = best_c[ov_idx].clone()
            ov_best_bi = best_bi[ov_idx].clone()
            b_max_fill = torch.full_like(ov_best_bi, b_max_idx)
            for _ in range(8):
                mid = 0.5 * (lo + hi)
                vm = quantize_e8(sc_ov * mid)
                cm = torch.remainder(torch.round(vm @ g_inv).to(torch.int64), q)
                wm = cm.to(torch.float32) @ g_mat
                vhm = _e8_coset_residual(wm, q)
                ok = (vm - vhm).abs().amax(dim=-1) < 1e-4
                m_cand = ((sub_ov - vhm * b_max) ** 2).mean(dim=-1)
                better = ok & (m_cand < ov_best_mse)
                ov_best_mse = torch.where(better, m_cand, ov_best_mse)
                ov_best_c = torch.where(better.unsqueeze(-1), cm, ov_best_c)
                ov_best_bi = torch.where(better, b_max_fill, ov_best_bi)
                lo = torch.where(ok.unsqueeze(-1), mid, lo)
                hi = torch.where(ok.unsqueeze(-1), hi, mid)
            best_c = best_c.clone()
            best_bi = best_bi.clone()
            best_c[ov_idx] = ov_best_c
            best_bi[ov_idx] = ov_best_bi

        code_out[s0:s1] = (best_c * q_pows).sum(dim=-1).to(torch.int32)
        beta_out[s0:s1] = best_bi.to(torch.uint8)

    out_shape = x_blocks.shape[:-1]
    return code_out.reshape(out_shape), beta_out.reshape(out_shape)


def _decode_e8_blocks(
    codes: torch.Tensor,
    beta_idx: torch.Tensor,
    cfg: E8RateConfig,
    g_mat: torch.Tensor,
    betas_t: torch.Tensor,
) -> torch.Tensor:
    """Decode (coset_idx, beta_idx) back into [..., 8] FP32 vectors."""
    q = cfg.q
    flat_c = codes.reshape(-1).to(torch.int64)
    flat_b = beta_idx.reshape(-1).to(torch.long)

    digits = []
    rem = flat_c
    for _ in range(8):
        digits.append(torch.remainder(rem, q))
        rem = torch.div(rem, q, rounding_mode="floor")
    c_mod = torch.stack(digits, dim=-1).to(torch.float32)

    w = c_mod @ g_mat
    v_hat = _e8_coset_residual(w, q)
    scales = betas_t[flat_b].unsqueeze(-1)
    return (v_hat * scales).reshape(*codes.shape, 8)


def _pack_e8_payload(codes: torch.Tensor, beta_idx: torch.Tensor, cfg: E8RateConfig) -> torch.Tensor:
    """Bit-pack (codes, beta_idx) into minimal uint8 storage matching cfg.bits_per_block."""
    shape = codes.shape
    c = codes.reshape(-1).to(torch.int64)
    b = beta_idx.reshape(-1).to(torch.int64)
    if cfg.bits_per_block == 16:
        # 16-bit coset index (q=4, 4^8 = 65536) with fixed scalar beta = 2 bytes/block.
        b0 = (c & 0xFF).to(torch.uint8)
        b1 = ((c >> 8) & 0xFF).to(torch.uint8)
        return torch.stack((b0, b1), dim=-1).reshape(*shape[:-1], shape[-1] * 2).contiguous()
    if cfg.bits_per_block == 19:
        # 16-bit coset index (2 bytes/block) + 3-bit beta packed across groups of 8 blocks (3 bytes/8 blocks).
        n_blocks = shape[-1]
        c_bytes = torch.stack(
            (
                (c & 0xFF).to(torch.uint8),
                ((c >> 8) & 0xFF).to(torch.uint8),
            ),
            dim=-1,
        ).reshape(*shape[:-1], n_blocks * 2)
        b_grid = b.reshape(*shape[:-1], n_blocks)
        pad_g = (8 - (n_blocks % 8)) % 8
        if pad_g:
            b_grid = F.pad(b_grid, (0, pad_g))
        b_grp = b_grid.reshape(*shape[:-1], -1, 8)
        shifts = torch.arange(8, dtype=torch.int64, device=c.device) * 3
        b24 = ((b_grp & 0x7) << shifts).sum(dim=-1)
        b_bytes = torch.stack(
            (
                (b24 & 0xFF).to(torch.uint8),
                ((b24 >> 8) & 0xFF).to(torch.uint8),
                ((b24 >> 16) & 0xFF).to(torch.uint8),
            ),
            dim=-1,
        ).reshape(*shape[:-1], -1)
        return torch.cat((c_bytes, b_bytes), dim=-1).contiguous()
    if cfg.bits_per_block == 24:
        # 21-bit coset index + 3-bit beta index = 3 bytes/block.
        word = (c & 0x1FFFFF) | ((b & 0x7) << 21)
        b0 = (word & 0xFF).to(torch.uint8)
        b1 = ((word >> 8) & 0xFF).to(torch.uint8)
        b2 = ((word >> 16) & 0xFF).to(torch.uint8)
        return torch.stack((b0, b1, b2), dim=-1).reshape(*shape[:-1], shape[-1] * 3)
    if cfg.bits_per_block == 32:
        # 29-bit coset index + 3-bit beta index = 4 bytes/block.
        word = (c & 0x1FFFFFFF) | ((b & 0x7) << 29)
        b0 = (word & 0xFF).to(torch.uint8)
        b1 = ((word >> 8) & 0xFF).to(torch.uint8)
        b2 = ((word >> 16) & 0xFF).to(torch.uint8)
        b3 = ((word >> 24) & 0xFF).to(torch.uint8)
        return torch.stack((b0, b1, b2, b3), dim=-1).reshape(*shape[:-1], shape[-1] * 4)
    if cfg.bits_per_block == 27:
        # 24-bit coset index (3 bytes/block) + 3-bit beta packed across groups of 8 blocks (3 bytes per 8 blocks).
        n_blocks = shape[-1]
        c_bytes = torch.stack(
            (
                (c & 0xFF).to(torch.uint8),
                ((c >> 8) & 0xFF).to(torch.uint8),
                ((c >> 16) & 0xFF).to(torch.uint8),
            ),
            dim=-1,
        ).reshape(*shape[:-1], n_blocks * 3)
        b_grid = b.reshape(*shape[:-1], n_blocks)
        pad_g = (8 - (n_blocks % 8)) % 8
        if pad_g:
            b_grid = F.pad(b_grid, (0, pad_g))
        b_grp = b_grid.reshape(*shape[:-1], -1, 8)
        shifts = torch.arange(8, dtype=torch.int64, device=c.device) * 3
        b24 = ((b_grp & 0x7) << shifts).sum(dim=-1)
        b_bytes = torch.stack(
            (
                (b24 & 0xFF).to(torch.uint8),
                ((b24 >> 8) & 0xFF).to(torch.uint8),
                ((b24 >> 16) & 0xFF).to(torch.uint8),
            ),
            dim=-1,
        ).reshape(*shape[:-1], -1)
        return torch.cat((c_bytes, b_bytes), dim=-1)
    raise ValueError(f"unsupported bits_per_block={cfg.bits_per_block}")


def _unpack_e8_payload(
    packed: torch.Tensor, n_blocks: int, cfg: E8RateConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack uint8 storage back to (codes int32, beta_idx uint8) of shape [..., n_blocks]."""
    prefix = packed.shape[:-1]
    if cfg.bits_per_block == 16:
        p = packed.reshape(*prefix, n_blocks, 2).to(torch.int64)
        codes = (p[..., 0] | (p[..., 1] << 8)).to(torch.int32)
        beta_idx = torch.zeros((*prefix, n_blocks), dtype=torch.uint8, device=packed.device)
        return codes, beta_idx
    if cfg.bits_per_block == 19:
        c_bytes = packed[..., : n_blocks * 2].reshape(*prefix, n_blocks, 2).to(torch.int64)
        codes = (c_bytes[..., 0] | (c_bytes[..., 1] << 8)).to(torch.int32)
        b_raw = packed[..., n_blocks * 2 :].reshape(*prefix, -1, 3).to(torch.int64)
        b24 = b_raw[..., 0] | (b_raw[..., 1] << 8) | (b_raw[..., 2] << 16)
        shifts = torch.arange(8, dtype=torch.int64, device=packed.device) * 3
        b_full = ((b24.unsqueeze(-1) >> shifts) & 0x7).reshape(*prefix, -1)
        return codes, b_full[..., :n_blocks].to(torch.uint8)
    if cfg.bits_per_block == 24:
        p = packed.reshape(*prefix, n_blocks, 3).to(torch.int64)
        word = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16)
        return (word & 0x1FFFFF).to(torch.int32), ((word >> 21) & 0x7).to(torch.uint8)
    if cfg.bits_per_block == 32:
        p = packed.reshape(*prefix, n_blocks, 4).to(torch.int64)
        word = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16) | (p[..., 3] << 24)
        return (word & 0x1FFFFFFF).to(torch.int32), ((word >> 29) & 0x7).to(torch.uint8)
    if cfg.bits_per_block == 27:
        c_bytes = packed[..., : n_blocks * 3].reshape(*prefix, n_blocks, 3).to(torch.int64)
        codes = (c_bytes[..., 0] | (c_bytes[..., 1] << 8) | (c_bytes[..., 2] << 16)).to(torch.int32)
        b_raw = packed[..., n_blocks * 3 :].reshape(*prefix, -1, 3).to(torch.int64)
        b24 = b_raw[..., 0] | (b_raw[..., 1] << 8) | (b_raw[..., 2] << 16)
        shifts = torch.arange(8, dtype=torch.int64, device=packed.device) * 3
        b_full = ((b24.unsqueeze(-1) >> shifts) & 0x7).reshape(*prefix, -1)
        return codes, b_full[..., :n_blocks].to(torch.uint8)
    raise ValueError(f"unsupported bits_per_block={cfg.bits_per_block}")


class E8LatticeKVCache:
    """8D E8 nested-lattice KV cache with FWHT + SO(4) rotation and GPU-resident decode.

    Accepts `[batch, seq_add, n_kv_heads, head_dim]` or `[seq_add, n_kv_heads, head_dim]`
    in `append`, stores bit-packed E8 cosets + FP16 per-token-head RMS scales directly on
    `device`, and computes attention in compressed rotated space (or reconstructs K/V for
    HF attention layers).

    Supports asymmetric K/V bitrates (`rate_k`, `rate_v`), softmax-invariant K-mean
    centering (`center_k` / `set_k_mean`), unquantized FP16 attention sinks (`n_sink`)
    and rolling recent window (`n_recent`) merged via exact online softmax, and optional
    NOVA-KV non-orthogonal attention-preserving key preconditioning (`key_precond`).
    """

    def __init__(
        self,
        n_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        batch_size: int = 1,
        rate: str = "3.375",
        device: str | torch.device = "cpu",
        seed: int = 0,
        rate_k: str | None = None,
        rate_v: str | None = None,
        center_k: bool = False,
        n_sink: int = 0,
        n_recent: int = 0,
        key_precond: torch.Tensor | None = None,
    ) -> None:
        eff_rate_k = rate if rate_k is None else rate_k
        eff_rate_v = rate if rate_v is None else rate_v
        if eff_rate_k not in E8_RATE_CONFIGS:
            raise ValueError(
                f"unknown E8 rate_k {eff_rate_k!r}; choose from {sorted(E8_RATE_CONFIGS)}"
            )
        if eff_rate_v not in E8_RATE_CONFIGS:
            raise ValueError(
                f"unknown E8 rate_v {eff_rate_v!r}; choose from {sorted(E8_RATE_CONFIGS)}"
            )
        if head_dim < 1:
            raise ValueError(f"head_dim must be positive, got {head_dim}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if n_sink < 0:
            raise ValueError(f"n_sink must be non-negative, got {n_sink}")
        if n_recent < 0:
            raise ValueError(f"n_recent must be non-negative, got {n_recent}")

        self.cfg_k = E8_RATE_CONFIGS[eff_rate_k]
        self.cfg_v = E8_RATE_CONFIGS[eff_rate_v]
        self.cfg = self.cfg_k
        self.rate_k = eff_rate_k
        self.rate_v = eff_rate_v
        self.rate = eff_rate_k if eff_rate_k == eff_rate_v else f"{eff_rate_k}/{eff_rate_v}"
        self.batch_size = batch_size
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.padded_dim = _next_pow2(head_dim)
        self.n_blocks = self.padded_dim // 8
        self.max_seq_len = max_seq_len
        self.device = torch.device(device)
        self.seq_len = 0

        self.center_k = bool(center_k)
        self.k_mean: torch.Tensor | None = None
        self.n_sink = int(n_sink)
        self.n_recent = int(n_recent)
        self._sink_len = 0
        self._comp_len = 0
        self._recent_len = 0
        self._recent_head = 0

        self.bytes_per_vec_k = _e8_bytes_per_vec(self.n_blocks, self.cfg_k.bits_per_block)
        self.bytes_per_vec_v = _e8_bytes_per_vec(self.n_blocks, self.cfg_v.bits_per_block)
        self.bytes_per_vec = self.bytes_per_vec_k

        self.g_mat = _E8_G_CPU.to(self.device)
        self.g_inv = _E8_G_INV_CPU.to(self.device)
        self.betas_k = torch.tensor(self.cfg_k.betas, dtype=torch.float32, device=self.device)
        if self.cfg_v == self.cfg_k:
            self.betas_v = self.betas_k
        else:
            self.betas_v = torch.tensor(self.cfg_v.betas, dtype=torch.float32, device=self.device)
        self.betas_t = self.betas_k

        self.quats_k = torch.from_numpy(
            random_so4_quaternions(n_kv_heads, self.padded_dim, seed=seed)
        ).to(self.device)
        self.quats_v = torch.from_numpy(
            random_so4_quaternions(n_kv_heads, self.padded_dim, seed=seed + 1009)
        ).to(self.device)

        self.key_precond: torch.Tensor | None = None
        self.key_precond_inv: torch.Tensor | None = None
        self.key_precond_inv_t: torch.Tensor | None = None
        if key_precond is not None:
            self.set_key_preconditioner(key_precond)

        self.max_comp_len = max(0, max_seq_len - self.n_sink - self.n_recent)
        self.k_packed = torch.zeros(
            (batch_size, n_kv_heads, self.max_comp_len, self.bytes_per_vec_k),
            dtype=torch.uint8,
            device=self.device,
        )
        self.k_rms = torch.zeros(
            (batch_size, n_kv_heads, self.max_comp_len), dtype=torch.float16, device=self.device
        )
        self.v_packed = torch.zeros(
            (batch_size, n_kv_heads, self.max_comp_len, self.bytes_per_vec_v),
            dtype=torch.uint8,
            device=self.device,
        )
        self.v_rms = torch.zeros(
            (batch_size, n_kv_heads, self.max_comp_len), dtype=torch.float16, device=self.device
        )

        self.k_sink: torch.Tensor | None = None
        self.v_sink: torch.Tensor | None = None
        if self.n_sink > 0:
            self.k_sink = torch.zeros(
                (batch_size, n_kv_heads, self.n_sink, head_dim),
                dtype=torch.float16,
                device=self.device,
            )
            self.v_sink = torch.zeros(
                (batch_size, n_kv_heads, self.n_sink, head_dim),
                dtype=torch.float16,
                device=self.device,
            )

        self.k_recent: torch.Tensor | None = None
        self.v_recent: torch.Tensor | None = None
        if self.n_recent > 0:
            self.k_recent = torch.zeros(
                (batch_size, n_kv_heads, self.n_recent, head_dim),
                dtype=torch.float16,
                device=self.device,
            )
            self.v_recent = torch.zeros(
                (batch_size, n_kv_heads, self.n_recent, head_dim),
                dtype=torch.float16,
                device=self.device,
            )

    def set_k_mean(self, k_mean: torch.Tensor | None) -> None:
        """Set or clear per-head K mean [1, H_kv, 1, D] for softmax-invariant centering."""
        if k_mean is None:
            self.k_mean = None
            return
        t = k_mean.detach().to(device=self.device, dtype=torch.float32)
        if t.ndim == 2 and t.shape == (self.n_kv_heads, self.head_dim):
            t = t.reshape(1, self.n_kv_heads, 1, self.head_dim)
        elif t.ndim == 3 and t.shape == (1, self.n_kv_heads, self.head_dim):
            t = t.reshape(1, self.n_kv_heads, 1, self.head_dim)
        elif t.ndim == 4 and t.shape in (
            (1, self.n_kv_heads, 1, self.head_dim),
            (self.batch_size, self.n_kv_heads, 1, self.head_dim),
        ):
            pass
        else:
            raise ValueError(
                f"k_mean must have shape ({self.n_kv_heads}, {self.head_dim}) or "
                f"(1, {self.n_kv_heads}, 1, {self.head_dim}), got {tuple(k_mean.shape)}"
            )
        self.k_mean = t.contiguous()

    def set_key_preconditioner(self, key_precond: torch.Tensor | None) -> None:
        """Set or clear per-head [H_kv, D, D] NOVA-KV key preconditioner R_K."""
        if key_precond is None:
            self.key_precond = None
            self.key_precond_inv = None
            self.key_precond_inv_t = None
            return
        t = key_precond.detach()
        if t.ndim == 2 and t.shape == (self.head_dim, self.head_dim):
            t = t.unsqueeze(0).expand(self.n_kv_heads, self.head_dim, self.head_dim).clone()
        elif t.ndim != 3 or t.shape != (self.n_kv_heads, self.head_dim, self.head_dim):
            raise ValueError(
                f"key_precond must have shape ({self.n_kv_heads}, {self.head_dim}, {self.head_dim}) "
                f"or ({self.head_dim}, {self.head_dim}), got {tuple(key_precond.shape)}"
            )
        r_inv = torch.linalg.inv(t.to(device="cpu", dtype=torch.float64)).to(
            device=self.device, dtype=torch.float32
        )
        self.key_precond = t.to(device=self.device, dtype=torch.float32).contiguous()
        self.key_precond_inv = r_inv.contiguous()
        self.key_precond_inv_t = r_inv.transpose(-1, -2).contiguous()

    def _active_comp_len(self) -> int:
        if self.n_sink == 0 and self.n_recent == 0:
            return self.seq_len
        return self._comp_len

    def _pad_last_dim(self, x: torch.Tensor) -> torch.Tensor:
        if self.padded_dim == self.head_dim:
            return x
        return F.pad(x, (0, self.padded_dim - self.head_dim))

    def _apply_k_precond(self, k_bhsd: torch.Tensor) -> torch.Tensor:
        if self.key_precond is None:
            return k_bhsd
        return torch.einsum("bhsd,hde->bhse", k_bhsd, self.key_precond)

    def _apply_k_precond_inv(self, k_bhsd: torch.Tensor) -> torch.Tensor:
        if self.key_precond_inv is None:
            return k_bhsd
        return torch.einsum("bhsd,hde->bhse", k_bhsd, self.key_precond_inv)

    def _apply_q_precond(self, q_bhgd: torch.Tensor) -> torch.Tensor:
        if self.key_precond_inv_t is None:
            return q_bhgd
        return torch.einsum("bhgd,hde->bhge", q_bhgd, self.key_precond_inv_t)

    def _pack_side(
        self,
        x_bhsd: torch.Tensor,
        quats: torch.Tensor,
        cfg: E8RateConfig | None = None,
        betas_t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        use_cfg = self.cfg_k if cfg is None else cfg
        use_betas = self.betas_k if betas_t is None else betas_t
        x_pad = self._pad_last_dim(x_bhsd.to(device=self.device, dtype=torch.float32))
        x_rot = _rotate_forward_fast(x_pad, quats)
        # Normalize to unit coordinate variance so the shared E8 beta table is exact.
        rms = torch.sqrt((x_rot * x_rot).mean(dim=-1).clamp_min(1e-12))
        x_unit = x_rot / rms.unsqueeze(-1)
        blocks = x_unit.reshape(x_rot.shape[0], x_rot.shape[1], x_rot.shape[2], self.n_blocks, 8)
        codes, beta_idx = _encode_e8_blocks(blocks, use_cfg, self.g_mat, self.g_inv, use_betas)
        packed = _pack_e8_payload(codes, beta_idx, use_cfg)
        return packed, rms.to(torch.float16)

    def _decode_side_rotated(
        self,
        packed: torch.Tensor,
        rms: torch.Tensor,
        cfg: E8RateConfig | None = None,
        betas_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        use_cfg = self.cfg_k if cfg is None else cfg
        use_betas = self.betas_k if betas_t is None else betas_t
        codes, beta_idx = _unpack_e8_payload(packed, self.n_blocks, use_cfg)
        x_unit = _decode_e8_blocks(codes, beta_idx, use_cfg, self.g_mat, use_betas)
        x_rot = x_unit.reshape(*packed.shape[:-1], self.padded_dim)
        return x_rot * rms.to(torch.float32).unsqueeze(-1)

    def _append_compressed(self, k_bhsd: torch.Tensor, v_bhsd: torch.Tensor) -> None:
        n_add = int(k_bhsd.shape[2])
        if n_add == 0:
            return
        pos = self._active_comp_len()
        k_f32 = k_bhsd.to(device=self.device, dtype=torch.float32)
        if self.center_k and self.k_mean is None:
            self.k_mean = k_f32.mean(dim=(0, 2), keepdim=True).contiguous()
        if self.k_mean is not None:
            k_f32 = k_f32 - self.k_mean
        k_f32 = self._apply_k_precond(k_f32)

        use_cuda_pack = (
            self.device.type == "cuda"
            and self.padded_dim <= 256
            and n_add <= 64
            and cuda_ext.is_available()
        )
        if use_cuda_pack and self.cfg_k.bits_per_block in (24, 27, 32):
            k_rot = _rotate_forward_fast(self._pad_last_dim(k_f32), self.quats_k)
            bk = self.betas_k if self.betas_k.numel() >= 8 else self.betas_k.repeat(8)[:8].contiguous()
            cuda_ext.e8_pack_token(
                k_rot, bk, self.k_packed, self.k_rms, pos, self.cfg_k.q, self.cfg_k.bits_per_block
            )
        else:
            kp, kr = self._pack_side(k_f32, self.quats_k, self.cfg_k, self.betas_k)
            self.k_packed[:, :, pos : pos + n_add, :] = kp
            self.k_rms[:, :, pos : pos + n_add] = kr

        if use_cuda_pack and self.cfg_v.bits_per_block in (24, 27, 32):
            v_f32 = v_bhsd.to(device=self.device, dtype=torch.float32)
            v_rot = _rotate_forward_fast(self._pad_last_dim(v_f32), self.quats_v)
            bv = self.betas_v if self.betas_v.numel() >= 8 else self.betas_v.repeat(8)[:8].contiguous()
            cuda_ext.e8_pack_token(
                v_rot, bv, self.v_packed, self.v_rms, pos, self.cfg_v.q, self.cfg_v.bits_per_block
            )
        else:
            vp, vr = self._pack_side(v_bhsd, self.quats_v, self.cfg_v, self.betas_v)
            self.v_packed[:, :, pos : pos + n_add, :] = vp
            self.v_rms[:, :, pos : pos + n_add] = vr

        self._comp_len = pos + n_add

    def _ring_push(self, k_bhsd: torch.Tensor, v_bhsd: torch.Tensor) -> None:
        n_add = int(k_bhsd.shape[2])
        if n_add == 0:
            return
        assert self.k_recent is not None and self.v_recent is not None
        cap = self.n_recent
        k_fp16 = k_bhsd.to(device=self.device, dtype=torch.float16)
        v_fp16 = v_bhsd.to(device=self.device, dtype=torch.float16)
        tail = (self._recent_head + self._recent_len) % cap
        first = min(n_add, cap - tail)
        self.k_recent[:, :, tail : tail + first, :] = k_fp16[:, :, :first, :]
        self.v_recent[:, :, tail : tail + first, :] = v_fp16[:, :, :first, :]
        if first < n_add:
            rem = n_add - first
            self.k_recent[:, :, :rem, :] = k_fp16[:, :, first:, :]
            self.v_recent[:, :, :rem, :] = v_fp16[:, :, first:, :]
        self._recent_len += n_add

    def _ring_pop_oldest(self, n_pop: int) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.k_recent is not None and self.v_recent is not None
        cap = self.n_recent
        head = self._recent_head
        end = head + n_pop
        if end <= cap:
            k_pop = self.k_recent[:, :, head:end, :].clone()
            v_pop = self.v_recent[:, :, head:end, :].clone()
        else:
            wrap = end - cap
            k_pop = torch.cat(
                (self.k_recent[:, :, head:cap, :], self.k_recent[:, :, :wrap, :]), dim=2
            )
            v_pop = torch.cat(
                (self.v_recent[:, :, head:cap, :], self.v_recent[:, :, :wrap, :]), dim=2
            )
        self._recent_head = (head + n_pop) % cap
        self._recent_len -= n_pop
        if self._recent_len == 0:
            self._recent_head = 0
        return k_pop, v_pop

    def _get_ordered_recent(self) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.k_recent is not None and self.v_recent is not None
        cap = self.n_recent
        head = self._recent_head
        length = self._recent_len
        end = head + length
        if end <= cap:
            return self.k_recent[:, :, head:end, :], self.v_recent[:, :, head:end, :]
        wrap = end - cap
        k_ord = torch.cat(
            (self.k_recent[:, :, head:cap, :], self.k_recent[:, :, :wrap, :]), dim=2
        )
        v_ord = torch.cat(
            (self.v_recent[:, :, head:cap, :], self.v_recent[:, :, :wrap, :]), dim=2
        )
        return k_ord, v_ord

    def append(self, k: torch.Tensor, v: torch.Tensor) -> None:
        if k.ndim == 3:
            if self.batch_size != 1:
                raise ValueError(
                    f"3D K/V requires batch_size=1, cache has batch_size={self.batch_size}"
                )
            k = k.unsqueeze(0)
            v = v.unsqueeze(0)
        b_sz, seq_add, n_h, dim = k.shape
        if b_sz != self.batch_size or n_h != self.n_kv_heads or dim != self.head_dim:
            raise ValueError(
                f"expected ({self.batch_size}, *, {self.n_kv_heads}, {self.head_dim}), "
                f"got {tuple(k.shape)}"
            )
        if self.seq_len + seq_add > self.max_seq_len:
            raise ValueError(
                f"KV cache overflow: {self.seq_len} + {seq_add} > max_seq_len={self.max_seq_len}"
            )
        if seq_add == 0:
            return

        k_bhsd = k.detach().permute(0, 2, 1, 3)
        v_bhsd = v.detach().permute(0, 2, 1, 3)

        # Calibrate per-head K mean once on first prefill (excluding FP16 sink tokens).
        if self.center_k and self.k_mean is None and self.seq_len == 0 and seq_add > self.n_sink:
            self.k_mean = (
                k_bhsd[:, :, self.n_sink :, :]
                .to(device=self.device, dtype=torch.float32)
                .mean(dim=(0, 2), keepdim=True)
                .contiguous()
            )

        if self.n_sink == 0 and self.n_recent == 0:
            self._append_compressed(k_bhsd, v_bhsd)
            self.seq_len += seq_add
            return

        offset = 0
        if self._sink_len < self.n_sink:
            assert self.k_sink is not None and self.v_sink is not None
            take_sink = min(seq_add, self.n_sink - self._sink_len)
            self.k_sink[:, :, self._sink_len : self._sink_len + take_sink, :] = k_bhsd[
                :, :, :take_sink, :
            ].to(device=self.device, dtype=torch.float16)
            self.v_sink[:, :, self._sink_len : self._sink_len + take_sink, :] = v_bhsd[
                :, :, :take_sink, :
            ].to(device=self.device, dtype=torch.float16)
            self._sink_len += take_sink
            offset = take_sink

        rem_len = seq_add - offset
        if rem_len > 0:
            k_rem = k_bhsd[:, :, offset:, :]
            v_rem = v_bhsd[:, :, offset:, :]
            if self.n_recent == 0:
                self._append_compressed(k_rem, v_rem)
            else:
                n_evict = max(0, self._recent_len + rem_len - self.n_recent)
                if n_evict == 0:
                    self._ring_push(k_rem, v_rem)
                else:
                    evict_old = min(n_evict, self._recent_len)
                    evict_new = n_evict - evict_old
                    if evict_old > 0 and evict_new > 0:
                        ko, vo = self._ring_pop_oldest(evict_old)
                        k_evict = torch.cat(
                            (
                                ko.to(torch.float32),
                                k_rem[:, :, :evict_new, :].to(
                                    device=self.device, dtype=torch.float32
                                ),
                            ),
                            dim=2,
                        )
                        v_evict = torch.cat(
                            (
                                vo.to(torch.float32),
                                v_rem[:, :, :evict_new, :].to(
                                    device=self.device, dtype=torch.float32
                                ),
                            ),
                            dim=2,
                        )
                    elif evict_old > 0:
                        ko, vo = self._ring_pop_oldest(evict_old)
                        k_evict = ko.to(torch.float32)
                        v_evict = vo.to(torch.float32)
                    else:
                        k_evict = k_rem[:, :, :evict_new, :]
                        v_evict = v_rem[:, :, :evict_new, :]
                    self._append_compressed(k_evict, v_evict)
                    self._ring_push(k_rem[:, :, evict_new:, :], v_rem[:, :, evict_new:, :])

        self.seq_len += seq_add

    def reconstruct_kv(
        self,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct [batch, n_kv_heads, seq_len, head_dim] K and V tensors."""
        out_dev = device or self.device
        if self.seq_len == 0:
            empty = torch.empty(
                (self.batch_size, self.n_kv_heads, 0, self.head_dim), device=out_dev, dtype=dtype
            )
            return empty, empty.clone()

        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []

        if self._sink_len > 0:
            assert self.k_sink is not None and self.v_sink is not None
            k_parts.append(self.k_sink[:, :, : self._sink_len, :].to(torch.float32))
            v_parts.append(self.v_sink[:, :, : self._sink_len, :].to(torch.float32))

        comp_len = self._active_comp_len()
        if comp_len > 0:
            k_rot = self._decode_side_rotated(
                self.k_packed[:, :, :comp_len, :],
                self.k_rms[:, :, :comp_len],
                self.cfg_k,
                self.betas_k,
            )
            v_rot = self._decode_side_rotated(
                self.v_packed[:, :, :comp_len, :],
                self.v_rms[:, :, :comp_len],
                self.cfg_v,
                self.betas_v,
            )
            k_comp = _rotate_inverse_fast(k_rot, self.quats_k)[..., : self.head_dim]
            k_comp = self._apply_k_precond_inv(k_comp)
            if self.k_mean is not None:
                k_comp = k_comp + self.k_mean
            v_comp = _rotate_inverse_fast(v_rot, self.quats_v)[..., : self.head_dim]
            k_parts.append(k_comp)
            v_parts.append(v_comp)

        if self._recent_len > 0:
            kr_ord, vr_ord = self._get_ordered_recent()
            k_parts.append(kr_ord.to(torch.float32))
            v_parts.append(vr_ord.to(torch.float32))

        k_out = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=2)
        v_out = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=2)
        return k_out.to(device=out_dev, dtype=dtype), v_out.to(device=out_dev, dtype=dtype)

    def attention_scores(self, q: torch.Tensor) -> torch.Tensor:
        """Compute exact rotated-space attention logits [batch, n_q_heads, seq_len] or [n_q_heads, seq_len]."""
        squeeze_b = False
        if q.ndim == 2:
            q = q.unsqueeze(0)
            squeeze_b = True
        b_sz, n_q_heads, _ = q.shape
        gqa_ratio = n_q_heads // self.n_kv_heads
        attn_scale = 1.0 / math.sqrt(float(self.head_dim))

        q_orig_g = q.to(device=self.device, dtype=torch.float32).reshape(
            b_sz, self.n_kv_heads, gqa_ratio, self.head_dim
        )
        score_parts: list[torch.Tensor] = []

        if self._sink_len > 0:
            assert self.k_sink is not None
            k_s = self.k_sink[:, :, : self._sink_len, :].to(torch.float32)
            score_parts.append(torch.einsum("bhgd,bhsd->bhgs", q_orig_g, k_s) * attn_scale)

        comp_len = self._active_comp_len()
        if comp_len > 0:
            q_p = self._apply_q_precond(q_orig_g)
            q_rot = _rotate_forward_fast(self._pad_last_dim(q_p), self.quats_k)  # [B, H_kv, G, D]
            k_rot = self._decode_side_rotated(
                self.k_packed[:, :, :comp_len, :],
                self.k_rms[:, :, :comp_len],
                self.cfg_k,
                self.betas_k,
            )  # [B, H_kv, S, D]
            s_comp = torch.einsum("bhgd,bhsd->bhgs", q_rot, k_rot) * attn_scale
            if self.k_mean is not None:
                bias = torch.einsum("bhgd,bhmd->bhgm", q_orig_g, self.k_mean) * attn_scale
                s_comp = s_comp + bias
            score_parts.append(s_comp)

        if self._recent_len > 0:
            kr_ord, _ = self._get_ordered_recent()
            score_parts.append(
                torch.einsum("bhgd,bhsd->bhgs", q_orig_g, kr_ord.to(torch.float32)) * attn_scale
            )

        if not score_parts:
            scores = torch.empty((b_sz, n_q_heads, 0), dtype=torch.float32, device=self.device)
        else:
            scores = (
                score_parts[0] if len(score_parts) == 1 else torch.cat(score_parts, dim=-1)
            ).reshape(b_sz, n_q_heads, self.seq_len)
        return scores.squeeze(0) if squeeze_b else scores

    def _online_softmax_update_fp16(
        self,
        q_orig_g: torch.Tensor,
        k_fp16: torch.Tensor,
        v_fp16: torch.Tensor,
        scale: float,
        running_max: torch.Tensor,
        running_sum: torch.Tensor,
        acc: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        scores = torch.einsum("bhgd,bhsd->bhgs", q_orig_g, k_fp16.to(torch.float32)) * scale
        blk_max = scores.amax(dim=-1, keepdim=True)
        new_max = torch.maximum(running_max, blk_max)
        corr = torch.exp(running_max - new_max)
        w = torch.exp(scores - new_max)
        running_sum = running_sum * corr + w.sum(dim=-1, keepdim=True)
        acc = acc * corr + torch.einsum("bhgs,bhsd->bhgd", w, v_fp16.to(torch.float32))
        return new_max, running_sum, acc

    def decode_attention(
        self,
        q: torch.Tensor,
        chunk_size: int = 4096,
        use_native: bool = True,
        attn_scale: float | None = None,
    ) -> torch.Tensor:
        """Online-softmax decode attention in rotated space (fused Mojo/MAX kernels + PyTorch fallback)."""
        if self.seq_len == 0:
            raise ValueError("cannot attend over empty KV cache")
        squeeze_b = False
        if q.ndim == 2:
            if self.batch_size != 1:
                raise ValueError(
                    f"2D query requires batch_size=1, cache has batch_size={self.batch_size}"
                )
            q = q.unsqueeze(0)
            squeeze_b = True

        b_sz, n_q_heads, dim = q.shape
        if b_sz != self.batch_size or dim != self.head_dim or n_q_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"invalid query shape {tuple(q.shape)} for batch={self.batch_size}, "
                f"kv_heads={self.n_kv_heads}, dim={self.head_dim}"
            )
        gqa_ratio = n_q_heads // self.n_kv_heads
        scale = (1.0 / math.sqrt(float(self.head_dim))) if attn_scale is None else float(attn_scale)

        q_orig_g = q.to(device=self.device, dtype=torch.float32).reshape(
            b_sz, self.n_kv_heads, gqa_ratio, self.head_dim
        )
        comp_len = self._active_comp_len()
        has_fp16 = (self._sink_len > 0) or (self._recent_len > 0)

        # Fast path when all active tokens live in compressed E8 storage.
        if not has_fp16:
            q_p = self._apply_q_precond(q_orig_g)
            q_pad = self._pad_last_dim(q_p)

            if (
                use_native
                and self.device.type == "cuda"
                and self.padded_dim in (64, 128, 256)
                and self.cfg_k.bits_per_block in (16, 19, 24, 27, 32)
                and self.cfg_v.bits_per_block in (16, 19, 24, 27, 32)
                and cuda_ext.is_available()
            ):
                q_3d = q_pad.reshape(b_sz, n_q_heads, self.padded_dim).contiguous()
                bk = self.betas_k if self.betas_k.numel() >= 8 else self.betas_k.repeat(8)[:8].contiguous()
                bv = self.betas_v if self.betas_v.numel() >= 8 else self.betas_v.repeat(8)[:8].contiguous()
                max_splits = 1 if comp_len <= 256 else 32
                scratch = getattr(self, "_v2_split_scratch", None)
                need_key = (b_sz, n_q_heads, max_splits, self.padded_dim)
                if max_splits > 1:
                    if scratch is None or scratch[0] != need_key:
                        p_out = torch.empty(
                            (b_sz, n_q_heads, max_splits, self.padded_dim),
                            dtype=torch.float32,
                            device=self.device,
                        )
                        p_m = torch.empty(
                            (b_sz, n_q_heads, max_splits),
                            dtype=torch.float32,
                            device=self.device,
                        )
                        p_l = torch.empty(
                            (b_sz, n_q_heads, max_splits),
                            dtype=torch.float32,
                            device=self.device,
                        )
                        self._v2_split_scratch = (need_key, p_out, p_m, p_l)
                    else:
                        _, p_out, p_m, p_l = scratch
                else:
                    p_out = p_m = p_l = None

                seq_t = getattr(self, "_v2_seq_len_t", None)
                if seq_t is None or seq_t.device != q_3d.device:
                    seq_t = torch.tensor([int(comp_len)], dtype=torch.int64, device=q_3d.device)
                    self._v2_seq_len_t = seq_t
                elif not torch.cuda.is_current_stream_capturing():
                    seq_t.fill_(int(comp_len))

                out_3d = cuda_ext.e8_decode_attn_v3(
                    q_3d,
                    self.k_packed,
                    self.k_rms,
                    self.v_packed,
                    self.v_rms,
                    bk,
                    seq_t,
                    self.cfg_k.q,
                    self.cfg_k.bits_per_block,
                    self.cfg_v.q,
                    self.cfg_v.bits_per_block,
                    scale,
                    v_betas=bv,
                    quats_k=self.quats_k,
                    quats_v=self.quats_v,
                    partial_out=p_out,
                    partial_m=p_m,
                    partial_l=p_l,
                    seq_len_hint=-1 if max_splits > 1 else int(comp_len),
                    max_splits=max_splits,
                )
                out = out_3d[..., : self.head_dim].to(device=q.device, dtype=q.dtype)
                return out.squeeze(0) if squeeze_b else out

            q_rot = _rotate_forward_fast(q_pad, self.quats_k)

            native_supported = (
                use_native
                and self.cfg_k == self.cfg_v
                and self.cfg_k.bits_per_block in (24, 27, 32)
            )
            out_rot: torch.Tensor | None = None
            if native_supported and self.device.type != "cpu" and self.padded_dim <= 256:
                max_ops = get_max_gpu_ops()
                if max_ops is not None and hasattr(max_ops, "loom_e8_decode_attn"):
                    q_rot_3d = q_rot.reshape(b_sz, n_q_heads, self.padded_dim).contiguous()
                    out_3d = torch.empty_like(q_rot_3d)
                    k_rms_f32 = self.k_rms.to(torch.float32).contiguous()
                    v_rms_f32 = self.v_rms.to(torch.float32).contiguous()
                    cfg_t = torch.tensor(
                        [self.cfg_k.q, self.cfg_k.bits_per_block, comp_len, gqa_ratio],
                        dtype=torch.int32,
                        device=self.device,
                    )
                    scale_t = torch.tensor([scale], dtype=torch.float32, device=self.device)
                    max_ops.loom_e8_decode_attn(
                        out_3d,
                        q_rot_3d,
                        self.k_packed,
                        k_rms_f32,
                        self.v_packed,
                        v_rms_f32,
                        self.betas_k,
                        cfg_t,
                        scale_t,
                    )
                    out_rot = out_3d.reshape(b_sz, self.n_kv_heads, gqa_ratio, self.padded_dim)
            elif native_supported and self.device.type == "cpu":
                lib = get_lib()
                if hasattr(lib, "loom_e8_decode_attn_f32"):
                    q_rot_np = np.ascontiguousarray(q_rot.detach().numpy(), dtype=np.float32)
                    out_rot_np = np.empty_like(q_rot_np)
                    k_packed_np = self.k_packed.detach().numpy()
                    v_packed_np = self.v_packed.detach().numpy()
                    k_rms_np = np.ascontiguousarray(
                        self.k_rms[:, :, :comp_len].to(torch.float32).numpy(), dtype=np.float32
                    )
                    v_rms_np = np.ascontiguousarray(
                        self.v_rms[:, :, :comp_len].to(torch.float32).numpy(), dtype=np.float32
                    )
                    betas_np = np.ascontiguousarray(self.betas_k.detach().numpy(), dtype=np.float32)
                    b_ptr = np_ptr(betas_np)
                    q_mod = int(self.cfg_k.q)
                    bits_per_block = int(self.cfg_k.bits_per_block)
                    seq_len_i = int(comp_len)
                    padded_dim = int(self.padded_dim)
                    for b_i in range(b_sz):
                        for kvh in range(self.n_kv_heads):
                            kp_row = np.ascontiguousarray(k_packed_np[b_i, kvh, :seq_len_i, :])
                            vp_row = np.ascontiguousarray(v_packed_np[b_i, kvh, :seq_len_i, :])
                            kr_ptr = np_ptr(k_rms_np[b_i, kvh])
                            vr_ptr = np_ptr(v_rms_np[b_i, kvh])
                            kp_ptr = np_ptr(kp_row)
                            vp_ptr = np_ptr(vp_row)
                            for g_i in range(gqa_ratio):
                                lib.loom_e8_decode_attn_f32(
                                    np_ptr(q_rot_np[b_i, kvh, g_i]),
                                    kp_ptr,
                                    kr_ptr,
                                    vp_ptr,
                                    vr_ptr,
                                    b_ptr,
                                    np_ptr(out_rot_np[b_i, kvh, g_i]),
                                    seq_len_i,
                                    padded_dim,
                                    q_mod,
                                    bits_per_block,
                                    float(scale),
                                )
                    out_rot = torch.from_numpy(out_rot_np)

            if out_rot is None:
                running_max = torch.full(
                    (b_sz, self.n_kv_heads, gqa_ratio, 1),
                    -float("inf"),
                    dtype=torch.float32,
                    device=self.device,
                )
                running_sum = torch.zeros(
                    (b_sz, self.n_kv_heads, gqa_ratio, 1), dtype=torch.float32, device=self.device
                )
                acc_rot = torch.zeros(
                    (b_sz, self.n_kv_heads, gqa_ratio, self.padded_dim),
                    dtype=torch.float32,
                    device=self.device,
                )

                for s0 in range(0, comp_len, chunk_size):
                    s1 = min(comp_len, s0 + chunk_size)
                    k_rot = self._decode_side_rotated(
                        self.k_packed[:, :, s0:s1, :],
                        self.k_rms[:, :, s0:s1],
                        self.cfg_k,
                        self.betas_k,
                    )
                    v_rot = self._decode_side_rotated(
                        self.v_packed[:, :, s0:s1, :],
                        self.v_rms[:, :, s0:s1],
                        self.cfg_v,
                        self.betas_v,
                    )
                    scores = torch.einsum("bhgd,bhsd->bhgs", q_rot, k_rot) * scale
                    blk_max = scores.amax(dim=-1, keepdim=True)
                    new_max = torch.maximum(running_max, blk_max)
                    corr = torch.exp(running_max - new_max)
                    w = torch.exp(scores - new_max)
                    running_sum = running_sum * corr + w.sum(dim=-1, keepdim=True)
                    acc_rot = acc_rot * corr + torch.einsum("bhgs,bhsd->bhgd", w, v_rot)
                    running_max = new_max

                out_rot = acc_rot / running_sum.clamp_min(1e-12)

            # Apply inverse SO(4) + FWHT once to the aggregated value vector.
            out_full = _rotate_inverse_fast(out_rot, self.quats_v)[..., : self.head_dim]
            out = out_full.reshape(b_sz, n_q_heads, self.head_dim).to(
                device=q.device, dtype=q.dtype
            )
            return out.squeeze(0) if squeeze_b else out

        # Hybrid path: exact online softmax merging compressed middle + FP16 sinks + FP16 recent.
        running_max = torch.full(
            (b_sz, self.n_kv_heads, gqa_ratio, 1),
            -float("inf"),
            dtype=torch.float32,
            device=self.device,
        )
        running_sum = torch.zeros(
            (b_sz, self.n_kv_heads, gqa_ratio, 1), dtype=torch.float32, device=self.device
        )
        acc = torch.zeros(
            (b_sz, self.n_kv_heads, gqa_ratio, self.head_dim),
            dtype=torch.float32,
            device=self.device,
        )

        if comp_len > 0:
            q_p = self._apply_q_precond(q_orig_g)
            q_rot = _rotate_forward_fast(self._pad_last_dim(q_p), self.quats_k)
            k_mean_bias = (
                torch.einsum("bhgd,bhmd->bhgm", q_orig_g, self.k_mean) * scale
                if self.k_mean is not None
                else None
            )
            acc_rot = torch.zeros(
                (b_sz, self.n_kv_heads, gqa_ratio, self.padded_dim),
                dtype=torch.float32,
                device=self.device,
            )
            for s0 in range(0, comp_len, chunk_size):
                s1 = min(comp_len, s0 + chunk_size)
                k_rot = self._decode_side_rotated(
                    self.k_packed[:, :, s0:s1, :],
                    self.k_rms[:, :, s0:s1],
                    self.cfg_k,
                    self.betas_k,
                )
                v_rot = self._decode_side_rotated(
                    self.v_packed[:, :, s0:s1, :],
                    self.v_rms[:, :, s0:s1],
                    self.cfg_v,
                    self.betas_v,
                )
                scores = torch.einsum("bhgd,bhsd->bhgs", q_rot, k_rot) * scale
                if k_mean_bias is not None:
                    scores = scores + k_mean_bias
                blk_max = scores.amax(dim=-1, keepdim=True)
                new_max = torch.maximum(running_max, blk_max)
                corr = torch.exp(running_max - new_max)
                w = torch.exp(scores - new_max)
                running_sum = running_sum * corr + w.sum(dim=-1, keepdim=True)
                acc_rot = acc_rot * corr + torch.einsum("bhgs,bhsd->bhgd", w, v_rot)
                running_max = new_max
            # Linearity of inverse SO(4)+FWHT lets us unrotate the compressed accumulator once.
            acc = _rotate_inverse_fast(acc_rot, self.quats_v)[..., : self.head_dim]

        if self._sink_len > 0:
            assert self.k_sink is not None and self.v_sink is not None
            running_max, running_sum, acc = self._online_softmax_update_fp16(
                q_orig_g,
                self.k_sink[:, :, : self._sink_len, :],
                self.v_sink[:, :, : self._sink_len, :],
                scale,
                running_max,
                running_sum,
                acc,
            )

        if self._recent_len > 0:
            assert self.k_recent is not None and self.v_recent is not None
            if self._recent_len == self.n_recent:
                # Softmax is permutation-invariant, so a full ring buffer needs zero copy.
                running_max, running_sum, acc = self._online_softmax_update_fp16(
                    q_orig_g,
                    self.k_recent,
                    self.v_recent,
                    scale,
                    running_max,
                    running_sum,
                    acc,
                )
            else:
                kr_ord, vr_ord = self._get_ordered_recent()
                running_max, running_sum, acc = self._online_softmax_update_fp16(
                    q_orig_g, kr_ord, vr_ord, scale, running_max, running_sum, acc
                )

        out_full = acc / running_sum.clamp_min(1e-12)
        out = out_full.reshape(b_sz, n_q_heads, self.head_dim).to(device=q.device, dtype=q.dtype)
        return out.squeeze(0) if squeeze_b else out

    def memory_bytes(self) -> int:
        comp_len = self._active_comp_len()
        active_packed = (
            self.batch_size
            * self.n_kv_heads
            * comp_len
            * (self.bytes_per_vec_k + self.bytes_per_vec_v)
        )
        active_rms = self.batch_size * self.n_kv_heads * comp_len * 2 * 2
        active_fp16 = (
            self.batch_size
            * self.n_kv_heads
            * (self._sink_len + self._recent_len)
            * self.head_dim
            * 2
            * 2
        )
        meta = (
            self.quats_k.numel() * 4
            + self.quats_v.numel() * 4
            + self.betas_k.numel() * 4
            + (self.betas_v.numel() * 4 if self.betas_v is not self.betas_k else 0)
            + (self.k_mean.numel() * 4 if self.k_mean is not None else 0)
            + (self.key_precond.numel() * 4 if self.key_precond is not None else 0)
        )
        return active_packed + active_rms + active_fp16 + meta

    def fp16_equivalent_bytes(self) -> int:
        return self.batch_size * self.n_kv_heads * self.seq_len * self.head_dim * 2 * 2
