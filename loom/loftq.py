"""Trellis-LoftQ alternating SVD residual initialization for 2-3 bit Trellis-QLoRA."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .linear import TrellisLinear, TrellisQLoRALinear
from .quantize import QuantizedMatrix, dequantize_matrix, quantize_matrix


def _truncated_svd(
    mat: torch.Tensor,
    rank: int,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute top-k singular triplets using exact SVD for small matrices and low-rank SVD for large ones."""
    m, n = mat.shape
    min_dim = min(m, n)
    k = min(rank, min_dim)
    if min_dim <= 512 or k * 4 >= min_dim:
        u, s, vh = torch.linalg.svd(mat, full_matrices=False)
        return u[:, :k].contiguous(), s[:k].contiguous(), vh[:k, :].contiguous()

    q = min(min_dim, max(k + 8, 2 * k))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        u, s, v = torch.svd_lowrank(mat, q=q, niter=4)
    return u[:, :k].contiguous(), s[:k].contiguous(), v[:, :k].T.contiguous()


def loftq_trellis_init(
    weight: torch.Tensor,
    rank: int = 16,
    bits: int = 2,
    n_iters: int = 4,
    trellis_depth: int = 10,
    mode: str = "mse",
    hessian: torch.Tensor | None = None,
    seed: int = 0,
    subspace_dim: int | None = None,
    alpha: float | None = None,
    *,
    beam_width: int = 0,
    role: str = "dense",
    damp: float = 0.01,
) -> tuple[QuantizedMatrix, torch.Tensor, torch.Tensor]:
    """Alternating CPTC-TQIR quantization and truncated SVD residual fitting (Trellis-LoftQ).

    Minimizes ||W - (dequantize(qm) + scaling * (lora_B @ lora_A))||_F^2 by alternating
    trellis quantization of W - scaling * (B @ A) with truncated SVD of the quantization
    residual W - dequantize(qm). This avoids 2-bit collapse seen with single-step PiSSA.

    Returns (qm, lora_A, lora_B) on CPU in float32, where scaling = (alpha or rank) / rank.
    """
    if weight.ndim != 2:
        raise ValueError(f"expected 2D weight tensor, got shape {tuple(weight.shape)}")
    if rank <= 0:
        raise ValueError(f"rank must be positive, got {rank}")
    if n_iters <= 0:
        raise ValueError(f"n_iters must be positive, got {n_iters}")

    alpha_val = float(rank) if alpha is None else float(alpha)
    if alpha_val <= 0.0:
        raise ValueError(f"alpha must be positive, got {alpha_val}")

    scaling = alpha_val / float(rank)
    inv_sqrt_scaling = 1.0 / math.sqrt(scaling)

    w_f32 = weight.detach().to(device="cpu", dtype=torch.float32)
    out_features, in_features = w_f32.shape

    def _factors_from_svd(mat: torch.Tensor, iter_seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        u, s, vh = _truncated_svd(mat, rank=rank, seed=iter_seed)
        k = s.numel()
        s_sqrt = torch.sqrt(s.clamp(min=0.0))
        b_mat = torch.zeros((out_features, rank), dtype=torch.float32)
        a_mat = torch.zeros((rank, in_features), dtype=torch.float32)
        b_mat[:, :k] = u * (s_sqrt.unsqueeze(0) * inv_sqrt_scaling)
        a_mat[:k, :] = (s_sqrt.unsqueeze(1) * vh) * inv_sqrt_scaling
        return a_mat, b_mat

    # Warm-start from top-r SVD of W so trellis tile scales immediately shrink to the
    # residual bulk, then alternate trellis quantization with residual SVD refinement.
    lora_a, lora_b = _factors_from_svd(w_f32, iter_seed=seed)

    best_mse = float("inf")
    best_result: tuple[QuantizedMatrix, torch.Tensor, torch.Tensor] | None = None

    for it in range(n_iters):
        target = w_f32 - scaling * (lora_b @ lora_a)
        qm = quantize_matrix(
            target,
            bits=bits,
            trellis_depth=trellis_depth,
            mode=mode,
            hessian=hessian,
            beam_width=beam_width,
            seed=seed,
            role=role,
            damp=damp,
            subspace_dim=subspace_dim,
        )
        w_q = dequantize_matrix(qm)
        residual = w_f32 - w_q

        lora_a, lora_b = _factors_from_svd(residual, iter_seed=seed + it + 1)

        approx_err = residual - scaling * (lora_b @ lora_a)
        mse = float(torch.mean(approx_err * approx_err).item())
        if mse < best_mse:
            best_mse = mse
            best_result = (qm, lora_a.clone(), lora_b.clone())

    assert best_result is not None
    return best_result


def make_loftq_trellis_qlora(
    linear_or_weight: nn.Linear | torch.Tensor,
    rank: int = 16,
    alpha: float | None = None,
    bits: int = 2,
    n_iters: int = 4,
    trellis_depth: int = 10,
    mode: str = "mse",
    hessian: torch.Tensor | None = None,
    seed: int = 0,
    subspace_dim: int | None = None,
    compute_mode: str = "fp32",
    dropout: float = 0.0,
    adapter_dtype: torch.dtype = torch.float32,
    bias: torch.Tensor | None = None,
    beam_width: int = 0,
    role: str = "dense",
    damp: float = 0.01,
) -> TrellisQLoRALinear:
    """Build a ready-to-train TrellisQLoRALinear initialized with Trellis-LoftQ factors."""
    if isinstance(linear_or_weight, nn.Linear):
        weight = linear_or_weight.weight.detach()
        layer_bias = linear_or_weight.bias if bias is None else bias
        target_device = linear_or_weight.weight.device
    elif isinstance(linear_or_weight, torch.Tensor):
        weight = linear_or_weight.detach()
        layer_bias = bias
        target_device = weight.device
    else:
        raise TypeError(
            f"linear_or_weight must be nn.Linear or torch.Tensor, got {type(linear_or_weight)}"
        )

    alpha_val = float(rank) if alpha is None else float(alpha)
    qm, lora_a, lora_b = loftq_trellis_init(
        weight,
        rank=rank,
        bits=bits,
        n_iters=n_iters,
        trellis_depth=trellis_depth,
        mode=mode,
        hessian=hessian,
        seed=seed,
        subspace_dim=subspace_dim,
        alpha=alpha_val,
        beam_width=beam_width,
        role=role,
        damp=damp,
    )

    base = TrellisLinear(qm, bias=layer_bias, compute_mode=compute_mode)
    qlora = TrellisQLoRALinear(
        base,
        r=rank,
        alpha=alpha_val,
        dropout=dropout,
        adapter_dtype=adapter_dtype,
    )
    with torch.no_grad():
        qlora.lora_A.data.copy_(lora_a.to(device=qlora.lora_A.device, dtype=qlora.lora_A.dtype))
        qlora.lora_B.data.copy_(lora_b.to(device=qlora.lora_B.device, dtype=qlora.lora_B.dtype))

    if target_device.type != "cpu":
        qlora = qlora.to(target_device)
    return qlora


__all__ = [
    "loftq_trellis_init",
    "make_loftq_trellis_qlora",
]
