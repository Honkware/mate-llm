"""Bit-Exact Two-Stage Cauchy-Schwarz Screened BF16 LM-Head (S3).

Wraps a BF16 ``nn.Linear`` ``lm_head`` without duplicating ``linear.weight``.
Precomputes a compact 2-bit per-group symmetric representation (12.5% of BF16
weight bytes) plus per-group scales and per-row FP32 residual L2 norms:

    r_i = || w_i - dequant(q2_i, s_i) ||_2

For any decode hidden state ``x`` with L2 norm ``||x||_2``, Cauchy-Schwarz
guarantees:

    | <x, w_i> - <x, w_hat_i> | <= ||x||_2 * r_i

Rows whose upper bound ``UB_i = approx_i + ||x||_2 * r_i`` falls below the
certified threshold ``tau`` (max of k-th largest LB and min exact score of top-k
coarse seeds) are mathematically proven unable to enter the exact top-k / argmax
and are skipped in Stage 2.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from mate.cuda_ext._ops_gemv import (
    _apply_softcap_ref,
    _unpack_coarse_plane_i8_ref,
    screened_bf16_lm_head_argmax,
    screened_bf16_lm_head_topk,
)

SUPPORTED_GROUP_SIZES = (32, 64, 128)


@torch.no_grad()
def build_screened_bf16_index(
    weight: torch.Tensor,
    *,
    group_size: int = 64,
    scales_dtype: torch.dtype = torch.float16,
    chunk_rows: int = 8192,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build 2-bit coarse index and Cauchy-Schwarz residual L2 norms for BF16 weights.

    Args:
        weight: 2D BF16 weight matrix ``[V, K]`` on CPU or CUDA.
        group_size: Quantization group size (32, 64, or 128). Must divide ``K``.
        scales_dtype: Dtype for per-group scales (``torch.float16`` or ``torch.float32``).
        chunk_rows: Row chunk size to bound transient FP32 memory during index build.

    Returns:
        Tuple ``(q2_packed, q2_scales, res_l2_norms)`` on ``weight.device``:
          - ``q2_packed``: ``uint8`` ``[V, K // 4]`` (4 symmetric 2-bit codes per byte)
          - ``q2_scales``: ``scales_dtype`` ``[V, K // group_size]``
          - ``res_l2_norms``: ``float32`` ``[V]``
    """
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D [V, K], got shape {tuple(weight.shape)}")
    if group_size not in SUPPORTED_GROUP_SIZES:
        raise ValueError(f"group_size must be one of {SUPPORTED_GROUP_SIZES}, got {group_size}")
    if scales_dtype not in (torch.float16, torch.float32):
        raise ValueError(f"scales_dtype must be float16 or float32, got {scales_dtype}")

    vocab_size, hidden_k = int(weight.shape[0]), int(weight.shape[1])
    if hidden_k <= 0 or (hidden_k % group_size) != 0:
        raise ValueError(
            f"hidden_k ({hidden_k}) must be positive and divisible by group_size ({group_size})"
        )

    device = weight.device
    n_groups = hidden_k // group_size
    q2_packed = torch.empty((vocab_size, hidden_k // 4), dtype=torch.uint8, device=device)
    q2_scales = torch.empty((vocab_size, n_groups), dtype=scales_dtype, device=device)
    res_l2_norms = torch.empty((vocab_size,), dtype=torch.float32, device=device)

    step = max(1, int(chunk_rows))
    for start in range(0, vocab_size, step):
        end = min(start + step, vocab_size)
        rows = end - start

        # Exact FP32 view of the BF16 weights.
        w_f32 = weight[start:end].to(dtype=torch.bfloat16).to(dtype=torch.float32)
        w_grp = w_f32.reshape(rows, n_groups, group_size)

        # Initialize step size for optimal 2-bit uniform-odd levels {-3, -1, +1, +3}.
        rms = torch.sqrt(w_grp.pow(2).mean(dim=-1).clamp(min=0.0))
        scale = (rms * 0.4979).clamp(min=1e-8)

        # Two closed-form Lloyd-Max / least-squares refinement passes.
        q_idx = torch.empty_like(w_grp, dtype=torch.int64)
        q_val = torch.empty_like(w_grp, dtype=torch.float32)
        for _ in range(2):
            scaled = w_grp / scale.clamp(min=1e-12).unsqueeze(-1)
            q_idx = torch.clamp(torch.floor(scaled * 0.5 + 2.0), 0.0, 3.0).to(torch.int64)
            q_val = (q_idx * 2 - 3).to(dtype=torch.float32)
            num = (w_grp * q_val).sum(dim=-1)
            den = (q_val * q_val).sum(dim=-1).clamp(min=1.0)
            scale = (num / den).clamp(min=0.0)

        scale_stored = scale.to(dtype=scales_dtype)
        w_hat = q_val * scale_stored.to(dtype=torch.float32).unsqueeze(-1)
        residual = (w_grp - w_hat).reshape(rows, hidden_k)
        r_norm = torch.linalg.vector_norm(residual, ord=2, dim=-1).to(dtype=torch.float32)
        # Round up conservatively so FP32 accumulation rounding never underestimates r_i.
        r_norm = r_norm * (1.0 + 1e-6) + 1e-7

        q4 = q_idx.reshape(rows, hidden_k // 4, 4).to(dtype=torch.uint8)
        packed = (
            q4[:, :, 0]
            | (q4[:, :, 1] << 2)
            | (q4[:, :, 2] << 4)
            | (q4[:, :, 3] << 6)
        )

        q2_packed[start:end] = packed
        q2_scales[start:end] = scale_stored
        res_l2_norms[start:end] = r_norm

    return q2_packed.contiguous(), q2_scales.contiguous(), res_l2_norms.contiguous()


class ScreenedBF16LMHead(nn.Module):
    """Bit-exact Cauchy-Schwarz Interval-Screened BF16 ``lm_head`` wrapper.

    Holds a direct reference to the wrapped ``nn.Linear.weight`` (and optional
    ``bias``) without duplicating weight storage, plus compact 2-bit screening
    buffers (``q2_packed``, ``q2_scales``, ``res_l2_norms``).
    """

    def __init__(
        self,
        weight: nn.Parameter | torch.Tensor,
        bias: nn.Parameter | torch.Tensor | None,
        q2_packed: torch.Tensor,
        q2_scales: torch.Tensor,
        res_l2_norms: torch.Tensor,
        *,
        group_size: int = 64,
        final_logit_softcapping: float = 0.0,
    ) -> None:
        super().__init__()
        if weight.ndim != 2:
            raise ValueError(f"weight must be 2D [V, K], got shape {tuple(weight.shape)}")
        if weight.dtype != torch.bfloat16:
            raise ValueError(f"ScreenedBF16LMHead requires bfloat16 weight, got {weight.dtype}")
        if group_size not in SUPPORTED_GROUP_SIZES:
            raise ValueError(f"group_size must be one of {SUPPORTED_GROUP_SIZES}, got {group_size}")

        self.vocab_size = int(weight.shape[0])
        self.hidden_size = int(weight.shape[1])
        self.group_size = int(group_size)
        self.final_logit_softcapping = float(final_logit_softcapping)

        # Direct reference without duplicating linear.weight / linear.bias.
        if isinstance(weight, nn.Parameter):
            self.weight = weight
        else:
            self.register_buffer("weight", weight)
        if bias is None:
            self.bias = None
        elif isinstance(bias, nn.Parameter):
            self.bias = bias
        else:
            self.register_buffer("bias", bias)

        self.register_buffer("q2_packed", q2_packed)
        self.register_buffer("q2_scales", q2_scales)
        self.register_buffer("res_l2_norms", res_l2_norms)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        group_size: int = 64,
        scales_dtype: torch.dtype = torch.float16,
        final_logit_softcapping: float = 0.0,
        chunk_rows: int = 8192,
    ) -> ScreenedBF16LMHead:
        """Wrap an existing BF16 ``nn.Linear`` ``lm_head`` without copying its weights."""
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(linear).__name__}")
        if linear.weight.dtype != torch.bfloat16:
            raise ValueError(
                f"ScreenedBF16LMHead.from_linear requires bfloat16 weight, got {linear.weight.dtype}"
            )
        q2_packed, q2_scales, res_l2_norms = build_screened_bf16_index(
            linear.weight,
            group_size=int(group_size),
            scales_dtype=scales_dtype,
            chunk_rows=int(chunk_rows),
        )
        return cls(
            linear.weight,
            linear.bias,
            q2_packed,
            q2_scales,
            res_l2_norms,
            group_size=int(group_size),
            final_logit_softcapping=float(final_logit_softcapping),
        )

    @torch.no_grad()
    def compute_bounds(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute Stage-1 ``(approx, lb, ub)`` Cauchy-Schwarz intervals in FP32."""
        x_2d = x.reshape(-1, self.hidden_size).to(dtype=torch.bfloat16).to(dtype=torch.float32)
        x_norms = torch.linalg.vector_norm(x_2d, ord=2, dim=-1)
        n_groups = self.hidden_size // self.group_size
        q2_i8 = _unpack_coarse_plane_i8_ref(self.q2_packed, self.hidden_size, 2).reshape(
            self.vocab_size, n_groups, self.group_size
        )
        w_hat = (
            q2_i8.to(dtype=torch.float32)
            * self.q2_scales.reshape(self.vocab_size, n_groups).to(dtype=torch.float32).unsqueeze(-1)
        ).reshape(self.vocab_size, self.hidden_size)
        approx = x_2d @ w_hat.t()
        if self.bias is not None:
            approx = approx + self.bias.to(dtype=torch.float32).unsqueeze(0)
        rad = x_norms.unsqueeze(1) * self.res_l2_norms.reshape(1, self.vocab_size)
        rad_safe = rad * (1.0 + 1e-5) + 1e-4 * (approx.abs() + 1.0)
        return approx, approx - rad_safe, approx + rad_safe

    @torch.no_grad()
    def forward_argmax(
        self,
        x: torch.Tensor,
        *,
        out_tok: torch.Tensor | None = None,
        out_logit: torch.Tensor | None = None,
        survivor_count_out: torch.Tensor | None = None,
        survivor_buf: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Bit-exact screened greedy argmax.

        Returns ``(best_token_id [M] int64, best_logit [M] float32, survivor_count [M] int32)``.
        """
        return screened_bf16_lm_head_argmax(
            x,
            self.weight,
            self.q2_packed,
            self.q2_scales,
            self.res_l2_norms,
            group_size=self.group_size,
            bias=self.bias,
            final_logit_softcapping=self.final_logit_softcapping,
            out_tok=out_tok,
            out_logit=out_logit,
            survivor_count_out=survivor_count_out,
            survivor_buf=survivor_buf,
        )

    @torch.no_grad()
    def forward_topk(
        self,
        x: torch.Tensor,
        k: int,
        *,
        survivor_buf: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Bit-exact screened top-k logits and token indices.

        Returns ``(top_vals [M, k_eff] float32, top_idxs [M, k_eff] int64, survivor_count [M] int32)``.
        """
        k_eff = min(int(k), self.vocab_size)
        if k_eff <= 0:
            raise ValueError(f"k must be positive, got {k}")
        if k_eff > 64:
            # Fallback to dense exact linear + topk when k exceeds CUDA kernel SCREEN_MAX_K.
            x_2d = x.reshape(-1, self.hidden_size).to(dtype=torch.bfloat16)
            logits = F.linear(
                x_2d.to(dtype=torch.float32),
                self.weight.to(dtype=torch.float32),
                self.bias.to(dtype=torch.float32) if self.bias is not None else None,
            )
            logits = _apply_softcap_ref(logits, self.final_logit_softcapping)
            vals, idxs = torch.topk(logits, k_eff, dim=-1, largest=True, sorted=True)
            surv = torch.full((x_2d.shape[0],), self.vocab_size, dtype=torch.int32, device=x.device)
            return vals, idxs, surv

        return screened_bf16_lm_head_topk(
            x,
            self.weight,
            self.q2_packed,
            self.q2_scales,
            self.res_l2_norms,
            top_k=k_eff,
            group_size=self.group_size,
            bias=self.bias,
            final_logit_softcapping=self.final_logit_softcapping,
            survivor_buf=survivor_buf,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Full dense linear fallback for prefill / verify (M > 1) or full-logit callers."""
        logits = F.linear(x, self.weight, self.bias)
        if self.final_logit_softcapping > 0.0:
            sc = self.final_logit_softcapping
            logits = (torch.tanh(logits.float() / sc) * sc).to(dtype=logits.dtype)
        return logits
