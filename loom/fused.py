"""Unsloth-class fused PyTorch autograd ops backed by Mojo kernels."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._bridge import as_f32_contiguous, get_lib


class _FusedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        cols = orig_shape[-1]
        x2d = as_f32_contiguous(x.reshape(-1, cols))
        w = as_f32_contiguous(weight)
        rows = x2d.shape[0]
        y = torch.empty_like(x2d)
        rstd = torch.empty((rows,), dtype=torch.float32, device=x.device)

        get_lib().loom_rmsnorm_fwd(
            x2d.data_ptr(), w.data_ptr(), y.data_ptr(), rstd.data_ptr(), rows, cols, float(eps),
        )
        ctx.save_for_backward(x2d, w, rstd)
        ctx.meta = (orig_shape, orig_dtype, weight.dtype)
        return y.reshape(orig_shape).to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x2d, w, rstd = ctx.saved_tensors
        orig_shape, orig_dtype, w_dtype = ctx.meta
        rows, cols = x2d.shape
        dy2d = as_f32_contiguous(grad_output.reshape(rows, cols))
        dx = torch.empty_like(x2d)
        dw = torch.empty_like(w)

        get_lib().loom_rmsnorm_bwd(
            dy2d.data_ptr(), x2d.data_ptr(), w.data_ptr(), rstd.data_ptr(),
            dx.data_ptr(), dw.data_ptr(), rows, cols,
        )
        return dx.reshape(orig_shape).to(orig_dtype), dw.to(w_dtype), None


class FusedRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _FusedRMSNormFn.apply(x, self.weight, self.eps)


class _FusedRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
        orig_dtype = x.dtype
        out = as_f32_contiguous(x).clone()
        pos = positions.to(torch.int32).contiguous()
        batch, seq_len, n_heads, head_dim = out.shape
        get_lib().loom_rope_apply(
            out.data_ptr(), pos.data_ptr(), batch, seq_len, n_heads, head_dim, float(theta), 0,
        )
        ctx.save_for_backward(pos)
        ctx.meta = (theta, orig_dtype)
        return out.to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (pos,) = ctx.saved_tensors
        theta, orig_dtype = ctx.meta
        dx = as_f32_contiguous(grad_output).clone()
        batch, seq_len, n_heads, head_dim = dx.shape
        get_lib().loom_rope_apply(
            dx.data_ptr(), pos.data_ptr(), batch, seq_len, n_heads, head_dim, float(theta), 1,
        )
        return dx.to(orig_dtype), None, None


def fused_rope(x: torch.Tensor, positions: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    return _FusedRoPEFn.apply(x, positions, theta)


class _FusedSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        orig_dtype = gate.dtype
        g = as_f32_contiguous(gate)
        u = as_f32_contiguous(up)
        y = torch.empty_like(g)
        get_lib().loom_swiglu_fwd(g.data_ptr(), u.data_ptr(), y.data_ptr(), g.numel())
        ctx.save_for_backward(g, u)
        ctx.orig_dtype = orig_dtype
        return y.to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        g, u = ctx.saved_tensors
        dy = as_f32_contiguous(grad_output)
        dg = torch.empty_like(g)
        du = torch.empty_like(u)
        get_lib().loom_swiglu_bwd(
            dy.data_ptr(), g.data_ptr(), u.data_ptr(), dg.data_ptr(), du.data_ptr(), g.numel(),
        )
        return dg.to(ctx.orig_dtype), du.to(ctx.orig_dtype)


def fused_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _FusedSwiGLUFn.apply(gate, up)


class _ChunkedCrossEntropyFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        lm_head_weight: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int,
        ignore_index: int,
    ) -> torch.Tensor:
        orig_shape = hidden.shape
        orig_dtype = hidden.dtype
        h_dim = orig_shape[-1]
        h2d = as_f32_contiguous(hidden.reshape(-1, h_dim))
        w = as_f32_contiguous(lm_head_weight)
        tgt = targets.reshape(-1).to(torch.int64).contiguous()
        n_tokens = h2d.shape[0]
        vocab_size = w.shape[0]

        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        dh = torch.empty_like(h2d) if need_grad else torch.empty((1,), dtype=torch.float32)
        dw = torch.empty_like(w) if need_grad else torch.empty((1,), dtype=torch.float32)
        loss = torch.empty((1,), dtype=torch.float32)

        get_lib().loom_chunked_ce_fwd_bwd(
            h2d.data_ptr(),
            w.data_ptr(),
            tgt.data_ptr(),
            dh.data_ptr(),
            dw.data_ptr(),
            loss.data_ptr(),
            n_tokens,
            h_dim,
            vocab_size,
            int(chunk_size),
            int(ignore_index),
            1 if need_grad else 0,
        )
        ctx.save_for_backward(dh, dw)
        ctx.meta = (orig_shape, orig_dtype, lm_head_weight.dtype, need_grad)
        return loss.squeeze(0).to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor):
        dh, dw = ctx.saved_tensors
        orig_shape, orig_dtype, w_dtype, need_grad = ctx.meta
        if not need_grad:
            return None, None, None, None, None
        scale = grad_loss.to(torch.float32)
        return (
            (dh * scale).reshape(orig_shape).to(orig_dtype),
            (dw * scale).to(w_dtype),
            None,
            None,
            None,
        )


def fused_chunked_cross_entropy(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 16,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute cross-entropy directly from hidden states without materializing [N, V] logits."""
    return _ChunkedCrossEntropyFn.apply(hidden, lm_head_weight, targets, chunk_size, ignore_index)
