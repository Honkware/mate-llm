"""Double-sided randomized Hadamard (U W V^T) CPTC-TQIR linear layer."""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ._bridge import as_f32_contiguous, get_lib
from .linear import TrellisLinear
from .quantize import (
    QuantizedMatrix,
    choose_subspace_dim,
    pad_in_features,
    quantize_matrix,
)

_SIGNS_OUT_SEED_OFFSET = 7919


def _fwht_torch_subspace_typed(
    x: torch.Tensor, signs: torch.Tensor, block: int, inverse: bool
) -> torch.Tensor:
    """Orthogonal subspace FWHT preserving float64 for gradcheck and using float32 otherwise."""
    orig_shape = x.shape
    orig_dtype = x.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32

    y = x.to(work_dtype)
    sg = signs.to(device=x.device, dtype=work_dtype)
    if not inverse:
        y = y * sg
    y = y.reshape(-1, y.shape[-1] // block, block)
    h = 1
    while h < block:
        y = y.reshape(-1, block // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, block)
        h <<= 1
    y = y.reshape(orig_shape) * (1.0 / math.sqrt(float(block)))
    if inverse:
        y = y * sg
    return y.to(orig_dtype)


def _signed_fwht_apply(
    x: torch.Tensor, signs: torch.Tensor, subspace_dim: int, inverse: bool
) -> torch.Tensor:
    """Apply signed subspace FWHT along the last dimension using Mojo on CPU float32."""
    if x.device.type == "cpu" and x.dtype == torch.float32:
        orig_shape = x.shape
        cols = orig_shape[-1]
        x2d = as_f32_contiguous(x.reshape(-1, cols))
        sg = signs.to(device="cpu", dtype=torch.int8).contiguous()
        dst = torch.empty_like(x2d)
        lib = get_lib()
        lib.loom_signed_fwht_rows(
            x2d.data_ptr(),
            sg.data_ptr(),
            dst.data_ptr(),
            x2d.shape[0],
            cols,
            subspace_dim,
            1 if inverse else 0,
        )
        return dst.reshape(orig_shape)
    return _fwht_torch_subspace_typed(x, signs, subspace_dim, inverse)


class _SignedFWHTFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        signs: torch.Tensor,
        subspace_dim: int,
        inverse: bool,
    ) -> torch.Tensor:
        ctx.save_for_backward(signs)
        ctx.subspace_dim = subspace_dim
        ctx.inverse = inverse
        return _signed_fwht_apply(x, signs, subspace_dim, inverse)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (signs,) = ctx.saved_tensors
        # Forward (inverse=False) applies x -> (x * s) @ H = x @ (H D_s)^T.
        # Its transpose applies dy -> (dy @ H) * s (inverse=True), and vice versa.
        dx = _signed_fwht_apply(grad_output, signs, ctx.subspace_dim, not ctx.inverse)
        return dx, None, None, None


def signed_fwht(
    x: torch.Tensor, signs: torch.Tensor, subspace_dim: int, inverse: bool = False
) -> torch.Tensor:
    """Differentiable signed subspace FWHT along the last dimension."""
    return _SignedFWHTFn.apply(x, signs, subspace_dim, inverse)


def _apply_left_hadamard(
    w: torch.Tensor, signs_out: torch.Tensor, subspace_dim_out: int, inverse: bool = False
) -> torch.Tensor:
    """Apply U = H_{B_out} diag(s_out) (inverse=False) or U^T (inverse=True) to matrix rows."""
    wt = w.transpose(0, 1).contiguous()
    # Row transform on w^T computes w^T D_s H = (H D_s w)^T = (U w)^T for inverse=False,
    # and w^T H D_s = (D_s H w)^T = (U^T w)^T for inverse=True.
    wt_rot = _signed_fwht_apply(wt, signs_out, subspace_dim_out, inverse=inverse)
    return wt_rot.transpose(0, 1).contiguous()


def build_dense_signed_hadamard(
    signs: torch.Tensor, subspace_dim: int
) -> torch.Tensor:
    """Build explicit dense orthogonal matrix Q = H_B diag(signs) for tests and verification."""
    dim = signs.numel()
    if dim % subspace_dim != 0:
        raise ValueError(f"dim={dim} must be divisible by subspace_dim={subspace_dim}")
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < subspace_dim:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h / math.sqrt(float(subspace_dim))
    n_blocks = dim // subspace_dim
    h_full = torch.block_diag(*([h] * n_blocks))
    return h_full * signs.to(torch.float32).unsqueeze(0)


class DoubleHadamardTrellisLinear(nn.Module):
    """Frozen CPTC-TQIR linear layer with double-sided randomized Hadamard rotation.

    Applies orthogonal rotations on both input and output spaces:
        V = H_{B_in} diag(s_in),  U = H_{B_out} diag(s_out)
        W_rot = U W_pad V^T  (quantized via CPTC-TQIR)
        y = (U^T (W_rot_q (V x_pad)))[:out_features] + bias

    Input rotation V is owned exclusively by the inner TrellisLinear (via qm.signs_in),
    while output rotation U is applied once before quantization and U^T is applied on
    the output activation, ensuring no double application of signs_in.
    """

    def __init__(
        self,
        qm: QuantizedMatrix,
        signs_out: torch.Tensor,
        out_features: int,
        subspace_dim_out: int | None = None,
        bias: torch.Tensor | None = None,
        compute_mode: str = "fp32",
    ):
        super().__init__()
        padded_out = qm.out_features
        if signs_out.ndim != 1 or signs_out.numel() != padded_out:
            raise ValueError(
                f"signs_out must have shape ({padded_out},), got {tuple(signs_out.shape)}"
            )
        if out_features <= 0 or out_features > padded_out:
            raise ValueError(
                f"out_features={out_features} must satisfy 0 < out_features <= padded_out={padded_out}"
            )
        if subspace_dim_out is None:
            cand = choose_subspace_dim(out_features)
            subspace_dim_out = cand if (padded_out % cand == 0) else 64
        if subspace_dim_out not in (64, 128) or padded_out % subspace_dim_out != 0:
            raise ValueError(
                f"subspace_dim_out={subspace_dim_out} must be 64 or 128 and divide padded_out={padded_out}"
            )

        self.out_features = out_features
        self.in_features = qm.in_features
        self.padded_out = padded_out
        self.padded_in = qm.padded_in
        self.subspace_dim_in = qm.subspace_dim
        self.subspace_dim_out = subspace_dim_out
        self.bits = qm.bits
        self.trellis_depth = qm.trellis_depth
        self.compute_mode = compute_mode
        self.role = qm.role

        # Inner TrellisLinear holds packed W_rot = U W_pad V^T and owns signs_in (V).
        self.inner = TrellisLinear(qm, bias=None, compute_mode=compute_mode)
        self.register_buffer(
            "signs_out",
            signs_out.detach().to(device=qm.packed.device, dtype=torch.int8).contiguous(),
        )

        if bias is not None:
            if bias.shape != (out_features,):
                raise ValueError(f"expected bias shape ({out_features},), got {tuple(bias.shape)}")
            self.bias = nn.Parameter(
                bias.detach().to(device=qm.packed.device).clone(), requires_grad=False
            )
        else:
            self.register_parameter("bias", None)

    @property
    def signs_in(self) -> torch.Tensor:
        return self.inner.signs_in

    @classmethod
    def from_weight(
        cls,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        bits: int = 3,
        trellis_depth: int = 12,
        mode: str = "mse",
        hessian: torch.Tensor | None = None,
        beam_width: int = 0,
        seed: int = 0,
        role: str = "dense",
        damp: float = 0.01,
        subspace_dim_in: int | None = None,
        subspace_dim_out: int | None = None,
        compute_mode: str = "fp32",
    ) -> DoubleHadamardTrellisLinear:
        if weight.ndim != 2:
            raise ValueError(f"expected 2D weight tensor, got shape {tuple(weight.shape)}")
        out_features, in_features = weight.shape
        b_in = choose_subspace_dim(in_features) if subspace_dim_in is None else subspace_dim_in
        b_out = choose_subspace_dim(out_features) if subspace_dim_out is None else subspace_dim_out
        if b_in not in (64, 128):
            raise ValueError(f"subspace_dim_in must be 64 or 128, got {b_in}")
        if b_out not in (64, 128):
            raise ValueError(f"subspace_dim_out must be 64 or 128, got {b_out}")

        padded_out = pad_in_features(out_features, subspace_dim=b_out)
        rng_out = np.random.default_rng(seed + _SIGNS_OUT_SEED_OFFSET)
        signs_out_np = rng_out.choice(np.array([-1, 1], dtype=np.int8), size=padded_out)
        signs_out = torch.from_numpy(signs_out_np.copy())

        # Pad rows to padded_out and apply left rotation U = H_{B_out} diag(s_out).
        # Column padding and right rotation V^T are applied once inside quantize_matrix.
        w_f32 = weight.detach().to(device="cpu", dtype=torch.float32)
        if padded_out > out_features:
            w_rowpad = torch.cat(
                [w_f32, torch.zeros((padded_out - out_features, in_features), dtype=torch.float32)],
                dim=0,
            )
        else:
            w_rowpad = w_f32

        w_left = _apply_left_hadamard(w_rowpad, signs_out, b_out, inverse=False)
        qm = quantize_matrix(
            w_left,
            bits=bits,
            trellis_depth=trellis_depth,
            mode=mode,
            hessian=hessian,
            beam_width=beam_width,
            seed=seed,
            role=role,
            damp=damp,
            subspace_dim=b_in,
        )
        return cls(
            qm=qm,
            signs_out=signs_out,
            out_features=out_features,
            subspace_dim_out=b_out,
            bias=bias,
            compute_mode=compute_mode,
        )

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        bits: int = 3,
        trellis_depth: int = 12,
        mode: str = "mse",
        hessian: torch.Tensor | None = None,
        beam_width: int = 0,
        seed: int = 0,
        role: str = "dense",
        damp: float = 0.01,
        subspace_dim_in: int | None = None,
        subspace_dim_out: int | None = None,
        compute_mode: str = "fp32",
    ) -> DoubleHadamardTrellisLinear:
        return cls.from_weight(
            linear.weight.data,
            bias=linear.bias,
            bits=bits,
            trellis_depth=trellis_depth,
            mode=mode,
            hessian=hessian,
            beam_width=beam_width,
            seed=seed,
            role=role,
            damp=damp,
            subspace_dim_in=subspace_dim_in,
            subspace_dim_out=subspace_dim_out,
            compute_mode=compute_mode,
        )

    def dequantize(self) -> torch.Tensor:
        """Reconstruct dense FP32 weight W_hat = (U^T W_rot_q V)[:out_features, :in_features]."""
        # inner.dequantize() returns (W_rot_q V)[:, :in_features] of shape [padded_out, in_features].
        w_v = self.inner.dequantize()
        w_rec = _apply_left_hadamard(
            w_v, self.signs_out.detach().cpu(), self.subspace_dim_out, inverse=True
        )
        return w_rec[: self.out_features, :].contiguous()

    def weight_bytes(self) -> int:
        return self.inner.weight_bytes() + self.signs_out.numel()

    @property
    def effective_bpw(self) -> float:
        return (self.weight_bytes() * 8.0) / float(self.out_features * self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.inner(x)
        y_pad = signed_fwht(z, self.signs_out, self.subspace_dim_out, inverse=True)
        y = y_pad[..., : self.out_features]
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return y


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_forward_ms(
    module: nn.Module, x: torch.Tensor, warmup: int, iters: int
) -> float:
    device = x.device
    with torch.no_grad():
        for _ in range(warmup):
            _ = module(x)
        _sync_device(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = module(x)
        _sync_device(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms / float(max(1, iters))


def _mse_and_sqnr(ref: torch.Tensor, hat: torch.Tensor) -> tuple[float, float]:
    ref_f = ref.detach().to(device="cpu", dtype=torch.float32)
    hat_f = hat.detach().to(device="cpu", dtype=torch.float32)
    mse = float(torch.mean((ref_f - hat_f) ** 2).item())
    sig_pow = float(torch.mean(ref_f ** 2).item())
    sqnr_db = 10.0 * math.log10(max(sig_pow, 1e-30) / max(mse, 1e-30))
    return mse, sqnr_db


def compare_single_vs_double_hadamard(
    weight: torch.Tensor,
    bits: int = 2,
    trellis_depth: int = 10,
    seed: int = 0,
    mode: str = "mse",
    hessian: torch.Tensor | None = None,
    batch_size: int = 16,
    warmup: int = 3,
    iters: int = 10,
) -> dict[str, Any]:
    """Compare single-sided (W V^T) vs double-sided (U W V^T) Hadamard CPTC-TQIR quantization.

    Returns MSE, SQNR (dB), compression footprint, and forward latency overhead/speedup.
    """
    if weight.ndim != 2:
        raise ValueError(f"expected 2D weight tensor, got shape {tuple(weight.shape)}")
    out_features, in_features = weight.shape
    device = weight.device

    t0 = time.perf_counter()
    qm_single = quantize_matrix(
        weight,
        bits=bits,
        trellis_depth=trellis_depth,
        mode=mode,
        hessian=hessian,
        seed=seed,
    )
    single_q_ms = (time.perf_counter() - t0) * 1000.0
    single_layer = TrellisLinear(qm_single).to(device)

    t1 = time.perf_counter()
    double_layer = DoubleHadamardTrellisLinear.from_weight(
        weight,
        bits=bits,
        trellis_depth=trellis_depth,
        mode=mode,
        hessian=hessian,
        seed=seed,
    ).to(device)
    double_q_ms = (time.perf_counter() - t1) * 1000.0

    w_single = single_layer.dequantize()
    w_double = double_layer.dequantize()
    single_mse, single_sqnr = _mse_and_sqnr(weight, w_single)
    double_mse, double_sqnr = _mse_and_sqnr(weight, w_double)

    gen = torch.Generator(device="cpu").manual_seed(seed + 101)
    x = torch.randn((batch_size, in_features), generator=gen, dtype=torch.float32).to(device)
    single_fwd_ms = _time_forward_ms(single_layer, x, warmup=warmup, iters=iters)
    double_fwd_ms = _time_forward_ms(double_layer, x, warmup=warmup, iters=iters)

    overhead_ratio = double_fwd_ms / max(single_fwd_ms, 1e-9)
    relative_speedup = single_fwd_ms / max(double_fwd_ms, 1e-9)

    return {
        "shape": [out_features, in_features],
        "bits": bits,
        "trellis_depth": trellis_depth,
        "mode": mode,
        "single": {
            "mse": single_mse,
            "sqnr_db": single_sqnr,
            "quantize_ms": single_q_ms,
            "forward_ms": single_fwd_ms,
            "weight_bytes": single_layer.weight_bytes(),
        },
        "double": {
            "mse": double_mse,
            "sqnr_db": double_sqnr,
            "quantize_ms": double_q_ms,
            "forward_ms": double_fwd_ms,
            "weight_bytes": double_layer.weight_bytes(),
        },
        "single_mse": single_mse,
        "double_mse": double_mse,
        "single_sqnr_db": single_sqnr,
        "double_sqnr_db": double_sqnr,
        "mse_ratio": double_mse / max(single_mse, 1e-30),
        "sqnr_gain_db": double_sqnr - single_sqnr,
        "forward_overhead_ratio": overhead_ratio,
        "forward_overhead_pct": (overhead_ratio - 1.0) * 100.0,
        "relative_speedup": relative_speedup,
    }
