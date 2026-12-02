"""Double-sided randomized Hadamard (U W V^T) CPTC-TQIR linear layer."""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ._bridge import as_f32_contiguous, get_lib
from ._hadamard import _fwht_butterfly_blocks, _get_hadamard_mat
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
    orig_dtype = x.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32

    y = x.to(work_dtype)
    sg = signs.to(device=x.device, dtype=work_dtype)
    if not inverse:
        y = y * sg
    y = _fwht_butterfly_blocks(y, block)
    if inverse:
        y = y * sg
    return y.to(orig_dtype)


def _signed_fwht_apply(
    x: torch.Tensor, signs: torch.Tensor, subspace_dim: int, inverse: bool
) -> torch.Tensor:
    """Apply signed subspace FWHT along the last dimension using Mojo on CPU float32."""
    if x.device.type == "cpu" and x.dtype == torch.float32:
        try:
            lib = get_lib()
        except (FileNotFoundError, OSError, RuntimeError):
            lib = None
        if lib is not None:
            orig_shape = x.shape
            cols = orig_shape[-1]
            x2d = as_f32_contiguous(x.reshape(-1, cols))
            sg = signs.to(device="cpu", dtype=torch.int8).contiguous()
            dst = torch.empty_like(x2d)
            lib.mate_signed_fwht_rows(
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
    h = _get_hadamard_mat(subspace_dim, signs.device, torch.float32)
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
        input_already_rotated: bool = False,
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
        self.inner = TrellisLinear(
            qm,
            bias=None,
            compute_mode=compute_mode,
            input_already_rotated=input_already_rotated,
        )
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
        dX_X: torch.Tensor | None = None,
        gptaq_alpha: float = 0.25,
        skip_input_rotation: bool = False,
        jarq_iters: int = 1,
        grad_w: torch.Tensor | None = None,
        tr_alpha: float = 0.25,
        h_g: torch.Tensor | None = None,
        df_viterbi: bool = False,
        curvetq_start: bool = False,
        xor_trellis_2b: bool = False,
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

        # Pad rows to padded_out and apply left rotation U = H_{B_out} diag(s_out) on weight device.
        # Column padding and right rotation V^T are applied once inside quantize_matrix.
        dev = weight.device
        w_f32 = weight.detach().to(device=dev, dtype=torch.float32)
        signs_out_dev = signs_out.to(device=dev)
        if padded_out > out_features:
            w_rowpad = torch.cat(
                [w_f32, torch.zeros((padded_out - out_features, in_features), dtype=torch.float32, device=dev)],
                dim=0,
            )
        else:
            w_rowpad = w_f32

        w_left = _apply_left_hadamard(w_rowpad, signs_out_dev, b_out, inverse=False)
        del w_rowpad, w_f32

        g_left: torch.Tensor | None = None
        if grad_w is not None:
            g_f32 = grad_w.detach().to(device=dev, dtype=torch.float32)
            if padded_out > out_features:
                g_rowpad = torch.cat(
                    [g_f32, torch.zeros((padded_out - out_features, in_features), dtype=torch.float32, device=dev)],
                    dim=0,
                )
            else:
                g_rowpad = g_f32
            g_left = _apply_left_hadamard(g_rowpad, signs_out_dev, b_out, inverse=False)
            del g_rowpad, g_f32

        # Rotate output Hessian H_G -> U H_G U^T for 2D Kronecker Bi-LDLQ (fixing the
        # diag(U H_G U^T) ~= const blind spot of 1D diagonal weighting).
        h_g_rot: torch.Tensor | None = None
        eff_mode = mode
        eff_hessian = hessian
        if h_g is not None:
            hg_t = h_g.detach().to(device=dev, dtype=torch.float32)
            n_out_blocks = padded_out // b_out
            if hg_t.ndim == 1:
                if hg_t.numel() != out_features:
                    raise ValueError(
                        f"1D h_g must have length {out_features}, got {hg_t.numel()}"
                    )
                d_pad = torch.ones((padded_out,), dtype=torch.float32, device=dev)
                d_pad[:out_features] = hg_t.clamp_min(1e-12)
                h_mat = _get_hadamard_mat(b_out, dev, torch.float32)
                u_blocks = h_mat.unsqueeze(0) * signs_out_dev.to(torch.float32).view(n_out_blocks, 1, b_out)
                h_g_rot = (u_blocks * d_pad.view(n_out_blocks, 1, b_out)) @ u_blocks.transpose(1, 2)
            elif hg_t.ndim == 2:
                if tuple(hg_t.shape) != (out_features, out_features):
                    raise ValueError(
                        f"2D h_g must have shape ({out_features}, {out_features}), got {tuple(hg_t.shape)}"
                    )
                if padded_out > out_features:
                    hg_pad = torch.eye(padded_out, dtype=torch.float32, device=dev)
                    hg_pad[:out_features, :out_features] = hg_t
                else:
                    hg_pad = hg_t
                tmp_hg = _apply_left_hadamard(hg_pad, signs_out_dev, b_out, inverse=False)
                h_g_rot = _apply_left_hadamard(tmp_hg.T.contiguous(), signs_out_dev, b_out, inverse=False).T.contiguous()
            elif hg_t.ndim == 3:
                # Block-diagonal [n_blocks, blk, blk] (e.g. FastKron output Hessian sketch).
                if hg_t.shape[1] == b_out and hg_t.shape[2] == b_out and hg_t.shape[0] == n_out_blocks:
                    h_mat = _get_hadamard_mat(b_out, dev, torch.float32)
                    u_blocks = h_mat.unsqueeze(0) * signs_out_dev.to(torch.float32).view(n_out_blocks, 1, b_out)
                    h_g_rot = u_blocks @ hg_t @ u_blocks.transpose(1, 2)
                else:
                    blk = hg_t.shape[1]
                    hg_pad = torch.eye(padded_out, dtype=torch.float32, device=dev)
                    for bi in range(hg_t.shape[0]):
                        r0 = bi * blk
                        r1 = min(padded_out, r0 + blk)
                        sz = r1 - r0
                        if sz > 0:
                            hg_pad[r0:r1, r0:r1] = hg_t[bi, :sz, :sz]
                    tmp_hg = _apply_left_hadamard(hg_pad, signs_out_dev, b_out, inverse=False)
                    h_g_rot = _apply_left_hadamard(tmp_hg.T.contiguous(), signs_out_dev, b_out, inverse=False).T.contiguous()
            else:
                raise ValueError(f"h_g must be 1D, 2D, or 3D, got shape {tuple(hg_t.shape)}")
            eff_mode = "ldlq"
            if eff_hessian is None:
                eff_hessian = torch.eye(in_features, dtype=torch.float32, device=dev)

        qm = quantize_matrix(
            w_left,
            bits=bits,
            trellis_depth=trellis_depth,
            mode=eff_mode,
            hessian=eff_hessian,
            beam_width=beam_width,
            seed=seed,
            role=role,
            damp=damp,
            subspace_dim=b_in,
            dX_X=dX_X,
            gptaq_alpha=gptaq_alpha,
            skip_input_rotation=skip_input_rotation,
            jarq_iters=jarq_iters,
            grad_w=g_left,
            tr_alpha=tr_alpha,
            df_viterbi=df_viterbi,
            curvetq_start=curvetq_start,
            xor_trellis_2b=xor_trellis_2b,
            h_g=h_g_rot,
            subspace_dim_out=b_out,
        )
        return cls(
            qm=qm,
            signs_out=signs_out,
            out_features=out_features,
            subspace_dim_out=b_out,
            bias=bias,
            compute_mode=compute_mode,
            input_already_rotated=skip_input_rotation,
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
        dX_X: torch.Tensor | None = None,
        gptaq_alpha: float = 0.25,
        jarq_iters: int = 1,
        grad_w: torch.Tensor | None = None,
        tr_alpha: float = 0.25,
        h_g: torch.Tensor | None = None,
        df_viterbi: bool = False,
        curvetq_start: bool = False,
        xor_trellis_2b: bool = False,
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
            dX_X=dX_X,
            gptaq_alpha=gptaq_alpha,
            skip_input_rotation=bool(getattr(linear, "input_already_rotated", False)),
            jarq_iters=jarq_iters,
            grad_w=grad_w,
            tr_alpha=tr_alpha,
            h_g=h_g,
            df_viterbi=df_viterbi,
            curvetq_start=curvetq_start,
            xor_trellis_2b=xor_trellis_2b,
        )

    @property
    def subspace_dim(self) -> int:
        return self.inner.subspace_dim

    @property
    def input_already_rotated(self) -> bool:
        return bool(getattr(self.inner, "input_already_rotated", False))

    def uses_dp4a_i8(self, out_dtype: torch.dtype) -> bool:
        return self.inner.uses_dp4a_i8(out_dtype)

    def _apply_output_fwht(self, z: torch.Tensor) -> torch.Tensor:
        if z.is_cuda and self.subspace_dim_out in (64, 128):
            from . import cuda_ext
            if cuda_ext.is_available():
                y_pad = cuda_ext.signed_fwht(
                    z, self.signs_out, self.subspace_dim_out, inverse=True, out_dtype=z.dtype
                )
                if y_pad.dtype != z.dtype:
                    y_pad = y_pad.to(z.dtype)
                y = y_pad[..., : self.out_features]
                if self.bias is not None:
                    y = y + self.bias.to(y.dtype)
                return y
        y_pad = signed_fwht(z, self.signs_out, self.subspace_dim_out, inverse=True)
        if y_pad.dtype != z.dtype:
            y_pad = y_pad.to(z.dtype)
        y = y_pad[..., : self.out_features]
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return y

    def forward_from_rotated_i8(
        self,
        x_i8: torch.Tensor,
        x_scales: torch.Tensor,
        out_dtype: torch.dtype,
        x_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z = self.inner.forward_from_rotated_i8(x_i8, x_scales, out_dtype=out_dtype, x_bias=x_bias)
        return self._apply_output_fwht(z)

    def forward_from_rotated(
        self,
        x_rot: torch.Tensor,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        z = self.inner.forward_from_rotated(x_rot, out_dtype=out_dtype)
        return self._apply_output_fwht(z)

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
        if z.is_cuda and not torch.is_grad_enabled():
            from . import cuda_ext
            if cuda_ext.is_available() and self.subspace_dim_out in (64, 128):
                y_pad = cuda_ext.signed_fwht(
                    z, self.signs_out, self.subspace_dim_out, inverse=True, out_dtype=z.dtype
                )
                if y_pad.dtype != z.dtype:
                    y_pad = y_pad.to(z.dtype)
                y = y_pad[..., : self.out_features]
                if self.bias is not None:
                    y = y + self.bias.to(y.dtype)
                return y
        y_pad = signed_fwht(z, self.signs_out, self.subspace_dim_out, inverse=True)
        if y_pad.dtype != z.dtype:
            y_pad = y_pad.to(z.dtype)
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
    return max(elapsed_ms / float(max(1, iters)), 1e-6)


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


def _select_hadamard_block_size(dim: int, block_size: int | None = None) -> int:
    """Pick the largest power-of-2 block size <= 128 dividing dim, or validate an explicit size."""
    if block_size is not None:
        b = int(block_size)
        if b < 2 or (b & (b - 1)) != 0 or dim % b != 0:
            raise ValueError(f"block_size={b} must be a power of 2 dividing dim={dim}")
        return b
    for cand in (128, 64, 32, 16, 8, 4, 2):
        if dim % cand == 0:
            return cand
    raise ValueError(f"dim={dim} is not divisible by any power-of-2 Hadamard block size")


def _resolve_hadamard_signs(
    dim: int,
    signs: torch.Tensor | np.ndarray | None,
    *,
    seed: int = 0,
) -> torch.Tensor:
    """Return a 1D int8 tensor of +/-1 signs of length dim."""
    if signs is None:
        rng = np.random.default_rng(seed)
        return torch.from_numpy(rng.choice(np.array([-1, 1], dtype=np.int8), size=dim).copy())
    if isinstance(signs, np.ndarray):
        s = torch.from_numpy(signs)
    else:
        s = signs.detach()
    s = s.reshape(-1).to(device="cpu")
    if int(s.numel()) != dim:
        raise ValueError(f"signs must have length {dim}, got {int(s.numel())}")
    return torch.where(s >= 0, torch.ones_like(s, dtype=torch.int8), -torch.ones_like(s, dtype=torch.int8))


def _find_decoder_layers_for_folding(model: nn.Module) -> nn.ModuleList | None:
    """Locate the ordered decoder block list on common Hugging Face CausalLM layouts."""
    inner = getattr(model, "model", None)
    if inner is not None:
        layers = getattr(inner, "layers", None)
        if isinstance(layers, nn.ModuleList) and len(layers) > 0:
            return layers
        dec = getattr(inner, "decoder", None)
        if dec is not None:
            layers = getattr(dec, "layers", None)
            if isinstance(layers, nn.ModuleList) and len(layers) > 0:
                return layers
    layers = getattr(model, "layers", None)
    if isinstance(layers, nn.ModuleList) and len(layers) > 0:
        return layers
    transformer = getattr(model, "transformer", None)
    if transformer is not None:
        h = getattr(transformer, "h", None)
        if isinstance(h, nn.ModuleList) and len(h) > 0:
            return h
    return None


def _is_unit_offset_rmsnorm(norm: nn.Module) -> bool:
    """Detect whether an RMSNorm applies (1 + weight) vs standard weight scaling."""
    w = getattr(norm, "weight", None)
    if not isinstance(w, torch.Tensor) or w.ndim != 1 or w.numel() == 0:
        return False
    explicit = getattr(norm, "unit_offset", None)
    if explicit is not None:
        return bool(explicit)
    with torch.no_grad():
        probe = torch.ones((1, int(w.numel())), device=w.device, dtype=w.dtype)
        try:
            out = norm(probe).reshape(-1).float()
        except Exception:
            cls_name = type(norm).__name__.lower()
            return cls_name in ("gemmarmsnorm", "gemma2rmsnorm", "gemma3rmsnorm")
        wf = w.detach().float()
        err_unit = float((out - (1.0 + wf)).abs().mean().item())
        err_std = float((out - wf).abs().mean().item())
        return err_unit < err_std


def _detect_post_norm_architecture(model: nn.Module) -> tuple[bool, str]:
    """Detect post-norm residual blocks (e.g. Gemma-4) where global R1 folding breaks invariance."""
    layers = _find_decoder_layers_for_folding(model)
    post_norm_attrs = (
        "post_feedforward_layernorm",
        "pre_feedforward_layernorm",
        "post_mlp_layernorm",
        "post_self_attn_layernorm",
    )
    if layers is not None:
        for layer in layers:
            for attr in post_norm_attrs:
                if hasattr(layer, attr) and getattr(layer, attr) is not None:
                    return True, f"decoder layer has post-norm attribute '{attr}'"
    cfg = getattr(model, "config", None)
    model_type = str(getattr(cfg, "model_type", "") or "").lower()
    if model_type.startswith(("gemma2", "gemma3", "gemma4")):
        return True, f"model_type '{model_type}' uses post-norm residual blocks"
    return False, ""


def _collect_attn_readers(layer: nn.Module) -> list[nn.Linear]:
    readers: list[nn.Linear] = []
    for branch_name in ("self_attn", "attn"):
        branch = getattr(layer, branch_name, None)
        if branch is not None:
            for pname in ("q_proj", "k_proj", "v_proj", "qkv_proj"):
                mod = getattr(branch, pname, None)
                if isinstance(mod, nn.Linear):
                    readers.append(mod)
    lin_attn = getattr(layer, "linear_attn", None)
    if lin_attn is not None:
        for pname in (
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_a",
            "in_proj_b",
            "in_proj_qkvz",
            "in_proj_ba",
        ):
            mod = getattr(lin_attn, pname, None)
            if isinstance(mod, nn.Linear):
                readers.append(mod)
    return readers


def _collect_mlp_readers(layer: nn.Module) -> list[nn.Linear]:
    readers: list[nn.Linear] = []
    mlp = getattr(layer, "mlp", None)
    if mlp is None:
        return readers
    for pname in ("gate_proj", "up_proj", "gate_up_proj", "gate", "shared_expert_gate"):
        mod = getattr(mlp, pname, None)
        if isinstance(mod, nn.Linear):
            readers.append(mod)
    shared = getattr(mlp, "shared_expert", None)
    if shared is not None:
        for pname in ("gate_proj", "up_proj", "gate_up_proj"):
            mod = getattr(shared, pname, None)
            if isinstance(mod, nn.Linear):
                readers.append(mod)
    experts = getattr(mlp, "experts", None)
    if isinstance(experts, (nn.ModuleList, list)):
        for exp in experts:
            for pname in ("gate_proj", "up_proj", "gate_up_proj"):
                mod = getattr(exp, pname, None)
                if isinstance(mod, nn.Linear):
                    readers.append(mod)
    return readers


def _collect_residual_writers(layer: nn.Module) -> list[nn.Linear]:
    writers: list[nn.Linear] = []
    for branch_name in ("self_attn", "attn"):
        branch = getattr(layer, branch_name, None)
        if branch is not None:
            o_proj = getattr(branch, "o_proj", None)
            if isinstance(o_proj, nn.Linear):
                writers.append(o_proj)
    lin_attn = getattr(layer, "linear_attn", None)
    if lin_attn is not None:
        out_proj = getattr(lin_attn, "out_proj", None)
        if isinstance(out_proj, nn.Linear):
            writers.append(out_proj)
    mlp = getattr(layer, "mlp", None)
    if mlp is not None:
        down_proj = getattr(mlp, "down_proj", None)
        if isinstance(down_proj, nn.Linear):
            writers.append(down_proj)
        shared = getattr(mlp, "shared_expert", None)
        if shared is not None:
            sd = getattr(shared, "down_proj", None)
            if isinstance(sd, nn.Linear):
                writers.append(sd)
        experts = getattr(mlp, "experts", None)
        if isinstance(experts, (nn.ModuleList, list)):
            for exp in experts:
                ed = getattr(exp, "down_proj", None)
                if isinstance(ed, nn.Linear):
                    writers.append(ed)
    return writers


def _absorb_rmsnorm_into_linears(norm: nn.Module, linears: list[nn.Linear]) -> bool:
    """Fold an RMSNorm weight vector into downstream linear input columns and reset norm to 1.0."""
    w = getattr(norm, "weight", None)
    if not isinstance(w, torch.Tensor) or w.ndim != 1 or not linears:
        return False
    unit_offset = _is_unit_offset_rmsnorm(norm)
    with torch.no_grad():
        scale = (1.0 + w.detach().to(torch.float64)) if unit_offset else w.detach().to(torch.float64)
        for lin in linears:
            if lin.weight.shape[1] != scale.numel():
                continue
            s_dev = scale.to(device=lin.weight.device)
            n_rows = lin.weight.shape[0]
            for r0 in range(0, n_rows, 4096):
                r1 = min(r0 + 4096, n_rows)
                w_chunk = lin.weight[r0:r1].detach().to(torch.float64)
                lin.weight[r0:r1].copy_((w_chunk * s_dev.unsqueeze(0)).to(dtype=lin.weight.dtype))
        if unit_offset:
            w.zero_()
        else:
            w.fill_(1.0)
    return True


def _right_rotate_weight(w: torch.Tensor, signs: torch.Tensor, block_size: int) -> torch.Tensor:
    """Compute W @ Q where Q = diag(signs) H_block using chunked float64 intermediates."""
    n_rows = w.shape[0]
    s_dev = signs.to(device=w.device)
    if n_rows <= 4096:
        w_f64 = w.detach().to(torch.float64)
        return _fwht_torch_subspace_typed(w_f64, s_dev, block_size, inverse=False).to(dtype=w.dtype)
    out = torch.empty_like(w)
    for r0 in range(0, n_rows, 4096):
        r1 = min(r0 + 4096, n_rows)
        w_f64 = w[r0:r1].detach().to(torch.float64)
        out[r0:r1].copy_(_fwht_torch_subspace_typed(w_f64, s_dev, block_size, inverse=False).to(dtype=w.dtype))
    return out


def _left_rotate_weight_transpose(
    w: torch.Tensor, signs: torch.Tensor, block_size: int
) -> torch.Tensor:
    """Compute Q^T @ W where Q = diag(signs) H_block using chunked float64 intermediates."""
    n_cols = w.shape[1]
    s_dev = signs.to(device=w.device)
    if n_cols <= 4096:
        wt_f64 = w.detach().transpose(0, 1).contiguous().to(torch.float64)
        rot_t = _fwht_torch_subspace_typed(wt_f64, s_dev, block_size, inverse=False)
        return rot_t.transpose(0, 1).contiguous().to(dtype=w.dtype)
    out = torch.empty_like(w)
    for c0 in range(0, n_cols, 4096):
        c1 = min(c0 + 4096, n_cols)
        wt_f64 = w[:, c0:c1].detach().transpose(0, 1).contiguous().to(torch.float64)
        rot_t = _fwht_torch_subspace_typed(wt_f64, s_dev, block_size, inverse=False)
        out[:, c0:c1].copy_(rot_t.transpose(0, 1).contiguous().to(dtype=w.dtype))
    return out


def _find_embed_and_head(
    model: nn.Module,
) -> tuple[nn.Embedding | None, nn.Module | None, nn.Linear | None]:
    inner = getattr(model, "model", None)
    embed = getattr(inner, "embed_tokens", None) if inner is not None else getattr(model, "embed_tokens", None)
    if not isinstance(embed, nn.Embedding):
        embed = None
    final_norm = getattr(inner, "norm", None) if inner is not None else getattr(model, "norm", None)
    lm_head = getattr(model, "lm_head", None)
    if not isinstance(lm_head, nn.Linear):
        lm_head = None
    return embed, final_norm, lm_head


def fold_residual_hadamard(
    model: nn.Module,
    signs: torch.Tensor | np.ndarray | None = None,
    *,
    force: bool = False,
    block_size: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Fold a global block-signed Hadamard rotation Q = diag(s) H_B into the residual stream (QuaRot R1).

    Absorbs pre-norm RMSNorm weights into downstream linear layers so RMSNorm becomes
    rotation-invariant, folds Q^T on the left of residual writers (o_proj, down_proj,
    linear_attn.out_proj) and Q on the right of residual readers (q/k/v, gate/up,
    in_proj_*, lm_head, MoE routers) and embed_tokens. Marks residual readers with
    input_already_rotated=True so runtime input FWHT can be skipped.

    Applies the LIRQuant guardrail: post-norm architectures (such as Gemma-4 where
    post_attention_layernorm / post_feedforward_layernorm sit before residual adds)
    are automatically skipped unless force=True.
    """
    is_post_norm, detail = _detect_post_norm_architecture(model)
    if is_post_norm and not force:
        return {
            "applied": False,
            "skipped": True,
            "reason": "post_norm_guardrail",
            "detail": detail,
            "writers_folded": 0,
            "readers_folded": 0,
            "norms_absorbed": 0,
        }

    layers = _find_decoder_layers_for_folding(model)
    embed, final_norm, lm_head = _find_embed_and_head(model)

    hidden_size: int | None = None
    if embed is not None:
        hidden_size = int(embed.weight.shape[1])
    elif final_norm is not None and isinstance(getattr(final_norm, "weight", None), torch.Tensor):
        hidden_size = int(final_norm.weight.numel())
    elif lm_head is not None:
        hidden_size = int(lm_head.in_features)
    if hidden_size is None:
        raise ValueError("could not determine model hidden_size for residual Hadamard folding")

    b = _select_hadamard_block_size(hidden_size, block_size=block_size)
    s = _resolve_hadamard_signs(hidden_size, signs, seed=seed)

    # Untie lm_head from embed_tokens before absorbing final_norm into lm_head.
    if (
        embed is not None
        and lm_head is not None
        and embed.weight.data_ptr() == lm_head.weight.data_ptr()
    ):
        lm_head.weight = nn.Parameter(lm_head.weight.detach().clone(), requires_grad=False)

    norms_absorbed = 0
    readers_folded = 0
    writers_folded = 0
    seen_readers: set[int] = set()
    seen_writers: set[int] = set()

    with torch.no_grad():
        if embed is not None:
            embed.weight.copy_(_right_rotate_weight(embed.weight, s, b))

        if layers is not None:
            for layer in layers:
                attn_readers = _collect_attn_readers(layer)
                mlp_readers = _collect_mlp_readers(layer)
                writers = _collect_residual_writers(layer)

                in_norm = getattr(layer, "input_layernorm", None)
                if in_norm is not None and _absorb_rmsnorm_into_linears(in_norm, attn_readers):
                    norms_absorbed += 1

                mlp_norm = getattr(layer, "post_attention_layernorm", None)
                if mlp_norm is not None and _absorb_rmsnorm_into_linears(mlp_norm, mlp_readers):
                    norms_absorbed += 1

                for lin in attn_readers + mlp_readers:
                    if id(lin) in seen_readers or lin.in_features != hidden_size:
                        continue
                    lin.weight.copy_(_right_rotate_weight(lin.weight, s, b))
                    lin.input_already_rotated = True
                    seen_readers.add(id(lin))
                    readers_folded += 1

                for lin in writers:
                    if id(lin) in seen_writers or lin.out_features != hidden_size:
                        continue
                    lin.weight.copy_(_left_rotate_weight_transpose(lin.weight, s, b))
                    if lin.bias is not None and lin.bias.numel() == hidden_size:
                        lin.bias.copy_(_right_rotate_weight(lin.bias.unsqueeze(0), s, b).squeeze(0))
                    seen_writers.add(id(lin))
                    writers_folded += 1

        if final_norm is not None and lm_head is not None:
            if _absorb_rmsnorm_into_linears(final_norm, [lm_head]):
                norms_absorbed += 1
        if lm_head is not None and id(lm_head) not in seen_readers and lm_head.in_features == hidden_size:
            lm_head.weight.copy_(_right_rotate_weight(lm_head.weight, s, b))
            lm_head.input_already_rotated = True
            seen_readers.add(id(lm_head))
            readers_folded += 1

    prev_meta = dict(getattr(model, "_mate_folded_hadamard", {}) or {})
    prev_meta.update(
        {
            "r1": True,
            "r1_block_size": b,
            "r1_hidden_size": hidden_size,
            "r1_writers_folded": writers_folded,
            "r1_readers_folded": readers_folded,
            "r1_norms_absorbed": norms_absorbed,
        }
    )
    model._mate_folded_hadamard = prev_meta

    return {
        "applied": True,
        "skipped": False,
        "reason": None,
        "block_size": b,
        "hidden_size": hidden_size,
        "writers_folded": writers_folded,
        "readers_folded": readers_folded,
        "norms_absorbed": norms_absorbed,
    }


def _is_k_eq_v_attention(attn: nn.Module, model: nn.Module) -> bool:
    """Return True if an attention layer shares keys as values (Gemma-4 k_eq_v)."""
    v_proj = getattr(attn, "v_proj", None)
    if v_proj is None or not isinstance(v_proj, nn.Linear):
        return True
    if bool(getattr(attn, "use_alternative_attention", False)):
        return True
    if bool(getattr(attn, "k_eq_v", False)) or bool(getattr(attn, "use_k_eq_v", False)):
        return True
    k_proj = getattr(attn, "k_proj", None)
    if isinstance(k_proj, nn.Linear) and v_proj.weight.data_ptr() == k_proj.weight.data_ptr():
        return True
    cfg = getattr(model, "config", None)
    if bool(getattr(cfg, "attention_k_eq_v", False)) and getattr(attn, "is_sliding", True) is False:
        return True
    return False


def fold_vo_head_hadamard(
    model: nn.Module,
    signs: torch.Tensor | np.ndarray | None = None,
    *,
    block_size: int | None = None,
    seed: int = 1,
) -> dict[str, Any]:
    """Fold per-head orthogonal Hadamard R_2 into attention V and O projections (QuaRot R2).

    Applies W_v_new = (I_nkv (x) R_2^T) W_v and W_o_new = W_o (I_nq (x) R_2), supporting
    GQA natively and automatically skipping Gemma-4 k_eq_v layers where values share
    RoPE-rotated keys.
    """
    cfg = getattr(model, "config", None)
    layers_folded = 0
    layers_skipped_k_eq_v = 0
    layers_skipped_other = 0
    folded_head_dims: list[int] = []

    attn_modules: list[nn.Module] = []
    layers = _find_decoder_layers_for_folding(model)
    if layers is not None:
        for layer in layers:
            for attr in ("self_attn", "attn"):
                mod = getattr(layer, attr, None)
                if mod is not None:
                    attn_modules.append(mod)
                    break
    else:
        for mod in model.modules():
            if hasattr(mod, "o_proj") and (hasattr(mod, "v_proj") or hasattr(mod, "k_proj")):
                attn_modules.append(mod)

    with torch.no_grad():
        for idx, attn in enumerate(attn_modules):
            o_proj = getattr(attn, "o_proj", None)
            if not isinstance(o_proj, nn.Linear):
                layers_skipped_other += 1
                continue
            if _is_k_eq_v_attention(attn, model):
                layers_skipped_k_eq_v += 1
                continue
            # Skip if a weighted v_norm sits between v_proj and attention output.
            v_norm = getattr(attn, "v_norm", None)
            if v_norm is not None and isinstance(getattr(v_norm, "weight", None), torch.Tensor):
                layers_skipped_other += 1
                continue
            # Skip gated-attention layers (e.g. Qwen3.5/Qwen3.8) where q_proj emits
            # [Q, gate] (out_features == 2 * o_proj.in_features) and elementwise
            # sigmoid(gate) sits between V-attention and o_proj (breaks R2 invariance).
            q_proj = getattr(attn, "q_proj", None)
            if (
                (isinstance(q_proj, nn.Linear) and q_proj.out_features == 2 * o_proj.in_features)
                or bool(getattr(attn, "attn_output_gate", False))
                or bool(getattr(cfg, "attn_output_gate", False))
            ):
                layers_skipped_other += 1
                continue

            v_proj = attn.v_proj
            assert isinstance(v_proj, nn.Linear)

            d_head = getattr(attn, "head_dim", None)
            if d_head is None and cfg is not None:
                d_head = getattr(cfg, "head_dim", None)
            if d_head is None:
                n_q_attr = getattr(attn, "num_heads", None) or getattr(
                    cfg, "num_attention_heads", None
                )
                if n_q_attr is not None and o_proj.in_features % int(n_q_attr) == 0:
                    d_head = o_proj.in_features // int(n_q_attr)
            if d_head is None or d_head < 2:
                layers_skipped_other += 1
                continue
            d_head = int(d_head)
            if v_proj.out_features % d_head != 0 or o_proj.in_features % d_head != 0:
                layers_skipped_other += 1
                continue

            b = _select_hadamard_block_size(d_head, block_size=block_size)
            s = _resolve_hadamard_signs(d_head, signs, seed=seed + idx)

            n_kv = v_proj.out_features // d_head
            n_q = o_proj.in_features // d_head

            # W_v_new = (I_nkv (x) R_2^T) W_v.
            wv = v_proj.weight.detach().to(torch.float64).reshape(n_kv, d_head, v_proj.in_features)
            wv_t = wv.transpose(1, 2).contiguous()
            wv_rot_t = _fwht_torch_subspace_typed(
                wv_t, s.to(device=wv_t.device), b, inverse=False
            )
            wv_new = wv_rot_t.transpose(1, 2).contiguous().reshape(v_proj.out_features, v_proj.in_features)
            v_proj.weight.copy_(wv_new.to(dtype=v_proj.weight.dtype))

            if v_proj.bias is not None:
                bv = v_proj.bias.detach().to(torch.float64).reshape(n_kv, d_head)
                bv_new = _fwht_torch_subspace_typed(
                    bv, s.to(device=bv.device), b, inverse=False
                ).reshape(v_proj.out_features)
                v_proj.bias.copy_(bv_new.to(dtype=v_proj.bias.dtype))

            # W_o_new = W_o (I_nq (x) R_2).
            wo = o_proj.weight.detach().to(torch.float64).reshape(o_proj.out_features, n_q, d_head)
            wo_new = _fwht_torch_subspace_typed(
                wo, s.to(device=wo.device), b, inverse=False
            ).reshape(o_proj.out_features, o_proj.in_features)
            o_proj.weight.copy_(wo_new.to(dtype=o_proj.weight.dtype))

            layers_folded += 1
            folded_head_dims.append(d_head)

    prev_meta = dict(getattr(model, "_mate_folded_hadamard", {}) or {})
    prev_meta.update(
        {
            "r2": layers_folded > 0,
            "r2_layers_folded": layers_folded,
            "r2_layers_skipped_k_eq_v": layers_skipped_k_eq_v,
        }
    )
    model._mate_folded_hadamard = prev_meta

    return {
        "applied": layers_folded > 0,
        "layers_folded": layers_folded,
        "layers_skipped_k_eq_v": layers_skipped_k_eq_v,
        "layers_skipped_other": layers_skipped_other,
        "head_dims": sorted(set(folded_head_dims)),
    }


def fold_gemma4_k_eq_v_compact_weights(
    model: nn.Module,
    *,
    rot_dim: int | None = None,
    permute_o_proj: bool = False,
) -> dict[str, Any]:
    """Fold unrotated k_norm weights into q_norm for lossless Gemma-4 k_eq_v compact KV.

    On Gemma-4 global attention layers where keys and values share the same projection
    (``k_eq_v``), partial RoPE rotates ``[:rot_dim]`` while ``[rot_dim:]`` remains unrotated.
    Folding ``k_norm``'s unrotated gain ``w_U`` into ``q_norm``'s unrotated gain (and setting
    ``k_norm``'s unrotated gain to identity, handling unit-offset Gemma RMSNorm ``1 + w``)
    preserves ``<q_U, k_U>`` bit-identically while making the unrotated K and V channels
    identical so only ``[k_rot, shared_unrot, v_rot]`` (``head_dim + rot_dim`` elements,
    e.g. 640 for ``head_dim=512, rot_dim=128``) needs to be stored in the KV cache.

    When ``permute_o_proj=True``, each head's columns in ``o_proj.weight`` are also permuted
    by ``[rot_dim..head_dim-1, 0..rot_dim-1]`` so ``V`` can be read as a single contiguous
    slice ``row[rot_dim : head_dim + rot_dim]`` without runtime reordering.
    """
    cfg = getattr(model, "config", None)
    layers_folded = 0
    layers_skipped_non_k_eq_v = 0
    layers_skipped_other = 0
    folded_rot_dims: list[int] = []
    folded_compact_dims: list[int] = []

    attn_modules: list[nn.Module] = []
    layers = _find_decoder_layers_for_folding(model)
    if layers is not None:
        for layer in layers:
            for attr in ("self_attn", "attn"):
                mod = getattr(layer, attr, None)
                if mod is not None:
                    attn_modules.append(mod)
                    break
    else:
        for mod in model.modules():
            if hasattr(mod, "o_proj") and hasattr(mod, "k_proj"):
                attn_modules.append(mod)

    with torch.no_grad():
        for attn in attn_modules:
            if not _is_k_eq_v_attention(attn, model):
                layers_skipped_non_k_eq_v += 1
                continue

            q_norm = getattr(attn, "q_norm", None)
            k_norm = getattr(attn, "k_norm", None)
            q_w = getattr(q_norm, "weight", None) if q_norm is not None else None
            k_w = getattr(k_norm, "weight", None) if k_norm is not None else None
            if not isinstance(q_w, torch.Tensor) or not isinstance(k_w, torch.Tensor):
                layers_skipped_other += 1
                continue
            if q_w.ndim != 1 or k_w.ndim != 1 or q_w.shape != k_w.shape:
                layers_skipped_other += 1
                continue

            d_head = int(q_w.shape[0])
            if d_head < 2:
                layers_skipped_other += 1
                continue

            if rot_dim is not None:
                d_rot = int(rot_dim)
            else:
                d_rot_cand = (
                    getattr(attn, "rotary_ndims", None)
                    or getattr(attn, "rot_dim", None)
                    or (getattr(cfg, "global_rotary_dim", None) if cfg is not None else None)
                    or (getattr(cfg, "rotary_dim", None) if cfg is not None else None)
                )
                d_rot = int(d_rot_cand) if isinstance(d_rot_cand, int) and d_rot_cand > 0 else (d_head // 4)

            if d_rot <= 0 or d_rot >= d_head:
                layers_skipped_other += 1
                continue

            q_unit_off = _is_unit_offset_rmsnorm(q_norm)
            k_unit_off = _is_unit_offset_rmsnorm(k_norm)

            q_gain = q_w.detach().to(torch.float64)
            k_gain = k_w.detach().to(torch.float64)
            if q_unit_off:
                q_gain = q_gain + 1.0
            if k_unit_off:
                k_gain = k_gain + 1.0

            q_gain_new = q_gain.clone()
            q_gain_new[d_rot:] = q_gain[d_rot:] * k_gain[d_rot:]

            k_gain_new = k_gain.clone()
            k_gain_new[d_rot:] = 1.0

            q_w_new = (q_gain_new - 1.0) if q_unit_off else q_gain_new
            k_w_new = (k_gain_new - 1.0) if k_unit_off else k_gain_new
            q_w.copy_(q_w_new.to(dtype=q_w.dtype))
            k_w.copy_(k_w_new.to(dtype=k_w.dtype))

            if permute_o_proj:
                o_proj = getattr(attn, "o_proj", None)
                if isinstance(o_proj, nn.Linear) and o_proj.in_features % d_head == 0:
                    n_q = o_proj.in_features // d_head
                    perm = torch.cat(
                        (
                            torch.arange(d_rot, d_head, device=o_proj.weight.device, dtype=torch.long),
                            torch.arange(0, d_rot, device=o_proj.weight.device, dtype=torch.long),
                        )
                    )
                    wo = o_proj.weight.detach().reshape(o_proj.out_features, n_q, d_head)
                    wo_perm = wo.index_select(2, perm).contiguous().reshape(o_proj.out_features, o_proj.in_features)
                    o_proj.weight.copy_(wo_perm)

            layers_folded += 1
            folded_rot_dims.append(d_rot)
            folded_compact_dims.append(d_head + d_rot)

    meta = {
        "applied": layers_folded > 0,
        "layers_folded": layers_folded,
        "layers_skipped_non_k_eq_v": layers_skipped_non_k_eq_v,
        "layers_skipped_other": layers_skipped_other,
        "rot_dims": sorted(set(folded_rot_dims)),
        "compact_dims": sorted(set(folded_compact_dims)),
        "o_proj_permuted": bool(permute_o_proj),
    }
    model._mate_gemma4_compact_kv = meta
    return meta


def _find_norm_consumers(model: nn.Module, norm_name: str) -> list[nn.Linear]:
    """Resolve the linear layers immediately consuming a named RMSNorm."""
    if norm_name in ("model.norm", "norm", "transformer.ln_f"):
        lm_head = getattr(model, "lm_head", None)
        return [lm_head] if isinstance(lm_head, nn.Linear) else []

    if "." not in norm_name:
        return []
    parent_name, attr = norm_name.rsplit(".", 1)
    try:
        parent = model.get_submodule(parent_name)
    except AttributeError:
        return []

    if attr == "input_layernorm":
        return _collect_attn_readers(parent)
    if attr in ("post_attention_layernorm", "pre_feedforward_layernorm"):
        # On post-norm blocks (e.g. Gemma-4), pre_feedforward_layernorm feeds MLP,
        # whereas post_attention_layernorm sits after o_proj and has no linear consumer.
        if attr == "post_attention_layernorm" and hasattr(parent, "pre_feedforward_layernorm"):
            return []
        return _collect_mlp_readers(parent)
    return []


def fold_awq_input_scales(
    model: nn.Module,
    scales_map: dict[str, torch.Tensor],
) -> dict[str, int]:
    """Fold per-channel AWQ/SINQ input scales into RMSNorm->linear and up_proj->down_proj pairs.

    For an RMSNorm key (e.g. 'model.layers.0.input_layernorm', 'model.norm'):
        norm_weight_new = norm_weight / s        (standard RMSNorm)
        norm_weight_new = (1 + w) / s - 1        (Gemma-style 1 + w RMSNorm)
        W_next_new[:, c] = W_next[:, c] * s[c]
    For an MLP up/down key (e.g. 'model.layers.0.mlp.down_proj'):
        W_up_new[c, :] = W_up[c, :] / s[c]
        W_down_new[:, c] = W_down[:, c] * s[c]
    """
    embed, _, lm_head = _find_embed_and_head(model)
    norms_folded = 0
    up_down_folded = 0
    linears_scaled = 0

    with torch.no_grad():
        for name, raw_s in scales_map.items():
            s = raw_s.detach().to(torch.float64).reshape(-1)
            if s.numel() == 0:
                continue
            s = torch.where(s.abs() < 1e-8, torch.ones_like(s), s)

            try:
                mod = model.get_submodule(name)
            except AttributeError:
                continue

            leaf = name.rsplit(".", 1)[-1]
            if leaf in ("down_proj", "up_proj") and "." in name:
                parent_name = name.rsplit(".", 1)[0]
                parent = model.get_submodule(parent_name)
                up_proj = getattr(parent, "up_proj", None)
                down_proj = getattr(parent, "down_proj", None)
                if not isinstance(up_proj, nn.Linear) or not isinstance(down_proj, nn.Linear):
                    continue
                if up_proj.out_features != s.numel() or down_proj.in_features != s.numel():
                    raise ValueError(
                        f"scale length {s.numel()} does not match up_proj/down_proj dim "
                        f"({up_proj.out_features}/{down_proj.in_features}) at {name}"
                    )
                s_up = s.to(device=up_proj.weight.device)
                up_proj.weight.copy_(
                    (up_proj.weight.detach().to(torch.float64) / s_up.unsqueeze(1)).to(
                        dtype=up_proj.weight.dtype
                    )
                )
                if up_proj.bias is not None:
                    up_proj.bias.copy_(
                        (up_proj.bias.detach().to(torch.float64) / s_up).to(
                            dtype=up_proj.bias.dtype
                        )
                    )
                s_dn = s.to(device=down_proj.weight.device)
                down_proj.weight.copy_(
                    (down_proj.weight.detach().to(torch.float64) * s_dn.unsqueeze(0)).to(
                        dtype=down_proj.weight.dtype
                    )
                )
                up_down_folded += 1
                linears_scaled += 2
                continue

            w = getattr(mod, "weight", None)
            if not isinstance(w, torch.Tensor) or w.ndim != 1:
                continue
            consumers = _find_norm_consumers(model, name)
            if not consumers:
                continue
            if w.numel() != s.numel():
                raise ValueError(
                    f"scale length {s.numel()} does not match norm weight length {w.numel()} at {name}"
                )

            if (
                embed is not None
                and lm_head is not None
                and lm_head in consumers
                and embed.weight.data_ptr() == lm_head.weight.data_ptr()
            ):
                lm_head.weight = nn.Parameter(lm_head.weight.detach().clone(), requires_grad=False)

            unit_offset = _is_unit_offset_rmsnorm(mod)
            s_norm = s.to(device=w.device)
            wf = w.detach().to(torch.float64)
            if unit_offset:
                w_new = (1.0 + wf) / s_norm - 1.0
            else:
                w_new = wf / s_norm
            w.copy_(w_new.to(dtype=w.dtype))

            for lin in consumers:
                if lin.in_features != s.numel():
                    continue
                s_lin = s.to(device=lin.weight.device)
                lin.weight.copy_(
                    (lin.weight.detach().to(torch.float64) * s_lin.unsqueeze(0)).to(
                        dtype=lin.weight.dtype
                    )
                )
                linears_scaled += 1
            norms_folded += 1

    return {
        "norms_folded": norms_folded,
        "up_down_folded": up_down_folded,
        "linears_scaled": linears_scaled,
    }

