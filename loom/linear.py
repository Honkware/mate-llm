"""PyTorch TrellisLinear and TrellisQLoRALinear backed by fused Mojo kernels."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._bridge import as_f32_contiguous, get_lib
from .quantize import QuantizedMatrix, SUBSPACE_DIM, dequantize_matrix, quantize_matrix


class _TrellisLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        packed: torch.Tensor,
        tile_scales: torch.Tensor,
        lut_f32: torch.Tensor,
        lut_i8: torch.Tensor,
        signs_in: torch.Tensor,
        out_features: int,
        in_features: int,
        padded_in: int,
        bits: int,
        trellis_depth: int,
        a0: int,
        a1: int,
        i8_scale: float,
        compute_mode: str,
        subspace_dim: int,
    ) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        x2d = as_f32_contiguous(x.reshape(-1, in_features))
        batch_m = x2d.shape[0]

        if padded_in > in_features:
            x_in = F.pad(x2d, (0, padded_in - in_features)).contiguous()
        else:
            x_in = x2d

        if x.device.type != "cpu":
            raise RuntimeError("TrellisLinear requires CPU or Modular MAX GPU ops")
        else:
            y = torch.empty((batch_m, out_features), dtype=torch.float32, device=x.device)
            lib = get_lib()
            if compute_mode == "int8":
                lib.loom_trellis_linear_fwd_i8(
                    x_in.data_ptr(),
                    packed.data_ptr(),
                    tile_scales.data_ptr(),
                    lut_i8.data_ptr(),
                    float(i8_scale),
                    signs_in.data_ptr(),
                    y.data_ptr(),
                    batch_m,
                    out_features,
                    padded_in,
                    bits,
                    trellis_depth,
                    a0,
                    a1,
                )
            else:
                lib.loom_trellis_linear_fwd_f32(
                    x_in.data_ptr(),
                    packed.data_ptr(),
                    tile_scales.data_ptr(),
                    lut_f32.data_ptr(),
                    signs_in.data_ptr(),
                    y.data_ptr(),
                    batch_m,
                    out_features,
                    padded_in,
                    bits,
                    trellis_depth,
                    a0,
                    a1,
                )

        ctx.save_for_backward(packed, tile_scales, lut_f32, signs_in)
        ctx.meta = (
            orig_shape,
            orig_dtype,
            out_features,
            in_features,
            padded_in,
            bits,
            trellis_depth,
            a0,
            a1,
            subspace_dim,
        )
        out_shape = (*orig_shape[:-1], out_features)
        return y.reshape(out_shape).to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        packed, tile_scales, lut_f32, signs_in = ctx.saved_tensors
        (
            orig_shape,
            orig_dtype,
            out_features,
            in_features,
            padded_in,
            bits,
            trellis_depth,
            a0,
            a1,
            subspace_dim,
        ) = ctx.meta

        dy2d = as_f32_contiguous(grad_output.reshape(-1, out_features))
        batch_m = dy2d.shape[0]

        if grad_output.device.type != "cpu":
            raise RuntimeError("TrellisLinear backward requires CPU or Modular MAX GPU ops")
        else:
            dx_pad = torch.empty((batch_m, padded_in), dtype=torch.float32, device=grad_output.device)
            lib = get_lib()
            lib.loom_trellis_linear_bwd_dx(
                dy2d.data_ptr(),
                packed.data_ptr(),
                tile_scales.data_ptr(),
                lut_f32.data_ptr(),
                signs_in.data_ptr(),
                dx_pad.data_ptr(),
                batch_m,
                out_features,
                padded_in,
                bits,
                trellis_depth,
                a0,
                a1,
                subspace_dim,
            )

        dx = dx_pad[:, :in_features].reshape(orig_shape).to(orig_dtype)
        return (dx,) + (None,) * 15


class TrellisLinear(nn.Module):
    """Frozen CPTC-TQIR quantized linear layer with zero-materialization fwd & bwd."""

    def __init__(
        self,
        qm: QuantizedMatrix,
        bias: torch.Tensor | None = None,
        compute_mode: str = "fp32",
    ):
        super().__init__()
        if compute_mode not in ("fp32", "int8"):
            raise ValueError(f"compute_mode must be 'fp32' or 'int8', got {compute_mode!r}")
        self.out_features = qm.out_features
        self.in_features = qm.in_features
        self.padded_in = qm.padded_in
        self.bits = qm.bits
        self.trellis_depth = qm.trellis_depth
        self.a0 = qm.a0
        self.a1 = qm.a1
        self.i8_scale = qm.i8_scale
        self.role = qm.role
        self.subspace_dim = qm.subspace_dim
        self.compute_mode = compute_mode

        self.register_buffer("packed", qm.packed.contiguous())
        self.register_buffer("tile_scales", qm.tile_scales.contiguous())
        self.register_buffer("lut_f32", qm.lut_f32.contiguous())
        self.register_buffer("lut_i8", qm.lut_i8.contiguous())
        self.register_buffer("lut_e2m5", qm.lut_e2m5.contiguous())
        self.register_buffer("signs_in", qm.signs_in.contiguous())

        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)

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
        compute_mode: str = "fp32",
    ) -> TrellisLinear:
        qm = quantize_matrix(
            linear.weight.data,
            bits=bits,
            trellis_depth=trellis_depth,
            mode=mode,
            hessian=hessian,
            beam_width=beam_width,
            seed=seed,
            role=role,
        )
        return cls(qm, bias=linear.bias, compute_mode=compute_mode)

    def to_quantized_matrix(self) -> QuantizedMatrix:
        return QuantizedMatrix(
            out_features=self.out_features,
            in_features=self.in_features,
            padded_in=self.padded_in,
            bits=self.bits,
            trellis_depth=self.trellis_depth,
            a0=self.a0,
            a1=self.a1,
            i8_scale=self.i8_scale,
            packed=self.packed,
            tile_scales=self.tile_scales,
            lut_f32=self.lut_f32,
            lut_i8=self.lut_i8,
            lut_e2m5=self.lut_e2m5,
            signs_in=self.signs_in,
            role=self.role,
            subspace_dim=self.subspace_dim,
        )

    def dequantize(self) -> torch.Tensor:
        return dequantize_matrix(self.to_quantized_matrix())

    def weight_bytes(self) -> int:
        return (
            self.packed.numel()
            + self.tile_scales.numel() * 4
            + self.lut_i8.numel()
            + self.signs_in.numel()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = _TrellisLinearFn.apply(
            x,
            self.packed,
            self.tile_scales,
            self.lut_f32,
            self.lut_i8,
            self.signs_in,
            self.out_features,
            self.in_features,
            self.padded_in,
            self.bits,
            self.trellis_depth,
            self.a0,
            self.a1,
            self.i8_scale,
            self.compute_mode,
            self.subspace_dim,
        )
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return out


class TrellisQLoRALinear(nn.Module):
    """Frozen 2-4 bit CPTC-TQIR base linear + trainable low-rank LoRA adapter."""

    def __init__(
        self,
        base: TrellisLinear,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        adapter_dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank r must be positive, got {r}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False

        self.r = r
        self.alpha = alpha
        self.scaling = alpha / float(r)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.lora_A = nn.Parameter(
            torch.empty((r, base.in_features), dtype=adapter_dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((base.out_features, r), dtype=adapter_dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        x_ad = self.dropout(x).to(self.lora_A.dtype)
        lora_out = F.linear(F.linear(x_ad, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out.to(base_out.dtype)

    def total_bytes(self) -> int:
        base_b = self.base.weight_bytes()
        lora_b = (self.lora_A.numel() + self.lora_B.numel()) * self.lora_A.element_size()
        return base_b + lora_b
