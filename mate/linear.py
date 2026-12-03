"""PyTorch TrellisLinear and TrellisQLoRALinear backed by fused Mojo kernels."""
from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import cuda_ext
from ._bridge import (
    as_f32_contiguous,
    get_lib,
    get_max_gpu_ops,
    hrq_available,
    hrq_gemv_pool,
    hrq_repack,
)
from ._hadamard import _HADAMARD_CACHE, _fwht_torch_subspace, _get_hadamard_mat
from ._int8 import Int8Linear
from ._trellis_dispatch import (
    _DECODE_SCRATCH,
    _DP4A_BITS,
    _GEMV_CFG_CACHE,
    _PREFILL_CHUNK_TILES,
    _STATE_VALS_CACHE,
    _USE_GEMV_V1,
    _USE_GEMV_V2,
    _build_state_vals_1024,
    _get_decode_scratch,
    _get_gemv_cfg,
    _gpu_fallback_bwd_dx,
    _gpu_fallback_fwd,
    _gpu_max_prefill_bwd_dx,
    _gpu_max_prefill_fwd,
    _gpu_tile_decode_chunk,
    _parse_dp4a_bits,
    trellis_linear_rotated_fwd,
)
from .cptc import IH4_DP4A_MULT, is_poly_alu_lut
from .quantize import (
    HRQMatrix,
    HRQ_GROUP_SIZE,
    QuantizedMatrix,
    SUBSPACE_DIM,
    dequantize_hrq_weight,
    dequantize_matrix,
    hrq_format_bits,
    hrq_format_name,
    quantize_hrq_weight,
    quantize_matrix,
)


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
        op_cfg: torch.Tensor,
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
        poly_alu: bool | None = None,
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
            if (
                x.device.type == "cuda"
                and batch_m < 16
                and 8 <= trellis_depth <= 16
                and 1 <= bits <= 6
                and subspace_dim in (64, 128)
                and cuda_ext.is_available()
            ):
                x_rot = cuda_ext.signed_fwht(x_in, signs_in, subspace_dim, False)
            else:
                x_rot = _fwht_torch_subspace(
                    x_in, signs_in, subspace_dim, inverse=False
                ).contiguous()
            y = trellis_linear_rotated_fwd(
                x_rot,
                packed,
                tile_scales,
                lut_f32,
                out_features=out_features,
                padded_in=padded_in,
                bits=bits,
                trellis_depth=trellis_depth,
                a0=a0,
                a1=a1,
                subspace_dim=subspace_dim,
                op_cfg=op_cfg,
                out_dtype=torch.float32,
                poly_alu=poly_alu,
                allow_fast_cuda_gemv=False,
                force_v1_cuda_gemv=True,
            )
        else:
            try:
                lib = get_lib()
            except (FileNotFoundError, OSError, RuntimeError):
                lib = None
            if lib is None:
                y = _gpu_fallback_fwd(
                    x_in,
                    packed,
                    tile_scales,
                    lut_f32,
                    signs_in,
                    out_features,
                    padded_in,
                    bits,
                    trellis_depth,
                    a0,
                    a1,
                    subspace_dim,
                    poly_alu=poly_alu,
                )
            elif compute_mode == "int8" and not poly_alu:
                y = torch.empty((batch_m, out_features), dtype=torch.float32, device=x.device)
                lib.mate_trellis_linear_fwd_i8(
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
                    subspace_dim,
                )
            else:
                y = torch.empty((batch_m, out_features), dtype=torch.float32, device=x.device)
                lib.mate_trellis_linear_fwd_f32(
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
                    subspace_dim,
                )

        ctx.save_for_backward(packed, tile_scales, lut_f32, signs_in, op_cfg)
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
            poly_alu,
        )
        out_shape = (*orig_shape[:-1], out_features)
        return y.reshape(out_shape).to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        packed, tile_scales, lut_f32, signs_in, op_cfg = ctx.saved_tensors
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
            poly_alu,
        ) = ctx.meta

        dy2d = as_f32_contiguous(grad_output.reshape(-1, out_features))
        batch_m = dy2d.shape[0]

        if grad_output.device.type != "cpu":
            max_ops = get_max_gpu_ops()
            if (
                max_ops is not None
                and batch_m >= 16
                and trellis_depth <= 10
                and subspace_dim in (64, 128)
                and (padded_in // subspace_dim) <= _PREFILL_CHUNK_TILES
                and hasattr(max_ops, "mate_cptc_decode_tiles")
            ):
                dx_rot = _gpu_max_prefill_bwd_dx(
                    max_ops, dy2d, packed, tile_scales, lut_f32,
                    out_features, padded_in, bits, trellis_depth, a0, a1, subspace_dim,
                )
                dx_pad = _fwht_torch_subspace(dx_rot, signs_in, subspace_dim, inverse=True)
            elif (
                max_ops is not None
                and hasattr(max_ops, "mate_trellis_linear_bwd_dx")
                and subspace_dim in (64, 128)
            ):
                dx_rot = torch.empty((batch_m, padded_in), dtype=torch.float32, device=grad_output.device)
                max_ops.mate_trellis_linear_bwd_dx[{"subspace_dim": subspace_dim}](
                    dx_rot, dy2d, packed, tile_scales, lut_f32, op_cfg,
                )
                dx_pad = _fwht_torch_subspace(dx_rot, signs_in, subspace_dim, inverse=True)
            else:
                dx_pad = _gpu_fallback_bwd_dx(
                    dy2d, packed, tile_scales, lut_f32, signs_in,
                    out_features, padded_in, bits, trellis_depth, a0, a1, subspace_dim,
                    poly_alu=poly_alu,
                )
        else:
            dx_pad = torch.empty((batch_m, padded_in), dtype=torch.float32, device=grad_output.device)
            lib = get_lib()
            lib.mate_trellis_linear_bwd_dx(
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
        return (dx,) + (None,) * 17


class TrellisLinear(nn.Module):
    """Frozen CPTC-TQIR quantized linear layer with zero-materialization fwd & bwd."""

    def __init__(
        self,
        qm: QuantizedMatrix,
        bias: torch.Tensor | None = None,
        compute_mode: str = "fp32",
        svh: torch.Tensor | None = None,
        input_already_rotated: bool = False,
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
        self.input_already_rotated = bool(input_already_rotated)
        self._batched_mode_by_bucket: dict[int, str] | None = None

        self.register_buffer("packed", qm.packed.contiguous())
        self.register_buffer("tile_scales", qm.tile_scales.contiguous())
        self.register_buffer("lut_f32", qm.lut_f32.contiguous())
        self.register_buffer("lut_i8", qm.lut_i8.contiguous())
        self.register_buffer("lut_e2m5", qm.lut_e2m5.contiguous())
        self.register_buffer("signs_in", qm.signs_in.contiguous())
        if svh is not None:
            if svh.ndim != 1 or int(svh.numel()) != qm.out_features:
                raise ValueError(
                    f"svh must have shape ({qm.out_features},), got {tuple(svh.shape)}"
                )
            self.register_buffer(
                "svh",
                svh.detach().to(device=qm.packed.device, dtype=torch.float32).contiguous(),
            )
        else:
            self.register_buffer("svh", None)
        if qm.lut_f32.device.type == "cuda":
            self._is_poly_alu: bool = (
                ((int(qm.a1) & 0xFFFF) << 16) | (int(qm.a0) & 0xFFFF)
            ) == IH4_DP4A_MULT
        else:
            self._is_poly_alu = is_poly_alu_lut(qm.lut_f32.detach().cpu().numpy())
        self.register_buffer(
            "op_cfg",
            torch.tensor(
                [qm.bits, qm.trellis_depth, qm.a0, qm.a1],
                dtype=torch.int32,
                device=qm.packed.device,
            ),
            persistent=False,
        )

        if bias is not None:
            self.bias = nn.Parameter(
                bias.detach().to(device=qm.packed.device).clone(), requires_grad=False
            )
        else:
            self.register_parameter("bias", None)

    def _apply(self, fn, recurse: bool = True):
        orig_scales = self.tile_scales
        orig_scale_dtype = orig_scales.dtype
        orig_lut = self.lut_f32
        orig_svh = self.svh
        super()._apply(fn, recurse=recurse)
        target_scale_dtype = torch.float16 if orig_scale_dtype == torch.float16 else torch.float32
        if self.tile_scales.dtype != target_scale_dtype:
            self.tile_scales = orig_scales.to(
                device=self.tile_scales.device, dtype=target_scale_dtype
            ).contiguous()
        if self.lut_f32.dtype != torch.float32:
            self.lut_f32 = orig_lut.to(
                device=self.lut_f32.device, dtype=torch.float32
            ).contiguous()
        if self.svh is not None and orig_svh is not None and self.svh.dtype != torch.float32:
            self.svh = orig_svh.to(
                device=self.svh.device, dtype=torch.float32
            ).contiguous()
        return self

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
        svh: torch.Tensor | None = None,
        input_already_rotated: bool = False,
        subspace_dim: int | None = None,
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
            subspace_dim=subspace_dim,
            svh=svh,
            skip_input_rotation=input_already_rotated,
        )
        return cls(
            qm,
            bias=linear.bias,
            compute_mode=compute_mode,
            svh=qm.svh if qm.svh is not None else svh,
            input_already_rotated=input_already_rotated,
        )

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
            packed=self.packed.detach().cpu(),
            tile_scales=self.tile_scales.detach().float().cpu(),
            lut_f32=self.lut_f32.detach().cpu(),
            lut_i8=self.lut_i8.detach().cpu(),
            lut_e2m5=self.lut_e2m5.detach().cpu(),
            signs_in=self.signs_in.detach().cpu(),
            role=self.role,
            subspace_dim=self.subspace_dim,
        )

    def dequantize(self) -> torch.Tensor:
        w = dequantize_matrix(self.to_quantized_matrix())
        if self.svh is not None:
            w = w * self.svh.detach().to(device=w.device, dtype=w.dtype).unsqueeze(1)
        return w

    def weight_bytes(self) -> int:
        total = (
            self.packed.numel()
            + self.tile_scales.numel() * self.tile_scales.element_size()
            + self.lut_i8.numel()
            + self.signs_in.numel()
        )
        if self.svh is not None:
            total += self.svh.numel() * self.svh.element_size()
        return total

    def forward_from_rotated(
        self,
        x_rot: torch.Tensor,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Run quantized projection directly on pre-rotated FP32 activations (skips FWHT)."""
        if torch.is_grad_enabled() and x_rot.requires_grad:
            orig_shape = x_rot.shape
            x_rot2d = x_rot if x_rot.ndim == 2 else x_rot.reshape(-1, self.padded_in)
            target_dtype = x_rot.dtype if out_dtype is None else out_dtype
            x_unrot = _fwht_torch_subspace(
                x_rot2d, self.signs_in, self.subspace_dim, inverse=True
            )
            return self.forward(
                x_unrot[:, : self.in_features]
                .reshape(*orig_shape[:-1], self.in_features)
                .to(target_dtype)
            )
        out = trellis_linear_rotated_fwd(
            x_rot,
            self.packed,
            self.tile_scales,
            self.lut_f32,
            out_features=self.out_features,
            padded_in=self.padded_in,
            bits=self.bits,
            trellis_depth=self.trellis_depth,
            a0=self.a0,
            a1=self.a1,
            subspace_dim=self.subspace_dim,
            bias=None if self.svh is not None else self.bias,
            op_cfg=self.op_cfg,
            out_dtype=out_dtype,
            poly_alu=self._is_poly_alu,
        )
        if self.svh is not None:
            out = (out.to(torch.float32) * self.svh.to(device=out.device, dtype=torch.float32)).to(
                out.dtype
            )
            if self.bias is not None:
                out = out + self.bias.to(out.dtype)
        return out

    def uses_dp4a_i8(self, out_dtype: torch.dtype) -> bool:
        """Return True if M=1 decode on this projection routes to DP4A INT8 GEMV."""
        if (
            out_dtype not in (torch.bfloat16, torch.float16)
            or self.trellis_depth > 10
            or self.subspace_dim not in (64, 128)
            or _USE_GEMV_V1
            or _USE_GEMV_V2
        ):
            return False
        return self.bits in _DP4A_BITS

    def forward_from_rotated_i8(
        self,
        x_i8: torch.Tensor,
        x_scales: torch.Tensor,
        out_dtype: torch.dtype,
        x_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run DP4A INT8 GEMV (M=1) or T2TC GEMM (M>1) directly from pre-quantized activations."""
        x2d = x_i8.reshape(-1, self.padded_in)
        m_rows = int(x2d.shape[0])
        svh_fused = False
        if m_rows == 1:
            y = cuda_ext.trellis_gemv_v3_i8_preq(
                x_i8, x_scales, self.packed, self.tile_scales, self.lut_f32,
                self.out_features, self.padded_in, self.bits, self.trellis_depth,
                self.a0, self.a1, self.subspace_dim, out_dtype=out_dtype,
                x_bias=x_bias, svh=self.svh,
            )
            svh_fused = self.svh is not None
        elif (
            2 <= m_rows <= 16
            and self._batched_mode_by_bucket
            and self._is_poly_alu
            and self.subspace_dim in (64, 128)
            and os.environ.get("MATE_FORCE_T2TC", "0") != "1"
        ):
            from ._autotune import bucket_for_m, dispatch_batched_mode

            mode = self._batched_mode_by_bucket.get(bucket_for_m(m_rows))
            if mode is not None:
                xb2d = (
                    x_bias.reshape(m_rows, -1)
                    if (x_bias is not None and x_bias.numel() > 0)
                    else None
                )
                y, svh_fused = dispatch_batched_mode(
                    self, x2d, x_scales.reshape(m_rows, -1), xb2d, out_dtype, mode
                )
            else:
                from ._trellis_dispatch import _DETERMINISTIC_GEMM, _USE_NVFP4_SM120A

                sc2d = x_scales.reshape(m_rows, -1)
                t2tc_fn = getattr(
                    cuda_ext, "trellis_gemm_t2tc", cuda_ext._ops_gemv.trellis_gemm_t2tc
                )
                y = t2tc_fn(
                    x2d, sc2d, self.packed, self.tile_scales, self.lut_f32,
                    self.out_features, self.padded_in, self.bits, self.trellis_depth,
                    self.a0, self.a1,
                    subspace_dim=self.subspace_dim,
                    out_dtype=out_dtype,
                    use_nvfp4_sm120a=_USE_NVFP4_SM120A,
                    deterministic=_DETERMINISTIC_GEMM,
                )
        elif (
            2 <= m_rows <= 16
            and self.bits in (3, 4)
            and (self.trellis_depth == 10 if self.bits == 3 else self.trellis_depth <= 10)
            and self._is_poly_alu
            and self.subspace_dim in (64, 128)
            and os.environ.get("MATE_FORCE_T2TC", "0") != "1"
            and cuda_ext._ops_gemv.has_trellis_gemv_v3_i8_batched_preq()
        ):
            batched_fn = cuda_ext._ops_gemv.trellis_gemv_v3_i8_batched_preq
            y = batched_fn(
                x2d, x_scales.reshape(m_rows, -1), self.packed, self.tile_scales, self.lut_f32,
                self.out_features, self.padded_in, self.bits, self.trellis_depth,
                self.a0, self.a1, self.subspace_dim, out_dtype=out_dtype,
                x_bias=x_bias, svh=self.svh,
            )
            svh_fused = self.svh is not None
        else:
            from ._trellis_dispatch import _DETERMINISTIC_GEMM, _USE_NVFP4_SM120A

            sc2d = x_scales.reshape(m_rows, -1)
            t2tc_fn = getattr(
                cuda_ext, "trellis_gemm_t2tc", cuda_ext._ops_gemv.trellis_gemm_t2tc
            )
            y = t2tc_fn(
                x2d, sc2d, self.packed, self.tile_scales, self.lut_f32,
                self.out_features, self.padded_in, self.bits, self.trellis_depth,
                self.a0, self.a1,
                subspace_dim=self.subspace_dim,
                out_dtype=out_dtype,
                use_nvfp4_sm120a=_USE_NVFP4_SM120A,
                deterministic=_DETERMINISTIC_GEMM,
            )
        out = y.reshape(*x_i8.shape[:-1], self.out_features)
        if self.svh is not None and not svh_fused:
            out = (out.to(torch.float32) * self.svh.to(device=out.device, dtype=torch.float32)).to(
                out.dtype
            )
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_already_rotated and (not torch.is_grad_enabled() or not x.requires_grad):
            orig_shape = x.shape
            x2d = x.reshape(-1, self.in_features)
            if self.padded_in > self.in_features:
                x_rot = F.pad(x2d, (0, self.padded_in - self.in_features)).contiguous()
            else:
                x_rot = x2d.contiguous()
            return self.forward_from_rotated(
                x_rot.reshape(*orig_shape[:-1], self.padded_in),
                out_dtype=x.dtype,
            )

        if (
            x.device.type == "cuda"
            and (not torch.is_grad_enabled() or not x.requires_grad)
            and self.subspace_dim in (64, 128)
            and 8 <= self.trellis_depth <= 16
            and 1 <= self.bits <= 6
            and cuda_ext.is_available()
        ):
            orig_shape = x.shape
            x2d = x.reshape(-1, self.in_features)
            m_rows = int(x2d.shape[0])
            if m_rows >= 1:
                if (
                    type(x) is torch.Tensor
                    and x.is_cuda
                    and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
                    and (
                        (m_rows == 1 and self.uses_dp4a_i8(x.dtype))
                        or (
                            2 <= m_rows <= 16
                            and not _USE_GEMV_V1
                            and not _USE_GEMV_V2
                            and self._is_poly_alu
                            and self.bits in (3, 4)
                            and (
                                self.trellis_depth == 10
                                if self.bits == 3
                                else self.trellis_depth <= 10
                            )
                            and os.environ.get("MATE_FORCE_T2TC", "0") != "1"
                        )
                    )
                    and cuda_ext._ops_gemv.has_signed_fwht_i8()
                ):
                    x_i8, x_sc = cuda_ext._ops_gemv.signed_fwht_i8(
                        x2d, self.signs_in, self.padded_in, self.subspace_dim
                    )
                    return self.forward_from_rotated_i8(
                        x_i8.reshape(*orig_shape[:-1], self.padded_in),
                        x_sc,
                        out_dtype=x.dtype,
                    )
                if self.padded_in > self.in_features:
                    x_in = F.pad(x2d, (0, self.padded_in - self.in_features)).contiguous()
                else:
                    x_in = x2d.contiguous()
                x_rot = cuda_ext.signed_fwht(x_in, self.signs_in, self.subspace_dim, False)
                return self.forward_from_rotated(
                    x_rot.reshape(*orig_shape[:-1], self.padded_in),
                    out_dtype=x.dtype,
                )

        out = _TrellisLinearFn.apply(
            x,
            self.packed,
            self.tile_scales,
            self.lut_f32,
            self.lut_i8,
            self.signs_in,
            self.op_cfg,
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
            self._is_poly_alu,
        )
        if self.svh is not None:
            out = (out.to(torch.float32) * self.svh.to(device=out.device, dtype=torch.float32)).to(
                out.dtype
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

        if hasattr(base, "packed"):
            dev = base.packed.device
        else:
            first_buf = next(iter(base.buffers()), None)
            if first_buf is not None:
                dev = first_buf.device
            else:
                first_param = next(iter(base.parameters()), None)
                dev = first_param.device if first_param is not None else torch.device("cpu")
        self.lora_A = nn.Parameter(
            torch.empty((r, base.in_features), dtype=adapter_dtype, device=dev)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((base.out_features, r), dtype=adapter_dtype, device=dev)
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


def maybe_pack_fp16_tile_scales(module: nn.Module) -> int:
    """Convert eligible CUDA TrellisLinear tile_scales from FP32 to FP16 in-place.

    Halves tile_scales memory traffic for DP4A INT8 decode without precision loss
    whenever every non-zero scale lies comfortably in the FP16 normal range.
    """
    if os.environ.get("MATE_FP16_SCALES", "1").strip().lower() in ("0", "false", "no"):
        return 0
    converted = 0
    for m in module.modules():
        if not isinstance(m, TrellisLinear):
            continue
        sc = m.tile_scales
        if not sc.is_cuda or sc.dtype != torch.float32 or sc.numel() == 0:
            continue
        abs_sc = sc.abs()
        amax = float(abs_sc.max().item())
        if amax >= 32768.0 or not math.isfinite(amax):
            continue
        nz = abs_sc[abs_sc > 0]
        if nz.numel() > 0 and float(nz.min().item()) < 1e-4:
            continue
        m.tile_scales = sc.to(torch.float16).contiguous()
        converted += 1
    return converted


class HRQLinear(nn.Module):
    """Frozen Hadamard-Rotated Quantized (HRQ) linear layer with lazy CPU repacking."""

    def __init__(
        self,
        qm: HRQMatrix,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.out_features = int(qm.out_features)
        self.in_features = int(qm.in_features)
        self.padded_in = int(qm.padded_in)
        self.hrq_fmt = int(qm.hrq_fmt)
        self.bits = hrq_format_bits(self.hrq_fmt)
        self.role = qm.role
        self.codec = hrq_format_name(self.hrq_fmt)
        self.subspace_dim = HRQ_GROUP_SIZE

        self.register_buffer("codes", qm.codes.to(dtype=torch.uint8).contiguous())
        self.register_buffer("scales_f16", qm.scales_f16.to(dtype=torch.float16).contiguous())
        self.register_buffer("signs_in", qm.signs_in.to(dtype=torch.int8).contiguous())

        if bias is not None:
            self.bias = nn.Parameter(
                bias.detach().to(device=qm.codes.device).clone(), requires_grad=False
            )
        else:
            self.register_parameter("bias", None)

        self._hrq_repacked: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def _apply(self, fn, recurse: bool = True):
        orig_scales = self.scales_f16
        super()._apply(fn, recurse=recurse)
        if self.scales_f16.dtype != torch.float16:
            self.scales_f16 = orig_scales.to(
                device=self.scales_f16.device, dtype=torch.float16
            ).contiguous()
        self._hrq_repacked = None
        return self

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        self._hrq_repacked = None

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        bits: int | float | None = 3,
        codec: str = "hrq",
        hrq_fmt: int | None = None,
        mode: str = "auto",
        hessian: torch.Tensor | None = None,
        seed: int = 0,
        role: str = "dense",
        ls_iters: int = 2,
        damp: float = 0.01,
        signs_in: torch.Tensor | np.ndarray | None = None,
    ) -> HRQLinear:
        qm = quantize_hrq_weight(
            linear.weight.data,
            bits=bits,
            codec=codec,
            hrq_fmt=hrq_fmt,
            mode=mode,
            hessian=hessian,
            seed=seed,
            role=role,
            ls_iters=ls_iters,
            damp=damp,
            signs_in=signs_in,
        )
        return cls(qm, bias=linear.bias)

    def to_hrq_matrix(self) -> HRQMatrix:
        return HRQMatrix(
            out_features=self.out_features,
            in_features=self.in_features,
            padded_in=self.padded_in,
            hrq_fmt=self.hrq_fmt,
            codes=self.codes.detach().cpu(),
            scales_f16=self.scales_f16.detach().cpu(),
            signs_in=self.signs_in.detach().cpu(),
            role=self.role,
            codec=self.codec,
        )

    def dequantize(self) -> torch.Tensor:
        return dequantize_hrq_weight(self.to_hrq_matrix())

    def weight_bytes(self) -> int:
        return (
            self.codes.numel()
            + self.scales_f16.numel() * self.scales_f16.element_size()
            + self.signs_in.numel()
        )

    def ensure_cpu_repacked(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Lazily repack canonical HRQ buffers into 64-byte-aligned AVX2 layout."""
        if self._hrq_repacked is None:
            codes_np = np.ascontiguousarray(self.codes.detach().cpu().numpy(), dtype=np.uint8)
            scales_np = np.ascontiguousarray(self.scales_f16.detach().cpu().numpy(), dtype=np.float16)
            signs_np = np.ascontiguousarray(self.signs_in.detach().cpu().numpy(), dtype=np.int8)
            packed, repacked_scales = hrq_repack(
                self.hrq_fmt, codes_np, scales_np, self.out_features, self.padded_in
            )
            self._hrq_repacked = (packed, repacked_scales, signs_np)
        return self._hrq_repacked

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype

        if (
            x.device.type == "cpu"
            and not (torch.is_grad_enabled() and x.requires_grad)
            and hrq_available()
        ):
            x2d = as_f32_contiguous(x.reshape(-1, self.in_features))
            if self.padded_in > self.in_features:
                x_in = F.pad(x2d, (0, self.padded_in - self.in_features)).contiguous()
            else:
                x_in = x2d
            packed, repacked_scales, signs_np = self.ensure_cpu_repacked()
            y_np = hrq_gemv_pool(
                self.hrq_fmt,
                packed,
                repacked_scales,
                signs_np,
                x_in.numpy(),
                self.out_features,
                self.padded_in,
                apply_fwht=True,
                n_threads=0,
            )
            out = torch.from_numpy(y_np).reshape(*orig_shape[:-1], self.out_features)
            if self.bias is not None:
                out = out + self.bias.to(torch.float32)
            return out.to(orig_dtype)

        w = self.dequantize().to(device=x.device, dtype=torch.float32)
        b = self.bias.to(device=x.device, dtype=torch.float32) if self.bias is not None else None
        out = F.linear(x.to(torch.float32), w, b)
        return out.to(orig_dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"fmt={self.hrq_fmt} ({self.codec}), bias={self.bias is not None}"
        )


class BandedTrellisLinear(nn.Module):
    """AlignQuant 2-band CTA-aligned mixed-precision linear layer sharing one input FWHT.

    Wraps ``high_band: TrellisLinear`` and ``low_band: TrellisLinear`` over contiguous
    permuted output row bands that share a single ``signs_in`` rotation vector. During
    inference, the input signed FWHT runs once per forward pass and feeds both bands
    via ``forward_from_rotated``. Because both child bands are standard ``TrellisLinear``
    modules, ``tune_quantized_scales`` automatically discovers and tunes both bands.
    """

    def __init__(
        self,
        high_band: TrellisLinear | None,
        low_band: TrellisLinear | None,
        perm: torch.Tensor,
        inv_perm: torch.Tensor,
        bias: torch.Tensor | None = None,
    ):
        super().__init__()
        if high_band is None and low_band is None:
            raise ValueError("At least one of high_band or low_band must be non-None")

        ref_band = high_band if high_band is not None else low_band
        assert ref_band is not None

        if high_band is not None and low_band is not None:
            if high_band.in_features != low_band.in_features:
                raise ValueError(
                    f"high_band.in_features ({high_band.in_features}) != "
                    f"low_band.in_features ({low_band.in_features})"
                )
            if high_band.padded_in != low_band.padded_in:
                raise ValueError(
                    f"high_band.padded_in ({high_band.padded_in}) != "
                    f"low_band.padded_in ({low_band.padded_in})"
                )
            if high_band.subspace_dim != low_band.subspace_dim:
                raise ValueError(
                    f"high_band.subspace_dim ({high_band.subspace_dim}) != "
                    f"low_band.subspace_dim ({low_band.subspace_dim})"
                )
            if not torch.equal(high_band.signs_in, low_band.signs_in):
                raise ValueError("high_band and low_band must share identical signs_in")

        out_features = (
            (high_band.out_features if high_band is not None else 0)
            + (low_band.out_features if low_band is not None else 0)
        )
        if perm.ndim != 1 or int(perm.numel()) != out_features:
            raise ValueError(
                f"perm must have shape ({out_features},), got {tuple(perm.shape)}"
            )
        if inv_perm.ndim != 1 or int(inv_perm.numel()) != out_features:
            raise ValueError(
                f"inv_perm must have shape ({out_features},), got {tuple(inv_perm.shape)}"
            )

        self.out_features = out_features
        self.in_features = ref_band.in_features
        self.padded_in = ref_band.padded_in
        self.subspace_dim = ref_band.subspace_dim
        self.high_bits = high_band.bits if high_band is not None else 0
        self.low_bits = low_band.bits if low_band is not None else 0

        self.high_band = high_band
        self.low_band = low_band

        dev = ref_band.packed.device
        self.register_buffer("signs_in", ref_band.signs_in.detach().clone().contiguous())
        self.register_buffer(
            "perm", perm.detach().to(device=dev, dtype=torch.long).contiguous()
        )
        self.register_buffer(
            "inv_perm", inv_perm.detach().to(device=dev, dtype=torch.long).contiguous()
        )
        self._is_identity_perm: bool = bool(
            torch.equal(self.inv_perm.detach().cpu(), torch.arange(out_features, dtype=torch.long))
        )

        if bias is not None:
            if bias.ndim != 1 or int(bias.numel()) != out_features:
                raise ValueError(
                    f"bias must have shape ({out_features},), got {tuple(bias.shape)}"
                )
            self.bias = nn.Parameter(
                bias.detach().to(device=dev).clone(), requires_grad=False
            )
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        plan,
        *,
        trellis_depth: int = 12,
        mode: str = "mse",
        hessian: torch.Tensor | None = None,
        beam_width: int = 0,
        seed: int = 0,
        role: str = "dense",
        compute_mode: str = "fp32",
        svh: torch.Tensor | None = None,
        subspace_dim: int | None = None,
    ) -> BandedTrellisLinear:
        """Quantize ``linear`` into 2 CTA-aligned bands specified by a ``RowBlockBitPlan``."""
        if int(plan.out_features) != int(linear.out_features):
            raise ValueError(
                f"plan.out_features ({plan.out_features}) != linear.out_features ({linear.out_features})"
            )

        w = linear.weight.data
        high_idx = plan.high_row_indices.to(device=w.device, dtype=torch.long)
        low_idx = plan.low_row_indices.to(device=w.device, dtype=torch.long)

        high_band: TrellisLinear | None = None
        low_band: TrellisLinear | None = None
        shared_signs: torch.Tensor | None = None
        eff_subspace_dim = subspace_dim

        if high_idx.numel() > 0:
            w_high = w.index_select(0, high_idx).contiguous()
            svh_high = svh.index_select(0, high_idx.to(device=svh.device)) if svh is not None else None
            qm_high = quantize_matrix(
                w_high,
                bits=int(plan.high_bits),
                trellis_depth=trellis_depth,
                mode=mode,
                hessian=hessian,
                beam_width=beam_width,
                seed=seed,
                role=role,
                subspace_dim=eff_subspace_dim,
                svh=svh_high,
            )
            shared_signs = qm_high.signs_in
            eff_subspace_dim = qm_high.subspace_dim
            high_band = TrellisLinear(
                qm_high,
                bias=None,
                compute_mode=compute_mode,
                svh=qm_high.svh if qm_high.svh is not None else svh_high,
            )

        if low_idx.numel() > 0:
            w_low = w.index_select(0, low_idx).contiguous()
            svh_low = svh.index_select(0, low_idx.to(device=svh.device)) if svh is not None else None
            qm_low = quantize_matrix(
                w_low,
                bits=int(plan.low_bits),
                trellis_depth=trellis_depth,
                mode=mode,
                hessian=hessian,
                beam_width=beam_width,
                seed=seed,
                role=role,
                subspace_dim=eff_subspace_dim,
                signs_in=shared_signs,
                svh=svh_low,
            )
            low_band = TrellisLinear(
                qm_low,
                bias=None,
                compute_mode=compute_mode,
                svh=qm_low.svh if qm_low.svh is not None else svh_low,
            )

        return cls(
            high_band=high_band,
            low_band=low_band,
            perm=plan.perm,
            inv_perm=plan.inv_perm,
            bias=linear.bias,
        )

    def _rotate_input(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = as_f32_contiguous(x.reshape(-1, self.in_features))
        if self.padded_in > self.in_features:
            x_in = F.pad(x2d, (0, self.padded_in - self.in_features)).contiguous()
        else:
            x_in = x2d

        if (
            x.device.type == "cuda"
            and x_in.shape[0] <= 16
            and self.subspace_dim in (64, 128)
            and cuda_ext.is_available()
        ):
            x_rot2d = cuda_ext.signed_fwht(x_in, self.signs_in, self.subspace_dim, False)
        else:
            x_rot2d = _fwht_torch_subspace(
                x_in, self.signs_in, self.subspace_dim, inverse=False
            )
        return x_rot2d.reshape(*orig_shape[:-1], self.padded_in)

    def forward_from_rotated(
        self,
        x_rot: torch.Tensor,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Execute both bands from a single pre-rotated activation tensor."""
        parts: list[torch.Tensor] = []
        if self.high_band is not None:
            parts.append(self.high_band.forward_from_rotated(x_rot, out_dtype=out_dtype))
        if self.low_band is not None:
            parts.append(self.low_band.forward_from_rotated(x_rot, out_dtype=out_dtype))
        out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        if not self._is_identity_perm:
            out = out.index_select(-1, self.inv_perm)
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        can_share_fwht = (
            not torch.is_grad_enabled()
            and (self.high_band is None or hasattr(self.high_band, "forward_from_rotated"))
            and (self.low_band is None or hasattr(self.low_band, "forward_from_rotated"))
        )
        if can_share_fwht:
            x_rot = self._rotate_input(x)
            return self.forward_from_rotated(x_rot, out_dtype=x.dtype)

        parts: list[torch.Tensor] = []
        if self.high_band is not None:
            parts.append(self.high_band(x))
        if self.low_band is not None:
            parts.append(self.low_band(x))
        out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        if not self._is_identity_perm:
            out = out.index_select(-1, self.inv_perm)
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return out

    def dequantize(self) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        if self.high_band is not None:
            parts.append(self.high_band.dequantize())
        if self.low_band is not None:
            parts.append(self.low_band.dequantize())
        w = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        if not self._is_identity_perm:
            w = w.index_select(0, self.inv_perm.to(device=w.device))
        return w

    def weight_bytes(self) -> int:
        total = 0
        active_bands = 0
        if self.high_band is not None:
            total += self.high_band.weight_bytes()
            active_bands += 1
        if self.low_band is not None:
            total += self.low_band.weight_bytes()
            active_bands += 1
        if active_bands == 2:
            total -= int(self.signs_in.numel())
        return total

    def extra_repr(self) -> str:
        n_high = self.high_band.out_features if self.high_band is not None else 0
        n_low = self.low_band.out_features if self.low_band is not None else 0
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"high_rows={n_high}@{self.high_bits}b, low_rows={n_low}@{self.low_bits}b, "
            f"bias={self.bias is not None}"
        )



