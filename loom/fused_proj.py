"""Fused sibling TrellisLinear projections (QKV / Gate+Up) and quantized lm_head helpers."""
from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import cuda_ext
from ._bridge import as_f32_contiguous, get_lib, get_max_gpu_ops, np_ptr
from .linear import (
    TrellisLinear,
    _PREFILL_CHUNK_TILES,
    _build_state_vals_1024,
    _fwht_torch_subspace,
    _get_gemv_cfg,
    _gpu_max_prefill_fwd,
    _gpu_tile_decode_chunk,
)
from .moe import Int8Linear
from .nf12 import NF12Embedding, NF12Linear
from .quantize import QuantizedMatrix, TILE_LEN
from .sensitivity import LMHeadBandPlan, build_probability_banded_lm_head_plan


def _set_submodule(root: nn.Module, path: str, new_mod: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_mod)


def _cpu_rotated_matmul(
    x_rot2d: torch.Tensor,
    lin: TrellisLinear,
    row_chunk: int = 64,
) -> torch.Tensor:
    """Chunked CPU rotated-space matmul via Mojo tile decode without redundant FWHT."""
    batch_m = int(x_rot2d.shape[0])
    out_features = lin.out_features
    padded_in = lin.padded_in
    subspace_dim = lin.subspace_dim
    tile_rows = TILE_LEN // subspace_dim
    n_groups = padded_in // subspace_dim
    total_blocks = (out_features + tile_rows - 1) // tile_rows
    bpt = (TILE_LEN * lin.bits) // 8
    chunk_blocks = max(1, (row_chunk + tile_rows - 1) // tile_rows)

    packed_np = np.ascontiguousarray(lin.packed.detach().cpu().numpy(), dtype=np.uint8)
    scales_np = np.ascontiguousarray(lin.tile_scales.detach().cpu().numpy(), dtype=np.float32)
    lut_np = np.ascontiguousarray(lin.lut_f32.detach().cpu().numpy(), dtype=np.float32)
    lut_ptr = np_ptr(lut_np)
    lib = get_lib()

    max_tiles = min(total_blocks, chunk_blocks) * n_groups
    dec_buf = np.empty((max_tiles, TILE_LEN), dtype=np.float32)
    y = torch.empty((batch_m, out_features), dtype=torch.float32, device=x_rot2d.device)

    for p0 in range(0, total_blocks, chunk_blocks):
        p1 = min(total_blocks, p0 + chunk_blocks)
        nb = p1 - p0
        t_lo = p0 * n_groups
        t_hi = p1 * n_groups
        n_tiles = t_hi - t_lo
        p_slice = np.ascontiguousarray(packed_np[t_lo * bpt : t_hi * bpt])
        s_slice = np.ascontiguousarray(scales_np[t_lo:t_hi])
        dec_view = dec_buf[:n_tiles]
        lib.loom_cptc_decode_tiles_f32(
            np_ptr(p_slice),
            np_ptr(s_slice),
            lut_ptr,
            np_ptr(dec_view),
            n_tiles,
            TILE_LEN,
            lin.bits,
            lin.trellis_depth,
            lin.a0,
            lin.a1,
        )
        r0 = p0 * tile_rows
        r1 = min(out_features, p1 * tile_rows)
        w_chunk = (
            torch.from_numpy(dec_view)
            .view(nb, n_groups, tile_rows, subspace_dim)
            .permute(0, 2, 1, 3)
            .reshape(nb * tile_rows, padded_in)[: r1 - r0]
        )
        y[:, r0:r1] = x_rot2d @ w_chunk.T
    return y


def _linear_forward_from_rotated(
    lin: TrellisLinear,
    x_rot: torch.Tensor,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Evaluate a TrellisLinear directly from pre-rotated activations x_rot (..., padded_in)."""
    if x_rot.shape[-1] != lin.padded_in:
        raise ValueError(
            f"expected x_rot last dim {lin.padded_in}, got {x_rot.shape[-1]}"
        )
    orig_shape = x_rot.shape
    target_dtype = x_rot.dtype if out_dtype is None else out_dtype
    x_rot2d = as_f32_contiguous(x_rot.reshape(-1, lin.padded_in))
    batch_m = int(x_rot2d.shape[0])

    if x_rot2d.device.type == "cuda":
        if (
            (not torch.is_grad_enabled() or not x_rot.requires_grad)
            and batch_m <= 16
            and 8 <= lin.trellis_depth <= 16
            and 1 <= lin.bits <= 6
            and lin.subspace_dim in (64, 128)
            and cuda_ext.is_available()
        ):
            import os

            use_v1 = os.environ.get("LOOM_USE_GEMV_V1", "").strip() == "1"
            use_v2 = os.environ.get("LOOM_USE_GEMV_V2", "").strip() == "1"
            if use_v1:
                y = cuda_ext.trellis_gemv(
                    x_rot2d, lin.packed, lin.tile_scales, lin.lut_f32,
                    lin.out_features, lin.padded_in, lin.bits, lin.trellis_depth,
                    lin.a0, lin.a1, lin.subspace_dim, out_dtype=target_dtype,
                )
            elif use_v2:
                gemv_fn = cuda_ext.trellis_gemv_v2 if batch_m == 1 else cuda_ext.trellis_gemv_tc
                y = gemv_fn(
                    x_rot2d, lin.packed, lin.tile_scales, lin.lut_f32,
                    lin.out_features, lin.padded_in, lin.bits, lin.trellis_depth,
                    lin.a0, lin.a1, lin.subspace_dim, out_dtype=target_dtype,
                )
            elif batch_m == 1:
                dp4a_env = os.environ.get("LOOM_GEMV_DP4A", "1").strip().lower()
                use_dp4a = (
                    target_dtype in (torch.bfloat16, torch.float16)
                    and lin.trellis_depth <= 10
                    and (
                        (dp4a_env in ("1", "all") and 2 <= lin.bits <= 4)
                        or (dp4a_env == "23" and lin.bits in (2, 3))
                        or (dp4a_env == "2" and lin.bits == 2)
                    )
                )
                if use_dp4a:
                    y = cuda_ext.trellis_gemv_v3_i8(
                        x_rot2d, lin.packed, lin.tile_scales, lin.lut_f32,
                        lin.out_features, lin.padded_in, lin.bits, lin.trellis_depth,
                        lin.a0, lin.a1, lin.subspace_dim, out_dtype=target_dtype,
                    )
                else:
                    y = cuda_ext.trellis_gemv_v3(
                        x_rot2d, lin.packed, lin.tile_scales, lin.lut_f32,
                        lin.out_features, lin.padded_in, lin.bits, lin.trellis_depth,
                        lin.a0, lin.a1, lin.subspace_dim, out_dtype=target_dtype,
                        poly_alu=bool(getattr(lin, "_is_poly_alu", False)),
                    )
            else:
                y = cuda_ext.trellis_gemv_tc_v3(
                    x_rot2d, lin.packed, lin.tile_scales, lin.lut_f32,
                    lin.out_features, lin.padded_in, lin.bits, lin.trellis_depth,
                    lin.a0, lin.a1, lin.subspace_dim, out_dtype=target_dtype,
                )
            out = y.reshape(*orig_shape[:-1], lin.out_features)
            if lin.bias is not None:
                out = out + lin.bias.to(out.dtype)
            return out

        max_ops = get_max_gpu_ops()
        if (
            max_ops is not None
            and batch_m >= 16
            and lin.trellis_depth <= 10
            and lin.subspace_dim in (64, 128)
            and (lin.padded_in // lin.subspace_dim) <= _PREFILL_CHUNK_TILES
            and hasattr(max_ops, "loom_cptc_decode_tiles")
        ):
            y = _gpu_max_prefill_fwd(
                max_ops,
                x_rot2d,
                lin.packed,
                lin.tile_scales,
                lin.lut_f32,
                lin.out_features,
                lin.padded_in,
                lin.bits,
                lin.trellis_depth,
                lin.a0,
                lin.a1,
                lin.subspace_dim,
            )
        elif (
            max_ops is not None
            and lin.trellis_depth <= 10
            and lin.subspace_dim in (64, 128)
            and hasattr(max_ops, "loom_trellis_gemv_m1")
        ):
            y = torch.empty((batch_m, lin.out_features), dtype=torch.float32, device=x_rot2d.device)
            sv = _build_state_vals_1024(lin.lut_f32, lin.trellis_depth, lin.a0, lin.a1)
            gemv_cfg = _get_gemv_cfg(
                lin.bits,
                lin.trellis_depth,
                lin.a0,
                lin.a1,
                lin.out_features,
                lin.padded_in,
                lin.subspace_dim,
                x_rot2d.device,
            )
            max_ops.loom_trellis_gemv_m1(y, x_rot2d, lin.packed, lin.tile_scales, sv, gemv_cfg)
        elif (
            max_ops is not None
            and hasattr(max_ops, "loom_trellis_linear_fwd")
            and lin.subspace_dim in (64, 128)
        ):
            y = torch.empty((batch_m, lin.out_features), dtype=torch.float32, device=x_rot2d.device)
            max_ops.loom_trellis_linear_fwd[{"subspace_dim": lin.subspace_dim}](
                y, x_rot2d, lin.packed, lin.tile_scales, lin.lut_f32, lin.op_cfg,
            )
        else:
            y = torch.empty((batch_m, lin.out_features), dtype=torch.float32, device=x_rot2d.device)
            for r0 in range(0, lin.out_features, 64):
                r1 = min(lin.out_features, r0 + 64)
                w_chunk = _gpu_tile_decode_chunk(
                    lin.packed,
                    lin.tile_scales,
                    lin.lut_f32,
                    r0,
                    r1,
                    lin.padded_in,
                    lin.bits,
                    lin.trellis_depth,
                    lin.a0,
                    lin.a1,
                    lin.subspace_dim,
                )
                y[:, r0:r1] = x_rot2d @ w_chunk.T
    elif x_rot2d.device.type != "cpu":
        y = torch.empty((batch_m, lin.out_features), dtype=torch.float32, device=x_rot2d.device)
        for r0 in range(0, lin.out_features, 64):
            r1 = min(lin.out_features, r0 + 64)
            w_chunk = _gpu_tile_decode_chunk(
                lin.packed,
                lin.tile_scales,
                lin.lut_f32,
                r0,
                r1,
                lin.padded_in,
                lin.bits,
                lin.trellis_depth,
                lin.a0,
                lin.a1,
                lin.subspace_dim,
            )
            y[:, r0:r1] = x_rot2d @ w_chunk.T
    else:
        y = _cpu_rotated_matmul(x_rot2d, lin)

    out = y.reshape(*orig_shape[:-1], lin.out_features).to(target_dtype)
    if lin.bias is not None:
        out = out + lin.bias.to(out.dtype)
    return out


class FusedTrellisProjection(nn.Module):
    """Fused sibling TrellisLinear projection (e.g. QKV or Gate+Up) with single-FWHT dispatch.

    When all sibling TrellisLinear modules share identical signs_in (shared_signs=True),
    their packed tiles, tile_scales, and biases are concatenated along out_features into
    one contiguous TrellisLinear so forward() and forward_from_rotated() execute as a
    single GEMV/GEMM launch and return zero-copy split views.

    Legacy checkpoints with distinct per-sibling signs_in (shared_signs=False) are also
    supported cleanly without breaking compatibility.
    """

    def __init__(
        self,
        *,
        shared_signs: bool,
        in_features: int,
        padded_in: int,
        out_sizes: tuple[int, ...],
        row_slices: tuple[tuple[int, int], ...],
        contiguous_splits: bool,
        bits: int,
        trellis_depth: int,
        subspace_dim: int,
        fused_linear: TrellisLinear | None = None,
        projections: nn.ModuleList | None = None,
    ) -> None:
        super().__init__()
        self.shared_signs = bool(shared_signs)
        self.in_features = int(in_features)
        self.padded_in = int(padded_in)
        self.out_sizes = tuple(int(s) for s in out_sizes)
        self.out_features = sum(self.out_sizes)
        self._row_slices = tuple((int(s), int(e)) for s, e in row_slices)
        self._contiguous_splits = bool(contiguous_splits)
        self.bits = int(bits)
        self.trellis_depth = int(trellis_depth)
        self.subspace_dim = int(subspace_dim)
        self.fused_linear = fused_linear
        self.projections = projections

    @property
    def num_projections(self) -> int:
        return len(self.out_sizes)

    @property
    def signs_in(self) -> torch.Tensor:
        if self.fused_linear is not None:
            return self.fused_linear.signs_in
        assert self.projections is not None and len(self.projections) > 0
        first = self.projections[0]
        assert isinstance(first, TrellisLinear)
        return first.signs_in

    @staticmethod
    def can_fuse(
        linears: Sequence[nn.Module],
        require_shared_signs: bool = False,
    ) -> bool:
        """Return True if sibling TrellisLinear layers share compatible CPTC-TQIR geometry."""
        if len(linears) < 2:
            return False
        if not all(isinstance(m, TrellisLinear) for m in linears):
            return False
        ref = linears[0]
        assert isinstance(ref, TrellisLinear)
        for m in linears[1:]:
            assert isinstance(m, TrellisLinear)
            if (
                m.in_features != ref.in_features
                or m.padded_in != ref.padded_in
                or m.bits != ref.bits
                or m.trellis_depth != ref.trellis_depth
                or m.a0 != ref.a0
                or m.a1 != ref.a1
                or m.subspace_dim != ref.subspace_dim
                or m.compute_mode != ref.compute_mode
                or m.packed.device != ref.packed.device
                or not bool(torch.equal(m.lut_f32, ref.lut_f32))
            ):
                return False
            if require_shared_signs and not bool(torch.equal(m.signs_in, ref.signs_in)):
                return False
        return True

    @classmethod
    def from_trellis_linears(
        cls,
        linears: Sequence[TrellisLinear],
    ) -> FusedTrellisProjection:
        """Fuse sibling TrellisLinear modules into a FusedTrellisProjection."""
        if not cls.can_fuse(linears):
            raise ValueError(
                "cannot fuse projections: requires >= 2 TrellisLinear modules on the same device "
                "with matching in_features, padded_in, bits, trellis_depth, a0, a1, subspace_dim, "
                "compute_mode, and lut_f32"
            )

        ref = linears[0]
        shared_signs = all(bool(torch.equal(m.signs_in, ref.signs_in)) for m in linears[1:])
        out_sizes = tuple(int(m.out_features) for m in linears)

        if not shared_signs:
            slices: list[tuple[int, int]] = []
            off = 0
            for sz in out_sizes:
                slices.append((off, off + sz))
                off += sz
            return cls(
                shared_signs=False,
                in_features=ref.in_features,
                padded_in=ref.padded_in,
                out_sizes=out_sizes,
                row_slices=tuple(slices),
                contiguous_splits=True,
                bits=ref.bits,
                trellis_depth=ref.trellis_depth,
                subspace_dim=ref.subspace_dim,
                fused_linear=None,
                projections=nn.ModuleList(list(linears)),
            )

        dev = ref.packed.device
        tile_rows = TILE_LEN // ref.subspace_dim
        contiguous_splits = all((m.out_features % tile_rows == 0) for m in linears[:-1])

        row_slices: list[tuple[int, int]] = []
        cur_row = 0
        for idx, m in enumerate(linears):
            row_slices.append((cur_row, cur_row + m.out_features))
            if idx < len(linears) - 1:
                n_blocks = (m.out_features + tile_rows - 1) // tile_rows
                cur_row += n_blocks * tile_rows
            else:
                cur_row += m.out_features
        total_packed_out = cur_row

        fused_packed = torch.cat([m.packed for m in linears], dim=0).contiguous()
        fused_scales = torch.cat([m.tile_scales for m in linears], dim=0).contiguous()
        p_off = 0
        s_off = 0
        for m in linears:
            p_n = int(m.packed.shape[0])
            s_n = int(m.tile_scales.shape[0])
            m.packed = fused_packed[p_off : p_off + p_n]
            m.tile_scales = fused_scales[s_off : s_off + s_n]
            p_off += p_n
            s_off += s_n

        has_bias = any(m.bias is not None for m in linears)
        fused_bias: torch.Tensor | None = None
        if has_bias:
            first_bias = next(m.bias for m in linears if m.bias is not None)
            fused_bias = torch.zeros(
                (total_packed_out,),
                dtype=first_bias.dtype,
                device=dev,
            )
            for m, (s, e) in zip(linears, row_slices):
                if m.bias is not None:
                    fused_bias[s:e] = m.bias.detach().to(device=dev, dtype=first_bias.dtype)

        fused_qm = QuantizedMatrix(
            out_features=total_packed_out,
            in_features=ref.in_features,
            padded_in=ref.padded_in,
            bits=ref.bits,
            trellis_depth=ref.trellis_depth,
            a0=ref.a0,
            a1=ref.a1,
            i8_scale=ref.i8_scale,
            packed=fused_packed,
            tile_scales=fused_scales,
            lut_f32=ref.lut_f32.detach().clone(),
            lut_i8=ref.lut_i8.detach().clone(),
            lut_e2m5=ref.lut_e2m5.detach().clone(),
            signs_in=ref.signs_in.detach().clone(),
            role=ref.role,
            subspace_dim=ref.subspace_dim,
        )
        fused_lin = TrellisLinear(fused_qm, bias=fused_bias, compute_mode=ref.compute_mode)
        if dev.type != "cpu":
            fused_lin.op_cfg = fused_lin.op_cfg.to(device=dev)

        return cls(
            shared_signs=True,
            in_features=ref.in_features,
            padded_in=ref.padded_in,
            out_sizes=out_sizes,
            row_slices=tuple(row_slices),
            contiguous_splits=contiguous_splits,
            bits=ref.bits,
            trellis_depth=ref.trellis_depth,
            subspace_dim=ref.subspace_dim,
            fused_linear=fused_lin,
            projections=None,
        )

    def _split_output(self, y: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if self._contiguous_splits:
            return tuple(torch.split(y, self.out_sizes, dim=-1))
        return tuple(y[..., s:e] for s, e in self._row_slices)

    @property
    def has_contiguous_packed(self) -> bool:
        return bool(self.shared_signs and self._contiguous_splits and self.fused_linear is not None)

    def uses_dp4a_i8(self, out_dtype: torch.dtype) -> bool:
        return bool(
            self.shared_signs
            and self.fused_linear is not None
            and self.fused_linear.uses_dp4a_i8(out_dtype)
        )

    def forward_packed_from_rotated(
        self,
        x_rot: torch.Tensor,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Run fused projection on pre-rotated x_rot and return the unsplit contiguous output."""
        if not self.has_contiguous_packed:
            raise RuntimeError("forward_packed_from_rotated requires shared_signs and contiguous_splits")
        assert self.fused_linear is not None
        return _linear_forward_from_rotated(self.fused_linear, x_rot, out_dtype=out_dtype)

    def forward_packed_from_rotated_i8(
        self,
        x_i8: torch.Tensor,
        x_scales: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Run fused M=1 DP4A INT8 projection on pre-quantized rotated activations."""
        if not self.has_contiguous_packed:
            raise RuntimeError("forward_packed_from_rotated_i8 requires shared_signs and contiguous_splits")
        assert self.fused_linear is not None
        return self.fused_linear.forward_from_rotated_i8(x_i8, x_scales, out_dtype=out_dtype)

    def forward_from_rotated_i8(
        self,
        x_i8: torch.Tensor,
        x_scales: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, ...]:
        """Run fused M=1 DP4A INT8 projection and split outputs."""
        assert self.shared_signs and self.fused_linear is not None
        y = self.fused_linear.forward_from_rotated_i8(x_i8, x_scales, out_dtype=out_dtype)
        return self._split_output(y)

    def forward_from_rotated(
        self,
        x_rot: torch.Tensor,
        out_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Run fused projection directly on pre-rotated x_rot (e.g. from rmsnorm_fwht)."""
        if self.shared_signs:
            assert self.fused_linear is not None
            y = _linear_forward_from_rotated(self.fused_linear, x_rot, out_dtype=out_dtype)
            return self._split_output(y)

        assert self.projections is not None and len(self.projections) >= 2
        target_dtype = x_rot.dtype if out_dtype is None else out_dtype
        first = self.projections[0]
        assert isinstance(first, TrellisLinear)
        outs = [_linear_forward_from_rotated(first, x_rot, out_dtype=target_dtype)]
        x_unrot = _fwht_torch_subspace(
            x_rot, first.signs_in, self.subspace_dim, inverse=True
        )[..., : self.in_features].to(target_dtype)
        for proj in self.projections[1:]:
            outs.append(proj(x_unrot).to(target_dtype))
        return tuple(outs)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if self.shared_signs:
            assert self.fused_linear is not None
            y = self.fused_linear(x)
            return self._split_output(y)
        assert self.projections is not None
        return tuple(proj(x) for proj in self.projections)

    def weight_bytes(self) -> int:
        if self.fused_linear is not None:
            return self.fused_linear.weight_bytes()
        assert self.projections is not None
        return sum(
            p.weight_bytes() for p in self.projections if isinstance(p, TrellisLinear)
        )


can_fuse = FusedTrellisProjection.can_fuse


class BandedLMHeadLinear(nn.Module):
    """Multi-band probability-ranked lm_head linear layer (hot tokens high-bit, tail 2-3 bit)."""

    def __init__(
        self,
        *,
        out_features: int,
        in_features: int,
        bands: nn.ModuleList,
        band_bits: list[int],
        band_sizes: tuple[int, ...],
        perm: torch.Tensor,
        inv_perm: torch.Tensor,
        plan: LMHeadBandPlan,
    ) -> None:
        super().__init__()
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.bands = bands
        self.band_bits = list(band_bits)
        self.band_sizes = tuple(int(s) for s in band_sizes)
        self.plan = plan
        self.register_buffer("perm", perm.to(torch.long).contiguous())
        self.register_buffer("inv_perm", inv_perm.to(torch.long).contiguous())

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        token_probs: torch.Tensor | None = None,
        plan: LMHeadBandPlan | None = None,
        target_bpw: float = 3.0,
        n_bands: int = 16,
        min_bits: int = 2,
        max_bits: int = 4,
        trellis_depth: int = 10,
        mode: str = "mse",
        hessian: torch.Tensor | None = None,
        beam_width: int = 0,
        seed: int = 0,
        compute_mode: str = "fp32",
        hot_precision: str = "auto",
    ) -> BandedLMHeadLinear:
        """Build a multi-band quantized lm_head from an nn.Linear and token probability distribution."""
        if hot_precision not in ("auto", "trellis", "int8", "nf12", "bf16"):
            raise ValueError(
                f"hot_precision must be 'auto', 'trellis', 'int8', 'nf12', or 'bf16', "
                f"got {hot_precision!r}"
            )
        vocab_size, in_features = linear.weight.shape
        device = linear.weight.device

        if plan is None:
            if token_probs is None:
                # Deterministic Zipfian prior weighted by row L2 norm when no calibration
                # probabilities are supplied (lower BPE ids correspond to hotter merges).
                ranks = torch.arange(1, vocab_size + 1, dtype=torch.float64, device=device)
                row_norms = linear.weight.detach().to(torch.float64).norm(dim=1).clamp(min=1e-6)
                token_probs = row_norms / ranks
            plan = build_probability_banded_lm_head_plan(
                token_probs=token_probs,
                target_bpw=target_bpw,
                n_bands=n_bands,
                min_bits=min_bits,
                max_bits=max_bits,
            )

        if plan.vocab_size != vocab_size:
            raise ValueError(
                f"plan.vocab_size ({plan.vocab_size}) does not match linear.out_features ({vocab_size})"
            )

        row_bits = plan.row_bits.to(device=device)
        unique_bits = sorted({int(b) for b in row_bits.tolist()}, reverse=True)
        max_assigned = unique_bits[0]

        bands_list: list[nn.Module] = []
        band_bits_out: list[int] = []
        band_sizes_out: list[int] = []
        perm_parts: list[torch.Tensor] = []

        for b in unique_bits:
            idx = torch.nonzero(row_bits == b, as_tuple=False).squeeze(-1)
            if int(idx.numel()) == 0:
                continue
            sub_w = linear.weight.detach().index_select(0, idx)
            sub_bias = (
                linear.bias.detach().index_select(0, idx) if linear.bias is not None else None
            )
            sub_lin = nn.Linear(
                in_features,
                int(idx.numel()),
                bias=(sub_bias is not None),
                device=device,
                dtype=linear.weight.dtype,
            )
            with torch.no_grad():
                sub_lin.weight.copy_(sub_w)
                if sub_bias is not None:
                    sub_lin.bias.copy_(sub_bias)

            use_hot = len(unique_bits) > 1 and b == max_assigned and hot_precision != "auto"
            if use_hot and hot_precision == "bf16":
                sub_mod: nn.Module = sub_lin.to(dtype=torch.bfloat16)
                eff_bits = 16
            elif use_hot and hot_precision == "nf12":
                sub_mod = NF12Linear.from_linear(sub_lin)
                eff_bits = 12
            elif use_hot and hot_precision == "int8":
                sub_mod = Int8Linear.from_linear(sub_lin)
                eff_bits = 8
            elif b <= 6:
                # Share one seed across all TrellisLinear bands so forward() shares one FWHT.
                sub_mod = TrellisLinear.from_linear(
                    sub_lin,
                    bits=b,
                    trellis_depth=trellis_depth,
                    mode=mode,
                    hessian=hessian,
                    beam_width=beam_width,
                    seed=seed,
                    role="head",
                    compute_mode=compute_mode,
                )
                eff_bits = b
            elif b <= 8:
                sub_mod = Int8Linear.from_linear(sub_lin)
                eff_bits = 8
            elif b <= 12:
                sub_mod = NF12Linear.from_linear(sub_lin)
                eff_bits = 12
            else:
                sub_mod = sub_lin.to(dtype=torch.bfloat16)
                eff_bits = 16

            if device.type != "cpu":
                sub_mod = sub_mod.to(device=device)

            bands_list.append(sub_mod)
            band_bits_out.append(eff_bits)
            band_sizes_out.append(int(idx.numel()))
            perm_parts.append(idx)

        perm = torch.cat(perm_parts, dim=0).to(device=device, dtype=torch.long)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(vocab_size, device=device, dtype=torch.long)

        return cls(
            out_features=vocab_size,
            in_features=in_features,
            bands=nn.ModuleList(bands_list),
            band_bits=band_bits_out,
            band_sizes=tuple(band_sizes_out),
            perm=perm,
            inv_perm=inv_perm,
            plan=plan,
        )

    def band_summary(self) -> dict[int, int]:
        summary: dict[int, int] = {}
        for b, sz in zip(self.band_bits, self.band_sizes):
            summary[b] = summary.get(b, 0) + sz
        return summary

    def weight_bytes(self) -> int:
        total = 0
        for mod in self.bands:
            if hasattr(mod, "weight_bytes"):
                total += int(mod.weight_bytes())
            elif isinstance(mod, nn.Linear):
                total += int(mod.weight.numel()) * int(mod.weight.element_size())
        return total

    def compression_ratio(self) -> float:
        orig_bytes = self.out_features * self.in_features * 2
        return float(orig_bytes) / float(max(1, self.weight_bytes()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features)
        out_dtype = x.dtype

        # Share one FWHT rotation across all TrellisLinear bands that share signs_in.
        trellis_bands = [m for m in self.bands if isinstance(m, TrellisLinear)]
        shared_x_rot: torch.Tensor | None = None
        shared_ref: TrellisLinear | None = None
        if len(trellis_bands) >= 2:
            ref = trellis_bands[0]
            if all(
                m.padded_in == ref.padded_in
                and m.subspace_dim == ref.subspace_dim
                and bool(torch.equal(m.signs_in, ref.signs_in))
                for m in trellis_bands[1:]
            ):
                shared_ref = ref
                if ref.padded_in > self.in_features:
                    x_in = F.pad(x2d, (0, ref.padded_in - self.in_features)).contiguous()
                else:
                    x_in = x2d.contiguous()
                if x_in.device.type == "cuda" and cuda_ext.is_available():
                    shared_x_rot = cuda_ext.signed_fwht(
                        x_in, ref.signs_in, ref.subspace_dim, False
                    )
                else:
                    shared_x_rot = _fwht_torch_subspace(
                        x_in, ref.signs_in, ref.subspace_dim, inverse=False
                    ).contiguous()

        band_outs: list[torch.Tensor] = []
        for mod in self.bands:
            if shared_x_rot is not None and isinstance(mod, TrellisLinear) and shared_ref is not None:
                band_outs.append(
                    _linear_forward_from_rotated(mod, shared_x_rot, out_dtype=out_dtype)
                )
            elif isinstance(mod, nn.Linear) and mod.weight.dtype != x2d.dtype:
                band_outs.append(mod(x2d.to(mod.weight.dtype)).to(out_dtype))
            else:
                band_outs.append(mod(x2d).to(out_dtype))

        y_perm = torch.cat(band_outs, dim=-1)
        y = y_perm.index_select(-1, self.inv_perm)
        return y.reshape(*orig_shape[:-1], self.out_features)


def _find_lm_head(
    model: nn.Module,
    lm_head_name: str | None = None,
) -> tuple[str, nn.Linear] | None:
    if lm_head_name is not None:
        mod = model.get_submodule(lm_head_name)
        if not isinstance(mod, nn.Linear):
            raise TypeError(
                f"submodule {lm_head_name!r} is {type(mod).__name__}, expected nn.Linear"
            )
        return lm_head_name, mod

    fallback: tuple[str, nn.Linear] | None = None
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf == "lm_head":
            return name, mod
        if fallback is None and leaf in ("embed_out",):
            fallback = (name, mod)
    return fallback


def _find_tied_embedding(
    model: nn.Module,
    lm_head: nn.Linear,
) -> tuple[str, nn.Embedding] | None:
    target_ptr = lm_head.weight.data_ptr()
    target_shape = tuple(lm_head.weight.shape)
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Embedding):
            if mod.weight.data_ptr() == target_ptr and tuple(mod.weight.shape) == target_shape:
                return name, mod
    return None


def _collect_lm_head_token_probs(
    model: nn.Module,
    lm_head: nn.Linear,
    calibration_batches: Iterable[dict[str, torch.Tensor] | torch.Tensor],
) -> torch.Tensor | None:
    vocab_size = lm_head.out_features
    prob_sum = torch.zeros((vocab_size,), dtype=torch.float64)
    n_tok = 0

    def _hook(_mod: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal n_tok
        logits = out.detach().to(torch.float32).reshape(-1, vocab_size)
        probs = torch.softmax(logits, dim=-1).sum(dim=0, dtype=torch.float64).cpu()
        prob_sum.add_(probs)
        n_tok += int(logits.shape[0])

    handle = lm_head.register_forward_hook(_hook)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for batch in calibration_batches:
                if isinstance(batch, dict):
                    model(**batch)
                else:
                    model(batch)
    finally:
        handle.remove()
        model.train(was_training)

    if n_tok <= 0:
        return None
    return prob_sum / float(n_tok)


def quantize_lm_head(
    model: nn.Module,
    mode: str = "trellis4",
    lm_head_name: str | None = None,
    tie_embeddings: bool = True,
    token_probs: torch.Tensor | None = None,
    calibration_batches: Iterable[dict[str, torch.Tensor] | torch.Tensor] | None = None,
    target_bpw: float = 3.0,
    n_bands: int = 16,
    min_bits: int = 2,
    max_bits: int = 4,
    trellis_depth: int = 10,
    quant_mode: str = "mse",
    hessian: torch.Tensor | None = None,
    beam_width: int = 0,
    seed: int = 0,
    compute_mode: str = "fp32",
    hot_precision: str = "auto",
    row_chunk: int = 512,
    allow_missing: bool = False,
    return_stats: bool = False,
) -> nn.Module | None | tuple[int, int, nn.Module | None]:
    """Quantize or compress a model's lm_head in-place.

    Supported modes:
    - "skip": leave lm_head untouched.
    - "nf12": bit-exact lossless 12-bit BF16 compression (25% VRAM reduction). When
      tie_embeddings=True and embed_tokens shares the same weight storage, both
      embed_tokens and lm_head share one NF12 compressed buffer.
    - "trellis4": 4-bit CPTC-TQIR TrellisLinear (~4x smaller).
    - "trellis5": 5-bit CPTC-TQIR TrellisLinear (~3.2x smaller).
    - "trellis6": 6-bit CPTC-TQIR TrellisLinear (~2.6x smaller, Q6_K-grade quality).
    - "banded": probability-ranked multi-band BandedLMHeadLinear keeping hot tokens
      at higher precision (4-bit/INT8/NF12/BF16) and tail tokens at 2-3 bit.
    """
    if mode not in ("skip", "nf12", "trellis4", "trellis5", "trellis6", "banded"):
        raise ValueError(
            "lm_head mode must be 'skip', 'nf12', 'trellis4', 'trellis5', 'trellis6', "
            f"or 'banded', got {mode!r}"
        )
    if mode == "skip":
        return (0, 0, None) if return_stats else None

    found = _find_lm_head(model, lm_head_name=lm_head_name)
    if found is None:
        if allow_missing:
            return (0, 0, None) if return_stats else None
        raise ValueError("could not locate an nn.Linear lm_head submodule in model")

    head_path, lm_head = found
    orig_dev = lm_head.weight.device
    orig_bytes = int(lm_head.weight.numel()) * 2

    if mode == "nf12":
        tied = _find_tied_embedding(model, lm_head) if tie_embeddings else None
        if tied is not None:
            emb_path, emb_mod = tied
            nf12_emb = NF12Embedding.from_embedding(emb_mod)
            if orig_dev.type != "cpu":
                nf12_emb = nf12_emb.to(device=orig_dev)
            repl: nn.Module = nf12_emb.as_tied_linear(bias=lm_head.bias, row_chunk=row_chunk)
            _set_submodule(model, emb_path, nf12_emb)
        else:
            repl = NF12Linear.from_linear(lm_head, row_chunk=row_chunk)
            if orig_dev.type != "cpu":
                repl = repl.to(device=orig_dev)
    elif mode in ("trellis4", "trellis5", "trellis6"):
        head_bits = int(mode[-1])
        repl = TrellisLinear.from_linear(
            lm_head,
            bits=head_bits,
            trellis_depth=trellis_depth,
            mode=quant_mode,
            hessian=hessian,
            beam_width=beam_width,
            seed=seed,
            role="head",
            compute_mode=compute_mode,
        )
        if orig_dev.type != "cpu":
            repl = repl.to(device=orig_dev)
    else:
        eff_probs = token_probs
        if eff_probs is None and calibration_batches is not None:
            eff_probs = _collect_lm_head_token_probs(model, lm_head, calibration_batches)
        repl = BandedLMHeadLinear.from_linear(
            lm_head,
            token_probs=eff_probs,
            target_bpw=target_bpw,
            n_bands=n_bands,
            min_bits=min_bits,
            max_bits=max_bits,
            trellis_depth=trellis_depth,
            mode=quant_mode,
            hessian=hessian,
            beam_width=beam_width,
            seed=seed,
            compute_mode=compute_mode,
            hot_precision=hot_precision,
        )
        if orig_dev.type != "cpu":
            repl = repl.to(device=orig_dev)

    _set_submodule(model, head_path, repl)
    quant_bytes = int(repl.weight_bytes()) if hasattr(repl, "weight_bytes") else orig_bytes
    if return_stats:
        return orig_bytes, quant_bytes, repl
    return repl
