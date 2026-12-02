"""Fused sibling TrellisLinear projections (QKV / Gate+Up) and quantized lm_head helpers."""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import cuda_ext
from ._hadamard import _fwht_torch_subspace
from ._int8 import Int8Linear
from ._policy import _set_submodule
from ._trellis_dispatch import _cpu_rotated_matmul_tensors, trellis_linear_rotated_fwd
from .linear import TrellisLinear
from .nf12 import NF12Embedding, NF12Linear
from .quantize import QuantizedMatrix, TILE_LEN
from .sensitivity import LMHeadBandPlan, build_probability_banded_lm_head_plan


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides = [1] * len(shape)
    for d in range(len(shape) - 2, -1, -1):
        strides[d] = strides[d + 1] * shape[d + 1]
    return tuple(strides)


def cat_or_reuse_contiguous(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    """Concatenate tensors along dim 0, or return a zero-copy view if already contiguous in one storage."""
    if not tensors:
        raise ValueError("cat_or_reuse_contiguous requires at least one tensor")
    if len(tensors) == 1:
        return tensors[0].detach().contiguous()

    t0 = tensors[0].detach()
    if t0.ndim >= 1 and t0.numel() > 0 and t0.is_contiguous():
        base_storage = t0.untyped_storage()
        base_ptr = base_storage.data_ptr()
        tail = tuple(int(d) for d in t0.shape[1:])
        row_elems = math.prod(tail) if tail else 1
        expected_off = int(t0.storage_offset())
        total_dim0 = 0
        can_reuse = base_ptr != 0
        if can_reuse:
            for raw in tensors:
                t = raw.detach()
                if (
                    t.device != t0.device
                    or t.dtype != t0.dtype
                    or t.ndim != t0.ndim
                    or tuple(int(d) for d in t.shape[1:]) != tail
                    or t.numel() == 0
                    or not t.is_contiguous()
                    or t.untyped_storage().data_ptr() != base_ptr
                    or int(t.storage_offset()) != expected_off
                ):
                    can_reuse = False
                    break
                rows = int(t.shape[0])
                expected_off += rows * row_elems
                total_dim0 += rows
        if can_reuse:
            out_shape = (total_dim0, *tail)
            out = torch.empty((0,), device=t0.device, dtype=t0.dtype)
            out.set_(base_storage, int(t0.storage_offset()), out_shape, _contiguous_strides(out_shape))
            return out

    return torch.cat([t.detach() for t in tensors], dim=0).contiguous()


def stack_or_reuse_contiguous(
    tensors: Sequence[torch.Tensor],
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Stack equal-shape tensors along dim 0, or return a zero-copy view if already contiguous."""
    if not tensors:
        raise ValueError("stack_or_reuse_contiguous requires at least one tensor")
    t0 = tensors[0].detach()
    target_dtype = dtype if dtype is not None else t0.dtype
    if t0.numel() > 0 and t0.dtype == target_dtype and t0.is_contiguous():
        base_storage = t0.untyped_storage()
        base_ptr = base_storage.data_ptr()
        elem_shape = tuple(int(d) for d in t0.shape)
        stride0 = int(t0.numel())
        expected_off = int(t0.storage_offset())
        can_reuse = base_ptr != 0
        if can_reuse:
            for raw in tensors:
                t = raw.detach()
                if (
                    t.device != t0.device
                    or t.dtype != target_dtype
                    or tuple(int(d) for d in t.shape) != elem_shape
                    or not t.is_contiguous()
                    or t.untyped_storage().data_ptr() != base_ptr
                    or int(t.storage_offset()) != expected_off
                ):
                    can_reuse = False
                    break
                expected_off += stride0
        if can_reuse:
            out_shape = (len(tensors), *elem_shape)
            out = torch.empty((0,), device=t0.device, dtype=target_dtype)
            out.set_(base_storage, int(t0.storage_offset()), out_shape, _contiguous_strides(out_shape))
            return out

    return torch.stack([t.detach() for t in tensors], dim=0).to(dtype=target_dtype).contiguous()


def _cpu_rotated_matmul(
    x_rot2d: torch.Tensor,
    lin: TrellisLinear,
    row_chunk: int = 64,
) -> torch.Tensor:
    """Chunked CPU rotated-space matmul via Mojo tile decode without redundant FWHT."""
    return _cpu_rotated_matmul_tensors(
        x_rot2d,
        lin.packed,
        lin.tile_scales,
        lin.lut_f32,
        out_features=lin.out_features,
        padded_in=lin.padded_in,
        bits=lin.bits,
        trellis_depth=lin.trellis_depth,
        a0=lin.a0,
        a1=lin.a1,
        subspace_dim=lin.subspace_dim,
        row_chunk=row_chunk,
        poly_alu=getattr(lin, "_is_poly_alu", None),
    )


def _linear_forward_from_rotated(
    lin: TrellisLinear,
    x_rot: torch.Tensor,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Evaluate a TrellisLinear directly from pre-rotated activations x_rot (..., padded_in)."""
    svh = getattr(lin, "svh", None)
    out = trellis_linear_rotated_fwd(
        x_rot,
        lin.packed,
        lin.tile_scales,
        lin.lut_f32,
        out_features=lin.out_features,
        padded_in=lin.padded_in,
        bits=lin.bits,
        trellis_depth=lin.trellis_depth,
        a0=lin.a0,
        a1=lin.a1,
        subspace_dim=lin.subspace_dim,
        bias=None if svh is not None else lin.bias,
        op_cfg=lin.op_cfg,
        out_dtype=out_dtype,
        poly_alu=getattr(lin, "_is_poly_alu", None),
    )
    if svh is not None:
        out = (out.to(torch.float32) * svh.to(device=out.device, dtype=torch.float32)).to(out.dtype)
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
        all_input_rotated = all(bool(getattr(m, "input_already_rotated", False)) for m in linears)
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
            if (
                require_shared_signs
                and not all_input_rotated
                and not bool(torch.equal(m.signs_in, ref.signs_in))
            ):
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
        all_input_rotated = all(bool(getattr(m, "input_already_rotated", False)) for m in linears)
        shared_signs = all_input_rotated or all(
            bool(torch.equal(m.signs_in, ref.signs_in)) for m in linears[1:]
        )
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

        fused_packed = cat_or_reuse_contiguous([m.packed for m in linears])
        fused_scales = cat_or_reuse_contiguous([m.tile_scales for m in linears])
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
        x_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run fused INT8 projection on pre-quantized rotated activations."""
        if not self.has_contiguous_packed:
            raise RuntimeError("forward_packed_from_rotated_i8 requires shared_signs and contiguous_splits")
        assert self.fused_linear is not None
        return self.fused_linear.forward_from_rotated_i8(
            x_i8, x_scales, out_dtype=out_dtype, x_bias=x_bias
        )

    def forward_from_rotated_i8(
        self,
        x_i8: torch.Tensor,
        x_scales: torch.Tensor,
        out_dtype: torch.dtype,
        x_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Run fused INT8 projection and split outputs."""
        assert self.shared_signs and self.fused_linear is not None
        y = self.fused_linear.forward_from_rotated_i8(
            x_i8, x_scales, out_dtype=out_dtype, x_bias=x_bias
        )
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

        self._shared_signs: bool = False
        self._shared_ref_idx: int = -1
        trellis_indices = [i for i, m in enumerate(self.bands) if isinstance(m, TrellisLinear)]
        if len(trellis_indices) >= 2:
            ref = self.bands[trellis_indices[0]]
            assert isinstance(ref, TrellisLinear)
            if all(
                self.bands[i].padded_in == ref.padded_in
                and self.bands[i].subspace_dim == ref.subspace_dim
                and bool(torch.equal(self.bands[i].signs_in, ref.signs_in))
                for i in trellis_indices[1:]
            ):
                self._shared_signs = True
                self._shared_ref_idx = trellis_indices[0]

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
        banded_top_k: int | None = None,
        banded_hot_bits: int = 8,
        banded_tail_bits: int = 5,
        fp32_accum: bool = True,
    ) -> BandedLMHeadLinear:
        """Build a multi-band quantized lm_head from an nn.Linear and token probability distribution."""
        if hot_precision not in ("auto", "trellis", "int8", "nf12", "bf16"):
            raise ValueError(
                f"hot_precision must be 'auto', 'trellis', 'int8', 'nf12', or 'bf16', "
                f"got {hot_precision!r}"
            )
        eff_compute_mode = "fp32" if fp32_accum else compute_mode
        vocab_size, in_features = linear.weight.shape
        device = linear.weight.device

        if plan is None:
            if token_probs is None:
                # Deterministic Zipfian prior weighted by row L2 norm when no calibration
                # probabilities are supplied (lower BPE ids correspond to hotter merges).
                ranks = torch.arange(1, vocab_size + 1, dtype=torch.float64, device=device)
                row_norms = linear.weight.detach().to(torch.float64).norm(dim=1).clamp(min=1e-6)
                token_probs = row_norms / ranks
            if banded_top_k is not None:
                probs_1d = token_probs.detach().to(device=device, dtype=torch.float64).reshape(-1)
                if int(probs_1d.numel()) != vocab_size:
                    raise ValueError(
                        f"token_probs length ({int(probs_1d.numel())}) does not match vocab_size ({vocab_size})"
                    )
                probs_norm = probs_1d.clamp(min=0.0)
                total_p = float(probs_norm.sum().item())
                if total_p > 0.0:
                    probs_norm = probs_norm / total_p
                sorted_idx = torch.argsort(probs_norm, descending=True)
                top_k = max(1, min(int(banded_top_k), vocab_size))
                row_bits_plan = torch.full(
                    (vocab_size,), int(banded_tail_bits), dtype=torch.int64, device=device
                )
                row_bits_plan[sorted_idx[:top_k]] = int(banded_hot_bits)
                if top_k < vocab_size:
                    band_bits_plan = [int(banded_hot_bits), int(banded_tail_bits)]
                    band_ranges = [(0, top_k), (top_k, vocab_size)]
                    hot_mass = float(probs_norm[sorted_idx[:top_k]].sum().item())
                    tail_mass = float(probs_norm[sorted_idx[top_k:]].sum().item())
                    band_mass = [hot_mass, tail_mass]
                    exp_bpw = (
                        float(top_k * banded_hot_bits + (vocab_size - top_k) * banded_tail_bits)
                        / float(max(1, vocab_size))
                    )
                else:
                    band_bits_plan = [int(banded_hot_bits)]
                    band_ranges = [(0, vocab_size)]
                    band_mass = [1.0]
                    exp_bpw = float(banded_hot_bits)
                plan = LMHeadBandPlan(
                    vocab_size=vocab_size,
                    n_bands=len(band_bits_plan),
                    band_bits=band_bits_plan,
                    row_bits=row_bits_plan.cpu(),
                    sorted_vocab_indices=sorted_idx.cpu(),
                    band_ranges=band_ranges,
                    band_prob_mass=band_mass,
                    expected_bpw=exp_bpw,
                )
            else:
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
                    compute_mode=eff_compute_mode,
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
        shared_x_rot: torch.Tensor | None = None
        if self._shared_signs and self._shared_ref_idx >= 0:
            ref = self.bands[self._shared_ref_idx]
            assert isinstance(ref, TrellisLinear)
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
            if shared_x_rot is not None and isinstance(mod, TrellisLinear):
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
    banded_top_k: int | None = None,
    banded_hot_bits: int = 8,
    banded_tail_bits: int = 5,
    fp32_accum: bool = True,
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
    - "int8": per-output-channel symmetric INT8 linear layer (~2x smaller).
    - "banded": probability-ranked multi-band BandedLMHeadLinear keeping hot tokens
      at higher precision (e.g. 8-bit top-K / 5-bit tail when banded_top_k is set,
      or probability-allocated multi-band otherwise).

    When ``fp32_accum=True`` (default, LFQ final-block accumulation guard), LM-head
    TrellisLinear modules are forced to ``compute_mode="fp32"`` to eliminate final-block
    logit drift on long-CoT and Gemma-4 models.
    """
    if mode not in ("skip", "nf12", "trellis4", "trellis5", "trellis6", "int8", "banded"):
        raise ValueError(
            "lm_head mode must be 'skip', 'nf12', 'trellis4', 'trellis5', 'trellis6', "
            f"'int8', or 'banded', got {mode!r}"
        )
    if mode == "skip":
        return (0, 0, None) if return_stats else None

    eff_compute_mode = "fp32" if fp32_accum else compute_mode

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
            compute_mode=eff_compute_mode,
        )
        if orig_dev.type != "cpu":
            repl = repl.to(device=orig_dev)
    elif mode == "int8":
        repl = Int8Linear.from_linear(lm_head)
        repl.role = "head"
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
            compute_mode=eff_compute_mode,
            hot_precision=hot_precision,
            banded_top_k=banded_top_k,
            banded_hot_bits=banded_hot_bits,
            banded_tail_bits=banded_tail_bits,
            fp32_accum=fp32_accum,
        )
        if orig_dev.type != "cpu":
            repl = repl.to(device=orig_dev)

    _set_submodule(model, head_path, repl)
    quant_bytes = int(repl.weight_bytes()) if hasattr(repl, "weight_bytes") else orig_bytes
    if return_stats:
        return orig_bytes, quant_bytes, repl
    return repl
