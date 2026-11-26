"""Grouped MoE CPTC-TQIR CUDA op wrappers for loom.cuda_ext."""
from __future__ import annotations

import torch

from ._build import _use_direct_ext, code_to_dtype, dtype_to_code, get_cuda_ext


@torch.library.custom_op("loom::grouped_moe_trellis_ffn", mutates_args=())
def _op_grouped_moe_trellis_ffn(
    x_rot_i8: torch.Tensor,
    x_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    slot_table: torch.Tensor,
    gate_up_packed: torch.Tensor,
    gate_up_scales: torch.Tensor,
    down_packed: torch.Tensor,
    down_scales: torch.Tensor,
    down_signs_in: torch.Tensor,
    lut_f32: torch.Tensor,
    hidden_size: int,
    inter_size: int,
    subspace_dim: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    act_kind: int,
    out_dtype_code: int,
    deterministic_psr: bool,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.loom_cuda_grouped_moe_trellis_ffn(
        x_rot_i8,
        x_scales,
        topk_ids,
        topk_weights,
        slot_table,
        gate_up_packed,
        gate_up_scales,
        down_packed,
        down_scales,
        down_signs_in,
        lut_f32,
        int(hidden_size),
        int(inter_size),
        int(subspace_dim),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(act_kind),
        int(out_dtype_code),
        bool(deterministic_psr),
    )


@_op_grouped_moe_trellis_ffn.register_fake
def _fake_grouped_moe_trellis_ffn(
    x_rot_i8: torch.Tensor,
    x_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    slot_table: torch.Tensor,
    gate_up_packed: torch.Tensor,
    gate_up_scales: torch.Tensor,
    down_packed: torch.Tensor,
    down_scales: torch.Tensor,
    down_signs_in: torch.Tensor,
    lut_f32: torch.Tensor,
    hidden_size: int,
    inter_size: int,
    subspace_dim: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    act_kind: int,
    out_dtype_code: int,
    deterministic_psr: bool,
) -> torch.Tensor:
    return torch.empty(
        (x_rot_i8.shape[0], int(hidden_size)),
        dtype=code_to_dtype(int(out_dtype_code)),
        device=x_rot_i8.device,
    )


def grouped_moe_trellis_ffn(
    x_rot_i8: torch.Tensor,
    x_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    slot_table: torch.Tensor,
    gate_up_packed: torch.Tensor,
    gate_up_scales: torch.Tensor,
    down_packed: torch.Tensor,
    down_scales: torch.Tensor,
    down_signs_in: torch.Tensor,
    lut_f32: torch.Tensor,
    hidden_size: int,
    inter_size: int,
    subspace_dim: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    act_kind: int = 0,
    out_dtype: torch.dtype | None = None,
    deterministic_psr: bool = True,
) -> torch.Tensor:
    """CUDA-Graph-safe grouped top-k CPTC-TQIR MoE FFN dispatch wrapper."""
    orig_shape = x_rot_i8.shape
    x_2d = x_rot_i8 if x_rot_i8.ndim == 2 else x_rot_i8.reshape(-1, orig_shape[-1])
    x_sc_2d = x_scales if x_scales.ndim == 2 else x_scales.reshape(x_2d.shape[0], -1)
    ids_2d = topk_ids if topk_ids.ndim == 2 else topk_ids.reshape(x_2d.shape[0], -1)
    w_2d = topk_weights if topk_weights.ndim == 2 else topk_weights.reshape(x_2d.shape[0], -1)
    if gate_up_packed.dtype == torch.uint8:
        gate_up_packed = gate_up_packed.contiguous().view(torch.int32)
    if down_packed.dtype == torch.uint8:
        down_packed = down_packed.contiguous().view(torch.int32)
    code = dtype_to_code(torch.bfloat16 if out_dtype is None else out_dtype)

    if _use_direct_ext():
        ext = get_cuda_ext()
        y_2d = ext.loom_cuda_grouped_moe_trellis_ffn(
            x_2d,
            x_sc_2d,
            ids_2d,
            w_2d,
            slot_table,
            gate_up_packed,
            gate_up_scales,
            down_packed,
            down_scales,
            down_signs_in,
            lut_f32,
            int(hidden_size),
            int(inter_size),
            int(subspace_dim),
            int(bits),
            int(trellis_depth),
            int(a0),
            int(a1),
            int(act_kind),
            int(code),
            bool(deterministic_psr),
        )
    else:
        y_2d = torch.ops.loom.grouped_moe_trellis_ffn(
            x_2d,
            x_sc_2d,
            ids_2d,
            w_2d,
            slot_table,
            gate_up_packed,
            gate_up_scales,
            down_packed,
            down_scales,
            down_signs_in,
            lut_f32,
            int(hidden_size),
            int(inter_size),
            int(subspace_dim),
            int(bits),
            int(trellis_depth),
            int(a0),
            int(a1),
            int(act_kind),
            int(code),
            bool(deterministic_psr),
        )

    if len(orig_shape) <= 2:
        return y_2d
    return y_2d.reshape(*orig_shape[:-1], int(hidden_size))


loom_cuda_grouped_moe_trellis_ffn = grouped_moe_trellis_ffn

__all__ = [
    "_fake_grouped_moe_trellis_ffn",
    "_op_grouped_moe_trellis_ffn",
    "code_to_dtype",
    "dtype_to_code",
    "grouped_moe_trellis_ffn",
    "loom_cuda_grouped_moe_trellis_ffn",
]
