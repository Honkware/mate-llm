"""Grouped MoE CPTC-TQIR CUDA op wrappers for loom.cuda_ext."""
from __future__ import annotations

import torch

from ._build import code_to_dtype, dtype_to_code, get_cuda_ext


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
    ext = get_cuda_ext()
    fn = getattr(ext, "loom_cuda_grouped_moe_trellis_ffn", None)
    if fn is None:
        raise NotImplementedError(
            "loom_cuda_grouped_moe_trellis_ffn native kernel is not yet registered"
        )
    code = dtype_to_code(torch.bfloat16 if out_dtype is None else out_dtype)
    return fn(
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
        int(code),
        bool(deterministic_psr),
    )


loom_cuda_grouped_moe_trellis_ffn = grouped_moe_trellis_ffn

__all__ = [
    "code_to_dtype",
    "dtype_to_code",
    "grouped_moe_trellis_ffn",
    "loom_cuda_grouped_moe_trellis_ffn",
]
