"""loom: CPTC-TQIR trellis quantization, Trellis-QLoRA, and 3-bit IsoQuant KV/MoE kernels in Mojo."""
from __future__ import annotations

from .cptc import CPTCCodebook, effective_bits_from_mse, make_codebook
from .exl3_codec import EXL3CompatCodec, compare_cptc_vs_qtip
from .fused import FusedRMSNorm, fused_chunked_cross_entropy, fused_rope, fused_swiglu
from .gguf_import import GGUFReader, quantize_gguf_to_loom
from .hf import QuantReport, attach_trellis_qlora, export_quantized_model, quantize_model
from .kv_cache import IsoQuantKVCache
from .linear import TrellisLinear, TrellisQLoRALinear
from .moe import Int8Linear, LRUExpertPager, RoleQuantPolicy, TrellisMoEBlock
from .quantize import (
    CPTCTQIRCodec,
    QuantizedMatrix,
    TrellisCodec,
    choose_subspace_dim,
    dequantize_matrix,
    load_checkpoint,
    quantize_matrix,
    save_checkpoint,
)

__all__ = [
    "CPTCCodebook",
    "CPTCTQIRCodec",
    "EXL3CompatCodec",
    "FusedRMSNorm",
    "GGUFReader",
    "Int8Linear",
    "IsoQuantKVCache",
    "LRUExpertPager",
    "QuantReport",
    "QuantizedMatrix",
    "RoleQuantPolicy",
    "TrellisCodec",
    "TrellisLinear",
    "TrellisMoEBlock",
    "TrellisQLoRALinear",
    "attach_trellis_qlora",
    "choose_subspace_dim",
    "compare_cptc_vs_qtip",
    "dequantize_matrix",
    "effective_bits_from_mse",
    "export_quantized_model",
    "fused_chunked_cross_entropy",
    "fused_rope",
    "fused_swiglu",
    "load_checkpoint",
    "make_codebook",
    "quantize_gguf_to_loom",
    "quantize_matrix",
    "quantize_model",
    "save_checkpoint",
]
