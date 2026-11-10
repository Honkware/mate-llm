"""loom: CPTC-TQIR trellis quantization, Trellis-QLoRA, and 3-bit IsoQuant KV/MoE kernels in Mojo."""
from __future__ import annotations

from .cptc import CPTCCodebook, effective_bits_from_mse, make_codebook
from .fused import FusedRMSNorm, fused_chunked_cross_entropy, fused_rope, fused_swiglu
from .kv_cache import IsoQuantKVCache
from .linear import TrellisLinear, TrellisQLoRALinear
from .moe import Int8Linear, LRUExpertPager, RoleQuantPolicy, TrellisMoEBlock
from .quantize import (
    CPTCTQIRCodec,
    QuantizedMatrix,
    TrellisCodec,
    dequantize_matrix,
    load_checkpoint,
    quantize_matrix,
    save_checkpoint,
)

__all__ = [
    "CPTCCodebook",
    "CPTCTQIRCodec",
    "FusedRMSNorm",
    "Int8Linear",
    "IsoQuantKVCache",
    "LRUExpertPager",
    "QuantizedMatrix",
    "RoleQuantPolicy",
    "TrellisCodec",
    "TrellisLinear",
    "TrellisMoEBlock",
    "TrellisQLoRALinear",
    "dequantize_matrix",
    "effective_bits_from_mse",
    "fused_chunked_cross_entropy",
    "fused_rope",
    "fused_swiglu",
    "load_checkpoint",
    "make_codebook",
    "quantize_matrix",
    "save_checkpoint",
]
