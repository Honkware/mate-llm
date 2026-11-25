"""loom: CPTC-TQIR trellis quantization, Trellis-QLoRA, and 3-bit IsoQuant KV/MoE kernels in Mojo."""
from __future__ import annotations

from . import cuda_ext
from .cptc import CPTCCodebook, effective_bits_from_mse, make_codebook
from .double_hadamard import DoubleHadamardTrellisLinear
from .e8_kv import E8_RATE_CONFIGS, E8LatticeKVCache, fit_nova_key_preconditioner
from .exl3_codec import EXL3CompatCodec, compare_cptc_vs_qtip
from .exl3_import import EXL3Linear, convert_exl3_to_loom, read_exl3_dir
from .fast_decode import (
    FastDecodeRunner,
    StaticE8KVCache,
    StaticFP16KVCache,
    is_supported_model,
)
from .fused import FusedRMSNorm, fused_chunked_cross_entropy, fused_rope, fused_swiglu
from .gguf_import import GGUFReader, quantize_gguf_to_loom
from .hf import QuantReport, attach_trellis_qlora, export_quantized_model, quantize_model
from .hf_cache import (
    IsoQuantHFCache,
    enable_fast_e8_attention,
    generate_with_isoquant,
    register_e8_attention,
)
from .kv_cache import IsoQuantKVCache
from .linear import TrellisLinear, TrellisQLoRALinear
from .loftq import loftq_trellis_init, make_loftq_trellis_qlora
from .mlx_import import (
    convert_awq_gptq_to_loom,
    convert_bnb_nf4_to_loom,
    convert_fp4_to_loom,
    convert_fp8_to_loom,
    convert_mlx_to_loom,
    detect_checkpoint_format,
)
from .moe import (
    DeferredColdResidual,
    HybridMoERouterRunner,
    Int8Linear,
    LRCExpertCachePolicy,
    LRUExpertPager,
    MoEExpertStat,
    RoleQuantPolicy,
    TrellisMoEBlock,
    allocate_moe_expert_bits,
)
from .quantize import (
    CPTCTQIRCodec,
    QuantizedMatrix,
    TrellisCodec,
    choose_subspace_dim,
    compute_esg_permutation,
    dequantize_matrix,
    load_checkpoint,
    quantize_matrix,
    save_checkpoint,
)
from .scale_tune import (
    ScaleTunableTrellisLinear,
    ScaleTuneReport,
    cache_reference_logits,
    mix_calibration_batches,
    tune_quantized_scales,
)
from .sensitivity import (
    LMHeadBandPlan,
    LayerSpec,
    SensitivityPlan,
    allocate_layer_bits,
    allocate_mixed_precision,
    build_calibration_mixture,
    build_probability_banded_lm_head_plan,
    score_layer_sensitivity,
    score_modules_kl_grad,
)
from .server import LoomEngine, create_server, run_interactive_chat, serve_model
from .speculative import (
    FRSpecVocabHead,
    NativeMTPDrafter,
    SpeculativeChunk,
    SpeculativeConfig,
    SpeculativeDecoder,
    SpeculativeStats,
    SuffixSpeculator,
)

__all__ = [
    "CPTCCodebook",
    "CPTCTQIRCodec",
    "DeferredColdResidual",
    "DoubleHadamardTrellisLinear",
    "E8LatticeKVCache",
    "E8_RATE_CONFIGS",
    "EXL3CompatCodec",
    "EXL3Linear",
    "FRSpecVocabHead",
    "FastDecodeRunner",
    "FusedRMSNorm",
    "GGUFReader",
    "HybridMoERouterRunner",
    "Int8Linear",
    "IsoQuantHFCache",
    "IsoQuantKVCache",
    "LMHeadBandPlan",
    "LRCExpertCachePolicy",
    "LRUExpertPager",
    "LayerSpec",
    "LoomEngine",
    "MoEExpertStat",
    "NativeMTPDrafter",
    "QuantReport",
    "QuantizedMatrix",
    "RoleQuantPolicy",
    "ScaleTunableTrellisLinear",
    "ScaleTuneReport",
    "SensitivityPlan",
    "SpeculativeChunk",
    "SpeculativeConfig",
    "SpeculativeDecoder",
    "SpeculativeStats",
    "StaticE8KVCache",
    "StaticFP16KVCache",
    "SuffixSpeculator",
    "TrellisCodec",
    "TrellisLinear",
    "TrellisMoEBlock",
    "TrellisQLoRALinear",
    "allocate_layer_bits",
    "allocate_mixed_precision",
    "allocate_moe_expert_bits",
    "attach_trellis_qlora",
    "build_calibration_mixture",
    "build_probability_banded_lm_head_plan",
    "cache_reference_logits",
    "choose_subspace_dim",
    "compare_cptc_vs_qtip",
    "compute_esg_permutation",
    "convert_awq_gptq_to_loom",
    "convert_bnb_nf4_to_loom",
    "convert_exl3_to_loom",
    "convert_fp4_to_loom",
    "convert_fp8_to_loom",
    "convert_mlx_to_loom",
    "create_server",
    "cuda_ext",
    "dequantize_matrix",
    "detect_checkpoint_format",
    "effective_bits_from_mse",
    "enable_fast_e8_attention",
    "export_quantized_model",
    "fit_nova_key_preconditioner",
    "fused_chunked_cross_entropy",
    "fused_rope",
    "fused_swiglu",
    "generate_with_isoquant",
    "is_supported_model",
    "load_checkpoint",
    "loftq_trellis_init",
    "make_codebook",
    "make_loftq_trellis_qlora",
    "mix_calibration_batches",
    "quantize_gguf_to_loom",
    "quantize_matrix",
    "quantize_model",
    "read_exl3_dir",
    "register_e8_attention",
    "run_interactive_chat",
    "save_checkpoint",
    "score_layer_sensitivity",
    "score_modules_kl_grad",
    "serve_model",
    "tune_quantized_scales",
]
