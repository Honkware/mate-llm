"""Zero-overhead JIT-compiled native PyTorch CUDA C++ decode kernels for loom.

Provides lazy JIT compilation of ``loom/csrc/loom_cuda_kernels.cu`` and its
companion translation units via ``torch.utils.cpp_extension.load`` (cached
under ``~/.cache/loom_cuda_ext``) and registers functional
``torch.library.custom_op`` wrappers with fake implementations so
``torch.cuda.CUDAGraph`` and ``torch.compile`` capture cleanly without
Python-eager dispatch overhead.
"""
from __future__ import annotations

from typing import Any

from . import _build, _ops_gdn, _ops_gemv, _ops_kv, _ops_moe
from ._build import (
    _CODE_TO_DTYPE,
    _CSRC_PATH,
    _DEFAULT_CACHE_DIR,
    _DTYPE_TO_CODE,
    _PKG_DIR,
    _cache_build_dir,
    _extra_cuda_cflags,
    _find_nvcc,
    _is_disabled_by_env,
    _parse_arch_list_sm120_targets,
    _strip_cpp_comments_and_strings,
    _use_direct_ext,
    code_to_dtype,
    cuda_source_path,
    dtype_to_code,
    get_cuda_ext,
    get_last_error,
    is_available,
    verify_cuda_source_syntax,
)
from ._ops_gdn import (
    _fake_bf16_skinny_gemv,
    _fake_causal_conv1d_update,
    _fake_gdn_decode_step,
    _fake_gdn_decode_step_fwht_i8,
    _op_bf16_skinny_gemv,
    _op_causal_conv1d_update,
    _op_gdn_decode_step,
    _op_gdn_decode_step_fwht_i8,
    bf16_skinny_gemv,
    causal_conv1d_update,
    conv1d_gdn_decode_step_fwht_i8,
    gdn_decode_step,
    gdn_decode_step_fwht_i8,
    gdn_prefill_chunk,
    loom_cuda_bf16_skinny_gemv,
    loom_cuda_conv1d_gdn_decode_step_fwht_i8,
    loom_cuda_gdn_prefill_chunk,
    loom_cuda_step_advance,
    step_advance,
)
from ._ops_gemv import (
    _fake_bhsd_to_fwht,
    _fake_gemma_postnorm_res_rmsnorm_fwht_i8,
    _fake_nf12_gemv,
    _fake_residual_rmsnorm_fwht,
    _fake_residual_rmsnorm_fwht_multi,
    _fake_rmsnorm_fwht,
    _fake_signed_fwht,
    _fake_swiglu_fwht,
    _fake_trellis_gemv,
    _fake_trellis_gemv_tc,
    _fake_trellis_gemv_tc_v3,
    _fake_trellis_gemv_v2,
    _fake_trellis_gemv_v3,
    _fake_trellis_gemv_v3_i8,
    _op_bhsd_to_fwht,
    _op_gemma_postnorm_res_rmsnorm_fwht_i8,
    _op_nf12_gemv,
    _op_residual_rmsnorm_fwht,
    _op_residual_rmsnorm_fwht_multi,
    _op_rmsnorm_fwht,
    _op_signed_fwht,
    _op_swiglu_fwht,
    _op_trellis_gemv,
    _op_trellis_gemv_tc,
    _op_trellis_gemv_tc_v3,
    _op_trellis_gemv_v2,
    _op_trellis_gemv_v3,
    _op_trellis_gemv_v3_i8,
    bhsd_to_fwht,
    bhsd_to_fwht_i8,
    cptc_decode_tiles,
    cptc_encode_tiles,
    geglu_packed_fwht_i8,
    gemma_postnorm_res_rmsnorm_fwht_i8,
    loom_cuda_bhsd_to_fwht,
    loom_cuda_bhsd_to_fwht_i8,
    loom_cuda_cptc_decode_tiles,
    loom_cuda_cptc_encode_tiles,
    loom_cuda_geglu_packed_fwht_i8,
    loom_cuda_nf12_gemv,
    loom_cuda_residual_rmsnorm_fwht,
    loom_cuda_residual_rmsnorm_fwht_i8,
    loom_cuda_residual_rmsnorm_fwht_multi,
    loom_cuda_rmsnorm_fwht,
    loom_cuda_signed_fwht,
    loom_cuda_swiglu_fwht,
    loom_cuda_swiglu_packed_fwht,
    loom_cuda_swiglu_packed_fwht_i8,
    loom_cuda_trellis_gemv,
    loom_cuda_trellis_gemv_tc,
    loom_cuda_trellis_gemv_tc_v3,
    loom_cuda_trellis_gemv_v2,
    loom_cuda_trellis_gemv_v3,
    loom_cuda_trellis_gemv_v3_i8_preq,
    nf12_gemv,
    residual_rmsnorm_fwht,
    residual_rmsnorm_fwht_i8,
    residual_rmsnorm_fwht_multi,
    rmsnorm_fwht,
    signed_fwht,
    swiglu_fwht,
    swiglu_packed_fwht,
    swiglu_packed_fwht_i8,
    trellis_gemv,
    trellis_gemv_tc,
    trellis_gemv_tc_v3,
    trellis_gemv_v2,
    trellis_gemv_v3,
    trellis_gemv_v3_i8,
    trellis_gemv_v3_i8_preq,
)
from ._ops_kv import (
    _E8_V3_SUPPORTED_RATES,
    _Q4_LUT_CACHE,
    _fake_e8_decode_attn,
    _fake_e8_decode_attn_v2,
    _fake_e8_decode_attn_v3,
    _fake_e8_pack_token,
    _fake_e8_rotate,
    _fake_kvarn_decode_attn,
    _fake_qk_norm_rope_e8_pack,
    _fake_qk_norm_rope_r4_pack,
    _fake_r4kv_decode_attn,
    _op_e8_decode_attn,
    _op_e8_decode_attn_v2,
    _op_e8_decode_attn_v3,
    _op_e8_pack_token,
    _op_e8_rotate,
    _op_kvarn_decode_attn,
    _op_qk_norm_rope_e8_pack,
    _op_qk_norm_rope_r4_pack,
    _op_r4kv_decode_attn,
    e8_decode_attn,
    e8_decode_attn_v2,
    e8_decode_attn_v3,
    e8_pack_token,
    e8_rotate,
    get_e8_q4_lut,
    kvarn_decode_attn,
    loom_cuda_e8_decode_attn,
    loom_cuda_e8_decode_attn_v2,
    loom_cuda_e8_decode_attn_v3,
    loom_cuda_e8_pack_token,
    loom_cuda_e8_rotate,
    loom_cuda_kvarn_decode_attn,
    loom_cuda_qk_norm_rope_e8_pack,
    loom_cuda_r4_unpack_range,
    qk_norm_rope_e8_pack,
    qk_norm_rope_r4_pack,
    r4_pack_range,
    r4_unpack_range,
    r4kv_decode_attn,
)
from ._ops_moe import (
    grouped_moe_trellis_ffn,
    loom_cuda_grouped_moe_trellis_ffn,
)

_DYNAMIC_BUILD_STATE: dict[str, str] = {
    "_EXT": "_EXT_MOD",
    "_EXT_MOD": "_EXT_MOD",
    "_EXT_FAILED": "_EXT_BUILD_FAILED",
    "_EXT_BUILD_FAILED": "_EXT_BUILD_FAILED",
    "_LAST_ERROR": "_LAST_ERROR",
    "_IS_AVAILABLE_CACHE": "_IS_AVAILABLE_CACHE",
}


def __getattr__(name: str) -> Any:
    target = _DYNAMIC_BUILD_STATE.get(name)
    if target is not None:
        return getattr(_build, target)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_DYNAMIC_BUILD_STATE))
