"""Dual PyTorch/NumPy bridge to Mojo kernels (Apache-2.0 C-ABI + optional MAX GPU ops)."""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_LIB: ctypes.CDLL | None = None
_MAX_OPS: object | None = None
_MAX_PROBED = False
_MAX_LAST_ERROR: Exception | None = None
_MAX_DECLARED_OPS: dict[str, Any] | None = None
_MAX_DECLARED_PROBED = False

_PKG_DIR = Path(__file__).resolve().parent
_REPO_DIR = _PKG_DIR.parent
_DEFAULT_LIB = _PKG_DIR / "libmate.so"


def _build_shared_lib(out_path: Path) -> Path:
    abi_src = _REPO_DIR / "mojo" / "abi.mojo"
    if not abi_src.is_file():
        raise FileNotFoundError(f"missing Mojo sources at {abi_src}")

    mojo_bin = Path(sys.executable).parent / "mojo"
    if not mojo_bin.is_file():
        found = shutil.which("mojo")
        if not found:
            raise RuntimeError("mojo compiler not found on PATH or in current venv")
        mojo_bin = Path(found)

    cmd = [
        str(mojo_bin),
        "build",
        "--emit",
        "shared-lib",
        "-O3",
        "-I",
        str(_REPO_DIR / "mojo"),
        str(abi_src),
        "-o",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)
    return out_path


def get_lib() -> ctypes.CDLL:
    """Load libmate.so, compiling it from mojo/abi.mojo on first use if needed."""
    global _LIB
    if _LIB is not None:
        return _LIB

    lib_path = _DEFAULT_LIB
    if not lib_path.is_file():
        _build_shared_lib(lib_path)

    lib = ctypes.CDLL(str(lib_path))
    vp = ctypes.c_void_p
    i64 = ctypes.c_int64
    f32 = ctypes.c_float

    lib.mate_fwht_rows.argtypes = [vp, i64, i64, i64]
    lib.mate_signed_fwht_rows.argtypes = [vp, vp, vp, i64, i64, i64, i64]
    lib.mate_cptc_encode_tiles.argtypes = [vp, vp, vp, vp, i64, i64, i64, i64, i64, i64, i64]
    lib.mate_cptc_decode_tiles_f32.argtypes = [vp, vp, vp, vp, i64, i64, i64, i64, i64, i64]
    lib.mate_cptc_decode_tiles_i8.argtypes = [vp, vp, vp, i64, i64, i64, i64, i64, i64]

    lib.mate_trellis_linear_fwd_f32.argtypes = [
        vp, vp, vp, vp, vp, vp, i64, i64, i64, i64, i64, i64, i64, i64,
    ]
    lib.mate_trellis_linear_fwd_i8.argtypes = [
        vp, vp, vp, vp, f32, vp, vp, i64, i64, i64, i64, i64, i64, i64, i64,
    ]
    lib.mate_trellis_linear_bwd_dx.argtypes = [
        vp, vp, vp, vp, vp, vp, i64, i64, i64, i64, i64, i64, i64, i64,
    ]

    lib.mate_rmsnorm_fwd.argtypes = [vp, vp, vp, vp, i64, i64, f32]
    lib.mate_rmsnorm_bwd.argtypes = [vp, vp, vp, vp, vp, vp, i64, i64]
    lib.mate_rope_apply.argtypes = [vp, vp, i64, i64, i64, i64, f32, i64]
    lib.mate_swiglu_fwd.argtypes = [vp, vp, vp, i64]
    lib.mate_swiglu_bwd.argtypes = [vp, vp, vp, vp, vp, i64]
    lib.mate_chunked_ce_fwd_bwd.argtypes = [
        vp, vp, vp, vp, vp, vp, i64, i64, i64, i64, i64, i64,
    ]

    lib.mate_isoquant_rotate.argtypes = [vp, vp, i64, i64]
    lib.mate_isoquant_pack_3bit.argtypes = [vp, vp, vp, vp, vp, i64, i64]
    lib.mate_isoquant_decode_attn.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, i64, i64, f32,
    ]
    lib.mate_e8_decode_attn_f32.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, i64, i64, i64, i64, f32,
    ]

    if hasattr(lib, "mate_cpu_pool_create"):
        lib.mate_cpu_pool_create.argtypes = [i64]
        lib.mate_cpu_pool_create.restype = i64
        lib.mate_cpu_pool_destroy.argtypes = [i64]
        lib.mate_cpu_pool_destroy.restype = None

        lib.mate_cpu_arena_create.argtypes = [i64, i64, i64, i64, i64, i64]
        lib.mate_cpu_arena_create.restype = i64
        lib.mate_cpu_arena_destroy.argtypes = [i64]
        lib.mate_cpu_arena_destroy.restype = None

        lib.mate_repack_cptc_r8_size.argtypes = [i64, i64, i64]
        lib.mate_repack_cptc_r8_size.restype = i64
        lib.mate_repack_cptc_r8.argtypes = [vp, vp, i64, i64, i64, i64]
        lib.mate_repack_cptc_r8.restype = None

        lib.mate_ih4_cpu_gemv_r8.argtypes = [
            vp, vp, vp, vp, vp, vp,
            i64, i64, i64, i64, i64, i64, i64, f32, i64, i64, i64,
        ]
        lib.mate_ih4_cpu_gemv_r8.restype = None

        lib.mate_cpu_fwht_quant_i16_xsum.argtypes = [
            vp, vp, vp, vp, vp, i64, i64, i64,
        ]
        lib.mate_cpu_fwht_quant_i16_xsum.restype = None

        lib.mate_cpu_fused_res_rmsnorm_fwht_i16_xsum.argtypes = [
            vp, vp, vp, vp, vp, vp, vp,
            i64, i64, i64, f32, i64, i64, f32,
        ]
        lib.mate_cpu_fused_res_rmsnorm_fwht_i16_xsum.restype = None

        lib.mate_cpu_fused_swiglu_fwht_i16_xsum.argtypes = [
            vp, vp, vp, vp, vp, vp,
            i64, i64, i64, i64, i64,
        ]
        lib.mate_cpu_fused_swiglu_fwht_i16_xsum.restype = None

        lib.mate_cpu_fused_qk_norm_rope_r4_pack.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
            i64, i64, i64, i64, i64, i64, i64,
            f32, f32,
            i64, i64, i64, i64, i64, i64, i64,
        ]
        lib.mate_cpu_fused_qk_norm_rope_r4_pack.restype = None

        lib.mate_cpu_r4kv_decode_attn_m.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
            i64, i64, i64, i64, i64, i64,
            f32,
            i64, i64, i64, i64, i64, i64, i64,
        ]
        lib.mate_cpu_r4kv_decode_attn_m.restype = None

        lib.mate_cpu_suffix_speculate.argtypes = [vp, i64, vp, i64, i64, i64]
        lib.mate_cpu_suffix_speculate.restype = i64

        lib.mate_cpu_rmsnorm_f32.argtypes = [vp, vp, vp, i64, i64, f32, f32]
        lib.mate_cpu_rmsnorm_f32.restype = None

        lib.mate_cpu_argmax_f32.argtypes = [vp, i64]
        lib.mate_cpu_argmax_f32.restype = i64

        lib.mate_cpu_transformer_layer_m.argtypes = [
            vp, vp, vp, i64, i64,
            vp, vp, vp, i64,
            vp, vp, vp, i64,
            vp, vp, vp, i64,
            vp, vp, vp, i64,
            vp, vp, vp, vp,
            i64, i64,
            i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64,
            f32,
            i64, i64, i64,
            f32, f32,
            i64,
            f32,
            i64, i64,
        ]
        lib.mate_cpu_transformer_layer_m.restype = None

        lib.mate_cpu_forward_layers_m.argtypes = [
            vp, vp, vp, i64, i64,
            vp, vp, vp, i64,
            vp, vp, vp, i64,
            vp, vp, vp, i64,
            vp, vp, vp, i64,
            vp, vp, vp, vp,
            i64, i64, i64,
            i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64,
            f32,
            i64, i64, i64,
            f32, f32,
            i64,
            f32,
            i64, i64,
        ]
        lib.mate_cpu_forward_layers_m.restype = None

    if hasattr(lib, "mate_cpu_prefer_u7_lut"):
        lib.mate_cpu_prefer_u7_lut.argtypes = []
        lib.mate_cpu_prefer_u7_lut.restype = i64

        lib.mate_repack_cptc_u7_row_size.argtypes = [i64, i64, i64]
        lib.mate_repack_cptc_u7_row_size.restype = i64

        lib.mate_repack_cptc_u7_rows.argtypes = [vp, vp, i64, i64, i64, i64]
        lib.mate_repack_cptc_u7_rows.restype = None

        lib.mate_build_ih4_u7_luts.argtypes = [i64, i64, i64, i64, i64]
        lib.mate_build_ih4_u7_luts.restype = None

        lib.mate_ih4_cpu_gemv_u7.argtypes = [
            vp, vp, vp, vp, vp, vp,
            i64, i64, i64,
            i64, i64, i64, i64, i64, i64, i64, f32, i64, i64, i64,
        ]
        lib.mate_ih4_cpu_gemv_u7.restype = None

        lib.mate_cpu_forward_layers_u7_m.argtypes = [
            vp, vp, vp, i64, i64,
            vp, vp, vp, i64,
            vp, vp, vp, i64,
            vp, vp, vp, i64,
            vp, vp, vp, i64,
            vp, vp, vp, vp,
            i64, i64, i64,
            i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64,
            f32,
            i64, i64, i64,
            f32, f32,
            i64,
            f32,
            i64, i64,
            i64, i64, i64,
        ]
        lib.mate_cpu_forward_layers_u7_m.restype = None

    i32 = ctypes.c_int32
    if hasattr(lib, "mate_hrq_repacked_nbytes"):
        lib.mate_hrq_repacked_nbytes.argtypes = [i32, i32, i32]
        lib.mate_hrq_repacked_nbytes.restype = i64
    if hasattr(lib, "mate_hrq_scales_nbytes"):
        lib.mate_hrq_scales_nbytes.argtypes = [i32, i32, i32]
        lib.mate_hrq_scales_nbytes.restype = i64
    if hasattr(lib, "mate_hrq_repack"):
        lib.mate_hrq_repack.argtypes = [i32, vp, vp, i32, i32, vp, vp]
        lib.mate_hrq_repack.restype = i32
    if hasattr(lib, "mate_hrq_gemv_pool"):
        lib.mate_hrq_gemv_pool.argtypes = [
            i32, vp, vp, vp, vp, vp, i32, i32, i32, i32, i32,
        ]
        lib.mate_hrq_gemv_pool.restype = i32
    if hasattr(lib, "mate_hrq_dequant_f32"):
        lib.mate_hrq_dequant_f32.argtypes = [
            i32, vp, vp, vp, vp, i32, i32, i32,
        ]
        lib.mate_hrq_dequant_f32.restype = i32
    if hasattr(lib, "mate_cpu_forward_layers_hrq_m"):
        lib.mate_cpu_forward_layers_hrq_m.argtypes = [
            vp,                                         # x_in_out
            i32, i32, i32, i32, i32, i32, i32, i32, i32,  # M, n_layers, H, H_q, H_kv, D, I, pos_start, max_seq
            f32,                                        # rms_eps
            i32, i32, i32, i32, i32, i32,               # has_qk_norm, kv_bits, qkv_fmt, o_fmt, gu_fmt, down_fmt
            vp, vp, vp, vp,                             # in_norm_w, post_norm_w, q_norm_w, k_norm_w ptrs
            vp, vp, vp,                                 # qkv packed, scales, signs ptrs
            vp, vp, vp,                                 # o packed, scales, signs ptrs
            vp, vp, vp,                                 # gu packed, scales, signs ptrs
            vp, vp, vp,                                 # down packed, scales, signs ptrs
            vp, vp, vp, vp,                             # k_packed, k_scales, v_packed, v_scales ptrs
            vp, vp,                                     # cos_ptr, sin_ptr
            vp,                                         # final_norm_w_ptr
            i32, i32,                                   # lm_fmt, lm_vocab
            vp, vp, vp, vp,                             # lm_packed, lm_scales, lm_signs, logits_out ptrs
            i32, i32,                                   # last_only, n_threads
        ]
        lib.mate_cpu_forward_layers_hrq_m.restype = i32
    if hasattr(lib, "mate_hrq_moe_cold_experts_pool"):
        lib.mate_hrq_moe_cold_experts_pool.argtypes = [
            vp,                                         # pool_ptr (nullable)
            vp,                                         # x_f32
            vp, vp, vp,                                 # cold_tok_ids, cold_expert_ids, cold_weights
            i32,                                        # n_cold_jobs
            vp, vp,                                     # gate_up_ptrs, gate_up_sc
            vp, vp,                                     # down_ptrs, down_sc
            vp, vp,                                     # signs_in, down_signs
            i32, i32, i32, i32,                         # hrq_fmt, hidden_size, inter_size, act_kind
            vp,                                         # out_f32
        ]
        lib.mate_hrq_moe_cold_experts_pool.restype = i32
    if hasattr(lib, "mate_async_spin_pool_create"):
        lib.mate_async_spin_pool_create.argtypes = [i32, i32]
        lib.mate_async_spin_pool_create.restype = vp
    if hasattr(lib, "mate_async_spin_pool_destroy"):
        lib.mate_async_spin_pool_destroy.argtypes = [vp]
        lib.mate_async_spin_pool_destroy.restype = None
    if hasattr(lib, "mate_hrq_moe_submit_async"):
        lib.mate_hrq_moe_submit_async.argtypes = [
            vp,                                         # pool_ptr (nullable)
            vp,                                         # x_f32
            vp, vp, vp,                                 # cold_tok_ids, cold_expert_ids, cold_weights
            i32,                                        # n_cold_jobs
            vp, vp,                                     # gate_up_ptrs, gate_up_sc
            vp, vp,                                     # down_ptrs, down_sc
            vp, vp,                                     # signs_in, down_signs
            i32, i32, i32, i32,                         # hrq_fmt, hidden_size, inter_size, act_kind
            vp,                                         # out_f32
        ]
        lib.mate_hrq_moe_submit_async.restype = i64
    if hasattr(lib, "mate_hrq_moe_wait"):
        lib.mate_hrq_moe_wait.argtypes = [i64]
        lib.mate_hrq_moe_wait.restype = i32
    if hasattr(lib, "mate_hrq_moe_poll"):
        lib.mate_hrq_moe_poll.argtypes = [i64]
        lib.mate_hrq_moe_poll.restype = i32
    if hasattr(lib, "mate_cpu_suffix_propose"):
        lib.mate_cpu_suffix_propose.argtypes = [vp, i32, i32, vp, vp]
        lib.mate_cpu_suffix_propose.restype = i32
    if hasattr(lib, "mate_cpu_fsm_mask_logits"):
        lib.mate_cpu_fsm_mask_logits.argtypes = [vp, i32, vp]
        lib.mate_cpu_fsm_mask_logits.restype = i32

    _LIB = lib
    return lib


def get_max_gpu_ops() -> object | None:
    """Optionally load MAX CustomOpLibrary for zero-copy CUDA/ROCm/Metal PyTorch dispatch."""
    global _MAX_OPS, _MAX_PROBED, _MAX_LAST_ERROR
    if os.environ.get("MATE_DISABLE_MAX_OPS") == "1":
        return None
    if _MAX_PROBED:
        return _MAX_OPS
    _MAX_PROBED = True
    ops_dir = _REPO_DIR / "max_ops"
    if not ops_dir.is_dir():
        return None
    try:
        from max.experimental.torch import CustomOpLibrary  # type: ignore[import-not-found]
    except ImportError as exc:
        _MAX_LAST_ERROR = exc
        return None
    try:
        _MAX_OPS = CustomOpLibrary(ops_dir)
    except Exception as exc:
        _MAX_LAST_ERROR = exc
        _MAX_OPS = None
    return _MAX_OPS


MAX_DECLARED_OP_SPECS: dict[str, dict[str, Any]] = {
    "mate_trellis_linear_fwd": {
        "module": "mate_ops.mojo",
        "input_ranks": (2, 1, 1, 1, 1),
        "output_ranks": (2,),
        "attrs": {},
        "rank_polymorphic": True,
    },
    "mate_trellis_linear_bwd_dx": {
        "module": "mate_ops.mojo",
        "input_ranks": (2, 1, 1, 1, 1),
        "output_ranks": (2,),
        "attrs": {},
        "rank_polymorphic": True,
    },
    "mate_trellis_gemv_m1": {
        "module": "gemv_m1_ops.mojo",
        "input_ranks": (2, 1, 1, 1, 1),
        "output_ranks": (2,),
        "attrs": {},
        "rank_polymorphic": True,
    },
    "mate_trellis_gemv_m1_swiglu": {
        "module": "gemv_m1_ops.mojo",
        "input_ranks": (2, 1, 1, 1, 1),
        "output_ranks": (2,),
        "attrs": {},
        "rank_polymorphic": True,
    },
    "mate_isoquant_decode_attn": {
        "module": "mate_ops.mojo",
        "input_ranks": (3, 4, 3, 4, 3, 2, 2, 1, 1),
        "output_ranks": (3,),
        "attrs": {},
        "rank_polymorphic": True,
    },
    "mate_isoquant_decode_attn_v2": {
        "module": "mate_ops.mojo",
        "input_ranks": (3, 4, 3, 4, 3, 2, 2, 1),
        "output_ranks": (3,),
        "attrs": {"attn_scale": "float32"},
        "rank_polymorphic": True,
    },
    "mate_cptc_encode_tiles": {
        "module": "mate_ops.mojo",
        "input_ranks": (2, 1, 1),
        "output_ranks": (1, 1),
        "attrs": {},
        "rank_polymorphic": True,
    },
    "mate_cptc_decode_tiles": {
        "module": "mate_ops.mojo",
        "input_ranks": (1, 1, 1, 1),
        "output_ranks": (2,),
        "attrs": {},
        "rank_polymorphic": True,
    },
    "mate_e8_decode_attn": {
        "module": "e8_ops.mojo",
        "input_ranks": (3, 4, 3, 4, 3, 1, 1, 1),
        "output_ranks": (3,),
        "attrs": {},
        "rank_polymorphic": True,
    },
    "mate_e8_decode_attn_splitk": {
        "module": "e8_ops.mojo",
        "input_ranks": (3, 4, 3, 4, 3, 1, 1, 1),
        "output_ranks": (3, 4, 3, 3),
        "attrs": {},
        "rank_polymorphic": True,
    },
    "mate_gdn_decode_step": {
        "module": "gdn_ops.mojo",
        "input_ranks": (2, 3, 2, 2, 1, 1, 1, 1),
        "output_ranks": (2, 4),
        "attrs": {"norm_eps": "float32"},
        "rank_polymorphic": True,
    },
    "mate_gdn_prefill_chunk": {
        "module": "gdn_ops.mojo",
        "input_ranks": (3, 4, 3, 3, 1, 1, 1, 1),
        "output_ranks": (3, 4),
        "attrs": {"norm_eps": "float32"},
        "rank_polymorphic": True,
    },
    "mate_gdn_state_fold": {
        "module": "gdn_ops.mojo",
        "input_ranks": (4, 4, 3, 3, 1, 1),
        "output_ranks": (4,),
        "attrs": {},
        "rank_polymorphic": True,
    },
}


def declare_max_custom_ops(ops_dir: Path | None = None) -> dict[str, Any] | None:
    """Register MATE custom ops via MAX 26.7 custom.declare() with clean non-MAX fallback."""
    global _MAX_DECLARED_OPS, _MAX_DECLARED_PROBED, _MAX_LAST_ERROR
    if os.environ.get("MATE_DISABLE_MAX_OPS") == "1":
        return None
    use_cache = ops_dir is None
    if use_cache and _MAX_DECLARED_PROBED:
        return _MAX_DECLARED_OPS

    target_dir = ops_dir if ops_dir is not None else (_REPO_DIR / "max_ops")
    if not target_dir.is_dir():
        if use_cache:
            _MAX_DECLARED_PROBED = True
            _MAX_DECLARED_OPS = None
        return None

    declared: dict[str, Any] | None = None
    try:
        from max.experimental.custom import declare  # type: ignore[import-not-found]
    except ImportError as exc:
        _MAX_LAST_ERROR = exc
        lib = get_max_gpu_ops() if use_cache else None
        if lib is not None:
            fallback: dict[str, Any] = {}
            for op_name in MAX_DECLARED_OP_SPECS:
                if hasattr(lib, op_name):
                    fallback[op_name] = getattr(lib, op_name)
            declared = fallback if fallback else None
    else:
        ops_map: dict[str, Any] = {}
        try:
            for op_name, spec in MAX_DECLARED_OP_SPECS.items():
                try:
                    ops_map[op_name] = declare(
                        op_name,
                        custom_extensions=[target_dir],
                        input_ranks=spec["input_ranks"],
                        output_ranks=spec["output_ranks"],
                        attrs=spec["attrs"],
                    )
                except TypeError:
                    ops_map[op_name] = declare(
                        op_name,
                        custom_extensions=[target_dir],
                    )
            declared = ops_map
        except Exception as exc:
            _MAX_LAST_ERROR = exc
            declared = None

    if use_cache:
        _MAX_DECLARED_PROBED = True
        _MAX_DECLARED_OPS = declared
    return declared


def get_max_declared_op(name: str) -> Any | None:
    """Return a single MAX 26.7 declared custom op, falling back to CustomOpLibrary."""
    if os.environ.get("MATE_DISABLE_MAX_OPS") == "1":
        return None
    declared = declare_max_custom_ops()
    if declared is not None and declared.get(name) is not None:
        return declared[name]
    lib = get_max_gpu_ops()
    if lib is not None and hasattr(lib, name):
        return getattr(lib, name)
    return None


def get_max_gdn_ops() -> dict[str, Any] | None:
    """Return the 3 MAX 26.7 GDN custom ops if all are available, else None."""
    if os.environ.get("MATE_DISABLE_MAX_OPS") == "1":
        return None
    decode_step = get_max_declared_op("mate_gdn_decode_step")
    prefill_chunk = get_max_declared_op("mate_gdn_prefill_chunk")
    state_fold = get_max_declared_op("mate_gdn_state_fold")
    if decode_step is None or prefill_chunk is None or state_fold is None:
        return None
    return {
        "decode_step": decode_step,
        "prefill_chunk": prefill_chunk,
        "state_fold": state_fold,
    }


def reset_max_ops_cache() -> None:
    """Reset cached MAX CustomOpLibrary and custom.declare() probe state (for tests)."""
    global _MAX_OPS, _MAX_PROBED, _MAX_LAST_ERROR, _MAX_DECLARED_OPS, _MAX_DECLARED_PROBED
    _MAX_OPS = None
    _MAX_PROBED = False
    _MAX_LAST_ERROR = None
    _MAX_DECLARED_OPS = None
    _MAX_DECLARED_PROBED = False


def as_f32_contiguous(x: torch.Tensor) -> torch.Tensor:
    if x.dtype != torch.float32:
        x = x.to(torch.float32)
    return x.contiguous()


def np_ptr(arr: np.ndarray) -> int:
    assert arr.flags["C_CONTIGUOUS"], "array must be C-contiguous"
    return int(arr.ctypes.data)


def alloc_aligned_u8(n_bytes: int, alignment: int = 64) -> np.ndarray:
    """Allocate a C-contiguous uint8 numpy buffer whose start address is aligned to `alignment`."""
    size = max(1, int(n_bytes))
    raw = np.empty(size + alignment, dtype=np.uint8)
    rem = int(raw.ctypes.data) % alignment
    off = 0 if rem == 0 else (alignment - rem)
    return raw[off : off + size]


def cpu_pool_create(num_threads: int = 0) -> int:
    return int(get_lib().mate_cpu_pool_create(int(num_threads)))


def cpu_pool_destroy(pool_ptr: int) -> None:
    if pool_ptr:
        get_lib().mate_cpu_pool_destroy(int(pool_ptr))


def cpu_arena_create(
    m_max: int,
    hidden: int,
    qkv_dim: int,
    inter_dim: int,
    vocab: int,
    subspace_dim: int,
) -> int:
    return int(
        get_lib().mate_cpu_arena_create(
            int(m_max), int(hidden), int(qkv_dim), int(inter_dim), int(vocab), int(subspace_dim)
        )
    )


def cpu_arena_destroy(arena_ptr: int) -> None:
    if arena_ptr:
        get_lib().mate_cpu_arena_destroy(int(arena_ptr))


def repack_cptc_r8_size(n_blocks: int, n_groups: int, bits: int) -> int:
    return int(get_lib().mate_repack_cptc_r8_size(int(n_blocks), int(n_groups), int(bits)))


def repack_cptc_r8(
    packed_w: np.ndarray,
    n_blocks: int,
    n_groups: int,
    bits: int,
    trellis_depth: int,
    out: np.ndarray | None = None,
) -> np.ndarray:
    pw = np.ascontiguousarray(packed_w, dtype=np.uint8)
    req = repack_cptc_r8_size(n_blocks, n_groups, bits)
    if out is None:
        r8 = alloc_aligned_u8(req, alignment=64)
    else:
        r8 = np.ascontiguousarray(out, dtype=np.uint8)
        if r8.nbytes < req:
            raise ValueError(f"r8 output buffer too small: {r8.nbytes} < {req}")
    get_lib().mate_repack_cptc_r8(
        np_ptr(pw), np_ptr(r8), int(n_blocks), int(n_groups), int(bits), int(trellis_depth)
    )
    return r8


def cpu_fwht_quant_i16_xsum(
    x: np.ndarray,
    signs_in: np.ndarray,
    subspace_dim: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_c = np.ascontiguousarray(x, dtype=np.float32)
    sg_c = np.ascontiguousarray(signs_in, dtype=np.int8)
    if x_c.ndim == 1:
        batch_m, in_k = 1, int(x_c.shape[0])
    else:
        batch_m, in_k = int(x_c.shape[0]), int(x_c.shape[1])
    n_groups = in_k // int(subspace_dim)
    x_i16 = np.empty((batch_m, in_k), dtype=np.int16)
    x_scales = np.empty((batch_m, n_groups), dtype=np.float32)
    x_sum = np.empty((batch_m, n_groups), dtype=np.int32)
    get_lib().mate_cpu_fwht_quant_i16_xsum(
        np_ptr(x_c),
        np_ptr(sg_c),
        np_ptr(x_i16),
        np_ptr(x_scales),
        np_ptr(x_sum),
        batch_m,
        in_k,
        int(subspace_dim),
    )
    return x_i16, x_scales, x_sum


def ih4_cpu_gemv_r8(
    packed_r8: np.ndarray,
    tile_scales: np.ndarray,
    x_i16: np.ndarray,
    x_scales: np.ndarray,
    x_sum: np.ndarray,
    out_n: int,
    in_k: int,
    bits: int,
    trellis_depth: int,
    a0: int = 0x67B1,
    a1: int = 0x1656,
    inv_scale: float = 0.00676587507706875,
    subspace_dim: int = 128,
    pool_ptr: int = 0,
    num_threads: int = 0,
    y_out: np.ndarray | None = None,
) -> np.ndarray:
    r8_c = np.ascontiguousarray(packed_r8, dtype=np.uint8)
    ts_c = np.ascontiguousarray(tile_scales, dtype=np.float32)
    xi_c = np.ascontiguousarray(x_i16, dtype=np.int16)
    xs_c = np.ascontiguousarray(x_scales, dtype=np.float32)
    xsm_c = np.ascontiguousarray(x_sum, dtype=np.int32)
    batch_m = 1 if xi_c.ndim == 1 else int(xi_c.shape[0])
    if y_out is None:
        y = np.empty((batch_m, int(out_n)), dtype=np.float32)
    else:
        y = y_out
    get_lib().mate_ih4_cpu_gemv_r8(
        np_ptr(r8_c),
        np_ptr(ts_c),
        np_ptr(xi_c),
        np_ptr(xs_c),
        np_ptr(xsm_c),
        np_ptr(y),
        batch_m,
        int(out_n),
        int(in_k),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        float(inv_scale),
        int(subspace_dim),
        int(pool_ptr),
        int(num_threads),
    )
    return y


def cpu_fused_res_rmsnorm_fwht_i16_xsum(
    hidden: np.ndarray,
    res_in: np.ndarray | None,
    norm_weight: np.ndarray,
    signs: np.ndarray | None,
    group_size: int,
    eps: float,
    weight_offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h_c = np.ascontiguousarray(hidden, dtype=np.float32)
    has_res = 1 if res_in is not None else 0
    r_c = np.ascontiguousarray(res_in, dtype=np.float32) if res_in is not None else h_c
    w_c = np.ascontiguousarray(norm_weight, dtype=np.float32)
    has_sg = 1 if signs is not None else 0
    sg_c = np.ascontiguousarray(signs, dtype=np.int8) if signs is not None else np.ones(1, dtype=np.int8)
    m_tokens = 1 if h_c.ndim == 1 else int(h_c.shape[0])
    hidden_dim = int(h_c.shape[-1])
    n_groups = hidden_dim // int(group_size)
    x_i16 = np.empty((m_tokens, hidden_dim), dtype=np.int16)
    x_scales = np.empty((m_tokens, n_groups), dtype=np.float32)
    x_sum = np.empty((m_tokens, n_groups), dtype=np.int32)
    get_lib().mate_cpu_fused_res_rmsnorm_fwht_i16_xsum(
        np_ptr(h_c),
        np_ptr(r_c),
        np_ptr(w_c),
        np_ptr(sg_c),
        np_ptr(x_i16),
        np_ptr(x_scales),
        np_ptr(x_sum),
        m_tokens,
        hidden_dim,
        int(group_size),
        float(eps),
        has_res,
        has_sg,
        float(weight_offset),
    )
    return x_i16, x_scales, x_sum


def cpu_fused_swiglu_fwht_i16_xsum(
    gate: np.ndarray,
    up: np.ndarray,
    signs: np.ndarray | None,
    group_size: int,
    row_stride: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    g_c = np.ascontiguousarray(gate, dtype=np.float32)
    u_c = np.ascontiguousarray(up, dtype=np.float32)
    has_sg = 1 if signs is not None else 0
    sg_c = np.ascontiguousarray(signs, dtype=np.int8) if signs is not None else np.ones(1, dtype=np.int8)
    m_tokens = 1 if g_c.ndim == 1 else int(g_c.shape[0])
    inter_dim = int(g_c.shape[-1])
    n_groups = inter_dim // int(group_size)
    out_i16 = np.empty((m_tokens, inter_dim), dtype=np.int16)
    out_scales = np.empty((m_tokens, n_groups), dtype=np.float32)
    out_sum = np.empty((m_tokens, n_groups), dtype=np.int32)
    get_lib().mate_cpu_fused_swiglu_fwht_i16_xsum(
        np_ptr(g_c),
        np_ptr(u_c),
        np_ptr(sg_c),
        np_ptr(out_i16),
        np_ptr(out_scales),
        np_ptr(out_sum),
        m_tokens,
        inter_dim,
        int(group_size),
        int(row_stride),
        has_sg,
    )
    return out_i16, out_scales, out_sum


def cpu_r4kv_decode_attn_m(
    q_in: np.ndarray,
    k_packed: np.ndarray,
    k_scales: np.ndarray,
    v_packed: np.ndarray,
    v_scales: np.ndarray,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    seq_len: int,
    max_seq_len: int,
    m_tokens: int,
    attn_scale: float,
    q_is_rotated: bool = True,
    skip_o_fwht: bool = False,
    quantize_out: bool = False,
    o_signs: np.ndarray | None = None,
    o_subspace_dim: int = 128,
    pool_ptr: int = 0,
    num_threads: int = 1,
):
    q_c = np.ascontiguousarray(q_in, dtype=np.float32)
    kp_c = np.ascontiguousarray(k_packed, dtype=np.uint8)
    ks_c = np.ascontiguousarray(k_scales, dtype=np.float16)
    vp_c = np.ascontiguousarray(v_packed, dtype=np.uint8)
    vs_c = np.ascontiguousarray(v_scales, dtype=np.float16)
    padded_dim = 64
    while padded_dim < int(head_dim):
        padded_dim <<= 1
    eff_sub = min(int(o_subspace_dim), padded_dim)
    gph = padded_dim // eff_sub
    out_f32 = np.empty((int(m_tokens), int(n_q_heads) * int(head_dim)), dtype=np.float32)
    out_i16 = np.empty((int(m_tokens), int(n_q_heads) * padded_dim), dtype=np.int16)
    out_scales = np.empty((int(m_tokens), int(n_q_heads) * gph), dtype=np.float32)
    out_sum = np.empty((int(m_tokens), int(n_q_heads) * gph), dtype=np.int32)
    has_osg = 1 if o_signs is not None else 0
    osg_c = np.ascontiguousarray(o_signs, dtype=np.int8) if o_signs is not None else np.ones(1, dtype=np.int8)
    get_lib().mate_cpu_r4kv_decode_attn_m(
        np_ptr(q_c),
        np_ptr(kp_c),
        np_ptr(ks_c),
        np_ptr(vp_c),
        np_ptr(vs_c),
        np_ptr(out_f32),
        np_ptr(out_i16),
        np_ptr(out_scales),
        np_ptr(out_sum),
        np_ptr(osg_c),
        int(n_q_heads),
        int(n_kv_heads),
        int(head_dim),
        int(seq_len),
        int(max_seq_len),
        int(m_tokens),
        float(attn_scale),
        1 if q_is_rotated else 0,
        1 if skip_o_fwht else 0,
        1 if quantize_out else 0,
        has_osg,
        int(o_subspace_dim),
        int(pool_ptr),
        int(num_threads),
    )
    if quantize_out:
        return out_i16, out_scales, out_sum
    return out_f32


def cpu_suffix_speculate(
    history: np.ndarray,
    max_draft: int = 4,
    min_match_len: int = 2,
    max_ngram: int = 32,
) -> np.ndarray:
    hist_c = np.ascontiguousarray(history, dtype=np.int32).reshape(-1)
    draft = np.empty((max(1, int(max_draft)),), dtype=np.int32)
    n = int(
        get_lib().mate_cpu_suffix_speculate(
            np_ptr(hist_c),
            int(hist_c.size),
            np_ptr(draft),
            int(max_draft),
            int(min_match_len),
            int(max_ngram),
        )
    )
    return draft[:n].copy()


_U7_LUT_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def cpu_prefer_u7_lut() -> bool:
    lib = get_lib()
    if not hasattr(lib, "mate_cpu_prefer_u7_lut"):
        return False
    return bool(int(lib.mate_cpu_prefer_u7_lut()) != 0)


def repack_cptc_u7_row_size(n_blocks: int, n_groups: int, bits: int) -> int:
    return int(get_lib().mate_repack_cptc_u7_row_size(int(n_blocks), int(n_groups), int(bits)))


def repack_cptc_u7_rows(
    packed_w: np.ndarray,
    n_blocks: int,
    n_groups: int,
    bits: int,
    trellis_depth: int,
    out: np.ndarray | None = None,
) -> np.ndarray:
    pw = np.ascontiguousarray(packed_w, dtype=np.uint8)
    req = repack_cptc_u7_row_size(n_blocks, n_groups, bits)
    if out is None:
        u7 = alloc_aligned_u8(req, alignment=64)
    else:
        u7 = np.ascontiguousarray(out, dtype=np.uint8)
        if u7.nbytes < req:
            raise ValueError(f"u7 output buffer too small: {u7.nbytes} < {req}")
    get_lib().mate_repack_cptc_u7_rows(
        np_ptr(pw), np_ptr(u7), int(n_blocks), int(n_groups), int(bits), int(trellis_depth)
    )
    return u7


def build_ih4_u7_luts(
    a0: int = 0x67B1,
    a1: int = 0x1656,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    key = (int(a0) & 0xFFFF, int(a1) & 0xFFFF)
    cached = _U7_LUT_CACHE.get(key)
    if cached is not None:
        return cached
    quad2 = alloc_aligned_u8(65536 * 4, alignment=64).view(np.uint32)
    pair3 = alloc_aligned_u8(8192 * 2, alignment=64).view(np.uint16)
    pair4 = alloc_aligned_u8(16384 * 2, alignment=64).view(np.uint16)
    get_lib().mate_build_ih4_u7_luts(
        key[0], key[1], np_ptr(quad2), np_ptr(pair3), np_ptr(pair4)
    )
    _U7_LUT_CACHE[key] = (quad2, pair3, pair4)
    return quad2, pair3, pair4


def ih4_cpu_gemv_u7(
    packed_u7: np.ndarray,
    tile_scales: np.ndarray,
    x_i16: np.ndarray,
    x_scales: np.ndarray,
    x_sum: np.ndarray,
    out_n: int,
    in_k: int,
    bits: int,
    trellis_depth: int,
    a0: int = 0x67B1,
    a1: int = 0x1656,
    inv_scale: float = 0.00676587507706875,
    subspace_dim: int = 128,
    pool_ptr: int = 0,
    num_threads: int = 0,
    luts: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    y_out: np.ndarray | None = None,
) -> np.ndarray:
    u7_c = np.ascontiguousarray(packed_u7, dtype=np.uint8)
    ts_c = np.ascontiguousarray(tile_scales, dtype=np.float32)
    xi_c = np.ascontiguousarray(x_i16, dtype=np.int16)
    xs_c = np.ascontiguousarray(x_scales, dtype=np.float32)
    xsm_c = np.ascontiguousarray(x_sum, dtype=np.int32)
    quad2, pair3, pair4 = luts if luts is not None else build_ih4_u7_luts(a0, a1)
    batch_m = 1 if xi_c.ndim == 1 else int(xi_c.shape[0])
    if y_out is None:
        y = np.empty((batch_m, int(out_n)), dtype=np.float32)
    else:
        y = y_out
    get_lib().mate_ih4_cpu_gemv_u7(
        np_ptr(u7_c),
        np_ptr(ts_c),
        np_ptr(xi_c),
        np_ptr(xs_c),
        np_ptr(xsm_c),
        np_ptr(y),
        np_ptr(quad2),
        np_ptr(pair3),
        np_ptr(pair4),
        batch_m,
        int(out_n),
        int(in_k),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        float(inv_scale),
        int(subspace_dim),
        int(pool_ptr),
        int(num_threads),
    )
    return y


def _get_hrq_fn(name: str):
    try:
        lib = get_lib()
    except (FileNotFoundError, OSError, RuntimeError):
        return None
    return getattr(lib, name, None)


def hrq_available() -> bool:
    """Return True if libmate.so exports the HRQ repack and GEMV C-ABI symbols."""
    return (
        _get_hrq_fn("mate_hrq_repacked_nbytes") is not None
        and _get_hrq_fn("mate_hrq_scales_nbytes") is not None
        and _get_hrq_fn("mate_hrq_repack") is not None
        and _get_hrq_fn("mate_hrq_gemv_pool") is not None
    )


def hrq_forward_layers_available() -> bool:
    """Return True if libmate.so exports mate_cpu_forward_layers_hrq_m."""
    return hrq_available() and _get_hrq_fn("mate_cpu_forward_layers_hrq_m") is not None


def hrq_repacked_nbytes(fmt: int, n_out: int, k_in: int) -> int:
    fn = _get_hrq_fn("mate_hrq_repacked_nbytes")
    if fn is None:
        raise RuntimeError("libmate.so does not export mate_hrq_repacked_nbytes")
    return int(fn(int(fmt), int(n_out), int(k_in)))


def hrq_scales_nbytes(fmt: int, n_out: int, k_in: int) -> int:
    fn = _get_hrq_fn("mate_hrq_scales_nbytes")
    if fn is None:
        raise RuntimeError("libmate.so does not export mate_hrq_scales_nbytes")
    return int(fn(int(fmt), int(n_out), int(k_in)))


def hrq_repack(
    fmt: int,
    codes: np.ndarray,
    scales_f16: np.ndarray,
    n_out: int,
    k_in: int,
    out_packed: np.ndarray | None = None,
    out_scales: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Repack canonical HRQ codes and FP16 scales into 64-byte-aligned AVX2 layout."""
    fn = _get_hrq_fn("mate_hrq_repack")
    if fn is None:
        raise RuntimeError("libmate.so does not export mate_hrq_repack")
    codes_c = np.ascontiguousarray(codes, dtype=np.uint8)
    scales_c = np.ascontiguousarray(scales_f16, dtype=np.float16)
    req_w = hrq_repacked_nbytes(fmt, n_out, k_in)
    req_s = hrq_scales_nbytes(fmt, n_out, k_in)
    if req_w <= 0 or req_s <= 0:
        raise ValueError(
            f"invalid HRQ repack size for fmt={fmt}, N={n_out}, K={k_in}: "
            f"weights={req_w}, scales={req_s}"
        )
    if out_packed is None:
        packed = alloc_aligned_u8(req_w, alignment=64)
    else:
        packed = np.ascontiguousarray(out_packed, dtype=np.uint8)
        if packed.nbytes < req_w:
            raise ValueError(f"HRQ packed buffer too small: {packed.nbytes} < {req_w}")
    if out_scales is None:
        scales_buf = alloc_aligned_u8(req_s, alignment=64)
        repacked_scales = scales_buf.view(np.float16)
    else:
        repacked_scales = np.ascontiguousarray(out_scales, dtype=np.float16)
        if repacked_scales.nbytes < req_s:
            raise ValueError(f"HRQ scales buffer too small: {repacked_scales.nbytes} < {req_s}")
    rc = int(
        fn(
            int(fmt),
            np_ptr(codes_c),
            np_ptr(scales_c),
            int(n_out),
            int(k_in),
            np_ptr(packed),
            np_ptr(repacked_scales),
        )
    )
    if rc != 0:
        raise RuntimeError(f"mate_hrq_repack failed with status {rc} (fmt={fmt}, N={n_out}, K={k_in})")
    return packed, repacked_scales


def hrq_gemv_pool(
    fmt: int,
    packed: np.ndarray,
    scales_f16: np.ndarray,
    signs_in: np.ndarray | None,
    x_f32: np.ndarray,
    n_out: int,
    k_in: int,
    apply_fwht: bool = True,
    n_threads: int = 0,
    y_out: np.ndarray | None = None,
) -> np.ndarray:
    """Run HRQ CPU GEMV/GEMM for M >= 1 rows via Mojo mate_hrq_gemv_pool."""
    fn = _get_hrq_fn("mate_hrq_gemv_pool")
    if fn is None:
        raise RuntimeError("libmate.so does not export mate_hrq_gemv_pool")
    p_c = np.ascontiguousarray(packed, dtype=np.uint8)
    s_c = np.ascontiguousarray(scales_f16, dtype=np.float16)
    x_c = np.ascontiguousarray(x_f32, dtype=np.float32)
    is_1d = x_c.ndim == 1
    batch_m = 1 if is_1d else int(x_c.shape[0])
    if signs_in is not None:
        sg_c = np.ascontiguousarray(signs_in, dtype=np.int8)
        sg_ptr = np_ptr(sg_c)
    else:
        sg_ptr = 0
    if y_out is None:
        y = np.empty((batch_m, int(n_out)), dtype=np.float32)
    else:
        y = y_out
    rc = int(
        fn(
            int(fmt),
            np_ptr(p_c),
            np_ptr(s_c),
            sg_ptr,
            np_ptr(x_c),
            np_ptr(y),
            int(n_out),
            int(k_in),
            batch_m,
            1 if apply_fwht else 0,
            int(n_threads),
        )
    )
    if rc != 0:
        raise RuntimeError(
            f"mate_hrq_gemv_pool failed with status {rc} (fmt={fmt}, N={n_out}, K={k_in}, M={batch_m})"
        )
    return y[0] if (is_1d and y_out is None) else y


def hrq_dequant_f32(
    fmt: int,
    codes: np.ndarray,
    scales_f16: np.ndarray,
    signs_in: np.ndarray | None,
    n_out: int,
    k_in: int,
    apply_inv_fwht: bool = True,
) -> np.ndarray:
    """Dequantize canonical HRQ codes to FP32 via Mojo mate_hrq_dequant_f32."""
    fn = _get_hrq_fn("mate_hrq_dequant_f32")
    if fn is None:
        raise RuntimeError("libmate.so does not export mate_hrq_dequant_f32")
    codes_c = np.ascontiguousarray(codes, dtype=np.uint8)
    scales_c = np.ascontiguousarray(scales_f16, dtype=np.float16)
    sg_ptr = np_ptr(np.ascontiguousarray(signs_in, dtype=np.int8)) if signs_in is not None else 0
    out = np.empty((int(n_out), int(k_in)), dtype=np.float32)
    rc = int(
        fn(
            int(fmt),
            np_ptr(codes_c),
            np_ptr(scales_c),
            sg_ptr,
            np_ptr(out),
            int(n_out),
            int(k_in),
            1 if apply_inv_fwht else 0,
        )
    )
    if rc != 0:
        raise RuntimeError(f"mate_hrq_dequant_f32 failed with status {rc} (fmt={fmt}, N={n_out}, K={k_in})")
    return out


def cpu_forward_layers_hrq_m(
    x_in_out_ptr: int,
    m_tokens: int,
    n_layers: int,
    hidden_dim: int,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    inter_dim: int,
    pos_start: int,
    max_seq: int,
    rms_eps: float,
    has_qk_norm: bool,
    kv_bits: int,
    qkv_fmt: int,
    o_fmt: int,
    gu_fmt: int,
    down_fmt: int,
    in_norm_w_ptrs: int,
    post_norm_w_ptrs: int,
    q_norm_w_ptrs: int,
    k_norm_w_ptrs: int,
    qkv_packed_ptrs: int,
    qkv_scales_ptrs: int,
    qkv_signs_ptrs: int,
    o_packed_ptrs: int,
    o_scales_ptrs: int,
    o_signs_ptrs: int,
    gu_packed_ptrs: int,
    gu_scales_ptrs: int,
    gu_signs_ptrs: int,
    down_packed_ptrs: int,
    down_scales_ptrs: int,
    down_signs_ptrs: int,
    k_packed_ptrs: int,
    k_scales_ptrs: int,
    v_packed_ptrs: int,
    v_scales_ptrs: int,
    cos_ptr: int,
    sin_ptr: int,
    final_norm_w_ptr: int,
    lm_fmt: int,
    lm_vocab: int,
    lm_packed_ptr: int,
    lm_scales_ptr: int,
    lm_signs_ptr: int,
    logits_out_ptr: int,
    last_only: bool,
    n_threads: int,
) -> int:
    """Execute all HRQ Transformer layers plus optional fused RMSNorm + lm_head in one C-ABI call."""
    fn = _get_hrq_fn("mate_cpu_forward_layers_hrq_m")
    if fn is None:
        raise RuntimeError("libmate.so does not export mate_cpu_forward_layers_hrq_m")
    rc = int(
        fn(
            x_in_out_ptr,
            int(m_tokens),
            int(n_layers),
            int(hidden_dim),
            int(n_q_heads),
            int(n_kv_heads),
            int(head_dim),
            int(inter_dim),
            int(pos_start),
            int(max_seq),
            float(rms_eps),
            1 if has_qk_norm else 0,
            int(kv_bits),
            int(qkv_fmt),
            int(o_fmt),
            int(gu_fmt),
            int(down_fmt),
            in_norm_w_ptrs,
            post_norm_w_ptrs,
            q_norm_w_ptrs,
            k_norm_w_ptrs,
            qkv_packed_ptrs,
            qkv_scales_ptrs,
            qkv_signs_ptrs,
            o_packed_ptrs,
            o_scales_ptrs,
            o_signs_ptrs,
            gu_packed_ptrs,
            gu_scales_ptrs,
            gu_signs_ptrs,
            down_packed_ptrs,
            down_scales_ptrs,
            down_signs_ptrs,
            k_packed_ptrs,
            k_scales_ptrs,
            v_packed_ptrs,
            v_scales_ptrs,
            cos_ptr,
            sin_ptr,
            final_norm_w_ptr,
            int(lm_fmt),
            int(lm_vocab),
            lm_packed_ptr,
            lm_scales_ptr,
            lm_signs_ptr,
            logits_out_ptr,
            1 if last_only else 0,
            int(n_threads),
        )
    )
    if rc != 0:
        raise RuntimeError(f"mate_cpu_forward_layers_hrq_m failed with status {rc}")
    return rc


def hrq_moe_cold_experts_available() -> bool:
    """Return True if libmate.so exports mate_hrq_moe_cold_experts_pool."""
    return hrq_available() and _get_hrq_fn("mate_hrq_moe_cold_experts_pool") is not None


def _to_ptr_table(
    ptrs_or_arrays: np.ndarray | list[Any] | tuple[Any, ...],
) -> tuple[np.ndarray, list[np.ndarray]]:
    if isinstance(ptrs_or_arrays, np.ndarray) and ptrs_or_arrays.dtype in (
        np.int64,
        np.uint64,
        np.intp,
        np.uintp,
    ):
        return np.ascontiguousarray(ptrs_or_arrays, dtype=np.int64), []
    keep: list[np.ndarray] = []
    table = np.empty((len(ptrs_or_arrays),), dtype=np.int64)
    for i, item in enumerate(ptrs_or_arrays):
        if item is None:
            table[i] = 0
        elif isinstance(item, (int, np.integer)):
            table[i] = int(item)
        else:
            c = np.ascontiguousarray(item)
            keep.append(c)
            table[i] = np_ptr(c)
    return table, keep


def hrq_moe_cold_experts_pool(
    x_f32: np.ndarray,
    cold_tok_ids: np.ndarray,
    cold_expert_ids: np.ndarray,
    cold_weights: np.ndarray,
    gate_up_ptrs: np.ndarray | list[Any] | tuple[Any, ...],
    gate_up_sc: np.ndarray | list[Any] | tuple[Any, ...],
    down_ptrs: np.ndarray | list[Any] | tuple[Any, ...],
    down_sc: np.ndarray | list[Any] | tuple[Any, ...],
    signs_in: np.ndarray | None,
    down_signs: np.ndarray | None,
    hrq_fmt: int,
    hidden_size: int,
    inter_size: int,
    act_kind: int = 0,
    out_f32: np.ndarray | None = None,
    pool_ptr: int = 0,
) -> np.ndarray:
    """Execute batched cold-expert HRQ MoE jobs on CpuThreadPool in deterministic PSR order."""
    fn = _get_hrq_fn("mate_hrq_moe_cold_experts_pool")
    if fn is None:
        raise RuntimeError("libmate.so does not export mate_hrq_moe_cold_experts_pool")

    x_c = np.ascontiguousarray(x_f32, dtype=np.float32)
    is_1d = x_c.ndim == 1
    batch_m = 1 if is_1d else int(x_c.shape[0])
    tok_c = np.ascontiguousarray(cold_tok_ids, dtype=np.int32).reshape(-1)
    exp_c = np.ascontiguousarray(cold_expert_ids, dtype=np.int32).reshape(-1)
    wt_c = np.ascontiguousarray(cold_weights, dtype=np.float32).reshape(-1)
    n_jobs = int(tok_c.shape[0])
    if exp_c.shape[0] != n_jobs or wt_c.shape[0] != n_jobs:
        raise ValueError(
            f"cold job array length mismatch: tok={n_jobs}, expert={exp_c.shape[0]}, weight={wt_c.shape[0]}"
        )

    gu_p_tab, _keep_gup = _to_ptr_table(gate_up_ptrs)
    gu_s_tab, _keep_gus = _to_ptr_table(gate_up_sc)
    dn_p_tab, _keep_dnp = _to_ptr_table(down_ptrs)
    dn_s_tab, _keep_dns = _to_ptr_table(down_sc)

    if signs_in is not None:
        sg_in_c = np.ascontiguousarray(signs_in, dtype=np.int8)
        sg_in_ptr = np_ptr(sg_in_c)
    else:
        sg_in_c = None
        sg_in_ptr = 0
    if down_signs is not None:
        sg_dn_c = np.ascontiguousarray(down_signs, dtype=np.int8)
        sg_dn_ptr = np_ptr(sg_dn_c)
    else:
        sg_dn_c = None
        sg_dn_ptr = 0

    if out_f32 is None:
        out = np.zeros((batch_m, int(hidden_size)), dtype=np.float32)
    else:
        out = out_f32

    if n_jobs > 0:
        rc = int(
            fn(
                int(pool_ptr),
                np_ptr(x_c),
                np_ptr(tok_c),
                np_ptr(exp_c),
                np_ptr(wt_c),
                n_jobs,
                np_ptr(gu_p_tab),
                np_ptr(gu_s_tab),
                np_ptr(dn_p_tab),
                np_ptr(dn_s_tab),
                sg_in_ptr,
                sg_dn_ptr,
                int(hrq_fmt),
                int(hidden_size),
                int(inter_size),
                int(act_kind),
                np_ptr(out),
            )
        )
        if rc != 0:
            raise RuntimeError(
                f"mate_hrq_moe_cold_experts_pool failed with status {rc} "
                f"(fmt={hrq_fmt}, jobs={n_jobs}, H={hidden_size}, I={inter_size}, act={act_kind})"
            )
    _ = (_keep_gup, _keep_gus, _keep_dnp, _keep_dns, sg_in_c, sg_dn_c)
    return out[0] if (is_1d and out_f32 is None) else out


def async_spin_pool_create(num_workers: int = 1, ring_cap: int = 256) -> int:
    fn = _get_hrq_fn("mate_async_spin_pool_create")
    if fn is None:
        raise RuntimeError("libmate.so does not export mate_async_spin_pool_create")
    return int(fn(int(num_workers), int(ring_cap)))


def async_spin_pool_destroy(pool_ptr: int) -> None:
    if pool_ptr:
        fn = _get_hrq_fn("mate_async_spin_pool_destroy")
        if fn is not None:
            fn(int(pool_ptr))


def hrq_moe_async_available() -> bool:
    return _get_hrq_fn("mate_hrq_moe_submit_async") is not None and _get_hrq_fn("mate_hrq_moe_wait") is not None


def hrq_moe_submit_async(
    x_f32: np.ndarray,
    cold_tok_ids: np.ndarray,
    cold_expert_ids: np.ndarray,
    cold_weights: np.ndarray,
    gate_up_ptrs: np.ndarray | list[Any] | tuple[Any, ...],
    gate_up_sc: np.ndarray | list[Any] | tuple[Any, ...],
    down_ptrs: np.ndarray | list[Any] | tuple[Any, ...],
    down_sc: np.ndarray | list[Any] | tuple[Any, ...],
    signs_in: np.ndarray | None,
    down_signs: np.ndarray | None,
    hrq_fmt: int,
    hidden_size: int,
    inter_size: int,
    act_kind: int = 0,
    out_f32: np.ndarray | None = None,
    pool_ptr: int = 0,
) -> tuple[int, np.ndarray, tuple[Any, ...]]:
    """Submit cold-expert HRQ MoE jobs asynchronously without holding the Python GIL."""
    fn = _get_hrq_fn("mate_hrq_moe_submit_async")
    if fn is None:
        raise RuntimeError("libmate.so does not export mate_hrq_moe_submit_async")
    x_c = np.ascontiguousarray(x_f32, dtype=np.float32)
    batch_m = 1 if x_c.ndim == 1 else int(x_c.shape[0])
    tok_c = np.ascontiguousarray(cold_tok_ids, dtype=np.int32).reshape(-1)
    exp_c = np.ascontiguousarray(cold_expert_ids, dtype=np.int32).reshape(-1)
    wt_c = np.ascontiguousarray(cold_weights, dtype=np.float32).reshape(-1)
    n_jobs = int(tok_c.shape[0])
    gu_p_tab, _keep_gup = _to_ptr_table(gate_up_ptrs)
    gu_s_tab, _keep_gus = _to_ptr_table(gate_up_sc)
    dn_p_tab, _keep_dnp = _to_ptr_table(down_ptrs)
    dn_s_tab, _keep_dns = _to_ptr_table(down_sc)
    sg_in_c = np.ascontiguousarray(signs_in, dtype=np.int8) if signs_in is not None else None
    sg_dn_c = np.ascontiguousarray(down_signs, dtype=np.int8) if down_signs is not None else None
    out = np.zeros((batch_m, int(hidden_size)), dtype=np.float32) if out_f32 is None else out_f32
    job_id = int(
        fn(
            int(pool_ptr),
            np_ptr(x_c),
            np_ptr(tok_c),
            np_ptr(exp_c),
            np_ptr(wt_c),
            n_jobs,
            np_ptr(gu_p_tab),
            np_ptr(gu_s_tab),
            np_ptr(dn_p_tab),
            np_ptr(dn_s_tab),
            np_ptr(sg_in_c) if sg_in_c is not None else 0,
            np_ptr(sg_dn_c) if sg_dn_c is not None else 0,
            int(hrq_fmt),
            int(hidden_size),
            int(inter_size),
            int(act_kind),
            np_ptr(out),
        )
    )
    if job_id < 0:
        raise RuntimeError(f"mate_hrq_moe_submit_async failed with status {job_id}")
    keepalive = (x_c, tok_c, exp_c, wt_c, gu_p_tab, gu_s_tab, dn_p_tab, dn_s_tab, _keep_gup, _keep_gus, _keep_dnp, _keep_dns, sg_in_c, sg_dn_c)
    return job_id, out, keepalive


def hrq_moe_wait(job_id: int) -> int:
    fn = _get_hrq_fn("mate_hrq_moe_wait")
    if fn is None:
        raise RuntimeError("libmate.so does not export mate_hrq_moe_wait")
    rc = int(fn(int(job_id)))
    if rc != 0:
        raise RuntimeError(f"mate_hrq_moe_wait failed with status {rc}")
    return rc


def hrq_moe_poll(job_id: int) -> int:
    fn = _get_hrq_fn("mate_hrq_moe_poll")
    if fn is None:
        raise RuntimeError("libmate.so does not export mate_hrq_moe_poll")
    return int(fn(int(job_id)))


def cpu_suffix_propose(history: np.ndarray, max_draft: int = 8) -> np.ndarray:
    fn = _get_hrq_fn("mate_cpu_suffix_propose")
    if fn is None:
        raise RuntimeError("libmate.so does not export mate_cpu_suffix_propose")
    h_c = np.ascontiguousarray(history, dtype=np.int32).reshape(-1)
    out_draft = np.empty((max(1, int(max_draft)),), dtype=np.int32)
    out_len = np.zeros((1,), dtype=np.int32)
    rc = int(fn(np_ptr(h_c), int(h_c.shape[0]), int(max_draft), np_ptr(out_draft), np_ptr(out_len)))
    if rc != 0:
        raise RuntimeError(f"mate_cpu_suffix_propose failed with status {rc}")
    return out_draft[: int(out_len[0])].copy()


def cpu_fsm_mask_logits(logits: np.ndarray, allowed_bitset: np.ndarray) -> np.ndarray:
    fn = _get_hrq_fn("mate_cpu_fsm_mask_logits")
    if fn is None:
        raise RuntimeError("libmate.so does not export mate_cpu_fsm_mask_logits")
    l_c = np.ascontiguousarray(logits, dtype=np.float32)
    b_c = np.ascontiguousarray(allowed_bitset, dtype=np.uint8).reshape(-1)
    rc = int(fn(np_ptr(l_c), int(l_c.size), np_ptr(b_c)))
    if rc != 0:
        raise RuntimeError(f"mate_cpu_fsm_mask_logits failed with status {rc}")
    return l_c



