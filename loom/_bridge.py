"""Dual PyTorch/NumPy bridge to Mojo kernels (Apache-2.0 C-ABI + optional MAX GPU ops)."""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

_LIB: ctypes.CDLL | None = None
_MAX_OPS: object | None = None
_MAX_PROBED = False
_MAX_LAST_ERROR: Exception | None = None

_PKG_DIR = Path(__file__).resolve().parent
_REPO_DIR = _PKG_DIR.parent
_DEFAULT_LIB = _PKG_DIR / "libloom.so"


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
    """Load libloom.so, compiling it from mojo/abi.mojo on first use if needed."""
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

    lib.loom_fwht_rows.argtypes = [vp, i64, i64, i64]
    lib.loom_signed_fwht_rows.argtypes = [vp, vp, vp, i64, i64, i64, i64]
    lib.loom_cptc_encode_tiles.argtypes = [vp, vp, vp, vp, i64, i64, i64, i64, i64, i64, i64]
    lib.loom_cptc_decode_tiles_f32.argtypes = [vp, vp, vp, vp, i64, i64, i64, i64, i64, i64]
    lib.loom_cptc_decode_tiles_i8.argtypes = [vp, vp, vp, i64, i64, i64, i64, i64, i64]

    lib.loom_trellis_linear_fwd_f32.argtypes = [
        vp, vp, vp, vp, vp, vp, i64, i64, i64, i64, i64, i64, i64, i64,
    ]
    lib.loom_trellis_linear_fwd_i8.argtypes = [
        vp, vp, vp, vp, f32, vp, vp, i64, i64, i64, i64, i64, i64, i64, i64,
    ]
    lib.loom_trellis_linear_bwd_dx.argtypes = [
        vp, vp, vp, vp, vp, vp, i64, i64, i64, i64, i64, i64, i64, i64,
    ]

    lib.loom_rmsnorm_fwd.argtypes = [vp, vp, vp, vp, i64, i64, f32]
    lib.loom_rmsnorm_bwd.argtypes = [vp, vp, vp, vp, vp, vp, i64, i64]
    lib.loom_rope_apply.argtypes = [vp, vp, i64, i64, i64, i64, f32, i64]
    lib.loom_swiglu_fwd.argtypes = [vp, vp, vp, i64]
    lib.loom_swiglu_bwd.argtypes = [vp, vp, vp, vp, vp, i64]
    lib.loom_chunked_ce_fwd_bwd.argtypes = [
        vp, vp, vp, vp, vp, vp, i64, i64, i64, i64, i64, i64,
    ]

    lib.loom_isoquant_rotate.argtypes = [vp, vp, i64, i64]
    lib.loom_isoquant_pack_3bit.argtypes = [vp, vp, vp, vp, vp, i64, i64]
    lib.loom_isoquant_decode_attn.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, i64, i64, f32,
    ]
    lib.loom_e8_decode_attn_f32.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, i64, i64, i64, i64, f32,
    ]

    if hasattr(lib, "loom_cpu_pool_create"):
        lib.loom_cpu_pool_create.argtypes = [i64]
        lib.loom_cpu_pool_create.restype = i64
        lib.loom_cpu_pool_destroy.argtypes = [i64]
        lib.loom_cpu_pool_destroy.restype = None

        lib.loom_cpu_arena_create.argtypes = [i64, i64, i64, i64, i64, i64]
        lib.loom_cpu_arena_create.restype = i64
        lib.loom_cpu_arena_destroy.argtypes = [i64]
        lib.loom_cpu_arena_destroy.restype = None

        lib.loom_repack_cptc_r8_size.argtypes = [i64, i64, i64]
        lib.loom_repack_cptc_r8_size.restype = i64
        lib.loom_repack_cptc_r8.argtypes = [vp, vp, i64, i64, i64, i64]
        lib.loom_repack_cptc_r8.restype = None

        lib.loom_ih4_cpu_gemv_r8.argtypes = [
            vp, vp, vp, vp, vp, vp,
            i64, i64, i64, i64, i64, i64, i64, f32, i64, i64, i64,
        ]
        lib.loom_ih4_cpu_gemv_r8.restype = None

        lib.loom_cpu_fwht_quant_i16_xsum.argtypes = [
            vp, vp, vp, vp, vp, i64, i64, i64,
        ]
        lib.loom_cpu_fwht_quant_i16_xsum.restype = None

        lib.loom_cpu_fused_res_rmsnorm_fwht_i16_xsum.argtypes = [
            vp, vp, vp, vp, vp, vp, vp,
            i64, i64, i64, f32, i64, i64, f32,
        ]
        lib.loom_cpu_fused_res_rmsnorm_fwht_i16_xsum.restype = None

        lib.loom_cpu_fused_swiglu_fwht_i16_xsum.argtypes = [
            vp, vp, vp, vp, vp, vp,
            i64, i64, i64, i64, i64,
        ]
        lib.loom_cpu_fused_swiglu_fwht_i16_xsum.restype = None

        lib.loom_cpu_fused_qk_norm_rope_r4_pack.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
            i64, i64, i64, i64, i64, i64, i64,
            f32, f32,
            i64, i64, i64, i64, i64, i64, i64,
        ]
        lib.loom_cpu_fused_qk_norm_rope_r4_pack.restype = None

        lib.loom_cpu_r4kv_decode_attn_m.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
            i64, i64, i64, i64, i64, i64,
            f32,
            i64, i64, i64, i64, i64, i64, i64,
        ]
        lib.loom_cpu_r4kv_decode_attn_m.restype = None

        lib.loom_cpu_suffix_speculate.argtypes = [vp, i64, vp, i64, i64, i64]
        lib.loom_cpu_suffix_speculate.restype = i64

        lib.loom_cpu_rmsnorm_f32.argtypes = [vp, vp, vp, i64, i64, f32, f32]
        lib.loom_cpu_rmsnorm_f32.restype = None

        lib.loom_cpu_argmax_f32.argtypes = [vp, i64]
        lib.loom_cpu_argmax_f32.restype = i64

        lib.loom_cpu_transformer_layer_m.argtypes = [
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
        lib.loom_cpu_transformer_layer_m.restype = None

        lib.loom_cpu_forward_layers_m.argtypes = [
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
        lib.loom_cpu_forward_layers_m.restype = None

    if hasattr(lib, "loom_cpu_prefer_u7_lut"):
        lib.loom_cpu_prefer_u7_lut.argtypes = []
        lib.loom_cpu_prefer_u7_lut.restype = i64

        lib.loom_repack_cptc_u7_row_size.argtypes = [i64, i64, i64]
        lib.loom_repack_cptc_u7_row_size.restype = i64

        lib.loom_repack_cptc_u7_rows.argtypes = [vp, vp, i64, i64, i64, i64]
        lib.loom_repack_cptc_u7_rows.restype = None

        lib.loom_build_ih4_u7_luts.argtypes = [i64, i64, i64, i64, i64]
        lib.loom_build_ih4_u7_luts.restype = None

        lib.loom_ih4_cpu_gemv_u7.argtypes = [
            vp, vp, vp, vp, vp, vp,
            i64, i64, i64,
            i64, i64, i64, i64, i64, i64, i64, f32, i64, i64, i64,
        ]
        lib.loom_ih4_cpu_gemv_u7.restype = None

        lib.loom_cpu_forward_layers_u7_m.argtypes = [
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
        lib.loom_cpu_forward_layers_u7_m.restype = None

    _LIB = lib
    return lib


def get_max_gpu_ops() -> object | None:
    """Optionally load MAX CustomOpLibrary for zero-copy CUDA/ROCm/Metal PyTorch dispatch."""
    global _MAX_OPS, _MAX_PROBED, _MAX_LAST_ERROR
    if os.environ.get("LOOM_DISABLE_MAX_OPS") == "1":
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
    return int(get_lib().loom_cpu_pool_create(int(num_threads)))


def cpu_pool_destroy(pool_ptr: int) -> None:
    if pool_ptr:
        get_lib().loom_cpu_pool_destroy(int(pool_ptr))


def cpu_arena_create(
    m_max: int,
    hidden: int,
    qkv_dim: int,
    inter_dim: int,
    vocab: int,
    subspace_dim: int,
) -> int:
    return int(
        get_lib().loom_cpu_arena_create(
            int(m_max), int(hidden), int(qkv_dim), int(inter_dim), int(vocab), int(subspace_dim)
        )
    )


def cpu_arena_destroy(arena_ptr: int) -> None:
    if arena_ptr:
        get_lib().loom_cpu_arena_destroy(int(arena_ptr))


def repack_cptc_r8_size(n_blocks: int, n_groups: int, bits: int) -> int:
    return int(get_lib().loom_repack_cptc_r8_size(int(n_blocks), int(n_groups), int(bits)))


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
    get_lib().loom_repack_cptc_r8(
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
    get_lib().loom_cpu_fwht_quant_i16_xsum(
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
    get_lib().loom_ih4_cpu_gemv_r8(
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
    get_lib().loom_cpu_fused_res_rmsnorm_fwht_i16_xsum(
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
    get_lib().loom_cpu_fused_swiglu_fwht_i16_xsum(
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
    get_lib().loom_cpu_r4kv_decode_attn_m(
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
        get_lib().loom_cpu_suffix_speculate(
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
    if not hasattr(lib, "loom_cpu_prefer_u7_lut"):
        return False
    return bool(int(lib.loom_cpu_prefer_u7_lut()) != 0)


def repack_cptc_u7_row_size(n_blocks: int, n_groups: int, bits: int) -> int:
    return int(get_lib().loom_repack_cptc_u7_row_size(int(n_blocks), int(n_groups), int(bits)))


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
    get_lib().loom_repack_cptc_u7_rows(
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
    get_lib().loom_build_ih4_u7_luts(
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
    get_lib().loom_ih4_cpu_gemv_u7(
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


