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
