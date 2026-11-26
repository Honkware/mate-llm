"""Zero-overhead JIT-compiled native PyTorch CUDA C++ decode kernels for loom.

Provides lazy JIT compilation of ``loom/csrc/loom_cuda_kernels.cu`` via
``torch.utils.cpp_extension.load`` (cached under ``~/.cache/loom_cuda_ext``)
and registers functional ``torch.library.custom_op`` wrappers with fake
implementations so ``torch.cuda.CUDAGraph`` and ``torch.compile`` capture
cleanly without Python-eager dispatch overhead.
"""
from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path
from typing import Any, Optional

import torch

_PKG_DIR = Path(__file__).resolve().parent
_CSRC_PATH = _PKG_DIR / "csrc" / "loom_cuda_kernels.cu"
_DEFAULT_CACHE_DIR = Path.home() / ".cache" / "loom_cuda_ext"

_EXT_MOD: Any = None
_EXT_BUILD_FAILED = False
_LAST_ERROR: Exception | None = None
_IS_AVAILABLE_CACHE: bool | None = None

_DTYPE_TO_CODE: dict[torch.dtype, int] = {
    torch.float32: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
}
_CODE_TO_DTYPE: dict[int, torch.dtype] = {
    0: torch.float32,
    1: torch.float16,
    2: torch.bfloat16,
}


def cuda_source_path() -> Path:
    """Return the absolute path to the native CUDA C++ kernel source file."""
    return _CSRC_PATH


def dtype_to_code(dtype: torch.dtype) -> int:
    """Map float32/float16/bfloat16 to the integer code used by CUDA kernels."""
    if dtype not in _DTYPE_TO_CODE:
        raise ValueError(
            f"unsupported dtype {dtype}; expected float32, float16, or bfloat16"
        )
    return _DTYPE_TO_CODE[dtype]


def code_to_dtype(code: int) -> torch.dtype:
    """Map integer dtype code back to torch.dtype."""
    if code not in _CODE_TO_DTYPE:
        raise ValueError(f"unsupported dtype code {code}; expected 0, 1, or 2")
    return _CODE_TO_DTYPE[code]


def _is_disabled_by_env() -> bool:
    return os.environ.get("LOOM_DISABLE_CUDA_EXT", "").strip() == "1"


def _use_direct_ext() -> bool:
    """Return True when safe to invoke the pybind11 extension directly."""
    if hasattr(torch, "compiler"):
        return not torch.compiler.is_compiling()
    return True


def _find_nvcc() -> str | None:
    """Locate the nvcc compiler binary if a CUDA toolkit is installed."""
    direct = shutil.which("nvcc")
    if direct:
        return direct
    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        base = os.environ.get(env_key)
        if base:
            cand = Path(base) / "bin" / "nvcc"
            if cand.is_file():
                return str(cand)
    try:
        from torch.utils import cpp_extension

        cuda_home = cpp_extension.CUDA_HOME
        if cuda_home:
            cand = Path(cuda_home) / "bin" / "nvcc"
            if cand.is_file():
                return str(cand)
    except Exception:
        pass
    default_cand = Path("/usr/local/cuda/bin/nvcc")
    if default_cand.is_file():
        return str(default_cand)
    return None


def get_last_error() -> Exception | None:
    """Return the most recent JIT build/load exception, if any."""
    return _LAST_ERROR


def is_available() -> bool:
    """Return True when CUDA device + nvcc toolchain are ready and not disabled."""
    global _IS_AVAILABLE_CACHE
    if _is_disabled_by_env():
        return False
    if _EXT_BUILD_FAILED:
        return False
    if _IS_AVAILABLE_CACHE is not None:
        return _IS_AVAILABLE_CACHE
    avail = (
        _CSRC_PATH.is_file()
        and bool(torch.cuda.is_available())
        and torch.version.cuda is not None
        and _find_nvcc() is not None
    )
    _IS_AVAILABLE_CACHE = avail
    return avail


def _cache_build_dir() -> Path:
    hasher = hashlib.sha256()
    for p in (
        _CSRC_PATH,
        _CSRC_PATH.parent / "loom_gemv_v2.cuh",
        _CSRC_PATH.parent / "loom_gemv_v3.cuh",
        _CSRC_PATH.parent / "loom_gemv_v3.cu",
        _CSRC_PATH.parent / "loom_kv_v2.cuh",
        _CSRC_PATH.parent / "loom_e8_v3.cuh",
        _CSRC_PATH.parent / "loom_e8_v3.cu",
        _CSRC_PATH.parent / "loom_gdn.cuh",
        _CSRC_PATH.parent / "loom_gdn.cu",
        _CSRC_PATH.parent / "loom_r4kv.cuh",
        _CSRC_PATH.parent / "loom_r4kv.cu",
    ):
        if p.is_file():
            hasher.update(p.name.encode("ascii"))
            hasher.update(p.read_bytes())
    src_hash = hasher.hexdigest()[:16]
    cuda_ver = str(torch.version.cuda or "nocuda").replace(".", "_")
    torch_ver = str(torch.__version__).split("+")[0].replace(".", "_")
    arch_tag = "auto"
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        arch_tag = f"sm{major}{minor}"
    base = Path(os.environ.get("LOOM_CUDA_EXT_CACHE", str(_DEFAULT_CACHE_DIR)))
    build_dir = base / f"loom_cuda_{src_hash}_t{torch_ver}_cu{cuda_ver}_{arch_tag}"
    build_dir.mkdir(parents=True, exist_ok=True)
    return build_dir


def get_cuda_ext() -> Any:
    """Lazily JIT-compile and return the native loom CUDA extension module."""
    global _EXT_MOD, _EXT_BUILD_FAILED, _LAST_ERROR
    if _is_disabled_by_env():
        raise RuntimeError("loom CUDA extension disabled via LOOM_DISABLE_CUDA_EXT=1")
    if _EXT_MOD is not None:
        return _EXT_MOD
    if not is_available():
        raise RuntimeError(
            "loom CUDA extension unavailable (requires CUDA GPU, PyTorch CUDA build, and nvcc)"
        )

    from torch.utils.cpp_extension import load

    build_dir = _cache_build_dir()
    verbose = os.environ.get("LOOM_CUDA_EXT_VERBOSE", "").strip() == "1"
    try:
        _EXT_MOD = load(
            name="loom_cuda_ext_native",
            sources=[
                str(_CSRC_PATH),
                str(_CSRC_PATH.parent / "loom_gemv_v3.cu"),
                str(_CSRC_PATH.parent / "loom_e8_v3.cu"),
                str(_CSRC_PATH.parent / "loom_gdn.cu"),
                str(_CSRC_PATH.parent / "loom_r4kv.cu"),
            ],
            extra_include_paths=[str(_CSRC_PATH.parent)],
            build_directory=str(build_dir),
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"],
            verbose=verbose,
        )
    except Exception as exc:
        _EXT_BUILD_FAILED = True
        _LAST_ERROR = exc
        raise
    return _EXT_MOD


# ---------------------------------------------------------------------------
# Functional torch.library.custom_op registrations (CUDAGraph + torch.compile)
# ---------------------------------------------------------------------------


@torch.library.custom_op("loom::signed_fwht", mutates_args=())
def _op_signed_fwht(
    x: torch.Tensor,
    signs_in: torch.Tensor,
    subspace_dim: int,
    inverse: bool,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.loom_cuda_signed_fwht(x, signs_in, int(subspace_dim), bool(inverse))


@_op_signed_fwht.register_fake
def _fake_signed_fwht(
    x: torch.Tensor,
    signs_in: torch.Tensor,
    subspace_dim: int,
    inverse: bool,
) -> torch.Tensor:
    return torch.empty(x.shape, dtype=torch.float32, device=x.device)


@torch.library.custom_op("loom::trellis_gemv", mutates_args=())
def _op_trellis_gemv(
    x_rot: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int,
    out_dtype_code: int,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.loom_cuda_trellis_gemv(
        x_rot,
        packed,
        tile_scales if tile_scales.dtype == torch.float32 else tile_scales.float(),
        lut_f32,
        int(out_features),
        int(padded_in),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(subspace_dim),
        int(out_dtype_code),
    )


@_op_trellis_gemv.register_fake
def _fake_trellis_gemv(
    x_rot: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int,
    out_dtype_code: int,
) -> torch.Tensor:
    return torch.empty(
        (x_rot.shape[0], out_features),
        dtype=code_to_dtype(int(out_dtype_code)),
        device=x_rot.device,
    )


@torch.library.custom_op("loom::e8_decode_attn", mutates_args=())
def _op_e8_decode_attn(
    q_rot: torch.Tensor,
    k_packed: torch.Tensor,
    k_rms: torch.Tensor,
    v_packed: torch.Tensor,
    v_rms: torch.Tensor,
    betas_k: torch.Tensor,
    betas_v: torch.Tensor,
    seq_len: torch.Tensor,
    q_k: int,
    bpb_k: int,
    q_v: int,
    bpb_v: int,
    attn_scale: float,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.loom_cuda_e8_decode_attn(
        q_rot,
        k_packed,
        k_rms,
        v_packed,
        v_rms,
        betas_k,
        betas_v,
        seq_len,
        int(q_k),
        int(bpb_k),
        int(q_v),
        int(bpb_v),
        float(attn_scale),
    )


@_op_e8_decode_attn.register_fake
def _fake_e8_decode_attn(
    q_rot: torch.Tensor,
    k_packed: torch.Tensor,
    k_rms: torch.Tensor,
    v_packed: torch.Tensor,
    v_rms: torch.Tensor,
    betas_k: torch.Tensor,
    betas_v: torch.Tensor,
    seq_len: torch.Tensor,
    q_k: int,
    bpb_k: int,
    q_v: int,
    bpb_v: int,
    attn_scale: float,
) -> torch.Tensor:
    return torch.empty(q_rot.shape, dtype=torch.float32, device=q_rot.device)


@torch.library.custom_op("loom::e8_pack_token", mutates_args=("dst_packed", "dst_rms"))
def _op_e8_pack_token(
    x_rot: torch.Tensor,
    betas: torch.Tensor,
    dst_packed: torch.Tensor,
    dst_rms: torch.Tensor,
    pos: int,
    pos_tensor: Optional[torch.Tensor],
    q_mod: int,
    bpb: int,
) -> None:
    ext = get_cuda_ext()
    ext.loom_cuda_e8_pack_token(
        x_rot,
        betas,
        dst_packed,
        dst_rms,
        int(pos),
        pos_tensor,
        int(q_mod),
        int(bpb),
    )


@_op_e8_pack_token.register_fake
def _fake_e8_pack_token(
    x_rot: torch.Tensor,
    betas: torch.Tensor,
    dst_packed: torch.Tensor,
    dst_rms: torch.Tensor,
    pos: int,
    pos_tensor: Optional[torch.Tensor],
    q_mod: int,
    bpb: int,
) -> None:
    return None


@torch.library.custom_op("loom::e8_rotate", mutates_args=())
def _op_e8_rotate(
    x: torch.Tensor,
    quats: torch.Tensor,
    inverse: bool,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.loom_cuda_e8_rotate(x, quats, bool(inverse))


@_op_e8_rotate.register_fake
def _fake_e8_rotate(
    x: torch.Tensor,
    quats: torch.Tensor,
    inverse: bool,
) -> torch.Tensor:
    return torch.empty(x.shape, dtype=torch.float32, device=x.device)


@torch.library.custom_op("loom::rmsnorm_fwht", mutates_args=())
def _op_rmsnorm_fwht(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    signs_in: torch.Tensor,
    eps: float,
    subspace_dim: int,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.loom_cuda_rmsnorm_fwht(
        x,
        norm_weight,
        signs_in,
        float(eps),
        int(subspace_dim),
    )


@_op_rmsnorm_fwht.register_fake
def _fake_rmsnorm_fwht(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    signs_in: torch.Tensor,
    eps: float,
    subspace_dim: int,
) -> torch.Tensor:
    padded_in = signs_in.shape[0]
    return torch.empty((*x.shape[:-1], padded_in), dtype=torch.float32, device=x.device)


# ---------------------------------------------------------------------------
# High-level Python dispatch wrappers
# ---------------------------------------------------------------------------


def signed_fwht(
    x: torch.Tensor,
    signs_in: torch.Tensor,
    subspace_dim: int = 128,
    inverse: bool = False,
) -> torch.Tensor:
    """Warp-butterfly signed FWHT on CUDA (BF16/FP16/FP32 -> FP32)."""
    return torch.ops.loom.signed_fwht(x, signs_in, int(subspace_dim), bool(inverse))


def trellis_gemv(
    x_rot: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int = 128,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """2-register warp-shuffle LUT trellis GEMV on CUDA (L=8..16, K=1..6, M=1..8+)."""
    orig_shape = x_rot.shape
    x_2d = x_rot if x_rot.ndim == 2 else x_rot.reshape(-1, padded_in)
    code = dtype_to_code(torch.float32 if out_dtype is None else out_dtype)
    y_2d = torch.ops.loom.trellis_gemv(
        x_2d,
        packed,
        tile_scales,
        lut_f32,
        int(out_features),
        int(padded_in),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(subspace_dim),
        int(code),
    )
    if len(orig_shape) == 2:
        return y_2d
    return y_2d.reshape(*orig_shape[:-1], out_features)


def e8_decode_attn(
    q_rot: torch.Tensor,
    k_packed: torch.Tensor,
    k_rms: torch.Tensor,
    v_packed: torch.Tensor,
    v_rms: torch.Tensor,
    betas: torch.Tensor,
    seq_len: torch.Tensor | int,
    q_k: int,
    bpb_k: int,
    q_v: int,
    bpb_v: int,
    attn_scale: float,
    v_betas: torch.Tensor | None = None,
) -> torch.Tensor:
    """Split-KV GQA E8 KV decode attention on CUDA (supports CUDA-Graph seq_len tensor)."""
    if v_betas is not None:
        betas_k = betas
        betas_v = v_betas
    elif betas.numel() == 16:
        flat_b = betas.reshape(-1)
        betas_k = flat_b[:8]
        betas_v = flat_b[8:16]
    else:
        betas_k = betas
        betas_v = betas

    if isinstance(seq_len, torch.Tensor):
        seq_t = seq_len
    else:
        seq_t = torch.tensor([int(seq_len)], dtype=torch.int64, device=q_rot.device)

    return torch.ops.loom.e8_decode_attn(
        q_rot,
        k_packed,
        k_rms,
        v_packed,
        v_rms,
        betas_k,
        betas_v,
        seq_t,
        int(q_k),
        int(bpb_k),
        int(q_v),
        int(bpb_v),
        float(attn_scale),
    )


def e8_pack_token(
    x_rot: torch.Tensor,
    betas: torch.Tensor,
    dst_packed: torch.Tensor,
    dst_rms: torch.Tensor,
    pos: int | torch.Tensor,
    q_mod: int,
    bpb: int,
) -> None:
    """Single-launch GPU E8 token encoder and bit-packer (supports int or GPU tensor pos)."""
    if isinstance(pos, torch.Tensor):
        pos_int = 0
        pos_t: Optional[torch.Tensor] = pos
    else:
        pos_int = int(pos)
        pos_t = None

    torch.ops.loom.e8_pack_token(
        x_rot,
        betas,
        dst_packed,
        dst_rms,
        pos_int,
        pos_t,
        int(q_mod),
        int(bpb),
    )


def e8_rotate(
    x: torch.Tensor,
    quats: torch.Tensor,
    inverse: bool = False,
) -> torch.Tensor:
    """Fused warp-register FWHT + SO(4) E8 KV rotation on CUDA (D=64/128/256 -> FP32)."""
    return torch.ops.loom.e8_rotate(x, quats, bool(inverse))


def rmsnorm_fwht(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    signs_in: torch.Tensor,
    eps: float = 1e-6,
    subspace_dim: int = 128,
) -> torch.Tensor:
    """Fused single-launch RMSNorm + zero-pad + signs_in + warp-butterfly FWHT on CUDA."""
    return torch.ops.loom.rmsnorm_fwht(
        x,
        norm_weight,
        signs_in,
        float(eps),
        int(subspace_dim),
    )


# ---------------------------------------------------------------------------
# Speed-of-Light v2 custom_op registrations (CUDAGraph + torch.compile safe)
# ---------------------------------------------------------------------------

_Q4_LUT_CACHE: dict[int, torch.Tensor] = {}


@torch.library.custom_op("loom::trellis_gemv_v2", mutates_args=())
def _op_trellis_gemv_v2(
    x_rot: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int,
    out_dtype_code: int,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.loom_cuda_trellis_gemv_v2(
        x_rot,
        packed,
        tile_scales if tile_scales.dtype == torch.float32 else tile_scales.float(),
        lut_f32,
        int(out_features),
        int(padded_in),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(subspace_dim),
        int(out_dtype_code),
    )


@_op_trellis_gemv_v2.register_fake
def _fake_trellis_gemv_v2(
    x_rot: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int,
    out_dtype_code: int,
) -> torch.Tensor:
    return torch.empty(
        (x_rot.shape[0], out_features),
        dtype=code_to_dtype(int(out_dtype_code)),
        device=x_rot.device,
    )


@torch.library.custom_op("loom::trellis_gemv_tc", mutates_args=())
def _op_trellis_gemv_tc(
    x_rot: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int,
    out_dtype_code: int,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.loom_cuda_trellis_gemv_tc(
        x_rot,
        packed,
        tile_scales if tile_scales.dtype == torch.float32 else tile_scales.float(),
        lut_f32,
        int(out_features),
        int(padded_in),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(subspace_dim),
        int(out_dtype_code),
    )


@_op_trellis_gemv_tc.register_fake
def _fake_trellis_gemv_tc(
    x_rot: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int,
    out_dtype_code: int,
) -> torch.Tensor:
    return torch.empty(
        (x_rot.shape[0], out_features),
        dtype=code_to_dtype(int(out_dtype_code)),
        device=x_rot.device,
    )


@torch.library.custom_op("loom::residual_rmsnorm_fwht", mutates_args=())
def _op_residual_rmsnorm_fwht(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    signs_in: torch.Tensor,
    eps: float,
    padded_in: int,
    subspace_dim: int,
    weight_offset: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    ext = get_cuda_ext()
    return ext.loom_cuda_residual_rmsnorm_fwht(
        x,
        residual,
        norm_weight,
        signs_in,
        float(eps),
        int(padded_in),
        int(subspace_dim),
        float(weight_offset),
    )


@_op_residual_rmsnorm_fwht.register_fake
def _fake_residual_rmsnorm_fwht(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    signs_in: torch.Tensor,
    eps: float,
    padded_in: int,
    subspace_dim: int,
    weight_offset: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_shape = (*x.shape[:-1], int(padded_in))
    return (
        torch.empty(out_shape, dtype=torch.float32, device=x.device),
        torch.empty(x.shape, dtype=x.dtype, device=x.device),
    )


@torch.library.custom_op("loom::residual_rmsnorm_fwht_multi", mutates_args=())
def _op_residual_rmsnorm_fwht_multi(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    signs_list: torch.Tensor,
    eps: float,
    padded_in: int,
    subspace_dim: int,
    weight_offset: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    ext = get_cuda_ext()
    return ext.loom_cuda_residual_rmsnorm_fwht_multi(
        x,
        residual,
        norm_weight,
        signs_list,
        float(eps),
        int(padded_in),
        int(subspace_dim),
        float(weight_offset),
    )


@_op_residual_rmsnorm_fwht_multi.register_fake
def _fake_residual_rmsnorm_fwht_multi(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    signs_list: torch.Tensor,
    eps: float,
    padded_in: int,
    subspace_dim: int,
    weight_offset: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_shape = (int(signs_list.shape[0]), *x.shape[:-1], int(padded_in))
    return (
        torch.empty(out_shape, dtype=torch.float32, device=x.device),
        torch.empty(x.shape, dtype=x.dtype, device=x.device),
    )


@torch.library.custom_op("loom::swiglu_fwht", mutates_args=())
def _op_swiglu_fwht(
    gate: torch.Tensor,
    up: torch.Tensor,
    signs_in: torch.Tensor,
    padded_in: int,
    subspace_dim: int,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.loom_cuda_swiglu_fwht(
        gate,
        up,
        signs_in,
        int(padded_in),
        int(subspace_dim),
    )


@_op_swiglu_fwht.register_fake
def _fake_swiglu_fwht(
    gate: torch.Tensor,
    up: torch.Tensor,
    signs_in: torch.Tensor,
    padded_in: int,
    subspace_dim: int,
) -> torch.Tensor:
    return torch.empty((*gate.shape[:-1], int(padded_in)), dtype=torch.float32, device=gate.device)


@torch.library.custom_op("loom::e8_decode_attn_v2", mutates_args=())
def _op_e8_decode_attn_v2(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_rms: torch.Tensor,
    v_packed: torch.Tensor,
    v_rms: torch.Tensor,
    betas_k: torch.Tensor,
    betas_v: torch.Tensor,
    seq_len: torch.Tensor,
    q_k: int,
    bpb_k: int,
    q_v: int,
    bpb_v: int,
    attn_scale: float,
    pos_tensor: Optional[torch.Tensor],
    q4_lut: Optional[torch.Tensor],
    quats_k: Optional[torch.Tensor],
    quats_v: Optional[torch.Tensor],
    partial_out: Optional[torch.Tensor],
    partial_m: Optional[torch.Tensor],
    partial_l: Optional[torch.Tensor],
    seq_len_hint: int,
    max_splits: int,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.loom_cuda_e8_decode_attn_v2(
        q_in,
        k_packed,
        k_rms,
        v_packed,
        v_rms,
        betas_k,
        betas_v,
        seq_len,
        int(q_k),
        int(bpb_k),
        int(q_v),
        int(bpb_v),
        float(attn_scale),
        pos_tensor,
        q4_lut,
        quats_k,
        quats_v,
        partial_out,
        partial_m,
        partial_l,
        int(seq_len_hint),
        int(max_splits),
    )


@_op_e8_decode_attn_v2.register_fake
def _fake_e8_decode_attn_v2(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_rms: torch.Tensor,
    v_packed: torch.Tensor,
    v_rms: torch.Tensor,
    betas_k: torch.Tensor,
    betas_v: torch.Tensor,
    seq_len: torch.Tensor,
    q_k: int,
    bpb_k: int,
    q_v: int,
    bpb_v: int,
    attn_scale: float,
    pos_tensor: Optional[torch.Tensor],
    q4_lut: Optional[torch.Tensor],
    quats_k: Optional[torch.Tensor],
    quats_v: Optional[torch.Tensor],
    partial_out: Optional[torch.Tensor],
    partial_m: Optional[torch.Tensor],
    partial_l: Optional[torch.Tensor],
    seq_len_hint: int,
    max_splits: int,
) -> torch.Tensor:
    return torch.empty(q_in.shape, dtype=torch.float32, device=q_in.device)


@torch.library.custom_op("loom::e8_decode_attn_v3", mutates_args=())
def _op_e8_decode_attn_v3(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_rms: torch.Tensor,
    v_packed: torch.Tensor,
    v_rms: torch.Tensor,
    betas_k: torch.Tensor,
    betas_v: torch.Tensor,
    seq_len: torch.Tensor,
    q_k: int,
    bpb_k: int,
    q_v: int,
    bpb_v: int,
    attn_scale: float,
    pos_tensor: Optional[torch.Tensor],
    q4_lut: Optional[torch.Tensor],
    quats_k: Optional[torch.Tensor],
    quats_v: Optional[torch.Tensor],
    partial_out: Optional[torch.Tensor],
    partial_m: Optional[torch.Tensor],
    partial_l: Optional[torch.Tensor],
    seq_len_hint: int,
    max_splits: int,
    g_tile_mode: int,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.loom_cuda_e8_decode_attn_v3(
        q_in,
        k_packed,
        k_rms,
        v_packed,
        v_rms,
        betas_k,
        betas_v,
        seq_len,
        int(q_k),
        int(bpb_k),
        int(q_v),
        int(bpb_v),
        float(attn_scale),
        pos_tensor,
        q4_lut,
        quats_k,
        quats_v,
        partial_out,
        partial_m,
        partial_l,
        int(seq_len_hint),
        int(max_splits),
        int(g_tile_mode),
    )


@_op_e8_decode_attn_v3.register_fake
def _fake_e8_decode_attn_v3(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_rms: torch.Tensor,
    v_packed: torch.Tensor,
    v_rms: torch.Tensor,
    betas_k: torch.Tensor,
    betas_v: torch.Tensor,
    seq_len: torch.Tensor,
    q_k: int,
    bpb_k: int,
    q_v: int,
    bpb_v: int,
    attn_scale: float,
    pos_tensor: Optional[torch.Tensor],
    q4_lut: Optional[torch.Tensor],
    quats_k: Optional[torch.Tensor],
    quats_v: Optional[torch.Tensor],
    partial_out: Optional[torch.Tensor],
    partial_m: Optional[torch.Tensor],
    partial_l: Optional[torch.Tensor],
    seq_len_hint: int,
    max_splits: int,
    g_tile_mode: int,
) -> torch.Tensor:
    return torch.empty(q_in.shape, dtype=torch.float32, device=q_in.device)


@torch.library.custom_op("loom::causal_conv1d_update", mutates_args=("conv_state",))
def _op_causal_conv1d_update(
    x_new: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    apply_silu: bool,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.loom_cuda_causal_conv1d_update(
        x_new, conv_state, weight, bias, bool(apply_silu)
    )


@_op_causal_conv1d_update.register_fake
def _fake_causal_conv1d_update(
    x_new: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    apply_silu: bool,
) -> torch.Tensor:
    return torch.empty_like(x_new)


@torch.library.custom_op("loom::gdn_decode_step", mutates_args=("state",))
def _op_gdn_decode_step(
    qkv: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    norm_eps: float,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.loom_cuda_gdn_decode_step(
        qkv,
        z,
        a,
        b,
        A_log,
        dt_bias,
        norm_w,
        state,
        int(num_k_heads),
        int(num_v_heads),
        int(head_k_dim),
        int(head_v_dim),
        float(norm_eps),
    )


@_op_gdn_decode_step.register_fake
def _fake_gdn_decode_step(
    qkv: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    norm_eps: float,
) -> torch.Tensor:
    return torch.empty(
        (state.shape[0], int(num_v_heads) * int(head_v_dim)),
        dtype=qkv.dtype,
        device=qkv.device,
    )


@torch.library.custom_op("loom::gdn_decode_step_fwht_i8", mutates_args=("state",))
def _op_gdn_decode_step_fwht_i8(
    qkv: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    out_signs: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    subspace_dim: int,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    ext = get_cuda_ext()
    out_i8, out_sc = ext.loom_cuda_gdn_decode_step_fwht_i8(
        qkv,
        z,
        a,
        b,
        A_log,
        dt_bias,
        norm_w,
        state,
        out_signs,
        int(num_k_heads),
        int(num_v_heads),
        int(head_k_dim),
        int(head_v_dim),
        int(subspace_dim),
        float(norm_eps),
    )
    return out_i8, out_sc


@_op_gdn_decode_step_fwht_i8.register_fake
def _fake_gdn_decode_step_fwht_i8(
    qkv: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    out_signs: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    subspace_dim: int,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    val_dim = int(num_v_heads) * int(head_v_dim)
    n_groups = val_dim // int(subspace_dim)
    return (
        torch.empty((state.shape[0], 1, val_dim), dtype=torch.int8, device=qkv.device),
        torch.empty((state.shape[0], 1, n_groups), dtype=torch.float32, device=qkv.device),
    )


@torch.library.custom_op(
    "loom::qk_norm_rope_r4_pack",
    mutates_args=("k_packed", "k_scales", "v_packed", "v_scales"),
)
def _op_qk_norm_rope_r4_pack(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    q_norm_w: Optional[torch.Tensor],
    k_norm_w: Optional[torch.Tensor],
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    pos_t: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    k_bits: int,
    v_bits: int,
    norm_eps: float,
    weight_offset: float,
    rotate_q: bool,
    v_norm_eps: float,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.loom_cuda_qk_norm_rope_r4_pack(
        q_in, k_in, v_in, q_norm_w, k_norm_w, cos_cache, sin_cache, pos_t,
        k_packed, k_scales, v_packed, v_scales,
        int(k_bits), int(v_bits), float(norm_eps), float(weight_offset), bool(rotate_q),
        float(v_norm_eps),
    )


@_op_qk_norm_rope_r4_pack.register_fake
def _fake_qk_norm_rope_r4_pack(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    q_norm_w: Optional[torch.Tensor],
    k_norm_w: Optional[torch.Tensor],
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    pos_t: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    k_bits: int,
    v_bits: int,
    norm_eps: float,
    weight_offset: float,
    rotate_q: bool,
    v_norm_eps: float,
) -> torch.Tensor:
    padded_dim = int(k_scales.shape[3]) * 32
    return torch.empty(
        (q_in.shape[0], q_in.shape[2], q_in.shape[1], padded_dim),
        dtype=torch.float32,
        device=q_in.device,
    )


@torch.library.custom_op("loom::gemma_postnorm_res_rmsnorm_fwht_i8", mutates_args=())
def _op_gemma_postnorm_res_rmsnorm_fwht_i8(
    sub_out: torch.Tensor,
    residual: torch.Tensor,
    post_w: torch.Tensor,
    post_eps: float,
    post_off: float,
    layer_scalar: Optional[torch.Tensor],
    pre_w: torch.Tensor,
    pre_eps: float,
    pre_off: float,
    signs_in: torch.Tensor,
    padded_in: int,
    subspace_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ext = get_cuda_ext()
    return ext.loom_cuda_gemma_postnorm_res_rmsnorm_fwht_i8(
        sub_out,
        residual,
        post_w,
        float(post_eps),
        float(post_off),
        layer_scalar,
        pre_w,
        float(pre_eps),
        float(pre_off),
        signs_in,
        int(padded_in),
        int(subspace_dim),
    )


@_op_gemma_postnorm_res_rmsnorm_fwht_i8.register_fake
def _fake_gemma_postnorm_res_rmsnorm_fwht_i8(
    sub_out: torch.Tensor,
    residual: torch.Tensor,
    post_w: torch.Tensor,
    post_eps: float,
    post_off: float,
    layer_scalar: Optional[torch.Tensor],
    pre_w: torch.Tensor,
    pre_eps: float,
    pre_off: float,
    signs_in: torch.Tensor,
    padded_in: int,
    subspace_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out_shape = (*sub_out.shape[:-1], int(padded_in))
    sc_shape = (*sub_out.shape[:-1], int(padded_in) // int(subspace_dim))
    return (
        torch.empty(out_shape, dtype=torch.int8, device=sub_out.device),
        torch.empty(sc_shape, dtype=torch.float32, device=sub_out.device),
        torch.empty_like(sub_out),
    )


@torch.library.custom_op("loom::r4kv_decode_attn", mutates_args=())
def _op_r4kv_decode_attn(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    seq_len: torch.Tensor,
    k_bits: int,
    v_bits: int,
    attn_scale: float,
    q_is_rotated: bool,
    partial_out: Optional[torch.Tensor],
    partial_m: Optional[torch.Tensor],
    partial_l: Optional[torch.Tensor],
    seq_len_hint: int,
    max_splits: int,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.loom_cuda_r4kv_decode_attn(
        q_in, k_packed, k_scales, v_packed, v_scales, seq_len,
        int(k_bits), int(v_bits), float(attn_scale), bool(q_is_rotated),
        partial_out, partial_m, partial_l, int(seq_len_hint), int(max_splits),
        None, None, None, None,
    )


@_op_r4kv_decode_attn.register_fake
def _fake_r4kv_decode_attn(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    seq_len: torch.Tensor,
    k_bits: int,
    v_bits: int,
    attn_scale: float,
    q_is_rotated: bool,
    partial_out: Optional[torch.Tensor],
    partial_m: Optional[torch.Tensor],
    partial_l: Optional[torch.Tensor],
    seq_len_hint: int,
    max_splits: int,
) -> torch.Tensor:
    return torch.empty(q_in.shape, dtype=torch.float32, device=q_in.device)


@torch.library.custom_op(
    "loom::qk_norm_rope_e8_pack",
    mutates_args=("k_packed", "k_rms", "v_packed", "v_rms"),
)
def _op_qk_norm_rope_e8_pack(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    q_norm_w: Optional[torch.Tensor],
    k_norm_w: Optional[torch.Tensor],
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    pos_t: torch.Tensor,
    quats_k: torch.Tensor,
    quats_v: torch.Tensor,
    betas_k: torch.Tensor,
    betas_v: torch.Tensor,
    k_packed: torch.Tensor,
    k_rms: torch.Tensor,
    v_packed: torch.Tensor,
    v_rms: torch.Tensor,
    q_k: int,
    bpb_k: int,
    q_v: int,
    bpb_v: int,
    norm_eps: float,
    weight_offset: float,
    rotate_q: bool,
    q4_lut: Optional[torch.Tensor],
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.loom_cuda_qk_norm_rope_e8_pack(
        q_in,
        k_in,
        v_in,
        q_norm_w,
        k_norm_w,
        cos_cache,
        sin_cache,
        pos_t,
        quats_k,
        quats_v,
        betas_k,
        betas_v,
        k_packed,
        k_rms,
        v_packed,
        v_rms,
        int(q_k),
        int(bpb_k),
        int(q_v),
        int(bpb_v),
        float(norm_eps),
        float(weight_offset),
        bool(rotate_q),
        q4_lut,
        None,
    )


@_op_qk_norm_rope_e8_pack.register_fake
def _fake_qk_norm_rope_e8_pack(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    q_norm_w: Optional[torch.Tensor],
    k_norm_w: Optional[torch.Tensor],
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    pos_t: torch.Tensor,
    quats_k: torch.Tensor,
    quats_v: torch.Tensor,
    betas_k: torch.Tensor,
    betas_v: torch.Tensor,
    k_packed: torch.Tensor,
    k_rms: torch.Tensor,
    v_packed: torch.Tensor,
    v_rms: torch.Tensor,
    q_k: int,
    bpb_k: int,
    q_v: int,
    bpb_v: int,
    norm_eps: float,
    weight_offset: float,
    rotate_q: bool,
    q4_lut: Optional[torch.Tensor],
) -> torch.Tensor:
    b_sz, m_tok, h_q, head_dim = q_in.shape
    padded_d = 1
    while padded_d < head_dim:
        padded_d <<= 1
    if padded_d < 8:
        padded_d = 8
    return torch.empty((b_sz, h_q, m_tok, padded_d), dtype=torch.float32, device=q_in.device)


@torch.library.custom_op("loom::kvarn_decode_attn", mutates_args=())
def _op_kvarn_decode_attn(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_s_abs: torch.Tensor,
    k_z_abs: torch.Tensor,
    k_s2: torch.Tensor,
    v_packed: torch.Tensor,
    v_s_abs: torch.Tensor,
    v_z_abs: torch.Tensor,
    v_s2: torch.Tensor,
    k_sink: Optional[torch.Tensor],
    v_sink: Optional[torch.Tensor],
    k_tail: Optional[torch.Tensor],
    v_tail: Optional[torch.Tensor],
    seq_len: torch.Tensor,
    k_bits: int,
    v_bits: int,
    tile_size: int,
    max_seq_len: int,
    attn_scale: float,
    bypass_quant: bool,
    pos_tensor: Optional[torch.Tensor],
    partial_out: Optional[torch.Tensor],
    partial_m: Optional[torch.Tensor],
    partial_l: Optional[torch.Tensor],
    seq_len_hint: int,
    max_splits: int,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.loom_cuda_kvarn_decode_attn(
        q_in,
        k_packed,
        k_s_abs,
        k_z_abs,
        k_s2,
        v_packed,
        v_s_abs,
        v_z_abs,
        v_s2,
        k_sink,
        v_sink,
        k_tail,
        v_tail,
        seq_len,
        int(k_bits),
        int(v_bits),
        int(tile_size),
        int(max_seq_len),
        float(attn_scale),
        bool(bypass_quant),
        pos_tensor,
        partial_out,
        partial_m,
        partial_l,
        int(seq_len_hint),
        int(max_splits),
    )


@_op_kvarn_decode_attn.register_fake
def _fake_kvarn_decode_attn(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_s_abs: torch.Tensor,
    k_z_abs: torch.Tensor,
    k_s2: torch.Tensor,
    v_packed: torch.Tensor,
    v_s_abs: torch.Tensor,
    v_z_abs: torch.Tensor,
    v_s2: torch.Tensor,
    k_sink: Optional[torch.Tensor],
    v_sink: Optional[torch.Tensor],
    k_tail: Optional[torch.Tensor],
    v_tail: Optional[torch.Tensor],
    seq_len: torch.Tensor,
    k_bits: int,
    v_bits: int,
    tile_size: int,
    max_seq_len: int,
    attn_scale: float,
    bypass_quant: bool,
    pos_tensor: Optional[torch.Tensor],
    partial_out: Optional[torch.Tensor],
    partial_m: Optional[torch.Tensor],
    partial_l: Optional[torch.Tensor],
    seq_len_hint: int,
    max_splits: int,
) -> torch.Tensor:
    return torch.empty(q_in.shape, dtype=torch.float32, device=q_in.device)


def trellis_gemv_v2(
    x_rot: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int = 128,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """SMEM-LUT + 2-stage cp.async + capped Split-K trellis GEMV v2 on CUDA."""
    orig_shape = x_rot.shape
    x_2d = x_rot if x_rot.ndim == 2 else x_rot.reshape(-1, padded_in)
    code = dtype_to_code(torch.float32 if out_dtype is None else out_dtype)
    y_2d = torch.ops.loom.trellis_gemv_v2(
        x_2d,
        packed,
        tile_scales,
        lut_f32,
        int(out_features),
        int(padded_in),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(subspace_dim),
        int(code),
    )
    if len(orig_shape) == 2:
        return y_2d
    return y_2d.reshape(*orig_shape[:-1], out_features)


def trellis_gemv_tc(
    x_rot: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int = 128,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Zero-spill swap-AB m16n8k16 Tensor-Core trellis GEMV for M=1..8+ on CUDA."""
    orig_shape = x_rot.shape
    x_2d = x_rot if x_rot.ndim == 2 else x_rot.reshape(-1, padded_in)
    code = dtype_to_code(torch.float32 if out_dtype is None else out_dtype)
    y_2d = torch.ops.loom.trellis_gemv_tc(
        x_2d,
        packed,
        tile_scales,
        lut_f32,
        int(out_features),
        int(padded_in),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(subspace_dim),
        int(code),
    )
    if len(orig_shape) == 2:
        return y_2d
    return y_2d.reshape(*orig_shape[:-1], out_features)


def residual_rmsnorm_fwht(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor,
    signs_in: torch.Tensor,
    eps: float = 1e-6,
    padded_in: int | None = None,
    subspace_dim: int = 128,
    weight_offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused residual add + RMSNorm (with optional offset) + pad + signed FWHT on CUDA."""
    res_t = residual if residual is not None else torch.empty(0, device=x.device, dtype=x.dtype)
    pad_in = int(signs_in.shape[-1]) if padded_in is None else int(padded_in)
    return torch.ops.loom.residual_rmsnorm_fwht(
        x,
        res_t,
        norm_weight,
        signs_in,
        float(eps),
        pad_in,
        int(subspace_dim),
        float(weight_offset),
    )


def residual_rmsnorm_fwht_multi(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor,
    signs_list: torch.Tensor,
    eps: float = 1e-6,
    padded_in: int | None = None,
    subspace_dim: int = 128,
    weight_offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Multi-shard fused residual add + RMSNorm + pad + signed FWHT on CUDA."""
    res_t = residual if residual is not None else torch.empty(0, device=x.device, dtype=x.dtype)
    pad_in = int(signs_list.shape[-1]) if padded_in is None else int(padded_in)
    return torch.ops.loom.residual_rmsnorm_fwht_multi(
        x,
        res_t,
        norm_weight,
        signs_list,
        float(eps),
        pad_in,
        int(subspace_dim),
        float(weight_offset),
    )


def swiglu_fwht(
    gate: torch.Tensor,
    up: torch.Tensor | None,
    signs_in: torch.Tensor,
    padded_in: int | None = None,
    subspace_dim: int = 128,
) -> torch.Tensor:
    """Fused SwiGLU + zero-pad + signed FWHT on CUDA (separate gate/up or packed gate_up)."""
    up_t = up if up is not None else torch.empty(0, device=gate.device, dtype=gate.dtype)
    pad_in = int(signs_in.shape[-1]) if padded_in is None else int(padded_in)
    return torch.ops.loom.swiglu_fwht(
        gate,
        up_t,
        signs_in,
        pad_in,
        int(subspace_dim),
    )


def swiglu_packed_fwht(
    gate_up: torch.Tensor,
    signs_in: torch.Tensor,
    padded_in: int | None = None,
    subspace_dim: int = 128,
) -> torch.Tensor:
    """Fused packed [..., 2*I] gate_up SwiGLU + zero-pad + signed FWHT on CUDA."""
    return swiglu_fwht(gate_up, None, signs_in, padded_in=padded_in, subspace_dim=subspace_dim)


def get_e8_q4_lut(device: torch.device | int | None = None) -> torch.Tensor:
    """Return cached 512 KB L2-resident int8[65536, 8] LUT (2*v_hat) for q=4 E8 on CUDA."""
    if isinstance(device, torch.device):
        dev_idx = 0 if device.index is None else int(device.index)
    elif isinstance(device, int):
        dev_idx = int(device)
    else:
        dev_idx = int(torch.cuda.current_device())
    lut = _Q4_LUT_CACHE.get(dev_idx)
    if lut is None:
        ext = get_cuda_ext()
        lut = ext.loom_cuda_e8_build_q4_lut(dev_idx)
        _Q4_LUT_CACHE[dev_idx] = lut
    return lut


def e8_decode_attn_v2(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_rms: torch.Tensor,
    v_packed: torch.Tensor,
    v_rms: torch.Tensor,
    betas: torch.Tensor,
    seq_len: torch.Tensor | int,
    q_k: int,
    bpb_k: int,
    q_v: int,
    bpb_v: int,
    attn_scale: float,
    v_betas: torch.Tensor | None = None,
    pos_tensor: torch.Tensor | None = None,
    q4_lut: torch.Tensor | None = None,
    quats_k: torch.Tensor | None = None,
    quats_v: torch.Tensor | None = None,
    partial_out: torch.Tensor | None = None,
    partial_m: torch.Tensor | None = None,
    partial_l: torch.Tensor | None = None,
    seq_len_hint: int = -1,
    max_splits: int = 32,
) -> torch.Tensor:
    """Templated E8 v2 decode and M_Q=1..8 causal verify attention on CUDA."""
    if v_betas is not None:
        betas_k, betas_v = betas, v_betas
    elif betas.numel() == 16:
        flat_b = betas.reshape(-1)
        betas_k, betas_v = flat_b[:8], flat_b[8:16]
    else:
        betas_k = betas_v = betas

    if isinstance(seq_len, torch.Tensor):
        seq_t = seq_len
    else:
        seq_t = torch.tensor([int(seq_len)], dtype=torch.int64, device=q_in.device)

    lut = q4_lut
    if lut is None and (int(q_k) == 4 or int(q_v) == 4):
        lut = get_e8_q4_lut(q_in.device)

    return torch.ops.loom.e8_decode_attn_v2(
        q_in,
        k_packed,
        k_rms,
        v_packed,
        v_rms,
        betas_k,
        betas_v,
        seq_t,
        int(q_k),
        int(bpb_k),
        int(q_v),
        int(bpb_v),
        float(attn_scale),
        pos_tensor,
        lut,
        quats_k,
        quats_v,
        partial_out,
        partial_m,
        partial_l,
        int(seq_len_hint),
        int(max_splits),
    )


_E8_V3_SUPPORTED_RATES = frozenset(
    {
        (8, 27, 8, 27),
        (4, 19, 4, 19),
        (4, 16, 4, 16),
        (6, 24, 6, 24),
        (6, 24, 4, 16),
        (12, 32, 12, 32),
    }
)


def e8_decode_attn_v3(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_rms: torch.Tensor,
    v_packed: torch.Tensor,
    v_rms: torch.Tensor,
    betas: torch.Tensor,
    seq_len: torch.Tensor | int,
    q_k: int,
    bpb_k: int,
    q_v: int,
    bpb_v: int,
    attn_scale: float,
    v_betas: torch.Tensor | None = None,
    pos_tensor: torch.Tensor | None = None,
    q4_lut: torch.Tensor | None = None,
    quats_k: torch.Tensor | None = None,
    quats_v: torch.Tensor | None = None,
    partial_out: torch.Tensor | None = None,
    partial_m: torch.Tensor | None = None,
    partial_l: torch.Tensor | None = None,
    seq_len_hint: int = -1,
    max_splits: int = 32,
    g_tile_mode: int = 0,
) -> torch.Tensor:
    """Warp-coalesced pure-ALU E8 v3 decode attention (delegates M_Q > 1 or exotic rates to v2)."""
    m_q = int(q_in.shape[2]) if q_in.dim() == 4 else 1
    dim = int(q_in.shape[-1])
    rate_key = (int(q_k), int(bpb_k), int(q_v), int(bpb_v))
    if m_q != 1 or dim not in (64, 128, 256) or rate_key not in _E8_V3_SUPPORTED_RATES:
        return e8_decode_attn_v2(
            q_in,
            k_packed,
            k_rms,
            v_packed,
            v_rms,
            betas,
            seq_len,
            q_k,
            bpb_k,
            q_v,
            bpb_v,
            attn_scale,
            v_betas=v_betas,
            pos_tensor=pos_tensor,
            q4_lut=q4_lut,
            quats_k=quats_k,
            quats_v=quats_v,
            partial_out=partial_out,
            partial_m=partial_m,
            partial_l=partial_l,
            seq_len_hint=seq_len_hint,
            max_splits=max_splits,
        )

    if v_betas is not None:
        betas_k, betas_v = betas, v_betas
    elif betas.numel() == 16:
        flat_b = betas.reshape(-1)
        betas_k, betas_v = flat_b[:8], flat_b[8:16]
    else:
        betas_k = betas_v = betas

    if isinstance(seq_len, torch.Tensor):
        seq_t = seq_len
    else:
        seq_t = torch.tensor([int(seq_len)], dtype=torch.int64, device=q_in.device)

    return torch.ops.loom.e8_decode_attn_v3(
        q_in,
        k_packed,
        k_rms,
        v_packed,
        v_rms,
        betas_k,
        betas_v,
        seq_t,
        int(q_k),
        int(bpb_k),
        int(q_v),
        int(bpb_v),
        float(attn_scale),
        pos_tensor,
        None,
        quats_k,
        quats_v,
        partial_out,
        partial_m,
        partial_l,
        int(seq_len_hint),
        int(max_splits),
        int(g_tile_mode),
    )


def causal_conv1d_update(
    x_new: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    apply_silu: bool = True,
) -> torch.Tensor:
    """In-place depthwise causal conv1d single-token update with optional SiLU."""
    return torch.ops.loom.causal_conv1d_update(
        x_new, conv_state, weight, bias, bool(apply_silu)
    )


def gdn_decode_step(
    qkv: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    """CUDA-Graph-safe Gated DeltaNet recurrent decode step with fused RMSNormGated."""
    if _use_direct_ext():
        return get_cuda_ext().loom_cuda_gdn_decode_step(
            qkv,
            z,
            a,
            b,
            A_log,
            dt_bias,
            norm_w,
            state,
            int(num_k_heads),
            int(num_v_heads),
            int(head_k_dim),
            int(head_v_dim),
            float(norm_eps),
        )
    return torch.ops.loom.gdn_decode_step(
        qkv,
        z,
        a,
        b,
        A_log,
        dt_bias,
        norm_w,
        state,
        int(num_k_heads),
        int(num_v_heads),
        int(head_k_dim),
        int(head_v_dim),
        float(norm_eps),
    )


def gdn_prefill_chunk(
    qkv: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    """Single-launch chunked Gated DeltaNet prefill kernel (mutates state in-place)."""
    ext = get_cuda_ext()
    return ext.loom_cuda_gdn_prefill_chunk(
        qkv,
        z,
        a,
        b,
        A_log,
        dt_bias,
        norm_w,
        state,
        int(num_k_heads),
        int(num_v_heads),
        int(head_k_dim),
        int(head_v_dim),
        float(norm_eps),
    )


def gdn_decode_step_fwht_i8(
    qkv: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    out_signs: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    subspace_dim: int,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 128x128 Gated DeltaNet step + out_proj signs + FWHT + INT8 quantization."""
    if _use_direct_ext():
        out_i8, out_sc = get_cuda_ext().loom_cuda_gdn_decode_step_fwht_i8(
            qkv,
            z,
            a,
            b,
            A_log,
            dt_bias,
            norm_w,
            state,
            out_signs,
            int(num_k_heads),
            int(num_v_heads),
            int(head_k_dim),
            int(head_v_dim),
            int(subspace_dim),
            float(norm_eps),
        )
        return out_i8, out_sc
    return torch.ops.loom.gdn_decode_step_fwht_i8(
        qkv,
        z,
        a,
        b,
        A_log,
        dt_bias,
        norm_w,
        state,
        out_signs,
        int(num_k_heads),
        int(num_v_heads),
        int(head_k_dim),
        int(head_v_dim),
        int(subspace_dim),
        float(norm_eps),
    )


def conv1d_gdn_decode_step_fwht_i8(
    qkv_raw: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    pos_t: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    out_signs: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    subspace_dim: int,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ring-buffer conv1d + SiLU + 128x128 GDN decode step + out_proj FWHT + INT8 quant."""
    ext = get_cuda_ext()
    out_i8, out_sc = ext.loom_cuda_conv1d_gdn_decode_step_fwht_i8(
        qkv_raw,
        conv_state,
        conv_weight,
        conv_bias,
        pos_t,
        z,
        a,
        b,
        A_log,
        dt_bias,
        norm_w,
        state,
        out_signs,
        int(num_k_heads),
        int(num_v_heads),
        int(head_k_dim),
        int(head_v_dim),
        int(subspace_dim),
        float(norm_eps),
    )
    return out_i8, out_sc


@torch.library.custom_op("loom::bf16_skinny_gemv", mutates_args=())
def _op_bf16_skinny_gemv(
    x_bf16: torch.Tensor,
    w_bf16: torch.Tensor,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.loom_cuda_bf16_skinny_gemv(x_bf16, w_bf16, None)


@_op_bf16_skinny_gemv.register_fake
def _fake_bf16_skinny_gemv(
    x_bf16: torch.Tensor,
    w_bf16: torch.Tensor,
) -> torch.Tensor:
    return torch.empty((1, int(w_bf16.shape[0])), dtype=x_bf16.dtype, device=x_bf16.device)


def bf16_skinny_gemv(
    x_bf16: torch.Tensor,
    w_bf16: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Coalesced BF16 skinny GEMV (M=1, K%8==0) with optional pre-allocated output."""
    if _use_direct_ext() or out is not None:
        return get_cuda_ext().loom_cuda_bf16_skinny_gemv(x_bf16, w_bf16, out)
    return torch.ops.loom.bf16_skinny_gemv(x_bf16, w_bf16)


def step_advance(
    token_id: torch.Tensor,
    next_token: torch.Tensor,
    pos_t: torch.Tensor,
    seq_len_t: torch.Tensor,
    max_seq_len: int,
) -> None:
    """In-graph 1-thread decode step advance (token_id <- next_token, pos++, seq_len++)."""
    ext = get_cuda_ext()
    ext.loom_cuda_step_advance(
        token_id,
        next_token,
        pos_t,
        seq_len_t,
        int(max_seq_len),
    )


def qk_norm_rope_r4_pack(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    q_norm_w: torch.Tensor | None,
    k_norm_w: torch.Tensor | None,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    pos_t: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    k_bits: int = 4,
    v_bits: int = 4,
    norm_eps: float = 1e-6,
    weight_offset: float = 0.0,
    rotate_q: bool = True,
    v_norm_eps: float = 0.0,
) -> torch.Tensor:
    """Single-launch fused QK-RMSNorm + RoPE + optional V-RMSNorm + FWHT + R4KV K/V pack."""
    if _use_direct_ext():
        return get_cuda_ext().loom_cuda_qk_norm_rope_r4_pack(
            q_in, k_in, v_in, q_norm_w, k_norm_w, cos_cache, sin_cache, pos_t,
            k_packed, k_scales, v_packed, v_scales,
            int(k_bits), int(v_bits), float(norm_eps), float(weight_offset), bool(rotate_q),
            float(v_norm_eps),
        )
    return torch.ops.loom.qk_norm_rope_r4_pack(
        q_in, k_in, v_in, q_norm_w, k_norm_w, cos_cache, sin_cache, pos_t,
        k_packed, k_scales, v_packed, v_scales,
        int(k_bits), int(v_bits), float(norm_eps), float(weight_offset), bool(rotate_q),
        float(v_norm_eps),
    )


def gemma_postnorm_res_rmsnorm_fwht_i8(
    sub_out: torch.Tensor,
    residual: torch.Tensor,
    post_w: torch.Tensor,
    post_eps: float,
    post_off: float,
    layer_scalar: torch.Tensor | None,
    pre_w: torch.Tensor,
    pre_eps: float,
    pre_off: float,
    signs_in: torch.Tensor,
    padded_in: int,
    subspace_dim: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Gemma post-norm + residual + optional layer_scalar + next RMSNorm + FWHT + INT8 quant."""
    if _use_direct_ext():
        return get_cuda_ext().loom_cuda_gemma_postnorm_res_rmsnorm_fwht_i8(
            sub_out,
            residual,
            post_w,
            float(post_eps),
            float(post_off),
            layer_scalar,
            pre_w,
            float(pre_eps),
            float(pre_off),
            signs_in,
            int(padded_in),
            int(subspace_dim),
        )
    return torch.ops.loom.gemma_postnorm_res_rmsnorm_fwht_i8(
        sub_out,
        residual,
        post_w,
        float(post_eps),
        float(post_off),
        layer_scalar,
        pre_w,
        float(pre_eps),
        float(pre_off),
        signs_in,
        int(padded_in),
        int(subspace_dim),
    )


def r4_pack_range(
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    start_pos: int,
    k_bits: int = 4,
    v_bits: int = 4,
) -> None:
    """Batch prefill FWHT + R4KV (4b/2b) K/V packer."""
    ext = get_cuda_ext()
    ext.loom_cuda_r4_pack_range(
        k_in, v_in, k_packed, k_scales, v_packed, v_scales,
        int(start_pos), int(k_bits), int(v_bits),
    )


def r4_unpack_range(
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    start_pos: int,
    end_pos: int,
    k_bits: int = 4,
    v_bits: int = 4,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batch FWHT-inverse + R4KV (4b/2b) K/V range unpacker -> (k_out, v_out)."""
    ext = get_cuda_ext()
    code = dtype_to_code(torch.bfloat16 if out_dtype is None else out_dtype)
    k_out, v_out = ext.loom_cuda_r4_unpack_range(
        k_packed,
        k_scales,
        v_packed,
        v_scales,
        int(start_pos),
        int(end_pos),
        int(k_bits),
        int(v_bits),
        int(code),
    )
    return k_out, v_out


def r4kv_decode_attn(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_scales: torch.Tensor,
    v_packed: torch.Tensor,
    v_scales: torch.Tensor,
    seq_len: torch.Tensor | int,
    k_bits: int,
    v_bits: int,
    attn_scale: float,
    q_is_rotated: bool = True,
    partial_out: torch.Tensor | None = None,
    partial_m: torch.Tensor | None = None,
    partial_l: torch.Tensor | None = None,
    seq_len_hint: int = -1,
    max_splits: int = 32,
    o_signs: torch.Tensor | None = None,
    out_i8: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    skip_o_fwht: bool = False,
) -> torch.Tensor:
    """High-bandwidth FWHT-rotated R4KV (4b/2b) split-KV decode attention."""
    if isinstance(seq_len, torch.Tensor):
        seq_t = seq_len
    else:
        seq_t = torch.tensor([int(seq_len)], dtype=torch.int64, device=q_in.device)
    if _use_direct_ext() or o_signs is not None or attn_gate is not None or skip_o_fwht:
        ext = get_cuda_ext()
        return ext.loom_cuda_r4kv_decode_attn(
            q_in, k_packed, k_scales, v_packed, v_scales, seq_t,
            int(k_bits), int(v_bits), float(attn_scale), bool(q_is_rotated),
            partial_out, partial_m, partial_l, int(seq_len_hint), int(max_splits),
            o_signs, out_i8, out_sc, attn_gate, bool(skip_o_fwht),
        )
    return torch.ops.loom.r4kv_decode_attn(
        q_in, k_packed, k_scales, v_packed, v_scales, seq_t,
        int(k_bits), int(v_bits), float(attn_scale), bool(q_is_rotated),
        partial_out, partial_m, partial_l, int(seq_len_hint), int(max_splits),
    )


def qk_norm_rope_e8_pack(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    q_norm_w: torch.Tensor | None,
    k_norm_w: torch.Tensor | None,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    pos_t: torch.Tensor,
    quats_k: torch.Tensor,
    quats_v: torch.Tensor,
    betas_k: torch.Tensor,
    betas_v: torch.Tensor,
    k_packed: torch.Tensor,
    k_rms: torch.Tensor,
    v_packed: torch.Tensor,
    v_rms: torch.Tensor,
    q_k: int,
    bpb_k: int,
    q_v: int,
    bpb_v: int,
    norm_eps: float = 1e-6,
    weight_offset: float = 0.0,
    rotate_q: bool = True,
    q4_lut: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-launch fused QK-RMSNorm + RoPE + FWHT+SO(4) + E8 K/V pack on CUDA."""
    return torch.ops.loom.qk_norm_rope_e8_pack(
        q_in,
        k_in,
        v_in,
        q_norm_w,
        k_norm_w,
        cos_cache,
        sin_cache,
        pos_t,
        quats_k,
        quats_v,
        betas_k,
        betas_v,
        k_packed,
        k_rms,
        v_packed,
        v_rms,
        int(q_k),
        int(bpb_k),
        int(q_v),
        int(bpb_v),
        float(norm_eps),
        float(weight_offset),
        bool(rotate_q),
        q4_lut,
    )


def kvarn_decode_attn(
    q_in: torch.Tensor,
    k_packed: torch.Tensor,
    k_s_abs: torch.Tensor,
    k_z_abs: torch.Tensor,
    k_s2: torch.Tensor,
    v_packed: torch.Tensor,
    v_s_abs: torch.Tensor,
    v_z_abs: torch.Tensor,
    v_s2: torch.Tensor,
    seq_len: torch.Tensor | int,
    k_bits: int,
    v_bits: int,
    tile_size: int,
    max_seq_len: int,
    attn_scale: float,
    k_sink: torch.Tensor | None = None,
    v_sink: torch.Tensor | None = None,
    k_tail: torch.Tensor | None = None,
    v_tail: torch.Tensor | None = None,
    bypass_quant: bool = False,
    pos_tensor: torch.Tensor | None = None,
    partial_out: torch.Tensor | None = None,
    partial_m: torch.Tensor | None = None,
    partial_l: torch.Tensor | None = None,
    seq_len_hint: int = -1,
    max_splits: int = 32,
) -> torch.Tensor:
    """Split-KV GQA KVarN (K4/V2, K4/V4, K2/V2) + FP16 sink/tail decode attention on CUDA."""
    if isinstance(seq_len, torch.Tensor):
        seq_t = seq_len
    else:
        seq_t = torch.tensor([int(seq_len)], dtype=torch.int64, device=q_in.device)
    return torch.ops.loom.kvarn_decode_attn(
        q_in,
        k_packed,
        k_s_abs,
        k_z_abs,
        k_s2,
        v_packed,
        v_s_abs,
        v_z_abs,
        v_s2,
        k_sink,
        v_sink,
        k_tail,
        v_tail,
        seq_t,
        int(k_bits),
        int(v_bits),
        int(tile_size),
        int(max_seq_len),
        float(attn_scale),
        bool(bypass_quant),
        pos_tensor,
        partial_out,
        partial_m,
        partial_l,
        int(seq_len_hint),
        int(max_splits),
    )


# Direct C++-name aliases for callers matching kernel names verbatim
# ---------------------------------------------------------------------------
# Speed-of-Light v3 custom ops (trellis_gemv_v3, tc_v3, nf12_gemv, bhsd_to_fwht)
# ---------------------------------------------------------------------------


@torch.library.custom_op("loom::trellis_gemv_v3", mutates_args=())
def _op_trellis_gemv_v3(
    x_rot: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int,
    out_dtype_code: int,
    residual: torch.Tensor | None = None,
    poly_alu: bool = False,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.loom_cuda_trellis_gemv_v3(
        x_rot,
        packed,
        tile_scales if tile_scales.dtype == torch.float32 else tile_scales.float(),
        lut_f32,
        int(out_features),
        int(padded_in),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(subspace_dim),
        int(out_dtype_code),
        residual,
        bool(poly_alu),
    )


@_op_trellis_gemv_v3.register_fake
def _fake_trellis_gemv_v3(
    x_rot: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int,
    out_dtype_code: int,
    residual: torch.Tensor | None = None,
    poly_alu: bool = False,
) -> torch.Tensor:
    del packed, tile_scales, lut_f32, padded_in, bits, trellis_depth, a0, a1, subspace_dim, residual, poly_alu
    out_shape = (*x_rot.shape[:-1], int(out_features))
    return torch.empty(out_shape, dtype=code_to_dtype(out_dtype_code), device=x_rot.device)


@torch.library.custom_op("loom::trellis_gemv_v3_i8", mutates_args=())
def _op_trellis_gemv_v3_i8(
    x_rot: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int,
    out_dtype_code: int,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.loom_cuda_trellis_gemv_v3_i8(
        x_rot,
        packed,
        tile_scales,
        lut_f32,
        int(out_features),
        int(padded_in),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(subspace_dim),
        int(out_dtype_code),
        residual,
    )


@_op_trellis_gemv_v3_i8.register_fake
def _fake_trellis_gemv_v3_i8(
    x_rot: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int,
    out_dtype_code: int,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    del packed, tile_scales, lut_f32, padded_in, bits, trellis_depth, a0, a1, subspace_dim, residual
    out_shape = (*x_rot.shape[:-1], int(out_features))
    return torch.empty(out_shape, dtype=code_to_dtype(out_dtype_code), device=x_rot.device)


@torch.library.custom_op("loom::trellis_gemv_tc_v3", mutates_args=())
def _op_trellis_gemv_tc_v3(
    x_rot: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int,
    out_dtype_code: int,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.loom_cuda_trellis_gemv_tc_v3(
        x_rot,
        packed,
        tile_scales if tile_scales.dtype == torch.float32 else tile_scales.float(),
        lut_f32,
        int(out_features),
        int(padded_in),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(subspace_dim),
        int(out_dtype_code),
        residual,
    )


@_op_trellis_gemv_tc_v3.register_fake
def _fake_trellis_gemv_tc_v3(
    x_rot: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int,
    out_dtype_code: int,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    del packed, tile_scales, lut_f32, padded_in, bits, trellis_depth, a0, a1, subspace_dim, residual
    out_shape = (*x_rot.shape[:-1], int(out_features))
    return torch.empty(out_shape, dtype=code_to_dtype(out_dtype_code), device=x_rot.device)


@torch.library.custom_op("loom::nf12_gemv", mutates_args=())
def _op_nf12_gemv(
    x: torch.Tensor,
    low_bytes: torch.Tensor,
    meta: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
    out_features: int,
    in_features: int,
    bias: torch.Tensor | None = None,
    out_dtype_code: int = 2,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.loom_cuda_nf12_gemv(
        x,
        low_bytes,
        meta,
        escapes,
        int(exp_base),
        int(out_features),
        int(in_features),
        bias,
        int(out_dtype_code),
    )


@_op_nf12_gemv.register_fake
def _fake_nf12_gemv(
    x: torch.Tensor,
    low_bytes: torch.Tensor,
    meta: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
    out_features: int,
    in_features: int,
    bias: torch.Tensor | None = None,
    out_dtype_code: int = 2,
) -> torch.Tensor:
    del low_bytes, meta, escapes, exp_base, in_features, bias
    out_shape = (*x.shape[:-1], int(out_features))
    return torch.empty(out_shape, dtype=code_to_dtype(out_dtype_code), device=x.device)


@torch.library.custom_op("loom::bhsd_to_fwht", mutates_args=())
def _op_bhsd_to_fwht(
    attn_bhsd: torch.Tensor,
    signs_in: torch.Tensor,
    padded_in: int,
    subspace_dim: int,
) -> torch.Tensor:
    ext = get_cuda_ext()
    return ext.loom_cuda_bhsd_to_fwht(
        attn_bhsd,
        signs_in,
        int(padded_in),
        int(subspace_dim),
    )


@_op_bhsd_to_fwht.register_fake
def _fake_bhsd_to_fwht(
    attn_bhsd: torch.Tensor,
    signs_in: torch.Tensor,
    padded_in: int,
    subspace_dim: int,
) -> torch.Tensor:
    del signs_in, subspace_dim
    b_sz, _h, m_tok, _d = attn_bhsd.shape
    return torch.empty((b_sz, m_tok, int(padded_in)), dtype=torch.float32, device=attn_bhsd.device)


def trellis_gemv_v3(
    x_rot: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int = 128,
    out_dtype: torch.dtype | None = None,
    residual: torch.Tensor | None = None,
    poly_alu: bool = False,
) -> torch.Tensor:
    """Zero-weight-SMEM direct-load + precomputed/pure-ALU CPTC trellis GEMV v3 on CUDA."""
    orig_shape = x_rot.shape
    x_2d = x_rot if x_rot.ndim == 2 else x_rot.reshape(-1, padded_in)
    res_2d = None
    if residual is not None:
        res_2d = residual if residual.ndim == 2 else residual.reshape(-1, out_features)
    code = dtype_to_code(torch.float32 if out_dtype is None else out_dtype)
    y_2d = torch.ops.loom.trellis_gemv_v3(
        x_2d,
        packed,
        tile_scales,
        lut_f32,
        int(out_features),
        int(padded_in),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(subspace_dim),
        int(code),
        res_2d,
        bool(poly_alu),
    )
    if len(orig_shape) == 2:
        return y_2d
    return y_2d.reshape(*orig_shape[:-1], out_features)


def trellis_gemv_v3_i8(
    x_rot: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int = 128,
    out_dtype: torch.dtype | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """DP4A INT8 pair-LUT trellis GEMV v3.5 on CUDA (M=1, K=2..4, L<=10)."""
    orig_shape = x_rot.shape
    x_2d = x_rot if x_rot.ndim == 2 else x_rot.reshape(-1, padded_in)
    res_2d = None
    if residual is not None:
        res_2d = residual if residual.ndim == 2 else residual.reshape(-1, out_features)
    code = dtype_to_code(torch.float32 if out_dtype is None else out_dtype)
    y_2d = torch.ops.loom.trellis_gemv_v3_i8(
        x_2d,
        packed,
        tile_scales,
        lut_f32,
        int(out_features),
        int(padded_in),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(subspace_dim),
        int(code),
        res_2d,
    )
    if len(orig_shape) == 2:
        return y_2d
    return y_2d.reshape(*orig_shape[:-1], out_features)


def trellis_gemv_tc_v3(
    x_rot: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int = 128,
    out_dtype: torch.dtype | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Precomputed BF16 state_lut swap-AB m16n8k16 Tensor-Core trellis GEMV v3 on CUDA."""
    orig_shape = x_rot.shape
    x_2d = x_rot if x_rot.ndim == 2 else x_rot.reshape(-1, padded_in)
    res_2d = None
    if residual is not None:
        res_2d = residual if residual.ndim == 2 else residual.reshape(-1, out_features)
    code = dtype_to_code(torch.float32 if out_dtype is None else out_dtype)
    y_2d = torch.ops.loom.trellis_gemv_tc_v3(
        x_2d,
        packed,
        tile_scales,
        lut_f32,
        int(out_features),
        int(padded_in),
        int(bits),
        int(trellis_depth),
        int(a0),
        int(a1),
        int(subspace_dim),
        int(code),
        res_2d,
    )
    if len(orig_shape) == 2:
        return y_2d
    return y_2d.reshape(*orig_shape[:-1], out_features)


def nf12_gemv(
    x: torch.Tensor,
    low_bytes: torch.Tensor,
    meta: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
    out_features: int,
    in_features: int,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Fused lossless 12-bit BF16 NF12 GEMV (M=1..16) on CUDA."""
    orig_shape = x.shape
    x_2d = x if x.ndim == 2 else x.reshape(-1, int(in_features))
    code = dtype_to_code(x.dtype if out_dtype is None else out_dtype)
    y_2d = torch.ops.loom.nf12_gemv(
        x_2d,
        low_bytes,
        meta,
        escapes,
        int(exp_base),
        int(out_features),
        int(in_features),
        bias,
        int(code),
    )
    if len(orig_shape) == 2:
        return y_2d
    return y_2d.reshape(*orig_shape[:-1], int(out_features))


def bhsd_to_fwht(
    attn_bhsd: torch.Tensor,
    signs_in: torch.Tensor,
    padded_in: int,
    subspace_dim: int = 128,
) -> torch.Tensor:
    """Fused [B, H, M, D] -> [B, M, padded_in] transpose + pad + signs_in + FWHT on CUDA."""
    return torch.ops.loom.bhsd_to_fwht(
        attn_bhsd,
        signs_in,
        int(padded_in),
        int(subspace_dim),
    )


def bhsd_to_fwht_i8(
    attn_bhsd: torch.Tensor,
    signs_in: torch.Tensor,
    padded_in: int,
    subspace_dim: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused [B, H, M, D] -> (int8[B, M, padded_in], fp32[B, M, n_groups]) FWHT + INT8 quant."""
    ext = get_cuda_ext()
    return ext.loom_cuda_bhsd_to_fwht_i8(
        attn_bhsd, signs_in, int(padded_in), int(subspace_dim),
    )


def residual_rmsnorm_fwht_i8(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor,
    signs_in: torch.Tensor,
    *,
    eps: float = 1e-6,
    padded_in: int | None = None,
    subspace_dim: int = 128,
    weight_offset: float = 0.0,
    normed_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused residual add + RMSNorm + signed FWHT + INT8 quant -> (x_i8, x_sc, updated_res)."""
    ext = get_cuda_ext()
    pad_in = int(signs_in.shape[-1]) if padded_in is None else int(padded_in)
    res_t = residual if residual is not None else torch.empty(0, dtype=x.dtype, device=x.device)
    return ext.loom_cuda_residual_rmsnorm_fwht_i8(
        x, res_t, norm_weight, signs_in, float(eps), pad_in, int(subspace_dim), float(weight_offset),
        normed_out,
    )


def swiglu_packed_fwht_i8(
    gate_up: torch.Tensor,
    signs_in: torch.Tensor,
    *,
    padded_in: int | None = None,
    subspace_dim: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused packed gate_up SwiGLU + signed FWHT + INT8 quant -> (x_i8, x_sc)."""
    ext = get_cuda_ext()
    pad_in = int(signs_in.shape[-1]) if padded_in is None else int(padded_in)
    return ext.loom_cuda_swiglu_packed_fwht_i8(
        gate_up, signs_in, pad_in, int(subspace_dim),
    )


def geglu_packed_fwht_i8(
    gate_up: torch.Tensor,
    signs_in: torch.Tensor,
    *,
    padded_in: int | None = None,
    subspace_dim: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused packed gate_up GeGLU (tanh) + signed FWHT + INT8 quant -> (x_i8, x_sc)."""
    ext = get_cuda_ext()
    pad_in = int(signs_in.shape[-1]) if padded_in is None else int(padded_in)
    return ext.loom_cuda_geglu_packed_fwht_i8(
        gate_up, signs_in, pad_in, int(subspace_dim),
    )


def trellis_gemv_v3_i8_preq(
    x_i8: torch.Tensor,
    x_scales: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int = 128,
    out_dtype: torch.dtype | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """DP4A INT8 pair-LUT trellis GEMV directly from pre-quantized (x_i8, x_scales)."""
    ext = get_cuda_ext()
    orig_shape = x_i8.shape
    xi_1d = x_i8.reshape(-1)
    xs_1d = x_scales.reshape(-1)
    res_2d = None
    if residual is not None:
        res_2d = residual if residual.ndim == 2 else residual.reshape(-1, out_features)
    code = dtype_to_code(torch.float32 if out_dtype is None else out_dtype)
    y_2d = ext.loom_cuda_trellis_gemv_v3_i8_preq(
        xi_1d, xs_1d, packed, tile_scales, lut_f32,
        int(out_features), int(padded_in), int(bits), int(trellis_depth),
        int(a0), int(a1), int(subspace_dim), int(code), res_2d,
    )
    if len(orig_shape) <= 2:
        return y_2d
    return y_2d.reshape(*orig_shape[:-1], out_features)


def cptc_encode_tiles(
    tiles: torch.Tensor,
    state_vals: torch.Tensor,
    bits: int,
    trellis_depth: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Native CUDA 2-pass exact tail-biting Viterbi CPTC tile encoder."""
    ext = get_cuda_ext()
    return ext.loom_cuda_cptc_encode_tiles(
        tiles, state_vals, int(bits), int(trellis_depth),
    )


def cptc_decode_tiles(
    packed: torch.Tensor,
    scales: torch.Tensor,
    state_vals: torch.Tensor,
    bits: int,
    trellis_depth: int,
) -> torch.Tensor:
    """Native CUDA sliding-window CPTC tail-biting tile decoder."""
    ext = get_cuda_ext()
    return ext.loom_cuda_cptc_decode_tiles(
        packed, scales, state_vals, int(bits), int(trellis_depth),
    )


loom_cuda_signed_fwht = signed_fwht
loom_cuda_trellis_gemv = trellis_gemv
loom_cuda_trellis_gemv_v2 = trellis_gemv_v2
loom_cuda_trellis_gemv_tc = trellis_gemv_tc
loom_cuda_trellis_gemv_v3 = trellis_gemv_v3
loom_cuda_trellis_gemv_tc_v3 = trellis_gemv_tc_v3
loom_cuda_nf12_gemv = nf12_gemv
loom_cuda_bhsd_to_fwht = bhsd_to_fwht
loom_cuda_bhsd_to_fwht_i8 = bhsd_to_fwht_i8
loom_cuda_residual_rmsnorm_fwht = residual_rmsnorm_fwht
loom_cuda_residual_rmsnorm_fwht_i8 = residual_rmsnorm_fwht_i8
loom_cuda_residual_rmsnorm_fwht_multi = residual_rmsnorm_fwht_multi
loom_cuda_swiglu_fwht = swiglu_fwht
loom_cuda_swiglu_packed_fwht = swiglu_packed_fwht
loom_cuda_swiglu_packed_fwht_i8 = swiglu_packed_fwht_i8
loom_cuda_geglu_packed_fwht_i8 = geglu_packed_fwht_i8
loom_cuda_trellis_gemv_v3_i8_preq = trellis_gemv_v3_i8_preq
loom_cuda_e8_decode_attn = e8_decode_attn
loom_cuda_e8_decode_attn_v2 = e8_decode_attn_v2
loom_cuda_e8_decode_attn_v3 = e8_decode_attn_v3
loom_cuda_e8_pack_token = e8_pack_token
loom_cuda_e8_rotate = e8_rotate
loom_cuda_rmsnorm_fwht = rmsnorm_fwht
loom_cuda_qk_norm_rope_e8_pack = qk_norm_rope_e8_pack
loom_cuda_kvarn_decode_attn = kvarn_decode_attn
loom_cuda_conv1d_gdn_decode_step_fwht_i8 = conv1d_gdn_decode_step_fwht_i8
loom_cuda_bf16_skinny_gemv = bf16_skinny_gemv
loom_cuda_step_advance = step_advance
loom_cuda_gdn_prefill_chunk = gdn_prefill_chunk
loom_cuda_r4_unpack_range = r4_unpack_range
loom_cuda_cptc_encode_tiles = cptc_encode_tiles
loom_cuda_cptc_decode_tiles = cptc_decode_tiles


# ---------------------------------------------------------------------------
# Pure-Python static CUDA source syntax & invariant checker
# ---------------------------------------------------------------------------


def _strip_cpp_comments_and_strings(src: str) -> str:
    """Strip C/C++ comments and string/char literals while preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if (i + 1) < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        elif ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n and src[i] != quote:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                else:
                    i += 1
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def verify_cuda_source_syntax(path: Path | None = None) -> dict[str, Any]:
    """Validate CUDA C++ source file presence, ASCII cleanliness, delimiter balance, and symbols."""
    src_path = _CSRC_PATH if path is None else Path(path)
    if not src_path.is_file():
        raise FileNotFoundError(f"CUDA kernel source not found: {src_path}")

    raw = src_path.read_bytes()
    non_ascii = [(idx, b) for idx, b in enumerate(raw) if b >= 128]
    if non_ascii:
        raise ValueError(
            f"non-ASCII byte {non_ascii[0][1]} at offset {non_ascii[0][0]} in {src_path}"
        )

    text = raw.decode("ascii")
    stripped = _strip_cpp_comments_and_strings(text)

    pairs = {"{": "}", "(": ")", "[": "]"}
    closing = set(pairs.values())
    stack: list[tuple[str, int]] = []
    line_no = 1
    for ch in stripped:
        if ch == "\n":
            line_no += 1
        elif ch in pairs:
            stack.append((pairs[ch], line_no))
        elif ch in closing:
            if not stack or stack[-1][0] != ch:
                raise SyntaxError(
                    f"unbalanced delimiter {ch!r} at line {line_no} in {src_path}"
                )
            stack.pop()
    if stack:
        exp_ch, start_line = stack[-1]
        raise SyntaxError(
            f"unclosed delimiter expecting {exp_ch!r} opened at line {start_line} in {src_path}"
        )

    required_symbols = (
        "loom_cuda_signed_fwht",
        "loom_cuda_trellis_gemv",
        "loom_cuda_e8_decode_attn",
        "loom_cuda_e8_pack_token",
        "loom_cuda_e8_rotate",
        "loom_cuda_rmsnorm_fwht",
        "PYBIND11_MODULE(TORCH_EXTENSION_NAME",
        "getCurrentCUDAStream",
        "__shfl_sync",
        "__shfl_xor_sync",
        "__shfl_down_sync",
        "__launch_bounds__",
        "rintf(",
    )
    missing = [sym for sym in required_symbols if sym not in text]
    if missing:
        raise ValueError(f"missing required CUDA source symbols: {missing}")

    if "roundf(" in stripped:
        raise ValueError("found roundf() in CUDA source; use rintf() for round-half-to-even")

    return {
        "path": str(src_path),
        "bytes": len(raw),
        "lines": text.count("\n") + 1,
        "ascii_only": True,
        "balanced_delimiters": True,
        "symbols_present": list(required_symbols),
    }
