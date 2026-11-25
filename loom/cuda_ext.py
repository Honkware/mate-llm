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
    if _is_disabled_by_env():
        return False
    if _EXT_BUILD_FAILED:
        return False
    if not _CSRC_PATH.is_file():
        return False
    if not torch.cuda.is_available() or torch.version.cuda is None:
        return False
    if _find_nvcc() is None:
        return False
    return True


def _cache_build_dir() -> Path:
    src_bytes = _CSRC_PATH.read_bytes()
    src_hash = hashlib.sha256(src_bytes).hexdigest()[:16]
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
            sources=[str(_CSRC_PATH)],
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


# Direct C++-name aliases for callers matching kernel names verbatim
loom_cuda_signed_fwht = signed_fwht
loom_cuda_trellis_gemv = trellis_gemv
loom_cuda_e8_decode_attn = e8_decode_attn
loom_cuda_e8_pack_token = e8_pack_token
loom_cuda_e8_rotate = e8_rotate
loom_cuda_rmsnorm_fwht = rmsnorm_fwht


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
