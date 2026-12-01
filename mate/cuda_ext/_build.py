"""JIT build, toolchain discovery, and CUDA source verification for mate.cuda_ext.

Provides lazy JIT compilation of ``mate/csrc/mate_cuda_kernels.cu`` and its
companion translation units via ``torch.utils.cpp_extension.load`` (cached
under ``~/.cache/mate_cuda_ext``).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch

_PKG_DIR = Path(__file__).resolve().parent.parent
_CSRC_PATH = _PKG_DIR / "csrc" / "mate_cuda_kernels.cu"
_DEFAULT_CACHE_DIR = Path.home() / ".cache" / "mate_cuda_ext"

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
    return os.environ.get("MATE_DISABLE_CUDA_EXT", "").strip() == "1"


def _use_direct_ext() -> bool:
    """Return True when safe to invoke the pybind11 extension directly."""
    if hasattr(torch, "compiler"):
        return not torch.compiler.is_compiling()
    return True


_EXT_FILENAME = "mate_cuda_ext_native.pyd" if os.name == "nt" else "mate_cuda_ext_native.so"


def _find_nvcc() -> str | None:
    """Locate the nvcc compiler binary if a CUDA toolkit is installed."""
    nvcc_name = "nvcc.exe" if os.name == "nt" else "nvcc"
    direct = shutil.which(nvcc_name)
    if direct:
        return direct
    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        base = os.environ.get(env_key)
        if base:
            cand = Path(base) / "bin" / nvcc_name
            if cand.is_file():
                return str(cand)
    try:
        from torch.utils import cpp_extension

        cuda_home = cpp_extension.CUDA_HOME
        if cuda_home:
            cand = Path(cuda_home) / "bin" / nvcc_name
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


def _bundled_prebuilt_candidates() -> tuple[Path, ...]:
    here = Path(__file__).resolve().parent
    return (
        here / _EXT_FILENAME,
        _PKG_DIR / _EXT_FILENAME,
    )


def _expected_cache_build_dir(fp: dict[str, str]) -> Path:
    base = Path(os.environ.get("MATE_CUDA_EXT_CACHE", str(_DEFAULT_CACHE_DIR)))
    return base / f"mate_cuda_t{fp['torch']}_cu{fp['cuda']}_{fp['arch']}_{fp['flags_hash']}"


def _has_prebuilt_so() -> bool:
    """Return True when a prebuilt native CUDA extension .so is present on disk."""
    if os.environ.get("MATE_CUDA_FORCE_REBUILD", "").strip() == "1":
        return False

    env_so = os.environ.get("MATE_CUDA_EXT_PREBUILT", "").strip()
    if env_so:
        try:
            if Path(env_so).is_file():
                return True
        except OSError:
            pass

    for cand in _bundled_prebuilt_candidates():
        try:
            if cand.is_file():
                return True
        except OSError:
            pass

    try:
        fp = _cuda_build_fingerprint()
        build_dir = _expected_cache_build_dir(fp)
        cached_so = build_dir / _EXT_FILENAME
        cached_meta = build_dir / "mate_cuda_meta.json"
        if cached_so.is_file() and _meta_matches(cached_meta, fp):
            return True
    except Exception:
        pass
    return False


def is_available() -> bool:
    """Return True when CUDA device and either a prebuilt .so or nvcc toolchain are ready."""
    global _IS_AVAILABLE_CACHE
    if _is_disabled_by_env():
        return False
    if _EXT_BUILD_FAILED:
        return False
    if _EXT_MOD is not None:
        return True
    if _IS_AVAILABLE_CACHE is not None:
        return _IS_AVAILABLE_CACHE
    if not bool(torch.cuda.is_available()) or getattr(torch.version, "hip", None) is not None:
        _IS_AVAILABLE_CACHE = False
        return False
    avail = _has_prebuilt_so() or (_CSRC_PATH.is_file() and _find_nvcc() is not None)
    _IS_AVAILABLE_CACHE = avail
    return avail


def _parse_arch_list_sm120_targets() -> tuple[bool, list[str]]:
    """Inspect TORCH_CUDA_ARCH_LIST for explicit sm_120/sm_121 architecture entries."""
    raw = os.environ.get("TORCH_CUDA_ARCH_LIST", "").strip()
    if not raw:
        return False, []
    targets: list[str] = []
    for token in raw.replace(",", " ").replace(";", " ").split():
        cleaned = token.strip()
        if cleaned.endswith("+PTX"):
            cleaned = cleaned[:-4]
        if cleaned.endswith("a"):
            cleaned = cleaned[:-1]
        if cleaned == "12.0" and "120" not in targets:
            targets.append("120")
        elif cleaned == "12.1" and "121" not in targets:
            targets.append("121")
    return True, targets


def _extra_cuda_cflags() -> list[str]:
    """Build nvcc flags, adding compute_120a/121a gencode only when targeting sm_120/121."""
    flags = ["-O3", "--expt-relaxed-constexpr", "--threads", "0"]
    if os.name == "nt":
        flags.extend(["-Xcompiler", "/MP"])
    arch_env_set, sm120_targets = _parse_arch_list_sm120_targets()
    if not arch_env_set and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        if (major, minor) == (12, 0):
            sm120_targets = ["120"]
        elif (major, minor) == (12, 1):
            sm120_targets = ["121"]
    if sm120_targets:
        for sm in sm120_targets:
            flags.extend(["-gencode", f"arch=compute_{sm}a,code=sm_{sm}a"])
        flags.append("-DMATE_ARCH_SM120A=1")
    return flags


_CUDA_TRACKED_FILES: tuple[str, ...] = (
    "mate_cuda_kernels.cu",
    "mate_gemv_v2.cuh",
    "mate_gemv_v3.cuh",
    "mate_gemv_v3.cu",
    "mate_t2tc.cu",
    "mate_kv_v2.cuh",
    "mate_e8_v3.cuh",
    "mate_e8_v3.cu",
    "mate_gdn.cuh",
    "mate_gdn.cu",
    "mate_r4kv.cuh",
    "mate_r4kv.cu",
    "mate_moe_gemv.cuh",
    "mate_moe_gemv.cu",
    "mate_screened_head.cuh",
    "mate_screened_head.cu",
    "mate_hyper_res.cuh",
    "mate_hyper_res.cu",
    "mate_sparse_r4kv.cuh",
    "mate_sparse_r4kv.cu",
    "mate_doorbell_moe.cuh",
    "mate_doorbell_moe.cu",
    "mate_nvfp4_moe.cuh",
    "mate_nvfp4_moe.cu",
    "mate_spec_gpu.cuh",
    "mate_spec_gpu.cu",
    "mate_inkling_engine.cuh",
    "mate_inkling_engine.cu",
    "mate_offload_async.cuh",
    "mate_offload_async.cu",
)


def _cuda_build_fingerprint(cuda_flags: list[str] | None = None) -> dict[str, str]:
    flags = _extra_cuda_cflags() if cuda_flags is None else list(cuda_flags)
    src_hasher = hashlib.sha256()
    csrc_dir = _CSRC_PATH.parent
    for fname in _CUDA_TRACKED_FILES:
        p = csrc_dir / fname
        if p.is_file():
            src_hasher.update(fname.encode("ascii"))
            src_hasher.update(p.read_bytes().replace(b"\r\n", b"\n"))
    flags_str = " ".join(flags)
    src_hasher.update(flags_str.encode("ascii"))
    flags_hash = hashlib.sha256(flags_str.encode("ascii")).hexdigest()[:8]
    cuda_ver = str(torch.version.cuda or "nocuda").replace(".", "_")
    torch_ver = str(torch.__version__).split("+")[0].replace(".", "_")
    arch_tag = "auto"
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        suffix = "a" if "-DMATE_ARCH_SM120A=1" in flags else ""
        arch_tag = f"sm{major}{minor}{suffix}"
    return {
        "src_hash": src_hasher.hexdigest()[:16],
        "flags_hash": flags_hash,
        "torch": torch_ver,
        "cuda": cuda_ver,
        "arch": arch_tag,
    }


def _default_max_jobs() -> int:
    cpus = os.cpu_count() or 4
    mem_gb: float | None = None
    if os.name == "nt":
        try:
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if (
                ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
                and status.ullTotalPhys > 0
            ):
                mem_gb = status.ullTotalPhys / (1024.0 * 1024.0 * 1024.0)
        except (AttributeError, OSError, ValueError):
            mem_gb = None
    else:
        try:
            with open("/proc/meminfo", encoding="ascii") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        mem_gb = kb / (1024.0 * 1024.0)
                        break
        except OSError:
            mem_gb = None

    if mem_gb is not None:
        # Reserve ~2.5 GB per parallel nvcc process to avoid OOM on large .cu units.
        mem_cap = max(2, int(mem_gb // 2.5))
    else:
        mem_cap = min(4, cpus)
    return max(2, min(16, cpus, mem_cap))


def _cache_build_dir() -> Path:
    fp = _cuda_build_fingerprint()
    base = Path(os.environ.get("MATE_CUDA_EXT_CACHE", str(_DEFAULT_CACHE_DIR)))
    # Keep a stable per-(torch, cuda, arch, flags) build dir so ninja reuses unchanged .o files.
    build_dir = base / f"mate_cuda_t{fp['torch']}_cu{fp['cuda']}_{fp['arch']}_{fp['flags_hash']}"
    build_dir.mkdir(parents=True, exist_ok=True)
    return build_dir


def _load_so_module(so_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("mate_cuda_ext_native", str(so_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"could not create import spec for {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _meta_matches(meta_path: Path, fp: dict[str, str]) -> bool:
    if not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return all(meta.get(k) == fp[k] for k in ("src_hash", "flags_hash", "torch", "cuda", "arch"))


def _try_load_prebuilt(build_dir: Path, fp: dict[str, str]) -> Any | None:
    if os.environ.get("MATE_CUDA_FORCE_REBUILD", "").strip() == "1":
        return None

    env_so = os.environ.get("MATE_CUDA_EXT_PREBUILT", "").strip()
    if env_so:
        so_path = Path(env_so)
        if so_path.is_file():
            meta_cand = so_path.with_suffix(".meta.json")
            if not meta_cand.is_file():
                meta_cand = so_path.parent / "mate_cuda_meta.json"
            strict = os.environ.get("MATE_CUDA_EXT_PREBUILT_STRICT", "1").strip() != "0"
            if (not strict) or _meta_matches(meta_cand, fp):
                try:
                    return _load_so_module(so_path)
                except Exception:
                    pass

    for cand in _bundled_prebuilt_candidates():
        if cand.is_file():
            meta_cand = cand.with_suffix(".meta.json")
            if not meta_cand.is_file():
                meta_cand = cand.parent / "mate_cuda_meta.json"
            strict = os.environ.get("MATE_CUDA_EXT_PREBUILT_STRICT", "1").strip() != "0"
            if (not strict) or (not meta_cand.is_file()) or _meta_matches(meta_cand, fp):
                try:
                    return _load_so_module(cand)
                except Exception:
                    pass

    cached_so = build_dir / _EXT_FILENAME
    cached_meta = build_dir / "mate_cuda_meta.json"
    if cached_so.is_file() and _meta_matches(cached_meta, fp):
        try:
            return _load_so_module(cached_so)
        except Exception:
            return None
    return None


def get_cuda_ext() -> Any:
    """Lazily JIT-compile and return the native mate CUDA extension module."""
    global _EXT_MOD, _EXT_BUILD_FAILED, _LAST_ERROR
    if _is_disabled_by_env():
        raise RuntimeError("mate CUDA extension disabled via MATE_DISABLE_CUDA_EXT=1")
    if _EXT_MOD is not None:
        return _EXT_MOD
    if not is_available():
        raise RuntimeError(
            "mate CUDA extension unavailable (requires CUDA GPU and either a prebuilt .so or nvcc)"
        )

    cuda_flags = _extra_cuda_cflags()
    fp = _cuda_build_fingerprint(cuda_flags)
    build_dir = _cache_build_dir()

    prebuilt = _try_load_prebuilt(build_dir, fp)
    if prebuilt is not None:
        _EXT_MOD = prebuilt
        return _EXT_MOD

    if not _CSRC_PATH.is_file() or _find_nvcc() is None:
        exc = RuntimeError(
            "mate CUDA extension prebuilt .so failed to load and nvcc/source is unavailable for JIT build"
        )
        _EXT_BUILD_FAILED = True
        _LAST_ERROR = exc
        raise exc

    from torch.utils.cpp_extension import load

    verbose = os.environ.get("MATE_CUDA_EXT_VERBOSE", "").strip() == "1"
    if "MAX_JOBS" not in os.environ:
        env_jobs = os.environ.get("MATE_CUDA_MAX_JOBS", "").strip()
        os.environ["MAX_JOBS"] = env_jobs if env_jobs else str(_default_max_jobs())
    arch_env = os.environ.get("TORCH_CUDA_ARCH_LIST", "").strip()
    if "-DMATE_ARCH_SM120A=1" in cuda_flags:
        if not arch_env or arch_env in ("12.0", "12.0+PTX"):
            os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
    elif not arch_env and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    try:
        print(
            "[mate] Compiling native CUDA kernels (first run only; cached afterward)...",
            file=sys.stderr,
            flush=True,
        )
        _t_jit = time.perf_counter()
        _EXT_MOD = load(
            name="mate_cuda_ext_native",
            sources=[
                str(_CSRC_PATH),
                str(_CSRC_PATH.parent / "mate_gemv_v3.cu"),
                str(_CSRC_PATH.parent / "mate_t2tc.cu"),
                str(_CSRC_PATH.parent / "mate_e8_v3.cu"),
                str(_CSRC_PATH.parent / "mate_gdn.cu"),
                str(_CSRC_PATH.parent / "mate_r4kv.cu"),
                str(_CSRC_PATH.parent / "mate_moe_gemv.cu"),
                str(_CSRC_PATH.parent / "mate_screened_head.cu"),
                str(_CSRC_PATH.parent / "mate_hyper_res.cu"),
                str(_CSRC_PATH.parent / "mate_sparse_r4kv.cu"),
                str(_CSRC_PATH.parent / "mate_doorbell_moe.cu"),
                str(_CSRC_PATH.parent / "mate_nvfp4_moe.cu"),
                str(_CSRC_PATH.parent / "mate_spec_gpu.cu"),
                str(_CSRC_PATH.parent / "mate_inkling_engine.cu"),
                str(_CSRC_PATH.parent / "mate_offload_async.cu"),
            ],
            extra_include_paths=[str(_CSRC_PATH.parent)],
            build_directory=str(build_dir),
            extra_cflags=["/O2"] if os.name == "nt" else ["-O3"],
            extra_cuda_cflags=cuda_flags,
            verbose=verbose,
        )
        print(
            f"[mate] Native CUDA kernels ready in {time.perf_counter() - _t_jit:.1f}s.",
            file=sys.stderr,
            flush=True,
        )
        try:
            (build_dir / "mate_cuda_meta.json").write_text(
                json.dumps(fp, indent=2), encoding="utf-8"
            )
        except OSError:
            pass
    except Exception as exc:
        _EXT_BUILD_FAILED = True
        _LAST_ERROR = exc
        raise
    return _EXT_MOD


# Pure-Python static CUDA source syntax & invariant checker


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
        "mate_cuda_signed_fwht",
        "mate_cuda_trellis_gemv",
        "mate_cuda_e8_decode_attn",
        "mate_cuda_e8_pack_token",
        "mate_cuda_e8_rotate",
        "mate_cuda_rmsnorm_fwht",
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
