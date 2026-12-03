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
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

_PKG_DIR = Path(__file__).resolve().parent.parent
_CSRC_PATH = _PKG_DIR / "csrc" / "mate_cuda_kernels.cu"
_FRONTIER_CSRC_PATH = _PKG_DIR / "csrc" / "mate_frontier_module.cu"
_DEFAULT_CACHE_DIR = Path.home() / ".cache" / "mate_cuda_ext"

_EXT_MOD: Any = None
_EXT_BUILD_FAILED = False
_FRONTIER_MOD: Any = None
_FRONTIER_BUILD_FAILED = False
_LAST_ERROR: Exception | None = None
_IS_AVAILABLE_CACHE: bool | None = None
_CORE_LOCK = threading.Lock()
_FRONTIER_LOCK = threading.Lock()

_MISSING = object()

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


def _is_monolithic_by_env() -> bool:
    return os.environ.get("MATE_CUDA_MONOLITHIC", "").strip() == "1"


def _use_direct_ext() -> bool:
    """Return True when safe to invoke the pybind11 extension directly."""
    if hasattr(torch, "compiler"):
        return not torch.compiler.is_compiling()
    return True


_EXT_FILENAME = "mate_cuda_ext_native.pyd" if os.name == "nt" else "mate_cuda_ext_native.so"
_CORE_EXT_FILENAME = "mate_cuda_ext_core.pyd" if os.name == "nt" else "mate_cuda_ext_core.so"
_FRONTIER_EXT_FILENAME = (
    "mate_cuda_ext_frontier.pyd" if os.name == "nt" else "mate_cuda_ext_frontier.so"
)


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


def _has_bundled_module(module_name: str) -> bool:
    """Return True when an AOT-compiled extension submodule is bundled inside the wheel."""
    if os.environ.get("MATE_CUDA_FORCE_REBUILD", "").strip() == "1":
        return False
    try:
        spec = importlib.util.find_spec(module_name)
        if spec is None or not spec.origin:
            return False
        origin = str(spec.origin)
        return origin.endswith((".pyd", ".so")) and Path(origin).is_file()
    except Exception:
        return False


def _try_import_bundled_module(module_name: str) -> Any | None:
    """Import an AOT-compiled extension submodule bundled inside a precompiled wheel."""
    if not _has_bundled_module(module_name):
        return None
    try:
        return importlib.import_module(module_name)
    except Exception:
        return None


def _expected_cache_build_dir(fp: dict[str, str], prefix: str = "mate_cuda") -> Path:
    base = Path(os.environ.get("MATE_CUDA_EXT_CACHE", str(_DEFAULT_CACHE_DIR)))
    return base / f"{prefix}_t{fp['torch']}_cu{fp['cuda']}_{fp['arch']}_{fp['flags_hash']}"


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

    if not _is_monolithic_by_env() and _has_bundled_module("mate.cuda_ext.mate_cuda_ext_core"):
        return True

    for cand in _bundled_prebuilt_candidates():
        try:
            if cand.is_file():
                return True
        except OSError:
            pass

    try:
        if not _is_monolithic_by_env():
            core_fp = _core_build_fingerprint()
            core_dir = _expected_cache_build_dir(core_fp, prefix="mate_cuda_core")
            if (core_dir / _CORE_EXT_FILENAME).is_file() and _meta_matches(
                core_dir / "mate_cuda_meta.json", core_fp
            ):
                return True
        fp = _cuda_build_fingerprint()
        build_dir = _expected_cache_build_dir(fp)
        cached_so = build_dir / _EXT_FILENAME
        cached_meta = build_dir / "mate_cuda_meta.json"
        if cached_so.is_file() and _meta_matches(cached_meta, fp):
            return True
    except Exception:
        pass
    return False


def _probe_prebuilt_core_available() -> bool:
    """Check whether a matching prebuilt core binary exists on GitHub Releases (fast HEAD)."""
    if os.environ.get("MATE_CUDA_EXT_PREBUILT", "").strip():
        return False
    if os.environ.get("MATE_CUDA_FORCE_REBUILD", "").strip() == "1":
        return False
    if os.environ.get("MATE_CUDA_NO_PREBUILT", "").strip() == "1":
        return False
    if os.environ.get("MATE_OFFLINE", "").strip() == "1" or os.environ.get("HF_HUB_OFFLINE", "").strip() == "1":
        return False
    url = _prebuilt_module_url("mate_cuda_ext_core")
    if not url:
        return False
    import urllib.request

    timeout = min(float(os.environ.get("MATE_PREBUILT_TIMEOUT", "20")), 5.0)
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "mate-llm-prebuilt"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return getattr(resp, "status", 200) == 200
    except Exception:
        return False


def is_available() -> bool:
    """Return True when CUDA device and either a prebuilt .so, downloadable prebuilt, or nvcc are ready."""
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
    avail = (
        _has_prebuilt_so()
        or (_CSRC_PATH.is_file() and _find_nvcc() is not None)
        or _probe_prebuilt_core_available()
    )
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


def _parse_arch_list_gencodes() -> tuple[bool, list[str], bool]:
    """Parse TORCH_CUDA_ARCH_LIST into explicit -gencode flags and whether sm_120a/121a is targeted.

    Emitting explicit -gencode flags for EVERY architecture in TORCH_CUDA_ARCH_LIST
    when 12.0/12.1 is present prevents PyTorch's _get_cuda_arch_flags() from silently
    discarding non-120a architectures when it sees any '-gencode arch=...' flag.
    """
    raw = os.environ.get("TORCH_CUDA_ARCH_LIST", "").strip()
    if not raw:
        return False, [], False
    cu_ver = str(torch.version.cuda or "").strip()
    cu_parts = cu_ver.split(".")
    cu_mm = (int(cu_parts[0]), int(cu_parts[1])) if len(cu_parts) >= 2 and cu_parts[0].isdigit() and cu_parts[1].isdigit() else (12, 8)

    gencodes: list[str] = []
    seen: set[str] = set()
    has_sm120a = False

    def _add(spec: str) -> None:
        if spec not in seen:
            seen.add(spec)
            gencodes.extend(["-gencode", spec])

    for token in raw.replace(",", " ").replace(";", " ").split():
        cleaned = token.strip()
        if not cleaned:
            continue
        want_ptx = cleaned.endswith("+PTX")
        if want_ptx:
            cleaned = cleaned[:-4]
        explicit_a = cleaned.endswith("a")
        if explicit_a:
            cleaned = cleaned[:-1]
        parts = cleaned.split(".")
        if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
            continue
        arch_num = f"{parts[0]}{parts[1]}"
        if explicit_a:
            _add(f"arch=compute_{arch_num}a,code=sm_{arch_num}a")
            if arch_num in ("120", "121"):
                has_sm120a = True
        else:
            _add(f"arch=compute_{arch_num},code=sm_{arch_num}")
            if want_ptx:
                _add(f"arch=compute_{arch_num},code=compute_{arch_num}")
            if arch_num in ("120", "121") and cu_mm >= (12, 8):
                _add(f"arch=compute_{arch_num}a,code=sm_{arch_num}a")
                has_sm120a = True
    return True, gencodes, has_sm120a


def _extra_cuda_cflags() -> list[str]:
    """Build nvcc flags, adding compute_120a/121a gencode safely for single- and multi-arch builds."""
    env_threads = os.environ.get("MATE_NVCC_THREADS", "").strip()
    if env_threads.isdigit():
        nvcc_threads = env_threads
    else:
        cpus = os.cpu_count() or 4
        jobs = max(1, _default_max_jobs())
        nvcc_threads = str(max(1, min(4, cpus // jobs)))
    flags = ["-O3", "--expt-relaxed-constexpr", "--threads", nvcc_threads]
    if os.name == "nt" and os.environ.get("MATE_CUDA_NO_MP", "").strip() != "1":
        flags.extend(["-Xcompiler", "/MP"])
    arch_env_set, explicit_gencodes, has_sm120a = _parse_arch_list_gencodes()
    if arch_env_set:
        if explicit_gencodes:
            flags.extend(explicit_gencodes)
        if has_sm120a:
            flags.append("-DMATE_ARCH_SM120A=1")
    elif torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        if (major, minor) == (12, 0):
            flags.extend(["-gencode", "arch=compute_120a,code=sm_120a", "-DMATE_ARCH_SM120A=1"])
        elif (major, minor) == (12, 1):
            flags.extend(["-gencode", "arch=compute_121a,code=sm_121a", "-DMATE_ARCH_SM120A=1"])
    return flags


def _core_cuda_cflags(cuda_flags: list[str] | None = None) -> list[str]:
    flags = _extra_cuda_cflags() if cuda_flags is None else list(cuda_flags)
    if "-DMATE_CORE_ONLY=1" not in flags:
        flags.append("-DMATE_CORE_ONLY=1")
    return flags


_CORE_SOURCE_FILES: tuple[str, ...] = (
    "mate_cuda_kernels.cu",
    "mate_gemv_v3.cu",
    "mate_t2tc.cu",
    "mate_gdn.cu",
    "mate_r4kv.cu",
    "mate_screened_head.cu",
    "mate_spec_gpu.cu",
)

_FRONTIER_SOURCE_FILES: tuple[str, ...] = (
    "mate_frontier_module.cu",
    "mate_e8_v3.cu",
    "mate_moe_gemv.cu",
    "mate_hyper_res.cu",
    "mate_sparse_r4kv.cu",
    "mate_doorbell_moe.cu",
    "mate_nvfp4_moe.cu",
    "mate_inkling_engine.cu",
    "mate_offload_async.cu",
)

_CUDA_SOURCE_FILES: tuple[str, ...] = _CORE_SOURCE_FILES + _FRONTIER_SOURCE_FILES

_MONOLITHIC_SOURCE_FILES: tuple[str, ...] = tuple(
    fname for fname in _CUDA_SOURCE_FILES if fname != "mate_frontier_module.cu"
)

_CORE_TRACKED_FILES: tuple[str, ...] = (
    "mate_cuda_kernels.cu",
    "mate_gemv_v2.cuh",
    "mate_gemv_v3.cuh",
    "mate_gemv_v3.cu",
    "mate_imma_m8.cuh",
    "mate_t2tc.cu",
    "mate_kv_v2.cuh",
    "mate_gdn.cuh",
    "mate_gdn.cu",
    "mate_r4kv.cuh",
    "mate_r4kv.cu",
    "mate_screened_head.cuh",
    "mate_screened_head.cu",
    "mate_spec_gpu.cuh",
    "mate_spec_gpu.cu",
)

_FRONTIER_TRACKED_FILES: tuple[str, ...] = (
    "mate_frontier_module.cu",
    "mate_e8_v3.cuh",
    "mate_e8_v3.cu",
    "mate_moe_gemv.cuh",
    "mate_moe_gemv.cu",
    "mate_hyper_res.cuh",
    "mate_hyper_res.cu",
    "mate_sparse_r4kv.cuh",
    "mate_sparse_r4kv.cu",
    "mate_doorbell_moe.cuh",
    "mate_doorbell_moe.cu",
    "mate_nvfp4_moe.cuh",
    "mate_nvfp4_moe.cu",
    "mate_inkling_engine.cuh",
    "mate_inkling_engine.cu",
    "mate_offload_async.cuh",
    "mate_offload_async.cu",
)

_CUDA_TRACKED_FILES: tuple[str, ...] = _CORE_TRACKED_FILES + _FRONTIER_TRACKED_FILES

_FRONTIER_OP_NAMES: frozenset[str] = frozenset({
    # mate_e8_v3.cu
    "mate_cuda_e8_decode_attn_v3",
    # mate_moe_gemv.cu
    "mate_cuda_grouped_moe_trellis_ffn",
    "mate_cuda_grouped_moe_trellis_i8",
    "mate_cuda_moe_route_topk",
    "mate_cuda_moe_group_sort",
    "mate_cuda_moe_prealloc_workspace",
    # mate_hyper_res.cu
    "mate_cuda_hyper_gr4",
    "mate_cuda_hyper_ihc4",
    "mate_cuda_hyper_mega_mhc",
    "mate_cuda_inkling_block_attn_res",
    "mate_cuda_inkling_ctrl",
    "HYPER_GR4",
    "HYPER_IHC4",
    "HYPER_MEGA_MHC",
    "HYPER_INKLING_CTRL",
    # mate_sparse_r4kv.cu
    "mate_cuda_qsa_hytopk_select",
    "mate_cuda_r4kv_sparse_block_decode",
    "mate_cuda_mla_indexpool_select",
    "mate_cuda_mla_sparse_decode",
    "mate_cuda_mla_fp4_pack",
    "mate_cuda_mla_fp4_decode",
    "mate_cuda_mla_dual2p5_pack",
    "mate_cuda_mla_dual2p5_decode",
    # mate_doorbell_moe.cu
    "mate_cuda_doorbell_kick",
    "mate_cuda_build_graph_slot_ids",
    "mate_cuda_doorbell_wait",
    "mate_cuda_psr_merge_partials",
    # mate_nvfp4_moe.cu
    "mate_cuda_grouped_moe_nvfp4",
    "mate_cuda_grouped_moe_mxfp8",
    # mate_inkling_engine.cu
    "mate_cuda_inkling_pre_attn_fused",
    "mate_cuda_inkling_bf16_gemv_fused",
    "mate_cuda_inkling_bf16_gemv_qkv3",
    "mate_cuda_inkling_fp8_gemv_fused",
    "mate_cuda_inkling_fp8_gemv_qkv3",
    "mate_cuda_inkling_qkv_sconv_clip_write",
    "mate_cuda_inkling_splitk_attn_gate",
    "mate_cuda_inkling_post_attn_mlp_pre",
    "mate_cuda_inkling_post_mlp_res",
    "mate_cuda_inkling_router_topk",
    "mate_cuda_inkling_set_l2_persistence",
    "mate_cuda_inkling_reset_l2_persistence",
    "mate_cuda_inkling_loopquant_svh_clip",
    "mate_cuda_inkling_loopvq_encode",
    "mate_cuda_inkling_loopvq_decode",
    # mate_offload_async.cu
    "MateAsyncOffloadManager",
    "OFFLOAD_TIER_NONE",
    "OFFLOAD_TIER_VRAM",
    "OFFLOAD_TIER_RAM",
    "OFFLOAD_TIER_NVME",
})

_FRONTIER_OP_PREFIXES: tuple[str, ...] = (
    "mate_cuda_grouped_moe_",
    "mate_cuda_moe_",
    "mate_cuda_hyper_",
    "mate_cuda_inkling_",
    "mate_cuda_qsa_",
    "mate_cuda_mla_",
    "mate_cuda_doorbell_",
    "mate_cuda_psr_",
    "OFFLOAD_TIER_",
    "HYPER_",
)


def _is_frontier_symbol(name: str) -> bool:
    if name in _FRONTIER_OP_NAMES:
        return True
    return name.startswith(_FRONTIER_OP_PREFIXES)


class _CoreFrontierExtProxy:
    """Transparent proxy delegating core ops to mate_cuda_ext_core and lazily
    compiling/loading mate_cuda_ext_frontier only when a frontier symbol is accessed.
    """

    def __init__(self, core_mod: Any, frontier_loader: Callable[[], Any]) -> None:
        object.__setattr__(self, "_core", core_mod)
        object.__setattr__(self, "_frontier", None)
        object.__setattr__(self, "_frontier_loader", frontier_loader)

    @property
    def frontier_loaded(self) -> bool:
        return object.__getattribute__(self, "_frontier") is not None

    def _ensure_frontier(self) -> Any:
        frontier = object.__getattribute__(self, "_frontier")
        if frontier is None:
            loader = object.__getattribute__(self, "_frontier_loader")
            frontier = loader()
            object.__setattr__(self, "_frontier", frontier)
        return frontier

    def __getattr__(self, name: str) -> Any:
        core = object.__getattribute__(self, "_core")
        val = getattr(core, name, _MISSING)
        if val is not _MISSING:
            return val

        frontier = object.__getattribute__(self, "_frontier")
        if frontier is not None:
            val = getattr(frontier, name, _MISSING)
            if val is not _MISSING:
                return val
            raise AttributeError(f"mate CUDA extension has no attribute {name!r}")

        if not _is_frontier_symbol(name):
            raise AttributeError(f"mate CUDA extension has no attribute {name!r}")

        frontier = self._ensure_frontier()
        val = getattr(frontier, name, _MISSING)
        if val is not _MISSING:
            return val
        raise AttributeError(f"mate CUDA frontier extension has no attribute {name!r}")

    def __dir__(self) -> list[str]:
        core = object.__getattribute__(self, "_core")
        frontier = object.__getattribute__(self, "_frontier")
        names = set(dir(core))
        if frontier is not None:
            names |= set(dir(frontier))
        else:
            names |= set(_FRONTIER_OP_NAMES)
        return sorted(names)


def _cuda_build_fingerprint(
    cuda_flags: list[str] | None = None,
    tracked_files: tuple[str, ...] | None = None,
) -> dict[str, str]:
    flags = _extra_cuda_cflags() if cuda_flags is None else list(cuda_flags)
    files = _CUDA_TRACKED_FILES if tracked_files is None else tracked_files
    src_hasher = hashlib.sha256()
    csrc_dir = _CSRC_PATH.parent
    for fname in files:
        p = csrc_dir / fname
        if p.is_file():
            src_hasher.update(fname.encode("ascii"))
            src_hasher.update(p.read_bytes().replace(b"\r\n", b"\n"))
    hash_flags: list[str] = []
    skip_next = False
    for f in flags:
        if skip_next:
            skip_next = False
            continue
        if f == "--threads":
            skip_next = True
            continue
        if f.startswith("--threads="):
            continue
        hash_flags.append(f)
    flags_str = " ".join(hash_flags)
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


def _core_build_fingerprint(cuda_flags: list[str] | None = None) -> dict[str, str]:
    return _cuda_build_fingerprint(
        cuda_flags=_core_cuda_cflags(cuda_flags),
        tracked_files=_CORE_TRACKED_FILES,
    )


def _frontier_build_fingerprint(cuda_flags: list[str] | None = None) -> dict[str, str]:
    return _cuda_build_fingerprint(
        cuda_flags=cuda_flags,
        tracked_files=_FRONTIER_TRACKED_FILES,
    )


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
    # Keep a stable per-(torch, cuda, arch, flags) build dir so ninja reuses unchanged .o files.
    build_dir = _expected_cache_build_dir(fp, prefix="mate_cuda")
    build_dir.mkdir(parents=True, exist_ok=True)
    return build_dir


def _core_cache_build_dir(fp: dict[str, str] | None = None) -> Path:
    core_fp = _core_build_fingerprint() if fp is None else fp
    build_dir = _expected_cache_build_dir(core_fp, prefix="mate_cuda_core")
    build_dir.mkdir(parents=True, exist_ok=True)
    return build_dir


def _frontier_cache_build_dir(fp: dict[str, str] | None = None) -> Path:
    frontier_fp = _frontier_build_fingerprint() if fp is None else fp
    build_dir = _expected_cache_build_dir(frontier_fp, prefix="mate_cuda_frontier")
    build_dir.mkdir(parents=True, exist_ok=True)
    return build_dir


def _load_so_module(so_path: Path, module_name: str = "mate_cuda_ext_native") -> Any:
    spec = importlib.util.spec_from_file_location(module_name, str(so_path))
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


def _try_load_cached_so(
    build_dir: Path,
    fp: dict[str, str],
    ext_filename: str,
    module_name: str,
) -> Any | None:
    if os.environ.get("MATE_CUDA_FORCE_REBUILD", "").strip() == "1":
        return None
    cached_so = build_dir / ext_filename
    cached_meta = build_dir / "mate_cuda_meta.json"
    if cached_so.is_file() and _meta_matches(cached_meta, fp):
        try:
            return _load_so_module(cached_so, module_name=module_name)
        except Exception:
            return None
    return None


def _try_load_explicit_prebuilt(fp: dict[str, str]) -> Any | None:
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
                    return _load_so_module(so_path, module_name="mate_cuda_ext_native")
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
                    return _load_so_module(cand, module_name="mate_cuda_ext_native")
                except Exception:
                    pass
    return None


def _try_load_prebuilt(build_dir: Path, fp: dict[str, str]) -> Any | None:
    explicit = _try_load_explicit_prebuilt(fp)
    if explicit is not None:
        return explicit
    return _try_load_cached_so(build_dir, fp, _EXT_FILENAME, "mate_cuda_ext_native")


def _configure_jit_env(cuda_flags: list[str]) -> bool:
    verbose = os.environ.get("MATE_CUDA_EXT_VERBOSE", "").strip() == "1"
    env_jobs = os.environ.get("MATE_CUDA_MAX_JOBS", "").strip()
    if env_jobs:
        os.environ["MAX_JOBS"] = env_jobs
    elif "MAX_JOBS" not in os.environ:
        os.environ["MAX_JOBS"] = str(_default_max_jobs())
    arch_env = os.environ.get("TORCH_CUDA_ARCH_LIST", "").strip()
    if "-DMATE_ARCH_SM120A=1" in cuda_flags:
        if not arch_env or arch_env in ("12.0", "12.0+PTX"):
            os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
    elif not arch_env and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    return verbose


def _jit_compile_module(
    *,
    name: str,
    source_files: tuple[str, ...],
    cuda_flags: list[str],
    build_dir: Path,
    fp: dict[str, str],
    banner: str,
) -> Any:
    from torch.utils.cpp_extension import load

    verbose = _configure_jit_env(cuda_flags)
    csrc_dir = _CSRC_PATH.parent
    print(banner, file=sys.stderr, flush=True)
    t_jit = time.perf_counter()
    mod = load(
        name=name,
        sources=[str(csrc_dir / fname) for fname in source_files],
        extra_include_paths=[str(csrc_dir)],
        build_directory=str(build_dir),
        extra_cflags=["/O2"] if os.name == "nt" else ["-O3"],
        extra_cuda_cflags=cuda_flags,
        verbose=verbose,
    )
    print(
        f"[mate] {name} ready in {time.perf_counter() - t_jit:.1f}s.",
        file=sys.stderr,
        flush=True,
    )
    try:
        (build_dir / "mate_cuda_meta.json").write_text(
            json.dumps(fp, indent=2), encoding="utf-8"
        )
    except OSError:
        pass
    return mod


def _mate_package_version() -> str | None:
    """Resolve base mate-llm package version (stripping any PEP 440 +local wheel tag)."""
    try:
        import importlib.metadata

        ver = importlib.metadata.version("mate-llm")
        if ver:
            return ver.split("+", 1)[0].strip()
    except Exception:
        pass
    try:
        version_py = _PKG_DIR / "_version.py"
        if version_py.is_file():
            for line in version_py.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s.startswith("__version__") and "=" in s:
                    return s.split("=", 1)[1].strip().strip('"').strip("'").split("+", 1)[0]
    except Exception:
        pass
    try:
        pyproject = _PKG_DIR.parent / "pyproject.toml"
        if pyproject.is_file():
            for line in pyproject.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s.startswith("version") and "=" in s:
                    return s.split("=", 1)[1].strip().strip('"').strip("'").split("+", 1)[0]
    except Exception:
        pass
    return None


def _prebuilt_module_asset_name(
    module_name: str,
    version: str | None = None,
) -> str | None:
    """Return the deterministic GitHub Release asset name for a prebuilt CUDA module."""
    cuda_ver = str(torch.version.cuda or "").strip()
    if not cuda_ver:
        return None
    cu_parts = cuda_ver.split(".")
    if len(cu_parts) < 2:
        return None
    cu_tag = f"cu{cu_parts[0]}{cu_parts[1]}"
    torch_base = str(torch.__version__).split("+")[0]
    t_parts = torch_base.split(".")
    if len(t_parts) < 2:
        return None
    torch_tag = f"torch{t_parts[0]}.{t_parts[1]}"
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    plat = "win_amd64" if os.name == "nt" else "linux_x86_64"
    ext = "pyd" if os.name == "nt" else "so"
    if version is None:
        version = _mate_package_version()
        if not version:
            return None
    else:
        version = str(version).split("+", 1)[0].strip()
    return f"{module_name}-{version}-{py_tag}-{plat}-{torch_tag}-{cu_tag}.{ext}"


def _prebuilt_core_asset_name(version: str | None = None) -> str | None:
    """Return the deterministic GitHub Release asset name for mate_cuda_ext_core."""
    return _prebuilt_module_asset_name("mate_cuda_ext_core", version=version)


def _prebuilt_frontier_asset_name(version: str | None = None) -> str | None:
    """Return the deterministic GitHub Release asset name for mate_cuda_ext_frontier."""
    return _prebuilt_module_asset_name("mate_cuda_ext_frontier", version=version)


def _prebuilt_module_url(module_name: str, version: str | None = None) -> str | None:
    mate_ver = (
        str(version).split("+", 1)[0].strip() if version is not None else _mate_package_version()
    )
    asset = _prebuilt_module_asset_name(module_name, version=mate_ver)
    if not asset or not mate_ver:
        return None
    base_url = os.environ.get("MATE_PREBUILT_BASE_URL", "").strip().rstrip("/")
    if not base_url:
        repo = os.environ.get("MATE_PREBUILT_REPO", "Honkware/mate-llm").strip()
        base_url = f"https://github.com/{repo}/releases/download/v{mate_ver}"
    return f"{base_url}/{asset}"


def _try_download_prebuilt_module(
    module_name: str,
    ext_filename: str,
    build_dir: Path,
    fp: dict[str, str],
) -> Any | None:
    """Attempt to download a matching prebuilt CUDA extension binary from GitHub Releases.

    Returns the loaded extension module on success, or None to fall back to local JIT.
    Respects MATE_CUDA_NO_PREBUILT=1, MATE_CUDA_FORCE_REBUILD=1, and MATE_OFFLINE=1.
    """
    if os.environ.get("MATE_CUDA_FORCE_REBUILD", "").strip() == "1":
        return None
    if os.environ.get("MATE_CUDA_NO_PREBUILT", "").strip() == "1":
        return None
    if os.environ.get("MATE_OFFLINE", "").strip() == "1" or os.environ.get("HF_HUB_OFFLINE", "").strip() == "1":
        return None

    mate_ver = _mate_package_version()
    asset = _prebuilt_module_asset_name(module_name, version=mate_ver)
    bin_url = _prebuilt_module_url(module_name, version=mate_ver)
    if not asset or not bin_url:
        return None
    sha_url = f"{bin_url}.sha256"

    import urllib.error
    import urllib.request

    timeout = float(os.environ.get("MATE_PREBUILT_TIMEOUT", "120"))
    try:
        req = urllib.request.Request(bin_url, headers={"User-Agent": "mate-llm-prebuilt"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if getattr(resp, "status", 200) != 200:
                return None
            headers = getattr(resp, "headers", None)
            raw_len = headers.get("Content-Length") if headers is not None else None
            total_bytes = int(raw_len) if raw_len and raw_len.isdigit() else 0
            size_hint = f", {total_bytes / (1024 * 1024):.1f} MiB" if total_bytes > 0 else ""
            print(
                f"[mate] Downloading prebuilt CUDA kernels ({asset}{size_hint})...",
                file=sys.stderr,
                flush=True,
            )
            chunk_size = 1 << 20
            try:
                first_chunk = resp.read(chunk_size)
            except TypeError:
                data = resp.read()
            else:
                chunks = [first_chunk] if first_chunk else []
                downloaded_bytes = len(first_chunk) if first_chunk else 0
                next_pct = 25
                while first_chunk:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    chunks.append(chunk)
                    downloaded_bytes += len(chunk)
                    if total_bytes > chunk_size:
                        pct = int((downloaded_bytes * 100) / total_bytes)
                        while next_pct < 100 and pct >= next_pct:
                            print(
                                f"[mate] Downloading {asset}: {next_pct}% "
                                f"({downloaded_bytes / (1024 * 1024):.1f}/"
                                f"{total_bytes / (1024 * 1024):.1f} MiB)",
                                file=sys.stderr,
                                flush=True,
                            )
                            next_pct += 25
                data = b"".join(chunks)
        if not data or len(data) < 4096:
            return None
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            print(
                f"[mate] No prebuilt CUDA binary published for {asset}; "
                "falling back to local JIT compile.",
                file=sys.stderr,
                flush=True,
            )
        return None
    except Exception:
        return None

    # Verify SHA-256 when companion .sha256 asset is published alongside the binary.
    try:
        sha_req = urllib.request.Request(sha_url, headers={"User-Agent": "mate-llm-prebuilt"})
        with urllib.request.urlopen(sha_req, timeout=min(timeout, 10.0)) as sresp:
            if getattr(sresp, "status", 200) == 200:
                expected_sha = sresp.read().decode("utf-8", errors="ignore").strip().split()[0].lower()
                actual_sha = hashlib.sha256(data).hexdigest().lower()
                if len(expected_sha) == 64 and actual_sha != expected_sha:
                    print(
                        f"[mate] Prebuilt CUDA binary SHA-256 mismatch for {asset}; falling back to local JIT.",
                        file=sys.stderr,
                        flush=True,
                    )
                    return None
    except Exception:
        pass

    target_so = build_dir / ext_filename
    tmp_so = build_dir / f".{ext_filename}.{os.getpid()}.tmp"
    try:
        build_dir.mkdir(parents=True, exist_ok=True)
        tmp_so.write_bytes(data)
        os.replace(tmp_so, target_so)
        mod = _load_so_module(target_so, module_name=module_name)
        meta = dict(fp)
        meta["prebuilt_asset"] = asset
        (build_dir / "mate_cuda_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        print(f"[mate] Prebuilt {module_name} ready.", file=sys.stderr, flush=True)
        return mod
    except Exception:
        try:
            if tmp_so.exists():
                tmp_so.unlink()
        except OSError:
            pass
        try:
            if target_so.exists():
                target_so.unlink()
        except OSError:
            pass
        return None


def _try_download_prebuilt_core(build_dir: Path, fp: dict[str, str]) -> Any | None:
    """Attempt to download a matching prebuilt mate_cuda_ext_core binary from GitHub Releases."""
    return _try_download_prebuilt_module("mate_cuda_ext_core", _CORE_EXT_FILENAME, build_dir, fp)


def _try_download_prebuilt_frontier(build_dir: Path, fp: dict[str, str]) -> Any | None:
    """Attempt to download a matching prebuilt mate_cuda_ext_frontier binary from GitHub Releases."""
    return _try_download_prebuilt_module(
        "mate_cuda_ext_frontier", _FRONTIER_EXT_FILENAME, build_dir, fp
    )


def _load_core_extension() -> Any:
    with _CORE_LOCK:
        bundled = _try_import_bundled_module("mate.cuda_ext.mate_cuda_ext_core")
        if bundled is not None:
            return bundled

        cuda_flags = _core_cuda_cflags()
        fp = _core_build_fingerprint(cuda_flags)
        build_dir = _core_cache_build_dir(fp)

        cached = _try_load_cached_so(build_dir, fp, _CORE_EXT_FILENAME, "mate_cuda_ext_core")
        if cached is not None:
            return cached

        downloaded = _try_download_prebuilt_core(build_dir, fp)
        if downloaded is not None:
            return downloaded

        if not _CSRC_PATH.is_file() or _find_nvcc() is None:
            raise RuntimeError(
                "mate CUDA core extension cache unavailable and nvcc/source is unavailable for JIT build"
            )

        return _jit_compile_module(
            name="mate_cuda_ext_core",
            source_files=_CORE_SOURCE_FILES,
            cuda_flags=cuda_flags,
            build_dir=build_dir,
            fp=fp,
            banner="[mate] Compiling core CUDA kernels (7 TUs; first run only, cached afterward)...",
        )


def _load_frontier_extension() -> Any:
    global _FRONTIER_MOD, _FRONTIER_BUILD_FAILED, _LAST_ERROR
    if _FRONTIER_MOD is not None:
        return _FRONTIER_MOD
    with _FRONTIER_LOCK:
        if _FRONTIER_MOD is not None:
            return _FRONTIER_MOD
        if _FRONTIER_BUILD_FAILED:
            raise RuntimeError(f"mate CUDA frontier extension build previously failed: {_LAST_ERROR}")

        bundled = _try_import_bundled_module("mate.cuda_ext.mate_cuda_ext_frontier")
        if bundled is not None:
            _FRONTIER_MOD = bundled
            return _FRONTIER_MOD

        cuda_flags = _extra_cuda_cflags()
        fp = _frontier_build_fingerprint(cuda_flags)
        build_dir = _frontier_cache_build_dir(fp)

        cached = _try_load_cached_so(
            build_dir, fp, _FRONTIER_EXT_FILENAME, "mate_cuda_ext_frontier"
        )
        if cached is not None:
            _FRONTIER_MOD = cached
            return _FRONTIER_MOD

        downloaded = _try_download_prebuilt_frontier(build_dir, fp)
        if downloaded is not None:
            _FRONTIER_MOD = downloaded
            return _FRONTIER_MOD

        if not _FRONTIER_CSRC_PATH.is_file() or _find_nvcc() is None:
            exc = RuntimeError(
                "mate CUDA frontier extension cache unavailable and nvcc/source is unavailable for JIT build"
            )
            _FRONTIER_BUILD_FAILED = True
            _LAST_ERROR = exc
            raise exc

        try:
            _FRONTIER_MOD = _jit_compile_module(
                name="mate_cuda_ext_frontier",
                source_files=_FRONTIER_SOURCE_FILES,
                cuda_flags=cuda_flags,
                build_dir=build_dir,
                fp=fp,
                banner="[mate] Compiling frontier CUDA kernels (9 TUs; lazy first access, cached afterward)...",
            )
        except Exception as exc:
            _FRONTIER_BUILD_FAILED = True
            _LAST_ERROR = exc
            raise
        return _FRONTIER_MOD


def _load_extension() -> Any:
    """Compile or load the native CUDA extension (split core+frontier by default)."""
    if _is_monolithic_by_env():
        cuda_flags = _extra_cuda_cflags()
        fp = _cuda_build_fingerprint(cuda_flags)
        build_dir = _cache_build_dir()
        prebuilt = _try_load_prebuilt(build_dir, fp)
        if prebuilt is not None:
            return prebuilt
        if not _CSRC_PATH.is_file() or _find_nvcc() is None:
            raise RuntimeError(
                "mate CUDA extension prebuilt .so failed to load and nvcc/source is unavailable for JIT build"
            )
        return _jit_compile_module(
            name="mate_cuda_ext_native",
            source_files=_MONOLITHIC_SOURCE_FILES,
            cuda_flags=cuda_flags,
            build_dir=build_dir,
            fp=fp,
            banner="[mate] Compiling native CUDA kernels (monolithic; first run only, cached afterward)...",
        )

    cuda_flags = _extra_cuda_cflags()
    mono_fp = _cuda_build_fingerprint(cuda_flags)
    explicit_prebuilt = _try_load_explicit_prebuilt(mono_fp)
    if explicit_prebuilt is not None:
        return explicit_prebuilt

    core_mod = _load_core_extension()
    return _CoreFrontierExtProxy(core_mod, _load_frontier_extension)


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

    try:
        _EXT_MOD = _load_extension()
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


def _verify_single_cuda_file(
    src_path: Path,
    required_symbols: tuple[str, ...] = (),
) -> dict[str, Any]:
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

    missing = [sym for sym in required_symbols if sym not in text]
    if missing:
        raise ValueError(f"missing required CUDA source symbols in {src_path}: {missing}")

    if "roundf(" in stripped:
        raise ValueError(f"found roundf() in {src_path}; use rintf() for round-half-to-even")

    return {
        "path": str(src_path),
        "bytes": len(raw),
        "lines": text.count("\n") + 1,
        "ascii_only": True,
        "balanced_delimiters": True,
        "symbols_present": list(required_symbols),
    }


def verify_cuda_source_syntax(path: Path | None = None) -> dict[str, Any]:
    """Validate CUDA C++ source file presence, ASCII cleanliness, delimiter balance, and symbols."""
    src_path = _CSRC_PATH if path is None else Path(path)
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
    report = _verify_single_cuda_file(src_path, required_symbols=required_symbols)
    if path is None:
        frontier_report = _verify_single_cuda_file(
            _FRONTIER_CSRC_PATH,
            required_symbols=(
                "PYBIND11_MODULE(TORCH_EXTENSION_NAME",
                "mate_cuda_e8_decode_attn_v3",
                "register_moe_ops",
                "register_offload_async_ops",
            ),
        )
        report["frontier_module"] = frontier_report
    return report
