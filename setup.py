"""Optional ahead-of-time CUDA extension builder for ExLlama-style precompiled wheels.

Default builds (``uv build``, ``pip install .``, PyPI sdist/wheel) leave
``MATE_BUILD_CUDA_EXT`` unset and produce a pure-Python wheel without importing
PyTorch or invoking ``nvcc``.

Set ``MATE_BUILD_CUDA_EXT=1`` (with PyTorch and CUDA Toolkit installed) to build
platform wheels bundling both ``mate.cuda_ext.mate_cuda_ext_core`` and
``mate.cuda_ext.mate_cuda_ext_frontier`` directly inside the wheel::

    MATE_BUILD_CUDA_EXT=1 \\
    MATE_WHEEL_LOCAL_VERSION=+cu128.torch2.8 \\
    TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;12.0+PTX" \\
    pip wheel --no-build-isolation --no-deps . -w dist/wheels
"""
from __future__ import annotations

import os
import re
from pathlib import Path

from setuptools import setup

_ROOT = Path(__file__).resolve().parent


def _read_base_version() -> str:
    text = (_ROOT / "mate" / "_version.py").read_text(encoding="utf-8")
    m = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', text)
    if not m:
        raise RuntimeError("Could not parse __version__ from mate/_version.py")
    return m.group(1)


def _parse_arch_gencodes(arch_list: str, cuda_major_minor: tuple[int, int]) -> tuple[list[str], bool]:
    """Convert TORCH_CUDA_ARCH_LIST into explicit nvcc -gencode flags.

    Passing all -gencode flags explicitly avoids PyTorch cpp_extension silently
    clearing TORCH_CUDA_ARCH_LIST when compute_120a is also present.
    """
    flags: list[str] = []
    seen: set[str] = set()
    has_sm120a = False

    def _add(gencode: str) -> None:
        if gencode not in seen:
            seen.add(gencode)
            flags.extend(["-gencode", gencode])

    for raw_tok in arch_list.replace(",", " ").replace(";", " ").split():
        tok = raw_tok.strip()
        if not tok:
            continue
        want_ptx = tok.endswith("+PTX")
        if want_ptx:
            tok = tok[:-4]
        explicit_a = tok.endswith("a")
        if explicit_a:
            tok = tok[:-1]
        parts = tok.split(".")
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
            if arch_num in ("120", "121") and cuda_major_minor >= (12, 8):
                _add(f"arch=compute_{arch_num}a,code=sm_{arch_num}a")
                has_sm120a = True

    return flags, has_sm120a


def _build_cuda_extensions() -> tuple[list[object], dict[str, object]]:
    import torch
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    cu_ver = str(torch.version.cuda or "").strip()
    if not cu_ver:
        raise RuntimeError("MATE_BUILD_CUDA_EXT=1 requires a CUDA-enabled PyTorch installation")
    cu_parts = cu_ver.split(".")
    cu_major_minor = (int(cu_parts[0]), int(cu_parts[1]))

    arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST", "").strip()
    if not arch_list:
        if cu_major_minor >= (12, 8):
            arch_list = "8.0;8.6;8.9;9.0;12.0+PTX"
        else:
            arch_list = "8.0;8.6;8.9;9.0+PTX"

    gencode_flags, has_sm120a = _parse_arch_gencodes(arch_list, cu_major_minor)
    nvcc_threads = os.environ.get("MATE_NVCC_THREADS", "2").strip()
    if not nvcc_threads.isdigit():
        nvcc_threads = "2"

    base_nvcc = [
        "-O3",
        "--expt-relaxed-constexpr",
        "--threads",
        nvcc_threads,
        "-Xfatbin=-compress-all",
        *gencode_flags,
    ]
    if has_sm120a:
        base_nvcc.append("-DMATE_ARCH_SM120A=1")

    cxx_flags = ["/O2"] if os.name == "nt" else ["-O3"]
    if os.name == "nt":
        # Keep MSVC flags lean in multi-arch wheel builds (avoid /MP OOM with nvcc threads).
        base_nvcc.extend(["-DWIN32_LEAN_AND_MEAN", "-DNOMINMAX"])
        cxx_flags.extend(["/DWIN32_LEAN_AND_MEAN", "/DNOMINMAX"])

    core_sources = [
        "mate/csrc/mate_cuda_kernels.cu",
        "mate/csrc/mate_gemv_v3.cu",
        "mate/csrc/mate_t2tc.cu",
        "mate/csrc/mate_gdn.cu",
        "mate/csrc/mate_r4kv.cu",
        "mate/csrc/mate_screened_head.cu",
        "mate/csrc/mate_spec_gpu.cu",
    ]
    frontier_sources = [
        "mate/csrc/mate_frontier_module.cu",
        "mate/csrc/mate_e8_v3.cu",
        "mate/csrc/mate_moe_gemv.cu",
        "mate/csrc/mate_hyper_res.cu",
        "mate/csrc/mate_sparse_r4kv.cu",
        "mate/csrc/mate_doorbell_moe.cu",
        "mate/csrc/mate_nvfp4_moe.cu",
        "mate/csrc/mate_inkling_engine.cu",
        "mate/csrc/mate_offload_async.cu",
    ]

    ext_modules = [
        CUDAExtension(
            name="mate.cuda_ext.mate_cuda_ext_core",
            sources=core_sources,
            include_dirs=["mate/csrc"],
            extra_compile_args={
                "cxx": list(cxx_flags),
                "nvcc": [*base_nvcc, "-DMATE_CORE_ONLY=1"],
            },
        ),
    ]
    if os.environ.get("MATE_BUILD_SKIP_FRONTIER", "").strip() != "1":
        ext_modules.append(
            CUDAExtension(
                name="mate.cuda_ext.mate_cuda_ext_frontier",
                sources=frontier_sources,
                include_dirs=["mate/csrc"],
                extra_compile_args={
                    "cxx": list(cxx_flags),
                    "nvcc": list(base_nvcc),
                },
            )
        )

    return ext_modules, {"build_ext": BuildExtension.with_options(use_ninja=True)}


base_version = _read_base_version()
local_suffix = os.environ.get("MATE_WHEEL_LOCAL_VERSION", "").strip()
if local_suffix and not local_suffix.startswith("+"):
    local_suffix = f"+{local_suffix}"
full_version = f"{base_version}{local_suffix}"

setup_kwargs: dict[str, object] = {"version": full_version}
if os.environ.get("MATE_BUILD_CUDA_EXT", "").strip() == "1":
    ext_modules, cmdclass = _build_cuda_extensions()
    setup_kwargs["ext_modules"] = ext_modules
    setup_kwargs["cmdclass"] = cmdclass

setup(**setup_kwargs)
