#!/usr/bin/env python3
"""Build a multi-arch prebuilt mate_cuda_ext_core binary + SHA-256 for GitHub Releases."""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path

import torch


def main() -> int:
    parser = argparse.ArgumentParser(description="Build prebuilt mate_cuda_ext_core binary")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("dist/prebuilt"),
        help="Output directory for the prebuilt binary and .sha256 file",
    )
    parser.add_argument(
        "--arch-list",
        type=str,
        default="",
        help="Optional TORCH_CUDA_ARCH_LIST override (default: multi-arch fatbin for installed CUDA)",
    )
    args = parser.parse_args()

    cu_ver = str(torch.version.cuda or "")
    if not cu_ver:
        print("ERROR: PyTorch was built without CUDA support.", file=sys.stderr)
        return 1

    if args.arch_list:
        arch_list = args.arch_list
    else:
        major_minor = tuple(int(p) for p in cu_ver.split(".")[:2])
        if major_minor >= (12, 8):
            arch_list = "8.0;8.6;8.9;9.0;12.0+PTX"
        else:
            arch_list = "8.0;8.6;8.9;9.0+PTX"

    os.environ["TORCH_CUDA_ARCH_LIST"] = arch_list
    os.environ["MATE_CUDA_FORCE_REBUILD"] = "1"
    os.environ["MATE_CUDA_NO_PREBUILT"] = "1"

    from mate.cuda_ext import _build

    asset_name = _build._prebuilt_core_asset_name()
    if not asset_name:
        print("ERROR: Could not determine prebuilt asset name.", file=sys.stderr)
        return 1

    cuda_flags = _build._core_cuda_cflags()
    fp = _build._core_build_fingerprint(cuda_flags)
    build_dir = _build._core_cache_build_dir(fp)

    print(f"Building {asset_name} (TORCH_CUDA_ARCH_LIST={arch_list})...", flush=True)
    _build._jit_compile_module(
        name="mate_cuda_ext_core",
        source_files=_build._CORE_SOURCE_FILES,
        cuda_flags=cuda_flags,
        build_dir=build_dir,
        fp=fp,
        banner=f"[prebuilt] Compiling {asset_name}...",
    )

    built_bin = build_dir / _build._CORE_EXT_FILENAME
    if not built_bin.is_file():
        print(f"ERROR: Expected built binary at {built_bin}", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_bin = args.out_dir / asset_name
    shutil.copy2(built_bin, out_bin)
    digest = hashlib.sha256(out_bin.read_bytes()).hexdigest()
    out_sha = args.out_dir / f"{asset_name}.sha256"
    out_sha.write_text(f"{digest}  {asset_name}\n", encoding="utf-8")

    size_mb = out_bin.stat().st_size / (1024 * 1024)
    print(f"Wrote {out_bin} ({size_mb:.1f} MB) and {out_sha}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
