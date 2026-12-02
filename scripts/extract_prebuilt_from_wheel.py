#!/usr/bin/env python3
"""Extract standalone prebuilt CUDA extension binaries + SHA-256 from a built wheel.

Enables single-compile CI jobs: build the ExLlama-style precompiled platform wheel
once, then extract ``mate_cuda_ext_core`` (and ``mate_cuda_ext_frontier``) with the
exact GitHub Release asset filenames expected by ``mate.cuda_ext._build``.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys
from zipfile import ZipFile

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mate.cuda_ext import _build


def extract_from_wheel(
    wheel_path: Path,
    out_dir: Path,
    *,
    version: str | None = None,
    max_ext_mb: float = 512.0,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    targets = [
        ("mate_cuda_ext_core", _build._prebuilt_core_asset_name(version=version)),
        ("mate_cuda_ext_frontier", _build._prebuilt_frontier_asset_name(version=version)),
    ]

    with ZipFile(wheel_path, "r") as zf:
        entries = zf.infolist()
        for mod_name, asset_name in targets:
            if not asset_name:
                continue
            matches = [
                info
                for info in entries
                if Path(info.filename).name.startswith(mod_name)
                and info.filename.endswith((".pyd", ".so"))
            ]
            if not matches:
                if mod_name == "mate_cuda_ext_core":
                    raise RuntimeError(
                        f"Expected compiled {mod_name} binary inside {wheel_path.name}, found none"
                    )
                continue
            if len(matches) != 1:
                raise RuntimeError(
                    f"Expected 1 {mod_name} binary inside {wheel_path.name}, found {len(matches)}"
                )
            info = matches[0]
            size_mb = info.file_size / (1024.0 * 1024.0)
            if size_mb > max_ext_mb:
                raise RuntimeError(
                    f"{info.filename} is {size_mb:.1f} MiB (exceeds {max_ext_mb:.0f} MiB limit)"
                )
            data = zf.read(info)
            out_bin = out_dir / asset_name
            out_bin.write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            out_sha = out_dir / f"{asset_name}.sha256"
            out_sha.write_text(f"{digest}  {asset_name}\n", encoding="utf-8")
            print(
                f"Extracted {info.filename} -> {out_bin} ({size_mb:.1f} MiB, sha256={digest[:12]}...)",
                flush=True,
            )
            written.extend([out_bin, out_sha])

    return written


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract standalone prebuilt CUDA binaries + SHA-256 from a built wheel"
    )
    parser.add_argument(
        "--wheel-dir",
        type=Path,
        default=Path("dist/wheels"),
        help="Directory containing the built .whl file",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("dist/prebuilt"),
        help="Output directory for standalone .pyd/.so and .sha256 files",
    )
    parser.add_argument(
        "--version",
        type=str,
        default=None,
        help="Override base mate-llm version string (default: auto-detected from mate/_version.py)",
    )
    args = parser.parse_args()

    wheels = sorted(args.wheel_dir.glob("*.whl"))
    if len(wheels) != 1:
        print(
            f"ERROR: Expected exactly 1 .whl in {args.wheel_dir}, found {len(wheels)}",
            file=sys.stderr,
        )
        return 1

    extract_from_wheel(wheels[0], args.out_dir, version=args.version)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
