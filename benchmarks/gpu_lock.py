#!/usr/bin/env python3
"""Cross-process exclusive lock for one GPU, so concurrent jobs cannot skew timings.

Uses an OS byte-range lock (msvcrt on Windows, flock elsewhere), which the kernel
drops when the holder dies, so a crashed run never leaves a stale lock behind.
The holder's pid and label live in a sidecar JSON because Windows refuses reads
of a locked byte range.

    python benchmarks/gpu_lock.py status
    python benchmarks/gpu_lock.py run --label "llama-bench qwen4" -- llama-bench -m q.gguf
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Iterator

if os.name == "nt":
    import msvcrt
else:
    import fcntl

LOCK_DIR = Path.home() / ".cache" / "mate"


class GpuBusy(TimeoutError):
    pass


def lock_path(gpu: int) -> Path:
    return LOCK_DIR / f"gpu{gpu}.lock"


def _try_lock(fd: int) -> bool:
    try:
        if os.name == "nt":
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def holder(gpu: int = 0) -> dict | None:
    """Return the current holder's metadata, or None when the GPU is free."""
    path = lock_path(gpu)
    if not path.exists():
        return None
    fd = os.open(path, os.O_RDWR)
    try:
        if _try_lock(fd):
            if os.name == "nt":
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            return None
    finally:
        os.close(fd)
    try:
        return json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        # Holder is between taking the lock and writing its sidecar.
        return {"pid": None, "label": "unknown"}


@contextmanager
def gpu_lock(label: str, gpu: int = 0, timeout_s: float | None = None, poll_s: float = 2.0) -> Iterator[None]:
    """Hold the GPU exclusively; wait up to timeout_s (None waits forever)."""
    path = lock_path(gpu)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    announced = False
    try:
        while not _try_lock(fd):
            if deadline is not None and time.monotonic() >= deadline:
                raise GpuBusy(f"gpu{gpu} held by {holder(gpu)}")
            if not announced:
                print(f"[gpu_lock] waiting for gpu{gpu}, held by {holder(gpu)}", file=sys.stderr, flush=True)
                announced = True
            time.sleep(poll_s)
        meta = {"pid": os.getpid(), "label": label, "since_unix": int(time.time())}
        path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
        try:
            yield
        finally:
            path.with_suffix(".json").unlink(missing_ok=True)
            if os.name == "nt":
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    finally:
        os.close(fd)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exclusive per-GPU lock for benchmark runs.")
    parser.add_argument("--gpu", type=int, default=0)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="Print the current holder as JSON (null when free)")
    p_run = sub.add_parser("run", help="Run a command while holding the lock")
    p_run.add_argument("--label", required=True)
    p_run.add_argument("--timeout", type=float, default=None, help="Seconds to wait before giving up")
    p_run.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    if args.cmd == "status":
        print(json.dumps(holder(args.gpu)))
        return 0

    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not cmd:
        parser.error("run needs a command after --")
    exe = shutil.which(cmd[0])
    if exe is None:
        print(f"[gpu_lock] command not found: {cmd[0]}", file=sys.stderr)
        return 127
    try:
        with gpu_lock(args.label, args.gpu, args.timeout):
            # CreateProcess rejects relative paths written with forward slashes.
            return subprocess.call([os.path.abspath(exe), *cmd[1:]])
    except GpuBusy as exc:
        print(f"[gpu_lock] {exc}", file=sys.stderr)
        return 75  # EX_TEMPFAIL


if __name__ == "__main__":
    raise SystemExit(main())
