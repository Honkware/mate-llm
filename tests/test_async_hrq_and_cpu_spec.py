"""Tests for Zero-GIL Mojo AsyncSpinPool, async HRQ cold-expert co-execution, and CPU spec helpers."""
from __future__ import annotations

import ctypes
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mate.quantize import (
    HRQ_BITPLANE_2B,
    HRQ_BITPLANE_3B,
    HRQ_PAIR2D_25B,
    HRQ_PAIR2D_2B,
    HRQ_VSHUF_4B,
    dequantize_hrq_weight,
    quantize_hrq_weight,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MOJO_DIR = REPO_ROOT / "mojo"
ALL_HRQ_FMTS = [
    HRQ_PAIR2D_2B,
    HRQ_BITPLANE_2B,
    HRQ_PAIR2D_25B,
    HRQ_BITPLANE_3B,
    HRQ_VSHUF_4B,
]

_MOJO_SHIM_SRC = """\"\"\"Temporary C-ABI test shim exercising mojo/runtime.mojo and mojo/hrq_cpu.mojo directly.\"\"\"
from std.atomic import Atomic, Ordering
from std.ffi import external_call
from std.memory import Pointer, stack_allocation
from std.sys.info import size_of
from runtime import (
    ASYNC_RING_CAP,
    AsyncSpinPool,
    CpuThreadPool,
    async_job_descriptor_nbytes,
    cpu_fsm_mask_logits,
    cpu_suffix_propose,
)
from hrq_cpu import (
    hrq_moe_cold_experts_pool_impl,
    hrq_moe_poll,
    hrq_moe_submit_async,
    hrq_moe_wait,
    hrq_repack,
    hrq_repacked_nbytes,
    hrq_scales_nbytes,
)


def _atomic_inc_job(ctx_addr: Int) abi("C") -> Int32:
    var counter = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=ctx_addr)
    _ = counter[].fetch_add(Int64(1))
    return Int32(0)


@fieldwise_init
struct _SlotMarkCtx(Copyable, Movable):
    var arr_addr: Int
    var idx: Int


def _slot_mark_job(ctx_addr: Int) abi("C") -> Int32:
    var ctx = Pointer[_SlotMarkCtx, ImmutAnyOrigin](unsafe_from_address=ctx_addr)
    var arr = Pointer[Atomic[Int32], MutAnyOrigin](unsafe_from_address=ctx[].arr_addr + ctx[].idx * 4)
    _ = arr[].fetch_add(Int32(1))
    return Int32(0)


@export("b3_async_desc_nbytes")
def b3_async_desc_nbytes() abi("C") -> Int64:
    return Int64(async_job_descriptor_nbytes())


@export("b3_async_wakeup_bench")
def b3_async_wakeup_bench(
    iters: Int32,
    num_workers: Int32,
    out_avg_ns: Pointer[Float64, MutAnyOrigin],
) abi("C") -> Int32:
    var n = Int(iters)
    if n <= 0 or Int(out_avg_ns) == 0:
        return Int32(-1)
    var pool = AsyncSpinPool(Int(num_workers), ASYNC_RING_CAP)
    var counter = Atomic[Int64](0)
    var c_addr = Int(Pointer(to=counter))

    for _ in range(32):
        var jid = pool.submit(_atomic_inc_job, c_addr)
        if pool.wait(jid) != Int32(0):
            return Int32(-2)

    var ts0 = stack_allocation[2, Int64]()
    var ts1 = stack_allocation[2, Int64]()
    ts0.unsafe_store(0, Int64(0))
    ts0.unsafe_store(1, Int64(0))
    ts1.unsafe_store(0, Int64(0))
    ts1.unsafe_store(1, Int64(0))
    _ = external_call["clock_gettime", Int32](Int32(1), ts0)
    for _ in range(n):
        var jid = pool.submit(_atomic_inc_job, c_addr)
        if pool.wait(jid) != Int32(0):
            return Int32(-3)
    _ = external_call["clock_gettime", Int32](Int32(1), ts1)

    var total_ns = Float64(
        (ts1.unsafe_load(0) - ts0.unsafe_load(0)) * Int64(1000000000)
        + (ts1.unsafe_load(1) - ts0.unsafe_load(1))
    )
    out_avg_ns.unsafe_store(0, total_ns / Float64(n))
    var expected = Int64(32 + n)
    if counter.load[ordering=Ordering.ACQUIRE]() != expected:
        return Int32(-4)
    return Int32(0)


@export("b3_async_multiworker_stress")
def b3_async_multiworker_stress(
    rounds: Int32,
    batch_size: Int32,
    num_workers: Int32,
) abi("C") -> Int32:
    var r_cnt = Int(rounds)
    var b_sz = Int(batch_size)
    if r_cnt <= 0 or b_sz <= 0 or b_sz > 32:
        return Int32(-1)
    var pool = AsyncSpinPool(Int(num_workers), ASYNC_RING_CAP)
    var marks = stack_allocation[32, Int32]()
    var ctxs = stack_allocation[32, _SlotMarkCtx]()
    var jids = stack_allocation[32, Int64]()
    var marks_addr = Int(marks)
    var ctxs_addr = Int(ctxs)

    for i in range(b_sz):
        marks.unsafe_store(i, Int32(0))
        ctxs.unsafe_offset(i).unsafe_write(_SlotMarkCtx(marks_addr, i))

    for r in range(r_cnt):
        for i in range(b_sz):
            var jid = pool.submit(_slot_mark_job, ctxs_addr + i * size_of[_SlotMarkCtx]())
            if jid <= Int64(0):
                return Int32(-2)
            jids.unsafe_store(i, jid)
        for i in range(b_sz):
            var idx = (b_sz - 1 - i) if (r & 1) != 0 else i
            if pool.wait(jids.unsafe_load(idx)) != Int32(0):
                return Int32(-3)

    for i in range(b_sz):
        if marks.unsafe_load(i) != Int32(r_cnt):
            return Int32(-4)
    return Int32(0)


@export("b3_cpu_pool_create")
def b3_cpu_pool_create(n_threads: Int32) abi("C") -> Int64:
    var addr = external_call["malloc", Int](size_of[CpuThreadPool]())
    if addr == 0:
        return Int64(0)
    var ptr = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=addr)
    ptr.unsafe_write(CpuThreadPool(Int(n_threads)))
    return Int64(addr)


@export("b3_cpu_pool_destroy")
def b3_cpu_pool_destroy(pool_ptr: Int64) abi("C"):
    var addr = Int(pool_ptr)
    if addr == 0:
        return
    var ptr = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=addr)
    ptr.unsafe_deinit_pointee()
    _ = external_call["free", NoneType](addr)


@export("b3_hrq_repacked_nbytes")
def b3_hrq_repacked_nbytes(fmt: Int32, n: Int32, k: Int32) abi("C") -> Int64:
    return hrq_repacked_nbytes(fmt, n, k)


@export("b3_hrq_scales_nbytes")
def b3_hrq_scales_nbytes(fmt: Int32, n: Int32, k: Int32) abi("C") -> Int64:
    return hrq_scales_nbytes(fmt, n, k)


@export("b3_hrq_repack")
def b3_hrq_repack(
    fmt: Int32,
    codes_ptr: Pointer[UInt8, ImmutAnyOrigin],
    scales_f16_ptr: Pointer[UInt16, ImmutAnyOrigin],
    n: Int32,
    k: Int32,
    out_packed_ptr: Pointer[UInt8, MutAnyOrigin],
    out_scales_f16_ptr: Pointer[UInt16, MutAnyOrigin],
) abi("C") -> Int32:
    return hrq_repack(fmt, codes_ptr, scales_f16_ptr, n, k, out_packed_ptr, out_scales_f16_ptr)


@export("b3_hrq_moe_sync")
def b3_hrq_moe_sync(
    pool_ptr: Int,
    x_f32: Pointer[Float32, ImmutAnyOrigin],
    cold_tok_ids: Pointer[Int32, ImmutAnyOrigin],
    cold_expert_ids: Pointer[Int32, ImmutAnyOrigin],
    cold_weights: Pointer[Float32, ImmutAnyOrigin],
    n_cold_jobs: Int32,
    gate_up_ptrs: Pointer[Int, ImmutAnyOrigin],
    gate_up_sc: Pointer[Int, ImmutAnyOrigin],
    down_ptrs: Pointer[Int, ImmutAnyOrigin],
    down_sc: Pointer[Int, ImmutAnyOrigin],
    signs_in: Int,
    down_signs: Int,
    hrq_fmt: Int32,
    hidden_size: Int32,
    inter_size: Int32,
    act_kind: Int32,
    out_f32: Pointer[Float32, MutAnyOrigin],
) abi("C") -> Int32:
    return hrq_moe_cold_experts_pool_impl(
        pool_ptr,
        x_f32,
        cold_tok_ids,
        cold_expert_ids,
        cold_weights,
        n_cold_jobs,
        gate_up_ptrs,
        gate_up_sc,
        down_ptrs,
        down_sc,
        signs_in,
        down_signs,
        hrq_fmt,
        hidden_size,
        inter_size,
        act_kind,
        out_f32,
    )


@export("b3_hrq_moe_submit_async")
def b3_hrq_moe_submit_async(
    pool_ptr: Int,
    x_f32: Pointer[Float32, ImmutAnyOrigin],
    cold_tok_ids: Pointer[Int32, ImmutAnyOrigin],
    cold_expert_ids: Pointer[Int32, ImmutAnyOrigin],
    cold_weights: Pointer[Float32, ImmutAnyOrigin],
    n_cold_jobs: Int32,
    gate_up_ptrs: Pointer[Int, ImmutAnyOrigin],
    gate_up_sc: Pointer[Int, ImmutAnyOrigin],
    down_ptrs: Pointer[Int, ImmutAnyOrigin],
    down_sc: Pointer[Int, ImmutAnyOrigin],
    signs_in: Int,
    down_signs: Int,
    hrq_fmt: Int32,
    hidden_size: Int32,
    inter_size: Int32,
    act_kind: Int32,
    out_f32: Pointer[Float32, MutAnyOrigin],
) abi("C") -> Int64:
    return hrq_moe_submit_async(
        pool_ptr,
        x_f32,
        cold_tok_ids,
        cold_expert_ids,
        cold_weights,
        n_cold_jobs,
        gate_up_ptrs,
        gate_up_sc,
        down_ptrs,
        down_sc,
        signs_in,
        down_signs,
        hrq_fmt,
        hidden_size,
        inter_size,
        act_kind,
        out_f32,
    )


@export("b3_hrq_moe_wait")
def b3_hrq_moe_wait(job_id: Int64) abi("C") -> Int32:
    return hrq_moe_wait(job_id)


@export("b3_hrq_moe_poll")
def b3_hrq_moe_poll(job_id: Int64) abi("C") -> Int32:
    return hrq_moe_poll(job_id)


@export("b3_cpu_suffix_propose")
def b3_cpu_suffix_propose(
    history_ptr: Pointer[Int32, ImmutAnyOrigin],
    history_len: Int32,
    max_draft: Int32,
    out_draft_ptr: Pointer[Int32, MutAnyOrigin],
    out_len_ptr: Pointer[Int32, MutAnyOrigin],
) abi("C") -> Int32:
    return cpu_suffix_propose(history_ptr, history_len, max_draft, out_draft_ptr, out_len_ptr)


@export("b3_cpu_fsm_mask_logits")
def b3_cpu_fsm_mask_logits(
    logits_ptr: Pointer[Float32, MutAnyOrigin],
    vocab_size: Int32,
    allowed_bitset_ptr: Pointer[UInt8, ImmutAnyOrigin],
) abi("C") -> Int32:
    return cpu_fsm_mask_logits(logits_ptr, vocab_size, allowed_bitset_ptr)
"""


def _find_mojo_bin() -> Path:
    cand = Path(sys.executable).parent / "mojo"
    if cand.is_file():
        return cand
    found = shutil.which("mojo")
    if found:
        return Path(found)
    raise RuntimeError("mojo binary not found in venv or PATH")


def _np_ptr(arr: np.ndarray) -> int:
    assert arr.flags["C_CONTIGUOUS"]
    return int(arr.ctypes.data)


def _alloc_aligned_u8(n_bytes: int, alignment: int = 64) -> np.ndarray:
    size = max(1, int(n_bytes))
    raw = np.empty(size + alignment, dtype=np.uint8)
    rem = int(raw.ctypes.data) % alignment
    off = 0 if rem == 0 else (alignment - rem)
    return raw[off : off + size]


@pytest.fixture(scope="module")
def b3_lib():
    mojo_bin = _find_mojo_bin()
    tmp_dir = Path(tempfile.mkdtemp(prefix="mate_b3_async_hrq_"))
    shim_src = tmp_dir / "b3_shim.mojo"
    so_path = tmp_dir / "libb3_test.so"
    shim_src.write_text(_MOJO_SHIM_SRC, encoding="ascii")

    try:
        build = subprocess.run(
            [
                str(mojo_bin),
                "build",
                "--emit",
                "shared-lib",
                "-O3",
                "-I",
                str(MOJO_DIR),
                str(shim_src),
                "-o",
                str(so_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert build.returncode == 0, f"mojo build failed:\nSTDOUT:\n{build.stdout}\nSTDERR:\n{build.stderr}"
        assert so_path.is_file()

        ldd_res = subprocess.run(["ldd", str(so_path)], capture_output=True, text=True, check=True)
        ldd_out = ldd_res.stdout

        lib = ctypes.CDLL(str(so_path))
        vp = ctypes.c_void_p
        i32 = ctypes.c_int32
        i64 = ctypes.c_int64

        lib.b3_async_desc_nbytes.argtypes = []
        lib.b3_async_desc_nbytes.restype = i64

        lib.b3_async_wakeup_bench.argtypes = [i32, i32, vp]
        lib.b3_async_wakeup_bench.restype = i32

        lib.b3_async_multiworker_stress.argtypes = [i32, i32, i32]
        lib.b3_async_multiworker_stress.restype = i32

        lib.b3_cpu_pool_create.argtypes = [i32]
        lib.b3_cpu_pool_create.restype = i64
        lib.b3_cpu_pool_destroy.argtypes = [i64]
        lib.b3_cpu_pool_destroy.restype = None

        lib.b3_hrq_repacked_nbytes.argtypes = [i32, i32, i32]
        lib.b3_hrq_repacked_nbytes.restype = i64
        lib.b3_hrq_scales_nbytes.argtypes = [i32, i32, i32]
        lib.b3_hrq_scales_nbytes.restype = i64
        lib.b3_hrq_repack.argtypes = [i32, vp, vp, i32, i32, vp, vp]
        lib.b3_hrq_repack.restype = i32

        moe_args = [
            vp,
            vp,
            vp,
            vp,
            vp,
            i32,
            vp,
            vp,
            vp,
            vp,
            vp,
            vp,
            i32,
            i32,
            i32,
            i32,
            vp,
        ]
        lib.b3_hrq_moe_sync.argtypes = moe_args
        lib.b3_hrq_moe_sync.restype = i32
        lib.b3_hrq_moe_submit_async.argtypes = moe_args
        lib.b3_hrq_moe_submit_async.restype = i64
        lib.b3_hrq_moe_wait.argtypes = [i64]
        lib.b3_hrq_moe_wait.restype = i32
        lib.b3_hrq_moe_poll.argtypes = [i64]
        lib.b3_hrq_moe_poll.restype = i32

        lib.b3_cpu_suffix_propose.argtypes = [vp, i32, i32, vp, vp]
        lib.b3_cpu_suffix_propose.restype = i32

        lib.b3_cpu_fsm_mask_logits.argtypes = [vp, i32, vp]
        lib.b3_cpu_fsm_mask_logits.restype = i32

        yield lib, ldd_out
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _repack_with_lib(
    lib: ctypes.CDLL,
    fmt: int,
    codes: np.ndarray,
    scales_f16: np.ndarray,
    n_out: int,
    k_in: int,
) -> tuple[np.ndarray, np.ndarray]:
    codes_c = np.ascontiguousarray(codes, dtype=np.uint8)
    scales_c = np.ascontiguousarray(scales_f16, dtype=np.float16)
    req_w = int(lib.b3_hrq_repacked_nbytes(fmt, n_out, k_in))
    req_s = int(lib.b3_hrq_scales_nbytes(fmt, n_out, k_in))
    assert req_w > 0 and req_s > 0
    packed = _alloc_aligned_u8(req_w, alignment=64)
    rep_scales = _alloc_aligned_u8(req_s, alignment=64).view(np.float16)
    rc = int(
        lib.b3_hrq_repack(
            fmt,
            _np_ptr(codes_c),
            _np_ptr(scales_c),
            n_out,
            k_in,
            _np_ptr(packed),
            _np_ptr(rep_scales),
        )
    )
    assert rc == 0
    return packed, rep_scales


def _build_experts(
    lib: ctypes.CDLL,
    fmt: int,
    num_experts: int,
    hidden_size: int,
    inter_size: int,
    seed: int,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    signs_in = rng.choice(np.array([-1, 1], dtype=np.int8), size=(hidden_size,))
    down_signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=(inter_size,))
    signs_in_t = torch.from_numpy(signs_in.copy())
    down_signs_t = torch.from_numpy(down_signs.copy())

    gu_packed: list[np.ndarray] = []
    gu_scales: list[np.ndarray] = []
    dn_packed: list[np.ndarray] = []
    dn_scales: list[np.ndarray] = []
    w_gate_deq: list[torch.Tensor] = []
    w_up_deq: list[torch.Tensor] = []
    w_dn_deq: list[torch.Tensor] = []

    for e in range(num_experts):
        wg = torch.from_numpy((rng.standard_normal((inter_size, hidden_size)) * 0.25).astype(np.float32))
        wu = torch.from_numpy((rng.standard_normal((inter_size, hidden_size)) * 0.25).astype(np.float32))
        wd = torch.from_numpy((rng.standard_normal((hidden_size, inter_size)) * 0.08).astype(np.float32))

        qm_g = quantize_hrq_weight(wg, hrq_fmt=fmt, signs_in=signs_in_t, seed=seed + e * 3 + 1)
        qm_u = quantize_hrq_weight(wu, hrq_fmt=fmt, signs_in=signs_in_t, seed=seed + e * 3 + 2)
        qm_d = quantize_hrq_weight(wd, hrq_fmt=fmt, signs_in=down_signs_t, seed=seed + e * 3 + 3)

        gu_codes = np.ascontiguousarray(torch.cat([qm_g.codes, qm_u.codes], dim=0).numpy(), dtype=np.uint8)
        gu_sc = np.ascontiguousarray(torch.cat([qm_g.scales_f16, qm_u.scales_f16], dim=0).numpy(), dtype=np.float16)
        gu_p, gu_s = _repack_with_lib(lib, fmt, gu_codes, gu_sc, 2 * inter_size, hidden_size)
        dn_p, dn_s = _repack_with_lib(lib, fmt, qm_d.codes.numpy(), qm_d.scales_f16.numpy(), hidden_size, inter_size)

        gu_packed.append(gu_p)
        gu_scales.append(gu_s)
        dn_packed.append(dn_p)
        dn_scales.append(dn_s)
        w_gate_deq.append(dequantize_hrq_weight(qm_g))
        w_up_deq.append(dequantize_hrq_weight(qm_u))
        w_dn_deq.append(dequantize_hrq_weight(qm_d))

    gu_p_tab = np.array([_np_ptr(a) for a in gu_packed], dtype=np.int64)
    gu_s_tab = np.array([_np_ptr(a) for a in gu_scales], dtype=np.int64)
    dn_p_tab = np.array([_np_ptr(a) for a in dn_packed], dtype=np.int64)
    dn_s_tab = np.array([_np_ptr(a) for a in dn_scales], dtype=np.int64)

    return {
        "signs_in": signs_in,
        "down_signs": down_signs,
        "gu_packed": gu_packed,
        "gu_scales": gu_scales,
        "dn_packed": dn_packed,
        "dn_scales": dn_scales,
        "gu_p_tab": gu_p_tab,
        "gu_s_tab": gu_s_tab,
        "dn_p_tab": dn_p_tab,
        "dn_s_tab": dn_s_tab,
        "w_gate_deq": w_gate_deq,
        "w_up_deq": w_up_deq,
        "w_dn_deq": w_dn_deq,
    }


def _ref_moe_fp32(
    x_f32: np.ndarray,
    tok_ids: np.ndarray,
    expert_ids: np.ndarray,
    weights: np.ndarray,
    w_gate_deq: list[torch.Tensor],
    w_up_deq: list[torch.Tensor],
    w_dn_deq: list[torch.Tensor],
    act_kind: int,
) -> np.ndarray:
    x_t = torch.from_numpy(x_f32)
    out = torch.zeros_like(x_t)
    order = sorted(range(len(tok_ids)), key=lambda i: (int(expert_ids[i]), i))
    with torch.no_grad():
        for j in order:
            tok = int(tok_ids[j])
            eid = int(expert_ids[j])
            w = float(weights[j])
            xm = x_t[tok : tok + 1]
            g = xm @ w_gate_deq[eid].T
            u = xm @ w_up_deq[eid].T
            if act_kind == 0:
                mid = F.silu(g) * u
            elif act_kind == 1:
                mid = F.gelu(g, approximate="tanh") * u
            elif act_kind == 2:
                gc = g.clamp(-4.0, 4.0)
                uc = u.clamp(-25.0, 25.0)
                mid = F.silu(gc) * uc
            else:
                gc = 4.0 * torch.tanh(g / 4.0)
                uc = 25.0 * torch.tanh(u / 25.0)
                mid = F.silu(gc) * uc
            y = mid @ w_dn_deq[eid].T
            out[tok] += w * y[0]
    return out.numpy()


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0 if float(np.linalg.norm(af - bf)) == 0.0 else 0.0
    return float(np.dot(af, bf) / denom)


def _call_moe_sync(
    lib: ctypes.CDLL,
    bundle: dict[str, object],
    x: np.ndarray,
    tok_ids: np.ndarray,
    exp_ids: np.ndarray,
    weights: np.ndarray,
    fmt: int,
    hidden_size: int,
    inter_size: int,
    act_kind: int,
    out: np.ndarray,
    pool_ptr: int = 0,
) -> int:
    return int(
        lib.b3_hrq_moe_sync(
            pool_ptr,
            _np_ptr(x),
            _np_ptr(tok_ids),
            _np_ptr(exp_ids),
            _np_ptr(weights),
            int(tok_ids.size),
            _np_ptr(bundle["gu_p_tab"]),  # type: ignore[arg-type]
            _np_ptr(bundle["gu_s_tab"]),  # type: ignore[arg-type]
            _np_ptr(bundle["dn_p_tab"]),  # type: ignore[arg-type]
            _np_ptr(bundle["dn_s_tab"]),  # type: ignore[arg-type]
            _np_ptr(bundle["signs_in"]),  # type: ignore[arg-type]
            _np_ptr(bundle["down_signs"]),  # type: ignore[arg-type]
            fmt,
            hidden_size,
            inter_size,
            act_kind,
            _np_ptr(out),
        )
    )


def _call_moe_submit(
    lib: ctypes.CDLL,
    bundle: dict[str, object],
    x: np.ndarray,
    tok_ids: np.ndarray,
    exp_ids: np.ndarray,
    weights: np.ndarray,
    fmt: int,
    hidden_size: int,
    inter_size: int,
    act_kind: int,
    out: np.ndarray,
    pool_ptr: int = 0,
) -> int:
    return int(
        lib.b3_hrq_moe_submit_async(
            pool_ptr,
            _np_ptr(x),
            _np_ptr(tok_ids),
            _np_ptr(exp_ids),
            _np_ptr(weights),
            int(tok_ids.size),
            _np_ptr(bundle["gu_p_tab"]),  # type: ignore[arg-type]
            _np_ptr(bundle["gu_s_tab"]),  # type: ignore[arg-type]
            _np_ptr(bundle["dn_p_tab"]),  # type: ignore[arg-type]
            _np_ptr(bundle["dn_s_tab"]),  # type: ignore[arg-type]
            _np_ptr(bundle["signs_in"]),  # type: ignore[arg-type]
            _np_ptr(bundle["down_signs"]),  # type: ignore[arg-type]
            fmt,
            hidden_size,
            inter_size,
            act_kind,
            _np_ptr(out),
        )
    )


def test_standalone_build_zero_libmax_and_descriptor_alignment(b3_lib) -> None:
    lib, ldd_out = b3_lib
    assert "libmax" not in ldd_out.lower(), f"unexpected libmax dependency in ldd:\n{ldd_out}"
    assert int(lib.b3_async_desc_nbytes()) == 64


def test_async_spin_pool_wakeup_latency_and_multiworker_stress(b3_lib) -> None:
    lib, _ = b3_lib
    avg_ns = np.zeros((1,), dtype=np.float64)
    rc = int(lib.b3_async_wakeup_bench(2000, 1, _np_ptr(avg_ns)))
    assert rc == 0
    avg_us = float(avg_ns[0]) / 1000.0
    # Bound allows VM scheduler jitter while validating lock-free spin wake behavior.
    assert avg_us < 25.0, f"unexpectedly high async spin wakeup roundtrip: {avg_us:.3f} us"

    rc_stress_1 = int(lib.b3_async_multiworker_stress(120, 16, 1))
    assert rc_stress_1 == 0
    rc_stress_2 = int(lib.b3_async_multiworker_stress(120, 16, 2))
    assert rc_stress_2 == 0
    rc_stress_4 = int(lib.b3_async_multiworker_stress(80, 16, 4))
    assert rc_stress_4 == 0


@pytest.mark.parametrize("fmt", ALL_HRQ_FMTS)
@pytest.mark.parametrize("act_kind", [0, 1, 2, 3])
def test_async_hrq_bit_exact_parity_all_formats_and_activations(b3_lib, fmt: int, act_kind: int) -> None:
    lib, _ = b3_lib
    hidden_size = 256
    inter_size = 256
    num_experts = 6
    batch_m = 4
    rng = np.random.default_rng(3100 + fmt * 37 + act_kind)

    bundle = _build_experts(lib, fmt, num_experts, hidden_size, inter_size, seed=100 + fmt)
    x = (rng.standard_normal((batch_m, hidden_size)) * 1.6).astype(np.float32)

    tok_ids = np.array([0, 2, 0, 1, 3, 2, 0, 3, 1], dtype=np.int32)
    exp_ids = np.array([5, 1, 2, 4, 0, 5, 0, 3, 2], dtype=np.int32)
    weights = np.array([0.35, 0.60, 0.25, 0.55, 0.70, 0.40, 0.40, 0.30, 0.45], dtype=np.float32)

    out_sync = np.zeros((batch_m, hidden_size), dtype=np.float32)
    assert _call_moe_sync(lib, bundle, x, tok_ids, exp_ids, weights, fmt, hidden_size, inter_size, act_kind, out_sync) == 0

    out_async = np.zeros((batch_m, hidden_size), dtype=np.float32)
    job_id = _call_moe_submit(lib, bundle, x, tok_ids, exp_ids, weights, fmt, hidden_size, inter_size, act_kind, out_async)
    assert job_id > 0
    assert int(lib.b3_hrq_moe_wait(job_id)) == 0

    max_diff = float(np.max(np.abs(out_async - out_sync)))
    assert max_diff == 0.0, f"expected 0.000e+00 diff, got {max_diff:.3e}"
    np.testing.assert_array_equal(out_async, out_sync)

    # Permuting input job order must still produce 0-bit identical PSR accumulation.
    perm = np.array([6, 4, 1, 8, 2, 7, 3, 5, 0], dtype=np.int64)
    out_perm = np.zeros((batch_m, hidden_size), dtype=np.float32)
    job_perm = _call_moe_submit(
        lib,
        bundle,
        x,
        np.ascontiguousarray(tok_ids[perm]),
        np.ascontiguousarray(exp_ids[perm]),
        np.ascontiguousarray(weights[perm]),
        fmt,
        hidden_size,
        inter_size,
        act_kind,
        out_perm,
    )
    assert job_perm > 0
    assert int(lib.b3_hrq_moe_wait(job_perm)) == 0
    np.testing.assert_array_equal(out_perm, out_sync)

    # Verify numerical accuracy against FP32 dequantized reference for all activations including SiTU.
    ref = _ref_moe_fp32(
        x,
        tok_ids,
        exp_ids,
        weights,
        bundle["w_gate_deq"],  # type: ignore[arg-type]
        bundle["w_up_deq"],  # type: ignore[arg-type]
        bundle["w_dn_deq"],  # type: ignore[arg-type]
        act_kind,
    )
    assert _cos_sim(out_async, ref) > 0.985


def test_async_hrq_explicit_pool_empty_and_validation(b3_lib) -> None:
    lib, _ = b3_lib
    hidden_size = 128
    inter_size = 256
    fmt = HRQ_VSHUF_4B
    bundle = _build_experts(lib, fmt, 4, hidden_size, inter_size, seed=404)
    rng = np.random.default_rng(405)
    x = rng.standard_normal((2, hidden_size)).astype(np.float32)
    tok_ids = np.array([0, 1, 0], dtype=np.int32)
    exp_ids = np.array([3, 1, 0], dtype=np.int32)
    weights = np.array([0.4, 0.5, 0.6], dtype=np.float32)

    out_sync = np.zeros((2, hidden_size), dtype=np.float32)
    assert _call_moe_sync(lib, bundle, x, tok_ids, exp_ids, weights, fmt, hidden_size, inter_size, 2, out_sync) == 0

    for n_threads in (1, 2):
        pool_ptr = int(lib.b3_cpu_pool_create(n_threads))
        try:
            out_a = np.zeros((2, hidden_size), dtype=np.float32)
            jid = _call_moe_submit(
                lib, bundle, x, tok_ids, exp_ids, weights, fmt, hidden_size, inter_size, 2, out_a, pool_ptr=pool_ptr
            )
            assert jid > 0
            assert int(lib.b3_hrq_moe_wait(jid)) == 0
            np.testing.assert_array_equal(out_a, out_sync)
        finally:
            lib.b3_cpu_pool_destroy(pool_ptr)

    # Empty job returns job_id == 0 and leaves output buffer untouched.
    base = rng.standard_normal((2, hidden_size)).astype(np.float32)
    out_empty = base.copy()
    empty_tok = np.empty((0,), dtype=np.int32)
    empty_exp = np.empty((0,), dtype=np.int32)
    empty_w = np.empty((0,), dtype=np.float32)
    jid0 = _call_moe_submit(
        lib, bundle, x, empty_tok, empty_exp, empty_w, fmt, hidden_size, inter_size, 0, out_empty
    )
    assert jid0 == 0
    assert int(lib.b3_hrq_moe_poll(0)) == 3
    assert int(lib.b3_hrq_moe_wait(0)) == 0
    np.testing.assert_array_equal(out_empty, base)

    # Invalid act_kind returns -4 synchronously.
    bad_jid = _call_moe_submit(
        lib, bundle, x, tok_ids, exp_ids, weights, fmt, hidden_size, inter_size, 99, out_empty
    )
    assert bad_jid == -4
    assert int(lib.b3_hrq_moe_wait(bad_jid)) == -4


def test_async_hrq_stress_120_rounds_and_concurrent_pipelined_jobs(b3_lib) -> None:
    lib, _ = b3_lib
    hidden_size = 256
    inter_size = 256
    fmt = HRQ_BITPLANE_3B
    bundle = _build_experts(lib, fmt, 6, hidden_size, inter_size, seed=777)
    rng = np.random.default_rng(778)

    x_pool = [rng.standard_normal((3, hidden_size)).astype(np.float32) for _ in range(12)]
    tok_pool = [np.array([0, 2, 1, 0, 2], dtype=np.int32) for _ in range(12)]
    exp_pool = [
        rng.permutation(6)[:5].astype(np.int32)
        for _ in range(12)
    ]
    w_pool = [rng.uniform(0.1, 0.9, size=(5,)).astype(np.float32) for _ in range(12)]
    act_pool = [i % 4 for i in range(12)]

    sync_refs: list[np.ndarray] = []
    for i in range(12):
        ref_out = np.zeros((3, hidden_size), dtype=np.float32)
        rc = _call_moe_sync(
            lib, bundle, x_pool[i], tok_pool[i], exp_pool[i], w_pool[i], fmt, hidden_size, inter_size, act_pool[i], ref_out
        )
        assert rc == 0
        sync_refs.append(ref_out)

    # 120 rapid sequential submit-wait rounds covering wrap-around of the 64-slot ring.
    for r in range(120):
        idx = r % 12
        out_a = np.zeros((3, hidden_size), dtype=np.float32)
        jid = _call_moe_submit(
            lib, bundle, x_pool[idx], tok_pool[idx], exp_pool[idx], w_pool[idx], fmt, hidden_size, inter_size, act_pool[idx], out_a
        )
        assert jid > 0
        assert int(lib.b3_hrq_moe_wait(jid)) == 0
        np.testing.assert_array_equal(out_a, sync_refs[idx])

    # Concurrent multi-job burst: enqueue 12 independent jobs before waiting on any of them.
    for burst in range(8):
        outs = [np.zeros((3, hidden_size), dtype=np.float32) for _ in range(12)]
        jids: list[int] = []
        for i in range(12):
            jid = _call_moe_submit(
                lib, bundle, x_pool[i], tok_pool[i], exp_pool[i], w_pool[i], fmt, hidden_size, inter_size, act_pool[i], outs[i]
            )
            assert jid > 0
            jids.append(jid)

        wait_order = list(reversed(range(12))) if (burst & 1) else [0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11]
        for i in wait_order:
            assert int(lib.b3_hrq_moe_wait(jids[i])) == 0
            np.testing.assert_array_equal(outs[i], sync_refs[i])


def _ref_suffix_propose(history: list[int], max_draft: int) -> list[int]:
    n = len(history)
    if n < 2 or max_draft <= 0:
        return []
    best_len = 0
    best_avail = 0
    best_pos = -1
    for pos in range(n - 2, -1, -1):
        m = 0
        while pos - m >= 0 and history[pos - m] == history[n - 1 - m]:
            m += 1
        if m > 0:
            avail = min(max_draft, n - 1 - pos)
            if m > best_len or (m == best_len and best_avail < max_draft and avail > best_avail):
                best_len = m
                best_avail = avail
                best_pos = pos
    if best_pos < 0:
        return []
    return history[best_pos + 1 : best_pos + 1 + best_avail]


def test_cpu_suffix_propose_exactness_and_latency(b3_lib) -> None:
    lib, _ = b3_lib

    cases: list[tuple[list[int], int]] = [
        ([], 4),
        ([42], 4),
        ([1, 2, 3, 4], 4),
        ([1, 2, 3, 4, 1, 2, 3], 4),
        ([10, 20, 30, 99, 10, 20, 30, 88, 10, 20, 30], 4),
        ([5, 6, 7, 8, 9, 5, 6, 7, 8, 1, 5, 6, 7], 5),
        ([7, 7, 7, 7, 7, 7], 4),
        ([1, 2, 1, 2, 1, 2, 3, 1, 2, 1, 2], 6),
        ([9, 8, 7, 6, 5, 9], 3),
        ([1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3], 0),
    ]

    rng = np.random.default_rng(2026)
    for _ in range(30):
        vocab = int(rng.integers(3, 25))
        length = int(rng.integers(8, 200))
        seq = rng.integers(0, vocab, size=(length,)).tolist()
        cases.append((seq, int(rng.integers(1, 9))))

    # Exercise heap fallback path (history_len > 4096).
    long_seq = rng.integers(0, 1000, size=(5000,)).tolist()
    long_seq[1200:1212] = [101, 202, 303, 404, 505, 606, 707, 808, 909, 1001, 1002, 1003]
    long_seq[-6:] = [101, 202, 303, 404, 505, 606]
    cases.append((long_seq, 6))

    for seq, max_draft in cases:
        hist = np.ascontiguousarray(np.array(seq, dtype=np.int32))
        out_draft = np.full((max(1, max_draft),), -999, dtype=np.int32)
        out_len = np.array([-1], dtype=np.int32)
        rc = int(
            lib.b3_cpu_suffix_propose(
                _np_ptr(hist) if hist.size > 0 else 0,
                int(hist.size),
                int(max_draft),
                _np_ptr(out_draft),
                _np_ptr(out_len),
            )
        )
        assert rc == 0
        got = out_draft[: int(out_len[0])].tolist()
        expected = _ref_suffix_propose(seq, max_draft)
        assert got == expected, f"mismatch for len={len(seq)}, max_draft={max_draft}: got={got}, expected={expected}"

    # Latency check on realistic 2048-token history and adversarial all-equal 2048-token history.
    for label, hist_arr in [
        ("realistic_2048", rng.integers(0, 32000, size=(2048,), dtype=np.int32)),
        ("adversarial_equal_2048", np.full((2048,), 7, dtype=np.int32)),
    ]:
        if label == "realistic_2048":
            hist_arr[500:512] = np.arange(100, 112, dtype=np.int32)
            hist_arr[-6:] = np.arange(100, 106, dtype=np.int32)
        out_draft = np.empty((8,), dtype=np.int32)
        out_len = np.zeros((1,), dtype=np.int32)
        for _ in range(50):
            lib.b3_cpu_suffix_propose(_np_ptr(hist_arr), int(hist_arr.size), 8, _np_ptr(out_draft), _np_ptr(out_len))
        iters = 2000
        t0 = time.perf_counter_ns()
        for _ in range(iters):
            lib.b3_cpu_suffix_propose(_np_ptr(hist_arr), int(hist_arr.size), 8, _np_ptr(out_draft), _np_ptr(out_len))
        t1 = time.perf_counter_ns()
        us_per_call = (t1 - t0) / (iters * 1000.0)
        assert us_per_call < 50.0, f"{label} cpu_suffix_propose too slow: {us_per_call:.2f} us"


def test_cpu_fsm_mask_logits_bit_exact_and_fast(b3_lib) -> None:
    lib, _ = b3_lib
    rng = np.random.default_rng(9090)

    vocab_sizes = [0, 1, 7, 8, 15, 63, 64, 65, 127, 128, 131, 1024, 32003]
    for vocab in vocab_sizes:
        n_bytes = (vocab + 7) // 8
        for mode in ("all_zero", "all_one", "sparse", "dense", "alternating", "random"):
            if mode == "all_zero":
                bitset = np.zeros((max(1, n_bytes),), dtype=np.uint8)
            elif mode == "all_one":
                bitset = np.full((max(1, n_bytes),), 0xFF, dtype=np.uint8)
            elif mode == "sparse":
                bits = (rng.random(vocab) < 0.015).astype(np.uint8)
                bitset = np.packbits(bits, bitorder="little") if vocab > 0 else np.zeros((1,), dtype=np.uint8)
            elif mode == "dense":
                bits = (rng.random(vocab) < 0.985).astype(np.uint8)
                bitset = np.packbits(bits, bitorder="little") if vocab > 0 else np.zeros((1,), dtype=np.uint8)
            elif mode == "alternating":
                bitset = np.full((max(1, n_bytes),), 0xAA, dtype=np.uint8)
            else:
                bitset = rng.integers(0, 256, size=(max(1, n_bytes),), dtype=np.uint8)

            logits = rng.standard_normal((max(1, vocab),)).astype(np.float32)
            if vocab >= 4:
                logits[0] = np.float32(-0.0)
                logits[1] = np.float32(np.inf)
                logits[2] = np.float32(-1e-38)
                logits[3] = np.float32(3.1415927)
            ref = logits[:vocab].copy()
            if vocab > 0:
                unpacked = np.unpackbits(bitset, bitorder="little")[:vocab].astype(bool)
                ref[~unpacked] = np.float32(-np.inf)

            rc = int(
                lib.b3_cpu_fsm_mask_logits(
                    _np_ptr(logits) if vocab > 0 else 0,
                    vocab,
                    _np_ptr(bitset) if vocab > 0 else 0,
                )
            )
            assert rc == 0
            if vocab > 0:
                got_u32 = logits[:vocab].view(np.uint32)
                ref_u32 = ref.view(np.uint32)
                np.testing.assert_array_equal(got_u32, ref_u32)

    # Throughput check on 128K vocab sparse JSON bitmask.
    vocab_big = 128256
    logits_big = rng.standard_normal((vocab_big,)).astype(np.float32)
    bits_big = (rng.random(vocab_big) < 0.02).astype(np.uint8)
    bitset_big = np.ascontiguousarray(np.packbits(bits_big, bitorder="little"))
    for _ in range(10):
        lib.b3_cpu_fsm_mask_logits(_np_ptr(logits_big), vocab_big, _np_ptr(bitset_big))
    iters = 200
    t0 = time.perf_counter_ns()
    for _ in range(iters):
        lib.b3_cpu_fsm_mask_logits(_np_ptr(logits_big), vocab_big, _np_ptr(bitset_big))
    t1 = time.perf_counter_ns()
    us_big = (t1 - t0) / (iters * 1000.0)
    assert math.isfinite(us_big) and us_big < 500.0, f"cpu_fsm_mask_logits too slow: {us_big:.2f} us"
