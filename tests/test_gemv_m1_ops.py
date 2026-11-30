from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mate._bridge import get_max_gpu_ops
from mate.linear import (
    TrellisLinear,
    _build_state_vals_1024,
    _fwht_torch_subspace,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
GEMV_MOJO_PATH = REPO_ROOT / "max_ops" / "gemv_m1_ops.mojo"
MATE_OPS_MOJO_PATH = REPO_ROOT / "max_ops" / "mate_ops.mojo"

REQUIRED_SHAPES = [
    (512, 512, 128),
    (576, 1536, 64),
    (1024, 2048, 128),
    (256, 1024, 128),
]


def _find_mojo_bin() -> Path:
    venv_mojo = Path(sys.executable).parent / "mojo"
    if venv_mojo.is_file():
        return venv_mojo
    found = shutil.which("mojo")
    if found:
        return Path(found)
    raise RuntimeError("mojo compiler not found")


def _write_max_typecheck_stubs(stub_root: Path) -> None:
    """Create minimal MAX 26.7 stub modules so Mojo 1.2 compiles gemv_m1_ops.mojo without MAX."""
    (stub_root / "max" / "gpu" / "host").mkdir(parents=True, exist_ok=True)
    (stub_root / "max" / "gpu" / "memory").mkdir(parents=True, exist_ok=True)
    (stub_root / "max" / "gpu" / "primitives" / "warp").mkdir(parents=True, exist_ok=True)
    (stub_root / "max" / "gpu" / "primitives" / "grid_controls").mkdir(parents=True, exist_ok=True)
    (stub_root / "max" / "gpu" / "intrinsics").mkdir(parents=True, exist_ok=True)
    (stub_root / "extensibility").mkdir(parents=True, exist_ok=True)

    (stub_root / "max" / "__init__.mojo").write_text("", encoding="ascii")
    (stub_root / "max" / "gpu" / "primitives" / "__init__.mojo").write_text("", encoding="ascii")
    (stub_root / "max" / "gpu" / "memory" / "__init__.mojo").write_text(
        "from std.memory import AddressSpace\n",
        encoding="ascii",
    )
    (stub_root / "max" / "gpu" / "primitives" / "warp" / "__init__.mojo").write_text(
        """
def shuffle_down(val: SIMD, offset: UInt32) -> type_of(val):
    return val


def shuffle_idx(val: SIMD, offset: UInt32) -> type_of(val):
    return val


def shuffle_xor(val: SIMD, offset: UInt32) -> type_of(val):
    return val
""",
        encoding="ascii",
    )
    (stub_root / "max" / "gpu" / "primitives" / "grid_controls" / "__init__.mojo").write_text(
        """
@fieldwise_init
struct PDLLevel(Copyable, Movable, TrivialRegisterPassable):
    var _val: Int32
    comptime OVERLAP_AT_BEGINNING = PDLLevel(1)
    comptime OVERLAP_AT_END = PDLLevel(2)


def wait_on_dependent_grids():
    pass


def launch_dependent_grids():
    pass


def pdl_launch_attributes(level: PDLLevel = PDLLevel.OVERLAP_AT_BEGINNING) -> Int32:
    return level._val


struct PDL:
    def __init__(out self):
        pass

    def __enter__(self):
        wait_on_dependent_grids()

    def __exit__(self):
        launch_dependent_grids()
""",
        encoding="ascii",
    )
    (stub_root / "max" / "gpu" / "intrinsics" / "__init__.mojo").write_text(
        """
def byte_permute(a: UInt32, b: UInt32, c: UInt32) -> UInt32:
    var combined = UInt64(a) | (UInt64(b) << UInt64(32))
    var out = UInt32(0)
    comptime for i in range(4):
        var sel = (c >> UInt32(i * 4)) & UInt32(0x7)
        var byte_val = UInt32((combined >> UInt64(sel * UInt32(8))) & UInt64(0xFF))
        out |= byte_val << UInt32(i * 8)
    return out


def lop[lut: Int32](a: UInt32, b: UInt32, c: UInt32) -> UInt32:
    var out = UInt32(0)
    comptime if (lut & 0x01) != 0:
        out |= (~a) & (~b) & (~c)
    comptime if (lut & 0x02) != 0:
        out |= (~a) & (~b) & c
    comptime if (lut & 0x04) != 0:
        out |= (~a) & b & (~c)
    comptime if (lut & 0x08) != 0:
        out |= (~a) & b & c
    comptime if (lut & 0x10) != 0:
        out |= a & (~b) & (~c)
    comptime if (lut & 0x20) != 0:
        out |= a & (~b) & c
    comptime if (lut & 0x40) != 0:
        out |= a & b & (~c)
    comptime if (lut & 0x80) != 0:
        out |= a & b & c
    return out
""",
        encoding="ascii",
    )
    (stub_root / "max" / "gpu" / "__init__.mojo").write_text(
        """
struct _Dim3:
    var x: UInt
    var y: UInt
    var z: UInt

    def __init__(out self):
        self.x = 0
        self.y = 0
        self.z = 0


comptime block_idx = _Dim3()
comptime block_dim = _Dim3()
comptime thread_idx = _Dim3()


def barrier():
    pass
""",
        encoding="ascii",
    )
    (stub_root / "max" / "gpu" / "host" / "info.mojo").write_text(
        """
def is_cpu[target: StaticString]() -> Bool:
    return target == "cpu"


def is_gpu[target: StaticString]() -> Bool:
    return target != "cpu"
""",
        encoding="ascii",
    )
    (stub_root / "max" / "gpu" / "host" / "__init__.mojo").write_text(
        """
struct DeviceContext:
    def __init__(out self):
        pass

    def enqueue_function[
        T: AnyType, //, func: T, *Ts: AnyType, G: AnyType, B: AnyType
    ](self, *args: *Ts, grid_dim: G, block_dim: B) raises:
        pass
""",
        encoding="ascii",
    )
    (stub_root / "extensibility" / "__init__.mojo").write_text(
        """
from std.memory import Pointer


trait Input:
    pass


trait Output:
    pass


trait Tensor:
    pass


struct _TileTensor(Copyable, Movable):
    var ptr: Pointer[UInt8, MutUntrackedOrigin]

    def __init__(out self, ptr: Pointer[UInt8, MutUntrackedOrigin]):
        self.ptr = ptr

    def __copyinit__(out self, copy: Self):
        self.ptr = copy.ptr

    def __moveinit__(out self, deinit take: Self):
        self.ptr = take.ptr

    def dim[i: Int](self) -> Int:
        return 0


trait TileTensorable:
    def to_tile_tensor(self) -> _TileTensor: ...
""",
        encoding="ascii",
    )


def _make_gemv_inputs(
    tl: TrellisLinear, x: torch.Tensor, *, use_lut64: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x2d = x.reshape(-1, tl.in_features).to(torch.float32).contiguous()
    if tl.padded_in > tl.in_features:
        x_in = F.pad(x2d, (0, tl.padded_in - tl.in_features)).contiguous()
    else:
        x_in = x2d
    x_rot = _fwht_torch_subspace(
        x_in, tl.signs_in, tl.subspace_dim, inverse=False
    ).contiguous()
    if use_lut64 or tl.trellis_depth > 10:
        sv = tl.lut_f32.to(torch.float32).contiguous()
    else:
        sv = _build_state_vals_1024(
            tl.lut_f32, tl.trellis_depth, tl.a0, tl.a1
        ).contiguous()
    cfg = torch.tensor(
        [
            tl.bits,
            tl.trellis_depth,
            tl.a0,
            tl.a1,
            tl.out_features,
            tl.padded_in,
            tl.subspace_dim,
        ],
        dtype=torch.int32,
        device=x.device,
    ).contiguous()
    return x_rot, sv, cfg


@pytest.fixture(scope="module")
def gemv_m1_cpu_lib(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    """Compile max_ops/gemv_m1_ops.mojo (GPU + CPU paths) with Mojo 1.2 and load C-ABI."""
    tmp_dir = tmp_path_factory.mktemp("gemv_m1_mojo_build")
    _write_max_typecheck_stubs(tmp_dir)

    src_text = GEMV_MOJO_PATH.read_text(encoding="ascii")
    # Strip only the MAX compiler decorator while keeping all GPU/CPU kernel code intact.
    stripped = (
        "\n".join(
            line
            for line in src_text.splitlines()
            if not line.strip().startswith("@extensibility.register(")
        )
        + "\n"
    )
    # Force Mojo 1.2 instantiation of GPU kernel and both CPU/GPU op execute branches.
    stripped += """
struct _StubTensor(Input, Output, Tensor, TileTensorable):
    var _tt: extensibility._TileTensor

    def __init__(out self, ptr: Pointer[UInt8, MutUntrackedOrigin]):
        self._tt = extensibility._TileTensor(ptr)

    def to_tile_tensor(self) -> extensibility._TileTensor:
        return self._tt.copy()


@export("mate_gemv_m1_typecheck_gpu")
def _typecheck_gpu_kernel(
    x_rot: Pointer[Float32, ImmutAnyOrigin],
    packed: Pointer[UInt8, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    state_vals: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    batch_m: Int64,
    out_n: Int64,
    in_k: Int64,
    sv_len: Int64,
) abi("C"):
    trellis_gemv_m1_gpu_kernel(
        x_rot, packed, tile_scales, state_vals, cfg, y_out, batch_m, out_n, in_k, sv_len
    )


@export("mate_gemv_m1_typecheck_op_execute")
def _typecheck_op_execute(raw: Pointer[UInt8, MutUntrackedOrigin]) abi("C"):
    var t = _StubTensor(raw)
    var ctx = DeviceContext()
    try:
        MateTrellisGemvM1Op.execute["cpu"](t, t, t, t, t, t, ctx)
        MateTrellisGemvM1Op.execute["gpu"](t, t, t, t, t, t, ctx)
    except:
        pass


@export("mate_trellis_gemv_m1_cpu_svlen")
def _gemv_m1_cpu_svlen(
    y_out: Pointer[Float32, MutAnyOrigin],
    x_rot: Pointer[Float32, ImmutAnyOrigin],
    packed: Pointer[UInt8, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    state_vals: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
    batch_m: Int64,
    sv_len: Int64,
) abi("C"):
    _trellis_gemv_m1_cpu(
        x_rot, packed, tile_scales, state_vals, cfg, y_out, Int(batch_m), Int(sv_len)
    )


@always_inline
def _emul_decode_w[USE_LUT64: Bool, m_lut: MutOrigin](
    q_u32: UInt32,
    a0: UInt32,
    a1: UInt32,
    lut_lo_lanes: Pointer[Float32, m_lut],
    lut_hi_lanes: Pointer[Float32, m_lut],
    state_vals: Pointer[Float32, ImmutAnyOrigin],
) -> Float32:
    comptime if USE_LUT64:
        # Exact emulation of 2-register per-lane warp shuffle_idx 64-entry LUT.
        var x0 = ((q_u32 * a0) & UInt32(0xFFFF)) >> UInt32(10)
        var x1 = ((q_u32 * a1) & UInt32(0xFFFF)) >> UInt32(10)
        var idx = x0 + x1
        var is_neg = idx >= UInt32(64)
        var lut_idx = (UInt32(126) - idx) if is_neg else idx
        var src_lane = Int(lut_idx & UInt32(31))
        var v_lo = lut_lo_lanes.unsafe_load(src_lane)
        var v_hi = lut_hi_lanes.unsafe_load(src_lane)
        var val = v_hi if (lut_idx >= UInt32(32)) else v_lo
        return -val if is_neg else val
    else:
        return state_vals.unsafe_load(Int(q_u32))


def _emulate_staged_warp[
    TILE_ROWS: Int, SUBSPACE_DIM: Int, BITS: Int, M_CHUNK: Int, USE_LUT64: Bool
](
    x_rot: Pointer[Float32, ImmutAnyOrigin],
    packed_u32: Pointer[UInt32, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    state_vals: Pointer[Float32, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    batch_m: Int,
    out_features: Int,
    padded_in: Int,
    trellis_depth: Int,
    a0: UInt32,
    a1: UInt32,
):
    comptime WORDS_PER_TILE = 8 * BITS
    comptime STRIDE_U32 = WORDS_PER_TILE + 1
    comptime STAGE_TILES = 32 if BITS <= 4 else 16
    comptime ROW_WORDS = WORDS_PER_TILE // TILE_ROWS

    var n_groups = padded_in // SUBSPACE_DIM
    var total_blocks = (out_features + TILE_ROWS - 1) // TILE_ROWS
    var m_bits = trellis_depth - BITS
    var u_mask = UInt32((1 << trellis_depth) - 1)
    var need4 = m_bits + 4 * BITS

    var sh_warp = stack_allocation[GEMV_WARP_PACKED_U32, UInt32]()
    var lane_acc0 = stack_allocation[GEMV_WARP_SIZE * M_CHUNK, Float32]()
    var lane_acc1 = stack_allocation[GEMV_WARP_SIZE * M_CHUNK, Float32]()
    var lane_acc2 = stack_allocation[GEMV_WARP_SIZE * M_CHUNK, Float32]()
    var lane_acc3 = stack_allocation[GEMV_WARP_SIZE * M_CHUNK, Float32]()
    var lut_lo_lanes = stack_allocation[GEMV_WARP_SIZE, Float32]()
    var lut_hi_lanes = stack_allocation[GEMV_WARP_SIZE, Float32]()

    comptime if USE_LUT64:
        for lane in range(GEMV_WARP_SIZE):
            lut_lo_lanes.unsafe_store(lane, state_vals.unsafe_load(lane))
            lut_hi_lanes.unsafe_store(lane, state_vals.unsafe_load(lane + 32))

    for p in range(total_blocks):
        var row_base = p * TILE_ROWS
        var has_r1 = (row_base + 1) < out_features
        var has_r2 = (row_base + 2) < out_features
        var has_r3 = (row_base + 3) < out_features

        var m_base = 0
        while m_base < batch_m:
            var m_cnt = batch_m - m_base
            if m_cnt > M_CHUNK:
                m_cnt = M_CHUNK

            for lane in range(GEMV_WARP_SIZE):
                lane_acc0.unsafe_store[width=M_CHUNK](lane * M_CHUNK, SIMD[DType.float32, M_CHUNK](0.0))
                lane_acc1.unsafe_store[width=M_CHUNK](lane * M_CHUNK, SIMD[DType.float32, M_CHUNK](0.0))
                lane_acc2.unsafe_store[width=M_CHUNK](lane * M_CHUNK, SIMD[DType.float32, M_CHUNK](0.0))
                lane_acc3.unsafe_store[width=M_CHUNK](lane * M_CHUNK, SIMD[DType.float32, M_CHUNK](0.0))

            var g_base = 0
            while g_base < n_groups:
                var n_stage = n_groups - g_base
                if n_stage > STAGE_TILES:
                    n_stage = STAGE_TILES
                var base_u32 = (p * n_groups + g_base) * WORDS_PER_TILE
                for lane in range(GEMV_WARP_SIZE):
                    _stage_packed_warp[BITS](packed_u32, sh_warp, base_u32, n_stage, lane)

                for lane in range(GEMV_WARP_SIZE):
                    var active = lane < n_stage
                    var safe_lane = lane if active else 0
                    var g = g_base + safe_lane
                    var scale = tile_scales.unsafe_load(p * n_groups + g) if active else Float32(0.0)
                    var col_off = g * SUBSPACE_DIM
                    var sh_tile = sh_warp.unsafe_offset(safe_lane * STRIDE_U32)

                    var w_last = sh_tile.unsafe_load(WORDS_PER_TILE - 1)
                    var st0 = Int(w_last >> UInt32(32 - m_bits)) if m_bits > 0 else 0
                    var bb0 = UInt64(st0)
                    var w_r0_end = sh_tile.unsafe_load(ROW_WORDS - 1)
                    var st1 = Int(w_r0_end >> UInt32(32 - m_bits)) if m_bits > 0 else 0
                    var bb1 = UInt64(st1)
                    var avail = m_bits
                    var w_local = 0

                    comptime if TILE_ROWS == 2:
                        var dot0 = SIMD[DType.float32, M_CHUNK](0.0)
                        var dot1 = SIMD[DType.float32, M_CHUNK](0.0)
                        var c = 0
                        while c < SUBSPACE_DIM:
                            if avail < need4 and w_local < ROW_WORDS:
                                var sh_amt = UInt64(avail)
                                bb0 |= UInt64(sh_tile.unsafe_load(w_local)) << sh_amt
                                bb1 |= UInt64(sh_tile.unsafe_load(ROW_WORDS + w_local)) << sh_amt
                                avail += 32
                                w_local += 1
                            var lo0 = UInt32(bb0)
                            bb0 >>= UInt64(4 * BITS)
                            var lo1 = UInt32(bb1)
                            bb1 >>= UInt64(4 * BITS)
                            avail -= 4 * BITS

                            var w00 = _emul_decode_w[USE_LUT64](lo0 & u_mask, a0, a1, lut_lo_lanes, lut_hi_lanes, state_vals)
                            var w01 = _emul_decode_w[USE_LUT64]((lo0 >> UInt32(BITS)) & u_mask, a0, a1, lut_lo_lanes, lut_hi_lanes, state_vals)
                            var w02 = _emul_decode_w[USE_LUT64]((lo0 >> UInt32(2 * BITS)) & u_mask, a0, a1, lut_lo_lanes, lut_hi_lanes, state_vals)
                            var w03 = _emul_decode_w[USE_LUT64]((lo0 >> UInt32(3 * BITS)) & u_mask, a0, a1, lut_lo_lanes, lut_hi_lanes, state_vals)
                            var w10 = Float32(0.0)
                            var w11 = Float32(0.0)
                            var w12 = Float32(0.0)
                            var w13 = Float32(0.0)
                            if has_r1:
                                w10 = _emul_decode_w[USE_LUT64](lo1 & u_mask, a0, a1, lut_lo_lanes, lut_hi_lanes, state_vals)
                                w11 = _emul_decode_w[USE_LUT64]((lo1 >> UInt32(BITS)) & u_mask, a0, a1, lut_lo_lanes, lut_hi_lanes, state_vals)
                                w12 = _emul_decode_w[USE_LUT64]((lo1 >> UInt32(2 * BITS)) & u_mask, a0, a1, lut_lo_lanes, lut_hi_lanes, state_vals)
                                w13 = _emul_decode_w[USE_LUT64]((lo1 >> UInt32(3 * BITS)) & u_mask, a0, a1, lut_lo_lanes, lut_hi_lanes, state_vals)
                            comptime for k in range(M_CHUNK):
                                if k < m_cnt:
                                    var xv = x_rot.unsafe_load[width=4]((m_base + k) * padded_in + col_off + c)
                                    dot0[k] += xv[0] * w00 + xv[1] * w01 + xv[2] * w02 + xv[3] * w03
                                    if has_r1:
                                        dot1[k] += xv[0] * w10 + xv[1] * w11 + xv[2] * w12 + xv[3] * w13
                            c += 4
                        lane_acc0.unsafe_store[width=M_CHUNK](
                            lane * M_CHUNK, lane_acc0.unsafe_load[width=M_CHUNK](lane * M_CHUNK) + dot0 * scale
                        )
                        if has_r1:
                            lane_acc1.unsafe_store[width=M_CHUNK](
                                lane * M_CHUNK, lane_acc1.unsafe_load[width=M_CHUNK](lane * M_CHUNK) + dot1 * scale
                            )
                    else:
                        var w_r1_end = sh_tile.unsafe_load(2 * ROW_WORDS - 1)
                        var st2 = Int(w_r1_end >> UInt32(32 - m_bits)) if m_bits > 0 else 0
                        var bb2 = UInt64(st2)
                        var w_r2_end = sh_tile.unsafe_load(3 * ROW_WORDS - 1)
                        var st3 = Int(w_r2_end >> UInt32(32 - m_bits)) if m_bits > 0 else 0
                        var bb3 = UInt64(st3)
                        var dot0 = SIMD[DType.float32, M_CHUNK](0.0)
                        var dot1 = SIMD[DType.float32, M_CHUNK](0.0)
                        var dot2 = SIMD[DType.float32, M_CHUNK](0.0)
                        var dot3 = SIMD[DType.float32, M_CHUNK](0.0)
                        var c = 0
                        while c < SUBSPACE_DIM:
                            if avail < need4 and w_local < ROW_WORDS:
                                var sh_amt = UInt64(avail)
                                bb0 |= UInt64(sh_tile.unsafe_load(w_local)) << sh_amt
                                bb1 |= UInt64(sh_tile.unsafe_load(ROW_WORDS + w_local)) << sh_amt
                                bb2 |= UInt64(sh_tile.unsafe_load(2 * ROW_WORDS + w_local)) << sh_amt
                                bb3 |= UInt64(sh_tile.unsafe_load(3 * ROW_WORDS + w_local)) << sh_amt
                                avail += 32
                                w_local += 1
                            var lo0 = UInt32(bb0)
                            bb0 >>= UInt64(4 * BITS)
                            var lo1 = UInt32(bb1)
                            bb1 >>= UInt64(4 * BITS)
                            var lo2 = UInt32(bb2)
                            bb2 >>= UInt64(4 * BITS)
                            var lo3 = UInt32(bb3)
                            bb3 >>= UInt64(4 * BITS)
                            avail -= 4 * BITS

                            var w00 = _emul_decode_w[USE_LUT64](lo0 & u_mask, a0, a1, lut_lo_lanes, lut_hi_lanes, state_vals)
                            var w01 = _emul_decode_w[USE_LUT64]((lo0 >> UInt32(BITS)) & u_mask, a0, a1, lut_lo_lanes, lut_hi_lanes, state_vals)
                            var w02 = _emul_decode_w[USE_LUT64]((lo0 >> UInt32(2 * BITS)) & u_mask, a0, a1, lut_lo_lanes, lut_hi_lanes, state_vals)
                            var w03 = _emul_decode_w[USE_LUT64]((lo0 >> UInt32(3 * BITS)) & u_mask, a0, a1, lut_lo_lanes, lut_hi_lanes, state_vals)
                            var w10 = Float32(0.0)
                            var w11 = Float32(0.0)
                            var w12 = Float32(0.0)
                            var w13 = Float32(0.0)
                            if has_r1:
                                w10 = _emul_decode_w[USE_LUT64](lo1 & u_mask, a0, a1, lut_lo_lanes, lut_hi_lanes, state_vals)
                                w11 = _emul_decode_w[USE_LUT64]((lo1 >> UInt32(BITS)) & u_mask, a0, a1, lut_lo_lanes, lut_hi_lanes, state_vals)
                                w12 = _emul_decode_w[USE_LUT64]((lo1 >> UInt32(2 * BITS)) & u_mask, a0, a1, lut_lo_lanes, lut_hi_lanes, state_vals)
                                w13 = _emul_decode_w[USE_LUT64]((lo1 >> UInt32(3 * BITS)) & u_mask, a0, a1, lut_lo_lanes, lut_hi_lanes, state_vals)
                            var w20 = Float32(0.0)
                            var w21 = Float32(0.0)
                            var w22 = Float32(0.0)
                            var w23 = Float32(0.0)
                            if has_r2:
                                w20 = _emul_decode_w[USE_LUT64](lo2 & u_mask, a0, a1, lut_lo_lanes, lut_hi_lanes, state_vals)
                                w21 = _emul_decode_w[USE_LUT64]((lo2 >> UInt32(BITS)) & u_mask, a0, a1, lut_lo_lanes, lut_hi_lanes, state_vals)
                                w22 = _emul_decode_w[USE_LUT64]((lo2 >> UInt32(2 * BITS)) & u_mask, a0, a1, lut_lo_lanes, lut_hi_lanes, state_vals)
                                w23 = _emul_decode_w[USE_LUT64]((lo2 >> UInt32(3 * BITS)) & u_mask, a0, a1, lut_lo_lanes, lut_hi_lanes, state_vals)
                            var w30 = Float32(0.0)
                            var w31 = Float32(0.0)
                            var w32 = Float32(0.0)
                            var w33 = Float32(0.0)
                            if has_r3:
                                w30 = _emul_decode_w[USE_LUT64](lo3 & u_mask, a0, a1, lut_lo_lanes, lut_hi_lanes, state_vals)
                                w31 = _emul_decode_w[USE_LUT64]((lo3 >> UInt32(BITS)) & u_mask, a0, a1, lut_lo_lanes, lut_hi_lanes, state_vals)
                                w32 = _emul_decode_w[USE_LUT64]((lo3 >> UInt32(2 * BITS)) & u_mask, a0, a1, lut_lo_lanes, lut_hi_lanes, state_vals)
                                w33 = _emul_decode_w[USE_LUT64]((lo3 >> UInt32(3 * BITS)) & u_mask, a0, a1, lut_lo_lanes, lut_hi_lanes, state_vals)
                            comptime for k in range(M_CHUNK):
                                if k < m_cnt:
                                    var xv = x_rot.unsafe_load[width=4]((m_base + k) * padded_in + col_off + c)
                                    dot0[k] += xv[0] * w00 + xv[1] * w01 + xv[2] * w02 + xv[3] * w03
                                    if has_r1:
                                        dot1[k] += xv[0] * w10 + xv[1] * w11 + xv[2] * w12 + xv[3] * w13
                                    if has_r2:
                                        dot2[k] += xv[0] * w20 + xv[1] * w21 + xv[2] * w22 + xv[3] * w23
                                    if has_r3:
                                        dot3[k] += xv[0] * w30 + xv[1] * w31 + xv[2] * w32 + xv[3] * w33
                            c += 4
                        lane_acc0.unsafe_store[width=M_CHUNK](
                            lane * M_CHUNK, lane_acc0.unsafe_load[width=M_CHUNK](lane * M_CHUNK) + dot0 * scale
                        )
                        if has_r1:
                            lane_acc1.unsafe_store[width=M_CHUNK](
                                lane * M_CHUNK, lane_acc1.unsafe_load[width=M_CHUNK](lane * M_CHUNK) + dot1 * scale
                            )
                        if has_r2:
                            lane_acc2.unsafe_store[width=M_CHUNK](
                                lane * M_CHUNK, lane_acc2.unsafe_load[width=M_CHUNK](lane * M_CHUNK) + dot2 * scale
                            )
                        if has_r3:
                            lane_acc3.unsafe_store[width=M_CHUNK](
                                lane * M_CHUNK, lane_acc3.unsafe_load[width=M_CHUNK](lane * M_CHUNK) + dot3 * scale
                            )

                g_base += STAGE_TILES

            # Exact shuffle_down tree reduction emulation (offsets 16, 8, 4, 2, 1).
            var stride = 16
            while stride > 0:
                for lane in range(stride):
                    lane_acc0.unsafe_store[width=M_CHUNK](
                        lane * M_CHUNK,
                        lane_acc0.unsafe_load[width=M_CHUNK](lane * M_CHUNK)
                        + lane_acc0.unsafe_load[width=M_CHUNK]((lane + stride) * M_CHUNK),
                    )
                    if has_r1:
                        lane_acc1.unsafe_store[width=M_CHUNK](
                            lane * M_CHUNK,
                            lane_acc1.unsafe_load[width=M_CHUNK](lane * M_CHUNK)
                            + lane_acc1.unsafe_load[width=M_CHUNK]((lane + stride) * M_CHUNK),
                        )
                    comptime if TILE_ROWS == 4:
                        if has_r2:
                            lane_acc2.unsafe_store[width=M_CHUNK](
                                lane * M_CHUNK,
                                lane_acc2.unsafe_load[width=M_CHUNK](lane * M_CHUNK)
                                + lane_acc2.unsafe_load[width=M_CHUNK]((lane + stride) * M_CHUNK),
                            )
                        if has_r3:
                            lane_acc3.unsafe_store[width=M_CHUNK](
                                lane * M_CHUNK,
                                lane_acc3.unsafe_load[width=M_CHUNK](lane * M_CHUNK)
                                + lane_acc3.unsafe_load[width=M_CHUNK]((lane + stride) * M_CHUNK),
                            )
                stride >>= 1

            var r0 = lane_acc0.unsafe_load[width=M_CHUNK](0)
            comptime for k in range(M_CHUNK):
                if k < m_cnt:
                    y_out.unsafe_store((m_base + k) * out_features + row_base, r0[k])
            if has_r1:
                var r1 = lane_acc1.unsafe_load[width=M_CHUNK](0)
                comptime for k in range(M_CHUNK):
                    if k < m_cnt:
                        y_out.unsafe_store((m_base + k) * out_features + row_base + 1, r1[k])
            comptime if TILE_ROWS == 4:
                if has_r2:
                    var r2 = lane_acc2.unsafe_load[width=M_CHUNK](0)
                    comptime for k in range(M_CHUNK):
                        if k < m_cnt:
                            y_out.unsafe_store((m_base + k) * out_features + row_base + 2, r2[k])
                if has_r3:
                    var r3 = lane_acc3.unsafe_load[width=M_CHUNK](0)
                    comptime for k in range(M_CHUNK):
                        if k < m_cnt:
                            y_out.unsafe_store((m_base + k) * out_features + row_base + 3, r3[k])

            m_base += M_CHUNK


def _dispatch_emul_m[TILE_ROWS: Int, SUBSPACE_DIM: Int, BITS: Int, USE_LUT64: Bool](
    x_rot: Pointer[Float32, ImmutAnyOrigin],
    packed_u32: Pointer[UInt32, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    state_vals: Pointer[Float32, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    batch_m: Int,
    out_features: Int,
    padded_in: Int,
    trellis_depth: Int,
    a0: UInt32,
    a1: UInt32,
):
    if batch_m == 1:
        _emulate_staged_warp[TILE_ROWS, SUBSPACE_DIM, BITS, 1, USE_LUT64](
            x_rot, packed_u32, tile_scales, state_vals, y_out,
            batch_m, out_features, padded_in, trellis_depth, a0, a1,
        )
    elif batch_m <= 4:
        _emulate_staged_warp[TILE_ROWS, SUBSPACE_DIM, BITS, 4, USE_LUT64](
            x_rot, packed_u32, tile_scales, state_vals, y_out,
            batch_m, out_features, padded_in, trellis_depth, a0, a1,
        )
    else:
        comptime if TILE_ROWS == 2:
            _emulate_staged_warp[TILE_ROWS, SUBSPACE_DIM, BITS, 8, USE_LUT64](
                x_rot, packed_u32, tile_scales, state_vals, y_out,
                batch_m, out_features, padded_in, trellis_depth, a0, a1,
            )
        else:
            _emulate_staged_warp[TILE_ROWS, SUBSPACE_DIM, BITS, 4, USE_LUT64](
                x_rot, packed_u32, tile_scales, state_vals, y_out,
                batch_m, out_features, padded_in, trellis_depth, a0, a1,
            )


def _dispatch_emul_bits[TILE_ROWS: Int, SUBSPACE_DIM: Int, USE_LUT64: Bool](
    x_rot: Pointer[Float32, ImmutAnyOrigin],
    packed_u32: Pointer[UInt32, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    state_vals: Pointer[Float32, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    batch_m: Int,
    out_features: Int,
    padded_in: Int,
    bits: Int,
    trellis_depth: Int,
    a0: UInt32,
    a1: UInt32,
):
    if bits == 2:
        _dispatch_emul_m[TILE_ROWS, SUBSPACE_DIM, 2, USE_LUT64](
            x_rot, packed_u32, tile_scales, state_vals, y_out,
            batch_m, out_features, padded_in, trellis_depth, a0, a1,
        )
    elif bits == 3:
        _dispatch_emul_m[TILE_ROWS, SUBSPACE_DIM, 3, USE_LUT64](
            x_rot, packed_u32, tile_scales, state_vals, y_out,
            batch_m, out_features, padded_in, trellis_depth, a0, a1,
        )
    else:
        _dispatch_emul_m[TILE_ROWS, SUBSPACE_DIM, 4, USE_LUT64](
            x_rot, packed_u32, tile_scales, state_vals, y_out,
            batch_m, out_features, padded_in, trellis_depth, a0, a1,
        )


@export("mate_gemv_m1_verify_staged_warp")
def _verify_staged_warp(
    y_out: Pointer[Float32, MutAnyOrigin],
    x_rot: Pointer[Float32, ImmutAnyOrigin],
    packed: Pointer[UInt8, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    state_vals: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
    batch_m: Int64,
    sv_len: Int64,
) abi("C"):
    var bits = Int(cfg.unsafe_load(0))
    var trellis_depth = Int(cfg.unsafe_load(1))
    var a0 = UInt32(cfg.unsafe_load(2)) & UInt32(0xFFFF)
    var a1 = UInt32(cfg.unsafe_load(3)) & UInt32(0xFFFF)
    var out_features = Int(cfg.unsafe_load(4))
    var padded_in = Int(cfg.unsafe_load(5))
    var subspace_dim = Int(cfg.unsafe_load(6))
    var packed_u32 = packed.unsafe_bitcast[UInt32]()
    var use_lut64 = (Int(sv_len) == GEMV_LUT64_LEN) or (trellis_depth > 10)
    if use_lut64:
        if subspace_dim == 128:
            _dispatch_emul_bits[2, 128, True](
                x_rot, packed_u32, tile_scales, state_vals, y_out,
                Int(batch_m), out_features, padded_in, bits, trellis_depth, a0, a1,
            )
        else:
            _dispatch_emul_bits[4, 64, True](
                x_rot, packed_u32, tile_scales, state_vals, y_out,
                Int(batch_m), out_features, padded_in, bits, trellis_depth, a0, a1,
            )
    else:
        if subspace_dim == 128:
            _dispatch_emul_bits[2, 128, False](
                x_rot, packed_u32, tile_scales, state_vals, y_out,
                Int(batch_m), out_features, padded_in, bits, trellis_depth, a0, a1,
            )
        else:
            _dispatch_emul_bits[4, 64, False](
                x_rot, packed_u32, tile_scales, state_vals, y_out,
                Int(batch_m), out_features, padded_in, bits, trellis_depth, a0, a1,
            )
"""
    shim_src = tmp_dir / "gemv_m1_verify.mojo"
    shim_src.write_text(stripped, encoding="ascii")
    so_path = tmp_dir / "libgemv_m1_verify.so"

    mojo_bin = _find_mojo_bin()
    cmd = [
        str(mojo_bin),
        "build",
        "--emit",
        "shared-lib",
        "-O3",
        "-I",
        str(tmp_dir),
        str(shim_src),
        "-o",
        str(so_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, (
        f"Mojo compilation failed (rc={proc.returncode}):\n{proc.stderr}"
    )
    assert so_path.is_file()

    lib = ctypes.CDLL(str(so_path))
    vp = ctypes.c_void_p
    i64 = ctypes.c_int64
    lib.mate_trellis_gemv_m1_cpu.argtypes = [vp, vp, vp, vp, vp, vp, i64]
    lib.mate_trellis_gemv_m1_cpu.restype = None
    lib.mate_trellis_gemv_m1_cpu_svlen.argtypes = [vp, vp, vp, vp, vp, vp, i64, i64]
    lib.mate_trellis_gemv_m1_cpu_svlen.restype = None
    lib.mate_gemv_m1_verify_staged_warp.argtypes = [vp, vp, vp, vp, vp, vp, i64, i64]
    lib.mate_gemv_m1_verify_staged_warp.restype = None
    assert hasattr(lib, "mate_gemv_m1_typecheck_gpu")
    assert hasattr(lib, "mate_gemv_m1_typecheck_op_execute")
    return lib


def _call_mojo_gemv_cpu(
    lib: ctypes.CDLL,
    tl: TrellisLinear,
    x: torch.Tensor,
    *,
    use_lut64: bool = False,
) -> torch.Tensor:
    x_rot, sv, cfg = _make_gemv_inputs(tl, x, use_lut64=use_lut64)
    batch_m = x_rot.shape[0]
    y_out = torch.empty((batch_m, tl.out_features), dtype=torch.float32)
    if use_lut64:
        lib.mate_trellis_gemv_m1_cpu_svlen(
            y_out.data_ptr(),
            x_rot.data_ptr(),
            tl.packed.data_ptr(),
            tl.tile_scales.data_ptr(),
            sv.data_ptr(),
            cfg.data_ptr(),
            batch_m,
            sv.numel(),
        )
    else:
        lib.mate_trellis_gemv_m1_cpu(
            y_out.data_ptr(),
            x_rot.data_ptr(),
            tl.packed.data_ptr(),
            tl.tile_scales.data_ptr(),
            sv.data_ptr(),
            cfg.data_ptr(),
            batch_m,
        )
    return y_out


def test_gemv_m1_mojo_plain_ascii_and_max_contract():
    raw_bytes = GEMV_MOJO_PATH.read_bytes()
    assert all(b < 128 for b in raw_bytes), "max_ops/gemv_m1_ops.mojo must be plain ASCII"

    src = raw_bytes.decode("ascii")
    mate_src = MATE_OPS_MOJO_PATH.read_text(encoding="utf-8")

    # Verify MAX 26.7 import parity with max_ops/mate_ops.mojo.
    required_imports = [
        "import extensibility",
        "from extensibility import Input, Output, Tensor, TileTensorable",
        "from max.gpu import block_idx, block_dim, thread_idx, barrier",
        "from max.gpu.host import DeviceContext",
        "from max.gpu.host.info import is_cpu, is_gpu",
        "from max.gpu.memory import AddressSpace",
        "from std.memory import Pointer, stack_allocation",
    ]
    for imp in required_imports:
        assert imp in mate_src, f"expected {imp!r} in mate_ops.mojo"
        assert imp in src, f"missing {imp!r} in gemv_m1_ops.mojo"

    assert "from max.gpu.primitives.warp import shuffle_down, shuffle_idx" in src
    assert '@extensibility.register("mate_trellis_gemv_m1")' in src
    assert "def trellis_gemv_m1_gpu_kernel(" in src
    assert "def _stage_packed_warp[" in src
    assert "def _decode_cptc_lut64_shfl(" in src
    assert "def _warp_reduce_sum_vec[" in src
    assert "def _trellis_gemv_m1_cpu(" in src
    assert '@export("mate_trellis_gemv_m1_cpu")' in src
    assert "AddressSpace.SHARED" in src
    assert "barrier()" in src
    assert "sh_red" not in src
    assert "GEMV_WARPS_PER_BLOCK" in src
    assert "grid_dim=(grid_blocks,)" in src
    assert "block_dim=(GEMV_BLOCK_THREADS,)" in src


def test_gemv_m1_mojo_compiles_gpu_and_cpu_kernels(gemv_m1_cpu_lib: ctypes.CDLL):
    assert hasattr(gemv_m1_cpu_lib, "mate_trellis_gemv_m1_cpu")
    assert hasattr(gemv_m1_cpu_lib, "mate_trellis_gemv_m1_cpu_svlen")
    assert hasattr(gemv_m1_cpu_lib, "mate_gemv_m1_typecheck_gpu")
    assert hasattr(gemv_m1_cpu_lib, "mate_gemv_m1_typecheck_op_execute")
    assert hasattr(gemv_m1_cpu_lib, "mate_gemv_m1_verify_staged_warp")


def test_gemv_m1_staged_warp_mojo_parity(gemv_m1_cpu_lib: ctypes.CDLL):
    """Execute the real Mojo _stage_packed_warp + odd-stride UInt32 fused multi-row decode."""
    cases = [
        (512, 512, 128),
        (576, 1536, 64),
        (1024, 2048, 128),
        (256, 1024, 128),
        (192, 67, 64),
        (256, 129, 128),
        (4096, 16, 128),   # n_groups = 32 (exact 1 warp stage)
        (12288, 16, 128),  # n_groups = 96 (3 warp stages)
        (8256, 8, 64),     # n_groups = 129 (4 full stages + 1 tail tile)
    ]
    for in_f, out_f, expected_b in cases:
        for bits in (2, 3, 4):
            torch.manual_seed(in_f * 7 + out_f * 5 + bits)
            lin = nn.Linear(in_f, out_f, bias=False)
            tl = TrellisLinear.from_linear(lin, bits=bits, trellis_depth=10, seed=bits)
            assert tl.subspace_dim == expected_b

            x = torch.randn(1, in_f, dtype=torch.float32)
            with torch.no_grad():
                y_ref = tl(x)
            x_rot, sv, cfg = _make_gemv_inputs(tl, x)
            y_got = torch.empty((1, out_f), dtype=torch.float32)
            gemv_m1_cpu_lib.mate_gemv_m1_verify_staged_warp(
                y_got.data_ptr(),
                x_rot.data_ptr(),
                tl.packed.data_ptr(),
                tl.tile_scales.data_ptr(),
                sv.data_ptr(),
                cfg.data_ptr(),
                1,
                sv.numel(),
            )
            max_err = float((y_got - y_ref).abs().max().item())
            assert max_err < 1e-4, (
                f"staged warp shape=({in_f},{out_f}) B={expected_b} bits={bits} max_err={max_err}"
            )


def test_gemv_m1_staged_warp_batched_m4_parity(gemv_m1_cpu_lib: ctypes.CDLL):
    """Verify fused batched-verify staged warp path across M=2, 3, 4, 8 and both B=64/128."""
    cases = [
        (512, 512, 128),
        (576, 256, 64),
        (192, 67, 64),
        (256, 129, 128),
        (4096, 16, 128),
        (8256, 8, 64),
    ]
    for in_f, out_f, expected_b in cases:
        for bits in (2, 3, 4):
            torch.manual_seed(in_f * 13 + out_f * 7 + bits)
            lin = nn.Linear(in_f, out_f, bias=False)
            tl = TrellisLinear.from_linear(lin, bits=bits, trellis_depth=10, seed=bits + 3)
            assert tl.subspace_dim == expected_b

            for batch_m in (2, 3, 4, 8):
                x = torch.randn(batch_m, in_f, dtype=torch.float32)
                with torch.no_grad():
                    y_ref = tl(x)
                x_rot, sv, cfg = _make_gemv_inputs(tl, x)
                y_got = torch.empty((batch_m, out_f), dtype=torch.float32)
                gemv_m1_cpu_lib.mate_gemv_m1_verify_staged_warp(
                    y_got.data_ptr(),
                    x_rot.data_ptr(),
                    tl.packed.data_ptr(),
                    tl.tile_scales.data_ptr(),
                    sv.data_ptr(),
                    cfg.data_ptr(),
                    batch_m,
                    sv.numel(),
                )
                max_err = float((y_got - y_ref).abs().max().item())
                assert max_err < 1e-4, (
                    f"batched staged warp shape=({in_f},{out_f}) B={expected_b} "
                    f"bits={bits} M={batch_m} max_err={max_err}"
                )


def test_gemv_m1_lut64_and_depth12_parity(gemv_m1_cpu_lib: ctypes.CDLL):
    """Verify 64-entry LUT mode (2-register shuffle_idx path) for trellis_depth=10 and 12."""
    cases = [
        (256, 129, 128, 3, 10),
        (192, 67, 64, 4, 10),
        (256, 129, 128, 2, 12),
        (256, 128, 128, 3, 12),
        (256, 128, 128, 4, 12),
        (192, 67, 64, 3, 12),
        (4096, 16, 128, 3, 12),
    ]
    for in_f, out_f, expected_b, bits, depth in cases:
        torch.manual_seed(in_f * 19 + out_f * 11 + bits * 3 + depth)
        lin = nn.Linear(in_f, out_f, bias=False)
        tl = TrellisLinear.from_linear(lin, bits=bits, trellis_depth=depth, seed=depth)
        assert tl.subspace_dim == expected_b
        assert tl.lut_f32.numel() == 64

        for batch_m in (1, 4):
            x = torch.randn(batch_m, in_f, dtype=torch.float32)
            with torch.no_grad():
                y_ref = tl(x)
            x_rot, lut64, cfg = _make_gemv_inputs(tl, x, use_lut64=True)
            assert lut64.numel() == 64

            # Verify staged warp 2-register 64-entry LUT path.
            y_warp = torch.empty((batch_m, out_f), dtype=torch.float32)
            gemv_m1_cpu_lib.mate_gemv_m1_verify_staged_warp(
                y_warp.data_ptr(),
                x_rot.data_ptr(),
                tl.packed.data_ptr(),
                tl.tile_scales.data_ptr(),
                lut64.data_ptr(),
                cfg.data_ptr(),
                batch_m,
                64,
            )
            err_warp = float((y_warp - y_ref).abs().max().item())
            assert err_warp < 1e-4, (
                f"lut64 staged warp shape=({in_f},{out_f}) bits={bits} depth={depth} "
                f"M={batch_m} max_err={err_warp}"
            )

            # Verify CPU 64-entry LUT path.
            y_cpu = _call_mojo_gemv_cpu(gemv_m1_cpu_lib, tl, x, use_lut64=True)
            err_cpu = float((y_cpu - y_ref).abs().max().item())
            assert err_cpu < 1e-4, (
                f"lut64 cpu shape=({in_f},{out_f}) bits={bits} depth={depth} "
                f"M={batch_m} max_err={err_cpu}"
            )


@pytest.mark.parametrize("in_f,out_f,expected_b", REQUIRED_SHAPES)
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_gemv_m1_cpu_mojo_parity(
    gemv_m1_cpu_lib: ctypes.CDLL,
    in_f: int,
    out_f: int,
    expected_b: int,
    bits: int,
):
    torch.manual_seed(in_f * 17 + out_f * 3 + bits)
    lin = nn.Linear(in_f, out_f, bias=False)
    tl = TrellisLinear.from_linear(lin, bits=bits, trellis_depth=10, seed=bits)
    assert tl.subspace_dim == expected_b

    for batch_m in (1, 4):
        x = torch.randn(batch_m, in_f, dtype=torch.float32)
        with torch.no_grad():
            y_ref = tl(x)
        y_got = _call_mojo_gemv_cpu(gemv_m1_cpu_lib, tl, x)
        max_err = float((y_got - y_ref).abs().max().item())
        assert max_err < 1e-4, (
            f"shape=({in_f},{out_f}) B={expected_b} bits={bits} M={batch_m} max_err={max_err}"
        )
        assert torch.allclose(y_got, y_ref, atol=1e-4, rtol=1e-4)


def test_gemv_m1_partial_rows_and_batch_chunking(gemv_m1_cpu_lib: ctypes.CDLL):
    # Cover partial tail rows (out_features not divisible by tile_rows), M=1..8 and M>8,
    # and trellis_depth=8, 10, 12.
    cases = [
        (192, 67, 64, 3, 10),
        (256, 129, 128, 4, 10),
        (100, 35, 64, 2, 8),
        (256, 65, 128, 3, 12),
        (8256, 8, 64, 3, 10),  # n_groups = 129 > 128 threads/block
    ]
    for in_f, out_f, expected_b, bits, depth in cases:
        torch.manual_seed(in_f + out_f + bits + depth)
        lin = nn.Linear(in_f, out_f, bias=False)
        tl = TrellisLinear.from_linear(lin, bits=bits, trellis_depth=depth, seed=5)
        assert tl.subspace_dim == expected_b

        for batch_m in (1, 2, 4, 8, 11):
            x = torch.randn(batch_m, in_f, dtype=torch.float32)
            with torch.no_grad():
                y_ref = tl(x)
            y_got = _call_mojo_gemv_cpu(gemv_m1_cpu_lib, tl, x)
            max_err = float((y_got - y_ref).abs().max().item())
            assert max_err < 1e-4, (
                f"shape=({in_f},{out_f}) B={expected_b} bits={bits} depth={depth} "
                f"M={batch_m} max_err={max_err}"
            )


def test_gemv_m1_block_parallel_reduction_model():
    """Verify exact 128-thread strided tile accumulation and tree reduction schedule."""
    for in_f, out_f, expected_b in [(576, 1536, 64), (256, 1024, 128), (8256, 8, 64)]:
        torch.manual_seed(in_f + out_f)
        lin = nn.Linear(in_f, out_f, bias=False)
        tl = TrellisLinear.from_linear(lin, bits=3, trellis_depth=10, seed=11)
        assert tl.subspace_dim == expected_b

        x = torch.randn(4, in_f, dtype=torch.float32)
        with torch.no_grad():
            y_ref = tl(x)
        x_rot, sv, _ = _make_gemv_inputs(tl, x)

        b = tl.subspace_dim
        tile_rows = 256 // b
        n_groups = tl.padded_in // b
        total_blocks = (out_f + tile_rows - 1) // tile_rows
        bpt = (256 * tl.bits) // 8
        m_bits = tl.trellis_depth - tl.bits
        total_bits = 256 * tl.bits
        mask = (1 << tl.trellis_depth) - 1

        packed_i64 = tl.packed.view(total_blocks, n_groups, bpt).to(torch.int64)
        ext = torch.cat([packed_i64, packed_i64[:, :, :3]], dim=2)
        bit_starts = (torch.arange(256, dtype=torch.int64) * tl.bits - m_bits) % total_bits
        byte_idx = bit_starts >> 3
        bit_off = bit_starts & 7
        q = (
            (ext[:, :, byte_idx] | (ext[:, :, byte_idx + 1] << 8) | (ext[:, :, byte_idx + 2] << 16))
            >> bit_off
        ) & mask
        w_tiles = sv[q] * tl.tile_scales.view(total_blocks, n_groups, 1)
        w_tiles = w_tiles.view(total_blocks, n_groups, tile_rows, b)
        x_g = x_rot.view(4, n_groups, b)

        # Partial dot products per (block, group, M, r_local), strided across 128 threads.
        tile_dots = torch.einsum("mgc,bgrc->bgmr", x_g, w_tiles)
        sh_red = torch.zeros((total_blocks, 128, 4, tile_rows), dtype=torch.float32)
        for tid in range(128):
            g_indices = list(range(tid, n_groups, 128))
            if g_indices:
                sh_red[:, tid] = tile_dots[:, g_indices].sum(dim=1)

        # Exact 7-step binary tree reduction (stride 64 -> 1).
        stride = 64
        while stride > 0:
            sh_red[:, :stride] = sh_red[:, :stride] + sh_red[:, stride : 2 * stride]
            stride >>= 1

        y_sim = sh_red[:, 0].permute(1, 0, 2).reshape(4, total_blocks * tile_rows)[:, :out_f]
        assert float((y_sim - y_ref).abs().max().item()) < 1e-4


def test_max_gemv_m1_cpu_dispatch():
    pytest.importorskip("max.experimental.torch")
    ops = get_max_gpu_ops()
    assert ops is not None
    assert hasattr(ops, "mate_trellis_gemv_m1")

    for in_f, out_f, expected_b in REQUIRED_SHAPES:
        for bits in (2, 3, 4):
            torch.manual_seed(in_f + out_f + bits)
            lin = nn.Linear(in_f, out_f, bias=False)
            tl = TrellisLinear.from_linear(lin, bits=bits, trellis_depth=10, seed=bits)
            assert tl.subspace_dim == expected_b
            for batch_m in (1, 4):
                x = torch.randn(batch_m, in_f, dtype=torch.float32)
                with torch.no_grad():
                    y_ref = tl(x)
                x_rot, sv, cfg = _make_gemv_inputs(tl, x)
                y_max = torch.empty((batch_m, out_f), dtype=torch.float32)
                ops.mate_trellis_gemv_m1(y_max, x_rot, tl.packed, tl.tile_scales, sv, cfg)
                assert float((y_max - y_ref).abs().max().item()) < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_max_gemv_m1_cuda_dispatch():
    ops = get_max_gpu_ops()
    if ops is None or not hasattr(ops, "mate_trellis_gemv_m1"):
        pytest.skip("MAX GPU mate_trellis_gemv_m1 op unavailable")

    for in_f, out_f, expected_b in REQUIRED_SHAPES:
        for bits in (2, 3, 4):
            torch.manual_seed(in_f + out_f + bits + 100)
            lin = nn.Linear(in_f, out_f, bias=False)
            tl_cpu = TrellisLinear.from_linear(lin, bits=bits, trellis_depth=10, seed=bits)
            assert tl_cpu.subspace_dim == expected_b
            tl_gpu = TrellisLinear(tl_cpu.to_quantized_matrix()).cuda()

            for batch_m in (1, 4):
                x_cpu = torch.randn(batch_m, in_f, dtype=torch.float32)
                with torch.no_grad():
                    y_ref = tl_cpu(x_cpu)
                x_rot, sv, cfg = _make_gemv_inputs(tl_gpu, x_cpu.cuda())
                y_gpu = torch.empty((batch_m, out_f), dtype=torch.float32, device="cuda")
                ops.mate_trellis_gemv_m1(
                    y_gpu, x_rot, tl_gpu.packed, tl_gpu.tile_scales, sv, cfg
                )
                max_err = float((y_gpu.cpu() - y_ref).abs().max().item())
                assert max_err < 1e-4, (
                    f"CUDA shape=({in_f},{out_f}) B={expected_b} bits={bits} "
                    f"M={batch_m} max_err={max_err}"
                )
