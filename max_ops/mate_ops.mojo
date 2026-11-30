"""Hardware-agnostic Mojo GPU + CPU kernels and MAX 26.7 CustomOpLibrary wrappers.

Compile and load through Modular MAX (`max.experimental.torch.CustomOpLibrary`)
on NVIDIA CUDA, AMD ROCm, Apple Metal, or CPU for zero-copy PyTorch dispatch.
Core arithmetic (CPTC LUT indexing, bit decoding, SO(4) quaternion rotations)
matches `mojo/cptc.mojo`, `mojo/gemm.mojo`, and `mojo/isoquant.mojo`.
"""
import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from max.gpu import block_idx, block_dim, thread_idx, barrier
from max.gpu.host import DeviceContext
from max.gpu.host.info import is_cpu, is_gpu
from max.gpu.memory import AddressSpace
from std.math import exp, sqrt
from std.memory import Pointer, stack_allocation
from max.gpu.intrinsics import byte_permute, lop
from max.gpu.primitives.grid_controls import (
    PDL,
    PDLLevel,
    launch_dependent_grids,
    wait_on_dependent_grids,
)


comptime MATE_MAX_OP_ABI_VERSION = 2
comptime CPTC_HALF_LEN = 64
comptime CPTC_FULL_LEN = 127
comptime ISOQUANT_CB_LEN = 8


@fieldwise_init
struct SplitKPartition(Copyable, Movable, TrivialRegisterPassable):
    """CUDA-graph-safe static-grid split-K partition descriptor."""
    var max_num_partitions: Int32
    var active_partitions: Int32
    var groups_per_partition: Int32

    @staticmethod
    def compute(n_groups: Int, max_partitions: Int) -> SplitKPartition:
        var mp = max_partitions if max_partitions > 0 else 1
        if n_groups <= 0:
            return SplitKPartition(Int32(mp), Int32(0), Int32(0))
        var ap = n_groups if n_groups < mp else mp
        var gpp = (n_groups + ap - 1) // ap
        var actual_ap = (n_groups + gpp - 1) // gpp
        return SplitKPartition(Int32(mp), Int32(actual_ap), Int32(gpp))

    @always_inline
    def is_active(self, part_idx: Int) -> Bool:
        return part_idx >= 0 and part_idx < Int(self.active_partitions)

    @always_inline
    def group_range(self, part_idx: Int, n_groups: Int) -> Tuple[Int, Int]:
        if not self.is_active(part_idx):
            return (n_groups, n_groups)
        var start = part_idx * Int(self.groups_per_partition)
        var end = start + Int(self.groups_per_partition)
        if end > n_groups:
            end = n_groups
        return (start, end)


@fieldwise_init
struct TrellisWorkspaceView(Copyable, Movable, TrivialRegisterPassable):
    """Non-owning CUDA-graph-safe view over pre-allocated Trellis split-K partial outputs."""
    var partial_out: Pointer[Float32, MutUntrackedOrigin]
    var max_rows: Int32
    var max_partitions: Int32
    var batch_m: Int32

    @always_inline
    def slot_offset(self, part_idx: Int, m: Int, row: Int) -> Int:
        return (part_idx * Int(self.batch_m) + m) * Int(self.max_rows) + row


@always_inline
def _cptc_decode_f32[o: Origin, addr: AddressSpace = AddressSpace.GENERIC](
    q: UInt16,
    a0: UInt16,
    a1: UInt16,
    lut: Pointer[Float32, o, address_space=addr],
) -> Float32:
    var x0 = Int((a0 * q) >> 10)
    var x1 = Int((a1 * q) >> 10)
    var idx = x0 + x1
    var is_neg = idx >= CPTC_HALF_LEN
    var lut_idx = (CPTC_FULL_LEN - 1) - idx if is_neg else idx
    var val = lut.unsafe_load(lut_idx)
    return -val if is_neg else val


@always_inline
def _read_bits_le(stream: Pointer[UInt8, ImmutAnyOrigin], bit_pos: Int, width: Int) -> Int:
    var byte_idx = bit_pos >> 3
    var bit_off = bit_pos & 7
    var word = Int(stream.unsafe_load(byte_idx))
    if bit_off + width > 8:
        word |= Int(stream.unsafe_load(byte_idx + 1)) << 8
    if bit_off + width > 16:
        word |= Int(stream.unsafe_load(byte_idx + 2)) << 16
    return (word >> bit_off) & ((1 << width) - 1)


@always_inline
def _read_bits_le_prmt_lop(
    stream: Pointer[UInt8, ImmutAnyOrigin], bit_pos: Int, width: Int
) -> Int:
    """Extract width <= 16 bits using 32-bit loads + PTX byte_permute (prmt) and lop3 AND-mask."""
    var byte_idx = bit_pos >> 3
    var bit_off = UInt32(bit_pos & 7)
    var word_idx = byte_idx >> 2
    var byte_rem = UInt32(byte_idx & 3)
    var w_ptr = stream.unsafe_bitcast[UInt32]()
    var w_lo = w_ptr.unsafe_load(word_idx)
    var w_hi = (
        w_ptr.unsafe_load(word_idx + 1)
        if Int(byte_rem) * 8 + Int(bit_off) + width > 32
        else UInt32(0)
    )
    var sel = (
        byte_rem
        | ((byte_rem + UInt32(1)) << UInt32(4))
        | ((byte_rem + UInt32(2)) << UInt32(8))
        | ((byte_rem + UInt32(3)) << UInt32(12))
    )
    var aligned = byte_permute(w_lo, w_hi, sel)
    var mask = UInt32((1 << width) - 1)
    return Int(lop[0xC0](aligned >> bit_off, mask, UInt32(0)))


@always_inline
def _read_bits_wrap(
    stream: Pointer[UInt8, ImmutAnyOrigin],
    bit_pos: Int,
    width: Int,
    total_bits: Int,
) -> Int:
    """Read width <= 16 bits wrapping cleanly modulo total_bits (tail-biting cycle)."""
    var pos = bit_pos % total_bits
    if pos < 0:
        pos += total_bits
    if pos + width <= total_bits:
        return _read_bits_le(stream, pos, width)
    var lo_w = total_bits - pos
    var hi_w = width - lo_w
    var lo = _read_bits_le(stream, pos, lo_w)
    var hi = _read_bits_le(stream, 0, hi_w)
    return lo | (hi << lo_w)


def trellis_linear_fwd_gpu_kernel[subspace_dim: Int](
    x_rot: Pointer[Float32, ImmutAnyOrigin],
    packed_w: Pointer[UInt8, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    lut_f32: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    batch_m_i64: Int64,
    out_n_i64: Int64,
    in_k_i64: Int64,
):
    """One thread block per (batch row m, tile row block p); supports B=64 (4 rows) and B=128 (2 rows)."""
    comptime TILE_ROWS = 256 // subspace_dim

    var batch_m = Int(batch_m_i64)
    var out_n = Int(out_n_i64)
    var in_k = Int(in_k_i64)

    var p = Int(block_idx.x)
    var m = Int(block_idx.y)
    var row_base = p * TILE_ROWS
    if m >= batch_m or row_base >= out_n:
        return

    # Prefetch static LUT and config BEFORE PDL wait.
    var shared_lut = stack_allocation[CPTC_HALF_LEN, Float32, address_space=AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    if tid < CPTC_HALF_LEN:
        shared_lut.unsafe_store(tid, lut_f32.unsafe_load(tid))
    barrier()

    var bits = Int(cfg.unsafe_load(0))
    var trellis_depth = Int(cfg.unsafe_load(1))
    var a0 = UInt16(cfg.unsafe_load(2))
    var a1 = UInt16(cfg.unsafe_load(3))

    var n_groups = in_k // subspace_dim
    var total_bits = 256 * bits
    var bytes_per_tile = total_bits >> 3
    var m_bits = trellis_depth - bits

    # PDL wait + mutable-origin cast prevents LLVM from hoisting ld.global.nc of x_rot.
    wait_on_dependent_grids()
    var x_mut = x_rot.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()

    var parts = SIMD[DType.float32, TILE_ROWS](0.0)
    var g = tid
    while g < n_groups:
        var tile_idx = p * n_groups + g
        var scale = tile_scales.unsafe_load(tile_idx)
        var tptr = packed_w.unsafe_offset(tile_idx * bytes_per_tile)
        var state = _read_bits_le(tptr, total_bits - m_bits, m_bits) if m_bits > 0 else 0
        var xm = x_mut.unsafe_offset(m * in_k + g * subspace_dim)

        comptime for rr in range(TILE_ROWS):
            if row_base + rr < out_n:
                var acc_r = Float32(0.0)
                for t in range(subspace_dim):
                    var sym = _read_bits_le(tptr, (rr * subspace_dim + t) * bits, bits)
                    var q = state | (sym << m_bits)
                    acc_r += xm.unsafe_load(t) * _cptc_decode_f32(UInt16(q), a0, a1, shared_lut)
                    state = q >> bits
                parts[rr] += acc_r * scale

        g += Int(block_dim.x)

    var red = stack_allocation[128 * TILE_ROWS, Float32, address_space=AddressSpace.SHARED]()
    if tid < 128:
        red.unsafe_store[width=TILE_ROWS](tid * TILE_ROWS, parts)
    barrier()

    var stride = 64
    while stride > 0:
        if tid < stride:
            var a = red.unsafe_load[width=TILE_ROWS](tid * TILE_ROWS)
            var b = red.unsafe_load[width=TILE_ROWS]((tid + stride) * TILE_ROWS)
            red.unsafe_store[width=TILE_ROWS](tid * TILE_ROWS, a + b)
        barrier()
        stride >>= 1

    launch_dependent_grids()
    if tid == 0:
        var final_v = red.unsafe_load[width=TILE_ROWS](0)
        comptime for rr in range(TILE_ROWS):
            if row_base + rr < out_n:
                y_out.unsafe_store(m * out_n + row_base + rr, final_v[rr])


def _trellis_linear_fwd_cpu[subspace_dim: Int](
    x_rot: Pointer[Float32, ImmutAnyOrigin],
    packed_w: Pointer[UInt8, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    lut_f32: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    batch_m: Int,
    out_n: Int,
    in_k: Int,
):
    comptime TILE_ROWS = 256 // subspace_dim

    var bits = Int(cfg.unsafe_load(0))
    var trellis_depth = Int(cfg.unsafe_load(1))
    var a0 = UInt16(cfg.unsafe_load(2))
    var a1 = UInt16(cfg.unsafe_load(3))

    var n_groups = in_k // subspace_dim
    var n_blocks = (out_n + TILE_ROWS - 1) // TILE_ROWS
    var total_bits = 256 * bits
    var bytes_per_tile = total_bits >> 3
    var m_bits = trellis_depth - bits

    for m in range(batch_m):
        for p in range(n_blocks):
            var row_base = p * TILE_ROWS
            var parts = SIMD[DType.float32, TILE_ROWS](0.0)
            for g in range(n_groups):
                var tile_idx = p * n_groups + g
                var scale = tile_scales.unsafe_load(tile_idx)
                var tptr = packed_w.unsafe_offset(tile_idx * bytes_per_tile)
                var state = _read_bits_le(tptr, total_bits - m_bits, m_bits) if m_bits > 0 else 0
                var xm = x_rot.unsafe_offset(m * in_k + g * subspace_dim)

                comptime for rr in range(TILE_ROWS):
                    if row_base + rr < out_n:
                        var acc_r = Float32(0.0)
                        for t in range(subspace_dim):
                            var sym = _read_bits_le(tptr, (rr * subspace_dim + t) * bits, bits)
                            var q = state | (sym << m_bits)
                            acc_r += xm.unsafe_load(t) * _cptc_decode_f32(UInt16(q), a0, a1, lut_f32)
                            state = q >> bits
                        parts[rr] += acc_r * scale

            comptime for rr in range(TILE_ROWS):
                if row_base + rr < out_n:
                    y_out.unsafe_store(m * out_n + row_base + rr, parts[rr])


def trellis_linear_bwd_dx_gpu_kernel[subspace_dim: Int](
    dy: Pointer[Float32, ImmutAnyOrigin],
    packed_w: Pointer[UInt8, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    lut_f32: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
    dx_rot_out: Pointer[Float32, MutAnyOrigin],
    batch_m_i64: Int64,
    out_n_i64: Int64,
    in_k_i64: Int64,
):
    """Tile-transposed Trellis-QLoRA dX kernel on GPU: decodes 4x64 or 2x128 tiles in registers."""
    comptime TILE_ROWS = 256 // subspace_dim

    var batch_m = Int(batch_m_i64)
    var out_n = Int(out_n_i64)
    var in_k = Int(in_k_i64)

    var g = Int(block_idx.x)
    var m = Int(block_idx.y)
    var n_groups = in_k // subspace_dim
    if m >= batch_m or g >= n_groups:
        return

    var shared_lut = stack_allocation[CPTC_HALF_LEN, Float32, address_space=AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    if tid < CPTC_HALF_LEN:
        shared_lut.unsafe_store(tid, lut_f32.unsafe_load(tid))
    barrier()

    if tid >= subspace_dim:
        return

    var bits = Int(cfg.unsafe_load(0))
    var trellis_depth = Int(cfg.unsafe_load(1))
    var a0 = UInt16(cfg.unsafe_load(2))
    var a1 = UInt16(cfg.unsafe_load(3))

    var n_blocks = (out_n + TILE_ROWS - 1) // TILE_ROWS
    var total_bits = 256 * bits
    var bytes_per_tile = total_bits >> 3
    var m_bits = trellis_depth - bits
    var acc = Float32(0.0)

    # PDL wait + mutable-origin cast prevents LLVM from hoisting ld.global.nc of dy.
    wait_on_dependent_grids()
    var dy_mut = dy.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()

    for p in range(n_blocks):
        var row_base = p * TILE_ROWS
        var tile_idx = p * n_groups + g
        var scale = tile_scales.unsafe_load(tile_idx)
        var tptr = packed_w.unsafe_offset(tile_idx * bytes_per_tile)
        var tile_acc = Float32(0.0)

        comptime for rr in range(TILE_ROWS):
            var row = row_base + rr
            if row < out_n:
                var bit_pos = (rr * subspace_dim + tid) * bits
                var w_q = _read_bits_wrap(tptr, bit_pos - m_bits, trellis_depth, total_bits)
                var g_val = dy_mut.unsafe_load(m * out_n + row)
                tile_acc += g_val * _cptc_decode_f32(UInt16(w_q), a0, a1, shared_lut)

        acc += tile_acc * scale

    launch_dependent_grids()
    dx_rot_out.unsafe_store(m * in_k + g * subspace_dim + tid, acc)


def _trellis_linear_bwd_dx_cpu[subspace_dim: Int](
    dy: Pointer[Float32, ImmutAnyOrigin],
    packed_w: Pointer[UInt8, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    lut_f32: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
    dx_rot_out: Pointer[Float32, MutAnyOrigin],
    batch_m: Int,
    out_n: Int,
    in_k: Int,
):
    comptime TILE_ROWS = 256 // subspace_dim

    var bits = Int(cfg.unsafe_load(0))
    var trellis_depth = Int(cfg.unsafe_load(1))
    var a0 = UInt16(cfg.unsafe_load(2))
    var a1 = UInt16(cfg.unsafe_load(3))

    var n_groups = in_k // subspace_dim
    var n_blocks = (out_n + TILE_ROWS - 1) // TILE_ROWS
    var total_bits = 256 * bits
    var bytes_per_tile = total_bits >> 3
    var m_bits = trellis_depth - bits

    for m in range(batch_m):
        for g in range(n_groups):
            for tid in range(subspace_dim):
                var acc = Float32(0.0)
                for p in range(n_blocks):
                    var row_base = p * TILE_ROWS
                    var tile_idx = p * n_groups + g
                    var scale = tile_scales.unsafe_load(tile_idx)
                    var tptr = packed_w.unsafe_offset(tile_idx * bytes_per_tile)
                    var tile_acc = Float32(0.0)

                    comptime for rr in range(TILE_ROWS):
                        var row = row_base + rr
                        if row < out_n:
                            var bit_pos = (rr * subspace_dim + tid) * bits
                            var w_q = _read_bits_wrap(tptr, bit_pos - m_bits, trellis_depth, total_bits)
                            var g_val = dy.unsafe_load(m * out_n + row)
                            tile_acc += g_val * _cptc_decode_f32(UInt16(w_q), a0, a1, lut_f32)

                    acc += tile_acc * scale
                dx_rot_out.unsafe_store(m * in_k + g * subspace_dim + tid, acc)


@extensibility.register("mate_trellis_linear_fwd")
struct MateTrellisLinearFwdOp:
    @staticmethod
    def execute[
        subspace_dim: Int,
        target: StaticString,
    ](
        y_out: Some[Output & Tensor & TileTensorable],
        x_rot: Some[Input & Tensor & TileTensorable],
        packed_w: Some[Input & Tensor & TileTensorable],
        tile_scales: Some[Input & Tensor & TileTensorable],
        lut_f32: Some[Input & Tensor & TileTensorable],
        cfg: Some[Input & Tensor & TileTensorable],
        ctx: DeviceContext,
    ) raises:
        comptime TILE_ROWS = 256 // subspace_dim

        var y_t = y_out.to_tile_tensor()
        var x_t = x_rot.to_tile_tensor()
        var w_t = packed_w.to_tile_tensor()
        var ts_t = tile_scales.to_tile_tensor()
        var lut_t = lut_f32.to_tile_tensor()
        var cfg_t = cfg.to_tile_tensor()

        var batch_m = Int(y_t.dim[0]())
        var out_n = Int(y_t.dim[1]())
        var in_k = Int(x_t.dim[1]())
        if batch_m == 0 or out_n == 0 or in_k == 0:
            return

        var y_ptr = y_t.ptr.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]().bitcast[Float32]()
        var x_ptr = x_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().bitcast[Float32]()
        var w_ptr = w_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().bitcast[UInt8]()
        var ts_ptr = ts_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().bitcast[Float32]()
        var lut_ptr = lut_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().bitcast[Float32]()
        var cfg_ptr = cfg_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().bitcast[Int32]()

        comptime if is_cpu[target]():
            _trellis_linear_fwd_cpu[subspace_dim](
                x_ptr, w_ptr, ts_ptr, lut_ptr, cfg_ptr, y_ptr, batch_m, out_n, in_k
            )
        elif is_gpu[target]():
            var n_blocks = (out_n + TILE_ROWS - 1) // TILE_ROWS
            ctx.enqueue_function[trellis_linear_fwd_gpu_kernel[subspace_dim]](
                x_ptr,
                w_ptr,
                ts_ptr,
                lut_ptr,
                cfg_ptr,
                y_ptr,
                Int64(batch_m),
                Int64(out_n),
                Int64(in_k),
                grid_dim=(n_blocks, batch_m),
                block_dim=(128,),
            )


@extensibility.register("mate_trellis_linear_bwd_dx")
struct MateTrellisLinearBwdDxOp:
    @staticmethod
    def execute[
        subspace_dim: Int,
        target: StaticString,
    ](
        dx_rot_out: Some[Output & Tensor & TileTensorable],
        dy: Some[Input & Tensor & TileTensorable],
        packed_w: Some[Input & Tensor & TileTensorable],
        tile_scales: Some[Input & Tensor & TileTensorable],
        lut_f32: Some[Input & Tensor & TileTensorable],
        cfg: Some[Input & Tensor & TileTensorable],
        ctx: DeviceContext,
    ) raises:
        var dx_t = dx_rot_out.to_tile_tensor()
        var dy_t = dy.to_tile_tensor()
        var w_t = packed_w.to_tile_tensor()
        var ts_t = tile_scales.to_tile_tensor()
        var lut_t = lut_f32.to_tile_tensor()
        var cfg_t = cfg.to_tile_tensor()

        var batch_m = Int(dx_t.dim[0]())
        var in_k = Int(dx_t.dim[1]())
        var out_n = Int(dy_t.dim[1]())
        if batch_m == 0 or out_n == 0 or in_k == 0:
            return

        var dx_ptr = dx_t.ptr.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]().bitcast[Float32]()
        var dy_ptr = dy_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().bitcast[Float32]()
        var w_ptr = w_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().bitcast[UInt8]()
        var ts_ptr = ts_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().bitcast[Float32]()
        var lut_ptr = lut_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().bitcast[Float32]()
        var cfg_ptr = cfg_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().bitcast[Int32]()

        comptime if is_cpu[target]():
            _trellis_linear_bwd_dx_cpu[subspace_dim](
                dy_ptr, w_ptr, ts_ptr, lut_ptr, cfg_ptr, dx_ptr, batch_m, out_n, in_k
            )
        elif is_gpu[target]():
            var n_groups = in_k // subspace_dim
            ctx.enqueue_function[trellis_linear_bwd_dx_gpu_kernel[subspace_dim]](
                dy_ptr,
                w_ptr,
                ts_ptr,
                lut_ptr,
                cfg_ptr,
                dx_ptr,
                Int64(batch_m),
                Int64(out_n),
                Int64(in_k),
                grid_dim=(n_groups, batch_m),
                block_dim=(subspace_dim,),
            )


@always_inline
def _quat_mul_r0(
    p0: Float32, p1: Float32, p2: Float32, p3: Float32,
    q0: Float32, q1: Float32, q2: Float32, q3: Float32,
) -> Float32:
    return p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3


@always_inline
def _quat_mul_r1(
    p0: Float32, p1: Float32, p2: Float32, p3: Float32,
    q0: Float32, q1: Float32, q2: Float32, q3: Float32,
) -> Float32:
    return p0 * q1 + p1 * q0 + p2 * q3 - p3 * q2


@always_inline
def _quat_mul_r2(
    p0: Float32, p1: Float32, p2: Float32, p3: Float32,
    q0: Float32, q1: Float32, q2: Float32, q3: Float32,
) -> Float32:
    return p0 * q2 - p1 * q3 + p2 * q0 + p3 * q1


@always_inline
def _quat_mul_r3(
    p0: Float32, p1: Float32, p2: Float32, p3: Float32,
    q0: Float32, q1: Float32, q2: Float32, q3: Float32,
) -> Float32:
    return p0 * q3 + p1 * q2 - p2 * q1 + p3 * q0


@always_inline
def _gpu_fwht_shared[m: MutOrigin](
    buf: Pointer[Float32, m, address_space=AddressSpace.SHARED],
    tid: Int,
    bdim: Int,
    dim: Int,
):
    var half = dim >> 1
    var stride = 1
    while stride < dim:
        var pair = tid
        while pair < half:
            var j = pair & (stride - 1)
            var i0 = ((pair - j) << 1) + j
            var i1 = i0 + stride
            var u = buf.unsafe_load(i0)
            var v = buf.unsafe_load(i1)
            buf.unsafe_store(i0, u + v)
            buf.unsafe_store(i1, u - v)
            pair += bdim
        barrier()
        stride <<= 1

    var inv_sqrt = Float32(1.0) / sqrt(Float32(dim))
    var i = tid
    while i < dim:
        buf.unsafe_store(i, buf.unsafe_load(i) * inv_sqrt)
        i += bdim
    barrier()


@always_inline
def _gpu_so4_shared[m: MutOrigin, o_q: Origin](
    buf: Pointer[Float32, m, address_space=AddressSpace.SHARED],
    quats: Pointer[Float32, o_q],
    tid: Int,
    bdim: Int,
    dim: Int,
    inverse: Bool,
):
    var n_blocks = dim >> 2
    var b = tid
    while b < n_blocks:
        var qb = quats.unsafe_offset(b * 8)
        var l0 = qb.unsafe_load(0)
        var l1 = qb.unsafe_load(1)
        var l2 = qb.unsafe_load(2)
        var l3 = qb.unsafe_load(3)
        var r0 = qb.unsafe_load(4)
        var r1 = qb.unsafe_load(5)
        var r2 = qb.unsafe_load(6)
        var r3 = qb.unsafe_load(7)
        if not inverse:
            r1 = -r1
            r2 = -r2
            r3 = -r3
        else:
            l1 = -l1
            l2 = -l2
            l3 = -l3

        var off = b * 4
        var v0 = buf.unsafe_load(off)
        var v1 = buf.unsafe_load(off + 1)
        var v2 = buf.unsafe_load(off + 2)
        var v3 = buf.unsafe_load(off + 3)

        var t0 = _quat_mul_r0(l0, l1, l2, l3, v0, v1, v2, v3)
        var t1 = _quat_mul_r1(l0, l1, l2, l3, v0, v1, v2, v3)
        var t2 = _quat_mul_r2(l0, l1, l2, l3, v0, v1, v2, v3)
        var t3 = _quat_mul_r3(l0, l1, l2, l3, v0, v1, v2, v3)

        buf.unsafe_store(off, _quat_mul_r0(t0, t1, t2, t3, r0, r1, r2, r3))
        buf.unsafe_store(off + 1, _quat_mul_r1(t0, t1, t2, t3, r0, r1, r2, r3))
        buf.unsafe_store(off + 2, _quat_mul_r2(t0, t1, t2, t3, r0, r1, r2, r3))
        buf.unsafe_store(off + 3, _quat_mul_r3(t0, t1, t2, t3, r0, r1, r2, r3))
        b += bdim
    barrier()


@always_inline
def _cpu_fwht[m: MutOrigin](buf: Pointer[Float32, m], dim: Int):
    var stride = 1
    while stride < dim:
        var step = stride << 1
        var i = 0
        while i < dim:
            for j in range(stride):
                var u = buf.unsafe_load(i + j)
                var v = buf.unsafe_load(i + j + stride)
                buf.unsafe_store(i + j, u + v)
                buf.unsafe_store(i + j + stride, u - v)
            i += step
        stride <<= 1

    var inv_sqrt = Float32(1.0) / sqrt(Float32(dim))
    for i in range(dim):
        buf.unsafe_store(i, buf.unsafe_load(i) * inv_sqrt)


@always_inline
def _cpu_so4[m: MutOrigin, o_q: Origin](
    buf: Pointer[Float32, m],
    quats: Pointer[Float32, o_q],
    dim: Int,
    inverse: Bool,
):
    var n_blocks = dim >> 2
    for b in range(n_blocks):
        var qb = quats.unsafe_offset(b * 8)
        var l0 = qb.unsafe_load(0)
        var l1 = qb.unsafe_load(1)
        var l2 = qb.unsafe_load(2)
        var l3 = qb.unsafe_load(3)
        var r0 = qb.unsafe_load(4)
        var r1 = qb.unsafe_load(5)
        var r2 = qb.unsafe_load(6)
        var r3 = qb.unsafe_load(7)
        if not inverse:
            r1 = -r1
            r2 = -r2
            r3 = -r3
        else:
            l1 = -l1
            l2 = -l2
            l3 = -l3

        var off = b * 4
        var v0 = buf.unsafe_load(off)
        var v1 = buf.unsafe_load(off + 1)
        var v2 = buf.unsafe_load(off + 2)
        var v3 = buf.unsafe_load(off + 3)

        var t0 = _quat_mul_r0(l0, l1, l2, l3, v0, v1, v2, v3)
        var t1 = _quat_mul_r1(l0, l1, l2, l3, v0, v1, v2, v3)
        var t2 = _quat_mul_r2(l0, l1, l2, l3, v0, v1, v2, v3)
        var t3 = _quat_mul_r3(l0, l1, l2, l3, v0, v1, v2, v3)

        buf.unsafe_store(off, _quat_mul_r0(t0, t1, t2, t3, r0, r1, r2, r3))
        buf.unsafe_store(off + 1, _quat_mul_r1(t0, t1, t2, t3, r0, r1, r2, r3))
        buf.unsafe_store(off + 2, _quat_mul_r2(t0, t1, t2, t3, r0, r1, r2, r3))
        buf.unsafe_store(off + 3, _quat_mul_r3(t0, t1, t2, t3, r0, r1, r2, r3))


def isoquant_decode_attn_gpu_kernel(
    q: Pointer[Float32, ImmutAnyOrigin],
    k_packed: Pointer[UInt8, ImmutAnyOrigin],
    k_scales: Pointer[Float32, ImmutAnyOrigin],
    v_packed: Pointer[UInt8, ImmutAnyOrigin],
    v_scales: Pointer[Float32, ImmutAnyOrigin],
    quats_k: Pointer[Float32, ImmutAnyOrigin],
    quats_v: Pointer[Float32, ImmutAnyOrigin],
    codebook: Pointer[Float32, ImmutAnyOrigin],
    attn_scale_ptr: Pointer[Float32, ImmutAnyOrigin],
    out_y: Pointer[Float32, MutAnyOrigin],
    batch_sz_i64: Int64,
    n_q_heads_i64: Int64,
    n_kv_heads_i64: Int64,
    seq_len_i64: Int64,
    dim_i64: Int64,
):
    """Batched multi-head GQA compressed-space 3-bit KV decode attention in one launch."""
    var batch_sz = Int(batch_sz_i64)
    var n_q_heads = Int(n_q_heads_i64)
    var n_kv_heads = Int(n_kv_heads_i64)
    var seq_len = Int(seq_len_i64)
    var dim = Int(dim_i64)

    var qh = Int(block_idx.x)
    var b = Int(block_idx.y)
    if b >= batch_sz or qh >= n_q_heads:
        return

    var tid = Int(thread_idx.x)
    var bdim = Int(block_dim.x)
    var gqa_ratio = n_q_heads // n_kv_heads
    var kvh = qh // gqa_ratio
    var bytes_per_vec = (dim * 3) >> 3
    var attn_scale = attn_scale_ptr.unsafe_load(0)

    var q_head_idx = b * n_q_heads + qh
    var kv_head_idx = b * n_kv_heads + kvh
    var q_ptr = q.unsafe_offset(q_head_idx * dim)
    var out_ptr = out_y.unsafe_offset(q_head_idx * dim)
    var kp_head = k_packed.unsafe_offset(kv_head_idx * seq_len * bytes_per_vec)
    var ks_head = k_scales.unsafe_offset(kv_head_idx * seq_len)
    var vp_head = v_packed.unsafe_offset(kv_head_idx * seq_len * bytes_per_vec)
    var vs_head = v_scales.unsafe_offset(kv_head_idx * seq_len)
    var qk_head = quats_k.unsafe_offset(kvh * (dim * 2))
    var qv_head = quats_v.unsafe_offset(kvh * (dim * 2))

    var shared_cb = stack_allocation[ISOQUANT_CB_LEN, Float32, address_space=AddressSpace.SHARED]()
    var shared_q = stack_allocation[256, Float32, address_space=AddressSpace.SHARED]()
    var shared_out = stack_allocation[256, Float32, address_space=AddressSpace.SHARED]()
    var shared_red = stack_allocation[128, Float32, address_space=AddressSpace.SHARED]()

    if tid < ISOQUANT_CB_LEN:
        shared_cb.unsafe_store(tid, codebook.unsafe_load(tid))

    # PDL wait + mutable-origin cast prevents LLVM from hoisting ld.global.nc of q.
    wait_on_dependent_grids()
    var q_mut = q_ptr.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
    var d = tid
    while d < dim:
        shared_q.unsafe_store(d, q_mut.unsafe_load(d))
        shared_out.unsafe_store(d, Float32(0.0))
        d += bdim
    barrier()

    _gpu_fwht_shared(shared_q, tid, bdim, dim)
    _gpu_so4_shared(shared_q, qk_head, tid, bdim, dim, False)

    var m_max = Float32(-1e30)
    var l_sum = Float32(0.0)
    var use_prmt_lop = (bytes_per_vec & 3) == 0

    for t in range(seq_len):
        var kp = kp_head.unsafe_offset(t * bytes_per_vec)
        var part_dot = Float32(0.0)
        d = tid
        while d < dim:
            var code_k = (
                _read_bits_le_prmt_lop(kp, d * 3, 3)
                if use_prmt_lop
                else _read_bits_le(kp, d * 3, 3)
            )
            part_dot += shared_q.unsafe_load(d) * shared_cb.unsafe_load(code_k)
            d += bdim

        if tid < 128:
            shared_red.unsafe_store(tid, part_dot)
        barrier()

        var r_stride = 64
        while r_stride > 0:
            if tid < r_stride:
                shared_red.unsafe_store(
                    tid, shared_red.unsafe_load(tid) + shared_red.unsafe_load(tid + r_stride)
                )
            barrier()
            r_stride >>= 1

        var score = shared_red.unsafe_load(0) * ks_head.unsafe_load(t) * attn_scale
        var alpha = Float32(1.0)
        var beta = Float32(1.0)
        if score > m_max:
            alpha = exp(m_max - score)
            m_max = score
        else:
            beta = exp(score - m_max)
        l_sum = l_sum * alpha + beta
        var v_w = beta * vs_head.unsafe_load(t)

        var vp = vp_head.unsafe_offset(t * bytes_per_vec)
        d = tid
        while d < dim:
            var code_v = (
                _read_bits_le_prmt_lop(vp, d * 3, 3)
                if use_prmt_lop
                else _read_bits_le(vp, d * 3, 3)
            )
            var cur = shared_out.unsafe_load(d) * alpha
            shared_out.unsafe_store(d, cur + v_w * shared_cb.unsafe_load(code_v))
            d += bdim
        barrier()

    var inv_l = Float32(1.0) / l_sum if l_sum > Float32(0.0) else Float32(0.0)
    d = tid
    while d < dim:
        shared_out.unsafe_store(d, shared_out.unsafe_load(d) * inv_l)
        d += bdim
    barrier()

    _gpu_so4_shared(shared_out, qv_head, tid, bdim, dim, True)
    _gpu_fwht_shared(shared_out, tid, bdim, dim)

    launch_dependent_grids()
    d = tid
    while d < dim:
        out_ptr.unsafe_store(d, shared_out.unsafe_load(d))
        d += bdim


def _isoquant_decode_attn_cpu(
    q: Pointer[Float32, ImmutAnyOrigin],
    k_packed: Pointer[UInt8, ImmutAnyOrigin],
    k_scales: Pointer[Float32, ImmutAnyOrigin],
    v_packed: Pointer[UInt8, ImmutAnyOrigin],
    v_scales: Pointer[Float32, ImmutAnyOrigin],
    quats_k: Pointer[Float32, ImmutAnyOrigin],
    quats_v: Pointer[Float32, ImmutAnyOrigin],
    codebook: Pointer[Float32, ImmutAnyOrigin],
    attn_scale_ptr: Pointer[Float32, ImmutAnyOrigin],
    out_y: Pointer[Float32, MutAnyOrigin],
    batch_sz: Int,
    n_q_heads: Int,
    n_kv_heads: Int,
    seq_len: Int,
    dim: Int,
):
    var gqa_ratio = n_q_heads // n_kv_heads
    var bytes_per_vec = (dim * 3) >> 3
    var attn_scale = attn_scale_ptr.unsafe_load(0)
    var q_buf = stack_allocation[256, Float32]()
    var out_buf = stack_allocation[256, Float32]()

    for b in range(batch_sz):
        for qh in range(n_q_heads):
            var kvh = qh // gqa_ratio
            var q_head_idx = b * n_q_heads + qh
            var kv_head_idx = b * n_kv_heads + kvh
            var q_ptr = q.unsafe_offset(q_head_idx * dim)
            var out_ptr = out_y.unsafe_offset(q_head_idx * dim)
            var kp_head = k_packed.unsafe_offset(kv_head_idx * seq_len * bytes_per_vec)
            var ks_head = k_scales.unsafe_offset(kv_head_idx * seq_len)
            var vp_head = v_packed.unsafe_offset(kv_head_idx * seq_len * bytes_per_vec)
            var vs_head = v_scales.unsafe_offset(kv_head_idx * seq_len)
            var qk_head = quats_k.unsafe_offset(kvh * (dim * 2))
            var qv_head = quats_v.unsafe_offset(kvh * (dim * 2))

            for d in range(dim):
                q_buf.unsafe_store(d, q_ptr.unsafe_load(d))
                out_buf.unsafe_store(d, Float32(0.0))

            _cpu_fwht(q_buf, dim)
            _cpu_so4(q_buf, qk_head, dim, False)

            var m_max = Float32(-1e30)
            var l_sum = Float32(0.0)
            for t in range(seq_len):
                var kp = kp_head.unsafe_offset(t * bytes_per_vec)
                var dot = Float32(0.0)
                for d in range(dim):
                    var b_off = (d >> 3) * 3
                    var bits24 = (
                        Int(kp.unsafe_load(b_off))
                        | (Int(kp.unsafe_load(b_off + 1)) << 8)
                        | (Int(kp.unsafe_load(b_off + 2)) << 16)
                    )
                    var code_k = (bits24 >> ((d & 7) * 3)) & 7
                    dot += q_buf.unsafe_load(d) * codebook.unsafe_load(code_k)

                var score = dot * ks_head.unsafe_load(t) * attn_scale
                var alpha = Float32(1.0)
                var beta = Float32(1.0)
                if score > m_max:
                    alpha = exp(m_max - score)
                    m_max = score
                else:
                    beta = exp(score - m_max)
                l_sum = l_sum * alpha + beta
                var v_w = beta * vs_head.unsafe_load(t)

                var vp = vp_head.unsafe_offset(t * bytes_per_vec)
                for d in range(dim):
                    var b_off = (d >> 3) * 3
                    var bits24 = (
                        Int(vp.unsafe_load(b_off))
                        | (Int(vp.unsafe_load(b_off + 1)) << 8)
                        | (Int(vp.unsafe_load(b_off + 2)) << 16)
                    )
                    var code_v = (bits24 >> ((d & 7) * 3)) & 7
                    out_buf.unsafe_store(
                        d, out_buf.unsafe_load(d) * alpha + v_w * codebook.unsafe_load(code_v)
                    )

            var inv_l = Float32(1.0) / l_sum if l_sum > Float32(0.0) else Float32(0.0)
            for d in range(dim):
                out_buf.unsafe_store(d, out_buf.unsafe_load(d) * inv_l)

            _cpu_so4(out_buf, qv_head, dim, True)
            _cpu_fwht(out_buf, dim)

            for d in range(dim):
                out_ptr.unsafe_store(d, out_buf.unsafe_load(d))


@extensibility.register("mate_isoquant_decode_attn")
struct MateIsoQuantDecodeAttnOp:
    @staticmethod
    def execute[
        target: StaticString,
    ](
        out_y: Some[Output & Tensor & TileTensorable],
        q: Some[Input & Tensor & TileTensorable],
        k_packed: Some[Input & Tensor & TileTensorable],
        k_scales: Some[Input & Tensor & TileTensorable],
        v_packed: Some[Input & Tensor & TileTensorable],
        v_scales: Some[Input & Tensor & TileTensorable],
        quats_k: Some[Input & Tensor & TileTensorable],
        quats_v: Some[Input & Tensor & TileTensorable],
        codebook: Some[Input & Tensor & TileTensorable],
        attn_scale_t: Some[Input & Tensor & TileTensorable],
        ctx: DeviceContext,
    ) raises:
        var out_t = out_y.to_tile_tensor()
        var q_t = q.to_tile_tensor()
        var kp_t = k_packed.to_tile_tensor()
        var ks_t = k_scales.to_tile_tensor()
        var vp_t = v_packed.to_tile_tensor()
        var vs_t = v_scales.to_tile_tensor()
        var qk_t = quats_k.to_tile_tensor()
        var qv_t = quats_v.to_tile_tensor()
        var cb_t = codebook.to_tile_tensor()
        var sc_t = attn_scale_t.to_tile_tensor()

        var batch_sz = Int(out_t.dim[0]())
        var n_q_heads = Int(out_t.dim[1]())
        var dim = Int(out_t.dim[2]())
        var n_kv_heads = Int(ks_t.dim[1]())
        var seq_len = Int(ks_t.dim[2]())
        if batch_sz == 0 or n_q_heads == 0 or n_kv_heads == 0 or seq_len == 0 or dim == 0 or dim > 256:
            return

        var out_ptr = out_t.ptr.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]().bitcast[Float32]()
        var q_ptr = q_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().bitcast[Float32]()
        var kp_ptr = kp_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().bitcast[UInt8]()
        var ks_ptr = ks_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().bitcast[Float32]()
        var vp_ptr = vp_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().bitcast[UInt8]()
        var vs_ptr = vs_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().bitcast[Float32]()
        var qk_ptr = qk_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().bitcast[Float32]()
        var qv_ptr = qv_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().bitcast[Float32]()
        var cb_ptr = cb_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().bitcast[Float32]()
        var sc_ptr = sc_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().bitcast[Float32]()

        comptime if is_cpu[target]():
            _isoquant_decode_attn_cpu(
                q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, qk_ptr, qv_ptr, cb_ptr, sc_ptr, out_ptr,
                batch_sz, n_q_heads, n_kv_heads, seq_len, dim,
            )
        elif is_gpu[target]():
            ctx.enqueue_function[isoquant_decode_attn_gpu_kernel](
                q_ptr,
                kp_ptr,
                ks_ptr,
                vp_ptr,
                vs_ptr,
                qk_ptr,
                qv_ptr,
                cb_ptr,
                sc_ptr,
                out_ptr,
                Int64(batch_sz),
                Int64(n_q_heads),
                Int64(n_kv_heads),
                Int64(seq_len),
                Int64(dim),
                grid_dim=(n_q_heads, batch_sz),
                block_dim=(128,),
            )


def isoquant_decode_attn_v2_gpu_kernel(
    q: Pointer[Float32, ImmutAnyOrigin],
    k_packed: Pointer[UInt8, ImmutAnyOrigin],
    k_scales: Pointer[Float32, ImmutAnyOrigin],
    v_packed: Pointer[UInt8, ImmutAnyOrigin],
    v_scales: Pointer[Float32, ImmutAnyOrigin],
    quats_k: Pointer[Float32, ImmutAnyOrigin],
    quats_v: Pointer[Float32, ImmutAnyOrigin],
    codebook: Pointer[Float32, ImmutAnyOrigin],
    attn_scale: Float32,
    out_y: Pointer[Float32, MutAnyOrigin],
    batch_sz_i64: Int64,
    n_q_heads_i64: Int64,
    n_kv_heads_i64: Int64,
    seq_len_i64: Int64,
    dim_i64: Int64,
):
    """MAX 26.7 custom.declare() v2 IsoQuant decode attention accepting native Float32 attn_scale."""
    var scale_slot = stack_allocation[1, Float32]()
    scale_slot.unsafe_store(0, attn_scale)
    var sc_immut = scale_slot.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]()
    isoquant_decode_attn_gpu_kernel(
        q, k_packed, k_scales, v_packed, v_scales, quats_k, quats_v, codebook,
        sc_immut, out_y, batch_sz_i64, n_q_heads_i64, n_kv_heads_i64, seq_len_i64, dim_i64,
    )


@extensibility.register("mate_isoquant_decode_attn_v2")
struct MateIsoQuantDecodeAttnV2Op:
    """MAX 26.7 custom.declare() op with native Float32 attn_scale attribute (no 1-element tensor)."""
    @staticmethod
    def execute[
        target: StaticString,
        attn_scale: Float32 = Float32(0.0883883476),
    ](
        out_y: Some[Output & Tensor & TileTensorable],
        q: Some[Input & Tensor & TileTensorable],
        k_packed: Some[Input & Tensor & TileTensorable],
        k_scales: Some[Input & Tensor & TileTensorable],
        v_packed: Some[Input & Tensor & TileTensorable],
        v_scales: Some[Input & Tensor & TileTensorable],
        quats_k: Some[Input & Tensor & TileTensorable],
        quats_v: Some[Input & Tensor & TileTensorable],
        codebook: Some[Input & Tensor & TileTensorable],
        ctx: DeviceContext,
    ) raises:
        var out_t = out_y.to_tile_tensor()
        var q_t = q.to_tile_tensor()
        var kp_t = k_packed.to_tile_tensor()
        var ks_t = k_scales.to_tile_tensor()
        var vp_t = v_packed.to_tile_tensor()
        var vs_t = v_scales.to_tile_tensor()
        var qk_t = quats_k.to_tile_tensor()
        var qv_t = quats_v.to_tile_tensor()
        var cb_t = codebook.to_tile_tensor()

        var batch_sz = Int(out_t.dim[0]())
        var n_q_heads = Int(out_t.dim[1]())
        var dim = Int(out_t.dim[2]())
        var n_kv_heads = Int(ks_t.dim[1]())
        var seq_len = Int(ks_t.dim[2]())
        if batch_sz == 0 or n_q_heads == 0 or n_kv_heads == 0 or seq_len == 0 or dim == 0 or dim > 256:
            return

        var out_ptr = out_t.ptr.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]().unsafe_bitcast[Float32]()
        var q_ptr = q_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var kp_ptr = kp_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[UInt8]()
        var ks_ptr = ks_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var vp_ptr = vp_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[UInt8]()
        var vs_ptr = vs_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var qk_ptr = qk_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var qv_ptr = qv_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var cb_ptr = cb_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()

        comptime if is_cpu[target]():
            var sc_buf = stack_allocation[1, Float32]()
            sc_buf.unsafe_store(0, attn_scale)
            var sc_ptr = sc_buf.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]()
            _isoquant_decode_attn_cpu(
                q_ptr, kp_ptr, ks_ptr, vp_ptr, vs_ptr, qk_ptr, qv_ptr, cb_ptr, sc_ptr, out_ptr,
                batch_sz, n_q_heads, n_kv_heads, seq_len, dim,
            )
        elif is_gpu[target]():
            ctx.enqueue_function[isoquant_decode_attn_v2_gpu_kernel](
                q_ptr,
                kp_ptr,
                ks_ptr,
                vp_ptr,
                vs_ptr,
                qk_ptr,
                qv_ptr,
                cb_ptr,
                attn_scale,
                out_ptr,
                Int64(batch_sz),
                Int64(n_q_heads),
                Int64(n_kv_heads),
                Int64(seq_len),
                Int64(dim),
                grid_dim=(n_q_heads, batch_sz),
                block_dim=(128,),
            )


@always_inline
def _write_bits_le(stream: Pointer[UInt8, MutAnyOrigin], bit_pos: Int, width: Int, val: Int):
    var byte_idx = bit_pos >> 3
    var bit_off = bit_pos & 7
    var shifted = val << bit_off
    stream.unsafe_store(byte_idx, UInt8(Int(stream.unsafe_load(byte_idx)) | (shifted & 0xFF)))
    if bit_off + width > 8:
        stream.unsafe_store(
            byte_idx + 1,
            UInt8(Int(stream.unsafe_load(byte_idx + 1)) | ((shifted >> 8) & 0xFF)),
        )


def cptc_encode_tiles_gpu_kernel(
    tiles: Pointer[Float32, ImmutAnyOrigin],
    state_vals: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
    packed_out: Pointer[UInt8, MutAnyOrigin],
    scales_out: Pointer[Float32, MutAnyOrigin],
    num_tiles_i64: Int64,
):
    """One 256-thread block per 256-weight tile; 2-pass exact tail-biting Viterbi in shared memory.

    Supports trellis_depth <= 10 and n_surv = 2^(depth - bits) <= 256 (all 2b/3b/4b configs at L<=10).
    """
    var tile_idx = Int(block_idx.x)
    var cap_tiles = Int(num_tiles_i64)
    var req_tiles = Int(cfg.unsafe_load(4))
    var n_tiles = req_tiles if (req_tiles > 0 and req_tiles < cap_tiles) else cap_tiles
    if tile_idx >= n_tiles:
        return

    var tid = Int(thread_idx.x)
    var bits = Int(cfg.unsafe_load(0))
    var trellis_depth = Int(cfg.unsafe_load(1))
    var m_bits = trellis_depth - bits
    var n_surv = 1 << m_bits
    var surv_mask = n_surv - 1
    var n_sym = 1 << bits
    var n_states = 1 << trellis_depth
    var bytes_per_tile = (256 * bits) >> 3

    var sh_sv = stack_allocation[1024, Float32, address_space=AddressSpace.SHARED]()
    var sh_norm = stack_allocation[256, Float32, address_space=AddressSpace.SHARED]()
    var sh_ca = stack_allocation[256, Float32, address_space=AddressSpace.SHARED]()
    var sh_cb = stack_allocation[256, Float32, address_space=AddressSpace.SHARED]()
    var sh_bp = stack_allocation[32768, UInt8, address_space=AddressSpace.SHARED]()
    var sh_syms = stack_allocation[256, UInt8, address_space=AddressSpace.SHARED]()
    var sh_best_s = stack_allocation[1, Int32, address_space=AddressSpace.SHARED]()

    # Load state reconstruction table into shared memory (up to 1024 floats = 4 KB).
    var s_idx = tid
    while s_idx < n_states:
        sh_sv.unsafe_store(s_idx, state_vals.unsafe_load(s_idx))
        s_idx += 256

    # Load tile and compute RMS scale via 256-thread reduction.
    var w_val = tiles.unsafe_load(tile_idx * 256 + tid)
    sh_norm.unsafe_store(tid, w_val)
    sh_ca.unsafe_store(tid, w_val * w_val)
    barrier()

    var stride = 128
    while stride > 0:
        if tid < stride:
            sh_ca.unsafe_store(tid, sh_ca.unsafe_load(tid) + sh_ca.unsafe_load(tid + stride))
        barrier()
        stride >>= 1

    var rms = sqrt(sh_ca.unsafe_load(0) / Float32(256.0))
    if rms < Float32(1e-8):
        rms = Float32(1.0)
    if tid == 0:
        scales_out.unsafe_store(tile_idx, rms)
    sh_norm.unsafe_store(tid, w_val / rms)
    barrier()

    # Pass 1: unconstrained forward pass to find the best tail-biting cycle state.
    if tid < n_surv:
        sh_ca.unsafe_store(tid, Float32(0.0))
    barrier()

    for t in range(256):
        var tgt = sh_norm.unsafe_load(t)
        if tid < n_surv:
            var q_base = tid << bits
            var best_c = Float32(1e30)
            if (t & 1) == 0:
                for d in range(n_sym):
                    var q = q_base | d
                    var diff = tgt - sh_sv.unsafe_load(q)
                    var c = sh_ca.unsafe_load(q & surv_mask) + diff * diff
                    if c < best_c:
                        best_c = c
                sh_cb.unsafe_store(tid, best_c)
            else:
                for d in range(n_sym):
                    var q = q_base | d
                    var diff = tgt - sh_sv.unsafe_load(q)
                    var c = sh_cb.unsafe_load(q & surv_mask) + diff * diff
                    if c < best_c:
                        best_c = c
                sh_ca.unsafe_store(tid, best_c)
        barrier()

    if tid == 0:
        var best_s = 0
        var best_c = sh_ca.unsafe_load(0)
        for s in range(1, n_surv):
            var c = sh_ca.unsafe_load(s)
            if c < best_c:
                best_c = c
                best_s = s
        sh_best_s.unsafe_store(0, Int32(best_s))
    barrier()

    var start_s = Int(sh_best_s.unsafe_load(0))

    # Pass 2: constrain start and end to start_s, packing 2 backpointers per byte per survivor row.
    if tid < n_surv:
        sh_ca.unsafe_store(tid, Float32(0.0) if tid == start_s else Float32(1e30))
    barrier()

    var bp_row_off = tid * 128
    var saved_lo = 0
    for t in range(256):
        var tgt = sh_norm.unsafe_load(t)
        if tid < n_surv:
            var q_base = tid << bits
            var best_c = Float32(1e30)
            var best_d = 0
            if (t & 1) == 0:
                for d in range(n_sym):
                    var q = q_base | d
                    var diff = tgt - sh_sv.unsafe_load(q)
                    var c = sh_ca.unsafe_load(q & surv_mask) + diff * diff
                    if c < best_c:
                        best_c = c
                        best_d = d
                sh_cb.unsafe_store(tid, best_c)
                saved_lo = best_d
            else:
                for d in range(n_sym):
                    var q = q_base | d
                    var diff = tgt - sh_sv.unsafe_load(q)
                    var c = sh_cb.unsafe_load(q & surv_mask) + diff * diff
                    if c < best_c:
                        best_c = c
                        best_d = d
                sh_ca.unsafe_store(tid, best_c)
                sh_bp.unsafe_store(bp_row_off + (t >> 1), UInt8(saved_lo | (best_d << 4)))
        barrier()

    if tid == 0:
        var cur_s = start_s
        for rev in range(256):
            var t = 255 - rev
            var packed_bp = Int(sh_bp.unsafe_load(cur_s * 128 + (t >> 1)))
            var d = (packed_bp & 0xF) if ((t & 1) == 0) else (packed_bp >> 4)
            var q = (cur_s << bits) | d
            sh_syms.unsafe_store(t, UInt8(q >> m_bits))
            cur_s = q & surv_mask

        var out_ptr = packed_out.unsafe_offset(tile_idx * bytes_per_tile)
        for i in range(bytes_per_tile):
            out_ptr.unsafe_store(i, UInt8(0))
        for t in range(256):
            _write_bits_le(out_ptr, t * bits, bits, Int(sh_syms.unsafe_load(t)))


def _cptc_encode_tiles_cpu(
    tiles: Pointer[Float32, ImmutAnyOrigin],
    state_vals: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
    packed_out: Pointer[UInt8, MutAnyOrigin],
    scales_out: Pointer[Float32, MutAnyOrigin],
    num_tiles: Int,
):
    var req_tiles = Int(cfg.unsafe_load(4))
    var n_tiles = req_tiles if (req_tiles > 0 and req_tiles < num_tiles) else num_tiles
    var bits = Int(cfg.unsafe_load(0))
    var trellis_depth = Int(cfg.unsafe_load(1))
    var m_bits = trellis_depth - bits
    var n_surv = 1 << m_bits
    var surv_mask = n_surv - 1
    var n_sym = 1 << bits
    var bytes_per_tile = (256 * bits) >> 3

    var norm_buf = List[Float32](length=256, fill=Float32(0.0))
    var cost_a = List[Float32](length=n_surv, fill=Float32(0.0))
    var cost_b = List[Float32](length=n_surv, fill=Float32(0.0))
    var backptr = List[UInt8](length=256 * n_surv, fill=UInt8(0))
    var syms = List[UInt8](length=256, fill=UInt8(0))

    for tile_idx in range(n_tiles):
        var w_ptr = tiles.unsafe_offset(tile_idx * 256)
        var sum_sq = Float32(0.0)
        for i in range(256):
            var v = w_ptr.unsafe_load(i)
            sum_sq += v * v
        var rms = sqrt(sum_sq / Float32(256.0))
        if rms < Float32(1e-8):
            rms = Float32(1.0)
        scales_out.unsafe_store(tile_idx, rms)
        var inv_rms = Float32(1.0) / rms
        for i in range(256):
            norm_buf[i] = w_ptr.unsafe_load(i) * inv_rms

        for s in range(n_surv):
            cost_a[s] = Float32(0.0)
        for t in range(256):
            var tgt = norm_buf[t]
            if (t & 1) == 0:
                for ns in range(n_surv):
                    var q_base = ns << bits
                    var best_c = Float32(1e30)
                    for d in range(n_sym):
                        var q = q_base | d
                        var diff = tgt - state_vals.unsafe_load(q)
                        var c = cost_a[q & surv_mask] + diff * diff
                        if c < best_c:
                            best_c = c
                    cost_b[ns] = best_c
            else:
                for ns in range(n_surv):
                    var q_base = ns << bits
                    var best_c = Float32(1e30)
                    for d in range(n_sym):
                        var q = q_base | d
                        var diff = tgt - state_vals.unsafe_load(q)
                        var c = cost_b[q & surv_mask] + diff * diff
                        if c < best_c:
                            best_c = c
                    cost_a[ns] = best_c

        var best_s = 0
        var best_c = cost_a[0]
        for s in range(1, n_surv):
            if cost_a[s] < best_c:
                best_c = cost_a[s]
                best_s = s

        for s in range(n_surv):
            cost_a[s] = Float32(0.0) if s == best_s else Float32(1e30)
        for t in range(256):
            var tgt = norm_buf[t]
            var bp_off = t * n_surv
            if (t & 1) == 0:
                for ns in range(n_surv):
                    var q_base = ns << bits
                    var bc = Float32(1e30)
                    var bd = 0
                    for d in range(n_sym):
                        var q = q_base | d
                        var diff = tgt - state_vals.unsafe_load(q)
                        var c = cost_a[q & surv_mask] + diff * diff
                        if c < bc:
                            bc = c
                            bd = d
                    cost_b[ns] = bc
                    backptr[bp_off + ns] = UInt8(bd)
            else:
                for ns in range(n_surv):
                    var q_base = ns << bits
                    var bc = Float32(1e30)
                    var bd = 0
                    for d in range(n_sym):
                        var q = q_base | d
                        var diff = tgt - state_vals.unsafe_load(q)
                        var c = cost_b[q & surv_mask] + diff * diff
                        if c < bc:
                            bc = c
                            bd = d
                    cost_a[ns] = bc
                    backptr[bp_off + ns] = UInt8(bd)

        var cur_s = best_s
        for rev in range(256):
            var t = 255 - rev
            var d = Int(backptr[t * n_surv + cur_s])
            var q = (cur_s << bits) | d
            syms[t] = UInt8(q >> m_bits)
            cur_s = q & surv_mask

        var out_ptr = packed_out.unsafe_offset(tile_idx * bytes_per_tile)
        for i in range(bytes_per_tile):
            out_ptr.unsafe_store(i, UInt8(0))
        for t in range(256):
            _write_bits_le(out_ptr, t * bits, bits, Int(syms[t]))


@extensibility.register("mate_cptc_encode_tiles")
struct MateCPTCEncodeTilesOp:
    @staticmethod
    def execute[
        target: StaticString,
    ](
        packed_out: Some[Output & Tensor & TileTensorable],
        scales_out: Some[Output & Tensor & TileTensorable],
        tiles: Some[Input & Tensor & TileTensorable],
        state_vals: Some[Input & Tensor & TileTensorable],
        cfg: Some[Input & Tensor & TileTensorable],
        ctx: DeviceContext,
    ) raises:
        var p_t = packed_out.to_tile_tensor()
        var s_t = scales_out.to_tile_tensor()
        var w_t = tiles.to_tile_tensor()
        var sv_t = state_vals.to_tile_tensor()
        var cfg_t = cfg.to_tile_tensor()

        var num_tiles = Int(w_t.dim[0]())
        if num_tiles == 0:
            return

        var p_ptr = p_t.ptr.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]().bitcast[UInt8]()
        var s_ptr = s_t.ptr.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]().bitcast[Float32]()
        var w_ptr = w_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().bitcast[Float32]()
        var sv_ptr = sv_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().bitcast[Float32]()
        var cfg_ptr = cfg_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().bitcast[Int32]()

        comptime if is_cpu[target]():
            _cptc_encode_tiles_cpu(w_ptr, sv_ptr, cfg_ptr, p_ptr, s_ptr, num_tiles)
        elif is_gpu[target]():
            ctx.enqueue_function[cptc_encode_tiles_gpu_kernel](
                w_ptr,
                sv_ptr,
                cfg_ptr,
                p_ptr,
                s_ptr,
                Int64(num_tiles),
                grid_dim=(num_tiles,),
                block_dim=(256,),
            )


def cptc_decode_tiles_gpu_kernel(
    packed: Pointer[UInt8, ImmutAnyOrigin],
    scales: Pointer[Float32, ImmutAnyOrigin],
    state_vals: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
    out_tiles: Pointer[Float32, MutAnyOrigin],
    num_tiles_i64: Int64,
):
    """One 256-thread block per tile; parallel sliding-window CPTC tail-biting decode."""
    var tile_idx = Int(block_idx.x)
    var cap_tiles = Int(num_tiles_i64)
    var req_tiles = Int(cfg.unsafe_load(4))
    var n_tiles = req_tiles if (req_tiles > 0 and req_tiles < cap_tiles) else cap_tiles
    if tile_idx >= n_tiles:
        return

    var tid = Int(thread_idx.x)
    var bits = Int(cfg.unsafe_load(0))
    var trellis_depth = Int(cfg.unsafe_load(1))
    var m_bits = trellis_depth - bits
    var total_bits = 256 * bits
    var bytes_per_tile = total_bits >> 3

    var tptr = packed.unsafe_offset(tile_idx * bytes_per_tile)
    var scale = scales.unsafe_load(tile_idx)
    var q = _read_bits_wrap(tptr, tid * bits - m_bits, trellis_depth, total_bits)
    out_tiles.unsafe_store(tile_idx * 256 + tid, state_vals.unsafe_load(q) * scale)


def _cptc_decode_tiles_cpu(
    packed: Pointer[UInt8, ImmutAnyOrigin],
    scales: Pointer[Float32, ImmutAnyOrigin],
    state_vals: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
    out_tiles: Pointer[Float32, MutAnyOrigin],
    num_tiles: Int,
):
    var req_tiles = Int(cfg.unsafe_load(4))
    var n_tiles = req_tiles if (req_tiles > 0 and req_tiles < num_tiles) else num_tiles
    var bits = Int(cfg.unsafe_load(0))
    var trellis_depth = Int(cfg.unsafe_load(1))
    var m_bits = trellis_depth - bits
    var total_bits = 256 * bits
    var bytes_per_tile = total_bits >> 3
    for tile_idx in range(n_tiles):
        var tptr = packed.unsafe_offset(tile_idx * bytes_per_tile)
        var scale = scales.unsafe_load(tile_idx)
        for t in range(256):
            var q = _read_bits_wrap(tptr, t * bits - m_bits, trellis_depth, total_bits)
            out_tiles.unsafe_store(tile_idx * 256 + t, state_vals.unsafe_load(q) * scale)


@extensibility.register("mate_cptc_decode_tiles")
struct MateCPTCDecodeTilesOp:
    @staticmethod
    def execute[
        target: StaticString,
    ](
        out_tiles: Some[Output & Tensor & TileTensorable],
        packed: Some[Input & Tensor & TileTensorable],
        scales: Some[Input & Tensor & TileTensorable],
        state_vals: Some[Input & Tensor & TileTensorable],
        cfg: Some[Input & Tensor & TileTensorable],
        ctx: DeviceContext,
    ) raises:
        var out_t = out_tiles.to_tile_tensor()
        var p_t = packed.to_tile_tensor()
        var s_t = scales.to_tile_tensor()
        var sv_t = state_vals.to_tile_tensor()
        var cfg_t = cfg.to_tile_tensor()

        var num_tiles = Int(out_t.dim[0]())
        if num_tiles == 0:
            return

        var out_ptr = out_t.ptr.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]().bitcast[Float32]()
        var p_ptr = p_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().bitcast[UInt8]()
        var s_ptr = s_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().bitcast[Float32]()
        var sv_ptr = sv_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().bitcast[Float32]()
        var cfg_ptr = cfg_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().bitcast[Int32]()

        comptime if is_cpu[target]():
            _cptc_decode_tiles_cpu(p_ptr, s_ptr, sv_ptr, cfg_ptr, out_ptr, num_tiles)
        elif is_gpu[target]():
            ctx.enqueue_function[cptc_decode_tiles_gpu_kernel](
                p_ptr,
                s_ptr,
                sv_ptr,
                cfg_ptr,
                out_ptr,
                Int64(num_tiles),
                grid_dim=(num_tiles,),
                block_dim=(256,),
            )

