"""Hardware-agnostic Mojo GPU kernels + MAX CustomOpLibrary wrappers.

Compile and load through Modular MAX (`max.experimental.torch.CustomOpLibrary`)
on NVIDIA CUDA, AMD ROCm, or Apple Metal GPUs for zero-copy PyTorch dispatch.
Core CPU/GPU arithmetic (CPTC LUT indexing, bit decoding, SO(4) quaternion
rotations) matches `mojo/cptc.mojo`, `mojo/gemm.mojo`, and `mojo/isoquant.mojo`.
"""
from max import compiler
from max.gpu import block_idx, block_dim, thread_idx, barrier
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.tensor import InputTensor, OutputTensor
from std.math import exp, sqrt
from std.memory import Pointer, stack_allocation


comptime SUBSPACE_DIM = 128
comptime CPTC_HALF_LEN = 64
comptime CPTC_FULL_LEN = 127
comptime ISOQUANT_CB_LEN = 8


@always_inline
def _gpu_cptc_decode_f32[o: Origin](
    q: UInt16,
    a0: UInt16,
    a1: UInt16,
    lut: Pointer[Float32, o, address_space=AddressSpace.SHARED],
) -> Float32:
    var x0 = Int((a0 * q) >> 10)
    var x1 = Int((a1 * q) >> 10)
    var idx = x0 + x1
    var is_neg = idx >= CPTC_HALF_LEN
    var lut_idx = (CPTC_FULL_LEN - 1) - idx if is_neg else idx
    var val = lut.unsafe_load(lut_idx)
    return -val if is_neg else val


@always_inline
def _gpu_read_bits_le(stream: Pointer[UInt8, ImmutAnyOrigin], bit_pos: Int, width: Int) -> Int:
    var byte_idx = bit_pos >> 3
    var bit_off = bit_pos & 7
    var word = Int(stream.unsafe_load(byte_idx))
    if bit_off + width > 8:
        word |= Int(stream.unsafe_load(byte_idx + 1)) << 8
    if bit_off + width > 16:
        word |= Int(stream.unsafe_load(byte_idx + 2)) << 16
    return (word >> bit_off) & ((1 << width) - 1)


def trellis_linear_fwd_gpu_kernel(
    x_rot: Pointer[Float32, ImmutAnyOrigin],
    packed_w: Pointer[UInt8, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    lut_f32: Pointer[Float32, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    batch_m: Int,
    out_n: Int,
    in_k: Int,
    bits: Int,
    trellis_depth: Int,
    a0: UInt16,
    a1: UInt16,
):
    """One thread block per (batch row m, output row pair p); 64-entry LUT cached in shared memory."""
    var shared_lut = stack_allocation[CPTC_HALF_LEN, Float32, address_space=AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    if tid < CPTC_HALF_LEN:
        shared_lut.unsafe_store(tid, lut_f32.unsafe_load(tid))
    barrier()

    var p = Int(block_idx.x)
    var m = Int(block_idx.y)
    var row0 = p * 2
    var row1 = row0 + 1
    if m >= batch_m or row0 >= out_n:
        return

    var n_groups = in_k // SUBSPACE_DIM
    var bytes_per_tile = (256 * bits) >> 3
    var m_bits = trellis_depth - bits
    var total_bits = 256 * bits

    # Each thread handles a subset of 128-dim Hadamard groups and reduces via shared memory.
    var part0 = Float32(0.0)
    var part1 = Float32(0.0)
    var g = tid
    while g < n_groups:
        var tile_idx = p * n_groups + g
        var scale = tile_scales.unsafe_load(tile_idx)
        var tptr = packed_w.unsafe_offset(tile_idx * bytes_per_tile)
        var state = _gpu_read_bits_le(tptr, total_bits - m_bits, m_bits) if m_bits > 0 else 0
        var xm = x_rot.unsafe_offset(m * in_k + g * SUBSPACE_DIM)

        for t in range(SUBSPACE_DIM):
            var sym = _gpu_read_bits_le(tptr, t * bits, bits)
            var q = state | (sym << m_bits)
            part0 += xm.unsafe_load(t) * _gpu_cptc_decode_f32(UInt16(q), a0, a1, shared_lut) * scale
            state = q >> bits

        if row1 < out_n:
            for t in range(SUBSPACE_DIM):
                var sym = _gpu_read_bits_le(tptr, (SUBSPACE_DIM + t) * bits, bits)
                var q = state | (sym << m_bits)
                part1 += xm.unsafe_load(t) * _gpu_cptc_decode_f32(UInt16(q), a0, a1, shared_lut) * scale
                state = q >> bits

        g += Int(block_dim.x)

    var red0 = stack_allocation[128, Float32, address_space=AddressSpace.SHARED]()
    var red1 = stack_allocation[128, Float32, address_space=AddressSpace.SHARED]()
    if tid < 128:
        red0.unsafe_store(tid, part0)
        red1.unsafe_store(tid, part1)
    barrier()

    var stride = 64
    while stride > 0:
        if tid < stride:
            red0.unsafe_store(tid, red0.unsafe_load(tid) + red0.unsafe_load(tid + stride))
            red1.unsafe_store(tid, red1.unsafe_load(tid) + red1.unsafe_load(tid + stride))
        barrier()
        stride >>= 1

    if tid == 0:
        y_out.unsafe_store(m * out_n + row0, red0.unsafe_load(0))
        if row1 < out_n:
            y_out.unsafe_store(m * out_n + row1, red1.unsafe_load(0))


@always_inline
def _gpu_read_bits_wrap(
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
        return _gpu_read_bits_le(stream, pos, width)
    var lo_w = total_bits - pos
    var hi_w = width - lo_w
    var lo = _gpu_read_bits_le(stream, pos, lo_w)
    var hi = _gpu_read_bits_le(stream, 0, hi_w)
    return lo | (hi << lo_w)


def trellis_linear_bwd_dx_gpu_kernel(
    dy: Pointer[Float32, ImmutAnyOrigin],
    packed_w: Pointer[UInt8, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    lut_f32: Pointer[Float32, ImmutAnyOrigin],
    dx_rot_out: Pointer[Float32, MutAnyOrigin],
    batch_m: Int,
    out_n: Int,
    in_k: Int,
    bits: Int,
    trellis_depth: Int,
    a0: UInt16,
    a1: UInt16,
):
    """Tile-transposed Trellis-QLoRA dX kernel on GPU: decodes 2x128 tiles into registers only."""
    var shared_lut = stack_allocation[CPTC_HALF_LEN, Float32, address_space=AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    if tid < CPTC_HALF_LEN:
        shared_lut.unsafe_store(tid, lut_f32.unsafe_load(tid))
    barrier()

    var g = Int(block_idx.x)
    var m = Int(block_idx.y)
    var n_groups = in_k // SUBSPACE_DIM
    if m >= batch_m or g >= n_groups or tid >= SUBSPACE_DIM:
        return

    var n_pairs = (out_n + 1) // 2
    var bytes_per_tile = (256 * bits) >> 3
    var m_bits = trellis_depth - bits
    var total_bits = 256 * bits
    var acc = Float32(0.0)

    # Each thread owns one column `tid` inside Hadamard subspace `g`, streaming over output pairs.
    for p in range(n_pairs):
        var row0 = p * 2
        var row1 = row0 + 1
        var tile_idx = p * n_groups + g
        var scale = tile_scales.unsafe_load(tile_idx)
        var tptr = packed_w.unsafe_offset(tile_idx * bytes_per_tile)

        var bit0 = tid * bits
        var w0_q = _gpu_read_bits_wrap(tptr, bit0 - m_bits, trellis_depth, total_bits)
        var g0 = dy.unsafe_load(m * out_n + row0)
        acc += g0 * _gpu_cptc_decode_f32(UInt16(w0_q), a0, a1, shared_lut) * scale

        if row1 < out_n:
            var bit1 = (SUBSPACE_DIM + tid) * bits
            var w1_q = _gpu_read_bits_wrap(tptr, bit1 - m_bits, trellis_depth, total_bits)
            var g1 = dy.unsafe_load(m * out_n + row1)
            acc += g1 * _gpu_cptc_decode_f32(UInt16(w1_q), a0, a1, shared_lut) * scale

    dx_rot_out.unsafe_store(m * in_k + g * SUBSPACE_DIM + tid, acc)


@compiler.register("loom.trellis_linear_fwd")
struct LoomTrellisLinearFwdOp:
    @staticmethod
    def execute[
        target: StaticString,
        bits: Int,
        trellis_depth: Int,
        a0: Int,
        a1: Int,
    ](
        y_out: OutputTensor[dtype=DType.float32, rank=2],
        x_rot: InputTensor[dtype=DType.float32, rank=2],
        packed_w: InputTensor[dtype=DType.uint8, rank=1],
        tile_scales: InputTensor[dtype=DType.float32, rank=1],
        lut_f32: InputTensor[dtype=DType.float32, rank=1],
        ctx: DeviceContext,
    ) raises:
        var batch_m = y_out.shape()[0]
        var out_n = y_out.shape()[1]
        var in_k = x_rot.shape()[1]
        var n_pairs = (out_n + 1) // 2
        ctx.enqueue_function[trellis_linear_fwd_gpu_kernel](
            x_rot.unsafe_ptr(),
            packed_w.unsafe_ptr(),
            tile_scales.unsafe_ptr(),
            lut_f32.unsafe_ptr(),
            y_out.unsafe_ptr(),
            batch_m,
            out_n,
            in_k,
            bits,
            trellis_depth,
            UInt16(a0),
            UInt16(a1),
            grid_dim=(n_pairs, batch_m),
            block_dim=(128,),
        )


@compiler.register("loom.trellis_linear_bwd_dx")
struct LoomTrellisLinearBwdDxOp:
    @staticmethod
    def execute[
        target: StaticString,
        bits: Int,
        trellis_depth: Int,
        a0: Int,
        a1: Int,
    ](
        dx_rot_out: OutputTensor[dtype=DType.float32, rank=2],
        dy: InputTensor[dtype=DType.float32, rank=2],
        packed_w: InputTensor[dtype=DType.uint8, rank=1],
        tile_scales: InputTensor[dtype=DType.float32, rank=1],
        lut_f32: InputTensor[dtype=DType.float32, rank=1],
        ctx: DeviceContext,
    ) raises:
        var batch_m = dx_rot_out.shape()[0]
        var in_k = dx_rot_out.shape()[1]
        var out_n = dy.shape()[1]
        var n_groups = in_k // SUBSPACE_DIM
        ctx.enqueue_function[trellis_linear_bwd_dx_gpu_kernel](
            dy.unsafe_ptr(),
            packed_w.unsafe_ptr(),
            tile_scales.unsafe_ptr(),
            lut_f32.unsafe_ptr(),
            dx_rot_out.unsafe_ptr(),
            batch_m,
            out_n,
            in_k,
            bits,
            trellis_depth,
            UInt16(a0),
            UInt16(a1),
            grid_dim=(n_groups, batch_m),
            block_dim=(SUBSPACE_DIM,),
        )


@always_inline
def _gpu_quat_mul_r0(
    p0: Float32, p1: Float32, p2: Float32, p3: Float32,
    q0: Float32, q1: Float32, q2: Float32, q3: Float32,
) -> Float32:
    return p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3


@always_inline
def _gpu_quat_mul_r1(
    p0: Float32, p1: Float32, p2: Float32, p3: Float32,
    q0: Float32, q1: Float32, q2: Float32, q3: Float32,
) -> Float32:
    return p0 * q1 + p1 * q0 + p2 * q3 - p3 * q2


@always_inline
def _gpu_quat_mul_r2(
    p0: Float32, p1: Float32, p2: Float32, p3: Float32,
    q0: Float32, q1: Float32, q2: Float32, q3: Float32,
) -> Float32:
    return p0 * q2 - p1 * q3 + p2 * q0 + p3 * q1


@always_inline
def _gpu_quat_mul_r3(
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

        var t0 = _gpu_quat_mul_r0(l0, l1, l2, l3, v0, v1, v2, v3)
        var t1 = _gpu_quat_mul_r1(l0, l1, l2, l3, v0, v1, v2, v3)
        var t2 = _gpu_quat_mul_r2(l0, l1, l2, l3, v0, v1, v2, v3)
        var t3 = _gpu_quat_mul_r3(l0, l1, l2, l3, v0, v1, v2, v3)

        buf.unsafe_store(off, _gpu_quat_mul_r0(t0, t1, t2, t3, r0, r1, r2, r3))
        buf.unsafe_store(off + 1, _gpu_quat_mul_r1(t0, t1, t2, t3, r0, r1, r2, r3))
        buf.unsafe_store(off + 2, _gpu_quat_mul_r2(t0, t1, t2, t3, r0, r1, r2, r3))
        buf.unsafe_store(off + 3, _gpu_quat_mul_r3(t0, t1, t2, t3, r0, r1, r2, r3))
        b += bdim
    barrier()


def isoquant_decode_attn_gpu_kernel(
    q: Pointer[Float32, ImmutAnyOrigin],
    k_packed: Pointer[UInt8, ImmutAnyOrigin],
    k_scales: Pointer[Float32, ImmutAnyOrigin],
    v_packed: Pointer[UInt8, ImmutAnyOrigin],
    v_scales: Pointer[Float32, ImmutAnyOrigin],
    quats_k: Pointer[Float32, ImmutAnyOrigin],
    quats_v: Pointer[Float32, ImmutAnyOrigin],
    codebook: Pointer[Float32, ImmutAnyOrigin],
    out_y: Pointer[Float32, MutAnyOrigin],
    seq_len: Int,
    dim: Int,
    attn_scale: Float32,
):
    """Single-head GPU compressed-space 3-bit KV decode attention with codebook in shared memory."""
    var tid = Int(thread_idx.x)
    var bdim = Int(block_dim.x)
    var bytes_per_vec = (dim * 3) >> 3

    var shared_cb = stack_allocation[ISOQUANT_CB_LEN, Float32, address_space=AddressSpace.SHARED]()
    var shared_q = stack_allocation[256, Float32, address_space=AddressSpace.SHARED]()
    var shared_out = stack_allocation[256, Float32, address_space=AddressSpace.SHARED]()
    var shared_red = stack_allocation[128, Float32, address_space=AddressSpace.SHARED]()

    if tid < ISOQUANT_CB_LEN:
        shared_cb.unsafe_store(tid, codebook.unsafe_load(tid))
    var d = tid
    while d < dim:
        shared_q.unsafe_store(d, q.unsafe_load(d))
        shared_out.unsafe_store(d, Float32(0.0))
        d += bdim
    barrier()

    _gpu_fwht_shared(shared_q, tid, bdim, dim)
    _gpu_so4_shared(shared_q, quats_k, tid, bdim, dim, False)

    var m_max = Float32(-1e30)
    var l_sum = Float32(0.0)

    for t in range(seq_len):
        var kp = k_packed.unsafe_offset(t * bytes_per_vec)
        var part_dot = Float32(0.0)
        d = tid
        while d < dim:
            var b_off = (d >> 3) * 3
            var bits24 = (
                Int(kp.unsafe_load(b_off))
                | (Int(kp.unsafe_load(b_off + 1)) << 8)
                | (Int(kp.unsafe_load(b_off + 2)) << 16)
            )
            var code_k = (bits24 >> ((d & 7) * 3)) & 7
            part_dot += shared_q.unsafe_load(d) * shared_cb.unsafe_load(code_k)
            d += bdim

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

        var score = shared_red.unsafe_load(0) * k_scales.unsafe_load(t) * attn_scale
        var alpha = Float32(1.0)
        var beta = Float32(1.0)
        if score > m_max:
            alpha = exp(m_max - score)
            m_max = score
        else:
            beta = exp(score - m_max)
        l_sum = l_sum * alpha + beta
        var v_w = beta * v_scales.unsafe_load(t)

        var vp = v_packed.unsafe_offset(t * bytes_per_vec)
        d = tid
        while d < dim:
            var b_off = (d >> 3) * 3
            var bits24 = (
                Int(vp.unsafe_load(b_off))
                | (Int(vp.unsafe_load(b_off + 1)) << 8)
                | (Int(vp.unsafe_load(b_off + 2)) << 16)
            )
            var code_v = (bits24 >> ((d & 7) * 3)) & 7
            var cur = shared_out.unsafe_load(d) * alpha
            shared_out.unsafe_store(d, cur + v_w * shared_cb.unsafe_load(code_v))
            d += bdim
        # Prevent fast warps from overwriting shared_red[0] before slow warps read it.
        barrier()

    var inv_l = Float32(1.0) / l_sum if l_sum > Float32(0.0) else Float32(0.0)
    d = tid
    while d < dim:
        shared_out.unsafe_store(d, shared_out.unsafe_load(d) * inv_l)
        d += bdim
    barrier()

    _gpu_so4_shared(shared_out, quats_v, tid, bdim, dim, True)
    _gpu_fwht_shared(shared_out, tid, bdim, dim)

    d = tid
    while d < dim:
        out_y.unsafe_store(d, shared_out.unsafe_load(d))
        d += bdim


@compiler.register("loom.isoquant_decode_attn")
struct LoomIsoQuantDecodeAttnOp:
    @staticmethod
    def execute[
        target: StaticString,
    ](
        out_y: OutputTensor[dtype=DType.float32, rank=1],
        q: InputTensor[dtype=DType.float32, rank=1],
        k_packed: InputTensor[dtype=DType.uint8, rank=2],
        k_scales: InputTensor[dtype=DType.float32, rank=1],
        v_packed: InputTensor[dtype=DType.uint8, rank=2],
        v_scales: InputTensor[dtype=DType.float32, rank=1],
        quats_k: InputTensor[dtype=DType.float32, rank=1],
        quats_v: InputTensor[dtype=DType.float32, rank=1],
        codebook: InputTensor[dtype=DType.float32, rank=1],
        attn_scale: Float32,
        ctx: DeviceContext,
    ) raises:
        var dim = out_y.shape()[0]
        var seq_len = k_scales.shape()[0]
        ctx.enqueue_function[isoquant_decode_attn_gpu_kernel](
            q.unsafe_ptr(),
            k_packed.unsafe_ptr(),
            k_scales.unsafe_ptr(),
            v_packed.unsafe_ptr(),
            v_scales.unsafe_ptr(),
            quats_k.unsafe_ptr(),
            quats_v.unsafe_ptr(),
            codebook.unsafe_ptr(),
            out_y.unsafe_ptr(),
            seq_len,
            dim,
            attn_scale,
            grid_dim=(1,),
            block_dim=(128,),
        )
