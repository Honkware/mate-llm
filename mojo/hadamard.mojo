"""Normalized subspace Fast Walsh-Hadamard Transforms (FWHT) with SIMD."""
from std.memory import Pointer
from std.math import sqrt


comptime SUBSPACE_DIM = 128
comptime INV_SQRT_128 = Float32(0.08838834764831845)


def fwht_block_inplace[m: MutOrigin](buf: Pointer[Float32, m], block_size: Int):
    """Normalized in-place Walsh-Hadamard transform on one power-of-2 block.

    Self-inverse orthogonal: H_B = H_B^T = H_B^-1. Uses 8-wide SIMD for stages
    with stride >= 8 and scalar butterfly pairs for strides 1, 2, 4.
    """
    var stride = 1
    while stride < 8 and stride < block_size:
        var step = stride * 2
        var base = 0
        while base < block_size:
            for j in range(stride):
                var u = buf.unsafe_load(base + j)
                var v = buf.unsafe_load(base + j + stride)
                buf.unsafe_store(base + j, u + v)
                buf.unsafe_store(base + j + stride, u - v)
            base += step
        stride = step

    while stride < block_size:
        var step = stride * 2
        var base = 0
        while base < block_size:
            var j = 0
            while j + 8 <= stride:
                var u = buf.unsafe_load[width=8](base + j)
                var v = buf.unsafe_load[width=8](base + j + stride)
                buf.unsafe_store[width=8](base + j, u + v)
                buf.unsafe_store[width=8](base + j + stride, u - v)
                j += 8
            while j < stride:
                var u = buf.unsafe_load(base + j)
                var v = buf.unsafe_load(base + j + stride)
                buf.unsafe_store(base + j, u + v)
                buf.unsafe_store(base + j + stride, u - v)
                j += 1
            base += step
        stride = step

    var scale = INV_SQRT_128 if block_size == 128 else Float32(1.0) / sqrt(Float32(block_size))
    var vs = SIMD[DType.float32, 8](scale)
    var i = 0
    while i + 8 <= block_size:
        buf.unsafe_store[width=8](i, buf.unsafe_load[width=8](i) * vs)
        i += 8
    while i < block_size:
        buf.unsafe_store(i, buf.unsafe_load(i) * scale)
        i += 1


def fwht_rows_inplace[m: MutOrigin](
    data: Pointer[Float32, m],
    rows: Int,
    cols: Int,
    block_size: Int,
):
    """Apply normalized subspace FWHT independently to each block_size slice along cols."""
    for r in range(rows):
        var row_ptr = data.unsafe_offset(r * cols)
        var c = 0
        while c + block_size <= cols:
            fwht_block_inplace(row_ptr.unsafe_offset(c), block_size)
            c += block_size


def signed_fwht_rows[o_src: Origin, o_sgn: Origin, m_dst: MutOrigin](
    src: Pointer[Float32, o_src],
    signs: Pointer[Int8, o_sgn],
    dst: Pointer[Float32, m_dst],
    rows: Int,
    cols: Int,
    block_size: Int,
    inverse: Bool,
):
    """Apply randomized subspace Hadamard V = H_B * diag(s) (or V^T = diag(s) * H_B)."""
    for r in range(rows):
        var s_row = src.unsafe_offset(r * cols)
        var d_row = dst.unsafe_offset(r * cols)
        if not inverse:
            var c = 0
            while c + 8 <= cols:
                var x = s_row.unsafe_load[width=8](c)
                var sg = signs.unsafe_load[width=8](c).cast[DType.float32]()
                d_row.unsafe_store[width=8](c, x * sg)
                c += 8
            while c < cols:
                d_row.unsafe_store(c, s_row.unsafe_load(c) * Float32(signs.unsafe_load(c)))
                c += 1
            var b = 0
            while b + block_size <= cols:
                fwht_block_inplace(d_row.unsafe_offset(b), block_size)
                b += block_size
        else:
            var c = 0
            while c + 8 <= cols:
                d_row.unsafe_store[width=8](c, s_row.unsafe_load[width=8](c))
                c += 8
            while c < cols:
                d_row.unsafe_store(c, s_row.unsafe_load(c))
                c += 1
            var b = 0
            while b + block_size <= cols:
                fwht_block_inplace(d_row.unsafe_offset(b), block_size)
                b += block_size
            c = 0
            while c + 8 <= cols:
                var x = d_row.unsafe_load[width=8](c)
                var sg = signs.unsafe_load[width=8](c).cast[DType.float32]()
                d_row.unsafe_store[width=8](c, x * sg)
                c += 8
            while c < cols:
                d_row.unsafe_store(c, d_row.unsafe_load(c) * Float32(signs.unsafe_load(c)))
                c += 1
