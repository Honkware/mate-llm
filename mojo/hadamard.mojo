"""Normalized subspace Fast Walsh-Hadamard Transforms (FWHT) with SIMD."""
from std.memory import Pointer
from std.math import sqrt
from std.sys.info import CompilationTarget


comptime SUBSPACE_DIM = 128
comptime INV_SQRT_64 = Float32(0.125)
comptime INV_SQRT_128 = Float32(0.08838834764831845)
comptime INV_SQRT_256 = Float32(0.0625)


@always_inline
def _fwht8_reg(v_in: SIMD[DType.float32, 8]) -> SIMD[DType.float32, 8]:
    """Unnormalized 8-point FWHT purely in registers (strides 1, 2, 4)."""
    comptime SGN1 = SIMD[DType.float32, 8](1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0)
    comptime SGN2 = SIMD[DType.float32, 8](1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0)
    comptime SGN4 = SIMD[DType.float32, 8](1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0)

    var v = v_in.shuffle[0, 0, 2, 2, 4, 4, 6, 6]() + v_in.shuffle[1, 1, 3, 3, 5, 5, 7, 7]() * SGN1
    v = v.shuffle[0, 1, 0, 1, 4, 5, 4, 5]() + v.shuffle[2, 3, 2, 3, 6, 7, 6, 7]() * SGN2
    v = v.shuffle[0, 1, 2, 3, 0, 1, 2, 3]() + v.shuffle[4, 5, 6, 7, 4, 5, 6, 7]() * SGN4
    return v


@always_inline
def _fwht16_reg(v_in: SIMD[DType.float32, 16]) -> SIMD[DType.float32, 16]:
    """Unnormalized 16-point FWHT purely in one 512-bit ZMM register (strides 1, 2, 4, 8)."""
    comptime SGN1 = SIMD[DType.float32, 16](
        1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
        1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
    )
    comptime SGN2 = SIMD[DType.float32, 16](
        1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0,
        1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0,
    )
    comptime SGN4 = SIMD[DType.float32, 16](
        1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0,
        1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0,
    )
    comptime SGN8 = SIMD[DType.float32, 16](
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
    )

    var v = (
        v_in.shuffle[0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 14, 14]()
        + v_in.shuffle[1, 1, 3, 3, 5, 5, 7, 7, 9, 9, 11, 11, 13, 13, 15, 15]() * SGN1
    )
    v = (
        v.shuffle[0, 1, 0, 1, 4, 5, 4, 5, 8, 9, 8, 9, 12, 13, 12, 13]()
        + v.shuffle[2, 3, 2, 3, 6, 7, 6, 7, 10, 11, 10, 11, 14, 15, 14, 15]() * SGN2
    )
    v = (
        v.shuffle[0, 1, 2, 3, 0, 1, 2, 3, 8, 9, 10, 11, 8, 9, 10, 11]()
        + v.shuffle[4, 5, 6, 7, 4, 5, 6, 7, 12, 13, 14, 15, 12, 13, 14, 15]() * SGN4
    )
    v = (
        v.shuffle[0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7]()
        + v.shuffle[8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15]() * SGN8
    )
    return v


@always_inline
def _fwht64_reg_inplace[m: MutOrigin](buf: Pointer[Float32, m], scale: Float32, apply_scale: Bool):
    """In-place 64-point FWHT across strides 1..32 in registers with optional fused scaling."""
    comptime if CompilationTarget.has_avx512f():
        var a0 = _fwht16_reg(buf.unsafe_load[width=16](0))
        var a1 = _fwht16_reg(buf.unsafe_load[width=16](16))
        var a2 = _fwht16_reg(buf.unsafe_load[width=16](32))
        var a3 = _fwht16_reg(buf.unsafe_load[width=16](48))

        var b0 = a0 + a1
        var b1 = a0 - a1
        var b2 = a2 + a3
        var b3 = a2 - a3

        if apply_scale:
            var vs = SIMD[DType.float32, 16](scale)
            buf.unsafe_store[width=16](0, (b0 + b2) * vs)
            buf.unsafe_store[width=16](16, (b1 + b3) * vs)
            buf.unsafe_store[width=16](32, (b0 - b2) * vs)
            buf.unsafe_store[width=16](48, (b1 - b3) * vs)
        else:
            buf.unsafe_store[width=16](0, b0 + b2)
            buf.unsafe_store[width=16](16, b1 + b3)
            buf.unsafe_store[width=16](32, b0 - b2)
            buf.unsafe_store[width=16](48, b1 - b3)
        return

    var a0 = _fwht8_reg(buf.unsafe_load[width=8](0))
    var a1 = _fwht8_reg(buf.unsafe_load[width=8](8))
    var a2 = _fwht8_reg(buf.unsafe_load[width=8](16))
    var a3 = _fwht8_reg(buf.unsafe_load[width=8](24))
    var a4 = _fwht8_reg(buf.unsafe_load[width=8](32))
    var a5 = _fwht8_reg(buf.unsafe_load[width=8](40))
    var a6 = _fwht8_reg(buf.unsafe_load[width=8](48))
    var a7 = _fwht8_reg(buf.unsafe_load[width=8](56))

    var b0 = a0 + a1
    var b1 = a0 - a1
    var b2 = a2 + a3
    var b3 = a2 - a3
    var b4 = a4 + a5
    var b5 = a4 - a5
    var b6 = a6 + a7
    var b7 = a6 - a7

    var c0 = b0 + b2
    var c2 = b0 - b2
    var c1 = b1 + b3
    var c3 = b1 - b3
    var c4 = b4 + b6
    var c6 = b4 - b6
    var c5 = b5 + b7
    var c7 = b5 - b7

    if apply_scale:
        var vs = SIMD[DType.float32, 8](scale)
        buf.unsafe_store[width=8](0, (c0 + c4) * vs)
        buf.unsafe_store[width=8](8, (c1 + c5) * vs)
        buf.unsafe_store[width=8](16, (c2 + c6) * vs)
        buf.unsafe_store[width=8](24, (c3 + c7) * vs)
        buf.unsafe_store[width=8](32, (c0 - c4) * vs)
        buf.unsafe_store[width=8](40, (c1 - c5) * vs)
        buf.unsafe_store[width=8](48, (c2 - c6) * vs)
        buf.unsafe_store[width=8](56, (c3 - c7) * vs)
    else:
        buf.unsafe_store[width=8](0, c0 + c4)
        buf.unsafe_store[width=8](8, c1 + c5)
        buf.unsafe_store[width=8](16, c2 + c6)
        buf.unsafe_store[width=8](24, c3 + c7)
        buf.unsafe_store[width=8](32, c0 - c4)
        buf.unsafe_store[width=8](40, c1 - c5)
        buf.unsafe_store[width=8](48, c2 - c6)
        buf.unsafe_store[width=8](56, c3 - c7)


@always_inline
def _fwht128_reg_inplace[m: MutOrigin](buf: Pointer[Float32, m], scale: Float32, apply_scale: Bool):
    """In-place 128-point FWHT in 8 ZMM registers on AVX-512F with optional fused scaling."""
    comptime if CompilationTarget.has_avx512f():
        var a0 = _fwht16_reg(buf.unsafe_load[width=16](0))
        var a1 = _fwht16_reg(buf.unsafe_load[width=16](16))
        var a2 = _fwht16_reg(buf.unsafe_load[width=16](32))
        var a3 = _fwht16_reg(buf.unsafe_load[width=16](48))
        var a4 = _fwht16_reg(buf.unsafe_load[width=16](64))
        var a5 = _fwht16_reg(buf.unsafe_load[width=16](80))
        var a6 = _fwht16_reg(buf.unsafe_load[width=16](96))
        var a7 = _fwht16_reg(buf.unsafe_load[width=16](112))

        var b0 = a0 + a1
        var b1 = a0 - a1
        var b2 = a2 + a3
        var b3 = a2 - a3
        var b4 = a4 + a5
        var b5 = a4 - a5
        var b6 = a6 + a7
        var b7 = a6 - a7

        var c0 = b0 + b2
        var c2 = b0 - b2
        var c1 = b1 + b3
        var c3 = b1 - b3
        var c4 = b4 + b6
        var c6 = b4 - b6
        var c5 = b5 + b7
        var c7 = b5 - b7

        if apply_scale:
            var vs = SIMD[DType.float32, 16](scale)
            buf.unsafe_store[width=16](0, (c0 + c4) * vs)
            buf.unsafe_store[width=16](16, (c1 + c5) * vs)
            buf.unsafe_store[width=16](32, (c2 + c6) * vs)
            buf.unsafe_store[width=16](48, (c3 + c7) * vs)
            buf.unsafe_store[width=16](64, (c0 - c4) * vs)
            buf.unsafe_store[width=16](80, (c1 - c5) * vs)
            buf.unsafe_store[width=16](96, (c2 - c6) * vs)
            buf.unsafe_store[width=16](112, (c3 - c7) * vs)
        else:
            buf.unsafe_store[width=16](0, c0 + c4)
            buf.unsafe_store[width=16](16, c1 + c5)
            buf.unsafe_store[width=16](32, c2 + c6)
            buf.unsafe_store[width=16](48, c3 + c7)
            buf.unsafe_store[width=16](64, c0 - c4)
            buf.unsafe_store[width=16](80, c1 - c5)
            buf.unsafe_store[width=16](96, c2 - c6)
            buf.unsafe_store[width=16](112, c3 - c7)
        return

    _fwht64_reg_inplace(buf, Float32(1.0), False)
    _fwht64_reg_inplace(buf.unsafe_offset(64), Float32(1.0), False)
    if apply_scale:
        var vs8 = SIMD[DType.float32, 8](scale)
        var j = 0
        while j < 64:
            var u = buf.unsafe_load[width=8](j)
            var v = buf.unsafe_load[width=8](j + 64)
            buf.unsafe_store[width=8](j, (u + v) * vs8)
            buf.unsafe_store[width=8](j + 64, (u - v) * vs8)
            j += 8
    else:
        var j = 0
        while j < 64:
            var u = buf.unsafe_load[width=8](j)
            var v = buf.unsafe_load[width=8](j + 64)
            buf.unsafe_store[width=8](j, u + v)
            buf.unsafe_store[width=8](j + 64, u - v)
            j += 8


@always_inline
def _inv_sqrt_block(block_size: Int) -> Float32:
    if block_size == 128:
        return INV_SQRT_128
    if block_size == 64:
        return INV_SQRT_64
    if block_size == 256:
        return INV_SQRT_256
    return Float32(1.0) / sqrt(Float32(block_size))


def fwht_block_inplace[m: MutOrigin](buf: Pointer[Float32, m], block_size: Int):
    """Normalized in-place Walsh-Hadamard transform on one power-of-2 block.

    Self-inverse orthogonal: H_B = H_B^T = H_B^-1. Uses 16-wide ZMM register
    butterflies on AVX-512F (8-wide on AVX2/NEON) and fuses the 1/sqrt(B)
    normalization into the final stage.
    """
    if block_size <= 1:
        return

    var scale = _inv_sqrt_block(block_size)

    if block_size == 128:
        _fwht128_reg_inplace(buf, scale, True)
        return

    if block_size == 64:
        _fwht64_reg_inplace(buf, scale, True)
        return

    if block_size > 128:
        comptime if CompilationTarget.has_avx512f():
            var i = 0
            while i + 128 <= block_size:
                _fwht128_reg_inplace(buf.unsafe_offset(i), Float32(1.0), False)
                i += 128
            var stride = 128
            while stride * 2 < block_size:
                var step = stride * 2
                var base = 0
                while base < block_size:
                    var j = 0
                    while j + 16 <= stride:
                        var u = buf.unsafe_load[width=16](base + j)
                        var v = buf.unsafe_load[width=16](base + j + stride)
                        buf.unsafe_store[width=16](base + j, u + v)
                        buf.unsafe_store[width=16](base + j + stride, u - v)
                        j += 16
                    base += step
                stride = step
            var vs16 = SIMD[DType.float32, 16](scale)
            var j = 0
            while j + 16 <= stride:
                var u = buf.unsafe_load[width=16](j)
                var v = buf.unsafe_load[width=16](j + stride)
                buf.unsafe_store[width=16](j, (u + v) * vs16)
                buf.unsafe_store[width=16](j + stride, (u - v) * vs16)
                j += 16
            return

        var i = 0
        while i + 64 <= block_size:
            _fwht64_reg_inplace(buf.unsafe_offset(i), Float32(1.0), False)
            i += 64

        var stride = 64
        while stride * 2 < block_size:
            var step = stride * 2
            var base = 0
            while base < block_size:
                var j = 0
                while j + 16 <= stride:
                    var u = buf.unsafe_load[width=16](base + j)
                    var v = buf.unsafe_load[width=16](base + j + stride)
                    buf.unsafe_store[width=16](base + j, u + v)
                    buf.unsafe_store[width=16](base + j + stride, u - v)
                    j += 16
                while j + 8 <= stride:
                    var u = buf.unsafe_load[width=8](base + j)
                    var v = buf.unsafe_load[width=8](base + j + stride)
                    buf.unsafe_store[width=8](base + j, u + v)
                    buf.unsafe_store[width=8](base + j + stride, u - v)
                    j += 8
                base += step
            stride = step

        var vs16 = SIMD[DType.float32, 16](scale)
        var j = 0
        while j + 16 <= stride:
            var u = buf.unsafe_load[width=16](j)
            var v = buf.unsafe_load[width=16](j + stride)
            buf.unsafe_store[width=16](j, (u + v) * vs16)
            buf.unsafe_store[width=16](j + stride, (u - v) * vs16)
            j += 16
        var vs8 = SIMD[DType.float32, 8](scale)
        while j + 8 <= stride:
            var u = buf.unsafe_load[width=8](j)
            var v = buf.unsafe_load[width=8](j + stride)
            buf.unsafe_store[width=8](j, (u + v) * vs8)
            buf.unsafe_store[width=8](j + stride, (u - v) * vs8)
            j += 8
        return

    if block_size == 32:
        comptime if CompilationTarget.has_avx512f():
            var a0 = _fwht16_reg(buf.unsafe_load[width=16](0))
            var a1 = _fwht16_reg(buf.unsafe_load[width=16](16))
            var vs = SIMD[DType.float32, 16](scale)
            buf.unsafe_store[width=16](0, (a0 + a1) * vs)
            buf.unsafe_store[width=16](16, (a0 - a1) * vs)
            return
        var a0 = _fwht8_reg(buf.unsafe_load[width=8](0))
        var a1 = _fwht8_reg(buf.unsafe_load[width=8](8))
        var a2 = _fwht8_reg(buf.unsafe_load[width=8](16))
        var a3 = _fwht8_reg(buf.unsafe_load[width=8](24))
        var b0 = a0 + a1
        var b1 = a0 - a1
        var b2 = a2 + a3
        var b3 = a2 - a3
        var vs = SIMD[DType.float32, 8](scale)
        buf.unsafe_store[width=8](0, (b0 + b2) * vs)
        buf.unsafe_store[width=8](8, (b1 + b3) * vs)
        buf.unsafe_store[width=8](16, (b0 - b2) * vs)
        buf.unsafe_store[width=8](24, (b1 - b3) * vs)
        return

    if block_size == 16:
        comptime if CompilationTarget.has_avx512f():
            buf.unsafe_store[width=16](
                0, _fwht16_reg(buf.unsafe_load[width=16](0)) * SIMD[DType.float32, 16](scale)
            )
            return
        var a0 = _fwht8_reg(buf.unsafe_load[width=8](0))
        var a1 = _fwht8_reg(buf.unsafe_load[width=8](8))
        var vs = SIMD[DType.float32, 8](scale)
        buf.unsafe_store[width=8](0, (a0 + a1) * vs)
        buf.unsafe_store[width=8](8, (a0 - a1) * vs)
        return

    if block_size == 8:
        buf.unsafe_store[width=8](0, _fwht8_reg(buf.unsafe_load[width=8](0)) * SIMD[DType.float32, 8](scale))
        return

    var stride = 1
    while stride < block_size:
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
    for i in range(block_size):
        buf.unsafe_store(i, buf.unsafe_load(i) * scale)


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
            while c + 16 <= cols:
                var x = s_row.unsafe_load[width=16](c)
                var sg = signs.unsafe_load[width=16](c).cast[DType.float32]()
                d_row.unsafe_store[width=16](c, x * sg)
                c += 16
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
            while c + 16 <= cols:
                d_row.unsafe_store[width=16](c, s_row.unsafe_load[width=16](c))
                c += 16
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
            while c + 16 <= cols:
                var x = d_row.unsafe_load[width=16](c)
                var sg = signs.unsafe_load[width=16](c).cast[DType.float32]()
                d_row.unsafe_store[width=16](c, x * sg)
                c += 16
            while c + 8 <= cols:
                var x = d_row.unsafe_load[width=8](c)
                var sg = signs.unsafe_load[width=8](c).cast[DType.float32]()
                d_row.unsafe_store[width=8](c, x * sg)
                c += 8
            while c < cols:
                d_row.unsafe_store(c, d_row.unsafe_load(c) * Float32(signs.unsafe_load(c)))
                c += 1
