"""CPU IH4-VNNI-BiasHoist kernels: R8 repacking, fused RMSNorm+FWHT+quant, and multi-token GEMV."""
from std.math import round, sqrt
from std.memory import Pointer, bitcast, stack_allocation
from std.sys import llvm_intrinsic
from std.sys.info import CompilationTarget, num_physical_cores
from cptc import CPTC_FULL_LEN, CPTC_HALF_LEN, cptc_decode_i8, read_bits_le
from hadamard import _fwht16_reg
from runtime import CpuThreadPool, ParallelRangeTask


comptime _HAS_AVX512_BW = CompilationTarget.has_avx512f() and CompilationTarget._has_feature["avx512bw"]()
comptime _HAS_AVX512_VBMI = _HAS_AVX512_BW and CompilationTarget._has_feature["avx512vbmi"]()
comptime _HAS_AVX512_VNNI = _HAS_AVX512_BW and (
    CompilationTarget.has_vnni() or CompilationTarget._has_feature["avx512vnni"]()
)
comptime _HAS_NEON = CompilationTarget.has_neon()
comptime _HAS_NEON_DOTPROD = _HAS_NEON and CompilationTarget._has_feature["dotprod"]()

comptime IH4_DP4A_MULT = UInt32(0x165667B1)
comptime IH4_DP4A_A0 = UInt16(0x67B1)
comptime IH4_DP4A_A1 = UInt16(0x1656)
comptime IH4_DP4A_INV_SCALE = Float32(0.00676587507706875)
comptime IH4_BIAS_I32 = Int32(510)
comptime IH4_BIAS_F32 = Float32(510.0)
comptime INV_SQRT_64 = Float32(0.125)
comptime INV_SQRT_128 = Float32(0.08838834764831845)


@always_inline
def _prefetch_read[T: AnyType, o: Origin](ptr: Pointer[T, o]):
    """Issue a temporal L1 read prefetch hint."""
    llvm_intrinsic["llvm.prefetch", NoneType](
        ptr.unsafe_bitcast[UInt8](), Int32(0), Int32(3), Int32(1)
    )


@always_inline
def ih4_pack_mult(a0: UInt16, a1: UInt16) -> UInt32:
    """Pack low/high 16-bit CPTC multipliers into the 32-bit IH4 multiplier."""
    return (UInt32(a1) << 16) | UInt32(a0)


@always_inline
def ih4_bytesum_u32[W: Int](h: SIMD[DType.uint32, W]) -> SIMD[DType.int32, W]:
    """Exact unsigned byte sum s_t in [0, 1020] for each uint32 lane with ISA dispatch.

    - AVX-512 VNNI: single vpdpbusd instruction (16 lanes or 8 lanes).
    - AVX2 (W=8): vpmaddubsw + vpmaddwd (2 instructions, ~2.8x faster than shift/mask).
    - ARM64 NEON+dotprod: udot instruction (4, 8, or 16 lanes).
    - Fallback: portable SIMD shift/mask.
    """
    comptime if CompilationTarget.has_vnni() and W == 16:
        comptime ZERO = SIMD[DType.int32, 16](0)
        comptime ONES_I8 = SIMD[DType.int8, 64](1)
        return llvm_intrinsic["llvm.x86.avx512.vpdpbusd.512", SIMD[DType.int32, 16]](
            ZERO, bitcast[DType.int8, 64](h), ONES_I8
        )._refine[DType.int32, W]()
    elif CompilationTarget.has_vnni() and W == 8:
        comptime ZERO = SIMD[DType.int32, 8](0)
        comptime ONES_I8 = SIMD[DType.int8, 32](1)
        return llvm_intrinsic["llvm.x86.avx512.vpdpbusd.256", SIMD[DType.int32, 8]](
            ZERO, bitcast[DType.int8, 32](h), ONES_I8
        )._refine[DType.int32, W]()
    elif CompilationTarget.has_avx2() and W == 8:
        comptime ONES_I8 = SIMD[DType.int8, 32](1)
        comptime ONES_I16 = SIMD[DType.int16, 16](1)
        var b = bitcast[DType.int8, 32](h)
        var p = llvm_intrinsic["llvm.x86.avx2.pmadd.ub.sw", SIMD[DType.int16, 16]](b, ONES_I8)
        return llvm_intrinsic["llvm.x86.avx2.pmadd.wd", SIMD[DType.int32, 8]](p, ONES_I16)._refine[
            DType.int32, W
        ]()
    elif CompilationTarget.has_avx2() and W == 16:
        var lo = ih4_bytesum_u32[8](h.slice[8, offset=0]())
        var hi = ih4_bytesum_u32[8](h.slice[8, offset=8]())
        return lo.join(hi)._refine[DType.int32, W]()
    elif _HAS_NEON_DOTPROD and W == 4:
        comptime ZERO = SIMD[DType.int32, 4](0)
        comptime ONES_I8 = SIMD[DType.int8, 16](1)
        return llvm_intrinsic["llvm.aarch64.neon.udot.v4i32.v16i8", SIMD[DType.int32, 4]](
            ZERO, bitcast[DType.int8, 16](h), ONES_I8
        )._refine[DType.int32, W]()
    elif _HAS_NEON_DOTPROD and W == 8:
        var lo = ih4_bytesum_u32[4](h.slice[4, offset=0]())
        var hi = ih4_bytesum_u32[4](h.slice[4, offset=4]())
        return lo.join(hi)._refine[DType.int32, W]()
    elif _HAS_NEON_DOTPROD and W == 16:
        var lo = ih4_bytesum_u32[8](h.slice[8, offset=0]())
        var hi = ih4_bytesum_u32[8](h.slice[8, offset=8]())
        return lo.join(hi)._refine[DType.int32, W]()
    else:
        comptime M = SIMD[DType.uint32, W](0xFF)
        var s = (h & M) + ((h >> 8) & M) + ((h >> 16) & M) + (h >> 24)
        return s.cast[DType.int32]()


@always_inline
def r8_words_per_tile_group(bits: Int) -> Int:
    """Number of uint32 words per tile in R8 layout (even => 64B cache-line aligned per group)."""
    return 8 * bits + 2


@always_inline
def r8_num_row_blocks(n_blocks: Int) -> Int:
    """Number of R8 super-blocks (8 tile-blocks each) covering n_blocks."""
    return (n_blocks + 7) >> 3


@always_inline
def repack_cptc_r8_size(n_blocks: Int, n_groups: Int, bits: Int) -> Int:
    """Exact byte size required for repack_cptc_r8_k_interleaved output buffer."""
    var n_super = r8_num_row_blocks(n_blocks)
    return n_super * n_groups * r8_words_per_tile_group(bits) * 32


def repack_cptc_r8_k_interleaved[o_w: Origin, m_out: MutOrigin](
    packed_w: Pointer[UInt8, o_w],
    r8_out: Pointer[UInt8, m_out],
    n_blocks: Int,
    n_groups: Int,
    bits: Int,
    trellis_depth: Int,
):
    """Repack CPTC packed_w [n_blocks, n_groups, bytes_per_tile] into cache-line-aligned R8.

    Layout: [n_super, n_groups, words_stride, 8] of UInt32, where:
      - n_super = (n_blocks + 7) // 8
      - words_stride = 8 * bits + 2 (always even => 64-byte aligned per (sb, g))
      - Each tile stream is pre-shifted left by m_bits = trellis_depth - bits with the
        tail-biting initial state prepended in bits [0 .. m_bits - 1].
      - Tail lanes past n_blocks are zero-padded so the GEMV loop has zero OOB reads
        and zero tail-wrap branches.
    """
    var n_super = r8_num_row_blocks(n_blocks)
    var payload_words = 8 * bits
    var words_stride = r8_words_per_tile_group(bits)
    var bytes_per_tile = 32 * bits
    var total_bits = 256 * bits
    var m_bits = trellis_depth - bits
    var dst_u32 = r8_out.unsafe_bitcast[UInt32]()

    var tile_words = stack_allocation[64, UInt32]()

    for sb in range(n_super):
        var p_base = sb * 8
        for g in range(n_groups):
            var group_dst = dst_u32.unsafe_offset((sb * n_groups + g) * words_stride * 8)

            for lane in range(8):
                var p = p_base + lane
                if p >= n_blocks:
                    for k in range(words_stride):
                        group_dst.unsafe_store(k * 8 + lane, UInt32(0))
                    continue

                var src = packed_w.unsafe_offset((p * n_groups + g) * bytes_per_tile)
                var init_state = UInt32(read_bits_le(src, total_bits - m_bits, m_bits)) if m_bits > 0 else UInt32(0)

                if m_bits == 0:
                    for k in range(payload_words):
                        var w = bitcast[DType.uint32, 1](src.unsafe_load[width=4](k * 4))
                        tile_words.unsafe_store(k, w)
                    tile_words.unsafe_store(payload_words, UInt32(0))
                else:
                    var carry = init_state
                    var lsh = UInt32(m_bits)
                    var rsh = UInt32(32 - m_bits)
                    for k in range(payload_words):
                        var w = bitcast[DType.uint32, 1](src.unsafe_load[width=4](k * 4))
                        tile_words.unsafe_store(k, carry | (w << lsh))
                        carry = w >> rsh
                    tile_words.unsafe_store(payload_words, carry)

                tile_words.unsafe_store(payload_words + 1, UInt32(0))

                for k in range(words_stride):
                    group_dst.unsafe_store(k * 8 + lane, tile_words.unsafe_load(k))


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
def _fwht_unnorm_and_amax[m: MutOrigin](buf: Pointer[Float32, m], block_size: Int) -> Float32:
    """In-place unnormalized FWHT on block_size (power of 2 >= 8), returning max abs value."""
    if block_size == 8:
        var v = _fwht8_reg(buf.unsafe_load[width=8](0))
        buf.unsafe_store[width=8](0, v)
        return abs(v).reduce_max()

    if block_size == 16:
        comptime if CompilationTarget.has_avx512f():
            var v16 = _fwht16_reg(buf.unsafe_load[width=16](0))
            buf.unsafe_store[width=16](0, v16)
            return abs(v16).reduce_max()
        var a0 = _fwht8_reg(buf.unsafe_load[width=8](0))
        var a1 = _fwht8_reg(buf.unsafe_load[width=8](8))
        var u = a0 + a1
        var v = a0 - a1
        buf.unsafe_store[width=8](0, u)
        buf.unsafe_store[width=8](8, v)
        return max(abs(u), abs(v)).reduce_max()

    var i = 0
    comptime if CompilationTarget.has_avx512f():
        while i < block_size:
            buf.unsafe_store[width=16](i, _fwht16_reg(buf.unsafe_load[width=16](i)))
            i += 16
    else:
        while i < block_size:
            var a0 = _fwht8_reg(buf.unsafe_load[width=8](i))
            var a1 = _fwht8_reg(buf.unsafe_load[width=8](i + 8))
            buf.unsafe_store[width=8](i, a0 + a1)
            buf.unsafe_store[width=8](i + 8, a0 - a1)
            i += 16

    var stride = 16
    while stride * 2 < block_size:
        var step = stride * 2
        var base = 0
        while base < block_size:
            var j = 0
            while j < stride:
                var u = buf.unsafe_load[width=16](base + j)
                var v = buf.unsafe_load[width=16](base + j + stride)
                buf.unsafe_store[width=16](base + j, u + v)
                buf.unsafe_store[width=16](base + j + stride, u - v)
                j += 16
            base += step
        stride = step

    # Fuse abs-max tracking into the final butterfly stage (stride == block_size // 2).
    var vmax = SIMD[DType.float32, 16](0.0)
    var j = 0
    while j < stride:
        var u = buf.unsafe_load[width=16](j)
        var v = buf.unsafe_load[width=16](j + stride)
        var a = u + v
        var b = u - v
        buf.unsafe_store[width=16](j, a)
        buf.unsafe_store[width=16](j + stride, b)
        vmax = max(vmax, max(abs(a), abs(b)))
        j += 16

    return vmax.reduce_max()


@always_inline
def _quant_block_i16_xsum[o_b: Origin, m_q: MutOrigin](
    buf: Pointer[Float32, o_b],
    q_dst: Pointer[Int16, m_q],
    block_size: Int,
    amax_unnorm: Float32,
    inv_sqrt_b: Float32,
) -> Tuple[Float32, Int32]:
    """Quantize unnormalized FWHT block into Int16 in [-127, 127], returning (scale, x_sum)."""
    var amax_norm = amax_unnorm * inv_sqrt_b
    if amax_norm <= Float32(1e-8):
        var c = 0
        while c < block_size:
            q_dst.unsafe_store[width=8](c, SIMD[DType.int16, 8](0))
            c += 8
        return (Float32(1.0), Int32(0))

    # Normalized scale = amax_norm / 127; unnormalized ratio cancels inv_sqrt_b.
    var scale = amax_norm / Float32(127.0)
    var inv_unnorm = Float32(127.0) / amax_unnorm
    var v_inv = SIMD[DType.float32, 8](inv_unnorm)
    var v_sum = SIMD[DType.int32, 8](0)

    var c = 0
    while c < block_size:
        var qf = round(buf.unsafe_load[width=8](c) * v_inv).clamp(Float32(-127.0), Float32(127.0))
        var qi32 = qf.cast[DType.int32]()
        v_sum += qi32
        q_dst.unsafe_store[width=8](c, qi32.cast[DType.int16]())
        c += 8

    return (scale, v_sum.reduce_add())


def fwht_quant_i16_xsum[
    o_x: Origin, o_sg: Origin, m_q: MutOrigin, m_sc: MutOrigin, m_sum: MutOrigin
](
    x: Pointer[Float32, o_x],
    signs_in: Pointer[Int8, o_sg],
    x_i16_out: Pointer[Int16, m_q],
    x_scales_out: Pointer[Float32, m_sc],
    x_sum_out: Pointer[Int32, m_sum],
    batch_m: Int,
    in_k: Int,
    subspace_dim: Int = 128,
):
    """Fused Signed FWHT + per-group INT8-range Int16 quantization + X_sum[g] bias hoist."""
    var n_groups = in_k // subspace_dim
    var inv_sqrt_b = (
        INV_SQRT_128 if subspace_dim == 128
        else (INV_SQRT_64 if subspace_dim == 64 else Float32(1.0) / sqrt(Float32(subspace_dim)))
    )
    var blk = stack_allocation[256, Float32]()

    for m in range(batch_m):
        var xm = x.unsafe_offset(m * in_k)
        var qm = x_i16_out.unsafe_offset(m * in_k)
        var scm = x_scales_out.unsafe_offset(m * n_groups)
        var summ = x_sum_out.unsafe_offset(m * n_groups)

        for g in range(n_groups):
            var col_off = g * subspace_dim
            var c = 0
            while c < subspace_dim:
                var xv = xm.unsafe_load[width=8](col_off + c)
                var sg = signs_in.unsafe_load[width=8](col_off + c).cast[DType.float32]()
                blk.unsafe_store[width=8](c, xv * sg)
                c += 8

            var amax_u = _fwht_unnorm_and_amax(blk, subspace_dim)
            var res = _quant_block_i16_xsum(
                blk, qm.unsafe_offset(col_off), subspace_dim, amax_u, inv_sqrt_b
            )
            scm.unsafe_store(g, res[0])
            summ.unsafe_store(g, res[1])


def fused_rmsnorm_fwht_i16_xsum[
    o_x: Origin, o_nw: Origin, o_sg: Origin, m_res: MutOrigin,
    m_q: MutOrigin, m_sc: MutOrigin, m_sum: MutOrigin,
](
    x: Pointer[Float32, o_x],
    norm_weight: Pointer[Float32, o_nw],
    signs_in: Pointer[Int8, o_sg],
    residual_inout: Pointer[Float32, m_res],
    x_i16_out: Pointer[Int16, m_q],
    x_scales_out: Pointer[Float32, m_sc],
    x_sum_out: Pointer[Int32, m_sum],
    batch_m: Int,
    in_k: Int,
    eps: Float32,
    subspace_dim: Int = 128,
    add_residual: Bool = False,
):
    """Fused optional Residual Add + RMSNorm + Signed FWHT + per-group Int16 quant + X_sum[g].

    When add_residual=True, updates residual_inout[m, :] = x[m, :] + residual_inout[m, :]
    in place and normalizes that sum. When add_residual=False, residual_inout is untouched.
    """
    var n_groups = in_k // subspace_dim
    var inv_k = Float32(1.0) / Float32(in_k)
    var inv_sqrt_b = (
        INV_SQRT_128 if subspace_dim == 128
        else (INV_SQRT_64 if subspace_dim == 64 else Float32(1.0) / sqrt(Float32(subspace_dim)))
    )
    var blk = stack_allocation[256, Float32]()

    for m in range(batch_m):
        var xm = x.unsafe_offset(m * in_k)
        var rm = residual_inout.unsafe_offset(m * in_k)
        var qm = x_i16_out.unsafe_offset(m * in_k)
        var scm = x_scales_out.unsafe_offset(m * n_groups)
        var summ = x_sum_out.unsafe_offset(m * n_groups)

        var ss_a = SIMD[DType.float32, 8](0.0)
        var ss_b = SIMD[DType.float32, 8](0.0)
        var c = 0
        if add_residual:
            while c + 16 <= in_k:
                var h0 = xm.unsafe_load[width=8](c) + rm.unsafe_load[width=8](c)
                var h1 = xm.unsafe_load[width=8](c + 8) + rm.unsafe_load[width=8](c + 8)
                rm.unsafe_store[width=8](c, h0)
                rm.unsafe_store[width=8](c + 8, h1)
                ss_a += h0 * h0
                ss_b += h1 * h1
                c += 16
            while c < in_k:
                var h = xm.unsafe_load(c) + rm.unsafe_load(c)
                rm.unsafe_store(c, h)
                ss_a[0] += h * h
                c += 1
        else:
            while c + 16 <= in_k:
                var h0 = xm.unsafe_load[width=8](c)
                var h1 = xm.unsafe_load[width=8](c + 8)
                ss_a += h0 * h0
                ss_b += h1 * h1
                c += 16
            while c < in_k:
                var h = xm.unsafe_load(c)
                ss_a[0] += h * h
                c += 1

        var rstd = Float32(1.0) / sqrt((ss_a + ss_b).reduce_add() * inv_k + eps)
        var v_rstd = SIMD[DType.float32, 8](rstd)

        for g in range(n_groups):
            var col_off = g * subspace_dim
            c = 0
            if add_residual:
                while c < subspace_dim:
                    var hv = rm.unsafe_load[width=8](col_off + c)
                    var nw = norm_weight.unsafe_load[width=8](col_off + c)
                    var sg = signs_in.unsafe_load[width=8](col_off + c).cast[DType.float32]()
                    blk.unsafe_store[width=8](c, hv * v_rstd * nw * sg)
                    c += 8
            else:
                while c < subspace_dim:
                    var hv = xm.unsafe_load[width=8](col_off + c)
                    var nw = norm_weight.unsafe_load[width=8](col_off + c)
                    var sg = signs_in.unsafe_load[width=8](col_off + c).cast[DType.float32]()
                    blk.unsafe_store[width=8](c, hv * v_rstd * nw * sg)
                    c += 8

            var amax_u = _fwht_unnorm_and_amax(blk, subspace_dim)
            var res = _quant_block_i16_xsum(
                blk, qm.unsafe_offset(col_off), subspace_dim, amax_u, inv_sqrt_b
            )
            scm.unsafe_store(g, res[0])
            summ.unsafe_store(g, res[1])


@always_inline
def _ih4_mac_r8_step[M_UNROLL: Int, o_x: Origin, m_a: MutOrigin](
    q: SIMD[DType.uint32, 8],
    v_mult: SIMD[DType.uint32, 8],
    x_tile: Pointer[Int16, o_x],
    x_step_off: Int,
    accs: Pointer[Int32, m_a],
):
    """Decode 8 IH4 lanes from q and accumulate dot products for M_UNROLL contiguous tokens."""
    var h = q * v_mult

    comptime if CompilationTarget.has_vnni():
        var hb = bitcast[DType.int8, 32](h)
        comptime for m in range(M_UNROLL):
            var xv = Int8(x_tile.unsafe_load(x_step_off + m))
            var vx = SIMD[DType.int8, 32](xv)
            var cur = accs.unsafe_load[width=8](m * 8)
            accs.unsafe_store[width=8](
                m * 8,
                llvm_intrinsic["llvm.x86.avx512.vpdpbusd.256", SIMD[DType.int32, 8]](cur, hb, vx),
            )
    elif CompilationTarget.has_avx2():
        comptime ONES_I8 = SIMD[DType.int8, 32](1)
        var p = llvm_intrinsic["llvm.x86.avx2.pmadd.ub.sw", SIMD[DType.int16, 16]](
            bitcast[DType.int8, 32](h), ONES_I8
        )
        comptime for m in range(M_UNROLL):
            var vx = SIMD[DType.int16, 16](x_tile.unsafe_load(x_step_off + m))
            var cur = accs.unsafe_load[width=8](m * 8)
            accs.unsafe_store[width=8](
                m * 8,
                cur + llvm_intrinsic["llvm.x86.avx2.pmadd.wd", SIMD[DType.int32, 8]](p, vx),
            )
    else:
        var s = ih4_bytesum_u32[8](h)
        comptime for m in range(M_UNROLL):
            var vx = SIMD[DType.int32, 8](Int32(x_tile.unsafe_load(x_step_off + m)))
            var cur = accs.unsafe_load[width=8](m * 8)
            accs.unsafe_store[width=8](m * 8, cur + s * vx)


@always_inline
def _extract_q[OFF: Int, L_CONST: Int](
    w_cur: SIMD[DType.uint32, 8],
    w_nxt: SIMD[DType.uint32, 8],
    v_mask: SIMD[DType.uint32, 8],
) -> SIMD[DType.uint32, 8]:
    """Extract trellis_depth bits at compile-time bit offset OFF from adjacent uint32 words."""
    comptime NEED_NXT = (OFF + L_CONST > 32) if L_CONST > 0 else (OFF > 16)
    comptime if OFF == 0:
        return w_cur & v_mask
    elif NEED_NXT:
        return ((w_cur >> UInt32(OFF)) | (w_nxt << UInt32(32 - OFF))) & v_mask
    else:
        return (w_cur >> UInt32(OFF)) & v_mask


@always_inline
def _extract_q_single[OFF: Int](
    w_cur: SIMD[DType.uint32, 8],
    v_mask: SIMD[DType.uint32, 8],
) -> SIMD[DType.uint32, 8]:
    """Extract trellis_depth bits lying wholly within w_cur at compile-time offset OFF."""
    comptime if OFF == 0:
        return w_cur & v_mask
    else:
        return (w_cur >> UInt32(OFF)) & v_mask


@always_inline
def _dot_r8_b2_8steps[M_UNROLL: Int, o_x: Origin, m_a: MutOrigin](
    w_word: SIMD[DType.uint32, 8],
    x_tile: Pointer[Int16, o_x],
    c_base: Int,
    v_mult: SIMD[DType.uint32, 8],
    v_mask: SIMD[DType.uint32, 8],
    accs: Pointer[Int32, m_a],
):
    """Process 8 consecutive 2-bit weights lying wholly within one 32-bit lane word."""
    comptime for step in range(8):
        var q = _extract_q_single[step * 2](w_word, v_mask)
        _ih4_mac_r8_step[M_UNROLL](q, v_mult, x_tile, (c_base + step) * M_UNROLL, accs)


@always_inline
def _dot_r8_row_b2[B: Int, M_UNROLL: Int, L_CONST: Int, o_r8: Origin, o_x: Origin, m_a: MutOrigin](
    r8_row_ptr: Pointer[UInt32, o_r8],
    x_tile: Pointer[Int16, o_x],
    v_mult: SIMD[DType.uint32, 8],
    v_mask: SIMD[DType.uint32, 8],
    accs: Pointer[Int32, m_a],
):
    """2-bit R8 inner K-loop: 8-weight half-word loop with single w_hi splice and zero spills."""
    comptime N_HALVES = B // 8
    var w_cur = r8_row_ptr.unsafe_load[width=8](0)

    for hi in range(N_HALVES):
        var w_word: SIMD[DType.uint32, 8]
        if (hi & 1) == 0:
            w_word = w_cur
        else:
            var w_nxt = r8_row_ptr.unsafe_load[width=8](((hi >> 1) + 1) * 8)
            w_word = (w_cur >> UInt32(16)) | (w_nxt << UInt32(16))
            w_cur = w_nxt
        _dot_r8_b2_8steps[M_UNROLL](w_word, x_tile, hi * 8, v_mult, v_mask, accs)


@always_inline
def _dot_r8_row_b3[B: Int, M_UNROLL: Int, L_CONST: Int, o_r8: Origin, o_x: Origin, m_a: MutOrigin](
    r8_row_ptr: Pointer[UInt32, o_r8],
    x_tile: Pointer[Int16, o_x],
    v_mult: SIMD[DType.uint32, 8],
    v_mask: SIMD[DType.uint32, 8],
    accs: Pointer[Int32, m_a],
):
    """3-bit R8 inner K-loop: 32 weights per 3 uint32 words with lazy word loads (2 live regs)."""
    comptime N_BLKS = B // 32
    var w0 = r8_row_ptr.unsafe_load[width=8](0)

    for bi in range(N_BLKS):
        var base_w = bi * 3
        var c_base = bi * 32

        # Weights 0..10 start in w0 (bit offsets 0, 3, ..., 30); only w0, w1 live.
        var w1 = r8_row_ptr.unsafe_load[width=8]((base_w + 1) * 8)
        comptime for s in range(11):
            var q = _extract_q[s * 3, L_CONST](w0, w1, v_mask)
            _ih4_mac_r8_step[M_UNROLL](q, v_mult, x_tile, (c_base + s) * M_UNROLL, accs)

        # Weights 11..21 start in w1 (bit offsets 1, 4, ..., 31); w0 dead, only w1, w2 live.
        var w2 = r8_row_ptr.unsafe_load[width=8]((base_w + 2) * 8)
        comptime for s in range(11):
            var q = _extract_q[s * 3 + 1, L_CONST](w1, w2, v_mask)
            _ih4_mac_r8_step[M_UNROLL](q, v_mult, x_tile, (c_base + 11 + s) * M_UNROLL, accs)

        # Weights 22..31 start in w2 (bit offsets 2, 5, ..., 29); w1 dead, only w2, w3 live.
        var w3 = r8_row_ptr.unsafe_load[width=8]((base_w + 3) * 8)
        comptime for s in range(10):
            var q = _extract_q[s * 3 + 2, L_CONST](w2, w3, v_mask)
            _ih4_mac_r8_step[M_UNROLL](q, v_mult, x_tile, (c_base + 22 + s) * M_UNROLL, accs)

        w0 = w3


@always_inline
def _dot_r8_row_b4[B: Int, M_UNROLL: Int, L_CONST: Int, o_r8: Origin, o_x: Origin, m_a: MutOrigin](
    r8_row_ptr: Pointer[UInt32, o_r8],
    x_tile: Pointer[Int16, o_x],
    v_mult: SIMD[DType.uint32, 8],
    v_mask: SIMD[DType.uint32, 8],
    accs: Pointer[Int32, m_a],
):
    """4-bit R8 inner K-loop: 8 weights per uint32 word with lazy w_nxt load."""
    comptime N_WORDS = B // 8
    comptime SPLIT_STEP = ((32 - L_CONST) // 4 + 1) if L_CONST > 0 else 5
    var w_cur = r8_row_ptr.unsafe_load[width=8](0)

    for wi in range(N_WORDS):
        var c_base = wi * 8
        comptime for step in range(SPLIT_STEP):
            var q = _extract_q_single[step * 4](w_cur, v_mask)
            _ih4_mac_r8_step[M_UNROLL](q, v_mult, x_tile, (c_base + step) * M_UNROLL, accs)

        var w_nxt = r8_row_ptr.unsafe_load[width=8]((wi + 1) * 8)
        comptime for step in range(SPLIT_STEP, 8):
            var q = _extract_q[step * 4, L_CONST](w_cur, w_nxt, v_mask)
            _ih4_mac_r8_step[M_UNROLL](q, v_mult, x_tile, (c_base + step) * M_UNROLL, accs)
        w_cur = w_nxt


@always_inline
def _pack_x_t_chunk[M_UNROLL: Int, o_x: Origin, m_o: MutOrigin](
    x_i16: Pointer[Int16, o_x],
    x_t: Pointer[Int16, m_o],
    in_k: Int,
):
    """Transpose x_i16 [M_UNROLL, in_k] -> x_t [in_k, M_UNROLL]."""
    for c in range(in_k):
        comptime for m in range(M_UNROLL):
            x_t.unsafe_store(c * M_UNROLL + m, x_i16.unsafe_load(m * in_k + c))


def _pack_x_t_batched[o_x: Origin, m_o: MutOrigin](
    x_i16: Pointer[Int16, o_x],
    x_t_out: Pointer[Int16, m_o],
    batch_m: Int,
    in_k: Int,
):
    """Pre-transpose x_i16 into {8, 4, 2} M-unroll chunks once before parallel dispatch."""
    var m = 0
    while m + 8 <= batch_m:
        _pack_x_t_chunk[8](x_i16.unsafe_offset(m * in_k), x_t_out.unsafe_offset(m * in_k), in_k)
        m += 8
    while m + 4 <= batch_m:
        _pack_x_t_chunk[4](x_i16.unsafe_offset(m * in_k), x_t_out.unsafe_offset(m * in_k), in_k)
        m += 4
    while m + 2 <= batch_m:
        _pack_x_t_chunk[2](x_i16.unsafe_offset(m * in_k), x_t_out.unsafe_offset(m * in_k), in_k)
        m += 2


def _gemv_r8_core[
    BITS: Int, B: Int, M_UNROLL: Int, L_CONST: Int,
    o_r8: Origin, o_ts: Origin, o_x: Origin, o_xt: Origin, o_xs: Origin, o_xsum: Origin, m_y: MutOrigin,
](
    r8_u32: Pointer[UInt32, o_r8],
    tile_scales: Pointer[Float32, o_ts],
    x_i16: Pointer[Int16, o_x],
    x_t_ptr: Pointer[Int16, o_xt],
    x_scales: Pointer[Float32, o_xs],
    x_sum: Pointer[Int32, o_xsum],
    y_out: Pointer[Float32, m_y],
    out_n: Int,
    in_k: Int,
    n_blocks: Int,
    n_groups: Int,
    inv_scale: Float32,
    v_mult: SIMD[DType.uint32, 8],
    v_mask: SIMD[DType.uint32, 8],
    sb_start: Int,
    sb_end: Int,
):
    """Specialized decode-once R8 GEMV core with algebraic -510*X_sum bias hoisting."""
    comptime TILE_ROWS = 256 // B
    comptime WORDS_STRIDE = 8 * BITS + 2
    comptime WORDS_PER_ROW = (B * BITS) // 32

    var v_inv_scale = SIMD[DType.float32, 8](inv_scale)
    var y_acc = stack_allocation[M_UNROLL * TILE_ROWS * 8, Float32, alignment=64]()
    var comb_scales = stack_allocation[M_UNROLL * 8, Float32, alignment=64]()
    var bias_i32 = stack_allocation[M_UNROLL * 8, Int32, alignment=64]()
    var accs = stack_allocation[M_UNROLL * 8, Int32, alignment=64]()

    for sb in range(sb_start, sb_end):
        var p_base = sb * 8
        comptime for idx in range(M_UNROLL * TILE_ROWS):
            y_acc.unsafe_store[width=8](idx * 8, SIMD[DType.float32, 8](0.0))

        for g in range(n_groups):
            if g + 2 < n_groups:
                var pf_grp = r8_u32.unsafe_offset((sb * n_groups + g + 2) * WORDS_STRIDE * 8)
                _prefetch_read(pf_grp)
                _prefetch_read(pf_grp.unsafe_offset(16))

            var sc_vec = SIMD[DType.float32, 8](0.0)
            if p_base + 8 <= n_blocks:
                comptime for lane in range(8):
                    sc_vec[lane] = tile_scales.unsafe_load((p_base + lane) * n_groups + g)
            else:
                for lane in range(n_blocks - p_base):
                    sc_vec[lane] = tile_scales.unsafe_load((p_base + lane) * n_groups + g)
            var w_sc = sc_vec * v_inv_scale

            comptime for m in range(M_UNROLL):
                comb_scales.unsafe_store[width=8](
                    m * 8, w_sc * SIMD[DType.float32, 8](x_scales.unsafe_load(m * n_groups + g))
                )
                bias_i32.unsafe_store[width=8](
                    m * 8, SIMD[DType.int32, 8](IH4_BIAS_I32 * x_sum.unsafe_load(m * n_groups + g))
                )

            var group_ptr = r8_u32.unsafe_offset((sb * n_groups + g) * WORDS_STRIDE * 8)
            var col_off = g * B

            comptime for rr in range(TILE_ROWS):
                var row_ptr = group_ptr.unsafe_offset(rr * WORDS_PER_ROW * 8)
                comptime for m in range(M_UNROLL):
                    accs.unsafe_store[width=8](m * 8, SIMD[DType.int32, 8](0))

                comptime if M_UNROLL == 1:
                    var x_grp = x_i16.unsafe_offset(col_off)
                    comptime if BITS == 2:
                        _dot_r8_row_b2[B, 1, L_CONST](row_ptr, x_grp, v_mult, v_mask, accs)
                    elif BITS == 3:
                        _dot_r8_row_b3[B, 1, L_CONST](row_ptr, x_grp, v_mult, v_mask, accs)
                    else:
                        _dot_r8_row_b4[B, 1, L_CONST](row_ptr, x_grp, v_mult, v_mask, accs)
                else:
                    var x_grp = x_t_ptr.unsafe_offset(col_off * M_UNROLL)
                    comptime if BITS == 2:
                        _dot_r8_row_b2[B, M_UNROLL, L_CONST](row_ptr, x_grp, v_mult, v_mask, accs)
                    elif BITS == 3:
                        _dot_r8_row_b3[B, M_UNROLL, L_CONST](row_ptr, x_grp, v_mult, v_mask, accs)
                    else:
                        _dot_r8_row_b4[B, M_UNROLL, L_CONST](row_ptr, x_grp, v_mult, v_mask, accs)

                comptime for m in range(M_UNROLL):
                    var centered = (
                        accs.unsafe_load[width=8](m * 8) - bias_i32.unsafe_load[width=8](m * 8)
                    ).cast[DType.float32]()
                    var y_off = (m * TILE_ROWS + rr) * 8
                    y_acc.unsafe_store[width=8](
                        y_off,
                        y_acc.unsafe_load[width=8](y_off) + centered * comb_scales.unsafe_load[width=8](m * 8),
                    )

        # Store accumulated outputs for this R8 super-block.
        var row_start = p_base * TILE_ROWS
        if row_start + 8 * TILE_ROWS <= out_n:
            comptime if TILE_ROWS == 2:
                comptime for m in range(M_UNROLL):
                    var y0 = y_acc.unsafe_load[width=8]((m * 2) * 8)
                    var y1 = y_acc.unsafe_load[width=8]((m * 2 + 1) * 8)
                    var dst = y_out.unsafe_offset(m * out_n + row_start)
                    dst.unsafe_store[width=8](0, y0.shuffle[0, 8, 1, 9, 2, 10, 3, 11](y1))
                    dst.unsafe_store[width=8](8, y0.shuffle[4, 12, 5, 13, 6, 14, 7, 15](y1))
            else:
                comptime for m in range(M_UNROLL):
                    var dst = y_out.unsafe_offset(m * out_n + row_start)
                    comptime for lane in range(8):
                        comptime for rr in range(TILE_ROWS):
                            dst.unsafe_store(
                                lane * TILE_ROWS + rr,
                                y_acc.unsafe_load((m * TILE_ROWS + rr) * 8 + lane),
                            )
        else:
            comptime for m in range(M_UNROLL):
                var dst = y_out.unsafe_offset(m * out_n)
                for lane in range(8):
                    var r_base = (p_base + lane) * TILE_ROWS
                    if r_base >= out_n:
                        break
                    for rr in range(TILE_ROWS):
                        if r_base + rr < out_n:
                            dst.unsafe_store(
                                r_base + rr,
                                y_acc.unsafe_load((m * TILE_ROWS + rr) * 8 + lane),
                            )


def _dispatch_r8_chunk[
    BITS: Int, B: Int, L_CONST: Int,
    o_r8: Origin, o_ts: Origin, o_x: Origin, o_xt: Origin, o_xs: Origin, o_xsum: Origin, m_y: MutOrigin,
](
    r8_u32: Pointer[UInt32, o_r8],
    tile_scales: Pointer[Float32, o_ts],
    x_i16: Pointer[Int16, o_x],
    x_t: Pointer[Int16, o_xt],
    x_scales: Pointer[Float32, o_xs],
    x_sum: Pointer[Int32, o_xsum],
    y_out: Pointer[Float32, m_y],
    batch_m: Int,
    out_n: Int,
    in_k: Int,
    n_blocks: Int,
    n_groups: Int,
    inv_scale: Float32,
    v_mult: SIMD[DType.uint32, 8],
    v_mask: SIMD[DType.uint32, 8],
    sb_start: Int,
    sb_end: Int,
):
    """Tile arbitrary batch_m into register-blocked M in {8, 4, 2, 1} decode-once passes."""
    var m = 0
    while m + 8 <= batch_m:
        _gemv_r8_core[BITS, B, 8, L_CONST](
            r8_u32, tile_scales,
            x_i16.unsafe_offset(m * in_k),
            x_t.unsafe_offset(m * in_k),
            x_scales.unsafe_offset(m * n_groups),
            x_sum.unsafe_offset(m * n_groups),
            y_out.unsafe_offset(m * out_n),
            out_n, in_k, n_blocks, n_groups, inv_scale, v_mult, v_mask, sb_start, sb_end,
        )
        m += 8
    while m + 4 <= batch_m:
        _gemv_r8_core[BITS, B, 4, L_CONST](
            r8_u32, tile_scales,
            x_i16.unsafe_offset(m * in_k),
            x_t.unsafe_offset(m * in_k),
            x_scales.unsafe_offset(m * n_groups),
            x_sum.unsafe_offset(m * n_groups),
            y_out.unsafe_offset(m * out_n),
            out_n, in_k, n_blocks, n_groups, inv_scale, v_mult, v_mask, sb_start, sb_end,
        )
        m += 4
    while m + 2 <= batch_m:
        _gemv_r8_core[BITS, B, 2, L_CONST](
            r8_u32, tile_scales,
            x_i16.unsafe_offset(m * in_k),
            x_t.unsafe_offset(m * in_k),
            x_scales.unsafe_offset(m * n_groups),
            x_sum.unsafe_offset(m * n_groups),
            y_out.unsafe_offset(m * out_n),
            out_n, in_k, n_blocks, n_groups, inv_scale, v_mult, v_mask, sb_start, sb_end,
        )
        m += 2
    if m < batch_m:
        _gemv_r8_core[BITS, B, 1, L_CONST](
            r8_u32, tile_scales,
            x_i16.unsafe_offset(m * in_k),
            x_t,
            x_scales.unsafe_offset(m * n_groups),
            x_sum.unsafe_offset(m * n_groups),
            y_out.unsafe_offset(m * out_n),
            out_n, in_k, n_blocks, n_groups, inv_scale, v_mult, v_mask, sb_start, sb_end,
        )


def _ih4_cpu_gemv_r8_prepacked[
    o_r8: Origin, o_ts: Origin, o_x: Origin, o_xt: Origin, o_xs: Origin, o_xsum: Origin, m_y: MutOrigin
](
    packed_r8: Pointer[UInt8, o_r8],
    tile_scales: Pointer[Float32, o_ts],
    x_i16: Pointer[Int16, o_x],
    x_t: Pointer[Int16, o_xt],
    x_scales: Pointer[Float32, o_xs],
    x_sum: Pointer[Int32, o_xsum],
    y_out: Pointer[Float32, m_y],
    batch_m: Int,
    out_n: Int,
    in_k: Int,
    bits: Int,
    trellis_depth: Int,
    a0: UInt16,
    a1: UInt16,
    inv_scale: Float32,
    subspace_dim: Int,
    sb_start: Int,
    sb_end: Int,
):
    """Execute one R8 GEMV super-block range using already-transposed x_t (zero alloc in workers)."""
    var tile_rows = 256 // subspace_dim
    var n_groups = in_k // subspace_dim
    var n_blocks = (out_n + tile_rows - 1) // tile_rows
    var r8_u32 = packed_r8.unsafe_bitcast[UInt32]()
    var v_mult = SIMD[DType.uint32, 8](ih4_pack_mult(a0, a1))
    var v_mask = SIMD[DType.uint32, 8](UInt32((1 << trellis_depth) - 1))

    if subspace_dim == 128:
        if trellis_depth == 10:
            if bits == 2:
                _dispatch_r8_chunk[2, 128, 10](
                    r8_u32, tile_scales, x_i16, x_t, x_scales, x_sum, y_out,
                    batch_m, out_n, in_k, n_blocks, n_groups, inv_scale, v_mult, v_mask, sb_start, sb_end,
                )
                return
            if bits == 3:
                _dispatch_r8_chunk[3, 128, 10](
                    r8_u32, tile_scales, x_i16, x_t, x_scales, x_sum, y_out,
                    batch_m, out_n, in_k, n_blocks, n_groups, inv_scale, v_mult, v_mask, sb_start, sb_end,
                )
                return
            if bits == 4:
                _dispatch_r8_chunk[4, 128, 10](
                    r8_u32, tile_scales, x_i16, x_t, x_scales, x_sum, y_out,
                    batch_m, out_n, in_k, n_blocks, n_groups, inv_scale, v_mult, v_mask, sb_start, sb_end,
                )
                return
        else:
            if bits == 2:
                _dispatch_r8_chunk[2, 128, 0](
                    r8_u32, tile_scales, x_i16, x_t, x_scales, x_sum, y_out,
                    batch_m, out_n, in_k, n_blocks, n_groups, inv_scale, v_mult, v_mask, sb_start, sb_end,
                )
                return
            if bits == 3:
                _dispatch_r8_chunk[3, 128, 0](
                    r8_u32, tile_scales, x_i16, x_t, x_scales, x_sum, y_out,
                    batch_m, out_n, in_k, n_blocks, n_groups, inv_scale, v_mult, v_mask, sb_start, sb_end,
                )
                return
            if bits == 4:
                _dispatch_r8_chunk[4, 128, 0](
                    r8_u32, tile_scales, x_i16, x_t, x_scales, x_sum, y_out,
                    batch_m, out_n, in_k, n_blocks, n_groups, inv_scale, v_mult, v_mask, sb_start, sb_end,
                )
                return
    elif subspace_dim == 64:
        if trellis_depth == 10:
            if bits == 2:
                _dispatch_r8_chunk[2, 64, 10](
                    r8_u32, tile_scales, x_i16, x_t, x_scales, x_sum, y_out,
                    batch_m, out_n, in_k, n_blocks, n_groups, inv_scale, v_mult, v_mask, sb_start, sb_end,
                )
                return
            if bits == 3:
                _dispatch_r8_chunk[3, 64, 10](
                    r8_u32, tile_scales, x_i16, x_t, x_scales, x_sum, y_out,
                    batch_m, out_n, in_k, n_blocks, n_groups, inv_scale, v_mult, v_mask, sb_start, sb_end,
                )
                return
            if bits == 4:
                _dispatch_r8_chunk[4, 64, 10](
                    r8_u32, tile_scales, x_i16, x_t, x_scales, x_sum, y_out,
                    batch_m, out_n, in_k, n_blocks, n_groups, inv_scale, v_mult, v_mask, sb_start, sb_end,
                )
                return
        else:
            if bits == 2:
                _dispatch_r8_chunk[2, 64, 0](
                    r8_u32, tile_scales, x_i16, x_t, x_scales, x_sum, y_out,
                    batch_m, out_n, in_k, n_blocks, n_groups, inv_scale, v_mult, v_mask, sb_start, sb_end,
                )
                return
            if bits == 3:
                _dispatch_r8_chunk[3, 64, 0](
                    r8_u32, tile_scales, x_i16, x_t, x_scales, x_sum, y_out,
                    batch_m, out_n, in_k, n_blocks, n_groups, inv_scale, v_mult, v_mask, sb_start, sb_end,
                )
                return
            if bits == 4:
                _dispatch_r8_chunk[4, 64, 0](
                    r8_u32, tile_scales, x_i16, x_t, x_scales, x_sum, y_out,
                    batch_m, out_n, in_k, n_blocks, n_groups, inv_scale, v_mult, v_mask, sb_start, sb_end,
                )
                return


def ih4_cpu_gemv_r8_preq[
    o_r8: Origin, o_ts: Origin, o_x: Origin, o_xs: Origin, o_xsum: Origin, m_y: MutOrigin
](
    packed_r8: Pointer[UInt8, o_r8],
    tile_scales: Pointer[Float32, o_ts],
    x_i16: Pointer[Int16, o_x],
    x_scales: Pointer[Float32, o_xs],
    x_sum: Pointer[Int32, o_xsum],
    y_out: Pointer[Float32, m_y],
    batch_m: Int,
    out_n: Int,
    in_k: Int,
    bits: Int,
    trellis_depth: Int,
    a0: UInt16 = IH4_DP4A_A0,
    a1: UInt16 = IH4_DP4A_A1,
    inv_scale: Float32 = IH4_DP4A_INV_SCALE,
    subspace_dim: Int = 128,
    row_block_start: Int = 0,
    row_block_end: Int = -1,
):
    """Decode-once multi-token IH4 GEMV/GEMM on R8-repacked weights and pre-quantized x_i16.

    row_block_start / row_block_end shard output R8 super-blocks in [0, r8_num_row_blocks(n_blocks)).
    Passing row_block_end < 0 processes through the end of the matrix.
    """
    var tile_rows = 256 // subspace_dim
    var n_blocks = (out_n + tile_rows - 1) // tile_rows
    var n_super = r8_num_row_blocks(n_blocks)

    var sb_start = row_block_start if row_block_start > 0 else 0
    var sb_end = n_super if (row_block_end < 0 or row_block_end > n_super) else row_block_end
    if sb_start >= sb_end or batch_m <= 0:
        return

    comptime STACK_XT_CAP = 131072
    var x_t_stack = stack_allocation[STACK_XT_CAP, Int16, alignment=64]()
    var x_t_heap = List[Int16]()
    var x_t_addr = Int(x_i16)
    if batch_m > 1:
        var need = batch_m * in_k
        if need <= STACK_XT_CAP:
            x_t_addr = Int(x_t_stack)
        else:
            x_t_heap = List[Int16](length=need, fill=Int16(0))
            x_t_addr = Int(x_t_heap.unsafe_ptr())
        _pack_x_t_batched(
            x_i16, Pointer[Int16, MutAnyOrigin](unsafe_from_address=x_t_addr), batch_m, in_k
        )

    _ih4_cpu_gemv_r8_prepacked(
        packed_r8, tile_scales, x_i16,
        Pointer[Int16, ImmutAnyOrigin](unsafe_from_address=x_t_addr),
        x_scales, x_sum, y_out,
        batch_m, out_n, in_k, bits, trellis_depth, a0, a1, inv_scale, subspace_dim, sb_start, sb_end,
    )


@fieldwise_init
struct _R8PoolTask(ParallelRangeTask):
    var packed_r8_addr: Int
    var tile_scales_addr: Int
    var x_i16_addr: Int
    var x_t_addr: Int
    var x_scales_addr: Int
    var x_sum_addr: Int
    var y_out_addr: Int
    var batch_m: Int
    var out_n: Int
    var in_k: Int
    var bits: Int
    var trellis_depth: Int
    var a0: UInt16
    var a1: UInt16
    var inv_scale: Float32
    var subspace_dim: Int

    def run(self, start: Int, end: Int):
        _ih4_cpu_gemv_r8_prepacked(
            Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=self.packed_r8_addr),
            Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.tile_scales_addr),
            Pointer[Int16, ImmutAnyOrigin](unsafe_from_address=self.x_i16_addr),
            Pointer[Int16, ImmutAnyOrigin](unsafe_from_address=self.x_t_addr),
            Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.x_scales_addr),
            Pointer[Int32, ImmutAnyOrigin](unsafe_from_address=self.x_sum_addr),
            Pointer[Float32, MutAnyOrigin](unsafe_from_address=self.y_out_addr),
            self.batch_m,
            self.out_n,
            self.in_k,
            self.bits,
            self.trellis_depth,
            self.a0,
            self.a1,
            self.inv_scale,
            self.subspace_dim,
            start,
            end,
        )


def ih4_cpu_gemv_r8_pool[
    o_r8: Origin, o_ts: Origin, o_x: Origin, o_xs: Origin, o_xsum: Origin, m_y: MutOrigin
](
    packed_r8: Pointer[UInt8, o_r8],
    tile_scales: Pointer[Float32, o_ts],
    x_i16: Pointer[Int16, o_x],
    x_scales: Pointer[Float32, o_xs],
    x_sum: Pointer[Int32, o_xsum],
    y_out: Pointer[Float32, m_y],
    batch_m: Int,
    out_n: Int,
    in_k: Int,
    bits: Int,
    trellis_depth: Int,
    mut pool: CpuThreadPool,
    a0: UInt16 = IH4_DP4A_A0,
    a1: UInt16 = IH4_DP4A_A1,
    inv_scale: Float32 = IH4_DP4A_INV_SCALE,
    subspace_dim: Int = 128,
    num_threads: Int = 0,
):
    """Multi-threaded R8 IH4 GEMV dispatched on a persistent CpuThreadPool (zero pthread overhead)."""
    if batch_m <= 0 or out_n <= 0 or in_k <= 0:
        return
    var tile_rows = 256 // subspace_dim
    var n_blocks = (out_n + tile_rows - 1) // tile_rows
    var n_super = r8_num_row_blocks(n_blocks)
    if n_super <= 1 or pool.num_threads <= 1 or num_threads == 1:
        ih4_cpu_gemv_r8_preq(
            packed_r8, tile_scales, x_i16, x_scales, x_sum, y_out,
            batch_m, out_n, in_k, bits, trellis_depth, a0, a1, inv_scale, subspace_dim, 0, n_super,
        )
        return

    comptime STACK_XT_CAP = 131072
    var x_t_stack = stack_allocation[STACK_XT_CAP, Int16, alignment=64]()
    var x_t_heap = List[Int16]()
    var x_t_addr = Int(x_i16)
    if batch_m > 1:
        var need = batch_m * in_k
        if need <= STACK_XT_CAP:
            x_t_addr = Int(x_t_stack)
        else:
            x_t_heap = List[Int16](length=need, fill=Int16(0))
            x_t_addr = Int(x_t_heap.unsafe_ptr())
        _pack_x_t_batched(
            x_i16, Pointer[Int16, MutAnyOrigin](unsafe_from_address=x_t_addr), batch_m, in_k
        )

    var task = _R8PoolTask(
        Int(packed_r8),
        Int(tile_scales),
        Int(x_i16),
        x_t_addr,
        Int(x_scales),
        Int(x_sum),
        Int(y_out),
        batch_m,
        out_n,
        in_k,
        bits,
        trellis_depth,
        a0,
        a1,
        inv_scale,
        subspace_dim,
    )
    pool.dispatch_ranges(n_super, task, max_threads=num_threads, min_items=2)


def ih4_cpu_gemv_r8_parallel[
    o_r8: Origin, o_ts: Origin, o_x: Origin, o_xs: Origin, o_xsum: Origin, m_y: MutOrigin
](
    packed_r8: Pointer[UInt8, o_r8],
    tile_scales: Pointer[Float32, o_ts],
    x_i16: Pointer[Int16, o_x],
    x_scales: Pointer[Float32, o_xs],
    x_sum: Pointer[Int32, o_xsum],
    y_out: Pointer[Float32, m_y],
    batch_m: Int,
    out_n: Int,
    in_k: Int,
    bits: Int,
    trellis_depth: Int,
    a0: UInt16 = IH4_DP4A_A0,
    a1: UInt16 = IH4_DP4A_A1,
    inv_scale: Float32 = IH4_DP4A_INV_SCALE,
    subspace_dim: Int = 128,
    num_threads: Int = 0,
):
    """Multi-threaded R8 IH4 GEMV wrapper delegating to CpuThreadPool."""
    var tile_rows = 256 // subspace_dim
    var n_blocks = (out_n + tile_rows - 1) // tile_rows
    var n_super = r8_num_row_blocks(n_blocks)
    var n_thr = num_threads if num_threads > 0 else num_physical_cores()
    if n_thr > 64:
        n_thr = 64
    if n_thr > n_super:
        n_thr = n_super

    if n_thr <= 1 or n_super <= 1:
        ih4_cpu_gemv_r8_preq(
            packed_r8, tile_scales, x_i16, x_scales, x_sum, y_out,
            batch_m, out_n, in_k, bits, trellis_depth, a0, a1, inv_scale, subspace_dim, 0, n_super,
        )
        return

    var pool = CpuThreadPool(n_thr)
    ih4_cpu_gemv_r8_pool(
        packed_r8,
        tile_scales,
        x_i16,
        x_scales,
        x_sum,
        y_out,
        batch_m,
        out_n,
        in_k,
        bits,
        trellis_depth,
        pool,
        a0,
        a1,
        inv_scale,
        subspace_dim,
        n_thr,
    )


def _ih4_decode_tile_f32_simd[BITS: Int, o_p: Origin, m_out: MutOrigin](
    packed: Pointer[UInt8, o_p],
    out_buf: Pointer[Float32, m_out],
    tile_len: Int,
    trellis_depth: Int,
    mult: UInt32,
    comb_scale: Float32,
):
    """Vectorized 8/16-wide IH4 tile decoder directly to Float32 with zero LUT gathers."""
    var m_bits = trellis_depth - BITS
    var total_bits = tile_len * BITS
    var total_bytes = (total_bits + 7) >> 3
    var q_mask = UInt32((1 << trellis_depth) - 1)
    var v_mask = SIMD[DType.uint32, 8](q_mask)
    var v_mult = SIMD[DType.uint32, 8](mult)
    var v_scale = SIMD[DType.float32, 8](comb_scale)
    comptime V_BIAS = SIMD[DType.float32, 8](IH4_BIAS_F32)
    comptime SHIFTS_LO = SIMD[DType.uint64, 4](UInt64(0), UInt64(BITS), UInt64(2 * BITS), UInt64(3 * BITS))
    comptime SHIFTS_HI = SIMD[DType.uint64, 4](UInt64(4 * BITS), UInt64(5 * BITS), UInt64(6 * BITS), UInt64(7 * BITS))
    comptime STEP_BITS = 8 * BITS
    var need_bits = m_bits + STEP_BITS

    var state = read_bits_le(packed, total_bits - m_bits, m_bits) if m_bits > 0 else 0
    var bitbuf = UInt64(state)
    var avail = m_bits
    var byte_pos = 0

    var t = 0
    comptime if CompilationTarget.has_avx512f() or CompilationTarget.has_vnni():
        var v_mult16 = SIMD[DType.uint32, 16](mult)
        var v_scale16 = SIMD[DType.float32, 16](comb_scale)
        comptime V_BIAS16 = SIMD[DType.float32, 16](IH4_BIAS_F32)
        while t + 16 <= tile_len:
            if avail <= 32 and byte_pos + 4 <= total_bytes:
                var w32_a = UInt64(bitcast[DType.uint32, 1](packed.unsafe_load[width=4](byte_pos)))
                bitbuf |= w32_a << UInt64(avail)
                avail += 32
                byte_pos += 4
            while avail < need_bits and byte_pos < total_bytes:
                bitbuf |= UInt64(packed.unsafe_load(byte_pos)) << UInt64(avail)
                avail += 8
                byte_pos += 1
            var lo4_a = (SIMD[DType.uint64, 4](bitbuf) >> SHIFTS_LO).cast[DType.uint32]()
            var hi4_a = (SIMD[DType.uint64, 4](bitbuf) >> SHIFTS_HI).cast[DType.uint32]()
            var vq_a = lo4_a.join(hi4_a) & v_mask
            bitbuf >>= UInt64(STEP_BITS)
            avail -= STEP_BITS

            if avail <= 32 and byte_pos + 4 <= total_bytes:
                var w32_b = UInt64(bitcast[DType.uint32, 1](packed.unsafe_load[width=4](byte_pos)))
                bitbuf |= w32_b << UInt64(avail)
                avail += 32
                byte_pos += 4
            while avail < need_bits and byte_pos < total_bytes:
                bitbuf |= UInt64(packed.unsafe_load(byte_pos)) << UInt64(avail)
                avail += 8
                byte_pos += 1
            var lo4_b = (SIMD[DType.uint64, 4](bitbuf) >> SHIFTS_LO).cast[DType.uint32]()
            var hi4_b = (SIMD[DType.uint64, 4](bitbuf) >> SHIFTS_HI).cast[DType.uint32]()
            var vq_b = lo4_b.join(hi4_b) & v_mask
            bitbuf >>= UInt64(STEP_BITS)
            avail -= STEP_BITS

            var s16 = ih4_bytesum_u32[16](vq_a.join(vq_b) * v_mult16)
            out_buf.unsafe_store[width=16](t, (s16.cast[DType.float32]() - V_BIAS16) * v_scale16)
            t += 16

    while t + 8 <= tile_len:
        if avail <= 32 and byte_pos + 4 <= total_bytes:
            var w32 = UInt64(bitcast[DType.uint32, 1](packed.unsafe_load[width=4](byte_pos)))
            bitbuf |= w32 << UInt64(avail)
            avail += 32
            byte_pos += 4
        while avail < need_bits and byte_pos < total_bytes:
            bitbuf |= UInt64(packed.unsafe_load(byte_pos)) << UInt64(avail)
            avail += 8
            byte_pos += 1

        var lo4 = (SIMD[DType.uint64, 4](bitbuf) >> SHIFTS_LO).cast[DType.uint32]()
        var hi4 = (SIMD[DType.uint64, 4](bitbuf) >> SHIFTS_HI).cast[DType.uint32]()
        var vq = lo4.join(hi4) & v_mask
        var s = ih4_bytesum_u32[8](vq * v_mult)
        out_buf.unsafe_store[width=8](t, (s.cast[DType.float32]() - V_BIAS) * v_scale)

        bitbuf >>= UInt64(STEP_BITS)
        avail -= STEP_BITS
        t += 8

    while t < tile_len:
        while avail < trellis_depth and byte_pos < total_bytes:
            bitbuf |= UInt64(packed.unsafe_load(byte_pos)) << UInt64(avail)
            avail += 8
            byte_pos += 1
        var q = UInt32(bitbuf) & q_mask
        var h = q * mult
        var s = (h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + (h >> 24)
        out_buf.unsafe_store(t, (Float32(s) - IH4_BIAS_F32) * comb_scale)
        bitbuf >>= UInt64(BITS)
        avail -= BITS
        t += 1


def ih4_decode_tile_f32[o_p: Origin, m_out: MutOrigin](
    packed: Pointer[UInt8, o_p],
    out_buf: Pointer[Float32, m_out],
    tile_len: Int,
    bits: Int,
    trellis_depth: Int,
    a0: UInt16,
    a1: UInt16,
    tile_scale: Float32,
    inv_scale: Float32 = IH4_DP4A_INV_SCALE,
):
    """Decode one tail-biting CPTC-IH4 tile directly to float32 using vectorized byte-sum."""
    var mult = ih4_pack_mult(a0, a1)
    var comb_scale = tile_scale * inv_scale
    var m_bits = trellis_depth - bits

    if bits == 2 and m_bits + 16 <= 64:
        _ih4_decode_tile_f32_simd[2](packed, out_buf, tile_len, trellis_depth, mult, comb_scale)
        return
    if bits == 3 and m_bits + 24 <= 64:
        _ih4_decode_tile_f32_simd[3](packed, out_buf, tile_len, trellis_depth, mult, comb_scale)
        return
    if bits == 4 and m_bits + 32 <= 64:
        _ih4_decode_tile_f32_simd[4](packed, out_buf, tile_len, trellis_depth, mult, comb_scale)
        return

    var total_bits = tile_len * bits
    var total_bytes = (total_bits + 7) >> 3
    var q_mask = UInt32((1 << trellis_depth) - 1)
    var state = read_bits_le(packed, total_bits - m_bits, m_bits) if m_bits > 0 else 0
    var bitbuf = UInt64(state)
    var avail = m_bits
    var byte_pos = 0

    for t in range(tile_len):
        if avail <= 32 and byte_pos + 4 <= total_bytes:
            var w32 = UInt64(bitcast[DType.uint32, 1](packed.unsafe_load[width=4](byte_pos)))
            bitbuf |= w32 << UInt64(avail)
            avail += 32
            byte_pos += 4
        while avail < trellis_depth and byte_pos < total_bytes:
            bitbuf |= UInt64(packed.unsafe_load(byte_pos)) << UInt64(avail)
            avail += 8
            byte_pos += 1
        var q = UInt32(bitbuf) & q_mask
        var h = q * mult
        var s = (h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + (h >> 24)
        out_buf.unsafe_store(t, (Float32(s) - IH4_BIAS_F32) * comb_scale)
        bitbuf >>= UInt64(bits)
        avail -= bits


def ih4_cpu_gemv_direct[
    o_x: Origin, o_w: Origin, o_ts: Origin, o_sg: Origin, m_y: MutOrigin
](
    x: Pointer[Float32, o_x],
    packed_w: Pointer[UInt8, o_w],
    tile_scales: Pointer[Float32, o_ts],
    signs_in: Pointer[Int8, o_sg],
    y_out: Pointer[Float32, m_y],
    batch_m: Int,
    out_n: Int,
    in_k: Int,
    bits: Int,
    trellis_depth: Int,
    a0: UInt16 = IH4_DP4A_A0,
    a1: UInt16 = IH4_DP4A_A1,
    inv_scale: Float32 = IH4_DP4A_INV_SCALE,
    subspace_dim: Int = 128,
):
    """Direct (non-repacked) vectorized IH4 GEMV fallback for small/one-off layers."""
    var n_groups = in_k // subspace_dim
    var inv_sqrt_b = (
        INV_SQRT_128 if subspace_dim == 128
        else (INV_SQRT_64 if subspace_dim == 64 else Float32(1.0) / sqrt(Float32(subspace_dim)))
    )
    var v_inv_sqrt = SIMD[DType.float32, 8](inv_sqrt_b)

    var x_rot_buf = List[Float32](length=batch_m * in_k, fill=Float32(0.0))
    var x_rot = x_rot_buf.unsafe_ptr()
    for m in range(batch_m):
        var xm = x.unsafe_offset(m * in_k)
        var xrm = x_rot.unsafe_offset(m * in_k)
        for g in range(n_groups):
            var col_off = g * subspace_dim
            var c = 0
            while c < subspace_dim:
                var xv = xm.unsafe_load[width=8](col_off + c)
                var sg = signs_in.unsafe_load[width=8](col_off + c).cast[DType.float32]()
                xrm.unsafe_store[width=8](col_off + c, xv * sg)
                c += 8
            _ = _fwht_unnorm_and_amax(xrm.unsafe_offset(col_off), subspace_dim)
            c = 0
            while c < subspace_dim:
                xrm.unsafe_store[width=8](
                    col_off + c, xrm.unsafe_load[width=8](col_off + c) * v_inv_sqrt
                )
                c += 8

    var total_y = batch_m * out_n
    var zi = 0
    while zi + 8 <= total_y:
        y_out.unsafe_store[width=8](zi, SIMD[DType.float32, 8](0.0))
        zi += 8
    while zi < total_y:
        y_out.unsafe_store(zi, Float32(0.0))
        zi += 1

    var tile_rows = 256 // subspace_dim
    var n_blocks = (out_n + tile_rows - 1) // tile_rows
    var bytes_per_tile = (256 * bits) >> 3
    var tile_buf = stack_allocation[256, Float32]()

    for p in range(n_blocks):
        var row_base = p * tile_rows
        var valid_rows = out_n - row_base
        if valid_rows > tile_rows:
            valid_rows = tile_rows

        for g in range(n_groups):
            var tile_idx = p * n_groups + g
            var scale = tile_scales.unsafe_load(tile_idx)
            ih4_decode_tile_f32(
                packed_w.unsafe_offset(tile_idx * bytes_per_tile),
                tile_buf,
                256,
                bits,
                trellis_depth,
                a0,
                a1,
                scale,
                inv_scale,
            )
            var col_off = g * subspace_dim

            if tile_rows == 2 and valid_rows == 2:
                var w0 = tile_buf
                var w1 = tile_buf.unsafe_offset(subspace_dim)
                for m in range(batch_m):
                    var xm = x_rot.unsafe_offset(m * in_k + col_off)
                    var acc0_a = SIMD[DType.float32, 8](0.0)
                    var acc0_b = SIMD[DType.float32, 8](0.0)
                    var acc1_a = SIMD[DType.float32, 8](0.0)
                    var acc1_b = SIMD[DType.float32, 8](0.0)
                    var c = 0
                    while c < subspace_dim:
                        var xv_a = xm.unsafe_load[width=8](c)
                        var xv_b = xm.unsafe_load[width=8](c + 8)
                        acc0_a += xv_a * w0.unsafe_load[width=8](c)
                        acc0_b += xv_b * w0.unsafe_load[width=8](c + 8)
                        acc1_a += xv_a * w1.unsafe_load[width=8](c)
                        acc1_b += xv_b * w1.unsafe_load[width=8](c + 8)
                        c += 16
                    var base_y = m * out_n
                    y_out.unsafe_store(
                        base_y + row_base,
                        y_out.unsafe_load(base_y + row_base) + (acc0_a + acc0_b).reduce_add(),
                    )
                    y_out.unsafe_store(
                        base_y + row_base + 1,
                        y_out.unsafe_load(base_y + row_base + 1) + (acc1_a + acc1_b).reduce_add(),
                    )
            else:
                for m in range(batch_m):
                    var xm = x_rot.unsafe_offset(m * in_k + col_off)
                    var base_y = m * out_n
                    for rr in range(valid_rows):
                        var wr = tile_buf.unsafe_offset(rr * subspace_dim)
                        var acc_a = SIMD[DType.float32, 8](0.0)
                        var acc_b = SIMD[DType.float32, 8](0.0)
                        var c = 0
                        while c < subspace_dim:
                            acc_a += xm.unsafe_load[width=8](c) * wr.unsafe_load[width=8](c)
                            acc_b += xm.unsafe_load[width=8](c + 8) * wr.unsafe_load[width=8](c + 8)
                            c += 16
                        y_out.unsafe_store(
                            base_y + row_base + rr,
                            y_out.unsafe_load(base_y + row_base + rr) + (acc_a + acc_b).reduce_add(),
                        )


# AVX2 u7-LUT GEMV fast path (register-only u7 assembly + vpmaddubsw + bias hoist)

comptime IH4_U7_QUAD_LEN = 65536
comptime IH4_U7_PAIR3_LEN = 8192
comptime IH4_U7_PAIR4_LEN = 16384
comptime IH4_U7_BIAS_F32 = Float32(63.75)
comptime IH4_U7_SCALE_MUL = Float32(8.0)


@always_inline
def u7_words_per_tile(bits: Int) -> Int:
    """Number of pre-shifted UInt32 words per 256-weight tile in row-major u7 layout."""
    return 8 * bits + 1


@always_inline
def repack_cptc_u7_row_size(n_blocks: Int, n_groups: Int, bits: Int) -> Int:
    """Exact 64-byte-aligned byte size required for repack_cptc_u7_rows output buffer."""
    var raw = n_blocks * n_groups * u7_words_per_tile(bits) * 4
    return (raw + 63) & ~63


def repack_cptc_u7_rows[o_w: Origin, m_out: MutOrigin](
    packed_w: Pointer[UInt8, o_w],
    u7_out: Pointer[UInt8, m_out],
    n_blocks: Int,
    n_groups: Int,
    bits: Int,
    trellis_depth: Int,
):
    """Repack CPTC packed_w [n_blocks, n_groups, 32*bits] into row-major pre-shifted UInt32s.

    Each 256-weight tile (TILE_ROWS rows of length B in {64, 128}) is pre-shifted left
    by m_bits = trellis_depth - bits with the tail-biting initial state prepended into
    bits [0 .. m_bits - 1] of word 0, producing (8 * bits + 1) contiguous UInt32 words.
    Because (B * bits) is always a multiple of 32 for B in {64, 128} and bits in {2, 3, 4},
    every row rr starts on a word boundary with its trellis state already prepended.
    """
    var payload_words = 8 * bits
    var words_per_tile = u7_words_per_tile(bits)
    var bytes_per_tile = 32 * bits
    var total_bits = 256 * bits
    var m_bits = trellis_depth - bits
    var dst_u32 = u7_out.unsafe_bitcast[UInt32]()

    for p in range(n_blocks):
        for g in range(n_groups):
            var tile_idx = p * n_groups + g
            var src = packed_w.unsafe_offset(tile_idx * bytes_per_tile)
            var dst = dst_u32.unsafe_offset(tile_idx * words_per_tile)
            var init_state = (
                UInt32(read_bits_le(src, total_bits - m_bits, m_bits)) if m_bits > 0 else UInt32(0)
            )
            if m_bits == 0:
                for k in range(payload_words):
                    dst.unsafe_store(k, bitcast[DType.uint32, 1](src.unsafe_load[width=4](k * 4)))
                dst.unsafe_store(payload_words, UInt32(0))
            else:
                var carry = init_state
                var lsh = UInt32(m_bits)
                var rsh = UInt32(32 - m_bits)
                for k in range(payload_words):
                    var w = bitcast[DType.uint32, 1](src.unsafe_load[width=4](k * 4))
                    dst.unsafe_store(k, carry | (w << lsh))
                    carry = w >> rsh
                dst.unsafe_store(payload_words, carry)


@always_inline
def _ih4_u7_from_q(q: UInt32, mult: UInt32) -> UInt8:
    """Map 10-bit trellis state q -> unsigned byte sum s in [0, 1020] -> u7 in [0, 128]."""
    var h = q * mult
    var s = (h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + (h >> 24)
    return UInt8((s + 4) >> 3)


def build_ih4_quad_u7_lut[m: MutOrigin](
    a0: UInt16,
    a1: UInt16,
    out_u32: Pointer[UInt32, m],
):
    """Build 65,536-entry UInt32 quad u7 LUT (256 KB) for BITS=2, L=10 (4 weights/load)."""
    var mult = ih4_pack_mult(a0, a1)
    for idx in range(IH4_U7_QUAD_LEN):
        var q = UInt32(idx)
        var w0 = UInt32(_ih4_u7_from_q(q & 0x3FF, mult))
        var w1 = UInt32(_ih4_u7_from_q((q >> 2) & 0x3FF, mult))
        var w2 = UInt32(_ih4_u7_from_q((q >> 4) & 0x3FF, mult))
        var w3 = UInt32(_ih4_u7_from_q((q >> 6) & 0x3FF, mult))
        out_u32.unsafe_store(idx, w0 | (w1 << 8) | (w2 << 16) | (w3 << 24))


def build_ih4_pair_u7_lut[m: MutOrigin](
    bits: Int,
    a0: UInt16,
    a1: UInt16,
    out_u16: Pointer[UInt16, m],
):
    """Build 2^(10+bits)-entry UInt16 pair u7 LUT (16 KB for 3b, 32 KB for 4b, 2 weights/load)."""
    var mult = ih4_pack_mult(a0, a1)
    var n_entries = 1 << (10 + bits)
    var sh = UInt32(bits)
    for idx in range(n_entries):
        var q = UInt32(idx)
        var w0 = UInt16(_ih4_u7_from_q(q & 0x3FF, mult))
        var w1 = UInt16(_ih4_u7_from_q((q >> sh) & 0x3FF, mult))
        out_u16.unsafe_store(idx, w0 | (w1 << 8))


@always_inline
def _hsum4_i32x8(
    a0: SIMD[DType.int32, 8],
    a1: SIMD[DType.int32, 8],
    a2: SIMD[DType.int32, 8],
    a3: SIMD[DType.int32, 8],
) -> SIMD[DType.int32, 4]:
    """Horizontal sum of 4 int32x8 accumulators into one int32x4 via 3 vphaddd instructions."""
    comptime if CompilationTarget.has_avx2():
        var t01 = llvm_intrinsic["llvm.x86.avx2.phadd.d", SIMD[DType.int32, 8]](a0, a1)
        var t23 = llvm_intrinsic["llvm.x86.avx2.phadd.d", SIMD[DType.int32, 8]](a2, a3)
        var t = llvm_intrinsic["llvm.x86.avx2.phadd.d", SIMD[DType.int32, 8]](t01, t23)
        return t.slice[4, offset=0]() + t.slice[4, offset=4]()
    else:
        return SIMD[DType.int32, 4](
            a0.reduce_add(), a1.reduce_add(), a2.reduce_add(), a3.reduce_add()
        )


@always_inline
def _u7_mac32[M_UNROLL: Int, B: Int, o_x: Origin, m_a: MutOrigin](
    wb: SIMD[DType.int8, 32],
    x_grp: Pointer[Int8, o_x],
    chunk_off: Int,
    accs: Pointer[Int32, m_a],
):
    """Exact non-saturating u7 x i8 32-way dot product across M_UNROLL tokens."""
    comptime if CompilationTarget.has_vnni():
        comptime for m in range(M_UNROLL):
            var xv = x_grp.unsafe_load[width=32](m * B + chunk_off)
            var cur = accs.unsafe_load[width=8](m * 8)
            accs.unsafe_store[width=8](
                m * 8,
                llvm_intrinsic["llvm.x86.avx512.vpdpbusd.256", SIMD[DType.int32, 8]](
                    cur, wb, xv
                ),
            )
    elif CompilationTarget.has_avx2():
        comptime ONES_I16 = SIMD[DType.int16, 16](1)
        comptime for m in range(M_UNROLL):
            var xv = x_grp.unsafe_load[width=32](m * B + chunk_off)
            var p = llvm_intrinsic["llvm.x86.avx2.pmadd.ub.sw", SIMD[DType.int16, 16]](wb, xv)
            var d = llvm_intrinsic["llvm.x86.avx2.pmadd.wd", SIMD[DType.int32, 8]](p, ONES_I16)
            accs.unsafe_store[width=8](m * 8, accs.unsafe_load[width=8](m * 8) + d)
    elif _HAS_NEON_DOTPROD:
        var wb0 = wb.slice[16, offset=0]()
        var wb1 = wb.slice[16, offset=16]()
        comptime for m in range(M_UNROLL):
            var xv0 = x_grp.unsafe_load[width=16](m * B + chunk_off)
            var xv1 = x_grp.unsafe_load[width=16](m * B + chunk_off + 16)
            var cur = accs.unsafe_load[width=8](m * 8)
            var r0 = llvm_intrinsic["llvm.aarch64.neon.sdot.v4i32.v16i8", SIMD[DType.int32, 4]](
                cur.slice[4, offset=0](), wb0, xv0
            )
            var r1 = llvm_intrinsic["llvm.aarch64.neon.sdot.v4i32.v16i8", SIMD[DType.int32, 4]](
                cur.slice[4, offset=4](), wb1, xv1
            )
            accs.unsafe_store[width=8](m * 8, r0.join(r1))
    else:
        var wu = bitcast[DType.uint8, 32](wb).cast[DType.int32]()
        comptime for m in range(M_UNROLL):
            var xv = x_grp.unsafe_load[width=32](m * B + chunk_off).cast[DType.int32]()
            var prod = wu * xv
            var cur = accs.unsafe_load[width=8](m * 8)
            var s0 = prod.slice[8, offset=0]() + prod.slice[8, offset=8]()
            var s1 = prod.slice[8, offset=16]() + prod.slice[8, offset=24]()
            accs.unsafe_store[width=8](m * 8, cur + s0 + s1)


@always_inline
def _u7_mac64_vnni512[M_UNROLL: Int, B: Int, o_x: Origin, m_a: MutOrigin](
    wb0: SIMD[DType.int8, 32],
    wb1: SIMD[DType.int8, 32],
    x_grp: Pointer[Int8, o_x],
    chunk_off: Int,
    accs16: Pointer[Int32, m_a],
):
    """Exact non-saturating u7 x i8 64-way AVX-512 VNNI dot product across M_UNROLL tokens."""
    var wb64 = wb0.join(wb1)
    comptime for m in range(M_UNROLL):
        var xv64 = x_grp.unsafe_load[width=64](m * B + chunk_off)
        var cur = accs16.unsafe_load[width=16](m * 16)
        accs16.unsafe_store[width=16](
            m * 16,
            llvm_intrinsic["llvm.x86.avx512.vpdpbusd.512", SIMD[DType.int32, 16]](
                cur, wb64, xv64
            ),
        )


@always_inline
def _u7_decode32_b2_quad[o_w: Origin, o_l: Origin](
    b_ptr: Pointer[UInt8, o_w],
    lut: Pointer[UInt32, o_l],
) -> SIMD[DType.int8, 32]:
    """Decode 32 contiguous 2-bit L=10 weights via 1 u64 + 1 u8 load and 8 quad u7 LUT loads."""
    var lo = bitcast[DType.uint64, 1](b_ptr.unsafe_load[width=8](0))
    var hi = UInt64(b_ptr.unsafe_load(8))
    var l0 = lut.unsafe_load(Int(lo & 0xFFFF))
    var l1 = lut.unsafe_load(Int((lo >> 8) & 0xFFFF))
    var l2 = lut.unsafe_load(Int((lo >> 16) & 0xFFFF))
    var l3 = lut.unsafe_load(Int((lo >> 24) & 0xFFFF))
    var l4 = lut.unsafe_load(Int((lo >> 32) & 0xFFFF))
    var l5 = lut.unsafe_load(Int((lo >> 40) & 0xFFFF))
    var l6 = lut.unsafe_load(Int((lo >> 48) & 0xFFFF))
    var l7 = lut.unsafe_load(Int(((lo >> 56) | (hi << 8)) & 0xFFFF))
    return bitcast[DType.int8, 32](SIMD[DType.uint32, 8](l0, l1, l2, l3, l4, l5, l6, l7))


@always_inline
def _u7_decode32_b3_pair[o_w: Origin, o_l: Origin](
    b_ptr: Pointer[UInt8, o_w],
    lut: Pointer[UInt16, o_l],
) -> SIMD[DType.int8, 32]:
    """Decode 32 contiguous 3-bit L=10 weights via 16 L1 pair u7 LUT loads purely in registers."""
    var w0 = bitcast[DType.uint32, 1](b_ptr.unsafe_load[width=4](0))
    var w1 = bitcast[DType.uint32, 1](b_ptr.unsafe_load[width=4](3))
    var w2 = bitcast[DType.uint32, 1](b_ptr.unsafe_load[width=4](6))
    var w3 = bitcast[DType.uint32, 1](b_ptr.unsafe_load[width=4](9))
    var p0 = lut.unsafe_load(Int(w0 & 0x1FFF))
    var p1 = lut.unsafe_load(Int((w0 >> 6) & 0x1FFF))
    var p2 = lut.unsafe_load(Int((w0 >> 12) & 0x1FFF))
    var p3 = lut.unsafe_load(Int((w0 >> 18) & 0x1FFF))
    var p4 = lut.unsafe_load(Int(w1 & 0x1FFF))
    var p5 = lut.unsafe_load(Int((w1 >> 6) & 0x1FFF))
    var p6 = lut.unsafe_load(Int((w1 >> 12) & 0x1FFF))
    var p7 = lut.unsafe_load(Int((w1 >> 18) & 0x1FFF))
    var p8 = lut.unsafe_load(Int(w2 & 0x1FFF))
    var p9 = lut.unsafe_load(Int((w2 >> 6) & 0x1FFF))
    var p10 = lut.unsafe_load(Int((w2 >> 12) & 0x1FFF))
    var p11 = lut.unsafe_load(Int((w2 >> 18) & 0x1FFF))
    var p12 = lut.unsafe_load(Int(w3 & 0x1FFF))
    var p13 = lut.unsafe_load(Int((w3 >> 6) & 0x1FFF))
    var p14 = lut.unsafe_load(Int((w3 >> 12) & 0x1FFF))
    var p15 = lut.unsafe_load(Int((w3 >> 18) & 0x1FFF))
    return bitcast[DType.int8, 32](
        SIMD[DType.uint16, 16](p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15)
    )


@always_inline
def _u7_decode32_b4_pair[o_w: Origin, o_l: Origin](
    b_ptr: Pointer[UInt8, o_w],
    lut: Pointer[UInt16, o_l],
) -> SIMD[DType.int8, 32]:
    """Decode 32 contiguous 4-bit L=10 weights via 16 L1 pair u7 LUT loads purely in registers."""
    var p0 = lut.unsafe_load(Int(bitcast[DType.uint16, 1](b_ptr.unsafe_load[width=2](0)) & 0x3FFF))
    var p1 = lut.unsafe_load(Int(bitcast[DType.uint16, 1](b_ptr.unsafe_load[width=2](1)) & 0x3FFF))
    var p2 = lut.unsafe_load(Int(bitcast[DType.uint16, 1](b_ptr.unsafe_load[width=2](2)) & 0x3FFF))
    var p3 = lut.unsafe_load(Int(bitcast[DType.uint16, 1](b_ptr.unsafe_load[width=2](3)) & 0x3FFF))
    var p4 = lut.unsafe_load(Int(bitcast[DType.uint16, 1](b_ptr.unsafe_load[width=2](4)) & 0x3FFF))
    var p5 = lut.unsafe_load(Int(bitcast[DType.uint16, 1](b_ptr.unsafe_load[width=2](5)) & 0x3FFF))
    var p6 = lut.unsafe_load(Int(bitcast[DType.uint16, 1](b_ptr.unsafe_load[width=2](6)) & 0x3FFF))
    var p7 = lut.unsafe_load(Int(bitcast[DType.uint16, 1](b_ptr.unsafe_load[width=2](7)) & 0x3FFF))
    var p8 = lut.unsafe_load(Int(bitcast[DType.uint16, 1](b_ptr.unsafe_load[width=2](8)) & 0x3FFF))
    var p9 = lut.unsafe_load(Int(bitcast[DType.uint16, 1](b_ptr.unsafe_load[width=2](9)) & 0x3FFF))
    var p10 = lut.unsafe_load(Int(bitcast[DType.uint16, 1](b_ptr.unsafe_load[width=2](10)) & 0x3FFF))
    var p11 = lut.unsafe_load(Int(bitcast[DType.uint16, 1](b_ptr.unsafe_load[width=2](11)) & 0x3FFF))
    var p12 = lut.unsafe_load(Int(bitcast[DType.uint16, 1](b_ptr.unsafe_load[width=2](12)) & 0x3FFF))
    var p13 = lut.unsafe_load(Int(bitcast[DType.uint16, 1](b_ptr.unsafe_load[width=2](13)) & 0x3FFF))
    var p14 = lut.unsafe_load(Int(bitcast[DType.uint16, 1](b_ptr.unsafe_load[width=2](14)) & 0x3FFF))
    var p15 = lut.unsafe_load(Int(bitcast[DType.uint16, 1](b_ptr.unsafe_load[width=2](15)) & 0x3FFF))
    return bitcast[DType.int8, 32](
        SIMD[DType.uint16, 16](p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15)
    )


@always_inline
def _u7_mac32_m1_alu_i16[BITS: Int, o_w: Origin, o_x: Origin, m_a: MutOrigin](
    cp: Pointer[UInt8, o_w],
    v_mult: SIMD[DType.uint32, 8],
    x_i16_perm: Pointer[Int16, o_x],
    chunk_off: Int,
    acc: Pointer[Int32, m_a],
):
    """M=1 AVX2 ALU path for 3b/4b producing bit-identical dot_u7_x without 16 scalar LUT loads."""
    comptime ONES_I8 = SIMD[DType.int8, 32](1)
    comptime FOUR_I16 = SIMD[DType.int16, 16](4)
    comptime MASK = SIMD[DType.uint32, 8](0x3FF)
    var q0: SIMD[DType.uint32, 8]
    var q1: SIMD[DType.uint32, 8]
    var q2: SIMD[DType.uint32, 8]
    var q3: SIMD[DType.uint32, 8]
    comptime if BITS == 3:
        comptime SH = SIMD[DType.uint32, 8](0, 3, 6, 9, 12, 15, 18, 21)
        q0 = (SIMD[DType.uint32, 8](bitcast[DType.uint32, 1](cp.unsafe_load[width=4](0))) >> SH) & MASK
        q1 = (SIMD[DType.uint32, 8](bitcast[DType.uint32, 1](cp.unsafe_load[width=4](3))) >> SH) & MASK
        q2 = (SIMD[DType.uint32, 8](bitcast[DType.uint32, 1](cp.unsafe_load[width=4](6))) >> SH) & MASK
        q3 = (SIMD[DType.uint32, 8](bitcast[DType.uint32, 1](cp.unsafe_load[width=4](9))) >> SH) & MASK
    else:
        var lo0 = cp.unsafe_load[width=8](0).cast[DType.uint32]()
        var hi0 = cp.unsafe_load[width=8](1).cast[DType.uint32]()
        var w0 = lo0 | (hi0 << 8)
        var lo1 = cp.unsafe_load[width=8](8).cast[DType.uint32]()
        var hi1 = cp.unsafe_load[width=8](9).cast[DType.uint32]()
        var w1 = lo1 | (hi1 << 8)
        q0 = w0 & MASK
        q1 = (w0 >> 4) & MASK
        q2 = w1 & MASK
        q3 = (w1 >> 4) & MASK

    var p0 = llvm_intrinsic["llvm.x86.avx2.pmadd.ub.sw", SIMD[DType.int16, 16]](
        bitcast[DType.int8, 32](q0 * v_mult), ONES_I8
    )
    var p1 = llvm_intrinsic["llvm.x86.avx2.pmadd.ub.sw", SIMD[DType.int16, 16]](
        bitcast[DType.int8, 32](q1 * v_mult), ONES_I8
    )
    var p2 = llvm_intrinsic["llvm.x86.avx2.pmadd.ub.sw", SIMD[DType.int16, 16]](
        bitcast[DType.int8, 32](q2 * v_mult), ONES_I8
    )
    var p3 = llvm_intrinsic["llvm.x86.avx2.pmadd.ub.sw", SIMD[DType.int16, 16]](
        bitcast[DType.int8, 32](q3 * v_mult), ONES_I8
    )
    var u01 = (llvm_intrinsic["llvm.x86.avx2.phadd.w", SIMD[DType.int16, 16]](p0, p1) + FOUR_I16) >> 3
    var u23 = (llvm_intrinsic["llvm.x86.avx2.phadd.w", SIMD[DType.int16, 16]](p2, p3) + FOUR_I16) >> 3
    var d0 = llvm_intrinsic["llvm.x86.avx2.pmadd.wd", SIMD[DType.int32, 8]](
        u01, x_i16_perm.unsafe_load[width=16](chunk_off)
    )
    var d1 = llvm_intrinsic["llvm.x86.avx2.pmadd.wd", SIMD[DType.int32, 8]](
        u23, x_i16_perm.unsafe_load[width=16](chunk_off + 16)
    )
    acc.unsafe_store[width=8](0, acc.unsafe_load[width=8](0) + d0 + d1)


@always_inline
def _pack_x_i8_grouped[M_UNROLL: Int, B: Int, o_x: Origin, m_o: MutOrigin](
    x_i16: Pointer[Int16, o_x],
    x_i8_blk: Pointer[Int8, m_o],
    in_k: Int,
    n_groups: Int,
):
    """Convert x_i16 [M_UNROLL, in_k] -> group-local x_i8 [n_groups, M_UNROLL, B] (no 4K aliasing)."""
    for g in range(n_groups):
        var col_off = g * B
        var dst_g = x_i8_blk.unsafe_offset(g * M_UNROLL * B)
        comptime for m in range(M_UNROLL):
            var src_m = x_i16.unsafe_offset(m * in_k + col_off)
            var dst_m = dst_g.unsafe_offset(m * B)
            var c = 0
            while c < B:
                dst_m.unsafe_store[width=16](c, src_m.unsafe_load[width=16](c).cast[DType.int8]())
                c += 16


@always_inline
def _pack_x_i16_m1_perm[BITS: Int, B: Int, o_x: Origin, m_o: MutOrigin](
    x_i16: Pointer[Int16, o_x],
    x_perm: Pointer[Int16, m_o],
    n_groups: Int,
):
    """Permute x_i16[in_k] per 32-element chunk to match AVX2 vphaddw lane order for 3b/4b M=1."""
    comptime N_CHUNKS = B // 32
    for g in range(n_groups):
        var g_off = g * B
        for ci in range(N_CHUNKS):
            var off = g_off + ci * 32
            var s = x_i16.unsafe_offset(off)
            var d = x_perm.unsafe_offset(off)
            comptime if BITS == 3:
                d.unsafe_store[width=4](0, s.unsafe_load[width=4](0))
                d.unsafe_store[width=4](4, s.unsafe_load[width=4](8))
                d.unsafe_store[width=4](8, s.unsafe_load[width=4](4))
                d.unsafe_store[width=4](12, s.unsafe_load[width=4](12))
                d.unsafe_store[width=4](16, s.unsafe_load[width=4](16))
                d.unsafe_store[width=4](20, s.unsafe_load[width=4](24))
                d.unsafe_store[width=4](24, s.unsafe_load[width=4](20))
                d.unsafe_store[width=4](28, s.unsafe_load[width=4](28))
            else:
                var v0 = s.unsafe_load[width=8](0)
                var v1 = s.unsafe_load[width=8](8)
                var v2 = s.unsafe_load[width=8](16)
                var v3 = s.unsafe_load[width=8](24)
                d.unsafe_store[width=8](0, v0.shuffle[0, 2, 4, 6, 1, 3, 5, 7]())
                d.unsafe_store[width=8](8, v1.shuffle[0, 2, 4, 6, 1, 3, 5, 7]())
                d.unsafe_store[width=8](16, v2.shuffle[0, 2, 4, 6, 1, 3, 5, 7]())
                d.unsafe_store[width=8](24, v3.shuffle[0, 2, 4, 6, 1, 3, 5, 7]())


@always_inline
def _pack_u7_meta_chunk[
    M_UNROLL: Int, o_xs: Origin, o_xsum: Origin, m_xs: MutOrigin, m_xb: MutOrigin
](
    x_scales: Pointer[Float32, o_xs],
    x_sum: Pointer[Int32, o_xsum],
    xs_out: Pointer[Float32, m_xs],
    xb_out: Pointer[Float32, m_xb],
    n_groups: Int,
    u7_inv_scale: Float32,
):
    """Pre-pack per-group scale and bias vectors into contiguous [n_groups, M_UNROLL]."""
    for g in range(n_groups):
        comptime for m in range(M_UNROLL):
            xs_out.unsafe_store(g * M_UNROLL + m, u7_inv_scale * x_scales.unsafe_load(m * n_groups + g))
            xb_out.unsafe_store(
                g * M_UNROLL + m, IH4_U7_BIAS_F32 * Float32(x_sum.unsafe_load(m * n_groups + g))
            )


def _pack_u7_batched[
    BITS: Int, B: Int,
    o_x: Origin, o_xs: Origin, o_xsum: Origin,
    m_x8: MutOrigin, m_x16: MutOrigin, m_xs: MutOrigin, m_xb: MutOrigin,
](
    x_i16: Pointer[Int16, o_x],
    x_scales: Pointer[Float32, o_xs],
    x_sum: Pointer[Int32, o_xsum],
    x8_out: Pointer[Int8, m_x8],
    x16p_out: Pointer[Int16, m_x16],
    xs_out: Pointer[Float32, m_xs],
    xb_out: Pointer[Float32, m_xb],
    batch_m: Int,
    in_k: Int,
    n_groups: Int,
    u7_inv_scale: Float32,
):
    """Pre-pack x8/x16p activations and group scale/bias metadata once outside workers."""
    comptime USE_M1_ALU = CompilationTarget.has_avx2() and (BITS == 3 or BITS == 4)
    var m = 0
    while m + 8 <= batch_m:
        _pack_x_i8_grouped[8, B](
            x_i16.unsafe_offset(m * in_k), x8_out.unsafe_offset(m * in_k), in_k, n_groups
        )
        _pack_u7_meta_chunk[8](
            x_scales.unsafe_offset(m * n_groups), x_sum.unsafe_offset(m * n_groups),
            xs_out.unsafe_offset(m * n_groups), xb_out.unsafe_offset(m * n_groups),
            n_groups, u7_inv_scale,
        )
        m += 8
    while m + 4 <= batch_m:
        _pack_x_i8_grouped[4, B](
            x_i16.unsafe_offset(m * in_k), x8_out.unsafe_offset(m * in_k), in_k, n_groups
        )
        _pack_u7_meta_chunk[4](
            x_scales.unsafe_offset(m * n_groups), x_sum.unsafe_offset(m * n_groups),
            xs_out.unsafe_offset(m * n_groups), xb_out.unsafe_offset(m * n_groups),
            n_groups, u7_inv_scale,
        )
        m += 4
    while m + 2 <= batch_m:
        _pack_x_i8_grouped[2, B](
            x_i16.unsafe_offset(m * in_k), x8_out.unsafe_offset(m * in_k), in_k, n_groups
        )
        _pack_u7_meta_chunk[2](
            x_scales.unsafe_offset(m * n_groups), x_sum.unsafe_offset(m * n_groups),
            xs_out.unsafe_offset(m * n_groups), xb_out.unsafe_offset(m * n_groups),
            n_groups, u7_inv_scale,
        )
        m += 2
    if m < batch_m:
        comptime if USE_M1_ALU:
            _pack_x_i16_m1_perm[BITS, B](x_i16.unsafe_offset(m * in_k), x16p_out, n_groups)
        else:
            _pack_x_i8_grouped[1, B](
                x_i16.unsafe_offset(m * in_k), x8_out.unsafe_offset(m * in_k), in_k, n_groups
            )
        _pack_u7_meta_chunk[1](
            x_scales.unsafe_offset(m * n_groups), x_sum.unsafe_offset(m * n_groups),
            xs_out.unsafe_offset(m * n_groups), xb_out.unsafe_offset(m * n_groups),
            n_groups, u7_inv_scale,
        )


def _pack_u7_inputs_dispatch[
    o_x: Origin, o_xs: Origin, o_xsum: Origin,
    m_x8: MutOrigin, m_x16: MutOrigin, m_xs: MutOrigin, m_xb: MutOrigin,
](
    x_i16: Pointer[Int16, o_x],
    x_scales: Pointer[Float32, o_xs],
    x_sum: Pointer[Int32, o_xsum],
    x8_out: Pointer[Int8, m_x8],
    x16p_out: Pointer[Int16, m_x16],
    xs_out: Pointer[Float32, m_xs],
    xb_out: Pointer[Float32, m_xb],
    batch_m: Int,
    in_k: Int,
    n_groups: Int,
    bits: Int,
    subspace_dim: Int,
    u7_inv_scale: Float32,
):
    """Dispatch runtime (bits, subspace_dim) to specialized U7 input packer."""
    if subspace_dim == 128:
        if bits == 2:
            _pack_u7_batched[2, 128](
                x_i16, x_scales, x_sum, x8_out, x16p_out, xs_out, xb_out,
                batch_m, in_k, n_groups, u7_inv_scale,
            )
            return
        if bits == 3:
            _pack_u7_batched[3, 128](
                x_i16, x_scales, x_sum, x8_out, x16p_out, xs_out, xb_out,
                batch_m, in_k, n_groups, u7_inv_scale,
            )
            return
        if bits == 4:
            _pack_u7_batched[4, 128](
                x_i16, x_scales, x_sum, x8_out, x16p_out, xs_out, xb_out,
                batch_m, in_k, n_groups, u7_inv_scale,
            )
            return
    elif subspace_dim == 64:
        if bits == 2:
            _pack_u7_batched[2, 64](
                x_i16, x_scales, x_sum, x8_out, x16p_out, xs_out, xb_out,
                batch_m, in_k, n_groups, u7_inv_scale,
            )
            return
        if bits == 3:
            _pack_u7_batched[3, 64](
                x_i16, x_scales, x_sum, x8_out, x16p_out, xs_out, xb_out,
                batch_m, in_k, n_groups, u7_inv_scale,
            )
            return
        if bits == 4:
            _pack_u7_batched[4, 64](
                x_i16, x_scales, x_sum, x8_out, x16p_out, xs_out, xb_out,
                batch_m, in_k, n_groups, u7_inv_scale,
            )
            return


@no_inline
def _gemv_u7_core[
    BITS: Int, B: Int, M_UNROLL: Int,
    o_w: Origin, o_ts: Origin, o_x8: Origin, o_x16: Origin, o_xs: Origin, o_xb: Origin,
    o_q2: Origin, o_p3: Origin, o_p4: Origin, m_y: MutOrigin,
](
    u7_bytes: Pointer[UInt8, o_w],
    tile_scales: Pointer[Float32, o_ts],
    x8_ptr: Pointer[Int8, o_x8],
    x16p_ptr: Pointer[Int16, o_x16],
    xs_ptr: Pointer[Float32, o_xs],
    xb_ptr: Pointer[Float32, o_xb],
    y_out: Pointer[Float32, m_y],
    quad2_lut: Pointer[UInt32, o_q2],
    pair3_lut: Pointer[UInt16, o_p3],
    pair4_lut: Pointer[UInt16, o_p4],
    out_n: Int,
    n_groups: Int,
    v_mult: SIMD[DType.uint32, 8],
    p_start: Int,
    p_end: Int,
):
    """Specialized register-only u7-LUT GEMV core with algebraic -63.75*X_sum bias hoisting."""
    comptime TILE_ROWS = 256 // B
    comptime N_CHUNKS = B // 32
    comptime TILE_BYTES = (8 * BITS + 1) * 4
    comptime ROW_BYTES = (B * BITS) // 8
    comptime CHUNK_BYTES = 4 * BITS
    comptime USE_M1_ALU = CompilationTarget.has_avx2() and M_UNROLL == 1 and (BITS == 3 or BITS == 4)
    comptime USE_VNNI512 = CompilationTarget.has_vnni() and CompilationTarget.has_avx512f() and not USE_M1_ALU

    var accs = stack_allocation[M_UNROLL * 8, Int32, alignment=64]()
    var accs16 = stack_allocation[M_UNROLL * 16 if USE_VNNI512 else 1, Int32, alignment=64]()
    var y_acc = stack_allocation[TILE_ROWS * M_UNROLL, Float32, alignment=64]()

    for p in range(p_start, p_end):
        comptime for rr in range(TILE_ROWS):
            y_acc.unsafe_store[width=M_UNROLL](rr * M_UNROLL, SIMD[DType.float32, M_UNROLL](0.0))

        for g in range(n_groups):
            if g + 2 < n_groups:
                var pf_tile = u7_bytes.unsafe_offset((p * n_groups + g + 2) * TILE_BYTES)
                _prefetch_read(pf_tile)

            var ts_v = SIMD[DType.float32, M_UNROLL](tile_scales.unsafe_load(p * n_groups + g))
            var comb_sc = ts_v * xs_ptr.unsafe_load[width=M_UNROLL](g * M_UNROLL)
            var bias_v = xb_ptr.unsafe_load[width=M_UNROLL](g * M_UNROLL)

            var tile_ptr = u7_bytes.unsafe_offset((p * n_groups + g) * TILE_BYTES)
            var x8_grp = x8_ptr.unsafe_offset(g * M_UNROLL * B)
            var x16p_grp = x16p_ptr.unsafe_offset(g * B)

            comptime for rr in range(TILE_ROWS):
                var row_ptr = tile_ptr.unsafe_offset(rr * ROW_BYTES)

                comptime if USE_VNNI512:
                    comptime for m in range(M_UNROLL):
                        accs16.unsafe_store[width=16](m * 16, SIMD[DType.int32, 16](0))
                    for ci in range(0, N_CHUNKS, 2):
                        var cp0 = row_ptr.unsafe_offset(ci * CHUNK_BYTES)
                        var cp1 = row_ptr.unsafe_offset((ci + 1) * CHUNK_BYTES)
                        var wb0: SIMD[DType.int8, 32]
                        var wb1: SIMD[DType.int8, 32]
                        comptime if BITS == 2:
                            wb0 = _u7_decode32_b2_quad(cp0, quad2_lut)
                            wb1 = _u7_decode32_b2_quad(cp1, quad2_lut)
                        elif BITS == 3:
                            wb0 = _u7_decode32_b3_pair(cp0, pair3_lut)
                            wb1 = _u7_decode32_b3_pair(cp1, pair3_lut)
                        else:
                            wb0 = _u7_decode32_b4_pair(cp0, pair4_lut)
                            wb1 = _u7_decode32_b4_pair(cp1, pair4_lut)
                        _u7_mac64_vnni512[M_UNROLL, B](wb0, wb1, x8_grp, ci * 32, accs16)
                    comptime for m in range(M_UNROLL):
                        var v16 = accs16.unsafe_load[width=16](m * 16)
                        accs.unsafe_store[width=8](
                            m * 8, v16.slice[8, offset=0]() + v16.slice[8, offset=8]()
                        )
                else:
                    comptime for m in range(M_UNROLL):
                        accs.unsafe_store[width=8](m * 8, SIMD[DType.int32, 8](0))
                    for ci in range(N_CHUNKS):
                        var cp = row_ptr.unsafe_offset(ci * CHUNK_BYTES)
                        comptime if USE_M1_ALU:
                            _u7_mac32_m1_alu_i16[BITS](cp, v_mult, x16p_grp, ci * 32, accs)
                        else:
                            var wb: SIMD[DType.int8, 32]
                            comptime if BITS == 2:
                                wb = _u7_decode32_b2_quad(cp, quad2_lut)
                            elif BITS == 3:
                                wb = _u7_decode32_b3_pair(cp, pair3_lut)
                            else:
                                wb = _u7_decode32_b4_pair(cp, pair4_lut)
                            _u7_mac32[M_UNROLL, B](wb, x8_grp, ci * 32, accs)

                var dots_f = SIMD[DType.float32, M_UNROLL](0.0)
                comptime if M_UNROLL == 8:
                    var d_lo = _hsum4_i32x8(
                        accs.unsafe_load[width=8](0),
                        accs.unsafe_load[width=8](8),
                        accs.unsafe_load[width=8](16),
                        accs.unsafe_load[width=8](24),
                    )
                    var d_hi = _hsum4_i32x8(
                        accs.unsafe_load[width=8](32),
                        accs.unsafe_load[width=8](40),
                        accs.unsafe_load[width=8](48),
                        accs.unsafe_load[width=8](56),
                    )
                    dots_f = d_lo.join(d_hi).cast[DType.float32]()._refine[DType.float32, M_UNROLL]()
                elif M_UNROLL == 4:
                    var d4 = _hsum4_i32x8(
                        accs.unsafe_load[width=8](0),
                        accs.unsafe_load[width=8](8),
                        accs.unsafe_load[width=8](16),
                        accs.unsafe_load[width=8](24),
                    )
                    dots_f = d4.cast[DType.float32]()._refine[DType.float32, M_UNROLL]()
                else:
                    comptime for m in range(M_UNROLL):
                        dots_f[m] = Float32(accs.unsafe_load[width=8](m * 8).reduce_add())

                var cur_y = y_acc.unsafe_load[width=M_UNROLL](rr * M_UNROLL)
                y_acc.unsafe_store[width=M_UNROLL](
                    rr * M_UNROLL, cur_y + (dots_f - bias_v) * comb_sc
                )

        var row_base = p * TILE_ROWS
        if row_base + TILE_ROWS <= out_n:
            comptime for m in range(M_UNROLL):
                var dst = y_out.unsafe_offset(m * out_n + row_base)
                comptime for rr in range(TILE_ROWS):
                    dst.unsafe_store(rr, y_acc.unsafe_load(rr * M_UNROLL + m))
        else:
            comptime for m in range(M_UNROLL):
                var dst = y_out.unsafe_offset(m * out_n)
                for rr in range(TILE_ROWS):
                    if row_base + rr < out_n:
                        dst.unsafe_store(row_base + rr, y_acc.unsafe_load(rr * M_UNROLL + m))


def _dispatch_u7_chunk[
    BITS: Int, B: Int,
    o_w: Origin, o_ts: Origin, o_x8: Origin, o_x16: Origin, o_xs: Origin, o_xb: Origin,
    o_q2: Origin, o_p3: Origin, o_p4: Origin, m_y: MutOrigin,
](
    u7_bytes: Pointer[UInt8, o_w],
    tile_scales: Pointer[Float32, o_ts],
    x8_ptr: Pointer[Int8, o_x8],
    x16p_ptr: Pointer[Int16, o_x16],
    xs_ptr: Pointer[Float32, o_xs],
    xb_ptr: Pointer[Float32, o_xb],
    y_out: Pointer[Float32, m_y],
    quad2_lut: Pointer[UInt32, o_q2],
    pair3_lut: Pointer[UInt16, o_p3],
    pair4_lut: Pointer[UInt16, o_p4],
    batch_m: Int,
    out_n: Int,
    in_k: Int,
    n_groups: Int,
    v_mult: SIMD[DType.uint32, 8],
    p_start: Int,
    p_end: Int,
):
    """Tile arbitrary batch_m into register-blocked M_UNROLL in {8, 4, 2, 1} passes."""
    var m = 0
    while m + 8 <= batch_m:
        _gemv_u7_core[BITS, B, 8](
            u7_bytes, tile_scales,
            x8_ptr.unsafe_offset(m * in_k),
            x16p_ptr,
            xs_ptr.unsafe_offset(m * n_groups),
            xb_ptr.unsafe_offset(m * n_groups),
            y_out.unsafe_offset(m * out_n),
            quad2_lut, pair3_lut, pair4_lut,
            out_n, n_groups, v_mult, p_start, p_end,
        )
        m += 8
    while m + 4 <= batch_m:
        _gemv_u7_core[BITS, B, 4](
            u7_bytes, tile_scales,
            x8_ptr.unsafe_offset(m * in_k),
            x16p_ptr,
            xs_ptr.unsafe_offset(m * n_groups),
            xb_ptr.unsafe_offset(m * n_groups),
            y_out.unsafe_offset(m * out_n),
            quad2_lut, pair3_lut, pair4_lut,
            out_n, n_groups, v_mult, p_start, p_end,
        )
        m += 4
    while m + 2 <= batch_m:
        _gemv_u7_core[BITS, B, 2](
            u7_bytes, tile_scales,
            x8_ptr.unsafe_offset(m * in_k),
            x16p_ptr,
            xs_ptr.unsafe_offset(m * n_groups),
            xb_ptr.unsafe_offset(m * n_groups),
            y_out.unsafe_offset(m * out_n),
            quad2_lut, pair3_lut, pair4_lut,
            out_n, n_groups, v_mult, p_start, p_end,
        )
        m += 2
    if m < batch_m:
        _gemv_u7_core[BITS, B, 1](
            u7_bytes, tile_scales,
            x8_ptr.unsafe_offset(m * in_k),
            x16p_ptr,
            xs_ptr.unsafe_offset(m * n_groups),
            xb_ptr.unsafe_offset(m * n_groups),
            y_out.unsafe_offset(m * out_n),
            quad2_lut, pair3_lut, pair4_lut,
            out_n, n_groups, v_mult, p_start, p_end,
        )


def _ih4_cpu_gemv_u7_prepacked[
    o_w: Origin, o_ts: Origin, o_x8: Origin, o_x16: Origin, o_xs: Origin, o_xb: Origin,
    o_q2: Origin, o_p3: Origin, o_p4: Origin, m_y: MutOrigin,
](
    packed_u7: Pointer[UInt8, o_w],
    tile_scales: Pointer[Float32, o_ts],
    x8_ptr: Pointer[Int8, o_x8],
    x16p_ptr: Pointer[Int16, o_x16],
    xs_ptr: Pointer[Float32, o_xs],
    xb_ptr: Pointer[Float32, o_xb],
    y_out: Pointer[Float32, m_y],
    quad2_lut: Pointer[UInt32, o_q2],
    pair3_lut: Pointer[UInt16, o_p3],
    pair4_lut: Pointer[UInt16, o_p4],
    batch_m: Int,
    out_n: Int,
    in_k: Int,
    bits: Int,
    a0: UInt16,
    a1: UInt16,
    subspace_dim: Int,
    p_start: Int,
    p_end: Int,
):
    """Execute one U7 GEMV block shard using pre-packed activations and metadata."""
    var n_groups = in_k // subspace_dim
    var v_mult = SIMD[DType.uint32, 8](ih4_pack_mult(a0, a1))

    if subspace_dim == 128:
        if bits == 2:
            _dispatch_u7_chunk[2, 128](
                packed_u7, tile_scales, x8_ptr, x16p_ptr, xs_ptr, xb_ptr, y_out,
                quad2_lut, pair3_lut, pair4_lut,
                batch_m, out_n, in_k, n_groups, v_mult, p_start, p_end,
            )
            return
        if bits == 3:
            _dispatch_u7_chunk[3, 128](
                packed_u7, tile_scales, x8_ptr, x16p_ptr, xs_ptr, xb_ptr, y_out,
                quad2_lut, pair3_lut, pair4_lut,
                batch_m, out_n, in_k, n_groups, v_mult, p_start, p_end,
            )
            return
        if bits == 4:
            _dispatch_u7_chunk[4, 128](
                packed_u7, tile_scales, x8_ptr, x16p_ptr, xs_ptr, xb_ptr, y_out,
                quad2_lut, pair3_lut, pair4_lut,
                batch_m, out_n, in_k, n_groups, v_mult, p_start, p_end,
            )
            return
    elif subspace_dim == 64:
        if bits == 2:
            _dispatch_u7_chunk[2, 64](
                packed_u7, tile_scales, x8_ptr, x16p_ptr, xs_ptr, xb_ptr, y_out,
                quad2_lut, pair3_lut, pair4_lut,
                batch_m, out_n, in_k, n_groups, v_mult, p_start, p_end,
            )
            return
        if bits == 3:
            _dispatch_u7_chunk[3, 64](
                packed_u7, tile_scales, x8_ptr, x16p_ptr, xs_ptr, xb_ptr, y_out,
                quad2_lut, pair3_lut, pair4_lut,
                batch_m, out_n, in_k, n_groups, v_mult, p_start, p_end,
            )
            return
        if bits == 4:
            _dispatch_u7_chunk[4, 64](
                packed_u7, tile_scales, x8_ptr, x16p_ptr, xs_ptr, xb_ptr, y_out,
                quad2_lut, pair3_lut, pair4_lut,
                batch_m, out_n, in_k, n_groups, v_mult, p_start, p_end,
            )
            return


def ih4_cpu_gemv_u7_preq[
    o_w: Origin, o_ts: Origin, o_x: Origin, o_xs: Origin, o_xsum: Origin,
    o_q2: Origin, o_p3: Origin, o_p4: Origin, m_y: MutOrigin,
](
    packed_u7: Pointer[UInt8, o_w],
    tile_scales: Pointer[Float32, o_ts],
    x_i16: Pointer[Int16, o_x],
    x_scales: Pointer[Float32, o_xs],
    x_sum: Pointer[Int32, o_xsum],
    y_out: Pointer[Float32, m_y],
    quad2_lut: Pointer[UInt32, o_q2],
    pair3_lut: Pointer[UInt16, o_p3],
    pair4_lut: Pointer[UInt16, o_p4],
    batch_m: Int,
    out_n: Int,
    in_k: Int,
    bits: Int,
    trellis_depth: Int,
    a0: UInt16 = IH4_DP4A_A0,
    a1: UInt16 = IH4_DP4A_A1,
    inv_scale: Float32 = IH4_DP4A_INV_SCALE,
    subspace_dim: Int = 128,
    block_start: Int = 0,
    block_end: Int = -1,
):
    """Multi-token u7-LUT IH4 GEMV on row-major pre-shifted weights and pre-quantized x_i16."""
    var tile_rows = 256 // subspace_dim
    var n_groups = in_k // subspace_dim
    var n_blocks = (out_n + tile_rows - 1) // tile_rows

    var p_start = block_start if block_start > 0 else 0
    var p_end = n_blocks if (block_end < 0 or block_end > n_blocks) else block_end
    if p_start >= p_end or batch_m <= 0 or trellis_depth != 10:
        return

    var u7_inv_scale = IH4_U7_SCALE_MUL * inv_scale
    comptime STACK_X16_CAP = 32768
    comptime STACK_X8_CAP = 131072
    comptime STACK_META_CAP = 2048

    var x8_stack = stack_allocation[STACK_X8_CAP + 128, Int8, alignment=64]()
    var x8_heap = List[Int8]()
    var x8_addr = Int(x8_stack)
    var x16p_stack = stack_allocation[STACK_X16_CAP + 64, Int16, alignment=64]()
    var x16p_heap = List[Int16]()
    var x16p_addr = Int(x16p_stack)
    var xs_stack = stack_allocation[STACK_META_CAP + 32, Float32, alignment=64]()
    var xb_stack = stack_allocation[STACK_META_CAP + 32, Float32, alignment=64]()
    var xs_heap = List[Float32]()
    var xb_heap = List[Float32]()
    var xs_addr = Int(xs_stack)
    var xb_addr = Int(xb_stack)

    var use_m1_alu = CompilationTarget.has_avx2() and (bits == 3 or bits == 4) and ((batch_m & 1) != 0)
    var need_x16 = in_k if use_m1_alu else 0
    var need_x8 = (batch_m - (1 if use_m1_alu else 0)) * in_k
    var need_meta = batch_m * n_groups

    if need_x16 > STACK_X16_CAP:
        x16p_heap = List[Int16](length=need_x16, fill=Int16(0))
        x16p_addr = Int(x16p_heap.unsafe_ptr())
    if need_x8 > STACK_X8_CAP:
        x8_heap = List[Int8](length=need_x8, fill=Int8(0))
        x8_addr = Int(x8_heap.unsafe_ptr())
    if need_meta > STACK_META_CAP:
        xs_heap = List[Float32](length=need_meta, fill=Float32(0.0))
        xb_heap = List[Float32](length=need_meta, fill=Float32(0.0))
        xs_addr = Int(xs_heap.unsafe_ptr())
        xb_addr = Int(xb_heap.unsafe_ptr())

    _pack_u7_inputs_dispatch(
        x_i16, x_scales, x_sum,
        Pointer[Int8, MutAnyOrigin](unsafe_from_address=x8_addr),
        Pointer[Int16, MutAnyOrigin](unsafe_from_address=x16p_addr),
        Pointer[Float32, MutAnyOrigin](unsafe_from_address=xs_addr),
        Pointer[Float32, MutAnyOrigin](unsafe_from_address=xb_addr),
        batch_m, in_k, n_groups, bits, subspace_dim, u7_inv_scale,
    )

    _ih4_cpu_gemv_u7_prepacked(
        packed_u7, tile_scales,
        Pointer[Int8, ImmutAnyOrigin](unsafe_from_address=x8_addr),
        Pointer[Int16, ImmutAnyOrigin](unsafe_from_address=x16p_addr),
        Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=xs_addr),
        Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=xb_addr),
        y_out, quad2_lut, pair3_lut, pair4_lut,
        batch_m, out_n, in_k, bits, a0, a1, subspace_dim, p_start, p_end,
    )


@fieldwise_init
struct _U7PoolTask(ParallelRangeTask):
    var packed_u7_addr: Int
    var tile_scales_addr: Int
    var x8_addr: Int
    var x16p_addr: Int
    var xs_addr: Int
    var xb_addr: Int
    var y_out_addr: Int
    var quad2_lut_addr: Int
    var pair3_lut_addr: Int
    var pair4_lut_addr: Int
    var batch_m: Int
    var out_n: Int
    var in_k: Int
    var bits: Int
    var a0: UInt16
    var a1: UInt16
    var subspace_dim: Int

    def run(self, start: Int, end: Int):
        _ih4_cpu_gemv_u7_prepacked(
            Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=self.packed_u7_addr),
            Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.tile_scales_addr),
            Pointer[Int8, ImmutAnyOrigin](unsafe_from_address=self.x8_addr),
            Pointer[Int16, ImmutAnyOrigin](unsafe_from_address=self.x16p_addr),
            Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.xs_addr),
            Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.xb_addr),
            Pointer[Float32, MutAnyOrigin](unsafe_from_address=self.y_out_addr),
            Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=self.quad2_lut_addr),
            Pointer[UInt16, ImmutAnyOrigin](unsafe_from_address=self.pair3_lut_addr),
            Pointer[UInt16, ImmutAnyOrigin](unsafe_from_address=self.pair4_lut_addr),
            self.batch_m,
            self.out_n,
            self.in_k,
            self.bits,
            self.a0,
            self.a1,
            self.subspace_dim,
            start,
            end,
        )


def ih4_cpu_gemv_u7_pool[
    o_w: Origin, o_ts: Origin, o_x: Origin, o_xs: Origin, o_xsum: Origin,
    o_q2: Origin, o_p3: Origin, o_p4: Origin, m_y: MutOrigin,
](
    packed_u7: Pointer[UInt8, o_w],
    tile_scales: Pointer[Float32, o_ts],
    x_i16: Pointer[Int16, o_x],
    x_scales: Pointer[Float32, o_xs],
    x_sum: Pointer[Int32, o_xsum],
    y_out: Pointer[Float32, m_y],
    quad2_lut: Pointer[UInt32, o_q2],
    pair3_lut: Pointer[UInt16, o_p3],
    pair4_lut: Pointer[UInt16, o_p4],
    batch_m: Int,
    out_n: Int,
    in_k: Int,
    bits: Int,
    trellis_depth: Int,
    mut pool: CpuThreadPool,
    a0: UInt16 = IH4_DP4A_A0,
    a1: UInt16 = IH4_DP4A_A1,
    inv_scale: Float32 = IH4_DP4A_INV_SCALE,
    subspace_dim: Int = 128,
    num_threads: Int = 0,
):
    """Multi-threaded u7-LUT IH4 GEMV sharding output tile-blocks across CpuThreadPool."""
    if batch_m <= 0 or out_n <= 0 or in_k <= 0 or trellis_depth != 10:
        return
    var tile_rows = 256 // subspace_dim
    var n_blocks = (out_n + tile_rows - 1) // tile_rows
    if n_blocks <= 1 or pool.num_threads <= 1 or num_threads == 1:
        ih4_cpu_gemv_u7_preq(
            packed_u7, tile_scales, x_i16, x_scales, x_sum, y_out,
            quad2_lut, pair3_lut, pair4_lut,
            batch_m, out_n, in_k, bits, trellis_depth, a0, a1, inv_scale, subspace_dim, 0, n_blocks,
        )
        return

    var n_groups = in_k // subspace_dim
    var u7_inv_scale = IH4_U7_SCALE_MUL * inv_scale
    comptime STACK_X16_CAP = 32768
    comptime STACK_X8_CAP = 131072
    comptime STACK_META_CAP = 2048

    var x8_stack = stack_allocation[STACK_X8_CAP + 128, Int8, alignment=64]()
    var x8_heap = List[Int8]()
    var x8_addr = Int(x8_stack)
    var x16p_stack = stack_allocation[STACK_X16_CAP + 64, Int16, alignment=64]()
    var x16p_heap = List[Int16]()
    var x16p_addr = Int(x16p_stack)
    var xs_stack = stack_allocation[STACK_META_CAP + 32, Float32, alignment=64]()
    var xb_stack = stack_allocation[STACK_META_CAP + 32, Float32, alignment=64]()
    var xs_heap = List[Float32]()
    var xb_heap = List[Float32]()
    var xs_addr = Int(xs_stack)
    var xb_addr = Int(xb_stack)

    var use_m1_alu = CompilationTarget.has_avx2() and (bits == 3 or bits == 4) and ((batch_m & 1) != 0)
    var need_x16 = in_k if use_m1_alu else 0
    var need_x8 = (batch_m - (1 if use_m1_alu else 0)) * in_k
    var need_meta = batch_m * n_groups

    if need_x16 > STACK_X16_CAP:
        x16p_heap = List[Int16](length=need_x16, fill=Int16(0))
        x16p_addr = Int(x16p_heap.unsafe_ptr())
    if need_x8 > STACK_X8_CAP:
        x8_heap = List[Int8](length=need_x8, fill=Int8(0))
        x8_addr = Int(x8_heap.unsafe_ptr())
    if need_meta > STACK_META_CAP:
        xs_heap = List[Float32](length=need_meta, fill=Float32(0.0))
        xb_heap = List[Float32](length=need_meta, fill=Float32(0.0))
        xs_addr = Int(xs_heap.unsafe_ptr())
        xb_addr = Int(xb_heap.unsafe_ptr())

    _pack_u7_inputs_dispatch(
        x_i16, x_scales, x_sum,
        Pointer[Int8, MutAnyOrigin](unsafe_from_address=x8_addr),
        Pointer[Int16, MutAnyOrigin](unsafe_from_address=x16p_addr),
        Pointer[Float32, MutAnyOrigin](unsafe_from_address=xs_addr),
        Pointer[Float32, MutAnyOrigin](unsafe_from_address=xb_addr),
        batch_m, in_k, n_groups, bits, subspace_dim, u7_inv_scale,
    )

    var task = _U7PoolTask(
        Int(packed_u7),
        Int(tile_scales),
        x8_addr,
        x16p_addr,
        xs_addr,
        xb_addr,
        Int(y_out),
        Int(quad2_lut),
        Int(pair3_lut),
        Int(pair4_lut),
        batch_m,
        out_n,
        in_k,
        bits,
        a0,
        a1,
        subspace_dim,
    )
    pool.dispatch_ranges(n_blocks, task, max_threads=num_threads, min_items=4)


# Native CPTC-TQIR CPU SIMD Kernel (64B LUT pinned in ZMM0 / 4x NEON regs)

@always_inline
def _cptc_lut64_lookup_64(
    tbl64: SIMD[DType.int8, 64],
    idx64: SIMD[DType.int8, 64],
) -> SIMD[DType.int8, 64]:
    """Decode 64 CPTC table entries from a 64-byte register-pinned LUT.

    - AVX-512 VBMI: single vpermb (llvm.x86.avx512.permvar.qi.512) with LUT pinned in ZMM0.
    - ARM64 NEON: 4x tbl4 (llvm.aarch64.neon.tbl4.v16i8) with LUT pinned in 4 NEON registers.
    - Fallback: portable 64-lane table gather.
    """
    comptime if _HAS_AVX512_VBMI:
        return llvm_intrinsic["llvm.x86.avx512.permvar.qi.512", SIMD[DType.int8, 64]](tbl64, idx64)
    elif _HAS_NEON:
        var t0 = tbl64.slice[16, offset=0]()
        var t1 = tbl64.slice[16, offset=16]()
        var t2 = tbl64.slice[16, offset=32]()
        var t3 = tbl64.slice[16, offset=48]()
        var r0 = llvm_intrinsic["llvm.aarch64.neon.tbl4.v16i8", SIMD[DType.int8, 16]](
            t0, t1, t2, t3, idx64.slice[16, offset=0]()
        )
        var r1 = llvm_intrinsic["llvm.aarch64.neon.tbl4.v16i8", SIMD[DType.int8, 16]](
            t0, t1, t2, t3, idx64.slice[16, offset=16]()
        )
        var r2 = llvm_intrinsic["llvm.aarch64.neon.tbl4.v16i8", SIMD[DType.int8, 16]](
            t0, t1, t2, t3, idx64.slice[16, offset=32]()
        )
        var r3 = llvm_intrinsic["llvm.aarch64.neon.tbl4.v16i8", SIMD[DType.int8, 16]](
            t0, t1, t2, t3, idx64.slice[16, offset=48]()
        )
        return r0.join(r1).join(r2.join(r3))
    else:
        var out = SIMD[DType.int8, 64](0)
        comptime for i in range(64):
            out[i] = tbl64[Int(idx64[i]) & 63]
        return out


@always_inline
def _cptc_dot64_i8_i8(
    w_i8: SIMD[DType.int8, 64],
    x_i8: SIMD[DType.int8, 64],
) -> Int32:
    """Exact 64-lane int8 x int8 -> int32 dot product for symmetric [-127, 127] inputs.

    - AVX-512 VNNI: sign-fold into non-negative u7 weight magnitude + vpdpbusd.512.
    - ARM64 NEON+dotprod: 4x signed sdot.v4i32.v16i8.
    - AVX2: sign-fold into non-negative u7 + 2x (pmadd.ub.sw + pmadd.wd), non-saturating.
    - Fallback: portable int32 SIMD multiply-add.
    """
    comptime if _HAS_AVX512_VNNI:
        comptime ZERO16 = SIMD[DType.int32, 16](0)
        comptime ZERO64 = SIMD[DType.int8, 64](0)
        var w_neg = w_i8.lt(ZERO64)
        var w_mag = w_neg.select(-w_i8, w_i8)
        var x_eff = w_neg.select(-x_i8, x_i8)
        return llvm_intrinsic["llvm.x86.avx512.vpdpbusd.512", SIMD[DType.int32, 16]](
            ZERO16, w_mag, x_eff
        ).reduce_add()
    elif _HAS_NEON_DOTPROD:
        comptime ZERO4 = SIMD[DType.int32, 4](0)
        var acc = llvm_intrinsic["llvm.aarch64.neon.sdot.v4i32.v16i8", SIMD[DType.int32, 4]](
            ZERO4, w_i8.slice[16, offset=0](), x_i8.slice[16, offset=0]()
        )
        acc = llvm_intrinsic["llvm.aarch64.neon.sdot.v4i32.v16i8", SIMD[DType.int32, 4]](
            acc, w_i8.slice[16, offset=16](), x_i8.slice[16, offset=16]()
        )
        acc = llvm_intrinsic["llvm.aarch64.neon.sdot.v4i32.v16i8", SIMD[DType.int32, 4]](
            acc, w_i8.slice[16, offset=32](), x_i8.slice[16, offset=32]()
        )
        acc = llvm_intrinsic["llvm.aarch64.neon.sdot.v4i32.v16i8", SIMD[DType.int32, 4]](
            acc, w_i8.slice[16, offset=48](), x_i8.slice[16, offset=48]()
        )
        return acc.reduce_add()
    elif CompilationTarget.has_avx2():
        comptime ZERO64 = SIMD[DType.int8, 64](0)
        comptime ONES_I16 = SIMD[DType.int16, 16](1)
        var w_neg = w_i8.lt(ZERO64)
        var w_mag = w_neg.select(-w_i8, w_i8)
        var x_eff = w_neg.select(-x_i8, x_i8)
        var p0 = llvm_intrinsic["llvm.x86.avx2.pmadd.ub.sw", SIMD[DType.int16, 16]](
            w_mag.slice[32, offset=0](), x_eff.slice[32, offset=0]()
        )
        var p1 = llvm_intrinsic["llvm.x86.avx2.pmadd.ub.sw", SIMD[DType.int16, 16]](
            w_mag.slice[32, offset=32](), x_eff.slice[32, offset=32]()
        )
        var d0 = llvm_intrinsic["llvm.x86.avx2.pmadd.wd", SIMD[DType.int32, 8]](p0, ONES_I16)
        var d1 = llvm_intrinsic["llvm.x86.avx2.pmadd.wd", SIMD[DType.int32, 8]](p1, ONES_I16)
        return (d0 + d1).reduce_add()
    else:
        return (w_i8.cast[DType.int32]() * x_i8.cast[DType.int32]()).reduce_add()


@always_inline
def _cptc_pull_q8[BITS: Int, o_p: Origin](
    packed: Pointer[UInt8, o_p],
    total_bytes: Int,
    need_bits: Int,
    v_mask8: SIMD[DType.uint16, 8],
    mut bitbuf: UInt64,
    mut avail: Int,
    mut byte_pos: Int,
) -> SIMD[DType.uint16, 8]:
    """Pull 8 consecutive trellis states from the tail-biting bitstream."""
    comptime SHIFTS_LO = SIMD[DType.uint64, 4](
        UInt64(0), UInt64(BITS), UInt64(2 * BITS), UInt64(3 * BITS)
    )
    comptime SHIFTS_HI = SIMD[DType.uint64, 4](
        UInt64(4 * BITS), UInt64(5 * BITS), UInt64(6 * BITS), UInt64(7 * BITS)
    )
    comptime STEP_BITS = 8 * BITS

    if avail <= 32 and byte_pos + 4 <= total_bytes:
        var w32 = UInt64(bitcast[DType.uint32, 1](packed.unsafe_load[width=4](byte_pos)))
        bitbuf |= w32 << UInt64(avail)
        avail += 32
        byte_pos += 4
    while avail < need_bits and byte_pos < total_bytes:
        bitbuf |= UInt64(packed.unsafe_load(byte_pos)) << UInt64(avail)
        avail += 8
        byte_pos += 1

    var lo4 = (SIMD[DType.uint64, 4](bitbuf) >> SHIFTS_LO).cast[DType.uint16]()
    var hi4 = (SIMD[DType.uint64, 4](bitbuf) >> SHIFTS_HI).cast[DType.uint16]()
    bitbuf >>= UInt64(STEP_BITS)
    avail -= STEP_BITS
    return lo4.join(hi4) & v_mask8


@always_inline
def _cptc_decode64_step[BITS: Int, o_p: Origin](
    packed: Pointer[UInt8, o_p],
    total_bytes: Int,
    need_bits: Int,
    v_mask8: SIMD[DType.uint16, 8],
    v_a0_16: SIMD[DType.uint16, 16],
    v_a1_16: SIMD[DType.uint16, 16],
    tbl64: SIMD[DType.int8, 64],
    mut bitbuf: UInt64,
    mut avail: Int,
    mut byte_pos: Int,
) -> SIMD[DType.int8, 64]:
    """Decode 64 CPTC weights into a single 64-byte SIMD register using register-pinned LUT."""
    comptime V_HALF16 = SIMD[DType.uint16, 16](CPTC_HALF_LEN)
    comptime V_LAST16 = SIMD[DType.uint16, 16](CPTC_FULL_LEN - 1)

    var vq0 = _cptc_pull_q8[BITS](packed, total_bytes, need_bits, v_mask8, bitbuf, avail, byte_pos).join(
        _cptc_pull_q8[BITS](packed, total_bytes, need_bits, v_mask8, bitbuf, avail, byte_pos)
    )
    var vq1 = _cptc_pull_q8[BITS](packed, total_bytes, need_bits, v_mask8, bitbuf, avail, byte_pos).join(
        _cptc_pull_q8[BITS](packed, total_bytes, need_bits, v_mask8, bitbuf, avail, byte_pos)
    )
    var vq2 = _cptc_pull_q8[BITS](packed, total_bytes, need_bits, v_mask8, bitbuf, avail, byte_pos).join(
        _cptc_pull_q8[BITS](packed, total_bytes, need_bits, v_mask8, bitbuf, avail, byte_pos)
    )
    var vq3 = _cptc_pull_q8[BITS](packed, total_bytes, need_bits, v_mask8, bitbuf, avail, byte_pos).join(
        _cptc_pull_q8[BITS](packed, total_bytes, need_bits, v_mask8, bitbuf, avail, byte_pos)
    )

    var idx0 = ((v_a0_16 * vq0) >> 10) + ((v_a1_16 * vq0) >> 10)
    var neg0 = idx0.ge(V_HALF16)
    var li0 = neg0.select(V_LAST16 - idx0, idx0).cast[DType.int8]()

    var idx1 = ((v_a0_16 * vq1) >> 10) + ((v_a1_16 * vq1) >> 10)
    var neg1 = idx1.ge(V_HALF16)
    var li1 = neg1.select(V_LAST16 - idx1, idx1).cast[DType.int8]()

    var idx2 = ((v_a0_16 * vq2) >> 10) + ((v_a1_16 * vq2) >> 10)
    var neg2 = idx2.ge(V_HALF16)
    var li2 = neg2.select(V_LAST16 - idx2, idx2).cast[DType.int8]()

    var idx3 = ((v_a0_16 * vq3) >> 10) + ((v_a1_16 * vq3) >> 10)
    var neg3 = idx3.ge(V_HALF16)
    var li3 = neg3.select(V_LAST16 - idx3, idx3).cast[DType.int8]()

    var li64 = li0.join(li1).join(li2.join(li3))
    var neg64 = neg0.join(neg1).join(neg2.join(neg3))
    var vals64 = _cptc_lut64_lookup_64(tbl64, li64)
    return neg64.select(-vals64, vals64)


def _cptc_decode_tile_i8_simd_k[BITS: Int, o_p: Origin, o_l: Origin, m_out: MutOrigin](
    packed: Pointer[UInt8, o_p],
    lut_i8: Pointer[Int8, o_l],
    out_buf: Pointer[Int8, m_out],
    tile_len: Int,
    trellis_depth: Int,
    a0: UInt16,
    a1: UInt16,
):
    var m_bits = trellis_depth - BITS
    var total_bits = tile_len * BITS
    var total_bytes = (total_bits + 7) >> 3
    var q_mask = UInt16((1 << trellis_depth) - 1)
    var v_mask8 = SIMD[DType.uint16, 8](q_mask)
    var v_a0_16 = SIMD[DType.uint16, 16](a0)
    var v_a1_16 = SIMD[DType.uint16, 16](a1)
    var tbl64 = lut_i8.unsafe_load[width=64](0)
    var need_bits = m_bits + 8 * BITS

    var state = read_bits_le(packed, total_bits - m_bits, m_bits) if m_bits > 0 else 0
    var bitbuf = UInt64(state)
    var avail = m_bits
    var byte_pos = 0

    var t = 0
    while t + 64 <= tile_len:
        var w64 = _cptc_decode64_step[BITS](
            packed, total_bytes, need_bits, v_mask8, v_a0_16, v_a1_16, tbl64,
            bitbuf, avail, byte_pos,
        )
        out_buf.unsafe_store[width=64](t, w64)
        t += 64

    while t < tile_len:
        while avail < trellis_depth and byte_pos < total_bytes:
            bitbuf |= UInt64(packed.unsafe_load(byte_pos)) << UInt64(avail)
            avail += 8
            byte_pos += 1
        var q = UInt16(bitbuf) & q_mask
        out_buf.unsafe_store(t, cptc_decode_i8(q, a0, a1, lut_i8))
        bitbuf >>= UInt64(BITS)
        avail -= BITS
        t += 1


def cptc_tqir_decode_tile_i8_simd[o_p: Origin, o_l: Origin, m_out: MutOrigin](
    packed: Pointer[UInt8, o_p],
    lut_i8: Pointer[Int8, o_l],
    out_buf: Pointer[Int8, m_out],
    tile_len: Int,
    bits: Int,
    trellis_depth: Int,
    a0: UInt16,
    a1: UInt16,
):
    """Native CPU SIMD CPTC-TQIR tile decoder pinning the 64B LUT in ZMM0 / 4x NEON regs."""
    var m_bits = trellis_depth - bits
    if bits == 2 and m_bits + 16 <= 64:
        _cptc_decode_tile_i8_simd_k[2](packed, lut_i8, out_buf, tile_len, trellis_depth, a0, a1)
        return
    if bits == 3 and m_bits + 24 <= 64:
        _cptc_decode_tile_i8_simd_k[3](packed, lut_i8, out_buf, tile_len, trellis_depth, a0, a1)
        return
    if bits == 4 and m_bits + 32 <= 64:
        _cptc_decode_tile_i8_simd_k[4](packed, lut_i8, out_buf, tile_len, trellis_depth, a0, a1)
        return

    var total_bits = tile_len * bits
    var total_bytes = (total_bits + 7) >> 3
    var q_mask = UInt16((1 << trellis_depth) - 1)
    var state = read_bits_le(packed, total_bits - m_bits, m_bits) if m_bits > 0 else 0
    var bitbuf = UInt64(state)
    var avail = m_bits
    var byte_pos = 0
    for t in range(tile_len):
        if avail <= 32 and byte_pos + 4 <= total_bytes:
            var w32 = UInt64(bitcast[DType.uint32, 1](packed.unsafe_load[width=4](byte_pos)))
            bitbuf |= w32 << UInt64(avail)
            avail += 32
            byte_pos += 4
        while avail < trellis_depth and byte_pos < total_bytes:
            bitbuf |= UInt64(packed.unsafe_load(byte_pos)) << UInt64(avail)
            avail += 8
            byte_pos += 1
        var q = UInt16(bitbuf) & q_mask
        out_buf.unsafe_store(t, cptc_decode_i8(q, a0, a1, lut_i8))
        bitbuf >>= UInt64(bits)
        avail -= bits


def _cptc_tqir_gemv_simd_k[
    BITS: Int,
    o_x: Origin,
    o_xs: Origin,
    o_w: Origin,
    o_ts: Origin,
    o_l: Origin,
    m_y: MutOrigin,
](
    x_i8: Pointer[Int8, o_x],
    x_scales: Pointer[Float32, o_xs],
    packed_w: Pointer[UInt8, o_w],
    tile_scales: Pointer[Float32, o_ts],
    lut_i8: Pointer[Int8, o_l],
    lut_i8_scale: Float32,
    y_out: Pointer[Float32, m_y],
    batch_m: Int,
    out_n: Int,
    in_k: Int,
    trellis_depth: Int,
    a0: UInt16,
    a1: UInt16,
    subspace_dim: Int,
):
    var m_bits = trellis_depth - BITS
    var total_bits = 256 * BITS
    var bytes_per_tile = total_bits >> 3
    var q_mask = UInt16((1 << trellis_depth) - 1)
    var v_mask8 = SIMD[DType.uint16, 8](q_mask)
    var v_a0_16 = SIMD[DType.uint16, 16](a0)
    var v_a1_16 = SIMD[DType.uint16, 16](a1)
    var tbl64 = lut_i8.unsafe_load[width=64](0)
    var need_bits = m_bits + 8 * BITS

    var tile_rows = 256 // subspace_dim
    var n_groups = in_k // subspace_dim
    var n_blocks = (out_n + tile_rows - 1) // tile_rows

    for p in range(n_blocks):
        var row_base = p * tile_rows
        var valid_rows = out_n - row_base
        if valid_rows > tile_rows:
            valid_rows = tile_rows

        for g in range(n_groups):
            var tile_idx = p * n_groups + g
            var w_scale = tile_scales.unsafe_load(tile_idx) * lut_i8_scale
            var src = packed_w.unsafe_offset(tile_idx * bytes_per_tile)
            var state = read_bits_le(src, total_bits - m_bits, m_bits) if m_bits > 0 else 0
            var bitbuf = UInt64(state)
            var avail = m_bits
            var byte_pos = 0
            var col_off = g * subspace_dim

            if subspace_dim == 128:
                var w0a = _cptc_decode64_step[BITS](
                    src, bytes_per_tile, need_bits, v_mask8, v_a0_16, v_a1_16, tbl64,
                    bitbuf, avail, byte_pos,
                )
                var w0b = _cptc_decode64_step[BITS](
                    src, bytes_per_tile, need_bits, v_mask8, v_a0_16, v_a1_16, tbl64,
                    bitbuf, avail, byte_pos,
                )
                if valid_rows == 2:
                    var w1a = _cptc_decode64_step[BITS](
                        src, bytes_per_tile, need_bits, v_mask8, v_a0_16, v_a1_16, tbl64,
                        bitbuf, avail, byte_pos,
                    )
                    var w1b = _cptc_decode64_step[BITS](
                        src, bytes_per_tile, need_bits, v_mask8, v_a0_16, v_a1_16, tbl64,
                        bitbuf, avail, byte_pos,
                    )
                    for m in range(batch_m):
                        var xm = x_i8.unsafe_offset(m * in_k + col_off)
                        var xa = xm.unsafe_load[width=64](0)
                        var xb = xm.unsafe_load[width=64](64)
                        var d0 = _cptc_dot64_i8_i8(w0a, xa) + _cptc_dot64_i8_i8(w0b, xb)
                        var d1 = _cptc_dot64_i8_i8(w1a, xa) + _cptc_dot64_i8_i8(w1b, xb)
                        var comb = w_scale * x_scales.unsafe_load(m)
                        var base_y = m * out_n + row_base
                        y_out.unsafe_store(base_y, y_out.unsafe_load(base_y) + Float32(d0) * comb)
                        y_out.unsafe_store(
                            base_y + 1, y_out.unsafe_load(base_y + 1) + Float32(d1) * comb
                        )
                else:
                    for m in range(batch_m):
                        var xm = x_i8.unsafe_offset(m * in_k + col_off)
                        var xa = xm.unsafe_load[width=64](0)
                        var xb = xm.unsafe_load[width=64](64)
                        var d0 = _cptc_dot64_i8_i8(w0a, xa) + _cptc_dot64_i8_i8(w0b, xb)
                        var comb = w_scale * x_scales.unsafe_load(m)
                        var base_y = m * out_n + row_base
                        y_out.unsafe_store(base_y, y_out.unsafe_load(base_y) + Float32(d0) * comb)
            else:
                for rr in range(valid_rows):
                    var w64 = _cptc_decode64_step[BITS](
                        src, bytes_per_tile, need_bits, v_mask8, v_a0_16, v_a1_16, tbl64,
                        bitbuf, avail, byte_pos,
                    )
                    for m in range(batch_m):
                        var xa = x_i8.unsafe_load[width=64](m * in_k + col_off)
                        var d = _cptc_dot64_i8_i8(w64, xa)
                        var comb = w_scale * x_scales.unsafe_load(m)
                        var y_idx = m * out_n + row_base + rr
                        y_out.unsafe_store(y_idx, y_out.unsafe_load(y_idx) + Float32(d) * comb)


def cptc_tqir_gemv_simd[
    o_x: Origin,
    o_xs: Origin,
    o_w: Origin,
    o_ts: Origin,
    o_l: Origin,
    m_y: MutOrigin,
](
    x_i8: Pointer[Int8, o_x],
    x_scales: Pointer[Float32, o_xs],
    packed_w: Pointer[UInt8, o_w],
    tile_scales: Pointer[Float32, o_ts],
    lut_i8: Pointer[Int8, o_l],
    lut_i8_scale: Float32,
    y_out: Pointer[Float32, m_y],
    batch_m: Int,
    out_n: Int,
    in_k: Int,
    bits: Int,
    trellis_depth: Int,
    a0: UInt16,
    a1: UInt16,
    subspace_dim: Int = 128,
):
    """Native CPU SIMD CPTC-TQIR GEMV: Y[m, n] = sum_k (W_i8[n, k] * x_i8[m, k]) * scales.

    Pins the 64-byte CPTC LUT in ZMM0 (AVX-512 VBMI+VNNI) or 4 NEON registers (ARM64 tbl4+sdot)
    with exact AVX2 and portable fallback.
    """
    if batch_m <= 0 or out_n <= 0 or in_k <= 0:
        return

    var total_y = batch_m * out_n
    var zi = 0
    while zi + 8 <= total_y:
        y_out.unsafe_store[width=8](zi, SIMD[DType.float32, 8](0.0))
        zi += 8
    while zi < total_y:
        y_out.unsafe_store(zi, Float32(0.0))
        zi += 1

    var m_bits = trellis_depth - bits
    if (subspace_dim == 128 or subspace_dim == 64) and (in_k % subspace_dim == 0):
        if bits == 2 and m_bits + 16 <= 64:
            _cptc_tqir_gemv_simd_k[2](
                x_i8, x_scales, packed_w, tile_scales, lut_i8, lut_i8_scale, y_out,
                batch_m, out_n, in_k, trellis_depth, a0, a1, subspace_dim,
            )
            return
        if bits == 3 and m_bits + 24 <= 64:
            _cptc_tqir_gemv_simd_k[3](
                x_i8, x_scales, packed_w, tile_scales, lut_i8, lut_i8_scale, y_out,
                batch_m, out_n, in_k, trellis_depth, a0, a1, subspace_dim,
            )
            return
        if bits == 4 and m_bits + 32 <= 64:
            _cptc_tqir_gemv_simd_k[4](
                x_i8, x_scales, packed_w, tile_scales, lut_i8, lut_i8_scale, y_out,
                batch_m, out_n, in_k, trellis_depth, a0, a1, subspace_dim,
            )
            return

    var tile_rows = 256 // subspace_dim
    var n_groups = in_k // subspace_dim
    var n_blocks = (out_n + tile_rows - 1) // tile_rows
    var bytes_per_tile = (256 * bits) >> 3
    var tile_i8 = stack_allocation[256, Int8]()
    for p in range(n_blocks):
        var row_base = p * tile_rows
        var valid_rows = out_n - row_base
        if valid_rows > tile_rows:
            valid_rows = tile_rows
        for g in range(n_groups):
            var tile_idx = p * n_groups + g
            var w_scale = tile_scales.unsafe_load(tile_idx) * lut_i8_scale
            cptc_tqir_decode_tile_i8_simd(
                packed_w.unsafe_offset(tile_idx * bytes_per_tile),
                lut_i8,
                tile_i8,
                256,
                bits,
                trellis_depth,
                a0,
                a1,
            )
            var col_off = g * subspace_dim
            for m in range(batch_m):
                var xm = x_i8.unsafe_offset(m * in_k + col_off)
                var comb = w_scale * x_scales.unsafe_load(m)
                for rr in range(valid_rows):
                    var wr = tile_i8.unsafe_offset(rr * subspace_dim)
                    var acc = Int32(0)
                    for c in range(subspace_dim):
                        acc += Int32(wr.unsafe_load(c)) * Int32(xm.unsafe_load(c))
                    var y_idx = m * out_n + row_base + rr
                    y_out.unsafe_store(y_idx, y_out.unsafe_load(y_idx) + Float32(acc) * comb)


