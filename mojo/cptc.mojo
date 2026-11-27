"""CPTC 64-byte LUT decoder and tail-biting Viterbi encoder."""
from std.memory import Pointer, bitcast, stack_allocation


comptime CPTC_TAP_BITS = 6
comptime CPTC_HALF_LEN = 64
comptime CPTC_FULL_LEN = 127
comptime CPTC_TILE_LEN = 256


@always_inline
def cptc_index(q: UInt16, a0: UInt16, a1: UInt16) -> Int:
    """Two 16-bit wrapping products + top-6-bit sum into [0, 126]."""
    var x0 = Int((a0 * q) >> 10)
    var x1 = Int((a1 * q) >> 10)
    return x0 + x1


@always_inline
def cptc_decode_f32[o: Origin](
    q: UInt16,
    a0: UInt16,
    a1: UInt16,
    lut: Pointer[Float32, o],
) -> Float32:
    var idx = cptc_index(q, a0, a1)
    var is_neg = idx >= CPTC_HALF_LEN
    var lut_idx = (CPTC_FULL_LEN - 1) - idx if is_neg else idx
    var val = lut.unsafe_load(lut_idx)
    return -val if is_neg else val


@always_inline
def cptc_decode_i8[o: Origin](
    q: UInt16,
    a0: UInt16,
    a1: UInt16,
    lut: Pointer[Int8, o],
) -> Int8:
    var idx = cptc_index(q, a0, a1)
    var is_neg = idx >= CPTC_HALF_LEN
    var lut_idx = (CPTC_FULL_LEN - 1) - idx if is_neg else idx
    var val = lut.unsafe_load(lut_idx)
    return -val if is_neg else val


@always_inline
def read_bits_le[o: Origin](stream: Pointer[UInt8, o], bit_pos: Int, width: Int) -> Int:
    """Read width <= 16 bits starting at bit_pos in a little-endian byte buffer."""
    var byte_idx = bit_pos >> 3
    var bit_off = bit_pos & 7
    var word = Int(stream.unsafe_load(byte_idx))
    if bit_off + width > 8:
        word |= Int(stream.unsafe_load(byte_idx + 1)) << 8
    if bit_off + width > 16:
        word |= Int(stream.unsafe_load(byte_idx + 2)) << 16
    return (word >> bit_off) & ((1 << width) - 1)


@always_inline
def write_bits_le[m: MutOrigin](stream: Pointer[UInt8, m], bit_pos: Int, width: Int, val: Int):
    """Write width <= 8 bits starting at bit_pos into a zeroed little-endian byte buffer."""
    var byte_idx = bit_pos >> 3
    var bit_off = bit_pos & 7
    var shifted = val << bit_off
    stream.unsafe_store(byte_idx, UInt8(Int(stream.unsafe_load(byte_idx)) | (shifted & 0xFF)))
    if bit_off + width > 8:
        stream.unsafe_store(
            byte_idx + 1,
            UInt8(Int(stream.unsafe_load(byte_idx + 1)) | ((shifted >> 8) & 0xFF)),
        )


def _decode_tile_f32_simd[BITS: Int, o_p: Origin, o_l: Origin, m_out: MutOrigin](
    packed: Pointer[UInt8, o_p],
    lut: Pointer[Float32, o_l],
    out_buf: Pointer[Float32, m_out],
    tile_len: Int,
    trellis_depth: Int,
    a0: UInt16,
    a1: UInt16,
    scale: Float32,
):
    # Tail-biting recurrence q_t = state_t | (sym_t << m_bits), state_{t+1} = q_t >> BITS
    # reduces to a sliding trellis_depth-bit window shifted right by BITS per step.
    var m_bits = trellis_depth - BITS
    var total_bits = tile_len * BITS
    var total_bytes = (total_bits + 7) >> 3
    var q_mask = UInt16((1 << trellis_depth) - 1)
    var v_mask = SIMD[DType.uint16, 8](q_mask)
    var v_a0 = SIMD[DType.uint16, 8](a0)
    var v_a1 = SIMD[DType.uint16, 8](a1)
    var v_scale = SIMD[DType.float32, 8](scale)
    comptime V_HALF = SIMD[DType.uint16, 8](CPTC_HALF_LEN)
    comptime V_LAST = SIMD[DType.uint16, 8](CPTC_FULL_LEN - 1)
    comptime SHIFTS_LO = SIMD[DType.uint64, 4](UInt64(0), UInt64(BITS), UInt64(2 * BITS), UInt64(3 * BITS))
    comptime SHIFTS_HI = SIMD[DType.uint64, 4](UInt64(4 * BITS), UInt64(5 * BITS), UInt64(6 * BITS), UInt64(7 * BITS))
    comptime STEP_BITS = 8 * BITS
    var need_bits = m_bits + STEP_BITS

    var state = read_bits_le(packed, total_bits - m_bits, m_bits) if m_bits > 0 else 0
    var bitbuf = UInt64(state)
    var avail = m_bits
    var byte_pos = 0

    var t = 0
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

        var lo4 = (SIMD[DType.uint64, 4](bitbuf) >> SHIFTS_LO).cast[DType.uint16]()
        var hi4 = (SIMD[DType.uint64, 4](bitbuf) >> SHIFTS_HI).cast[DType.uint16]()
        var vq = lo4.join(hi4) & v_mask

        var idx = ((v_a0 * vq) >> 10) + ((v_a1 * vq) >> 10)
        var neg = idx.ge(V_HALF)
        var lut_idx = neg.select(V_LAST - idx, idx)
        var vals = SIMD[DType.float32, 8](
            lut.unsafe_load(Int(lut_idx[0])),
            lut.unsafe_load(Int(lut_idx[1])),
            lut.unsafe_load(Int(lut_idx[2])),
            lut.unsafe_load(Int(lut_idx[3])),
            lut.unsafe_load(Int(lut_idx[4])),
            lut.unsafe_load(Int(lut_idx[5])),
            lut.unsafe_load(Int(lut_idx[6])),
            lut.unsafe_load(Int(lut_idx[7])),
        )
        out_buf.unsafe_store[width=8](t, neg.select(-vals, vals) * v_scale)

        bitbuf >>= UInt64(STEP_BITS)
        avail -= STEP_BITS
        t += 8

    while t < tile_len:
        while avail < trellis_depth and byte_pos < total_bytes:
            bitbuf |= UInt64(packed.unsafe_load(byte_pos)) << UInt64(avail)
            avail += 8
            byte_pos += 1
        var q = UInt16(bitbuf) & q_mask
        out_buf.unsafe_store(t, cptc_decode_f32(q, a0, a1, lut) * scale)
        bitbuf >>= UInt64(BITS)
        avail -= BITS
        t += 1


def _decode_tile_i8_simd[BITS: Int, o_p: Origin, o_l: Origin, m_out: MutOrigin](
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
    var v_mask = SIMD[DType.uint16, 8](q_mask)
    var v_a0 = SIMD[DType.uint16, 8](a0)
    var v_a1 = SIMD[DType.uint16, 8](a1)
    comptime V_HALF = SIMD[DType.uint16, 8](CPTC_HALF_LEN)
    comptime V_LAST = SIMD[DType.uint16, 8](CPTC_FULL_LEN - 1)
    comptime SHIFTS_LO = SIMD[DType.uint64, 4](UInt64(0), UInt64(BITS), UInt64(2 * BITS), UInt64(3 * BITS))
    comptime SHIFTS_HI = SIMD[DType.uint64, 4](UInt64(4 * BITS), UInt64(5 * BITS), UInt64(6 * BITS), UInt64(7 * BITS))
    comptime STEP_BITS = 8 * BITS
    var need_bits = m_bits + STEP_BITS

    var state = read_bits_le(packed, total_bits - m_bits, m_bits) if m_bits > 0 else 0
    var bitbuf = UInt64(state)
    var avail = m_bits
    var byte_pos = 0

    var t = 0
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

        var lo4 = (SIMD[DType.uint64, 4](bitbuf) >> SHIFTS_LO).cast[DType.uint16]()
        var hi4 = (SIMD[DType.uint64, 4](bitbuf) >> SHIFTS_HI).cast[DType.uint16]()
        var vq = lo4.join(hi4) & v_mask

        var idx = ((v_a0 * vq) >> 10) + ((v_a1 * vq) >> 10)
        var neg = idx.ge(V_HALF)
        var lut_idx = neg.select(V_LAST - idx, idx)
        var vals = SIMD[DType.int8, 8](
            lut_i8.unsafe_load(Int(lut_idx[0])),
            lut_i8.unsafe_load(Int(lut_idx[1])),
            lut_i8.unsafe_load(Int(lut_idx[2])),
            lut_i8.unsafe_load(Int(lut_idx[3])),
            lut_i8.unsafe_load(Int(lut_idx[4])),
            lut_i8.unsafe_load(Int(lut_idx[5])),
            lut_i8.unsafe_load(Int(lut_idx[6])),
            lut_i8.unsafe_load(Int(lut_idx[7])),
        )
        out_buf.unsafe_store[width=8](t, neg.select(-vals, vals))

        bitbuf >>= UInt64(STEP_BITS)
        avail -= STEP_BITS
        t += 8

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


def cptc_decode_tile_f32[o_p: Origin, o_l: Origin, m_out: MutOrigin](
    packed: Pointer[UInt8, o_p],
    lut: Pointer[Float32, o_l],
    out_buf: Pointer[Float32, m_out],
    tile_len: Int,
    bits: Int,
    trellis_depth: Int,
    a0: UInt16,
    a1: UInt16,
    scale: Float32,
):
    """Decode one tail-biting CPTC tile of length tile_len directly to float32."""
    var m_bits = trellis_depth - bits
    if bits == 2 and m_bits + 16 <= 64:
        _decode_tile_f32_simd[2](packed, lut, out_buf, tile_len, trellis_depth, a0, a1, scale)
        return
    if bits == 3 and m_bits + 24 <= 64:
        _decode_tile_f32_simd[3](packed, lut, out_buf, tile_len, trellis_depth, a0, a1, scale)
        return
    if bits == 4 and m_bits + 32 <= 64:
        _decode_tile_f32_simd[4](packed, lut, out_buf, tile_len, trellis_depth, a0, a1, scale)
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
        out_buf.unsafe_store(t, cptc_decode_f32(q, a0, a1, lut) * scale)
        bitbuf >>= UInt64(bits)
        avail -= bits


def cptc_decode_tile_i8[o_p: Origin, o_l: Origin, m_out: MutOrigin](
    packed: Pointer[UInt8, o_p],
    lut_i8: Pointer[Int8, o_l],
    out_buf: Pointer[Int8, m_out],
    tile_len: Int,
    bits: Int,
    trellis_depth: Int,
    a0: UInt16,
    a1: UInt16,
):
    """Decode one tail-biting CPTC tile directly to int8 (TQIR integer path)."""
    var m_bits = trellis_depth - bits
    if bits == 2 and m_bits + 16 <= 64:
        _decode_tile_i8_simd[2](packed, lut_i8, out_buf, tile_len, trellis_depth, a0, a1)
        return
    if bits == 3 and m_bits + 24 <= 64:
        _decode_tile_i8_simd[3](packed, lut_i8, out_buf, tile_len, trellis_depth, a0, a1)
        return
    if bits == 4 and m_bits + 32 <= 64:
        _decode_tile_i8_simd[4](packed, lut_i8, out_buf, tile_len, trellis_depth, a0, a1)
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


@always_inline
def _transpose_8x8_store[m: MutOrigin](
    r0: SIMD[DType.float32, 8],
    r1: SIMD[DType.float32, 8],
    r2: SIMD[DType.float32, 8],
    r3: SIMD[DType.float32, 8],
    r4: SIMD[DType.float32, 8],
    r5: SIMD[DType.float32, 8],
    r6: SIMD[DType.float32, 8],
    r7: SIMD[DType.float32, 8],
    dst: Pointer[Float32, m],
):
    var t0 = r0.shuffle[0, 8, 1, 9, 4, 12, 5, 13](r1)
    var t1 = r0.shuffle[2, 10, 3, 11, 6, 14, 7, 15](r1)
    var t2 = r2.shuffle[0, 8, 1, 9, 4, 12, 5, 13](r3)
    var t3 = r2.shuffle[2, 10, 3, 11, 6, 14, 7, 15](r3)
    var t4 = r4.shuffle[0, 8, 1, 9, 4, 12, 5, 13](r5)
    var t5 = r4.shuffle[2, 10, 3, 11, 6, 14, 7, 15](r5)
    var t6 = r6.shuffle[0, 8, 1, 9, 4, 12, 5, 13](r7)
    var t7 = r6.shuffle[2, 10, 3, 11, 6, 14, 7, 15](r7)

    var s0 = t0.shuffle[0, 1, 8, 9, 4, 5, 12, 13](t2)
    var s1 = t0.shuffle[2, 3, 10, 11, 6, 7, 14, 15](t2)
    var s2 = t1.shuffle[0, 1, 8, 9, 4, 5, 12, 13](t3)
    var s3 = t1.shuffle[2, 3, 10, 11, 6, 7, 14, 15](t3)
    var s4 = t4.shuffle[0, 1, 8, 9, 4, 5, 12, 13](t6)
    var s5 = t4.shuffle[2, 3, 10, 11, 6, 7, 14, 15](t6)
    var s6 = t5.shuffle[0, 1, 8, 9, 4, 5, 12, 13](t7)
    var s7 = t5.shuffle[2, 3, 10, 11, 6, 7, 14, 15](t7)

    dst.unsafe_store[width=8](0, s0.shuffle[0, 1, 2, 3, 8, 9, 10, 11](s4))
    dst.unsafe_store[width=8](8, s1.shuffle[0, 1, 2, 3, 8, 9, 10, 11](s5))
    dst.unsafe_store[width=8](16, s2.shuffle[0, 1, 2, 3, 8, 9, 10, 11](s6))
    dst.unsafe_store[width=8](24, s3.shuffle[0, 1, 2, 3, 8, 9, 10, 11](s7))
    dst.unsafe_store[width=8](32, s0.shuffle[4, 5, 6, 7, 12, 13, 14, 15](s4))
    dst.unsafe_store[width=8](40, s1.shuffle[4, 5, 6, 7, 12, 13, 14, 15](s5))
    dst.unsafe_store[width=8](48, s2.shuffle[4, 5, 6, 7, 12, 13, 14, 15](s6))
    dst.unsafe_store[width=8](56, s3.shuffle[4, 5, 6, 7, 12, 13, 14, 15](s7))


def _pack_state_vals_simd[o_sv: Origin, m_dst: MutOrigin](
    state_vals: Pointer[Float32, o_sv],
    sv_t: Pointer[Float32, m_dst],
    bits: Int,
    n_surv: Int,
):
    # Reorder state_vals[q] into [r0/8, k, d, lane] so each 8-wide Viterbi step reads sequentially.
    var n_sym = 1 << bits
    var stride_s = n_surv >> bits
    var off = 0
    var r0 = 0
    while r0 < stride_s:
        for k in range(n_sym):
            var ns_base = r0 + k * stride_s
            for d in range(n_sym):
                for lane in range(8):
                    var q = ((ns_base + lane) << bits) | d
                    sv_t.unsafe_store(off, state_vals.unsafe_load(q))
                    off += 1
        r0 += 8


def _viterbi_step_simd[
    BITS: Int,
    RECORD_BP: Bool,
    o_sv: Origin,
    o_in: Origin,
    m_out: MutOrigin,
    m_bp: MutOrigin,
](
    tgt: Float32,
    sv_t: Pointer[Float32, o_sv],
    prev_cost: Pointer[Float32, o_in],
    next_cost: Pointer[Float32, m_out],
    bp_row: Pointer[UInt8, m_bp],
    n_surv: Int,
):
    # Outputs next_s = r + k * stride_s share identical prev_cost[r * N_SYM .. + N_SYM - 1]
    # across all k in [0, N_SYM), giving N_SYM-way register reuse after transposing 8 rows of r.
    comptime N_SYM = 1 << BITS
    var stride_s = n_surv >> BITS
    var v_tgt = SIMD[DType.float32, 8](tgt)
    var pc_cols = stack_allocation[N_SYM * 8, Float32]()

    var sv_off = 0
    var r0 = 0
    while r0 < stride_s:
        var p_base = r0 << BITS
        comptime if BITS == 2:
            var v0 = prev_cost.unsafe_load[width=8](p_base)
            var v1 = prev_cost.unsafe_load[width=8](p_base + 8)
            var v2 = prev_cost.unsafe_load[width=8](p_base + 16)
            var v3 = prev_cost.unsafe_load[width=8](p_base + 24)
            var s0 = v0.shuffle[0, 1, 2, 3, 8, 9, 10, 11](v2)
            var s1 = v0.shuffle[4, 5, 6, 7, 12, 13, 14, 15](v2)
            var s2 = v1.shuffle[0, 1, 2, 3, 8, 9, 10, 11](v3)
            var s3 = v1.shuffle[4, 5, 6, 7, 12, 13, 14, 15](v3)
            var a0 = s0.shuffle[0, 8, 1, 9, 4, 12, 5, 13](s1)
            var a1 = s0.shuffle[2, 10, 3, 11, 6, 14, 7, 15](s1)
            var a2 = s2.shuffle[0, 8, 1, 9, 4, 12, 5, 13](s3)
            var a3 = s2.shuffle[2, 10, 3, 11, 6, 14, 7, 15](s3)
            pc_cols.unsafe_store[width=8](0, a0.shuffle[0, 1, 8, 9, 4, 5, 12, 13](a2))
            pc_cols.unsafe_store[width=8](8, a0.shuffle[2, 3, 10, 11, 6, 7, 14, 15](a2))
            pc_cols.unsafe_store[width=8](16, a1.shuffle[0, 1, 8, 9, 4, 5, 12, 13](a3))
            pc_cols.unsafe_store[width=8](24, a1.shuffle[2, 3, 10, 11, 6, 7, 14, 15](a3))
        elif BITS == 3:
            _transpose_8x8_store(
                prev_cost.unsafe_load[width=8](p_base),
                prev_cost.unsafe_load[width=8](p_base + 8),
                prev_cost.unsafe_load[width=8](p_base + 16),
                prev_cost.unsafe_load[width=8](p_base + 24),
                prev_cost.unsafe_load[width=8](p_base + 32),
                prev_cost.unsafe_load[width=8](p_base + 40),
                prev_cost.unsafe_load[width=8](p_base + 48),
                prev_cost.unsafe_load[width=8](p_base + 56),
                pc_cols,
            )
        else:
            _transpose_8x8_store(
                prev_cost.unsafe_load[width=8](p_base),
                prev_cost.unsafe_load[width=8](p_base + 16),
                prev_cost.unsafe_load[width=8](p_base + 32),
                prev_cost.unsafe_load[width=8](p_base + 48),
                prev_cost.unsafe_load[width=8](p_base + 64),
                prev_cost.unsafe_load[width=8](p_base + 80),
                prev_cost.unsafe_load[width=8](p_base + 96),
                prev_cost.unsafe_load[width=8](p_base + 112),
                pc_cols,
            )
            _transpose_8x8_store(
                prev_cost.unsafe_load[width=8](p_base + 8),
                prev_cost.unsafe_load[width=8](p_base + 24),
                prev_cost.unsafe_load[width=8](p_base + 40),
                prev_cost.unsafe_load[width=8](p_base + 56),
                prev_cost.unsafe_load[width=8](p_base + 72),
                prev_cost.unsafe_load[width=8](p_base + 88),
                prev_cost.unsafe_load[width=8](p_base + 104),
                prev_cost.unsafe_load[width=8](p_base + 120),
                pc_cols.unsafe_offset(64),
            )

        for k in range(N_SYM):
            var ns = r0 + k * stride_s
            var diff0 = v_tgt - sv_t.unsafe_load[width=8](sv_off)
            var best_c = pc_cols.unsafe_load[width=8](0) + diff0 * diff0
            var best_d = SIMD[DType.int32, 8](0)

            comptime for d in range(1, N_SYM):
                var diff = v_tgt - sv_t.unsafe_load[width=8](sv_off + d * 8)
                var c = pc_cols.unsafe_load[width=8](d * 8) + diff * diff
                comptime if RECORD_BP:
                    var lt = c.lt(best_c)
                    best_c = lt.select(c, best_c)
                    best_d = lt.select(SIMD[DType.int32, 8](d), best_d)
                else:
                    best_c = min(best_c, c)

            sv_off += N_SYM * 8
            next_cost.unsafe_store[width=8](ns, best_c)
            comptime if RECORD_BP:
                bp_row.unsafe_store[width=8](ns, best_d.cast[DType.uint8]())

        r0 += 8


def _viterbi_pass_simd[
    BITS: Int,
    RECORD_BP: Bool,
    o_t: Origin,
    o_sv: Origin,
    m_ca: MutOrigin,
    m_cb: MutOrigin,
    m_bp: MutOrigin,
](
    target: Pointer[Float32, o_t],
    sv_t: Pointer[Float32, o_sv],
    cost_in: Pointer[Float32, m_ca],
    cost_out: Pointer[Float32, m_cb],
    backptr: Pointer[UInt8, m_bp],
    tile_len: Int,
    n_surv: Int,
):
    var flip = False
    for t in range(tile_len):
        var tgt = target.unsafe_load(t)
        var bp_row = backptr.unsafe_offset(t * n_surv)
        if not flip:
            _viterbi_step_simd[BITS, RECORD_BP](tgt, sv_t, cost_in, cost_out, bp_row, n_surv)
        else:
            _viterbi_step_simd[BITS, RECORD_BP](tgt, sv_t, cost_out, cost_in, bp_row, n_surv)
        flip = not flip

    if flip:
        var s = 0
        while s + 8 <= n_surv:
            cost_in.unsafe_store[width=8](s, cost_out.unsafe_load[width=8](s))
            s += 8
        while s < n_surv:
            cost_in.unsafe_store(s, cost_out.unsafe_load(s))
            s += 1


def _viterbi_step_unpruned_scalar[
    RECORD_BP: Bool,
    o_sv: Origin,
    o_in: Origin,
    m_out: MutOrigin,
    m_bp: MutOrigin,
](
    tgt: Float32,
    state_vals: Pointer[Float32, o_sv],
    prev_cost: Pointer[Float32, o_in],
    next_cost: Pointer[Float32, m_out],
    bp_row: Pointer[UInt8, m_bp],
    n_surv: Int,
    surv_mask: Int,
    bits: Int,
    n_sym: Int,
):
    for next_s in range(n_surv):
        var q_base = next_s << bits
        var sv_ptr = state_vals.unsafe_offset(q_base)
        var best_c = Float32(1e30)
        var best_d = 0
        for d in range(n_sym):
            var prev_s = (q_base | d) & surv_mask
            var diff = tgt - sv_ptr.unsafe_load(d)
            var c = prev_cost.unsafe_load(prev_s) + diff * diff
            if c < best_c:
                best_c = c
                best_d = d
        next_cost.unsafe_store(next_s, best_c)
        comptime if RECORD_BP:
            bp_row.unsafe_store(next_s, UInt8(best_d))


def _viterbi_pass[
    o_t: Origin, o_sv: Origin, o_svt: Origin, m_ca: MutOrigin, m_cb: MutOrigin, m_bp: MutOrigin
](
    target: Pointer[Float32, o_t],
    state_vals: Pointer[Float32, o_sv],
    sv_t: Pointer[Float32, o_svt],
    cost_in: Pointer[Float32, m_ca],
    cost_out: Pointer[Float32, m_cb],
    backptr: Pointer[UInt8, m_bp],
    tile_len: Int,
    bits: Int,
    trellis_depth: Int,
    beam_width: Int,
    record_backptr: Bool,
):
    """Single forward Viterbi pass across 2^(L-K) survivor states with optional beam pruning."""
    var m_bits = trellis_depth - bits
    var n_surv = 1 << m_bits
    var surv_mask = n_surv - 1
    var n_sym = 1 << bits
    var use_beam = beam_width > 0 and beam_width < n_surv

    if not use_beam:
        if m_bits >= bits + 3:
            if bits == 2:
                if record_backptr:
                    _viterbi_pass_simd[2, True](target, sv_t, cost_in, cost_out, backptr, tile_len, n_surv)
                else:
                    _viterbi_pass_simd[2, False](target, sv_t, cost_in, cost_out, backptr, tile_len, n_surv)
                return
            if bits == 3:
                if record_backptr:
                    _viterbi_pass_simd[3, True](target, sv_t, cost_in, cost_out, backptr, tile_len, n_surv)
                else:
                    _viterbi_pass_simd[3, False](target, sv_t, cost_in, cost_out, backptr, tile_len, n_surv)
                return
            if bits == 4:
                if record_backptr:
                    _viterbi_pass_simd[4, True](target, sv_t, cost_in, cost_out, backptr, tile_len, n_surv)
                else:
                    _viterbi_pass_simd[4, False](target, sv_t, cost_in, cost_out, backptr, tile_len, n_surv)
                return

        var flip = False
        for t in range(tile_len):
            var tgt = target.unsafe_load(t)
            var bp_row = backptr.unsafe_offset(t * n_surv)
            if not flip:
                if record_backptr:
                    _viterbi_step_unpruned_scalar[True](
                        tgt, state_vals, cost_in, cost_out, bp_row, n_surv, surv_mask, bits, n_sym
                    )
                else:
                    _viterbi_step_unpruned_scalar[False](
                        tgt, state_vals, cost_in, cost_out, bp_row, n_surv, surv_mask, bits, n_sym
                    )
            else:
                if record_backptr:
                    _viterbi_step_unpruned_scalar[True](
                        tgt, state_vals, cost_out, cost_in, bp_row, n_surv, surv_mask, bits, n_sym
                    )
                else:
                    _viterbi_step_unpruned_scalar[False](
                        tgt, state_vals, cost_out, cost_in, bp_row, n_surv, surv_mask, bits, n_sym
                    )
            flip = not flip

        if flip:
            for s in range(n_surv):
                cost_in.unsafe_store(s, cost_out.unsafe_load(s))
        return

    var flip = False
    for t in range(tile_len):
        var tgt = target.unsafe_load(t)
        var bp_row = backptr.unsafe_offset(t * n_surv)

        var thresh = Float32(1e29)
        if t > 0:
            var min_c = Float32(1e30)
            var sum_c = Float32(0.0)
            var active = 0
            for s in range(n_surv):
                var c = cost_out.unsafe_load(s) if flip else cost_in.unsafe_load(s)
                if c < Float32(1e28):
                    if c < min_c:
                        min_c = c
                    sum_c += c
                    active += 1
            if active > beam_width:
                var mean_c = sum_c / Float32(active)
                var keep_frac = Float32(beam_width) / Float32(active)
                thresh = min_c + (mean_c - min_c) * (keep_frac * Float32(1.8) + Float32(0.15))

        for next_s in range(n_surv):
            var q_base = next_s << bits
            var best_c = Float32(1e30)
            var best_d = 0

            for d in range(n_sym):
                var q = q_base | d
                var prev_s = q & surv_mask
                var pc = cost_out.unsafe_load(prev_s) if flip else cost_in.unsafe_load(prev_s)
                if pc > thresh:
                    continue
                var diff = tgt - state_vals.unsafe_load(q)
                var c = pc + diff * diff
                if c < best_c:
                    best_c = c
                    best_d = d

            if flip:
                cost_in.unsafe_store(next_s, best_c)
            else:
                cost_out.unsafe_store(next_s, best_c)
            if record_backptr:
                bp_row.unsafe_store(next_s, UInt8(best_d))

        flip = not flip

    if flip:
        for s in range(n_surv):
            cost_in.unsafe_store(s, cost_out.unsafe_load(s))


def cptc_encode_tiles[o_w: Origin, o_l: Origin, m_p: MutOrigin, m_s: MutOrigin](
    weights: Pointer[Float32, o_w],
    lut: Pointer[Float32, o_l],
    packed_out: Pointer[UInt8, m_p],
    scales_out: Pointer[Float32, m_s],
    num_tiles: Int,
    tile_len: Int,
    bits: Int,
    trellis_depth: Int,
    a0: UInt16,
    a1: UInt16,
    beam_width: Int = 0,
):
    """Encode num_tiles tiles of tile_len weights using 2-pass tail-biting Viterbi."""
    var n_states = 1 << trellis_depth
    var m_bits = trellis_depth - bits
    var n_surv = 1 << m_bits
    var surv_mask = n_surv - 1
    var bytes_per_tile = (tile_len * bits + 7) >> 3

    var state_vals = List[Float32](length=n_states, fill=Float32(0.0))
    var inv_sc = lut.unsafe_load(0)
    if inv_sc > Float32(0.0):
        var mult = (UInt32(a1) << 16) | UInt32(a0)
        for q in range(n_states):
            var h = UInt32(q) * mult
            var s = (
                (h & UInt32(0xFF))
                + ((h >> 8) & UInt32(0xFF))
                + ((h >> 16) & UInt32(0xFF))
                + (h >> 24)
            )
            state_vals[q] = (Float32(s) - Float32(510.0)) * inv_sc
    else:
        for q in range(n_states):
            state_vals[q] = cptc_decode_f32(UInt16(q), a0, a1, lut)

    var sv_t_len = n_states if (m_bits >= bits + 3 and (bits == 2 or bits == 3 or bits == 4)) else 1
    var state_vals_t = List[Float32](length=sv_t_len, fill=Float32(0.0))
    if sv_t_len == n_states:
        _pack_state_vals_simd(state_vals.unsafe_ptr(), state_vals_t.unsafe_ptr(), bits, n_surv)

    var norm_buf = List[Float32](length=tile_len, fill=Float32(0.0))
    var cost_a = List[Float32](length=n_surv, fill=Float32(0.0))
    var cost_b = List[Float32](length=n_surv, fill=Float32(0.0))
    var backptr = List[UInt8](length=tile_len * n_surv, fill=UInt8(0))
    var syms = List[UInt8](length=tile_len, fill=UInt8(0))

    var sv_ptr = state_vals.unsafe_ptr()
    var svt_ptr = state_vals_t.unsafe_ptr()
    var nb_ptr = norm_buf.unsafe_ptr()
    var ca_ptr = cost_a.unsafe_ptr()
    var cb_ptr = cost_b.unsafe_ptr()
    var bp_ptr = backptr.unsafe_ptr()

    for tile_idx in range(num_tiles):
        var w_ptr = weights.unsafe_offset(tile_idx * tile_len)
        var out_ptr = packed_out.unsafe_offset(tile_idx * bytes_per_tile)

        var sum_sq = Float32(0.0)
        for i in range(tile_len):
            var v = w_ptr.unsafe_load(i)
            sum_sq += v * v
        var rms = (sum_sq / Float32(tile_len)) ** Float32(0.5)
        if rms < Float32(1e-8):
            rms = Float32(1.0)
        scales_out.unsafe_store(tile_idx, rms)

        var inv_rms = Float32(1.0) / rms
        for i in range(tile_len):
            nb_ptr.unsafe_store(i, w_ptr.unsafe_load(i) * inv_rms)

        for i in range(bytes_per_tile):
            out_ptr.unsafe_store(i, UInt8(0))

        # Pass 1: find best survivor state to seed the tail-biting cycle.
        for s in range(n_surv):
            ca_ptr.unsafe_store(s, Float32(0.0))
        _viterbi_pass(
            nb_ptr, sv_ptr, svt_ptr, ca_ptr, cb_ptr, bp_ptr,
            tile_len, bits, trellis_depth, beam_width, False,
        )
        var best_s = 0
        var best_c = ca_ptr.unsafe_load(0)
        for s in range(1, n_surv):
            var c = ca_ptr.unsafe_load(s)
            if c < best_c:
                best_c = c
                best_s = s

        # Pass 2: constrain start and end to best_s so tail bits close cleanly.
        for s in range(n_surv):
            ca_ptr.unsafe_store(s, Float32(1e30))
        ca_ptr.unsafe_store(best_s, Float32(0.0))
        _viterbi_pass(
            nb_ptr, sv_ptr, svt_ptr, ca_ptr, cb_ptr, bp_ptr,
            tile_len, bits, trellis_depth, beam_width, True,
        )

        # Fallback if aggressive beam pruned away the exact cycle return state.
        if ca_ptr.unsafe_load(best_s) >= Float32(1e28):
            for s in range(n_surv):
                ca_ptr.unsafe_store(s, Float32(1e30))
            ca_ptr.unsafe_store(best_s, Float32(0.0))
            _viterbi_pass(
                nb_ptr, sv_ptr, svt_ptr, ca_ptr, cb_ptr, bp_ptr,
                tile_len, bits, trellis_depth, 0, True,
            )

        var cur_s = best_s
        for rev in range(tile_len):
            var t = tile_len - 1 - rev
            var d = Int(bp_ptr.unsafe_load(t * n_surv + cur_s))
            var q = (cur_s << bits) | d
            syms[t] = UInt8(q >> m_bits)
            cur_s = q & surv_mask

        for t in range(tile_len):
            write_bits_le(out_ptr, t * bits, bits, Int(syms[t]))
