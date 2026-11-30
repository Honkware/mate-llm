"""Standalone Mojo 1.2 SIMD NGQ2 2.10-bpp TCQ Engram/PLE codec, gather-dequant, and rolling hash."""
from std.atomic import Atomic, Ordering
from std.ffi import external_call
from std.memory import Allocation, Layout, Pointer, alloc, bitcast, dealloc, stack_allocation
from std.sys.info import CompilationTarget
from cptc import CPTC_FULL_LEN, CPTC_HALF_LEN, cptc_decode_f32, cptc_encode_tiles, read_bits_le


comptime ENGRAM_FMT_NGQ2: Int32 = 1
comptime ENGRAM_FMT_Q8_0: Int32 = 2
comptime ENGRAM_FMT_Q4_0: Int32 = 3
comptime ENGRAM_FMT_Q5_K: Int32 = 4
comptime ENGRAM_FMT_BF16: Int32 = 5
comptime ENGRAM_FMT_GATERQ1: Int32 = 6

comptime HASH_M_ORD = UInt64(0x9E3779B97F4A7C15)
comptime HASH_M_TOK = UInt64(0xBF58476D1CE4E5B9)
comptime HASH_M_MIX = UInt64(0x94D049BB133111EB)
comptime HASH_HEAD_MULT = UInt64(0xD6E8FEB86659FD93)
comptime HASH_HEAD_ADD = UInt64(0xA0761D6478BD642F)

# Linux x86_64 io_uring syscall numbers and ABI constants.
comptime _SYS_IO_URING_SETUP: Int64 = 425
comptime _SYS_IO_URING_ENTER: Int64 = 426
comptime _IORING_OFF_SQ_RING: Int64 = 0
comptime _IORING_OFF_CQ_RING: Int64 = 0x8000000
comptime _IORING_OFF_SQES: Int64 = 0x10000000
comptime _IORING_ENTER_GETEVENTS: Int64 = 1
comptime _IORING_OP_READ: UInt8 = 22
comptime _PROT_RW: Int32 = 3
comptime _MAP_SHARED: Int32 = 1


@always_inline
def _f32_to_bf16_rne[W: Int](v: SIMD[DType.float32, W]) -> SIMD[DType.uint16, W]:
    """Round-to-nearest-even float32 -> bfloat16 (as uint16 bits)."""
    var bits = bitcast[DType.uint32, W](v)
    var lsb = (bits >> UInt32(16)) & UInt32(1)
    var bias = SIMD[DType.uint32, W](0x7FFF) + lsb
    return ((bits + bias) >> UInt32(16)).cast[DType.uint16]()


@always_inline
def _bf16_to_f32[W: Int](v: SIMD[DType.uint16, W]) -> SIMD[DType.float32, W]:
    """Exact bfloat16 (uint16 bits) -> float32 widening."""
    return bitcast[DType.float32, W](v.cast[DType.uint32]() << UInt32(16))


@always_inline
def _load_u16_le[o: Origin](p: Pointer[UInt8, o], byte_off: Int) -> UInt16:
    var b0 = UInt16(p.unsafe_load(byte_off))
    var b1 = UInt16(p.unsafe_load(byte_off + 1))
    return b0 | (b1 << UInt16(8))


@always_inline
def _load_f16_le[o: Origin](p: Pointer[UInt8, o], byte_off: Int) -> Float32:
    var bits = _load_u16_le(p, byte_off)
    return bitcast[DType.float16, 1](bits).cast[DType.float32]()


@always_inline
def _store_f16_le[m: MutOrigin](p: Pointer[UInt8, m], byte_off: Int, val: Float32):
    var clamped = val
    if clamped > Float32(65504.0):
        clamped = Float32(65504.0)
    elif clamped < Float32(-65504.0):
        clamped = Float32(-65504.0)
    var f16 = clamped.cast[DType.float16]()
    var bits = bitcast[DType.uint16, 1](f16)
    p.unsafe_store(byte_off, UInt8(bits & UInt16(0xFF)))
    p.unsafe_store(byte_off + 1, UInt8(bits >> UInt16(8)))


def engram_ngq2_row_stride(row_dim: Int32, tile_len: Int32) -> Int64:
    """Return exact bytes per row for NGQ2 format (2-bit CPTC codes + 1 FP16 scale per tile)."""
    var d = Int(row_dim)
    var tl = Int(tile_len)
    if d <= 0 or (tl != 128 and tl != 256) or (d % tl) != 0:
        return Int64(-1)
    var n_tiles = d // tl
    var code_bytes = tl >> 2
    return Int64(n_tiles * (code_bytes + 2))


def engram_gaterq1_row_stride(row_dim: Int32, tile_len: Int32) -> Int64:
    """Return exact bytes per row for GateRQ 1-bit format (1-bit signs + 1 FP16 scale per tile)."""
    var d = Int(row_dim)
    var tl = Int(tile_len)
    if d <= 0 or (tl != 128 and tl != 256) or (d % tl) != 0:
        return Int64(-1)
    var n_tiles = d // tl
    var code_bytes = tl >> 3
    return Int64(n_tiles * (code_bytes + 2))


def engram_format_row_stride(fmt: Int32, row_dim: Int32, tile_len: Int32) -> Int64:
    """Return exact bytes per row for any supported Engram table format."""
    var d = Int(row_dim)
    if d <= 0:
        return Int64(-1)
    if fmt == ENGRAM_FMT_NGQ2:
        return engram_ngq2_row_stride(row_dim, tile_len)
    if fmt == ENGRAM_FMT_Q8_0:
        if (d & 31) != 0:
            return Int64(-1)
        return Int64((d >> 5) * 34)
    if fmt == ENGRAM_FMT_Q4_0:
        if (d & 31) != 0:
            return Int64(-1)
        return Int64((d >> 5) * 18)
    if fmt == ENGRAM_FMT_Q5_K:
        if (d & 255) != 0:
            return Int64(-1)
        return Int64((d >> 8) * 176)
    if fmt == ENGRAM_FMT_BF16:
        return Int64(d * 2)
    if fmt == ENGRAM_FMT_GATERQ1:
        return engram_gaterq1_row_stride(row_dim, tile_len)
    return Int64(-1)


# SIMD Multi-Order N-Gram Rolling Hash

@always_inline
def _hash_step_simd[W: Int](
    acc: SIMD[DType.uint64, W],
    tok: SIMD[DType.uint64, W],
) -> SIMD[DType.uint64, W]:
    var x = (acc ^ (tok * SIMD[DType.uint64, W](HASH_M_TOK))) * SIMD[DType.uint64, W](HASH_M_MIX)
    return x ^ (x >> UInt64(30))


@always_inline
def _hash_finalize_simd[W: Int](x_in: SIMD[DType.uint64, W]) -> SIMD[DType.uint64, W]:
    var x = x_in
    x ^= x >> UInt64(30)
    x *= SIMD[DType.uint64, W](HASH_M_TOK)
    x ^= x >> UInt64(27)
    x *= SIMD[DType.uint64, W](HASH_M_MIX)
    x ^= x >> UInt64(31)
    return x


@always_inline
def _hash_step_scalar(acc: UInt64, tok: UInt64) -> UInt64:
    var x = (acc ^ (tok * HASH_M_TOK)) * HASH_M_MIX
    return x ^ (x >> UInt64(30))


@always_inline
def _hash_finalize_scalar(x_in: UInt64) -> UInt64:
    var x = x_in
    x ^= x >> UInt64(30)
    x *= HASH_M_TOK
    x ^= x >> UInt64(27)
    x *= HASH_M_MIX
    x ^= x >> UInt64(31)
    return x


@always_inline
def _emit_heads_for_base[m_out: MutOrigin](
    base: UInt64,
    dst: Pointer[Int64, m_out],
    num_heads: Int,
    table_size_u64: UInt64,
    is_pow2: Bool,
    mask: UInt64,
):
    var h = 0
    if is_pow2:
        var v_base = SIMD[DType.uint64, 4](base)
        var v_mult = SIMD[DType.uint64, 4](HASH_HEAD_MULT)
        var v_add = SIMD[DType.uint64, 4](HASH_HEAD_ADD)
        var v_mask = SIMD[DType.uint64, 4](mask)
        while h + 4 <= num_heads:
            var vh = SIMD[DType.uint64, 4](
                UInt64(h + 1), UInt64(h + 2), UInt64(h + 3), UInt64(h + 4)
            )
            var hv = _hash_finalize_simd[4](v_base ^ (vh * v_mult + v_add)) & v_mask
            dst.unsafe_store[width=4](h, hv.cast[DType.int64]())
            h += 4
        while h < num_heads:
            var hv = _hash_finalize_scalar(base ^ (UInt64(h + 1) * HASH_HEAD_MULT + HASH_HEAD_ADD)) & mask
            dst.unsafe_store(h, Int64(hv))
            h += 1
    else:
        var v_base = SIMD[DType.uint64, 4](base)
        var v_mult = SIMD[DType.uint64, 4](HASH_HEAD_MULT)
        var v_add = SIMD[DType.uint64, 4](HASH_HEAD_ADD)
        while h + 4 <= num_heads:
            var vh = SIMD[DType.uint64, 4](
                UInt64(h + 1), UInt64(h + 2), UInt64(h + 3), UInt64(h + 4)
            )
            var hv = _hash_finalize_simd[4](v_base ^ (vh * v_mult + v_add))
            dst.unsafe_store(h + 0, Int64(hv[0] % table_size_u64))
            dst.unsafe_store(h + 1, Int64(hv[1] % table_size_u64))
            dst.unsafe_store(h + 2, Int64(hv[2] % table_size_u64))
            dst.unsafe_store(h + 3, Int64(hv[3] % table_size_u64))
            h += 4
        while h < num_heads:
            var hv = _hash_finalize_scalar(base ^ (UInt64(h + 1) * HASH_HEAD_MULT + HASH_HEAD_ADD))
            dst.unsafe_store(h, Int64(hv % table_size_u64))
            h += 1


def engram_hash_ngrams(
    tokens: Pointer[Int64, ImmutAnyOrigin],
    out_indices: Pointer[Int64, MutAnyOrigin],
    seq_len: Int64,
    query_start: Int64,
    min_order: Int32,
    max_order: Int32,
    num_heads: Int32,
    table_size: Int64,
    seed: UInt64,
    pad_token: Int64,
) -> Int32:
    """Deterministic SIMD multi-order rolling hash mapping token windows to [0, table_size)."""
    var slen = Int(seq_len)
    var qstart = Int(query_start)
    var min_o = Int(min_order)
    var max_o = Int(max_order)
    var nheads = Int(num_heads)
    if slen <= 0 or qstart < 0 or qstart >= slen:
        return Int32(-1)
    if min_o < 1 or max_o < min_o or nheads < 1 or table_size <= 0:
        return Int32(-2)
    if Int(tokens) == 0 or Int(out_indices) == 0:
        return Int32(-3)

    var n_orders = max_o - min_o + 1
    var stride_pos = n_orders * nheads
    var tsize_u64 = UInt64(table_size)
    var is_pow2 = (tsize_u64 & (tsize_u64 - UInt64(1))) == UInt64(0)
    var mask = tsize_u64 - UInt64(1)
    var pad_u64 = bitcast[DType.uint64, 1](pad_token)

    var p = qstart
    # Boundary prefix where p - (max_o - 1) < 0 uses pad_token.
    var vec_start = max_o - 1
    while p < slen and p < vec_start:
        var out_p = out_indices.unsafe_offset((p - qstart) * stride_pos)
        var acc = seed
        for lag in range(max_o):
            var idx_tok = p - lag
            var tk = (
                bitcast[DType.uint64, 1](tokens.unsafe_load(idx_tok))
                if idx_tok >= 0
                else pad_u64
            )
            acc = _hash_step_scalar(acc, tk)
            var ord_n = lag + 1
            if ord_n >= min_o:
                var base = acc ^ (UInt64(ord_n) * HASH_M_ORD)
                _emit_heads_for_base(
                    base,
                    out_p.unsafe_offset((ord_n - min_o) * nheads),
                    nheads,
                    tsize_u64,
                    is_pow2,
                    mask,
                )
        p += 1

    # Vectorized interior: 4 consecutive token positions in parallel SIMD uint64 lanes.
    while p + 4 <= slen:
        var acc4 = SIMD[DType.uint64, 4](seed)
        for lag in range(max_o):
            var vtok = bitcast[DType.uint64, 4](tokens.unsafe_load[width=4](p - lag))
            acc4 = _hash_step_simd[4](acc4, vtok)
            var ord_n = lag + 1
            if ord_n >= min_o:
                var vbase = acc4 ^ SIMD[DType.uint64, 4](UInt64(ord_n) * HASH_M_ORD)
                var ord_off = (ord_n - min_o) * nheads
                comptime for lane in range(4):
                    var out_lane = out_indices.unsafe_offset((p + lane - qstart) * stride_pos + ord_off)
                    _emit_heads_for_base(vbase[lane], out_lane, nheads, tsize_u64, is_pow2, mask)
        p += 4

    # Scalar tail.
    while p < slen:
        var out_p = out_indices.unsafe_offset((p - qstart) * stride_pos)
        var acc = seed
        for lag in range(max_o):
            var tk = bitcast[DType.uint64, 1](tokens.unsafe_load(p - lag))
            acc = _hash_step_scalar(acc, tk)
            var ord_n = lag + 1
            if ord_n >= min_o:
                var base = acc ^ (UInt64(ord_n) * HASH_M_ORD)
                _emit_heads_for_base(
                    base,
                    out_p.unsafe_offset((ord_n - min_o) * nheads),
                    nheads,
                    tsize_u64,
                    is_pow2,
                    mask,
                )
        p += 1

    return Int32(0)


# NGQ2 2.10-bpp Trellis-Coded Quantization (TCQ) Row Decoder & Encoder

@always_inline
def _build_signed_lut_128[o_l: Origin, m_s: MutOrigin](
    lut: Pointer[Float32, o_l],
    signed_lut: Pointer[Float32, m_s],
):
    """Expand 64-entry symmetric CPTC LUT into branchless 128-entry signed LUT on stack."""
    for i in range(CPTC_HALF_LEN):
        signed_lut.unsafe_store(i, lut.unsafe_load(i))
    for i in range(CPTC_HALF_LEN, CPTC_FULL_LEN):
        signed_lut.unsafe_store(i, -lut.unsafe_load((CPTC_FULL_LEN - 1) - i))
    signed_lut.unsafe_store(CPTC_FULL_LEN, Float32(0.0))


@always_inline
def _decode_ngq2_tile_f32_fast[o_p: Origin, o_s: Origin, m_out: MutOrigin](
    packed: Pointer[UInt8, o_p],
    signed_lut: Pointer[Float32, o_s],
    out_buf: Pointer[Float32, m_out],
    tile_len: Int,
    trellis_depth: Int,
    a0: UInt16,
    a1: UInt16,
    scale: Float32,
):
    """SIMD-vectorized 2-bit NGQ2 tail-biting trellis decoder -> contiguous FP32."""
    comptime BITS = 2
    comptime STEP_BITS = 16
    comptime SHIFTS_LO = SIMD[DType.uint64, 4](UInt64(0), UInt64(2), UInt64(4), UInt64(6))
    comptime SHIFTS_HI = SIMD[DType.uint64, 4](UInt64(8), UInt64(10), UInt64(12), UInt64(14))

    var m_bits = trellis_depth - BITS
    var total_bits = tile_len * BITS
    var total_bytes = total_bits >> 3
    var q_mask = UInt16((1 << trellis_depth) - 1)
    var v_mask = SIMD[DType.uint16, 8](q_mask)
    var v_a0 = SIMD[DType.uint16, 8](a0)
    var v_a1 = SIMD[DType.uint16, 8](a1)
    var v_scale = SIMD[DType.float32, 8](scale)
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
        var vals = SIMD[DType.float32, 8](
            signed_lut.unsafe_load(Int(idx[0])),
            signed_lut.unsafe_load(Int(idx[1])),
            signed_lut.unsafe_load(Int(idx[2])),
            signed_lut.unsafe_load(Int(idx[3])),
            signed_lut.unsafe_load(Int(idx[4])),
            signed_lut.unsafe_load(Int(idx[5])),
            signed_lut.unsafe_load(Int(idx[6])),
            signed_lut.unsafe_load(Int(idx[7])),
        )
        out_buf.unsafe_store[width=8](t, vals * v_scale)

        bitbuf >>= UInt64(STEP_BITS)
        avail -= STEP_BITS
        t += 8

    while t < tile_len:
        while avail < trellis_depth and byte_pos < total_bytes:
            bitbuf |= UInt64(packed.unsafe_load(byte_pos)) << UInt64(avail)
            avail += 8
            byte_pos += 1
        var q = UInt16(bitbuf) & q_mask
        var idx = Int((a0 * q) >> 10) + Int((a1 * q) >> 10)
        out_buf.unsafe_store(t, signed_lut.unsafe_load(idx) * scale)
        bitbuf >>= UInt64(BITS)
        avail -= BITS
        t += 1


@always_inline
def _decode_ngq2_tile_bf16_fast[o_p: Origin, o_s: Origin, m_out: MutOrigin](
    packed: Pointer[UInt8, o_p],
    signed_lut: Pointer[Float32, o_s],
    out_buf: Pointer[UInt16, m_out],
    tile_len: Int,
    trellis_depth: Int,
    a0: UInt16,
    a1: UInt16,
    scale: Float32,
):
    """SIMD-vectorized 2-bit NGQ2 tail-biting trellis decoder -> contiguous BF16 (uint16)."""
    comptime BITS = 2
    comptime STEP_BITS = 16
    comptime SHIFTS_LO = SIMD[DType.uint64, 4](UInt64(0), UInt64(2), UInt64(4), UInt64(6))
    comptime SHIFTS_HI = SIMD[DType.uint64, 4](UInt64(8), UInt64(10), UInt64(12), UInt64(14))

    var m_bits = trellis_depth - BITS
    var total_bits = tile_len * BITS
    var total_bytes = total_bits >> 3
    var q_mask = UInt16((1 << trellis_depth) - 1)
    var v_mask = SIMD[DType.uint16, 8](q_mask)
    var v_a0 = SIMD[DType.uint16, 8](a0)
    var v_a1 = SIMD[DType.uint16, 8](a1)
    var v_scale = SIMD[DType.float32, 8](scale)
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
        var vals = SIMD[DType.float32, 8](
            signed_lut.unsafe_load(Int(idx[0])),
            signed_lut.unsafe_load(Int(idx[1])),
            signed_lut.unsafe_load(Int(idx[2])),
            signed_lut.unsafe_load(Int(idx[3])),
            signed_lut.unsafe_load(Int(idx[4])),
            signed_lut.unsafe_load(Int(idx[5])),
            signed_lut.unsafe_load(Int(idx[6])),
            signed_lut.unsafe_load(Int(idx[7])),
        )
        out_buf.unsafe_store[width=8](t, _f32_to_bf16_rne[8](vals * v_scale))

        bitbuf >>= UInt64(STEP_BITS)
        avail -= STEP_BITS
        t += 8

    while t < tile_len:
        while avail < trellis_depth and byte_pos < total_bytes:
            bitbuf |= UInt64(packed.unsafe_load(byte_pos)) << UInt64(avail)
            avail += 8
            byte_pos += 1
        var q = UInt16(bitbuf) & q_mask
        var idx = Int((a0 * q) >> 10) + Int((a1 * q) >> 10)
        var v = SIMD[DType.float32, 1](signed_lut.unsafe_load(idx) * scale)
        out_buf.unsafe_store(t, _f32_to_bf16_rne[1](v)[0])
        bitbuf >>= UInt64(BITS)
        avail -= BITS
        t += 1


def engram_encode_ngq2_rows(
    weights: Pointer[Float32, ImmutAnyOrigin],
    lut: Pointer[Float32, ImmutAnyOrigin],
    rows_out: Pointer[UInt8, MutAnyOrigin],
    num_rows: Int64,
    row_dim: Int32,
    tile_len: Int32,
    trellis_depth: Int32,
    a0: Int32,
    a1: Int32,
    beam_width: Int32,
) -> Int32:
    """Encode num_rows float32 rows into NGQ2 contiguous row format ([codes][scales_f16])."""
    var nr = Int(num_rows)
    var d = Int(row_dim)
    var tl = Int(tile_len)
    var depth = Int(trellis_depth)
    if nr <= 0 or d <= 0 or (tl != 128 and tl != 256) or (d % tl) != 0:
        return Int32(-1)
    if depth < 6 or depth > 16:
        return Int32(-2)
    if Int(weights) == 0 or Int(lut) == 0 or Int(rows_out) == 0:
        return Int32(-3)

    var n_tiles = d // tl
    var code_bytes = tl >> 2
    var row_code_bytes = n_tiles * code_bytes
    var row_stride = row_code_bytes + n_tiles * 2
    var ua0 = UInt16(a0 & 0xFFFF)
    var ua1 = UInt16(a1 & 0xFFFF)

    var signed_lut = stack_allocation[128, Float32]()
    _build_signed_lut_128(lut, signed_lut)

    var tmp_scales = List[Float32](length=n_tiles, fill=Float32(0.0))
    var unit_dec = stack_allocation[256, Float32]()
    var tmp_sc_ptr = tmp_scales.unsafe_ptr()

    for r in range(nr):
        var w_row = weights.unsafe_offset(r * d)
        var out_row = rows_out.unsafe_offset(r * row_stride)
        var scales_dst = out_row.unsafe_offset(row_code_bytes)

        cptc_encode_tiles(
            w_row,
            lut,
            out_row,
            tmp_sc_ptr,
            n_tiles,
            tl,
            2,
            depth,
            ua0,
            ua1,
            Int(beam_width),
        )

        # Least-squares optimal FP16 scale refit per tile.
        for t in range(n_tiles):
            var w_tile = w_row.unsafe_offset(t * tl)
            var c_tile = out_row.unsafe_offset(t * code_bytes)
            _decode_ngq2_tile_f32_fast(
                c_tile, signed_lut, unit_dec, tl, depth, ua0, ua1, Float32(1.0)
            )
            var v_wq = SIMD[DType.float32, 8](0.0)
            var v_qq = SIMD[DType.float32, 8](0.0)
            var v_ww = SIMD[DType.float32, 8](0.0)
            var i = 0
            while i + 8 <= tl:
                var vw = w_tile.unsafe_load[width=8](i)
                var vq = unit_dec.unsafe_load[width=8](i)
                v_wq += vw * vq
                v_qq += vq * vq
                v_ww += vw * vw
                i += 8
            var dot_wq = v_wq.reduce_add()
            var dot_qq = v_qq.reduce_add()
            var dot_ww = v_ww.reduce_add()
            var opt_scale = Float32(0.0)
            if dot_ww > Float32(1e-16) and dot_qq > Float32(1e-12):
                opt_scale = dot_wq / dot_qq
            _store_f16_le(scales_dst, t * 2, opt_scale)

    return Int32(0)


# Multi-Format Single-Row Decoders (NGQ2, Q8_0, Q4_0, Q5_K, BF16)

@always_inline
def _decode_row_ngq2_f32[o_r: Origin, o_s: Origin, m_out: MutOrigin](
    row_ptr: Pointer[UInt8, o_r],
    signed_lut: Pointer[Float32, o_s],
    out_row: Pointer[Float32, m_out],
    row_dim: Int,
    tile_len: Int,
    trellis_depth: Int,
    a0: UInt16,
    a1: UInt16,
):
    var n_tiles = row_dim // tile_len
    var code_bytes = tile_len >> 2
    var scales_base = row_ptr.unsafe_offset(n_tiles * code_bytes)
    for t in range(n_tiles):
        var sc = _load_f16_le(scales_base, t * 2)
        _decode_ngq2_tile_f32_fast(
            row_ptr.unsafe_offset(t * code_bytes),
            signed_lut,
            out_row.unsafe_offset(t * tile_len),
            tile_len,
            trellis_depth,
            a0,
            a1,
            sc,
        )


@always_inline
def _decode_row_ngq2_bf16[o_r: Origin, o_s: Origin, m_out: MutOrigin](
    row_ptr: Pointer[UInt8, o_r],
    signed_lut: Pointer[Float32, o_s],
    out_row: Pointer[UInt16, m_out],
    row_dim: Int,
    tile_len: Int,
    trellis_depth: Int,
    a0: UInt16,
    a1: UInt16,
):
    var n_tiles = row_dim // tile_len
    var code_bytes = tile_len >> 2
    var scales_base = row_ptr.unsafe_offset(n_tiles * code_bytes)
    for t in range(n_tiles):
        var sc = _load_f16_le(scales_base, t * 2)
        _decode_ngq2_tile_bf16_fast(
            row_ptr.unsafe_offset(t * code_bytes),
            signed_lut,
            out_row.unsafe_offset(t * tile_len),
            tile_len,
            trellis_depth,
            a0,
            a1,
            sc,
        )


@always_inline
def _decode_row_gaterq1_f32[o_r: Origin, m_out: MutOrigin](
    row_ptr: Pointer[UInt8, o_r],
    out_row: Pointer[Float32, m_out],
    row_dim: Int,
    tile_len: Int,
):
    var n_tiles = row_dim // tile_len
    var code_bytes = tile_len >> 3
    var scales_base = row_ptr.unsafe_offset(n_tiles * code_bytes)
    var shifts = SIMD[DType.uint8, 8](0, 1, 2, 3, 4, 5, 6, 7)
    var one = SIMD[DType.uint8, 8](1)
    var zero_u8 = SIMD[DType.uint8, 8](0)
    for t in range(n_tiles):
        var sc = _load_f16_le(scales_base, t * 2)
        var neg_sc = Float32(0.0) if sc == Float32(0.0) else -sc
        var v_pos = SIMD[DType.float32, 8](sc)
        var v_neg = SIMD[DType.float32, 8](neg_sc)
        var tile_codes = row_ptr.unsafe_offset(t * code_bytes)
        var dst = out_row.unsafe_offset(t * tile_len)
        for b in range(code_bytes):
            var byte_val = tile_codes.unsafe_load(b)
            var bits = (SIMD[DType.uint8, 8](byte_val) >> shifts) & one
            var is_pos = bits.ne(zero_u8)
            dst.unsafe_store[width=8](b * 8, is_pos.select(v_pos, v_neg))


@always_inline
def _decode_row_gaterq1_bf16[o_r: Origin, m_out: MutOrigin](
    row_ptr: Pointer[UInt8, o_r],
    out_row: Pointer[UInt16, m_out],
    row_dim: Int,
    tile_len: Int,
):
    var n_tiles = row_dim // tile_len
    var code_bytes = tile_len >> 3
    var scales_base = row_ptr.unsafe_offset(n_tiles * code_bytes)
    var shifts = SIMD[DType.uint8, 8](0, 1, 2, 3, 4, 5, 6, 7)
    var one = SIMD[DType.uint8, 8](1)
    var zero_u8 = SIMD[DType.uint8, 8](0)
    for t in range(n_tiles):
        var sc = _load_f16_le(scales_base, t * 2)
        var neg_sc = Float32(0.0) if sc == Float32(0.0) else -sc
        var v_pos = SIMD[DType.float32, 8](sc)
        var v_neg = SIMD[DType.float32, 8](neg_sc)
        var tile_codes = row_ptr.unsafe_offset(t * code_bytes)
        var dst = out_row.unsafe_offset(t * tile_len)
        for b in range(code_bytes):
            var byte_val = tile_codes.unsafe_load(b)
            var bits = (SIMD[DType.uint8, 8](byte_val) >> shifts) & one
            var is_pos = bits.ne(zero_u8)
            dst.unsafe_store[width=8](b * 8, _f32_to_bf16_rne[8](is_pos.select(v_pos, v_neg)))


@always_inline
def _decode_row_q8_0_f32[o_r: Origin, m_out: MutOrigin](
    row_ptr: Pointer[UInt8, o_r],
    out_row: Pointer[Float32, m_out],
    row_dim: Int,
):
    var n_blocks = row_dim >> 5
    for b in range(n_blocks):
        var bp = row_ptr.unsafe_offset(b * 34)
        var d = _load_f16_le(bp, 0)
        var qs = bp.unsafe_offset(2)
        var dst = out_row.unsafe_offset(b * 32)
        comptime if CompilationTarget.has_avx512f():
            var vd = SIMD[DType.float32, 16](d)
            var q0 = bitcast[DType.int8, 16](qs.unsafe_load[width=16](0)).cast[DType.float32]()
            var q1 = bitcast[DType.int8, 16](qs.unsafe_load[width=16](16)).cast[DType.float32]()
            dst.unsafe_store[width=16](0, q0 * vd)
            dst.unsafe_store[width=16](16, q1 * vd)
        else:
            var vd = SIMD[DType.float32, 8](d)
            comptime for c in range(4):
                var qv = bitcast[DType.int8, 8](qs.unsafe_load[width=8](c * 8)).cast[DType.float32]()
                dst.unsafe_store[width=8](c * 8, qv * vd)


@always_inline
def _decode_row_q8_0_bf16[o_r: Origin, m_out: MutOrigin](
    row_ptr: Pointer[UInt8, o_r],
    out_row: Pointer[UInt16, m_out],
    row_dim: Int,
):
    var n_blocks = row_dim >> 5
    for b in range(n_blocks):
        var bp = row_ptr.unsafe_offset(b * 34)
        var d = _load_f16_le(bp, 0)
        var qs = bp.unsafe_offset(2)
        var dst = out_row.unsafe_offset(b * 32)
        comptime if CompilationTarget.has_avx512f():
            var vd = SIMD[DType.float32, 16](d)
            var q0 = bitcast[DType.int8, 16](qs.unsafe_load[width=16](0)).cast[DType.float32]()
            var q1 = bitcast[DType.int8, 16](qs.unsafe_load[width=16](16)).cast[DType.float32]()
            dst.unsafe_store[width=16](0, _f32_to_bf16_rne[16](q0 * vd))
            dst.unsafe_store[width=16](16, _f32_to_bf16_rne[16](q1 * vd))
        else:
            var vd = SIMD[DType.float32, 8](d)
            comptime for c in range(4):
                var qv = bitcast[DType.int8, 8](qs.unsafe_load[width=8](c * 8)).cast[DType.float32]()
                dst.unsafe_store[width=8](c * 8, _f32_to_bf16_rne[8](qv * vd))


@always_inline
def _decode_row_q4_0_f32[o_r: Origin, m_out: MutOrigin](
    row_ptr: Pointer[UInt8, o_r],
    out_row: Pointer[Float32, m_out],
    row_dim: Int,
):
    var n_blocks = row_dim >> 5
    comptime MASK_LO = SIMD[DType.uint8, 8](0x0F)
    comptime OFF8 = SIMD[DType.float32, 8](8.0)
    for b in range(n_blocks):
        var bp = row_ptr.unsafe_offset(b * 18)
        var d = _load_f16_le(bp, 0)
        var vd = SIMD[DType.float32, 8](d)
        var qs = bp.unsafe_offset(2)
        var dst = out_row.unsafe_offset(b * 32)
        comptime for c in range(2):
            var raw = qs.unsafe_load[width=8](c * 8)
            var lo = ((raw & MASK_LO).cast[DType.float32]() - OFF8) * vd
            var hi = ((raw >> UInt8(4)).cast[DType.float32]() - OFF8) * vd
            dst.unsafe_store[width=8](c * 8, lo)
            dst.unsafe_store[width=8](16 + c * 8, hi)


@always_inline
def _decode_row_q4_0_bf16[o_r: Origin, m_out: MutOrigin](
    row_ptr: Pointer[UInt8, o_r],
    out_row: Pointer[UInt16, m_out],
    row_dim: Int,
):
    var n_blocks = row_dim >> 5
    comptime MASK_LO = SIMD[DType.uint8, 8](0x0F)
    comptime OFF8 = SIMD[DType.float32, 8](8.0)
    for b in range(n_blocks):
        var bp = row_ptr.unsafe_offset(b * 18)
        var d = _load_f16_le(bp, 0)
        var vd = SIMD[DType.float32, 8](d)
        var qs = bp.unsafe_offset(2)
        var dst = out_row.unsafe_offset(b * 32)
        comptime for c in range(2):
            var raw = qs.unsafe_load[width=8](c * 8)
            var lo = ((raw & MASK_LO).cast[DType.float32]() - OFF8) * vd
            var hi = ((raw >> UInt8(4)).cast[DType.float32]() - OFF8) * vd
            dst.unsafe_store[width=8](c * 8, _f32_to_bf16_rne[8](lo))
            dst.unsafe_store[width=8](16 + c * 8, _f32_to_bf16_rne[8](hi))


@always_inline
def _q5k_get_scale_min[o: Origin](j: Int, scales: Pointer[UInt8, o]) -> Tuple[Float32, Float32]:
    if j < 4:
        var sc = Int(scales.unsafe_load(j) & UInt8(63))
        var m = Int(scales.unsafe_load(j + 4) & UInt8(63))
        return (Float32(sc), Float32(m))
    var s8 = scales.unsafe_load(j + 4)
    var sc = Int(s8 & UInt8(0x0F)) | (Int(scales.unsafe_load(j - 4) >> UInt8(6)) << 4)
    var m = Int(s8 >> UInt8(4)) | (Int(scales.unsafe_load(j) >> UInt8(6)) << 4)
    return (Float32(sc), Float32(m))


@always_inline
def _decode_row_q5_k_f32[o_r: Origin, m_out: MutOrigin](
    row_ptr: Pointer[UInt8, o_r],
    out_row: Pointer[Float32, m_out],
    row_dim: Int,
):
    var n_sb = row_dim >> 8
    comptime MASK_LO = SIMD[DType.uint8, 8](0x0F)
    for sb in range(n_sb):
        var sp = row_ptr.unsafe_offset(sb * 176)
        var d = _load_f16_le(sp, 0)
        var dmin = _load_f16_le(sp, 2)
        var scales = sp.unsafe_offset(4)
        var qh = sp.unsafe_offset(16)
        var qs = sp.unsafe_offset(48)
        var dst = out_row.unsafe_offset(sb * 256)

        for chunk in range(4):
            var is_lo = chunk * 2
            var is_hi = chunk * 2 + 1
            var sm0 = _q5k_get_scale_min(is_lo, scales)
            var sm1 = _q5k_get_scale_min(is_hi, scales)
            var d1 = SIMD[DType.float32, 8](d * sm0[0])
            var m1 = SIMD[DType.float32, 8](dmin * sm0[1])
            var d2 = SIMD[DType.float32, 8](d * sm1[0])
            var m2 = SIMD[DType.float32, 8](dmin * sm1[1])
            var u1 = UInt8(is_lo)
            var u2 = UInt8(is_hi)
            var qs_c = qs.unsafe_offset(chunk * 32)
            var dst_c = dst.unsafe_offset(chunk * 64)
            comptime for g in range(4):
                var raw_q = qs_c.unsafe_load[width=8](g * 8)
                var raw_h = qh.unsafe_load[width=8](g * 8)
                var h1 = ((raw_h >> u1) & UInt8(1)) << UInt8(4)
                var h2 = ((raw_h >> u2) & UInt8(1)) << UInt8(4)
                var q1 = ((raw_q & MASK_LO) | h1).cast[DType.float32]()
                var q2 = ((raw_q >> UInt8(4)) | h2).cast[DType.float32]()
                dst_c.unsafe_store[width=8](g * 8, d1 * q1 - m1)
                dst_c.unsafe_store[width=8](32 + g * 8, d2 * q2 - m2)


@always_inline
def _decode_row_q5_k_bf16[o_r: Origin, m_out: MutOrigin](
    row_ptr: Pointer[UInt8, o_r],
    out_row: Pointer[UInt16, m_out],
    row_dim: Int,
):
    var n_sb = row_dim >> 8
    comptime MASK_LO = SIMD[DType.uint8, 8](0x0F)
    for sb in range(n_sb):
        var sp = row_ptr.unsafe_offset(sb * 176)
        var d = _load_f16_le(sp, 0)
        var dmin = _load_f16_le(sp, 2)
        var scales = sp.unsafe_offset(4)
        var qh = sp.unsafe_offset(16)
        var qs = sp.unsafe_offset(48)
        var dst = out_row.unsafe_offset(sb * 256)

        for chunk in range(4):
            var is_lo = chunk * 2
            var is_hi = chunk * 2 + 1
            var sm0 = _q5k_get_scale_min(is_lo, scales)
            var sm1 = _q5k_get_scale_min(is_hi, scales)
            var d1 = SIMD[DType.float32, 8](d * sm0[0])
            var m1 = SIMD[DType.float32, 8](dmin * sm0[1])
            var d2 = SIMD[DType.float32, 8](d * sm1[0])
            var m2 = SIMD[DType.float32, 8](dmin * sm1[1])
            var u1 = UInt8(is_lo)
            var u2 = UInt8(is_hi)
            var qs_c = qs.unsafe_offset(chunk * 32)
            var dst_c = dst.unsafe_offset(chunk * 64)
            comptime for g in range(4):
                var raw_q = qs_c.unsafe_load[width=8](g * 8)
                var raw_h = qh.unsafe_load[width=8](g * 8)
                var h1 = ((raw_h >> u1) & UInt8(1)) << UInt8(4)
                var h2 = ((raw_h >> u2) & UInt8(1)) << UInt8(4)
                var q1 = ((raw_q & MASK_LO) | h1).cast[DType.float32]()
                var q2 = ((raw_q >> UInt8(4)) | h2).cast[DType.float32]()
                dst_c.unsafe_store[width=8](g * 8, _f32_to_bf16_rne[8](d1 * q1 - m1))
                dst_c.unsafe_store[width=8](32 + g * 8, _f32_to_bf16_rne[8](d2 * q2 - m2))


@always_inline
def _decode_row_bf16_to_f32[o_r: Origin, m_out: MutOrigin](
    row_ptr: Pointer[UInt8, o_r],
    out_row: Pointer[Float32, m_out],
    row_dim: Int,
):
    var src_u16 = row_ptr.unsafe_bitcast[UInt16]()
    var i = 0
    while i + 8 <= row_dim:
        out_row.unsafe_store[width=8](i, _bf16_to_f32[8](src_u16.unsafe_load[width=8](i)))
        i += 8
    while i < row_dim:
        var v = SIMD[DType.uint16, 1](src_u16.unsafe_load(i))
        out_row.unsafe_store(i, _bf16_to_f32[1](v)[0])
        i += 1


@always_inline
def _copy_row_bf16[o_r: Origin, m_out: MutOrigin](
    row_ptr: Pointer[UInt8, o_r],
    out_row: Pointer[UInt16, m_out],
    row_dim: Int,
):
    var src_u16 = row_ptr.unsafe_bitcast[UInt16]()
    var i = 0
    while i + 16 <= row_dim:
        out_row.unsafe_store[width=16](i, src_u16.unsafe_load[width=16](i))
        i += 16
    while i < row_dim:
        out_row.unsafe_store(i, src_u16.unsafe_load(i))
        i += 1


# Linux pread & io_uring Batched File-Descriptor Row Reader (NVMe Fallback)

def _pread_exact(fd: Int32, dst_addr: Int, count: Int64, offset: Int64) -> Int32:
    """Read exactly count bytes from fd at byte offset using POSIX pread."""
    var done = Int64(0)
    while done < count:
        var n = external_call["pread", Int64](
            fd, dst_addr + Int(done), count - done, offset + done
        )
        if n <= 0:
            return Int32(-5)
        done += n
    return Int32(0)


@always_inline
def _linux_syscall6(
    nr: Int64,
    a0: Int64,
    a1: Int64,
    a2: Int64 = Int64(0),
    a3: Int64 = Int64(0),
    a4: Int64 = Int64(0),
    a5: Int64 = Int64(0),
) -> Int64:
    return external_call["syscall", Int64](nr, a0, a1, a2, a3, a4, a5)


def _io_uring_read_batch[m_s: MutOrigin](
    fd: Int32,
    data_offset: Int64,
    row_indices: Pointer[Int64, ImmutAnyOrigin],
    num_gather: Int,
    row_stride: Int64,
    staging_ptr: Pointer[UInt8, m_s],
) -> Bool:
    """Submit batched IORING_OP_READ SQEs in one io_uring_enter syscall; return False on fallback."""
    if num_gather < 2 or num_gather > 64:
        return False

    var entries = Int64(4)
    while entries < Int64(num_gather):
        entries <<= 1

    var params = stack_allocation[120, UInt8]()
    for i in range(120):
        params.unsafe_store(i, UInt8(0))

    var ring_fd = _linux_syscall6(_SYS_IO_URING_SETUP, entries, Int64(Int(params)))
    if ring_fd < 0:
        return False

    var p_u32 = params.unsafe_bitcast[UInt32]()
    var sq_entries = Int(p_u32.unsafe_load(0))
    var cq_entries = Int(p_u32.unsafe_load(1))
    # sq_off starts at byte 40 (u32 index 10); cq_off starts at byte 80 (u32 index 20).
    var sq_off_tail = Int(p_u32.unsafe_load(11))
    var sq_off_mask = Int(p_u32.unsafe_load(12))
    var sq_off_array = Int(p_u32.unsafe_load(16))
    var cq_off_head = Int(p_u32.unsafe_load(20))
    var cq_off_mask = Int(p_u32.unsafe_load(22))
    var cq_off_cqes = Int(p_u32.unsafe_load(25))

    var sq_ring_sz = Int64(sq_off_array + sq_entries * 4)
    var cq_ring_sz = Int64(cq_off_cqes + cq_entries * 16)
    var sqes_sz = Int64(sq_entries * 64)

    var sq_ring_addr = external_call["mmap", Int](
        0, sq_ring_sz, _PROT_RW, _MAP_SHARED, Int32(ring_fd), _IORING_OFF_SQ_RING
    )
    if sq_ring_addr == -1:
        _ = external_call["close", Int32](Int32(ring_fd))
        return False

    var cq_ring_addr = external_call["mmap", Int](
        0, cq_ring_sz, _PROT_RW, _MAP_SHARED, Int32(ring_fd), _IORING_OFF_CQ_RING
    )
    if cq_ring_addr == -1:
        _ = external_call["munmap", Int32](sq_ring_addr, sq_ring_sz)
        _ = external_call["close", Int32](Int32(ring_fd))
        return False

    var sqes_addr = external_call["mmap", Int](
        0, sqes_sz, _PROT_RW, _MAP_SHARED, Int32(ring_fd), _IORING_OFF_SQES
    )
    if sqes_addr == -1:
        _ = external_call["munmap", Int32](cq_ring_addr, cq_ring_sz)
        _ = external_call["munmap", Int32](sq_ring_addr, sq_ring_sz)
        _ = external_call["close", Int32](Int32(ring_fd))
        return False

    var sq_mask = Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=sq_ring_addr + sq_off_mask).unsafe_load(0)
    var sq_tail_ptr = Pointer[Atomic[UInt32], MutAnyOrigin](unsafe_from_address=sq_ring_addr + sq_off_tail)
    var sq_array = Pointer[UInt32, MutAnyOrigin](unsafe_from_address=sq_ring_addr + sq_off_array)

    var sq_tail = sq_tail_ptr[].load[ordering=Ordering.RELAXED]()
    var stage_base = Int(staging_ptr)

    for g in range(num_gather):
        var slot = Int(sq_tail & sq_mask)
        var sqe_addr = sqes_addr + slot * 64
        var sqe_u8 = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=sqe_addr)
        for z in range(64):
            sqe_u8.unsafe_store(z, UInt8(0))
        sqe_u8.unsafe_store(0, _IORING_OP_READ)
        Pointer[Int32, MutAnyOrigin](unsafe_from_address=sqe_addr + 4).unsafe_store(0, fd)
        var file_off = UInt64(data_offset + row_indices.unsafe_load(g) * row_stride)
        Pointer[UInt64, MutAnyOrigin](unsafe_from_address=sqe_addr + 8).unsafe_store(0, file_off)
        var dst_buf = UInt64(stage_base + g * Int(row_stride))
        Pointer[UInt64, MutAnyOrigin](unsafe_from_address=sqe_addr + 16).unsafe_store(0, dst_buf)
        Pointer[UInt32, MutAnyOrigin](unsafe_from_address=sqe_addr + 24).unsafe_store(0, UInt32(row_stride))
        Pointer[UInt64, MutAnyOrigin](unsafe_from_address=sqe_addr + 32).unsafe_store(0, UInt64(g))
        sq_array.unsafe_store(slot, UInt32(slot))
        sq_tail += UInt32(1)

    sq_tail_ptr[].store[ordering=Ordering.RELEASE](sq_tail)

    var entered = _linux_syscall6(
        _SYS_IO_URING_ENTER,
        ring_fd,
        Int64(num_gather),
        Int64(num_gather),
        _IORING_ENTER_GETEVENTS,
        Int64(0),
        Int64(0),
    )

    var ok = entered == Int64(num_gather)
    if ok:
        var cq_mask = Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=cq_ring_addr + cq_off_mask).unsafe_load(0)
        var cq_head_ptr = Pointer[Atomic[UInt32], MutAnyOrigin](unsafe_from_address=cq_ring_addr + cq_off_head)
        var cq_head = cq_head_ptr[].load[ordering=Ordering.ACQUIRE]()
        var cqes_base = cq_ring_addr + cq_off_cqes
        for _ in range(num_gather):
            var cqe_addr = cqes_base + Int(cq_head & cq_mask) * 16
            var res = Pointer[Int32, ImmutAnyOrigin](unsafe_from_address=cqe_addr + 8).unsafe_load(0)
            if Int64(res) != row_stride:
                var ud = Int(Pointer[UInt64, ImmutAnyOrigin](unsafe_from_address=cqe_addr).unsafe_load(0))
                if res < 0:
                    ok = False
                else:
                    # Complete partial read via pread.
                    var file_off = data_offset + row_indices.unsafe_load(ud) * row_stride
                    if _pread_exact(fd, stage_base + ud * Int(row_stride), row_stride, file_off) != 0:
                        ok = False
            cq_head += UInt32(1)
        cq_head_ptr[].store[ordering=Ordering.RELEASE](cq_head)

    _ = external_call["munmap", Int32](sqes_addr, sqes_sz)
    _ = external_call["munmap", Int32](cq_ring_addr, cq_ring_sz)
    _ = external_call["munmap", Int32](sq_ring_addr, sq_ring_sz)
    _ = external_call["close", Int32](Int32(ring_fd))
    return ok


# Unified Multi-Format Gather & Decode Entrypoints (FP32 and BF16)

@always_inline
def _decode_one_row_f32[o_r: Origin, o_s: Origin, m_out: MutOrigin](
    fmt: Int32,
    row_ptr: Pointer[UInt8, o_r],
    signed_lut: Pointer[Float32, o_s],
    out_row: Pointer[Float32, m_out],
    row_dim: Int,
    tile_len: Int,
    trellis_depth: Int,
    a0: UInt16,
    a1: UInt16,
):
    if fmt == ENGRAM_FMT_NGQ2:
        _decode_row_ngq2_f32(row_ptr, signed_lut, out_row, row_dim, tile_len, trellis_depth, a0, a1)
    elif fmt == ENGRAM_FMT_Q8_0:
        _decode_row_q8_0_f32(row_ptr, out_row, row_dim)
    elif fmt == ENGRAM_FMT_Q4_0:
        _decode_row_q4_0_f32(row_ptr, out_row, row_dim)
    elif fmt == ENGRAM_FMT_Q5_K:
        _decode_row_q5_k_f32(row_ptr, out_row, row_dim)
    elif fmt == ENGRAM_FMT_GATERQ1:
        _decode_row_gaterq1_f32(row_ptr, out_row, row_dim, tile_len)
    else:
        _decode_row_bf16_to_f32(row_ptr, out_row, row_dim)


@always_inline
def _decode_one_row_bf16[o_r: Origin, o_s: Origin, m_out: MutOrigin](
    fmt: Int32,
    row_ptr: Pointer[UInt8, o_r],
    signed_lut: Pointer[Float32, o_s],
    out_row: Pointer[UInt16, m_out],
    row_dim: Int,
    tile_len: Int,
    trellis_depth: Int,
    a0: UInt16,
    a1: UInt16,
):
    if fmt == ENGRAM_FMT_NGQ2:
        _decode_row_ngq2_bf16(row_ptr, signed_lut, out_row, row_dim, tile_len, trellis_depth, a0, a1)
    elif fmt == ENGRAM_FMT_Q8_0:
        _decode_row_q8_0_bf16(row_ptr, out_row, row_dim)
    elif fmt == ENGRAM_FMT_Q4_0:
        _decode_row_q4_0_bf16(row_ptr, out_row, row_dim)
    elif fmt == ENGRAM_FMT_Q5_K:
        _decode_row_q5_k_bf16(row_ptr, out_row, row_dim)
    elif fmt == ENGRAM_FMT_GATERQ1:
        _decode_row_gaterq1_bf16(row_ptr, out_row, row_dim, tile_len)
    else:
        _copy_row_bf16(row_ptr, out_row, row_dim)


def _validate_gather_args(
    fmt: Int32,
    table_ptr: Int,
    fd: Int32,
    row_indices_addr: Int,
    num_gather: Int32,
    num_table_rows: Int64,
    row_dim: Int32,
    row_stride: Int64,
    tile_len: Int32,
    trellis_depth: Int32,
    lut_addr: Int,
    out_addr: Int,
) -> Int32:
    if Int(num_gather) < 0 or num_table_rows <= 0 or Int(row_dim) <= 0:
        return Int32(-1)
    if Int(num_gather) == 0:
        return Int32(0)
    if row_indices_addr == 0 or out_addr == 0:
        return Int32(-2)
    if fd < 0 and table_ptr == 0:
        return Int32(-2)
    var min_stride = engram_format_row_stride(fmt, row_dim, tile_len)
    if min_stride <= 0 or row_stride < min_stride:
        return Int32(-3)
    if fmt == ENGRAM_FMT_NGQ2:
        if lut_addr == 0 or trellis_depth < 6 or trellis_depth > 16:
            return Int32(-3)
    return Int32(1)


def engram_gather_decode_f32(
    fmt: Int32,
    table_ptr: Int,
    fd: Int32,
    data_offset: Int64,
    row_indices: Pointer[Int64, ImmutAnyOrigin],
    num_gather: Int32,
    num_table_rows: Int64,
    row_dim: Int32,
    row_stride: Int64,
    tile_len: Int32,
    trellis_depth: Int32,
    a0: Int32,
    a1: Int32,
    lut: Pointer[Float32, ImmutAnyOrigin],
    out_f32: Pointer[Float32, MutAnyOrigin],
) -> Int32:
    """Gather and decode num_gather rows from RAM mmap or NVMe fd into contiguous FP32 buffer."""
    var vrc = _validate_gather_args(
        fmt, table_ptr, fd, Int(row_indices), num_gather, num_table_rows,
        row_dim, row_stride, tile_len, trellis_depth, Int(lut), Int(out_f32),
    )
    if vrc <= 0:
        return vrc

    var ng = Int(num_gather)
    var d = Int(row_dim)
    var tl = Int(tile_len)
    var depth = Int(trellis_depth)
    var ua0 = UInt16(a0 & 0xFFFF)
    var ua1 = UInt16(a1 & 0xFFFF)

    for g in range(ng):
        var r = row_indices.unsafe_load(g)
        if r < 0 or r >= num_table_rows:
            return Int32(-4)

    var signed_lut = stack_allocation[128, Float32]()
    if fmt == ENGRAM_FMT_NGQ2:
        _build_signed_lut_128(lut, signed_lut)

    if fd < 0:
        var tbl = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=table_ptr)
        for g in range(ng):
            var r = Int(row_indices.unsafe_load(g))
            var rp = tbl.unsafe_offset(r * Int(row_stride))
            _decode_one_row_f32(
                fmt, rp, signed_lut, out_f32.unsafe_offset(g * d),
                d, tl, depth, ua0, ua1,
            )
        return Int32(0)

    # File-descriptor NVMe fallback: batched io_uring with transparent pread fallback.
    var total_stage = ng * Int(row_stride)
    var stage = alloc(Layout[UInt8](count=total_stage))
    var stage_ptr = stage.unsafe_ptr()
    var used_uring = _io_uring_read_batch(fd, data_offset, row_indices, ng, row_stride, stage_ptr)
    if not used_uring:
        for g in range(ng):
            var r = row_indices.unsafe_load(g)
            var rc = _pread_exact(
                fd, Int(stage_ptr) + g * Int(row_stride), row_stride, data_offset + r * row_stride
            )
            if rc != 0:
                dealloc(stage^)
                return rc

    for g in range(ng):
        var rp = stage_ptr.unsafe_offset(g * Int(row_stride))
        _decode_one_row_f32(
            fmt, rp, signed_lut, out_f32.unsafe_offset(g * d),
            d, tl, depth, ua0, ua1,
        )
    dealloc(stage^)
    return Int32(0)


def engram_gather_decode_bf16(
    fmt: Int32,
    table_ptr: Int,
    fd: Int32,
    data_offset: Int64,
    row_indices: Pointer[Int64, ImmutAnyOrigin],
    num_gather: Int32,
    num_table_rows: Int64,
    row_dim: Int32,
    row_stride: Int64,
    tile_len: Int32,
    trellis_depth: Int32,
    a0: Int32,
    a1: Int32,
    lut: Pointer[Float32, ImmutAnyOrigin],
    out_bf16: Pointer[UInt16, MutAnyOrigin],
) -> Int32:
    """Gather and decode num_gather rows from RAM mmap or NVMe fd into contiguous BF16 buffer."""
    var vrc = _validate_gather_args(
        fmt, table_ptr, fd, Int(row_indices), num_gather, num_table_rows,
        row_dim, row_stride, tile_len, trellis_depth, Int(lut), Int(out_bf16),
    )
    if vrc <= 0:
        return vrc

    var ng = Int(num_gather)
    var d = Int(row_dim)
    var tl = Int(tile_len)
    var depth = Int(trellis_depth)
    var ua0 = UInt16(a0 & 0xFFFF)
    var ua1 = UInt16(a1 & 0xFFFF)

    for g in range(ng):
        var r = row_indices.unsafe_load(g)
        if r < 0 or r >= num_table_rows:
            return Int32(-4)

    var signed_lut = stack_allocation[128, Float32]()
    if fmt == ENGRAM_FMT_NGQ2:
        _build_signed_lut_128(lut, signed_lut)

    if fd < 0:
        var tbl = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=table_ptr)
        for g in range(ng):
            var r = Int(row_indices.unsafe_load(g))
            var rp = tbl.unsafe_offset(r * Int(row_stride))
            _decode_one_row_bf16(
                fmt, rp, signed_lut, out_bf16.unsafe_offset(g * d),
                d, tl, depth, ua0, ua1,
            )
        return Int32(0)

    var total_stage = ng * Int(row_stride)
    var stage = alloc(Layout[UInt8](count=total_stage))
    var stage_ptr = stage.unsafe_ptr()
    var used_uring = _io_uring_read_batch(fd, data_offset, row_indices, ng, row_stride, stage_ptr)
    if not used_uring:
        for g in range(ng):
            var r = row_indices.unsafe_load(g)
            var rc = _pread_exact(
                fd, Int(stage_ptr) + g * Int(row_stride), row_stride, data_offset + r * row_stride
            )
            if rc != 0:
                dealloc(stage^)
                return rc

    for g in range(ng):
        var rp = stage_ptr.unsafe_offset(g * Int(row_stride))
        _decode_one_row_bf16(
            fmt, rp, signed_lut, out_bf16.unsafe_offset(g * d),
            d, tl, depth, ua0, ua1,
        )
    dealloc(stage^)
    return Int32(0)
