"""Warp-per-tile-row M=1..8 decode GEMV GPU + CPU kernel for TrellisLinear (MAX 26.7).

GPU architecture:
- 4 warps (128 threads) per block; each warp owns one tile-row block p
  (2 output rows for B=128, 4 output rows for B=64).
- Supports two backward-compatible LUT modes through the same state_vals tensor:
  - 64-entry lut_f32 (any trellis_depth, including depth=12): each lane holds
    lut_lo = lut[lane] and lut_hi = lut[lane + 32] in 2 registers and decodes via
    warp shuffle_idx with zero shared-memory LUT bank conflicts.
  - 1024-entry pre-expanded state_vals (trellis_depth <= 10): cooperatively loaded
    into shared memory once per block.
- Processes n_groups in stages of 32 tiles per warp (16 for 5/6-bit): coalesced
  32-bit HBM loads into per-warp odd-stride shared memory, then each lane decodes
  every trellis weight once in registers and multiplies across all M_CHUNK
  activation vectors simultaneously across TILE_ROWS.
- Reduces each warp's 32 lanes purely in registers via shuffle_down (zero
  reduction barriers) and writes y_out once.
"""
import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from max.gpu import block_idx, block_dim, thread_idx, barrier
from max.gpu.host import DeviceContext
from max.gpu.host.info import is_cpu, is_gpu
from max.gpu.memory import AddressSpace
from max.gpu.primitives.warp import shuffle_down, shuffle_idx
from std.memory import Pointer, stack_allocation
from max.gpu.intrinsics import byte_permute, lop
from max.gpu.primitives.grid_controls import (
    PDL,
    PDLLevel,
    launch_dependent_grids,
    wait_on_dependent_grids,
)
from std.math import exp


comptime GEMV_BLOCK_THREADS = 128
comptime GEMV_WARPS_PER_BLOCK = 4
comptime GEMV_WARP_SIZE = 32
comptime GEMV_STATE_TABLE_LEN = 1024
comptime GEMV_LUT64_LEN = 64
comptime GEMV_MAX_M_CHUNK = 8
# Per-warp staged packed buffer: 32 tiles * 33 uint32 words (covers 2/3/4-bit at
# 32 tiles/stage with odd stride = zero bank conflicts, and 5/6-bit at 16 tiles/stage).
comptime GEMV_WARP_PACKED_U32 = 32 * 33
comptime GEMV_BLOCK_PACKED_U32 = GEMV_WARPS_PER_BLOCK * GEMV_WARP_PACKED_U32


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
struct GemvWorkspaceView(Copyable, Movable, TrivialRegisterPassable):
    """Non-owning CUDA-graph-safe view over pre-allocated split-K partial output buffer."""
    var partial_out: Pointer[Float32, MutUntrackedOrigin]
    var max_rows: Int32
    var max_partitions: Int32
    var batch_m: Int32

    @always_inline
    def slot_offset(self, part_idx: Int, m: Int, row: Int) -> Int:
        return (part_idx * Int(self.batch_m) + m) * Int(self.max_rows) + row


@always_inline
def _load_x_pdl_safe[width: Int](
    x_mut: Pointer[Float32, MutAnyOrigin], off: Int
) -> SIMD[DType.float32, width]:
    """Load activation vector through mutable origin so LLVM cannot hoist ld.global.nc above PDL wait."""
    return x_mut.unsafe_load[width=width](off)


@always_inline
def _extract_word_prmt_lop(
    lo: UInt32, hi: UInt32, byte_shift: UInt32, bit_mask: UInt32
) -> UInt32:
    """Extract an unaligned bit window via PTX byte_permute (prmt) and lop3 AND-mask (0xC0)."""
    var s = byte_shift & UInt32(3)
    var sel = s | ((s + UInt32(1)) << UInt32(4)) | ((s + UInt32(2)) << UInt32(8)) | ((s + UInt32(3)) << UInt32(12))
    var aligned = byte_permute(lo, hi, sel)
    return lop[0xC0](aligned, bit_mask, UInt32(0))


@always_inline
def _unpack_4syms_u32[BITS: Int](
    lo: UInt32, u_mask: UInt32
) -> SIMD[DType.uint32, 4]:
    """Unpack 4 consecutive BITS-wide trellis states from lo using lop3 AND-mask (0xC0)."""
    return SIMD[DType.uint32, 4](
        lop[0xC0](lo, u_mask, UInt32(0)),
        lop[0xC0](lo >> UInt32(BITS), u_mask, UInt32(0)),
        lop[0xC0](lo >> UInt32(2 * BITS), u_mask, UInt32(0)),
        lop[0xC0](lo >> UInt32(3 * BITS), u_mask, UInt32(0)),
    )


@always_inline
def _silu_f32(x: Float32) -> Float32:
    return x / (Float32(1.0) + exp(-x))


@always_inline
def _swiglu_epilogue_reg[W: Int](
    gate: SIMD[DType.float32, W],
    up: SIMD[DType.float32, W],
) -> SIMD[DType.float32, W]:
    """Register-only N-interleaved SwiGLU epilogue: silu(gate) * up with zero SMEM/GMEM round-trip."""
    var out = SIMD[DType.float32, W](0.0)
    comptime for k in range(W):
        out[k] = _silu_f32(gate[k]) * up[k]
    return out


@always_inline
def _gemv_read_bits_le(
    stream: Pointer[UInt8, ImmutAnyOrigin], bit_pos: Int, width: Int
) -> Int:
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
def _warp_reduce_sum_f32(val: Float32) -> Float32:
    """Register-only 32-lane warp sum reduction using shuffle_down (zero barriers)."""
    var v = val
    v += shuffle_down(v, UInt32(16))
    v += shuffle_down(v, UInt32(8))
    v += shuffle_down(v, UInt32(4))
    v += shuffle_down(v, UInt32(2))
    v += shuffle_down(v, UInt32(1))
    return v


@always_inline
def _warp_reduce_sum_vec[W: Int](val: SIMD[DType.float32, W]) -> SIMD[DType.float32, W]:
    var out = SIMD[DType.float32, W](0.0)
    comptime for k in range(W):
        out[k] = _warp_reduce_sum_f32(val[k])
    return out


@always_inline
def _decode_cptc_lut64_shfl(
    q_u32: UInt32,
    a0: UInt32,
    a1: UInt32,
    lut_lo: Float32,
    lut_hi: Float32,
) -> Float32:
    """Decode one CPTC trellis state via 2-register 64-entry warp shuffle_idx LUT."""
    var x0 = ((q_u32 * a0) & UInt32(0xFFFF)) >> UInt32(10)
    var x1 = ((q_u32 * a1) & UInt32(0xFFFF)) >> UInt32(10)
    var idx = x0 + x1
    var is_neg = idx >= UInt32(64)
    var lut_idx = (UInt32(126) - idx) if is_neg else idx
    var src_lane = lut_idx & UInt32(31)
    var v_lo = shuffle_idx(lut_lo, src_lane)
    var v_hi = shuffle_idx(lut_hi, src_lane)
    var val = v_hi if (lut_idx >= UInt32(32)) else v_lo
    return -val if is_neg else val


@always_inline
def _decode_weight_gpu[
    USE_LUT64: Bool, m_sv: MutOrigin
](
    q_u32: UInt32,
    a0: UInt32,
    a1: UInt32,
    lut_lo: Float32,
    lut_hi: Float32,
    sh_sv: Pointer[Float32, m_sv, address_space=AddressSpace.SHARED],
) -> Float32:
    comptime if USE_LUT64:
        return _decode_cptc_lut64_shfl(q_u32, a0, a1, lut_lo, lut_hi)
    else:
        return sh_sv.unsafe_load(Int(q_u32))


@always_inline
def _decode_weight_cpu[USE_LUT64: Bool](
    q_u32: UInt32,
    a0: UInt32,
    a1: UInt32,
    state_vals: Pointer[Float32, ImmutAnyOrigin],
) -> Float32:
    comptime if USE_LUT64:
        var x0 = ((q_u32 * a0) & UInt32(0xFFFF)) >> UInt32(10)
        var x1 = ((q_u32 * a1) & UInt32(0xFFFF)) >> UInt32(10)
        var idx = x0 + x1
        var is_neg = idx >= UInt32(64)
        var lut_idx = (UInt32(126) - idx) if is_neg else idx
        var val = state_vals.unsafe_load(Int(lut_idx))
        return -val if is_neg else val
    else:
        return state_vals.unsafe_load(Int(q_u32))


@always_inline
def _stage_packed_warp[
    BITS: Int, m_p: MutOrigin, addr: AddressSpace = AddressSpace.SHARED
](
    packed_u32: Pointer[UInt32, ImmutAnyOrigin],
    sh_warp: Pointer[UInt32, m_p, address_space=addr],
    base_u32: Int,
    n_stage: Int,
    lane: Int,
):
    """Coalesced 32-bit HBM load into odd-stride conflict-free per-warp shared memory."""
    comptime WORDS_PER_TILE = 8 * BITS
    comptime STRIDE_U32 = WORDS_PER_TILE + 1
    var stage_words = n_stage * WORDS_PER_TILE

    comptime if BITS == 4:
        var t_id = 0
        var i = lane
        while i < stage_words:
            sh_warp.unsafe_store(
                t_id * STRIDE_U32 + lane, packed_u32.unsafe_load(base_u32 + i)
            )
            t_id += 1
            i += GEMV_WARP_SIZE
    elif BITS == 3:
        var t_id = 0
        var w_in = lane
        if w_in >= 24:
            t_id = 1
            w_in -= 24
        var i = lane
        while i < stage_words:
            sh_warp.unsafe_store(
                t_id * STRIDE_U32 + w_in, packed_u32.unsafe_load(base_u32 + i)
            )
            t_id += 1
            w_in += 8
            if w_in >= 24:
                t_id += 1
                w_in -= 24
            i += GEMV_WARP_SIZE
    elif BITS == 2:
        var t_id = lane >> 4
        var w_in = lane & 15
        var i = lane
        while i < stage_words:
            sh_warp.unsafe_store(
                t_id * STRIDE_U32 + w_in, packed_u32.unsafe_load(base_u32 + i)
            )
            t_id += 2
            i += GEMV_WARP_SIZE
    else:
        var i = lane
        while i < stage_words:
            var t_id = i // WORDS_PER_TILE
            var w_in = i - t_id * WORDS_PER_TILE
            sh_warp.unsafe_store(
                t_id * STRIDE_U32 + w_in, packed_u32.unsafe_load(base_u32 + i)
            )
            i += GEMV_WARP_SIZE


@always_inline
def _stage_packed_warp_vec4[
    BITS: Int, m_p: MutOrigin, addr: AddressSpace = AddressSpace.SHARED
](
    packed_u32: Pointer[UInt32, ImmutAnyOrigin],
    sh_warp: Pointer[UInt32, m_p, address_space=addr],
    base_u32: Int,
    n_stage: Int,
    lane: Int,
):
    """Coalesced 128-bit (uint32x4) HBM load into odd-stride conflict-free per-warp SMEM."""
    comptime WORDS_PER_TILE = 8 * BITS
    comptime STRIDE_U32 = WORDS_PER_TILE + 1
    var stage_words = n_stage * WORDS_PER_TILE
    var i = lane * 4
    while i + 4 <= stage_words:
        var v4 = packed_u32.unsafe_load[width=4](base_u32 + i)
        var t_id = i // WORDS_PER_TILE
        var w_in = i - t_id * WORDS_PER_TILE
        var smem_base = t_id * STRIDE_U32 + w_in
        comptime for j in range(4):
            sh_warp.unsafe_store(smem_base + j, v4[j])
        i += GEMV_WARP_SIZE * 4


@always_inline
def _gemv_m_chunk_gpu[
    TILE_ROWS: Int,
    SUBSPACE_DIM: Int,
    BITS: Int,
    M_CHUNK: Int,
    USE_LUT64: Bool,
    FUSE_SWIGLU: Bool,
    m_sv: MutOrigin,
    m_p: MutOrigin,
](
    x_mut: Pointer[Float32, MutAnyOrigin],
    packed_u32: Pointer[UInt32, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    sh_sv: Pointer[Float32, m_sv, address_space=AddressSpace.SHARED],
    sh_packed: Pointer[UInt32, m_p, address_space=AddressSpace.SHARED],
    y_out: Pointer[Float32, MutAnyOrigin],
    lut_lo: Float32,
    lut_hi: Float32,
    a0: UInt32,
    a1: UInt32,
    w: Int,
    lane: Int,
    p: Int,
    valid_p: Bool,
    batch_m: Int,
    out_features: Int,
    padded_in: Int,
    trellis_depth: Int,
):
    comptime WORDS_PER_TILE = 8 * BITS
    comptime STRIDE_U32 = WORDS_PER_TILE + 1
    comptime STAGE_TILES = 32 if BITS <= 4 else 16
    comptime ROW_WORDS = WORDS_PER_TILE // TILE_ROWS

    var row_base = p * TILE_ROWS
    var out_half = out_features >> 1
    var n_groups = padded_in // SUBSPACE_DIM
    var m_bits = trellis_depth - BITS
    var u_mask = UInt32((1 << trellis_depth) - 1)
    var need4 = m_bits + 4 * BITS

    var sh_warp = sh_packed.unsafe_offset(w * GEMV_WARP_PACKED_U32)
    var has_r1 = (row_base + 1) < out_features
    var has_r2 = (row_base + 2) < out_features
    var has_r3 = (row_base + 3) < out_features

    var m_base = 0
    while m_base < batch_m:
        var m_cnt = batch_m - m_base
        if m_cnt > M_CHUNK:
            m_cnt = M_CHUNK

        var acc0 = SIMD[DType.float32, M_CHUNK](0.0)
        var acc1 = SIMD[DType.float32, M_CHUNK](0.0)
        var acc2 = SIMD[DType.float32, M_CHUNK](0.0)
        var acc3 = SIMD[DType.float32, M_CHUNK](0.0)

        var g_base = 0
        while g_base < n_groups:
            var n_stage = n_groups - g_base
            if n_stage > STAGE_TILES:
                n_stage = STAGE_TILES

            if valid_p:
                var base_u32 = (p * n_groups + g_base) * WORDS_PER_TILE
                if (base_u32 & 3) == 0:
                    _stage_packed_warp_vec4[BITS](
                        packed_u32, sh_warp, base_u32, n_stage, lane
                    )
                else:
                    _stage_packed_warp[BITS](
                        packed_u32, sh_warp, base_u32, n_stage, lane
                    )
            barrier()

            # valid_p is warp-uniform; keep all 32 lanes active on tail stages so
            # warp shuffle_idx executes with full mask convergence.
            if valid_p:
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
                            bb1 |= (
                                UInt64(sh_tile.unsafe_load(ROW_WORDS + w_local))
                                << sh_amt
                            )
                            avail += 32
                            w_local += 1

                        var lo0 = UInt32(bb0)
                        bb0 >>= UInt64(4 * BITS)
                        var lo1 = UInt32(bb1)
                        bb1 >>= UInt64(4 * BITS)
                        avail -= 4 * BITS

                        var s0 = _unpack_4syms_u32[BITS](lo0, u_mask)
                        var w00 = _decode_weight_gpu[USE_LUT64](
                            s0[0], a0, a1, lut_lo, lut_hi, sh_sv
                        )
                        var w01 = _decode_weight_gpu[USE_LUT64](
                            s0[1], a0, a1, lut_lo, lut_hi, sh_sv
                        )
                        var w02 = _decode_weight_gpu[USE_LUT64](
                            s0[2], a0, a1, lut_lo, lut_hi, sh_sv
                        )
                        var w03 = _decode_weight_gpu[USE_LUT64](
                            s0[3], a0, a1, lut_lo, lut_hi, sh_sv
                        )

                        var w10 = Float32(0.0)
                        var w11 = Float32(0.0)
                        var w12 = Float32(0.0)
                        var w13 = Float32(0.0)
                        if has_r1:
                            var s1 = _unpack_4syms_u32[BITS](lo1, u_mask)
                            w10 = _decode_weight_gpu[USE_LUT64](
                                s1[0], a0, a1, lut_lo, lut_hi, sh_sv
                            )
                            w11 = _decode_weight_gpu[USE_LUT64](
                                s1[1], a0, a1, lut_lo, lut_hi, sh_sv
                            )
                            w12 = _decode_weight_gpu[USE_LUT64](
                                s1[2], a0, a1, lut_lo, lut_hi, sh_sv
                            )
                            w13 = _decode_weight_gpu[USE_LUT64](
                                s1[3], a0, a1, lut_lo, lut_hi, sh_sv
                            )

                        comptime for k in range(M_CHUNK):
                            if k < m_cnt:
                                var xv = _load_x_pdl_safe[4](
                                    x_mut, (m_base + k) * padded_in + col_off + c
                                )
                                dot0[k] += (
                                    xv[0] * w00 + xv[1] * w01 + xv[2] * w02 + xv[3] * w03
                                )
                                if has_r1:
                                    dot1[k] += (
                                        xv[0] * w10 + xv[1] * w11 + xv[2] * w12 + xv[3] * w13
                                    )
                        c += 4

                    acc0 += dot0 * scale
                    if has_r1:
                        acc1 += dot1 * scale
                else:
                    var w_r1_end = sh_tile.unsafe_load(2 * ROW_WORDS - 1)
                    var st2 = (
                        Int(w_r1_end >> UInt32(32 - m_bits)) if m_bits > 0 else 0
                    )
                    var bb2 = UInt64(st2)

                    var w_r2_end = sh_tile.unsafe_load(3 * ROW_WORDS - 1)
                    var st3 = (
                        Int(w_r2_end >> UInt32(32 - m_bits)) if m_bits > 0 else 0
                    )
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
                            bb1 |= (
                                UInt64(sh_tile.unsafe_load(ROW_WORDS + w_local))
                                << sh_amt
                            )
                            bb2 |= (
                                UInt64(
                                    sh_tile.unsafe_load(2 * ROW_WORDS + w_local)
                                )
                                << sh_amt
                            )
                            bb3 |= (
                                UInt64(
                                    sh_tile.unsafe_load(3 * ROW_WORDS + w_local)
                                )
                                << sh_amt
                            )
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

                        var s0 = _unpack_4syms_u32[BITS](lo0, u_mask)
                        var w00 = _decode_weight_gpu[USE_LUT64](
                            s0[0], a0, a1, lut_lo, lut_hi, sh_sv
                        )
                        var w01 = _decode_weight_gpu[USE_LUT64](
                            s0[1], a0, a1, lut_lo, lut_hi, sh_sv
                        )
                        var w02 = _decode_weight_gpu[USE_LUT64](
                            s0[2], a0, a1, lut_lo, lut_hi, sh_sv
                        )
                        var w03 = _decode_weight_gpu[USE_LUT64](
                            s0[3], a0, a1, lut_lo, lut_hi, sh_sv
                        )

                        var w10 = Float32(0.0)
                        var w11 = Float32(0.0)
                        var w12 = Float32(0.0)
                        var w13 = Float32(0.0)
                        if has_r1:
                            var s1 = _unpack_4syms_u32[BITS](lo1, u_mask)
                            w10 = _decode_weight_gpu[USE_LUT64](
                                s1[0], a0, a1, lut_lo, lut_hi, sh_sv
                            )
                            w11 = _decode_weight_gpu[USE_LUT64](
                                s1[1], a0, a1, lut_lo, lut_hi, sh_sv
                            )
                            w12 = _decode_weight_gpu[USE_LUT64](
                                s1[2], a0, a1, lut_lo, lut_hi, sh_sv
                            )
                            w13 = _decode_weight_gpu[USE_LUT64](
                                s1[3], a0, a1, lut_lo, lut_hi, sh_sv
                            )

                        var w20 = Float32(0.0)
                        var w21 = Float32(0.0)
                        var w22 = Float32(0.0)
                        var w23 = Float32(0.0)
                        if has_r2:
                            var s2 = _unpack_4syms_u32[BITS](lo2, u_mask)
                            w20 = _decode_weight_gpu[USE_LUT64](
                                s2[0], a0, a1, lut_lo, lut_hi, sh_sv
                            )
                            w21 = _decode_weight_gpu[USE_LUT64](
                                s2[1], a0, a1, lut_lo, lut_hi, sh_sv
                            )
                            w22 = _decode_weight_gpu[USE_LUT64](
                                s2[2], a0, a1, lut_lo, lut_hi, sh_sv
                            )
                            w23 = _decode_weight_gpu[USE_LUT64](
                                s2[3], a0, a1, lut_lo, lut_hi, sh_sv
                            )

                        var w30 = Float32(0.0)
                        var w31 = Float32(0.0)
                        var w32 = Float32(0.0)
                        var w33 = Float32(0.0)
                        if has_r3:
                            var s3 = _unpack_4syms_u32[BITS](lo3, u_mask)
                            w30 = _decode_weight_gpu[USE_LUT64](
                                s3[0], a0, a1, lut_lo, lut_hi, sh_sv
                            )
                            w31 = _decode_weight_gpu[USE_LUT64](
                                s3[1], a0, a1, lut_lo, lut_hi, sh_sv
                            )
                            w32 = _decode_weight_gpu[USE_LUT64](
                                s3[2], a0, a1, lut_lo, lut_hi, sh_sv
                            )
                            w33 = _decode_weight_gpu[USE_LUT64](
                                s3[3], a0, a1, lut_lo, lut_hi, sh_sv
                            )

                        comptime for k in range(M_CHUNK):
                            if k < m_cnt:
                                var xv = _load_x_pdl_safe[4](
                                    x_mut, (m_base + k) * padded_in + col_off + c
                                )
                                dot0[k] += (
                                    xv[0] * w00 + xv[1] * w01 + xv[2] * w02 + xv[3] * w03
                                )
                                if has_r1:
                                    dot1[k] += (
                                        xv[0] * w10 + xv[1] * w11 + xv[2] * w12 + xv[3] * w13
                                    )
                                if has_r2:
                                    dot2[k] += (
                                        xv[0] * w20 + xv[1] * w21 + xv[2] * w22 + xv[3] * w23
                                    )
                                if has_r3:
                                    dot3[k] += (
                                        xv[0] * w30 + xv[1] * w31 + xv[2] * w32 + xv[3] * w33
                                    )
                        c += 4

                    acc0 += dot0 * scale
                    if has_r1:
                        acc1 += dot1 * scale
                    if has_r2:
                        acc2 += dot2 * scale
                    if has_r3:
                        acc3 += dot3 * scale

            barrier()
            g_base += STAGE_TILES

        # Register-only warp-shuffle reduction (zero barriers, zero shared memory).
        if valid_p:
            var red0 = _warp_reduce_sum_vec[M_CHUNK](acc0)
            comptime if FUSE_SWIGLU:
                var red1 = _warp_reduce_sum_vec[M_CHUNK](acc1)
                if lane == 0:
                    comptime if TILE_ROWS == 2:
                        if p < out_half:
                            var fused0 = _swiglu_epilogue_reg[M_CHUNK](red0, red1)
                            comptime for k in range(M_CHUNK):
                                if k < m_cnt:
                                    y_out.unsafe_store(
                                        (m_base + k) * out_half + p, fused0[k]
                                    )
                    else:
                        var out_row0 = p * 2
                        if out_row0 < out_half:
                            var fused0 = _swiglu_epilogue_reg[M_CHUNK](red0, red1)
                            comptime for k in range(M_CHUNK):
                                if k < m_cnt:
                                    y_out.unsafe_store(
                                        (m_base + k) * out_half + out_row0, fused0[k]
                                    )
                comptime if TILE_ROWS == 4:
                    var red2 = _warp_reduce_sum_vec[M_CHUNK](acc2)
                    var red3 = _warp_reduce_sum_vec[M_CHUNK](acc3)
                    if lane == 0:
                        var out_row1 = p * 2 + 1
                        if out_row1 < out_half:
                            var fused1 = _swiglu_epilogue_reg[M_CHUNK](red2, red3)
                            comptime for k in range(M_CHUNK):
                                if k < m_cnt:
                                    y_out.unsafe_store(
                                        (m_base + k) * out_half + out_row1, fused1[k]
                                    )
            else:
                if lane == 0:
                    comptime for k in range(M_CHUNK):
                        if k < m_cnt:
                            y_out.unsafe_store(
                                (m_base + k) * out_features + row_base, red0[k]
                            )
                if has_r1:
                    var red1 = _warp_reduce_sum_vec[M_CHUNK](acc1)
                    if lane == 0:
                        comptime for k in range(M_CHUNK):
                            if k < m_cnt:
                                y_out.unsafe_store(
                                    (m_base + k) * out_features + row_base + 1, red1[k]
                                )
                comptime if TILE_ROWS == 4:
                    if has_r2:
                        var red2 = _warp_reduce_sum_vec[M_CHUNK](acc2)
                        if lane == 0:
                            comptime for k in range(M_CHUNK):
                                if k < m_cnt:
                                    y_out.unsafe_store(
                                        (m_base + k) * out_features + row_base + 2, red2[k]
                                    )
                    if has_r3:
                        var red3 = _warp_reduce_sum_vec[M_CHUNK](acc3)
                        if lane == 0:
                            comptime for k in range(M_CHUNK):
                                if k < m_cnt:
                                    y_out.unsafe_store(
                                        (m_base + k) * out_features + row_base + 3, red3[k]
                                    )

        m_base += M_CHUNK


@always_inline
def _gemv_m1_gpu_body[
    TILE_ROWS: Int,
    SUBSPACE_DIM: Int,
    BITS: Int,
    USE_LUT64: Bool,
    FUSE_SWIGLU: Bool,
    m_sv: MutOrigin,
    m_p: MutOrigin,
](
    x_mut: Pointer[Float32, MutAnyOrigin],
    packed_u32: Pointer[UInt32, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    sh_sv: Pointer[Float32, m_sv, address_space=AddressSpace.SHARED],
    sh_packed: Pointer[UInt32, m_p, address_space=AddressSpace.SHARED],
    y_out: Pointer[Float32, MutAnyOrigin],
    lut_lo: Float32,
    lut_hi: Float32,
    a0: UInt32,
    a1: UInt32,
    w: Int,
    lane: Int,
    p: Int,
    valid_p: Bool,
    batch_m: Int,
    out_features: Int,
    padded_in: Int,
    trellis_depth: Int,
):
    if batch_m == 1:
        _gemv_m_chunk_gpu[TILE_ROWS, SUBSPACE_DIM, BITS, 1, USE_LUT64, FUSE_SWIGLU](
            x_mut, packed_u32, tile_scales, sh_sv, sh_packed, y_out,
            lut_lo, lut_hi, a0, a1, w, lane, p, valid_p,
            batch_m, out_features, padded_in, trellis_depth,
        )
    elif batch_m <= 4:
        _gemv_m_chunk_gpu[TILE_ROWS, SUBSPACE_DIM, BITS, 4, USE_LUT64, FUSE_SWIGLU](
            x_mut, packed_u32, tile_scales, sh_sv, sh_packed, y_out,
            lut_lo, lut_hi, a0, a1, w, lane, p, valid_p,
            batch_m, out_features, padded_in, trellis_depth,
        )
    else:
        comptime if TILE_ROWS == 2:
            _gemv_m_chunk_gpu[TILE_ROWS, SUBSPACE_DIM, BITS, 8, USE_LUT64, FUSE_SWIGLU](
                x_mut, packed_u32, tile_scales, sh_sv, sh_packed, y_out,
                lut_lo, lut_hi, a0, a1, w, lane, p, valid_p,
                batch_m, out_features, padded_in, trellis_depth,
            )
        else:
            _gemv_m_chunk_gpu[TILE_ROWS, SUBSPACE_DIM, BITS, 4, USE_LUT64, FUSE_SWIGLU](
                x_mut, packed_u32, tile_scales, sh_sv, sh_packed, y_out,
                lut_lo, lut_hi, a0, a1, w, lane, p, valid_p,
                batch_m, out_features, padded_in, trellis_depth,
            )


@always_inline
def _gemv_m1_gpu_dispatch_bits[
    TILE_ROWS: Int,
    SUBSPACE_DIM: Int,
    USE_LUT64: Bool,
    FUSE_SWIGLU: Bool,
    m_sv: MutOrigin,
    m_p: MutOrigin,
](
    x_mut: Pointer[Float32, MutAnyOrigin],
    packed_u32: Pointer[UInt32, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    sh_sv: Pointer[Float32, m_sv, address_space=AddressSpace.SHARED],
    sh_packed: Pointer[UInt32, m_p, address_space=AddressSpace.SHARED],
    y_out: Pointer[Float32, MutAnyOrigin],
    lut_lo: Float32,
    lut_hi: Float32,
    a0: UInt32,
    a1: UInt32,
    w: Int,
    lane: Int,
    p: Int,
    valid_p: Bool,
    batch_m: Int,
    out_features: Int,
    padded_in: Int,
    bits: Int,
    trellis_depth: Int,
):
    if bits == 3:
        _gemv_m1_gpu_body[TILE_ROWS, SUBSPACE_DIM, 3, USE_LUT64, FUSE_SWIGLU](
            x_mut, packed_u32, tile_scales, sh_sv, sh_packed, y_out,
            lut_lo, lut_hi, a0, a1, w, lane, p, valid_p,
            batch_m, out_features, padded_in, trellis_depth,
        )
    elif bits == 4:
        _gemv_m1_gpu_body[TILE_ROWS, SUBSPACE_DIM, 4, USE_LUT64, FUSE_SWIGLU](
            x_mut, packed_u32, tile_scales, sh_sv, sh_packed, y_out,
            lut_lo, lut_hi, a0, a1, w, lane, p, valid_p,
            batch_m, out_features, padded_in, trellis_depth,
        )
    elif bits == 2:
        _gemv_m1_gpu_body[TILE_ROWS, SUBSPACE_DIM, 2, USE_LUT64, FUSE_SWIGLU](
            x_mut, packed_u32, tile_scales, sh_sv, sh_packed, y_out,
            lut_lo, lut_hi, a0, a1, w, lane, p, valid_p,
            batch_m, out_features, padded_in, trellis_depth,
        )
    elif bits == 1:
        _gemv_m1_gpu_body[TILE_ROWS, SUBSPACE_DIM, 1, USE_LUT64, FUSE_SWIGLU](
            x_mut, packed_u32, tile_scales, sh_sv, sh_packed, y_out,
            lut_lo, lut_hi, a0, a1, w, lane, p, valid_p,
            batch_m, out_features, padded_in, trellis_depth,
        )
    elif bits == 5:
        _gemv_m1_gpu_body[TILE_ROWS, SUBSPACE_DIM, 5, USE_LUT64, FUSE_SWIGLU](
            x_mut, packed_u32, tile_scales, sh_sv, sh_packed, y_out,
            lut_lo, lut_hi, a0, a1, w, lane, p, valid_p,
            batch_m, out_features, padded_in, trellis_depth,
        )
    else:
        _gemv_m1_gpu_body[TILE_ROWS, SUBSPACE_DIM, 6, USE_LUT64, FUSE_SWIGLU](
            x_mut, packed_u32, tile_scales, sh_sv, sh_packed, y_out,
            lut_lo, lut_hi, a0, a1, w, lane, p, valid_p,
            batch_m, out_features, padded_in, trellis_depth,
        )


def trellis_gemv_m1_gpu_kernel(
    x_rot: Pointer[Float32, ImmutAnyOrigin],
    packed: Pointer[UInt8, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    state_vals: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    batch_m_i64: Int64,
    out_n_i64: Int64,
    in_k_i64: Int64,
    sv_len_i64: Int64,
):
    """Warp-per-tile-row M=1..8 decode GEMV kernel with vec4 staging and PDL overlap.

    Grid: (ceil(total_blocks / 4),) where total_blocks = ceil(out_features / tile_rows).
    Block: (128,) threads = 4 warps, each warp owns one tile-row block p.
    cfg layout: [bits, trellis_depth, a0, a1, out_features, padded_in, subspace_dim].
    state_vals length: 64 for 2-register shuffle_idx LUT mode (any trellis_depth,
    including depth=12), or 1024 for pre-expanded shared-memory LUT mode (depth <= 10).
    """
    var bits = Int(cfg.unsafe_load(0))
    var trellis_depth = Int(cfg.unsafe_load(1))
    var a0 = UInt32(cfg.unsafe_load(2)) & UInt32(0xFFFF)
    var a1 = UInt32(cfg.unsafe_load(3)) & UInt32(0xFFFF)
    var cfg_out = Int(cfg.unsafe_load(4))
    var cfg_in = Int(cfg.unsafe_load(5))
    var subspace_dim = Int(cfg.unsafe_load(6))

    var batch_m = Int(batch_m_i64)
    var out_features = cfg_out if cfg_out > 0 else Int(out_n_i64)
    var padded_in = cfg_in if cfg_in > 0 else Int(in_k_i64)
    var sv_len = Int(sv_len_i64)
    var tile_rows = 256 // subspace_dim
    var total_blocks = (out_features + tile_rows - 1) // tile_rows

    var block_p_base = Int(block_idx.x) * GEMV_WARPS_PER_BLOCK
    if (
        block_p_base >= total_blocks
        or batch_m <= 0
        or out_features <= 0
        or padded_in <= 0
    ):
        return

    var sh_sv = stack_allocation[
        GEMV_STATE_TABLE_LEN, Float32, address_space=AddressSpace.SHARED
    ]()
    var sh_packed = stack_allocation[
        GEMV_BLOCK_PACKED_U32, UInt32, address_space=AddressSpace.SHARED
    ]()

    var tid = Int(thread_idx.x)
    var w = tid >> 5
    var lane = tid & 31
    var p = block_p_base + w
    var valid_p = p < total_blocks
    var packed_u32 = packed.unsafe_bitcast[UInt32]()

    # Prefetch static LUT / state table BEFORE waiting on dependent predecessor grid.
    var use_lut64 = (sv_len == GEMV_LUT64_LEN) or (trellis_depth > 10)
    var lut_lo = Float32(0.0)
    var lut_hi = Float32(0.0)
    if use_lut64:
        lut_lo = state_vals.unsafe_load(lane)
        lut_hi = state_vals.unsafe_load(lane + 32)
    else:
        for k in range(8):
            var s_idx = tid + k * GEMV_BLOCK_THREADS
            sh_sv.unsafe_store(s_idx, state_vals.unsafe_load(s_idx))
        barrier()

    # PDL wait + mutable-origin cast inhibits LLVM from hoisting ld.global.nc of x_rot.
    wait_on_dependent_grids()
    var x_mut = x_rot.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()

    if use_lut64:
        if subspace_dim == 128:
            _gemv_m1_gpu_dispatch_bits[2, 128, True, False](
                x_mut, packed_u32, tile_scales, sh_sv, sh_packed, y_out,
                lut_lo, lut_hi, a0, a1, w, lane, p, valid_p,
                batch_m, out_features, padded_in, bits, trellis_depth,
            )
        else:
            _gemv_m1_gpu_dispatch_bits[4, 64, True, False](
                x_mut, packed_u32, tile_scales, sh_sv, sh_packed, y_out,
                lut_lo, lut_hi, a0, a1, w, lane, p, valid_p,
                batch_m, out_features, padded_in, bits, trellis_depth,
            )
    else:
        if subspace_dim == 128:
            _gemv_m1_gpu_dispatch_bits[2, 128, False, False](
                x_mut, packed_u32, tile_scales, sh_sv, sh_packed, y_out,
                lut_lo, lut_hi, a0, a1, w, lane, p, valid_p,
                batch_m, out_features, padded_in, bits, trellis_depth,
            )
        else:
            _gemv_m1_gpu_dispatch_bits[4, 64, False, False](
                x_mut, packed_u32, tile_scales, sh_sv, sh_packed, y_out,
                lut_lo, lut_hi, a0, a1, w, lane, p, valid_p,
                batch_m, out_features, padded_in, bits, trellis_depth,
            )

    launch_dependent_grids()


def trellis_gemv_m1_swiglu_gpu_kernel(
    x_rot: Pointer[Float32, ImmutAnyOrigin],
    packed: Pointer[UInt8, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    state_vals: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    batch_m_i64: Int64,
    out_half_i64: Int64,
    in_k_i64: Int64,
    sv_len_i64: Int64,
):
    """Fused N-interleaved (gate, up) Trellis GEMV + register-only SwiGLU epilogue with PDL."""
    var bits = Int(cfg.unsafe_load(0))
    var trellis_depth = Int(cfg.unsafe_load(1))
    var a0 = UInt32(cfg.unsafe_load(2)) & UInt32(0xFFFF)
    var a1 = UInt32(cfg.unsafe_load(3)) & UInt32(0xFFFF)
    var cfg_out = Int(cfg.unsafe_load(4))
    var cfg_in = Int(cfg.unsafe_load(5))
    var subspace_dim = Int(cfg.unsafe_load(6))

    var batch_m = Int(batch_m_i64)
    var out_features = cfg_out if cfg_out > 0 else Int(out_half_i64) * 2
    var padded_in = cfg_in if cfg_in > 0 else Int(in_k_i64)
    var sv_len = Int(sv_len_i64)
    var tile_rows = 256 // subspace_dim
    var total_blocks = (out_features + tile_rows - 1) // tile_rows

    var block_p_base = Int(block_idx.x) * GEMV_WARPS_PER_BLOCK
    if (
        block_p_base >= total_blocks
        or batch_m <= 0
        or out_features <= 0
        or padded_in <= 0
    ):
        return

    var sh_sv = stack_allocation[
        GEMV_STATE_TABLE_LEN, Float32, address_space=AddressSpace.SHARED
    ]()
    var sh_packed = stack_allocation[
        GEMV_BLOCK_PACKED_U32, UInt32, address_space=AddressSpace.SHARED
    ]()

    var tid = Int(thread_idx.x)
    var w = tid >> 5
    var lane = tid & 31
    var p = block_p_base + w
    var valid_p = p < total_blocks
    var packed_u32 = packed.unsafe_bitcast[UInt32]()

    var use_lut64 = (sv_len == GEMV_LUT64_LEN) or (trellis_depth > 10)
    var lut_lo = Float32(0.0)
    var lut_hi = Float32(0.0)
    if use_lut64:
        lut_lo = state_vals.unsafe_load(lane)
        lut_hi = state_vals.unsafe_load(lane + 32)
    else:
        for k in range(8):
            var s_idx = tid + k * GEMV_BLOCK_THREADS
            sh_sv.unsafe_store(s_idx, state_vals.unsafe_load(s_idx))
        barrier()

    with PDL():
        var x_mut = x_rot.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        if use_lut64:
            if subspace_dim == 128:
                _gemv_m1_gpu_dispatch_bits[2, 128, True, True](
                    x_mut, packed_u32, tile_scales, sh_sv, sh_packed, y_out,
                    lut_lo, lut_hi, a0, a1, w, lane, p, valid_p,
                    batch_m, out_features, padded_in, bits, trellis_depth,
                )
            else:
                _gemv_m1_gpu_dispatch_bits[4, 64, True, True](
                    x_mut, packed_u32, tile_scales, sh_sv, sh_packed, y_out,
                    lut_lo, lut_hi, a0, a1, w, lane, p, valid_p,
                    batch_m, out_features, padded_in, bits, trellis_depth,
                )
        else:
            if subspace_dim == 128:
                _gemv_m1_gpu_dispatch_bits[2, 128, False, True](
                    x_mut, packed_u32, tile_scales, sh_sv, sh_packed, y_out,
                    lut_lo, lut_hi, a0, a1, w, lane, p, valid_p,
                    batch_m, out_features, padded_in, bits, trellis_depth,
                )
            else:
                _gemv_m1_gpu_dispatch_bits[4, 64, False, True](
                    x_mut, packed_u32, tile_scales, sh_sv, sh_packed, y_out,
                    lut_lo, lut_hi, a0, a1, w, lane, p, valid_p,
                    batch_m, out_features, padded_in, bits, trellis_depth,
                )


def _gemv_m1_cpu_body[
    TILE_ROWS: Int, SUBSPACE_DIM: Int, USE_LUT64: Bool, FUSE_SWIGLU: Bool = False
](
    x_rot: Pointer[Float32, ImmutAnyOrigin],
    packed: Pointer[UInt8, ImmutAnyOrigin],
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
    var n_groups = padded_in // SUBSPACE_DIM
    var out_half = out_features >> 1
    var total_blocks = (out_features + TILE_ROWS - 1) // TILE_ROWS
    var total_bits = 256 * bits
    var bytes_per_tile = total_bits >> 3
    var m_bits = trellis_depth - bits
    var u_mask = UInt32((1 << trellis_depth) - 1)
    var need4 = m_bits + 4 * bits

    for p in range(total_blocks):
        var row_base = p * TILE_ROWS
        if batch_m == 1:
            var parts = SIMD[DType.float32, TILE_ROWS](0.0)
            for g in range(n_groups):
                var tile_idx = p * n_groups + g
                var scale = tile_scales.unsafe_load(tile_idx)
                var tptr = packed.unsafe_offset(tile_idx * bytes_per_tile)
                var xm = x_rot.unsafe_offset(g * SUBSPACE_DIM)

                var state = (
                    _gemv_read_bits_le(tptr, total_bits - m_bits, m_bits)
                    if m_bits > 0
                    else 0
                )
                var bitbuf = UInt64(state)
                var avail = m_bits
                var byte_pos = 0

                comptime for rr in range(TILE_ROWS):
                    if row_base + rr < out_features:
                        var dot0 = Float32(0.0)
                        var dot1 = Float32(0.0)
                        var c = 0
                        while c < SUBSPACE_DIM:
                            if avail < need4:
                                if byte_pos + 4 <= bytes_per_tile and avail <= 32:
                                    var w32 = (
                                        UInt64(tptr.unsafe_load(byte_pos))
                                        | (
                                            UInt64(tptr.unsafe_load(byte_pos + 1))
                                            << UInt64(8)
                                        )
                                        | (
                                            UInt64(tptr.unsafe_load(byte_pos + 2))
                                            << UInt64(16)
                                        )
                                        | (
                                            UInt64(tptr.unsafe_load(byte_pos + 3))
                                            << UInt64(24)
                                        )
                                    )
                                    bitbuf |= w32 << UInt64(avail)
                                    avail += 32
                                    byte_pos += 4
                                else:
                                    while avail < need4 and byte_pos < bytes_per_tile:
                                        bitbuf |= (
                                            UInt64(tptr.unsafe_load(byte_pos))
                                            << UInt64(avail)
                                        )
                                        avail += 8
                                        byte_pos += 1
                            var xv = xm.unsafe_load[width=4](c)
                            var lo32 = UInt32(bitbuf)
                            bitbuf >>= UInt64(4 * bits)
                            avail -= 4 * bits

                            dot0 += xv[0] * _decode_weight_cpu[USE_LUT64](
                                lo32 & u_mask, a0, a1, state_vals
                            )
                            dot1 += xv[1] * _decode_weight_cpu[USE_LUT64](
                                (lo32 >> UInt32(bits)) & u_mask, a0, a1, state_vals
                            )
                            dot0 += xv[2] * _decode_weight_cpu[USE_LUT64](
                                (lo32 >> UInt32(2 * bits)) & u_mask, a0, a1, state_vals
                            )
                            dot1 += xv[3] * _decode_weight_cpu[USE_LUT64](
                                (lo32 >> UInt32(3 * bits)) & u_mask, a0, a1, state_vals
                            )
                            c += 4
                        parts[rr] += (dot0 + dot1) * scale

            comptime if FUSE_SWIGLU:
                comptime if TILE_ROWS == 2:
                    if p < out_half:
                        y_out.unsafe_store(p, _silu_f32(parts[0]) * parts[1])
                else:
                    if p * 2 < out_half:
                        y_out.unsafe_store(p * 2, _silu_f32(parts[0]) * parts[1])
                    if p * 2 + 1 < out_half:
                        y_out.unsafe_store(p * 2 + 1, _silu_f32(parts[2]) * parts[3])
            else:
                comptime for rr in range(TILE_ROWS):
                    if row_base + rr < out_features:
                        y_out.unsafe_store(row_base + rr, parts[rr])
        else:
            var m_base = 0
            while m_base < batch_m:
                var m_cnt = batch_m - m_base
                if m_cnt > GEMV_MAX_M_CHUNK:
                    m_cnt = GEMV_MAX_M_CHUNK

                var acc0 = SIMD[DType.float32, GEMV_MAX_M_CHUNK](0.0)
                var acc1 = SIMD[DType.float32, GEMV_MAX_M_CHUNK](0.0)
                var acc2 = SIMD[DType.float32, GEMV_MAX_M_CHUNK](0.0)
                var acc3 = SIMD[DType.float32, GEMV_MAX_M_CHUNK](0.0)

                for g in range(n_groups):
                    var tile_idx = p * n_groups + g
                    var scale = tile_scales.unsafe_load(tile_idx)
                    var tptr = packed.unsafe_offset(tile_idx * bytes_per_tile)
                    var col_off = g * SUBSPACE_DIM

                    var state = (
                        _gemv_read_bits_le(tptr, total_bits - m_bits, m_bits)
                        if m_bits > 0
                        else 0
                    )
                    var bitbuf = UInt64(state)
                    var avail = m_bits
                    var byte_pos = 0

                    comptime for rr in range(TILE_ROWS):
                        if row_base + rr < out_features:
                            var dots = SIMD[DType.float32, GEMV_MAX_M_CHUNK](0.0)
                            var c = 0
                            while c < SUBSPACE_DIM:
                                if avail < need4:
                                    if byte_pos + 4 <= bytes_per_tile and avail <= 32:
                                        var w32 = (
                                            UInt64(tptr.unsafe_load(byte_pos))
                                            | (
                                                UInt64(tptr.unsafe_load(byte_pos + 1))
                                                << UInt64(8)
                                            )
                                            | (
                                                UInt64(tptr.unsafe_load(byte_pos + 2))
                                                << UInt64(16)
                                            )
                                            | (
                                                UInt64(tptr.unsafe_load(byte_pos + 3))
                                                << UInt64(24)
                                            )
                                        )
                                        bitbuf |= w32 << UInt64(avail)
                                        avail += 32
                                        byte_pos += 4
                                    else:
                                        while (
                                            avail < need4
                                            and byte_pos < bytes_per_tile
                                        ):
                                            bitbuf |= (
                                                UInt64(tptr.unsafe_load(byte_pos))
                                                << UInt64(avail)
                                            )
                                            avail += 8
                                            byte_pos += 1
                                var lo32 = UInt32(bitbuf)
                                bitbuf >>= UInt64(4 * bits)
                                avail -= 4 * bits

                                var w0 = _decode_weight_cpu[USE_LUT64](
                                    lo32 & u_mask, a0, a1, state_vals
                                )
                                var w1 = _decode_weight_cpu[USE_LUT64](
                                    (lo32 >> UInt32(bits)) & u_mask, a0, a1, state_vals
                                )
                                var w2 = _decode_weight_cpu[USE_LUT64](
                                    (lo32 >> UInt32(2 * bits)) & u_mask, a0, a1, state_vals
                                )
                                var w3 = _decode_weight_cpu[USE_LUT64](
                                    (lo32 >> UInt32(3 * bits)) & u_mask, a0, a1, state_vals
                                )

                                comptime for k in range(GEMV_MAX_M_CHUNK):
                                    if k < m_cnt:
                                        var xv = x_rot.unsafe_load[width=4](
                                            (m_base + k) * padded_in + col_off + c
                                        )
                                        dots[k] += (
                                            xv[0] * w0
                                            + xv[1] * w1
                                            + xv[2] * w2
                                            + xv[3] * w3
                                        )
                                c += 4

                            dots *= scale
                            comptime if rr == 0:
                                acc0 += dots
                            elif rr == 1:
                                acc1 += dots
                            elif rr == 2:
                                acc2 += dots
                            else:
                                acc3 += dots

                comptime if FUSE_SWIGLU:
                    var fused0 = _swiglu_epilogue_reg[GEMV_MAX_M_CHUNK](acc0, acc1)
                    comptime if TILE_ROWS == 2:
                        if p < out_half:
                            comptime for k in range(GEMV_MAX_M_CHUNK):
                                if k < m_cnt:
                                    y_out.unsafe_store(
                                        (m_base + k) * out_half + p, fused0[k]
                                    )
                    else:
                        if p * 2 < out_half:
                            comptime for k in range(GEMV_MAX_M_CHUNK):
                                if k < m_cnt:
                                    y_out.unsafe_store(
                                        (m_base + k) * out_half + p * 2, fused0[k]
                                    )
                        if p * 2 + 1 < out_half:
                            var fused1 = _swiglu_epilogue_reg[GEMV_MAX_M_CHUNK](acc2, acc3)
                            comptime for k in range(GEMV_MAX_M_CHUNK):
                                if k < m_cnt:
                                    y_out.unsafe_store(
                                        (m_base + k) * out_half + p * 2 + 1, fused1[k]
                                    )
                else:
                    comptime for rr in range(TILE_ROWS):
                        if row_base + rr < out_features:
                            var v = acc0
                            comptime if rr == 1:
                                v = acc1
                            elif rr == 2:
                                v = acc2
                            elif rr == 3:
                                v = acc3
                            comptime for k in range(GEMV_MAX_M_CHUNK):
                                if k < m_cnt:
                                    y_out.unsafe_store(
                                        (m_base + k) * out_features + row_base + rr,
                                        v[k],
                                    )

                m_base += GEMV_MAX_M_CHUNK


def _trellis_gemv_m1_cpu(
    x_rot: Pointer[Float32, ImmutAnyOrigin],
    packed: Pointer[UInt8, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    state_vals: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    batch_m: Int,
    sv_len: Int = GEMV_STATE_TABLE_LEN,
):
    var bits = Int(cfg.unsafe_load(0))
    var trellis_depth = Int(cfg.unsafe_load(1))
    var a0 = UInt32(cfg.unsafe_load(2)) & UInt32(0xFFFF)
    var a1 = UInt32(cfg.unsafe_load(3)) & UInt32(0xFFFF)
    var out_features = Int(cfg.unsafe_load(4))
    var padded_in = Int(cfg.unsafe_load(5))
    var subspace_dim = Int(cfg.unsafe_load(6))
    if batch_m <= 0 or out_features <= 0 or padded_in <= 0:
        return

    var use_lut64 = (sv_len == GEMV_LUT64_LEN) or (trellis_depth > 10)
    if use_lut64:
        if subspace_dim == 128:
            _gemv_m1_cpu_body[2, 128, True](
                x_rot, packed, tile_scales, state_vals, y_out,
                batch_m, out_features, padded_in, bits, trellis_depth, a0, a1,
            )
        else:
            _gemv_m1_cpu_body[4, 64, True](
                x_rot, packed, tile_scales, state_vals, y_out,
                batch_m, out_features, padded_in, bits, trellis_depth, a0, a1,
            )
    else:
        if subspace_dim == 128:
            _gemv_m1_cpu_body[2, 128, False](
                x_rot, packed, tile_scales, state_vals, y_out,
                batch_m, out_features, padded_in, bits, trellis_depth, a0, a1,
            )
        else:
            _gemv_m1_cpu_body[4, 64, False](
                x_rot, packed, tile_scales, state_vals, y_out,
                batch_m, out_features, padded_in, bits, trellis_depth, a0, a1,
            )


@export("mate_trellis_gemv_m1_cpu")
def mate_trellis_gemv_m1_cpu(
    y_out: Pointer[Float32, MutAnyOrigin],
    x_rot: Pointer[Float32, ImmutAnyOrigin],
    packed: Pointer[UInt8, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    state_vals: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
    batch_m: Int,
) abi("C"):
    """Standalone C-ABI CPU entrypoint matching mate_trellis_gemv_m1 tensor layout."""
    var trellis_depth = Int(cfg.unsafe_load(1))
    var sv_len = GEMV_LUT64_LEN if trellis_depth > 10 else GEMV_STATE_TABLE_LEN
    _trellis_gemv_m1_cpu(
        x_rot, packed, tile_scales, state_vals, cfg, y_out, batch_m, sv_len
    )


@extensibility.register("mate_trellis_gemv_m1")
struct MateTrellisGemvM1Op:
    @staticmethod
    def execute[
        target: StaticString,
    ](
        y_out: Some[Output & Tensor & TileTensorable],
        x_rot: Some[Input & Tensor & TileTensorable],
        packed: Some[Input & Tensor & TileTensorable],
        tile_scales: Some[Input & Tensor & TileTensorable],
        state_vals: Some[Input & Tensor & TileTensorable],
        cfg: Some[Input & Tensor & TileTensorable],
        ctx: DeviceContext,
    ) raises:
        var y_t = y_out.to_tile_tensor()
        var x_t = x_rot.to_tile_tensor()
        var w_t = packed.to_tile_tensor()
        var ts_t = tile_scales.to_tile_tensor()
        var sv_t = state_vals.to_tile_tensor()
        var cfg_t = cfg.to_tile_tensor()

        var batch_m = Int(y_t.dim[0]())
        var out_features = Int(y_t.dim[1]())
        var padded_in = Int(x_t.dim[1]())
        var total_tiles = Int(ts_t.dim[0]())
        var sv_len = Int(sv_t.dim[0]())
        if batch_m == 0 or out_features == 0 or padded_in == 0:
            return

        var y_ptr = y_t.ptr.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]().unsafe_bitcast[Float32]()
        var x_ptr = x_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var w_ptr = w_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[UInt8]()
        var ts_ptr = ts_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var sv_ptr = sv_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var cfg_ptr = cfg_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Int32]()

        comptime if is_cpu[target]():
            _trellis_gemv_m1_cpu(
                x_ptr, w_ptr, ts_ptr, sv_ptr, cfg_ptr, y_ptr, batch_m, sv_len
            )
        elif is_gpu[target]():
            var blocks_64 = (out_features + 3) // 4
            var blocks_128 = (out_features + 1) // 2
            var total_blocks_est = blocks_128
            if (padded_in & 127) != 0:
                total_blocks_est = blocks_64
            else:
                var tiles_64 = blocks_64 * (padded_in // 64)
                var tiles_128 = blocks_128 * (padded_in // 128)
                if total_tiles == tiles_64 and total_tiles != tiles_128:
                    total_blocks_est = blocks_64

            var grid_blocks = (total_blocks_est + GEMV_WARPS_PER_BLOCK - 1) // GEMV_WARPS_PER_BLOCK
            ctx.enqueue_function[trellis_gemv_m1_gpu_kernel](
                x_ptr,
                w_ptr,
                ts_ptr,
                sv_ptr,
                cfg_ptr,
                y_ptr,
                Int64(batch_m),
                Int64(out_features),
                Int64(padded_in),
                Int64(sv_len),
                grid_dim=(grid_blocks,),
                block_dim=(GEMV_BLOCK_THREADS,),
            )


def _trellis_gemv_m1_swiglu_cpu(
    x_rot: Pointer[Float32, ImmutAnyOrigin],
    packed: Pointer[UInt8, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    state_vals: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    batch_m: Int,
    sv_len: Int = GEMV_STATE_TABLE_LEN,
):
    var bits = Int(cfg.unsafe_load(0))
    var trellis_depth = Int(cfg.unsafe_load(1))
    var a0 = UInt32(cfg.unsafe_load(2)) & UInt32(0xFFFF)
    var a1 = UInt32(cfg.unsafe_load(3)) & UInt32(0xFFFF)
    var out_features = Int(cfg.unsafe_load(4))
    var padded_in = Int(cfg.unsafe_load(5))
    var subspace_dim = Int(cfg.unsafe_load(6))
    if batch_m <= 0 or out_features <= 0 or padded_in <= 0:
        return

    var use_lut64 = (sv_len == GEMV_LUT64_LEN) or (trellis_depth > 10)
    if use_lut64:
        if subspace_dim == 128:
            _gemv_m1_cpu_body[2, 128, True, True](
                x_rot, packed, tile_scales, state_vals, y_out,
                batch_m, out_features, padded_in, bits, trellis_depth, a0, a1,
            )
        else:
            _gemv_m1_cpu_body[4, 64, True, True](
                x_rot, packed, tile_scales, state_vals, y_out,
                batch_m, out_features, padded_in, bits, trellis_depth, a0, a1,
            )
    else:
        if subspace_dim == 128:
            _gemv_m1_cpu_body[2, 128, False, True](
                x_rot, packed, tile_scales, state_vals, y_out,
                batch_m, out_features, padded_in, bits, trellis_depth, a0, a1,
            )
        else:
            _gemv_m1_cpu_body[4, 64, False, True](
                x_rot, packed, tile_scales, state_vals, y_out,
                batch_m, out_features, padded_in, bits, trellis_depth, a0, a1,
            )


@export("mate_trellis_gemv_m1_swiglu_cpu")
def mate_trellis_gemv_m1_swiglu_cpu(
    y_out: Pointer[Float32, MutAnyOrigin],
    x_rot: Pointer[Float32, ImmutAnyOrigin],
    packed: Pointer[UInt8, ImmutAnyOrigin],
    tile_scales: Pointer[Float32, ImmutAnyOrigin],
    state_vals: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
    batch_m: Int,
) abi("C"):
    """Standalone C-ABI CPU entrypoint for N-interleaved fused SwiGLU Trellis GEMV."""
    var trellis_depth = Int(cfg.unsafe_load(1))
    var sv_len = GEMV_LUT64_LEN if trellis_depth > 10 else GEMV_STATE_TABLE_LEN
    _trellis_gemv_m1_swiglu_cpu(
        x_rot, packed, tile_scales, state_vals, cfg, y_out, batch_m, sv_len
    )


@export("mate_gemv_splitk_partition_cpu")
def mate_gemv_splitk_partition_cpu(
    out_ranges: Pointer[Int32, MutAnyOrigin],
    out_meta: Pointer[Int32, MutAnyOrigin],
    n_groups: Int,
    max_partitions: Int,
) abi("C"):
    """Verify CUDA-graph-safe SplitKPartition ranges and early-exit flags via C-ABI."""
    var part = SplitKPartition.compute(n_groups, max_partitions)
    out_meta.unsafe_store(0, part.max_num_partitions)
    out_meta.unsafe_store(1, part.active_partitions)
    out_meta.unsafe_store(2, part.groups_per_partition)
    for p_idx in range(Int(part.max_num_partitions)):
        var active = Int32(1) if part.is_active(p_idx) else Int32(0)
        var rng = part.group_range(p_idx, n_groups)
        out_ranges.unsafe_store(p_idx * 3 + 0, active)
        out_ranges.unsafe_store(p_idx * 3 + 1, Int32(rng[0]))
        out_ranges.unsafe_store(p_idx * 3 + 2, Int32(rng[1]))


@extensibility.register("mate_trellis_gemv_m1_swiglu")
struct MateTrellisGemvM1SwiGLUOp:
    @staticmethod
    def execute[
        target: StaticString,
    ](
        y_out: Some[Output & Tensor & TileTensorable],
        x_rot: Some[Input & Tensor & TileTensorable],
        packed: Some[Input & Tensor & TileTensorable],
        tile_scales: Some[Input & Tensor & TileTensorable],
        state_vals: Some[Input & Tensor & TileTensorable],
        cfg: Some[Input & Tensor & TileTensorable],
        ctx: DeviceContext,
    ) raises:
        var y_t = y_out.to_tile_tensor()
        var x_t = x_rot.to_tile_tensor()
        var w_t = packed.to_tile_tensor()
        var ts_t = tile_scales.to_tile_tensor()
        var sv_t = state_vals.to_tile_tensor()
        var cfg_t = cfg.to_tile_tensor()

        var batch_m = Int(y_t.dim[0]())
        var out_half = Int(y_t.dim[1]())
        var padded_in = Int(x_t.dim[1]())
        var total_tiles = Int(ts_t.dim[0]())
        var sv_len = Int(sv_t.dim[0]())
        if batch_m == 0 or out_half == 0 or padded_in == 0:
            return

        var y_ptr = y_t.ptr.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]().unsafe_bitcast[Float32]()
        var x_ptr = x_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var w_ptr = w_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[UInt8]()
        var ts_ptr = ts_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var sv_ptr = sv_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var cfg_ptr = cfg_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Int32]()

        comptime if is_cpu[target]():
            _trellis_gemv_m1_swiglu_cpu(
                x_ptr, w_ptr, ts_ptr, sv_ptr, cfg_ptr, y_ptr, batch_m, sv_len
            )
        elif is_gpu[target]():
            var out_features = out_half * 2
            var blocks_64 = (out_features + 3) // 4
            var blocks_128 = (out_features + 1) // 2
            var total_blocks_est = blocks_128
            if (padded_in & 127) != 0:
                total_blocks_est = blocks_64
            else:
                var tiles_64 = blocks_64 * (padded_in // 64)
                var tiles_128 = blocks_128 * (padded_in // 128)
                if total_tiles == tiles_64 and total_tiles != tiles_128:
                    total_blocks_est = blocks_64

            var grid_blocks = (total_blocks_est + GEMV_WARPS_PER_BLOCK - 1) // GEMV_WARPS_PER_BLOCK
            ctx.enqueue_function[trellis_gemv_m1_swiglu_gpu_kernel](
                x_ptr,
                w_ptr,
                ts_ptr,
                sv_ptr,
                cfg_ptr,
                y_ptr,
                Int64(batch_m),
                Int64(out_half),
                Int64(padded_in),
                Int64(sv_len),
                grid_dim=(grid_blocks,),
                block_dim=(GEMV_BLOCK_THREADS,),
            )

