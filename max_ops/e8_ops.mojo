"""Hardware-agnostic Mojo GPU + CPU fused E8 nested-lattice KV decode attention for MAX 26.7.

Compile and load through Modular MAX (`max.experimental.torch.CustomOpLibrary`)
on NVIDIA CUDA, AMD ROCm, Apple Metal, or CPU for zero-copy PyTorch dispatch.
Core E8 nearest-point decoding and bit-unpacking match `mate/e8_kv.py` and `mojo/e8_kv.mojo`.
"""
import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from max.gpu import block_idx, thread_idx, barrier
from max.gpu.host import DeviceContext
from max.gpu.host.info import is_cpu, is_gpu
from max.gpu.memory import AddressSpace
from max.gpu.primitives.warp import shuffle_xor
from std.math import exp, round
from std.memory import Pointer, stack_allocation
from max.gpu.intrinsics import byte_permute, lop
from max.gpu.primitives.grid_controls import (
    PDL,
    PDLLevel,
    launch_dependent_grids,
    wait_on_dependent_grids,
)


comptime E8_V_SKIP_THRESHOLD = Float32(-11.5)


@fieldwise_init
struct E8SplitKPartition(Copyable, Movable, TrivialRegisterPassable):
    """CUDA-graph-safe static-grid split-K partition descriptor for E8 decode attention."""
    var max_num_partitions: Int32
    var active_partitions: Int32
    var tokens_per_partition: Int32

    @staticmethod
    def compute(seq_len: Int, max_partitions: Int) -> E8SplitKPartition:
        var mp = max_partitions if max_partitions > 0 else 1
        if seq_len <= 0:
            return E8SplitKPartition(Int32(mp), Int32(0), Int32(0))
        var ap = seq_len if seq_len < mp else mp
        var tpp = (seq_len + ap - 1) // ap
        var actual_ap = (seq_len + tpp - 1) // tpp
        return E8SplitKPartition(Int32(mp), Int32(actual_ap), Int32(tpp))

    @always_inline
    def is_active(self, part_idx: Int) -> Bool:
        return part_idx >= 0 and part_idx < Int(self.active_partitions)

    @always_inline
    def token_range(self, part_idx: Int, seq_len: Int) -> Tuple[Int, Int]:
        if not self.is_active(part_idx):
            return (seq_len, seq_len)
        var start = part_idx * Int(self.tokens_per_partition)
        var end = start + Int(self.tokens_per_partition)
        if end > seq_len:
            end = seq_len
        return (start, end)


@fieldwise_init
struct E8WorkspaceView(Copyable, Movable, TrivialRegisterPassable):
    """Non-owning CUDA-graph-safe view over pre-allocated split-K partial (out, m, l) buffers."""
    var partial_out: Pointer[Float32, MutUntrackedOrigin]
    var partial_m: Pointer[Float32, MutUntrackedOrigin]
    var partial_l: Pointer[Float32, MutUntrackedOrigin]
    var max_partitions: Int32
    var dim: Int32

    @always_inline
    def meta_offset(self, q_head_idx: Int, part_idx: Int) -> Int:
        return q_head_idx * Int(self.max_partitions) + part_idx

    @always_inline
    def out_offset(self, q_head_idx: Int, part_idx: Int) -> Int:
        return (q_head_idx * Int(self.max_partitions) + part_idx) * Int(self.dim)


@always_inline
def _load_u16[o: Origin](p: Pointer[UInt8, o], off: Int) -> UInt32:
    var b0 = UInt32(p.unsafe_load(off))
    var b1 = UInt32(p.unsafe_load(off + 1))
    return b0 | (b1 << UInt32(8))


@always_inline
def _load_u24[o: Origin](p: Pointer[UInt8, o], off: Int) -> UInt32:
    var b0 = UInt32(p.unsafe_load(off))
    var b1 = UInt32(p.unsafe_load(off + 1))
    var b2 = UInt32(p.unsafe_load(off + 2))
    return b0 | (b1 << UInt32(8)) | (b2 << UInt32(16))


@always_inline
def _load_u32[o: Origin](p: Pointer[UInt8, o], off: Int) -> UInt32:
    var b0 = UInt32(p.unsafe_load(off))
    var b1 = UInt32(p.unsafe_load(off + 1))
    var b2 = UInt32(p.unsafe_load(off + 2))
    var b3 = UInt32(p.unsafe_load(off + 3))
    return b0 | (b1 << UInt32(8)) | (b2 << UInt32(16)) | (b3 << UInt32(24))


@always_inline
def _load_u32_aligned[o: Origin](p: Pointer[UInt8, o], off: Int) -> UInt32:
    """Coalesced 32-bit word load for 4-byte aligned E8 32-bpb blocks."""
    if (off & 3) == 0:
        return p.unsafe_bitcast[UInt32]().unsafe_load(off >> 2)
    return _load_u32(p, off)


@always_inline
def _unpack_e8_prmt_lop(
    w_lo: UInt32, w_hi: UInt32, byte_off: Int, mask: UInt32
) -> UInt32:
    """Extract unaligned 16/24-bit E8 code via PTX byte_permute (prmt) and lop3 AND-mask."""
    var s = UInt32(byte_off & 3)
    var sel = s | ((s + UInt32(1)) << UInt32(4)) | ((s + UInt32(2)) << UInt32(8)) | ((s + UInt32(3)) << UInt32(12))
    var aligned = byte_permute(w_lo, w_hi, sel)
    return lop[0xC0](aligned, mask, UInt32(0))


@always_inline
def _strict_mulf(a: Float32, b: Float32) -> Float32:
    """IEEE-754 FP32 multiply without FMA contraction across CPU/CUDA/ROCm/Metal."""
    var af = __mlir_op.`pop.cast_to_builtin`[_type=__mlir_type.f32](a._mlir_value)
    var bf = __mlir_op.`pop.cast_to_builtin`[_type=__mlir_type.f32](b._mlir_value)
    var r = __mlir_op.`llvm.fmul`[_type=__mlir_type.f32](af, bf)
    return Float32(
        mlir_value=__mlir_op.`pop.cast_from_builtin`[_type=type_of(a._mlir_value)](r)
    )


@always_inline
def _strict_addf(a: Float32, b: Float32) -> Float32:
    """IEEE-754 FP32 add without FMA contraction across CPU/CUDA/ROCm/Metal."""
    var af = __mlir_op.`pop.cast_to_builtin`[_type=__mlir_type.f32](a._mlir_value)
    var bf = __mlir_op.`pop.cast_to_builtin`[_type=__mlir_type.f32](b._mlir_value)
    var r = __mlir_op.`llvm.fadd`[_type=__mlir_type.f32](af, bf)
    return Float32(
        mlir_value=__mlir_op.`pop.cast_from_builtin`[_type=type_of(a._mlir_value)](r)
    )


@always_inline
def _strict_mulf8(
    a: SIMD[DType.float32, 8],
    b: SIMD[DType.float32, 8],
) -> SIMD[DType.float32, 8]:
    return SIMD[DType.float32, 8](
        _strict_mulf(a[0], b[0]),
        _strict_mulf(a[1], b[1]),
        _strict_mulf(a[2], b[2]),
        _strict_mulf(a[3], b[3]),
        _strict_mulf(a[4], b[4]),
        _strict_mulf(a[5], b[5]),
        _strict_mulf(a[6], b[6]),
        _strict_mulf(a[7], b[7]),
    )


@always_inline
def _load_shared_8[o: Origin](
    p: Pointer[Float32, o, address_space=AddressSpace.SHARED],
    off: Int,
) -> SIMD[DType.float32, 8]:
    return p.unsafe_load[width=8](off)


@always_inline
def _store_shared_8[m: MutOrigin](
    p: Pointer[Float32, m, address_space=AddressSpace.SHARED],
    off: Int,
    v: SIMD[DType.float32, 8],
):
    p.unsafe_store[width=8](off, v)


@always_inline
def _fast_max8(v: SIMD[DType.float32, 8]) -> Float32:
    """NaN-free 8-lane horizontal maximum."""
    var lo4 = v.slice[4, offset=0]()
    var hi4 = v.slice[4, offset=4]()
    var m4 = lo4.gt(hi4).select(lo4, hi4)
    var lo2 = m4.slice[2, offset=0]()
    var hi2 = m4.slice[2, offset=2]()
    var m2 = lo2.gt(hi2).select(lo2, hi2)
    return m2[0] if m2[0] > m2[1] else m2[1]


@always_inline
def _q_d8(x: SIMD[DType.float32, 8]) -> SIMD[DType.float32, 8]:
    """Branchless Conway & Sloane 8D D8 checkerboard lattice nearest-point decoder."""
    comptime BIT_MASKS = SIMD[DType.int32, 8](1, 2, 4, 8, 16, 32, 64, 128)
    comptime ZERO_I32 = SIMD[DType.int32, 8](0)
    comptime ZERO_F32 = SIMD[DType.float32, 8](0.0)
    comptime ONE_F32 = SIMD[DType.float32, 8](1.0)
    comptime NEG_ONE_F32 = SIMD[DType.float32, 8](-1.0)

    var z = round(x)
    var parity = z.cast[DType.int32]().reduce_add() & Int32(1)
    var diff = x - z
    var adiff = abs(diff)
    var max_v = _fast_max8(adiff)
    var eq_mask = adiff.eq(SIMD[DType.float32, 8](max_v))
    var mask_bits = eq_mask.select(BIT_MASKS, ZERO_I32).reduce_add()
    var lowest_bit = mask_bits & (-mask_bits)
    var is_best = BIT_MASKS.eq(SIMD[DType.int32, 8](lowest_bit))
    var step_vec = diff.ge(ZERO_F32).select(ONE_F32, NEG_ONE_F32)
    var apply_mask = is_best & SIMD[DType.bool, 8](fill=(parity != Int32(0)))
    return apply_mask.select(z + step_vec, z)


@always_inline
def _q_e8(x: SIMD[DType.float32, 8]) -> SIMD[DType.float32, 8]:
    """Exact Conway & Sloane nearest-point decoder for E8 = D8 U (D8 + 1/2)."""
    comptime HALF = SIMD[DType.float32, 8](0.5)
    var p0 = _q_d8(x)
    var p1 = _q_d8(x - HALF) + HALF
    var e0 = x - p0
    var e1 = x - p1
    # Non-contracted squares and left-to-right sum prevent GPU FMA contraction from
    # flipping E8 Voronoi boundary ties on non-power-of-2 moduli (q=6, q=12).
    var sq0 = _strict_mulf8(e0, e0)
    var sq1 = _strict_mulf8(e1, e1)
    var d0 = _strict_addf(
        _strict_addf(
            _strict_addf(
                _strict_addf(
                    _strict_addf(
                        _strict_addf(_strict_addf(sq0[0], sq0[1]), sq0[2]),
                        sq0[3],
                    ),
                    sq0[4],
                ),
                sq0[5],
            ),
            sq0[6],
        ),
        sq0[7],
    )
    var d1 = _strict_addf(
        _strict_addf(
            _strict_addf(
                _strict_addf(
                    _strict_addf(
                        _strict_addf(_strict_addf(sq1[0], sq1[1]), sq1[2]),
                        sq1[3],
                    ),
                    sq1[4],
                ),
                sq1[5],
            ),
            sq1[6],
        ),
        sq1[7],
    )
    return SIMD[DType.bool, 8](fill=(d0 <= d1)).select(p0, p1)


@always_inline
def _decode_e8_block_rt(
    code: Int32,
    scale: Float32,
    q_mod: Int32,
) -> SIMD[DType.float32, 8]:
    """Decode one E8 coset index into 8 scaled FP32 coordinates directly in registers."""
    var rem = UInt32(code)
    var d0: Int32
    var d1: Int32
    var d2: Int32
    var d3: Int32
    var d4: Int32
    var d5: Int32
    var d6: Int32
    var d7: Int32
    var inv_q: Float32

    if q_mod == Int32(8):
        comptime SHIFTS_3B = SIMD[DType.int32, 8](0, 3, 6, 9, 12, 15, 18, 21)
        var c_i = (SIMD[DType.int32, 8](code) >> SHIFTS_3B) & SIMD[DType.int32, 8](7)
        d0 = c_i[0]
        d1 = c_i[1]
        d2 = c_i[2]
        d3 = c_i[3]
        d4 = c_i[4]
        d5 = c_i[5]
        d6 = c_i[6]
        d7 = c_i[7]
        inv_q = Float32(0.125)
    elif q_mod == Int32(4):
        comptime SHIFTS_2B = SIMD[DType.int32, 8](0, 2, 4, 6, 8, 10, 12, 14)
        var c_i = (SIMD[DType.int32, 8](code) >> SHIFTS_2B) & SIMD[DType.int32, 8](3)
        d0 = c_i[0]
        d1 = c_i[1]
        d2 = c_i[2]
        d3 = c_i[3]
        d4 = c_i[4]
        d5 = c_i[5]
        d6 = c_i[6]
        d7 = c_i[7]
        inv_q = Float32(0.25)
    elif q_mod == Int32(6):
        var hi4 = UInt32((UInt64(rem) * UInt64(13574217627)) >> UInt64(44))
        var lo4 = rem - hi4 * UInt32(1296)
        var p1 = (lo4 * UInt32(466034)) >> UInt32(24)
        var p0 = lo4 - p1 * UInt32(36)
        var p3 = (hi4 * UInt32(466034)) >> UInt32(24)
        var p2 = hi4 - p3 * UInt32(36)
        var pairs = SIMD[DType.int32, 4](Int32(p0), Int32(p1), Int32(p2), Int32(p3))
        var hi_d = (pairs * Int32(43)) >> Int32(8)
        var lo_d = pairs - hi_d * Int32(6)
        d0 = lo_d[0]
        d1 = hi_d[0]
        d2 = lo_d[1]
        d3 = hi_d[1]
        d4 = lo_d[2]
        d5 = hi_d[2]
        d6 = lo_d[3]
        d7 = hi_d[3]
        # Exact IEEE-754 FP32 1.0f / 6.0f (0x3e2aaaab); avoids GPU approximate reciprocal.
        inv_q = Float32(0.1666666716337204)
    elif q_mod == Int32(12):
        var hi4 = UInt32((UInt64(rem) * UInt64(848388602)) >> UInt64(44))
        var lo4 = rem - hi4 * UInt32(20736)
        var p1 = (lo4 * UInt32(116509)) >> UInt32(24)
        var p0 = lo4 - p1 * UInt32(144)
        var p3 = (hi4 * UInt32(116509)) >> UInt32(24)
        var p2 = hi4 - p3 * UInt32(144)
        var pairs = SIMD[DType.int32, 4](Int32(p0), Int32(p1), Int32(p2), Int32(p3))
        var hi_d = (pairs * Int32(171)) >> Int32(11)
        var lo_d = pairs - hi_d * Int32(12)
        d0 = lo_d[0]
        d1 = hi_d[0]
        d2 = lo_d[1]
        d3 = hi_d[1]
        d4 = lo_d[2]
        d5 = hi_d[2]
        d6 = lo_d[3]
        d7 = hi_d[3]
        # Exact IEEE-754 FP32 1.0f / 12.0f (0x3daaaaab); avoids GPU approximate reciprocal.
        inv_q = Float32(0.0833333358168602)
    else:
        var q = UInt32(q_mod)
        var q0 = rem // q
        d0 = Int32(rem - q0 * q)
        var q1 = q0 // q
        d1 = Int32(q0 - q1 * q)
        var q2 = q1 // q
        d2 = Int32(q1 - q2 * q)
        var q3 = q2 // q
        d3 = Int32(q2 - q3 * q)
        var q4 = q3 // q
        d4 = Int32(q3 - q4 * q)
        var q5 = q4 // q
        d5 = Int32(q4 - q5 * q)
        var q6 = q5 // q
        d6 = Int32(q5 - q6 * q)
        d7 = Int32(q6 % q)
        inv_q = Float32(1.0) / Float32(q_mod)

    var w_int = SIMD[DType.int32, 8](
        d0 + d0 - d1,
        d1 - d2,
        d2 - d3,
        d3 - d4,
        d4 - d5,
        d5 - d6,
        d6,
        Int32(0),
    )
    var h = Float32(0.5) * Float32(d7)
    var w = w_int.cast[DType.float32]() + SIMD[DType.float32, 8](h)
    var q_f = Float32(q_mod)
    var q_v = SIMD[DType.float32, 8](q_f)
    var v_hat: SIMD[DType.float32, 8]
    if q_mod == Int32(4) or q_mod == Int32(8):
        var x_scaled = w * SIMD[DType.float32, 8](inv_q)
        v_hat = w - q_v * _q_e8(x_scaled)
    else:
        comptime BIT_MASKS = SIMD[DType.int32, 8](1, 2, 4, 8, 16, 32, 64, 128)
        comptime ZERO_I32 = SIMD[DType.int32, 8](0)
        comptime ZERO_F32 = SIMD[DType.float32, 8](0.0)
        comptime ONE_F32 = SIMD[DType.float32, 8](1.0)
        comptime NEG_ONE_F32 = SIMD[DType.float32, 8](-1.0)
        # D8 residual r0 = w - q * Q_D8(w / q) with exact half-integer diffs.
        var z0 = round(w / q_v)
        var par0 = z0.cast[DType.int32]().reduce_add() & Int32(1)
        var diff0 = w - q_v * z0
        var ad0 = abs(diff0)
        var mv0 = _fast_max8(ad0)
        var mb0 = ad0.eq(SIMD[DType.float32, 8](mv0)).select(BIT_MASKS, ZERO_I32).reduce_add()
        var lb0 = mb0 & (-mb0)
        var st0 = diff0.ge(ZERO_F32).select(ONE_F32, NEG_ONE_F32)
        var z0f = (BIT_MASKS.eq(SIMD[DType.int32, 8](lb0)) & SIMD[DType.bool, 8](fill=(par0 != Int32(0)))).select(z0 + st0, z0)
        var r0 = w - q_v * z0f

        # Shifted D8+1/2 residual r1 = (w - 0.5*q) - q * Q_D8((w - 0.5*q) / q).
        var ws = w - SIMD[DType.float32, 8](Float32(0.5) * q_f)
        var z1 = round(ws / q_v)
        var par1 = z1.cast[DType.int32]().reduce_add() & Int32(1)
        var diff1 = ws - q_v * z1
        var ad1 = abs(diff1)
        var mv1 = _fast_max8(ad1)
        var mb1 = ad1.eq(SIMD[DType.float32, 8](mv1)).select(BIT_MASKS, ZERO_I32).reduce_add()
        var lb1 = mb1 & (-mb1)
        var st1 = diff1.ge(ZERO_F32).select(ONE_F32, NEG_ONE_F32)
        var z1f = (BIT_MASKS.eq(SIMD[DType.int32, 8](lb1)) & SIMD[DType.bool, 8](fill=(par1 != Int32(0)))).select(z1 + st1, z1)
        var r1 = ws - q_v * z1f

        # Exact quarter-integer distances: zero rounding error across CPU and GPU.
        var d0 = (r0 * r0).reduce_add()
        var d1 = (r1 * r1).reduce_add()
        v_hat = SIMD[DType.bool, 8](fill=(d0 <= d1)).select(r0, r1)
    return v_hat * SIMD[DType.float32, 8](scale)


@always_inline
def _unpack_e8_block_rt[o: Origin](
    row: Pointer[UInt8, o],
    blk: Int,
    n_blocks: Int,
    bits_per_block: Int,
) -> Tuple[Int32, Int]:
    if bits_per_block == 16:
        var word = _load_u16(row, blk * 2)
        return (Int32(word & UInt32(0xFFFF)), 0)
    if bits_per_block == 19:
        var code = Int32(_load_u16(row, blk * 2))
        var grp = blk >> 3
        var lane = blk & 7
        var b24 = _load_u24(row, n_blocks * 2 + grp * 3)
        var b_idx = Int((b24 >> UInt32(lane * 3)) & UInt32(0x7))
        return (code, b_idx)
    if bits_per_block == 24:
        var word = _load_u24(row, blk * 3)
        return (Int32(word & UInt32(0x1FFFFF)), Int((word >> UInt32(21)) & UInt32(0x7)))
    if bits_per_block == 32:
        var word = _load_u32_aligned(row, blk * 4)
        return (Int32(word & UInt32(0x1FFFFFFF)), Int((word >> UInt32(29)) & UInt32(0x7)))
    var code = Int32(_load_u24(row, blk * 3))
    var grp = blk >> 3
    var lane = blk & 7
    var b24 = _load_u24(row, n_blocks * 3 + grp * 3)
    var b_idx = Int((b24 >> UInt32(lane * 3)) & UInt32(0x7))
    return (code, b_idx)


def e8_decode_attn_gpu_kernel(
    q_rot: Pointer[Float32, ImmutAnyOrigin],
    k_packed: Pointer[UInt8, ImmutAnyOrigin],
    k_rms: Pointer[Float32, ImmutAnyOrigin],
    v_packed: Pointer[UInt8, ImmutAnyOrigin],
    v_rms: Pointer[Float32, ImmutAnyOrigin],
    betas: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
    attn_scale_ptr: Pointer[Float32, ImmutAnyOrigin],
    out_rot: Pointer[Float32, MutAnyOrigin],
    batch_sz_i64: Int64,
    n_q_heads_i64: Int64,
    n_kv_heads_i64: Int64,
    max_seq_len_i64: Int64,
    bytes_per_vec_k_i64: Int64,
    bytes_per_vec_v_i64: Int64,
    dim_i64: Int64,
    cfg_len_i64: Int64,
    betas_len_i64: Int64,
):
    """Fused E8 KV decode attention on GPU: 1 block per (b, h_q), 16-way split-S online softmax.

    128 threads are organized as 16 token-parallel groups x 8 E8-block lanes.
    Each 8-lane group reduces its Q*K dot product via intra-warp shuffle_xor with zero
    inner-loop barriers, skips V decode for negligible softmax-tail tokens (score - m_g < -11.5),
    and merges the 16 groups via exact online softmax.
    """
    var batch_sz = Int(batch_sz_i64)
    var n_q_heads = Int(n_q_heads_i64)
    var n_kv_heads = Int(n_kv_heads_i64)
    var max_seq_len = Int(max_seq_len_i64)
    var bytes_per_vec_k = Int(bytes_per_vec_k_i64)
    var bytes_per_vec_v = Int(bytes_per_vec_v_i64)
    var dim = Int(dim_i64)
    var cfg_len = Int(cfg_len_i64)
    var betas_len = Int(betas_len_i64)

    var qh = Int(block_idx.x)
    var b = Int(block_idx.y)
    if b >= batch_sz or qh >= n_q_heads:
        return

    var tid = Int(thread_idx.x)
    var grp = tid >> 3
    var lane = tid & 7

    var q_k = Int32(cfg.unsafe_load(0))
    var bpb_k = Int(cfg.unsafe_load(1))
    var req_seq = Int(cfg.unsafe_load(2))
    var seq_len = req_seq if (req_seq > 0 and req_seq < max_seq_len) else max_seq_len
    var cfg_gqa = Int(cfg.unsafe_load(3))
    var gqa_ratio = cfg_gqa if cfg_gqa > 0 else (n_q_heads // n_kv_heads)
    var q_v = q_k
    var bpb_v = bpb_k
    if cfg_len >= 6:
        var raw_qv = Int32(cfg.unsafe_load(4))
        var raw_bpbv = Int(cfg.unsafe_load(5))
        if raw_qv > Int32(0):
            q_v = raw_qv
        if raw_bpbv > 0:
            bpb_v = raw_bpbv

    var kvh = qh // gqa_ratio
    var attn_scale = attn_scale_ptr.unsafe_load(0)
    var n_blocks = dim >> 3

    var q_head_idx = b * n_q_heads + qh
    var kv_head_idx = b * n_kv_heads + kvh
    var q_ptr = q_rot.unsafe_offset(q_head_idx * dim)
    var out_ptr = out_rot.unsafe_offset(q_head_idx * dim)
    var kp_head = k_packed.unsafe_offset(kv_head_idx * max_seq_len * bytes_per_vec_k)
    var kr_head = k_rms.unsafe_offset(kv_head_idx * max_seq_len)
    var vp_head = v_packed.unsafe_offset(kv_head_idx * max_seq_len * bytes_per_vec_v)
    var vr_head = v_rms.unsafe_offset(kv_head_idx * max_seq_len)

    var shared_betas = stack_allocation[16, Float32, address_space=AddressSpace.SHARED]()
    var shared_q = stack_allocation[256, Float32, address_space=AddressSpace.SHARED]()
    var shared_m = stack_allocation[16, Float32, address_space=AddressSpace.SHARED]()
    var shared_l = stack_allocation[16, Float32, address_space=AddressSpace.SHARED]()
    var shared_w = stack_allocation[16, Float32, address_space=AddressSpace.SHARED]()
    var shared_acc = stack_allocation[16 * 256, Float32, address_space=AddressSpace.SHARED]()

    var v_beta_off = 8 if betas_len >= 16 else 0
    var n_betas_load = 16 if betas_len >= 16 else 8
    if tid < n_betas_load:
        shared_betas.unsafe_store(tid, betas.unsafe_load(tid))

    # PDL wait + mutable-origin cast inhibits LLVM from hoisting ld.global.nc of q_rot.
    wait_on_dependent_grids()
    var q_mut = q_ptr.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
    var d = tid
    while d < dim:
        shared_q.unsafe_store(d, q_mut.unsafe_load(d))
        d += 128
    barrier()

    var acc0 = SIMD[DType.float32, 8](0.0)
    var acc1 = SIMD[DType.float32, 8](0.0)
    var acc2 = SIMD[DType.float32, 8](0.0)
    var acc3 = SIMD[DType.float32, 8](0.0)
    var m_g = Float32(-1e30)
    var l_g = Float32(0.0)
    var has_tok = False

    var t_base = 0
    while t_base < seq_len:
        var t = t_base + grp
        var part_dot = Float32(0.0)
        if t < seq_len:
            var kp = kp_head.unsafe_offset(t * bytes_per_vec_k)
            var blk = lane
            while blk < n_blocks:
                var kb = _unpack_e8_block_rt(kp, blk, n_blocks, bpb_k)
                var k_vec = _decode_e8_block_rt(kb[0], shared_betas.unsafe_load(kb[1]), q_k)
                var q_vec = _load_shared_8(shared_q, blk * 8)
                part_dot += (q_vec * k_vec).reduce_add()
                blk += 8

        # 8-lane sub-warp butterfly reduction: all 32 warp lanes enter unconditionally.
        var dot = part_dot
        dot += shuffle_xor(dot, UInt32(4))
        dot += shuffle_xor(dot, UInt32(2))
        dot += shuffle_xor(dot, UInt32(1))

        if t < seq_len:
            var score = dot * kr_head.unsafe_load(t) * attn_scale
            var do_v = True
            var alpha = Float32(1.0)
            var w_exp = Float32(1.0)
            if not has_tok:
                m_g = score
                l_g = Float32(1.0)
                alpha = Float32(0.0)
                has_tok = True
            elif score > m_g:
                alpha = exp(m_g - score)
                m_g = score
                l_g = l_g * alpha + Float32(1.0)
            else:
                var s_diff = score - m_g
                if s_diff < E8_V_SKIP_THRESHOLD:
                    do_v = False
                else:
                    w_exp = exp(s_diff)
                    l_g += w_exp

            if do_v:
                var v_alpha = SIMD[DType.float32, 8](alpha)
                var v_scale = w_exp * vr_head.unsafe_load(t)
                var vp = vp_head.unsafe_offset(t * bytes_per_vec_v)

                if lane < n_blocks:
                    var vb0 = _unpack_e8_block_rt(vp, lane, n_blocks, bpb_v)
                    var v0 = _decode_e8_block_rt(
                        vb0[0], shared_betas.unsafe_load(v_beta_off + vb0[1]) * v_scale, q_v
                    )
                    acc0 = acc0 * v_alpha + v0
                if lane + 8 < n_blocks:
                    var vb1 = _unpack_e8_block_rt(vp, lane + 8, n_blocks, bpb_v)
                    var v1 = _decode_e8_block_rt(
                        vb1[0], shared_betas.unsafe_load(v_beta_off + vb1[1]) * v_scale, q_v
                    )
                    acc1 = acc1 * v_alpha + v1
                if lane + 16 < n_blocks:
                    var vb2 = _unpack_e8_block_rt(vp, lane + 16, n_blocks, bpb_v)
                    var v2 = _decode_e8_block_rt(
                        vb2[0], shared_betas.unsafe_load(v_beta_off + vb2[1]) * v_scale, q_v
                    )
                    acc2 = acc2 * v_alpha + v2
                if lane + 24 < n_blocks:
                    var vb3 = _unpack_e8_block_rt(vp, lane + 24, n_blocks, bpb_v)
                    var v3 = _decode_e8_block_rt(
                        vb3[0], shared_betas.unsafe_load(v_beta_off + vb3[1]) * v_scale, q_v
                    )
                    acc3 = acc3 * v_alpha + v3

        t_base += 16

    if lane == 0:
        shared_m.unsafe_store(grp, m_g)
        shared_l.unsafe_store(grp, l_g)
    var acc_row = grp * 256
    if lane < n_blocks:
        _store_shared_8(shared_acc, acc_row + lane * 8, acc0)
    if lane + 8 < n_blocks:
        _store_shared_8(shared_acc, acc_row + (lane + 8) * 8, acc1)
    if lane + 16 < n_blocks:
        _store_shared_8(shared_acc, acc_row + (lane + 16) * 8, acc2)
    if lane + 24 < n_blocks:
        _store_shared_8(shared_acc, acc_row + (lane + 24) * 8, acc3)
    barrier()

    if tid == 0:
        var m_total = Float32(-1e30)
        var any_valid = False
        for gg in range(16):
            if shared_l.unsafe_load(gg) > Float32(0.0):
                var mg = shared_m.unsafe_load(gg)
                if not any_valid or mg > m_total:
                    m_total = mg
                    any_valid = True
        var l_total = Float32(0.0)
        for gg in range(16):
            var lg = shared_l.unsafe_load(gg)
            if lg > Float32(0.0):
                var wg = exp(shared_m.unsafe_load(gg) - m_total)
                shared_w.unsafe_store(gg, wg)
                l_total += lg * wg
            else:
                shared_w.unsafe_store(gg, Float32(0.0))
        var denom = l_total if l_total > Float32(1e-12) else Float32(1e-12)
        var inv_l = Float32(1.0) / denom
        for gg in range(16):
            shared_w.unsafe_store(gg, shared_w.unsafe_load(gg) * inv_l)
    barrier()

    launch_dependent_grids()
    d = tid
    while d < dim:
        var out_val = Float32(0.0)
        for gg in range(16):
            out_val += shared_acc.unsafe_load(gg * 256 + d) * shared_w.unsafe_load(gg)
        out_ptr.unsafe_store(d, out_val)
        d += 128


def _e8_decode_attn_cpu(
    q_rot: Pointer[Float32, ImmutAnyOrigin],
    k_packed: Pointer[UInt8, ImmutAnyOrigin],
    k_rms: Pointer[Float32, ImmutAnyOrigin],
    v_packed: Pointer[UInt8, ImmutAnyOrigin],
    v_rms: Pointer[Float32, ImmutAnyOrigin],
    betas: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
    attn_scale_ptr: Pointer[Float32, ImmutAnyOrigin],
    out_rot: Pointer[Float32, MutAnyOrigin],
    batch_sz: Int,
    n_q_heads: Int,
    n_kv_heads: Int,
    max_seq_len: Int,
    bytes_per_vec_k: Int,
    bytes_per_vec_v: Int,
    dim: Int,
    cfg_len: Int = 4,
    betas_len: Int = 8,
):
    var q_k = Int32(cfg.unsafe_load(0))
    var bpb_k = Int(cfg.unsafe_load(1))
    var req_seq = Int(cfg.unsafe_load(2))
    var seq_len = req_seq if (req_seq > 0 and req_seq < max_seq_len) else max_seq_len
    var cfg_gqa = Int(cfg.unsafe_load(3))
    var gqa_ratio = cfg_gqa if cfg_gqa > 0 else (n_q_heads // n_kv_heads)
    var q_v = q_k
    var bpb_v = bpb_k
    if cfg_len >= 6:
        var raw_qv = Int32(cfg.unsafe_load(4))
        var raw_bpbv = Int(cfg.unsafe_load(5))
        if raw_qv > Int32(0):
            q_v = raw_qv
        if raw_bpbv > 0:
            bpb_v = raw_bpbv
    var v_beta_off = 8 if betas_len >= 16 else 0
    var attn_scale = attn_scale_ptr.unsafe_load(0)
    var n_blocks = dim >> 3

    for b in range(batch_sz):
        for qh in range(n_q_heads):
            var kvh = qh // gqa_ratio
            var q_head_idx = b * n_q_heads + qh
            var kv_head_idx = b * n_kv_heads + kvh
            var q_ptr = q_rot.unsafe_offset(q_head_idx * dim)
            var out_ptr = out_rot.unsafe_offset(q_head_idx * dim)
            var kp_head = k_packed.unsafe_offset(kv_head_idx * max_seq_len * bytes_per_vec_k)
            var kr_head = k_rms.unsafe_offset(kv_head_idx * max_seq_len)
            var vp_head = v_packed.unsafe_offset(kv_head_idx * max_seq_len * bytes_per_vec_v)
            var vr_head = v_rms.unsafe_offset(kv_head_idx * max_seq_len)

            for blk in range(n_blocks):
                out_ptr.unsafe_store[width=8](blk * 8, SIMD[DType.float32, 8](0.0))

            var m_max = Float32(-1e30)
            var l_sum = Float32(0.0)

            for t in range(seq_len):
                var kp = kp_head.unsafe_offset(t * bytes_per_vec_k)
                var dot_vec = SIMD[DType.float32, 8](0.0)
                for blk in range(n_blocks):
                    var kb = _unpack_e8_block_rt(kp, blk, n_blocks, bpb_k)
                    var k_vec = _decode_e8_block_rt(kb[0], betas.unsafe_load(kb[1]), q_k)
                    dot_vec += q_ptr.unsafe_load[width=8](blk * 8) * k_vec

                var score = dot_vec.reduce_add() * kr_head.unsafe_load(t) * attn_scale
                var vp = vp_head.unsafe_offset(t * bytes_per_vec_v)
                var vr = vr_head.unsafe_load(t)

                if t == 0 or score > m_max:
                    var alpha = Float32(0.0) if t == 0 else exp(m_max - score)
                    m_max = score
                    l_sum = l_sum * alpha + Float32(1.0)
                    var v_alpha = SIMD[DType.float32, 8](alpha)
                    for blk in range(n_blocks):
                        var vb = _unpack_e8_block_rt(vp, blk, n_blocks, bpb_v)
                        var v_vec = _decode_e8_block_rt(
                            vb[0], betas.unsafe_load(v_beta_off + vb[1]) * vr, q_v
                        )
                        var base = blk * 8
                        out_ptr.unsafe_store[width=8](
                            base, out_ptr.unsafe_load[width=8](base) * v_alpha + v_vec
                        )
                else:
                    var s_diff = score - m_max
                    if s_diff >= E8_V_SKIP_THRESHOLD:
                        var w_exp = exp(s_diff)
                        l_sum += w_exp
                        var v_scale = w_exp * vr
                        for blk in range(n_blocks):
                            var vb = _unpack_e8_block_rt(vp, blk, n_blocks, bpb_v)
                            var v_vec = _decode_e8_block_rt(
                                vb[0], betas.unsafe_load(v_beta_off + vb[1]) * v_scale, q_v
                            )
                            var base = blk * 8
                            out_ptr.unsafe_store[width=8](
                                base, out_ptr.unsafe_load[width=8](base) + v_vec
                            )

            var denom = l_sum if l_sum > Float32(1e-12) else Float32(1e-12)
            var inv_l = SIMD[DType.float32, 8](Float32(1.0) / denom)
            for blk in range(n_blocks):
                var base = blk * 8
                out_ptr.unsafe_store[width=8](base, out_ptr.unsafe_load[width=8](base) * inv_l)


@extensibility.register("mate_e8_decode_attn")
struct MateE8DecodeAttnOp:
    @staticmethod
    def execute[
        target: StaticString,
    ](
        out_rot: Some[Output & Tensor & TileTensorable],
        q_rot: Some[Input & Tensor & TileTensorable],
        k_packed: Some[Input & Tensor & TileTensorable],
        k_rms: Some[Input & Tensor & TileTensorable],
        v_packed: Some[Input & Tensor & TileTensorable],
        v_rms: Some[Input & Tensor & TileTensorable],
        betas: Some[Input & Tensor & TileTensorable],
        cfg: Some[Input & Tensor & TileTensorable],
        attn_scale: Some[Input & Tensor & TileTensorable],
        ctx: DeviceContext,
    ) raises:
        var out_t = out_rot.to_tile_tensor()
        var q_t = q_rot.to_tile_tensor()
        var kp_t = k_packed.to_tile_tensor()
        var kr_t = k_rms.to_tile_tensor()
        var vp_t = v_packed.to_tile_tensor()
        var vr_t = v_rms.to_tile_tensor()
        var b_t = betas.to_tile_tensor()
        var cfg_t = cfg.to_tile_tensor()
        var sc_t = attn_scale.to_tile_tensor()

        var batch_sz = Int(out_t.dim[0]())
        var n_q_heads = Int(out_t.dim[1]())
        var dim = Int(out_t.dim[2]())
        var n_kv_heads = Int(kp_t.dim[1]())
        var max_seq_len = Int(kp_t.dim[2]())
        var bytes_per_vec_k = Int(kp_t.dim[3]())
        var bytes_per_vec_v = Int(vp_t.dim[3]())
        var cfg_len = Int(cfg_t.dim[0]())
        var betas_len = Int(b_t.dim[0]())
        if (
            batch_sz == 0
            or n_q_heads == 0
            or n_kv_heads == 0
            or max_seq_len == 0
            or dim == 0
            or (dim & 7) != 0
            or dim > 256
        ):
            return

        var out_ptr = out_t.ptr.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]().unsafe_bitcast[Float32]()
        var q_ptr = q_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var kp_ptr = kp_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[UInt8]()
        var kr_ptr = kr_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var vp_ptr = vp_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[UInt8]()
        var vr_ptr = vr_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var b_ptr = b_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var cfg_ptr = cfg_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Int32]()
        var sc_ptr = sc_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()

        comptime if is_cpu[target]():
            _e8_decode_attn_cpu(
                q_ptr, kp_ptr, kr_ptr, vp_ptr, vr_ptr, b_ptr, cfg_ptr, sc_ptr, out_ptr,
                batch_sz, n_q_heads, n_kv_heads, max_seq_len,
                bytes_per_vec_k, bytes_per_vec_v, dim, cfg_len, betas_len,
            )
        elif is_gpu[target]():
            ctx.enqueue_function[e8_decode_attn_gpu_kernel](
                q_ptr,
                kp_ptr,
                kr_ptr,
                vp_ptr,
                vr_ptr,
                b_ptr,
                cfg_ptr,
                sc_ptr,
                out_ptr,
                Int64(batch_sz),
                Int64(n_q_heads),
                Int64(n_kv_heads),
                Int64(max_seq_len),
                Int64(bytes_per_vec_k),
                Int64(bytes_per_vec_v),
                Int64(dim),
                Int64(cfg_len),
                Int64(betas_len),
                grid_dim=(n_q_heads, batch_sz),
                block_dim=(128,),
            )


def e8_decode_attn_splitk_gpu_kernel(
    q_rot: Pointer[Float32, ImmutAnyOrigin],
    k_packed: Pointer[UInt8, ImmutAnyOrigin],
    k_rms: Pointer[Float32, ImmutAnyOrigin],
    v_packed: Pointer[UInt8, ImmutAnyOrigin],
    v_rms: Pointer[Float32, ImmutAnyOrigin],
    betas: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
    attn_scale_ptr: Pointer[Float32, ImmutAnyOrigin],
    ws: E8WorkspaceView,
    batch_sz_i64: Int64,
    n_q_heads_i64: Int64,
    n_kv_heads_i64: Int64,
    max_seq_len_i64: Int64,
    bytes_per_vec_k_i64: Int64,
    bytes_per_vec_v_i64: Int64,
    cfg_len_i64: Int64,
    betas_len_i64: Int64,
):
    """CUDA-graph-safe static-grid split-K E8 decode attention stage 1 (partial softmax)."""
    var batch_sz = Int(batch_sz_i64)
    var n_q_heads = Int(n_q_heads_i64)
    var n_kv_heads = Int(n_kv_heads_i64)
    var max_seq_len = Int(max_seq_len_i64)
    var bytes_per_vec_k = Int(bytes_per_vec_k_i64)
    var bytes_per_vec_v = Int(bytes_per_vec_v_i64)
    var dim = Int(ws.dim)
    var cfg_len = Int(cfg_len_i64)
    var betas_len = Int(betas_len_i64)

    var qh = Int(block_idx.x)
    var b = Int(block_idx.y)
    var part_idx = Int(block_idx.z)
    if b >= batch_sz or qh >= n_q_heads or part_idx >= Int(ws.max_partitions):
        return

    var q_k = Int32(cfg.unsafe_load(0))
    var bpb_k = Int(cfg.unsafe_load(1))
    var req_seq = Int(cfg.unsafe_load(2))
    var seq_len = req_seq if (req_seq > 0 and req_seq < max_seq_len) else max_seq_len
    var split_k = E8SplitKPartition.compute(seq_len, Int(ws.max_partitions))
    if not split_k.is_active(part_idx):
        return

    var tok_rng = split_k.token_range(part_idx, seq_len)
    var t_start = tok_rng[0]
    var t_end = tok_rng[1]

    var tid = Int(thread_idx.x)
    var grp = tid >> 3
    var lane = tid & 7

    var cfg_gqa = Int(cfg.unsafe_load(3))
    var gqa_ratio = cfg_gqa if cfg_gqa > 0 else (n_q_heads // n_kv_heads)
    var q_v = q_k
    var bpb_v = bpb_k
    if cfg_len >= 6:
        var raw_qv = Int32(cfg.unsafe_load(4))
        var raw_bpbv = Int(cfg.unsafe_load(5))
        if raw_qv > Int32(0):
            q_v = raw_qv
        if raw_bpbv > 0:
            bpb_v = raw_bpbv

    var kvh = qh // gqa_ratio
    var attn_scale = attn_scale_ptr.unsafe_load(0)
    var n_blocks = dim >> 3

    var q_head_idx = b * n_q_heads + qh
    var kv_head_idx = b * n_kv_heads + kvh
    var q_ptr = q_rot.unsafe_offset(q_head_idx * dim)
    var kp_head = k_packed.unsafe_offset(kv_head_idx * max_seq_len * bytes_per_vec_k)
    var kr_head = k_rms.unsafe_offset(kv_head_idx * max_seq_len)
    var vp_head = v_packed.unsafe_offset(kv_head_idx * max_seq_len * bytes_per_vec_v)
    var vr_head = v_rms.unsafe_offset(kv_head_idx * max_seq_len)

    var shared_betas = stack_allocation[16, Float32, address_space=AddressSpace.SHARED]()
    var shared_q = stack_allocation[256, Float32, address_space=AddressSpace.SHARED]()
    var shared_m = stack_allocation[16, Float32, address_space=AddressSpace.SHARED]()
    var shared_l = stack_allocation[16, Float32, address_space=AddressSpace.SHARED]()
    var shared_w = stack_allocation[16, Float32, address_space=AddressSpace.SHARED]()
    var shared_acc = stack_allocation[16 * 256, Float32, address_space=AddressSpace.SHARED]()

    var v_beta_off = 8 if betas_len >= 16 else 0
    var n_betas_load = 16 if betas_len >= 16 else 8
    if tid < n_betas_load:
        shared_betas.unsafe_store(tid, betas.unsafe_load(tid))

    with PDL():
        var q_mut = q_ptr.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        var d = tid
        while d < dim:
            shared_q.unsafe_store(d, q_mut.unsafe_load(d))
            d += 128
        barrier()

        var acc0 = SIMD[DType.float32, 8](0.0)
        var acc1 = SIMD[DType.float32, 8](0.0)
        var acc2 = SIMD[DType.float32, 8](0.0)
        var acc3 = SIMD[DType.float32, 8](0.0)
        var m_g = Float32(-1e30)
        var l_g = Float32(0.0)
        var has_tok = False

        var t_base = t_start
        while t_base < t_end:
            var t = t_base + grp
            var part_dot = Float32(0.0)
            if t < t_end:
                var kp = kp_head.unsafe_offset(t * bytes_per_vec_k)
                var blk = lane
                while blk < n_blocks:
                    var kb = _unpack_e8_block_rt(kp, blk, n_blocks, bpb_k)
                    var k_vec = _decode_e8_block_rt(kb[0], shared_betas.unsafe_load(kb[1]), q_k)
                    var q_vec = _load_shared_8(shared_q, blk * 8)
                    part_dot += (q_vec * k_vec).reduce_add()
                    blk += 8

            var dot = part_dot
            dot += shuffle_xor(dot, UInt32(4))
            dot += shuffle_xor(dot, UInt32(2))
            dot += shuffle_xor(dot, UInt32(1))

            if t < t_end:
                var score = dot * kr_head.unsafe_load(t) * attn_scale
                var do_v = True
                var alpha = Float32(1.0)
                var w_exp = Float32(1.0)
                if not has_tok:
                    m_g = score
                    l_g = Float32(1.0)
                    alpha = Float32(0.0)
                    has_tok = True
                elif score > m_g:
                    alpha = exp(m_g - score)
                    m_g = score
                    l_g = l_g * alpha + Float32(1.0)
                else:
                    var s_diff = score - m_g
                    if s_diff < E8_V_SKIP_THRESHOLD:
                        do_v = False
                    else:
                        w_exp = exp(s_diff)
                        l_g += w_exp

                if do_v:
                    var v_alpha = SIMD[DType.float32, 8](alpha)
                    var v_scale = w_exp * vr_head.unsafe_load(t)
                    var vp = vp_head.unsafe_offset(t * bytes_per_vec_v)
                    if lane < n_blocks:
                        var vb0 = _unpack_e8_block_rt(vp, lane, n_blocks, bpb_v)
                        var v0 = _decode_e8_block_rt(
                            vb0[0], shared_betas.unsafe_load(v_beta_off + vb0[1]) * v_scale, q_v
                        )
                        acc0 = acc0 * v_alpha + v0
                    if lane + 8 < n_blocks:
                        var vb1 = _unpack_e8_block_rt(vp, lane + 8, n_blocks, bpb_v)
                        var v1 = _decode_e8_block_rt(
                            vb1[0], shared_betas.unsafe_load(v_beta_off + vb1[1]) * v_scale, q_v
                        )
                        acc1 = acc1 * v_alpha + v1
                    if lane + 16 < n_blocks:
                        var vb2 = _unpack_e8_block_rt(vp, lane + 16, n_blocks, bpb_v)
                        var v2 = _decode_e8_block_rt(
                            vb2[0], shared_betas.unsafe_load(v_beta_off + vb2[1]) * v_scale, q_v
                        )
                        acc2 = acc2 * v_alpha + v2
                    if lane + 24 < n_blocks:
                        var vb3 = _unpack_e8_block_rt(vp, lane + 24, n_blocks, bpb_v)
                        var v3 = _decode_e8_block_rt(
                            vb3[0], shared_betas.unsafe_load(v_beta_off + vb3[1]) * v_scale, q_v
                        )
                        acc3 = acc3 * v_alpha + v3
            t_base += 16

        if lane == 0:
            shared_m.unsafe_store(grp, m_g)
            shared_l.unsafe_store(grp, l_g)
        var acc_row = grp * 256
        if lane < n_blocks:
            _store_shared_8(shared_acc, acc_row + lane * 8, acc0)
        if lane + 8 < n_blocks:
            _store_shared_8(shared_acc, acc_row + (lane + 8) * 8, acc1)
        if lane + 16 < n_blocks:
            _store_shared_8(shared_acc, acc_row + (lane + 16) * 8, acc2)
        if lane + 24 < n_blocks:
            _store_shared_8(shared_acc, acc_row + (lane + 24) * 8, acc3)
        barrier()

        var meta_off = ws.meta_offset(q_head_idx, part_idx)
        if tid == 0:
            var m_total = Float32(-1e30)
            var any_valid = False
            for gg in range(16):
                if shared_l.unsafe_load(gg) > Float32(0.0):
                    var mg = shared_m.unsafe_load(gg)
                    if not any_valid or mg > m_total:
                        m_total = mg
                        any_valid = True
            var l_total = Float32(0.0)
            for gg in range(16):
                var lg = shared_l.unsafe_load(gg)
                if lg > Float32(0.0):
                    var wg = exp(shared_m.unsafe_load(gg) - m_total)
                    shared_w.unsafe_store(gg, wg)
                    l_total += lg * wg
                else:
                    shared_w.unsafe_store(gg, Float32(0.0))
            ws.partial_m.unsafe_store(meta_off, m_total)
            ws.partial_l.unsafe_store(meta_off, l_total)
        barrier()

        var out_off = ws.out_offset(q_head_idx, part_idx)
        d = tid
        while d < dim:
            var out_val = Float32(0.0)
            for gg in range(16):
                out_val += shared_acc.unsafe_load(gg * 256 + d) * shared_w.unsafe_load(gg)
            ws.partial_out.unsafe_store(out_off + d, out_val)
            d += 128


def e8_decode_attn_splitk_reduce_gpu_kernel(
    ws: E8WorkspaceView,
    cfg: Pointer[Int32, ImmutAnyOrigin],
    out_rot: Pointer[Float32, MutAnyOrigin],
    batch_sz_i64: Int64,
    n_q_heads_i64: Int64,
    max_seq_len_i64: Int64,
):
    """CUDA-graph-safe split-K E8 decode attention stage 2 (exact online-softmax merge)."""
    var batch_sz = Int(batch_sz_i64)
    var n_q_heads = Int(n_q_heads_i64)
    var max_seq_len = Int(max_seq_len_i64)
    var dim = Int(ws.dim)

    var qh = Int(block_idx.x)
    var b = Int(block_idx.y)
    if b >= batch_sz or qh >= n_q_heads:
        return

    var req_seq = Int(cfg.unsafe_load(2))
    var seq_len = req_seq if (req_seq > 0 and req_seq < max_seq_len) else max_seq_len
    var split_k = E8SplitKPartition.compute(seq_len, Int(ws.max_partitions))
    var n_active = Int(split_k.active_partitions)

    var q_head_idx = b * n_q_heads + qh
    var out_ptr = out_rot.unsafe_offset(q_head_idx * dim)
    var tid = Int(thread_idx.x)

    with PDL():
        var m_global = Float32(-1e30)
        var any_valid = False
        for p_idx in range(n_active):
            var lp = ws.partial_l.unsafe_load(ws.meta_offset(q_head_idx, p_idx))
            if lp > Float32(0.0):
                var mp = ws.partial_m.unsafe_load(ws.meta_offset(q_head_idx, p_idx))
                if not any_valid or mp > m_global:
                    m_global = mp
                    any_valid = True

        var l_global = Float32(0.0)
        for p_idx in range(n_active):
            var lp = ws.partial_l.unsafe_load(ws.meta_offset(q_head_idx, p_idx))
            if lp > Float32(0.0):
                var mp = ws.partial_m.unsafe_load(ws.meta_offset(q_head_idx, p_idx))
                l_global += lp * exp(mp - m_global)

        var denom = l_global if l_global > Float32(1e-12) else Float32(1e-12)
        var inv_l = Float32(1.0) / denom

        var d = tid
        while d < dim:
            var acc = Float32(0.0)
            for p_idx in range(n_active):
                var lp = ws.partial_l.unsafe_load(ws.meta_offset(q_head_idx, p_idx))
                if lp > Float32(0.0):
                    var mp = ws.partial_m.unsafe_load(ws.meta_offset(q_head_idx, p_idx))
                    var wp = exp(mp - m_global)
                    acc += ws.partial_out.unsafe_load(ws.out_offset(q_head_idx, p_idx) + d) * wp
            out_ptr.unsafe_store(d, acc * inv_l)
            d += 128


def _e8_decode_attn_splitk_cpu(
    q_rot: Pointer[Float32, ImmutAnyOrigin],
    k_packed: Pointer[UInt8, ImmutAnyOrigin],
    k_rms: Pointer[Float32, ImmutAnyOrigin],
    v_packed: Pointer[UInt8, ImmutAnyOrigin],
    v_rms: Pointer[Float32, ImmutAnyOrigin],
    betas: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
    attn_scale_ptr: Pointer[Float32, ImmutAnyOrigin],
    out_rot: Pointer[Float32, MutAnyOrigin],
    batch_sz: Int,
    n_q_heads: Int,
    n_kv_heads: Int,
    max_seq_len: Int,
    bytes_per_vec_k: Int,
    bytes_per_vec_v: Int,
    dim: Int,
    max_partitions: Int,
    cfg_len: Int = 4,
    betas_len: Int = 8,
):
    """Exact CPU reference for CUDA-graph-safe split-K E8 decode attention."""
    var q_k = Int32(cfg.unsafe_load(0))
    var bpb_k = Int(cfg.unsafe_load(1))
    var req_seq = Int(cfg.unsafe_load(2))
    var seq_len = req_seq if (req_seq > 0 and req_seq < max_seq_len) else max_seq_len
    var cfg_gqa = Int(cfg.unsafe_load(3))
    var gqa_ratio = cfg_gqa if cfg_gqa > 0 else (n_q_heads // n_kv_heads)
    var q_v = q_k
    var bpb_v = bpb_k
    if cfg_len >= 6:
        var raw_qv = Int32(cfg.unsafe_load(4))
        var raw_bpbv = Int(cfg.unsafe_load(5))
        if raw_qv > Int32(0):
            q_v = raw_qv
        if raw_bpbv > 0:
            bpb_v = raw_bpbv
    var v_beta_off = 8 if betas_len >= 16 else 0
    var attn_scale = attn_scale_ptr.unsafe_load(0)
    var n_blocks = dim >> 3

    var eff_max_parts = 64 if max_partitions > 64 else max_partitions
    var split_k = E8SplitKPartition.compute(seq_len, eff_max_parts)
    var mp = Int(split_k.max_num_partitions)
    var part_m = stack_allocation[64, Float32]()
    var part_l = stack_allocation[64, Float32]()
    var part_out = stack_allocation[64 * 256, Float32]()

    for b in range(batch_sz):
        for qh in range(n_q_heads):
            var kvh = qh // gqa_ratio
            var q_head_idx = b * n_q_heads + qh
            var kv_head_idx = b * n_kv_heads + kvh
            var q_ptr = q_rot.unsafe_offset(q_head_idx * dim)
            var out_ptr = out_rot.unsafe_offset(q_head_idx * dim)
            var kp_head = k_packed.unsafe_offset(kv_head_idx * max_seq_len * bytes_per_vec_k)
            var kr_head = k_rms.unsafe_offset(kv_head_idx * max_seq_len)
            var vp_head = v_packed.unsafe_offset(kv_head_idx * max_seq_len * bytes_per_vec_v)
            var vr_head = v_rms.unsafe_offset(kv_head_idx * max_seq_len)

            for p_idx in range(mp):
                if not split_k.is_active(p_idx):
                    part_m.unsafe_store(p_idx, Float32(-1e30))
                    part_l.unsafe_store(p_idx, Float32(0.0))
                    continue

                var rng = split_k.token_range(p_idx, seq_len)
                var p_out = part_out.unsafe_offset(p_idx * 256)
                for d in range(dim):
                    p_out.unsafe_store(d, Float32(0.0))

                var m_cur = Float32(-1e30)
                var l_cur = Float32(0.0)
                var has_tok = False
                for t in range(rng[0], rng[1]):
                    var kp = kp_head.unsafe_offset(t * bytes_per_vec_k)
                    var dot = Float32(0.0)
                    for blk in range(n_blocks):
                        var kb = _unpack_e8_block_rt(kp, blk, n_blocks, bpb_k)
                        var k_vec = _decode_e8_block_rt(kb[0], betas.unsafe_load(kb[1]), q_k)
                        var q_vec = q_ptr.unsafe_load[width=8](blk * 8)
                        dot += (q_vec * k_vec).reduce_add()
                    var score = dot * kr_head.unsafe_load(t) * attn_scale
                    var do_v = True
                    var alpha = Float32(1.0)
                    var w_exp = Float32(1.0)
                    if not has_tok:
                        m_cur = score
                        l_cur = Float32(1.0)
                        alpha = Float32(0.0)
                        has_tok = True
                    elif score > m_cur:
                        alpha = exp(m_cur - score)
                        m_cur = score
                        l_cur = l_cur * alpha + Float32(1.0)
                    else:
                        var s_diff = score - m_cur
                        if s_diff < E8_V_SKIP_THRESHOLD:
                            do_v = False
                        else:
                            w_exp = exp(s_diff)
                            l_cur += w_exp

                    if do_v:
                        var v_alpha = SIMD[DType.float32, 8](alpha)
                        var v_scale = w_exp * vr_head.unsafe_load(t)
                        var vp = vp_head.unsafe_offset(t * bytes_per_vec_v)
                        for blk in range(n_blocks):
                            var vb = _unpack_e8_block_rt(vp, blk, n_blocks, bpb_v)
                            var v_vec = _decode_e8_block_rt(
                                vb[0], betas.unsafe_load(v_beta_off + vb[1]) * v_scale, q_v
                            )
                            var base = blk * 8
                            var cur = p_out.unsafe_load[width=8](base)
                            p_out.unsafe_store[width=8](base, cur * v_alpha + v_vec)

                part_m.unsafe_store(p_idx, m_cur)
                part_l.unsafe_store(p_idx, l_cur)

            var m_global = Float32(-1e30)
            var any_valid = False
            for p_idx in range(Int(split_k.active_partitions)):
                if part_l.unsafe_load(p_idx) > Float32(0.0):
                    var mp_val = part_m.unsafe_load(p_idx)
                    if not any_valid or mp_val > m_global:
                        m_global = mp_val
                        any_valid = True
            var l_global = Float32(0.0)
            for p_idx in range(Int(split_k.active_partitions)):
                var lp = part_l.unsafe_load(p_idx)
                if lp > Float32(0.0):
                    l_global += lp * exp(part_m.unsafe_load(p_idx) - m_global)
            var denom = l_global if l_global > Float32(1e-12) else Float32(1e-12)
            var inv_l = Float32(1.0) / denom

            for d in range(dim):
                var acc = Float32(0.0)
                for p_idx in range(Int(split_k.active_partitions)):
                    var lp = part_l.unsafe_load(p_idx)
                    if lp > Float32(0.0):
                        var wp = exp(part_m.unsafe_load(p_idx) - m_global)
                        acc += part_out.unsafe_load(p_idx * 256 + d) * wp
                out_ptr.unsafe_store(d, acc * inv_l)


@export("mate_e8_decode_attn_splitk_cpu")
def mate_e8_decode_attn_splitk_cpu(
    out_rot: Pointer[Float32, MutAnyOrigin],
    q_rot: Pointer[Float32, ImmutAnyOrigin],
    k_packed: Pointer[UInt8, ImmutAnyOrigin],
    k_rms: Pointer[Float32, ImmutAnyOrigin],
    v_packed: Pointer[UInt8, ImmutAnyOrigin],
    v_rms: Pointer[Float32, ImmutAnyOrigin],
    betas: Pointer[Float32, ImmutAnyOrigin],
    cfg: Pointer[Int32, ImmutAnyOrigin],
    attn_scale_ptr: Pointer[Float32, ImmutAnyOrigin],
    batch_sz: Int,
    n_q_heads: Int,
    n_kv_heads: Int,
    max_seq_len: Int,
    bytes_per_vec_k: Int,
    bytes_per_vec_v: Int,
    dim: Int,
    max_partitions: Int,
    cfg_len: Int,
    betas_len: Int,
) abi("C"):
    """Standalone C-ABI CPU entrypoint for CUDA-graph-safe split-K E8 decode attention."""
    _e8_decode_attn_splitk_cpu(
        q_rot, k_packed, k_rms, v_packed, v_rms, betas, cfg, attn_scale_ptr, out_rot,
        batch_sz, n_q_heads, n_kv_heads, max_seq_len,
        bytes_per_vec_k, bytes_per_vec_v, dim, max_partitions, cfg_len, betas_len,
    )


@extensibility.register("mate_e8_decode_attn_splitk")
struct MateE8DecodeAttnSplitKOp:
    @staticmethod
    def execute[
        target: StaticString,
    ](
        out_rot: Some[Output & Tensor & TileTensorable],
        partial_out: Some[Output & Tensor & TileTensorable],
        partial_m: Some[Output & Tensor & TileTensorable],
        partial_l: Some[Output & Tensor & TileTensorable],
        q_rot: Some[Input & Tensor & TileTensorable],
        k_packed: Some[Input & Tensor & TileTensorable],
        k_rms: Some[Input & Tensor & TileTensorable],
        v_packed: Some[Input & Tensor & TileTensorable],
        v_rms: Some[Input & Tensor & TileTensorable],
        betas: Some[Input & Tensor & TileTensorable],
        cfg: Some[Input & Tensor & TileTensorable],
        attn_scale: Some[Input & Tensor & TileTensorable],
        ctx: DeviceContext,
    ) raises:
        var out_t = out_rot.to_tile_tensor()
        var q_t = q_rot.to_tile_tensor()
        var kp_t = k_packed.to_tile_tensor()
        var kr_t = k_rms.to_tile_tensor()
        var vp_t = v_packed.to_tile_tensor()
        var vr_t = v_rms.to_tile_tensor()
        var b_t = betas.to_tile_tensor()
        var cfg_t = cfg.to_tile_tensor()
        var sc_t = attn_scale.to_tile_tensor()
        var po_t = partial_out.to_tile_tensor()
        var pm_t = partial_m.to_tile_tensor()
        var pl_t = partial_l.to_tile_tensor()

        var batch_sz = Int(out_t.dim[0]())
        var n_q_heads = Int(out_t.dim[1]())
        var dim = Int(out_t.dim[2]())
        var n_kv_heads = Int(kp_t.dim[1]())
        var max_seq_len = Int(kp_t.dim[2]())
        var bytes_per_vec_k = Int(kp_t.dim[3]())
        var bytes_per_vec_v = Int(vp_t.dim[3]())
        var cfg_len = Int(cfg_t.dim[0]())
        var betas_len = Int(b_t.dim[0]())
        var max_partitions = Int(pm_t.dim[2]())
        if max_partitions <= 0:
            max_partitions = 1
        if (
            batch_sz == 0
            or n_q_heads == 0
            or n_kv_heads == 0
            or max_seq_len == 0
            or dim == 0
            or (dim & 7) != 0
            or dim > 256
        ):
            return

        var out_ptr = out_t.ptr.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]().unsafe_bitcast[Float32]()
        var q_ptr = q_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var kp_ptr = kp_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[UInt8]()
        var kr_ptr = kr_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var vp_ptr = vp_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[UInt8]()
        var vr_ptr = vr_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var b_ptr = b_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var cfg_ptr = cfg_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Int32]()
        var sc_ptr = sc_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()

        comptime if is_cpu[target]():
            _e8_decode_attn_splitk_cpu(
                q_ptr, kp_ptr, kr_ptr, vp_ptr, vr_ptr, b_ptr, cfg_ptr, sc_ptr, out_ptr,
                batch_sz, n_q_heads, n_kv_heads, max_seq_len,
                bytes_per_vec_k, bytes_per_vec_v, dim, max_partitions, cfg_len, betas_len,
            )
        elif is_gpu[target]():
            var ws = E8WorkspaceView(
                po_t.ptr.unsafe_bitcast[Float32](),
                pm_t.ptr.unsafe_bitcast[Float32](),
                pl_t.ptr.unsafe_bitcast[Float32](),
                Int32(max_partitions),
                Int32(dim),
            )
            ctx.enqueue_function[e8_decode_attn_splitk_gpu_kernel](
                q_ptr,
                kp_ptr,
                kr_ptr,
                vp_ptr,
                vr_ptr,
                b_ptr,
                cfg_ptr,
                sc_ptr,
                ws,
                Int64(batch_sz),
                Int64(n_q_heads),
                Int64(n_kv_heads),
                Int64(max_seq_len),
                Int64(bytes_per_vec_k),
                Int64(bytes_per_vec_v),
                Int64(cfg_len),
                Int64(betas_len),
                grid_dim=(n_q_heads, batch_sz, max_partitions),
                block_dim=(128,),
            )
            ctx.enqueue_function[e8_decode_attn_splitk_reduce_gpu_kernel](
                ws,
                cfg_ptr,
                out_ptr,
                Int64(batch_sz),
                Int64(n_q_heads),
                Int64(max_seq_len),
                grid_dim=(n_q_heads, batch_sz),
                block_dim=(128,),
            )

