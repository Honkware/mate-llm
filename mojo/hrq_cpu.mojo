"""CPU AVX2 / AVX-512 HRQ (Hadamard-Rotated Quantization) repack, dequant, GEMV, and MoE kernels."""
from std.atomic import Atomic, Ordering
from std.ffi import _Global, external_call
from std.math import exp, round, sqrt
from std.memory import Allocation, Layout, Pointer, alloc, bitcast, dealloc, stack_allocation
from std.sys import llvm_intrinsic
from std.sys.info import CompilationTarget, size_of
from hadamard import _fwht128_reg_inplace
from runtime import (
    ALIGN_64,
    ASYNC_RING_CAP,
    AsyncSpinPool,
    CpuThreadPool,
    ParallelRangeTask,
    _align64,
    _cpu_pause,
    default_num_threads,
)


comptime _HAS_AVX512_BW = CompilationTarget.has_avx512f() and CompilationTarget._has_feature["avx512bw"]()
comptime _HAS_AVX512_VBMI = _HAS_AVX512_BW and CompilationTarget._has_feature["avx512vbmi"]()
comptime _HAS_AVX512_VNNI = _HAS_AVX512_BW and (
    CompilationTarget.has_vnni() or CompilationTarget._has_feature["avx512vnni"]()
)
comptime _HAS_NEON = CompilationTarget.has_neon()
comptime _HAS_NEON_DOTPROD = _HAS_NEON and CompilationTarget._has_feature["dotprod"]()


comptime HRQ_PAIR2D_2B: Int32 = 1
comptime HRQ_BITPLANE_2B: Int32 = 2
comptime HRQ_PAIR2D_25B: Int32 = 3
comptime HRQ_BITPLANE_3B: Int32 = 4
comptime HRQ_VSHUF_4B: Int32 = 5

comptime HRQ_GROUP_SIZE = 128
comptime HRQ_SB_TILE = 4
comptime HRQ_G_TILE = 8
comptime INV_SQRT_128 = Float32(0.08838834764831845)

# Exact additive bitplane weights for unit-variance Gaussian.
comptime BP2_ALPHA0 = Float32(0.5288)
comptime BP2_ALPHA1 = Float32(0.9816)
comptime BP3_ALPHA0 = Float32(0.3007)
comptime BP3_ALPHA1 = Float32(0.6068)
comptime BP3_ALPHA2 = Float32(1.1558)

# 4-bit Lloyd-Max u63 quantization grid (max |u| * |x_i8| * 4 = 63 * 127 * 4 = 32004 <= 32767).
comptime VSHUF4_CMIN = Float32(-2.732595)
comptime VSHUF4_CMAX = Float32(2.732595)
comptime VSHUF4_STEP = Float32(5.46519 / 63.0)


@always_inline
def _pair2d_16_c0_lo() -> SIMD[DType.float32, 8]:
    return SIMD[DType.float32, 8](
        0.23555830121040344,
        -1.155443787574768,
        -1.4898029565811157,
        -0.7578904628753662,
        -0.9228405356407166,
        -0.4150431752204895,
        0.8159381151199341,
        -1.9142135381698608,
    )


@always_inline
def _pair2d_16_c0_hi() -> SIMD[DType.float32, 8]:
    return SIMD[DType.float32, 8](
        0.012365826405584812,
        0.9549494385719299,
        -0.16372568905353546,
        0.028150362893939018,
        0.3987886309623718,
        1.3126885890960693,
        1.4994021654129028,
        1.9775798320770264,
    )


@always_inline
def _pair2d_16_c1_lo() -> SIMD[DType.float32, 8]:
    return SIMD[DType.float32, 8](
        -1.9410507678985596,
        -1.578587532043457,
        1.2024167776107788,
        -0.5876882672309875,
        0.22656066715717316,
        0.8853790760040283,
        -0.5711455941200256,
        -0.2688520550727844,
    )


@always_inline
def _pair2d_16_c1_hi() -> SIMD[DType.float32, 8]:
    return SIMD[DType.float32, 8](
        -0.006439675111323595,
        0.27974075078964233,
        1.9704747200012207,
        -0.9616219997406006,
        0.915831983089447,
        1.4757342338562012,
        -1.330273985862732,
        0.07125231623649597,
    )


@always_inline
def _pair2d_32_c0_lo() -> SIMD[DType.float32, 8]:
    return SIMD[DType.float32, 8](
        0.14913088083267212,
        -1.873191237449646,
        -2.11496901512146,
        -0.73795086145401,
        -1.24590265750885,
        -0.6089996695518494,
        0.5650196671485901,
        -1.3689862489700317,
    )


@always_inline
def _pair2d_32_c0_hi() -> SIMD[DType.float32, 8]:
    return SIMD[DType.float32, 8](
        0.0022505358792841434,
        1.3076967000961304,
        -0.7754808068275452,
        -0.09651941061019897,
        0.6290683746337891,
        0.7035301923751831,
        1.0872890949249268,
        2.197786808013916,
    )


@always_inline
def _pair2d_32_c1_lo() -> SIMD[DType.float32, 8]:
    return SIMD[DType.float32, 8](
        -1.581858515739441,
        -1.5550779104232788,
        1.1164008378982544,
        -1.2752106189727783,
        -0.10529032349586487,
        0.16706013679504395,
        -0.8259301781654358,
        -0.7907001972198486,
    )


@always_inline
def _pair2d_32_c1_hi() -> SIMD[DType.float32, 8]:
    return SIMD[DType.float32, 8](
        -0.2911442816257477,
        -0.5827404260635376,
        2.360422372817993,
        -0.9140729308128357,
        0.48386669158935547,
        2.2081375122070312,
        -1.4137805700302124,
        0.16065911948680878,
    )


@always_inline
def _vshuf4_u63_lut() -> SIMD[DType.int8, 32]:
    return SIMD[DType.int8, 32](
        0, 8, 13, 17, 21, 24, 27, 30, 33, 36, 39, 42, 46, 50, 55, 63,
        0, 8, 13, 17, 21, 24, 27, 30, 33, 36, 39, 42, 46, 50, 55, 63,
    )


@always_inline
def _vshuf4_u63_lut64() -> SIMD[DType.int8, 64]:
    var v32 = _vshuf4_u63_lut()
    return v32.join(v32)


@always_inline
def _bp2_alphas() -> SIMD[DType.float32, 4]:
    return SIMD[DType.float32, 4](BP2_ALPHA0, BP2_ALPHA1, Float32(0.0), Float32(0.0))


@always_inline
def _bp3_alphas() -> SIMD[DType.float32, 4]:
    return SIMD[DType.float32, 4](BP3_ALPHA0, BP3_ALPHA1, BP3_ALPHA2, Float32(0.0))


# AVX2, AVX-512 & ARM NEON SIMD Intrinsics with Portable Fallback

@always_inline
def _vpshufb(tbl: SIMD[DType.int8, 32], idx: SIMD[DType.int8, 32]) -> SIMD[DType.int8, 32]:
    comptime if CompilationTarget.has_avx2():
        return llvm_intrinsic["llvm.x86.avx2.pshuf.b", SIMD[DType.int8, 32]](tbl, idx)
    elif _HAS_NEON:
        comptime M_SHUF = SIMD[DType.uint8, 16](0x8F)
        var i0 = bitcast[DType.int8, 16](bitcast[DType.uint8, 16](idx.slice[16, offset=0]()) & M_SHUF)
        var i1 = bitcast[DType.int8, 16](bitcast[DType.uint8, 16](idx.slice[16, offset=16]()) & M_SHUF)
        var r0 = llvm_intrinsic["llvm.aarch64.neon.tbl1.v16i8", SIMD[DType.int8, 16]](
            tbl.slice[16, offset=0](), i0
        )
        var r1 = llvm_intrinsic["llvm.aarch64.neon.tbl1.v16i8", SIMD[DType.int8, 16]](
            tbl.slice[16, offset=16](), i1
        )
        return r0.join(r1)
    else:
        var out = SIMD[DType.int8, 32](0)
        comptime for i in range(16):
            var k0 = Int(idx[i])
            out[i] = tbl[k0 & 15] if k0 >= 0 else Int8(0)
            var k1 = Int(idx[16 + i])
            out[16 + i] = tbl[16 + (k1 & 15)] if k1 >= 0 else Int8(0)
        return out


@always_inline
def _vpmaddubsw(u: SIMD[DType.int8, 32], s: SIMD[DType.int8, 32]) -> SIMD[DType.int16, 16]:
    comptime if CompilationTarget.has_avx2():
        return llvm_intrinsic["llvm.x86.avx2.pmadd.ub.sw", SIMD[DType.int16, 16]](u, s)
    else:
        var out = SIMD[DType.int16, 16](0)
        var uu = bitcast[DType.uint8, 32](u)
        comptime for i in range(16):
            var a = Int32(uu[2 * i]) * Int32(s[2 * i]) + Int32(uu[2 * i + 1]) * Int32(s[2 * i + 1])
            if a > 32767:
                a = 32767
            elif a < -32768:
                a = -32768
            out[i] = Int16(a)
        return out


@always_inline
def _vpmaddwd(a: SIMD[DType.int16, 16], b: SIMD[DType.int16, 16]) -> SIMD[DType.int32, 8]:
    comptime if CompilationTarget.has_avx2():
        return llvm_intrinsic["llvm.x86.avx2.pmadd.wd", SIMD[DType.int32, 8]](a, b)
    else:
        var out = SIMD[DType.int32, 8](0)
        comptime for i in range(8):
            out[i] = Int32(a[2 * i]) * Int32(b[2 * i]) + Int32(a[2 * i + 1]) * Int32(b[2 * i + 1])
        return out


@always_inline
def _vpsignb(a: SIMD[DType.int8, 32], b: SIMD[DType.int8, 32]) -> SIMD[DType.int8, 32]:
    comptime if CompilationTarget.has_avx2():
        return llvm_intrinsic["llvm.x86.avx2.psign.b", SIMD[DType.int8, 32]](a, b)
    else:
        var zero = SIMD[DType.int8, 32](0)
        var neg = b.lt(zero)
        var is_z = b.eq(zero)
        return is_z.select(zero, neg.select(-a, a))


@always_inline
def _vpavgb(a: SIMD[DType.uint8, 32], b: SIMD[DType.uint8, 32]) -> SIMD[DType.uint8, 32]:
    comptime if CompilationTarget.has_avx2():
        return llvm_intrinsic["llvm.x86.avx2.pavg.b", SIMD[DType.uint8, 32]](a, b)
    else:
        var s = a.cast[DType.uint16]() + b.cast[DType.uint16]() + SIMD[DType.uint16, 32](1)
        return (s >> UInt16(1)).cast[DType.uint8]()


@always_inline
def _vpshufb_512(tbl: SIMD[DType.int8, 64], idx: SIMD[DType.int8, 64]) -> SIMD[DType.int8, 64]:
    comptime if _HAS_AVX512_BW:
        return llvm_intrinsic["llvm.x86.avx512.pshuf.b.512", SIMD[DType.int8, 64]](tbl, idx)
    else:
        var lo = _vpshufb(tbl.slice[32, offset=0](), idx.slice[32, offset=0]())
        var hi = _vpshufb(tbl.slice[32, offset=32](), idx.slice[32, offset=32]())
        return lo.join(hi)


@always_inline
def _vpermb_512(tbl: SIMD[DType.int8, 64], idx: SIMD[DType.int8, 64]) -> SIMD[DType.int8, 64]:
    comptime if _HAS_AVX512_VBMI:
        return llvm_intrinsic["llvm.x86.avx512.permvar.qi.512", SIMD[DType.int8, 64]](tbl, idx)
    elif _HAS_NEON:
        comptime M63 = SIMD[DType.uint8, 16](0x3F)
        var t0 = tbl.slice[16, offset=0]()
        var t1 = tbl.slice[16, offset=16]()
        var t2 = tbl.slice[16, offset=32]()
        var t3 = tbl.slice[16, offset=48]()
        var i0 = bitcast[DType.int8, 16](bitcast[DType.uint8, 16](idx.slice[16, offset=0]()) & M63)
        var i1 = bitcast[DType.int8, 16](bitcast[DType.uint8, 16](idx.slice[16, offset=16]()) & M63)
        var i2 = bitcast[DType.int8, 16](bitcast[DType.uint8, 16](idx.slice[16, offset=32]()) & M63)
        var i3 = bitcast[DType.int8, 16](bitcast[DType.uint8, 16](idx.slice[16, offset=48]()) & M63)
        var r0 = llvm_intrinsic["llvm.aarch64.neon.tbl4.v16i8", SIMD[DType.int8, 16]](t0, t1, t2, t3, i0)
        var r1 = llvm_intrinsic["llvm.aarch64.neon.tbl4.v16i8", SIMD[DType.int8, 16]](t0, t1, t2, t3, i1)
        var r2 = llvm_intrinsic["llvm.aarch64.neon.tbl4.v16i8", SIMD[DType.int8, 16]](t0, t1, t2, t3, i2)
        var r3 = llvm_intrinsic["llvm.aarch64.neon.tbl4.v16i8", SIMD[DType.int8, 16]](t0, t1, t2, t3, i3)
        return r0.join(r1).join(r2.join(r3))
    else:
        var out = SIMD[DType.int8, 64](0)
        comptime for i in range(64):
            out[i] = tbl[Int(idx[i]) & 63]
        return out


@always_inline
def _vpavgb_512(a: SIMD[DType.uint8, 64], b: SIMD[DType.uint8, 64]) -> SIMD[DType.uint8, 64]:
    comptime if _HAS_AVX512_BW:
        return llvm_intrinsic["llvm.x86.avx512.pavg.b.512", SIMD[DType.uint8, 64]](a, b)
    else:
        var lo = _vpavgb(a.slice[32, offset=0](), b.slice[32, offset=0]())
        var hi = _vpavgb(a.slice[32, offset=32](), b.slice[32, offset=32]())
        return lo.join(hi)


@always_inline
def _vpdpbusd_512(
    acc: SIMD[DType.int32, 16],
    u: SIMD[DType.int8, 64],
    s: SIMD[DType.int8, 64],
) -> SIMD[DType.int32, 16]:
    comptime if _HAS_AVX512_VNNI:
        return llvm_intrinsic["llvm.x86.avx512.vpdpbusd.512", SIMD[DType.int32, 16]](acc, u, s)
    elif _HAS_NEON_DOTPROD:
        # Exact unsigned u8 x signed i8 via bit-split into non-negative i8 halves:
        # u = (u & 0x7F) + 128 * (u >> 7), both fitting in [0, 127] for exact sdot.
        comptime ZERO4 = SIMD[DType.int32, 4](0)
        comptime M7F = SIMD[DType.uint8, 64](0x7F)
        var uu = bitcast[DType.uint8, 64](u)
        var u_lo = bitcast[DType.int8, 64](uu & M7F)
        var u_hi = bitcast[DType.int8, 64](uu >> UInt8(7))
        var a0 = llvm_intrinsic["llvm.aarch64.neon.sdot.v4i32.v16i8", SIMD[DType.int32, 4]](
            acc.slice[4, offset=0](), u_lo.slice[16, offset=0](), s.slice[16, offset=0]()
        ) + (
            llvm_intrinsic["llvm.aarch64.neon.sdot.v4i32.v16i8", SIMD[DType.int32, 4]](
                ZERO4, u_hi.slice[16, offset=0](), s.slice[16, offset=0]()
            )
            << Int32(7)
        )
        var a1 = llvm_intrinsic["llvm.aarch64.neon.sdot.v4i32.v16i8", SIMD[DType.int32, 4]](
            acc.slice[4, offset=4](), u_lo.slice[16, offset=16](), s.slice[16, offset=16]()
        ) + (
            llvm_intrinsic["llvm.aarch64.neon.sdot.v4i32.v16i8", SIMD[DType.int32, 4]](
                ZERO4, u_hi.slice[16, offset=16](), s.slice[16, offset=16]()
            )
            << Int32(7)
        )
        var a2 = llvm_intrinsic["llvm.aarch64.neon.sdot.v4i32.v16i8", SIMD[DType.int32, 4]](
            acc.slice[4, offset=8](), u_lo.slice[16, offset=32](), s.slice[16, offset=32]()
        ) + (
            llvm_intrinsic["llvm.aarch64.neon.sdot.v4i32.v16i8", SIMD[DType.int32, 4]](
                ZERO4, u_hi.slice[16, offset=32](), s.slice[16, offset=32]()
            )
            << Int32(7)
        )
        var a3 = llvm_intrinsic["llvm.aarch64.neon.sdot.v4i32.v16i8", SIMD[DType.int32, 4]](
            acc.slice[4, offset=12](), u_lo.slice[16, offset=48](), s.slice[16, offset=48]()
        ) + (
            llvm_intrinsic["llvm.aarch64.neon.sdot.v4i32.v16i8", SIMD[DType.int32, 4]](
                ZERO4, u_hi.slice[16, offset=48](), s.slice[16, offset=48]()
            )
            << Int32(7)
        )
        return a0.join(a1).join(a2.join(a3))
    else:
        comptime ONES_I16 = SIMD[DType.int16, 16](1)
        var d0 = _vpmaddwd(_vpmaddubsw(u.slice[32, offset=0](), s.slice[32, offset=0]()), ONES_I16)
        var d1 = _vpmaddwd(_vpmaddubsw(u.slice[32, offset=32](), s.slice[32, offset=32]()), ONES_I16)
        return acc + d0.join(d1)


@always_inline
def _load_bcast128(p: Pointer[Int8, ImmutAnyOrigin], off: Int) -> SIMD[DType.int8, 32]:
    var lo = p.unsafe_load[width=16](off)
    return lo.join(lo)


@always_inline
def _load_bcast128_512(p: Pointer[Int8, ImmutAnyOrigin], off: Int) -> SIMD[DType.int8, 64]:
    var lo = p.unsafe_load[width=16](off)
    var v32 = lo.join(lo)
    return v32.join(v32)


@always_inline
def _load_pair25_u8_tbl64(p: Pointer[Int8, ImmutAnyOrigin], off: Int) -> SIMD[DType.int8, 64]:
    """Build 32-entry signed+biased lookup table [+(lut)^0x80, -(lut)^0x80] for single-op vpermb."""
    comptime SIGN_XOR_16 = SIMD[DType.uint8, 16](0x80)
    var v = p.unsafe_load[width=16](off)
    var pos_u = bitcast[DType.int8, 16](bitcast[DType.uint8, 16](v) ^ SIGN_XOR_16)
    var neg_u = bitcast[DType.int8, 16](bitcast[DType.uint8, 16](-v) ^ SIGN_XOR_16)
    var t32 = pos_u.join(neg_u)
    return t32.join(t32)


@always_inline
def _shift_bit_to_4[BIT: Int](s: SIMD[DType.uint8, 64]) -> SIMD[DType.int8, 64]:
    """Isolate bit BIT of each byte and align it into bit 4 (0x10) for 5-bit vpermb indexing."""
    comptime M4 = SIMD[DType.uint8, 64](0x10)
    comptime if BIT < 4:
        return bitcast[DType.int8, 64]((s << UInt8(4 - BIT)) & M4)
    elif BIT == 4:
        return bitcast[DType.int8, 64](s & M4)
    else:
        return bitcast[DType.int8, 64]((s >> UInt8(BIT - 4)) & M4)


@always_inline
def _i16x16_to_f32_pair(
    v: SIMD[DType.int16, 16]
) -> Tuple[SIMD[DType.float32, 8], SIMD[DType.float32, 8]]:
    var lo = v.slice[8, offset=0]().cast[DType.int32]().cast[DType.float32]()
    var hi = v.slice[8, offset=8]().cast[DType.int32]().cast[DType.float32]()
    return (lo, hi)


@always_inline
def _i16x32_to_f32_pair16(
    v: SIMD[DType.int16, 32]
) -> Tuple[SIMD[DType.float32, 16], SIMD[DType.float32, 16]]:
    var lo = v.slice[16, offset=0]().cast[DType.int32]().cast[DType.float32]()
    var hi = v.slice[16, offset=16]().cast[DType.int32]().cast[DType.float32]()
    return (lo, hi)


@always_inline
def _fwht8_reg(v_in: SIMD[DType.float32, 8]) -> SIMD[DType.float32, 8]:
    comptime SGN1 = SIMD[DType.float32, 8](1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0)
    comptime SGN2 = SIMD[DType.float32, 8](1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0)
    comptime SGN4 = SIMD[DType.float32, 8](1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0)
    var v = v_in.shuffle[0, 0, 2, 2, 4, 4, 6, 6]() + v_in.shuffle[1, 1, 3, 3, 5, 5, 7, 7]() * SGN1
    v = v.shuffle[0, 1, 0, 1, 4, 5, 4, 5]() + v.shuffle[2, 3, 2, 3, 6, 7, 6, 7]() * SGN2
    v = v.shuffle[0, 1, 2, 3, 0, 1, 2, 3]() + v.shuffle[4, 5, 6, 7, 4, 5, 6, 7]() * SGN4
    return v


@always_inline
def _fwht128_inplace[m: MutOrigin](buf: Pointer[Float32, m]):
    """Normalized in-place 128-point FWHT (16-wide ZMM registers on AVX-512F, 8-wide fallback)."""
    comptime if CompilationTarget.has_avx512f():
        _fwht128_reg_inplace(buf, INV_SQRT_128, True)
        return

    var i = 0
    while i < 128:
        buf.unsafe_store[width=8](i, _fwht8_reg(buf.unsafe_load[width=8](i)))
        i += 8

    comptime for stage in range(4):
        comptime stride = 8 << stage
        comptime step = stride * 2
        var base = 0
        while base < 128:
            var j = 0
            while j < stride:
                var u = buf.unsafe_load[width=8](base + j)
                var v = buf.unsafe_load[width=8](base + j + stride)
                comptime if stage == 3:
                    comptime VS = SIMD[DType.float32, 8](INV_SQRT_128)
                    buf.unsafe_store[width=8](base + j, (u + v) * VS)
                    buf.unsafe_store[width=8](base + j + stride, (u - v) * VS)
                else:
                    buf.unsafe_store[width=8](base + j, u + v)
                    buf.unsafe_store[width=8](base + j + stride, u - v)
                j += 8
            base += step


# Layout Sizing, Repacking, and Dequantization

@always_inline
def _hrq_group_bytes(fmt: Int32) -> Int:
    if fmt == HRQ_PAIR2D_2B:
        return 32 * 32
    if fmt == HRQ_BITPLANE_2B:
        return 16 * 2 * 32
    if fmt == HRQ_PAIR2D_25B:
        return 8 * 160
    if fmt == HRQ_BITPLANE_3B:
        return 16 * 3 * 32
    if fmt == HRQ_VSHUF_4B:
        return 16 * 64
    return -1


def hrq_repacked_nbytes(fmt: Int32, n: Int32, k: Int32) -> Int64:
    """Return exact byte count required for repacked HRQ weights, or -1 if invalid."""
    var ni = Int(n)
    var ki = Int(k)
    if ni <= 0 or ki <= 0 or (ki & 127) != 0:
        return Int64(-1)
    var ng = ki >> 7
    var gb = _hrq_group_bytes(fmt)
    if gb < 0:
        return Int64(-1)
    if fmt == HRQ_VSHUF_4B:
        var n_sb16 = (ni + 15) >> 4
        return Int64(n_sb16) * Int64(ng) * Int64(gb)
    var n_tiles = (ni + 127) >> 7
    return Int64(n_tiles * HRQ_SB_TILE) * Int64(ng) * Int64(gb)


def hrq_scales_nbytes(fmt: Int32, n: Int32, k: Int32) -> Int64:
    """Return exact byte count required for repacked FP16 HRQ scales, or -1 if invalid."""
    var ni = Int(n)
    var ki = Int(k)
    if ni <= 0 or ki <= 0 or (ki & 127) != 0:
        return Int64(-1)
    if _hrq_group_bytes(fmt) < 0:
        return Int64(-1)
    var ng = ki >> 7
    if fmt == HRQ_VSHUF_4B:
        var n_sb16 = (ni + 15) >> 4
        return Int64(n_sb16) * Int64(ng) * Int64(16 * 2)
    var n_tiles = (ni + 127) >> 7
    return Int64(n_tiles * HRQ_SB_TILE) * Int64(ng) * Int64(32 * 2)


@always_inline
def _store_r32_scales(
    scales_src: Pointer[UInt16, ImmutAnyOrigin],
    sp: Pointer[UInt16, MutAnyOrigin],
    row_base: Int,
    g: Int,
    n_rows: Int,
    ng: Int,
):
    """Store 32 row scales in [even_lo(8), even_hi(8), odd_lo(8), odd_hi(8)] order."""
    for i in range(8):
        var r_e0 = row_base + 2 * i
        var r_e1 = row_base + 16 + 2 * i
        var r_o0 = row_base + 2 * i + 1
        var r_o1 = row_base + 16 + 2 * i + 1
        sp.unsafe_store(i, scales_src.unsafe_load(r_e0 * ng + g) if r_e0 < n_rows else UInt16(0))
        sp.unsafe_store(8 + i, scales_src.unsafe_load(r_e1 * ng + g) if r_e1 < n_rows else UInt16(0))
        sp.unsafe_store(16 + i, scales_src.unsafe_load(r_o0 * ng + g) if r_o0 < n_rows else UInt16(0))
        sp.unsafe_store(24 + i, scales_src.unsafe_load(r_o1 * ng + g) if r_o1 < n_rows else UInt16(0))


def hrq_repack(
    fmt: Int32,
    codes_ptr: Pointer[UInt8, ImmutAnyOrigin],
    scales_f16_ptr: Pointer[UInt16, ImmutAnyOrigin],
    n: Int32,
    k: Int32,
    out_packed_ptr: Pointer[UInt8, MutAnyOrigin],
    out_scales_f16_ptr: Pointer[UInt16, MutAnyOrigin],
) -> Int32:
    """Repack canonical HRQ codes and FP16 scales into cache-tiled SIMD layouts."""
    var ni = Int(n)
    var ki = Int(k)
    if ni <= 0 or ki <= 0 or (ki & 127) != 0:
        return Int32(-1)
    if Int(codes_ptr) == 0 or Int(scales_f16_ptr) == 0 or Int(out_packed_ptr) == 0 or Int(out_scales_f16_ptr) == 0:
        return Int32(-2)
    var ng = ki >> 7

    if fmt == HRQ_PAIR2D_2B:
        comptime GB = 32 * 32
        var n_tiles = (ni + 127) >> 7
        var row_bytes = ki >> 2
        var tile_w_stride = HRQ_SB_TILE * ng * GB
        var tile_s_stride = HRQ_SB_TILE * ng * 32
        for t in range(n_tiles):
            var wp = out_packed_ptr.unsafe_offset(t * tile_w_stride)
            var sp = out_scales_f16_ptr.unsafe_offset(t * tile_s_stride)
            var g0 = 0
            while g0 < ng:
                var g1 = min(g0 + HRQ_G_TILE, ng)
                for sbi in range(HRQ_SB_TILE):
                    var row_base = (t * HRQ_SB_TILE + sbi) * 32
                    for g in range(g0, g1):
                        var g_col_off = g * 32
                        for c in range(32):
                            var dst_c = wp.unsafe_offset(c * 32)
                            for r in range(32):
                                var row = row_base + r
                                if row < ni:
                                    dst_c.unsafe_store(r, codes_ptr.unsafe_load(row * row_bytes + g_col_off + c))
                                else:
                                    dst_c.unsafe_store(r, UInt8(0))
                        _store_r32_scales(scales_f16_ptr, sp, row_base, g, ni, ng)
                        wp = wp.unsafe_offset(GB)
                        sp = sp.unsafe_offset(32)
                g0 = g1
        return Int32(0)

    if fmt == HRQ_BITPLANE_2B:
        comptime GB = 16 * 2 * 32
        var n_tiles = (ni + 127) >> 7
        var row_bytes = ki >> 2
        var tile_w_stride = HRQ_SB_TILE * ng * GB
        var tile_s_stride = HRQ_SB_TILE * ng * 32
        for t in range(n_tiles):
            var wp = out_packed_ptr.unsafe_offset(t * tile_w_stride)
            var sp = out_scales_f16_ptr.unsafe_offset(t * tile_s_stride)
            var g0 = 0
            while g0 < ng:
                var g1 = min(g0 + HRQ_G_TILE, ng)
                for sbi in range(HRQ_SB_TILE):
                    var row_base = (t * HRQ_SB_TILE + sbi) * 32
                    for g in range(g0, g1):
                        var g_col_off = g * 32
                        for c in range(16):
                            var dst_c = wp.unsafe_offset(c * 2 * 32)
                            for r in range(32):
                                var row = row_base + r
                                if row < ni:
                                    var b_q0 = codes_ptr.unsafe_load(row * row_bytes + g_col_off + 2 * c)
                                    var b_q1 = codes_ptr.unsafe_load(row * row_bytes + g_col_off + 2 * c + 1)
                                    var lo0 = (
                                        (b_q0 & UInt8(1))
                                        | (((b_q0 >> UInt8(2)) & UInt8(1)) << UInt8(1))
                                        | (((b_q0 >> UInt8(4)) & UInt8(1)) << UInt8(2))
                                        | (((b_q0 >> UInt8(6)) & UInt8(1)) << UInt8(3))
                                    )
                                    var hi0 = (
                                        (b_q1 & UInt8(1))
                                        | (((b_q1 >> UInt8(2)) & UInt8(1)) << UInt8(1))
                                        | (((b_q1 >> UInt8(4)) & UInt8(1)) << UInt8(2))
                                        | (((b_q1 >> UInt8(6)) & UInt8(1)) << UInt8(3))
                                    )
                                    var lo1 = (
                                        ((b_q0 >> UInt8(1)) & UInt8(1))
                                        | (((b_q0 >> UInt8(3)) & UInt8(1)) << UInt8(1))
                                        | (((b_q0 >> UInt8(5)) & UInt8(1)) << UInt8(2))
                                        | (((b_q0 >> UInt8(7)) & UInt8(1)) << UInt8(3))
                                    )
                                    var hi1 = (
                                        ((b_q1 >> UInt8(1)) & UInt8(1))
                                        | (((b_q1 >> UInt8(3)) & UInt8(1)) << UInt8(1))
                                        | (((b_q1 >> UInt8(5)) & UInt8(1)) << UInt8(2))
                                        | (((b_q1 >> UInt8(7)) & UInt8(1)) << UInt8(3))
                                    )
                                    dst_c.unsafe_store(r, lo0 | (hi0 << UInt8(4)))
                                    dst_c.unsafe_store(32 + r, lo1 | (hi1 << UInt8(4)))
                                else:
                                    dst_c.unsafe_store(r, UInt8(0))
                                    dst_c.unsafe_store(32 + r, UInt8(0))
                        _store_r32_scales(scales_f16_ptr, sp, row_base, g, ni, ng)
                        wp = wp.unsafe_offset(GB)
                        sp = sp.unsafe_offset(32)
                g0 = g1
        return Int32(0)

    if fmt == HRQ_PAIR2D_25B:
        comptime GB = 8 * 160
        var n_tiles = (ni + 127) >> 7
        var row_bytes = ki >> 1
        var tile_w_stride = HRQ_SB_TILE * ng * GB
        var tile_s_stride = HRQ_SB_TILE * ng * 32
        for t in range(n_tiles):
            var wp = out_packed_ptr.unsafe_offset(t * tile_w_stride)
            var sp = out_scales_f16_ptr.unsafe_offset(t * tile_s_stride)
            var g0 = 0
            while g0 < ng:
                var g1 = min(g0 + HRQ_G_TILE, ng)
                for sbi in range(HRQ_SB_TILE):
                    var row_base = (t * HRQ_SB_TILE + sbi) * 32
                    for g in range(g0, g1):
                        var g_col_off = g * 64
                        for blk in range(8):
                            var wb = wp.unsafe_offset(blk * 160)
                            for r in range(32):
                                var row = row_base + r
                                if row < ni:
                                    var row_off = row * row_bytes + g_col_off + blk * 8
                                    var sgn_byte = UInt8(0)
                                    for kk in range(4):
                                        var c0 = codes_ptr.unsafe_load(row_off + 2 * kk)
                                        var c1 = codes_ptr.unsafe_load(row_off + 2 * kk + 1)
                                        var idx0 = c0 & UInt8(0x0F)
                                        var idx1 = c1 & UInt8(0x0F)
                                        var s0 = (c0 >> UInt8(4)) & UInt8(1)
                                        var s1 = (c1 >> UInt8(4)) & UInt8(1)
                                        wb.unsafe_store(kk * 32 + r, idx0 | (idx1 << UInt8(4)))
                                        sgn_byte |= (s0 << UInt8(2 * kk)) | (s1 << UInt8(2 * kk + 1))
                                    wb.unsafe_store(128 + r, sgn_byte)
                                else:
                                    for kk in range(4):
                                        wb.unsafe_store(kk * 32 + r, UInt8(0))
                                    wb.unsafe_store(128 + r, UInt8(0))
                        _store_r32_scales(scales_f16_ptr, sp, row_base, g, ni, ng)
                        wp = wp.unsafe_offset(GB)
                        sp = sp.unsafe_offset(32)
                g0 = g1
        return Int32(0)

    if fmt == HRQ_BITPLANE_3B:
        comptime GB = 16 * 3 * 32
        var n_tiles = (ni + 127) >> 7
        var tile_w_stride = HRQ_SB_TILE * ng * GB
        var tile_s_stride = HRQ_SB_TILE * ng * 32
        for t in range(n_tiles):
            var wp = out_packed_ptr.unsafe_offset(t * tile_w_stride)
            var sp = out_scales_f16_ptr.unsafe_offset(t * tile_s_stride)
            var g0 = 0
            while g0 < ng:
                var g1 = min(g0 + HRQ_G_TILE, ng)
                for sbi in range(HRQ_SB_TILE):
                    var row_base = (t * HRQ_SB_TILE + sbi) * 32
                    for g in range(g0, g1):
                        for c in range(16):
                            var dst_c = wp.unsafe_offset(c * 3 * 32)
                            for r in range(32):
                                var row = row_base + r
                                if row < ni:
                                    var base_off = (row * ng + g) * 48
                                    dst_c.unsafe_store(r, codes_ptr.unsafe_load(base_off + c))
                                    dst_c.unsafe_store(32 + r, codes_ptr.unsafe_load(base_off + 16 + c))
                                    dst_c.unsafe_store(64 + r, codes_ptr.unsafe_load(base_off + 32 + c))
                                else:
                                    dst_c.unsafe_store(r, UInt8(0))
                                    dst_c.unsafe_store(32 + r, UInt8(0))
                                    dst_c.unsafe_store(64 + r, UInt8(0))
                        _store_r32_scales(scales_f16_ptr, sp, row_base, g, ni, ng)
                        wp = wp.unsafe_offset(GB)
                        sp = sp.unsafe_offset(32)
                g0 = g1
        return Int32(0)

    if fmt == HRQ_VSHUF_4B:
        comptime GB = 16 * 64
        var n_sb16 = (ni + 15) >> 4
        var row_bytes = ki >> 1
        for sb in range(n_sb16):
            var row_base = sb * 16
            var w_sb = out_packed_ptr.unsafe_offset(sb * ng * GB)
            var sc_sb = out_scales_f16_ptr.unsafe_offset(sb * ng * 16)
            for g in range(ng):
                var w_g = w_sb.unsafe_offset(g * GB)
                var sc_g = sc_sb.unsafe_offset(g * 16)
                for r in range(16):
                    var row = row_base + r
                    sc_g.unsafe_store(r, scales_f16_ptr.unsafe_load(row * ng + g) if row < ni else UInt16(0))
                for c in range(16):
                    var w_c = w_g.unsafe_offset(c * 64)
                    var byte_off0 = g * 64 + c * 4
                    for h in range(2):
                        var dst_h = w_c.unsafe_offset(h * 32)
                        for lane in range(8):
                            var row = row_base + h * 8 + lane
                            if row < ni:
                                var src_off = row * row_bytes + byte_off0
                                # Canonical bytes hold pairs (w0,w1), (w2,w3), (w4,w5), (w6,w7).
                                # R16 packs (w0,w4), (w1,w5), (w2,w6), (w3,w7) to match y0/y1.
                                var p01 = codes_ptr.unsafe_load(src_off + 0)
                                var p23 = codes_ptr.unsafe_load(src_off + 1)
                                var p45 = codes_ptr.unsafe_load(src_off + 2)
                                var p67 = codes_ptr.unsafe_load(src_off + 3)
                                dst_h.unsafe_store(lane * 4 + 0, (p01 & UInt8(0x0F)) | ((p45 & UInt8(0x0F)) << UInt8(4)))
                                dst_h.unsafe_store(lane * 4 + 1, (p01 >> UInt8(4)) | (p45 & UInt8(0xF0)))
                                dst_h.unsafe_store(lane * 4 + 2, (p23 & UInt8(0x0F)) | ((p67 & UInt8(0x0F)) << UInt8(4)))
                                dst_h.unsafe_store(lane * 4 + 3, (p23 >> UInt8(4)) | (p67 & UInt8(0xF0)))
                            else:
                                dst_h.unsafe_store(lane * 4 + 0, UInt8(0))
                                dst_h.unsafe_store(lane * 4 + 1, UInt8(0))
                                dst_h.unsafe_store(lane * 4 + 2, UInt8(0))
                                dst_h.unsafe_store(lane * 4 + 3, UInt8(0))
        return Int32(0)

    return Int32(-3)


def hrq_dequant_f32(
    fmt: Int32,
    codes_ptr: Pointer[UInt8, ImmutAnyOrigin],
    scales_f16_ptr: Pointer[UInt16, ImmutAnyOrigin],
    signs_addr: Int,
    out_f32_ptr: Pointer[Float32, MutAnyOrigin],
    n: Int32,
    k: Int32,
    apply_inv_fwht: Int32,
) -> Int32:
    """Dequantize canonical HRQ codes and scales to FP32, optionally applying inverse signed FWHT."""
    var ni = Int(n)
    var ki = Int(k)
    if ni <= 0 or ki <= 0 or (ki & 127) != 0:
        return Int32(-1)
    if Int(codes_ptr) == 0 or Int(scales_f16_ptr) == 0 or Int(out_f32_ptr) == 0:
        return Int32(-2)
    if _hrq_group_bytes(fmt) < 0:
        return Int32(-3)

    var ng = ki >> 7
    var scales_fp16 = scales_f16_ptr.unsafe_bitcast[Float16]()
    var has_signs = signs_addr != 0
    var do_inv = apply_inv_fwht != Int32(0)

    var c0_tab = stack_allocation[16, Float32]()
    var c1_tab = stack_allocation[16, Float32]()
    var lv4_tab = stack_allocation[16, Float32]()
    if fmt == HRQ_PAIR2D_2B:
        c0_tab.unsafe_store[width=8](0, _pair2d_16_c0_lo())
        c0_tab.unsafe_store[width=8](8, _pair2d_16_c0_hi())
        c1_tab.unsafe_store[width=8](0, _pair2d_16_c1_lo())
        c1_tab.unsafe_store[width=8](8, _pair2d_16_c1_hi())
    elif fmt == HRQ_PAIR2D_25B:
        c0_tab.unsafe_store[width=8](0, _pair2d_32_c0_lo())
        c0_tab.unsafe_store[width=8](8, _pair2d_32_c0_hi())
        c1_tab.unsafe_store[width=8](0, _pair2d_32_c1_lo())
        c1_tab.unsafe_store[width=8](8, _pair2d_32_c1_hi())
    elif fmt == HRQ_VSHUF_4B:
        var u63 = _vshuf4_u63_lut()
        for idx in range(16):
            lv4_tab.unsafe_store(idx, VSHUF4_CMIN + Float32(Int(u63[idx])) * VSHUF4_STEP)

    for row in range(ni):
        var out_row = out_f32_ptr.unsafe_offset(row * ki)
        for g in range(ng):
            var sc = scales_fp16.unsafe_load(row * ng + g).cast[DType.float32]()
            var dst = out_row.unsafe_offset(g * 128)

            if fmt == HRQ_PAIR2D_2B:
                var src_g = codes_ptr.unsafe_offset(row * (ki >> 2) + g * 32)
                for c in range(32):
                    var b = src_g.unsafe_load(c)
                    var i0 = Int(b & UInt8(0x0F))
                    var i1 = Int(b >> UInt8(4))
                    dst.unsafe_store(4 * c + 0, sc * c0_tab.unsafe_load(i0))
                    dst.unsafe_store(4 * c + 1, sc * c1_tab.unsafe_load(i0))
                    dst.unsafe_store(4 * c + 2, sc * c0_tab.unsafe_load(i1))
                    dst.unsafe_store(4 * c + 3, sc * c1_tab.unsafe_load(i1))
            elif fmt == HRQ_BITPLANE_2B:
                var src_g = codes_ptr.unsafe_offset(row * (ki >> 2) + g * 32)
                for q in range(32):
                    var b = src_g.unsafe_load(q)
                    for j in range(4):
                        var b0 = Float32(1.0) if ((b >> UInt8(2 * j)) & UInt8(1)) != UInt8(0) else Float32(-1.0)
                        var b1 = Float32(1.0) if ((b >> UInt8(2 * j + 1)) & UInt8(1)) != UInt8(0) else Float32(-1.0)
                        dst.unsafe_store(4 * q + j, sc * (BP2_ALPHA0 * b0 + BP2_ALPHA1 * b1))
            elif fmt == HRQ_PAIR2D_25B:
                var src_g = codes_ptr.unsafe_offset(row * (ki >> 1) + g * 64)
                for p in range(64):
                    var code = src_g.unsafe_load(p)
                    var idx = Int(code & UInt8(0x0F))
                    var sgn = Float32(-1.0) if ((code >> UInt8(4)) & UInt8(1)) != UInt8(0) else Float32(1.0)
                    var ss = sc * sgn
                    dst.unsafe_store(2 * p + 0, ss * c0_tab.unsafe_load(idx))
                    dst.unsafe_store(2 * p + 1, ss * c1_tab.unsafe_load(idx))
            elif fmt == HRQ_BITPLANE_3B:
                var base_off = (row * ng + g) * 48
                for byte_idx in range(16):
                    var p0 = codes_ptr.unsafe_load(base_off + byte_idx)
                    var p1 = codes_ptr.unsafe_load(base_off + 16 + byte_idx)
                    var p2 = codes_ptr.unsafe_load(base_off + 32 + byte_idx)
                    for bit_j in range(8):
                        var s0 = Float32(1.0) if ((p0 >> UInt8(bit_j)) & UInt8(1)) != UInt8(0) else Float32(-1.0)
                        var s1 = Float32(1.0) if ((p1 >> UInt8(bit_j)) & UInt8(1)) != UInt8(0) else Float32(-1.0)
                        var s2 = Float32(1.0) if ((p2 >> UInt8(bit_j)) & UInt8(1)) != UInt8(0) else Float32(-1.0)
                        dst.unsafe_store(
                            byte_idx * 8 + bit_j,
                            sc * (BP3_ALPHA0 * s0 + BP3_ALPHA1 * s1 + BP3_ALPHA2 * s2),
                        )
            else:
                var src_g = codes_ptr.unsafe_offset(row * (ki >> 1) + g * 64)
                for j in range(64):
                    var b = src_g.unsafe_load(j)
                    dst.unsafe_store(2 * j + 0, sc * lv4_tab.unsafe_load(Int(b & UInt8(0x0F))))
                    dst.unsafe_store(2 * j + 1, sc * lv4_tab.unsafe_load(Int(b >> UInt8(4))))

            if do_inv:
                _fwht128_inplace(dst)
                if has_signs:
                    var sg = Pointer[Int8, ImmutAnyOrigin](unsafe_from_address=signs_addr).unsafe_offset(g * 128)
                    var j = 0
                    while j < 128:
                        var v = dst.unsafe_load[width=8](j)
                        var s = sg.unsafe_load[width=8](j).cast[DType.float32]()
                        dst.unsafe_store[width=8](j, v * s)
                        j += 8

    return Int32(0)


# Activation Prep (Per-128-Group L1-Resident LUT / INT8 Builders)

@always_inline
def _prep_group_pair2d_2b[M_UNROLL: Int](
    blk: Pointer[Float32, ImmutAnyOrigin],
    lut_base: Pointer[Int8, MutAnyOrigin],
    inv_s_base: Pointer[Float32, MutAnyOrigin],
    bias_base: Pointer[Float32, MutAnyOrigin],
    g: Int,
    m_slot: Int,
):
    var c0_lo = _pair2d_16_c0_lo()
    var c0_hi = _pair2d_16_c0_hi()
    var c1_lo = _pair2d_16_c1_lo()
    var c1_hi = _pair2d_16_c1_hi()
    var tmp_f = stack_allocation[32 * 16, Float32]()
    var tmp_b = stack_allocation[32, Float32]()
    var dst_g = lut_base.unsafe_offset(g * 64 * M_UNROLL * 16)

    comptime for sg_idx in range(2):
        var p_off = sg_idx * 32
        var max_span = Float32(1e-8)
        var b_sum = Float32(0.0)
        for p in range(32):
            var pg = p_off + p
            var xe = SIMD[DType.float32, 8](blk.unsafe_load(2 * pg))
            var xo = SIMD[DType.float32, 8](blk.unsafe_load(2 * pg + 1))
            var vlo = xe * c0_lo + xo * c1_lo
            var vhi = xe * c0_hi + xo * c1_hi
            var bp = min(vlo, vhi).reduce_min()
            var mp = max(vlo, vhi).reduce_max()
            if mp - bp > max_span:
                max_span = mp - bp
            tmp_b.unsafe_store(p, bp)
            b_sum += bp
            tmp_f.unsafe_store[width=8](p * 16 + 0, vlo)
            tmp_f.unsafe_store[width=8](p * 16 + 8, vhi)

        var sg = Float32(255.0) / max_span
        var inv_raw = max_span / Float32(255.0)
        # 16 vpavgb instructions per sub-group -> 2*avg = u0 + u1 + 0.5 avg bias -> subtract 8.0 * inv_raw.
        var slot = (g * 2 + sg_idx) * M_UNROLL + m_slot
        inv_s_base.unsafe_store(slot, Float32(2.0) * inv_raw)
        bias_base.unsafe_store(slot, b_sum - Float32(8.0) * inv_raw)
        var v_sg = SIMD[DType.float32, 8](sg)
        for p in range(32):
            var v_bp = SIMD[DType.float32, 8](tmp_b.unsafe_load(p))
            var lo_u = (
                round((tmp_f.unsafe_load[width=8](p * 16 + 0) - v_bp) * v_sg)
                .clamp(Float32(0.0), Float32(255.0))
                .cast[DType.int32]()
                .cast[DType.uint8]()
            )
            var hi_u = (
                round((tmp_f.unsafe_load[width=8](p * 16 + 8) - v_bp) * v_sg)
                .clamp(Float32(0.0), Float32(255.0))
                .cast[DType.int32]()
                .cast[DType.uint8]()
            )
            var off = ((p_off + p) * M_UNROLL + m_slot) * 16
            dst_g.unsafe_store[width=8](off + 0, bitcast[DType.int8, 8](lo_u))
            dst_g.unsafe_store[width=8](off + 8, bitcast[DType.int8, 8](hi_u))


@always_inline
def _prep_group_pair2d_25b[M_UNROLL: Int](
    blk: Pointer[Float32, ImmutAnyOrigin],
    lut_base: Pointer[Int8, MutAnyOrigin],
    inv_s_base: Pointer[Float32, MutAnyOrigin],
    g: Int,
    m_slot: Int,
):
    """Quantize symmetric 2D pair ActLUT into full signed int8 [-127, 127]."""
    var c0_lo = _pair2d_32_c0_lo()
    var c0_hi = _pair2d_32_c0_hi()
    var c1_lo = _pair2d_32_c1_lo()
    var c1_hi = _pair2d_32_c1_hi()
    var tmp_f = stack_allocation[64 * 16, Float32]()

    var vmax = SIMD[DType.float32, 8](1e-8)
    for p in range(64):
        var xe = SIMD[DType.float32, 8](blk.unsafe_load(2 * p))
        var xo = SIMD[DType.float32, 8](blk.unsafe_load(2 * p + 1))
        var vlo = xe * c0_lo + xo * c1_lo
        var vhi = xe * c0_hi + xo * c1_hi
        vmax = max(vmax, max(abs(vlo), abs(vhi)))
        tmp_f.unsafe_store[width=8](p * 16 + 0, vlo)
        tmp_f.unsafe_store[width=8](p * 16 + 8, vhi)

    var amax = vmax.reduce_max()
    var sg = Float32(127.0) / amax
    inv_s_base.unsafe_store(g * M_UNROLL + m_slot, amax / Float32(127.0))
    var v_sg = SIMD[DType.float32, 8](sg)
    var dst_g = lut_base.unsafe_offset(g * 64 * M_UNROLL * 16)
    for p in range(64):
        var lo_i = (
            round(tmp_f.unsafe_load[width=8](p * 16 + 0) * v_sg)
            .clamp(Float32(-127.0), Float32(127.0))
            .cast[DType.int32]()
            .cast[DType.int8]()
        )
        var hi_i = (
            round(tmp_f.unsafe_load[width=8](p * 16 + 8) * v_sg)
            .clamp(Float32(-127.0), Float32(127.0))
            .cast[DType.int32]()
            .cast[DType.int8]()
        )
        var off = (p * M_UNROLL + m_slot) * 16
        dst_g.unsafe_store[width=8](off + 0, lo_i)
        dst_g.unsafe_store[width=8](off + 8, hi_i)


@always_inline
def _prep_group_bitplane[M_UNROLL: Int](
    blk: Pointer[Float32, ImmutAnyOrigin],
    lut_base: Pointer[Int8, MutAnyOrigin],
    inv_s_base: Pointer[Float32, MutAnyOrigin],
    bias_base: Pointer[Float32, MutAnyOrigin],
    g: Int,
    m_slot: Int,
):
    var tmp_f = stack_allocation[32 * 16, Float32]()
    var tmp_b = stack_allocation[32, Float32]()

    var max_span = Float32(1e-8)
    var b_sum = Float32(0.0)
    for q in range(32):
        var x0 = blk.unsafe_load(q * 4 + 0)
        var x1 = blk.unsafe_load(q * 4 + 1)
        var x2 = blk.unsafe_load(q * 4 + 2)
        var x3 = blk.unsafe_load(q * 4 + 3)
        var p0 = -x0 - x1
        var p1 = x0 - x1
        var p2 = -x0 + x1
        var p3 = x0 + x1
        var q0 = -x2 - x3
        var q1 = x2 - x3
        var q2 = -x2 + x3
        var q3 = x2 + x3
        var v_lo = SIMD[DType.float32, 8](
            p0 + q0, p1 + q0, p2 + q0, p3 + q0,
            p0 + q1, p1 + q1, p2 + q1, p3 + q1,
        )
        var v_hi = SIMD[DType.float32, 8](
            p0 + q2, p1 + q2, p2 + q2, p3 + q2,
            p0 + q3, p1 + q3, p2 + q3, p3 + q3,
        )
        var bq = min(v_lo, v_hi).reduce_min()
        var mq = max(v_lo, v_hi).reduce_max()
        if mq - bq > max_span:
            max_span = mq - bq
        tmp_b.unsafe_store(q, bq)
        b_sum += bq
        tmp_f.unsafe_store[width=8](q * 16 + 0, v_lo)
        tmp_f.unsafe_store[width=8](q * 16 + 8, v_hi)

    var sg = Float32(255.0) / max_span
    var inv_raw = max_span / Float32(255.0)
    # 16 vpavgb instructions per bitplane -> 2*avg = u0 + u1 + 0.5 avg bias -> subtract 8.0 * inv_raw.
    inv_s_base.unsafe_store(g * M_UNROLL + m_slot, Float32(2.0) * inv_raw)
    bias_base.unsafe_store(g * M_UNROLL + m_slot, b_sum - Float32(8.0) * inv_raw)
    var v_sg = SIMD[DType.float32, 8](sg)
    var dst_g = lut_base.unsafe_offset(g * 32 * M_UNROLL * 16)
    for q in range(32):
        var v_bq = SIMD[DType.float32, 8](tmp_b.unsafe_load(q))
        var lo_u = (
            round((tmp_f.unsafe_load[width=8](q * 16 + 0) - v_bq) * v_sg)
            .clamp(Float32(0.0), Float32(255.0))
            .cast[DType.int32]()
            .cast[DType.uint8]()
        )
        var hi_u = (
            round((tmp_f.unsafe_load[width=8](q * 16 + 8) - v_bq) * v_sg)
            .clamp(Float32(0.0), Float32(255.0))
            .cast[DType.int32]()
            .cast[DType.uint8]()
        )
        var off = (q * M_UNROLL + m_slot) * 16
        dst_g.unsafe_store[width=8](off + 0, bitcast[DType.int8, 8](lo_u))
        dst_g.unsafe_store[width=8](off + 8, bitcast[DType.int8, 8](hi_u))


@always_inline
def _prep_group_vshuf_4b[M_UNROLL: Int](
    blk: Pointer[Float32, ImmutAnyOrigin],
    x_i32_base: Pointer[Int32, MutAnyOrigin],
    x_sc_base: Pointer[Float32, MutAnyOrigin],
    x_bias_base: Pointer[Float32, MutAnyOrigin],
    g: Int,
    m_slot: Int,
):
    var vmax = SIMD[DType.float32, 8](1e-8)
    var j = 0
    while j < 128:
        vmax = max(vmax, abs(blk.unsafe_load[width=8](j)))
        j += 8
    var amax = vmax.reduce_max()
    var xs = amax / Float32(127.0)
    var inv_xs = SIMD[DType.float32, 8](Float32(127.0) / amax)
    x_sc_base.unsafe_store(g * M_UNROLL + m_slot, xs)

    var vsum = SIMD[DType.int32, 8](0)
    var dst_g = x_i32_base.unsafe_offset(g * 32 * M_UNROLL)
    var qtmp = stack_allocation[128, Int8]()
    j = 0
    while j < 128:
        var qi = (
            round(blk.unsafe_load[width=8](j) * inv_xs)
            .clamp(Float32(-127.0), Float32(127.0))
            .cast[DType.int32]()
        )
        vsum += qi
        qtmp.unsafe_store[width=8](j, qi.cast[DType.int8]())
        j += 8

    var qtmp_i32 = qtmp.unsafe_bitcast[Int32]()
    for q in range(32):
        dst_g.unsafe_store(q * M_UNROLL + m_slot, qtmp_i32.unsafe_load(q))
    x_bias_base.unsafe_store(g * M_UNROLL + m_slot, VSHUF4_CMIN * xs * Float32(vsum.reduce_add()))


@always_inline
def _prep_group_dispatch[M_UNROLL: Int](
    fmt: Int32,
    blk: Pointer[Float32, ImmutAnyOrigin],
    lut_base: Pointer[Int8, MutAnyOrigin],
    inv_s_base: Pointer[Float32, MutAnyOrigin],
    bias_base: Pointer[Float32, MutAnyOrigin],
    g: Int,
    m_slot: Int,
):
    if fmt == HRQ_PAIR2D_2B:
        _prep_group_pair2d_2b[M_UNROLL](blk, lut_base, inv_s_base, bias_base, g, m_slot)
    elif fmt == HRQ_PAIR2D_25B:
        _prep_group_pair2d_25b[M_UNROLL](blk, lut_base, inv_s_base, g, m_slot)
    elif fmt == HRQ_BITPLANE_2B or fmt == HRQ_BITPLANE_3B:
        _prep_group_bitplane[M_UNROLL](blk, lut_base, inv_s_base, bias_base, g, m_slot)
    else:
        _prep_group_vshuf_4b[M_UNROLL](
            blk, lut_base.unsafe_bitcast[Int32](), inv_s_base, bias_base, g, m_slot
        )


def hrq_prep_activations[M_UNROLL: Int](
    fmt: Int32,
    x_f32: Pointer[Float32, ImmutAnyOrigin],
    signs_addr: Int,
    lut_out: Pointer[Int8, MutAnyOrigin],
    inv_s_out: Pointer[Float32, MutAnyOrigin],
    bias_out: Pointer[Float32, MutAnyOrigin],
    in_k: Int,
    apply_fwht: Bool,
):
    """Prepare M_UNROLL token activations into format-specific HRQ LUT or INT8 buffers."""
    var ng = in_k >> 7
    var has_signs = signs_addr != 0
    var blk = stack_allocation[128, Float32]()
    var blk_immut = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(blk))

    comptime for m in range(M_UNROLL):
        var xm = x_f32.unsafe_offset(m * in_k)
        for g in range(ng):
            var off = g * 128
            var j = 0
            if apply_fwht and has_signs:
                var signs_in = Pointer[Int8, ImmutAnyOrigin](unsafe_from_address=signs_addr)
                while j < 128:
                    var xv = xm.unsafe_load[width=8](off + j)
                    var sg = signs_in.unsafe_load[width=8](off + j).cast[DType.float32]()
                    blk.unsafe_store[width=8](j, xv * sg)
                    j += 8
                _fwht128_inplace(blk)
            elif apply_fwht:
                while j < 128:
                    blk.unsafe_store[width=8](j, xm.unsafe_load[width=8](off + j))
                    j += 8
                _fwht128_inplace(blk)
            else:
                while j < 128:
                    blk.unsafe_store[width=8](j, xm.unsafe_load[width=8](off + j))
                    j += 8
            _prep_group_dispatch[M_UNROLL](fmt, blk_immut, lut_out, inv_s_out, bias_out, g, m)


def hrq_fused_res_rmsnorm_prep[M_UNROLL: Int](
    fmt: Int32,
    hidden: Pointer[Float32, MutAnyOrigin],
    res_in: Pointer[Float32, ImmutAnyOrigin],
    norm_w: Pointer[Float32, ImmutAnyOrigin],
    signs_addr: Int,
    lut_out: Pointer[Int8, MutAnyOrigin],
    inv_s_out: Pointer[Float32, MutAnyOrigin],
    bias_out: Pointer[Float32, MutAnyOrigin],
    hidden_dim: Int,
    eps: Float32,
    has_residual: Bool,
):
    """Fused optional residual add + RMSNorm + signs + FWHT128 + HRQ activation prep."""
    var ng = hidden_dim >> 7
    var inv_h = Float32(1.0) / Float32(hidden_dim)
    var has_signs = signs_addr != 0
    var blk = stack_allocation[128, Float32]()
    var blk_immut = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(blk))

    comptime for m in range(M_UNROLL):
        var h_row = hidden.unsafe_offset(m * hidden_dim)
        var r_row = res_in.unsafe_offset(m * hidden_dim)
        var a0 = SIMD[DType.float32, 8](0.0)
        var a1 = SIMD[DType.float32, 8](0.0)
        var a2 = SIMD[DType.float32, 8](0.0)
        var a3 = SIMD[DType.float32, 8](0.0)
        var c = 0
        if has_residual:
            while c + 32 <= hidden_dim:
                var v0 = h_row.unsafe_load[width=8](c) + r_row.unsafe_load[width=8](c)
                var v1 = h_row.unsafe_load[width=8](c + 8) + r_row.unsafe_load[width=8](c + 8)
                var v2 = h_row.unsafe_load[width=8](c + 16) + r_row.unsafe_load[width=8](c + 16)
                var v3 = h_row.unsafe_load[width=8](c + 24) + r_row.unsafe_load[width=8](c + 24)
                h_row.unsafe_store[width=8](c, v0)
                h_row.unsafe_store[width=8](c + 8, v1)
                h_row.unsafe_store[width=8](c + 16, v2)
                h_row.unsafe_store[width=8](c + 24, v3)
                a0 += v0 * v0
                a1 += v1 * v1
                a2 += v2 * v2
                a3 += v3 * v3
                c += 32
        else:
            while c + 32 <= hidden_dim:
                var v0 = h_row.unsafe_load[width=8](c)
                var v1 = h_row.unsafe_load[width=8](c + 8)
                var v2 = h_row.unsafe_load[width=8](c + 16)
                var v3 = h_row.unsafe_load[width=8](c + 24)
                a0 += v0 * v0
                a1 += v1 * v1
                a2 += v2 * v2
                a3 += v3 * v3
                c += 32

        var ss = ((a0 + a1) + (a2 + a3)).reduce_add()
        var rstd = Float32(1.0) / sqrt(ss * inv_h + eps)
        var vr = SIMD[DType.float32, 8](rstd)

        for g in range(ng):
            var off = g * 128
            var j = 0
            if has_signs:
                var signs_in = Pointer[Int8, ImmutAnyOrigin](unsafe_from_address=signs_addr)
                while j < 128:
                    var hv = h_row.unsafe_load[width=8](off + j)
                    var nw = norm_w.unsafe_load[width=8](off + j)
                    var sg = signs_in.unsafe_load[width=8](off + j).cast[DType.float32]()
                    blk.unsafe_store[width=8](j, hv * vr * nw * sg)
                    j += 8
            else:
                while j < 128:
                    var hv = h_row.unsafe_load[width=8](off + j)
                    var nw = norm_w.unsafe_load[width=8](off + j)
                    blk.unsafe_store[width=8](j, hv * vr * nw)
                    j += 8
            _fwht128_inplace(blk)
            _prep_group_dispatch[M_UNROLL](fmt, blk_immut, lut_out, inv_s_out, bias_out, g, m)


def hrq_fused_swiglu_prep[M_UNROLL: Int](
    fmt: Int32,
    gate_up: Pointer[Float32, ImmutAnyOrigin],
    signs_addr: Int,
    lut_out: Pointer[Int8, MutAnyOrigin],
    inv_s_out: Pointer[Float32, MutAnyOrigin],
    bias_out: Pointer[Float32, MutAnyOrigin],
    inter_dim: Int,
):
    """Fused silu(gate) * up + signs + FWHT128 + HRQ activation prep in L1."""
    var ng = inter_dim >> 7
    var stride = inter_dim * 2
    var has_signs = signs_addr != 0
    var v_one = SIMD[DType.float32, 8](1.0)
    var blk = stack_allocation[128, Float32]()
    var blk_immut = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(blk))

    comptime for m in range(M_UNROLL):
        var g_row = gate_up.unsafe_offset(m * stride)
        var u_row = gate_up.unsafe_offset(m * stride + inter_dim)
        for g in range(ng):
            var off = g * 128
            var j = 0
            if has_signs:
                var signs_in = Pointer[Int8, ImmutAnyOrigin](unsafe_from_address=signs_addr)
                while j < 128:
                    var gv = g_row.unsafe_load[width=8](off + j)
                    var uv = u_row.unsafe_load[width=8](off + j)
                    var sg = signs_in.unsafe_load[width=8](off + j).cast[DType.float32]()
                    var sig = v_one / (v_one + exp(-gv))
                    blk.unsafe_store[width=8](j, gv * sig * uv * sg)
                    j += 8
            else:
                while j < 128:
                    var gv = g_row.unsafe_load[width=8](off + j)
                    var uv = u_row.unsafe_load[width=8](off + j)
                    var sig = v_one / (v_one + exp(-gv))
                    blk.unsafe_store[width=8](j, gv * sig * uv)
                    j += 8
            _fwht128_inplace(blk)
            _prep_group_dispatch[M_UNROLL](fmt, blk_immut, lut_out, inv_s_out, bias_out, g, m)


# Contiguous-Strip Tiled GEMV / GEMM Inner Kernels (Formats 1..5)

@always_inline
def _store_r32_row_tile(
    y_out: Pointer[Float32, MutAnyOrigin],
    r_base: Int,
    out_n: Int,
    ye0: SIMD[DType.float32, 8],
    ye1: SIMD[DType.float32, 8],
    yo0: SIMD[DType.float32, 8],
    yo1: SIMD[DType.float32, 8],
):
    if r_base >= out_n:
        return
    var dst = y_out.unsafe_offset(r_base)
    if r_base + 32 <= out_n:
        comptime for i in range(8):
            dst.unsafe_store(2 * i, ye0[i])
            dst.unsafe_store(2 * i + 1, yo0[i])
            dst.unsafe_store(16 + 2 * i, ye1[i])
            dst.unsafe_store(16 + 2 * i + 1, yo1[i])
    else:
        for i in range(8):
            if r_base + 2 * i < out_n:
                dst.unsafe_store(2 * i, ye0[i])
            if r_base + 2 * i + 1 < out_n:
                dst.unsafe_store(2 * i + 1, yo0[i])
            if r_base + 16 + 2 * i < out_n:
                dst.unsafe_store(16 + 2 * i, ye1[i])
            if r_base + 16 + 2 * i + 1 < out_n:
                dst.unsafe_store(16 + 2 * i + 1, yo1[i])


@no_inline
def _gemv_pair2d_2b_m1(
    w_ptr: Pointer[UInt8, ImmutAnyOrigin],
    sc_ptr: Pointer[Float16, ImmutAnyOrigin],
    lut_ptr: Pointer[Int8, ImmutAnyOrigin],
    inv_s_ptr: Pointer[Float32, ImmutAnyOrigin],
    bias_ptr: Pointer[Float32, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    out_n: Int,
    n_groups: Int,
    tile_start: Int,
    tile_end: Int,
):
    comptime MASK_0F = SIMD[DType.int8, 32](0x0F)
    comptime MASK_FF = SIMD[DType.uint16, 16](0x00FF)
    comptime GROUP_BYTES = 32 * 32

    var y_tile = stack_allocation[HRQ_SB_TILE * 32, Float32]()
    var tile_w_stride = HRQ_SB_TILE * n_groups * GROUP_BYTES
    var tile_s_stride = HRQ_SB_TILE * n_groups * 32

    for t in range(tile_start, tile_end):
        for i in range(HRQ_SB_TILE * 32):
            y_tile.unsafe_store(i, Float32(0.0))

        var wp = w_ptr.unsafe_offset(t * tile_w_stride)
        var sp = sc_ptr.unsafe_offset(t * tile_s_stride)
        var g0 = 0
        while g0 < n_groups:
            var g1 = min(g0 + HRQ_G_TILE, n_groups)
            for sbi in range(HRQ_SB_TILE):
                var yt = y_tile.unsafe_offset(sbi * 32)
                var ye0 = yt.unsafe_load[width=8](0)
                var ye1 = yt.unsafe_load[width=8](8)
                var yo0 = yt.unsafe_load[width=8](16)
                var yo1 = yt.unsafe_load[width=8](24)

                for g in range(g0, g1):
                    var lut_g = lut_ptr.unsafe_offset(g * 64 * 16)
                    var ae0 = SIMD[DType.int16, 16](0)
                    var ao0 = SIMD[DType.int16, 16](0)
                    for c in range(16):
                        var t0 = _load_bcast128(lut_g, (2 * c) * 16)
                        var t1 = _load_bcast128(lut_g, (2 * c + 1) * 16)
                        var b = bitcast[DType.int8, 32](wp.unsafe_load[width=32](c * 32))
                        var s = _vpavgb(
                            bitcast[DType.uint8, 32](_vpshufb(t0, b & MASK_0F)),
                            bitcast[DType.uint8, 32](
                                _vpshufb(
                                    t1,
                                    bitcast[DType.int8, 32](bitcast[DType.uint16, 16](b) >> UInt16(4)) & MASK_0F,
                                )
                            ),
                        )
                        var s_u16 = bitcast[DType.uint16, 16](s)
                        ae0 += bitcast[DType.int16, 16](s_u16 & MASK_FF)
                        ao0 += bitcast[DType.int16, 16](s_u16 >> UInt16(8))

                    var ae1 = SIMD[DType.int16, 16](0)
                    var ao1 = SIMD[DType.int16, 16](0)
                    for c in range(16, 32):
                        var t0 = _load_bcast128(lut_g, (2 * c) * 16)
                        var t1 = _load_bcast128(lut_g, (2 * c + 1) * 16)
                        var b = bitcast[DType.int8, 32](wp.unsafe_load[width=32](c * 32))
                        var s = _vpavgb(
                            bitcast[DType.uint8, 32](_vpshufb(t0, b & MASK_0F)),
                            bitcast[DType.uint8, 32](
                                _vpshufb(
                                    t1,
                                    bitcast[DType.int8, 32](bitcast[DType.uint16, 16](b) >> UInt16(4)) & MASK_0F,
                                )
                            ),
                        )
                        var s_u16 = bitcast[DType.uint16, 16](s)
                        ae1 += bitcast[DType.int16, 16](s_u16 & MASK_FF)
                        ao1 += bitcast[DType.int16, 16](s_u16 >> UInt16(8))

                    wp = wp.unsafe_offset(GROUP_BYTES)
                    var inv0 = SIMD[DType.float32, 8](inv_s_ptr.unsafe_load(g * 2))
                    var inv1 = SIMD[DType.float32, 8](inv_s_ptr.unsafe_load(g * 2 + 1))
                    var base_b = SIMD[DType.float32, 8](
                        bias_ptr.unsafe_load(g * 2) + bias_ptr.unsafe_load(g * 2 + 1)
                    )
                    var pe0 = _i16x16_to_f32_pair(ae0)
                    var po0 = _i16x16_to_f32_pair(ao0)
                    var pe1 = _i16x16_to_f32_pair(ae1)
                    var po1 = _i16x16_to_f32_pair(ao1)
                    ye0 += (base_b + pe0[0] * inv0 + pe1[0] * inv1) * sp.unsafe_load[width=8](0).cast[DType.float32]()
                    ye1 += (base_b + pe0[1] * inv0 + pe1[1] * inv1) * sp.unsafe_load[width=8](8).cast[DType.float32]()
                    yo0 += (base_b + po0[0] * inv0 + po1[0] * inv1) * sp.unsafe_load[width=8](16).cast[DType.float32]()
                    yo1 += (base_b + po0[1] * inv0 + po1[1] * inv1) * sp.unsafe_load[width=8](24).cast[DType.float32]()
                    sp = sp.unsafe_offset(32)

                yt.unsafe_store[width=8](0, ye0)
                yt.unsafe_store[width=8](8, ye1)
                yt.unsafe_store[width=8](16, yo0)
                yt.unsafe_store[width=8](24, yo1)
            g0 = g1

        for sbi in range(HRQ_SB_TILE):
            var yt = y_tile.unsafe_offset(sbi * 32)
            _store_r32_row_tile(
                y_out,
                (t * HRQ_SB_TILE + sbi) * 32,
                out_n,
                yt.unsafe_load[width=8](0),
                yt.unsafe_load[width=8](8),
                yt.unsafe_load[width=8](16),
                yt.unsafe_load[width=8](24),
            )


@no_inline
def _gemm_pair2d_2b_multi[M_UNROLL: Int](
    w_ptr: Pointer[UInt8, ImmutAnyOrigin],
    sc_ptr: Pointer[Float16, ImmutAnyOrigin],
    lut_ptr: Pointer[Int8, ImmutAnyOrigin],
    inv_s_ptr: Pointer[Float32, ImmutAnyOrigin],
    bias_ptr: Pointer[Float32, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    out_n: Int,
    n_groups: Int,
    tile_start: Int,
    tile_end: Int,
):
    comptime MASK_0F = SIMD[DType.int8, 32](0x0F)
    comptime MASK_FF = SIMD[DType.uint16, 16](0x00FF)
    comptime GROUP_BYTES = 32 * 32

    var y_tile = stack_allocation[HRQ_SB_TILE * M_UNROLL * 32, Float32]()
    var ae_buf = stack_allocation[2 * M_UNROLL * 16, Int16]()
    var ao_buf = stack_allocation[2 * M_UNROLL * 16, Int16]()
    var tile_w_stride = HRQ_SB_TILE * n_groups * GROUP_BYTES
    var tile_s_stride = HRQ_SB_TILE * n_groups * 32

    for t in range(tile_start, tile_end):
        for i in range(HRQ_SB_TILE * M_UNROLL * 32):
            y_tile.unsafe_store(i, Float32(0.0))

        var wp = w_ptr.unsafe_offset(t * tile_w_stride)
        var sp = sc_ptr.unsafe_offset(t * tile_s_stride)
        var g0 = 0
        while g0 < n_groups:
            var g1 = min(g0 + HRQ_G_TILE, n_groups)
            for sbi in range(HRQ_SB_TILE):
                for g in range(g0, g1):
                    var lut_g = lut_ptr.unsafe_offset(g * 64 * M_UNROLL * 16)
                    comptime for idx in range(2 * M_UNROLL):
                        ae_buf.unsafe_store[width=16](idx * 16, SIMD[DType.int16, 16](0))
                        ao_buf.unsafe_store[width=16](idx * 16, SIMD[DType.int16, 16](0))

                    comptime for sg_idx in range(2):
                        var c_base = sg_idx * 16
                        for ci in range(16):
                            var c = c_base + ci
                            var b = bitcast[DType.int8, 32](wp.unsafe_load[width=32](c * 32))
                            var lo = b & MASK_0F
                            var hi = bitcast[DType.int8, 32](bitcast[DType.uint16, 16](b) >> UInt16(4)) & MASK_0F
                            var l0 = lut_g.unsafe_offset((2 * c) * M_UNROLL * 16)
                            var l1 = lut_g.unsafe_offset((2 * c + 1) * M_UNROLL * 16)
                            comptime for m in range(M_UNROLL):
                                var s = _vpavgb(
                                    bitcast[DType.uint8, 32](_vpshufb(_load_bcast128(l0, m * 16), lo)),
                                    bitcast[DType.uint8, 32](_vpshufb(_load_bcast128(l1, m * 16), hi)),
                                )
                                var s_u16 = bitcast[DType.uint16, 16](s)
                                var slot = (sg_idx * M_UNROLL + m) * 16
                                ae_buf.unsafe_store[width=16](
                                    slot,
                                    ae_buf.unsafe_load[width=16](slot) + bitcast[DType.int16, 16](s_u16 & MASK_FF),
                                )
                                ao_buf.unsafe_store[width=16](
                                    slot,
                                    ao_buf.unsafe_load[width=16](slot) + bitcast[DType.int16, 16](s_u16 >> UInt16(8)),
                                )

                    wp = wp.unsafe_offset(GROUP_BYTES)
                    var sc_e0 = sp.unsafe_load[width=8](0).cast[DType.float32]()
                    var sc_e1 = sp.unsafe_load[width=8](8).cast[DType.float32]()
                    var sc_o0 = sp.unsafe_load[width=8](16).cast[DType.float32]()
                    var sc_o1 = sp.unsafe_load[width=8](24).cast[DType.float32]()
                    sp = sp.unsafe_offset(32)

                    comptime for m in range(M_UNROLL):
                        var yt = y_tile.unsafe_offset((sbi * M_UNROLL + m) * 32)
                        var pe0 = _i16x16_to_f32_pair(ae_buf.unsafe_load[width=16](m * 16))
                        var po0 = _i16x16_to_f32_pair(ao_buf.unsafe_load[width=16](m * 16))
                        var pe1 = _i16x16_to_f32_pair(ae_buf.unsafe_load[width=16]((M_UNROLL + m) * 16))
                        var po1 = _i16x16_to_f32_pair(ao_buf.unsafe_load[width=16]((M_UNROLL + m) * 16))
                        var s0_idx = (g * 2) * M_UNROLL + m
                        var s1_idx = (g * 2 + 1) * M_UNROLL + m
                        var inv0 = SIMD[DType.float32, 8](inv_s_ptr.unsafe_load(s0_idx))
                        var inv1 = SIMD[DType.float32, 8](inv_s_ptr.unsafe_load(s1_idx))
                        var base_b = SIMD[DType.float32, 8](
                            bias_ptr.unsafe_load(s0_idx) + bias_ptr.unsafe_load(s1_idx)
                        )
                        yt.unsafe_store[width=8](
                            0, yt.unsafe_load[width=8](0) + (base_b + pe0[0] * inv0 + pe1[0] * inv1) * sc_e0
                        )
                        yt.unsafe_store[width=8](
                            8, yt.unsafe_load[width=8](8) + (base_b + pe0[1] * inv0 + pe1[1] * inv1) * sc_e1
                        )
                        yt.unsafe_store[width=8](
                            16, yt.unsafe_load[width=8](16) + (base_b + po0[0] * inv0 + po1[0] * inv1) * sc_o0
                        )
                        yt.unsafe_store[width=8](
                            24, yt.unsafe_load[width=8](24) + (base_b + po0[1] * inv0 + po1[1] * inv1) * sc_o1
                        )
            g0 = g1

        for sbi in range(HRQ_SB_TILE):
            var r_base = (t * HRQ_SB_TILE + sbi) * 32
            comptime for m in range(M_UNROLL):
                var yt = y_tile.unsafe_offset((sbi * M_UNROLL + m) * 32)
                _store_r32_row_tile(
                    y_out.unsafe_offset(m * out_n),
                    r_base,
                    out_n,
                    yt.unsafe_load[width=8](0),
                    yt.unsafe_load[width=8](8),
                    yt.unsafe_load[width=8](16),
                    yt.unsafe_load[width=8](24),
                )


@no_inline
def _gemv_pair2d_25b_m1(
    w_ptr: Pointer[UInt8, ImmutAnyOrigin],
    sc_ptr: Pointer[Float16, ImmutAnyOrigin],
    lut_ptr: Pointer[Int8, ImmutAnyOrigin],
    inv_s_ptr: Pointer[Float32, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    out_n: Int,
    n_groups: Int,
    tile_start: Int,
    tile_end: Int,
):
    comptime MASK_0F = SIMD[DType.int8, 32](0x0F)
    comptime MASK_FF = SIMD[DType.uint16, 16](0x00FF)
    comptime SIGN_XOR = SIMD[DType.uint8, 32](0x80)
    comptime ONE_I8 = SIMD[DType.int8, 32](1)
    comptime NEG1_I8 = SIMD[DType.int8, 32](-1)
    comptime GROUP_BYTES = 8 * 160

    var y_tile = stack_allocation[HRQ_SB_TILE * 32, Float32]()
    var tile_w_stride = HRQ_SB_TILE * n_groups * GROUP_BYTES
    var tile_s_stride = HRQ_SB_TILE * n_groups * 32

    for t in range(tile_start, tile_end):
        for i in range(HRQ_SB_TILE * 32):
            y_tile.unsafe_store(i, Float32(0.0))

        var wp = w_ptr.unsafe_offset(t * tile_w_stride)
        var sp = sc_ptr.unsafe_offset(t * tile_s_stride)
        var g0 = 0
        while g0 < n_groups:
            var g1 = min(g0 + HRQ_G_TILE, n_groups)
            for sbi in range(HRQ_SB_TILE):
                var yt = y_tile.unsafe_offset(sbi * 32)
                var ye0 = yt.unsafe_load[width=8](0)
                var ye1 = yt.unsafe_load[width=8](8)
                var yo0 = yt.unsafe_load[width=8](16)
                var yo1 = yt.unsafe_load[width=8](24)

                for g in range(g0, g1):
                    var lut_g = lut_ptr.unsafe_offset(g * 64 * 16)
                    var ae = SIMD[DType.int16, 16](0)
                    var ao = SIMD[DType.int16, 16](0)

                    for blk in range(8):
                        var wb = wp.unsafe_offset(blk * 160)
                        var sgn_bits = wb.unsafe_load[width=32](128)
                        comptime for k in range(4):
                            var p_base = blk * 8 + k * 2
                            var t0 = _load_bcast128(lut_g, p_base * 16)
                            var t1 = _load_bcast128(lut_g, (p_base + 1) * 16)
                            var b = bitcast[DType.int8, 32](wb.unsafe_load[width=32](k * 32))
                            comptime M0 = SIMD[DType.uint8, 32](UInt8(1 << (2 * k)))
                            comptime M1 = SIMD[DType.uint8, 32](UInt8(1 << (2 * k + 1)))
                            var sg0 = (sgn_bits & M0).eq(M0).select(NEG1_I8, ONE_I8)
                            var sg1 = (sgn_bits & M1).eq(M1).select(NEG1_I8, ONE_I8)
                            var v0 = _vpsignb(_vpshufb(t0, b & MASK_0F), sg0)
                            var v1 = _vpsignb(
                                _vpshufb(
                                    t1,
                                    bitcast[DType.int8, 32](bitcast[DType.uint16, 16](b) >> UInt16(4)) & MASK_0F,
                                ),
                                sg1,
                            )
                            var u0 = bitcast[DType.uint16, 16](bitcast[DType.uint8, 32](v0) ^ SIGN_XOR)
                            var u1 = bitcast[DType.uint16, 16](bitcast[DType.uint8, 32](v1) ^ SIGN_XOR)
                            ae += bitcast[DType.int16, 16]((u0 & MASK_FF) + (u1 & MASK_FF))
                            ao += bitcast[DType.int16, 16]((u0 >> UInt16(8)) + (u1 >> UInt16(8)))

                    wp = wp.unsafe_offset(GROUP_BYTES)
                    var inv_s = SIMD[DType.float32, 8](inv_s_ptr.unsafe_load(g))
                    var bias_off = SIMD[DType.float32, 8](Float32(-8192.0))
                    var pe = _i16x16_to_f32_pair(ae)
                    var po = _i16x16_to_f32_pair(ao)
                    ye0 += ((pe[0] + bias_off) * inv_s) * sp.unsafe_load[width=8](0).cast[DType.float32]()
                    ye1 += ((pe[1] + bias_off) * inv_s) * sp.unsafe_load[width=8](8).cast[DType.float32]()
                    yo0 += ((po[0] + bias_off) * inv_s) * sp.unsafe_load[width=8](16).cast[DType.float32]()
                    yo1 += ((po[1] + bias_off) * inv_s) * sp.unsafe_load[width=8](24).cast[DType.float32]()
                    sp = sp.unsafe_offset(32)

                yt.unsafe_store[width=8](0, ye0)
                yt.unsafe_store[width=8](8, ye1)
                yt.unsafe_store[width=8](16, yo0)
                yt.unsafe_store[width=8](24, yo1)
            g0 = g1

        for sbi in range(HRQ_SB_TILE):
            var yt = y_tile.unsafe_offset(sbi * 32)
            _store_r32_row_tile(
                y_out,
                (t * HRQ_SB_TILE + sbi) * 32,
                out_n,
                yt.unsafe_load[width=8](0),
                yt.unsafe_load[width=8](8),
                yt.unsafe_load[width=8](16),
                yt.unsafe_load[width=8](24),
            )


@no_inline
def _gemm_pair2d_25b_multi[M_UNROLL: Int](
    w_ptr: Pointer[UInt8, ImmutAnyOrigin],
    sc_ptr: Pointer[Float16, ImmutAnyOrigin],
    lut_ptr: Pointer[Int8, ImmutAnyOrigin],
    inv_s_ptr: Pointer[Float32, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    out_n: Int,
    n_groups: Int,
    tile_start: Int,
    tile_end: Int,
):
    comptime MASK_0F = SIMD[DType.int8, 32](0x0F)
    comptime MASK_FF = SIMD[DType.uint16, 16](0x00FF)
    comptime SIGN_XOR = SIMD[DType.uint8, 32](0x80)
    comptime ONE_I8 = SIMD[DType.int8, 32](1)
    comptime NEG1_I8 = SIMD[DType.int8, 32](-1)
    comptime GROUP_BYTES = 8 * 160

    var y_tile = stack_allocation[HRQ_SB_TILE * M_UNROLL * 32, Float32]()
    var ae_buf = stack_allocation[M_UNROLL * 16, Int16]()
    var ao_buf = stack_allocation[M_UNROLL * 16, Int16]()
    var tile_w_stride = HRQ_SB_TILE * n_groups * GROUP_BYTES
    var tile_s_stride = HRQ_SB_TILE * n_groups * 32

    for t in range(tile_start, tile_end):
        for i in range(HRQ_SB_TILE * M_UNROLL * 32):
            y_tile.unsafe_store(i, Float32(0.0))

        var wp = w_ptr.unsafe_offset(t * tile_w_stride)
        var sp = sc_ptr.unsafe_offset(t * tile_s_stride)
        var g0 = 0
        while g0 < n_groups:
            var g1 = min(g0 + HRQ_G_TILE, n_groups)
            for sbi in range(HRQ_SB_TILE):
                for g in range(g0, g1):
                    var lut_g = lut_ptr.unsafe_offset(g * 64 * M_UNROLL * 16)
                    comptime for m in range(M_UNROLL):
                        ae_buf.unsafe_store[width=16](m * 16, SIMD[DType.int16, 16](0))
                        ao_buf.unsafe_store[width=16](m * 16, SIMD[DType.int16, 16](0))

                    for blk in range(8):
                        var wb = wp.unsafe_offset(blk * 160)
                        var sgn_bits = wb.unsafe_load[width=32](128)
                        comptime for k in range(4):
                            var p_base = blk * 8 + k * 2
                            var b = bitcast[DType.int8, 32](wb.unsafe_load[width=32](k * 32))
                            var lo = b & MASK_0F
                            var hi = bitcast[DType.int8, 32](bitcast[DType.uint16, 16](b) >> UInt16(4)) & MASK_0F
                            comptime M0 = SIMD[DType.uint8, 32](UInt8(1 << (2 * k)))
                            comptime M1 = SIMD[DType.uint8, 32](UInt8(1 << (2 * k + 1)))
                            var sg0 = (sgn_bits & M0).eq(M0).select(NEG1_I8, ONE_I8)
                            var sg1 = (sgn_bits & M1).eq(M1).select(NEG1_I8, ONE_I8)
                            var l0 = lut_g.unsafe_offset(p_base * M_UNROLL * 16)
                            var l1 = lut_g.unsafe_offset((p_base + 1) * M_UNROLL * 16)
                            comptime for m in range(M_UNROLL):
                                var v0 = _vpsignb(_vpshufb(_load_bcast128(l0, m * 16), lo), sg0)
                                var v1 = _vpsignb(_vpshufb(_load_bcast128(l1, m * 16), hi), sg1)
                                var u0 = bitcast[DType.uint16, 16](bitcast[DType.uint8, 32](v0) ^ SIGN_XOR)
                                var u1 = bitcast[DType.uint16, 16](bitcast[DType.uint8, 32](v1) ^ SIGN_XOR)
                                ae_buf.unsafe_store[width=16](
                                    m * 16,
                                    ae_buf.unsafe_load[width=16](m * 16)
                                    + bitcast[DType.int16, 16]((u0 & MASK_FF) + (u1 & MASK_FF)),
                                )
                                ao_buf.unsafe_store[width=16](
                                    m * 16,
                                    ao_buf.unsafe_load[width=16](m * 16)
                                    + bitcast[DType.int16, 16]((u0 >> UInt16(8)) + (u1 >> UInt16(8))),
                                )

                    wp = wp.unsafe_offset(GROUP_BYTES)
                    var sc_e0 = sp.unsafe_load[width=8](0).cast[DType.float32]()
                    var sc_e1 = sp.unsafe_load[width=8](8).cast[DType.float32]()
                    var sc_o0 = sp.unsafe_load[width=8](16).cast[DType.float32]()
                    var sc_o1 = sp.unsafe_load[width=8](24).cast[DType.float32]()
                    sp = sp.unsafe_offset(32)
                    var bias_off = SIMD[DType.float32, 8](Float32(-8192.0))

                    comptime for m in range(M_UNROLL):
                        var yt = y_tile.unsafe_offset((sbi * M_UNROLL + m) * 32)
                        var pe = _i16x16_to_f32_pair(ae_buf.unsafe_load[width=16](m * 16))
                        var po = _i16x16_to_f32_pair(ao_buf.unsafe_load[width=16](m * 16))
                        var inv_s = SIMD[DType.float32, 8](inv_s_ptr.unsafe_load(g * M_UNROLL + m))
                        yt.unsafe_store[width=8](0, yt.unsafe_load[width=8](0) + ((pe[0] + bias_off) * inv_s) * sc_e0)
                        yt.unsafe_store[width=8](8, yt.unsafe_load[width=8](8) + ((pe[1] + bias_off) * inv_s) * sc_e1)
                        yt.unsafe_store[width=8](16, yt.unsafe_load[width=8](16) + ((po[0] + bias_off) * inv_s) * sc_o0)
                        yt.unsafe_store[width=8](24, yt.unsafe_load[width=8](24) + ((po[1] + bias_off) * inv_s) * sc_o1)
            g0 = g1

        for sbi in range(HRQ_SB_TILE):
            var r_base = (t * HRQ_SB_TILE + sbi) * 32
            comptime for m in range(M_UNROLL):
                var yt = y_tile.unsafe_offset((sbi * M_UNROLL + m) * 32)
                _store_r32_row_tile(
                    y_out.unsafe_offset(m * out_n),
                    r_base,
                    out_n,
                    yt.unsafe_load[width=8](0),
                    yt.unsafe_load[width=8](8),
                    yt.unsafe_load[width=8](16),
                    yt.unsafe_load[width=8](24),
                )


@no_inline
def _gemv_bitplane_m1[BITS: Int](
    w_ptr: Pointer[UInt8, ImmutAnyOrigin],
    sc_ptr: Pointer[Float16, ImmutAnyOrigin],
    lut_ptr: Pointer[Int8, ImmutAnyOrigin],
    inv_s_ptr: Pointer[Float32, ImmutAnyOrigin],
    bias_ptr: Pointer[Float32, ImmutAnyOrigin],
    alphas: SIMD[DType.float32, 4],
    y_out: Pointer[Float32, MutAnyOrigin],
    out_n: Int,
    n_groups: Int,
    tile_start: Int,
    tile_end: Int,
):
    comptime MASK_0F = SIMD[DType.int8, 32](0x0F)
    comptime MASK_FF = SIMD[DType.uint16, 16](0x00FF)
    comptime GROUP_BYTES = 16 * BITS * 32

    var alpha_sum = Float32(0.0)
    comptime for bp in range(BITS):
        alpha_sum += alphas[bp]

    var y_tile = stack_allocation[HRQ_SB_TILE * 32, Float32]()
    var tile_w_stride = HRQ_SB_TILE * n_groups * GROUP_BYTES
    var tile_s_stride = HRQ_SB_TILE * n_groups * 32

    for t in range(tile_start, tile_end):
        for i in range(HRQ_SB_TILE * 32):
            y_tile.unsafe_store(i, Float32(0.0))

        var wp = w_ptr.unsafe_offset(t * tile_w_stride)
        var sp = sc_ptr.unsafe_offset(t * tile_s_stride)
        var g0 = 0
        while g0 < n_groups:
            var g1 = min(g0 + HRQ_G_TILE, n_groups)
            for sbi in range(HRQ_SB_TILE):
                var yt = y_tile.unsafe_offset(sbi * 32)
                var ye0 = yt.unsafe_load[width=8](0)
                var ye1 = yt.unsafe_load[width=8](8)
                var yo0 = yt.unsafe_load[width=8](16)
                var yo1 = yt.unsafe_load[width=8](24)

                for g in range(g0, g1):
                    var lut_g = lut_ptr.unsafe_offset(g * 32 * 16)
                    var ae0 = SIMD[DType.int16, 16](0)
                    var ao0 = SIMD[DType.int16, 16](0)
                    var ae1 = SIMD[DType.int16, 16](0)
                    var ao1 = SIMD[DType.int16, 16](0)
                    var ae2 = SIMD[DType.int16, 16](0)
                    var ao2 = SIMD[DType.int16, 16](0)

                    for c in range(16):
                        var t0 = _load_bcast128(lut_g, (2 * c) * 16)
                        var t1 = _load_bcast128(lut_g, (2 * c + 1) * 16)
                        var wc = wp.unsafe_offset(c * BITS * 32)

                        var b0 = bitcast[DType.int8, 32](wc.unsafe_load[width=32](0))
                        var s0 = _vpavgb(
                            bitcast[DType.uint8, 32](_vpshufb(t0, b0 & MASK_0F)),
                            bitcast[DType.uint8, 32](
                                _vpshufb(
                                    t1,
                                    bitcast[DType.int8, 32](bitcast[DType.uint16, 16](b0) >> UInt16(4)) & MASK_0F,
                                )
                            ),
                        )
                        var s0_u16 = bitcast[DType.uint16, 16](s0)
                        ae0 += bitcast[DType.int16, 16](s0_u16 & MASK_FF)
                        ao0 += bitcast[DType.int16, 16](s0_u16 >> UInt16(8))

                        comptime if BITS >= 2:
                            var b1 = bitcast[DType.int8, 32](wc.unsafe_load[width=32](32))
                            var s1 = _vpavgb(
                                bitcast[DType.uint8, 32](_vpshufb(t0, b1 & MASK_0F)),
                                bitcast[DType.uint8, 32](
                                    _vpshufb(
                                        t1,
                                        bitcast[DType.int8, 32](bitcast[DType.uint16, 16](b1) >> UInt16(4)) & MASK_0F,
                                    )
                                ),
                            )
                            var s1_u16 = bitcast[DType.uint16, 16](s1)
                            ae1 += bitcast[DType.int16, 16](s1_u16 & MASK_FF)
                            ao1 += bitcast[DType.int16, 16](s1_u16 >> UInt16(8))

                        comptime if BITS >= 3:
                            var b2 = bitcast[DType.int8, 32](wc.unsafe_load[width=32](64))
                            var s2 = _vpavgb(
                                bitcast[DType.uint8, 32](_vpshufb(t0, b2 & MASK_0F)),
                                bitcast[DType.uint8, 32](
                                    _vpshufb(
                                        t1,
                                        bitcast[DType.int8, 32](bitcast[DType.uint16, 16](b2) >> UInt16(4)) & MASK_0F,
                                    )
                                ),
                            )
                            var s2_u16 = bitcast[DType.uint16, 16](s2)
                            ae2 += bitcast[DType.int16, 16](s2_u16 & MASK_FF)
                            ao2 += bitcast[DType.int16, 16](s2_u16 >> UInt16(8))

                    wp = wp.unsafe_offset(GROUP_BYTES)
                    var inv_s = inv_s_ptr.unsafe_load(g)
                    var base_b = SIMD[DType.float32, 8](bias_ptr.unsafe_load(g) * alpha_sum)
                    var a0_s = SIMD[DType.float32, 8](alphas[0] * inv_s)
                    var p_e0 = _i16x16_to_f32_pair(ae0)
                    var p_o0 = _i16x16_to_f32_pair(ao0)
                    var ge0 = base_b + p_e0[0] * a0_s
                    var ge1 = base_b + p_e0[1] * a0_s
                    var go0 = base_b + p_o0[0] * a0_s
                    var go1 = base_b + p_o0[1] * a0_s

                    comptime if BITS >= 2:
                        var a1_s = SIMD[DType.float32, 8](alphas[1] * inv_s)
                        var p_e1 = _i16x16_to_f32_pair(ae1)
                        var p_o1 = _i16x16_to_f32_pair(ao1)
                        ge0 += p_e1[0] * a1_s
                        ge1 += p_e1[1] * a1_s
                        go0 += p_o1[0] * a1_s
                        go1 += p_o1[1] * a1_s

                    comptime if BITS >= 3:
                        var a2_s = SIMD[DType.float32, 8](alphas[2] * inv_s)
                        var p_e2 = _i16x16_to_f32_pair(ae2)
                        var p_o2 = _i16x16_to_f32_pair(ao2)
                        ge0 += p_e2[0] * a2_s
                        ge1 += p_e2[1] * a2_s
                        go0 += p_o2[0] * a2_s
                        go1 += p_o2[1] * a2_s

                    ye0 += ge0 * sp.unsafe_load[width=8](0).cast[DType.float32]()
                    ye1 += ge1 * sp.unsafe_load[width=8](8).cast[DType.float32]()
                    yo0 += go0 * sp.unsafe_load[width=8](16).cast[DType.float32]()
                    yo1 += go1 * sp.unsafe_load[width=8](24).cast[DType.float32]()
                    sp = sp.unsafe_offset(32)

                yt.unsafe_store[width=8](0, ye0)
                yt.unsafe_store[width=8](8, ye1)
                yt.unsafe_store[width=8](16, yo0)
                yt.unsafe_store[width=8](24, yo1)
            g0 = g1

        for sbi in range(HRQ_SB_TILE):
            var yt = y_tile.unsafe_offset(sbi * 32)
            _store_r32_row_tile(
                y_out,
                (t * HRQ_SB_TILE + sbi) * 32,
                out_n,
                yt.unsafe_load[width=8](0),
                yt.unsafe_load[width=8](8),
                yt.unsafe_load[width=8](16),
                yt.unsafe_load[width=8](24),
            )


@no_inline
def _gemm_bitplane_multi[BITS: Int, M_UNROLL: Int](
    w_ptr: Pointer[UInt8, ImmutAnyOrigin],
    sc_ptr: Pointer[Float16, ImmutAnyOrigin],
    lut_ptr: Pointer[Int8, ImmutAnyOrigin],
    inv_s_ptr: Pointer[Float32, ImmutAnyOrigin],
    bias_ptr: Pointer[Float32, ImmutAnyOrigin],
    alphas: SIMD[DType.float32, 4],
    y_out: Pointer[Float32, MutAnyOrigin],
    out_n: Int,
    n_groups: Int,
    tile_start: Int,
    tile_end: Int,
):
    comptime MASK_0F = SIMD[DType.int8, 32](0x0F)
    comptime MASK_FF = SIMD[DType.uint16, 16](0x00FF)
    comptime GROUP_BYTES = 16 * BITS * 32

    var alpha_sum = Float32(0.0)
    comptime for bp in range(BITS):
        alpha_sum += alphas[bp]

    var y_tile = stack_allocation[HRQ_SB_TILE * M_UNROLL * 32, Float32]()
    var ae_buf = stack_allocation[BITS * M_UNROLL * 16, Int16]()
    var ao_buf = stack_allocation[BITS * M_UNROLL * 16, Int16]()
    var tile_w_stride = HRQ_SB_TILE * n_groups * GROUP_BYTES
    var tile_s_stride = HRQ_SB_TILE * n_groups * 32

    for t in range(tile_start, tile_end):
        for i in range(HRQ_SB_TILE * M_UNROLL * 32):
            y_tile.unsafe_store(i, Float32(0.0))

        var wp = w_ptr.unsafe_offset(t * tile_w_stride)
        var sp = sc_ptr.unsafe_offset(t * tile_s_stride)
        var g0 = 0
        while g0 < n_groups:
            var g1 = min(g0 + HRQ_G_TILE, n_groups)
            for sbi in range(HRQ_SB_TILE):
                for g in range(g0, g1):
                    var lut_g = lut_ptr.unsafe_offset(g * 32 * M_UNROLL * 16)
                    comptime for idx in range(BITS * M_UNROLL):
                        ae_buf.unsafe_store[width=16](idx * 16, SIMD[DType.int16, 16](0))
                        ao_buf.unsafe_store[width=16](idx * 16, SIMD[DType.int16, 16](0))

                    for c in range(16):
                        var wc = wp.unsafe_offset(c * BITS * 32)
                        var l0 = lut_g.unsafe_offset((2 * c) * M_UNROLL * 16)
                        var l1 = lut_g.unsafe_offset((2 * c + 1) * M_UNROLL * 16)
                        comptime for bp in range(BITS):
                            var b = bitcast[DType.int8, 32](wc.unsafe_load[width=32](bp * 32))
                            var lo = b & MASK_0F
                            var hi = bitcast[DType.int8, 32](bitcast[DType.uint16, 16](b) >> UInt16(4)) & MASK_0F
                            comptime for m in range(M_UNROLL):
                                var s = _vpavgb(
                                    bitcast[DType.uint8, 32](_vpshufb(_load_bcast128(l0, m * 16), lo)),
                                    bitcast[DType.uint8, 32](_vpshufb(_load_bcast128(l1, m * 16), hi)),
                                )
                                var s_u16 = bitcast[DType.uint16, 16](s)
                                var slot = (bp * M_UNROLL + m) * 16
                                ae_buf.unsafe_store[width=16](
                                    slot,
                                    ae_buf.unsafe_load[width=16](slot) + bitcast[DType.int16, 16](s_u16 & MASK_FF),
                                )
                                ao_buf.unsafe_store[width=16](
                                    slot,
                                    ao_buf.unsafe_load[width=16](slot) + bitcast[DType.int16, 16](s_u16 >> UInt16(8)),
                                )

                    wp = wp.unsafe_offset(GROUP_BYTES)
                    var sc_e0 = sp.unsafe_load[width=8](0).cast[DType.float32]()
                    var sc_e1 = sp.unsafe_load[width=8](8).cast[DType.float32]()
                    var sc_o0 = sp.unsafe_load[width=8](16).cast[DType.float32]()
                    var sc_o1 = sp.unsafe_load[width=8](24).cast[DType.float32]()
                    sp = sp.unsafe_offset(32)

                    comptime for m in range(M_UNROLL):
                        var inv_s = inv_s_ptr.unsafe_load(g * M_UNROLL + m)
                        var base_b = SIMD[DType.float32, 8](bias_ptr.unsafe_load(g * M_UNROLL + m) * alpha_sum)
                        var ge0 = base_b
                        var ge1 = base_b
                        var go0 = base_b
                        var go1 = base_b
                        comptime for bp in range(BITS):
                            var a_s = SIMD[DType.float32, 8](alphas[bp] * inv_s)
                            var slot = (bp * M_UNROLL + m) * 16
                            var pe = _i16x16_to_f32_pair(ae_buf.unsafe_load[width=16](slot))
                            var po = _i16x16_to_f32_pair(ao_buf.unsafe_load[width=16](slot))
                            ge0 += pe[0] * a_s
                            ge1 += pe[1] * a_s
                            go0 += po[0] * a_s
                            go1 += po[1] * a_s
                        var yt = y_tile.unsafe_offset((sbi * M_UNROLL + m) * 32)
                        yt.unsafe_store[width=8](0, yt.unsafe_load[width=8](0) + ge0 * sc_e0)
                        yt.unsafe_store[width=8](8, yt.unsafe_load[width=8](8) + ge1 * sc_e1)
                        yt.unsafe_store[width=8](16, yt.unsafe_load[width=8](16) + go0 * sc_o0)
                        yt.unsafe_store[width=8](24, yt.unsafe_load[width=8](24) + go1 * sc_o1)
            g0 = g1

        for sbi in range(HRQ_SB_TILE):
            var r_base = (t * HRQ_SB_TILE + sbi) * 32
            comptime for m in range(M_UNROLL):
                var yt = y_tile.unsafe_offset((sbi * M_UNROLL + m) * 32)
                _store_r32_row_tile(
                    y_out.unsafe_offset(m * out_n),
                    r_base,
                    out_n,
                    yt.unsafe_load[width=8](0),
                    yt.unsafe_load[width=8](8),
                    yt.unsafe_load[width=8](16),
                    yt.unsafe_load[width=8](24),
                )


@no_inline
def _gemm_vshuf_r16_4b[M_UNROLL: Int](
    w_ptr: Pointer[UInt8, ImmutAnyOrigin],
    sc_ptr: Pointer[Float16, ImmutAnyOrigin],
    x_i32_ptr: Pointer[Int32, ImmutAnyOrigin],
    x_sc_ptr: Pointer[Float32, ImmutAnyOrigin],
    x_bias_ptr: Pointer[Float32, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    out_n: Int,
    n_groups: Int,
    sb16_start: Int,
    sb16_end: Int,
):
    comptime MASK_0F = SIMD[DType.int8, 32](0x0F)
    comptime ONES_I16 = SIMD[DType.int16, 16](1)
    comptime GROUP_BYTES = 16 * 64
    var lut16_u63 = _vshuf4_u63_lut()

    var y_acc0 = stack_allocation[M_UNROLL * 8, Float32]()
    var y_acc1 = stack_allocation[M_UNROLL * 8, Float32]()
    var acc0_buf = stack_allocation[M_UNROLL * 8, Int32]()
    var acc1_buf = stack_allocation[M_UNROLL * 8, Int32]()

    for sb in range(sb16_start, sb16_end):
        comptime for m in range(M_UNROLL):
            y_acc0.unsafe_store[width=8](m * 8, SIMD[DType.float32, 8](0.0))
            y_acc1.unsafe_store[width=8](m * 8, SIMD[DType.float32, 8](0.0))

        var w_sb = w_ptr.unsafe_offset(sb * n_groups * GROUP_BYTES)
        var sc_sb = sc_ptr.unsafe_offset(sb * n_groups * 16)

        for g in range(n_groups):
            var w_g = w_sb.unsafe_offset(g * GROUP_BYTES)
            var x_g = x_i32_ptr.unsafe_offset(g * 32 * M_UNROLL)
            comptime for m in range(M_UNROLL):
                acc0_buf.unsafe_store[width=8](m * 8, SIMD[DType.int32, 8](0))
                acc1_buf.unsafe_store[width=8](m * 8, SIMD[DType.int32, 8](0))

            for c in range(16):
                var xc0 = x_g.unsafe_offset((2 * c) * M_UNROLL)
                var xc1 = x_g.unsafe_offset((2 * c + 1) * M_UNROLL)

                var b0 = bitcast[DType.int8, 32](w_g.unsafe_load[width=32](c * 64))
                var w0a = _vpshufb(lut16_u63, b0 & MASK_0F)
                var w0b = _vpshufb(
                    lut16_u63, bitcast[DType.int8, 32](bitcast[DType.uint16, 16](b0) >> UInt16(4)) & MASK_0F
                )

                var b1 = bitcast[DType.int8, 32](w_g.unsafe_load[width=32](c * 64 + 32))
                var w1a = _vpshufb(lut16_u63, b1 & MASK_0F)
                var w1b = _vpshufb(
                    lut16_u63, bitcast[DType.int8, 32](bitcast[DType.uint16, 16](b1) >> UInt16(4)) & MASK_0F
                )

                comptime for m in range(M_UNROLL):
                    var y0 = bitcast[DType.int8, 32](SIMD[DType.int32, 8](xc0.unsafe_load(m)))
                    var y1 = bitcast[DType.int8, 32](SIMD[DType.int32, 8](xc1.unsafe_load(m)))
                    acc0_buf.unsafe_store[width=8](
                        m * 8,
                        acc0_buf.unsafe_load[width=8](m * 8)
                        + _vpmaddwd(_vpmaddubsw(w0a, y0) + _vpmaddubsw(w0b, y1), ONES_I16),
                    )
                    acc1_buf.unsafe_store[width=8](
                        m * 8,
                        acc1_buf.unsafe_load[width=8](m * 8)
                        + _vpmaddwd(_vpmaddubsw(w1a, y0) + _vpmaddubsw(w1b, y1), ONES_I16),
                    )

            var sc0 = sc_sb.unsafe_load[width=8](g * 16).cast[DType.float32]()
            var sc1 = sc_sb.unsafe_load[width=8](g * 16 + 8).cast[DType.float32]()
            comptime for m in range(M_UNROLL):
                var xs = SIMD[DType.float32, 8](x_sc_ptr.unsafe_load(g * M_UNROLL + m) * VSHUF4_STEP)
                var xb = SIMD[DType.float32, 8](x_bias_ptr.unsafe_load(g * M_UNROLL + m))
                y_acc0.unsafe_store[width=8](
                    m * 8,
                    y_acc0.unsafe_load[width=8](m * 8)
                    + sc0 * (acc0_buf.unsafe_load[width=8](m * 8).cast[DType.float32]() * xs + xb),
                )
                y_acc1.unsafe_store[width=8](
                    m * 8,
                    y_acc1.unsafe_load[width=8](m * 8)
                    + sc1 * (acc1_buf.unsafe_load[width=8](m * 8).cast[DType.float32]() * xs + xb),
                )

        var r_base = sb * 16
        comptime for m in range(M_UNROLL):
            var dst = y_out.unsafe_offset(m * out_n + r_base)
            var v0 = y_acc0.unsafe_load[width=8](m * 8)
            var v1 = y_acc1.unsafe_load[width=8](m * 8)
            if r_base + 16 <= out_n:
                dst.unsafe_store[width=8](0, v0)
                dst.unsafe_store[width=8](8, v1)
            else:
                for i in range(8):
                    if r_base + i < out_n:
                        dst.unsafe_store(i, v0[i])
                    if r_base + 8 + i < out_n:
                        dst.unsafe_store(8 + i, v1[i])


# AVX-512 BW / VBMI / VNNI Kernels (Formats 1..5, 64-Row ZMM / 16-Lane VNNI)

@no_inline
def _gemv_pair2d_2b_m1_avx512(
    w_ptr: Pointer[UInt8, ImmutAnyOrigin],
    sc_ptr: Pointer[Float16, ImmutAnyOrigin],
    lut_ptr: Pointer[Int8, ImmutAnyOrigin],
    inv_s_ptr: Pointer[Float32, ImmutAnyOrigin],
    bias_ptr: Pointer[Float32, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    out_n: Int,
    n_groups: Int,
    tile_start: Int,
    tile_end: Int,
):
    comptime MASK_0F = SIMD[DType.int8, 64](0x0F)
    comptime MASK_FF = SIMD[DType.uint16, 32](0x00FF)
    comptime GROUP_BYTES = 32 * 32

    var y_tile = stack_allocation[HRQ_SB_TILE * 32, Float32]()
    var tile_w_stride = HRQ_SB_TILE * n_groups * GROUP_BYTES
    var tile_s_stride = HRQ_SB_TILE * n_groups * 32

    for t in range(tile_start, tile_end):
        for i in range(HRQ_SB_TILE * 32):
            y_tile.unsafe_store(i, Float32(0.0))

        var wp_chunk = w_ptr.unsafe_offset(t * tile_w_stride)
        var sp_chunk = sc_ptr.unsafe_offset(t * tile_s_stride)
        var g0 = 0
        while g0 < n_groups:
            var g1 = min(g0 + HRQ_G_TILE, n_groups)
            var g_len = g1 - g0
            for pair in range(2):
                var sbi0 = pair * 2
                var sbi1 = sbi0 + 1
                var yt0 = y_tile.unsafe_offset(sbi0 * 32)
                var yt1 = y_tile.unsafe_offset(sbi1 * 32)
                var ye_s0 = yt0.unsafe_load[width=16](0)
                var yo_s0 = yt0.unsafe_load[width=16](16)
                var ye_s1 = yt1.unsafe_load[width=16](0)
                var yo_s1 = yt1.unsafe_load[width=16](16)

                var wp0 = wp_chunk.unsafe_offset(sbi0 * g_len * GROUP_BYTES)
                var wp1 = wp_chunk.unsafe_offset(sbi1 * g_len * GROUP_BYTES)
                var sp0 = sp_chunk.unsafe_offset(sbi0 * g_len * 32)
                var sp1 = sp_chunk.unsafe_offset(sbi1 * g_len * 32)

                for g in range(g0, g1):
                    var lut_g = lut_ptr.unsafe_offset(g * 64 * 16)
                    var ae0 = SIMD[DType.int16, 32](0)
                    var ao0 = SIMD[DType.int16, 32](0)
                    for c in range(16):
                        var t0 = _load_bcast128_512(lut_g, (2 * c) * 16)
                        var t1 = _load_bcast128_512(lut_g, (2 * c + 1) * 16)
                        var b = bitcast[DType.int8, 32](wp0.unsafe_load[width=32](c * 32)).join(
                            bitcast[DType.int8, 32](wp1.unsafe_load[width=32](c * 32))
                        )
                        var s = _vpavgb_512(
                            bitcast[DType.uint8, 64](_vpshufb_512(t0, b & MASK_0F)),
                            bitcast[DType.uint8, 64](
                                _vpshufb_512(
                                    t1,
                                    bitcast[DType.int8, 64](bitcast[DType.uint16, 32](b) >> UInt16(4)) & MASK_0F,
                                )
                            ),
                        )
                        var s_u16 = bitcast[DType.uint16, 32](s)
                        ae0 += bitcast[DType.int16, 32](s_u16 & MASK_FF)
                        ao0 += bitcast[DType.int16, 32](s_u16 >> UInt16(8))

                    var ae1 = SIMD[DType.int16, 32](0)
                    var ao1 = SIMD[DType.int16, 32](0)
                    for c in range(16, 32):
                        var t0 = _load_bcast128_512(lut_g, (2 * c) * 16)
                        var t1 = _load_bcast128_512(lut_g, (2 * c + 1) * 16)
                        var b = bitcast[DType.int8, 32](wp0.unsafe_load[width=32](c * 32)).join(
                            bitcast[DType.int8, 32](wp1.unsafe_load[width=32](c * 32))
                        )
                        var s = _vpavgb_512(
                            bitcast[DType.uint8, 64](_vpshufb_512(t0, b & MASK_0F)),
                            bitcast[DType.uint8, 64](
                                _vpshufb_512(
                                    t1,
                                    bitcast[DType.int8, 64](bitcast[DType.uint16, 32](b) >> UInt16(4)) & MASK_0F,
                                )
                            ),
                        )
                        var s_u16 = bitcast[DType.uint16, 32](s)
                        ae1 += bitcast[DType.int16, 32](s_u16 & MASK_FF)
                        ao1 += bitcast[DType.int16, 32](s_u16 >> UInt16(8))

                    wp0 = wp0.unsafe_offset(GROUP_BYTES)
                    wp1 = wp1.unsafe_offset(GROUP_BYTES)
                    var inv0 = SIMD[DType.float32, 16](inv_s_ptr.unsafe_load(g * 2))
                    var inv1 = SIMD[DType.float32, 16](inv_s_ptr.unsafe_load(g * 2 + 1))
                    var base_b = SIMD[DType.float32, 16](
                        bias_ptr.unsafe_load(g * 2) + bias_ptr.unsafe_load(g * 2 + 1)
                    )
                    var pe0 = _i16x32_to_f32_pair16(ae0)
                    var po0 = _i16x32_to_f32_pair16(ao0)
                    var pe1 = _i16x32_to_f32_pair16(ae1)
                    var po1 = _i16x32_to_f32_pair16(ao1)
                    ye_s0 += (base_b + pe0[0] * inv0 + pe1[0] * inv1) * sp0.unsafe_load[width=16](0).cast[DType.float32]()
                    yo_s0 += (base_b + po0[0] * inv0 + po1[0] * inv1) * sp0.unsafe_load[width=16](16).cast[DType.float32]()
                    ye_s1 += (base_b + pe0[1] * inv0 + pe1[1] * inv1) * sp1.unsafe_load[width=16](0).cast[DType.float32]()
                    yo_s1 += (base_b + po0[1] * inv0 + po1[1] * inv1) * sp1.unsafe_load[width=16](16).cast[DType.float32]()
                    sp0 = sp0.unsafe_offset(32)
                    sp1 = sp1.unsafe_offset(32)

                yt0.unsafe_store[width=16](0, ye_s0)
                yt0.unsafe_store[width=16](16, yo_s0)
                yt1.unsafe_store[width=16](0, ye_s1)
                yt1.unsafe_store[width=16](16, yo_s1)

            wp_chunk = wp_chunk.unsafe_offset(HRQ_SB_TILE * g_len * GROUP_BYTES)
            sp_chunk = sp_chunk.unsafe_offset(HRQ_SB_TILE * g_len * 32)
            g0 = g1

        for sbi in range(HRQ_SB_TILE):
            var yt = y_tile.unsafe_offset(sbi * 32)
            _store_r32_row_tile(
                y_out,
                (t * HRQ_SB_TILE + sbi) * 32,
                out_n,
                yt.unsafe_load[width=8](0),
                yt.unsafe_load[width=8](8),
                yt.unsafe_load[width=8](16),
                yt.unsafe_load[width=8](24),
            )


@no_inline
def _gemm_pair2d_2b_multi_avx512[M_UNROLL: Int](
    w_ptr: Pointer[UInt8, ImmutAnyOrigin],
    sc_ptr: Pointer[Float16, ImmutAnyOrigin],
    lut_ptr: Pointer[Int8, ImmutAnyOrigin],
    inv_s_ptr: Pointer[Float32, ImmutAnyOrigin],
    bias_ptr: Pointer[Float32, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    out_n: Int,
    n_groups: Int,
    tile_start: Int,
    tile_end: Int,
):
    comptime MASK_0F = SIMD[DType.int8, 64](0x0F)
    comptime MASK_FF = SIMD[DType.uint16, 32](0x00FF)
    comptime GROUP_BYTES = 32 * 32

    var y_tile = stack_allocation[HRQ_SB_TILE * M_UNROLL * 32, Float32]()
    var ae_buf = stack_allocation[2 * M_UNROLL * 32, Int16]()
    var ao_buf = stack_allocation[2 * M_UNROLL * 32, Int16]()
    var tile_w_stride = HRQ_SB_TILE * n_groups * GROUP_BYTES
    var tile_s_stride = HRQ_SB_TILE * n_groups * 32

    for t in range(tile_start, tile_end):
        for i in range(HRQ_SB_TILE * M_UNROLL * 32):
            y_tile.unsafe_store(i, Float32(0.0))

        var wp_chunk = w_ptr.unsafe_offset(t * tile_w_stride)
        var sp_chunk = sc_ptr.unsafe_offset(t * tile_s_stride)
        var g0 = 0
        while g0 < n_groups:
            var g1 = min(g0 + HRQ_G_TILE, n_groups)
            var g_len = g1 - g0
            for pair in range(2):
                var sbi0 = pair * 2
                var sbi1 = sbi0 + 1
                var wp0 = wp_chunk.unsafe_offset(sbi0 * g_len * GROUP_BYTES)
                var wp1 = wp_chunk.unsafe_offset(sbi1 * g_len * GROUP_BYTES)
                var sp0 = sp_chunk.unsafe_offset(sbi0 * g_len * 32)
                var sp1 = sp_chunk.unsafe_offset(sbi1 * g_len * 32)

                for g in range(g0, g1):
                    var lut_g = lut_ptr.unsafe_offset(g * 64 * M_UNROLL * 16)
                    comptime for idx in range(2 * M_UNROLL):
                        ae_buf.unsafe_store[width=32](idx * 32, SIMD[DType.int16, 32](0))
                        ao_buf.unsafe_store[width=32](idx * 32, SIMD[DType.int16, 32](0))

                    comptime for sg_idx in range(2):
                        var c_base = sg_idx * 16
                        for ci in range(16):
                            var c = c_base + ci
                            var b = bitcast[DType.int8, 32](wp0.unsafe_load[width=32](c * 32)).join(
                                bitcast[DType.int8, 32](wp1.unsafe_load[width=32](c * 32))
                            )
                            var lo = b & MASK_0F
                            var hi = bitcast[DType.int8, 64](bitcast[DType.uint16, 32](b) >> UInt16(4)) & MASK_0F
                            var l0 = lut_g.unsafe_offset((2 * c) * M_UNROLL * 16)
                            var l1 = lut_g.unsafe_offset((2 * c + 1) * M_UNROLL * 16)
                            comptime for m in range(M_UNROLL):
                                var s = _vpavgb_512(
                                    bitcast[DType.uint8, 64](_vpshufb_512(_load_bcast128_512(l0, m * 16), lo)),
                                    bitcast[DType.uint8, 64](_vpshufb_512(_load_bcast128_512(l1, m * 16), hi)),
                                )
                                var s_u16 = bitcast[DType.uint16, 32](s)
                                var slot = (sg_idx * M_UNROLL + m) * 32
                                ae_buf.unsafe_store[width=32](
                                    slot,
                                    ae_buf.unsafe_load[width=32](slot) + bitcast[DType.int16, 32](s_u16 & MASK_FF),
                                )
                                ao_buf.unsafe_store[width=32](
                                    slot,
                                    ao_buf.unsafe_load[width=32](slot) + bitcast[DType.int16, 32](s_u16 >> UInt16(8)),
                                )

                    wp0 = wp0.unsafe_offset(GROUP_BYTES)
                    wp1 = wp1.unsafe_offset(GROUP_BYTES)
                    var sc0_e = sp0.unsafe_load[width=16](0).cast[DType.float32]()
                    var sc0_o = sp0.unsafe_load[width=16](16).cast[DType.float32]()
                    var sc1_e = sp1.unsafe_load[width=16](0).cast[DType.float32]()
                    var sc1_o = sp1.unsafe_load[width=16](16).cast[DType.float32]()
                    sp0 = sp0.unsafe_offset(32)
                    sp1 = sp1.unsafe_offset(32)

                    comptime for m in range(M_UNROLL):
                        var yt0 = y_tile.unsafe_offset((sbi0 * M_UNROLL + m) * 32)
                        var yt1 = y_tile.unsafe_offset((sbi1 * M_UNROLL + m) * 32)
                        var pe0 = _i16x32_to_f32_pair16(ae_buf.unsafe_load[width=32](m * 32))
                        var po0 = _i16x32_to_f32_pair16(ao_buf.unsafe_load[width=32](m * 32))
                        var pe1 = _i16x32_to_f32_pair16(ae_buf.unsafe_load[width=32]((M_UNROLL + m) * 32))
                        var po1 = _i16x32_to_f32_pair16(ao_buf.unsafe_load[width=32]((M_UNROLL + m) * 32))
                        var s0_idx = (g * 2) * M_UNROLL + m
                        var s1_idx = (g * 2 + 1) * M_UNROLL + m
                        var inv0 = SIMD[DType.float32, 16](inv_s_ptr.unsafe_load(s0_idx))
                        var inv1 = SIMD[DType.float32, 16](inv_s_ptr.unsafe_load(s1_idx))
                        var base_b = SIMD[DType.float32, 16](
                            bias_ptr.unsafe_load(s0_idx) + bias_ptr.unsafe_load(s1_idx)
                        )
                        yt0.unsafe_store[width=16](
                            0, yt0.unsafe_load[width=16](0) + (base_b + pe0[0] * inv0 + pe1[0] * inv1) * sc0_e
                        )
                        yt0.unsafe_store[width=16](
                            16, yt0.unsafe_load[width=16](16) + (base_b + po0[0] * inv0 + po1[0] * inv1) * sc0_o
                        )
                        yt1.unsafe_store[width=16](
                            0, yt1.unsafe_load[width=16](0) + (base_b + pe0[1] * inv0 + pe1[1] * inv1) * sc1_e
                        )
                        yt1.unsafe_store[width=16](
                            16, yt1.unsafe_load[width=16](16) + (base_b + po0[1] * inv0 + po1[1] * inv1) * sc1_o
                        )

            wp_chunk = wp_chunk.unsafe_offset(HRQ_SB_TILE * g_len * GROUP_BYTES)
            sp_chunk = sp_chunk.unsafe_offset(HRQ_SB_TILE * g_len * 32)
            g0 = g1

        for sbi in range(HRQ_SB_TILE):
            var r_base = (t * HRQ_SB_TILE + sbi) * 32
            comptime for m in range(M_UNROLL):
                var yt = y_tile.unsafe_offset((sbi * M_UNROLL + m) * 32)
                _store_r32_row_tile(
                    y_out.unsafe_offset(m * out_n),
                    r_base,
                    out_n,
                    yt.unsafe_load[width=8](0),
                    yt.unsafe_load[width=8](8),
                    yt.unsafe_load[width=8](16),
                    yt.unsafe_load[width=8](24),
                )


@no_inline
def _gemv_pair2d_25b_m1_avx512(
    w_ptr: Pointer[UInt8, ImmutAnyOrigin],
    sc_ptr: Pointer[Float16, ImmutAnyOrigin],
    lut_ptr: Pointer[Int8, ImmutAnyOrigin],
    inv_s_ptr: Pointer[Float32, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    out_n: Int,
    n_groups: Int,
    tile_start: Int,
    tile_end: Int,
):
    comptime MASK_0F = SIMD[DType.int8, 64](0x0F)
    comptime MASK_FF = SIMD[DType.uint16, 32](0x00FF)
    comptime GROUP_BYTES = 8 * 160

    var y_tile = stack_allocation[HRQ_SB_TILE * 32, Float32]()
    var tile_w_stride = HRQ_SB_TILE * n_groups * GROUP_BYTES
    var tile_s_stride = HRQ_SB_TILE * n_groups * 32

    for t in range(tile_start, tile_end):
        for i in range(HRQ_SB_TILE * 32):
            y_tile.unsafe_store(i, Float32(0.0))

        var wp_chunk = w_ptr.unsafe_offset(t * tile_w_stride)
        var sp_chunk = sc_ptr.unsafe_offset(t * tile_s_stride)
        var g0 = 0
        while g0 < n_groups:
            var g1 = min(g0 + HRQ_G_TILE, n_groups)
            var g_len = g1 - g0
            for pair in range(2):
                var sbi0 = pair * 2
                var sbi1 = sbi0 + 1
                var yt0 = y_tile.unsafe_offset(sbi0 * 32)
                var yt1 = y_tile.unsafe_offset(sbi1 * 32)
                var ye_s0 = yt0.unsafe_load[width=16](0)
                var yo_s0 = yt0.unsafe_load[width=16](16)
                var ye_s1 = yt1.unsafe_load[width=16](0)
                var yo_s1 = yt1.unsafe_load[width=16](16)

                var wp0 = wp_chunk.unsafe_offset(sbi0 * g_len * GROUP_BYTES)
                var wp1 = wp_chunk.unsafe_offset(sbi1 * g_len * GROUP_BYTES)
                var sp0 = sp_chunk.unsafe_offset(sbi0 * g_len * 32)
                var sp1 = sp_chunk.unsafe_offset(sbi1 * g_len * 32)

                for g in range(g0, g1):
                    var lut_g = lut_ptr.unsafe_offset(g * 64 * 16)
                    var ae = SIMD[DType.int16, 32](0)
                    var ao = SIMD[DType.int16, 32](0)

                    for blk in range(8):
                        var wb0 = wp0.unsafe_offset(blk * 160)
                        var wb1 = wp1.unsafe_offset(blk * 160)
                        var sgn_bits = wb0.unsafe_load[width=32](128).join(wb1.unsafe_load[width=32](128))
                        comptime for k in range(4):
                            var p_base = blk * 8 + k * 2
                            var t0 = _load_pair25_u8_tbl64(lut_g, p_base * 16)
                            var t1 = _load_pair25_u8_tbl64(lut_g, (p_base + 1) * 16)
                            var b = bitcast[DType.int8, 32](wb0.unsafe_load[width=32](k * 32)).join(
                                bitcast[DType.int8, 32](wb1.unsafe_load[width=32](k * 32))
                            )
                            var idx0 = (b & MASK_0F) | _shift_bit_to_4[2 * k](sgn_bits)
                            var idx1 = (
                                bitcast[DType.int8, 64](bitcast[DType.uint16, 32](b) >> UInt16(4)) & MASK_0F
                            ) | _shift_bit_to_4[2 * k + 1](sgn_bits)
                            var u0 = bitcast[DType.uint16, 32](_vpermb_512(t0, idx0))
                            var u1 = bitcast[DType.uint16, 32](_vpermb_512(t1, idx1))
                            ae += bitcast[DType.int16, 32]((u0 & MASK_FF) + (u1 & MASK_FF))
                            ao += bitcast[DType.int16, 32]((u0 >> UInt16(8)) + (u1 >> UInt16(8)))

                    wp0 = wp0.unsafe_offset(GROUP_BYTES)
                    wp1 = wp1.unsafe_offset(GROUP_BYTES)
                    var inv_s = SIMD[DType.float32, 16](inv_s_ptr.unsafe_load(g))
                    var bias_off = SIMD[DType.float32, 16](Float32(-8192.0))
                    var pe = _i16x32_to_f32_pair16(ae)
                    var po = _i16x32_to_f32_pair16(ao)
                    ye_s0 += ((pe[0] + bias_off) * inv_s) * sp0.unsafe_load[width=16](0).cast[DType.float32]()
                    yo_s0 += ((po[0] + bias_off) * inv_s) * sp0.unsafe_load[width=16](16).cast[DType.float32]()
                    ye_s1 += ((pe[1] + bias_off) * inv_s) * sp1.unsafe_load[width=16](0).cast[DType.float32]()
                    yo_s1 += ((po[1] + bias_off) * inv_s) * sp1.unsafe_load[width=16](16).cast[DType.float32]()
                    sp0 = sp0.unsafe_offset(32)
                    sp1 = sp1.unsafe_offset(32)

                yt0.unsafe_store[width=16](0, ye_s0)
                yt0.unsafe_store[width=16](16, yo_s0)
                yt1.unsafe_store[width=16](0, ye_s1)
                yt1.unsafe_store[width=16](16, yo_s1)

            wp_chunk = wp_chunk.unsafe_offset(HRQ_SB_TILE * g_len * GROUP_BYTES)
            sp_chunk = sp_chunk.unsafe_offset(HRQ_SB_TILE * g_len * 32)
            g0 = g1

        for sbi in range(HRQ_SB_TILE):
            var yt = y_tile.unsafe_offset(sbi * 32)
            _store_r32_row_tile(
                y_out,
                (t * HRQ_SB_TILE + sbi) * 32,
                out_n,
                yt.unsafe_load[width=8](0),
                yt.unsafe_load[width=8](8),
                yt.unsafe_load[width=8](16),
                yt.unsafe_load[width=8](24),
            )


@no_inline
def _gemm_pair2d_25b_multi_avx512[M_UNROLL: Int](
    w_ptr: Pointer[UInt8, ImmutAnyOrigin],
    sc_ptr: Pointer[Float16, ImmutAnyOrigin],
    lut_ptr: Pointer[Int8, ImmutAnyOrigin],
    inv_s_ptr: Pointer[Float32, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    out_n: Int,
    n_groups: Int,
    tile_start: Int,
    tile_end: Int,
):
    comptime MASK_0F = SIMD[DType.int8, 64](0x0F)
    comptime MASK_FF = SIMD[DType.uint16, 32](0x00FF)
    comptime GROUP_BYTES = 8 * 160

    var y_tile = stack_allocation[HRQ_SB_TILE * M_UNROLL * 32, Float32]()
    var ae_buf = stack_allocation[M_UNROLL * 32, Int16]()
    var ao_buf = stack_allocation[M_UNROLL * 32, Int16]()
    var tile_w_stride = HRQ_SB_TILE * n_groups * GROUP_BYTES
    var tile_s_stride = HRQ_SB_TILE * n_groups * 32

    for t in range(tile_start, tile_end):
        for i in range(HRQ_SB_TILE * M_UNROLL * 32):
            y_tile.unsafe_store(i, Float32(0.0))

        var wp_chunk = w_ptr.unsafe_offset(t * tile_w_stride)
        var sp_chunk = sc_ptr.unsafe_offset(t * tile_s_stride)
        var g0 = 0
        while g0 < n_groups:
            var g1 = min(g0 + HRQ_G_TILE, n_groups)
            var g_len = g1 - g0
            for pair in range(2):
                var sbi0 = pair * 2
                var sbi1 = sbi0 + 1
                var wp0 = wp_chunk.unsafe_offset(sbi0 * g_len * GROUP_BYTES)
                var wp1 = wp_chunk.unsafe_offset(sbi1 * g_len * GROUP_BYTES)
                var sp0 = sp_chunk.unsafe_offset(sbi0 * g_len * 32)
                var sp1 = sp_chunk.unsafe_offset(sbi1 * g_len * 32)

                for g in range(g0, g1):
                    var lut_g = lut_ptr.unsafe_offset(g * 64 * M_UNROLL * 16)
                    comptime for m in range(M_UNROLL):
                        ae_buf.unsafe_store[width=32](m * 32, SIMD[DType.int16, 32](0))
                        ao_buf.unsafe_store[width=32](m * 32, SIMD[DType.int16, 32](0))

                    for blk in range(8):
                        var wb0 = wp0.unsafe_offset(blk * 160)
                        var wb1 = wp1.unsafe_offset(blk * 160)
                        var sgn_bits = wb0.unsafe_load[width=32](128).join(wb1.unsafe_load[width=32](128))
                        comptime for k in range(4):
                            var p_base = blk * 8 + k * 2
                            var b = bitcast[DType.int8, 32](wb0.unsafe_load[width=32](k * 32)).join(
                                bitcast[DType.int8, 32](wb1.unsafe_load[width=32](k * 32))
                            )
                            var idx0 = (b & MASK_0F) | _shift_bit_to_4[2 * k](sgn_bits)
                            var idx1 = (
                                bitcast[DType.int8, 64](bitcast[DType.uint16, 32](b) >> UInt16(4)) & MASK_0F
                            ) | _shift_bit_to_4[2 * k + 1](sgn_bits)
                            var l0 = lut_g.unsafe_offset(p_base * M_UNROLL * 16)
                            var l1 = lut_g.unsafe_offset((p_base + 1) * M_UNROLL * 16)
                            comptime for m in range(M_UNROLL):
                                var u0 = bitcast[DType.uint16, 32](
                                    _vpermb_512(_load_pair25_u8_tbl64(l0, m * 16), idx0)
                                )
                                var u1 = bitcast[DType.uint16, 32](
                                    _vpermb_512(_load_pair25_u8_tbl64(l1, m * 16), idx1)
                                )
                                ae_buf.unsafe_store[width=32](
                                    m * 32,
                                    ae_buf.unsafe_load[width=32](m * 32)
                                    + bitcast[DType.int16, 32]((u0 & MASK_FF) + (u1 & MASK_FF)),
                                )
                                ao_buf.unsafe_store[width=32](
                                    m * 32,
                                    ao_buf.unsafe_load[width=32](m * 32)
                                    + bitcast[DType.int16, 32]((u0 >> UInt16(8)) + (u1 >> UInt16(8))),
                                )

                    wp0 = wp0.unsafe_offset(GROUP_BYTES)
                    wp1 = wp1.unsafe_offset(GROUP_BYTES)
                    var sc0_e = sp0.unsafe_load[width=16](0).cast[DType.float32]()
                    var sc0_o = sp0.unsafe_load[width=16](16).cast[DType.float32]()
                    var sc1_e = sp1.unsafe_load[width=16](0).cast[DType.float32]()
                    var sc1_o = sp1.unsafe_load[width=16](16).cast[DType.float32]()
                    sp0 = sp0.unsafe_offset(32)
                    sp1 = sp1.unsafe_offset(32)
                    var bias_off = SIMD[DType.float32, 16](Float32(-8192.0))

                    comptime for m in range(M_UNROLL):
                        var yt0 = y_tile.unsafe_offset((sbi0 * M_UNROLL + m) * 32)
                        var yt1 = y_tile.unsafe_offset((sbi1 * M_UNROLL + m) * 32)
                        var pe = _i16x32_to_f32_pair16(ae_buf.unsafe_load[width=32](m * 32))
                        var po = _i16x32_to_f32_pair16(ao_buf.unsafe_load[width=32](m * 32))
                        var inv_s = SIMD[DType.float32, 16](inv_s_ptr.unsafe_load(g * M_UNROLL + m))
                        yt0.unsafe_store[width=16](0, yt0.unsafe_load[width=16](0) + ((pe[0] + bias_off) * inv_s) * sc0_e)
                        yt0.unsafe_store[width=16](16, yt0.unsafe_load[width=16](16) + ((po[0] + bias_off) * inv_s) * sc0_o)
                        yt1.unsafe_store[width=16](0, yt1.unsafe_load[width=16](0) + ((pe[1] + bias_off) * inv_s) * sc1_e)
                        yt1.unsafe_store[width=16](16, yt1.unsafe_load[width=16](16) + ((po[1] + bias_off) * inv_s) * sc1_o)

            wp_chunk = wp_chunk.unsafe_offset(HRQ_SB_TILE * g_len * GROUP_BYTES)
            sp_chunk = sp_chunk.unsafe_offset(HRQ_SB_TILE * g_len * 32)
            g0 = g1

        for sbi in range(HRQ_SB_TILE):
            var r_base = (t * HRQ_SB_TILE + sbi) * 32
            comptime for m in range(M_UNROLL):
                var yt = y_tile.unsafe_offset((sbi * M_UNROLL + m) * 32)
                _store_r32_row_tile(
                    y_out.unsafe_offset(m * out_n),
                    r_base,
                    out_n,
                    yt.unsafe_load[width=8](0),
                    yt.unsafe_load[width=8](8),
                    yt.unsafe_load[width=8](16),
                    yt.unsafe_load[width=8](24),
                )


@no_inline
def _gemv_bitplane_m1_avx512[BITS: Int](
    w_ptr: Pointer[UInt8, ImmutAnyOrigin],
    sc_ptr: Pointer[Float16, ImmutAnyOrigin],
    lut_ptr: Pointer[Int8, ImmutAnyOrigin],
    inv_s_ptr: Pointer[Float32, ImmutAnyOrigin],
    bias_ptr: Pointer[Float32, ImmutAnyOrigin],
    alphas: SIMD[DType.float32, 4],
    y_out: Pointer[Float32, MutAnyOrigin],
    out_n: Int,
    n_groups: Int,
    tile_start: Int,
    tile_end: Int,
):
    comptime MASK_0F = SIMD[DType.int8, 64](0x0F)
    comptime MASK_FF = SIMD[DType.uint16, 32](0x00FF)
    comptime GROUP_BYTES = 16 * BITS * 32

    var alpha_sum = Float32(0.0)
    comptime for bp in range(BITS):
        alpha_sum += alphas[bp]

    var y_tile = stack_allocation[HRQ_SB_TILE * 32, Float32]()
    var tile_w_stride = HRQ_SB_TILE * n_groups * GROUP_BYTES
    var tile_s_stride = HRQ_SB_TILE * n_groups * 32

    for t in range(tile_start, tile_end):
        for i in range(HRQ_SB_TILE * 32):
            y_tile.unsafe_store(i, Float32(0.0))

        var wp_chunk = w_ptr.unsafe_offset(t * tile_w_stride)
        var sp_chunk = sc_ptr.unsafe_offset(t * tile_s_stride)
        var g0 = 0
        while g0 < n_groups:
            var g1 = min(g0 + HRQ_G_TILE, n_groups)
            var g_len = g1 - g0
            for pair in range(2):
                var sbi0 = pair * 2
                var sbi1 = sbi0 + 1
                var yt0 = y_tile.unsafe_offset(sbi0 * 32)
                var yt1 = y_tile.unsafe_offset(sbi1 * 32)
                var ye_s0 = yt0.unsafe_load[width=16](0)
                var yo_s0 = yt0.unsafe_load[width=16](16)
                var ye_s1 = yt1.unsafe_load[width=16](0)
                var yo_s1 = yt1.unsafe_load[width=16](16)

                var wp0 = wp_chunk.unsafe_offset(sbi0 * g_len * GROUP_BYTES)
                var wp1 = wp_chunk.unsafe_offset(sbi1 * g_len * GROUP_BYTES)
                var sp0 = sp_chunk.unsafe_offset(sbi0 * g_len * 32)
                var sp1 = sp_chunk.unsafe_offset(sbi1 * g_len * 32)

                for g in range(g0, g1):
                    var lut_g = lut_ptr.unsafe_offset(g * 32 * 16)
                    var ae0 = SIMD[DType.int16, 32](0)
                    var ao0 = SIMD[DType.int16, 32](0)
                    var ae1 = SIMD[DType.int16, 32](0)
                    var ao1 = SIMD[DType.int16, 32](0)
                    var ae2 = SIMD[DType.int16, 32](0)
                    var ao2 = SIMD[DType.int16, 32](0)

                    for c in range(16):
                        var t0 = _load_bcast128_512(lut_g, (2 * c) * 16)
                        var t1 = _load_bcast128_512(lut_g, (2 * c + 1) * 16)
                        var wc0 = wp0.unsafe_offset(c * BITS * 32)
                        var wc1 = wp1.unsafe_offset(c * BITS * 32)

                        var b0 = bitcast[DType.int8, 32](wc0.unsafe_load[width=32](0)).join(
                            bitcast[DType.int8, 32](wc1.unsafe_load[width=32](0))
                        )
                        var s0 = _vpavgb_512(
                            bitcast[DType.uint8, 64](_vpshufb_512(t0, b0 & MASK_0F)),
                            bitcast[DType.uint8, 64](
                                _vpshufb_512(
                                    t1,
                                    bitcast[DType.int8, 64](bitcast[DType.uint16, 32](b0) >> UInt16(4)) & MASK_0F,
                                )
                            ),
                        )
                        var s0_u16 = bitcast[DType.uint16, 32](s0)
                        ae0 += bitcast[DType.int16, 32](s0_u16 & MASK_FF)
                        ao0 += bitcast[DType.int16, 32](s0_u16 >> UInt16(8))

                        comptime if BITS >= 2:
                            var b1 = bitcast[DType.int8, 32](wc0.unsafe_load[width=32](32)).join(
                                bitcast[DType.int8, 32](wc1.unsafe_load[width=32](32))
                            )
                            var s1 = _vpavgb_512(
                                bitcast[DType.uint8, 64](_vpshufb_512(t0, b1 & MASK_0F)),
                                bitcast[DType.uint8, 64](
                                    _vpshufb_512(
                                        t1,
                                        bitcast[DType.int8, 64](bitcast[DType.uint16, 32](b1) >> UInt16(4)) & MASK_0F,
                                    )
                                ),
                            )
                            var s1_u16 = bitcast[DType.uint16, 32](s1)
                            ae1 += bitcast[DType.int16, 32](s1_u16 & MASK_FF)
                            ao1 += bitcast[DType.int16, 32](s1_u16 >> UInt16(8))

                        comptime if BITS >= 3:
                            var b2 = bitcast[DType.int8, 32](wc0.unsafe_load[width=32](64)).join(
                                bitcast[DType.int8, 32](wc1.unsafe_load[width=32](64))
                            )
                            var s2 = _vpavgb_512(
                                bitcast[DType.uint8, 64](_vpshufb_512(t0, b2 & MASK_0F)),
                                bitcast[DType.uint8, 64](
                                    _vpshufb_512(
                                        t1,
                                        bitcast[DType.int8, 64](bitcast[DType.uint16, 32](b2) >> UInt16(4)) & MASK_0F,
                                    )
                                ),
                            )
                            var s2_u16 = bitcast[DType.uint16, 32](s2)
                            ae2 += bitcast[DType.int16, 32](s2_u16 & MASK_FF)
                            ao2 += bitcast[DType.int16, 32](s2_u16 >> UInt16(8))

                    wp0 = wp0.unsafe_offset(GROUP_BYTES)
                    wp1 = wp1.unsafe_offset(GROUP_BYTES)
                    var inv_s = inv_s_ptr.unsafe_load(g)
                    var base_b = SIMD[DType.float32, 16](bias_ptr.unsafe_load(g) * alpha_sum)
                    var a0_s = SIMD[DType.float32, 16](alphas[0] * inv_s)
                    var p_e0 = _i16x32_to_f32_pair16(ae0)
                    var p_o0 = _i16x32_to_f32_pair16(ao0)
                    var ge_s0 = base_b + p_e0[0] * a0_s
                    var go_s0 = base_b + p_o0[0] * a0_s
                    var ge_s1 = base_b + p_e0[1] * a0_s
                    var go_s1 = base_b + p_o0[1] * a0_s

                    comptime if BITS >= 2:
                        var a1_s = SIMD[DType.float32, 16](alphas[1] * inv_s)
                        var p_e1 = _i16x32_to_f32_pair16(ae1)
                        var p_o1 = _i16x32_to_f32_pair16(ao1)
                        ge_s0 += p_e1[0] * a1_s
                        go_s0 += p_o1[0] * a1_s
                        ge_s1 += p_e1[1] * a1_s
                        go_s1 += p_o1[1] * a1_s

                    comptime if BITS >= 3:
                        var a2_s = SIMD[DType.float32, 16](alphas[2] * inv_s)
                        var p_e2 = _i16x32_to_f32_pair16(ae2)
                        var p_o2 = _i16x32_to_f32_pair16(ao2)
                        ge_s0 += p_e2[0] * a2_s
                        go_s0 += p_o2[0] * a2_s
                        ge_s1 += p_e2[1] * a2_s
                        go_s1 += p_o2[1] * a2_s

                    ye_s0 += ge_s0 * sp0.unsafe_load[width=16](0).cast[DType.float32]()
                    yo_s0 += go_s0 * sp0.unsafe_load[width=16](16).cast[DType.float32]()
                    ye_s1 += ge_s1 * sp1.unsafe_load[width=16](0).cast[DType.float32]()
                    yo_s1 += go_s1 * sp1.unsafe_load[width=16](16).cast[DType.float32]()
                    sp0 = sp0.unsafe_offset(32)
                    sp1 = sp1.unsafe_offset(32)

                yt0.unsafe_store[width=16](0, ye_s0)
                yt0.unsafe_store[width=16](16, yo_s0)
                yt1.unsafe_store[width=16](0, ye_s1)
                yt1.unsafe_store[width=16](16, yo_s1)

            wp_chunk = wp_chunk.unsafe_offset(HRQ_SB_TILE * g_len * GROUP_BYTES)
            sp_chunk = sp_chunk.unsafe_offset(HRQ_SB_TILE * g_len * 32)
            g0 = g1

        for sbi in range(HRQ_SB_TILE):
            var yt = y_tile.unsafe_offset(sbi * 32)
            _store_r32_row_tile(
                y_out,
                (t * HRQ_SB_TILE + sbi) * 32,
                out_n,
                yt.unsafe_load[width=8](0),
                yt.unsafe_load[width=8](8),
                yt.unsafe_load[width=8](16),
                yt.unsafe_load[width=8](24),
            )


@no_inline
def _gemm_bitplane_multi_avx512[BITS: Int, M_UNROLL: Int](
    w_ptr: Pointer[UInt8, ImmutAnyOrigin],
    sc_ptr: Pointer[Float16, ImmutAnyOrigin],
    lut_ptr: Pointer[Int8, ImmutAnyOrigin],
    inv_s_ptr: Pointer[Float32, ImmutAnyOrigin],
    bias_ptr: Pointer[Float32, ImmutAnyOrigin],
    alphas: SIMD[DType.float32, 4],
    y_out: Pointer[Float32, MutAnyOrigin],
    out_n: Int,
    n_groups: Int,
    tile_start: Int,
    tile_end: Int,
):
    comptime MASK_0F = SIMD[DType.int8, 64](0x0F)
    comptime MASK_FF = SIMD[DType.uint16, 32](0x00FF)
    comptime GROUP_BYTES = 16 * BITS * 32

    var alpha_sum = Float32(0.0)
    comptime for bp in range(BITS):
        alpha_sum += alphas[bp]

    var y_tile = stack_allocation[HRQ_SB_TILE * M_UNROLL * 32, Float32]()
    var ae_buf = stack_allocation[BITS * M_UNROLL * 32, Int16]()
    var ao_buf = stack_allocation[BITS * M_UNROLL * 32, Int16]()
    var tile_w_stride = HRQ_SB_TILE * n_groups * GROUP_BYTES
    var tile_s_stride = HRQ_SB_TILE * n_groups * 32

    for t in range(tile_start, tile_end):
        for i in range(HRQ_SB_TILE * M_UNROLL * 32):
            y_tile.unsafe_store(i, Float32(0.0))

        var wp_chunk = w_ptr.unsafe_offset(t * tile_w_stride)
        var sp_chunk = sc_ptr.unsafe_offset(t * tile_s_stride)
        var g0 = 0
        while g0 < n_groups:
            var g1 = min(g0 + HRQ_G_TILE, n_groups)
            var g_len = g1 - g0
            for pair in range(2):
                var sbi0 = pair * 2
                var sbi1 = sbi0 + 1
                var wp0 = wp_chunk.unsafe_offset(sbi0 * g_len * GROUP_BYTES)
                var wp1 = wp_chunk.unsafe_offset(sbi1 * g_len * GROUP_BYTES)
                var sp0 = sp_chunk.unsafe_offset(sbi0 * g_len * 32)
                var sp1 = sp_chunk.unsafe_offset(sbi1 * g_len * 32)

                for g in range(g0, g1):
                    var lut_g = lut_ptr.unsafe_offset(g * 32 * M_UNROLL * 16)
                    comptime for idx in range(BITS * M_UNROLL):
                        ae_buf.unsafe_store[width=32](idx * 32, SIMD[DType.int16, 32](0))
                        ao_buf.unsafe_store[width=32](idx * 32, SIMD[DType.int16, 32](0))

                    for c in range(16):
                        var wc0 = wp0.unsafe_offset(c * BITS * 32)
                        var wc1 = wp1.unsafe_offset(c * BITS * 32)
                        var l0 = lut_g.unsafe_offset((2 * c) * M_UNROLL * 16)
                        var l1 = lut_g.unsafe_offset((2 * c + 1) * M_UNROLL * 16)
                        comptime for bp in range(BITS):
                            var b = bitcast[DType.int8, 32](wc0.unsafe_load[width=32](bp * 32)).join(
                                bitcast[DType.int8, 32](wc1.unsafe_load[width=32](bp * 32))
                            )
                            var lo = b & MASK_0F
                            var hi = bitcast[DType.int8, 64](bitcast[DType.uint16, 32](b) >> UInt16(4)) & MASK_0F
                            comptime for m in range(M_UNROLL):
                                var s = _vpavgb_512(
                                    bitcast[DType.uint8, 64](_vpshufb_512(_load_bcast128_512(l0, m * 16), lo)),
                                    bitcast[DType.uint8, 64](_vpshufb_512(_load_bcast128_512(l1, m * 16), hi)),
                                )
                                var s_u16 = bitcast[DType.uint16, 32](s)
                                var slot = (bp * M_UNROLL + m) * 32
                                ae_buf.unsafe_store[width=32](
                                    slot,
                                    ae_buf.unsafe_load[width=32](slot) + bitcast[DType.int16, 32](s_u16 & MASK_FF),
                                )
                                ao_buf.unsafe_store[width=32](
                                    slot,
                                    ao_buf.unsafe_load[width=32](slot) + bitcast[DType.int16, 32](s_u16 >> UInt16(8)),
                                )

                    wp0 = wp0.unsafe_offset(GROUP_BYTES)
                    wp1 = wp1.unsafe_offset(GROUP_BYTES)
                    var sc0_e = sp0.unsafe_load[width=16](0).cast[DType.float32]()
                    var sc0_o = sp0.unsafe_load[width=16](16).cast[DType.float32]()
                    var sc1_e = sp1.unsafe_load[width=16](0).cast[DType.float32]()
                    var sc1_o = sp1.unsafe_load[width=16](16).cast[DType.float32]()
                    sp0 = sp0.unsafe_offset(32)
                    sp1 = sp1.unsafe_offset(32)

                    comptime for m in range(M_UNROLL):
                        var inv_s = inv_s_ptr.unsafe_load(g * M_UNROLL + m)
                        var base_b = SIMD[DType.float32, 16](bias_ptr.unsafe_load(g * M_UNROLL + m) * alpha_sum)
                        var ge_s0 = base_b
                        var go_s0 = base_b
                        var ge_s1 = base_b
                        var go_s1 = base_b
                        comptime for bp in range(BITS):
                            var a_s = SIMD[DType.float32, 16](alphas[bp] * inv_s)
                            var slot = (bp * M_UNROLL + m) * 32
                            var pe = _i16x32_to_f32_pair16(ae_buf.unsafe_load[width=32](slot))
                            var po = _i16x32_to_f32_pair16(ao_buf.unsafe_load[width=32](slot))
                            ge_s0 += pe[0] * a_s
                            go_s0 += po[0] * a_s
                            ge_s1 += pe[1] * a_s
                            go_s1 += po[1] * a_s
                        var yt0 = y_tile.unsafe_offset((sbi0 * M_UNROLL + m) * 32)
                        var yt1 = y_tile.unsafe_offset((sbi1 * M_UNROLL + m) * 32)
                        yt0.unsafe_store[width=16](0, yt0.unsafe_load[width=16](0) + ge_s0 * sc0_e)
                        yt0.unsafe_store[width=16](16, yt0.unsafe_load[width=16](16) + go_s0 * sc0_o)
                        yt1.unsafe_store[width=16](0, yt1.unsafe_load[width=16](0) + ge_s1 * sc1_e)
                        yt1.unsafe_store[width=16](16, yt1.unsafe_load[width=16](16) + go_s1 * sc1_o)

            wp_chunk = wp_chunk.unsafe_offset(HRQ_SB_TILE * g_len * GROUP_BYTES)
            sp_chunk = sp_chunk.unsafe_offset(HRQ_SB_TILE * g_len * 32)
            g0 = g1

        for sbi in range(HRQ_SB_TILE):
            var r_base = (t * HRQ_SB_TILE + sbi) * 32
            comptime for m in range(M_UNROLL):
                var yt = y_tile.unsafe_offset((sbi * M_UNROLL + m) * 32)
                _store_r32_row_tile(
                    y_out.unsafe_offset(m * out_n),
                    r_base,
                    out_n,
                    yt.unsafe_load[width=8](0),
                    yt.unsafe_load[width=8](8),
                    yt.unsafe_load[width=8](16),
                    yt.unsafe_load[width=8](24),
                )


@no_inline
def _gemm_vshuf_r16_4b_avx512[M_UNROLL: Int](
    w_ptr: Pointer[UInt8, ImmutAnyOrigin],
    sc_ptr: Pointer[Float16, ImmutAnyOrigin],
    x_i32_ptr: Pointer[Int32, ImmutAnyOrigin],
    x_sc_ptr: Pointer[Float32, ImmutAnyOrigin],
    x_bias_ptr: Pointer[Float32, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    out_n: Int,
    n_groups: Int,
    sb16_start: Int,
    sb16_end: Int,
):
    comptime MASK_0F = SIMD[DType.int8, 64](0x0F)
    comptime GROUP_BYTES = 16 * 64
    var lut64_u63 = _vshuf4_u63_lut64()

    var y_acc = stack_allocation[M_UNROLL * 16, Float32]()
    var acc_buf = stack_allocation[M_UNROLL * 16, Int32]()

    for sb in range(sb16_start, sb16_end):
        comptime for m in range(M_UNROLL):
            y_acc.unsafe_store[width=16](m * 16, SIMD[DType.float32, 16](0.0))

        var w_sb = w_ptr.unsafe_offset(sb * n_groups * GROUP_BYTES)
        var sc_sb = sc_ptr.unsafe_offset(sb * n_groups * 16)

        for g in range(n_groups):
            var w_g = w_sb.unsafe_offset(g * GROUP_BYTES)
            var x_g = x_i32_ptr.unsafe_offset(g * 32 * M_UNROLL)
            comptime for m in range(M_UNROLL):
                acc_buf.unsafe_store[width=16](m * 16, SIMD[DType.int32, 16](0))

            for c in range(16):
                var xc0 = x_g.unsafe_offset((2 * c) * M_UNROLL)
                var xc1 = x_g.unsafe_offset((2 * c + 1) * M_UNROLL)

                var b = bitcast[DType.int8, 64](w_g.unsafe_load[width=64](c * 64))
                var wa = _vpshufb_512(lut64_u63, b & MASK_0F)
                var wb = _vpshufb_512(
                    lut64_u63,
                    bitcast[DType.int8, 64](bitcast[DType.uint16, 32](b) >> UInt16(4)) & MASK_0F,
                )

                comptime for m in range(M_UNROLL):
                    var y0 = bitcast[DType.int8, 64](SIMD[DType.int32, 16](xc0.unsafe_load(m)))
                    var y1 = bitcast[DType.int8, 64](SIMD[DType.int32, 16](xc1.unsafe_load(m)))
                    var cur = acc_buf.unsafe_load[width=16](m * 16)
                    cur = _vpdpbusd_512(cur, wa, y0)
                    cur = _vpdpbusd_512(cur, wb, y1)
                    acc_buf.unsafe_store[width=16](m * 16, cur)

            var sc16 = sc_sb.unsafe_load[width=16](g * 16).cast[DType.float32]()
            comptime for m in range(M_UNROLL):
                var xs = SIMD[DType.float32, 16](x_sc_ptr.unsafe_load(g * M_UNROLL + m) * VSHUF4_STEP)
                var xb = SIMD[DType.float32, 16](x_bias_ptr.unsafe_load(g * M_UNROLL + m))
                y_acc.unsafe_store[width=16](
                    m * 16,
                    y_acc.unsafe_load[width=16](m * 16)
                    + sc16 * (acc_buf.unsafe_load[width=16](m * 16).cast[DType.float32]() * xs + xb),
                )

        var r_base = sb * 16
        comptime for m in range(M_UNROLL):
            var dst = y_out.unsafe_offset(m * out_n + r_base)
            var v16 = y_acc.unsafe_load[width=16](m * 16)
            if r_base + 16 <= out_n:
                dst.unsafe_store[width=16](0, v16)
            else:
                for i in range(16):
                    if r_base + i < out_n:
                        dst.unsafe_store(i, v16[i])


# Parallel Task Dispatchers & Persistent Scratch / ThreadPool Cache

@fieldwise_init
struct _HrqGemvTask[M_UNROLL: Int](ParallelRangeTask):
    var fmt: Int32
    var w: Int
    var sc: Int
    var lut: Int
    var inv_s: Int
    var bias: Int
    var y: Int
    var out_n: Int
    var ng: Int

    def run(self, start: Int, end: Int):
        var wp = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=self.w)
        var sp = Pointer[Float16, ImmutAnyOrigin](unsafe_from_address=self.sc)
        var lp = Pointer[Int8, ImmutAnyOrigin](unsafe_from_address=self.lut)
        var isp = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.inv_s)
        var bp = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.bias)
        var yp = Pointer[Float32, MutAnyOrigin](unsafe_from_address=self.y)

        if self.fmt == HRQ_PAIR2D_2B:
            comptime if _HAS_AVX512_BW:
                comptime if Self.M_UNROLL == 1:
                    _gemv_pair2d_2b_m1_avx512(wp, sp, lp, isp, bp, yp, self.out_n, self.ng, start, end)
                else:
                    _gemm_pair2d_2b_multi_avx512[Self.M_UNROLL](
                        wp, sp, lp, isp, bp, yp, self.out_n, self.ng, start, end
                    )
            else:
                comptime if Self.M_UNROLL == 1:
                    _gemv_pair2d_2b_m1(wp, sp, lp, isp, bp, yp, self.out_n, self.ng, start, end)
                else:
                    _gemm_pair2d_2b_multi[Self.M_UNROLL](
                        wp, sp, lp, isp, bp, yp, self.out_n, self.ng, start, end
                    )
        elif self.fmt == HRQ_PAIR2D_25B:
            comptime if _HAS_AVX512_VBMI:
                comptime if Self.M_UNROLL == 1:
                    _gemv_pair2d_25b_m1_avx512(wp, sp, lp, isp, yp, self.out_n, self.ng, start, end)
                else:
                    _gemm_pair2d_25b_multi_avx512[Self.M_UNROLL](
                        wp, sp, lp, isp, yp, self.out_n, self.ng, start, end
                    )
            else:
                comptime if Self.M_UNROLL == 1:
                    _gemv_pair2d_25b_m1(wp, sp, lp, isp, yp, self.out_n, self.ng, start, end)
                else:
                    _gemm_pair2d_25b_multi[Self.M_UNROLL](
                        wp, sp, lp, isp, yp, self.out_n, self.ng, start, end
                    )
        elif self.fmt == HRQ_BITPLANE_2B:
            comptime if _HAS_AVX512_BW:
                comptime if Self.M_UNROLL == 1:
                    _gemv_bitplane_m1_avx512[2](
                        wp, sp, lp, isp, bp, _bp2_alphas(), yp, self.out_n, self.ng, start, end
                    )
                else:
                    _gemm_bitplane_multi_avx512[2, Self.M_UNROLL](
                        wp, sp, lp, isp, bp, _bp2_alphas(), yp, self.out_n, self.ng, start, end
                    )
            else:
                comptime if Self.M_UNROLL == 1:
                    _gemv_bitplane_m1[2](wp, sp, lp, isp, bp, _bp2_alphas(), yp, self.out_n, self.ng, start, end)
                else:
                    _gemm_bitplane_multi[2, Self.M_UNROLL](
                        wp, sp, lp, isp, bp, _bp2_alphas(), yp, self.out_n, self.ng, start, end
                    )
        elif self.fmt == HRQ_BITPLANE_3B:
            comptime if _HAS_AVX512_BW:
                comptime if Self.M_UNROLL == 1:
                    _gemv_bitplane_m1_avx512[3](
                        wp, sp, lp, isp, bp, _bp3_alphas(), yp, self.out_n, self.ng, start, end
                    )
                else:
                    _gemm_bitplane_multi_avx512[3, Self.M_UNROLL](
                        wp, sp, lp, isp, bp, _bp3_alphas(), yp, self.out_n, self.ng, start, end
                    )
            else:
                comptime if Self.M_UNROLL == 1:
                    _gemv_bitplane_m1[3](wp, sp, lp, isp, bp, _bp3_alphas(), yp, self.out_n, self.ng, start, end)
                else:
                    _gemm_bitplane_multi[3, Self.M_UNROLL](
                        wp, sp, lp, isp, bp, _bp3_alphas(), yp, self.out_n, self.ng, start, end
                    )
        else:
            comptime if _HAS_AVX512_VNNI:
                _gemm_vshuf_r16_4b_avx512[Self.M_UNROLL](
                    wp, sp, lp.unsafe_bitcast[Int32](), isp, bp, yp, self.out_n, self.ng, start, end
                )
            else:
                _gemm_vshuf_r16_4b[Self.M_UNROLL](
                    wp, sp, lp.unsafe_bitcast[Int32](), isp, bp, yp, self.out_n, self.ng, start, end
                )


struct HrqScratch(Movable):
    """Monotonically growing 64-byte-aligned scratch buffers for HRQ activation prep."""

    var cap_ng: Int
    var cap_m: Int
    var lut_alloc: Allocation[Int8, alignment=ALIGN_64]
    var inv_s_alloc: Allocation[Float32, alignment=ALIGN_64]
    var bias_alloc: Allocation[Float32, alignment=ALIGN_64]

    def __init__(out self, ng: Int = 64, m_unroll: Int = 4):
        var eff_ng = ng if ng >= 16 else 16
        var eff_m = m_unroll if m_unroll >= 4 else 4
        self.cap_ng = eff_ng
        self.cap_m = eff_m
        self.lut_alloc = alloc(Layout[Int8, alignment=ALIGN_64](count=eff_ng * 64 * eff_m * 16))
        self.inv_s_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=eff_ng * 2 * eff_m))
        self.bias_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=eff_ng * 2 * eff_m))

    def ensure(mut self, ng: Int, m_unroll: Int):
        if ng <= self.cap_ng and m_unroll <= self.cap_m:
            return
        var new_ng = ng if ng > self.cap_ng else self.cap_ng
        var new_m = m_unroll if m_unroll > self.cap_m else self.cap_m
        var new_lut = alloc(Layout[Int8, alignment=ALIGN_64](count=new_ng * 64 * new_m * 16))
        var new_inv = alloc(Layout[Float32, alignment=ALIGN_64](count=new_ng * 2 * new_m))
        var new_bias = alloc(Layout[Float32, alignment=ALIGN_64](count=new_ng * 2 * new_m))
        dealloc(self.lut_alloc^)
        dealloc(self.inv_s_alloc^)
        dealloc(self.bias_alloc^)
        self.lut_alloc = new_lut^
        self.inv_s_alloc = new_inv^
        self.bias_alloc = new_bias^
        self.cap_ng = new_ng
        self.cap_m = new_m

    def __deinit__(deinit self):
        dealloc(self.bias_alloc^)
        dealloc(self.inv_s_alloc^)
        dealloc(self.lut_alloc^)

    @always_inline
    def lut_ptr(self) -> Pointer[Int8, MutAnyOrigin]:
        return Pointer[Int8, MutAnyOrigin](unsafe_from_address=Int(self.lut_alloc.unsafe_ptr()))

    @always_inline
    def inv_s_ptr(self) -> Pointer[Float32, MutAnyOrigin]:
        return Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(self.inv_s_alloc.unsafe_ptr()))

    @always_inline
    def bias_ptr(self) -> Pointer[Float32, MutAnyOrigin]:
        return Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(self.bias_alloc.unsafe_ptr()))


def _init_zero_addr() -> Int:
    return 0


comptime _HRQ_POOL_SLOT = _Global["mate_hrq_pool_slot", _init_zero_addr]()
comptime _HRQ_SCRATCH_SLOT = _Global["mate_hrq_scratch_slot", _init_zero_addr]()
comptime _HRQ_MOE_WS_SLOT = _Global["mate_hrq_moe_ws_slot", _init_zero_addr]()


def hrq_get_pool_ptr(n_threads: Int) -> Int:
    """Return a cached CpuThreadPool pointer sized for at least n_threads, or 0 for 1 thread."""
    var eff = n_threads if n_threads > 0 else default_num_threads()
    if eff <= 1:
        return 0
    if eff > 64:
        eff = 64
    try:
        var slot = _HRQ_POOL_SLOT.get_or_create_ptr()
        var addr = slot[]
        if addr != 0:
            var existing = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=addr)
            if existing[].num_threads >= eff:
                return addr
            existing.unsafe_deinit_pointee()
            _ = external_call["free", NoneType](addr)
            slot[] = 0
        var new_addr = external_call["malloc", Int](size_of[CpuThreadPool]())
        if new_addr == 0:
            return 0
        var ptr = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=new_addr)
        ptr.unsafe_write(CpuThreadPool(eff))
        slot[] = new_addr
        return new_addr
    except:
        return 0


def hrq_get_scratch_ptr(ng: Int, m_unroll: Int) -> Int:
    """Return a cached HrqScratch pointer with capacity >= (ng, m_unroll)."""
    try:
        var slot = _HRQ_SCRATCH_SLOT.get_or_create_ptr()
        var addr = slot[]
        if addr == 0:
            addr = external_call["malloc", Int](size_of[HrqScratch]())
            if addr == 0:
                return 0
            var ptr = Pointer[HrqScratch, MutAnyOrigin](unsafe_from_address=addr)
            ptr.unsafe_write(HrqScratch(ng, m_unroll))
            slot[] = addr
            return addr
        var sc = Pointer[HrqScratch, MutAnyOrigin](unsafe_from_address=addr)
        sc[].ensure(ng, m_unroll)
        return addr
    except:
        return 0


def hrq_dispatch_prepped[M_UNROLL: Int](
    fmt: Int32,
    packed_ptr: Pointer[UInt8, ImmutAnyOrigin],
    scales_f16_ptr: Pointer[UInt16, ImmutAnyOrigin],
    lut_ptr: Pointer[Int8, ImmutAnyOrigin],
    inv_s_ptr: Pointer[Float32, ImmutAnyOrigin],
    bias_ptr: Pointer[Float32, ImmutAnyOrigin],
    y_out: Pointer[Float32, MutAnyOrigin],
    out_n: Int,
    in_k: Int,
    pool_ptr: Int,
    eff_threads: Int,
):
    var ng = in_k >> 7
    var n_items = ((out_n + 15) >> 4) if fmt == HRQ_VSHUF_4B else ((out_n + 127) >> 7)
    var task = _HrqGemvTask[M_UNROLL](
        fmt,
        Int(packed_ptr),
        Int(scales_f16_ptr),
        Int(lut_ptr),
        Int(inv_s_ptr),
        Int(bias_ptr),
        Int(y_out),
        out_n,
        ng,
    )
    if pool_ptr != 0 and eff_threads > 1 and n_items >= 2:
        var chunk = 1
        if fmt == HRQ_VSHUF_4B:
            if n_items >= eff_threads * 16:
                chunk = 4
            elif n_items >= eff_threads * 4:
                chunk = 2
        else:
            if n_items >= eff_threads * 8:
                chunk = 2
        var pool = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=pool_ptr)
        pool[].parallel_for_steal(n_items, chunk, task, max_threads=eff_threads, min_items=2)
    else:
        task.run(0, n_items)


@fieldwise_init
struct _HrqPrepTask[M_UNROLL: Int](ParallelRangeTask):
    var fmt: Int32
    var x_addr: Int
    var signs_addr: Int
    var lut_addr: Int
    var inv_s_addr: Int
    var bias_addr: Int
    var in_k: Int
    var apply_fwht: Bool

    def run(self, g_start: Int, g_end: Int):
        var x_f32 = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.x_addr)
        var lut_out = Pointer[Int8, MutAnyOrigin](unsafe_from_address=self.lut_addr)
        var inv_s_out = Pointer[Float32, MutAnyOrigin](unsafe_from_address=self.inv_s_addr)
        var bias_out = Pointer[Float32, MutAnyOrigin](unsafe_from_address=self.bias_addr)
        var has_signs = self.signs_addr != 0
        var blk = stack_allocation[128, Float32]()
        var blk_immut = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(blk))

        comptime for m in range(Self.M_UNROLL):
            var xm = x_f32.unsafe_offset(m * self.in_k)
            for g in range(g_start, g_end):
                var off = g * 128
                var j = 0
                if self.apply_fwht and has_signs:
                    var signs_in = Pointer[Int8, ImmutAnyOrigin](unsafe_from_address=self.signs_addr)
                    while j < 128:
                        var xv = xm.unsafe_load[width=8](off + j)
                        var sg = signs_in.unsafe_load[width=8](off + j).cast[DType.float32]()
                        blk.unsafe_store[width=8](j, xv * sg)
                        j += 8
                    _fwht128_inplace(blk)
                elif self.apply_fwht:
                    while j < 128:
                        blk.unsafe_store[width=8](j, xm.unsafe_load[width=8](off + j))
                        j += 8
                    _fwht128_inplace(blk)
                else:
                    while j < 128:
                        blk.unsafe_store[width=8](j, xm.unsafe_load[width=8](off + j))
                        j += 8
                _prep_group_dispatch[Self.M_UNROLL](
                    self.fmt, blk_immut, lut_out, inv_s_out, bias_out, g, m
                )


def hrq_prep_activations_pool[M_UNROLL: Int](
    fmt: Int32,
    x_f32: Pointer[Float32, ImmutAnyOrigin],
    signs_addr: Int,
    lut_out: Pointer[Int8, MutAnyOrigin],
    inv_s_out: Pointer[Float32, MutAnyOrigin],
    bias_out: Pointer[Float32, MutAnyOrigin],
    in_k: Int,
    apply_fwht: Bool,
    pool_ptr: Int,
    eff_threads: Int,
):
    var ng = in_k >> 7
    if pool_ptr != 0 and eff_threads > 1 and ng >= 8:
        var task = _HrqPrepTask[M_UNROLL](
            fmt, Int(x_f32), signs_addr, Int(lut_out), Int(inv_s_out), Int(bias_out), in_k, apply_fwht
        )
        var pool = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=pool_ptr)
        pool[].parallel_for_steal(ng, 2, task, max_threads=eff_threads, min_items=8)
    else:
        hrq_prep_activations[M_UNROLL](fmt, x_f32, signs_addr, lut_out, inv_s_out, bias_out, in_k, apply_fwht)


@fieldwise_init
struct _HrqSwiGLUPrepTask[M_UNROLL: Int](ParallelRangeTask):
    var fmt: Int32
    var gu_addr: Int
    var signs_addr: Int
    var lut_addr: Int
    var inv_s_addr: Int
    var bias_addr: Int
    var inter_dim: Int

    def run(self, g_start: Int, g_end: Int):
        var gate_up = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.gu_addr)
        var lut_out = Pointer[Int8, MutAnyOrigin](unsafe_from_address=self.lut_addr)
        var inv_s_out = Pointer[Float32, MutAnyOrigin](unsafe_from_address=self.inv_s_addr)
        var bias_out = Pointer[Float32, MutAnyOrigin](unsafe_from_address=self.bias_addr)
        var stride = self.inter_dim * 2
        var has_signs = self.signs_addr != 0
        var v_one = SIMD[DType.float32, 8](1.0)
        var blk = stack_allocation[128, Float32]()
        var blk_immut = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(blk))

        comptime for m in range(Self.M_UNROLL):
            var g_row = gate_up.unsafe_offset(m * stride)
            var u_row = gate_up.unsafe_offset(m * stride + self.inter_dim)
            for g in range(g_start, g_end):
                var off = g * 128
                var j = 0
                if has_signs:
                    var signs_in = Pointer[Int8, ImmutAnyOrigin](unsafe_from_address=self.signs_addr)
                    while j < 128:
                        var gv = g_row.unsafe_load[width=8](off + j)
                        var uv = u_row.unsafe_load[width=8](off + j)
                        var sg = signs_in.unsafe_load[width=8](off + j).cast[DType.float32]()
                        var sig = v_one / (v_one + exp(-gv))
                        blk.unsafe_store[width=8](j, gv * sig * uv * sg)
                        j += 8
                else:
                    while j < 128:
                        var gv = g_row.unsafe_load[width=8](off + j)
                        var uv = u_row.unsafe_load[width=8](off + j)
                        var sig = v_one / (v_one + exp(-gv))
                        blk.unsafe_store[width=8](j, gv * sig * uv)
                        j += 8
                _fwht128_inplace(blk)
                _prep_group_dispatch[Self.M_UNROLL](
                    self.fmt, blk_immut, lut_out, inv_s_out, bias_out, g, m
                )


def hrq_fused_swiglu_prep_pool[M_UNROLL: Int](
    fmt: Int32,
    gate_up: Pointer[Float32, ImmutAnyOrigin],
    signs_addr: Int,
    lut_out: Pointer[Int8, MutAnyOrigin],
    inv_s_out: Pointer[Float32, MutAnyOrigin],
    bias_out: Pointer[Float32, MutAnyOrigin],
    inter_dim: Int,
    pool_ptr: Int,
    eff_threads: Int,
):
    var ng = inter_dim >> 7
    if pool_ptr != 0 and eff_threads > 1 and ng >= 8:
        var task = _HrqSwiGLUPrepTask[M_UNROLL](
            fmt, Int(gate_up), signs_addr, Int(lut_out), Int(inv_s_out), Int(bias_out), inter_dim
        )
        var pool = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=pool_ptr)
        pool[].parallel_for_steal(ng, 2, task, max_threads=eff_threads, min_items=8)
    else:
        hrq_fused_swiglu_prep[M_UNROLL](fmt, gate_up, signs_addr, lut_out, inv_s_out, bias_out, inter_dim)


def hrq_gemv_pool_impl(
    fmt: Int32,
    packed_ptr: Pointer[UInt8, ImmutAnyOrigin],
    scales_f16_ptr: Pointer[UInt16, ImmutAnyOrigin],
    signs_addr: Int,
    x_f32_ptr: Pointer[Float32, ImmutAnyOrigin],
    y_f32_ptr: Pointer[Float32, MutAnyOrigin],
    n: Int32,
    k: Int32,
    m: Int32,
    apply_fwht: Int32,
    n_threads: Int32,
) -> Int32:
    """Execute HRQ GEMV/GEMM for M >= 1 tokens using the cached pool and scratch arena."""
    var ni = Int(n)
    var ki = Int(k)
    var mi = Int(m)
    if ni <= 0 or ki <= 0 or mi <= 0 or (ki & 127) != 0:
        return Int32(-1)
    if Int(packed_ptr) == 0 or Int(scales_f16_ptr) == 0 or Int(x_f32_ptr) == 0 or Int(y_f32_ptr) == 0:
        return Int32(-2)
    if _hrq_group_bytes(fmt) < 0:
        return Int32(-3)

    var ng = ki >> 7
    var eff_t = Int(n_threads) if Int(n_threads) > 0 else default_num_threads()
    var pool_ptr = hrq_get_pool_ptr(eff_t)
    var sc_addr = hrq_get_scratch_ptr(ng, 4 if mi >= 4 else (2 if mi >= 2 else 1))
    if sc_addr == 0:
        return Int32(-4)
    var scratch = Pointer[HrqScratch, MutAnyOrigin](unsafe_from_address=sc_addr)
    var lut_m = scratch[].lut_ptr()
    var inv_m = scratch[].inv_s_ptr()
    var bias_m = scratch[].bias_ptr()
    var lut_i = Pointer[Int8, ImmutAnyOrigin](unsafe_from_address=Int(lut_m))
    var inv_i = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(inv_m))
    var bias_i = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(bias_m))
    var do_fwht = apply_fwht != Int32(0)

    var tok = 0
    while tok + 4 <= mi:
        hrq_prep_activations_pool[4](
            fmt, x_f32_ptr.unsafe_offset(tok * ki), signs_addr, lut_m, inv_m, bias_m, ki, do_fwht, pool_ptr, eff_t
        )
        hrq_dispatch_prepped[4](
            fmt, packed_ptr, scales_f16_ptr, lut_i, inv_i, bias_i,
            y_f32_ptr.unsafe_offset(tok * ni), ni, ki, pool_ptr, eff_t,
        )
        tok += 4
    while tok + 2 <= mi:
        hrq_prep_activations_pool[2](
            fmt, x_f32_ptr.unsafe_offset(tok * ki), signs_addr, lut_m, inv_m, bias_m, ki, do_fwht, pool_ptr, eff_t
        )
        hrq_dispatch_prepped[2](
            fmt, packed_ptr, scales_f16_ptr, lut_i, inv_i, bias_i,
            y_f32_ptr.unsafe_offset(tok * ni), ni, ki, pool_ptr, eff_t,
        )
        tok += 2
    if tok < mi:
        hrq_prep_activations_pool[1](
            fmt, x_f32_ptr.unsafe_offset(tok * ki), signs_addr, lut_m, inv_m, bias_m, ki, do_fwht, pool_ptr, eff_t
        )
        hrq_dispatch_prepped[1](
            fmt, packed_ptr, scales_f16_ptr, lut_i, inv_i, bias_i,
            y_f32_ptr.unsafe_offset(tok * ni), ni, ki, pool_ptr, eff_t,
        )

    return Int32(0)


# Batched Cold-Expert HRQ MoE Execution (Tile-Stealing + Deterministic PSR)

struct _HrqMoeWorkspace(Movable):
    """Persistent 64B-aligned scratch workspace for batched cold-expert HRQ MoE jobs."""

    var cap_jobs: Int
    var cap_hidden: Int
    var cap_inter: Int
    var in_lut_alloc: Allocation[Int8, alignment=ALIGN_64]
    var in_inv_alloc: Allocation[Float32, alignment=ALIGN_64]
    var in_bias_alloc: Allocation[Float32, alignment=ALIGN_64]
    var gu_buf_alloc: Allocation[Float32, alignment=ALIGN_64]
    var dn_lut_alloc: Allocation[Int8, alignment=ALIGN_64]
    var dn_inv_alloc: Allocation[Float32, alignment=ALIGN_64]
    var dn_bias_alloc: Allocation[Float32, alignment=ALIGN_64]
    var job_out_alloc: Allocation[Float32, alignment=ALIGN_64]
    var meta_i32_alloc: Allocation[Int32, alignment=ALIGN_64]

    def __init__(out self, n_jobs: Int, hidden: Int, inter: Int):
        var cj = n_jobs if n_jobs >= 8 else 8
        var ch = hidden if hidden >= 128 else 128
        var ci = inter if inter >= 128 else 128
        var ng_h = ch >> 7
        var ng_i = ci >> 7
        self.cap_jobs = cj
        self.cap_hidden = ch
        self.cap_inter = ci
        self.in_lut_alloc = alloc(Layout[Int8, alignment=ALIGN_64](count=cj * ng_h * 64 * 16))
        self.in_inv_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=cj * ng_h * 2))
        self.in_bias_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=cj * ng_h * 2))
        self.gu_buf_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=cj * 2 * ci))
        self.dn_lut_alloc = alloc(Layout[Int8, alignment=ALIGN_64](count=cj * ng_i * 64 * 16))
        self.dn_inv_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=cj * ng_i * 2))
        self.dn_bias_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=cj * ng_i * 2))
        self.job_out_alloc = alloc(Layout[Float32, alignment=ALIGN_64](count=cj * ch))
        self.meta_i32_alloc = alloc(Layout[Int32, alignment=ALIGN_64](count=cj * 3))

    def ensure(mut self, n_jobs: Int, hidden: Int, inter: Int):
        if n_jobs <= self.cap_jobs and hidden <= self.cap_hidden and inter <= self.cap_inter:
            return
        var cj = n_jobs if n_jobs > self.cap_jobs else self.cap_jobs
        var ch = hidden if hidden > self.cap_hidden else self.cap_hidden
        var ci = inter if inter > self.cap_inter else self.cap_inter
        var ng_h = ch >> 7
        var ng_i = ci >> 7

        var n_in_lut = alloc(Layout[Int8, alignment=ALIGN_64](count=cj * ng_h * 64 * 16))
        var n_in_inv = alloc(Layout[Float32, alignment=ALIGN_64](count=cj * ng_h * 2))
        var n_in_bias = alloc(Layout[Float32, alignment=ALIGN_64](count=cj * ng_h * 2))
        var n_gu = alloc(Layout[Float32, alignment=ALIGN_64](count=cj * 2 * ci))
        var n_dn_lut = alloc(Layout[Int8, alignment=ALIGN_64](count=cj * ng_i * 64 * 16))
        var n_dn_inv = alloc(Layout[Float32, alignment=ALIGN_64](count=cj * ng_i * 2))
        var n_dn_bias = alloc(Layout[Float32, alignment=ALIGN_64](count=cj * ng_i * 2))
        var n_out = alloc(Layout[Float32, alignment=ALIGN_64](count=cj * ch))
        var n_meta = alloc(Layout[Int32, alignment=ALIGN_64](count=cj * 3))

        dealloc(self.meta_i32_alloc^)
        dealloc(self.job_out_alloc^)
        dealloc(self.dn_bias_alloc^)
        dealloc(self.dn_inv_alloc^)
        dealloc(self.dn_lut_alloc^)
        dealloc(self.gu_buf_alloc^)
        dealloc(self.in_bias_alloc^)
        dealloc(self.in_inv_alloc^)
        dealloc(self.in_lut_alloc^)

        self.in_lut_alloc = n_in_lut^
        self.in_inv_alloc = n_in_inv^
        self.in_bias_alloc = n_in_bias^
        self.gu_buf_alloc = n_gu^
        self.dn_lut_alloc = n_dn_lut^
        self.dn_inv_alloc = n_dn_inv^
        self.dn_bias_alloc = n_dn_bias^
        self.job_out_alloc = n_out^
        self.meta_i32_alloc = n_meta^
        self.cap_jobs = cj
        self.cap_hidden = ch
        self.cap_inter = ci

    def __deinit__(deinit self):
        dealloc(self.meta_i32_alloc^)
        dealloc(self.job_out_alloc^)
        dealloc(self.dn_bias_alloc^)
        dealloc(self.dn_inv_alloc^)
        dealloc(self.dn_lut_alloc^)
        dealloc(self.gu_buf_alloc^)
        dealloc(self.in_bias_alloc^)
        dealloc(self.in_inv_alloc^)
        dealloc(self.in_lut_alloc^)


def _get_hrq_moe_workspace(n_jobs: Int, hidden: Int, inter: Int) -> Int:
    try:
        var slot = _HRQ_MOE_WS_SLOT.get_or_create_ptr()
        var addr = slot[]
        if addr == 0:
            addr = external_call["malloc", Int](size_of[_HrqMoeWorkspace]())
            if addr == 0:
                return 0
            var ptr = Pointer[_HrqMoeWorkspace, MutAnyOrigin](unsafe_from_address=addr)
            ptr.unsafe_write(_HrqMoeWorkspace(n_jobs, hidden, inter))
            slot[] = addr
            return addr
        var ws = Pointer[_HrqMoeWorkspace, MutAnyOrigin](unsafe_from_address=addr)
        ws[].ensure(n_jobs, hidden, inter)
        return addr
    except:
        return 0


@fieldwise_init
struct _HrqMoeInputPrepTask(ParallelRangeTask):
    var fmt: Int32
    var x_addr: Int
    var signs_addr: Int
    var unique_toks_addr: Int
    var in_lut_addr: Int
    var in_inv_addr: Int
    var in_bias_addr: Int
    var hidden_size: Int
    var ng_h: Int

    def run(self, start: Int, end: Int):
        var x_f32 = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.x_addr)
        var uniq_toks = Pointer[Int32, ImmutAnyOrigin](unsafe_from_address=self.unique_toks_addr)
        var has_signs = self.signs_addr != 0
        var lut_stride = self.ng_h * 64 * 16
        var sc_stride = self.ng_h * 2
        var blk = stack_allocation[128, Float32]()
        var blk_immut = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(blk))

        for flat_g in range(start, end):
            var u_idx = flat_g // self.ng_h
            var g = flat_g - u_idx * self.ng_h
            var tok = Int(uniq_toks.unsafe_load(u_idx))
            var xm = x_f32.unsafe_offset(tok * self.hidden_size)
            var off = g * 128
            var j = 0
            if has_signs:
                var signs_in = Pointer[Int8, ImmutAnyOrigin](unsafe_from_address=self.signs_addr)
                while j < 128:
                    var xv = xm.unsafe_load[width=8](off + j)
                    var sg = signs_in.unsafe_load[width=8](off + j).cast[DType.float32]()
                    blk.unsafe_store[width=8](j, xv * sg)
                    j += 8
            else:
                while j < 128:
                    blk.unsafe_store[width=8](j, xm.unsafe_load[width=8](off + j))
                    j += 8
            _fwht128_inplace(blk)
            _prep_group_dispatch[1](
                self.fmt,
                blk_immut,
                Pointer[Int8, MutAnyOrigin](unsafe_from_address=self.in_lut_addr + u_idx * lut_stride),
                Pointer[Float32, MutAnyOrigin](unsafe_from_address=self.in_inv_addr + u_idx * sc_stride * 4),
                Pointer[Float32, MutAnyOrigin](unsafe_from_address=self.in_bias_addr + u_idx * sc_stride * 4),
                g,
                0,
            )


@fieldwise_init
struct _HrqMoeGateUpTask(ParallelRangeTask):
    var fmt: Int32
    var cold_expert_ids_addr: Int
    var job_tok_slot_addr: Int
    var gate_up_ptrs_addr: Int
    var gate_up_sc_addr: Int
    var in_lut_addr: Int
    var in_inv_addr: Int
    var in_bias_addr: Int
    var gu_buf_addr: Int
    var out_n: Int
    var ng_h: Int
    var n_tiles: Int

    def run(self, start: Int, end: Int):
        var exp_ids = Pointer[Int32, ImmutAnyOrigin](unsafe_from_address=self.cold_expert_ids_addr)
        var tok_slots = Pointer[Int32, ImmutAnyOrigin](unsafe_from_address=self.job_tok_slot_addr)
        var w_ptrs = Pointer[Int, ImmutAnyOrigin](unsafe_from_address=self.gate_up_ptrs_addr)
        var s_ptrs = Pointer[Int, ImmutAnyOrigin](unsafe_from_address=self.gate_up_sc_addr)
        var lut_stride = self.ng_h * 64 * 16
        var sc_stride = self.ng_h * 2 * 4
        var out_stride = self.out_n * 4

        var cur = start
        while cur < end:
            var job_idx = cur // self.n_tiles
            var t0 = cur - job_idx * self.n_tiles
            var job_end = (job_idx + 1) * self.n_tiles
            var seg_end = end if end < job_end else job_end
            var t1 = t0 + (seg_end - cur)

            var eid = Int(exp_ids.unsafe_load(job_idx))
            var u_idx = Int(tok_slots.unsafe_load(job_idx))
            var task = _HrqGemvTask[1](
                self.fmt,
                w_ptrs.unsafe_load(eid),
                s_ptrs.unsafe_load(eid),
                self.in_lut_addr + u_idx * lut_stride,
                self.in_inv_addr + u_idx * sc_stride,
                self.in_bias_addr + u_idx * sc_stride,
                self.gu_buf_addr + job_idx * out_stride,
                self.out_n,
                self.ng_h,
            )
            task.run(t0, t1)
            cur = seg_end


comptime HRQ_ACT_SILU: Int32 = 0
comptime HRQ_ACT_GELU: Int32 = 1
comptime HRQ_ACT_SITU: Int32 = 2
comptime HRQ_ACT_SITU_TANH: Int32 = 3
comptime HRQ_SITU_GATE_CAP = Float32(4.0)
comptime HRQ_SITU_UP_CAP = Float32(25.0)


@always_inline
def _tanh_8(x: SIMD[DType.float32, 8]) -> SIMD[DType.float32, 8]:
    comptime ONE = SIMD[DType.float32, 8](1.0)
    comptime ZERO = SIMD[DType.float32, 8](0.0)
    comptime NEG2 = SIMD[DType.float32, 8](-2.0)
    var ax = abs(x)
    var e = exp(NEG2 * ax)
    var th_abs = (ONE - e) / (ONE + e)
    return x.lt(ZERO).select(-th_abs, th_abs)


@always_inline
def _gelu_tanh_8(x: SIMD[DType.float32, 8]) -> SIMD[DType.float32, 8]:
    comptime SQRT_2_OVER_PI = SIMD[DType.float32, 8](0.7978845608028654)
    comptime COEFF = SIMD[DType.float32, 8](0.044715)
    comptime HALF = SIMD[DType.float32, 8](0.5)
    comptime ONE = SIMD[DType.float32, 8](1.0)
    var z = SQRT_2_OVER_PI * (x + COEFF * x * x * x)
    return HALF * x * (ONE + _tanh_8(z))


@fieldwise_init
struct _HrqMoeActPrepTask(ParallelRangeTask):
    var fmt: Int32
    var gu_buf_addr: Int
    var down_signs_addr: Int
    var dn_lut_addr: Int
    var dn_inv_addr: Int
    var dn_bias_addr: Int
    var inter_size: Int
    var ng_i: Int
    var act_kind: Int32
    var gate_cap: Float32
    var up_cap: Float32

    def run(self, start: Int, end: Int):
        var gu_base = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=self.gu_buf_addr)
        var has_signs = self.down_signs_addr != 0
        var lut_stride = self.ng_i * 64 * 16
        var sc_stride = self.ng_i * 2 * 4
        var gu_stride = 2 * self.inter_size
        var v_one = SIMD[DType.float32, 8](1.0)
        var v_gcap = SIMD[DType.float32, 8](self.gate_cap)
        var v_ucap = SIMD[DType.float32, 8](self.up_cap)
        var v_inv_gcap = SIMD[DType.float32, 8](Float32(1.0) / self.gate_cap)
        var v_inv_ucap = SIMD[DType.float32, 8](Float32(1.0) / self.up_cap)
        var blk = stack_allocation[128, Float32]()
        var blk_immut = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(blk))

        for flat_g in range(start, end):
            var job_idx = flat_g // self.ng_i
            var g = flat_g - job_idx * self.ng_i
            var g_row = gu_base.unsafe_offset(job_idx * gu_stride)
            var u_row = gu_base.unsafe_offset(job_idx * gu_stride + self.inter_size)
            var off = g * 128
            var j = 0
            if self.act_kind == HRQ_ACT_SILU:
                if has_signs:
                    var signs_in = Pointer[Int8, ImmutAnyOrigin](unsafe_from_address=self.down_signs_addr)
                    while j < 128:
                        var gv = g_row.unsafe_load[width=8](off + j)
                        var uv = u_row.unsafe_load[width=8](off + j)
                        var sg = signs_in.unsafe_load[width=8](off + j).cast[DType.float32]()
                        var sig = v_one / (v_one + exp(-gv))
                        blk.unsafe_store[width=8](j, gv * sig * uv * sg)
                        j += 8
                else:
                    while j < 128:
                        var gv = g_row.unsafe_load[width=8](off + j)
                        var uv = u_row.unsafe_load[width=8](off + j)
                        var sig = v_one / (v_one + exp(-gv))
                        blk.unsafe_store[width=8](j, gv * sig * uv)
                        j += 8
            elif self.act_kind == HRQ_ACT_GELU:
                if has_signs:
                    var signs_in = Pointer[Int8, ImmutAnyOrigin](unsafe_from_address=self.down_signs_addr)
                    while j < 128:
                        var gv = g_row.unsafe_load[width=8](off + j)
                        var uv = u_row.unsafe_load[width=8](off + j)
                        var sg = signs_in.unsafe_load[width=8](off + j).cast[DType.float32]()
                        blk.unsafe_store[width=8](j, _gelu_tanh_8(gv) * uv * sg)
                        j += 8
                else:
                    while j < 128:
                        var gv = g_row.unsafe_load[width=8](off + j)
                        var uv = u_row.unsafe_load[width=8](off + j)
                        blk.unsafe_store[width=8](j, _gelu_tanh_8(gv) * uv)
                        j += 8
            elif self.act_kind == HRQ_ACT_SITU:
                if has_signs:
                    var signs_in = Pointer[Int8, ImmutAnyOrigin](unsafe_from_address=self.down_signs_addr)
                    while j < 128:
                        var gv = g_row.unsafe_load[width=8](off + j).clamp(-v_gcap, v_gcap)
                        var uv = u_row.unsafe_load[width=8](off + j).clamp(-v_ucap, v_ucap)
                        var sg = signs_in.unsafe_load[width=8](off + j).cast[DType.float32]()
                        var sig = v_one / (v_one + exp(-gv))
                        blk.unsafe_store[width=8](j, gv * sig * uv * sg)
                        j += 8
                else:
                    while j < 128:
                        var gv = g_row.unsafe_load[width=8](off + j).clamp(-v_gcap, v_gcap)
                        var uv = u_row.unsafe_load[width=8](off + j).clamp(-v_ucap, v_ucap)
                        var sig = v_one / (v_one + exp(-gv))
                        blk.unsafe_store[width=8](j, gv * sig * uv)
                        j += 8
            else:
                if has_signs:
                    var signs_in = Pointer[Int8, ImmutAnyOrigin](unsafe_from_address=self.down_signs_addr)
                    while j < 128:
                        var gv = v_gcap * _tanh_8(g_row.unsafe_load[width=8](off + j) * v_inv_gcap)
                        var uv = v_ucap * _tanh_8(u_row.unsafe_load[width=8](off + j) * v_inv_ucap)
                        var sg = signs_in.unsafe_load[width=8](off + j).cast[DType.float32]()
                        var sig = v_one / (v_one + exp(-gv))
                        blk.unsafe_store[width=8](j, gv * sig * uv * sg)
                        j += 8
                else:
                    while j < 128:
                        var gv = v_gcap * _tanh_8(g_row.unsafe_load[width=8](off + j) * v_inv_gcap)
                        var uv = v_ucap * _tanh_8(u_row.unsafe_load[width=8](off + j) * v_inv_ucap)
                        var sig = v_one / (v_one + exp(-gv))
                        blk.unsafe_store[width=8](j, gv * sig * uv)
                        j += 8
            _fwht128_inplace(blk)
            _prep_group_dispatch[1](
                self.fmt,
                blk_immut,
                Pointer[Int8, MutAnyOrigin](unsafe_from_address=self.dn_lut_addr + job_idx * lut_stride),
                Pointer[Float32, MutAnyOrigin](unsafe_from_address=self.dn_inv_addr + job_idx * sc_stride),
                Pointer[Float32, MutAnyOrigin](unsafe_from_address=self.dn_bias_addr + job_idx * sc_stride),
                g,
                0,
            )


@fieldwise_init
struct _HrqMoeDownTask(ParallelRangeTask):
    var fmt: Int32
    var cold_expert_ids_addr: Int
    var down_ptrs_addr: Int
    var down_sc_addr: Int
    var dn_lut_addr: Int
    var dn_inv_addr: Int
    var dn_bias_addr: Int
    var job_out_addr: Int
    var hidden_size: Int
    var ng_i: Int
    var n_tiles: Int

    def run(self, start: Int, end: Int):
        var exp_ids = Pointer[Int32, ImmutAnyOrigin](unsafe_from_address=self.cold_expert_ids_addr)
        var w_ptrs = Pointer[Int, ImmutAnyOrigin](unsafe_from_address=self.down_ptrs_addr)
        var s_ptrs = Pointer[Int, ImmutAnyOrigin](unsafe_from_address=self.down_sc_addr)
        var lut_stride = self.ng_i * 64 * 16
        var sc_stride = self.ng_i * 2 * 4
        var out_stride = self.hidden_size * 4

        var cur = start
        while cur < end:
            var job_idx = cur // self.n_tiles
            var t0 = cur - job_idx * self.n_tiles
            var job_end = (job_idx + 1) * self.n_tiles
            var seg_end = end if end < job_end else job_end
            var t1 = t0 + (seg_end - cur)

            var eid = Int(exp_ids.unsafe_load(job_idx))
            var task = _HrqGemvTask[1](
                self.fmt,
                w_ptrs.unsafe_load(eid),
                s_ptrs.unsafe_load(eid),
                self.dn_lut_addr + job_idx * lut_stride,
                self.dn_inv_addr + job_idx * sc_stride,
                self.dn_bias_addr + job_idx * sc_stride,
                self.job_out_addr + job_idx * out_stride,
                self.hidden_size,
                self.ng_i,
            )
            task.run(t0, t1)
            cur = seg_end


@always_inline
def _hrq_moe_cold_experts_validate(
    x_f32: Pointer[Float32, ImmutAnyOrigin],
    cold_tok_ids: Pointer[Int32, ImmutAnyOrigin],
    cold_expert_ids: Pointer[Int32, ImmutAnyOrigin],
    cold_weights: Pointer[Float32, ImmutAnyOrigin],
    n_jobs: Int,
    gate_up_ptrs: Pointer[Int, ImmutAnyOrigin],
    gate_up_sc: Pointer[Int, ImmutAnyOrigin],
    down_ptrs: Pointer[Int, ImmutAnyOrigin],
    down_sc: Pointer[Int, ImmutAnyOrigin],
    hrq_fmt: Int32,
    h: Int,
    inter: Int,
    act_kind: Int32,
    out_f32: Pointer[Float32, MutAnyOrigin],
) -> Int32:
    if n_jobs < 0 or h <= 0 or inter <= 0 or (h & 127) != 0 or (inter & 127) != 0:
        return Int32(-1)
    if (
        Int(x_f32) == 0
        or Int(cold_tok_ids) == 0
        or Int(cold_expert_ids) == 0
        or Int(cold_weights) == 0
        or Int(gate_up_ptrs) == 0
        or Int(gate_up_sc) == 0
        or Int(down_ptrs) == 0
        or Int(down_sc) == 0
        or Int(out_f32) == 0
    ):
        return Int32(-2)
    if _hrq_group_bytes(hrq_fmt) < 0:
        return Int32(-3)
    if act_kind < HRQ_ACT_SILU or act_kind > HRQ_ACT_SITU_TANH:
        return Int32(-4)

    for j in range(n_jobs):
        var tok = Int(cold_tok_ids.unsafe_load(j))
        var eid = Int(cold_expert_ids.unsafe_load(j))
        if tok < 0 or eid < 0:
            return Int32(-1)
        if (
            gate_up_ptrs.unsafe_load(eid) == 0
            or gate_up_sc.unsafe_load(eid) == 0
            or down_ptrs.unsafe_load(eid) == 0
            or down_sc.unsafe_load(eid) == 0
        ):
            return Int32(-2)
    return Int32(0)


def _hrq_moe_cold_experts_exec(
    ws: Pointer[_HrqMoeWorkspace, MutAnyOrigin],
    eff_pool: Int,
    eff_t: Int,
    x_f32: Pointer[Float32, ImmutAnyOrigin],
    cold_tok_ids: Pointer[Int32, ImmutAnyOrigin],
    cold_expert_ids: Pointer[Int32, ImmutAnyOrigin],
    cold_weights: Pointer[Float32, ImmutAnyOrigin],
    n_jobs: Int,
    gate_up_ptrs: Pointer[Int, ImmutAnyOrigin],
    gate_up_sc: Pointer[Int, ImmutAnyOrigin],
    down_ptrs: Pointer[Int, ImmutAnyOrigin],
    down_sc: Pointer[Int, ImmutAnyOrigin],
    signs_in_addr: Int,
    down_signs_addr: Int,
    hrq_fmt: Int32,
    h: Int,
    inter: Int,
    act_kind: Int32,
    gate_cap: Float32,
    up_cap: Float32,
    out_f32: Pointer[Float32, MutAnyOrigin],
) -> Int32:
    var meta_ptr = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(ws[].meta_i32_alloc.unsafe_ptr()))
    var unique_toks = meta_ptr
    var job_tok_slot = meta_ptr.unsafe_offset(n_jobs)
    var sort_order = meta_ptr.unsafe_offset(2 * n_jobs)

    # Deduplicate token indices so each token's input FWHT/ActLUT is computed once.
    var n_unique_toks = 0
    for j in range(n_jobs):
        var tok = cold_tok_ids.unsafe_load(j)
        var found = -1
        for u in range(n_unique_toks):
            if unique_toks.unsafe_load(u) == tok:
                found = u
                break
        if found < 0:
            found = n_unique_toks
            unique_toks.unsafe_store(n_unique_toks, tok)
            n_unique_toks += 1
        job_tok_slot.unsafe_store(j, Int32(found))
        sort_order.unsafe_store(j, Int32(j))

    # Stable ascending sort by logical cold_expert_ids for PSR deterministic accumulation.
    for i in range(1, n_jobs):
        var key_j = sort_order.unsafe_load(i)
        var key_eid = cold_expert_ids.unsafe_load(Int(key_j))
        var k = i - 1
        while k >= 0 and cold_expert_ids.unsafe_load(Int(sort_order.unsafe_load(k))) > key_eid:
            sort_order.unsafe_store(k + 1, sort_order.unsafe_load(k))
            k -= 1
        sort_order.unsafe_store(k + 1, key_j)

    var ng_h = h >> 7
    var ng_i = inter >> 7
    var gu_out_n = 2 * inter
    var n_gu_tiles = ((gu_out_n + 15) >> 4) if hrq_fmt == HRQ_VSHUF_4B else ((gu_out_n + 127) >> 7)
    var n_dn_tiles = ((h + 15) >> 4) if hrq_fmt == HRQ_VSHUF_4B else ((h + 127) >> 7)

    var in_lut_addr = Int(ws[].in_lut_alloc.unsafe_ptr())
    var in_inv_addr = Int(ws[].in_inv_alloc.unsafe_ptr())
    var in_bias_addr = Int(ws[].in_bias_alloc.unsafe_ptr())
    var gu_buf_addr = Int(ws[].gu_buf_alloc.unsafe_ptr())
    var dn_lut_addr = Int(ws[].dn_lut_alloc.unsafe_ptr())
    var dn_inv_addr = Int(ws[].dn_inv_alloc.unsafe_ptr())
    var dn_bias_addr = Int(ws[].dn_bias_alloc.unsafe_ptr())
    var job_out_addr = Int(ws[].job_out_alloc.unsafe_ptr())

    var prep_task = _HrqMoeInputPrepTask(
        hrq_fmt,
        Int(x_f32),
        signs_in_addr,
        Int(unique_toks),
        in_lut_addr,
        in_inv_addr,
        in_bias_addr,
        h,
        ng_h,
    )
    var total_in_groups = n_unique_toks * ng_h
    if eff_pool != 0 and eff_t > 1 and total_in_groups >= 4:
        var pool = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=eff_pool)
        pool[].parallel_for_steal(total_in_groups, 2, prep_task, max_threads=eff_t, min_items=4)
    else:
        prep_task.run(0, total_in_groups)

    var gu_task = _HrqMoeGateUpTask(
        hrq_fmt,
        Int(cold_expert_ids),
        Int(job_tok_slot),
        Int(gate_up_ptrs),
        Int(gate_up_sc),
        in_lut_addr,
        in_inv_addr,
        in_bias_addr,
        gu_buf_addr,
        gu_out_n,
        ng_h,
        n_gu_tiles,
    )
    var total_gu_tiles = n_jobs * n_gu_tiles
    if eff_pool != 0 and eff_t > 1 and total_gu_tiles >= 2:
        var gu_chunk = 2 if (hrq_fmt == HRQ_VSHUF_4B and total_gu_tiles >= eff_t * 8) else 1
        var pool = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=eff_pool)
        pool[].parallel_for_steal(total_gu_tiles, gu_chunk, gu_task, max_threads=eff_t, min_items=2)
    else:
        gu_task.run(0, total_gu_tiles)

    var act_task = _HrqMoeActPrepTask(
        hrq_fmt,
        gu_buf_addr,
        down_signs_addr,
        dn_lut_addr,
        dn_inv_addr,
        dn_bias_addr,
        inter,
        ng_i,
        act_kind,
        gate_cap,
        up_cap,
    )
    var total_act_groups = n_jobs * ng_i
    if eff_pool != 0 and eff_t > 1 and total_act_groups >= 4:
        var pool = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=eff_pool)
        pool[].parallel_for_steal(total_act_groups, 2, act_task, max_threads=eff_t, min_items=4)
    else:
        act_task.run(0, total_act_groups)

    var dn_task = _HrqMoeDownTask(
        hrq_fmt,
        Int(cold_expert_ids),
        Int(down_ptrs),
        Int(down_sc),
        dn_lut_addr,
        dn_inv_addr,
        dn_bias_addr,
        job_out_addr,
        h,
        ng_i,
        n_dn_tiles,
    )
    var total_dn_tiles = n_jobs * n_dn_tiles
    if eff_pool != 0 and eff_t > 1 and total_dn_tiles >= 2:
        var dn_chunk = 2 if (hrq_fmt == HRQ_VSHUF_4B and total_dn_tiles >= eff_t * 8) else 1
        var pool = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=eff_pool)
        pool[].parallel_for_steal(total_dn_tiles, dn_chunk, dn_task, max_threads=eff_t, min_items=2)
    else:
        dn_task.run(0, total_dn_tiles)

    # Accumulate weighted expert outputs in ascending PSR logical expert-ID order.
    var job_out = Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=job_out_addr)
    for k in range(n_jobs):
        var j = Int(sort_order.unsafe_load(k))
        var tok = Int(cold_tok_ids.unsafe_load(j))
        var vw = SIMD[DType.float32, 8](cold_weights.unsafe_load(j))
        var dst = out_f32.unsafe_offset(tok * h)
        var src = job_out.unsafe_offset(j * h)
        var d = 0
        while d + 8 <= h:
            dst.unsafe_store[width=8](d, dst.unsafe_load[width=8](d) + src.unsafe_load[width=8](d) * vw)
            d += 8

    return Int32(0)


def hrq_moe_cold_experts_pool_impl(
    pool_ptr_in: Int,
    x_f32: Pointer[Float32, ImmutAnyOrigin],
    cold_tok_ids: Pointer[Int32, ImmutAnyOrigin],
    cold_expert_ids: Pointer[Int32, ImmutAnyOrigin],
    cold_weights: Pointer[Float32, ImmutAnyOrigin],
    n_cold_jobs: Int32,
    gate_up_ptrs: Pointer[Int, ImmutAnyOrigin],
    gate_up_sc: Pointer[Int, ImmutAnyOrigin],
    down_ptrs: Pointer[Int, ImmutAnyOrigin],
    down_sc: Pointer[Int, ImmutAnyOrigin],
    signs_in_addr: Int,
    down_signs_addr: Int,
    hrq_fmt: Int32,
    hidden_size: Int32,
    inter_size: Int32,
    act_kind: Int32,
    out_f32: Pointer[Float32, MutAnyOrigin],
) -> Int32:
    """Execute batched cold-expert HRQ MoE jobs with tile-stealing and PSR deterministic reduction."""
    var n_jobs = Int(n_cold_jobs)
    if n_jobs == 0:
        return Int32(0)
    var h = Int(hidden_size)
    var inter = Int(inter_size)
    var vrc = _hrq_moe_cold_experts_validate(
        x_f32,
        cold_tok_ids,
        cold_expert_ids,
        cold_weights,
        n_jobs,
        gate_up_ptrs,
        gate_up_sc,
        down_ptrs,
        down_sc,
        hrq_fmt,
        h,
        inter,
        act_kind,
        out_f32,
    )
    if vrc != Int32(0):
        return vrc

    var ws_addr = _get_hrq_moe_workspace(n_jobs, h, inter)
    if ws_addr == 0:
        return Int32(-5)
    var ws = Pointer[_HrqMoeWorkspace, MutAnyOrigin](unsafe_from_address=ws_addr)

    var eff_pool = pool_ptr_in
    var eff_t = 1
    if eff_pool != 0:
        var pool = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=eff_pool)
        eff_t = pool[].num_threads
    else:
        eff_t = default_num_threads()
        eff_pool = hrq_get_pool_ptr(eff_t)

    return _hrq_moe_cold_experts_exec(
        ws,
        eff_pool,
        eff_t,
        x_f32,
        cold_tok_ids,
        cold_expert_ids,
        cold_weights,
        n_jobs,
        gate_up_ptrs,
        gate_up_sc,
        down_ptrs,
        down_sc,
        signs_in_addr,
        down_signs_addr,
        hrq_fmt,
        h,
        inter,
        act_kind,
        HRQ_SITU_GATE_CAP,
        HRQ_SITU_UP_CAP,
        out_f32,
    )


@fieldwise_init
struct _HrqAsyncJobPayload(Copyable, Movable):
    var engine_addr: Int
    var pool_ptr_in: Int
    var x_addr: Int
    var cold_tok_ids_addr: Int
    var cold_expert_ids_addr: Int
    var cold_weights_addr: Int
    var n_cold_jobs: Int32
    var hrq_fmt: Int32
    var gate_up_ptrs_addr: Int
    var gate_up_sc_addr: Int
    var down_ptrs_addr: Int
    var down_sc_addr: Int
    var signs_in_addr: Int
    var down_signs_addr: Int
    var hidden_size: Int32
    var inter_size: Int32
    var act_kind: Int32
    var _pad: Int32
    var out_addr: Int
    var gate_cap: Float32
    var up_cap: Float32


struct _HrqAsyncEngine(Movable):
    """Persistent Zero-GIL async cold-expert executor with isolated workspace and thread pool."""

    var ring: AsyncSpinPool
    var ws: _HrqMoeWorkspace
    var default_threads: Int
    var pool_addr: Int
    var payload_stride: Int
    var payloads_alloc: Allocation[UInt8, alignment=ALIGN_64]

    def __init__(out self):
        self.ring = AsyncSpinPool(num_workers=1, ring_cap=ASYNC_RING_CAP)
        self.ws = _HrqMoeWorkspace(8, 256, 256)
        var nt = default_num_threads()
        self.default_threads = nt
        if nt > 1:
            var addr = external_call["malloc", Int](size_of[CpuThreadPool]())
            if addr != 0:
                var ptr = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=addr)
                ptr.unsafe_write(CpuThreadPool(nt))
            self.pool_addr = addr
        else:
            self.pool_addr = 0
        self.payload_stride = _align64(size_of[_HrqAsyncJobPayload]())
        self.payloads_alloc = alloc(
            Layout[UInt8, alignment=ALIGN_64](count=ASYNC_RING_CAP * self.payload_stride)
        )

    def __deinit__(deinit self):
        self.ring.close()
        if self.pool_addr != 0:
            var ptr = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=self.pool_addr)
            ptr.unsafe_deinit_pointee()
            _ = external_call["free", NoneType](self.pool_addr)
        dealloc(self.payloads_alloc^)

    @always_inline
    def payload_ptr(self, slot_idx: Int) -> Pointer[_HrqAsyncJobPayload, MutAnyOrigin]:
        return Pointer[_HrqAsyncJobPayload, MutAnyOrigin](
            unsafe_from_address=Int(self.payloads_alloc.unsafe_ptr())
            + slot_idx * self.payload_stride
        )


def _init_zero_i64() -> Int64:
    return Int64(0)


comptime _HRQ_ASYNC_ENGINE_SLOT = _Global["mate_hrq_async_engine_slot", _init_zero_i64]()


def _get_hrq_async_engine() -> Int:
    try:
        var slot = _HRQ_ASYNC_ENGINE_SLOT.get_or_create_ptr()
        var slot_atomic = Pointer[Atomic[Int64], MutAnyOrigin](unsafe_from_address=Int(slot))
        var addr = slot_atomic[].load[ordering=Ordering.ACQUIRE]()
        if addr > Int64(0):
            return Int(addr)
        while True:
            var expected = Int64(0)
            if slot_atomic[].compare_exchange(expected, Int64(-1)):
                var new_addr = external_call["malloc", Int](size_of[_HrqAsyncEngine]())
                if new_addr == 0:
                    slot_atomic[].store[ordering=Ordering.RELEASE](Int64(0))
                    return 0
                var ptr = Pointer[_HrqAsyncEngine, MutAnyOrigin](unsafe_from_address=new_addr)
                ptr.unsafe_write(_HrqAsyncEngine())
                slot_atomic[].store[ordering=Ordering.RELEASE](Int64(new_addr))
                return new_addr
            addr = slot_atomic[].load[ordering=Ordering.ACQUIRE]()
            if addr > Int64(0):
                return Int(addr)
            _cpu_pause()
    except:
        return 0


def _hrq_async_job_exec(payload_addr: Int) abi("C") -> Int32:
    var p = Pointer[_HrqAsyncJobPayload, ImmutAnyOrigin](unsafe_from_address=payload_addr)
    var engine = Pointer[_HrqAsyncEngine, MutAnyOrigin](unsafe_from_address=p[].engine_addr)
    var n_jobs = Int(p[].n_cold_jobs)
    var h = Int(p[].hidden_size)
    var inter = Int(p[].inter_size)
    engine[].ws.ensure(n_jobs, h, inter)

    var eff_pool = p[].pool_ptr_in
    var eff_t = 1
    if eff_pool != 0:
        var pool = Pointer[CpuThreadPool, MutAnyOrigin](unsafe_from_address=eff_pool)
        eff_t = pool[].num_threads
    else:
        eff_pool = engine[].pool_addr
        eff_t = engine[].default_threads if eff_pool != 0 else 1

    return _hrq_moe_cold_experts_exec(
        Pointer[_HrqMoeWorkspace, MutAnyOrigin](unsafe_from_address=Int(Pointer(to=engine[].ws))),
        eff_pool,
        eff_t,
        Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=p[].x_addr),
        Pointer[Int32, ImmutAnyOrigin](unsafe_from_address=p[].cold_tok_ids_addr),
        Pointer[Int32, ImmutAnyOrigin](unsafe_from_address=p[].cold_expert_ids_addr),
        Pointer[Float32, ImmutAnyOrigin](unsafe_from_address=p[].cold_weights_addr),
        n_jobs,
        Pointer[Int, ImmutAnyOrigin](unsafe_from_address=p[].gate_up_ptrs_addr),
        Pointer[Int, ImmutAnyOrigin](unsafe_from_address=p[].gate_up_sc_addr),
        Pointer[Int, ImmutAnyOrigin](unsafe_from_address=p[].down_ptrs_addr),
        Pointer[Int, ImmutAnyOrigin](unsafe_from_address=p[].down_sc_addr),
        p[].signs_in_addr,
        p[].down_signs_addr,
        p[].hrq_fmt,
        h,
        inter,
        p[].act_kind,
        p[].gate_cap,
        p[].up_cap,
        Pointer[Float32, MutAnyOrigin](unsafe_from_address=p[].out_addr),
    )


def hrq_moe_submit_async(
    pool_ptr_in: Int,
    x_f32: Pointer[Float32, ImmutAnyOrigin],
    cold_tok_ids: Pointer[Int32, ImmutAnyOrigin],
    cold_expert_ids: Pointer[Int32, ImmutAnyOrigin],
    cold_weights: Pointer[Float32, ImmutAnyOrigin],
    n_cold_jobs: Int32,
    gate_up_ptrs: Pointer[Int, ImmutAnyOrigin],
    gate_up_sc: Pointer[Int, ImmutAnyOrigin],
    down_ptrs: Pointer[Int, ImmutAnyOrigin],
    down_sc: Pointer[Int, ImmutAnyOrigin],
    signs_in_addr: Int,
    down_signs_addr: Int,
    hrq_fmt: Int32,
    hidden_size: Int32,
    inter_size: Int32,
    act_kind: Int32,
    out_f32: Pointer[Float32, MutAnyOrigin],
) -> Int64:
    """Enqueue cold-expert HRQ MoE work onto the lock-free spin-ring and return job_id immediately."""
    var n_jobs = Int(n_cold_jobs)
    if n_jobs == 0:
        return Int64(0)
    var h = Int(hidden_size)
    var inter = Int(inter_size)
    var vrc = _hrq_moe_cold_experts_validate(
        x_f32,
        cold_tok_ids,
        cold_expert_ids,
        cold_weights,
        n_jobs,
        gate_up_ptrs,
        gate_up_sc,
        down_ptrs,
        down_sc,
        hrq_fmt,
        h,
        inter,
        act_kind,
        out_f32,
    )
    if vrc != Int32(0):
        return Int64(vrc)

    var eng_addr = _get_hrq_async_engine()
    if eng_addr == 0:
        return Int64(-5)
    var engine = Pointer[_HrqAsyncEngine, MutAnyOrigin](unsafe_from_address=eng_addr)
    var res = engine[].ring.reserve_slot()
    var job_id = res[0]
    var slot_idx = res[1]
    if job_id <= Int64(0) or slot_idx < 0:
        return Int64(-5)

    var payload = engine[].payload_ptr(slot_idx)
    payload[] = _HrqAsyncJobPayload(
        eng_addr,
        pool_ptr_in,
        Int(x_f32),
        Int(cold_tok_ids),
        Int(cold_expert_ids),
        Int(cold_weights),
        n_cold_jobs,
        hrq_fmt,
        Int(gate_up_ptrs),
        Int(gate_up_sc),
        Int(down_ptrs),
        Int(down_sc),
        signs_in_addr,
        down_signs_addr,
        hidden_size,
        inter_size,
        act_kind,
        Int32(0),
        Int(out_f32),
        HRQ_SITU_GATE_CAP,
        HRQ_SITU_UP_CAP,
    )
    engine[].ring.publish_slot(slot_idx, job_id, _hrq_async_job_exec, Int(payload), pool_ptr_in)
    return job_id


def hrq_moe_wait(job_id: Int64) -> Int32:
    """Spin-wait completion of an async HRQ MoE job submitted via hrq_moe_submit_async."""
    if job_id == Int64(0):
        return Int32(0)
    if job_id < Int64(0):
        return Int32(job_id)
    var eng_addr = _get_hrq_async_engine()
    if eng_addr == 0:
        return Int32(-5)
    var engine = Pointer[_HrqAsyncEngine, MutAnyOrigin](unsafe_from_address=eng_addr)
    return engine[].ring.wait(job_id)


def hrq_moe_poll(job_id: Int64) -> Int32:
    """Non-blocking state query for an async HRQ MoE job (0=IDLE, 1=READY, 2=RUNNING, 3=DONE)."""
    if job_id == Int64(0):
        return Int32(3)
    if job_id < Int64(0):
        return Int32(-1)
    var eng_addr = _get_hrq_async_engine()
    if eng_addr == 0:
        return Int32(-5)
    var engine = Pointer[_HrqAsyncEngine, MutAnyOrigin](unsafe_from_address=eng_addr)
    return engine[].ring.poll(job_id)

