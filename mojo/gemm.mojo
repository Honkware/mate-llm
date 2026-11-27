"""Fused CPTC-TQIR forward and tile-transposed backward GEMM kernels."""
from std.memory import Pointer, stack_allocation
from cptc import cptc_decode_tile_f32, cptc_decode_tile_i8
from cptc_ih4_cpu import ih4_decode_tile_f32
from hadamard import signed_fwht_rows, SUBSPACE_DIM


def _quantize_rows_i8[o_x: Origin, m_q: MutOrigin, m_s: MutOrigin](
    x: Pointer[Float32, o_x],
    q_out: Pointer[Int8, m_q],
    scales_out: Pointer[Float32, m_s],
    rows: Int,
    cols: Int,
):
    comptime V_ZERO = SIMD[DType.float32, 8](0.0)
    comptime V_HALF = SIMD[DType.float32, 8](0.5)
    comptime V_NHALF = SIMD[DType.float32, 8](-0.5)

    for r in range(rows):
        var xr = x.unsafe_offset(r * cols)
        var qr = q_out.unsafe_offset(r * cols)
        var vmax = V_ZERO
        var c = 0
        while c + 8 <= cols:
            vmax = max(vmax, abs(xr.unsafe_load[width=8](c)))
            c += 8
        var amax = vmax.reduce_max()
        while c < cols:
            var v = abs(xr.unsafe_load(c))
            if v > amax:
                amax = v
            c += 1

        var sc = amax / Float32(127.0) if amax > Float32(1e-8) else Float32(1.0)
        scales_out.unsafe_store(r, sc)
        var inv = Float32(1.0) / sc
        var v_inv = SIMD[DType.float32, 8](inv)

        c = 0
        while c + 8 <= cols:
            var val = (xr.unsafe_load[width=8](c) * v_inv).clamp(Float32(-127.0), Float32(127.0))
            var adj = val.ge(V_ZERO).select(V_HALF, V_NHALF)
            qr.unsafe_store[width=8](c, (val + adj).cast[DType.int32]().cast[DType.int8]())
            c += 8
        while c < cols:
            var val = xr.unsafe_load(c) * inv
            if val > Float32(127.0):
                val = Float32(127.0)
            elif val < Float32(-127.0):
                val = Float32(-127.0)
            var rounded = Int(val + Float32(0.5)) if val >= 0 else Int(val - Float32(0.5))
            qr.unsafe_store(c, Int8(rounded))
            c += 1


def trellis_linear_forward_f32[
    o_x: Origin, o_w: Origin, o_ts: Origin, o_lut: Origin, o_sg: Origin, m_y: MutOrigin
](
    x: Pointer[Float32, o_x],
    packed_w: Pointer[UInt8, o_w],
    tile_scales: Pointer[Float32, o_ts],
    lut_f32: Pointer[Float32, o_lut],
    signs_in: Pointer[Int8, o_sg],
    y_out: Pointer[Float32, m_y],
    batch_m: Int,
    out_n: Int,
    in_k: Int,
    bits: Int,
    trellis_depth: Int,
    a0: UInt16,
    a1: UInt16,
    subspace_dim: Int = SUBSPACE_DIM,
):
    """Fused Y = (H_B(X * s_in)) @ W_rot^T without materializing W_rot.

    Weights are stored as subspace-aligned (256/B) x B tiles (2x128 for B=128,
    4x64 for B=64), keeping 256 weights per CPTC tile with zero 64-dim padding waste.
    """
    var x_rot_buf = List[Float32](length=batch_m * in_k, fill=Float32(0.0))
    var x_rot = x_rot_buf.unsafe_ptr()
    signed_fwht_rows(x, signs_in, x_rot, batch_m, in_k, subspace_dim, False)

    var total_y = batch_m * out_n
    var zi = 0
    while zi + 8 <= total_y:
        y_out.unsafe_store[width=8](zi, SIMD[DType.float32, 8](0.0))
        zi += 8
    while zi < total_y:
        y_out.unsafe_store(zi, Float32(0.0))
        zi += 1

    var tile_rows = 256 // subspace_dim
    var n_groups = in_k // subspace_dim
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
            cptc_decode_tile_f32(
                packed_w.unsafe_offset(tile_idx * bytes_per_tile),
                lut_f32,
                tile_buf,
                256,
                bits,
                trellis_depth,
                a0,
                a1,
                scale,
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


def trellis_linear_forward_i8[
    o_x: Origin, o_w: Origin, o_ts: Origin, o_lut: Origin, o_sg: Origin, m_y: MutOrigin
](
    x: Pointer[Float32, o_x],
    packed_w: Pointer[UInt8, o_w],
    tile_scales: Pointer[Float32, o_ts],
    lut_i8: Pointer[Int8, o_lut],
    lut_i8_scale: Float32,
    signs_in: Pointer[Int8, o_sg],
    y_out: Pointer[Float32, m_y],
    batch_m: Int,
    out_n: Int,
    in_k: Int,
    bits: Int,
    trellis_depth: Int,
    a0: UInt16,
    a1: UInt16,
    subspace_dim: Int = SUBSPACE_DIM,
):
    """TQIR integer datapath: decode directly to int8 and accumulate int32 dot products."""
    var x_rot_buf = List[Float32](length=batch_m * in_k, fill=Float32(0.0))
    var x_rot = x_rot_buf.unsafe_ptr()
    signed_fwht_rows(x, signs_in, x_rot, batch_m, in_k, subspace_dim, False)

    var x_q_buf = List[Int8](length=batch_m * in_k, fill=Int8(0))
    var x_scales_buf = List[Float32](length=batch_m, fill=Float32(1.0))
    var x_q = x_q_buf.unsafe_ptr()
    var x_scales = x_scales_buf.unsafe_ptr()
    _quantize_rows_i8(x_rot, x_q, x_scales, batch_m, in_k)

    var total_y = batch_m * out_n
    var zi = 0
    while zi + 8 <= total_y:
        y_out.unsafe_store[width=8](zi, SIMD[DType.float32, 8](0.0))
        zi += 8
    while zi < total_y:
        y_out.unsafe_store(zi, Float32(0.0))
        zi += 1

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
            cptc_decode_tile_i8(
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

            if tile_rows == 2 and valid_rows == 2:
                var w0 = tile_i8
                var w1 = tile_i8.unsafe_offset(subspace_dim)
                for m in range(batch_m):
                    var xm = x_q.unsafe_offset(m * in_k + col_off)
                    var acc0_a = SIMD[DType.int32, 8](0)
                    var acc0_b = SIMD[DType.int32, 8](0)
                    var acc1_a = SIMD[DType.int32, 8](0)
                    var acc1_b = SIMD[DType.int32, 8](0)
                    var c = 0
                    while c < subspace_dim:
                        var xv = xm.unsafe_load[width=16](c).cast[DType.int16]()
                        var p0 = xv * w0.unsafe_load[width=16](c).cast[DType.int16]()
                        var p1 = xv * w1.unsafe_load[width=16](c).cast[DType.int16]()
                        acc0_a += p0.slice[8, offset=0]().cast[DType.int32]()
                        acc0_b += p0.slice[8, offset=8]().cast[DType.int32]()
                        acc1_a += p1.slice[8, offset=0]().cast[DType.int32]()
                        acc1_b += p1.slice[8, offset=8]().cast[DType.int32]()
                        c += 16
                    var comb_scale = w_scale * x_scales.unsafe_load(m)
                    var base_y = m * out_n
                    y_out.unsafe_store(
                        base_y + row_base,
                        y_out.unsafe_load(base_y + row_base)
                        + Float32((acc0_a + acc0_b).reduce_add()) * comb_scale,
                    )
                    y_out.unsafe_store(
                        base_y + row_base + 1,
                        y_out.unsafe_load(base_y + row_base + 1)
                        + Float32((acc1_a + acc1_b).reduce_add()) * comb_scale,
                    )
            else:
                for m in range(batch_m):
                    var xm = x_q.unsafe_offset(m * in_k + col_off)
                    var comb_scale = w_scale * x_scales.unsafe_load(m)
                    var base_y = m * out_n
                    for rr in range(valid_rows):
                        var wr = tile_i8.unsafe_offset(rr * subspace_dim)
                        var acc_a = SIMD[DType.int32, 8](0)
                        var acc_b = SIMD[DType.int32, 8](0)
                        var c = 0
                        while c < subspace_dim:
                            var xv = xm.unsafe_load[width=16](c).cast[DType.int16]()
                            var pr = xv * wr.unsafe_load[width=16](c).cast[DType.int16]()
                            acc_a += pr.slice[8, offset=0]().cast[DType.int32]()
                            acc_b += pr.slice[8, offset=8]().cast[DType.int32]()
                            c += 16
                        y_out.unsafe_store(
                            base_y + row_base + rr,
                            y_out.unsafe_load(base_y + row_base + rr)
                            + Float32((acc_a + acc_b).reduce_add()) * comb_scale,
                        )


def trellis_linear_backward_dx[
    o_dy: Origin, o_w: Origin, o_ts: Origin, o_lut: Origin, o_sg: Origin, m_dx: MutOrigin
](
    dy: Pointer[Float32, o_dy],
    packed_w: Pointer[UInt8, o_w],
    tile_scales: Pointer[Float32, o_ts],
    lut_f32: Pointer[Float32, o_lut],
    signs_in: Pointer[Int8, o_sg],
    dx_out: Pointer[Float32, m_dx],
    batch_m: Int,
    out_n: Int,
    in_k: Int,
    bits: Int,
    trellis_depth: Int,
    a0: UInt16,
    a1: UInt16,
    subspace_dim: Int = SUBSPACE_DIM,
):
    """Fused Trellis-QLoRA input gradient dX = s_in * H_B(dY @ W_rot) with zero HBM materialization."""
    var dx_rot_buf = List[Float32](length=batch_m * in_k, fill=Float32(0.0))
    var dx_rot = dx_rot_buf.unsafe_ptr()

    var tile_rows = 256 // subspace_dim
    var n_groups = in_k // subspace_dim
    var n_blocks = (out_n + tile_rows - 1) // tile_rows
    var bytes_per_tile = (256 * bits) >> 3
    var tile_buf = stack_allocation[256, Float32]()
    var inv_sc = lut_f32.unsafe_load(0)

    for p in range(n_blocks):
        var row_base = p * tile_rows
        var valid_rows = out_n - row_base
        if valid_rows > tile_rows:
            valid_rows = tile_rows

        for g in range(n_groups):
            var tile_idx = p * n_groups + g
            var scale = tile_scales.unsafe_load(tile_idx)
            if inv_sc > Float32(0.0):
                ih4_decode_tile_f32(
                    packed_w.unsafe_offset(tile_idx * bytes_per_tile),
                    tile_buf,
                    256,
                    bits,
                    trellis_depth,
                    a0,
                    a1,
                    scale,
                    inv_sc,
                )
            else:
                cptc_decode_tile_f32(
                    packed_w.unsafe_offset(tile_idx * bytes_per_tile),
                    lut_f32,
                    tile_buf,
                    256,
                    bits,
                    trellis_depth,
                    a0,
                    a1,
                    scale,
                )
            var col_off = g * subspace_dim

            if tile_rows == 2 and valid_rows == 2:
                var w0 = tile_buf
                var w1 = tile_buf.unsafe_offset(subspace_dim)
                for m in range(batch_m):
                    var g0 = SIMD[DType.float32, 8](dy.unsafe_load(m * out_n + row_base))
                    var g1 = SIMD[DType.float32, 8](dy.unsafe_load(m * out_n + row_base + 1))
                    var dst = dx_rot.unsafe_offset(m * in_k + col_off)
                    var c = 0
                    while c < subspace_dim:
                        var cur_a = dst.unsafe_load[width=8](c)
                        var cur_b = dst.unsafe_load[width=8](c + 8)
                        cur_a += g0 * w0.unsafe_load[width=8](c) + g1 * w1.unsafe_load[width=8](c)
                        cur_b += g0 * w0.unsafe_load[width=8](c + 8) + g1 * w1.unsafe_load[width=8](c + 8)
                        dst.unsafe_store[width=8](c, cur_a)
                        dst.unsafe_store[width=8](c + 8, cur_b)
                        c += 16
            else:
                for m in range(batch_m):
                    var dst = dx_rot.unsafe_offset(m * in_k + col_off)
                    for rr in range(valid_rows):
                        var gr = SIMD[DType.float32, 8](dy.unsafe_load(m * out_n + row_base + rr))
                        var wr = tile_buf.unsafe_offset(rr * subspace_dim)
                        var c = 0
                        while c < subspace_dim:
                            var cur_a = dst.unsafe_load[width=8](c) + gr * wr.unsafe_load[width=8](c)
                            var cur_b = dst.unsafe_load[width=8](c + 8) + gr * wr.unsafe_load[width=8](c + 8)
                            dst.unsafe_store[width=8](c, cur_a)
                            dst.unsafe_store[width=8](c + 8, cur_b)
                            c += 16

    signed_fwht_rows(dx_rot, signs_in, dx_out, batch_m, in_k, subspace_dim, True)
