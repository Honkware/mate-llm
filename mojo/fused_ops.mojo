"""Fused Unsloth-class Transformer kernels (RMSNorm, RoPE, SwiGLU, chunked Cross-Entropy)."""
from std.memory import Pointer
from std.math import sqrt, exp, log, sin, cos


def rmsnorm_forward[o_x: Origin, o_w: Origin, m_y: MutOrigin, m_r: MutOrigin](
    x: Pointer[Float32, o_x],
    weight: Pointer[Float32, o_w],
    out_y: Pointer[Float32, m_y],
    rstd_out: Pointer[Float32, m_r],
    rows: Int,
    cols: Int,
    eps: Float32,
):
    var inv_cols = Float32(1.0) / Float32(cols)
    for r in range(rows):
        var xr = x.unsafe_offset(r * cols)
        var yr = out_y.unsafe_offset(r * cols)
        var acc = SIMD[DType.float32, 8](0.0)
        var c = 0
        while c + 8 <= cols:
            var v = xr.unsafe_load[width=8](c)
            acc += v * v
            c += 8
        var ss = acc.reduce_add()
        while c < cols:
            var v = xr.unsafe_load(c)
            ss += v * v
            c += 1
        var rstd = Float32(1.0) / sqrt(ss * inv_cols + eps)
        rstd_out.unsafe_store(r, rstd)

        var vr = SIMD[DType.float32, 8](rstd)
        c = 0
        while c + 8 <= cols:
            var v = xr.unsafe_load[width=8](c)
            var w = weight.unsafe_load[width=8](c)
            yr.unsafe_store[width=8](c, v * vr * w)
            c += 8
        while c < cols:
            yr.unsafe_store(c, xr.unsafe_load(c) * rstd * weight.unsafe_load(c))
            c += 1


def rmsnorm_backward[
    o_dy: Origin, o_x: Origin, o_w: Origin, o_r: Origin, m_dx: MutOrigin, m_dw: MutOrigin
](
    dy: Pointer[Float32, o_dy],
    x: Pointer[Float32, o_x],
    weight: Pointer[Float32, o_w],
    rstd: Pointer[Float32, o_r],
    dx_out: Pointer[Float32, m_dx],
    dw_out: Pointer[Float32, m_dw],
    rows: Int,
    cols: Int,
):
    for c in range(cols):
        dw_out.unsafe_store(c, Float32(0.0))

    var inv_cols = Float32(1.0) / Float32(cols)
    for r in range(rows):
        var xr = x.unsafe_offset(r * cols)
        var dyr = dy.unsafe_offset(r * cols)
        var dxr = dx_out.unsafe_offset(r * cols)
        var rs = rstd.unsafe_load(r)

        var dot = Float32(0.0)
        for c in range(cols):
            var g = dyr.unsafe_load(c)
            var xv = xr.unsafe_load(c)
            var wv = weight.unsafe_load(c)
            dot += g * wv * xv
            dw_out.unsafe_store(c, dw_out.unsafe_load(c) + g * xv * rs)

        var coeff = dot * rs * rs * inv_cols
        var vrs = SIMD[DType.float32, 8](rs)
        var vc = SIMD[DType.float32, 8](coeff)
        var c = 0
        while c + 8 <= cols:
            var g = dyr.unsafe_load[width=8](c)
            var xv = xr.unsafe_load[width=8](c)
            var wv = weight.unsafe_load[width=8](c)
            dxr.unsafe_store[width=8](c, (g * wv - xv * vc) * vrs)
            c += 8
        while c < cols:
            var g = dyr.unsafe_load(c)
            var xv = xr.unsafe_load(c)
            var wv = weight.unsafe_load(c)
            dxr.unsafe_store(c, (g * wv - xv * coeff) * rs)
            c += 1


def rope_apply[m_x: MutOrigin, o_p: Origin](
    x: Pointer[Float32, m_x],
    positions: Pointer[Int32, o_p],
    batch: Int,
    seq_len: Int,
    n_heads: Int,
    head_dim: Int,
    theta: Float32,
    inverse: Bool,
):
    """In-place half-rotated RoPE (Llama/Qwen/SmolLM layout). Inverse negates sin."""
    var half = head_dim // 2
    var inv_dim = Float32(1.0) / Float32(head_dim)
    var inv_freqs = List[Float32](length=half, fill=Float32(0.0))
    for i in range(half):
        var exponent = Float32(-2 * i) * inv_dim
        inv_freqs[i] = exp(exponent * log(theta))

    var sign = Float32(-1.0) if inverse else Float32(1.0)
    for b in range(batch):
        for s in range(seq_len):
            var pos = Float32(positions.unsafe_load(s))
            for h in range(n_heads):
                var base = ((b * seq_len + s) * n_heads + h) * head_dim
                for i in range(half):
                    var angle = pos * inv_freqs[i]
                    var c = cos(angle)
                    var sn = sin(angle) * sign
                    var x0 = x.unsafe_load(base + i)
                    var x1 = x.unsafe_load(base + i + half)
                    x.unsafe_store(base + i, x0 * c - x1 * sn)
                    x.unsafe_store(base + i + half, x0 * sn + x1 * c)


def swiglu_forward[o_g: Origin, o_u: Origin, m_y: MutOrigin](
    gate: Pointer[Float32, o_g],
    up: Pointer[Float32, o_u],
    out_y: Pointer[Float32, m_y],
    n: Int,
):
    for i in range(n):
        var g = gate.unsafe_load(i)
        var u = up.unsafe_load(i)
        var sig = Float32(1.0) / (Float32(1.0) + exp(-g))
        out_y.unsafe_store(i, g * sig * u)


def swiglu_backward[o_dy: Origin, o_g: Origin, o_u: Origin, m_dg: MutOrigin, m_du: MutOrigin](
    dy: Pointer[Float32, o_dy],
    gate: Pointer[Float32, o_g],
    up: Pointer[Float32, o_u],
    dgate_out: Pointer[Float32, m_dg],
    dup_out: Pointer[Float32, m_du],
    n: Int,
):
    for i in range(n):
        var d = dy.unsafe_load(i)
        var g = gate.unsafe_load(i)
        var u = up.unsafe_load(i)
        var sig = Float32(1.0) / (Float32(1.0) + exp(-g))
        var silu = g * sig
        var dsilu = sig * (Float32(1.0) + g * (Float32(1.0) - sig))
        dup_out.unsafe_store(i, d * silu)
        dgate_out.unsafe_store(i, d * u * dsilu)


def chunked_cross_entropy_fwd_bwd[
    o_h: Origin, o_w: Origin, o_t: Origin, m_dh: MutOrigin, m_dw: MutOrigin, m_l: MutOrigin
](
    hidden: Pointer[Float32, o_h],
    lm_head_w: Pointer[Float32, o_w],
    targets: Pointer[Int64, o_t],
    d_hidden_out: Pointer[Float32, m_dh],
    d_weight_out: Pointer[Float32, m_dw],
    loss_out: Pointer[Float32, m_l],
    n_tokens: Int,
    hidden_dim: Int,
    vocab_size: Int,
    chunk_size: Int,
    ignore_index: Int64,
    compute_grad: Bool,
):
    """Fused chunked linear + cross-entropy avoiding full [n_tokens, vocab_size] logits."""
    if compute_grad:
        for i in range(n_tokens * hidden_dim):
            d_hidden_out.unsafe_store(i, Float32(0.0))
        for i in range(vocab_size * hidden_dim):
            d_weight_out.unsafe_store(i, Float32(0.0))

    var valid_count = 0
    for t in range(n_tokens):
        var tgt = targets.unsafe_load(t)
        if tgt != ignore_index and tgt >= 0 and tgt < Int64(vocab_size):
            valid_count += 1
    if valid_count == 0:
        loss_out.unsafe_store(0, Float32(0.0))
        return

    var inv_valid = Float32(1.0) / Float32(valid_count)
    var eff_chunk = chunk_size if chunk_size > 0 else 16
    var logits_storage = List[Float32](length=eff_chunk * vocab_size, fill=Float32(0.0))
    var logits_buf = logits_storage.unsafe_ptr()
    var total_loss = Float32(0.0)

    var t_start = 0
    while t_start < n_tokens:
        var t_end = t_start + eff_chunk
        if t_end > n_tokens:
            t_end = n_tokens
        var rows = t_end - t_start

        for r in range(rows):
            var tok = t_start + r
            var tgt = targets.unsafe_load(tok)
            if tgt == ignore_index or tgt < 0 or tgt >= Int64(vocab_size):
                continue

            var h_ptr = hidden.unsafe_offset(tok * hidden_dim)
            var l_ptr = logits_buf.unsafe_offset(r * vocab_size)
            var max_l = Float32(-1e30)

            for v in range(vocab_size):
                var w_ptr = lm_head_w.unsafe_offset(v * hidden_dim)
                var acc = SIMD[DType.float32, 8](0.0)
                var d = 0
                while d + 8 <= hidden_dim:
                    acc += h_ptr.unsafe_load[width=8](d) * w_ptr.unsafe_load[width=8](d)
                    d += 8
                var dot = acc.reduce_add()
                while d < hidden_dim:
                    dot += h_ptr.unsafe_load(d) * w_ptr.unsafe_load(d)
                    d += 1
                l_ptr.unsafe_store(v, dot)
                if dot > max_l:
                    max_l = dot

            var tgt_logit = l_ptr.unsafe_load(Int(tgt))
            var sum_exp = Float32(0.0)
            for v in range(vocab_size):
                var e = exp(l_ptr.unsafe_load(v) - max_l)
                l_ptr.unsafe_store(v, e)
                sum_exp += e

            var log_z = max_l + log(sum_exp)
            total_loss += log_z - tgt_logit

            if compute_grad:
                var inv_z = Float32(1.0) / sum_exp
                var dh_ptr = d_hidden_out.unsafe_offset(tok * hidden_dim)
                for v in range(vocab_size):
                    var prob = l_ptr.unsafe_load(v) * inv_z
                    var dl = (prob - (Float32(1.0) if Int64(v) == tgt else Float32(0.0))) * inv_valid
                    var vdl = SIMD[DType.float32, 8](dl)
                    var w_ptr = lm_head_w.unsafe_offset(v * hidden_dim)
                    var dw_ptr = d_weight_out.unsafe_offset(v * hidden_dim)
                    var d = 0
                    while d + 8 <= hidden_dim:
                        var hv = h_ptr.unsafe_load[width=8](d)
                        var wv = w_ptr.unsafe_load[width=8](d)
                        dh_ptr.unsafe_store[width=8](d, dh_ptr.unsafe_load[width=8](d) + vdl * wv)
                        dw_ptr.unsafe_store[width=8](d, dw_ptr.unsafe_load[width=8](d) + vdl * hv)
                        d += 8
                    while d < hidden_dim:
                        dh_ptr.unsafe_store(d, dh_ptr.unsafe_load(d) + dl * w_ptr.unsafe_load(d))
                        dw_ptr.unsafe_store(d, dw_ptr.unsafe_load(d) + dl * h_ptr.unsafe_load(d))
                        d += 1

        t_start = t_end

    loss_out.unsafe_store(0, total_loss * inv_valid)
