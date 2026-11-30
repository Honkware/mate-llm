"""Hardware-agnostic Mojo 1.2 / MAX 26.7 Gated DeltaNet (GDN) GPU + CPU ops.

Implements:
1. `mate_gdn_decode_step`: recurrent single-step gated_delta decode with algebraic
   scalar-folded Q/K L2 normalization, PDL + mutable-origin ld.global.nc guard,
   FP32 state pool indexing, and fused gated RMSNorm + SiLU output.
2. `mate_gdn_prefill_chunk`: chunked prefill (GDN_PREFILL_CHUNK = 256) with
   per-step decay staging and inter-chunk FP32 state carry.
3. `mate_gdn_state_fold`: FP32 state pool speculative ring-fold commit
   (`n_accept <= ring_len`) plus state pool slot snapshot/restore helper.

Core arithmetic matches `mate/cuda_ext/_ops_gdn.py:gdn_decode_step_ref`.
"""
import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from max.gpu import block_idx, block_dim, thread_idx, barrier
from max.gpu.host import DeviceContext
from max.gpu.host.info import is_cpu, is_gpu
from max.gpu.memory import AddressSpace
from max.gpu.primitives.warp import shuffle_down, shuffle_xor
from max.gpu.primitives.grid_controls import (
    PDL,
    PDLLevel,
    launch_dependent_grids,
    wait_on_dependent_grids,
)
from std.math import exp, log, log1p, rsqrt, sqrt
from std.memory import Pointer, stack_allocation


comptime GDN_PREFILL_CHUNK = 256
comptime GDN_DEFAULT_NORM_EPS = Float32(1e-6)
comptime GDN_MAX_HEAD_DIM = 256
comptime GDN_MAX_RING_LEN = 16


@fieldwise_init
struct GdnStatePoolView(Copyable, Movable, TrivialRegisterPassable):
    """CUDA-graph-safe non-owning view over a paged FP32 GDN recurrent state pool."""
    var state_ptr: Pointer[Float32, MutUntrackedOrigin]
    var slot_indices: Pointer[Int32, MutUntrackedOrigin]
    var num_slots: Int32
    var num_v_heads: Int32
    var head_k_dim: Int32
    var head_v_dim: Int32
    var fp32_pool: Bool

    @always_inline
    def resolve_slot(self, batch_idx: Int, use_slots: Bool) -> Int:
        if not use_slots:
            return batch_idx
        var raw = Int(self.slot_indices.unsafe_load(batch_idx))
        if raw < 0 or raw >= Int(self.num_slots):
            return batch_idx
        return raw

    @always_inline
    def head_offset(self, slot_idx: Int, hv: Int) -> Int:
        return (
            (slot_idx * Int(self.num_v_heads) + hv)
            * Int(self.head_k_dim)
            * Int(self.head_v_dim)
        )


@fieldwise_init
struct GdnRingBufferView(Copyable, Movable, TrivialRegisterPassable):
    """CUDA-graph-safe non-owning view over speculative GDN ring-buffer commit tensors."""
    var k_ring: Pointer[Float32, MutUntrackedOrigin]
    var v_ring: Pointer[Float32, MutUntrackedOrigin]
    var decay_ring: Pointer[Float32, MutUntrackedOrigin]
    var beta_ring: Pointer[Float32, MutUntrackedOrigin]
    var ring_len: Int32
    var head_k_dim: Int32
    var head_v_dim: Int32


@always_inline
def _gdn_softplus_f32(x: Float32) -> Float32:
    if x > Float32(20.0):
        return x
    return log1p(exp(x))


@always_inline
def _gdn_sigmoid_f32(x: Float32) -> Float32:
    return Float32(1.0) / (Float32(1.0) + exp(-x))


@always_inline
def _gdn_silu_f32(x: Float32) -> Float32:
    return x * _gdn_sigmoid_f32(x)


@always_inline
def _gdn_compute_decay(a_val: Float32, dt_bias: Float32, a_log: Float32) -> Float32:
    return exp(-exp(a_log) * _gdn_softplus_f32(a_val + dt_bias))


@always_inline
def _gdn_compute_log_decay(a_val: Float32, dt_bias: Float32, a_log: Float32) -> Float32:
    return -exp(a_log) * _gdn_softplus_f32(a_val + dt_bias)


def gated_delta_decode_gpu_kernel(
    qkv: Pointer[Float32, ImmutAnyOrigin],
    z: Pointer[Float32, ImmutAnyOrigin],
    a: Pointer[Float32, ImmutAnyOrigin],
    b: Pointer[Float32, ImmutAnyOrigin],
    a_log: Pointer[Float32, ImmutAnyOrigin],
    dt_bias: Pointer[Float32, ImmutAnyOrigin],
    norm_w: Pointer[Float32, ImmutAnyOrigin],
    pool: GdnStatePoolView,
    out_y: Pointer[Float32, MutAnyOrigin],
    batch_sz_i64: Int64,
    num_k_heads_i64: Int64,
    use_slots_i64: Int64,
    norm_eps: Float32,
):
    """Single-step GDN recurrent decode on GPU: 1 CTA per (batch_idx, hv), block_dim=(dv,)."""
    var batch_sz = Int(batch_sz_i64)
    var hk = Int(num_k_heads_i64)
    var hv = Int(pool.num_v_heads)
    var dk = Int(pool.head_k_dim)
    var dv = Int(pool.head_v_dim)
    var use_slots = use_slots_i64 != Int64(0)

    var h_idx = Int(block_idx.x)
    var b_idx = Int(block_idx.y)
    if b_idx >= batch_sz or h_idx >= hv:
        return

    var tid = Int(thread_idx.x)
    var rep = hv // hk
    var kh = h_idx // rep
    var key_dim = hk * dk
    var val_dim = hv * dv
    var qkv_stride = key_dim * 2 + val_dim

    # Prefetch static head parameters BEFORE PDL wait.
    var head_a_log = a_log.unsafe_load(h_idx)
    var head_dt_bias = dt_bias.unsafe_load(h_idx)
    var nw_val = norm_w.unsafe_load(tid) if tid < dv else Float32(0.0)
    var slot_idx = pool.resolve_slot(b_idx, use_slots)
    var s_base = pool.head_offset(slot_idx, h_idx)

    var sh_q = stack_allocation[GDN_MAX_HEAD_DIM, Float32, address_space=AddressSpace.SHARED]()
    var sh_k = stack_allocation[GDN_MAX_HEAD_DIM, Float32, address_space=AddressSpace.SHARED]()
    var sh_red = stack_allocation[GDN_MAX_HEAD_DIM, Float32, address_space=AddressSpace.SHARED]()
    var sh_out = stack_allocation[GDN_MAX_HEAD_DIM, Float32, address_space=AddressSpace.SHARED]()
    var sh_scalar = stack_allocation[4, Float32, address_space=AddressSpace.SHARED]()

    # PDL wait + mutable-origin casts inhibit LLVM from hoisting ld.global.nc of activations.
    wait_on_dependent_grids()
    var qkv_mut = qkv.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
    var z_mut = z.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
    var a_mut = a.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
    var b_mut = b.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()

    var qkv_row = qkv_mut.unsafe_offset(b_idx * qkv_stride)
    var q_off = kh * dk
    var k_off = key_dim + kh * dk
    var v_off = key_dim * 2 + h_idx * dv

    if tid < dk:
        var qv = qkv_row.unsafe_load(q_off + tid)
        var kv = qkv_row.unsafe_load(k_off + tid)
        sh_q.unsafe_store(tid, qv)
        sh_k.unsafe_store(tid, kv)
    barrier()

    if tid == 0:
        var q_sq = Float32(0.0)
        var k_sq = Float32(0.0)
        for i in range(dk):
            var qv = sh_q.unsafe_load(i)
            var kv = sh_k.unsafe_load(i)
            q_sq += qv * qv
            k_sq += kv * kv
        var q_scale = rsqrt(q_sq + Float32(1e-6)) * rsqrt(Float32(dk))
        var k_scale = rsqrt(k_sq + Float32(1e-6))
        var a_val = a_mut.unsafe_load(b_idx * hv + h_idx)
        var b_val = b_mut.unsafe_load(b_idx * hv + h_idx)
        sh_scalar.unsafe_store(0, q_scale)
        sh_scalar.unsafe_store(1, k_scale)
        sh_scalar.unsafe_store(2, _gdn_compute_decay(a_val, head_dt_bias, head_a_log))
        sh_scalar.unsafe_store(3, _gdn_sigmoid_f32(b_val))
    barrier()

    var q_scale = sh_scalar.unsafe_load(0)
    var k_scale = sh_scalar.unsafe_load(1)
    var decay = sh_scalar.unsafe_load(2)
    var beta = sh_scalar.unsafe_load(3)

    if tid < dk:
        sh_q.unsafe_store(tid, sh_q.unsafe_load(tid) * q_scale)
        sh_k.unsafe_store(tid, sh_k.unsafe_load(tid) * k_scale)
    barrier()

    if tid < dv:
        var v_val = qkv_row.unsafe_load(v_off + tid)
        var kv_mem = Float32(0.0)
        for ki in range(dk):
            var idx = s_base + ki * dv + tid
            var s_val = pool.state_ptr.unsafe_load(idx) * decay
            pool.state_ptr.unsafe_store(idx, s_val)
            kv_mem += s_val * sh_k.unsafe_load(ki)

        var delta = (v_val - kv_mem) * beta
        var o_val = Float32(0.0)
        for ki in range(dk):
            var idx = s_base + ki * dv + tid
            var s_new = pool.state_ptr.unsafe_load(idx) + sh_k.unsafe_load(ki) * delta
            pool.state_ptr.unsafe_store(idx, s_new)
            o_val += s_new * sh_q.unsafe_load(ki)

        sh_out.unsafe_store(tid, o_val)
        sh_red.unsafe_store(tid, o_val * o_val)
    barrier()

    if tid == 0:
        var o_sq = Float32(0.0)
        for vi in range(dv):
            o_sq += sh_red.unsafe_load(vi)
        var rms_inv = rsqrt(o_sq / Float32(dv) + norm_eps)
        sh_scalar.unsafe_store(0, rms_inv)
    barrier()

    launch_dependent_grids()
    if tid < dv:
        var rms_inv = sh_scalar.unsafe_load(0)
        var z_val = z_mut.unsafe_load(b_idx * val_dim + h_idx * dv + tid)
        var y_val = sh_out.unsafe_load(tid) * rms_inv * nw_val * _gdn_silu_f32(z_val)
        out_y.unsafe_store(b_idx * val_dim + h_idx * dv + tid, y_val)


def _gated_delta_decode_cpu(
    qkv: Pointer[Float32, ImmutAnyOrigin],
    z: Pointer[Float32, ImmutAnyOrigin],
    a: Pointer[Float32, ImmutAnyOrigin],
    b: Pointer[Float32, ImmutAnyOrigin],
    a_log: Pointer[Float32, ImmutAnyOrigin],
    dt_bias: Pointer[Float32, ImmutAnyOrigin],
    norm_w: Pointer[Float32, ImmutAnyOrigin],
    state_ptr: Pointer[Float32, MutAnyOrigin],
    slot_indices: Pointer[Int32, ImmutAnyOrigin],
    out_y: Pointer[Float32, MutAnyOrigin],
    batch_sz: Int,
    num_slots: Int,
    hk: Int,
    hv: Int,
    dk: Int,
    dv: Int,
    use_slots: Bool,
    norm_eps: Float32,
):
    """Exact CPU FP32 single-step GDN decode matching gdn_decode_step_ref."""
    var rep = hv // hk
    var key_dim = hk * dk
    var val_dim = hv * dv
    var qkv_stride = key_dim * 2 + val_dim

    var q_buf = stack_allocation[GDN_MAX_HEAD_DIM, Float32]()
    var k_buf = stack_allocation[GDN_MAX_HEAD_DIM, Float32]()
    var o_buf = stack_allocation[GDN_MAX_HEAD_DIM, Float32]()

    for b_idx in range(batch_sz):
        var slot_idx = b_idx
        if use_slots:
            var raw = Int(slot_indices.unsafe_load(b_idx))
            if raw >= 0 and raw < num_slots:
                slot_idx = raw
        var qkv_row = qkv.unsafe_offset(b_idx * qkv_stride)
        for h_idx in range(hv):
            var kh = h_idx // rep
            var q_off = kh * dk
            var k_off = key_dim + kh * dk
            var v_off = key_dim * 2 + h_idx * dv

            var q_sq = Float32(0.0)
            var k_sq = Float32(0.0)
            for ki in range(dk):
                var qv = qkv_row.unsafe_load(q_off + ki)
                var kv = qkv_row.unsafe_load(k_off + ki)
                q_buf.unsafe_store(ki, qv)
                k_buf.unsafe_store(ki, kv)
                q_sq += qv * qv
                k_sq += kv * kv

            var q_scale = rsqrt(q_sq + Float32(1e-6)) * rsqrt(Float32(dk))
            var k_scale = rsqrt(k_sq + Float32(1e-6))
            for ki in range(dk):
                q_buf.unsafe_store(ki, q_buf.unsafe_load(ki) * q_scale)
                k_buf.unsafe_store(ki, k_buf.unsafe_load(ki) * k_scale)

            var decay = _gdn_compute_decay(
                a.unsafe_load(b_idx * hv + h_idx),
                dt_bias.unsafe_load(h_idx),
                a_log.unsafe_load(h_idx),
            )
            var beta = _gdn_sigmoid_f32(b.unsafe_load(b_idx * hv + h_idx))
            var s_base = (slot_idx * hv + h_idx) * dk * dv

            var o_sq = Float32(0.0)
            for vi in range(dv):
                var kv_mem = Float32(0.0)
                for ki in range(dk):
                    var idx = s_base + ki * dv + vi
                    var s_val = state_ptr.unsafe_load(idx) * decay
                    state_ptr.unsafe_store(idx, s_val)
                    kv_mem += s_val * k_buf.unsafe_load(ki)

                var v_val = qkv_row.unsafe_load(v_off + vi)
                var delta = (v_val - kv_mem) * beta
                var o_val = Float32(0.0)
                for ki in range(dk):
                    var idx = s_base + ki * dv + vi
                    var s_new = state_ptr.unsafe_load(idx) + k_buf.unsafe_load(ki) * delta
                    state_ptr.unsafe_store(idx, s_new)
                    o_val += s_new * q_buf.unsafe_load(ki)
                o_buf.unsafe_store(vi, o_val)
                o_sq += o_val * o_val

            var rms_inv = rsqrt(o_sq / Float32(dv) + norm_eps)
            var y_base = b_idx * val_dim + h_idx * dv
            for vi in range(dv):
                var z_val = z.unsafe_load(y_base + vi)
                var y_val = (
                    o_buf.unsafe_load(vi)
                    * rms_inv
                    * norm_w.unsafe_load(vi)
                    * _gdn_silu_f32(z_val)
                )
                out_y.unsafe_store(y_base + vi, y_val)


def gated_delta_chunked_prefill_gpu_kernel(
    qkv: Pointer[Float32, ImmutAnyOrigin],
    z: Pointer[Float32, ImmutAnyOrigin],
    a: Pointer[Float32, ImmutAnyOrigin],
    b: Pointer[Float32, ImmutAnyOrigin],
    a_log: Pointer[Float32, ImmutAnyOrigin],
    dt_bias: Pointer[Float32, ImmutAnyOrigin],
    norm_w: Pointer[Float32, ImmutAnyOrigin],
    pool: GdnStatePoolView,
    out_y: Pointer[Float32, MutAnyOrigin],
    batch_sz_i64: Int64,
    seq_len_i64: Int64,
    num_k_heads_i64: Int64,
    use_slots_i64: Int64,
    norm_eps: Float32,
):
    """Chunked prefill GDN kernel (CHUNK = 256) with log-decay cumsum and FP32 state carry."""
    var batch_sz = Int(batch_sz_i64)
    var seq_len = Int(seq_len_i64)
    var hk = Int(num_k_heads_i64)
    var hv = Int(pool.num_v_heads)
    var dk = Int(pool.head_k_dim)
    var dv = Int(pool.head_v_dim)
    var use_slots = use_slots_i64 != Int64(0)

    var h_idx = Int(block_idx.x)
    var b_idx = Int(block_idx.y)
    if b_idx >= batch_sz or h_idx >= hv:
        return

    var tid = Int(thread_idx.x)
    var rep = hv // hk
    var kh = h_idx // rep
    var key_dim = hk * dk
    var val_dim = hv * dv
    var qkv_stride = key_dim * 2 + val_dim

    var head_a_log = a_log.unsafe_load(h_idx)
    var head_dt_bias = dt_bias.unsafe_load(h_idx)
    var nw_val = norm_w.unsafe_load(tid) if tid < dv else Float32(0.0)
    var slot_idx = pool.resolve_slot(b_idx, use_slots)
    var s_base = pool.head_offset(slot_idx, h_idx)

    var sh_q = stack_allocation[GDN_MAX_HEAD_DIM, Float32, address_space=AddressSpace.SHARED]()
    var sh_k = stack_allocation[GDN_MAX_HEAD_DIM, Float32, address_space=AddressSpace.SHARED]()
    var sh_out = stack_allocation[GDN_MAX_HEAD_DIM, Float32, address_space=AddressSpace.SHARED]()
    var sh_red = stack_allocation[GDN_MAX_HEAD_DIM, Float32, address_space=AddressSpace.SHARED]()
    var sh_step_decay = stack_allocation[GDN_PREFILL_CHUNK, Float32, address_space=AddressSpace.SHARED]()
    var sh_scalar = stack_allocation[4, Float32, address_space=AddressSpace.SHARED]()

    with PDL():
        var qkv_mut = qkv.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        var z_mut = z.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        var a_mut = a.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        var b_mut = b.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()

        var chunk_start = 0
        while chunk_start < seq_len:
            var chunk_len = seq_len - chunk_start
            if chunk_len > GDN_PREFILL_CHUNK:
                chunk_len = GDN_PREFILL_CHUNK

            # Stage per-step decay directly for each token in the chunk (avoids cumsum cancellation/NaN).
            if tid == 0:
                for ct in range(chunk_len):
                    var t = chunk_start + ct
                    var a_val = a_mut.unsafe_load((b_idx * seq_len + t) * hv + h_idx)
                    sh_step_decay.unsafe_store(ct, _gdn_compute_decay(a_val, head_dt_bias, head_a_log))
            barrier()

            for ct in range(chunk_len):
                var t = chunk_start + ct
                var tok_idx = b_idx * seq_len + t
                var qkv_row = qkv_mut.unsafe_offset(tok_idx * qkv_stride)
                var q_off = kh * dk
                var k_off = key_dim + kh * dk
                var v_off = key_dim * 2 + h_idx * dv

                if tid < dk:
                    sh_q.unsafe_store(tid, qkv_row.unsafe_load(q_off + tid))
                    sh_k.unsafe_store(tid, qkv_row.unsafe_load(k_off + tid))
                barrier()

                if tid == 0:
                    var q_sq = Float32(0.0)
                    var k_sq = Float32(0.0)
                    for i in range(dk):
                        var qv = sh_q.unsafe_load(i)
                        var kv = sh_k.unsafe_load(i)
                        q_sq += qv * qv
                        k_sq += kv * kv
                    sh_scalar.unsafe_store(0, rsqrt(q_sq + Float32(1e-6)) * rsqrt(Float32(dk)))
                    sh_scalar.unsafe_store(1, rsqrt(k_sq + Float32(1e-6)))
                    sh_scalar.unsafe_store(2, sh_step_decay.unsafe_load(ct))
                    sh_scalar.unsafe_store(3, _gdn_sigmoid_f32(b_mut.unsafe_load(tok_idx * hv + h_idx)))
                barrier()

                var q_scale = sh_scalar.unsafe_load(0)
                var k_scale = sh_scalar.unsafe_load(1)
                var decay = sh_scalar.unsafe_load(2)
                var beta = sh_scalar.unsafe_load(3)

                if tid < dk:
                    sh_q.unsafe_store(tid, sh_q.unsafe_load(tid) * q_scale)
                    sh_k.unsafe_store(tid, sh_k.unsafe_load(tid) * k_scale)
                barrier()

                if tid < dv:
                    var v_val = qkv_row.unsafe_load(v_off + tid)
                    var kv_mem = Float32(0.0)
                    for ki in range(dk):
                        var idx = s_base + ki * dv + tid
                        var s_val = pool.state_ptr.unsafe_load(idx) * decay
                        pool.state_ptr.unsafe_store(idx, s_val)
                        kv_mem += s_val * sh_k.unsafe_load(ki)
                    var delta = (v_val - kv_mem) * beta
                    var o_val = Float32(0.0)
                    for ki in range(dk):
                        var idx = s_base + ki * dv + tid
                        var s_new = pool.state_ptr.unsafe_load(idx) + sh_k.unsafe_load(ki) * delta
                        pool.state_ptr.unsafe_store(idx, s_new)
                        o_val += s_new * sh_q.unsafe_load(ki)
                    sh_out.unsafe_store(tid, o_val)
                    sh_red.unsafe_store(tid, o_val * o_val)
                barrier()

                if tid == 0:
                    var o_sq = Float32(0.0)
                    for vi in range(dv):
                        o_sq += sh_red.unsafe_load(vi)
                    sh_scalar.unsafe_store(0, rsqrt(o_sq / Float32(dv) + norm_eps))
                barrier()

                if tid < dv:
                    var rms_inv = sh_scalar.unsafe_load(0)
                    var y_off = tok_idx * val_dim + h_idx * dv + tid
                    var z_val = z_mut.unsafe_load(y_off)
                    out_y.unsafe_store(
                        y_off, sh_out.unsafe_load(tid) * rms_inv * nw_val * _gdn_silu_f32(z_val)
                    )
                barrier()

            chunk_start += GDN_PREFILL_CHUNK


def _gated_delta_chunked_prefill_cpu(
    qkv: Pointer[Float32, ImmutAnyOrigin],
    z: Pointer[Float32, ImmutAnyOrigin],
    a: Pointer[Float32, ImmutAnyOrigin],
    b: Pointer[Float32, ImmutAnyOrigin],
    a_log: Pointer[Float32, ImmutAnyOrigin],
    dt_bias: Pointer[Float32, ImmutAnyOrigin],
    norm_w: Pointer[Float32, ImmutAnyOrigin],
    state_ptr: Pointer[Float32, MutAnyOrigin],
    slot_indices: Pointer[Int32, ImmutAnyOrigin],
    out_y: Pointer[Float32, MutAnyOrigin],
    batch_sz: Int,
    seq_len: Int,
    num_slots: Int,
    hk: Int,
    hv: Int,
    dk: Int,
    dv: Int,
    use_slots: Bool,
    norm_eps: Float32,
):
    """Exact CPU FP32 chunked prefill (CHUNK = 256) with per-step decay and state carry."""
    var rep = hv // hk
    var key_dim = hk * dk
    var val_dim = hv * dv
    var qkv_stride = key_dim * 2 + val_dim

    var q_buf = stack_allocation[GDN_MAX_HEAD_DIM, Float32]()
    var k_buf = stack_allocation[GDN_MAX_HEAD_DIM, Float32]()
    var o_buf = stack_allocation[GDN_MAX_HEAD_DIM, Float32]()
    var step_decay = stack_allocation[GDN_PREFILL_CHUNK, Float32]()

    for b_idx in range(batch_sz):
        var slot_idx = b_idx
        if use_slots:
            var raw = Int(slot_indices.unsafe_load(b_idx))
            if raw >= 0 and raw < num_slots:
                slot_idx = raw

        for h_idx in range(hv):
            var kh = h_idx // rep
            var q_off = kh * dk
            var k_off = key_dim + kh * dk
            var v_off = key_dim * 2 + h_idx * dv
            var head_a_log = a_log.unsafe_load(h_idx)
            var head_dt_bias = dt_bias.unsafe_load(h_idx)
            var s_base = (slot_idx * hv + h_idx) * dk * dv

            var chunk_start = 0
            while chunk_start < seq_len:
                var chunk_len = seq_len - chunk_start
                if chunk_len > GDN_PREFILL_CHUNK:
                    chunk_len = GDN_PREFILL_CHUNK

                for ct in range(chunk_len):
                    var t = chunk_start + ct
                    var a_val = a.unsafe_load((b_idx * seq_len + t) * hv + h_idx)
                    step_decay.unsafe_store(ct, _gdn_compute_decay(a_val, head_dt_bias, head_a_log))

                for ct in range(chunk_len):
                    var t = chunk_start + ct
                    var tok_idx = b_idx * seq_len + t
                    var qkv_row = qkv.unsafe_offset(tok_idx * qkv_stride)

                    var q_sq = Float32(0.0)
                    var k_sq = Float32(0.0)
                    for ki in range(dk):
                        var qv = qkv_row.unsafe_load(q_off + ki)
                        var kv = qkv_row.unsafe_load(k_off + ki)
                        q_buf.unsafe_store(ki, qv)
                        k_buf.unsafe_store(ki, kv)
                        q_sq += qv * qv
                        k_sq += kv * kv

                    var q_scale = rsqrt(q_sq + Float32(1e-6)) * rsqrt(Float32(dk))
                    var k_scale = rsqrt(k_sq + Float32(1e-6))
                    for ki in range(dk):
                        q_buf.unsafe_store(ki, q_buf.unsafe_load(ki) * q_scale)
                        k_buf.unsafe_store(ki, k_buf.unsafe_load(ki) * k_scale)

                    var decay = step_decay.unsafe_load(ct)
                    var beta = _gdn_sigmoid_f32(b.unsafe_load(tok_idx * hv + h_idx))

                    var o_sq = Float32(0.0)
                    for vi in range(dv):
                        var kv_mem = Float32(0.0)
                        for ki in range(dk):
                            var idx = s_base + ki * dv + vi
                            var s_val = state_ptr.unsafe_load(idx) * decay
                            state_ptr.unsafe_store(idx, s_val)
                            kv_mem += s_val * k_buf.unsafe_load(ki)

                        var v_val = qkv_row.unsafe_load(v_off + vi)
                        var delta = (v_val - kv_mem) * beta
                        var o_val = Float32(0.0)
                        for ki in range(dk):
                            var idx = s_base + ki * dv + vi
                            var s_new = state_ptr.unsafe_load(idx) + k_buf.unsafe_load(ki) * delta
                            state_ptr.unsafe_store(idx, s_new)
                            o_val += s_new * q_buf.unsafe_load(ki)
                        o_buf.unsafe_store(vi, o_val)
                        o_sq += o_val * o_val

                    var rms_inv = rsqrt(o_sq / Float32(dv) + norm_eps)
                    var y_base = tok_idx * val_dim + h_idx * dv
                    for vi in range(dv):
                        var z_val = z.unsafe_load(y_base + vi)
                        out_y.unsafe_store(
                            y_base + vi,
                            o_buf.unsafe_load(vi)
                            * rms_inv
                            * norm_w.unsafe_load(vi)
                            * _gdn_silu_f32(z_val),
                        )

                chunk_start += GDN_PREFILL_CHUNK


def gated_delta_state_fold_gpu_kernel(
    ring: GdnRingBufferView,
    n_accept: Pointer[Int32, ImmutAnyOrigin],
    pool: GdnStatePoolView,
    batch_sz_i64: Int64,
    use_slots_i64: Int64,
):
    """Fold n_accept <= ring_len speculative ring steps into FP32 state pool in place."""
    var batch_sz = Int(batch_sz_i64)
    var hv = Int(pool.num_v_heads)
    var dk = Int(pool.head_k_dim)
    var dv = Int(pool.head_v_dim)
    var ring_len = Int(ring.ring_len)
    var use_slots = use_slots_i64 != Int64(0)

    var h_idx = Int(block_idx.x)
    var b_idx = Int(block_idx.y)
    if b_idx >= batch_sz or h_idx >= hv:
        return

    var tid = Int(thread_idx.x)
    var slot_idx = pool.resolve_slot(b_idx, use_slots)
    var s_base = pool.head_offset(slot_idx, h_idx)

    var sh_k = stack_allocation[GDN_MAX_HEAD_DIM, Float32, address_space=AddressSpace.SHARED]()

    with PDL():
        var k_mut = ring.k_ring.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        var v_mut = ring.v_ring.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        var dec_mut = ring.decay_ring.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        var beta_mut = ring.beta_ring.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        var acc_mut = n_accept.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()

        var steps = Int(acc_mut.unsafe_load(b_idx))
        if steps > ring_len:
            steps = ring_len
        if steps <= 0:
            return

        for r in range(steps):
            var rh_base = (b_idx * ring_len + r) * hv + h_idx
            var decay = dec_mut.unsafe_load(rh_base)
            var beta = beta_mut.unsafe_load(rh_base)
            var k_off = rh_base * dk
            var v_off = rh_base * dv

            if tid < dk:
                sh_k.unsafe_store(tid, k_mut.unsafe_load(k_off + tid))
            barrier()

            if tid < dv:
                var v_val = v_mut.unsafe_load(v_off + tid)
                var kv_mem = Float32(0.0)
                for ki in range(dk):
                    var idx = s_base + ki * dv + tid
                    var s_val = pool.state_ptr.unsafe_load(idx) * decay
                    pool.state_ptr.unsafe_store(idx, s_val)
                    kv_mem += s_val * sh_k.unsafe_load(ki)
                var delta = (v_val - kv_mem) * beta
                for ki in range(dk):
                    var idx = s_base + ki * dv + tid
                    pool.state_ptr.unsafe_store(
                        idx, pool.state_ptr.unsafe_load(idx) + sh_k.unsafe_load(ki) * delta
                    )
            barrier()


def _gated_delta_state_fold_cpu(
    k_ring: Pointer[Float32, ImmutAnyOrigin],
    v_ring: Pointer[Float32, ImmutAnyOrigin],
    decay_ring: Pointer[Float32, ImmutAnyOrigin],
    beta_ring: Pointer[Float32, ImmutAnyOrigin],
    n_accept: Pointer[Int32, ImmutAnyOrigin],
    state_ptr: Pointer[Float32, MutAnyOrigin],
    slot_indices: Pointer[Int32, ImmutAnyOrigin],
    batch_sz: Int,
    num_slots: Int,
    ring_len: Int,
    hv: Int,
    dk: Int,
    dv: Int,
    use_slots: Bool,
):
    """Exact CPU FP32 ring-fold commit matching gated_delta_state_fold_gpu_kernel."""
    for b_idx in range(batch_sz):
        var steps = Int(n_accept.unsafe_load(b_idx))
        if steps > ring_len:
            steps = ring_len
        if steps <= 0:
            continue
        var slot_idx = b_idx
        if use_slots:
            var raw = Int(slot_indices.unsafe_load(b_idx))
            if raw >= 0 and raw < num_slots:
                slot_idx = raw

        for h_idx in range(hv):
            var s_base = (slot_idx * hv + h_idx) * dk * dv
            for r in range(steps):
                var rh_base = (b_idx * ring_len + r) * hv + h_idx
                var decay = decay_ring.unsafe_load(rh_base)
                var beta = beta_ring.unsafe_load(rh_base)
                var k_off = rh_base * dk
                var v_off = rh_base * dv
                for vi in range(dv):
                    var kv_mem = Float32(0.0)
                    for ki in range(dk):
                        var idx = s_base + ki * dv + vi
                        var s_val = state_ptr.unsafe_load(idx) * decay
                        state_ptr.unsafe_store(idx, s_val)
                        kv_mem += s_val * k_ring.unsafe_load(k_off + ki)
                    var v_val = v_ring.unsafe_load(v_off + vi)
                    var delta = (v_val - kv_mem) * beta
                    for ki in range(dk):
                        var idx = s_base + ki * dv + vi
                        state_ptr.unsafe_store(
                            idx, state_ptr.unsafe_load(idx) + k_ring.unsafe_load(k_off + ki) * delta
                        )


@export("mate_gdn_decode_step_cpu")
def mate_gdn_decode_step_cpu(
    out_y: Pointer[Float32, MutAnyOrigin],
    state_ptr: Pointer[Float32, MutAnyOrigin],
    qkv: Pointer[Float32, ImmutAnyOrigin],
    z: Pointer[Float32, ImmutAnyOrigin],
    a: Pointer[Float32, ImmutAnyOrigin],
    b: Pointer[Float32, ImmutAnyOrigin],
    a_log: Pointer[Float32, ImmutAnyOrigin],
    dt_bias: Pointer[Float32, ImmutAnyOrigin],
    norm_w: Pointer[Float32, ImmutAnyOrigin],
    slot_indices: Pointer[Int32, ImmutAnyOrigin],
    batch_sz: Int,
    num_slots: Int,
    hk: Int,
    hv: Int,
    dk: Int,
    dv: Int,
    use_slots: Int,
    norm_eps: Float32,
) abi("C"):
    """Standalone C-ABI CPU entrypoint for single-step GDN decode."""
    _gated_delta_decode_cpu(
        qkv, z, a, b, a_log, dt_bias, norm_w, state_ptr, slot_indices, out_y,
        batch_sz, num_slots, hk, hv, dk, dv, use_slots != 0, norm_eps,
    )


@export("mate_gdn_prefill_chunk_cpu")
def mate_gdn_prefill_chunk_cpu(
    out_y: Pointer[Float32, MutAnyOrigin],
    state_ptr: Pointer[Float32, MutAnyOrigin],
    qkv: Pointer[Float32, ImmutAnyOrigin],
    z: Pointer[Float32, ImmutAnyOrigin],
    a: Pointer[Float32, ImmutAnyOrigin],
    b: Pointer[Float32, ImmutAnyOrigin],
    a_log: Pointer[Float32, ImmutAnyOrigin],
    dt_bias: Pointer[Float32, ImmutAnyOrigin],
    norm_w: Pointer[Float32, ImmutAnyOrigin],
    slot_indices: Pointer[Int32, ImmutAnyOrigin],
    batch_sz: Int,
    seq_len: Int,
    num_slots: Int,
    hk: Int,
    hv: Int,
    dk: Int,
    dv: Int,
    use_slots: Int,
    norm_eps: Float32,
) abi("C"):
    """Standalone C-ABI CPU entrypoint for CHUNK=256 GDN chunked prefill."""
    _gated_delta_chunked_prefill_cpu(
        qkv, z, a, b, a_log, dt_bias, norm_w, state_ptr, slot_indices, out_y,
        batch_sz, seq_len, num_slots, hk, hv, dk, dv, use_slots != 0, norm_eps,
    )


@export("mate_gdn_state_fold_cpu")
def mate_gdn_state_fold_cpu(
    state_ptr: Pointer[Float32, MutAnyOrigin],
    k_ring: Pointer[Float32, ImmutAnyOrigin],
    v_ring: Pointer[Float32, ImmutAnyOrigin],
    decay_ring: Pointer[Float32, ImmutAnyOrigin],
    beta_ring: Pointer[Float32, ImmutAnyOrigin],
    n_accept: Pointer[Int32, ImmutAnyOrigin],
    slot_indices: Pointer[Int32, ImmutAnyOrigin],
    batch_sz: Int,
    num_slots: Int,
    ring_len: Int,
    hv: Int,
    dk: Int,
    dv: Int,
    use_slots: Int,
) abi("C"):
    """Standalone C-ABI CPU entrypoint for FP32 state-pool speculative ring fold."""
    _gated_delta_state_fold_cpu(
        k_ring, v_ring, decay_ring, beta_ring, n_accept, state_ptr, slot_indices,
        batch_sz, num_slots, ring_len, hv, dk, dv, use_slots != 0,
    )


@export("mate_gdn_state_pool_copy_cpu")
def mate_gdn_state_pool_copy_cpu(
    state_ptr: Pointer[Float32, MutAnyOrigin],
    src_slot: Int,
    dst_slot: Int,
    num_slots: Int,
    hv: Int,
    dk: Int,
    dv: Int,
) abi("C"):
    """Copy an FP32 GDN state snapshot between two pool slots (for rollback/fork)."""
    if (
        src_slot < 0
        or dst_slot < 0
        or src_slot >= num_slots
        or dst_slot >= num_slots
        or src_slot == dst_slot
    ):
        return
    var elems = hv * dk * dv
    var src_off = src_slot * elems
    var dst_off = dst_slot * elems
    for i in range(elems):
        state_ptr.unsafe_store(dst_off + i, state_ptr.unsafe_load(src_off + i))


@extensibility.register("mate_gdn_decode_step")
struct MateGdnDecodeStepOp:
    """MAX 26.7 custom.declare() op for single-step GDN decode with native Float32 norm_eps."""
    @staticmethod
    def execute[
        target: StaticString,
        norm_eps: Float32 = GDN_DEFAULT_NORM_EPS,
    ](
        out_y: Some[Output & Tensor & TileTensorable],
        state: Some[Output & Tensor & TileTensorable],
        qkv: Some[Input & Tensor & TileTensorable],
        z: Some[Input & Tensor & TileTensorable],
        a: Some[Input & Tensor & TileTensorable],
        b: Some[Input & Tensor & TileTensorable],
        a_log: Some[Input & Tensor & TileTensorable],
        dt_bias: Some[Input & Tensor & TileTensorable],
        norm_w: Some[Input & Tensor & TileTensorable],
        slot_indices: Some[Input & Tensor & TileTensorable],
        ctx: DeviceContext,
    ) raises:
        var out_t = out_y.to_tile_tensor()
        var st_t = state.to_tile_tensor()
        var qkv_t = qkv.to_tile_tensor()
        var z_t = z.to_tile_tensor()
        var a_t = a.to_tile_tensor()
        var b_t = b.to_tile_tensor()
        var al_t = a_log.to_tile_tensor()
        var dt_t = dt_bias.to_tile_tensor()
        var nw_t = norm_w.to_tile_tensor()
        var sl_t = slot_indices.to_tile_tensor()

        var batch_sz = Int(out_t.dim[0]())
        var num_slots = Int(st_t.dim[0]())
        var hv = Int(st_t.dim[1]())
        var dk = Int(st_t.dim[2]())
        var dv = Int(st_t.dim[3]())
        var qkv_dim = Int(qkv_t.dim[1]())
        var key_dim = (qkv_dim - hv * dv) // 2
        var hk = key_dim // dk
        if batch_sz == 0 or hv == 0 or hk == 0 or dk == 0 or dv == 0:
            return

        var out_ptr = out_t.ptr.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]().unsafe_bitcast[Float32]()
        var st_ptr = st_t.ptr.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]().unsafe_bitcast[Float32]()
        var qkv_ptr = qkv_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var z_ptr = z_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var a_ptr = a_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var b_ptr = b_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var al_ptr = al_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var dt_ptr = dt_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var nw_ptr = nw_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var sl_ptr = sl_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Int32]()

        comptime if is_cpu[target]():
            _gated_delta_decode_cpu(
                qkv_ptr, z_ptr, a_ptr, b_ptr, al_ptr, dt_ptr, nw_ptr, st_ptr, sl_ptr, out_ptr,
                batch_sz, num_slots, hk, hv, dk, dv, True, norm_eps,
            )
        elif is_gpu[target]():
            var sl_view = sl_t.ptr.unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]().unsafe_bitcast[Int32]()
            var pool = GdnStatePoolView(
                st_t.ptr.unsafe_bitcast[Float32](),
                sl_view,
                Int32(num_slots),
                Int32(hv),
                Int32(dk),
                Int32(dv),
                True,
            )
            var threads = dv if dv >= dk else dk
            ctx.enqueue_function[gated_delta_decode_gpu_kernel](
                qkv_ptr,
                z_ptr,
                a_ptr,
                b_ptr,
                al_ptr,
                dt_ptr,
                nw_ptr,
                pool,
                out_ptr,
                Int64(batch_sz),
                Int64(hk),
                Int64(1),
                norm_eps,
                grid_dim=(hv, batch_sz),
                block_dim=(threads,),
            )


@extensibility.register("mate_gdn_prefill_chunk")
struct MateGdnPrefillChunkOp:
    """MAX 26.7 custom.declare() op for CHUNK=256 GDN prefill with native Float32 norm_eps."""
    @staticmethod
    def execute[
        target: StaticString,
        norm_eps: Float32 = GDN_DEFAULT_NORM_EPS,
    ](
        out_y: Some[Output & Tensor & TileTensorable],
        state: Some[Output & Tensor & TileTensorable],
        qkv: Some[Input & Tensor & TileTensorable],
        z: Some[Input & Tensor & TileTensorable],
        a: Some[Input & Tensor & TileTensorable],
        b: Some[Input & Tensor & TileTensorable],
        a_log: Some[Input & Tensor & TileTensorable],
        dt_bias: Some[Input & Tensor & TileTensorable],
        norm_w: Some[Input & Tensor & TileTensorable],
        slot_indices: Some[Input & Tensor & TileTensorable],
        ctx: DeviceContext,
    ) raises:
        var out_t = out_y.to_tile_tensor()
        var st_t = state.to_tile_tensor()
        var qkv_t = qkv.to_tile_tensor()
        var z_t = z.to_tile_tensor()
        var a_t = a.to_tile_tensor()
        var b_t = b.to_tile_tensor()
        var al_t = a_log.to_tile_tensor()
        var dt_t = dt_bias.to_tile_tensor()
        var nw_t = norm_w.to_tile_tensor()
        var sl_t = slot_indices.to_tile_tensor()

        var batch_sz = Int(out_t.dim[0]())
        var seq_len = Int(out_t.dim[1]())
        var num_slots = Int(st_t.dim[0]())
        var hv = Int(st_t.dim[1]())
        var dk = Int(st_t.dim[2]())
        var dv = Int(st_t.dim[3]())
        var qkv_dim = Int(qkv_t.dim[2]())
        var key_dim = (qkv_dim - hv * dv) // 2
        var hk = key_dim // dk
        if batch_sz == 0 or seq_len == 0 or hv == 0 or hk == 0 or dk == 0 or dv == 0:
            return

        var out_ptr = out_t.ptr.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]().unsafe_bitcast[Float32]()
        var st_ptr = st_t.ptr.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]().unsafe_bitcast[Float32]()
        var qkv_ptr = qkv_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var z_ptr = z_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var a_ptr = a_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var b_ptr = b_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var al_ptr = al_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var dt_ptr = dt_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var nw_ptr = nw_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var sl_ptr = sl_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Int32]()

        comptime if is_cpu[target]():
            _gated_delta_chunked_prefill_cpu(
                qkv_ptr, z_ptr, a_ptr, b_ptr, al_ptr, dt_ptr, nw_ptr, st_ptr, sl_ptr, out_ptr,
                batch_sz, seq_len, num_slots, hk, hv, dk, dv, True, norm_eps,
            )
        elif is_gpu[target]():
            var sl_view = sl_t.ptr.unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]().unsafe_bitcast[Int32]()
            var pool = GdnStatePoolView(
                st_t.ptr.unsafe_bitcast[Float32](),
                sl_view,
                Int32(num_slots),
                Int32(hv),
                Int32(dk),
                Int32(dv),
                True,
            )
            var threads = dv if dv >= dk else dk
            ctx.enqueue_function[gated_delta_chunked_prefill_gpu_kernel](
                qkv_ptr,
                z_ptr,
                a_ptr,
                b_ptr,
                al_ptr,
                dt_ptr,
                nw_ptr,
                pool,
                out_ptr,
                Int64(batch_sz),
                Int64(seq_len),
                Int64(hk),
                Int64(1),
                norm_eps,
                grid_dim=(hv, batch_sz),
                block_dim=(threads,),
            )


@extensibility.register("mate_gdn_state_fold")
struct MateGdnStateFoldOp:
    """MAX 26.7 custom.declare() op for FP32 GDN state-pool speculative ring fold."""
    @staticmethod
    def execute[
        target: StaticString,
    ](
        state: Some[Output & Tensor & TileTensorable],
        k_ring: Some[Input & Tensor & TileTensorable],
        v_ring: Some[Input & Tensor & TileTensorable],
        decay_ring: Some[Input & Tensor & TileTensorable],
        beta_ring: Some[Input & Tensor & TileTensorable],
        n_accept: Some[Input & Tensor & TileTensorable],
        slot_indices: Some[Input & Tensor & TileTensorable],
        ctx: DeviceContext,
    ) raises:
        var st_t = state.to_tile_tensor()
        var kr_t = k_ring.to_tile_tensor()
        var vr_t = v_ring.to_tile_tensor()
        var dr_t = decay_ring.to_tile_tensor()
        var br_t = beta_ring.to_tile_tensor()
        var na_t = n_accept.to_tile_tensor()
        var sl_t = slot_indices.to_tile_tensor()

        var batch_sz = Int(kr_t.dim[0]())
        var ring_len = Int(kr_t.dim[1]())
        var num_slots = Int(st_t.dim[0]())
        var hv = Int(st_t.dim[1]())
        var dk = Int(st_t.dim[2]())
        var dv = Int(st_t.dim[3]())
        if batch_sz == 0 or ring_len == 0 or hv == 0 or dk == 0 or dv == 0:
            return

        var st_ptr = st_t.ptr.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]().unsafe_bitcast[Float32]()
        var kr_ptr = kr_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var vr_ptr = vr_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var dr_ptr = dr_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var br_ptr = br_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Float32]()
        var na_ptr = na_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Int32]()
        var sl_ptr = sl_t.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[ImmutAnyOrigin]().unsafe_bitcast[Int32]()

        comptime if is_cpu[target]():
            _gated_delta_state_fold_cpu(
                kr_ptr, vr_ptr, dr_ptr, br_ptr, na_ptr, st_ptr, sl_ptr,
                batch_sz, num_slots, ring_len, hv, dk, dv, True,
            )
        elif is_gpu[target]():
            var sl_view = sl_t.ptr.unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]().unsafe_bitcast[Int32]()
            var kr_view = kr_t.ptr.unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]().unsafe_bitcast[Float32]()
            var vr_view = vr_t.ptr.unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]().unsafe_bitcast[Float32]()
            var dr_view = dr_t.ptr.unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]().unsafe_bitcast[Float32]()
            var br_view = br_t.ptr.unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]().unsafe_bitcast[Float32]()
            var pool = GdnStatePoolView(
                st_t.ptr.unsafe_bitcast[Float32](),
                sl_view,
                Int32(num_slots),
                Int32(hv),
                Int32(dk),
                Int32(dv),
                True,
            )
            var ring = GdnRingBufferView(
                kr_view, vr_view, dr_view, br_view, Int32(ring_len), Int32(dk), Int32(dv)
            )
            var threads = dv if dv >= dk else dk
            ctx.enqueue_function[gated_delta_state_fold_gpu_kernel](
                ring,
                na_ptr,
                pool,
                Int64(batch_sz),
                Int64(1),
                grid_dim=(hv, batch_sz),
                block_dim=(threads,),
            )
