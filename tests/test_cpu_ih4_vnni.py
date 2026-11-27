"""Tests for CPU IH4-VNNI R8 GEMV, persistent CpuThreadPool, fused C-ABI ops, and CpuFastDecodeRunner."""
from __future__ import annotations

import ast
import copy
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from mate._bridge import (
    alloc_aligned_u8,
    build_ih4_u7_luts,
    cpu_arena_create,
    cpu_arena_destroy,
    cpu_fused_res_rmsnorm_fwht_i16_xsum,
    cpu_fused_swiglu_fwht_i16_xsum,
    cpu_fwht_quant_i16_xsum,
    cpu_pool_create,
    cpu_pool_destroy,
    cpu_prefer_u7_lut,
    cpu_r4kv_decode_attn_m,
    cpu_suffix_speculate,
    get_lib,
    ih4_cpu_gemv_r8,
    ih4_cpu_gemv_u7,
    np_ptr,
    repack_cptc_r8,
    repack_cptc_r8_size,
    repack_cptc_u7_row_size,
    repack_cptc_u7_rows,
)
from mate._hadamard import _hadamard_matrix
from mate.cpu_runner import CpuFastDecodeRunner
from mate.cptc import IH4_DP4A_A0, IH4_DP4A_A1, IH4_DP4A_INV_SCALE, decode_state_table, make_codebook
from mate.hf import quantize_model
from mate.linear import TrellisLinear
from mate.moe import RoleQuantPolicy
from mate.quantize import quantize_matrix


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0 if float(np.linalg.norm(af - bf)) == 0.0 else 0.0
    return float(np.dot(af, bf) / denom)


def _ref_fwht_blocks(x: np.ndarray, block_size: int) -> np.ndarray:
    h = np.asarray(_hadamard_matrix(block_size), dtype=np.float32)
    orig = x.shape
    blk = x.reshape(-1, block_size)
    return (blk @ h).reshape(orig)


def _ref_quant_i16_xsum(x_rot: np.ndarray, block_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m, k = x_rot.shape
    ng = k // block_size
    blk = x_rot.reshape(m, ng, block_size)
    amax = np.max(np.abs(blk), axis=-1)
    safe = amax > 1e-8
    scales = np.where(safe, amax / np.float32(127.0), np.float32(1.0)).astype(np.float32)
    inv = np.where(safe, np.float32(127.0) / np.where(safe, amax, np.float32(1.0)), np.float32(0.0))
    # Match Mojo round-half-away-from-zero behavior for symmetric quantization.
    scaled = blk * inv[..., None]
    q = np.clip(np.trunc(scaled + np.copysign(0.5, scaled)), -127, 127).astype(np.int16)
    x_sum = q.sum(axis=-1, dtype=np.int32)
    return q.reshape(m, k), scales, x_sum


def _quantize_ih4_model(
    model: nn.Module,
    bits: int = 3,
    trellis_depth: int = 10,
    quantize_head: bool = False,
) -> nn.Module:
    import os

    q_model = copy.deepcopy(model).eval()
    policy = RoleQuantPolicy(dense_bits=bits, trellis_depth=trellis_depth)
    prev = os.environ.get("MATE_CPTC_IH4")
    os.environ["MATE_CPTC_IH4"] = "1"
    try:
        quantize_model(q_model, policy=policy, mode="mse", seed=13)
    finally:
        if prev is None:
            os.environ.pop("MATE_CPTC_IH4", None)
        else:
            os.environ["MATE_CPTC_IH4"] = prev
    if quantize_head and isinstance(q_model.lm_head, nn.Linear):
        qm = quantize_matrix(
            q_model.lm_head.weight.data,
            bits=bits,
            trellis_depth=trellis_depth,
            mode="mse",
            poly_alu=True,
            seed=777,
            role="head",
        )
        q_model.lm_head = TrellisLinear(qm, bias=q_model.lm_head.bias)
    return q_model.eval()


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("subspace_dim", [64, 128])
@pytest.mark.parametrize("batch_m", [1, 2, 3, 4, 7, 8])
def test_ih4_r8_gemv_exact_parity_1t_and_pool(bits: int, subspace_dim: int, batch_m: int) -> None:
    rng = np.random.default_rng(100 + bits * 17 + subspace_dim + batch_m)
    in_k = 192 if subspace_dim == 64 else 256
    # Use non-multiple of 8*tile_rows to exercise tail super-block lanes.
    out_n = 75 if subspace_dim == 128 else 77
    depth = 10

    w_f32 = torch.from_numpy(rng.standard_normal((out_n, in_k)).astype(np.float32))
    qm = quantize_matrix(
        w_f32, bits=bits, trellis_depth=depth, mode="mse",
        subspace_dim=subspace_dim, poly_alu=True, seed=5,
    )
    assert qm.subspace_dim == subspace_dim
    lin = TrellisLinear(qm)

    tile_rows = 256 // subspace_dim
    n_blocks = (out_n + tile_rows - 1) // tile_rows
    n_groups = in_k // subspace_dim

    req_sz = repack_cptc_r8_size(n_blocks, n_groups, bits)
    assert req_sz > 0 and req_sz % 64 == 0
    r8 = repack_cptc_r8(qm.packed.numpy(), n_blocks, n_groups, bits, depth)
    assert int(r8.ctypes.data) % 64 == 0
    ts = qm.tile_scales.numpy().astype(np.float32)
    signs = qm.signs_in.numpy().astype(np.int8)

    x_np = rng.standard_normal((batch_m, in_k)).astype(np.float32)
    x_i16, x_sc, x_sum = cpu_fwht_quant_i16_xsum(x_np, signs, subspace_dim=subspace_dim)

    y_1t = ih4_cpu_gemv_r8(
        r8, ts, x_i16, x_sc, x_sum, out_n, in_k, bits, depth,
        a0=qm.a0, a1=qm.a1, inv_scale=IH4_DP4A_INV_SCALE,
        subspace_dim=subspace_dim, pool_ptr=0, num_threads=1,
    )

    pool = cpu_pool_create(2)
    try:
        y_pool = ih4_cpu_gemv_r8(
            r8, ts, x_i16, x_sc, x_sum, out_n, in_k, bits, depth,
            a0=qm.a0, a1=qm.a1, inv_scale=IH4_DP4A_INV_SCALE,
            subspace_dim=subspace_dim, pool_ptr=pool,
        )
    finally:
        cpu_pool_destroy(pool)

    # Persistent pool must be bit-identical to single-threaded execution.
    np.testing.assert_array_equal(y_1t, y_pool)

    # Compare against exact algebraic Int16-input reference using dequantized rotated weights.
    w_deq = lin.dequantize().numpy().astype(np.float32)
    x_rot_deq = (x_i16.reshape(batch_m, n_groups, subspace_dim).astype(np.float32) * x_sc[..., None]).reshape(
        batch_m, in_k
    )
    w_rot = _ref_fwht_blocks(w_deq * signs[None, :].astype(np.float32), subspace_dim)
    y_exact_i16 = x_rot_deq @ w_rot.T
    np.testing.assert_allclose(y_1t, y_exact_i16, rtol=1e-4, atol=2e-4)

    # Compare against full-precision TrellisLinear forward.
    with torch.no_grad():
        y_ref = lin(torch.from_numpy(x_np)).numpy()
    assert _cos_sim(y_1t, y_ref) > 0.9995


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("subspace_dim", [64, 128])
@pytest.mark.parametrize("batch_m", [1, 2, 4, 7, 8])
def test_ih4_u7_gemv_parity_1t_and_pool(bits: int, subspace_dim: int, batch_m: int) -> None:
    rng = np.random.default_rng(200 + bits * 19 + subspace_dim + batch_m)
    in_k = 192 if subspace_dim == 64 else 256
    out_n = 75 if subspace_dim == 128 else 77
    depth = 10

    w_f32 = torch.from_numpy(rng.standard_normal((out_n, in_k)).astype(np.float32))
    qm = quantize_matrix(
        w_f32, bits=bits, trellis_depth=depth, mode="mse",
        subspace_dim=subspace_dim, poly_alu=True, seed=9,
    )
    assert qm.subspace_dim == subspace_dim
    lin = TrellisLinear(qm)

    tile_rows = 256 // subspace_dim
    n_blocks = (out_n + tile_rows - 1) // tile_rows
    n_groups = in_k // subspace_dim

    req_sz = repack_cptc_u7_row_size(n_blocks, n_groups, bits)
    assert req_sz > 0 and req_sz % 64 == 0
    u7 = repack_cptc_u7_rows(qm.packed.numpy(), n_blocks, n_groups, bits, depth)
    assert int(u7.ctypes.data) % 64 == 0
    ts = qm.tile_scales.numpy().astype(np.float32)
    signs = qm.signs_in.numpy().astype(np.int8)
    luts = build_ih4_u7_luts(qm.a0, qm.a1)

    x_np = rng.standard_normal((batch_m, in_k)).astype(np.float32)
    x_i16, x_sc, x_sum = cpu_fwht_quant_i16_xsum(x_np, signs, subspace_dim=subspace_dim)

    y_1t = ih4_cpu_gemv_u7(
        u7, ts, x_i16, x_sc, x_sum, out_n, in_k, bits, depth,
        a0=qm.a0, a1=qm.a1, inv_scale=IH4_DP4A_INV_SCALE,
        subspace_dim=subspace_dim, pool_ptr=0, num_threads=1, luts=luts,
    )

    pool = cpu_pool_create(2)
    try:
        y_pool = ih4_cpu_gemv_u7(
            u7, ts, x_i16, x_sc, x_sum, out_n, in_k, bits, depth,
            a0=qm.a0, a1=qm.a1, inv_scale=IH4_DP4A_INV_SCALE,
            subspace_dim=subspace_dim, pool_ptr=pool, luts=luts,
        )
    finally:
        cpu_pool_destroy(pool)

    # Persistent pool must be bit-identical to single-threaded execution.
    np.testing.assert_array_equal(y_1t, y_pool)

    # Verify M=1 execution matches batched M execution (proves M=1 ALU-u7 == pair_u7).
    if batch_m > 1:
        y_m1_stack = np.vstack([
            ih4_cpu_gemv_u7(
                u7, ts, x_i16[i : i + 1], x_sc[i : i + 1], x_sum[i : i + 1],
                out_n, in_k, bits, depth,
                a0=qm.a0, a1=qm.a1, inv_scale=IH4_DP4A_INV_SCALE,
                subspace_dim=subspace_dim, pool_ptr=0, num_threads=1, luts=luts,
            )
            for i in range(batch_m)
        ])
        np.testing.assert_allclose(y_1t, y_m1_stack, rtol=1e-5, atol=1e-5)

    # Compare against exact FP32 rotated-weight reference (u7 quantization error < 2e-4 cosine).
    w_deq = lin.dequantize().numpy().astype(np.float32)
    x_rot_deq = (x_i16.reshape(batch_m, n_groups, subspace_dim).astype(np.float32) * x_sc[..., None]).reshape(
        batch_m, in_k
    )
    w_rot = _ref_fwht_blocks(w_deq * signs[None, :].astype(np.float32), subspace_dim)
    y_exact_i16 = x_rot_deq @ w_rot.T
    assert _cos_sim(y_1t, y_exact_i16) > 0.9998

    with torch.no_grad():
        y_ref = lin(torch.from_numpy(x_np)).numpy()
    assert _cos_sim(y_1t, y_ref) > 0.9995


@pytest.mark.parametrize("has_residual", [False, True])
@pytest.mark.parametrize("weight_offset", [0.0, 1.0])
def test_fused_res_rmsnorm_fwht_i16_xsum_c_abi(has_residual: bool, weight_offset: float) -> None:
    rng = np.random.default_rng(7)
    m, dim, grp = 4, 256, 128
    eps = 1e-6
    h0 = rng.standard_normal((m, dim)).astype(np.float32)
    res = rng.standard_normal((m, dim)).astype(np.float32)
    nw = rng.uniform(0.5, 1.5, size=(dim,)).astype(np.float32)
    signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=(dim,))

    h_io = h0.copy()
    q_i16, sc, xsum = cpu_fused_res_rmsnorm_fwht_i16_xsum(
        h_io, res if has_residual else None, nw, signs, grp, eps, weight_offset=weight_offset
    )

    expected_h = (h0 + res) if has_residual else h0
    np.testing.assert_allclose(h_io, expected_h, rtol=1e-5, atol=1e-6)

    rstd = 1.0 / np.sqrt(np.mean(expected_h * expected_h, axis=-1, keepdims=True) + eps)
    normed = expected_h * rstd * (nw + weight_offset)[None, :]
    rot = _ref_fwht_blocks(normed * signs[None, :].astype(np.float32), grp)
    q_ref, sc_ref, sum_ref = _ref_quant_i16_xsum(rot, grp)

    np.testing.assert_allclose(sc, sc_ref, rtol=1e-5, atol=1e-6)
    # Allow at most 1 LSB quantization tie difference on rounding boundary.
    assert int(np.max(np.abs(q_i16.astype(np.int32) - q_ref.astype(np.int32)))) <= 1
    np.testing.assert_array_equal(xsum, q_i16.reshape(m, dim // grp, grp).sum(axis=-1, dtype=np.int32))


def test_fused_swiglu_fwht_i16_xsum_c_abi() -> None:
    rng = np.random.default_rng(19)
    m, inter, grp = 3, 256, 128
    gate_up = rng.standard_normal((m, 2 * inter)).astype(np.float32)
    signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=(inter,))

    # Test strided view matching fused Gate+Up buffer layout.
    lib = get_lib()
    out_i16 = np.empty((m, inter), dtype=np.int16)
    out_sc = np.empty((m, inter // grp), dtype=np.float32)
    out_sum = np.empty((m, inter // grp), dtype=np.int32)
    lib.mate_cpu_fused_swiglu_fwht_i16_xsum(
        np_ptr(gate_up),
        np_ptr(gate_up) + inter * 4,
        np_ptr(signs),
        np_ptr(out_i16),
        np_ptr(out_sc),
        np_ptr(out_sum),
        m,
        inter,
        grp,
        2 * inter,
        1,
    )

    g = gate_up[:, :inter]
    u = gate_up[:, inter:]
    mid = (g / (1.0 + np.exp(-g))) * u
    rot = _ref_fwht_blocks(mid * signs[None, :].astype(np.float32), grp)
    q_ref, sc_ref, _ = _ref_quant_i16_xsum(rot, grp)
    np.testing.assert_allclose(out_sc, sc_ref, rtol=1e-4, atol=1e-5)
    assert int(np.max(np.abs(out_i16.astype(np.int32) - q_ref.astype(np.int32)))) <= 1
    np.testing.assert_array_equal(out_sum, out_i16.reshape(m, inter // grp, grp).sum(axis=-1, dtype=np.int32))


def test_r4kv_decode_attn_m_direct_quant_and_pool() -> None:
    rng = np.random.default_rng(23)
    n_qh, n_kvh, hd, max_seq, seq_len, m = 8, 2, 128, 32, 12, 4
    start_pos = seq_len - m

    q_raw = rng.standard_normal((m, n_qh, hd)).astype(np.float32)
    k_raw = rng.standard_normal((seq_len, n_kvh, hd)).astype(np.float32)
    v_raw = rng.standard_normal((seq_len, n_kvh, hd)).astype(np.float32)

    kp = np.zeros((n_kvh, max_seq, hd // 2), dtype=np.uint8)
    ks = np.zeros((n_kvh, max_seq, hd // 32), dtype=np.float16)
    vp = np.zeros((n_kvh, max_seq, hd // 2), dtype=np.uint8)
    vs = np.zeros((n_kvh, max_seq, hd // 32), dtype=np.float16)
    q_rot = np.empty((n_qh, m, hd), dtype=np.float32)
    cos_c = np.ones((max_seq, hd), dtype=np.float32)
    sin_c = np.zeros((max_seq, hd), dtype=np.float32)
    dummy_nw = np.ones((hd,), dtype=np.float32)

    lib = get_lib()
    # Pack prefix [0 .. start_pos-1] then active M tokens [start_pos .. seq_len-1].
    q_dummy = np.zeros((start_pos, n_qh, hd), dtype=np.float32)
    q_rot_pre = np.empty((n_qh, start_pos, hd), dtype=np.float32)
    lib.mate_cpu_fused_qk_norm_rope_r4_pack(
        np_ptr(q_dummy), np_ptr(np.ascontiguousarray(k_raw[:start_pos])), np_ptr(np.ascontiguousarray(v_raw[:start_pos])),
        np_ptr(dummy_nw), np_ptr(dummy_nw), np_ptr(cos_c), np_ptr(sin_c),
        np_ptr(q_rot_pre), np_ptr(kp), np_ptr(ks), np_ptr(vp), np_ptr(vs),
        0, start_pos, n_qh, n_kvh, hd, hd, max_seq, 1e-6, 0.0, 0, 0, 0, 1, 0, 0, 0,
    )
    lib.mate_cpu_fused_qk_norm_rope_r4_pack(
        np_ptr(np.ascontiguousarray(q_raw)),
        np_ptr(np.ascontiguousarray(k_raw[start_pos:])),
        np_ptr(np.ascontiguousarray(v_raw[start_pos:])),
        np_ptr(dummy_nw), np_ptr(dummy_nw), np_ptr(cos_c), np_ptr(sin_c),
        np_ptr(q_rot), np_ptr(kp), np_ptr(ks), np_ptr(vp), np_ptr(vs),
        start_pos, m, n_qh, n_kvh, hd, hd, max_seq, 1e-6, 0.0, 0, 0, 0, 1, 0, 0, 0,
    )

    attn_scale = float(1.0 / np.sqrt(hd))
    pool = cpu_pool_create(2)
    try:
        out_f32_1t = cpu_r4kv_decode_attn_m(
            q_rot, kp, ks, vp, vs, n_qh, n_kvh, hd, seq_len, max_seq, m, attn_scale,
            q_is_rotated=True, quantize_out=False, pool_ptr=0, num_threads=1,
        )
        out_f32_pool = cpu_r4kv_decode_attn_m(
            q_rot, kp, ks, vp, vs, n_qh, n_kvh, hd, seq_len, max_seq, m, attn_scale,
            q_is_rotated=True, quantize_out=False, pool_ptr=pool,
        )
        o_signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=(n_qh * hd,))
        q_i16, q_sc, q_sum = cpu_r4kv_decode_attn_m(
            q_rot, kp, ks, vp, vs, n_qh, n_kvh, hd, seq_len, max_seq, m, attn_scale,
            q_is_rotated=True, quantize_out=True, o_signs=o_signs, o_subspace_dim=128, pool_ptr=pool,
        )
    finally:
        cpu_pool_destroy(pool)

    np.testing.assert_array_equal(out_f32_1t, out_f32_pool)

    # Reference causal GQA attention in FP32.
    q_t = torch.from_numpy(q_raw).transpose(0, 1).unsqueeze(0)  # [1, n_qh, m, hd]
    k_t = torch.from_numpy(k_raw).transpose(0, 1).unsqueeze(0)  # [1, n_kvh, seq, hd]
    v_t = torch.from_numpy(v_raw).transpose(0, 1).unsqueeze(0)
    q_pos = torch.arange(start_pos, seq_len).unsqueeze(1)
    k_pos = torch.arange(seq_len).unsqueeze(0)
    mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
    ref = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=mask, scale=attn_scale, enable_gqa=True)
    ref_np = ref.squeeze(0).transpose(0, 1).reshape(m, n_qh * hd).numpy()
    assert _cos_sim(out_f32_1t, ref_np) > 0.99

    # Direct quantize_out must match post-hoc fwht_quant_i16_xsum on out_f32.
    ref_i16, ref_sc, ref_sum = cpu_fwht_quant_i16_xsum(out_f32_1t, o_signs, subspace_dim=128)
    np.testing.assert_allclose(q_sc, ref_sc, rtol=1e-4, atol=1e-5)
    assert int(np.max(np.abs(q_i16.astype(np.int32) - ref_i16.astype(np.int32)))) <= 1
    np.testing.assert_array_equal(q_sum, q_i16.reshape(m, n_qh, hd).sum(axis=-1, dtype=np.int32))


def test_suffix_speculate_c_abi() -> None:
    hist = np.array([10, 20, 30, 40, 50, 60, 70, 20, 30, 40], dtype=np.int32)
    draft = cpu_suffix_speculate(hist, max_draft=4, min_match_len=2, max_ngram=16)
    np.testing.assert_array_equal(draft, np.array([50, 60, 70, 20], dtype=np.int32))

    unseen = np.array([1, 2, 3, 4, 5, 6], dtype=np.int32)
    empty = cpu_suffix_speculate(unseen, max_draft=4, min_match_len=2)
    assert empty.size == 0


def test_pool_and_arena_lifecycle() -> None:
    pool = cpu_pool_create(0)
    arena = cpu_arena_create(8, 256, 512, 512, 1024, 128)
    assert pool != 0
    assert arena != 0
    cpu_arena_destroy(arena)
    cpu_pool_destroy(pool)


def _make_tiny_llama(seed: int = 11, hidden: int = 128, head_dim: int = 64) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=hidden,
        intermediate_size=hidden * 2,
        num_hidden_layers=2,
        num_attention_heads=hidden // head_dim,
        num_key_value_heads=max(1, (hidden // head_dim) // 2),
        max_position_embeddings=256,
    )
    model = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        model.model.embed_tokens.weight.mul_(5.0)
    return model


def _make_tiny_qwen3(seed: int = 17, hidden: int = 128, head_dim: int = 128) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    n_heads = max(2, hidden // head_dim)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=hidden,
        intermediate_size=hidden * 2,
        num_hidden_layers=2,
        num_attention_heads=n_heads,
        num_key_value_heads=max(1, n_heads // 2),
        head_dim=head_dim,
        max_position_embeddings=256,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    with torch.no_grad():
        model.model.embed_tokens.weight.mul_(5.0)
        for layer in model.model.layers:
            layer.self_attn.q_norm.weight.copy_(0.5 + torch.rand_like(layer.self_attn.q_norm.weight))
            layer.self_attn.k_norm.weight.copy_(0.5 + torch.rand_like(layer.self_attn.k_norm.weight))
    return model


def _make_tiny_qwen2(seed: int = 29, hidden: int = 128) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=hidden,
        intermediate_size=hidden * 2,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    with torch.no_grad():
        model.model.embed_tokens.weight.mul_(5.0)
        for layer in model.model.layers:
            layer.self_attn.q_proj.bias.uniform_(-0.2, 0.2)
            layer.self_attn.k_proj.bias.uniform_(-0.2, 0.2)
            layer.self_attn.v_proj.bias.uniform_(-0.2, 0.2)
    return model


def test_single_transformer_layer_c_abi_exact_parity() -> None:
    """Verify mate_cpu_transformer_layer_m matches HF layer 0 on identical R4KV attention."""
    q_model = _quantize_ih4_model(_make_tiny_qwen3(seed=31, hidden=128, head_dim=128), bits=3, trellis_depth=10)
    prompt = [5, 17, 42, 9]
    with torch.no_grad():
        h_in = q_model.model.embed_tokens(torch.tensor([prompt], dtype=torch.long))
        pos_ids = torch.arange(len(prompt)).unsqueeze(0)
        cos, sin = q_model.model.rotary_emb(h_in, pos_ids)
        l0_out = q_model.model.layers[0](h_in, position_embeddings=(cos, sin))
        hf_l0 = (l0_out[0] if isinstance(l0_out, tuple) else l0_out)[0].numpy()

    with CpuFastDecodeRunner(q_model, max_seq_len=64, m_max=4, num_threads=2, use_u7_lut=False) as runner:
        h_cpu = h_in[0].numpy().astype(np.float32).copy()
        runner._lib.mate_cpu_transformer_layer_m(
            np_ptr(h_cpu),
            int(runner._in_norm_w_ptrs[0]),
            int(runner._post_norm_w_ptrs[0]),
            int(runner._q_norm_w_ptrs[0]),
            int(runner._k_norm_w_ptrs[0]),
            int(runner._qkv_r8_ptrs[0]),
            int(runner._qkv_ts_ptrs[0]),
            int(runner._qkv_signs_ptrs[0]),
            int(runner._qkv_bias_ptrs[0]),
            int(runner._o_r8_ptrs[0]),
            int(runner._o_ts_ptrs[0]),
            int(runner._o_signs_ptrs[0]),
            int(runner._o_bias_ptrs[0]),
            int(runner._gu_r8_ptrs[0]),
            int(runner._gu_ts_ptrs[0]),
            int(runner._gu_signs_ptrs[0]),
            int(runner._gu_bias_ptrs[0]),
            int(runner._down_r8_ptrs[0]),
            int(runner._down_ts_ptrs[0]),
            int(runner._down_signs_ptrs[0]),
            int(runner._down_bias_ptrs[0]),
            int(runner._kv_k_packed_ptrs[0]),
            int(runner._kv_k_scales_ptrs[0]),
            int(runner._kv_v_packed_ptrs[0]),
            int(runner._kv_v_scales_ptrs[0]),
            0,  # Exercise on-the-fly rope_theta fallback (null cos/sin cache).
            0,
            len(prompt),
            0,
            runner.max_seq_len,
            runner.hidden_dim,
            runner.q_dim,
            runner.kv_dim,
            runner.inter_dim,
            runner.n_heads,
            runner.n_kv_heads,
            runner.head_dim,
            runner.rope_dim,
            runner.bits,
            runner.trellis_depth,
            runner.a0,
            runner.a1,
            float(runner.inv_scale),
            runner.subspace_dim,
            runner.o_subspace_dim,
            runner.down_subspace_dim,
            float(runner.rms_eps),
            float(runner.rope_theta),
            0,
            float(runner.weight_offset),
            runner.pool_ptr,
            runner.arena_ptr,
        )
    assert _cos_sim(h_cpu, hf_l0) > 0.985


@pytest.mark.parametrize(
    "builder,quantize_head",
    [
        (lambda: _make_tiny_llama(seed=11, hidden=128, head_dim=64), False),
        (lambda: _make_tiny_llama(seed=12, hidden=128, head_dim=64), True),
        (lambda: _make_tiny_qwen3(seed=17, hidden=128, head_dim=128), True),
        (lambda: _make_tiny_qwen2(seed=29, hidden=128), False),
    ],
)
def test_cpu_runner_whole_model_parity_vs_hf(builder, quantize_head: bool) -> None:
    base_model = builder()
    q_model = _quantize_ih4_model(base_model, bits=3, trellis_depth=10, quantize_head=quantize_head)

    prompt = [5, 17, 42, 9, 63, 17, 42, 9, 12, 31, 8]
    prompt_t = torch.tensor([prompt], dtype=torch.long)

    with torch.no_grad():
        hf_out = q_model(input_ids=prompt_t, use_cache=True)
        hf_logits = hf_out.logits[0].numpy().astype(np.float32)

    # Use m_max=4 to exercise multi-chunk causal prefill (len=11 > 4) and M=1..4 decode.
    with CpuFastDecodeRunner(q_model, max_seq_len=128, m_max=4, num_threads=2) as runner:
        assert runner.use_u7_lut == cpu_prefer_u7_lut()
        cpu_logits = runner.forward_tokens(prompt, pos=0)
        assert cpu_logits.shape == hf_logits.shape
        assert _cos_sim(cpu_logits, hf_logits) > 0.96
        assert _cos_sim(cpu_logits[-1], hf_logits[-1]) > 0.96

        # Autoregressive decode step parity vs HF (4-bit R4KV vs FP32 KV across 2 layers).
        next_tok = int(np.argmax(hf_logits[-1]))
        cpu_step = runner.forward_tokens([next_tok], pos=len(prompt))
        with torch.no_grad():
            past = getattr(hf_out, "cache", None) or hf_out.past_key_values
            kw = {"cache": past} if hasattr(hf_out, "cache") and hf_out.cache is not None else {"past_key_values": past}
            hf_step_out = q_model(
                input_ids=torch.tensor([[next_tok]], dtype=torch.long),
                use_cache=True,
                **kw,
            )
            hf_step = hf_step_out.logits[0].numpy().astype(np.float32)
        assert _cos_sim(cpu_step, hf_step) > 0.90

        # Verify last_only=True prefill matches final token logits of full forward_tokens.
        runner.reset()
        last_logits = runner.forward_tokens(prompt, pos=0, last_only=True)
        assert last_logits.shape == (1, runner.vocab_size)
        np.testing.assert_allclose(last_logits[0], cpu_logits[-1], rtol=1e-5, atol=1e-5)

        # Verify M=1 sequential forward matches chunked M=4 forward closely.
        runner.reset()
        seq_logits = np.vstack([runner.forward_tokens([tok], pos=i) for i, tok in enumerate(prompt)])
        np.testing.assert_allclose(cpu_logits, seq_logits, rtol=1e-4, atol=2e-4)

        # Verify suffix speculation greedy decode matches raw M=1 greedy decode token-for-token.
        rep_prompt = [3, 11, 22, 33, 44, 11, 22, 33, 44, 11, 22]
        toks_m1 = runner.generate(rep_prompt, max_new_tokens=16, use_suffix_spec=False)
        toks_spec = runner.generate(rep_prompt, max_new_tokens=16, use_suffix_spec=True, max_draft=4)
        assert len(toks_m1) == 16
        assert toks_spec == toks_m1

    # Double close must be a safe no-op.
    runner.close()


def test_mate_package_has_zero_import_cycles() -> None:
    pkg_dir = Path(__file__).resolve().parent.parent / "mate"
    modules = {p.stem: p for p in pkg_dir.glob("*.py") if p.stem != "__init__"}
    graph: dict[str, set[str]] = {m: set() for m in modules}

    for mod, path in modules.items():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                target = node.module.split(".")[0]
                if target in modules and target != mod:
                    graph[mod].add(target)
            elif isinstance(node, ast.ImportFrom) and node.level == 1 and node.module is None:
                for alias in node.names:
                    if alias.name in modules and alias.name != mod:
                        graph[mod].add(alias.name)

    # Tarjan strongly connected components.
    index = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal index
        indices[v] = index
        lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)
        for w in graph[v]:
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1:
                sccs.append(comp)

    for node in sorted(graph):
        if node not in indices:
            strongconnect(node)

    assert sccs == [], f"import cycle(s) detected in mate package: {sccs}"


@pytest.mark.parametrize("bits,exact_cap,beam1_cap", [(2, 0.35, 0.45), (3, 0.20, 0.25), (4, 0.12, 0.16)])
@pytest.mark.parametrize("beam_width", [0, 1])
def test_ih4_cpu_viterbi_encode_decode_and_backward_parity(
    bits: int, exact_cap: float, beam1_cap: float, beam_width: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MATE_CPTC_IH4", "1")
    torch.manual_seed(13 + bits * 7 + beam_width)
    src = torch.nn.Linear(128, 64, bias=False)
    with torch.no_grad():
        src.weight.normal_(0.0, 0.05)
    w_ref = src.weight.detach()
    max_rel_err = exact_cap if beam_width == 0 else beam1_cap

    for compute_mode in ("fp32", "int8"):
        lin = TrellisLinear.from_linear(
            src,
            bits=bits,
            trellis_depth=8,
            beam_width=beam_width,
            seed=41,
            compute_mode=compute_mode,
        )
        w_deq = lin.dequantize()
        rel_err = float((w_deq - w_ref).norm() / w_ref.norm())
        assert rel_err < max_rel_err, f"bits={bits} beam={beam_width} mode={compute_mode} rel_err={rel_err:.4f}"

        x = torch.randn(3, 128, dtype=torch.float32, requires_grad=True)
        y = lin(x)
        y_ref = F.linear(x.detach(), w_deq)
        assert torch.allclose(y.detach(), y_ref, rtol=1e-4, atol=2e-4)

        dy = torch.randn_like(y)
        y.backward(dy)
        assert x.grad is not None
        dx_ref = dy @ w_deq
        assert torch.allclose(x.grad, dx_ref, rtol=1e-4, atol=2e-4)

