"""Tests for ExLlamaV3 (EXL3), MLX affine, FP8 block-scaled, and FP4 (MXFP4/NVFP4) importers."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from mate.exl3_import import (
    EXL3_3INST_ADD,
    EXL3_3INST_MULT,
    EXL3_FP16_MASK,
    EXL3_FP16_XOR,
    EXL3_MCG_MULT,
    EXL3_MUL1_BIAS_F16_BITS,
    EXL3_MUL1_MULT,
    EXL3_MUL1_SCALE_F16_BITS,
    EXL3Linear,
    convert_exl3_to_mate,
    decode_exl3_codebook,
    decode_exl3_tiles,
    exl3_codebook_table,
    exl3_tile_permutation,
    fwht_block128,
    pack_exl3_symbols,
    read_exl3_dir,
    reconstruct_exl3_weight,
)
from mate.gguf_import import write_minimal_gguf
from mate.mlx_import import (
    FP4_E2M1_VALUES,
    convert_fp4_to_mate,
    convert_fp8_to_mate,
    convert_mlx_to_mate,
    dequantize_fp8_block_scaled,
    dequantize_mlx_affine,
    dequantize_mxfp4,
    dequantize_nvfp4,
    detect_checkpoint_format,
    pack_fp4_e2m1_nibbles,
    pack_mlx_affine,
)
from mate.moe import RoleQuantPolicy
from mate.quantize import dequantize_matrix, load_checkpoint


def _reference_pack_bitstream_le(q: torch.Tensor, bits: int) -> torch.Tensor:
    """Independent bit-by-bit LSB-first uint32 packer for verifying MLX 2/3/4/6/8-bit unpacking."""
    leading = q.shape[:-1]
    d_dim = q.shape[-1]
    rows = q.reshape(-1, d_dim).to(torch.int64).cpu().numpy()
    n_words = (d_dim * bits) // 32
    out = np.zeros((rows.shape[0], n_words), dtype=np.uint32)
    for r in range(rows.shape[0]):
        bit_pos = 0
        for c in range(d_dim):
            val = int(rows[r, c]) & ((1 << bits) - 1)
            for b in range(bits):
                if (val >> b) & 1:
                    word_idx = bit_pos >> 5
                    bit_off = bit_pos & 31
                    out[r, word_idx] |= np.uint32(1 << bit_off)
                bit_pos += 1
    return torch.from_numpy(out).reshape(*leading, n_words)


def _reference_decode_exl3_tile(trellis_tile: torch.Tensor, codebook: str) -> torch.Tensor:
    """Independent bit-by-bit reference EXL3 single 16x16 tile decoder."""
    words_per_tile = trellis_tile.shape[0]
    bits = words_per_tile // 16
    u16 = (trellis_tile.to(torch.int64) & 0xFFFF).tolist()

    # Step 1: swap adjacent int16 pairs per 32-bit word.
    swapped = []
    for p in range(0, words_per_tile, 2):
        swapped.append(u16[p + 1])
        swapped.append(u16[p])

    # Step 2: expand to 256*bits MSB-first bitstream and read 256 K-bit symbols.
    stream_bits: list[int] = []
    for w in swapped:
        for b in range(15, -1, -1):
            stream_bits.append((w >> b) & 1)

    v: list[int] = []
    for i in range(256):
        sym = 0
        for b in range(bits):
            sym = (sym << 1) | stream_bits[i * bits + b]
        v.append(sym)

    # Step 3: 16-bit tail-biting shift register states s_i.
    states = [0] * 256
    cur = 0
    for lap in range(2):
        for i in range(256):
            cur = ((cur << bits) | v[i]) & 0xFFFF
            if lap == 1:
                states[i] = cur

    # Step 4: map via codebook.
    decoded = decode_exl3_codebook(torch.tensor(states, dtype=torch.int64), codebook=codebook)

    # Step 5: unpermute tensor-core tile order.
    tile = torch.zeros((16, 16), dtype=torch.float32)
    for t in range(32):
        r0 = 2 * (t % 4)
        c0 = t // 4
        coords = (
            (r0, c0),
            (r0 + 1, c0),
            (r0 + 8, c0),
            (r0 + 9, c0),
            (r0, c0 + 8),
            (r0 + 1, c0 + 8),
            (r0 + 8, c0 + 8),
            (r0 + 9, c0 + 8),
        )
        for n, (r, c) in enumerate(coords):
            tile[r, c] = decoded[8 * t + n]
    return tile


def _make_synthetic_exl3_layer(
    k_dim: int,
    n_dim: int,
    bits: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = torch.Generator().manual_seed(seed)
    trellis = torch.randint(
        -32768, 32768, (k_dim // 16, n_dim // 16, 16 * bits), dtype=torch.int16, generator=rng
    )
    suh_signs = torch.where(
        torch.randint(0, 2, (k_dim,), generator=rng) == 0, -1.0, 1.0
    )
    svh_signs = torch.where(
        torch.randint(0, 2, (n_dim,), generator=rng) == 0, -1.0, 1.0
    )
    suh = (suh_signs * (0.2 + 0.1 * torch.rand((k_dim,), generator=rng))).to(torch.float16)
    svh = (svh_signs * (0.15 + 0.1 * torch.rand((n_dim,), generator=rng))).to(torch.float16)
    return trellis, suh, svh


# ---------------------------------------------------------------------------
# EXL3 Tests
# ---------------------------------------------------------------------------


def test_exl3_codebooks_exact():
    sample_states = torch.tensor([0, 1, 7, 255, 1024, 12345, 32768, 65535], dtype=torch.int64)
    s_np = sample_states.numpy().astype(np.uint64)

    # MCG reference
    h_mcg = ((s_np * np.uint64(EXL3_MCG_MULT)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    x_mcg = (h_mcg & np.uint32(EXL3_FP16_MASK)) ^ np.uint32(EXL3_FP16_XOR)
    ref_mcg = (
        (x_mcg & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16)
        + ((x_mcg >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16)
    ).astype(np.float32)
    got_mcg = decode_exl3_codebook(sample_states, "mcg").numpy()
    np.testing.assert_array_equal(got_mcg, ref_mcg)

    # 3INST reference
    h_3i = (
        (s_np * np.uint64(EXL3_3INST_MULT) + np.uint64(EXL3_3INST_ADD)) & np.uint64(0xFFFFFFFF)
    ).astype(np.uint32)
    x_3i = (h_3i & np.uint32(EXL3_FP16_MASK)) ^ np.uint32(EXL3_FP16_XOR)
    ref_3i = (
        (x_3i & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16)
        + ((x_3i >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16)
    ).astype(np.float32)
    got_3i = decode_exl3_codebook(sample_states, "3inst").numpy()
    np.testing.assert_array_equal(got_3i, ref_3i)

    # MUL1 reference (official ExLlamaV3 byte-sum FP16 FMA)
    h_m1 = ((s_np * np.uint64(EXL3_MUL1_MULT)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    bsum = (
        (h_m1 & np.uint32(0xFF))
        + ((h_m1 >> np.uint32(8)) & np.uint32(0xFF))
        + ((h_m1 >> np.uint32(16)) & np.uint32(0xFF))
        + ((h_m1 >> np.uint32(24)) & np.uint32(0xFF))
    )
    u = (np.uint32(0x6400) + bsum).astype(np.uint16).view(np.float16).astype(np.float32)
    a = np.uint16(EXL3_MUL1_SCALE_F16_BITS).view(np.float16).astype(np.float32)
    b = np.uint16(EXL3_MUL1_BIAS_F16_BITS).view(np.float16).astype(np.float32)
    ref_m1 = (a * u + b).astype(np.float16).astype(np.float32)
    got_m1 = decode_exl3_codebook(sample_states, "mul1").numpy()
    np.testing.assert_array_equal(got_m1, ref_m1)

    # Full 65536 table sanity: finite, zero-centered, unit-scale, distinct across codebooks.
    tables = {cb: exl3_codebook_table(cb) for cb in ("mcg", "mul1", "3inst")}
    for cb, tbl in tables.items():
        assert tbl.shape == (65536,)
        assert torch.isfinite(tbl).all()
        assert abs(float(tbl.mean())) < 0.01
        assert 0.9 < float(tbl.std()) < 1.35
    assert not torch.allclose(tables["mcg"], tables["mul1"])
    assert not torch.allclose(tables["mcg"], tables["3inst"])
    assert not torch.allclose(tables["mul1"], tables["3inst"])


@pytest.mark.parametrize("bits", [2, 3, 4, 6])
@pytest.mark.parametrize("codebook", ["mcg", "mul1", "3inst"])
def test_exl3_tile_decode_and_unpermutation(bits: int, codebook: str):
    perm = exl3_tile_permutation()
    assert perm.shape == (256,)
    assert sorted(perm.tolist()) == list(range(256))

    rng = torch.Generator().manual_seed(100 + bits)
    symbols = torch.randint(0, 1 << bits, (2, 3, 256), dtype=torch.int64, generator=rng)
    trellis = pack_exl3_symbols(symbols, bits=bits)
    assert trellis.shape == (2, 3, 16 * bits)
    assert trellis.dtype == torch.int16

    decoded = decode_exl3_tiles(trellis, codebook=codebook)
    assert decoded.shape == (32, 48)

    for kt in range(2):
        for nt in range(3):
            ref_tile = _reference_decode_exl3_tile(trellis[kt, nt], codebook=codebook)
            got_tile = decoded[kt * 16 : (kt + 1) * 16, nt * 16 : (nt + 1) * 16]
            torch.testing.assert_close(got_tile, ref_tile, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("codebook", ["mcg", "mul1", "3inst"])
def test_exl3_linear_forward_backward_parity(codebook: str):
    k_dim, n_dim = 256, 128
    trellis, suh, svh = _make_synthetic_exl3_layer(k_dim, n_dim, bits=4, seed=7)
    rng = torch.Generator().manual_seed(99)
    bias = torch.randn((n_dim,), generator=rng, dtype=torch.float32) * 0.1

    # Force multi-chunk accumulation (tile_chunk=2 -> 32x32 chunks over 256x128).
    layer = EXL3Linear(trellis, suh, svh, codebook=codebook, bias=bias, tile_chunk=2)
    w_dense = layer.dequantize()
    assert w_dense.shape == (n_dim, k_dim)

    # Verify explicit matrix formula W_kn = diag(suh) @ H128 @ C @ H128 @ diag(svh).
    c_mat = decode_exl3_tiles(trellis, codebook=codebook)
    h128 = fwht_block128(torch.eye(128, dtype=torch.float32))
    h_k = torch.block_diag(h128, h128)
    h_n = h128
    w_kn_ref = torch.diag(suh.float()) @ h_k @ c_mat @ h_n @ torch.diag(svh.float())
    torch.testing.assert_close(w_dense, w_kn_ref.T, atol=1e-5, rtol=1e-5)

    # Forward + backward x.grad parity on 3D activations [B, T, K].
    x_data = torch.randn((2, 5, k_dim), generator=rng, dtype=torch.float32)
    grad_out = torch.randn((2, 5, n_dim), generator=rng, dtype=torch.float32)

    x_exl = x_data.clone().requires_grad_(True)
    y_exl = layer(x_exl)
    y_exl.backward(grad_out)

    x_ref = x_data.clone().requires_grad_(True)
    y_ref = F.linear(x_ref, w_dense, bias)
    y_ref.backward(grad_out)

    fwd_err = (y_exl - y_ref).abs().max().item()
    bwd_err = (x_exl.grad - x_ref.grad).abs().max().item()
    assert fwd_err < 1e-4, f"EXL3Linear forward error {fwd_err} >= 1e-4"
    assert bwd_err < 1e-4, f"EXL3Linear backward dX error {bwd_err} >= 1e-4"

    # Also verify bias=None path and weight_bytes accounting.
    layer_nobias = EXL3Linear(trellis, suh, svh, codebook=codebook, bias=None, tile_chunk=2)
    assert layer_nobias.weight_bytes() == trellis.numel() * 2 + (k_dim + n_dim) * 2
    assert (layer_nobias(x_data) - F.linear(x_data, w_dense)).abs().max().item() < 1e-4

    # QLoRA-style wrapper: frozen EXL3Linear base + trainable LoRA A/B receives exact gradients.
    lora_a = nn.Parameter(torch.randn((8, k_dim), generator=rng) * 0.05)
    lora_b = nn.Parameter(torch.randn((n_dim, 8), generator=rng) * 0.05)
    x_q = x_data.clone().requires_grad_(True)
    y_q = layer(x_q) + F.linear(F.linear(x_q, lora_a), lora_b)
    y_q.backward(grad_out)
    assert x_q.grad is not None and lora_a.grad is not None and lora_b.grad is not None
    assert torch.isfinite(x_q.grad).all()
    assert torch.isfinite(lora_a.grad).all() and torch.isfinite(lora_b.grad).all()


def test_exl3_dir_and_convert_to_mate_sharded(tmp_path: Path):
    exl3_dir = tmp_path / "exl3_model"
    exl3_dir.mkdir()

    t_q, suh_q, svh_q = _make_synthetic_exl3_layer(128, 128, bits=4, seed=11)
    t_down, suh_d, svh_d = _make_synthetic_exl3_layer(128, 128, bits=3, seed=12)
    t_up, suh_u, svh_u = _make_synthetic_exl3_layer(128, 128, bits=4, seed=13)
    embed = torch.randn((64, 128), dtype=torch.float32) * 0.02
    norm = torch.ones((128,), dtype=torch.float32)

    shard1 = {
        "model.embed_tokens.weight": embed,
        "model.layers.0.self_attn.q_proj.trellis": t_q,
        "model.layers.0.self_attn.q_proj.suh": suh_q,
        "model.layers.0.self_attn.q_proj.svh": svh_q,
        "model.layers.0.self_attn.q_proj.mcg": torch.tensor([1], dtype=torch.uint32),
    }
    shard2 = {
        "model.layers.0.mlp.down_proj.trellis": t_down,
        "model.layers.0.mlp.down_proj.suh": suh_d,
        "model.layers.0.mlp.down_proj.svh": svh_d,
        "model.layers.0.mlp.down_proj.mul1": torch.tensor([1], dtype=torch.uint32),
        "model.layers.0.mlp.up_proj.trellis": t_up,
        "model.layers.0.mlp.up_proj.suh": suh_u,
        "model.layers.0.mlp.up_proj.svh": svh_u,
        "model.norm.weight": norm,
    }
    save_file(shard1, str(exl3_dir / "model-00001-of-00002.safetensors"))
    save_file(shard2, str(exl3_dir / "model-00002-of-00002.safetensors"))
    weight_map = {k: "model-00001-of-00002.safetensors" for k in shard1}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard2})
    (exl3_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )

    assert detect_checkpoint_format(exl3_dir) == "exl3"

    ckpt = read_exl3_dir(exl3_dir)
    assert set(ckpt.layers.keys()) == {
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.mlp.down_proj",
        "model.layers.0.mlp.up_proj",
    }
    assert ckpt.layers["model.layers.0.self_attn.q_proj"].codebook == "mcg"
    assert ckpt.layers["model.layers.0.mlp.down_proj"].codebook == "mul1"
    assert ckpt.layers["model.layers.0.mlp.up_proj"].codebook == "3inst"
    assert "model.embed_tokens.weight" in ckpt.extra_tensors
    assert "model.norm.weight" in ckpt.extra_tensors

    out_path = tmp_path / "exl3_out.mate.safetensors"
    policy = RoleQuantPolicy(dense_bits=4, trellis_depth=8)
    report = convert_exl3_to_mate(exl3_dir, out_path, policy=policy, mode="mse", seed=0)
    assert report.layers_quantized == 3
    assert report.original_bytes == 3 * 128 * 128 * 2
    assert report.quantized_bytes > 0
    assert detect_checkpoint_format(out_path) == "mate"

    qms, extra, meta = load_checkpoint(out_path)
    assert meta["source_format"] == "exl3"
    assert set(qms.keys()) == {
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.mlp.down_proj",
        "model.layers.0.mlp.up_proj",
    }
    assert extra["model.embed_tokens.weight"].dtype == torch.bfloat16
    assert extra["model.norm.weight"].dtype == torch.float32

    # Reconstructed Mate matrix should closely track the reconstructed EXL3 weight.
    w_exl3 = reconstruct_exl3_weight(t_q, suh_q, svh_q, codebook="mcg")
    w_mate = dequantize_matrix(qms["model.layers.0.self_attn.q_proj"])
    cos = F.cosine_similarity(w_exl3.reshape(1, -1), w_mate.reshape(1, -1)).item()
    assert cos > 0.99


# ---------------------------------------------------------------------------
# MLX Affine Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
@pytest.mark.parametrize("use_bias", [True, False])
def test_mlx_affine_dequantize_roundtrip(bits: int, use_bias: bool):
    group_size = 64
    out_dim, in_dim = 48, 256
    n_groups = in_dim // group_size
    rng = torch.Generator().manual_seed(200 + bits + (10 if use_bias else 0))

    q_int = torch.randint(0, 1 << bits, (out_dim, in_dim), dtype=torch.int64, generator=rng)
    scales = (torch.rand((out_dim, n_groups), generator=rng) * 0.2 + 0.01).to(torch.float16)
    biases = (
        (torch.randn((out_dim, n_groups), generator=rng) * 0.1).to(torch.float16)
        if use_bias
        else None
    )

    packed_fast = pack_mlx_affine(q_int, bits=bits)
    packed_ref = _reference_pack_bitstream_le(q_int, bits=bits)
    assert torch.equal(packed_fast, packed_ref)

    w_ref = q_int.reshape(out_dim, n_groups, group_size).float() * scales.float().unsqueeze(-1)
    if biases is not None:
        w_ref = w_ref + biases.float().unsqueeze(-1)
    w_ref = w_ref.reshape(out_dim, in_dim)

    w_got = dequantize_mlx_affine(packed_ref, scales, biases, bits=bits, group_size=group_size)
    max_err = (w_got - w_ref).abs().max().item()
    assert max_err < 1e-5, f"MLX bits={bits} round-trip error {max_err}"

    # Verify 3D MoE expert stack shape also round-trips cleanly.
    q_3d = torch.randint(0, 1 << bits, (3, 16, 128), dtype=torch.int64, generator=rng)
    sc_3d = (torch.rand((3, 16, 2), generator=rng) * 0.1 + 0.02).to(torch.float16)
    bi_3d = (torch.randn((3, 16, 2), generator=rng) * 0.05).to(torch.float16) if use_bias else None
    p_3d = pack_mlx_affine(q_3d, bits=bits)
    w_3d_ref = q_3d.reshape(3, 16, 2, 64).float() * sc_3d.float().unsqueeze(-1)
    if bi_3d is not None:
        w_3d_ref = w_3d_ref + bi_3d.float().unsqueeze(-1)
    w_3d_got = dequantize_mlx_affine(p_3d, sc_3d, bi_3d, bits=bits, group_size=64)
    assert (w_3d_got - w_3d_ref.reshape(3, 16, 128)).abs().max().item() < 1e-5


def test_mlx_dir_convert_to_mate(tmp_path: Path):
    mlx_dir = tmp_path / "mlx_model"
    mlx_dir.mkdir()
    rng = torch.Generator().manual_seed(303)

    def _quant_layer(rows: int, cols: int, bits: int):
        q = torch.randint(0, 1 << bits, (rows, cols), dtype=torch.int64, generator=rng)
        sc = (torch.rand((rows, cols // 64), generator=rng) * 0.05 + 0.01).to(torch.float16)
        bi = (torch.randn((rows, cols // 64), generator=rng) * 0.05).to(torch.float16)
        return pack_mlx_affine(q, bits=bits), sc, bi

    qw_q, sc_q, bi_q = _quant_layer(128, 128, bits=4)
    qw_d, sc_d, bi_d = _quant_layer(128, 128, bits=6)
    qw_emb, sc_emb, bi_emb = _quant_layer(64, 128, bits=8)
    norm = torch.ones((128,), dtype=torch.float32)

    shard1 = {
        "model.embed_tokens.weight": qw_emb,
        "model.embed_tokens.scales": sc_emb,
        "model.embed_tokens.biases": bi_emb,
        "model.layers.0.self_attn.q_proj.weight": qw_q,
        "model.layers.0.self_attn.q_proj.scales": sc_q,
        "model.layers.0.self_attn.q_proj.biases": bi_q,
    }
    shard2 = {
        "model.layers.0.mlp.down_proj.weight": qw_d,
        "model.layers.0.mlp.down_proj.scales": sc_d,
        "model.layers.0.mlp.down_proj.biases": bi_d,
        "model.norm.weight": norm,
    }
    save_file(shard1, str(mlx_dir / "model-00001-of-00002.safetensors"))
    save_file(shard2, str(mlx_dir / "model-00002-of-00002.safetensors"))
    wmap = {k: "model-00001-of-00002.safetensors" for k in shard1}
    wmap.update({k: "model-00002-of-00002.safetensors" for k in shard2})
    (mlx_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": wmap}), encoding="utf-8"
    )
    (mlx_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "quantization": {"group_size": 64, "bits": 4}}),
        encoding="utf-8",
    )

    assert detect_checkpoint_format(mlx_dir) == "mlx"

    out_path = tmp_path / "mlx_out.mate.safetensors"
    report = convert_mlx_to_mate(
        mlx_dir, out_path, policy=RoleQuantPolicy(dense_bits=4, trellis_depth=8), seed=0
    )
    assert report.layers_quantized == 2
    assert detect_checkpoint_format(out_path) == "mate"

    qms, extra, meta = load_checkpoint(out_path)
    assert meta["source_format"] == "mlx"
    assert set(qms.keys()) == {
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.mlp.down_proj",
    }
    assert extra["model.embed_tokens.weight"].shape == (64, 128)
    assert extra["model.embed_tokens.weight"].dtype == torch.bfloat16
    assert extra["model.norm.weight"].dtype == torch.float32

    w_mlx = dequantize_mlx_affine(qw_d, sc_d, bi_d, bits=6, group_size=64)
    w_mate = dequantize_matrix(qms["model.layers.0.mlp.down_proj"])
    cos = F.cosine_similarity(w_mlx.reshape(1, -1), w_mate.reshape(1, -1)).item()
    assert cos > 0.99


# ---------------------------------------------------------------------------
# FP8 Block-Scaled Tests
# ---------------------------------------------------------------------------


def test_fp8_block_scaled_dequantize_and_convert(tmp_path: Path):
    rng = torch.Generator().manual_seed(404)

    # 2D non-multiple-of-128 edges (200 x 300 with 128x128 blocks -> 2 x 3 scale_inv).
    w_src = torch.randn((200, 300), generator=rng, dtype=torch.float32) * 0.5
    bm, bk = 128, 128
    sm, sk = math.ceil(200 / bm), math.ceil(300 / bk)
    w_fp8 = torch.empty((200, 300), dtype=torch.float8_e4m3fn)
    scale_inv = torch.empty((sm, sk), dtype=torch.float32)
    for bi in range(sm):
        for bj in range(sk):
            r0, r1 = bi * bm, min(200, (bi + 1) * bm)
            c0, c1 = bj * bk, min(300, (bj + 1) * bk)
            blk = w_src[r0:r1, c0:c1]
            s = blk.abs().amax().clamp(min=1e-6) / 448.0
            scale_inv[bi, bj] = s
            w_fp8[r0:r1, c0:c1] = (blk / s).to(torch.float8_e4m3fn)

    w_deq = dequantize_fp8_block_scaled(w_fp8, scale_inv, block_size=(128, 128))
    assert w_deq.shape == (200, 300)
    cos = F.cosine_similarity(w_src.reshape(1, -1), w_deq.reshape(1, -1)).item()
    assert cos > 0.999

    # 3D MoE expert stack FP8 + scalar scale case.
    w3_fp8 = (torch.randn((2, 128, 256), generator=rng) * 0.5).to(torch.float8_e4m3fn)
    sc3 = torch.rand((2, 1, 2), generator=rng) * 0.1 + 0.01
    w3_deq = dequantize_fp8_block_scaled(w3_fp8, sc3, block_size=(128, 128))
    assert w3_deq.shape == (2, 128, 256)
    torch.testing.assert_close(w3_deq[:, :, :128], w3_fp8[:, :, :128].float() * sc3[:, :, :1])
    torch.testing.assert_close(w3_deq[:, :, 128:], w3_fp8[:, :, 128:].float() * sc3[:, :, 1:])

    w_scalar = dequantize_fp8_block_scaled(w_fp8, torch.tensor(0.25))
    torch.testing.assert_close(w_scalar, w_fp8.float() * 0.25)

    # Full directory conversion + format detection.
    fp8_dir = tmp_path / "fp8_model"
    fp8_dir.mkdir()
    w_proj = torch.randn((128, 128), generator=rng) * 0.5
    s_proj = torch.tensor([[w_proj.abs().amax().item() / 448.0]], dtype=torch.float32)
    w_proj_fp8 = (w_proj / s_proj[0, 0]).to(torch.float8_e4m3fn)
    tensors = {
        "model.embed_tokens.weight": torch.randn((64, 128), generator=rng, dtype=torch.float16),
        "model.layers.0.self_attn.q_proj.weight": w_proj_fp8,
        "model.layers.0.self_attn.q_proj.weight_scale_inv": s_proj,
        "model.norm.weight": torch.ones((128,), dtype=torch.float32),
    }
    save_file(tensors, str(fp8_dir / "model.safetensors"))
    (fp8_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v3",
                "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
            }
        ),
        encoding="utf-8",
    )

    assert detect_checkpoint_format(fp8_dir) == "fp8"

    out_path = tmp_path / "fp8_out.mate.safetensors"
    report = convert_fp8_to_mate(
        fp8_dir, out_path, policy=RoleQuantPolicy(dense_bits=4, trellis_depth=8), seed=0
    )
    assert report.layers_quantized == 1
    qms, extra, meta = load_checkpoint(out_path)
    assert meta["source_format"] == "fp8"
    assert "model.layers.0.self_attn.q_proj" in qms
    assert extra["model.embed_tokens.weight"].dtype == torch.bfloat16
    assert extra["model.norm.weight"].dtype == torch.float32

    w_rec = dequantize_matrix(qms["model.layers.0.self_attn.q_proj"])
    assert F.cosine_similarity(w_proj.reshape(1, -1), w_rec.reshape(1, -1)).item() > 0.99


# ---------------------------------------------------------------------------
# FP4 (MXFP4 + NVFP4) and Format Detection Tests
# ---------------------------------------------------------------------------


def test_mxfp4_dequantize_flat_and_blocked():
    rng = torch.Generator().manual_seed(505)
    lut = torch.tensor(FP4_E2M1_VALUES, dtype=torch.float32)

    # Flat packed 2D: [32, 128] -> blocks_u8 [32, 64], scales_e8m0 [32, 4].
    idx_2d = torch.randint(0, 16, (32, 128), dtype=torch.int64, generator=rng)
    packed_2d = pack_fp4_e2m1_nibbles(idx_2d)
    exps_2d = torch.randint(120, 134, (32, 4), dtype=torch.int64, generator=rng).to(torch.uint8)
    ref_2d = (
        lut[idx_2d].reshape(32, 4, 32)
        * torch.pow(2.0, exps_2d.float() - 127.0).unsqueeze(-1)
    ).reshape(32, 128)
    got_2d = dequantize_mxfp4(packed_2d, exps_2d)
    torch.testing.assert_close(got_2d, ref_2d, atol=0.0, rtol=0.0)

    # Blocked gpt-oss 3D MoE layout: [E=3, out=16, num_blocks=4, 16] + [3, 16, 4].
    idx_3d = torch.randint(0, 16, (3, 16, 4, 32), dtype=torch.int64, generator=rng)
    blocks_4d = pack_fp4_e2m1_nibbles(idx_3d)  # [3, 16, 4, 16]
    exps_3d = torch.randint(118, 136, (3, 16, 4), dtype=torch.int64, generator=rng).to(torch.uint8)
    ref_3d = (
        lut[idx_3d] * torch.pow(2.0, exps_3d.float() - 127.0).unsqueeze(-1)
    ).reshape(3, 16, 128)
    got_3d = dequantize_mxfp4(blocks_4d, exps_3d)
    assert got_3d.shape == (3, 16, 128)
    torch.testing.assert_close(got_3d, ref_3d, atol=0.0, rtol=0.0)


def test_nvfp4_dequantize_all_scale_dtypes():
    rng = torch.Generator().manual_seed(606)
    lut = torch.tensor(FP4_E2M1_VALUES, dtype=torch.float32)

    idx = torch.randint(0, 16, (24, 128), dtype=torch.int64, generator=rng)
    packed = pack_fp4_e2m1_nibbles(idx)  # [24, 64]
    sc_fp8 = (torch.rand((24, 8), generator=rng) * 3.0 + 0.25).to(torch.float8_e4m3fn)
    sc_u8 = sc_fp8.view(torch.uint8)
    sc_fp16 = sc_fp8.to(torch.float16)
    s2 = torch.tensor(0.125, dtype=torch.float32)

    ref_no_s2 = (lut[idx].reshape(24, 8, 16) * sc_fp8.float().unsqueeze(-1)).reshape(24, 128)
    ref_with_s2 = ref_no_s2 * 0.125

    torch.testing.assert_close(dequantize_nvfp4(packed, sc_fp8), ref_no_s2, atol=0.0, rtol=0.0)
    torch.testing.assert_close(
        dequantize_nvfp4(packed, sc_fp8, s2), ref_with_s2, atol=1e-6, rtol=1e-6
    )
    torch.testing.assert_close(
        dequantize_nvfp4(packed, sc_u8, 0.125), ref_with_s2, atol=1e-6, rtol=1e-6
    )
    torch.testing.assert_close(
        dequantize_nvfp4(packed, sc_fp16, s2), ref_with_s2, atol=1e-5, rtol=1e-5
    )

    # 3D MoE with per-expert weight_scale_2.
    idx3 = torch.randint(0, 16, (2, 16, 128), dtype=torch.int64, generator=rng)
    p3 = pack_fp4_e2m1_nibbles(idx3)
    sc3 = (torch.rand((2, 16, 8), generator=rng) * 2.0 + 0.5).to(torch.float8_e4m3fn)
    s2_exp = torch.tensor([0.25, 0.5], dtype=torch.float32)
    ref3 = (
        (lut[idx3].reshape(2, 16, 8, 16) * sc3.float().unsqueeze(-1)).reshape(2, 16, 128)
        * s2_exp.reshape(2, 1, 1)
    )
    got3 = dequantize_nvfp4(p3, sc3, s2_exp)
    torch.testing.assert_close(got3, ref3, atol=1e-6, rtol=1e-6)


def test_convert_fp4_to_mate_mxfp4_and_nvfp4(tmp_path: Path):
    rng = torch.Generator().manual_seed(707)

    # --- 1. MXFP4 checkpoint (gpt-oss *_blocks/*_scales 3D MoE + 2D *.weight/*.weight_scale) ---
    mxfp4_dir = tmp_path / "mxfp4_model"
    mxfp4_dir.mkdir()
    idx_moe = torch.randint(0, 16, (2, 64, 4, 32), dtype=torch.int64, generator=rng)
    moe_blocks = pack_fp4_e2m1_nibbles(idx_moe)  # [2, 64, 4, 16]
    moe_scales = torch.randint(123, 129, (2, 64, 4), dtype=torch.int64, generator=rng).to(
        torch.uint8
    )
    idx_attn = torch.randint(0, 16, (128, 128), dtype=torch.int64, generator=rng)
    attn_u8 = pack_fp4_e2m1_nibbles(idx_attn)
    attn_sc = torch.randint(123, 129, (128, 4), dtype=torch.int64, generator=rng).to(torch.uint8)

    save_file(
        {
            "model.embed_tokens.weight": torch.randn((64, 128), generator=rng, dtype=torch.float32),
            "model.layers.0.self_attn.q_proj.weight": attn_u8,
            "model.layers.0.self_attn.q_proj.weight_scale": attn_sc,
            "model.layers.0.mlp.experts.gate_up_proj_blocks": moe_blocks,
            "model.layers.0.mlp.experts.gate_up_proj_scales": moe_scales,
            "model.norm.weight": torch.ones((128,), dtype=torch.float32),
        },
        str(mxfp4_dir / "model.safetensors"),
    )
    assert detect_checkpoint_format(mxfp4_dir) == "mxfp4"

    mxfp4_out = tmp_path / "mxfp4_out.mate.safetensors"
    rep_mx = convert_fp4_to_mate(
        mxfp4_dir, mxfp4_out, policy=RoleQuantPolicy(dense_bits=4, routed_expert_bits=3, trellis_depth=8), seed=0
    )
    assert rep_mx.layers_quantized == 2
    assert rep_mx.by_role["dense"] == 1
    assert rep_mx.by_role["routed_expert"] == 1
    qms_mx, extra_mx, meta_mx = load_checkpoint(mxfp4_out)
    assert meta_mx["source_format"] == "mxfp4"
    assert meta_mx["moe_3d_shapes"]["model.layers.0.mlp.experts.gate_up_proj"] == [2, 64, 128]
    assert extra_mx["model.embed_tokens.weight"].dtype == torch.bfloat16
    assert extra_mx["model.norm.weight"].dtype == torch.float32

    w_attn_ref = dequantize_mxfp4(attn_u8, attn_sc)
    w_attn_rec = dequantize_matrix(qms_mx["model.layers.0.self_attn.q_proj"])
    assert F.cosine_similarity(w_attn_ref.reshape(1, -1), w_attn_rec.reshape(1, -1)).item() > 0.99

    # --- 2. NVFP4 checkpoint (2D + 3D MoE + weight_scale_2 + input_scale) ---
    nvfp4_dir = tmp_path / "nvfp4_model"
    nvfp4_dir.mkdir()
    idx_nv2 = torch.randint(0, 16, (128, 128), dtype=torch.int64, generator=rng)
    nv2_u8 = pack_fp4_e2m1_nibbles(idx_nv2)
    nv2_sc = (torch.rand((128, 8), generator=rng) * 2.0 + 0.5).to(torch.float8_e4m3fn)
    nv2_s2 = torch.tensor(0.25, dtype=torch.float32)

    idx_nv3 = torch.randint(0, 16, (2, 64, 128), dtype=torch.int64, generator=rng)
    nv3_u8 = pack_fp4_e2m1_nibbles(idx_nv3)
    nv3_sc = (torch.rand((2, 64, 8), generator=rng) * 2.0 + 0.5).to(torch.float8_e4m3fn)
    nv3_s2 = torch.tensor([0.2, 0.4], dtype=torch.float32)

    save_file(
        {
            "lm_head.weight": torch.randn((64, 128), generator=rng, dtype=torch.float16),
            "model.layers.0.self_attn.o_proj.weight": nv2_u8,
            "model.layers.0.self_attn.o_proj.weight_scale": nv2_sc,
            "model.layers.0.self_attn.o_proj.weight_scale_2": nv2_s2,
            "model.layers.0.self_attn.o_proj.input_scale": torch.tensor(0.5, dtype=torch.float32),
            "model.layers.0.mlp.experts.down_proj.weight": nv3_u8,
            "model.layers.0.mlp.experts.down_proj.weight_scale": nv3_sc,
            "model.layers.0.mlp.experts.down_proj.weight_scale_2": nv3_s2,
            "model.norm.weight": torch.ones((128,), dtype=torch.float32),
        },
        str(nvfp4_dir / "model.safetensors"),
    )
    assert detect_checkpoint_format(nvfp4_dir) == "nvfp4"

    nvfp4_out = tmp_path / "nvfp4_out.mate.safetensors"
    rep_nv = convert_fp4_to_mate(
        nvfp4_dir, nvfp4_out, policy=RoleQuantPolicy(dense_bits=4, routed_expert_bits=3, trellis_depth=8), seed=1
    )
    assert rep_nv.layers_quantized == 2
    qms_nv, extra_nv, meta_nv = load_checkpoint(nvfp4_out)
    assert meta_nv["source_format"] == "nvfp4"
    assert meta_nv["moe_3d_shapes"]["model.layers.0.mlp.experts.down_proj"] == [2, 64, 128]
    assert extra_nv["lm_head.weight"].dtype == torch.bfloat16
    assert extra_nv["model.norm.weight"].dtype == torch.float32
    assert "model.layers.0.self_attn.o_proj.input_scale" not in extra_nv

    w_nv2_ref = dequantize_nvfp4(nv2_u8, nv2_sc, nv2_s2)
    w_nv2_rec = dequantize_matrix(qms_nv["model.layers.0.self_attn.o_proj"])
    assert F.cosine_similarity(w_nv2_ref.reshape(1, -1), w_nv2_rec.reshape(1, -1)).item() > 0.99


def test_detect_checkpoint_format_all_formats(tmp_path: Path):
    # Plain HF directory
    hf_dir = tmp_path / "hf_plain"
    hf_dir.mkdir()
    save_file({"model.layers.0.weight": torch.randn((16, 16), dtype=torch.bfloat16)}, str(hf_dir / "model.safetensors"))
    assert detect_checkpoint_format(hf_dir) == "hf"

    # GGUF file and directory
    gguf_dir = tmp_path / "gguf_dir"
    gguf_dir.mkdir()
    gguf_path = write_minimal_gguf(
        gguf_dir / "model.gguf",
        tensors={"blk.0.attn_q.weight": (np.zeros((16, 16), dtype=np.float32), 0)},
    )
    assert detect_checkpoint_format(gguf_path) == "gguf"
    assert detect_checkpoint_format(gguf_dir) == "gguf"

    # Dot-style *.blocks/*.scales MXFP4 detection
    mx_dot_dir = tmp_path / "mx_dot"
    mx_dot_dir.mkdir()
    save_file(
        {
            "model.layers.0.mlp.experts.down_proj.blocks": torch.zeros((2, 16, 2, 16), dtype=torch.uint8),
            "model.layers.0.mlp.experts.down_proj.scales": torch.full((2, 16, 2), 127, dtype=torch.uint8),
        },
        str(mx_dot_dir / "model.safetensors"),
    )
    assert detect_checkpoint_format(mx_dot_dir) == "mxfp4"

    # Config-based nvfp4 & mxfp4 detection
    nv_cfg_dir = tmp_path / "nv_cfg"
    nv_cfg_dir.mkdir()
    save_file({"w": torch.zeros((4, 4), dtype=torch.uint8)}, str(nv_cfg_dir / "model.safetensors"))
    (nv_cfg_dir / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}),
        encoding="utf-8",
    )
    assert detect_checkpoint_format(nv_cfg_dir) == "nvfp4"

    mx_cfg_dir = tmp_path / "mx_cfg"
    mx_cfg_dir.mkdir()
    save_file({"w": torch.zeros((4, 4), dtype=torch.uint8)}, str(mx_cfg_dir / "model.safetensors"))
    (mx_cfg_dir / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "mxfp4"}}),
        encoding="utf-8",
    )
    assert detect_checkpoint_format(mx_cfg_dir) == "mxfp4"
