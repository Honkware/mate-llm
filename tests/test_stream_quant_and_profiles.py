"""Tests for 1-shard streaming quantizer, mixed-bit profiles, NGQ2 slabs, experts.mate, and frontier GGUF mappings."""
from __future__ import annotations

import json
from pathlib import Path
import tracemalloc

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from mate.gguf_import import (
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    detect_gguf_architecture,
    extract_gguf_arch_metadata,
    map_gguf_tensor_name,
    map_gguf_tensor_names,
    quantize_gguf_to_mate,
    write_minimal_gguf,
)
from mate.hybrid_decode import LoopExecutionConfig
from mate.mlx_import import FP4_E2M1_VALUES, pack_fp4_e2m1_nibbles
from mate.moe import RoleQuantPolicy
from mate.quantize import dequantize_matrix, load_checkpoint
from mate.stream_quant import (
    EXPERTS_MATE_ALIGNMENT,
    NGQ2_ALIGNMENT,
    NGQ2SlabWriter,
    QUANT_PROFILES,
    _find_companion_scales,
    _find_modelopt_outer_scales,
    _is_companion_scale_key,
    _parent_weight_key_for_scale,
    assign_routed_expert_bits,
    decode_ngq2_table,
    dequantize_modelopt_nvfp4_3d,
    dequantize_mxfp8,
    dequantize_stream_tensor,
    estimate_profile_byte_budget,
    get_quant_profile,
    is_ple_or_engram_tensor,
    is_vision_tensor,
    list_quant_profiles,
    read_expert_record_header,
    read_experts_mate_index,
    read_ngq2_index,
    stream_quantize_hf_repo,
)


def _encode_synthetic_nvfp4(weight_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode a 2D [M, K] FP32 matrix into ModelOpt NVFP4 (uint8 + FP8 E4M3 scale + FP32 scale_2)."""
    m_dim, k_dim = weight_f32.shape
    assert k_dim % 16 == 0
    global_scale = weight_f32.abs().amax().clamp(min=1e-6) / 6.0
    w_scaled = weight_f32 / global_scale
    blocks = w_scaled.reshape(m_dim, k_dim // 16, 16)
    blk_max = blocks.abs().amax(dim=-1).clamp(min=1e-6)
    blk_scale_f32 = (blk_max / 6.0).clamp(min=1e-4, max=240.0)
    blk_scale_fp8 = blk_scale_f32.to(torch.float8_e4m3fn)
    blk_scale_q = blk_scale_fp8.to(torch.float32)

    lut = torch.tensor(FP4_E2M1_VALUES, dtype=torch.float32)
    normed = blocks / blk_scale_q.unsqueeze(-1)
    dists = (normed.unsqueeze(-1) - lut).abs()
    nib_idx = torch.argmin(dists, dim=-1).reshape(m_dim, k_dim)
    packed = pack_fp4_e2m1_nibbles(nib_idx)
    return packed, blk_scale_fp8, global_scale.to(torch.float32)


def _encode_synthetic_mxfp8(weight_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode a 2D [M, K] FP32 matrix into OCP MXFP8 (float8_e4m3fn + uint8 E8M0 scales per 32)."""
    m_dim, k_dim = weight_f32.shape
    assert k_dim % 32 == 0
    blocks = weight_f32.reshape(m_dim, k_dim // 32, 32)
    blk_max = blocks.abs().amax(dim=-1).clamp(min=1e-12)
    exp_f = torch.ceil(torch.log2(blk_max / 240.0)).clamp(min=-126.0, max=126.0)
    e8m0 = (exp_f.to(torch.int32) + 127).to(torch.uint8)
    scale = torch.ldexp(torch.ones_like(exp_f), e8m0.to(torch.int32) - 127)
    w_fp8 = (blocks / scale.unsqueeze(-1)).reshape(m_dim, k_dim).to(torch.float8_e4m3fn)
    return w_fp8, e8m0


def test_profile_registry_and_exact_byte_budgets():
    expected_names = {
        "mixed_234_moe",
        "inkling_l4_8gb",
        "inkling_l4_13gb",
        "inkling_pro6000_native",
        "hy4_flash_3b_resident",
    }
    assert expected_names.issubset(set(list_quant_profiles()))
    assert expected_names.issubset(set(QUANT_PROFILES.keys()))

    b_ink8 = estimate_profile_byte_budget("inkling_l4_8gb", "inkling2_mini")
    assert 7.8 <= b_ink8.total_gb <= 8.8
    assert b_ink8.engram_ngq2_bytes == 0
    assert b_ink8.routed_bit_counts == {2: 20 * 128, 3: 4 * 128}

    b_ink13 = estimate_profile_byte_budget("inkling_l4_13gb", "inkling2_mini")
    assert 12.0 <= b_ink13.total_gb <= 13.5
    assert b_ink13.routed_bit_counts == {3: 20 * 128, 4: 4 * 128}
    assert b_ink13.total_bytes > b_ink8.total_bytes

    b_ink_nat = estimate_profile_byte_budget(
        "inkling_pro6000_native", "inkling2_mini", use_native_source=True
    )
    assert 19.5 <= b_ink_nat.total_gb <= 21.0
    assert b_ink_nat.routed_bit_counts == {4: 20 * 128, 8: 4 * 128}

    b_qwen = estimate_profile_byte_budget("mixed_234_moe", "qwen38_flash_next")
    assert 44.5 <= b_qwen.backbone_gb <= 46.5
    assert 13.0 <= b_qwen.engram_ngq2_gb <= 13.8
    total_qwen_exp = sum(b_qwen.routed_bit_counts.values())
    assert total_qwen_exp == 48 * 512
    assert abs(b_qwen.routed_bit_counts[4] / total_qwen_exp - 0.20) < 0.002
    assert abs(b_qwen.routed_bit_counts[3] / total_qwen_exp - 0.30) < 0.002
    assert abs(b_qwen.routed_bit_counts[2] / total_qwen_exp - 0.50) < 0.002

    b_hy4 = estimate_profile_byte_budget("hy4_flash_3b_resident", "hy4_flash")
    assert 60.0 <= b_hy4.backbone_gb <= 68.0
    assert 16.5 <= b_hy4.engram_ngq2_gb <= 17.8
    assert b_hy4.total_gb < 90.0
    assert b_hy4.routed_bit_counts == {3: 42 * 512}


def test_sensitivity_aware_mixed_234_and_layer_range_assignment():
    keys: list[str] = []
    ranks: dict[str, float] = {}
    for layer in range(4):
        for eid in range(5):
            score = float(layer * 10 + eid)
            ranks[f"L{layer}.E{eid}"] = score
            for proj in ("gate_proj", "up_proj", "down_proj"):
                keys.append(f"model.layers.{layer}.mlp.experts.{eid}.{proj}.weight")

    bits_map = assign_routed_expert_bits(keys, "mixed_234_moe", sensitivity_ranks=ranks)
    assert len(bits_map) == len(keys)

    expert_bits: dict[tuple[int, int], int] = {}
    for layer in range(4):
        for eid in range(5):
            g_b = bits_map[f"model.layers.{layer}.mlp.experts.{eid}.gate_proj.weight"]
            u_b = bits_map[f"model.layers.{layer}.mlp.experts.{eid}.up_proj.weight"]
            d_b = bits_map[f"model.layers.{layer}.mlp.experts.{eid}.down_proj.weight"]
            assert g_b == u_b == d_b
            expert_bits[(layer, eid)] = g_b

    counts = {b: sum(1 for v in expert_bits.values() if v == b) for b in (2, 3, 4)}
    assert counts == {4: 4, 3: 6, 2: 10}
    assert expert_bits[(3, 4)] == 4
    assert expert_bits[(0, 0)] == 2

    depth_map = assign_routed_expert_bits(keys, "mixed_234_moe", sensitivity_ranks=None, total_layers=4)
    assert depth_map["model.layers.0.mlp.experts.0.gate_proj.weight"] == 4
    assert depth_map["model.layers.1.mlp.experts.4.gate_proj.weight"] == 2

    ink_keys = [
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.19.mlp.experts.7.down_proj.weight",
        "model.layers.20.mlp.experts.0.gate_proj.weight",
        "model.layers.23.mlp.experts.3.up_proj.weight",
    ]
    ink8_map = assign_routed_expert_bits(ink_keys, get_quant_profile("inkling_l4_8gb"))
    assert ink8_map[ink_keys[0]] == 2
    assert ink8_map[ink_keys[1]] == 2
    assert ink8_map[ink_keys[2]] == 3
    assert ink8_map[ink_keys[3]] == 3

    ink13_map = assign_routed_expert_bits(ink_keys, "inkling_l4_13gb")
    assert ink13_map[ink_keys[0]] == 3
    assert ink13_map[ink_keys[1]] == 3
    assert ink13_map[ink_keys[2]] == 4
    assert ink13_map[ink_keys[3]] == 4


def test_mxfp8_and_nvfp4_stream_dequantization():
    torch.manual_seed(123)
    w = torch.randn((64, 128), dtype=torch.float32) * 0.5

    w_fp8, e8m0 = _encode_synthetic_mxfp8(w)
    w_mx_rec, fmt_mx = dequantize_stream_tensor(w_fp8, weight_scale=e8m0)
    assert fmt_mx == "mxfp8"
    assert w_mx_rec.shape == w.shape
    cos_mx = float(torch.nn.functional.cosine_similarity(w.reshape(1, -1), w_mx_rec.reshape(1, -1)))
    assert cos_mx > 0.995

    w_mx_s2 = dequantize_mxfp8(w_fp8, e8m0, block_size=32, weight_scale_2=torch.tensor(2.0))
    assert torch.allclose(w_mx_s2, w_mx_rec * 2.0, atol=1e-5)

    packed_nv, sc_fp8, sc2 = _encode_synthetic_nvfp4(w)
    w_nv_rec, fmt_nv = dequantize_stream_tensor(packed_nv, weight_scale=sc_fp8, weight_scale_2=sc2)
    assert fmt_nv == "nvfp4"
    assert w_nv_rec.shape == w.shape
    cos_nv = float(torch.nn.functional.cosine_similarity(w.reshape(1, -1), w_nv_rec.reshape(1, -1)))
    assert cos_nv > 0.97


def test_ngq2_slab_writer_roundtrip_and_alignment(tmp_path: Path):
    torch.manual_seed(7)
    ple_w = torch.randn((64, 512), dtype=torch.float32) * 0.25
    slab_path = tmp_path / "engram.ngq2"

    writer = NGQ2SlabWriter(slab_path, trellis_depth=8, chunk_rows=32)
    entry = writer.add_table("model.ple.table.weight", ple_w)
    writer.finalize()

    assert entry.offset % NGQ2_ALIGNMENT == 0
    assert entry.aligned_nbytes % NGQ2_ALIGNMENT == 0
    assert 2.0 <= entry.effective_bpw <= 2.20

    idx = read_ngq2_index(slab_path)
    assert idx["num_tables"] == 1
    assert idx["alignment"] == NGQ2_ALIGNMENT

    rec_all = decode_ngq2_table(slab_path, "model.ple.table.weight")
    assert rec_all.shape == ple_w.shape
    cos = float(torch.nn.functional.cosine_similarity(ple_w.reshape(1, -1), rec_all.reshape(1, -1)))
    assert cos > 0.90

    rec_sub = decode_ngq2_table(slab_path, "model.ple.table.weight", row_indices=[0, 17, 63])
    assert torch.allclose(rec_sub, rec_all[[0, 17, 63]], atol=1e-6)


def test_stream_quantize_multishard_moe_ple_nvfp4_mxfp8_and_eviction(tmp_path: Path):
    torch.manual_seed(31)
    src_dir = tmp_path / "hf_src"
    src_dir.mkdir()
    out_dir = tmp_path / "mate_out"

    w_q = torch.randn((128, 128), dtype=torch.float32) * 0.05
    w_k = torch.randn((128, 128), dtype=torch.float32) * 0.05
    w_shared_up = torch.randn((128, 128), dtype=torch.float32) * 0.05
    w_ctrl = torch.randn((64, 128), dtype=torch.float32) * 0.02
    norm0 = torch.ones((128,), dtype=torch.float32)

    w_l0e0_g = torch.randn((128, 128), dtype=torch.float32) * 0.08
    w_l0e0_u = torch.randn((128, 128), dtype=torch.float32) * 0.08
    w_l0e0_d = torch.randn((128, 128), dtype=torch.float32) * 0.08
    nv_g_p, nv_g_s, nv_g_s2 = _encode_synthetic_nvfp4(w_l0e0_g)
    nv_u_p, nv_u_s, nv_u_s2 = _encode_synthetic_nvfp4(w_l0e0_u)
    nv_d_p, nv_d_s, nv_d_s2 = _encode_synthetic_nvfp4(w_l0e0_d)

    w_l1e0_g = torch.randn((128, 128), dtype=torch.float32) * 0.08
    w_l1e0_u = torch.randn((128, 128), dtype=torch.float32) * 0.08
    w_l1e0_d = torch.randn((128, 128), dtype=torch.float32) * 0.08
    mx_g_w, mx_g_s = _encode_synthetic_mxfp8(w_l1e0_g)
    mx_u_w, mx_u_s = _encode_synthetic_mxfp8(w_l1e0_u)
    mx_d_w, mx_d_s = _encode_synthetic_mxfp8(w_l1e0_d)

    w_l1e1_g = (torch.randn((128, 128)) * 0.06).to(torch.bfloat16)
    w_l1e1_u = (torch.randn((128, 128)) * 0.06).to(torch.bfloat16)
    w_l1e1_d = (torch.randn((128, 128)) * 0.06).to(torch.bfloat16)

    ple_table = (torch.randn((64, 512)) * 0.2).to(torch.bfloat16)
    engram_table = (torch.randn((64, 256)) * 0.2).to(torch.bfloat16)

    embed_w = (torch.randn((128, 128)) * 0.03).to(torch.bfloat16)
    head_w = (torch.randn((128, 128)) * 0.03).to(torch.bfloat16)

    shard1_tensors = {
        "model.embed_tokens.weight": embed_w,
        "model.layers.0.self_attn.q_proj.weight": w_q.to(torch.bfloat16),
        "model.layers.0.self_attn.k_proj.weight": w_k.to(torch.bfloat16),
        "model.layers.0.mlp.shared_expert.up_proj.weight": w_shared_up.to(torch.bfloat16),
        "model.layers.0.loop_controllers.1.q.f_down.weight": w_ctrl,
        "model.layers.0.input_layernorm.weight": norm0,
        "model.layers.0.mlp.experts.0.gate_proj.weight": nv_g_p,
        "model.layers.0.mlp.experts.0.gate_proj.weight_scale": nv_g_s,
        "model.layers.0.mlp.experts.0.gate_proj.weight_scale_2": nv_g_s2,
        "model.layers.0.mlp.experts.0.up_proj.weight": nv_u_p,
        "model.layers.0.mlp.experts.0.up_proj.weight_scale": nv_u_s,
        "model.layers.0.mlp.experts.0.up_proj.weight_scale_2": nv_u_s2,
        "model.layers.0.mlp.experts.0.down_proj.weight": nv_d_p,
        "model.layers.0.mlp.experts.0.down_proj.weight_scale": nv_d_s,
        "model.layers.0.mlp.experts.0.down_proj.weight_scale_2": nv_d_s2,
    }
    shard2_tensors = {
        "model.layers.1.mlp.experts.0.gate_proj.weight": mx_g_w,
        "model.layers.1.mlp.experts.0.gate_proj.weight_scale": mx_g_s,
        "model.layers.1.mlp.experts.0.up_proj.weight": mx_u_w,
        "model.layers.1.mlp.experts.0.up_proj.weight_scale": mx_u_s,
        "model.layers.1.mlp.experts.1.gate_proj.weight": w_l1e1_g,
        "model.layers.1.mlp.experts.1.up_proj.weight": w_l1e1_u,
        "model.layers.1.mlp.experts.1.down_proj.weight": w_l1e1_d,
        "model.ple.table.weight": ple_table,
    }
    shard3_tensors = {
        "model.layers.1.mlp.experts.0.down_proj.weight": mx_d_w,
        "model.layers.1.mlp.experts.0.down_proj.weight_scale": mx_d_s,
        "model.layers.1.engram.table.weight": engram_table,
        "lm_head.weight": head_w,
        "model.norm.weight": norm0,
    }

    s1 = "model-00001-of-00003.safetensors"
    s2 = "model-00002-of-00003.safetensors"
    s3 = "model-00003-of-00003.safetensors"
    save_file(shard1_tensors, str(src_dir / s1))
    save_file(shard2_tensors, str(src_dir / s2))
    save_file(shard3_tensors, str(src_dir / s3))

    weight_map = {}
    for k in shard1_tensors:
        weight_map[k] = s1
    for k in shard2_tensors:
        weight_map[k] = s2
    for k in shard3_tensors:
        weight_map[k] = s3

    (src_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}),
        encoding="utf-8",
    )
    (src_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen38_flash_next", "hidden_size": 128}),
        encoding="utf-8",
    )

    fetched_order: list[str] = []

    def _tracking_fetcher(name: str) -> Path:
        fetched_order.append(name)
        return src_dir / name

    tracemalloc.start()
    report = stream_quantize_hf_repo(
        src_dir,
        out_dir,
        profile="mixed_234_moe",
        delete_shard_after_quant=True,
        emit_experts_mate=True,
        emit_engram_ngq2=True,
        trellis_depth=8,
        seed=5,
        shard_fetcher=_tracking_fetcher,
    )
    _cur_mem, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert fetched_order == [s1, s2, s3]
    assert report.shards_processed == 3
    assert report.shards_deleted == 3
    assert not (src_dir / s1).exists()
    assert not (src_dir / s2).exists()
    assert not (src_dir / s3).exists()

    assert report.experts_written == 3
    assert report.engram_tables_written == 2
    assert report.index_path.is_file()
    assert report.experts_mate_path is not None and report.experts_mate_path.is_file()
    assert report.engram_ngq2_path is not None and report.engram_ngq2_path.is_file()
    assert peak_py_bytes < 256 * 1024 * 1024

    manifest = json.loads(report.index_path.read_text(encoding="utf-8"))
    assert manifest["format"] == "mate-stream-v1"
    assert manifest["profile"] == "mixed_234_moe"
    assert manifest["architecture"] == "qwen38_flash_next"
    assert len(manifest["output_shards"]) == 2

    qms_s1, extra_s1, _ = load_checkpoint(out_dir / manifest["output_shards"][0])
    assert "model.layers.0.self_attn.q_proj" in qms_s1
    assert qms_s1["model.layers.0.self_attn.q_proj"].bits == 4
    assert "model.layers.0.loop_controllers.1.q.f_down.weight" in extra_s1
    assert "model.embed_tokens.int8_qweight" in extra_s1
    w_q_rec = dequantize_matrix(qms_s1["model.layers.0.self_attn.q_proj"])
    cos_q = float(torch.nn.functional.cosine_similarity(w_q.reshape(1, -1), w_q_rec.reshape(1, -1)))
    assert cos_q > 0.98

    exp_idx = read_experts_mate_index(report.experts_mate_path)
    assert exp_idx["alignment"] == EXPERTS_MATE_ALIGNMENT
    assert exp_idx["num_records"] == 3
    seen_pairs = set()
    for rec in exp_idx["records"]:  # type: ignore[union-attr]
        assert rec["offset"] % EXPERTS_MATE_ALIGNMENT == 0
        assert rec["aligned_nbytes"] % EXPERTS_MATE_ALIGNMENT == 0
        hdr = read_expert_record_header(report.experts_mate_path, rec["offset"])
        assert hdr["gate_packed_bytes"] > 0
        assert hdr["up_packed_bytes"] > 0
        assert hdr["down_packed_bytes"] > 0
        assert hdr["flags"] & 0x7 == 0x7
        seen_pairs.add((hdr["layer_idx"], hdr["expert_idx"]))
    assert seen_pairs == {(0, 0), (1, 0), (1, 1)}

    ngq2_idx = read_ngq2_index(report.engram_ngq2_path)
    assert ngq2_idx["num_tables"] == 2
    table_names = {t["name"] for t in ngq2_idx["tables"]}  # type: ignore[union-attr]
    assert table_names == {"model.ple.table.weight", "model.layers.1.engram.table.weight"}
    for t in ngq2_idx["tables"]:  # type: ignore[union-attr]
        assert t["offset"] % NGQ2_ALIGNMENT == 0
        assert t["aligned_nbytes"] % NGQ2_ALIGNMENT == 0
        assert 2.0 <= t["effective_bpw"] <= 2.20
    ple_dec = decode_ngq2_table(report.engram_ngq2_path, "model.ple.table.weight")
    cos_ple = float(
        torch.nn.functional.cosine_similarity(
            ple_table.to(torch.float32).reshape(1, -1), ple_dec.reshape(1, -1)
        )
    )
    assert cos_ple > 0.90


def test_stream_quantize_inkling_pro6000_native_passthrough(tmp_path: Path):
    torch.manual_seed(9)
    src_dir = tmp_path / "ink_native_src"
    src_dir.mkdir()
    out_dir = tmp_path / "ink_native_out"

    w_e0 = torch.randn((128, 128), dtype=torch.float32) * 0.1
    nv_p, nv_s, nv_s2 = _encode_synthetic_nvfp4(w_e0)
    w_e20 = torch.randn((128, 128), dtype=torch.float32) * 0.1
    mx_w, mx_s = _encode_synthetic_mxfp8(w_e20)

    save_file(
        {
            "model.layers.0.mlp.experts.0.gate_proj.weight": nv_p,
            "model.layers.0.mlp.experts.0.gate_proj.weight_scale": nv_s,
            "model.layers.0.mlp.experts.0.gate_proj.weight_scale_2": nv_s2,
            "model.layers.20.mlp.experts.0.gate_proj.weight": mx_w,
            "model.layers.20.mlp.experts.0.gate_proj.weight_scale": mx_s,
            "model.layers.6.loop_controllers.2.q.f_down.weight": torch.randn((64, 128), dtype=torch.float32),
        },
        str(src_dir / "model.safetensors"),
    )

    report = stream_quantize_hf_repo(
        src_dir,
        out_dir,
        profile="inkling_pro6000_native",
        delete_shard_after_quant=False,
    )
    assert report.shards_processed == 1
    assert report.shards_deleted == 0
    qms, extra, _ = load_checkpoint(out_dir / report.output_shards[0])
    assert len(qms) == 0
    assert torch.equal(extra["model.layers.0.mlp.experts.0.gate_proj.weight"], nv_p)
    assert torch.equal(extra["model.layers.0.mlp.experts.0.gate_proj.weight_scale_2"], nv_s2)
    assert torch.equal(extra["model.layers.20.mlp.experts.0.gate_proj.weight_scale"], mx_s)
    assert extra["model.layers.6.loop_controllers.2.q.f_down.weight"].dtype == torch.float32


def test_gguf_architecture_recognition_and_name_mapping_for_frontier_models(tmp_path: Path):
    ink_meta = {
        "general.architecture": "inkling2_loop",
        "general.name": "Inkling-2-Mini",
        "inkling2_loop.loop.core_start": 6,
        "inkling2_loop.loop.core_end": 18,
        "inkling2_loop.loop.num_passes": 3,
        "inkling2_loop.loop.gate_rank": 64,
        "inkling2_loop.expert_count": 128,
        "inkling2_loop.expert_used_count": 8,
    }
    ink_tensors = [
        "token_embd.weight",
        "output_norm.weight",
        "output.weight",
        "blk.6.attn_norm.weight",
        "blk.6.attn_q.weight",
        "blk.6.attn_v_norm.weight",
        "blk.6.attn_gate.weight",
        "blk.6.attn_sink.weight",
        "blk.6.attn_rel_bias.weight",
        "blk.6.attn_conv_k.weight",
        "blk.6.dyn_conv4_taps.weight",
        "blk.6.block_attn_res.weight",
        "blk.6.loop_ctrl.2.q.f_down.weight",
        "blk.6.ctrl_3_mlp.g_up.weight",
        "blk.6.ffn_gate_inp.weight",
        "blk.6.ffn_gate_inp.bias",
        "blk.6.ffn_gate_exps.weight",
        "dspark.0.attn_q.weight",
    ]
    assert detect_gguf_architecture(ink_meta) == "inkling2_loop"
    assert detect_gguf_architecture({}, tensor_names=ink_tensors) == "inkling2_loop"
    ink_spec = extract_gguf_arch_metadata(ink_meta)
    assert ink_spec["loop_config"] == {
        "core_start": 6,
        "core_end": 18,
        "num_passes": 3,
        "gate_rank": 64,
        "is_varloop": False,
    }

    ink_mapped = map_gguf_tensor_names(ink_tensors, metadata=ink_meta)
    assert ink_mapped["token_embd.weight"] == "model.embed_tokens.weight"
    assert ink_mapped["output.weight"] == "lm_head.weight"
    assert ink_mapped["blk.6.attn_gate.weight"] == "model.layers.6.self_attn.o_gate_proj.weight"
    assert ink_mapped["blk.6.attn_sink.weight"] == "model.layers.6.self_attn.sink_logit"
    assert ink_mapped["blk.6.attn_rel_bias.weight"] == "model.layers.6.self_attn.rel_bias.weight"
    assert ink_mapped["blk.6.attn_conv_k.weight"] == "model.layers.6.self_attn.dyn_conv4.k_weight"
    assert ink_mapped["blk.6.dyn_conv4_taps.weight"] == "model.layers.6.self_attn.dyn_conv4.taps_proj.weight"
    assert ink_mapped["blk.6.block_attn_res.weight"] == "model.layers.6.block_attn_res.query_weight"
    assert ink_mapped["blk.6.loop_ctrl.2.q.f_down.weight"] == "model.layers.6.loop_controllers.2.q.f_down.weight"
    assert ink_mapped["blk.6.ctrl_3_mlp.g_up.weight"] == "model.layers.6.loop_controllers.3.mlp.g_up.weight"
    assert ink_mapped["blk.6.ffn_gate_inp.bias"] == "model.layers.6.mlp.gate.bias"
    assert ink_mapped["blk.6.ffn_gate_exps.weight"] == "model.layers.6.mlp.experts.gate_proj.weight"
    assert ink_mapped["dspark.0.attn_q.weight"] == "mtp.layers.0.self_attn.q_proj.weight"

    qwen_tensors = [
        "blk.0.ssm_in.weight",
        "blk.0.ssm_z.weight",
        "blk.0.ssm_alpha.weight",
        "blk.0.ssm_beta.weight",
        "blk.0.ssm_conv1d.weight",
        "blk.0.ssm_out.weight",
        "blk.3.qsa_idx_q.weight",
        "blk.3.qsa_idx_k.weight",
        "blk.3.qsa_idx_w.weight",
        "blk.1.gr_mix.weight",
        "blk.1.ple_embd.weight",
        "blk.1.ple_conv1d.weight",
        "blk.1.ffn_gate_shexp.weight",
        "blk.1.ffn_down.511.weight",
    ]
    assert detect_gguf_architecture({"general.architecture": "qwen38_flash_next"}) == "qwen38_flash_next"
    assert detect_gguf_architecture({}, tensor_names=qwen_tensors) == "qwen38_flash_next"
    qwen_mapped = map_gguf_tensor_names(qwen_tensors, arch="qwen38_flash_next")
    assert qwen_mapped["blk.0.ssm_in.weight"] == "model.layers.0.linear_attn.in_proj_qkv.weight"
    assert qwen_mapped["blk.0.ssm_z.weight"] == "model.layers.0.linear_attn.in_proj_z.weight"
    assert qwen_mapped["blk.0.ssm_alpha.weight"] == "model.layers.0.linear_attn.in_proj_a.weight"
    assert qwen_mapped["blk.0.ssm_beta.weight"] == "model.layers.0.linear_attn.in_proj_b.weight"
    assert qwen_mapped["blk.0.ssm_out.weight"] == "model.layers.0.linear_attn.out_proj.weight"
    assert qwen_mapped["blk.3.qsa_idx_q.weight"] == "model.layers.3.self_attn.indexer.q_proj.weight"
    assert qwen_mapped["blk.3.qsa_idx_k.weight"] == "model.layers.3.self_attn.indexer.k_proj.weight"
    assert qwen_mapped["blk.3.qsa_idx_w.weight"] == "model.layers.3.self_attn.indexer.weights_proj.weight"
    assert qwen_mapped["blk.1.gr_mix.weight"] == "model.layers.1.hyper_res.mix_proj.weight"
    assert qwen_mapped["blk.1.ple_embd.weight"] == "model.layers.1.ple.table.weight"
    assert qwen_mapped["blk.1.ple_conv1d.weight"] == "model.layers.1.ple.conv1d.weight"
    assert qwen_mapped["blk.1.ffn_gate_shexp.weight"] == "model.layers.1.mlp.shared_expert.gate_proj.weight"
    assert qwen_mapped["blk.1.ffn_down.511.weight"] == "model.layers.1.mlp.experts.511.down_proj.weight"

    hy4_tensors = [
        "blk.1.ihc_mix.weight",
        "blk.1.ihc_pre.weight",
        "blk.1.ihc_post.weight",
        "blk.1.attn_q_a.weight",
        "blk.1.attn_kv_a_mqa.weight",
        "blk.1.attn_kv_b.weight",
        "blk.1.index_pool_q.weight",
        "blk.1.index_pool_k.weight",
        "blk.1.ffn_latent_down.weight",
        "blk.1.ffn_latent_up.weight",
        "blk.1.engram_table.weight",
        "engram.table.11.weight",
        "dfly2.0.attn_q.weight",
    ]
    assert detect_gguf_architecture({"general.architecture": "hy4_flash"}) == "hy4_flash"
    assert detect_gguf_architecture({}, tensor_names=hy4_tensors) == "hy4_flash"
    hy4_mapped = map_gguf_tensor_names(hy4_tensors, arch="hy4_flash")
    assert hy4_mapped["blk.1.ihc_mix.weight"] == "model.layers.1.ihc.mix.weight"
    assert hy4_mapped["blk.1.ihc_pre.weight"] == "model.layers.1.ihc.pre_proj.weight"
    assert hy4_mapped["blk.1.attn_q_a.weight"] == "model.layers.1.self_attn.q_a_proj.weight"
    assert hy4_mapped["blk.1.attn_kv_a_mqa.weight"] == "model.layers.1.self_attn.kv_a_proj_with_mqa.weight"
    assert hy4_mapped["blk.1.index_pool_q.weight"] == "model.layers.1.self_attn.index_pool.q_proj.weight"
    assert hy4_mapped["blk.1.ffn_latent_down.weight"] == "model.layers.1.mlp.latent_down_proj.weight"
    assert hy4_mapped["blk.1.ffn_latent_up.weight"] == "model.layers.1.mlp.latent_up_proj.weight"
    assert hy4_mapped["blk.1.engram_table.weight"] == "model.layers.1.engram.table.weight"
    assert hy4_mapped["engram.table.11.weight"] == "model.layers.11.engram.table.weight"
    assert hy4_mapped["dfly2.0.attn_q.weight"] == "dfly2.layers.0.self_attn.q_proj.weight"

    assert map_gguf_tensor_name("model.layers.0.self_attn.q_proj.weight", arch="inkling2_loop") == (
        "model.layers.0.self_attn.q_proj.weight"
    )

    rng = np.random.default_rng(77)
    gguf_path = tmp_path / "inkling_mini.gguf"
    out_st = tmp_path / "inkling_mini.safetensors"
    write_minimal_gguf(
        gguf_path,
        tensors={
            "blk.6.attn_q.weight": ((rng.standard_normal((128, 128)) * 0.05).astype(np.float32), GGML_TYPE_F32),
            "blk.6.ffn_gate_exps.weight": (
                (rng.standard_normal((2, 64, 128)) * 0.05).astype(np.float32),
                GGML_TYPE_F16,
            ),
            "blk.6.loop_ctrl.2.q.f_down.weight": (
                (rng.standard_normal((64, 128)) * 0.02).astype(np.float32),
                GGML_TYPE_F32,
            ),
            "blk.6.block_attn_res.weight": (
                (rng.standard_normal((64, 128)) * 0.02).astype(np.float32),
                GGML_TYPE_F32,
            ),
            "token_embd.weight": ((rng.standard_normal((64, 128)) * 0.02).astype(np.float32), GGML_TYPE_F16),
        },
        metadata=ink_meta,
    )

    pol = RoleQuantPolicy(dense_bits=4, routed_expert_bits=2, trellis_depth=8)
    rep = quantize_gguf_to_mate(gguf_path, out_st, policy=pol, canonicalize_names=True, seed=3)
    assert rep.layers_quantized == 2
    qms, extra, meta = load_checkpoint(out_st)
    assert meta["detected_architecture"] == "inkling2_loop"
    assert meta["canonicalized_names"] is True
    assert meta["arch_spec"]["loop_config"]["num_passes"] == 3  # type: ignore[index]
    assert "model.layers.6.self_attn.q_proj" in qms
    assert "model.layers.6.mlp.experts.gate_proj" in qms
    assert "model.layers.6.loop_controllers.2.q.f_down.weight" in extra
    assert "model.layers.6.block_attn_res.query_weight" in extra
    assert "model.embed_tokens.weight" in extra


def test_stream_quantize_skip_vision_and_cpu_quant_device(tmp_path: Path):
    torch.manual_seed(42)
    src_dir = tmp_path / "vlm_src"
    src_dir.mkdir()
    out_skip = tmp_path / "vlm_out_skip"
    out_keep = tmp_path / "vlm_out_keep"

    assert is_vision_tensor("model.visual.blocks.0.attn.qkv.weight")
    assert is_vision_tensor("vit.encoder.layer.0.mlp.fc1.weight")
    assert is_vision_tensor("vision_tower.vision_model.patch_embed.weight")
    assert not is_vision_tensor("model.language_model.layers.0.self_attn.q_proj.weight")

    tensors = {
        "model.language_model.layers.0.self_attn.q_proj.weight": (
            torch.randn((128, 128)) * 0.05
        ).to(torch.bfloat16),
        "model.visual.blocks.0.attn.qkv.weight": (torch.randn((128, 128)) * 0.05).to(torch.bfloat16),
        "vit.encoder.layers.0.fc1.weight": (torch.randn((128, 128)) * 0.05).to(torch.bfloat16),
        "vision_tower.proj.weight": (torch.randn((128, 128)) * 0.05).to(torch.bfloat16),
    }
    save_file(tensors, str(src_dir / "model.safetensors"))

    rep_skip = stream_quantize_hf_repo(
        src_dir,
        out_skip,
        profile="mixed_234_moe",
        trellis_depth=8,
        quant_device="cpu",
        skip_vision=True,
        seed=1,
    )
    qms_skip, extra_skip, _ = load_checkpoint(out_skip / rep_skip.output_shards[0])
    assert "model.language_model.layers.0.self_attn.q_proj" in qms_skip
    assert not any("visual" in k or "vit." in k or "vision_tower" in k for k in qms_skip)
    assert not any("visual" in k or "vit." in k or "vision_tower" in k for k in extra_skip)
    assert qms_skip["model.language_model.layers.0.self_attn.q_proj"].packed.device.type == "cpu"

    rep_keep = stream_quantize_hf_repo(
        src_dir,
        out_keep,
        profile="mixed_234_moe",
        trellis_depth=8,
        quant_device="cpu",
        skip_vision=False,
        seed=1,
    )
    qms_keep, extra_keep, _ = load_checkpoint(out_keep / rep_keep.output_shards[0])
    all_keep = set(qms_keep.keys()) | set(extra_keep.keys())
    assert any("model.visual." in k for k in all_keep)
    assert any("vit." in k for k in all_keep)


def test_frontier_hf_schemas_qwen38_hy4_and_inkling_modelopt(tmp_path: Path):
    torch.manual_seed(101)

    qwen_ple_key = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight"
    qwen_ple_scale_key = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.weight_scale"
    hy4_engram_key = "model.layers.0.engram_layer.multi_head_embedding.embedding.weight"
    assert is_ple_or_engram_tensor(qwen_ple_key, (64, 256))
    assert not is_ple_or_engram_tensor(qwen_ple_scale_key, (64, 256))
    assert is_ple_or_engram_tensor(hy4_engram_key, (64, 256))

    hy4_gu_key = "model.layers.0.mlp.experts.gate_up_proj"
    hy4_gu_sc_key = "model.layers.0.mlp.experts.gate_up_proj_scale_inv"
    hy4_dn_key = "model.layers.0.mlp.experts.down_proj"
    hy4_dn_sc_key = "model.layers.0.mlp.experts.down_proj_scale_inv"
    assert _is_companion_scale_key(hy4_gu_sc_key)
    assert _parent_weight_key_for_scale(hy4_gu_sc_key) == hy4_gu_key
    assert _find_companion_scales(
        hy4_gu_key, {hy4_gu_key, hy4_gu_sc_key}, {hy4_gu_key, hy4_gu_sc_key}, {}
    ) == (None, None, hy4_gu_sc_key)

    ink_w13 = "model.llm.layers.0.mlp.experts.w13_weight"
    ink_w13_sc = "model.llm.layers.0.mlp.experts.w13_weight_scale"
    ink_w13_amax = "model.llm.layers.0.mlp.experts.w13_weight_amax"
    ink_w13_osd = "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator"
    assert _is_companion_scale_key(ink_w13_sc)
    assert _is_companion_scale_key(ink_w13_amax)
    assert _is_companion_scale_key(ink_w13_osd)
    assert not _is_companion_scale_key(ink_w13)
    assert _parent_weight_key_for_scale(ink_w13_sc) == ink_w13
    assert _parent_weight_key_for_scale(ink_w13_amax) == ink_w13
    assert _parent_weight_key_for_scale(ink_w13_osd) == ink_w13
    ink_keys = {ink_w13, ink_w13_sc, ink_w13_amax, ink_w13_osd}
    assert _find_companion_scales(ink_w13, ink_keys, ink_keys, {}) == (ink_w13_sc, None, None)
    assert _find_modelopt_outer_scales(ink_w13, ink_keys, ink_keys, {}) == (ink_w13_osd, ink_w13_amax)

    # 3D FP8 block-scaled dequantization (Hy4-Flash layout).
    w_fp8_ref = torch.randn((2, 128, 128), dtype=torch.float32) * 0.25
    sc_inv_3d = torch.tensor([[[0.5]], [[0.25]]], dtype=torch.float32)
    w_fp8_q = (w_fp8_ref / sc_inv_3d).to(torch.float8_e4m3fn)
    w_fp8_rec, fmt_fp8 = dequantize_stream_tensor(w_fp8_q, weight_scale_inv=sc_inv_3d)
    assert fmt_fp8 == "fp8"
    assert w_fp8_rec.shape == (2, 128, 128)
    cos_fp8 = float(
        torch.nn.functional.cosine_similarity(w_fp8_ref.reshape(1, -1), w_fp8_rec.reshape(1, -1))
    )
    assert cos_fp8 > 0.995

    # 3D ModelOpt NVFP4 dequantization (Inkling-2-Mini layout).
    w_nv3d_ref = torch.randn((2, 128, 128), dtype=torch.float32) * 0.4
    packed_list, scale_list, denom_list = [], [], []
    for e in range(2):
        p_e, s_e, s2_e = _encode_synthetic_nvfp4(w_nv3d_ref[e])
        packed_list.append(p_e)
        scale_list.append(s_e)
        denom_list.append(1.0 / s2_e)
    w_nv3d_u8 = torch.stack(packed_list, dim=0)
    w_nv3d_sc = torch.stack(scale_list, dim=0)
    w_nv3d_osd = torch.stack(denom_list, dim=0)
    w_nv3d_amax = w_nv3d_ref.abs().amax(dim=(1, 2))

    rec_osd = dequantize_modelopt_nvfp4_3d(w_nv3d_u8, w_nv3d_sc, w_nv3d_osd)
    assert rec_osd.shape == (2, 128, 128)
    cos_osd = float(
        torch.nn.functional.cosine_similarity(w_nv3d_ref.reshape(1, -1), rec_osd.reshape(1, -1))
    )
    assert cos_osd > 0.97

    rec_2d = dequantize_modelopt_nvfp4_3d(w_nv3d_u8[0], w_nv3d_sc[0], w_nv3d_osd[0])
    assert torch.allclose(rec_2d, rec_osd[0], atol=1e-6)

    rec_stream, fmt_nv3d = dequantize_stream_tensor(
        w_nv3d_u8,
        weight_scale=w_nv3d_sc,
        outer_scale_denom=w_nv3d_osd,
        weight_amax=w_nv3d_amax,
    )
    assert fmt_nv3d == "nvfp4"
    assert torch.allclose(rec_stream, rec_osd, atol=1e-6)

    # End-to-end streaming quantization covering Qwen3.8 PLE shard + NVFP4, Hy4 3D FP8 + Engram, and Inkling 3D NVFP4.
    src_dir = tmp_path / "frontier_src"
    src_dir.mkdir()
    out_dir = tmp_path / "frontier_out"

    qwen_g_p, qwen_g_s, qwen_g_s2 = _encode_synthetic_nvfp4(torch.randn((128, 128)) * 0.1)
    ple_shard_f32 = torch.randn((64, 256), dtype=torch.float32) * 0.2
    ple_scale = torch.tensor(0.01, dtype=torch.float32)
    ple_shard_i8 = torch.clamp(torch.round(ple_shard_f32 / ple_scale), -127, 127).to(torch.int8)
    hy4_engram_tbl = (torch.randn((64, 256)) * 0.2).to(torch.bfloat16)
    hy4_lookup_idx = torch.randint(0, 64, (64, 64), dtype=torch.int32)

    w_dn_fp8_ref = torch.randn((2, 128, 128), dtype=torch.float32) * 0.25
    w_dn_fp8_q = (w_dn_fp8_ref / sc_inv_3d).to(torch.float8_e4m3fn)

    w2_packed, w2_scale, w2_denom = [], [], []
    for e in range(2):
        p_e, s_e, s2_e = _encode_synthetic_nvfp4(torch.randn((128, 128)) * 0.2)
        w2_packed.append(p_e)
        w2_scale.append(s_e)
        w2_denom.append(1.0 / s2_e)

    save_file(
        {
            qwen_ple_key: ple_shard_i8,
            qwen_ple_scale_key: ple_scale,
            "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": qwen_g_p,
            "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale": qwen_g_s,
            "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2": qwen_g_s2,
            "model.language_model.layers.0.mlp.experts.0.gate_proj.input_scale": torch.tensor(1.0),
            hy4_engram_key: hy4_engram_tbl,
            "model.layers.0.engram_layer.lookup_table": hy4_lookup_idx,
            hy4_gu_key: w_fp8_q,
            hy4_gu_sc_key: sc_inv_3d,
            hy4_dn_key: w_dn_fp8_q,
            hy4_dn_sc_key: sc_inv_3d.clone(),
            ink_w13: w_nv3d_u8,
            ink_w13_sc: w_nv3d_sc,
            ink_w13_amax: w_nv3d_amax,
            ink_w13_osd: w_nv3d_osd,
            "model.llm.layers.0.mlp.experts.w2_weight": torch.stack(w2_packed, dim=0),
            "model.llm.layers.0.mlp.experts.w2_weight_scale": torch.stack(w2_scale, dim=0),
            "model.llm.layers.0.mlp.experts.w2_weight_amax": w_nv3d_amax.clone(),
            "model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator": torch.stack(w2_denom, dim=0),
        },
        str(src_dir / "model.safetensors"),
    )

    rep = stream_quantize_hf_repo(
        src_dir,
        out_dir,
        profile="mixed_234_moe",
        emit_experts_mate=False,
        emit_engram_ngq2=True,
        trellis_depth=8,
        quant_device="cpu",
        seed=11,
    )
    assert rep.engram_tables_written == 2
    assert rep.engram_ngq2_path is not None
    ngq2_idx = read_ngq2_index(rep.engram_ngq2_path)
    table_names = {t["name"] for t in ngq2_idx["tables"]}  # type: ignore[union-attr]
    assert table_names == {qwen_ple_key, hy4_engram_key}

    qms, extra, shard_meta = load_checkpoint(out_dir / rep.output_shards[0])
    assert "model.language_model.layers.0.mlp.experts.0.gate_proj" in qms
    assert hy4_gu_key in qms
    assert hy4_dn_key in qms
    assert ink_w13 in qms
    assert "model.llm.layers.0.mlp.experts.w2_weight" in qms
    assert shard_meta["moe_3d_shapes"][hy4_gu_key] == [2, 128, 128]  # type: ignore[index]
    assert shard_meta["moe_3d_shapes"][ink_w13] == [2, 128, 128]  # type: ignore[index]
    # Companion metadata keys must never be emitted as standalone weights.
    assert ink_w13_amax not in extra and ink_w13_osd not in extra and hy4_gu_sc_key not in extra
    # Integer lookup_table stays preserved losslessly in extra.
    assert torch.equal(extra["model.layers.0.engram_layer.lookup_table"], hy4_lookup_idx)

    # Verify per-expert 3D streaming fast path into experts.mate for ModelOpt w13_weight/w2_weight.
    ink_only_dir = tmp_path / "inkling_3d_src"
    ink_only_dir.mkdir()
    save_file(
        {
            ink_w13: w_nv3d_u8,
            ink_w13_sc: w_nv3d_sc,
            ink_w13_amax: w_nv3d_amax,
            ink_w13_osd: w_nv3d_osd,
            "model.llm.layers.0.mlp.experts.w2_weight": torch.stack(w2_packed, dim=0),
            "model.llm.layers.0.mlp.experts.w2_weight_scale": torch.stack(w2_scale, dim=0),
            "model.llm.layers.0.mlp.experts.w2_weight_amax": w_nv3d_amax.clone(),
            "model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator": torch.stack(w2_denom, dim=0),
        },
        str(ink_only_dir / "model.safetensors"),
    )
    rep_mate = stream_quantize_hf_repo(
        ink_only_dir,
        tmp_path / "inkling_3d_mate_out",
        profile="inkling_l4_8gb",
        emit_experts_mate=True,
        emit_engram_ngq2=False,
        trellis_depth=8,
        quant_device="cpu",
        seed=13,
    )
    assert rep_mate.experts_written == 2
    assert rep_mate.experts_mate_path is not None and rep_mate.experts_mate_path.is_file()
    exp_idx = read_experts_mate_index(rep_mate.experts_mate_path)
    assert exp_idx["num_records"] == 2
    for rec in exp_idx["records"]:  # type: ignore[union-attr]
        hdr = read_expert_record_header(rep_mate.experts_mate_path, rec["offset"])
        assert hdr["gate_packed_bytes"] > 0
        assert hdr["down_packed_bytes"] > 0
        assert (hdr["flags"] & 0x8) == 0x8


def test_loop_execution_config_from_real_inkling2_mini_text_config():
    text_config = {
        "loop_config": {
            "core_start": 6,
            "core_end": 18,
            "num_passes": 3,
            "gate_rank": 64,
            "is_varloop": False,
        },
        "d_rel": 16,
        "rel_extent": 1024,
        "rel_l2_clip_threshold": 8.0,
        "qk_l2_clip_threshold": 22.6274,
        "log_scaling_alpha": 0.1,
        "log_scaling_n_floor": 8192,
        "sconv_kernel_size": 4,
        "n_layers_per_attn_res_block": 6,
    }
    lc = LoopExecutionConfig.from_model_config(text_config, num_layers=24)
    assert lc is not None
    assert lc.core_start == 6
    assert lc.core_end == 18
    assert lc.num_passes == 3
    assert lc.total_visits(24) == 48
    assert lc.gate_rank == 64
    assert lc.block_size == 6
    assert lc.use_d_rel is True
    assert lc.d_rel == 16
    assert lc.rel_extent == 1024
    assert lc.rel_l2_clip == pytest.approx(8.0)
    assert lc.qk_l2_clip == pytest.approx(22.6274)
    assert lc.log_scale_alpha == pytest.approx(0.1)
    assert lc.log_scale_n_floor == 8192
    assert lc.no_rope is True
    assert lc.use_sconv is True

    lc_nested = LoopExecutionConfig.from_model_config({"text_config": text_config}, num_layers=24)
    assert lc_nested == lc


def test_inkling_cptc_plans_budgets_fp8_int8_and_mixed_proj_moe(tmp_path: Path):
    from benchmarks.bench_inkling2_mini import (
        VARIANT_SPECS,
        _LivePackedTrellisMoE,
        _RowwiseFP8Linear,
        _RowwiseInt8Embedding,
        _SafetensorsShardReader,
        _best_gpu_trellis_depth,
        _build_inkling_moe_layer,
        _build_inkling_quant_plan,
        _estimate_inkling_exact_plan_bytes,
        _quantize_or_linear,
    )
    from mate.inkling_mtp import _extract_fp8_lm_head

    assert _best_gpu_trellis_depth(2) == 10
    assert _best_gpu_trellis_depth(3) == 11
    assert _best_gpu_trellis_depth(4) == 12
    for b in (2, 3, 4):
        depth = _best_gpu_trellis_depth(b)
        assert (1 << (depth - b)) <= 256

    prof13 = get_quant_profile("inkling_l4_13gb")
    plan13 = _build_inkling_quant_plan(
        VARIANT_SPECS["CPTC-13GB"], num_layers=24, loop_start=6, loop_end=18, prof=prof13
    )
    assert plan13.embed_mode == "int8"
    assert plan13.dense_bits == 8
    assert plan13.head_bits == 8
    assert all(plan13.layers[lid].use_native for lid in range(6, 18))
    assert all(not plan13.layers[lid].use_native for lid in list(range(0, 6)) + list(range(18, 24)))
    assert plan13.layers[23].gu_bits == 4 and plan13.layers[23].gu_depth == 12
    assert plan13.layers[0].gu_bits == 3 and plan13.layers[0].gu_depth == 11

    est13 = _estimate_inkling_exact_plan_bytes("CPTC-13GB")
    assert est13["native_layers"] == 12
    assert est13["total_gb_dec"] <= 13.50
    assert est13["total_gb_dec"] > 12.50

    prof8 = get_quant_profile("inkling_l4_8gb")
    plan8 = _build_inkling_quant_plan(
        VARIANT_SPECS["CPTC-8.3GB"], num_layers=24, loop_start=6, loop_end=18, prof=prof8
    )
    assert plan8.embed_mode == "int8"
    assert plan8.dense_bits == 8
    assert plan8.head_bits == 8
    assert plan8.layers[6].gu_bits == 2 and plan8.layers[6].gu_depth == 10
    assert plan8.layers[6].dn_bits == 3 and plan8.layers[6].dn_depth == 11
    assert plan8.layers[23].dn_bits == 3 and plan8.layers[23].dn_depth == 11

    est8 = _estimate_inkling_exact_plan_bytes("CPTC-8.3GB")
    assert est8["mixed_proj_layers"] == 9
    assert est8["total_gb_dec"] <= 8.40
    assert est8["total_gb_dec"] > 7.80

    # Verify FP8 linear (including InklingMtpDrafter detection) and INT8 embedding accuracy.
    torch.manual_seed(17)
    w_lin = torch.randn((74, 128), dtype=torch.float32) * 0.1
    fp8_mod = _quantize_or_linear(
        w_lin,
        bits=8,
        trellis_depth=12,
        seed=3,
        role="head",
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert isinstance(fp8_mod, _RowwiseFP8Linear)
    fp8_info = _extract_fp8_lm_head(fp8_mod)
    assert fp8_info is not None
    assert tuple(fp8_info[0].shape) == (74, 128)
    x_in = torch.randn((3, 128), dtype=torch.float32)
    y_ref = torch.nn.functional.linear(x_in, w_lin)
    y_fp8 = fp8_mod(x_in)
    assert y_fp8.shape == (3, 74)
    cos_fp8 = float(torch.nn.functional.cosine_similarity(y_ref.reshape(1, -1), y_fp8.reshape(1, -1)))
    assert cos_fp8 > 0.995

    w_emb = torch.randn((96, 128), dtype=torch.float32) * 0.2
    emb_i8 = _RowwiseInt8Embedding.from_weight(w_emb, device=torch.device("cpu"), dtype=torch.float32)
    tok_ids = torch.tensor([[0, 5, 42, 95]], dtype=torch.long)
    e_ref = torch.nn.functional.embedding(tok_ids, w_emb)
    e_i8 = emb_i8(tok_ids)
    assert e_i8.shape == e_ref.shape
    cos_emb = float(torch.nn.functional.cosine_similarity(e_ref.reshape(1, -1), e_i8.reshape(1, -1)))
    assert cos_emb > 0.999

    # Verify _LivePackedTrellisMoE per-projection mixed-bit (2b-L10 gate_up / 3b-L11 down) forward.
    moe_dir = tmp_path / "ink_moe_mixed"
    moe_dir.mkdir()
    h_dim, i_dim, n_exp = 128, 64, 4
    w_router = torch.randn((n_exp, h_dim), dtype=torch.float32) * 0.1
    w13_all = torch.randn((n_exp, 2 * i_dim, h_dim), dtype=torch.float32) * 0.1
    w2_all = torch.randn((n_exp, h_dim, i_dim), dtype=torch.float32) * 0.1
    tensors = {"model.llm.layers.0.mlp.gate.weight": w_router}
    for e in range(n_exp):
        tensors[f"model.llm.layers.0.mlp.experts.{e}.gate_proj.weight"] = w13_all[e, :i_dim]
        tensors[f"model.llm.layers.0.mlp.experts.{e}.up_proj.weight"] = w13_all[e, i_dim:]
        tensors[f"model.llm.layers.0.mlp.experts.{e}.down_proj.weight"] = w2_all[e]
    save_file(tensors, str(moe_dir / "model.safetensors"))

    reader = _SafetensorsShardReader(moe_dir)
    try:
        moe = _build_inkling_moe_layer(
            reader,
            0,
            hidden_size=h_dim,
            inter_size=i_dim,
            num_experts=n_exp,
            top_k=2,
            expert_bits=2,
            trellis_depth=10,
            down_bits=3,
            down_trellis_depth=11,
            scale_dtype=torch.float16,
            seed=19,
            device=torch.device("cpu"),
            dtype=torch.float32,
            act_kind=3,
        )
    finally:
        reader.close()

    assert isinstance(moe, _LivePackedTrellisMoE)
    assert moe._is_mixed_proj is True
    assert moe.trellis_slabs["bits"] == 2 and moe.trellis_slabs["trellis_depth"] == 10
    assert moe.trellis_slabs["down_bits"] == 3 and moe.trellis_slabs["down_trellis_depth"] == 11
    x_m1 = torch.randn((1, 1, h_dim), dtype=torch.float32)
    y_m1 = moe(x_m1)
    assert y_m1.shape == x_m1.shape and torch.isfinite(y_m1).all()
    x_m12 = torch.randn((12, h_dim), dtype=torch.float32)
    y_m12 = moe(x_m12)
    assert y_m12.shape == x_m12.shape and torch.isfinite(y_m12).all()


def test_qwen38_engram_cache_default_and_real_mtp_wiring():
    import inspect
    from types import SimpleNamespace

    from benchmarks.bench_qwen38_flash_next import (
        _LiveFlashNextModel,
        _RotaryEmb,
        _build_live_flash_next_mtp_layer,
        _open_engram_engine,
    )
    from mate.speculative import NativeMTPDrafter

    sig = inspect.signature(_open_engram_engine)
    assert sig.parameters["cache_max_rows"].default == 16384

    torch.manual_seed(23)
    vocab, hidden = 64, 32
    extras = {
        "mtp.fc.weight": torch.randn((hidden, 2 * hidden), dtype=torch.float32) * 0.05,
        "mtp.pre_fc_norm_embedding.weight": torch.ones((hidden,), dtype=torch.float32),
        "mtp.pre_fc_norm_hidden.weight": torch.ones((hidden,), dtype=torch.float32),
        "mtp.norm.weight": torch.ones((hidden,), dtype=torch.float32),
        "mtp.layers.0.input_layernorm.weight": torch.ones((hidden,), dtype=torch.float32),
        "mtp.layers.0.post_attention_layernorm.weight": torch.ones((hidden,), dtype=torch.float32),
        "mtp.layers.0.self_attn.q_proj.weight": torch.randn((hidden, hidden), dtype=torch.float32) * 0.05,
        "mtp.layers.0.self_attn.k_proj.weight": torch.randn((hidden // 2, hidden), dtype=torch.float32) * 0.05,
        "mtp.layers.0.self_attn.v_proj.weight": torch.randn((hidden // 2, hidden), dtype=torch.float32) * 0.05,
        "mtp.layers.0.self_attn.o_proj.weight": torch.randn((hidden, hidden), dtype=torch.float32) * 0.05,
        "mtp.layers.0.mlp.shared_expert.gate_proj.weight": torch.randn((hidden, hidden), dtype=torch.float32) * 0.05,
        "mtp.layers.0.mlp.shared_expert.up_proj.weight": torch.randn((hidden, hidden), dtype=torch.float32) * 0.05,
        "mtp.layers.0.mlp.shared_expert.down_proj.weight": torch.randn((hidden, hidden), dtype=torch.float32) * 0.05,
    }
    mtp_mod, n_mtp = _build_live_flash_next_mtp_layer(
        {},
        extras,
        num_heads=4,
        num_kv_heads=2,
        rms_norm_eps=1e-6,
        model_type="qwen3_8_flash_next",
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert mtp_mod is not None and n_mtp == 1

    cfg = SimpleNamespace(
        model_type="qwen3_8_flash_next",
        vocab_size=vocab,
        hidden_size=hidden,
        rms_norm_eps=1e-6,
    )
    model = _LiveFlashNextModel(
        config=cfg,
        embed_tokens=torch.nn.Embedding(vocab, hidden),
        layers=[],
        norm=torch.nn.Identity(),
        rotary_emb=_RotaryEmb(8, max_pos=64),
        lm_head=torch.nn.Linear(hidden, vocab, bias=False),
        mtp_layer=mtp_mod,
    ).eval()
    drafter = NativeMTPDrafter.from_model(model)
    assert drafter is not None
    toks, dists = drafter.propose_with_dists(
        last_token_id=3,
        last_hidden=torch.randn((1, 1, hidden), dtype=torch.float32),
        k=2,
    )
    assert len(toks) == 2 and len(dists) == 2


def test_ngq2_slab_writer_default_chunk_rows(tmp_path: Path):
    import inspect

    sig = inspect.signature(NGQ2SlabWriter.__init__)
    assert sig.parameters["chunk_rows"].default == 32768

    torch.manual_seed(29)
    tbl = torch.randn((80, 300), dtype=torch.float32) * 0.2
    slab = tmp_path / "engram_fast.ngq2"
    writer = NGQ2SlabWriter(slab, trellis_depth=8)
    assert writer.chunk_rows == 32768
    writer.add_table("model.engram.table.weight", tbl)
    writer.finalize()
    dec = decode_ngq2_table(slab, "model.engram.table.weight")
    assert dec.shape == tbl.shape
    cos = float(torch.nn.functional.cosine_similarity(tbl.reshape(1, -1), dec.reshape(1, -1)))
    assert cos > 0.90


