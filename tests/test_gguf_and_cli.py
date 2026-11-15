from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from loom.gguf_import import (
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_Q8_0,
    GGUF_MAGIC,
    GGUF_TYPE_BOOL,
    GGUF_TYPE_FLOAT64,
    GGUF_TYPE_INT8,
    GGUF_TYPE_INT16,
    GGUF_TYPE_INT64,
    GGUF_TYPE_UINT8,
    GGUF_TYPE_UINT16,
    GGUF_TYPE_UINT64,
    GGUFReader,
    GGUFValue,
    quantize_gguf_to_loom,
    write_minimal_gguf,
)
from loom.moe import RoleQuantPolicy
from loom.quantize import dequantize_matrix, load_checkpoint


def _loom_cli_cmd() -> list[str]:
    cli_bin = Path(sys.executable).parent / "loom"
    if cli_bin.is_file():
        return [str(cli_bin)]
    return [sys.executable, "-m", "loom.cli"]


def test_gguf_v3_roundtrip_all_metadata_types_and_f32_f16_q8_0_tensors(tmp_path: Path):
    rng = np.random.default_rng(17)
    w_f32 = (rng.standard_normal((64, 128)) * 0.04).astype(np.float32)
    w_f16 = (rng.standard_normal((96, 128)) * 0.04).astype(np.float32)
    w_q8 = (rng.standard_normal((64, 256)) * 0.05).astype(np.float32)
    w_q8[0, :32] = 0.0  # exercise zero-scale Q8_0 block
    norm_1d = rng.uniform(0.8, 1.2, size=(128,)).astype(np.float32)

    meta: dict[str, object] = {
        "general.architecture": "llama",
        "general.name": "mini-moe-test",
        "test.u8": GGUFValue(GGUF_TYPE_UINT8, 250),
        "test.i8": GGUFValue(GGUF_TYPE_INT8, -42),
        "test.u16": GGUFValue(GGUF_TYPE_UINT16, 61000),
        "test.i16": GGUFValue(GGUF_TYPE_INT16, -1234),
        "llama.block_count": 2,
        "test.i32": -9001,
        "test.u64": GGUFValue(GGUF_TYPE_UINT64, 1 << 40),
        "test.i64": GGUFValue(GGUF_TYPE_INT64, -(1 << 38)),
        "llama.rope.freq_base": 10000.0,
        "test.f64": GGUFValue(GGUF_TYPE_FLOAT64, 1.0 / 3.0),
        "test.flag_t": True,
        "test.flag_f": GGUFValue(GGUF_TYPE_BOOL, False),
        "tokenizer.ggml.tokens": ["<s>", "</s>", "hello", "world"],
        "test.ints": [1, -2, 3, -4],
        "test.floats": [0.25, 0.5, 1.5],
        "test.bools": [True, False, True],
        "test.empty": [],
        "test.nested": [[1, 2], [3, 4]],
    }

    gguf_path = tmp_path / "mini_v3.gguf"
    write_minimal_gguf(
        gguf_path,
        tensors={
            "model.layers.0.self_attn.q_proj.weight": (w_f32, GGML_TYPE_F32),
            "model.layers.0.self_attn.k_proj.weight": (w_f16, GGML_TYPE_F16),
            "model.layers.0.mlp.down_proj.weight": (w_q8, GGML_TYPE_Q8_0),
            "model.layers.0.input_layernorm.weight": (norm_1d, GGML_TYPE_F32),
        },
        metadata=meta,
        alignment=64,
        version=3,
    )

    with GGUFReader(gguf_path) as reader:
        assert reader.version == 3
        assert reader.alignment == 64
        assert reader.data_offset % 64 == 0

        assert reader.metadata["general.architecture"] == "llama"
        assert reader.metadata["general.name"] == "mini-moe-test"
        assert reader.metadata["test.u8"] == 250
        assert reader.metadata["test.i8"] == -42
        assert reader.metadata["test.u16"] == 61000
        assert reader.metadata["test.i16"] == -1234
        assert reader.metadata["llama.block_count"] == 2
        assert reader.metadata["test.i32"] == -9001
        assert reader.metadata["test.u64"] == 1 << 40
        assert reader.metadata["test.i64"] == -(1 << 38)
        assert reader.metadata["llama.rope.freq_base"] == pytest.approx(10000.0)
        assert reader.metadata["test.f64"] == pytest.approx(1.0 / 3.0, rel=1e-12)
        assert reader.metadata["test.flag_t"] is True
        assert reader.metadata["test.flag_f"] is False
        assert reader.metadata["tokenizer.ggml.tokens"] == ["<s>", "</s>", "hello", "world"]
        assert reader.metadata["test.ints"] == [1, -2, 3, -4]
        assert reader.metadata["test.floats"] == pytest.approx([0.25, 0.5, 1.5])
        assert reader.metadata["test.bools"] == [True, False, True]
        assert reader.metadata["test.empty"] == []
        assert reader.metadata["test.nested"] == [[1, 2], [3, 4]]

        q_dec = reader.read_tensor("model.layers.0.self_attn.q_proj.weight")
        k_dec = reader.read_tensor("model.layers.0.self_attn.k_proj.weight")
        d_dec = reader.read_tensor("model.layers.0.mlp.down_proj.weight")
        n_dec = reader.read_tensor("model.layers.0.input_layernorm.weight")

        assert q_dec.shape == (64, 128)
        assert k_dec.shape == (96, 128)
        assert d_dec.shape == (64, 256)
        assert n_dec.shape == (128,)

        assert np.array_equal(q_dec, w_f32)
        assert np.allclose(k_dec, w_f16.astype(np.float16).astype(np.float32), atol=1e-6)
        assert np.all(d_dec[0, :32] == 0.0)
        # Q8_0 has 127 levels per 32-element block; max error stays under ~1% of block peak.
        assert np.max(np.abs(d_dec - w_q8)) < 2.5e-3
        assert np.array_equal(n_dec, norm_1d)


def test_gguf_v2_supported_and_invalid_files_rejected(tmp_path: Path):
    w = np.arange(64, dtype=np.float32).reshape(2, 32)
    v2_path = tmp_path / "mini_v2.gguf"
    write_minimal_gguf(v2_path, {"blk.0.attn_q.weight": (w, GGML_TYPE_F32)}, version=2)
    reader = GGUFReader(v2_path)
    assert reader.version == 2
    assert np.array_equal(reader.read_tensor("blk.0.attn_q.weight"), w)

    bad_magic = tmp_path / "bad_magic.gguf"
    bad_magic.write_bytes(b"NOPE" + struct.pack("<IQQ", 3, 0, 0))
    with pytest.raises(ValueError, match="magic"):
        GGUFReader(bad_magic)

    bad_ver = tmp_path / "bad_ver.gguf"
    bad_ver.write_bytes(GGUF_MAGIC + struct.pack("<IQQ", 1, 0, 0))
    with pytest.raises(ValueError, match="version"):
        GGUFReader(bad_ver)

    # Craft a header with an unsupported tensor type (16 = IQ2_XXS) and verify read_tensor fails cleanly.
    name_bytes = b"blk.0.attn_q.weight"
    unsup_path = tmp_path / "unsupported_iq2.gguf"
    hdr = bytearray()
    hdr += GGUF_MAGIC
    hdr += struct.pack("<IQQ", 3, 1, 0)
    hdr += struct.pack("<Q", len(name_bytes)) + name_bytes
    hdr += struct.pack("<IQQ", 2, 128, 64)
    hdr += struct.pack("<IQ", 16, 0)
    unsup_path.write_bytes(bytes(hdr))
    r_unsup = GGUFReader(unsup_path)
    with pytest.raises(NotImplementedError, match="unsupported GGUF tensor type 16"):
        r_unsup.read_tensor("blk.0.attn_q.weight")


def test_quantize_gguf_to_loom_respects_roles_and_preserves_norms_and_embeddings(tmp_path: Path):
    rng = np.random.default_rng(42)
    w_dense = (rng.standard_normal((128, 128)) * 0.04).astype(np.float32)
    w_routed = (rng.standard_normal((128, 128)) * 0.04).astype(np.float32)
    w_shared = (rng.standard_normal((64, 128)) * 0.04).astype(np.float32)
    w_embd = (rng.standard_normal((32, 128)) * 0.02).astype(np.float32)
    w_head = (rng.standard_normal((32, 128)) * 0.02).astype(np.float32)
    norm = np.ones((128,), dtype=np.float32)

    gguf_path = tmp_path / "hybrid.gguf"
    write_minimal_gguf(
        gguf_path,
        tensors={
            "model.layers.0.self_attn.q_proj.weight": (w_dense, GGML_TYPE_F32),
            "model.layers.0.mlp.experts.0.up_proj.weight": (w_routed, GGML_TYPE_F16),
            "model.layers.0.mlp.shared_expert.down_proj.weight": (w_shared, GGML_TYPE_Q8_0),
            "token_embd.weight": (w_embd, GGML_TYPE_F16),
            "lm_head.weight": (w_head, GGML_TYPE_F32),
            "model.layers.0.input_layernorm.weight": (norm, GGML_TYPE_F32),
        },
        metadata={"general.architecture": "qwen2moe", "general.name": "hybrid-mini"},
    )

    out_path = tmp_path / "hybrid.safetensors"
    policy = RoleQuantPolicy(dense_bits=3, routed_expert_bits=2, shared_expert_bits=8, trellis_depth=8)
    report = quantize_gguf_to_loom(gguf_path, out_path, policy=policy, mode="mse", seed=7)

    assert report.layers_quantized == 3
    assert report.by_role == {"dense": 1, "routed_expert": 1, "shared_expert": 1}
    assert report.compression_ratio > 2.5

    qms, extra, meta = load_checkpoint(out_path)
    assert set(qms.keys()) == {
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.mlp.experts.0.up_proj",
    }
    assert qms["model.layers.0.self_attn.q_proj"].bits == 3
    assert qms["model.layers.0.self_attn.q_proj"].role == "dense"
    assert qms["model.layers.0.mlp.experts.0.up_proj"].bits == 2
    assert qms["model.layers.0.mlp.experts.0.up_proj"].role == "routed_expert"

    assert "token_embd.weight" in extra
    assert "lm_head.weight" in extra
    assert "model.layers.0.input_layernorm.weight" in extra
    assert "model.layers.0.mlp.shared_expert.down_proj.int8_qweight" in extra
    assert "model.layers.0.mlp.shared_expert.down_proj.int8_scales" in extra
    assert torch.equal(extra["model.layers.0.input_layernorm.weight"], torch.from_numpy(norm))
    assert meta["source_format"] == "gguf"
    assert meta["gguf_version"] == 3
    assert meta["general.architecture"] == "qwen2moe"

    # Reconstructed dense weight should preserve high cosine similarity with the input matrix.
    w_rec = dequantize_matrix(qms["model.layers.0.self_attn.q_proj"]).numpy()
    cos = float(np.dot(w_rec.ravel(), w_dense.ravel()) / (np.linalg.norm(w_rec) * np.linalg.norm(w_dense)))
    assert cos > 0.98


def test_cli_quantize_and_inspect_gguf_and_hf_end_to_end(tmp_path: Path):
    rng = np.random.default_rng(99)
    gguf_path = tmp_path / "cli_input.gguf"
    write_minimal_gguf(
        gguf_path,
        tensors={
            "model.layers.0.self_attn.q_proj.weight": (
                (rng.standard_normal((128, 128)) * 0.04).astype(np.float32),
                GGML_TYPE_Q8_0,
            ),
            "model.layers.0.mlp.experts.0.gate_proj.weight": (
                (rng.standard_normal((128, 128)) * 0.04).astype(np.float32),
                GGML_TYPE_F16,
            ),
            "model.norm.weight": (np.ones((128,), dtype=np.float32), GGML_TYPE_F32),
        },
        metadata={"general.architecture": "llama", "general.name": "cli-test"},
    )

    out_ckpt = tmp_path / "cli_out.safetensors"
    cli = _loom_cli_cmd()
    res_q = subprocess.run(
        [
            *cli,
            "quantize",
            str(gguf_path),
            "-o",
            str(out_ckpt),
            "--bits",
            "3",
            "--routed-bits",
            "2",
            "--depth",
            "8",
            "--beam",
            "0",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    q_info = json.loads(res_q.stdout)
    assert q_info["layers_quantized"] == 2
    assert q_info["by_role"] == {"dense": 1, "routed_expert": 1}
    assert out_ckpt.is_file()

    res_i = subprocess.run(
        [*cli, "inspect", str(out_ckpt)],
        capture_output=True,
        text=True,
        check=True,
    )
    ins_info = json.loads(res_i.stdout)
    assert ins_info["quantized_layers"] == 2
    assert ins_info["extra_tensors"] == 1
    assert ins_info["total_params"] == 2 * 128 * 128
    assert 2.0 < ins_info["avg_bpw"] < 3.5
    assert ins_info["model_meta"]["general.name"] == "cli-test"

    # Missing GGUF path must exit non-zero with a single-line error on stderr.
    res_err = subprocess.run(
        [*cli, "quantize", str(tmp_path / "missing.gguf"), "-o", str(tmp_path / "nope.safetensors")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_err.returncode != 0
    assert "not found" in res_err.stderr.lower()

    # Local Hugging Face model directory path (offline, zero network).
    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    hf_dir = tmp_path / "tiny_llama_hf"
    transformers.LlamaForCausalLM(cfg).save_pretrained(hf_dir)

    hf_out = tmp_path / "tiny_llama_loom.safetensors"
    res_hf = subprocess.run(
        [*cli, "quantize", str(hf_dir), "-o", str(hf_out), "--bits", "3", "--depth", "8"],
        capture_output=True,
        text=True,
        check=True,
    )
    hf_info = json.loads(res_hf.stdout)
    assert hf_info["layers_quantized"] == 7  # q, k, v, o, gate, up, down
    assert hf_out.is_file()

