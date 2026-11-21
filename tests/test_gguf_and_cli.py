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
    GGML_TYPE_BF16,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q4_1,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_0,
    GGML_TYPE_Q6_K,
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
    decode_gguf_tensor,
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

    res_hf_ins = subprocess.run(
        [*cli, "inspect", str(hf_out)],
        capture_output=True,
        text=True,
        check=True,
    )
    hf_ins = json.loads(res_hf_ins.stdout)
    assert hf_ins["quantized_layers"] == 7


def _safe_inv(arr: np.ndarray) -> np.ndarray:
    out = np.zeros_like(arr, dtype=np.float32)
    nz = arr != 0.0
    out[nz] = 1.0 / arr[nz]
    return out


def _encode_bf16(arr: np.ndarray, endian: str = "<") -> bytes:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding) >> np.uint32(16)).astype(f"{endian}u2").tobytes()


def _encode_q4_0(arr: np.ndarray, endian: str = "<") -> bytes:
    g = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(g), axis=1)
    d = np.where(amax > 0.0, amax / 7.0, 0.0).astype(f"{endian}f2")
    inv_d = _safe_inv(d.astype(np.float32))
    q = np.clip(np.rint(g * inv_d[:, None]) + 8.0, 0, 15).astype(np.uint8)
    qs = q[:, :16] | (q[:, 16:] << 4)
    dt = np.dtype([("d", f"{endian}f2"), ("qs", "u1", (16,))])
    blocks = np.empty(g.shape[0], dtype=dt)
    blocks["d"] = d
    blocks["qs"] = qs
    return blocks.tobytes()


def _encode_q4_1(arr: np.ndarray, endian: str = "<") -> bytes:
    g = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 32)
    vmin = np.min(g, axis=1)
    vmax = np.max(g, axis=1)
    d = ((vmax - vmin) / 15.0).astype(f"{endian}f2")
    m = vmin.astype(f"{endian}f2")
    inv_d = _safe_inv(d.astype(np.float32))
    q = np.clip(np.rint((g - m.astype(np.float32)[:, None]) * inv_d[:, None]), 0, 15).astype(np.uint8)
    qs = q[:, :16] | (q[:, 16:] << 4)
    dt = np.dtype([("d", f"{endian}f2"), ("m", f"{endian}f2"), ("qs", "u1", (16,))])
    blocks = np.empty(g.shape[0], dtype=dt)
    blocks["d"] = d
    blocks["m"] = m
    blocks["qs"] = qs
    return blocks.tobytes()


def _encode_q5_0(arr: np.ndarray, endian: str = "<") -> bytes:
    g = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(g), axis=1)
    d = np.where(amax > 0.0, amax / 15.0, 0.0).astype(f"{endian}f2")
    inv_d = _safe_inv(d.astype(np.float32))
    q = np.clip(np.rint(g * inv_d[:, None]) + 16.0, 0, 31).astype(np.uint32)
    qs = (q[:, :16] & 0x0F).astype(np.uint8) | ((q[:, 16:] & 0x0F).astype(np.uint8) << 4)
    bits = ((q >> np.uint32(4)) & np.uint32(1)) << np.arange(32, dtype=np.uint32)
    qh = np.bitwise_or.reduce(bits, axis=1).astype(f"{endian}u4")
    dt = np.dtype([("d", f"{endian}f2"), ("qh", f"{endian}u4"), ("qs", "u1", (16,))])
    blocks = np.empty(g.shape[0], dtype=dt)
    blocks["d"] = d
    blocks["qh"] = qh
    blocks["qs"] = qs
    return blocks.tobytes()


def _encode_q4_k(arr: np.ndarray, endian: str = "<") -> bytes:
    sub = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 8, 32)
    nb = sub.shape[0]
    sub_min = np.minimum(0.0, np.min(sub, axis=-1))
    sub_max = np.maximum(0.0, np.max(sub, axis=-1))
    neg_min = -sub_min
    sub_scale = (sub_max - sub_min) / 15.0

    d = (np.max(sub_scale, axis=1) / 63.0).astype(f"{endian}f2")
    dmin = (np.max(neg_min, axis=1) / 63.0).astype(f"{endian}f2")
    d_f32 = d.astype(np.float32)
    dmin_f32 = dmin.astype(np.float32)

    sc = np.clip(np.rint(sub_scale * _safe_inv(d_f32)[:, None]), 0, 63).astype(np.uint8)
    m = np.clip(np.rint(neg_min * _safe_inv(dmin_f32)[:, None]), 0, 63).astype(np.uint8)

    scales = np.zeros((nb, 12), dtype=np.uint8)
    scales[:, 0:4] = sc[:, 0:4] | ((sc[:, 4:8] >> 4) << 6)
    scales[:, 4:8] = m[:, 0:4] | ((m[:, 4:8] >> 4) << 6)
    scales[:, 8:12] = (sc[:, 4:8] & 0x0F) | ((m[:, 4:8] & 0x0F) << 4)

    eff_d = d_f32[:, None] * sc.astype(np.float32)
    eff_m = dmin_f32[:, None] * m.astype(np.float32)
    q = np.clip(np.rint((sub + eff_m[:, :, None]) * _safe_inv(eff_d)[:, :, None]), 0, 15).astype(np.uint8)
    q4 = q.reshape(nb, 4, 2, 32)
    qs = (q4[:, :, 0, :] | (q4[:, :, 1, :] << 4)).reshape(nb, 128)

    dt = np.dtype([
        ("d", f"{endian}f2"),
        ("dmin", f"{endian}f2"),
        ("scales", "u1", (12,)),
        ("qs", "u1", (128,)),
    ])
    blocks = np.empty(nb, dtype=dt)
    blocks["d"] = d
    blocks["dmin"] = dmin
    blocks["scales"] = scales
    blocks["qs"] = qs
    return blocks.tobytes()


def _encode_q6_k(arr: np.ndarray, endian: str = "<") -> bytes:
    sub = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 16, 16)
    nb = sub.shape[0]
    sub_scale = np.max(np.abs(sub), axis=-1) / 31.0
    d = (np.max(sub_scale, axis=1) / 127.0).astype(f"{endian}f2")
    d_f32 = d.astype(np.float32)

    sc = np.clip(np.rint(sub_scale * _safe_inv(d_f32)[:, None]), -127, 127).astype(np.int8)
    eff_d = d_f32[:, None] * sc.astype(np.float32)
    q = np.clip(np.rint(sub * _safe_inv(eff_d)[:, :, None]) + 32.0, 0, 63).astype(np.uint8)

    q_halves = q.reshape(nb, 2, 4, 32)
    q1, q2, q3, q4 = q_halves[:, :, 0, :], q_halves[:, :, 1, :], q_halves[:, :, 2, :], q_halves[:, :, 3, :]
    ql_lo = (q1 & 0x0F) | ((q3 & 0x0F) << 4)
    ql_hi = (q2 & 0x0F) | ((q4 & 0x0F) << 4)
    ql = np.concatenate([ql_lo, ql_hi], axis=2).reshape(nb, 128)
    qh = ((q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6)).reshape(nb, 64)

    dt = np.dtype([
        ("ql", "u1", (128,)),
        ("qh", "u1", (64,)),
        ("scales", "i1", (16,)),
        ("d", f"{endian}f2"),
    ])
    blocks = np.empty(nb, dtype=dt)
    blocks["ql"] = ql
    blocks["qh"] = qh
    blocks["scales"] = sc
    blocks["d"] = d
    return blocks.tobytes()


def _ref_dequant_q4_0(raw: bytes) -> np.ndarray:
    nb = len(raw) // 18
    out = np.empty(nb * 32, dtype=np.float32)
    for b in range(nb):
        off = b * 18
        d = float(np.frombuffer(raw[off : off + 2], dtype="<f2")[0])
        qs = raw[off + 2 : off + 18]
        for j in range(16):
            out[b * 32 + j] = ((qs[j] & 0x0F) - 8) * d
            out[b * 32 + j + 16] = ((qs[j] >> 4) - 8) * d
    return out


def _ref_dequant_q4_1(raw: bytes) -> np.ndarray:
    nb = len(raw) // 20
    out = np.empty(nb * 32, dtype=np.float32)
    for b in range(nb):
        off = b * 20
        d = float(np.frombuffer(raw[off : off + 2], dtype="<f2")[0])
        m = float(np.frombuffer(raw[off + 2 : off + 4], dtype="<f2")[0])
        qs = raw[off + 4 : off + 20]
        for j in range(16):
            out[b * 32 + j] = (qs[j] & 0x0F) * d + m
            out[b * 32 + j + 16] = (qs[j] >> 4) * d + m
    return out


def _ref_dequant_q5_0(raw: bytes) -> np.ndarray:
    nb = len(raw) // 22
    out = np.empty(nb * 32, dtype=np.float32)
    for b in range(nb):
        off = b * 22
        d = float(np.frombuffer(raw[off : off + 2], dtype="<f2")[0])
        qh = struct.unpack_from("<I", raw, off + 2)[0]
        qs = raw[off + 6 : off + 22]
        for j in range(16):
            xh_0 = ((qh >> j) << 4) & 0x10
            xh_1 = (qh >> (j + 12)) & 0x10
            out[b * 32 + j] = (((qs[j] & 0x0F) | xh_0) - 16) * d
            out[b * 32 + j + 16] = (((qs[j] >> 4) | xh_1) - 16) * d
    return out


def _ref_dequant_q4_k(raw: bytes) -> np.ndarray:
    nb = len(raw) // 144
    out = np.empty(nb * 256, dtype=np.float32)
    for b in range(nb):
        off = b * 144
        d = float(np.frombuffer(raw[off : off + 2], dtype="<f2")[0])
        dmin = float(np.frombuffer(raw[off + 2 : off + 4], dtype="<f2")[0])
        scales = raw[off + 4 : off + 16]
        qs = raw[off + 16 : off + 144]
        idx = b * 256
        is_idx = 0
        q_off = 0
        for _ in range(4):
            for step in (0, 1):
                j = is_idx + step
                if j < 4:
                    sc = scales[j] & 63
                    mv = scales[j + 4] & 63
                else:
                    sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4)
                    mv = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)
                d_eff = d * sc
                m_eff = dmin * mv
                for l in range(32):
                    nib = (qs[q_off + l] & 0x0F) if step == 0 else (qs[q_off + l] >> 4)
                    out[idx] = d_eff * nib - m_eff
                    idx += 1
            q_off += 32
            is_idx += 2
    return out


def _ref_dequant_q6_k(raw: bytes) -> np.ndarray:
    nb = len(raw) // 210
    out = np.empty(nb * 256, dtype=np.float32)
    for b in range(nb):
        off = b * 210
        ql = raw[off : off + 128]
        qh = raw[off + 128 : off + 192]
        sc = struct.unpack_from("<16b", raw, off + 192)
        d = float(np.frombuffer(raw[off + 208 : off + 210], dtype="<f2")[0])
        for h in range(2):
            y_base = b * 256 + h * 128
            ql_off = h * 64
            qh_off = h * 32
            sc_off = h * 8
            for l in range(32):
                is_idx = l // 16
                q1 = ((ql[ql_off + l] & 0x0F) | (((qh[qh_off + l] >> 0) & 3) << 4)) - 32
                q2 = ((ql[ql_off + l + 32] & 0x0F) | (((qh[qh_off + l] >> 2) & 3) << 4)) - 32
                q3 = ((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) - 32
                q4 = ((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) - 32
                out[y_base + l] = d * sc[sc_off + is_idx] * q1
                out[y_base + l + 32] = d * sc[sc_off + is_idx + 2] * q2
                out[y_base + l + 64] = d * sc[sc_off + is_idx + 4] * q3
                out[y_base + l + 96] = d * sc[sc_off + is_idx + 6] * q4
    return out


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_gguf_quant_decoders_match_reference_block_math_and_preserve_weights(tmp_path: Path):
    rng = np.random.default_rng(2026)

    # 1. Exact parity against scalar llama.cpp block loops on randomized raw bit patterns
    # (exercises every packed bit field including negative int8 scales in Q6_K and upper bits in Q4_K/Q5_0).
    nb32 = 8
    raw_q4_0 = bytearray()
    raw_q4_1 = bytearray()
    raw_q5_0 = bytearray()
    for _ in range(nb32):
        d = np.float16(rng.uniform(0.01, 0.5)).tobytes()
        m = np.float16(rng.uniform(-0.5, 0.5)).tobytes()
        qs = rng.integers(0, 256, size=16, dtype=np.uint8).tobytes()
        qh = struct.pack("<I", int(rng.integers(0, 1 << 32)))
        raw_q4_0 += d + qs
        raw_q4_1 += d + m + qs
        raw_q5_0 += d + qh + qs

    assert np.allclose(
        decode_gguf_tensor(bytes(raw_q4_0), (nb32 * 32,), GGML_TYPE_Q4_0),
        _ref_dequant_q4_0(bytes(raw_q4_0)),
        atol=1e-6,
    )
    assert np.allclose(
        decode_gguf_tensor(bytes(raw_q4_1), (nb32 * 32,), GGML_TYPE_Q4_1),
        _ref_dequant_q4_1(bytes(raw_q4_1)),
        atol=1e-6,
    )
    assert np.allclose(
        decode_gguf_tensor(bytes(raw_q5_0), (nb32 * 32,), GGML_TYPE_Q5_0),
        _ref_dequant_q5_0(bytes(raw_q5_0)),
        atol=1e-6,
    )

    nb256 = 4
    raw_q4_k = bytearray()
    raw_q6_k = bytearray()
    for _ in range(nb256):
        d = np.float16(rng.uniform(0.005, 0.2)).tobytes()
        dmin = np.float16(rng.uniform(0.005, 0.2)).tobytes()
        sc12 = rng.integers(0, 256, size=12, dtype=np.uint8).tobytes()
        qs128 = rng.integers(0, 256, size=128, dtype=np.uint8).tobytes()
        raw_q4_k += d + dmin + sc12 + qs128

        ql128 = rng.integers(0, 256, size=128, dtype=np.uint8).tobytes()
        qh64 = rng.integers(0, 256, size=64, dtype=np.uint8).tobytes()
        sc16 = rng.integers(-127, 128, size=16, dtype=np.int8).tobytes()
        raw_q6_k += ql128 + qh64 + sc16 + d

    assert np.allclose(
        decode_gguf_tensor(bytes(raw_q4_k), (nb256 * 256,), GGML_TYPE_Q4_K),
        _ref_dequant_q4_k(bytes(raw_q4_k)),
        atol=1e-6,
    )
    assert np.allclose(
        decode_gguf_tensor(bytes(raw_q6_k), (nb256 * 256,), GGML_TYPE_Q6_K),
        _ref_dequant_q6_k(bytes(raw_q6_k)),
        atol=1e-6,
    )

    # 2. Full GGUF v3 file round-trip with encoded weights across BF16, Q4_0, Q4_1, Q5_0, Q4_K, Q6_K.
    w = (rng.standard_normal((16, 256)) * 0.08).astype(np.float32)
    w[0, :256] = 0.0  # zero super-block / zero sub-blocks
    b_bf16 = _encode_bf16(w)
    b_q4_0 = _encode_q4_0(w)
    b_q4_1 = _encode_q4_1(w)
    b_q5_0 = _encode_q5_0(w)
    b_q4_k = _encode_q4_k(w)
    b_q6_k = _encode_q6_k(w)

    gguf_path = tmp_path / "all_quants.gguf"
    write_minimal_gguf(
        gguf_path,
        tensors={
            "w_bf16": (b_bf16, w.shape, GGML_TYPE_BF16),
            "w_q4_0": (b_q4_0, w.shape, GGML_TYPE_Q4_0),
            "w_q4_1": (b_q4_1, w.shape, GGML_TYPE_Q4_1),
            "w_q5_0": (b_q5_0, w.shape, GGML_TYPE_Q5_0),
            "w_q4_k": (b_q4_k, w.shape, GGML_TYPE_Q4_K),
            "w_q6_k": (b_q6_k, w.shape, GGML_TYPE_Q6_K),
        },
        metadata={"general.architecture": "llama"},
    )

    with GGUFReader(gguf_path) as reader:
        dec_bf16 = reader.read_tensor("w_bf16")
        dec_q4_0 = reader.read_tensor("w_q4_0")
        dec_q4_1 = reader.read_tensor("w_q4_1")
        dec_q5_0 = reader.read_tensor("w_q5_0")
        dec_q4_k = reader.read_tensor("w_q4_k")
        dec_q6_k = reader.read_tensor("w_q6_k")

    assert dec_bf16.shape == w.shape
    assert np.all(dec_bf16[0] == 0.0)
    assert np.max(np.abs(dec_bf16 - w)) < 1.5e-3

    assert np.allclose(dec_q4_0, _ref_dequant_q4_0(b_q4_0).reshape(w.shape), atol=1e-6)
    assert np.allclose(dec_q4_1, _ref_dequant_q4_1(b_q4_1).reshape(w.shape), atol=1e-6)
    assert np.allclose(dec_q5_0, _ref_dequant_q5_0(b_q5_0).reshape(w.shape), atol=1e-6)
    assert np.allclose(dec_q4_k, _ref_dequant_q4_k(b_q4_k).reshape(w.shape), atol=1e-6)
    assert np.allclose(dec_q6_k, _ref_dequant_q6_k(b_q6_k).reshape(w.shape), atol=1e-6)

    assert _cosine(dec_q4_0, w) > 0.990
    assert _cosine(dec_q4_1, w) > 0.990
    assert _cosine(dec_q5_0, w) > 0.997
    assert _cosine(dec_q4_k, w) > 0.993
    assert _cosine(dec_q6_k, w) > 0.999


def test_gguf_v3_big_endian_roundtrip(tmp_path: Path):
    rng = np.random.default_rng(77)
    w_f32 = (rng.standard_normal((8, 64)) * 0.05).astype(np.float32)
    w_bf16 = (rng.standard_normal((8, 64)) * 0.05).astype(np.float32)
    w_q5 = (rng.standard_normal((8, 64)) * 0.05).astype(np.float32)
    w_q4k = (rng.standard_normal((4, 256)) * 0.05).astype(np.float32)
    w_q6k = (rng.standard_normal((4, 256)) * 0.05).astype(np.float32)

    meta: dict[str, object] = {
        "general.architecture": "llama",
        "llama.block_count": 4,
        "llama.rope.freq_base": 500000.0,
        "test.arr": [10, 20, 30],
    }
    le_path = tmp_path / "model_le.gguf"
    be_path = tmp_path / "model_be.gguf"

    write_minimal_gguf(
        le_path,
        tensors={
            "w_f32": (w_f32, GGML_TYPE_F32),
            "w_bf16": (w_bf16, GGML_TYPE_BF16),
            "w_q5": (_encode_q5_0(w_q5, endian="<"), w_q5.shape, GGML_TYPE_Q5_0),
            "w_q4k": (_encode_q4_k(w_q4k, endian="<"), w_q4k.shape, GGML_TYPE_Q4_K),
            "w_q6k": (_encode_q6_k(w_q6k, endian="<"), w_q6k.shape, GGML_TYPE_Q6_K),
        },
        metadata=meta,
        version=3,
        endian="<",
    )
    write_minimal_gguf(
        be_path,
        tensors={
            "w_f32": (w_f32, GGML_TYPE_F32),
            "w_bf16": (w_bf16, GGML_TYPE_BF16),
            "w_q5": (_encode_q5_0(w_q5, endian=">"), w_q5.shape, GGML_TYPE_Q5_0),
            "w_q4k": (_encode_q4_k(w_q4k, endian=">"), w_q4k.shape, GGML_TYPE_Q4_K),
            "w_q6k": (_encode_q6_k(w_q6k, endian=">"), w_q6k.shape, GGML_TYPE_Q6_K),
        },
        metadata=meta,
        version=3,
        endian=">",
    )

    with GGUFReader(le_path) as r_le, GGUFReader(be_path) as r_be:
        assert r_be.version == 3
        assert r_be.endian == ">"
        assert r_be.metadata["general.architecture"] == "llama"
        assert r_be.metadata["llama.block_count"] == 4
        assert r_be.metadata["llama.rope.freq_base"] == pytest.approx(500000.0)
        assert r_be.metadata["test.arr"] == [10, 20, 30]

        for name in ("w_f32", "w_bf16", "w_q5", "w_q4k", "w_q6k"):
            arr_le = r_le.read_tensor(name)
            arr_be = r_be.read_tensor(name)
            assert np.array_equal(arr_be, arr_le)
            # Decoded array must be native byte order so torch.from_numpy succeeds.
            assert torch.from_numpy(arr_be).shape == arr_le.shape


def test_quantize_gguf_to_loom_multi_quant_with_q4_k_and_q6_k(tmp_path: Path):
    rng = np.random.default_rng(1337)
    w_q4k = (rng.standard_normal((128, 256)) * 0.04).astype(np.float32)
    w_q6k = (rng.standard_normal((128, 256)) * 0.04).astype(np.float32)
    w_q5_0 = (rng.standard_normal((64, 128)) * 0.04).astype(np.float32)
    w_q4_1 = (rng.standard_normal((64, 128)) * 0.04).astype(np.float32)
    w_q4_0 = (rng.standard_normal((64, 128)) * 0.04).astype(np.float32)
    w_embd = (rng.standard_normal((32, 128)) * 0.02).astype(np.float32)
    norm = np.ones((128,), dtype=np.float32)

    gguf_path = tmp_path / "multi_quant.gguf"
    write_minimal_gguf(
        gguf_path,
        tensors={
            "model.layers.0.self_attn.q_proj.weight": (_encode_q4_k(w_q4k), w_q4k.shape, GGML_TYPE_Q4_K),
            "model.layers.0.mlp.experts.0.up_proj.weight": (_encode_q6_k(w_q6k), w_q6k.shape, GGML_TYPE_Q6_K),
            "model.layers.0.self_attn.k_proj.weight": (_encode_q5_0(w_q5_0), w_q5_0.shape, GGML_TYPE_Q5_0),
            "model.layers.0.self_attn.v_proj.weight": (_encode_q4_1(w_q4_1), w_q4_1.shape, GGML_TYPE_Q4_1),
            "model.layers.0.mlp.shared_expert.down_proj.weight": (_encode_q4_0(w_q4_0), w_q4_0.shape, GGML_TYPE_Q4_0),
            "token_embd.weight": (w_embd, GGML_TYPE_BF16),
            "model.layers.0.input_layernorm.weight": (norm, GGML_TYPE_F32),
        },
        metadata={"general.architecture": "qwen2moe", "general.name": "multi-quant-mix"},
    )

    out_path = tmp_path / "multi_quant_loom.safetensors"
    policy = RoleQuantPolicy(dense_bits=3, routed_expert_bits=2, shared_expert_bits=8, trellis_depth=8)
    report = quantize_gguf_to_loom(gguf_path, out_path, policy=policy, mode="mse", seed=11)

    assert report.layers_quantized == 5
    assert report.by_role == {"dense": 3, "routed_expert": 1, "shared_expert": 1}

    qms, extra, meta = load_checkpoint(out_path)
    assert set(qms.keys()) == {
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.mlp.experts.0.up_proj",
    }
    assert qms["model.layers.0.self_attn.q_proj"].bits == 3
    assert qms["model.layers.0.mlp.experts.0.up_proj"].bits == 2
    assert "token_embd.weight" in extra
    assert "model.layers.0.input_layernorm.weight" in extra
    assert "model.layers.0.mlp.shared_expert.down_proj.int8_qweight" in extra
    assert meta["general.name"] == "multi-quant-mix"

    # End-to-end reconstructed CPTC-TQIR weights stay closely aligned with original FP32 inputs.
    rec_q4k = dequantize_matrix(qms["model.layers.0.self_attn.q_proj"]).numpy()
    rec_q6k = dequantize_matrix(qms["model.layers.0.mlp.experts.0.up_proj"]).numpy()
    assert _cosine(rec_q4k, w_q4k) > 0.975
    assert _cosine(rec_q6k, w_q6k) > 0.940
