"""Unit tests for Qwen3.8 NativeMTPDrafter, Int4MtpLinear, chat_drafters MTP detection, and Inkling filename fallback."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file as st_save_file

from mate._hf_utils import _apply_partial_rope
from mate.chat_drafters import detect_draft_model_kind, load_chat_drafter
from mate.inkling_mtp import InklingMtpDrafter
from mate.speculative import (
    Int4MtpLinear,
    NativeMTPDrafter,
    _build_mtp_rope_tables,
    _parse_mtp_state_dict,
    _rms_norm,
)


def _make_qwen38_mtp_state_dict(
    *,
    hidden_size: int = 64,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 16,
    intermediate_size: int = 128,
    gated_q: bool = True,
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    """Build a synthetic 15-tensor Qwen3.8-27B style mtp_drafter.safetensors state dict."""
    g = torch.Generator().manual_seed(seed)

    def _w(shape: tuple[int, ...], scale: float = 0.08) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(dtype=dtype)

    def _n(shape: tuple[int, ...]) -> torch.Tensor:
        return (0.05 * torch.randn(shape, generator=g, dtype=torch.float32)).to(dtype=dtype)

    q_out = (2 if gated_q else 1) * num_heads * head_dim
    kv_out = num_kv_heads * head_dim
    o_in = num_heads * head_dim

    return {
        "mtp.fc.weight": _w((hidden_size, 2 * hidden_size)),
        "mtp.pre_fc_norm_embedding.weight": _n((hidden_size,)),
        "mtp.pre_fc_norm_hidden.weight": _n((hidden_size,)),
        "mtp.norm.weight": _n((hidden_size,)),
        "mtp.layers.0.input_layernorm.weight": _n((hidden_size,)),
        "mtp.layers.0.post_attention_layernorm.weight": _n((hidden_size,)),
        "mtp.layers.0.self_attn.q_proj.weight": _w((q_out, hidden_size)),
        "mtp.layers.0.self_attn.k_proj.weight": _w((kv_out, hidden_size)),
        "mtp.layers.0.self_attn.v_proj.weight": _w((kv_out, hidden_size)),
        "mtp.layers.0.self_attn.o_proj.weight": _w((hidden_size, o_in)),
        "mtp.layers.0.self_attn.q_norm.weight": _n((head_dim,)),
        "mtp.layers.0.self_attn.k_norm.weight": _n((head_dim,)),
        "mtp.layers.0.mlp.gate_proj.weight": _w((intermediate_size, hidden_size)),
        "mtp.layers.0.mlp.up_proj.weight": _w((intermediate_size, hidden_size)),
        "mtp.layers.0.mlp.down_proj.weight": _w((hidden_size, intermediate_size)),
    }


def _module_weight_bytes(mod: nn.Module) -> int:
    total = 0
    for p in mod.parameters():
        total += p.numel() * p.element_size()
    for name, b in mod.named_buffers():
        if b is not None and "rope_" not in name:
            total += b.numel() * b.element_size()
    return total


def test_parse_qwen38_15_tensor_state_dict_and_exact_reference() -> None:
    hidden = 64
    num_heads = 4
    num_kv_heads = 2
    head_dim = 16
    partial_rotary_factor = 0.25
    rope_theta = 1000000.0
    rms_eps = 1e-6

    sd = _make_qwen38_mtp_state_dict(
        hidden_size=hidden,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        gated_q=True,
    )
    assert len(sd) == 15

    layers = _parse_mtp_state_dict(
        sd,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        max_seq_len=64,
        rms_eps=rms_eps,
        qwen35_norm=True,
        rope_theta=rope_theta,
        partial_rotary_factor=partial_rotary_factor,
    )
    assert len(layers) == 1
    layer = layers[0]
    attn = layer.self_attn
    assert attn is not None
    assert attn.has_q_gate is True
    assert attn.num_heads == num_heads
    assert attn.num_kv_heads == num_kv_heads
    assert attn.head_dim == head_dim
    assert attn.rotary_dim == 4  # 16 * 0.25
    assert attn.q_norm_w is not None
    assert attn.k_norm_w is not None
    assert layer.mlp is not None

    # Verify exact mathematical parity against manual Qwen3.8 reference (two steps so RoPE pos=0,1 matters).
    torch.manual_seed(7)
    x0 = torch.randn(1, 1, hidden)
    x1 = torch.randn(1, 1, hidden)

    out0 = attn(x0)
    out1 = attn(x1)

    cos_tab, sin_tab = _build_mtp_rope_tables(4, 64, rope_theta, device=torch.device("cpu"))
    k_hist: list[torch.Tensor] = []
    v_hist: list[torch.Tensor] = []
    ref_outs: list[torch.Tensor] = []
    for pos, x_step in enumerate((x0, x1)):
        h = _rms_norm(x_step, sd["mtp.layers.0.input_layernorm.weight"], eps=rms_eps, qwen35_norm=True)
        q_raw = F.linear(h, sd["mtp.layers.0.self_attn.q_proj.weight"]).view(1, 1, num_heads, head_dim * 2)
        q_h = q_raw[..., :head_dim]
        gate = q_raw[..., head_dim:].transpose(1, 2)
        k_h = F.linear(h, sd["mtp.layers.0.self_attn.k_proj.weight"]).view(1, 1, num_kv_heads, head_dim)
        v_h = F.linear(h, sd["mtp.layers.0.self_attn.v_proj.weight"]).view(1, 1, num_kv_heads, head_dim)
        q_h = _rms_norm(q_h, sd["mtp.layers.0.self_attn.q_norm.weight"], eps=rms_eps, qwen35_norm=True)
        k_h = _rms_norm(k_h, sd["mtp.layers.0.self_attn.k_norm.weight"], eps=rms_eps, qwen35_norm=True)
        q_bhsd = q_h.transpose(1, 2)
        k_bhsd = k_h.transpose(1, 2)
        v_bhsd = v_h.transpose(1, 2)
        cos = cos_tab[pos : pos + 1].view(1, 1, 1, 4)
        sin = sin_tab[pos : pos + 1].view(1, 1, 1, 4)
        q_bhsd, k_bhsd = _apply_partial_rope(q_bhsd, k_bhsd, cos, sin)
        k_hist.append(k_bhsd)
        v_hist.append(v_bhsd)
        k_all = torch.cat(k_hist, dim=2).repeat_interleave(num_heads // num_kv_heads, dim=1)
        v_all = torch.cat(v_hist, dim=2).repeat_interleave(num_heads // num_kv_heads, dim=1)
        a = F.scaled_dot_product_attention(q_bhsd, k_all, v_all, is_causal=False)
        a = a * torch.sigmoid(gate)
        merged = a.transpose(1, 2).contiguous().view(1, 1, num_heads * head_dim)
        ref_outs.append(x_step + F.linear(merged, sd["mtp.layers.0.self_attn.o_proj.weight"]))

    torch.testing.assert_close(out0, ref_outs[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out1, ref_outs[1], atol=1e-5, rtol=1e-5)


def test_from_safetensors_roundtrip_and_int4_quantization(tmp_path: Path) -> None:
    hidden = 128
    vocab = 96
    sd = _make_qwen38_mtp_state_dict(
        hidden_size=hidden,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        intermediate_size=256,
        gated_q=True,
        dtype=torch.bfloat16,
    )
    mtp_file = tmp_path / "mtp_drafter.safetensors"
    st_save_file(sd, str(mtp_file))

    cfg = {
        "model_type": "qwen3_8",
        "hidden_size": hidden,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "rms_norm_eps": 1e-6,
        "vocab_size": vocab,
        "rope_parameters": {
            "rope_theta": 1000000.0,
            "partial_rotary_factor": 0.25,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    torch.manual_seed(11)
    emb_mod = nn.Embedding(vocab, hidden).to(dtype=torch.bfloat16)
    head_mod = nn.Linear(hidden, vocab, bias=False).to(dtype=torch.bfloat16)

    # Test with callable wrappers as well as nn.Module.
    drafter_bf16 = NativeMTPDrafter.from_safetensors(
        tmp_path,
        device="cpu",
        dtype=torch.bfloat16,
        embed_tokens=lambda ids: emb_mod(ids),
        lm_head=lambda h: head_mod(h),
        quantize_4bit=False,
        max_seq_len=64,
    )
    assert drafter_bf16.qwen35_norm is True
    assert drafter_bf16.has_kv_cache is True
    assert drafter_bf16.mtp_layers[0].self_attn.rotary_dim == 8

    # Prefill KV sync + reset check.
    prefill_ids = [1, 4, 9, 12]
    prefill_h = torch.randn(1, len(prefill_ids), hidden, dtype=torch.bfloat16)
    drafter_bf16.sync_prefill_kv(prefill_ids, prefill_h)
    assert drafter_bf16.kv_seq_len == len(prefill_ids)

    h_last = torch.randn(1, 1, hidden, dtype=torch.bfloat16)
    nh_bf16, hh_bf16 = drafter_bf16.step_hidden(5, h_last)
    assert drafter_bf16.kv_seq_len == len(prefill_ids) + 1
    assert nh_bf16.shape == (1, 1, hidden)
    assert hh_bf16.shape == (1, 1, hidden)

    toks = drafter_bf16.propose(5, h_last, k=3, temperature=0.0)
    assert len(toks) == 3

    drafter_bf16.reset()
    assert drafter_bf16.kv_seq_len == 0

    # Measure BF16 vs Int4 weight footprint and numerical accuracy.
    bytes_bf16 = _module_weight_bytes(drafter_bf16.mtp_layers[0])
    drafter_bf16.sync_prefill_kv(prefill_ids, prefill_h)
    _, hh_ref = drafter_bf16.step_hidden(5, h_last)

    drafter_q4 = NativeMTPDrafter.from_safetensors(
        mtp_file,
        config=cfg,
        device="cpu",
        dtype=torch.bfloat16,
        embed_tokens=emb_mod,
        lm_head=head_mod,
        quantize_4bit=True,
        max_seq_len=64,
    )
    assert drafter_q4.quantized_4bit is True
    assert isinstance(drafter_q4.mtp_layers[0].eh_proj, Int4MtpLinear)
    bytes_q4 = _module_weight_bytes(drafter_q4.mtp_layers[0])
    assert bytes_q4 < bytes_bf16 * 0.35, f"expected >3x compression, got {bytes_q4} vs {bytes_bf16}"

    drafter_q4.sync_prefill_kv(prefill_ids, prefill_h)
    _, hh_q4 = drafter_q4.step_hidden(5, h_last)
    cos_sim = F.cosine_similarity(hh_ref.float().flatten(), hh_q4.float().flatten(), dim=0).item()
    assert cos_sim > 0.97, f"expected Int4 cosine similarity > 0.97, got {cos_sim:.4f}"


def test_chat_drafters_detect_native_mtp_and_inkling_mtp(tmp_path: Path) -> None:
    # 1. Local Qwen3.8 checkpoint with bundled mtp_drafter.safetensors -> 'native_mtp'
    qwen_dir = tmp_path / "qwen38_ckpt"
    qwen_dir.mkdir()
    sd = _make_qwen38_mtp_state_dict(hidden_size=64, num_heads=4, num_kv_heads=2, head_dim=16)
    mtp_path = qwen_dir / "mtp_drafter.safetensors"
    st_save_file(sd, str(mtp_path))
    (qwen_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_8", "hidden_size": 64, "vocab_size": 64}),
        encoding="utf-8",
    )

    assert detect_draft_model_kind(qwen_dir) == "native_mtp"
    assert detect_draft_model_kind(mtp_path) == "native_mtp"

    # Also verify load_chat_drafter returns NativeMTPDrafter.
    emb = nn.Embedding(64, 64)
    lm_head = nn.Linear(64, 64, bias=False)
    fake_runner = SimpleNamespace(
        device="cpu",
        dtype=torch.float32,
        max_seq_len=64,
        embed_tokens_module=emb,
        lm_head_module=lm_head,
        model=SimpleNamespace(config=SimpleNamespace(model_type="qwen3_8", vocab_size=64)),
    )
    loaded = load_chat_drafter(qwen_dir, fake_runner, draft_bits=4)
    assert isinstance(loaded, NativeMTPDrafter)
    assert loaded.quantized_4bit is True

    # 2. Local Inkling checkpoint with mtp_drafter.safetensors or mtp.safetensors -> 'inkling_mtp'
    ink_dir1 = tmp_path / "inkling_drafter_name"
    ink_dir1.mkdir()
    st_save_file({"mask_embed": torch.zeros(16)}, str(ink_dir1 / "mtp_drafter.safetensors"))
    (ink_dir1 / "config.json").write_text(
        json.dumps({"model_type": "inkling", "mtp_config": {"block_size": 8}}),
        encoding="utf-8",
    )
    assert detect_draft_model_kind(ink_dir1) == "inkling_mtp"
    assert detect_draft_model_kind(ink_dir1 / "mtp_drafter.safetensors") == "inkling_mtp"

    ink_dir2 = tmp_path / "inkling_mtp_name"
    ink_dir2.mkdir()
    st_save_file({"mask_embed": torch.zeros(16)}, str(ink_dir2 / "mtp.safetensors"))
    (ink_dir2 / "config.json").write_text(
        json.dumps({"model_type": "inkling"}),
        encoding="utf-8",
    )
    assert detect_draft_model_kind(ink_dir2) == "inkling_mtp"


def test_inkling_mtp_filename_fallback(tmp_path: Path) -> None:
    from tests.test_inkling_mtp import _build_synthetic_mtp_state_dict

    hidden = 64
    vocab = 96
    sd = _build_synthetic_mtp_state_dict(hidden_size=hidden, padded_vocab_size=vocab)
    emb = nn.Embedding(vocab, hidden)
    lm_head = nn.Linear(hidden, vocab, bias=False)

    # Case A: directory with mtp_drafter.safetensors only (loaded via from_pretrained & from_safetensors).
    dir_drafter = tmp_path / "with_mtp_drafter"
    dir_drafter.mkdir()
    st_save_file(sd, str(dir_drafter / "mtp_drafter.safetensors"))
    d1 = InklingMtpDrafter.from_pretrained(
        dir_drafter, embed_weight=emb, lm_head=lm_head, device="cpu", dtype=torch.float32
    )
    assert isinstance(d1, InklingMtpDrafter)

    # Case B: directory with mtp.safetensors only.
    dir_mtp = tmp_path / "with_mtp"
    dir_mtp.mkdir()
    st_save_file(sd, str(dir_mtp / "mtp.safetensors"))
    d2 = InklingMtpDrafter.from_safetensors(
        dir_mtp, embed_weight=emb, lm_head=lm_head, device="cpu", dtype=torch.float32
    )
    assert isinstance(d2, InklingMtpDrafter)

    # Case C: empty directory raises FileNotFoundError mentioning both filenames.
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="mtp_drafter.safetensors.*mtp.safetensors"):
        InklingMtpDrafter.from_pretrained(
            empty_dir, embed_weight=emb, lm_head=lm_head, device="cpu", dtype=torch.float32
        )
