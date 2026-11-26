"""Tests for AWQ/GPTQ/bnb-NF4 importers, dynamic mixed-precision wiring, and tower handling."""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import save_file

from mate.double_hadamard import DoubleHadamardTrellisLinear
from mate.hf import attach_trellis_qlora, export_quantized_model, quantize_model
from mate.linear import TrellisLinear
from mate.mlx_import import (
    _AWQ_ORDER_MAP,
    _BNB_NF4_TABLE,
    convert_awq_gptq_to_mate,
    convert_bnb_nf4_to_mate,
    dequantize_awq,
    dequantize_bnb_nf4,
    dequantize_gptq,
    detect_checkpoint_format,
)
from mate.moe import RoleQuantPolicy
from mate.quantize import load_checkpoint


def _pack_awq_4bit(q_in_out: torch.Tensor) -> torch.Tensor:
    in_f, out_f = q_in_out.shape
    assert out_f % 8 == 0
    q = q_in_out.reshape(in_f, out_f // 8, 8).to(torch.int64)
    packed = torch.zeros((in_f, out_f // 8), dtype=torch.int64)
    for slot, order_pos in enumerate(_AWQ_ORDER_MAP):
        packed |= (q[:, :, slot] & 0xF) << (order_pos * 4)
    return packed.to(torch.int32)


def _pack_gptq_4bit_rows(q_in_out: torch.Tensor) -> torch.Tensor:
    in_f, out_f = q_in_out.shape
    assert in_f % 8 == 0
    q = q_in_out.reshape(in_f // 8, 8, out_f).to(torch.int64)
    packed = torch.zeros((in_f // 8, out_f), dtype=torch.int64)
    for i in range(8):
        packed |= (q[:, i, :] & 0xF) << (i * 4)
    return packed.to(torch.int32)


def _pack_gptq_4bit_cols(q_grp_out: torch.Tensor) -> torch.Tensor:
    n_g, out_f = q_grp_out.shape
    assert out_f % 8 == 0
    q = q_grp_out.reshape(n_g, out_f // 8, 8).to(torch.int64)
    packed = torch.zeros((n_g, out_f // 8), dtype=torch.int64)
    for i in range(8):
        packed |= (q[:, :, i] & 0xF) << (i * 4)
    return packed.to(torch.int32)


def test_awq_dequantize_detect_and_convert(tmp_path: Path) -> None:
    torch.manual_seed(0)
    in_f, out_f, gs = 128, 64, 64
    n_g = in_f // gs
    q_int = torch.randint(0, 16, (in_f, out_f), dtype=torch.int64)
    z_int = torch.randint(0, 16, (n_g, out_f), dtype=torch.int64)
    scales = (torch.rand(n_g, out_f) * 0.05 + 0.01).to(torch.float16)

    qweight = _pack_awq_4bit(q_int)
    qzeros = _pack_awq_4bit(z_int)
    expected = ((q_int.float() - z_int.float().repeat_interleave(gs, dim=0)) * scales.float().repeat_interleave(gs, dim=0)).T

    got = dequantize_awq(qweight, qzeros, scales, bits=4, group_size=gs)
    assert got.shape == (out_f, in_f)
    assert torch.allclose(got, expected, atol=1e-5)

    src_dir = tmp_path / "awq_model"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(
        json.dumps({"model_type": "llama", "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": gs}}),
        encoding="utf-8",
    )
    save_file(
        {
            "model.layers.0.self_attn.q_proj.qweight": qweight,
            "model.layers.0.self_attn.q_proj.qzeros": qzeros,
            "model.layers.0.self_attn.q_proj.scales": scales,
            "model.embed_tokens.weight": torch.randn(32, 64, dtype=torch.bfloat16),
        },
        str(src_dir / "model.safetensors"),
    )
    assert detect_checkpoint_format(src_dir) == "awq"

    out_st = tmp_path / "awq_out.safetensors"
    rep = convert_awq_gptq_to_mate(src_dir, out_st, policy=RoleQuantPolicy(dense_bits=3, trellis_depth=8))
    assert rep.layers_quantized == 1
    qms, extra, meta = load_checkpoint(out_st)
    assert "model.layers.0.self_attn.q_proj" in qms
    assert "model.embed_tokens.weight" in extra
    assert meta["source_format"] == "awq"


def test_gptq_dequantize_detect_and_convert(tmp_path: Path) -> None:
    torch.manual_seed(1)
    in_f, out_f, gs = 128, 64, 64
    n_g = in_f // gs
    q_int = torch.randint(0, 16, (in_f, out_f), dtype=torch.int64)
    z_stored = torch.randint(0, 15, (n_g, out_f), dtype=torch.int64)
    scales = (torch.rand(n_g, out_f) * 0.05 + 0.01).to(torch.float16)
    g_idx = torch.arange(in_f, dtype=torch.int32) // gs

    qweight = _pack_gptq_4bit_rows(q_int)
    qzeros = _pack_gptq_4bit_cols(z_stored)
    expected = ((q_int.float() - (z_stored.float() + 1.0)[g_idx.long()]) * scales.float()[g_idx.long()]).T

    got = dequantize_gptq(qweight, qzeros, scales, g_idx=g_idx, bits=4, group_size=gs)
    assert got.shape == (out_f, in_f)
    assert torch.allclose(got, expected, atol=1e-5)

    src_dir = tmp_path / "gptq_model"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": gs}}),
        encoding="utf-8",
    )
    save_file(
        {
            "model.layers.0.mlp.down_proj.qweight": qweight,
            "model.layers.0.mlp.down_proj.qzeros": qzeros,
            "model.layers.0.mlp.down_proj.scales": scales,
            "model.layers.0.mlp.down_proj.g_idx": g_idx,
        },
        str(src_dir / "model.safetensors"),
    )
    assert detect_checkpoint_format(src_dir) == "gptq"

    out_st = tmp_path / "gptq_out.safetensors"
    rep = convert_awq_gptq_to_mate(src_dir, out_st, policy=RoleQuantPolicy(dense_bits=3, trellis_depth=8))
    assert rep.layers_quantized == 1
    qms, _, meta = load_checkpoint(out_st)
    assert "model.layers.0.mlp.down_proj" in qms
    assert meta["source_format"] == "gptq"


def test_bnb_nf4_dequantize_detect_and_convert(tmp_path: Path) -> None:
    torch.manual_seed(2)
    out_f, in_f, bs = 64, 128, 64
    total = out_f * in_f
    idx = torch.randint(0, 16, (total,), dtype=torch.uint8)
    packed = ((idx[0::2] << 4) | idx[1::2]).reshape(-1, 1)
    absmax = (torch.rand(total // bs, dtype=torch.float32) * 0.5 + 0.1)

    expected = (_BNB_NF4_TABLE[idx.long()] * absmax.repeat_interleave(bs)).reshape(out_f, in_f)
    got = dequantize_bnb_nf4(packed, absmax, shape=(out_f, in_f), blocksize=bs)
    assert torch.allclose(got, expected, atol=1e-6)

    src_dir = tmp_path / "bnb_model"
    src_dir.mkdir()
    qstate_bytes = json.dumps({"shape": [out_f, in_f], "blocksize": bs, "dtype": "bfloat16"}).encode("utf-8")
    qstate_t = torch.tensor(list(qstate_bytes), dtype=torch.uint8)
    save_file(
        {
            "model.layers.0.self_attn.v_proj.weight": packed,
            "model.layers.0.self_attn.v_proj.weight.absmax": absmax,
            "model.layers.0.self_attn.v_proj.weight.quant_state.bitsandbytes__nf4": qstate_t,
        },
        str(src_dir / "model.safetensors"),
    )
    assert detect_checkpoint_format(src_dir) == "bnb_nf4"

    out_st = tmp_path / "bnb_out.safetensors"
    rep = convert_bnb_nf4_to_mate(src_dir, out_st, policy=RoleQuantPolicy(dense_bits=3, trellis_depth=8))
    assert rep.layers_quantized == 1
    qms, _, meta = load_checkpoint(out_st)
    assert "model.layers.0.self_attn.v_proj" in qms
    assert meta["source_format"] == "bnb_nf4"


class _TinyMultimodalModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "q_proj": nn.Linear(128, 128, bias=False),
                        "down_proj": nn.Linear(128, 128, bias=False),
                    }
                )
                for _ in range(4)
            ]
        )
        self.visual = nn.ModuleDict({"proj": nn.Linear(128, 128, bias=False)})
        self.mtp = nn.ModuleDict({"head": nn.Linear(128, 128, bias=False)})
        self.lm_head = nn.Linear(128, 64, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.layers:
            h = blk["down_proj"](torch.relu(blk["q_proj"](h)))
        return self.lm_head(h)


def test_hf_dynamic_bpw_double_hadamard_and_tower_preservation(tmp_path: Path) -> None:
    torch.manual_seed(3)
    model = _TinyMultimodalModel()
    cal = [torch.randn(2, 16, 128)]

    rep = quantize_model(
        model,
        policy=RoleQuantPolicy(trellis_depth=8),
        mode="ldlq",
        calibration_batches=cal,
        target_bpw=3.0,
        double_hadamard=True,
        quantize_towers=False,
    )
    assert rep.layers_quantized == 8
    assert rep.bit_histogram is not None
    assert abs(rep.avg_bpw - 3.0) < 0.25
    assert isinstance(model.layers[0]["q_proj"], DoubleHadamardTrellisLinear)
    # Vision and MTP towers stay untouched in original nn.Linear by default.
    assert isinstance(model.visual["proj"], nn.Linear)
    assert isinstance(model.mtp["head"], nn.Linear)

    trainable, _ = attach_trellis_qlora(model, r=4, alpha=8.0, target_suffixes=("q_proj",))
    assert trainable > 0
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-1)
    x = torch.randn(2, 8, 128)
    for _ in range(2):
        opt.zero_grad()
        loss = model(x).pow(2).mean()
        loss.backward()
        opt.step()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and g.abs().sum().item() > 0 for g in grads)

    out_keep = tmp_path / "keep_mtp.safetensors"
    export_quantized_model(model, str(out_keep), include_unquantized=True, drop_mtp=False)
    _, extra_keep, _ = load_checkpoint(out_keep)
    assert "visual.proj.weight" in extra_keep
    assert "mtp.head.weight" in extra_keep

    out_drop = tmp_path / "drop_mtp.safetensors"
    export_quantized_model(model, str(out_drop), include_unquantized=True, drop_mtp=True)
    _, extra_drop, _ = load_checkpoint(out_drop)
    assert "visual.proj.weight" in extra_drop
    assert "mtp.head.weight" not in extra_drop

    # Opt-in tower quantization quantizes visual + mtp while keeping lm_head untouched.
    model2 = _TinyMultimodalModel()
    rep2 = quantize_model(
        model2,
        policy=RoleQuantPolicy(dense_bits=3, trellis_depth=8),
        mode="mse",
        quantize_towers=True,
        tower_bits=4,
    )
    assert rep2.layers_quantized == 10
    assert isinstance(model2.visual["proj"], TrellisLinear)
    assert model2.visual["proj"].bits == 4
    assert isinstance(model2.mtp["head"], TrellisLinear)
    assert isinstance(model2.lm_head, nn.Linear)
