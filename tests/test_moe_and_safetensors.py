from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from loom.hf import attach_trellis_qlora, export_quantized_model, quantize_model
from loom.linear import TrellisLinear
from loom.moe import Int8Linear, RoleQuantPolicy, TrellisMoEBlock
from loom.quantize import dequantize_matrix, load_checkpoint, quantize_matrix, save_checkpoint


def test_safetensors_checkpoint_roundtrip_is_bit_exact(tmp_path: Path):
    torch.manual_seed(4)
    w0 = torch.randn(64, 256) * 0.05
    w1 = torch.randn(128, 128) * 0.05
    qm0 = quantize_matrix(w0, bits=3, trellis_depth=10, role="dense", seed=1)
    qm1 = quantize_matrix(w1, bits=2, trellis_depth=10, role="routed_expert", seed=2)

    ckpt = tmp_path / "model.safetensors"
    save_checkpoint(ckpt, {"attn.q_proj": qm0, "moe.experts.0.up_proj": qm1}, model_meta={"arch": "mini"})
    loaded, extra, meta = load_checkpoint(ckpt)

    assert extra == {}
    assert meta["arch"] == "mini"
    assert torch.equal(loaded["attn.q_proj"].packed, qm0.packed)
    assert torch.equal(loaded["moe.experts.0.up_proj"].packed, qm1.packed)
    assert loaded["moe.experts.0.up_proj"].role == "routed_expert"
    assert torch.allclose(dequantize_matrix(loaded["attn.q_proj"]), dequantize_matrix(qm0))


def test_moe_lru_pager_bypasses_when_resident_and_evicts_when_constrained():
    torch.manual_seed(7)
    pol = RoleQuantPolicy(routed_expert_bits=2, trellis_depth=8)

    # Resident budget >= num_experts must bypass disk paging completely.
    moe_res = TrellisMoEBlock(
        hidden_dim=128, expert_dim=128, num_experts=4, top_k=2,
        shared_dim=128, policy=pol, resident_budget=4, seed=1,
    )
    assert moe_res.pager.bypassed is True
    x = torch.randn(2, 6, 128)
    y_res = moe_res(x)
    assert y_res.shape == x.shape
    assert moe_res.pager.misses == 0

    # Constrained resident budget pages cold experts to disk and matches resident output exactly.
    moe_paged = TrellisMoEBlock(
        hidden_dim=128, expert_dim=128, num_experts=4, top_k=2,
        shared_dim=128, policy=pol, resident_budget=2, seed=1,
    )
    moe_paged.router.load_state_dict(moe_res.router.state_dict())
    assert moe_paged.pager.bypassed is False
    y_paged = moe_paged(x)
    assert torch.allclose(y_paged, y_res, atol=1e-5)
    assert moe_paged.pager.misses > 0
    assert moe_paged.pager.evictions > 0
    assert moe_paged.pager.resident_bytes() < moe_res.pager.resident_bytes()
    moe_paged.pager.close()


def test_moe_role_policy_and_qlora_training_step():
    torch.manual_seed(8)

    class MiniHybridModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(128, 128, bias=False)
            self.shared_expert_up = nn.Linear(128, 128, bias=False)
            self.experts = nn.ModuleList([nn.Linear(128, 128, bias=False) for _ in range(2)])
            self.lm_head = nn.Linear(128, 32, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.q_proj(x) + self.shared_expert_up(x) + self.experts[0](x)
            return self.lm_head(h)

    model = MiniHybridModel()
    pol = RoleQuantPolicy(dense_bits=3, routed_expert_bits=2, shared_expert_bits=8, trellis_depth=8)
    rep = quantize_model(model, policy=pol, mode="mse", seed=3)

    assert rep.layers_quantized == 4
    assert isinstance(model.q_proj, TrellisLinear) and model.q_proj.bits == 3
    assert isinstance(model.experts[0], TrellisLinear) and model.experts[0].bits == 2
    assert isinstance(model.shared_expert_up, Int8Linear)
    assert isinstance(model.lm_head, nn.Linear)  # skipped by default

    trainable, _ = attach_trellis_qlora(model, r=4, alpha=8.0)
    assert trainable > 0

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)
    x = torch.randn(4, 128)
    y_tgt = torch.randn(4, 32)
    loss0 = float(nn.functional.mse_loss(model(x), y_tgt).detach())
    for _ in range(15):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(x), y_tgt)
        loss.backward()
        opt.step()
    loss1 = float(nn.functional.mse_loss(model(x), y_tgt).detach())
    assert loss1 < loss0 * 0.5, f"expected QLoRA loss to drop sharply: {loss0:.4f} -> {loss1:.4f}"


def test_export_quantized_model_writes_trellis_and_lora_tensors(tmp_path: Path):
    model = nn.Sequential(nn.Linear(128, 128, bias=True), nn.ReLU(), nn.Linear(128, 128, bias=False))
    quantize_model(model, policy=RoleQuantPolicy(dense_bits=3, trellis_depth=8))
    attach_trellis_qlora(model, r=4, alpha=8.0)
    out = tmp_path / "qlora_export.safetensors"
    n_layers = export_quantized_model(model, str(out))
    assert n_layers == 2
    qms, extra, _ = load_checkpoint(out)
    assert len(qms) == 2
    assert any(k.endswith(".lora_A") for k in extra)
    assert any(k.endswith(".lora_B") for k in extra)
