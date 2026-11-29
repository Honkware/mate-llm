"""Tests for v2 sensitivity policy, sibling fusion groups, Gemma-4/IH4 scale tuning, and MoE streaming LDLQ."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from mate._policy import (
    DEFAULT_SKIP_NAMES,
    is_gdn_out_proj,
    is_gdn_qkvz_proj,
    is_gemma4_global_attn_layer,
    is_gemma4_global_attn_proj,
)
from mate.double_hadamard import build_dense_signed_hadamard
from mate.fused_proj import FusedTrellisProjection
from mate.linear import TrellisLinear
from mate.quantize import TILE_LEN, load_checkpoint, quantize_matrix
from mate.scale_tune import (
    ScaleTuneReport,
    _TunableTrellisLinearFn,
    _decode_ih4_unit_tiles_torch,
    tune_quantized_scales,
)
from mate.sensitivity import (
    LayerSpec,
    _BUILTIN_CALIBRATION_CORPUS,
    _projection_multiplier,
    allocate_mixed_precision,
    build_calibration_mixture,
    collect_layer_specs,
    format_calibration_chat,
    infer_fusion_groups,
    score_layer_sensitivity,
)
from mate.stream_quant import (
    align_moe_router_logits,
    allocate_super_expert_bits,
    compute_routing_weighted_expert_hessians,
    stream_quantize_hf_repo_ldlq,
)


def test_in_proj_ba_skip_policy_and_gdn_out_proj_multiplier_and_floor():
    assert "in_proj_a" in DEFAULT_SKIP_NAMES
    assert "in_proj_b" in DEFAULT_SKIP_NAMES
    assert "in_proj_ba" in DEFAULT_SKIP_NAMES

    assert is_gdn_out_proj("model.layers.2.linear_attn.out_proj")
    assert is_gdn_out_proj("model.layers.2.gdn.out_proj")
    assert not is_gdn_out_proj("model.layers.2.self_attn.o_proj")
    assert is_gdn_qkvz_proj("model.layers.2.linear_attn.in_proj_qkvz")
    assert not is_gdn_qkvz_proj("model.layers.2.linear_attn.in_proj_qkv")

    # linear_attn.out_proj multiplier raised from 1.75 to 3.5.
    assert _projection_multiplier("model.layers.4.linear_attn.out_proj") == pytest.approx(3.5)

    # Verify in_proj_ba is skipped by collect_layer_specs.
    class TinyGDNBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear_attn = nn.Module()
            self.linear_attn.in_proj_qkvz = nn.Linear(128, 256, bias=False)
            self.linear_attn.in_proj_ba = nn.Linear(128, 32, bias=False)
            self.linear_attn.out_proj = nn.Linear(128, 128, bias=False)
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(128, 256, bias=False)
            self.mlp.up_proj = nn.Linear(128, 256, bias=False)
            self.mlp.down_proj = nn.Linear(256, 128, bias=False)

    class TinyHybridModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([TinyGDNBlock() for _ in range(6)])

    torch.manual_seed(0)
    model = TinyHybridModel()
    specs = collect_layer_specs(model)
    names = {s.name for s in specs}
    assert not any("in_proj_ba" in n for n in names)
    assert any(is_gdn_out_proj(n) for n in names)

    # Hard floor: linear_attn.out_proj must receive >= 4b at target_bpw=3.0 even if sensitivity is low.
    forced_low_specs = [
        LayerSpec(
            name=s.name,
            out_features=s.out_features,
            in_features=s.in_features,
            role=s.role,
            sensitivity=1.0 if is_gdn_out_proj(s.name) else 100.0 * s.sensitivity,
        )
        for s in specs
    ]
    plan = allocate_mixed_precision(
        forced_low_specs,
        target_bpw=3.0,
        candidate_bits=(2, 3, 4),
        min_bits=2,
        max_bits=4,
    )
    for s in forced_low_specs:
        if is_gdn_out_proj(s.name):
            assert plan.bits_by_layer[s.name] >= 4


def test_sibling_fusion_groups_keep_qkv_and_gate_up_identical_bits():
    specs: list[LayerSpec] = []
    for layer_idx in range(6):
        # Deliberately give v_proj and up_proj very different sensitivities from siblings.
        entries = (
            (f"model.layers.{layer_idx}.self_attn.q_proj", 256, 256, 1.0e5),
            (f"model.layers.{layer_idx}.self_attn.k_proj", 128, 256, 1.2e5),
            (f"model.layers.{layer_idx}.self_attn.v_proj", 128, 256, 8.0e6),
            (f"model.layers.{layer_idx}.self_attn.o_proj", 256, 256, 4.0e5),
            (f"model.layers.{layer_idx}.mlp.gate_proj", 512, 256, 8.0e4),
            (f"model.layers.{layer_idx}.mlp.up_proj", 512, 256, 5.0e6),
            (f"model.layers.{layer_idx}.mlp.down_proj", 256, 512, 9.0e5),
        )
        for name, out_f, in_f, sens in entries:
            specs.append(LayerSpec(name, out_f, in_f, "dense", sens))

    groups = infer_fusion_groups(specs)
    assert len(groups) == 12  # 6 (q,k,v) + 6 (gate,up)

    for method in ("knapsack", "greedy"):
        plan = allocate_mixed_precision(
            specs,
            target_bpw=2.8,
            candidate_bits=(2, 3, 4),
            method=method,
            fusion_groups=True,
        )
        for layer_idx in range(6):
            q_b = plan.bits_by_layer[f"model.layers.{layer_idx}.self_attn.q_proj"]
            k_b = plan.bits_by_layer[f"model.layers.{layer_idx}.self_attn.k_proj"]
            v_b = plan.bits_by_layer[f"model.layers.{layer_idx}.self_attn.v_proj"]
            assert q_b == k_b == v_b

            g_b = plan.bits_by_layer[f"model.layers.{layer_idx}.mlp.gate_proj"]
            u_b = plan.bits_by_layer[f"model.layers.{layer_idx}.mlp.up_proj"]
            assert g_b == u_b

        # Verify FusedTrellisProjection.can_fuse holds for a quantized sibling triple.
        torch.manual_seed(17)
        b0 = plan.bits_by_layer["model.layers.0.self_attn.q_proj"]
        q_lin = TrellisLinear.from_linear(nn.Linear(128, 128, bias=False), bits=b0, trellis_depth=10, seed=5)
        k_lin = TrellisLinear.from_linear(nn.Linear(128, 64, bias=False), bits=b0, trellis_depth=10, seed=5)
        v_lin = TrellisLinear.from_linear(nn.Linear(128, 64, bias=False), bits=b0, trellis_depth=10, seed=5)
        assert FusedTrellisProjection.can_fuse([q_lin, k_lin, v_lin], require_shared_signs=True)


def test_gemma4_global_attn_boost_scale_invariance_and_chat_template_fallback():
    cfg = SimpleNamespace(
        model_type="gemma4",
        attention_k_eq_v=True,
        layer_types=[
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
    )
    assert not is_gemma4_global_attn_layer(2, config=cfg)
    assert is_gemma4_global_attn_layer(5, config=cfg)
    assert is_gemma4_global_attn_proj("model.layers.5.self_attn.k_proj", config=cfg)
    assert not is_gemma4_global_attn_proj("model.layers.2.self_attn.k_proj", config=cfg)
    assert not is_gemma4_global_attn_proj("model.layers.5.mlp.gate_proj", config=cfg)

    torch.manual_seed(21)
    w = torch.randn(128, 128) * 0.03
    h_diag = torch.rand(128) + 0.1

    s_sliding = score_layer_sensitivity(
        "model.layers.2.self_attn.k_proj", w, role="dense", hessian_diag=h_diag, total_layers=12, model_config=cfg
    )
    s_global = score_layer_sensitivity(
        "model.layers.5.self_attn.k_proj", w, role="dense", hessian_diag=h_diag, total_layers=12, model_config=cfg
    )
    assert s_global == pytest.approx(2.5 * s_sliding, rel=1e-6)

    # Strictly RMSNorm scale-invariant under arbitrary positive rescaling of W or diag(H).
    s_scaled_h = score_layer_sensitivity(
        "model.layers.2.self_attn.k_proj", w, role="dense", hessian_diag=h_diag * 1e4, total_layers=12, model_config=cfg
    )
    s_scaled_w = score_layer_sensitivity(
        "model.layers.2.self_attn.k_proj", w * 25.0, role="dense", hessian_diag=h_diag, total_layers=12, model_config=cfg
    )
    assert s_scaled_h == pytest.approx(s_sliding, rel=1e-5)
    assert s_scaled_w == pytest.approx(s_sliding, rel=1e-5)

    # Corpus includes code + math + prose + reasoning + chat.
    assert {"code", "math", "prose", "reasoning", "chat"}.issubset(_BUILTIN_CALIBRATION_CORPUS.keys())

    # Chat template formatting with enable_thinking=True and safe fallback.
    class ThinkingTokenizer:
        chat_template = "gemma4"
        eos_token_id = 1

        def __init__(self) -> None:
            self.saw_enable_thinking = False

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = False,
            enable_thinking: bool = False,
        ) -> str:
            self.saw_enable_thinking = enable_thinking
            body = "".join(f"<|turn>{m['role']}\n{m['content']}<turn|>\n" for m in messages)
            return f"<|channel>thought\n{body}" if enable_thinking else body

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [10 + (ord(ch) % 200) for ch in text]

    class NoTemplateTokenizer:
        chat_template = None

        def apply_chat_template(self, *args, **kwargs):
            raise ValueError("tokenizer has no chat_template")

        def encode(self, text: str) -> list[int]:
            return [20 + (ord(ch) % 150) for ch in text]

    tok_think = ThinkingTokenizer()
    rendered = format_calibration_chat(
        tok_think, [{"role": "user", "content": "Solve 2+2"}], enable_thinking=True
    )
    assert tok_think.saw_enable_thinking
    assert "<|channel>thought" in rendered

    tok_none = NoTemplateTokenizer()
    fallback = format_calibration_chat(
        tok_none, [{"role": "user", "content": "Solve 2+2"}], enable_thinking=True
    )
    assert "user:" in fallback and "Solve 2+2" in fallback

    chunks_think = build_calibration_mixture(tok_think, seq_len=64, n_chunks=5, use_wikitext=False)
    chunks_fallback = build_calibration_mixture(tok_none, seq_len=64, n_chunks=5, use_wikitext=False)
    assert len(chunks_think) == 5 and all(c.shape == (1, 64) for c in chunks_think)
    assert len(chunks_fallback) == 5 and all(c.shape == (1, 64) for c in chunks_fallback)


def test_scale_tune_ih4_decode_and_joint_norm_layer_scalar_top64_kl():
    torch.manual_seed(33)
    lin = nn.Linear(128, 64, bias=False)
    ih4_qm = quantize_matrix(lin.weight, bits=3, trellis_depth=10, seed=4, poly_alu=True)
    ih4_layer = TrellisLinear(ih4_qm)
    assert float(ih4_layer.lut_f32[0].item()) > 0.0

    # Verify _TunableTrellisLinearFn IH4 forward and backward match dense reference.
    x = torch.randn(2, 4, 128, dtype=torch.float32, requires_grad=True)
    scales = ih4_layer.tile_scales.detach().clone().requires_grad_(True)
    dy = torch.randn(2, 4, 64, dtype=torch.float32)

    y_fn = _TunableTrellisLinearFn.apply(
        x,
        scales,
        ih4_layer.lut_f32,
        ih4_layer.packed,
        ih4_layer.signs_in,
        ih4_layer.out_features,
        ih4_layer.in_features,
        ih4_layer.padded_in,
        ih4_layer.bits,
        ih4_layer.trellis_depth,
        ih4_layer.a0,
        ih4_layer.a1,
        ih4_layer.subspace_dim,
        False,
    )
    (y_fn * dy).sum().backward()

    x_ref = x.detach().clone().requires_grad_(True)
    s_ref = ih4_layer.tile_scales.detach().clone().requires_grad_(True)
    v_mat = build_dense_signed_hadamard(ih4_layer.signs_in.cpu(), ih4_layer.subspace_dim)
    x_rot = x_ref.reshape(-1, 128) @ v_mat.T
    tile_rows = TILE_LEN // ih4_layer.subspace_dim
    n_groups = ih4_layer.padded_in // ih4_layer.subspace_dim
    n_blocks = (ih4_layer.out_features + tile_rows - 1) // tile_rows
    n_tiles = n_blocks * n_groups
    w_unit = _decode_ih4_unit_tiles_torch(
        ih4_layer.packed,
        0,
        n_tiles,
        ih4_layer.bits,
        ih4_layer.trellis_depth,
        ih4_layer.a0,
        ih4_layer.a1,
        float(ih4_layer.lut_f32[0].item()),
    )
    w_rot = (
        (w_unit * s_ref.unsqueeze(1))
        .view(n_blocks, n_groups, tile_rows, ih4_layer.subspace_dim)
        .permute(0, 2, 1, 3)
        .reshape(n_blocks * tile_rows, ih4_layer.padded_in)[: ih4_layer.out_features]
    )
    y_ref = (x_rot @ w_rot.T).reshape(2, 4, 64)
    (y_ref * dy).sum().backward()

    assert torch.allclose(y_fn.detach(), y_ref.detach(), atol=1e-4, rtol=1e-4)
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(scales.grad, s_ref.grad, atol=1e-4, rtol=1e-4)

    # Tiny Gemma-4-style model with RMSNorm, layer_scalar buffer, and IH4 TrellisLinear blocks.
    class TinyRMSNorm(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x_in: torch.Tensor) -> torch.Tensor:
            inv_rms = torch.rsqrt(x_in.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            return x_in * inv_rms * self.weight

    class TinyGemma4Block(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.input_layernorm = TinyRMSNorm(dim)
            self.fc1 = nn.Linear(dim, dim, bias=False)
            self.fc2 = nn.Linear(dim, dim, bias=False)
            self.register_buffer("layer_scalar", torch.tensor([1.0], dtype=torch.float32))

        def forward(self, x_in: torch.Tensor) -> torch.Tensor:
            h = self.fc2(F.silu(self.fc1(self.input_layernorm(x_in))))
            return (x_in + h) * self.layer_scalar

    class TinyGemma4LM(nn.Module):
        def __init__(self, vocab: int = 128, dim: int = 128) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, dim)
            self.blocks = nn.ModuleList([TinyGemma4Block(dim), TinyGemma4Block(dim)])
            self.norm = TinyRMSNorm(dim)
            self.lm_head = nn.Linear(dim, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = self.embed(input_ids)
            for blk in self.blocks:
                h = blk(h)
            return self.lm_head(self.norm(h))

    torch.manual_seed(41)
    ref_model = TinyGemma4LM().eval()
    q_model = copy.deepcopy(ref_model)
    for idx, blk in enumerate(q_model.blocks):
        qm1 = quantize_matrix(blk.fc1.weight, bits=2, trellis_depth=10, seed=10 + idx, poly_alu=True)
        qm2 = quantize_matrix(blk.fc2.weight, bits=2, trellis_depth=10, seed=20 + idx, poly_alu=True)
        blk.fc1 = TrellisLinear(qm1)
        blk.fc2 = TrellisLinear(qm2)

    scalar_before = [blk.layer_scalar.clone() for blk in q_model.blocks]
    norm_before = [blk.input_layernorm.weight.detach().clone() for blk in q_model.blocks]

    gen = torch.Generator().manual_seed(99)
    batches = [torch.randint(0, 128, (2, 12), generator=gen) for _ in range(3)]

    report = tune_quantized_scales(
        q_model,
        batches,
        ref_model=ref_model,
        steps=20,
        lr=3e-2,
        tune_norms=True,
        tune_layer_scalars=True,
        top_k=64,
    )
    assert isinstance(report, ScaleTuneReport)
    assert report.kl_end < report.kl_start
    assert report.kl_reduction_pct > 15.0
    assert report.tuned_norm_params > 0
    assert report.tuned_layer_scalar_params == 2
    assert any(not torch.equal(blk.layer_scalar, prev) for blk, prev in zip(q_model.blocks, scalar_before))
    assert any(not torch.equal(blk.input_layernorm.weight, prev) for blk, prev in zip(q_model.blocks, norm_before))
    # Verify layer_scalar remains a registered buffer (not left behind as a Parameter).
    for blk in q_model.blocks:
        assert "layer_scalar" in blk._buffers
        assert "layer_scalar" not in blk._parameters


def test_moe_routing_hessians_router_alignment_super_experts_and_stream_ldlq(tmp_path: Path):
    torch.manual_seed(55)
    n_tokens, d_model, n_experts = 96, 64, 4
    x_fp = torch.randn(n_tokens, d_model)
    router_w = torch.randn(n_experts, d_model) * 0.25

    # Deliberately route zero tokens to expert 3 to test cold-expert moe_affinity_eps conditioning.
    logits_fp = x_fp @ router_w.T
    logits_fp[:, 3] = -1e4
    top_vals, r_idx = torch.topk(logits_fp, k=2, dim=-1)
    r_wts = torch.softmax(top_vals, dim=-1)

    bundle = compute_routing_weighted_expert_hessians(
        x_fp, r_idx, r_wts, num_experts=n_experts, moe_affinity_eps=0.01
    )
    assert bundle.routed_counts[3] == 0
    for e in range(n_experts):
        h_e = bundle.hessians[e]
        assert h_e.shape == (d_model, d_model)
        # Every expert Hessian (including cold expert 3) must be strictly positive definite.
        chol = torch.linalg.cholesky(h_e)
        assert torch.isfinite(chol).all()

    # EAQuant router logit alignment reduces KL divergence under drifted quantized activations.
    x_q = x_fp + torch.randn_like(x_fp) * 0.20
    aligned_w, aligned_corr, metrics = align_moe_router_logits(
        router_w, x_q, x_fp, steps=40, lr=2e-2
    )
    assert aligned_corr is None
    assert aligned_w.shape == router_w.shape
    assert metrics["kl_end"] < metrics["kl_start"]
    assert metrics["kl_reduction_pct"] > 30.0

    # Super-expert bit allocator promotes top-importance experts within average bit budget.
    imp = {(0, e): float(100.0 if e == 0 else (10.0 if e < 4 else 1.0)) for e in range(20)}
    bits_map = allocate_super_expert_bits(
        imp, target_avg_bits=2.4, super_expert_frac=0.05, super_bits=4, mid_bits=3, base_bits=2
    )
    assert bits_map[(0, 0)] == 4
    assert sum(bits_map.values()) / float(len(bits_map)) <= 2.4 + 1e-6

    # End-to-end stream_quantize_hf_repo_ldlq on a tiny synthetic 2-shard MoE repo with memmap.
    repo_dir = tmp_path / "tiny_moe_repo"
    repo_dir.mkdir()
    shard0_tensors = {
        "model.layers.0.self_attn.q_proj.weight": torch.randn(64, 64) * 0.03,
        "model.layers.0.mlp.gate.weight": router_w.clone(),
        "model.layers.0.mlp.experts.0.gate_proj.weight": torch.randn(64, 64) * 0.03,
        "model.layers.0.mlp.experts.0.up_proj.weight": torch.randn(64, 64) * 0.03,
        "model.layers.0.mlp.experts.0.down_proj.weight": torch.randn(64, 64) * 0.03,
    }
    shard1_tensors = {
        "model.layers.0.mlp.experts.1.gate_proj.weight": torch.randn(64, 64) * 0.03,
        "model.layers.0.mlp.experts.1.up_proj.weight": torch.randn(64, 64) * 0.03,
        "model.layers.0.mlp.experts.1.down_proj.weight": torch.randn(64, 64) * 0.03,
        "model.layers.0.mlp.experts.2.gate_proj.weight": torch.randn(64, 64) * 0.03,
        "model.layers.0.mlp.experts.3.gate_proj.weight": torch.randn(64, 64) * 0.03,
        "model.norm.weight": torch.ones(64),
    }
    save_file(shard0_tensors, str(repo_dir / "model-00001-of-00002.safetensors"))
    save_file(shard1_tensors, str(repo_dir / "model-00002-of-00002.safetensors"))
    wmap = {k: "model-00001-of-00002.safetensors" for k in shard0_tensors}
    wmap.update({k: "model-00002-of-00002.safetensors" for k in shard1_tensors})
    (repo_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": wmap}), encoding="utf-8"
    )
    (repo_dir / "config.json").write_text(
        json.dumps({"model_type": "tiny_moe", "hidden_size": 64}), encoding="utf-8"
    )

    out_dir = tmp_path / "tiny_moe_out"
    mmap_dir = tmp_path / "mmap_buf"
    report = stream_quantize_hf_repo_ldlq(
        repo_dir,
        out_dir,
        x_fp,
        profile="mixed_234_moe",
        moe_affinity_eps=0.01,
        expert_chunk_size=2,
        align_router=True,
        router_align_steps=30,
        mmap_dir=mmap_dir,
        trellis_depth=8,
        quant_device="cpu",
    )
    assert report.layers_quantized == 9
    assert report.index_path.is_file()
    idx_data = json.loads(report.index_path.read_text(encoding="utf-8"))
    assert idx_data["format"] == "mate-stream-ldlq-v1"
    assert idx_data["stats"]["moe_affinity_eps"] == pytest.approx(0.01)
    assert "layer_0" in idx_data["router_alignment"]

    # Router weight stays unquantized FP32 in the layer shard.
    qms, extra, _ = load_checkpoint(out_dir / "mate-layer-00000.safetensors")
    assert "model.layers.0.mlp.gate.weight" in extra
    assert extra["model.layers.0.mlp.gate.weight"].dtype == torch.float32
    assert "model.layers.0.mlp.experts.0.gate_proj" in qms
    # Memmap temp files are cleaned up after streaming finishes.
    assert not any(mmap_dir.glob("*.f32"))
