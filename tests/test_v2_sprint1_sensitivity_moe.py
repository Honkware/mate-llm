"""Unit tests for Sprint 1 sensitivity, NariQ, NatScale/VSRAQ MoE, and Minima/LatentMoE policies."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from mate._policy import (
    DEFAULT_SKIP_NAMES,
    RoleQuantPolicy,
    classify_module_role,
    is_latent_moe_shared_proj,
    minima_skip_names,
)
from mate.sensitivity import (
    LayerSpec,
    MinimaGDNPolicy,
    apply_minima_gdn_policy,
    build_calibration_mixture,
    build_probability_banded_lm_head_plan,
    collect_layer_specs,
    minima_gdn_policy,
    score_layer_sensitivity,
)
from mate.stream_quant import (
    align_moe_router_logits,
    assign_routed_expert_bits,
    calibrate_natscale_jeffreys,
)


# 1. KronQ (2607.07964) joint-trace sensitivity tests


def test_kronq_joint_trace_differentiates_sibling_projections_and_preserves_default():
    torch.manual_seed(11)
    w = torch.randn(64, 128, dtype=torch.float32) * 0.04
    h_x = torch.rand(128, dtype=torch.float32) + 0.1

    # Default behavior when h_out_diag is None must remain identical.
    s_default_a = score_layer_sensitivity(
        "model.layers.4.self_attn.q_proj", w, role="dense", hessian_diag=h_x, total_layers=12
    )
    s_default_b = score_layer_sensitivity(
        "model.layers.4.self_attn.q_proj",
        w,
        role="dense",
        hessian_diag=h_x,
        total_layers=12,
        h_out_diag=None,
        h_out_trace=None,
    )
    assert s_default_a == s_default_b

    # Sibling projections with identical W and H_X are differentiated by H_G trace.
    hg_low = torch.full((64,), 0.5, dtype=torch.float32)
    hg_high = torch.full((64,), 5.0, dtype=torch.float32)
    s_gate_low = score_layer_sensitivity(
        "model.layers.4.mlp.gate_proj",
        w,
        role="dense",
        hessian_diag=h_x,
        total_layers=12,
        h_out_diag=hg_low,
    )
    s_gate_high = score_layer_sensitivity(
        "model.layers.4.mlp.gate_proj",
        w,
        role="dense",
        hessian_diag=h_x,
        total_layers=12,
        h_out_diag=hg_high,
    )
    assert s_gate_high == pytest.approx(10.0 * s_gate_low, rel=1e-5)

    # Same tr(H_G), but h_out_diag aligned with heavy rows scores higher than misaligned.
    w_structured = torch.ones(64, 128, dtype=torch.float32) * 0.01
    w_structured[:8, :] = 1.0
    hg_aligned = torch.ones(64, dtype=torch.float32) * 0.2
    hg_aligned[:8] = 8.0
    hg_misaligned = torch.ones(64, dtype=torch.float32) * 0.2
    hg_misaligned[-8:] = 8.0
    assert float(hg_aligned.sum().item()) == pytest.approx(float(hg_misaligned.sum().item()))

    s_aligned = score_layer_sensitivity(
        "model.layers.4.self_attn.q_proj",
        w_structured,
        role="dense",
        hessian_diag=h_x,
        total_layers=12,
        h_out_diag=hg_aligned,
    )
    s_misaligned = score_layer_sensitivity(
        "model.layers.4.self_attn.q_proj",
        w_structured,
        role="dense",
        hessian_diag=h_x,
        total_layers=12,
        h_out_diag=hg_misaligned,
    )
    assert s_aligned > s_misaligned * 1.4

    # 2D diagonal matrix h_out_diag matches 1D diagonal vector.
    s_2d = score_layer_sensitivity(
        "model.layers.4.self_attn.q_proj",
        w_structured,
        role="dense",
        hessian_diag=h_x,
        total_layers=12,
        h_out_diag=torch.diag(hg_aligned),
    )
    assert s_2d == pytest.approx(s_aligned, rel=1e-6)

    # Standalone h_out_trace modulates sensitivity linearly.
    s_trace_2 = score_layer_sensitivity(
        "model.layers.4.self_attn.k_proj",
        w,
        role="dense",
        hessian_diag=h_x,
        total_layers=12,
        h_out_trace=64.0 * 2.0,
    )
    s_trace_6 = score_layer_sensitivity(
        "model.layers.4.self_attn.k_proj",
        w,
        role="dense",
        hessian_diag=h_x,
        total_layers=12,
        h_out_trace=64.0 * 6.0,
    )
    assert s_trace_6 == pytest.approx(3.0 * s_trace_2, rel=1e-6)

    # Validation and zero edge cases.
    with pytest.raises(ValueError, match="h_out_diag length"):
        score_layer_sensitivity(
            "model.layers.0.self_attn.q_proj", w, role="dense", h_out_diag=torch.ones(16)
        )
    assert (
        score_layer_sensitivity(
            "model.layers.0.self_attn.q_proj", w, role="dense", h_out_diag=torch.zeros(64)
        )
        == 0.0
    )

    # collect_layer_specs threads h_out_diags to sibling projections.
    class TinySiblings(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(64, 64, bias=False)
            self.k_proj = nn.Linear(64, 64, bias=False)
            with torch.no_grad():
                self.k_proj.weight.copy_(self.q_proj.weight)

    m = TinySiblings()
    specs = collect_layer_specs(
        m,
        hessian_diags={"q_proj": torch.ones(64), "k_proj": torch.ones(64)},
        h_out_diags={"q_proj": torch.full((64,), 1.0), "k_proj": torch.full((64,), 4.0)},
    )
    by_name = {s.name: s.sensitivity for s in specs}
    assert by_name["k_proj"] > by_name["q_proj"] * 3.0


# 2. NariQ (2611.26157, U01) rare-token >=2b floor and agent token masking tests


def test_nariq_banded_lm_head_min_rare_bits_floor_and_agent_calibration_mask():
    torch.manual_seed(23)
    vocab_size = 512
    ranks = torch.arange(1, vocab_size + 1, dtype=torch.float64)
    probs = (1.0 / (ranks ** 1.4))
    probs = probs / probs.sum()

    # Even if min_bits=1, default min_rare_bits=2 enforces >= 2b floor on rare tokens.
    plan_2b = build_probability_banded_lm_head_plan(
        probs, target_bpw=2.5, n_bands=16, min_bits=1, max_bits=8, min_rare_bits=2
    )
    assert min(plan_2b.band_bits) >= 2
    assert int(plan_2b.row_bits.min().item()) >= 2
    assert plan_2b.band_bits[0] > plan_2b.band_bits[-1]

    # Raising min_rare_bits=3 enforces a 3-bit rare-token floor.
    plan_3b = build_probability_banded_lm_head_plan(
        probs, target_bpw=4.0, n_bands=16, min_bits=2, max_bits=8, min_rare_bits=3
    )
    assert min(plan_3b.band_bits) >= 3
    assert int(plan_3b.row_bits.min().item()) >= 3

    with pytest.raises(ValueError, match="min_rare_bits"):
        build_probability_banded_lm_head_plan(probs, min_rare_bits=0)
    with pytest.raises(ValueError, match="max_bits"):
        build_probability_banded_lm_head_plan(probs, min_bits=2, max_bits=2, min_rare_bits=3)

    # Test build_calibration_mixture default vs agent_mask_tokens=True.
    class CharTokenizer:
        chat_template = None
        eos_token_id = 2

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [10 + (ord(c) % 200) for c in text]

    tok = CharTokenizer()
    plain = build_calibration_mixture(tok, seq_len=512, n_chunks=6, use_wikitext=False)
    assert len(plain) == 6
    assert all(isinstance(x, torch.Tensor) and x.shape == (1, 512) for x in plain)

    masked = build_calibration_mixture(
        tok,
        seq_len=512,
        n_chunks=6,
        use_wikitext=False,
        agent_mask_tokens=True,
        prompt_token_weight=0.0,
    )
    assert len(masked) == 6
    saw_masked_prompt = False
    saw_active_assistant = False
    for ids, weights in masked:
        assert ids.shape == (1, 512)
        assert weights.shape == (1, 512)
        assert weights.dtype == torch.float32
        if float(weights.min().item()) == 0.0 and float(weights.max().item()) == 1.0:
            saw_masked_prompt = True
            saw_active_assistant = True
    assert saw_masked_prompt and saw_active_assistant

    with pytest.raises(ValueError, match="prompt_token_weight"):
        build_calibration_mixture(
            tok, seq_len=32, n_chunks=2, use_wikitext=False, agent_mask_tokens=True, prompt_token_weight=-0.1
        )


# 3. NatScale (2610.20353) Jeffreys contrast + VSRAQ (2606.05688, U07) router margin loss tests


def _jeffreys_to_uniform(probs: list[float]) -> float:
    n = len(probs)
    u = 1.0 / float(n)
    kl_pu = sum(p * math.log(max(p, 1e-30) / u) for p in probs)
    kl_up = sum(u * math.log(u / max(p, 1e-30)) for p in probs)
    return kl_pu + kl_up


def test_natscale_jeffreys_contrast_and_assign_routed_expert_bits():
    flat_scores = [1.0 + 1e-4 * i for i in range(8)]
    peaked_scores = [1.0e6, 50.0, 20.0, 10.0, 5.0, 2.0, 1.0, 0.5]
    const_scores = [3.0] * 8

    w_flat, beta_flat = calibrate_natscale_jeffreys(flat_scores, target_tau=1.0)
    w_peaked, beta_peaked = calibrate_natscale_jeffreys(peaked_scores, target_tau=1.0)
    w_const, beta_const = calibrate_natscale_jeffreys(const_scores, target_tau=1.0)

    assert sum(w_flat) == pytest.approx(1.0, rel=1e-6)
    assert sum(w_peaked) == pytest.approx(1.0, rel=1e-6)
    assert _jeffreys_to_uniform(w_flat) == pytest.approx(1.0, rel=1e-4)
    assert _jeffreys_to_uniform(w_peaked) == pytest.approx(1.0, rel=1e-4)
    assert beta_flat > 100.0
    assert beta_peaked < 1e-3
    # Overly peaked scores must not collapse all mass onto expert 0.
    assert w_peaked[0] < 0.75
    assert min(w_peaked) > 0.02
    assert beta_const == 0.0
    assert all(p == pytest.approx(1.0 / 8.0) for p in w_const)

    # Test assign_routed_expert_bits with natscale_contrast=True vs False.
    keys: list[str] = []
    ranks: dict[str, float] = {}
    for e in range(16):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            keys.append(f"model.layers.0.mlp.experts.{e}.{proj}")
        # Spiked expert 0 plus smooth tail.
        ranks[f"L0.E{e}"] = 1.0e6 if e == 0 else float(16 - e)

    bits_default = assign_routed_expert_bits(
        keys, "mixed_234_moe", sensitivity_ranks=ranks, natscale_contrast=False
    )
    bits_nat = assign_routed_expert_bits(
        keys, "mixed_234_moe", sensitivity_ranks=ranks, natscale_contrast=True, natscale_target_tau=1.0
    )

    assert set(bits_default.keys()) == set(keys)
    assert set(bits_nat.keys()) == set(keys)
    # Uniformity across projections of each expert.
    for e in range(16):
        g = bits_nat[f"model.layers.0.mlp.experts.{e}.gate_proj"]
        u = bits_nat[f"model.layers.0.mlp.experts.{e}.up_proj"]
        d = bits_nat[f"model.layers.0.mlp.experts.{e}.down_proj"]
        assert g == u == d
    # Top expert gets >= bits of bottom expert, and multiple experts receive >2b (no collapse).
    assert bits_nat["model.layers.0.mlp.experts.0.gate_proj"] >= bits_nat["model.layers.0.mlp.experts.15.gate_proj"]
    upgraded = sum(
        1 for e in range(16) if bits_nat[f"model.layers.0.mlp.experts.{e}.gate_proj"] > 2
    )
    assert upgraded >= 4


def test_vsraq_topk_routing_structure_margin_loss_in_align_moe_router_logits():
    torch.manual_seed(37)
    n_tokens, hidden, n_experts = 96, 64, 8
    w_router = torch.randn(n_experts, hidden, dtype=torch.float32) * 0.25
    x_fp = torch.randn(n_tokens, hidden, dtype=torch.float32)
    # Systematic drift + quantization noise that flips top-2 routing boundaries.
    drift = torch.randn(hidden, hidden, dtype=torch.float32) * 0.06
    x_q = x_fp + (x_fp @ drift) + torch.randn_like(x_fp) * 0.12

    # Default (topk_structure_weight=0.0) retains original metrics keys.
    w_base, corr_base, m_base = align_moe_router_logits(
        w_router, x_q, x_fp, steps=30, lr=2e-2, topk_structure_weight=0.0
    )
    assert corr_base is None
    assert w_base.shape == w_router.shape
    assert "topk_margin_loss_start" not in m_base
    assert m_base["kl_end"] < m_base["kl_start"]

    # VSRAQ top-k margin loss preserves k-th vs (k+1)-th margin and improves exact top-2 match.
    w_vsraq, _, m_vsraq = align_moe_router_logits(
        w_router,
        x_q,
        x_fp,
        steps=50,
        lr=2e-2,
        topk_structure_weight=1.5,
        top_k=2,
    )
    assert w_vsraq.shape == w_router.shape
    assert m_vsraq["kl_end"] < m_vsraq["kl_start"]
    assert m_vsraq["topk_margin_loss_end"] < m_vsraq["topk_margin_loss_start"]
    assert m_vsraq["topk_margin_end"] > m_vsraq["topk_margin_start"]
    assert m_vsraq["topk_exact_match_end"] >= m_vsraq["topk_exact_match_start"]

    with pytest.raises(ValueError, match="topk_structure_weight"):
        align_moe_router_logits(w_router, x_q, x_fp, topk_structure_weight=-0.5)
    with pytest.raises(ValueError, match="top_k"):
        align_moe_router_logits(w_router, x_q, x_fp, topk_structure_weight=1.0, top_k=0)


# 4. Minima (2609.04098, U08) 4-bit GDN relaxation + LatentMoE (2601.18089, U26) shared lock tests


def test_minima_gdn_policy_seals_fp_modules_and_relaxes_gate_projs_above_2_5_bpw():
    # Non-Minima DEFAULT_SKIP_NAMES still retains in_proj_a/b/ba for backward compatibility.
    assert "in_proj_a" in DEFAULT_SKIP_NAMES
    assert "in_proj_b" in DEFAULT_SKIP_NAMES
    assert "in_proj_ba" in DEFAULT_SKIP_NAMES

    pol = minima_gdn_policy()
    assert isinstance(pol, MinimaGDNPolicy)
    assert pol.gate_skip_bpw_threshold == pytest.approx(2.5)

    # conv1d, A_log, dt_bias, and norms are always sealed in BF16/FP32.
    for sealed in (
        "model.layers.0.linear_attn.conv1d",
        "model.layers.0.linear_attn.A_log",
        "model.layers.0.linear_attn.dt_bias",
        "model.layers.0.linear_attn.norm",
        "model.layers.0.input_layernorm",
    ):
        assert pol.is_sealed_fp(sealed)
        assert pol.should_skip(sealed, target_bpw=4.0)
        assert pol.should_skip(sealed, target_bpw=2.0)
        assert pol.target_bits_for(sealed, target_bpw=4.0) == 16

    # in_proj_a/in_proj_b/in_proj_ba quantize at 4-bit above 2.5 bpw, skip at <= 2.5 bpw.
    for gate in (
        "model.layers.0.linear_attn.in_proj_a",
        "model.layers.0.linear_attn.in_proj_b",
        "model.layers.0.linear_attn.in_proj_ba",
    ):
        assert not pol.is_sealed_fp(gate)
        assert not pol.should_skip(gate, target_bpw=4.0)
        assert not pol.should_skip(gate, target_bpw=3.0)
        assert pol.target_bits_for(gate, target_bpw=4.0) == 4
        assert pol.should_skip(gate, target_bpw=2.5)
        assert pol.should_skip(gate, target_bpw=2.2)
        assert pol.target_bits_for(gate, target_bpw=2.5) == 16

    # minima_skip_names helper reflects both regimes.
    skip_4b = minima_skip_names(target_bpw=4.0)
    assert "conv1d" in skip_4b and "A_log" in skip_4b and "dt_bias" in skip_4b and "norm" in skip_4b
    assert "in_proj_a" not in skip_4b
    assert "in_proj_b" not in skip_4b
    assert "in_proj_ba" not in skip_4b

    skip_2p5 = minima_skip_names(target_bpw=2.5)
    assert "conv1d" in skip_2p5 and "A_log" in skip_2p5 and "dt_bias" in skip_2p5 and "norm" in skip_2p5
    assert "in_proj_a" in skip_2p5
    assert "in_proj_b" in skip_2p5
    assert "in_proj_ba" in skip_2p5

    # apply_minima_gdn_policy honors both sealing and <= 2.5 bpw gate skip.
    specs = [
        LayerSpec("model.layers.0.linear_attn.conv1d", 128, 4, "dense", 1.0e5),
        LayerSpec("model.layers.0.linear_attn.norm", 128, 128, "dense", 1.0e5),
        LayerSpec("model.layers.0.linear_attn.in_proj_qkv", 512, 256, "dense", 1.0e6),
        LayerSpec("model.layers.0.linear_attn.in_proj_a", 64, 256, "dense", 2.0e5),
        LayerSpec("model.layers.0.linear_attn.in_proj_b", 64, 256, "dense", 2.0e5),
        LayerSpec("model.layers.0.linear_attn.in_proj_ba", 64, 256, "dense", 2.0e5),
        LayerSpec("model.layers.0.linear_attn.out_proj", 256, 256, "dense", 1.5e6),
        LayerSpec("model.layers.1.mlp.down_proj", 256, 512, "dense", 2.0e6),
    ]
    plan_4b = apply_minima_gdn_policy(specs, target_bpw=4.0, policy=pol)
    assert plan_4b.bits_by_layer["model.layers.0.linear_attn.conv1d"] == 16
    assert plan_4b.bits_by_layer["model.layers.0.linear_attn.norm"] == 16
    assert plan_4b.bits_by_layer["model.layers.0.linear_attn.in_proj_a"] == 4
    assert plan_4b.bits_by_layer["model.layers.0.linear_attn.in_proj_b"] == 4
    assert plan_4b.bits_by_layer["model.layers.0.linear_attn.in_proj_ba"] == 4

    plan_low = apply_minima_gdn_policy(specs, target_bpw=2.2, policy=pol)
    assert plan_low.bits_by_layer["model.layers.0.linear_attn.conv1d"] == 16
    assert plan_low.bits_by_layer["model.layers.0.linear_attn.norm"] == 16
    assert plan_low.bits_by_layer["model.layers.0.linear_attn.in_proj_a"] == 16
    assert plan_low.bits_by_layer["model.layers.0.linear_attn.in_proj_b"] == 16
    assert plan_low.bits_by_layer["model.layers.0.linear_attn.in_proj_ba"] == 16
    assert plan_low.bits_by_layer["model.layers.0.linear_attn.in_proj_qkv"] <= 4


def test_latent_moe_shared_projections_locked_to_high_precision():
    pol_default = RoleQuantPolicy()
    assert pol_default.latent_shared_bits == 8
    assert pol_default.routed_expert_bits == 2

    pol_fp16 = RoleQuantPolicy(routed_expert_bits=2, latent_shared_bits=16)

    for name in (
        "model.layers.2.moe.latent_down",
        "model.layers.2.moe.latent_up",
        "model.layers.2.block_sparse_moe.shared_down",
        "model.layers.2.block_sparse_moe.shared_up",
        "model.layers.2.routed_moe.latent_down",
    ):
        assert is_latent_moe_shared_proj(name)
        assert classify_module_role(name) == "shared_expert"
        assert pol_default.bits_for_module(name) == 8
        assert pol_fp16.bits_for_module(name) == 16

    # Routed experts remain low-bit while latent shared projections stay protected.
    routed_name = "model.layers.2.block_sparse_moe.experts.7.down_proj"
    assert not is_latent_moe_shared_proj(routed_name)
    assert classify_module_role(routed_name) == "routed_expert"
    assert pol_default.bits_for_module(routed_name) == 2
