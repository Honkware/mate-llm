from __future__ import annotations

import copy
from pathlib import Path
import time

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from loom.hf import export_quantized_model, quantize_model
from loom.moe import RoleQuantPolicy
from loom.quantize import (
    compute_esg_permutation,
    dequantize_matrix,
    quantize_matrix,
)
from loom.scale_tune import (
    cache_reference_logits,
    mix_calibration_batches,
    tune_quantized_scales,
)
from loom.sensitivity import (
    CPTC_RD_RATIO_PER_BIT,
    LMHeadBandPlan,
    LayerSpec,
    allocate_layer_bits,
    allocate_mixed_precision,
    build_probability_banded_lm_head_plan,
    estimate_layer_bytes,
    score_layer_sensitivity,
    score_modules_kl_grad,
)


def _make_tiny_llama(seed: int = 42, hidden_size: int = 128) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    return LlamaForCausalLM(cfg).eval()


def _make_token_batches(
    seed: int = 123,
    n_batches: int = 4,
    batch_size: int = 2,
    seq_len: int = 16,
    vocab_size: int = 256,
) -> list[dict[str, torch.Tensor]]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return [
        {"input_ids": torch.randint(0, vocab_size, (batch_size, seq_len), generator=gen)}
        for _ in range(n_batches)
    ]


def _hessian_weighted_error(
    w_ref: torch.Tensor,
    w_hat: torch.Tensor,
    hessian: torch.Tensor,
) -> float:
    diff = (w_ref - w_hat).to(torch.float64)
    h64 = hessian.to(torch.float64)
    return float(torch.trace((diff @ h64) @ diff.T).item())


def _plan_distortion_reduction(specs: list[LayerSpec], bits_by_layer: dict[str, int], base_bits: int = 2) -> float:
    total = 0.0
    for spec in specs:
        b = bits_by_layer[spec.name]
        if spec.distortion_by_bit is not None and base_bits in spec.distortion_by_bit and b in spec.distortion_by_bit:
            total += max(0.0, spec.distortion_by_bit[base_bits] - spec.distortion_by_bit[b])
        else:
            total += max(0.0, spec.sensitivity) * ((2.0 ** (-2 * base_bits)) - (2.0 ** (-2 * b)))
    return total


# ---------------------------------------------------------------------------
# 1. XOR-Trellis Offline Block Energy Ordering + SAGE Energy-Stratified Grouping
# ---------------------------------------------------------------------------


def test_xor_trellis_block_energy_ordering_reduces_hessian_weighted_error():
    torch.manual_seed(17)
    out_f, in_f = 64, 512
    w = torch.randn(out_f, in_f, dtype=torch.float32) * 0.05

    # Construct a correlated strong-outlier activation distribution where group 0
    # (channels 0..127) carries 15x larger variance and shares latent factors with
    # downstream groups (128..511), so quantizing group 0 first allows downstream
    # lower-energy blocks to absorb its quantization error via Cholesky feedback.
    n_samples = 1024
    latent = torch.randn(n_samples, 64)
    proj_hi = torch.randn(64, 128) * 3.0
    proj_lo = torch.randn(64, 384) * 0.4
    x_hi = latent @ proj_hi + torch.randn(n_samples, 128) * 1.5
    x_lo = latent @ proj_lo + torch.randn(n_samples, 384) * 0.25
    x_cal = torch.cat([x_hi, x_lo], dim=1)
    hessian = (x_cal.T @ x_cal) / float(n_samples)

    qm_unordered = quantize_matrix(
        w,
        bits=2,
        trellis_depth=10,
        mode="ldlq",
        hessian=hessian,
        seed=3,
        energy_ordering=False,
    )
    qm_ordered = quantize_matrix(
        w,
        bits=2,
        trellis_depth=10,
        mode="ldlq",
        hessian=hessian,
        seed=3,
        energy_ordering=True,
    )

    err_unordered = _hessian_weighted_error(w, dequantize_matrix(qm_unordered), hessian)
    err_ordered = _hessian_weighted_error(w, dequantize_matrix(qm_ordered), hessian)

    # Zero extra checkpoint bytes and strictly lower Hessian-weighted error.
    assert qm_ordered.compressed_bytes == qm_unordered.compressed_bytes
    assert qm_ordered.packed.shape == qm_unordered.packed.shape
    assert qm_ordered.tile_scales.shape == qm_unordered.tile_scales.shape
    assert err_ordered < err_unordered * 0.90, (
        f"expected energy_ordering to cut Hessian error by >10%, "
        f"got ordered={err_ordered:.4f} vs unordered={err_unordered:.4f}"
    )


def test_energy_ordering_mse_mode_bit_identical_and_handles_padding_subspace64():
    torch.manual_seed(29)
    # Non-128-aligned in_features (uses B=64) and odd out_features (triggers row padding).
    w = torch.randn(67, 192, dtype=torch.float32) * 0.04
    qm_mse_a = quantize_matrix(w, bits=3, trellis_depth=8, mode="mse", seed=0, energy_ordering=True)
    qm_mse_b = quantize_matrix(w, bits=3, trellis_depth=8, mode="mse", seed=0, energy_ordering=False)
    assert torch.equal(qm_mse_a.packed, qm_mse_b.packed)
    assert torch.equal(qm_mse_a.tile_scales, qm_mse_b.tile_scales)

    # LDLQ with B=64 and odd out_features unpermutes cleanly with zero shape drift.
    x = torch.randn(512, 192)
    x[:, :64] *= 8.0
    h = (x.T @ x) / 512.0
    qm_ldlq = quantize_matrix(w, bits=3, trellis_depth=8, mode="ldlq", hessian=h, seed=0, energy_ordering=True)
    w_rec = dequantize_matrix(qm_ldlq)
    assert qm_ldlq.subspace_dim == 64
    assert w_rec.shape == w.shape
    assert torch.isfinite(w_rec).all()
    y_ref = x @ w.T
    y_rec = x @ w_rec.T
    assert torch.corrcoef(torch.stack([y_ref.reshape(-1), y_rec.reshape(-1)]))[0, 1].item() > 0.98
    assert torch.corrcoef(torch.stack([w.reshape(-1), w_rec.reshape(-1)]))[0, 1].item() > 0.92


def test_sage_compute_esg_permutation_stratifies_outliers_across_groups():
    # 512 channels with 8 extreme outliers clumped at indices 0..7.
    energy = torch.ones(512, dtype=torch.float32)
    energy[:8] = torch.tensor([200.0, 180.0, 160.0, 140.0, 120.0, 100.0, 90.0, 80.0])

    group_size = 128
    n_groups = 512 // group_size
    perm = compute_esg_permutation(energy, group_size=group_size)

    assert perm.dtype == torch.long
    assert perm.shape == (512,)
    assert torch.equal(torch.sort(perm).values, torch.arange(512, dtype=torch.long))

    raw_group_sums = energy.reshape(n_groups, group_size).sum(dim=1)
    esg_group_sums = energy[perm].reshape(n_groups, group_size).sum(dim=1)

    # Clumped raw groups have huge energy imbalance; ESG spreads outliers across all groups.
    assert float(esg_group_sums.var().item()) < float(raw_group_sums.var().item()) * 0.01
    assert float(esg_group_sums.max().item()) < float(raw_group_sums.max().item()) * 0.5

    # Every top-4 outlier lands in a distinct group.
    top4_positions = [int((perm == i).nonzero(as_tuple=True)[0].item()) // group_size for i in range(4)]
    assert len(set(top4_positions)) == 4

    # Non-divisible channel count and small single-group edge cases remain exact bijections.
    e_odd = torch.linspace(100.0, 1.0, steps=300)
    p_odd = compute_esg_permutation(e_odd, group_size=64)
    assert p_odd.shape == (300,)
    assert torch.equal(torch.sort(p_odd).values, torch.arange(300, dtype=torch.long))

    p_small = compute_esg_permutation(torch.tensor([5.0, 1.0, 3.0]), group_size=64)
    assert torch.equal(p_small, torch.arange(3, dtype=torch.long))


# ---------------------------------------------------------------------------
# 2. NariQ Joint Norm-Weight Distillation + 70:30 Multi-Domain Sampler
# ---------------------------------------------------------------------------


def test_nariq_joint_norm_distillation_beats_scale_only_with_zero_extra_bytes(tmp_path: Path):
    ref_model = _make_tiny_llama(seed=101)
    batches = _make_token_batches(seed=202, n_batches=3, batch_size=2, seq_len=16)
    ref_log_probs = cache_reference_logits(ref_model, batches, temperature=1.0)

    q_base = copy.deepcopy(ref_model)
    quantize_model(q_base, policy=RoleQuantPolicy(dense_bits=2, trellis_depth=10), seed=0)

    q_scale_only = copy.deepcopy(q_base)
    q_with_norms = copy.deepcopy(q_base)

    orig_norm_weights = {
        name: p.detach().clone()
        for name, p in q_with_norms.named_parameters()
        if "norm" in name.lower() and p.ndim == 1
    }
    assert len(orig_norm_weights) > 0
    expected_norm_param_count = sum(t.numel() for t in orig_norm_weights.values())
    req_grad_before = {name: p.requires_grad for name, p in q_with_norms.named_parameters()}

    ckpt_before = tmp_path / "before_norm_tune.safetensors"
    export_quantized_model(q_with_norms, str(ckpt_before))

    rep_scale = tune_quantized_scales(
        q_scale_only,
        batches,
        ref_log_probs=ref_log_probs,
        steps=20,
        lr=2e-2,
        tune_lut=False,
        tune_norms=False,
    )
    rep_norm = tune_quantized_scales(
        q_with_norms,
        batches,
        ref_log_probs=ref_log_probs,
        steps=20,
        lr=2e-2,
        tune_lut=False,
        tune_norms=True,
        norm_lr_mult=0.1,
    )

    assert rep_scale.tuned_norm_params == 0
    assert rep_norm.tuned_norm_params == expected_norm_param_count
    assert abs(rep_norm.kl_start - rep_scale.kl_start) < 1e-6
    assert rep_norm.kl_end < rep_scale.kl_end, (
        f"expected tune_norms=True to beat scale-only KL: "
        f"norms={rep_norm.kl_end:.6f} vs scale_only={rep_scale.kl_end:.6f}"
    )

    # Norm weights changed in-place, requires_grad restored, and 0 extra checkpoint bytes.
    changed_norms = 0
    for name, p in q_with_norms.named_parameters():
        if name in orig_norm_weights and not torch.equal(p.detach(), orig_norm_weights[name]):
            changed_norms += 1
    assert changed_norms == len(orig_norm_weights)
    assert {name: p.requires_grad for name, p in q_with_norms.named_parameters()} == req_grad_before

    ckpt_after = tmp_path / "after_norm_tune.safetensors"
    export_quantized_model(q_with_norms, str(ckpt_after))
    assert ckpt_after.stat().st_size == ckpt_before.stat().st_size


def test_mix_calibration_batches_70_30_ratio_and_determinism():
    primary = [f"agent_{i}" for i in range(10)]
    general = [f"math_{i}" for i in range(10)]

    mixed_a = mix_calibration_batches(primary, general, primary_ratio=0.7, seed=42)
    mixed_b = mix_calibration_batches(primary, general, primary_ratio=0.7, seed=42)
    mixed_c = mix_calibration_batches(primary, general, primary_ratio=0.7, seed=99)

    assert mixed_a == mixed_b
    assert mixed_a != mixed_c
    assert len(mixed_a) == 20

    n_primary = sum(1 for x in mixed_a if x.startswith("agent_"))
    n_general = sum(1 for x in mixed_a if x.startswith("math_"))
    assert n_primary == 14
    assert n_general == 6

    # Exact 7+3 inputs yield 7 primary and 3 general with zero duplicates.
    exact = mix_calibration_batches(primary[:7], general[:3], primary_ratio=0.7, seed=0)
    assert len(exact) == 10
    assert len(set(exact)) == 10
    assert sum(1 for x in exact if x.startswith("agent_")) == 7
    assert sum(1 for x in exact if x.startswith("math_")) == 3

    # Edge ratios and validation.
    assert all(x.startswith("agent_") for x in mix_calibration_batches(primary, general, primary_ratio=1.0))
    assert all(x.startswith("math_") for x in mix_calibration_batches(primary, general, primary_ratio=0.0))
    assert mix_calibration_batches([], [], primary_ratio=0.7) == []
    with pytest.raises(ValueError):
        mix_calibration_batches(primary, general, primary_ratio=1.2)


# ---------------------------------------------------------------------------
# 3. NariQ Multiple-Choice Knapsack DP, KL-Grad Scorer, 16-Band lm_head, Minima-GDN
# ---------------------------------------------------------------------------


def test_knapsack_dp_strictly_beats_greedy_and_enforces_min_2bit():
    assert allocate_layer_bits is allocate_mixed_precision

    # Classic knapsack counterexample:
    # Layer A is large (3072x1024 -> 3 units per bit) with slightly higher density,
    # while B and C are medium (2048x1024 -> 2 units each, 4 units total).
    # At extra budget = 4 units: greedy picks A (cost 3, leaves 1 unused),
    # whereas exact Knapsack DP picks B + C (cost 4) for much higher distortion reduction!
    specs = [
        LayerSpec("layer.a", out_features=3072, in_features=1024, role="dense", sensitivity=3.06e6),
        LayerSpec("layer.b", out_features=2048, in_features=1024, role="dense", sensitivity=2.00e6),
        LayerSpec("layer.c", out_features=2048, in_features=1024, role="dense", sensitivity=2.00e6),
    ]
    total_params = sum(s.num_params for s in specs)
    min_bytes = sum(estimate_layer_bytes(s.out_features, s.in_features, 2) for s in specs)
    # Exact extra budget for 4 units (= 2 * 2048 * 1024 / 8 bytes = 524288 bytes).
    extra_bytes = (2 * 2048 * 1024) // 8
    target_bpw = ((min_bytes + extra_bytes) * 8.0) / float(total_params)

    plan_k = allocate_layer_bits(
        specs,
        target_bpw=target_bpw,
        candidate_bits=(1, 2, 3, 4),
        min_bits=1,  # Must be clamped to >= 2 for linear layers.
        max_bits=4,
        method="knapsack",
    )
    plan_g = allocate_layer_bits(
        specs,
        target_bpw=target_bpw,
        candidate_bits=(1, 2, 3, 4),
        min_bits=1,
        max_bits=4,
        method="greedy",
    )

    assert min(plan_k.bits_by_layer.values()) >= 2
    assert min(plan_g.bits_by_layer.values()) >= 2
    assert plan_k.expected_bpw <= target_bpw + 1e-9
    assert plan_g.expected_bpw <= target_bpw + 1e-9

    obj_k = _plan_distortion_reduction(specs, plan_k.bits_by_layer, base_bits=2)
    obj_g = _plan_distortion_reduction(specs, plan_g.bits_by_layer, base_bits=2)
    assert obj_k > obj_g * 1.25, f"expected knapsack ({obj_k:.2f}) >> greedy ({obj_g:.2f})"
    assert plan_k.bits_by_layer == {"layer.a": 2, "layer.b": 3, "layer.c": 3}


def test_knapsack_dp_matches_or_beats_greedy_and_runs_under_20ms_for_336_layers():
    gen = torch.Generator().manual_seed(77)
    n_blocks = 48
    projs = (
        ("self_attn.q_proj", 4096, 4096),
        ("self_attn.k_proj", 1024, 4096),
        ("self_attn.v_proj", 1024, 4096),
        ("self_attn.o_proj", 4096, 4096),
        ("mlp.gate_proj", 12288, 4096),
        ("mlp.up_proj", 12288, 4096),
        ("mlp.down_proj", 4096, 12288),
    )
    specs: list[LayerSpec] = []
    for layer_idx in range(n_blocks):
        for suffix, out_f, in_f in projs:
            name = f"model.layers.{layer_idx}.{suffix}"
            scale = float(0.5 + 1.5 * torch.rand(1, generator=gen).item())
            specs.append(
                LayerSpec(
                    name=name,
                    out_features=out_f,
                    in_features=in_f,
                    role="dense",
                    sensitivity=float(out_f * in_f) * scale,
                )
            )
    assert len(specs) == 336

    for target_bpw in (2.35, 2.65, 3.0, 3.45):
        t0 = time.perf_counter()
        plan_k = allocate_layer_bits(specs, target_bpw=target_bpw, method="knapsack")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        plan_g = allocate_layer_bits(specs, target_bpw=target_bpw, method="greedy")

        obj_k = _plan_distortion_reduction(specs, plan_k.bits_by_layer)
        obj_g = _plan_distortion_reduction(specs, plan_g.bits_by_layer)

        assert plan_k.expected_bpw <= target_bpw + 1e-9
        assert obj_k >= obj_g - 1e-9
        assert elapsed_ms < 20.0, f"336-layer knapsack DP took {elapsed_ms:.2f} ms (limit 20 ms)"


def test_score_modules_kl_grad_own_loss_and_model_restoration():
    ref_model = _make_tiny_llama(seed=33)
    batches = _make_token_batches(seed=44, n_batches=2, batch_size=2, seq_len=12)

    orig_weights = {name: p.detach().clone() for name, p in ref_model.named_parameters()}
    orig_req_grad = {name: p.requires_grad for name, p in ref_model.named_parameters()}

    scores = score_modules_kl_grad(
        ref_model,
        batches,
        probe_bits=2,
        candidate_bits=(2, 3, 4),
        trellis_depth=8,
        seed=5,
    )

    assert len(scores) > 0
    assert "lm_head" not in scores

    for name, per_bit in scores.items():
        assert set(per_bit.keys()) == {2, 3, 4}
        assert per_bit[2] >= per_bit[3] >= per_bit[4] >= 0.0
        if per_bit[2] > 0.0:
            assert abs((per_bit[2] / per_bit[3]) - CPTC_RD_RATIO_PER_BIT) < 1e-5
            assert abs((per_bit[3] / per_bit[4]) - CPTC_RD_RATIO_PER_BIT) < 1e-5

    assert any(v[2] > 0.0 for v in scores.values())

    # Reference model weights and requires_grad flags must be restored bit-exact.
    for name, p in ref_model.named_parameters():
        assert torch.equal(p.detach(), orig_weights[name])
        assert p.requires_grad == orig_req_grad[name]

    # Plug KL-grad distortion table directly into LayerSpec + allocate_layer_bits.
    specs = []
    for name, mod in ref_model.named_modules():
        if isinstance(mod, nn.Linear) and name in scores:
            specs.append(
                LayerSpec(
                    name=name,
                    out_features=mod.out_features,
                    in_features=mod.in_features,
                    role="dense",
                    sensitivity=scores[name][2],
                    distortion_by_bit=scores[name],
                )
            )
    plan = allocate_layer_bits(specs, target_bpw=2.8, method="knapsack")
    assert len(plan.bits_by_layer) == len(specs)
    assert plan.expected_bpw <= 2.8 + 1e-9


def test_16_band_probability_ranked_lm_head_lowers_weighted_logit_mse():
    torch.manual_seed(61)
    vocab_size = 2048
    hidden_dim = 128

    # Zipfian token probability distribution (head tokens dominate probability mass).
    ranks = torch.arange(1, vocab_size + 1, dtype=torch.float64)
    perm_vocab = torch.randperm(vocab_size)
    probs = torch.zeros(vocab_size, dtype=torch.float64)
    probs[perm_vocab] = 1.0 / (ranks ** 1.35)
    probs = probs / probs.sum()

    plan = build_probability_banded_lm_head_plan(
        probs,
        target_bpw=3.0,
        n_bands=16,
        min_bits=1,  # Must still enforce >= 2 bpw for rare/multilingual tail bands.
        max_bits=8,
    )
    assert isinstance(plan, LMHeadBandPlan)
    assert plan.n_bands == 16
    assert len(plan.band_bits) == 16
    assert plan.row_bits.shape == (vocab_size,)
    assert min(plan.band_bits) >= 2
    assert max(plan.band_bits) <= 8
    assert plan.expected_bpw <= 3.0 + 1e-9
    # High-probability head band gets strictly more bits than rare tail band.
    assert plan.band_bits[0] > plan.band_bits[-1]

    # Quantize lm_head rows with symmetric per-row scalar quantization at assigned bitwidth
    # vs uniform 3-bit quantization at matched bpw, and measure probability-weighted logit MSE.
    w_lm = torch.randn(vocab_size, hidden_dim, dtype=torch.float32) * 0.04
    h_act = torch.randn(64, hidden_dim, dtype=torch.float32)
    logits_ref = h_act @ w_lm.T  # [64, vocab_size]

    def _quantize_rows(weight: torch.Tensor, row_bits: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(weight)
        for b in sorted(set(int(x) for x in row_bits.tolist())):
            mask = row_bits == b
            w_sub = weight[mask]
            qmax = float((1 << (b - 1)) - 1)
            scale = w_sub.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax
            out[mask] = torch.round(w_sub / scale).clamp(-qmax, qmax) * scale
        return out

    w_uniform3 = _quantize_rows(w_lm, torch.full((vocab_size,), 3, dtype=torch.long))
    w_banded = _quantize_rows(w_lm, plan.row_bits)

    mse_per_row_unif = ((logits_ref - (h_act @ w_uniform3.T)) ** 2).mean(dim=0).to(torch.float64)
    mse_per_row_band = ((logits_ref - (h_act @ w_banded.T)) ** 2).mean(dim=0).to(torch.float64)

    weighted_mse_unif = float((probs * mse_per_row_unif).sum().item())
    weighted_mse_band = float((probs * mse_per_row_band).sum().item())

    assert weighted_mse_band < weighted_mse_unif * 0.20, (
        f"expected 16-band lm_head plan to cut probability-weighted logit MSE by >5x, "
        f"got banded={weighted_mse_band:.6e} vs uniform3={weighted_mse_unif:.6e}"
    )

    # Also accepts 2D [n_tokens, vocab_size] softmax probability matrices directly.
    probs_2d = probs.unsqueeze(0).repeat(4, 1)
    plan_2d = build_probability_banded_lm_head_plan(probs_2d, target_bpw=3.0, n_bands=16)
    assert plan_2d.band_bits == plan.band_bits


def test_minima_gdn_gate_projections_scored_low_sensitivity():
    torch.manual_seed(88)
    w = torch.randn(128, 256, dtype=torch.float32) * 0.02

    s_lin_out = score_layer_sensitivity("model.layers.8.linear_attn.out_proj", w, role="dense", total_layers=24)
    s_q = score_layer_sensitivity("model.layers.8.self_attn.q_proj", w, role="dense", total_layers=24)
    s_gate = score_layer_sensitivity("model.layers.8.mlp.gate_proj", w, role="dense", total_layers=24)

    gdn_gate_names = (
        "model.layers.8.linear_attn.a_proj",
        "model.layers.8.linear_attn.b_proj",
        "model.layers.8.linear_attn.dt_proj",
        "model.layers.8.linear_attn.in_proj_a",
        "model.layers.8.linear_attn.in_proj_b",
    )
    for gname in gdn_gate_names:
        s_gdn = score_layer_sensitivity(gname, w, role="dense", total_layers=24)
        assert s_gdn > 0.0
        assert s_gdn < s_gate < s_q < s_lin_out

    # Under a tight 2.6 bpw budget on a Qwen3.5 hybrid GDN block, GDN decay/write gates stay at
    # 2-bit while sensitive state output and value projections are promoted to >=3-bit.
    specs = []
    block_projs = (
        ("linear_attn.out_proj", 1024, 1024),
        ("linear_attn.in_proj_a", 1024, 1024),
        ("linear_attn.in_proj_b", 1024, 1024),
        ("linear_attn.dt_proj", 1024, 1024),
        ("self_attn.v_proj", 1024, 1024),
        ("mlp.down_proj", 1024, 1024),
    )
    for idx in range(1, 5):
        for suffix, out_f, in_f in block_projs:
            name = f"model.layers.{idx}.{suffix}"
            sens = score_layer_sensitivity(name, w, role="dense", total_layers=6)
            specs.append(LayerSpec(name, out_f, in_f, "dense", sens * (out_f * in_f) / w.numel()))

    plan = allocate_layer_bits(specs, target_bpw=2.65, method="knapsack")
    for idx in range(1, 5):
        assert plan.bits_by_layer[f"model.layers.{idx}.linear_attn.in_proj_a"] == 2
        assert plan.bits_by_layer[f"model.layers.{idx}.linear_attn.in_proj_b"] == 2
        assert plan.bits_by_layer[f"model.layers.{idx}.linear_attn.dt_proj"] == 2
        assert plan.bits_by_layer[f"model.layers.{idx}.linear_attn.out_proj"] >= 3
        assert plan.bits_by_layer[f"model.layers.{idx}.self_attn.v_proj"] >= 3
        assert plan.bits_by_layer[f"model.layers.{idx}.mlp.down_proj"] >= 3
