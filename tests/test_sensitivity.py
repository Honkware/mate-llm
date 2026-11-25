from __future__ import annotations

import torch
import torch.nn as nn

from loom.quantize import quantize_matrix
from loom.sensitivity import (
    LayerSpec,
    SensitivityPlan,
    allocate_mixed_precision,
    build_calibration_mixture,
    collect_layer_specs,
    estimate_layer_bytes,
    score_layer_sensitivity,
)


def _make_qwen3_32layer_specs(seed: int = 0) -> list[LayerSpec]:
    """Build realistic 32-layer Qwen3-8B-proportioned LayerSpecs scored via score_layer_sensitivity."""
    gen = torch.Generator().manual_seed(seed)
    n_layers = 32
    projections: tuple[tuple[str, int, int], ...] = (
        ("self_attn.q_proj", 4096, 4096),
        ("self_attn.k_proj", 1024, 4096),
        ("self_attn.v_proj", 1024, 4096),
        ("self_attn.o_proj", 4096, 4096),
        ("mlp.gate_proj", 12288, 4096),
        ("mlp.up_proj", 12288, 4096),
        ("mlp.down_proj", 4096, 12288),
    )

    specs: list[LayerSpec] = []
    for layer_idx in range(n_layers):
        for suffix, out_f, in_f in projections:
            name = f"model.layers.{layer_idx}.{suffix}"
            # Draw compact proxy weights with identical variance/kurtosis, then scale energy to full shape.
            sample = torch.randn((64, 128), generator=gen) * 0.02
            sample_score = score_layer_sensitivity(
                name=name,
                weight=sample,
                role="dense",
                total_layers=n_layers,
            )
            full_score = sample_score * float(out_f * in_f) / float(sample.numel())
            specs.append(
                LayerSpec(
                    name=name,
                    out_features=out_f,
                    in_features=in_f,
                    role="dense",
                    sensitivity=full_score,
                )
            )
    return specs


def test_estimate_layer_bytes_matches_quantized_matrix():
    torch.manual_seed(11)
    for out_f, in_f, bits in ((128, 256, 2), (192, 192, 3), (256, 512, 4)):
        w = torch.randn(out_f, in_f) * 0.03
        qm = quantize_matrix(w, bits=bits, trellis_depth=8, mode="mse", seed=1)
        assert estimate_layer_bytes(out_f, in_f, bits) == qm.compressed_bytes


def test_allocate_mixed_precision_hits_targets_on_32layer_qwen3():
    specs = _make_qwen3_32layer_specs(seed=7)

    for target_bpw in (2.3, 2.6, 3.0, 3.5):
        plan = allocate_mixed_precision(specs, target_bpw=target_bpw)
        assert isinstance(plan, SensitivityPlan)
        assert len(plan.bits_by_layer) == len(specs)
        assert sum(plan.bit_histogram.values()) == len(specs)
        assert abs(plan.expected_bpw - target_bpw) <= 0.08, (
            f"expected_bpw={plan.expected_bpw:.4f} missed target={target_bpw}"
        )
        assert plan.expected_bpw <= target_bpw + 0.03


def test_allocate_mixed_precision_clamps_out_of_range_targets():
    specs = _make_qwen3_32layer_specs(seed=3)

    low_plan = allocate_mixed_precision(specs, target_bpw=1.8, min_bits=2, max_bits=4)
    assert set(low_plan.bits_by_layer.values()) == {2}
    assert low_plan.bit_histogram == {2: len(specs)}
    assert 2.10 <= low_plan.expected_bpw <= 2.16

    high_plan = allocate_mixed_precision(specs, target_bpw=4.8, min_bits=2, max_bits=4)
    assert set(high_plan.bits_by_layer.values()) == {4}
    assert high_plan.bit_histogram == {4: len(specs)}
    assert 4.10 <= high_plan.expected_bpw <= 4.16


def test_sensitive_projections_and_boundary_blocks_get_higher_bits_at_2p6():
    specs = _make_qwen3_32layer_specs(seed=42)
    plan = allocate_mixed_precision(specs, target_bpw=2.6)
    bits = plan.bits_by_layer

    mid_gate_up = [
        bits[f"model.layers.{i}.mlp.{proj}"]
        for i in range(4, 28)
        for proj in ("gate_proj", "up_proj")
    ]
    mid_down = [bits[f"model.layers.{i}.mlp.down_proj"] for i in range(4, 28)]
    mid_v = [bits[f"model.layers.{i}.self_attn.v_proj"] for i in range(4, 28)]
    layer0_bits = [v for k, v in bits.items() if k.startswith("model.layers.0.")]
    layer31_bits = [v for k, v in bits.items() if k.startswith("model.layers.31.")]

    mean_mid_gate_up = sum(mid_gate_up) / len(mid_gate_up)
    mean_mid_down = sum(mid_down) / len(mid_down)
    mean_mid_v = sum(mid_v) / len(mid_v)
    mean_layer0 = sum(layer0_bits) / len(layer0_bits)
    mean_layer31 = sum(layer31_bits) / len(layer31_bits)

    assert mean_mid_down > mean_mid_gate_up
    assert mean_mid_v > mean_mid_gate_up
    assert mean_layer0 > mean_mid_gate_up
    assert mean_layer31 > mean_mid_gate_up
    assert all(b >= 3 for b in mid_down)
    assert all(b >= 3 for b in mid_v)
    assert all(b >= 3 for b in layer0_bits)
    assert all(b >= 3 for b in layer31_bits)
    assert all(b == 2 for b in mid_gate_up)


def test_routed_experts_stay_lower_bit_than_dense_layers():
    gen = torch.Generator().manual_seed(19)
    n_layers = 8
    specs: list[LayerSpec] = []

    for layer_idx in range(n_layers):
        # Dense attention projections in every block
        for proj, out_f, in_f in (
            ("self_attn.q_proj", 1024, 1024),
            ("self_attn.k_proj", 512, 1024),
            ("self_attn.v_proj", 512, 1024),
            ("self_attn.o_proj", 1024, 1024),
        ):
            name = f"model.layers.{layer_idx}.{proj}"
            w = torch.randn((64, 128), generator=gen) * 0.02
            s = score_layer_sensitivity(name, w, role="dense", total_layers=n_layers)
            specs.append(
                LayerSpec(name, out_f, in_f, "dense", s * (out_f * in_f) / w.numel())
            )

        if layer_idx < 2:
            # Dense MLP blocks in early layers (hybrid MoE architecture)
            for proj, out_f, in_f in (
                ("mlp.gate_proj", 2048, 1024),
                ("mlp.up_proj", 2048, 1024),
                ("mlp.down_proj", 1024, 2048),
            ):
                name = f"model.layers.{layer_idx}.{proj}"
                w = torch.randn((64, 128), generator=gen) * 0.02
                s = score_layer_sensitivity(name, w, role="dense", total_layers=n_layers)
                specs.append(
                    LayerSpec(name, out_f, in_f, "dense", s * (out_f * in_f) / w.numel())
                )
        else:
            # Routed experts in MoE blocks (8 experts per layer)
            for exp_idx in range(8):
                for proj, out_f, in_f in (
                    ("gate_proj", 1024, 1024),
                    ("up_proj", 1024, 1024),
                    ("down_proj", 1024, 1024),
                ):
                    name = f"model.layers.{layer_idx}.mlp.experts.{exp_idx}.{proj}"
                    w = torch.randn((64, 128), generator=gen) * 0.02
                    s = score_layer_sensitivity(name, w, role="routed_expert", total_layers=n_layers)
                    specs.append(
                        LayerSpec(name, out_f, in_f, "routed_expert", s * (out_f * in_f) / w.numel())
                    )

    # Dense layers hold 20% of params (~0.20 bpw per bit): at 2.36 bpw every dense layer is >=3-bit
    # while every routed expert remains at 2-bit.
    plan_tight = allocate_mixed_precision(specs, target_bpw=2.36)
    dense_tight = [plan_tight.bits_by_layer[s.name] for s in specs if s.role == "dense"]
    routed_tight = [plan_tight.bits_by_layer[s.name] for s in specs if s.role == "routed_expert"]
    assert sum(dense_tight) / len(dense_tight) > sum(routed_tight) / len(routed_tight)
    assert all(b == 2 for b in routed_tight)
    assert all(b >= 3 for b in dense_tight)

    # Even at a higher 2.60 bpw budget where dense layers saturate, routed experts remain strictly lower-bit.
    plan_high = allocate_mixed_precision(specs, target_bpw=2.60)
    dense_high = [plan_high.bits_by_layer[s.name] for s in specs if s.role == "dense"]
    routed_high = [plan_high.bits_by_layer[s.name] for s in specs if s.role == "routed_expert"]
    assert sum(dense_high) / len(dense_high) > sum(routed_high) / len(routed_high)
    assert min(dense_high) >= max(routed_high)


def test_score_layer_sensitivity_reflects_outliers_hessian_and_hybrid_roles():
    gen = torch.Generator().manual_seed(5)
    base = torch.randn((128, 256), generator=gen) * 0.02

    # Construct an outlier weight tensor with identical Frobenius norm to isolate crest factor.
    outlier = base.clone()
    outlier[0, 0] = 0.6
    outlier.mul_(base.norm() / outlier.norm())

    s_base = score_layer_sensitivity("model.layers.8.mlp.up_proj", base, role="dense", total_layers=16)
    s_outlier = score_layer_sensitivity("model.layers.8.mlp.up_proj", outlier, role="dense", total_layers=16)
    assert s_outlier > s_base * 1.4

    # Hessian diagonal alignment: heavy diag(H) on high-norm columns must score much higher.
    structured = torch.randn((128, 256), generator=gen) * 0.005
    structured[:, :16] *= 8.0
    h_aligned = torch.ones(256)
    h_aligned[:16] = 20.0
    h_misaligned = torch.ones(256)
    h_misaligned[-16:] = 20.0

    s_aligned = score_layer_sensitivity(
        "model.layers.8.self_attn.q_proj", structured, role="dense", hessian_diag=h_aligned, total_layers=16
    )
    s_misaligned = score_layer_sensitivity(
        "model.layers.8.self_attn.q_proj", structured, role="dense", hessian_diag=h_misaligned, total_layers=16
    )
    assert s_aligned > s_misaligned * 3.0

    # Linear attention out_proj should rank above standard q_proj and gate_proj for identical weights.
    s_lin_out = score_layer_sensitivity("model.layers.8.linear_attn.out_proj", base, role="dense", total_layers=16)
    s_q = score_layer_sensitivity("model.layers.8.self_attn.q_proj", base, role="dense", total_layers=16)
    s_gate = score_layer_sensitivity("model.layers.8.mlp.gate_proj", base, role="dense", total_layers=16)
    assert s_lin_out > s_q > s_gate


def test_collect_layer_specs_integrates_with_torch_module():
    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(128, 128, bias=False)
            self.self_attn.v_proj = nn.Linear(128, 128, bias=False)
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(128, 256, bias=False)
            self.mlp.down_proj = nn.Linear(256, 128, bias=False)

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([TinyBlock() for _ in range(4)])
            self.lm_head = nn.Linear(128, 64, bias=False)

    torch.manual_seed(1)
    model = TinyModel()
    specs = collect_layer_specs(model)
    names = {s.name for s in specs}
    assert "lm_head" not in names
    assert len(specs) == 16
    plan = allocate_mixed_precision(specs, target_bpw=2.8)
    assert len(plan.bits_by_layer) == 16


def test_build_calibration_mixture_offline_with_mock_tokenizers():
    class EncodeOnlyTokenizer:
        eos_token_id = 2

        def encode(self, text: str) -> list[int]:
            # Deterministic word-level hash into [10, 4095] with no kwargs support.
            return [10 + (sum(ord(ch) for ch in tok) % 4086) for tok in text.split()]

    class CallableTokenizer:
        def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
            ids = [100 + (ord(ch) % 200) for ch in text]
            return {"input_ids": ids if not add_special_tokens else [1] + ids}

    chunks_a = build_calibration_mixture(EncodeOnlyTokenizer(), seq_len=128, n_chunks=8)
    assert len(chunks_a) == 8
    for batch in chunks_a:
        assert isinstance(batch, torch.Tensor)
        assert batch.dtype == torch.long
        assert batch.shape == (1, 128)
    # Multi-domain chunks should not all be identical.
    unique_chunks = {tuple(b.reshape(-1).tolist()) for b in chunks_a}
    assert len(unique_chunks) >= 4

    chunks_b = build_calibration_mixture(CallableTokenizer(), seq_len=256, n_chunks=4)
    assert len(chunks_b) == 4
    assert all(b.shape == (1, 256) and b.dtype == torch.long for b in chunks_b)
    assert len({tuple(b.reshape(-1).tolist()) for b in chunks_b}) == 4

    assert build_calibration_mixture(EncodeOnlyTokenizer(), seq_len=64, n_chunks=0) == []
