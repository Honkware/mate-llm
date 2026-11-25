from __future__ import annotations

import math

import torch
import torch.nn as nn

from loom.linear import TrellisLinear, TrellisQLoRALinear
from loom.loftq import loftq_trellis_init, make_loftq_trellis_qlora
from loom.moe import (
    DeferredColdResidual,
    HybridMoERouterRunner,
    Int8Linear,
    LRCExpertCachePolicy,
    MoEExpertStat,
    QuantizedExpertFFN,
    allocate_moe_expert_bits,
)
from loom.quantize import dequantize_matrix, quantize_matrix


def _make_structured_weight(out_dim: int, in_dim: int, seed: int = 0) -> torch.Tensor:
    """Create a realistic weight matrix with spectral decay plus isotropic bulk."""
    gen = torch.Generator().manual_seed(seed)
    u, _ = torch.linalg.qr(torch.randn(out_dim, 32, generator=gen))
    v, _ = torch.linalg.qr(torch.randn(in_dim, 32, generator=gen))
    sigmas = torch.linspace(1.2, 0.15, 32)
    low_rank = (u * sigmas.unsqueeze(0)) @ v.T
    bulk = torch.randn(out_dim, in_dim, generator=gen) * 0.03
    return (low_rank + bulk).to(torch.float32)


def _pissa_single_step_mse(
    weight: torch.Tensor,
    rank: int,
    bits: int,
    trellis_depth: int,
    seed: int = 0,
) -> float:
    """Single-step PiSSA baseline: peel top-r SVD first, then quantize the residual once."""
    u, s, vh = torch.linalg.svd(weight, full_matrices=False)
    principal = (u[:, :rank] * s[:rank].unsqueeze(0)) @ vh[:rank, :]
    w_res = weight - principal
    qm_res = quantize_matrix(w_res, bits=bits, trellis_depth=trellis_depth, mode="mse", seed=seed)
    recon = dequantize_matrix(qm_res) + principal
    err = weight - recon
    return float(torch.mean(err * err).item())


def test_loftq_trellis_init_cuts_2bit_mse_and_beats_pissa():
    w = _make_structured_weight(256, 256, seed=11)

    # Naive 2-bit QLoRA baseline (lora_B = 0 at init).
    qm_naive = quantize_matrix(w, bits=2, trellis_depth=10, mode="mse", seed=0)
    w_naive = dequantize_matrix(qm_naive)
    mse_naive = float(torch.mean((w - w_naive) ** 2).item())

    # Single-step PiSSA baseline (quantize residual after peeling top-r SVD).
    mse_pissa = _pissa_single_step_mse(w, rank=16, bits=2, trellis_depth=10, seed=0)

    # Trellis-LoftQ alternating quantization + SVD (1 iter vs 4 iters).
    qm_1, a_1, b_1 = loftq_trellis_init(
        w, rank=16, bits=2, n_iters=1, trellis_depth=10, mode="mse", seed=0
    )
    mse_iter1 = float(torch.mean((w - (dequantize_matrix(qm_1) + b_1 @ a_1)) ** 2).item())

    qm_4, a_4, b_4 = loftq_trellis_init(
        w, rank=16, bits=2, n_iters=4, trellis_depth=10, mode="mse", seed=0
    )
    w_loftq = dequantize_matrix(qm_4) + b_4 @ a_4
    mse_loftq = float(torch.mean((w - w_loftq) ** 2).item())

    assert a_4.shape == (16, 256)
    assert b_4.shape == (256, 16)
    assert mse_loftq <= mse_naive * 0.70, (
        f"expected >= 30% MSE cut vs naive 2-bit QLoRA: naive={mse_naive:.6e}, loftq={mse_loftq:.6e}"
    )
    assert mse_loftq < mse_pissa, (
        f"expected Trellis-LoftQ to beat single-step PiSSA: pissa={mse_pissa:.6e}, loftq={mse_loftq:.6e}"
    )
    assert mse_loftq <= mse_iter1, (
        f"expected 4 iterations to improve on 1 iteration: iter1={mse_iter1:.6e}, iter4={mse_loftq:.6e}"
    )

    # Also verify custom alpha scaling and Gaussian bulk weight (128x128).
    gen = torch.Generator().manual_seed(29)
    w_gauss = torch.randn(128, 128, generator=gen) * 0.05
    qm_g_naive = quantize_matrix(w_gauss, bits=2, trellis_depth=10, mode="mse", seed=3)
    mse_g_naive = float(torch.mean((w_gauss - dequantize_matrix(qm_g_naive)) ** 2).item())
    mse_g_pissa = _pissa_single_step_mse(w_gauss, rank=16, bits=2, trellis_depth=10, seed=3)

    alpha = 32.0
    scaling = alpha / 16.0
    qm_g, a_g, b_g = loftq_trellis_init(
        w_gauss, rank=16, bits=2, n_iters=4, trellis_depth=10, mode="mse", seed=3, alpha=alpha
    )
    w_g_rec = dequantize_matrix(qm_g) + scaling * (b_g @ a_g)
    mse_g_loftq = float(torch.mean((w_gauss - w_g_rec) ** 2).item())

    assert mse_g_loftq <= mse_g_naive * 0.70, (
        f"expected >= 30% MSE cut on Gaussian 128x128: naive={mse_g_naive:.6e}, loftq={mse_g_loftq:.6e}"
    )
    assert mse_g_loftq < mse_g_pissa, (
        f"expected LoftQ < PiSSA on Gaussian 128x128: pissa={mse_g_pissa:.6e}, loftq={mse_g_loftq:.6e}"
    )


def test_make_loftq_trellis_qlora_forward_backward_and_optimizer_step():
    torch.manual_seed(17)
    lin = nn.Linear(128, 128, bias=True)
    with torch.no_grad():
        lin.weight.copy_(_make_structured_weight(128, 128, seed=17))
        lin.bias.normal_(0.0, 0.05)

    qlora = make_loftq_trellis_qlora(
        lin, rank=16, alpha=32.0, bits=2, n_iters=4, trellis_depth=10, seed=5
    )
    assert isinstance(qlora, TrellisQLoRALinear)
    assert qlora.r == 16
    assert math.isclose(qlora.scaling, 2.0)
    assert qlora.lora_A.requires_grad and qlora.lora_B.requires_grad
    assert all(not p.requires_grad for p in qlora.base.parameters())

    # Forward matches explicit quantized base + scaled LoRA reconstruction.
    x = torch.randn(6, 128, requires_grad=True)
    y = qlora(x)
    w_eff = qlora.base.dequantize() + qlora.scaling * (qlora.lora_B.detach() @ qlora.lora_A.detach())
    y_ref = x.detach() @ w_eff.T + lin.bias.detach()
    assert torch.allclose(y.detach(), y_ref, atol=1e-4, rtol=1e-4)

    # Backward populates non-zero gradients on lora_A, lora_B, and x.
    target = torch.randn_like(y)
    loss0 = nn.functional.mse_loss(y, target)
    loss0.backward()
    assert qlora.lora_A.grad is not None and float(qlora.lora_A.grad.abs().sum()) > 0.0
    assert qlora.lora_B.grad is not None and float(qlora.lora_B.grad.abs().sum()) > 0.0
    assert x.grad is not None and float(x.grad.abs().sum()) > 0.0

    # Optimizer step reduces loss cleanly while base buffers stay untouched.
    packed_before = qlora.base.packed.clone()
    opt = torch.optim.AdamW([qlora.lora_A, qlora.lora_B], lr=1e-2)
    x_fixed = x.detach()
    for _ in range(15):
        opt.zero_grad()
        loss = nn.functional.mse_loss(qlora(x_fixed), target)
        loss.backward()
        opt.step()
    loss1 = float(nn.functional.mse_loss(qlora(x_fixed), target).detach())
    assert loss1 < float(loss0.detach()) * 0.5
    assert torch.equal(qlora.base.packed, packed_before)

    # Raw 2D tensor input is also supported.
    qlora_raw = make_loftq_trellis_qlora(lin.weight.detach(), rank=8, bits=2, n_iters=2, trellis_depth=8)
    assert isinstance(qlora_raw, TrellisQLoRALinear)
    assert qlora_raw.base.bias is None
    assert qlora_raw(x_fixed).shape == (6, 128)


def test_lrc_expert_cache_policy_2x_rule_and_zipf_domain_hit_rate():
    # LRC 2x rule: max(2 * top_k, min_slots), capped by num_experts.
    assert LRCExpertCachePolicy.recommend_cache_slots(num_experts=32, top_k=2) == 4
    assert LRCExpertCachePolicy.recommend_cache_slots(num_experts=64, top_k=8) == 16
    assert LRCExpertCachePolicy.recommend_cache_slots(num_experts=32, top_k=2, min_slots=6) == 6
    assert LRCExpertCachePolicy.recommend_cache_slots(num_experts=4, top_k=4) == 4

    # Domain-specialized / Zipf workload: 16 experts, top_k=2 -> 4 cache slots.
    # Experts {10, 11, 12, 13} carry ~88% of traffic (initially cold!).
    policy = LRCExpertCachePolicy(
        num_experts=16,
        top_k=2,
        ema_decay=0.95,
        initial_hot=[0, 1, 2, 3],
    )
    assert policy.gpu_cache_slots == 4

    weights = torch.full((16,), 0.01, dtype=torch.float32)
    for hot_id, w in zip((10, 11, 12, 13), (0.32, 0.24, 0.18, 0.14)):
        weights[hot_id] = w
    probs = weights / weights.sum()

    gen = torch.Generator().manual_seed(42)
    # Warmup steps let EMA discover the domain experts and promote them.
    for _ in range(40):
        batch = torch.multinomial(probs, num_samples=8, replacement=True, generator=gen)
        policy.record_routing(batch, update_cache=True)

    assert {10, 11, 12, 13}.issubset(policy.hot_experts), f"expected domain experts hot, got {policy.hot_experts}"
    assert policy.promotions >= 4 and policy.evictions >= 4

    # Steady-state measurement window after adaptation.
    policy.reset_stats()
    for _ in range(100):
        batch = torch.multinomial(probs, num_samples=8, replacement=True, generator=gen)
        policy.record_routing(batch, update_cache=True)

    assert policy.hit_rate() > 0.80, f"expected high steady-state hit rate, got {policy.hit_rate():.3f}"

    # Pure Zipf(s=1.5) over 32 experts, top_k=4 -> 8 cache slots.
    ranks = torch.arange(1, 33, dtype=torch.float32)
    zipf_probs = (1.0 / (ranks ** 1.5))
    zipf_probs = zipf_probs / zipf_probs.sum()
    # Permute so hottest experts are NOT initially cached.
    perm = torch.roll(torch.arange(32), shifts=12)
    zipf_policy = LRCExpertCachePolicy(num_experts=32, top_k=4, ema_decay=0.95)
    assert zipf_policy.gpu_cache_slots == 8

    for _ in range(60):
        raw_ids = torch.multinomial(zipf_probs, num_samples=16, replacement=True, generator=gen)
        zipf_policy.record_routing(perm[raw_ids], update_cache=True)
    zipf_policy.reset_stats()
    for _ in range(100):
        raw_ids = torch.multinomial(zipf_probs, num_samples=16, replacement=True, generator=gen)
        zipf_policy.record_routing(perm[raw_ids], update_cache=True)

    assert zipf_policy.hit_rate() > 0.72, f"expected high Zipf hit rate, got {zipf_policy.hit_rate():.3f}"

    # Manual promote/evict smoke check.
    evicted = policy.promote(5)
    assert evicted is not None and policy.is_hot(5)
    assert policy.evict(5) is True and not policy.is_hot(5)


def _build_trellis_experts(
    num_experts: int,
    hidden_dim: int,
    expert_dim: int,
    bits: int = 2,
    trellis_depth: int = 8,
    seed: int = 0,
) -> list[QuantizedExpertFFN]:
    gen = torch.Generator().manual_seed(seed)
    experts: list[QuantizedExpertFFN] = []
    for idx in range(num_experts):
        g = nn.Linear(hidden_dim, expert_dim, bias=False)
        u = nn.Linear(hidden_dim, expert_dim, bias=False)
        d = nn.Linear(expert_dim, hidden_dim, bias=False)
        with torch.no_grad():
            g.weight.normal_(0.0, 0.04, generator=gen)
            u.weight.normal_(0.0, 0.04, generator=gen)
            d.weight.normal_(0.0, 0.04, generator=gen)
        experts.append(
            QuantizedExpertFFN(
                TrellisLinear.from_linear(g, bits=bits, trellis_depth=trellis_depth, seed=seed + idx * 3 + 1),
                TrellisLinear.from_linear(u, bits=bits, trellis_depth=trellis_depth, seed=seed + idx * 3 + 2),
                TrellisLinear.from_linear(d, bits=bits, trellis_depth=trellis_depth, seed=seed + idx * 3 + 3),
            )
        )
    return experts


def _dense_reference_moe(
    x: torch.Tensor,
    experts: list[QuantizedExpertFFN],
    top_idx: torch.Tensor,
    top_weights: torch.Tensor,
    shared_expert: QuantizedExpertFFN | None = None,
) -> torch.Tensor:
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    n_tok = x2d.shape[0]
    idx2d = top_idx.reshape(n_tok, -1)
    w2d = top_weights.reshape(n_tok, -1)

    out = torch.zeros_like(x2d)
    for t in range(n_tok):
        xt = x2d[t : t + 1]
        for k in range(idx2d.shape[1]):
            eid = int(idx2d[t, k].item())
            w = w2d[t, k]
            exp = experts[eid]
            g = xt @ exp.gate_proj.dequantize().T
            u = xt @ exp.up_proj.dequantize().T
            h = torch.nn.functional.silu(g) * u
            y_e = h @ exp.down_proj.dequantize().T
            out[t : t + 1] = out[t : t + 1] + y_e * w
    if shared_expert is not None:
        out = out + shared_expert(x2d)
    return out.reshape(orig_shape)


def test_hybrid_moe_router_runner_matches_dense_sync_and_async_deferred():
    torch.manual_seed(101)
    hidden_dim = 128
    expert_dim = 128
    num_experts = 8
    top_k = 2

    experts = _build_trellis_experts(num_experts, hidden_dim, expert_dim, bits=2, trellis_depth=8, seed=13)
    router = nn.Linear(hidden_dim, num_experts, bias=False)
    sg = nn.Linear(hidden_dim, 64, bias=False)
    su = nn.Linear(hidden_dim, 64, bias=False)
    sd = nn.Linear(64, hidden_dim, bias=False)
    shared = QuantizedExpertFFN(
        Int8Linear.from_linear(sg),
        Int8Linear.from_linear(su),
        Int8Linear.from_linear(sd),
    )

    # Pin experts {0, 1, 2, 3} as hot and {4, 5, 6, 7} as cold CPU experts.
    policy_sync = LRCExpertCachePolicy(
        num_experts=num_experts, top_k=top_k, gpu_cache_slots=4, initial_hot=[0, 1, 2, 3]
    )
    runner_sync = HybridMoERouterRunner(
        experts=experts,
        top_k=top_k,
        router=router,
        shared_expert=shared,
        cache_policy=policy_sync,
        target_device="cpu",
        defer_cold_experts=False,
    )

    # Force a mix of hot (0..3) and cold (4..7) experts across a 3D [B, S, H] batch.
    x = torch.randn(2, 5, hidden_dim)
    top_idx = torch.tensor(
        [
            [[0, 4], [1, 5], [4, 6], [2, 3], [7, 0]],
            [[5, 6], [1, 2], [3, 7], [4, 1], [6, 5]],
        ],
        dtype=torch.long,
    )
    top_weights = torch.softmax(torch.randn(2, 5, top_k), dim=-1)

    y_ref = _dense_reference_moe(x, experts, top_idx, top_weights, shared_expert=shared)

    # 1. Synchronous hybrid execution.
    y_sync = runner_sync(x, top_idx=top_idx, top_weights=top_weights)
    max_err_sync = float((y_sync - y_ref).abs().max().item())
    assert max_err_sync < 1e-4, f"sync hybrid output drifted from dense ref: max_err={max_err_sync:.6e}"
    assert runner_sync.hot_dispatches > 0
    assert runner_sync.cold_cpu_dispatches > 0
    assert runner_sync.weight_migrations == 0

    # 2. Asynchronous 1-layer Expert Deferral mode (stateful apply_deferred).
    policy_async = LRCExpertCachePolicy(
        num_experts=num_experts, top_k=top_k, gpu_cache_slots=4, initial_hot=[0, 1, 2, 3]
    )
    runner_async = HybridMoERouterRunner(
        experts=experts,
        top_k=top_k,
        router=router,
        shared_expert=shared,
        cache_policy=policy_async,
        target_device="cpu",
        defer_cold_experts=True,
        max_cpu_workers=2,
    )
    try:
        y_hot = runner_async(x, top_idx=top_idx, top_weights=top_weights)
        # Hot-only partial output should differ from full output since cold experts were hit.
        assert not torch.allclose(y_hot, y_ref, atol=1e-4)
        # Collect and add deferred cold residual at the next layer boundary.
        y_async = runner_async.apply_deferred(y_hot)
        max_err_async = float((y_async - y_ref).abs().max().item())
        assert max_err_async < 1e-4, f"async deferred output drifted: max_err={max_err_async:.6e}"
        assert runner_async.weight_migrations == 0

        # 3. Explicit handle API (return_deferred=True) + built-in router path.
        logits = router(x.reshape(-1, hidden_dim))
        tv, ti = torch.topk(logits, k=top_k, dim=-1)
        tw = torch.softmax(tv, dim=-1, dtype=torch.float32)
        y_router_ref = _dense_reference_moe(x, experts, ti, tw, shared_expert=shared)

        y_hot_r, handle = runner_async(x, return_deferred=True)
        assert isinstance(handle, DeferredColdResidual)
        y_router_async = handle.apply_to(y_hot_r)
        max_err_router = float((y_router_async - y_router_ref).abs().max().item())
        assert max_err_router < 1e-4, f"router async output drifted: max_err={max_err_router:.6e}"
    finally:
        runner_sync.close()
        runner_async.close()


def test_allocate_moe_expert_bits_hits_budget_and_prioritizes_hot_sensitive_experts():
    # 16 uniform routed experts + 1 shared expert + 1 router gate.
    stats: list[MoEExpertStat] = [
        MoEExpertStat(name="layer0.router", activation_freq=1.0, sensitivity_score=10.0, num_params=4096, role="router"),
        MoEExpertStat(
            name="layer0.shared_expert", activation_freq=1.0, sensitivity_score=8.0, num_params=65536, role="shared_expert"
        ),
    ]
    for i in range(16):
        # Strictly increasing activation_freq * sensitivity_score with index i.
        freq = 0.01 + 0.02 * i
        sens = 0.5 + 0.3 * i
        stats.append(
            MoEExpertStat(
                name=f"layer0.experts.{i}",
                activation_freq=freq,
                sensitivity_score=sens,
                num_params=65536,
                role="routed_expert",
                layer_idx=0,
                expert_idx=i,
            )
        )

    for target in (2.25, 2.5, 3.0, 3.5):
        alloc = allocate_moe_expert_bits(stats, target_bpw=target, min_bits=2, max_bits=4)
        # Shared expert and router gate stay preserved at high precision.
        assert alloc["layer0.router"] == 16
        assert alloc["layer0.shared_expert"] == 8

        routed_bits = [alloc[f"layer0.experts.{i}"] for i in range(16)]
        assert all(b in (2, 3, 4) for b in routed_bits)

        avg_bpw = sum(routed_bits) / float(len(routed_bits))
        assert abs(avg_bpw - target) <= 0.0625 + 1e-9, (
            f"target_bpw={target} missed: got avg_bpw={avg_bpw:.4f}"
        )
        # Monotonicity: hotter & more sensitive experts never receive fewer bits than colder ones.
        for i in range(15):
            assert routed_bits[i] <= routed_bits[i + 1], (
                f"expected monotonic bits with importance, got {routed_bits}"
            )
        assert routed_bits[-1] > routed_bits[0]

    # Verify heterogeneous expert sizes use exact knapsack DP and preserve dict-based roles.
    hetero_stats = {
        "moe.gate": {"activation_freq": 1.0, "sensitivity_score": 5.0, "num_params": 100},
        "moe.shared_mlp": {"activation_freq": 1.0, "sensitivity_score": 5.0, "num_params": 200},
        "e_hot_small": {"activation_freq": 0.45, "sensitivity_score": 4.0, "num_params": 100},
        "e_hot_large": {"activation_freq": 0.40, "sensitivity_score": 3.5, "num_params": 300},
        "e_mid": {"activation_freq": 0.12, "sensitivity_score": 1.5, "num_params": 200},
        "e_cold": {"activation_freq": 0.03, "sensitivity_score": 0.5, "num_params": 200},
    }
    alloc_h = allocate_moe_expert_bits(hetero_stats, target_bpw=2.75, min_bits=2, max_bits=4)
    assert alloc_h["moe.gate"] == 16
    assert alloc_h["moe.shared_mlp"] == 8

    routed_keys = ("e_hot_small", "e_hot_large", "e_mid", "e_cold")
    total_p = sum(hetero_stats[k]["num_params"] for k in routed_keys)
    weighted_bpw = sum(alloc_h[k] * hetero_stats[k]["num_params"] for k in routed_keys) / float(total_p)
    assert abs(weighted_bpw - 2.75) <= 0.125 + 1e-9
    assert alloc_h["e_hot_small"] >= alloc_h["e_cold"]
    assert alloc_h["e_hot_large"] >= alloc_h["e_cold"]
    assert alloc_h["e_hot_small"] == 4 and alloc_h["e_cold"] == 2

    # Boundary budgets clamp cleanly to min_bits and max_bits.
    alloc_low = allocate_moe_expert_bits(stats, target_bpw=1.5, min_bits=2, max_bits=4)
    assert all(alloc_low[f"layer0.experts.{i}"] == 2 for i in range(16))
    alloc_high = allocate_moe_expert_bits(stats, target_bpw=5.0, min_bits=2, max_bits=4)
    assert all(alloc_high[f"layer0.experts.{i}"] == 4 for i in range(16))


def test_loftq_lowrank_svd_path_and_ldlq_mode():
    # min_dim=576 > 512 exercises the deterministic torch.svd_lowrank branch.
    gen_l = torch.Generator().manual_seed(99)
    u_l, _ = torch.linalg.qr(torch.randn(576, 24, generator=gen_l))
    v_l, _ = torch.linalg.qr(torch.randn(576, 24, generator=gen_l))
    sig_l = torch.linspace(4.0, 0.8, 24)
    w_large = (u_l * sig_l.unsqueeze(0)) @ v_l.T + torch.randn(576, 576, generator=gen_l) * 0.02

    qm_naive = quantize_matrix(w_large, bits=2, trellis_depth=8, mode="mse", seed=2)
    mse_naive = float(torch.mean((w_large - dequantize_matrix(qm_naive)) ** 2).item())
    mse_pissa = _pissa_single_step_mse(w_large, rank=16, bits=2, trellis_depth=8, seed=2)

    qm_lr, a_lr, b_lr = loftq_trellis_init(
        w_large, rank=16, bits=2, n_iters=2, trellis_depth=8, mode="mse", seed=2
    )
    qm_lr2, a_lr2, b_lr2 = loftq_trellis_init(
        w_large, rank=16, bits=2, n_iters=2, trellis_depth=8, mode="mse", seed=2
    )
    assert torch.equal(qm_lr.packed, qm_lr2.packed)
    assert torch.allclose(a_lr, a_lr2) and torch.allclose(b_lr, b_lr2)

    mse_lr = float(torch.mean((w_large - (dequantize_matrix(qm_lr) + b_lr @ a_lr)) ** 2).item())
    assert mse_lr <= mse_naive * 0.70
    assert mse_lr < mse_pissa

    # Also verify mode="ldlq" with an SPD Hessian works cleanly.
    gen = torch.Generator().manual_seed(123)
    w_small = _make_structured_weight(128, 128, seed=123)
    x_cal = torch.randn(256, 128, generator=gen)
    h = (x_cal.T @ x_cal) / 256.0
    qm_h, a_h, b_h = loftq_trellis_init(
        w_small, rank=8, bits=2, n_iters=3, trellis_depth=8, mode="ldlq", hessian=h, seed=4
    )
    assert a_h.shape == (8, 128) and b_h.shape == (128, 8)
    w_rec = dequantize_matrix(qm_h) + b_h @ a_h
    qm_h0 = quantize_matrix(w_small, bits=2, trellis_depth=8, mode="ldlq", hessian=h, seed=4)
    assert float(torch.mean((w_small - w_rec) ** 2)) < float(torch.mean((w_small - dequantize_matrix(qm_h0)) ** 2))


def test_hybrid_moe_two_layer_overlapped_deferral_and_auto_rebalance():
    torch.manual_seed(77)
    experts_l0 = _build_trellis_experts(6, 128, 64, bits=2, trellis_depth=8, seed=1)
    experts_l1 = _build_trellis_experts(6, 128, 64, bits=2, trellis_depth=8, seed=50)

    r0 = HybridMoERouterRunner(
        experts_l0,
        top_k=2,
        gpu_cache_slots=2,
        target_device="cpu",
        defer_cold_experts=True,
        auto_rebalance=True,
    )
    r1 = HybridMoERouterRunner(
        experts_l1,
        top_k=2,
        gpu_cache_slots=2,
        target_device="cpu",
        defer_cold_experts=True,
    )
    try:
        x = torch.randn(4, 128)
        idx0 = torch.tensor([[4, 5], [4, 5], [4, 5], [4, 5]], dtype=torch.long)
        w0 = torch.full((4, 2), 0.5)
        idx1 = torch.tensor([[0, 3], [1, 4], [2, 5], [0, 1]], dtype=torch.long)
        w1 = torch.full((4, 2), 0.5)

        ref0 = _dense_reference_moe(x, experts_l0, idx0, w0)
        ref1 = _dense_reference_moe(x, experts_l1, idx1, w1)

        # Launch layer 0 cold experts asynchronously, overlap with layer 1 hot work, then collect both.
        hot0, h0 = r0(x, top_idx=idx0, top_weights=w0, return_deferred=True)
        hot1, h1 = r1(x, top_idx=idx1, top_weights=w1, return_deferred=True)

        full0 = h0.apply_to(hot0)
        full1 = h1.apply_to(hot1)
        assert float((full0 - ref0).abs().max().item()) < 1e-4
        assert float((full1 - ref1).abs().max().item()) < 1e-4

        # Trigger auto_rebalance after collecting deferred on r0 across repeated cold hits on {4, 5}.
        r0.collect_deferred()
        for _ in range(15):
            hot_rep = r0(x, top_idx=idx0, top_weights=w0)
            _ = r0.apply_deferred(hot_rep)
        assert {4, 5} == r0.cache_policy.hot_experts
    finally:
        r0.close()
        r1.close()

