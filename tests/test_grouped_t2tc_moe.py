"""CPU and GPU tests for upgraded M=1 DP4A and M=2..64 Expert-Centric Grouped T2TC MoE kernels."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mate.cuda_ext import _build, _ops_moe
from mate.linear import TrellisLinear
from mate.moe import QuantizedExpertFFN, RoleQuantPolicy, TrellisMoEBlock, _quantize_rot_i8


def _check_balanced_ascii_cuda(path: Path) -> str:
    raw = path.read_bytes()
    non_ascii = [(i, b) for i, b in enumerate(raw) if b >= 128]
    assert not non_ascii, f"non-ASCII byte {non_ascii[0]} in {path}"
    text = raw.decode("ascii")
    stripped = _build._strip_cpp_comments_and_strings(text)
    pairs = {"{": "}", "(": ")", "[": "]"}
    closing = set(pairs.values())
    stack: list[tuple[str, int]] = []
    line = 1
    for ch in stripped:
        if ch == "\n":
            line += 1
        elif ch in pairs:
            stack.append((pairs[ch], line))
        elif ch in closing:
            assert stack and stack[-1][0] == ch, f"unbalanced {ch!r} at line {line} in {path}"
            stack.pop()
    assert not stack, f"unclosed delimiter {stack[-1]} in {path}"
    assert "roundf(" not in stripped, f"use rintf() instead of roundf() in {path}"
    assert "tcgen05" not in text, f"sm_120a forbids tcgen05 in {path}"
    return text


def _build_mixed_bit_slabs(
    hidden_dim: int,
    inter_dim: int,
    slot_bits_list: list[int],
    *,
    trellis_depth: int = 8,
    seed: int = 17,
    device: torch.device | str = "cpu",
) -> tuple[list[QuantizedExpertFFN], dict[str, object]]:
    """Build real mixed-bit {2, 3, 4}b TrellisLinear experts and pack them into padded slabs."""
    gen = torch.Generator().manual_seed(seed)
    experts: list[QuantizedExpertFFN] = []
    max_bits = max(slot_bits_list)

    for idx, b in enumerate(slot_bits_list):
        g_lin = nn.Linear(hidden_dim, inter_dim, bias=False)
        u_lin = nn.Linear(hidden_dim, inter_dim, bias=False)
        d_lin = nn.Linear(inter_dim, hidden_dim, bias=False)
        with torch.no_grad():
            g_lin.weight.normal_(0.0, 0.04, generator=gen)
            u_lin.weight.normal_(0.0, 0.04, generator=gen)
            d_lin.weight.normal_(0.0, 0.04, generator=gen)
        experts.append(
            QuantizedExpertFFN(
                TrellisLinear.from_linear(
                    g_lin,
                    bits=b,
                    trellis_depth=trellis_depth,
                    beam_width=1,
                    seed=seed,
                    role="routed_expert",
                ),
                TrellisLinear.from_linear(
                    u_lin,
                    bits=b,
                    trellis_depth=trellis_depth,
                    beam_width=1,
                    seed=seed,
                    role="routed_expert",
                ),
                TrellisLinear.from_linear(
                    d_lin,
                    bits=b,
                    trellis_depth=trellis_depth,
                    beam_width=1,
                    seed=seed + idx + 1,
                    role="routed_expert",
                ),
            )
        )

    g0 = experts[0].gate_proj
    d0 = experts[0].down_proj
    assert isinstance(g0, TrellisLinear) and isinstance(d0, TrellisLinear)
    sub_dim = int(g0.subspace_dim)
    padded_in = int(g0.padded_in)
    padded_ff = int(d0.padded_in)
    tile_rows = 256 // sub_dim
    n_tiles_gu = ((2 * inter_dim + tile_rows - 1) // tile_rows) * (padded_in // sub_dim)
    n_tiles_dn = ((hidden_dim + tile_rows - 1) // tile_rows) * (padded_ff // sub_dim)
    gu_stride = n_tiles_gu * (8 * max_bits)
    dn_stride = n_tiles_dn * (8 * max_bits)

    n_slots = len(experts)
    gu_packed = torch.zeros((n_slots, gu_stride), dtype=torch.int32)
    gu_scales = torch.zeros((n_slots, n_tiles_gu), dtype=torch.float32)
    dn_packed = torch.zeros((n_slots, dn_stride), dtype=torch.int32)
    dn_scales = torch.zeros((n_slots, n_tiles_dn), dtype=torch.float32)
    dn_signs = torch.zeros((n_slots, padded_ff), dtype=torch.int8)

    for s, exp in enumerate(experts):
        g, u, d = exp.gate_proj, exp.up_proj, exp.down_proj
        assert isinstance(g, TrellisLinear) and isinstance(u, TrellisLinear) and isinstance(d, TrellisLinear)
        gp = g.packed.detach().contiguous().view(torch.int32).reshape(-1)
        up = u.packed.detach().contiguous().view(torch.int32).reshape(-1)
        dp = d.packed.detach().contiguous().view(torch.int32).reshape(-1)
        gu_cat = torch.cat([gp, up], dim=0)
        gu_packed[s, : gu_cat.numel()] = gu_cat
        gu_scales[s] = torch.cat(
            [g.tile_scales.detach().reshape(-1), u.tile_scales.detach().reshape(-1)], dim=0
        )
        dn_packed[s, : dp.numel()] = dp
        dn_scales[s] = d.tile_scales.detach().reshape(-1)
        dn_signs[s] = d.signs_in.detach().to(torch.int8).reshape(padded_ff)

    dev = torch.device(device)
    slabs: dict[str, object] = {
        "gate_up_packed": gu_packed.to(dev),
        "gate_up_scales": gu_scales.to(dev),
        "down_packed": dn_packed.to(dev),
        "down_scales": dn_scales.to(dev),
        "down_signs_in": dn_signs.to(dev),
        "input_signs_in": g0.signs_in.detach().to(device=dev, dtype=torch.int8),
        "lut_f32": g0.lut_f32.detach().to(device=dev, dtype=torch.float32),
        "hidden_size": hidden_dim,
        "inter_size": inter_dim,
        "padded_in": padded_in,
        "padded_ff": padded_ff,
        "subspace_dim": sub_dim,
        "bits": max_bits,
        "trellis_depth": trellis_depth,
        "a0": int(g0.a0),
        "a1": int(g0.a1),
        "slot_bits": torch.tensor(slot_bits_list, dtype=torch.int8, device=dev),
    }
    return experts, slabs


def test_cuda_source_ascii_balanced_and_symbols():
    csrc_dir = Path(__file__).resolve().parent.parent / "mate" / "csrc"
    cu_text = _check_balanced_ascii_cuda(csrc_dir / "mate_moe_gemv.cu")
    cuh_text = _check_balanced_ascii_cuda(csrc_dir / "mate_moe_gemv.cuh")

    for sym in (
        "mate_cuda_grouped_moe_trellis_ffn",
        "mate_cuda_grouped_moe_trellis_i8",
        "mate_cuda_moe_route_topk",
        "mate_cuda_moe_group_sort",
        "mate_cuda_moe_prealloc_workspace",
        "register_moe_ops",
    ):
        assert sym in cu_text, f"missing {sym} in mate_moe_gemv.cu"
        assert sym in cuh_text, f"missing {sym} in mate_moe_gemv.cuh"

    for token in (
        "MATE_ENABLE_PDL",
        "prefetch.global.L2",
        "dp4a.s32.s32",
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32",
        "moe_group_sort_single_cta_kernel",
        "moe_gemv_m1_dp4a_kernel",
        "grouped_moe_expert_proj_kernel",
        "moe_route_topk_kernel",
        "moe_situ_clamp_mul_f32",
    ):
        assert token in cu_text, f"missing expected kernel primitive {token!r}"


def test_slot_table_bit_packing_roundtrip():
    assert _ops_moe.encode_slot_table_entry(-1, 2) == -1
    assert _ops_moe.decode_slot_table_entry(-1, 3) == (-1, 3)

    for slot in (0, 1, 17, 511, 4095):
        raw_def = _ops_moe.encode_slot_table_entry(slot, 0)
        assert raw_def == slot
        assert _ops_moe.decode_slot_table_entry(raw_def, 3) == (slot, 3)
        for b in (2, 3, 4):
            raw = _ops_moe.encode_slot_table_entry(slot, b)
            assert raw >= 0
            assert _ops_moe.decode_slot_table_entry(raw, 2) == (slot, b)

    with pytest.raises(ValueError):
        _ops_moe.encode_slot_table_entry(0, 5)


def test_ops_moe_fake_meta_shapes_and_dtypes():
    m, padded_in, hidden, inter, top_k, n_exp, n_hot = 8, 128, 128, 128, 4, 16, 8
    n_groups = padded_in // 128
    with torch.device("meta"):
        x_i8 = torch.empty((m, padded_in), dtype=torch.int8)
        x_sc = torch.empty((m, n_groups), dtype=torch.float32)
        topk_ids = torch.empty((m, top_k), dtype=torch.int32)
        topk_w = torch.empty((m, top_k), dtype=torch.float32)
        slot_tbl = torch.empty((n_exp,), dtype=torch.int32)
        slot_bits = torch.empty((n_hot,), dtype=torch.int8)
        gu_p = torch.empty((n_hot, 1024), dtype=torch.int32)
        gu_s = torch.empty((n_hot, 64), dtype=torch.float32)
        dn_p = torch.empty((n_hot, 512), dtype=torch.int32)
        dn_s = torch.empty((n_hot, 32), dtype=torch.float32)
        dn_sg = torch.empty((n_hot, inter), dtype=torch.int8)
        lut = torch.empty((64,), dtype=torch.float32)
        logits = torch.empty((m, n_exp), dtype=torch.bfloat16)
        bias = torch.empty((n_exp,), dtype=torch.float32)

        for code, expected_dt in ((0, torch.float32), (1, torch.float16), (2, torch.bfloat16)):
            out = _ops_moe._fake_grouped_moe_trellis_i8(
                x_i8, x_sc, topk_ids, topk_w, slot_tbl,
                gu_p, gu_s, dn_p, dn_s, dn_sg, lut, slot_bits,
                hidden, inter, 128, 2, 8, 1, 1, 2, 4.0, 25.0, code, True, False,
            )
            assert out.shape == (m, hidden)
            assert out.dtype == expected_dt

        r_ids, r_w = _ops_moe._fake_moe_route_topk(logits, top_k, 1, bias, 8.0, True)
        assert r_ids.shape == (m, top_k) and r_ids.dtype == torch.int32
        assert r_w.shape == (m, top_k) and r_w.dtype == torch.float32


def test_moe_activation_mul_silu_gelu_and_situ():
    gate = torch.tensor([-10.0, -4.0, -1.0, 0.0, 1.5, 4.0, 20.0], dtype=torch.float32)
    up = torch.tensor([-50.0, -25.0, -2.0, 3.0, 10.0, 25.0, 80.0], dtype=torch.float32)

    y_silu = _ops_moe.moe_activation_mul(gate, up, act_kind=0)
    assert torch.allclose(y_silu, F.silu(gate) * up, atol=1e-6)

    y_gelu = _ops_moe.moe_activation_mul(gate, up, act_kind=1)
    assert torch.allclose(y_gelu, F.gelu(gate, approximate="tanh") * up, atol=1e-6)

    y_situ = _ops_moe.moe_activation_mul(gate, up, act_kind=2, gate_cap=4.0, up_cap=25.0)
    expected_situ = F.silu(gate.clamp(-4.0, 4.0)) * up.clamp(-25.0, 25.0)
    assert torch.allclose(y_situ, expected_situ, atol=1e-6)
    # Extreme values beyond caps must match exact clamped values.
    assert torch.isclose(y_situ[0], F.silu(torch.tensor(-4.0)) * (-25.0), atol=1e-6)
    assert torch.isclose(y_situ[-1], F.silu(torch.tensor(4.0)) * 25.0, atol=1e-6)

    y_situ_tanh = _ops_moe.moe_activation_mul(gate, up, act_kind=3, gate_cap=4.0, up_cap=25.0)
    expected_tanh = (4.0 * torch.tanh(gate / 4.0)) * torch.sigmoid(gate) * (25.0 * torch.tanh(up / 25.0))
    assert torch.allclose(y_situ_tanh, expected_tanh, atol=1e-6)


def test_moe_route_topk_softmax_and_sigmoid_bias_scale():
    torch.manual_seed(42)
    logits = torch.randn(6, 16, dtype=torch.float32)
    bias = torch.randn(16, dtype=torch.float32) * 0.5

    # Softmax top-k (renorm=True)
    ids_sm, w_sm = _ops_moe.moe_route_topk(logits, top_k=4, routing_mode=0, route_scale=1.0, renorm=True)
    ref_v, ref_i = torch.topk(logits, k=4, dim=-1)
    assert torch.equal(ids_sm, ref_i.to(torch.int32))
    assert torch.allclose(w_sm, torch.softmax(ref_v, dim=-1), atol=1e-6)
    assert torch.allclose(w_sm.sum(dim=-1), torch.ones(6), atol=1e-6)

    # Softmax top-k (renorm=False)
    ids_sm_nr, w_sm_nr = _ops_moe.moe_route_topk(
        logits, top_k=4, routing_mode=0, route_scale=2.0, renorm=False
    )
    assert torch.equal(ids_sm_nr, ref_i.to(torch.int32))
    full_probs = torch.softmax(logits, dim=-1).gather(-1, ref_i) * 2.0
    assert torch.allclose(w_sm_nr, full_probs, atol=1e-6)

    # Sigmoid + router_bias + route_scale=8.0 (DeepSeek-V4.1 / Inkling-2-Mini)
    # Bias affects selection ONLY; gating weights use unbiased sigmoid scores.
    ids_sg, w_sg = _ops_moe.moe_route_topk(
        logits, top_k=4, routing_mode=1, router_bias=bias, route_scale=8.0, renorm=True
    )
    sig = torch.sigmoid(logits)
    _, exp_idx = torch.topk(sig + bias.unsqueeze(0), k=4, dim=-1)
    exp_g = sig.gather(-1, exp_idx)
    exp_w = (exp_g / exp_g.sum(dim=-1, keepdim=True)) * 8.0
    assert torch.equal(ids_sg, exp_idx.to(torch.int32))
    assert torch.allclose(w_sg, exp_w, atol=1e-6)
    assert torch.allclose(w_sg.sum(dim=-1), torch.full((6,), 8.0), atol=1e-5)

    # Sigmoid + bias without renorm and 3D shape [B, S, E]
    logits_3d = logits.reshape(2, 3, 16)
    ids_3d, w_3d = _ops_moe.moe_route_topk(
        logits_3d, top_k=4, routing_mode=1, router_bias=bias, route_scale=8.0, renorm=False
    )
    assert ids_3d.shape == (2, 3, 4) and w_3d.shape == (2, 3, 4)
    assert torch.allclose(w_3d.reshape(6, 4), exp_g * 8.0, atol=1e-6)


def test_moe_group_sort_counts_unique_slots_and_skips_cold():
    # 8 tokens, top_k=3 => 24 jobs; 6 logical experts, 4 hot slots (experts 1 and 4 are cold).
    slot_table = torch.tensor(
        [
            _ops_moe.encode_slot_table_entry(2, 4),
            -1,
            _ops_moe.encode_slot_table_entry(0, 2),
            _ops_moe.encode_slot_table_entry(3, 3),
            -1,
            _ops_moe.encode_slot_table_entry(1, 2),
        ],
        dtype=torch.int32,
    )
    topk_ids = torch.tensor(
        [
            [0, 1, 2],
            [2, 5, 4],
            [0, 2, 5],
            [1, 4, 1],
            [0, 5, 2],
            [2, 0, 5],
            [4, 2, 0],
            [5, 0, 2],
        ],
        dtype=torch.int32,
    )
    sorted_jobs, offsets, active_slots, num_active = _ops_moe.moe_group_sort(
        topk_ids, slot_table, n_hot_slots=4
    )

    # Slot 3 (expert 3) was never routed; only slots {0, 1, 2} are active!
    n_act = int(num_active.item())
    assert n_act == 3
    assert active_slots[:n_act].tolist() == [0, 1, 2]

    # Verify every grouped job maps to its bucket's physical slot and total hot jobs match.
    flat_ids = topk_ids.reshape(-1).tolist()
    seen_jobs: set[int] = set()
    for s in range(4):
        lo, hi = int(offsets[s].item()), int(offsets[s + 1].item())
        for pos in range(lo, hi):
            j = int(sorted_jobs[pos].item())
            assert j not in seen_jobs
            seen_jobs.add(j)
            eid = flat_ids[j]
            decoded_slot, _ = _ops_moe.decode_slot_table_entry(int(slot_table[eid].item()), 2)
            assert decoded_slot == s

    expected_hot_jobs = {
        j for j, eid in enumerate(flat_ids) if int(slot_table[eid].item()) >= 0
    }
    assert seen_jobs == expected_hot_jobs
    assert int(offsets[4].item()) == len(expected_hot_jobs)


@pytest.mark.parametrize("batch_m", [1, 4, 16])
@pytest.mark.parametrize("act_kind", [0, 1, 2, 3])
def test_cpu_grouped_moe_trellis_i8_mixed_bits_and_psr(batch_m: int, act_kind: int):
    torch.manual_seed(101 + batch_m + act_kind)
    slot_bits_list = [2, 3, 4, 2, 4, 3]
    experts, slabs = _build_mixed_bit_slabs(
        hidden_dim=128, inter_dim=128, slot_bits_list=slot_bits_list, trellis_depth=8, seed=19
    )
    num_experts = len(experts)
    top_k = 3

    x = torch.randn(batch_m, 128, dtype=torch.float32)
    x_rot_i8, x_scales = _quantize_rot_i8(
        x, slabs["input_signs_in"], int(slabs["subspace_dim"]), int(slabs["padded_in"])
    )
    router_logits = torch.randn(batch_m, num_experts, dtype=torch.float32)
    router_bias = torch.randn(num_experts, dtype=torch.float32) * 0.25
    topk_ids, topk_weights = _ops_moe.moe_route_topk(
        router_logits, top_k=top_k, routing_mode=1, router_bias=router_bias, route_scale=8.0
    )

    slot_table = torch.arange(num_experts, dtype=torch.int32)
    # 1. Mixed-bit via explicit slot_bits tensor.
    y_sb = _ops_moe.grouped_moe_trellis_i8(
        x_rot_i8,
        x_scales,
        topk_ids,
        topk_weights,
        slot_table,
        slabs["gate_up_packed"],
        slabs["gate_up_scales"],
        slabs["down_packed"],
        slabs["down_scales"],
        slabs["down_signs_in"],
        slabs["lut_f32"],
        int(slabs["hidden_size"]),
        int(slabs["inter_size"]),
        int(slabs["subspace_dim"]),
        int(slabs["bits"]),
        int(slabs["trellis_depth"]),
        int(slabs["a0"]),
        int(slabs["a1"]),
        slot_bits=slabs["slot_bits"],
        act_kind=act_kind,
        gate_cap=4.0,
        up_cap=25.0,
        out_dtype=torch.float32,
        deterministic_psr=True,
    )
    assert y_sb.shape == (batch_m, 128)
    assert torch.isfinite(y_sb).all()

    # 2. Mixed-bit via upper-bit slot_table encoding (no slot_bits tensor) + fused router_logits!
    encoded_slot_table = torch.tensor(
        [_ops_moe.encode_slot_table_entry(s, b) for s, b in enumerate(slot_bits_list)],
        dtype=torch.int32,
    )
    y_enc = _ops_moe.grouped_moe_trellis_i8(
        x_rot_i8,
        x_scales,
        None,
        None,
        encoded_slot_table,
        slabs["gate_up_packed"],
        slabs["gate_up_scales"],
        slabs["down_packed"],
        slabs["down_scales"],
        slabs["down_signs_in"],
        slabs["lut_f32"],
        int(slabs["hidden_size"]),
        int(slabs["inter_size"]),
        int(slabs["subspace_dim"]),
        int(slabs["bits"]),
        int(slabs["trellis_depth"]),
        int(slabs["a0"]),
        int(slabs["a1"]),
        act_kind=act_kind,
        gate_cap=4.0,
        up_cap=25.0,
        out_dtype=torch.float32,
        deterministic_psr=True,
        mixed_slot_table=True,
        router_logits=router_logits,
        top_k=top_k,
        routing_mode=1,
        router_bias=router_bias,
        route_scale=8.0,
    )
    assert torch.equal(y_sb, y_enc)

    # 3. PSR bit-exactness under reversed top-k column order.
    y_flip = _ops_moe.grouped_moe_trellis_i8(
        x_rot_i8,
        x_scales,
        torch.flip(topk_ids, dims=[-1]),
        torch.flip(topk_weights, dims=[-1]),
        slot_table,
        slabs["gate_up_packed"],
        slabs["gate_up_scales"],
        slabs["down_packed"],
        slabs["down_scales"],
        slabs["down_signs_in"],
        slabs["lut_f32"],
        int(slabs["hidden_size"]),
        int(slabs["inter_size"]),
        int(slabs["subspace_dim"]),
        int(slabs["bits"]),
        int(slabs["trellis_depth"]),
        int(slabs["a0"]),
        int(slabs["a1"]),
        slot_bits=slabs["slot_bits"],
        act_kind=act_kind,
        gate_cap=4.0,
        up_cap=25.0,
        out_dtype=torch.float32,
        deterministic_psr=True,
    )
    assert torch.equal(y_sb, y_flip)

    # 4. Numerical parity against direct per-expert TrellisLinear evaluation.
    y_direct = torch.zeros_like(y_sb)
    for m in range(batch_m):
        pairs = sorted(
            [(int(topk_ids[m, k].item()), k) for k in range(top_k)],
            key=lambda item: (item[0], item[1]),
        )
        for eid, k in pairs:
            exp = experts[eid]
            g_out = exp.gate_proj(x[m : m + 1])
            u_out = exp.up_proj(x[m : m + 1])
            act_v = _ops_moe.moe_activation_mul(g_out, u_out, act_kind=act_kind, gate_cap=4.0, up_cap=25.0)
            d_out = exp.down_proj(act_v)[0]
            y_direct[m] = y_direct[m] + d_out * float(topk_weights[m, k].item())
    max_diff = float((y_sb - y_direct).abs().max().item())
    assert max_diff < 5e-2, f"mixed-bit MoE max_diff={max_diff:.4e} (M={batch_m}, act={act_kind})"


def test_cpu_latent_moe_pre_post_projection_hook():
    torch.manual_seed(77)
    hidden_dim = 256
    latent_dim = 128
    inter_dim = 128
    num_experts = 4
    top_k = 2
    batch_m = 5

    experts, slabs = _build_mixed_bit_slabs(
        hidden_dim=latent_dim, inter_dim=inter_dim, slot_bits_list=[2, 3, 4, 2], seed=29
    )
    latent_down = nn.Linear(hidden_dim, latent_dim, bias=False)
    latent_up = nn.Linear(latent_dim, hidden_dim, bias=False)
    router = nn.Linear(hidden_dim, num_experts, bias=False)
    router_bias = torch.randn(num_experts) * 0.1
    slot_table = torch.arange(num_experts, dtype=torch.int32)

    x = torch.randn(2, batch_m, hidden_dim, dtype=torch.float32)
    y_lat = _ops_moe.latent_moe_trellis_i8(
        x,
        slabs["input_signs_in"],
        slot_table,
        slabs["gate_up_packed"],
        slabs["gate_up_scales"],
        slabs["down_packed"],
        slabs["down_scales"],
        slabs["down_signs_in"],
        slabs["lut_f32"],
        latent_dim,
        inter_dim,
        int(slabs["subspace_dim"]),
        int(slabs["bits"]),
        int(slabs["trellis_depth"]),
        int(slabs["a0"]),
        int(slabs["a1"]),
        router_proj=router,
        top_k=top_k,
        routing_mode=1,
        router_bias=router_bias,
        route_scale=2.0,
        latent_pre_proj=latent_down,
        latent_post_proj=latent_up,
        slot_bits=slabs["slot_bits"],
        act_kind=2,
        out_dtype=torch.float32,
    )
    assert y_lat.shape == (2, batch_m, hidden_dim)
    assert torch.isfinite(y_lat).all()

    # Verify parity with explicit step-by-step LatentMoE execution.
    x2d = x.reshape(-1, hidden_dim)
    x_down = latent_down(x2d)
    r_ids, r_w = _ops_moe.moe_route_topk(
        router(x2d), top_k=top_k, routing_mode=1, router_bias=router_bias, route_scale=2.0
    )
    x_i8, x_sc = _quantize_rot_i8(
        x_down, slabs["input_signs_in"], int(slabs["subspace_dim"]), int(slabs["padded_in"])
    )
    y_core = _ops_moe.grouped_moe_trellis_i8(
        x_i8,
        x_sc,
        r_ids,
        r_w,
        slot_table,
        slabs["gate_up_packed"],
        slabs["gate_up_scales"],
        slabs["down_packed"],
        slabs["down_scales"],
        slabs["down_signs_in"],
        slabs["lut_f32"],
        latent_dim,
        inter_dim,
        int(slabs["subspace_dim"]),
        int(slabs["bits"]),
        int(slabs["trellis_depth"]),
        int(slabs["a0"]),
        int(slabs["a1"]),
        slot_bits=slabs["slot_bits"],
        act_kind=2,
        out_dtype=torch.float32,
        latent_post_proj=latent_up.weight,
    )
    assert torch.allclose(y_lat.reshape(-1, hidden_dim), y_core, atol=1e-5)
    assert len(experts) == num_experts


def test_cpu_subspace_64_and_all_cold_token():
    torch.manual_seed(55)
    # hidden_dim=192 is divisible by 64 but not 128 => selects subspace_dim=64.
    _, slabs = _build_mixed_bit_slabs(
        hidden_dim=192, inter_dim=128, slot_bits_list=[2, 4, 3], seed=9
    )
    assert int(slabs["subspace_dim"]) == 64

    x = torch.randn(3, 192, dtype=torch.float32)
    x_i8, x_sc = _quantize_rot_i8(x, slabs["input_signs_in"], 64, int(slabs["padded_in"]))
    # Expert 1 is cold (-1); token 1 routes only to cold expert 1 => must produce exact zeros.
    slot_table = torch.tensor([0, -1, 2], dtype=torch.int32)
    topk_ids = torch.tensor([[0, 2], [1, -1], [2, 1]], dtype=torch.int32)
    topk_w = torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.7, 0.3]], dtype=torch.float32)

    y = _ops_moe.grouped_moe_trellis_i8(
        x_i8,
        x_sc,
        topk_ids,
        topk_w,
        slot_table,
        slabs["gate_up_packed"],
        slabs["gate_up_scales"],
        slabs["down_packed"],
        slabs["down_scales"],
        slabs["down_signs_in"],
        slabs["lut_f32"],
        192,
        128,
        64,
        int(slabs["bits"]),
        int(slabs["trellis_depth"]),
        int(slabs["a0"]),
        int(slabs["a1"]),
        slot_bits=slabs["slot_bits"],
        act_kind=2,
        out_dtype=torch.float32,
    )
    assert y.shape == (3, 192)
    assert torch.equal(y[1], torch.zeros(192, dtype=torch.float32))
    assert float(y[0].abs().sum().item()) > 0.0
    assert float(y[2].abs().sum().item()) > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
@pytest.mark.parametrize("batch_m", [1, 4, 16, 32])
@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("act_kind", [0, 1, 2])
def test_gpu_grouped_moe_trellis_i8_parity_and_psr(batch_m: int, bits: int, act_kind: int):
    torch.manual_seed(200 + batch_m + bits + act_kind)
    pol = RoleQuantPolicy(routed_expert_bits=bits, trellis_depth=8)
    moe = TrellisMoEBlock(
        hidden_dim=128,
        expert_dim=128,
        num_experts=8,
        top_k=4,
        policy=pol,
        seed=13,
        act_kind=act_kind,
        deterministic_psr=True,
    ).cuda()

    x = torch.randn(batch_m, 128, device="cuda", dtype=torch.float32)
    logits = moe.router(x)
    bias = torch.randn(8, device="cuda", dtype=torch.float32) * 0.2
    topk_ids, topk_w = _ops_moe.moe_route_topk(
        logits, top_k=4, routing_mode=1, router_bias=bias, route_scale=4.0, renorm=True
    )
    ref_ids, ref_w = _ops_moe.moe_route_topk_ref(
        logits, top_k=4, routing_mode=1, router_bias=bias, route_scale=4.0, renorm=True
    )
    assert torch.equal(topk_ids, ref_ids)
    assert torch.allclose(topk_w, ref_w, atol=1e-5)

    cache = moe._ensure_psr_cache(x.device)
    assert cache is not None and cache.slabs is not None
    slabs = cache.slabs
    x_i8, x_sc = _quantize_rot_i8(
        x, slabs["input_signs_in"], slabs["subspace_dim"], slabs["padded_in"]
    )

    _ops_moe.moe_prealloc_workspace(batch_m * 4, 128, 128, slabs["subspace_dim"], 8)

    y_gpu = _ops_moe.grouped_moe_trellis_i8(
        x_i8,
        x_sc,
        topk_ids,
        topk_w,
        cache.slot_table,
        slabs["gate_up_packed"],
        slabs["gate_up_scales"],
        slabs["down_packed"],
        slabs["down_scales"],
        slabs["down_signs_in"],
        slabs["lut_f32"],
        slabs["hidden_size"],
        slabs["inter_size"],
        slabs["subspace_dim"],
        slabs["bits"],
        slabs["trellis_depth"],
        slabs["a0"],
        slabs["a1"],
        act_kind=act_kind,
        out_dtype=torch.float32,
        deterministic_psr=True,
    )
    y_ref = _ops_moe.grouped_moe_trellis_i8_ref(
        x_i8,
        x_sc,
        topk_ids,
        topk_w,
        cache.slot_table,
        slabs["gate_up_packed"],
        slabs["gate_up_scales"],
        slabs["down_packed"],
        slabs["down_scales"],
        slabs["down_signs_in"],
        slabs["lut_f32"],
        slabs["hidden_size"],
        slabs["inter_size"],
        slabs["subspace_dim"],
        slabs["bits"],
        slabs["trellis_depth"],
        slabs["a0"],
        slabs["a1"],
        act_kind=act_kind,
        out_dtype=torch.float32,
        deterministic_psr=True,
    )
    max_err = float((y_gpu - y_ref).abs().max().item())
    assert max_err < 2e-2, f"GPU grouped MoE max_err={max_err:.4e} (M={batch_m}, b={bits}, act={act_kind})"

    # Reversing top_k order must remain bit-exact under deterministic PSR.
    y_gpu_flip = _ops_moe.grouped_moe_trellis_i8(
        x_i8,
        x_sc,
        torch.flip(topk_ids, dims=[-1]),
        torch.flip(topk_w, dims=[-1]),
        cache.slot_table,
        slabs["gate_up_packed"],
        slabs["gate_up_scales"],
        slabs["down_packed"],
        slabs["down_scales"],
        slabs["down_signs_in"],
        slabs["lut_f32"],
        slabs["hidden_size"],
        slabs["inter_size"],
        slabs["subspace_dim"],
        slabs["bits"],
        slabs["trellis_depth"],
        slabs["a0"],
        slabs["a1"],
        act_kind=act_kind,
        out_dtype=torch.float32,
        deterministic_psr=True,
    )
    assert torch.equal(y_gpu, y_gpu_flip)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
@pytest.mark.parametrize("batch_m", [1, 8])
def test_gpu_mixed_bits_and_cuda_graph_capture(batch_m: int):
    torch.manual_seed(303 + batch_m)
    slot_bits_list = [2, 3, 4, 2, 4, 3]
    _, slabs = _build_mixed_bit_slabs(
        hidden_dim=128,
        inter_dim=128,
        slot_bits_list=slot_bits_list,
        trellis_depth=8,
        seed=41,
        device="cuda",
    )
    x = torch.randn(batch_m, 128, device="cuda", dtype=torch.float32)
    x_i8, x_sc = _quantize_rot_i8(x, slabs["input_signs_in"], 128, 128)
    logits = torch.randn(batch_m, 6, device="cuda", dtype=torch.float32)
    topk_ids, topk_w = _ops_moe.moe_route_topk(logits, top_k=3, routing_mode=0)
    slot_table = torch.arange(6, device="cuda", dtype=torch.int32)

    # Verify GPU counting-sort matches reference.
    s_jobs, s_off, s_act, s_n = _ops_moe.moe_group_sort(topk_ids, slot_table, 6)
    r_jobs, r_off, r_act, r_n = _ops_moe.moe_group_sort_ref(topk_ids, slot_table, 6)
    assert torch.equal(s_n, r_n)
    assert torch.equal(s_off, r_off)
    assert torch.equal(s_act[: int(s_n.item())], r_act[: int(r_n.item())])
    assert s_jobs.shape == r_jobs.shape

    _ops_moe.moe_prealloc_workspace(batch_m * 3, 128, 128, 128, 6)

    # Warmup (populates static workspace & pair LUT cache).
    y_eager = _ops_moe.grouped_moe_trellis_i8(
        x_i8,
        x_sc,
        topk_ids,
        topk_w,
        slot_table,
        slabs["gate_up_packed"],
        slabs["gate_up_scales"],
        slabs["down_packed"],
        slabs["down_scales"],
        slabs["down_signs_in"],
        slabs["lut_f32"],
        128,
        128,
        128,
        4,
        8,
        int(slabs["a0"]),
        int(slabs["a1"]),
        slot_bits=slabs["slot_bits"],
        act_kind=2,
        out_dtype=torch.float32,
        deterministic_psr=True,
    )
    y_ref = _ops_moe.grouped_moe_trellis_i8_ref(
        x_i8,
        x_sc,
        topk_ids,
        topk_w,
        slot_table,
        slabs["gate_up_packed"],
        slabs["gate_up_scales"],
        slabs["down_packed"],
        slabs["down_scales"],
        slabs["down_signs_in"],
        slabs["lut_f32"],
        128,
        128,
        128,
        4,
        8,
        int(slabs["a0"]),
        int(slabs["a1"]),
        slot_bits=slabs["slot_bits"],
        act_kind=2,
        out_dtype=torch.float32,
        deterministic_psr=True,
    )
    assert float((y_eager - y_ref).abs().max().item()) < 2e-2

    # Capture into a single CUDA Graph and verify exact replay parity (zero host syncs).
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_cap = _ops_moe.grouped_moe_trellis_i8(
            x_i8,
            x_sc,
            topk_ids,
            topk_w,
            slot_table,
            slabs["gate_up_packed"],
            slabs["gate_up_scales"],
            slabs["down_packed"],
            slabs["down_scales"],
            slabs["down_signs_in"],
            slabs["lut_f32"],
            128,
            128,
            128,
            4,
            8,
            int(slabs["a0"]),
            int(slabs["a1"]),
            slot_bits=slabs["slot_bits"],
            act_kind=2,
            out_dtype=torch.float32,
            deterministic_psr=True,
        )
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(y_cap, y_eager)
