"""Tests for CpuThreadPool atomic tile-stealing, HRQ MoE cold-expert pool, and EngineStepBackend."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from mate._bridge import (
    cpu_pool_create,
    cpu_pool_destroy,
    hrq_available,
    hrq_forward_layers_available,
    hrq_gemv_pool,
    hrq_moe_cold_experts_available,
    hrq_moe_cold_experts_pool,
    hrq_repack,
    np_ptr,
)
from mate._protocols import EngineStepBackend
from mate.cpu_runner import CpuFastDecodeRunner
from mate.hf import quantize_model
from mate.linear import HRQLinear
from mate.quantize import (
    HRQ_BITPLANE_2B,
    HRQ_BITPLANE_3B,
    HRQ_PAIR2D_25B,
    HRQ_PAIR2D_2B,
    HRQ_VSHUF_4B,
    dequantize_hrq_weight,
    quantize_hrq_weight,
)

ALL_HRQ_FMTS = [
    HRQ_PAIR2D_2B,
    HRQ_BITPLANE_2B,
    HRQ_PAIR2D_25B,
    HRQ_BITPLANE_3B,
    HRQ_VSHUF_4B,
]


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0 if float(np.linalg.norm(af - bf)) == 0.0 else 0.0
    return float(np.dot(af, bf) / denom)


def _snr_db(ref: np.ndarray, rec: np.ndarray) -> float:
    err = float(np.mean((ref.astype(np.float64) - rec.astype(np.float64)) ** 2))
    var = float(np.var(ref.astype(np.float64)))
    return 10.0 * math.log10(var / max(err, 1e-12))


@pytest.mark.parametrize("fmt", ALL_HRQ_FMTS)
@pytest.mark.parametrize("batch_m", [1, 2, 4, 7])
def test_hrq_tile_stealing_determinism_across_threads(fmt: int, batch_m: int) -> None:
    if not hrq_available():
        pytest.skip("libmate.so does not export HRQ C-ABI kernels")
    rng = np.random.default_rng(1400 + fmt * 31 + batch_m)
    # Use non-multiple output rows (211) to exercise tile boundaries and tail rows under work-stealing.
    n_out, k_in = 211, 384
    w = torch.from_numpy(rng.standard_normal((n_out, k_in)).astype(np.float32))
    qm = quantize_hrq_weight(w, hrq_fmt=fmt, seed=17 + fmt)
    hrq = HRQLinear(qm)
    packed, rep_scales = hrq_repack(fmt, qm.codes.numpy(), qm.scales_f16.numpy(), n_out, k_in)

    x = rng.standard_normal((batch_m, k_in)).astype(np.float32)
    signs = qm.signs_in.numpy()

    y_1 = hrq_gemv_pool(fmt, packed, rep_scales, signs, x, n_out, k_in, apply_fwht=True, n_threads=1)
    y_2 = hrq_gemv_pool(fmt, packed, rep_scales, signs, x, n_out, k_in, apply_fwht=True, n_threads=2)
    y_4 = hrq_gemv_pool(fmt, packed, rep_scales, signs, x, n_out, k_in, apply_fwht=True, n_threads=4)

    # Atomic tile-stealing assigns disjoint output tiles per thread: results must be 0-bit identical.
    np.testing.assert_array_equal(y_1, y_2)
    np.testing.assert_array_equal(y_1, y_4)

    y_ref = x @ hrq.dequantize().numpy().T
    assert _cos_sim(y_1, y_ref) > 0.995
    assert _snr_db(y_ref, y_1) > 28.0


def _build_hrq_moe_experts(
    fmt: int,
    num_experts: int,
    hidden_size: int,
    inter_size: int,
    seed: int,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    signs_in = rng.choice(np.array([-1, 1], dtype=np.int8), size=(hidden_size,))
    down_signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=(inter_size,))
    signs_in_t = torch.from_numpy(signs_in.copy())
    down_signs_t = torch.from_numpy(down_signs.copy())

    gu_packed_list: list[np.ndarray] = []
    gu_scales_list: list[np.ndarray] = []
    dn_packed_list: list[np.ndarray] = []
    dn_scales_list: list[np.ndarray] = []
    w_gate_deq: list[torch.Tensor] = []
    w_up_deq: list[torch.Tensor] = []
    w_dn_deq: list[torch.Tensor] = []

    for e in range(num_experts):
        wg = torch.from_numpy((rng.standard_normal((inter_size, hidden_size)) * 0.08).astype(np.float32))
        wu = torch.from_numpy((rng.standard_normal((inter_size, hidden_size)) * 0.08).astype(np.float32))
        wd = torch.from_numpy((rng.standard_normal((hidden_size, inter_size)) * 0.08).astype(np.float32))

        qm_g = quantize_hrq_weight(wg, hrq_fmt=fmt, signs_in=signs_in_t, seed=seed + e * 3 + 1)
        qm_u = quantize_hrq_weight(wu, hrq_fmt=fmt, signs_in=signs_in_t, seed=seed + e * 3 + 2)
        qm_d = quantize_hrq_weight(wd, hrq_fmt=fmt, signs_in=down_signs_t, seed=seed + e * 3 + 3)

        gu_codes = np.ascontiguousarray(
            torch.cat([qm_g.codes, qm_u.codes], dim=0).numpy(), dtype=np.uint8
        )
        gu_scales = np.ascontiguousarray(
            torch.cat([qm_g.scales_f16, qm_u.scales_f16], dim=0).numpy(), dtype=np.float16
        )
        gu_p, gu_s = hrq_repack(fmt, gu_codes, gu_scales, 2 * inter_size, hidden_size)
        dn_p, dn_s = hrq_repack(
            fmt, qm_d.codes.numpy(), qm_d.scales_f16.numpy(), hidden_size, inter_size
        )

        gu_packed_list.append(gu_p)
        gu_scales_list.append(gu_s)
        dn_packed_list.append(dn_p)
        dn_scales_list.append(dn_s)

        w_gate_deq.append(dequantize_hrq_weight(qm_g))
        w_up_deq.append(dequantize_hrq_weight(qm_u))
        w_dn_deq.append(dequantize_hrq_weight(qm_d))

    return {
        "signs_in": signs_in,
        "down_signs": down_signs,
        "gu_packed": gu_packed_list,
        "gu_scales": gu_scales_list,
        "dn_packed": dn_packed_list,
        "dn_scales": dn_scales_list,
        "w_gate_deq": w_gate_deq,
        "w_up_deq": w_up_deq,
        "w_dn_deq": w_dn_deq,
    }


def _ref_moe_cold_experts(
    x_f32: np.ndarray,
    tok_ids: np.ndarray,
    expert_ids: np.ndarray,
    weights: np.ndarray,
    w_gate_deq: list[torch.Tensor],
    w_up_deq: list[torch.Tensor],
    w_dn_deq: list[torch.Tensor],
    act_kind: int,
) -> np.ndarray:
    x_t = torch.from_numpy(x_f32)
    out = torch.zeros_like(x_t)
    order = sorted(range(len(tok_ids)), key=lambda i: (int(expert_ids[i]), i))
    with torch.no_grad():
        for j in order:
            tok = int(tok_ids[j])
            eid = int(expert_ids[j])
            w = float(weights[j])
            xm = x_t[tok : tok + 1]
            g = xm @ w_gate_deq[eid].T
            u = xm @ w_up_deq[eid].T
            if act_kind == 0:
                mid = F.silu(g) * u
            else:
                mid = F.gelu(g, approximate="tanh") * u
            y = mid @ w_dn_deq[eid].T
            out[tok] += w * y[0]
    return out.numpy()


@pytest.mark.parametrize("fmt", ALL_HRQ_FMTS)
@pytest.mark.parametrize("act_kind", [0, 1])
def test_hrq_moe_cold_experts_pool_parity_and_psr_determinism(fmt: int, act_kind: int) -> None:
    if not hrq_moe_cold_experts_available():
        pytest.skip("libmate.so does not export mate_hrq_moe_cold_experts_pool")

    hidden_size = 256
    inter_size = 384
    num_experts = 6
    batch_m = 4
    rng = np.random.default_rng(2500 + fmt * 17 + act_kind)

    bundle = _build_hrq_moe_experts(fmt, num_experts, hidden_size, inter_size, seed=70 + fmt)
    x = rng.standard_normal((batch_m, hidden_size)).astype(np.float32)

    # Deliberately unsorted expert IDs with multiple jobs per token and shared experts across tokens.
    tok_ids = np.array([0, 2, 0, 1, 3, 2, 0, 3, 1], dtype=np.int32)
    exp_ids = np.array([5, 1, 2, 4, 0, 5, 0, 3, 2], dtype=np.int32)
    weights = np.array([0.35, 0.60, 0.25, 0.55, 0.70, 0.40, 0.40, 0.30, 0.45], dtype=np.float32)

    ref = _ref_moe_cold_experts(
        x,
        tok_ids,
        exp_ids,
        weights,
        bundle["w_gate_deq"],  # type: ignore[arg-type]
        bundle["w_up_deq"],    # type: ignore[arg-type]
        bundle["w_dn_deq"],    # type: ignore[arg-type]
        act_kind,
    )

    # 1. Nullable pool_ptr=0 (global persistent CpuThreadPool).
    out_global = hrq_moe_cold_experts_pool(
        x,
        tok_ids,
        exp_ids,
        weights,
        bundle["gu_packed"],   # type: ignore[arg-type]
        bundle["gu_scales"],   # type: ignore[arg-type]
        bundle["dn_packed"],   # type: ignore[arg-type]
        bundle["dn_scales"],   # type: ignore[arg-type]
        bundle["signs_in"],    # type: ignore[arg-type]
        bundle["down_signs"],  # type: ignore[arg-type]
        hrq_fmt=fmt,
        hidden_size=hidden_size,
        inter_size=inter_size,
        act_kind=act_kind,
        pool_ptr=0,
    )
    assert out_global.shape == (batch_m, hidden_size)
    assert _cos_sim(out_global, ref) > 0.99
    assert _snr_db(ref, out_global) > 22.0

    # 2. Exact 0-bit determinism across T in {1, 2, 4, 8} explicit pools and global pool_ptr=0.
    outs_by_t: list[np.ndarray] = []
    for n_threads in (1, 2, 4, 8):
        pool = cpu_pool_create(n_threads)
        try:
            out_t = hrq_moe_cold_experts_pool(
                x,
                tok_ids,
                exp_ids,
                weights,
                bundle["gu_packed"],   # type: ignore[arg-type]
                bundle["gu_scales"],   # type: ignore[arg-type]
                bundle["dn_packed"],   # type: ignore[arg-type]
                bundle["dn_scales"],   # type: ignore[arg-type]
                bundle["signs_in"],    # type: ignore[arg-type]
                bundle["down_signs"],  # type: ignore[arg-type]
                hrq_fmt=fmt,
                hidden_size=hidden_size,
                inter_size=inter_size,
                act_kind=act_kind,
                pool_ptr=pool,
            )
            outs_by_t.append(out_t)
        finally:
            cpu_pool_destroy(pool)

    for out_t in outs_by_t:
        np.testing.assert_array_equal(out_global, out_t)

    # 3. PSR order invariance: arbitrary permutation of cold job rows yields 0-bit identical output.
    perm = np.array([6, 4, 1, 8, 2, 7, 3, 5, 0], dtype=np.int64)
    out_perm = hrq_moe_cold_experts_pool(
        x,
        tok_ids[perm],
        exp_ids[perm],
        weights[perm],
        bundle["gu_packed"],   # type: ignore[arg-type]
        bundle["gu_scales"],   # type: ignore[arg-type]
        bundle["dn_packed"],   # type: ignore[arg-type]
        bundle["dn_scales"],   # type: ignore[arg-type]
        bundle["signs_in"],    # type: ignore[arg-type]
        bundle["down_signs"],  # type: ignore[arg-type]
        hrq_fmt=fmt,
        hidden_size=hidden_size,
        inter_size=inter_size,
        act_kind=act_kind,
        pool_ptr=0,
    )
    np.testing.assert_array_equal(out_global, out_perm)


def test_hrq_moe_cold_experts_accumulation_ptr_table_and_empty() -> None:
    if not hrq_moe_cold_experts_available():
        pytest.skip("libmate.so does not export mate_hrq_moe_cold_experts_pool")

    hidden_size = 128
    inter_size = 256
    fmt = HRQ_VSHUF_4B
    bundle = _build_hrq_moe_experts(fmt, num_experts=3, hidden_size=hidden_size, inter_size=inter_size, seed=99)

    gu_p_tab = np.array([np_ptr(a) for a in bundle["gu_packed"]], dtype=np.int64)  # type: ignore[union-attr]
    gu_s_tab = np.array([np_ptr(a) for a in bundle["gu_scales"]], dtype=np.int64)  # type: ignore[union-attr]
    dn_p_tab = np.array([np_ptr(a) for a in bundle["dn_packed"]], dtype=np.int64)  # type: ignore[union-attr]
    dn_s_tab = np.array([np_ptr(a) for a in bundle["dn_scales"]], dtype=np.int64)  # type: ignore[union-attr]

    rng = np.random.default_rng(777)
    x = rng.standard_normal((2, hidden_size)).astype(np.float32)
    tok_ids = np.array([0, 1], dtype=np.int32)
    exp_ids = np.array([2, 0], dtype=np.int32)
    weights = np.array([0.5, 0.75], dtype=np.float32)

    base = rng.standard_normal((2, hidden_size)).astype(np.float32)
    out_accum = base.copy()
    hrq_moe_cold_experts_pool(
        x,
        tok_ids,
        exp_ids,
        weights,
        gu_p_tab,
        gu_s_tab,
        dn_p_tab,
        dn_s_tab,
        bundle["signs_in"],    # type: ignore[arg-type]
        bundle["down_signs"],  # type: ignore[arg-type]
        hrq_fmt=fmt,
        hidden_size=hidden_size,
        inter_size=inter_size,
        act_kind=0,
        out_f32=out_accum,
        pool_ptr=0,
    )
    out_zero = hrq_moe_cold_experts_pool(
        x,
        tok_ids,
        exp_ids,
        weights,
        gu_p_tab,
        gu_s_tab,
        dn_p_tab,
        dn_s_tab,
        bundle["signs_in"],    # type: ignore[arg-type]
        bundle["down_signs"],  # type: ignore[arg-type]
        hrq_fmt=fmt,
        hidden_size=hidden_size,
        inter_size=inter_size,
        act_kind=0,
        pool_ptr=0,
    )
    np.testing.assert_allclose(out_accum, base + out_zero, rtol=1e-5, atol=1e-5)

    # Empty cold job list is a clean no-op.
    out_empty = base.copy()
    hrq_moe_cold_experts_pool(
        x,
        np.empty((0,), dtype=np.int32),
        np.empty((0,), dtype=np.int32),
        np.empty((0,), dtype=np.float32),
        gu_p_tab,
        gu_s_tab,
        dn_p_tab,
        dn_s_tab,
        None,
        None,
        hrq_fmt=fmt,
        hidden_size=hidden_size,
        inter_size=inter_size,
        act_kind=0,
        out_f32=out_empty,
        pool_ptr=0,
    )
    np.testing.assert_array_equal(out_empty, base)


def test_cpu_fast_decode_runner_engine_step_backend_conformance() -> None:
    if not hrq_forward_layers_available():
        pytest.skip("libmate.so does not export mate_cpu_forward_layers_hrq_m")

    torch.manual_seed(321)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    quantize_model(model, codec="hrq", bits=4, lm_head_bits=4, seed=41)

    with CpuFastDecodeRunner(model, max_seq_len=128, m_max=8, num_threads=2) as runner:
        assert isinstance(runner, EngineStepBackend)

        prompt_t = torch.tensor([[5, 17, 42, 9, 63]], dtype=torch.long)
        prefill_logits = runner.prefill(prompt_t)
        assert isinstance(prefill_logits, torch.Tensor)
        assert tuple(prefill_logits.shape) == (1, cfg.vocab_size)
        assert runner.seq_len == 5

        next_tok = int(torch.argmax(prefill_logits[0]).item())
        step_logits = runner.decode_one(torch.tensor([[next_tok]], dtype=torch.long), pos=5)
        assert isinstance(step_logits, torch.Tensor)
        assert tuple(step_logits.shape) == (1, cfg.vocab_size)
        assert runner.seq_len == 6

        runner.crop(5)
        assert runner.seq_len == 5

        draft_t = torch.tensor([[next_tok, 11, 22, 33]], dtype=torch.long)
        ver_logits = runner.verify_tokens(draft_t, start_pos=5, ancestor_mask=None)
        assert isinstance(ver_logits, torch.Tensor)
        assert tuple(ver_logits.shape) == (1, 4, cfg.vocab_size)
        assert runner.seq_len == 9
        torch.testing.assert_close(ver_logits[0, 0], step_logits[0], rtol=2e-2, atol=2e-2)

        stats = runner.memory_stats()
        assert stats["backend"] == "cpu_hrq"
        assert stats["seq_len"] == 9
        assert stats["max_seq_len"] == 128
        assert stats["kv_bytes"] > 0
        assert stats["weight_bytes"] > 0
        assert stats["total_bytes"] == stats["kv_bytes"] + stats["weight_bytes"]

        runner.reset()
        assert runner.seq_len == 0
