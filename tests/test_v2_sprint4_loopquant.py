"""Sprint 4 M2 (U22) tests: LoopQuant LCTC/ILPA per-loop scales + LoopVQ 0.25-0.50 bpe looped KV."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mate.cuda_ext._ops_inkling import (
    KV_MODE_LOOPVQ,
    KV_MODE_R4K_R2V,
    _INKLING_OP_NAMES,
    inkling_loopquant_svh_clip,
    inkling_loopquant_svh_clip_ref,
    inkling_loopvq_decode,
    inkling_loopvq_decode_ref,
    inkling_loopvq_encode,
    inkling_loopvq_encode_ref,
)
from mate.cuda_ext._ops_moe import moe_activation_mul
from mate.inkling2_exact import (
    DEFAULT_LOOPQUANT_PASS0_SENSITIVITY,
    Inkling2ExactAttention,
    Inkling2ExactConfig,
    Inkling2ExactDecoderLayer,
    Inkling2ExactDynamicShortConv,
    Inkling2ExactMessageGate,
    Inkling2ExactModel,
    Inkling2ExactRunner,
    Inkling2ExactStaticShortConv,
    Inkling2FusedRunner,
    LoopQuantLayerScales,
    LoopQuantScaleTable,
    _parse_kv_mode,
    apply_loopquant_svh_clip,
    calibrate_loopquant_act_clips,
    calibrate_loopquant_svh,
    merge_inkling_message_queries,
)
from mate.static_kv import (
    KVCacheProtocol,
    LoopVQLoopKVCache,
    ResidualQuantLoopKVCache,
    loopvq_decode_torch,
    loopvq_encode_torch,
    loopvq_fit_codebook,
    loopvq_init_codebook,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class _TinySoftcappedMoE(nn.Module):
    def __init__(self, hidden: int, inter: int, gate_cap: float = 4.0, up_cap: float = 25.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(hidden, inter, bias=False)
        self.w_up = nn.Linear(hidden, inter, bias=False)
        self.w_down = nn.Linear(inter, hidden, bias=False)
        self.gate_cap = gate_cap
        self.up_cap = up_cap

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.w_gate(x).float()
        u = self.w_up(x).float()
        act = moe_activation_mul(g, u, act_kind=3, gate_cap=self.gate_cap, up_cap=self.up_cap)
        return self.w_down(act.to(x.dtype))


def _build_mini_exact_model(seed: int = 11, head_dim: int = 16) -> tuple[Inkling2ExactModel, Inkling2ExactConfig]:
    """Build a tiny 6-layer (loop 2..4 x 3 passes = 10 visits) Inkling2ExactModel."""
    torch.manual_seed(seed)
    cfg = Inkling2ExactConfig(
        vocab_size=64,
        unpadded_vocab_size=58,
        hidden_size=32,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=head_dim,
        d_rel=4,
        rel_extent=8,
        sliding_window_size=6,
        local_layer_ids=(0, 2, 4),
        conv_kernel_size=4,
        n_layers_per_attn_res_block=2,
        rms_norm_eps=1e-6,
        qk_l2_clip_threshold=12.0,
        rel_l2_clip_threshold=5.0,
        log_scaling_n_floor=4,
        log_scaling_alpha=0.1,
        final_logit_softcapping=30.0,
        n_routed_experts=4,
        num_experts_per_tok=2,
        intermediate_size=16,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        route_scale=8.0,
        loop_start=2,
        loop_end=4,
        loop_num_passes=3,
        loop_gate_rank=8,
    )
    h = cfg.hidden_size
    n_h = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    d = cfg.head_dim
    k_sz = cfg.conv_kernel_size

    embed = nn.Embedding(cfg.vocab_size, h)
    embed_norm_w = torch.randn(h) * 0.1 + 1.0
    final_norm_w = torch.randn(h) * 0.1 + 1.0
    final_res_q = torch.randn(h) * 0.2
    lm_head = nn.Linear(h, cfg.unpadded_vocab_size, bias=False)

    raw_q = torch.randn(2 * cfg.num_loop_layers, h) * 0.2
    raw_kv = torch.randn(2 * cfg.num_loop_layers, h) * 0.2
    msg_q = merge_inkling_message_queries(raw_q, raw_kv)

    layers = []
    for lid in range(cfg.num_hidden_layers):
        is_sl = cfg.is_sliding(lid)
        rel_ext_l = cfg.sliding_window_size if is_sl else cfg.rel_extent

        if is_sl:
            k_sconv: nn.Module = Inkling2ExactStaticShortConv(torch.randn(n_kv * d, 1, k_sz) * 0.2)
            v_sconv: nn.Module = Inkling2ExactStaticShortConv(torch.randn(n_kv * d, 1, k_sz) * 0.2)
        else:
            k_sconv = Inkling2ExactDynamicShortConv(
                torch.randn(k_sz, n_kv * d) * 0.2,
                nn.Linear(h, n_kv * k_sz, bias=False),
                n_kv,
            )
            v_sconv = Inkling2ExactDynamicShortConv(
                torch.randn(k_sz, n_kv * d) * 0.2,
                nn.Linear(h, n_kv * k_sz, bias=False),
                n_kv,
            )

        attn = Inkling2ExactAttention(
            cfg,
            lid,
            q_proj=nn.Linear(h, n_h * d, bias=False),
            k_proj=nn.Linear(h, n_kv * d, bias=False),
            v_proj=nn.Linear(h, n_kv * d, bias=False),
            o_proj=nn.Linear(n_h * d, h, bias=False),
            gate_proj=nn.Linear(h, n_h * d, bias=False),
            sink_proj=nn.Linear(h, n_h, bias=False),
            rel_proj_linear=nn.Linear(h, n_h * cfg.d_rel, bias=False),
            rel_proj_table=torch.randn(cfg.d_rel, rel_ext_l) * 0.2,
            q_clip_scale=torch.randn(n_h, d) * 0.1 + 1.0,
            rel_clip_scale=torch.randn(n_h, cfg.d_rel) * 0.1 + 1.0,
            k_sconv=k_sconv,
            v_sconv=v_sconv,
        )

        attn_res_q = None
        if lid > 0:
            attn_res_q = torch.randn(h) * 0.2 if is_sl else torch.randn(3, h) * 0.2
        mlp_res_q = torch.randn(h) * 0.2

        q_mg = k_mg = v_mg = mlp_mg = None
        if cfg.is_loop_layer(lid):
            gates = [
                Inkling2ExactMessageGate(
                    torch.randn(cfg.loop_gate_rank, 2 * h) * 0.2,
                    torch.randn(h, cfg.loop_gate_rank) * 0.2,
                    torch.randn(h, cfg.loop_gate_rank) * 0.2,
                )
                for _ in range(4)
            ]
            q_mg, k_mg, v_mg, mlp_mg = gates

        layers.append(
            Inkling2ExactDecoderLayer(
                cfg,
                lid,
                self_attn=attn,
                mlp=_TinySoftcappedMoE(h, cfg.intermediate_size),
                attn_res_query=attn_res_q,
                mlp_res_query=mlp_res_q,
                post_attn_sconv=Inkling2ExactStaticShortConv(torch.randn(h, 1, k_sz) * 0.2),
                post_mlp_sconv=Inkling2ExactStaticShortConv(torch.randn(h, 1, k_sz) * 0.2),
                input_norm_w=(torch.randn(h) * 0.1 + 1.0) if is_sl else None,
                q_norm_w=(torch.randn(h) * 0.1 + 1.0) if not is_sl else None,
                k_norm_w=(torch.randn(h) * 0.1 + 1.0) if not is_sl else None,
                v_norm_w=(torch.randn(h) * 0.1 + 1.0) if not is_sl else None,
                post_attn_norm_w=torch.randn(h) * 0.1 + 1.0,
                q_msg_gate=q_mg,
                k_msg_gate=k_mg,
                v_msg_gate=v_mg,
                mlp_msg_gate=mlp_mg,
            )
        )

    model = Inkling2ExactModel(
        cfg,
        embed_tokens=embed,
        embed_norm_w=embed_norm_w,
        layers=layers,
        message_queries=msg_q,
        final_res_query=final_res_q,
        final_norm_w=final_norm_w,
        lm_head=lm_head,
    ).eval()
    return model, cfg


def _snr_db(ref: torch.Tensor, est: torch.Tensor) -> float:
    ref_f = ref.float()
    err = ref_f - est.float()
    sig_p = float((ref_f * ref_f).sum().item())
    err_p = float((err * err).sum().item())
    if err_p <= 1e-12:
        return 100.0
    return 10.0 * math.log10(max(sig_p, 1e-12) / err_p)


# ---------------------------------------------------------------------------
# 1. LoopQuant LCTC/ILPA Calibration & Math Parity
# ---------------------------------------------------------------------------


def test_loopquant_lctc_reduces_mse_with_single_shared_weight() -> None:
    torch.manual_seed(42)
    in_dim = 256
    out_dim = 128
    num_loops = 3

    # One shared physical weight matrix quantized to 3-bit RTN.
    w_fp = torch.randn(out_dim, in_dim) * 0.15
    row_max = w_fp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    step = row_max / 3.0
    w_q = torch.round(w_fp / step).clamp(-3.0, 3.0) * step

    # Distinct per-loop activation distributions + per-pass channel gain drift.
    y_ref_by_loop = []
    y_q_by_loop = []
    for lp, gain in enumerate((1.25, 0.85, 1.15)):
        x_lp = torch.randn(64, in_dim) * (1.0 + 0.3 * lp)
        ch_drift = torch.linspace(0.8, 1.3, out_dim) * gain
        y_ref = F.linear(x_lp, w_fp) * ch_drift
        y_q = F.linear(x_lp, w_q)
        y_ref_by_loop.append(y_ref)
        y_q_by_loop.append(y_q)

    svh_table, metrics = calibrate_loopquant_svh(y_ref_by_loop, y_q_by_loop)

    assert svh_table.shape == (num_loops, out_dim)
    assert svh_table.dtype == torch.float32
    assert metrics["pass0_sensitivity_weight"] == pytest.approx(DEFAULT_LOOPQUANT_PASS0_SENSITIVITY)
    assert metrics["pass0_sensitivity_weight"] == pytest.approx(5.0)
    for lp in range(num_loops):
        assert metrics["mse_after_by_loop"][lp] < metrics["mse_before_by_loop"][lp]
    assert metrics["weighted_mse_after"] < metrics["weighted_mse_before"] * 0.8

    # Per-loop scale footprint is tiny compared to the single shared weight matrix.
    weight_bytes_fp16 = w_fp.numel() * 2
    assert metrics["scale_bytes"] == num_loops * out_dim * 4
    assert metrics["scale_bytes"] < weight_bytes_fp16 * 0.05


def test_loopquant_ilpa_protects_pass0_clipping() -> None:
    torch.manual_seed(123)
    x0 = torch.randn(32, 64)
    x0[0, 0] = 25.0
    x1 = torch.randn(32, 64)
    x1[0, 0] = 30.0
    x2 = torch.randn(32, 64)
    x2[0, 0] = 40.0

    clips = calibrate_loopquant_act_clips([x0, x1, x2], pass0_protect=True, later_quantile=0.99)
    assert clips.shape == (3,)
    assert clips.dtype == torch.float32
    assert float(clips[0].item()) == 0.0
    assert 0.0 < float(clips[1].item()) < 30.0
    assert 0.0 < float(clips[2].item()) < 40.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_loopquant_svh_clip_identity_and_clipping(dtype: torch.dtype) -> None:
    torch.manual_seed(9)
    x = (torch.randn(4, 32) * 3.0).to(dtype)
    ones = torch.ones(3, 32, dtype=torch.float32)
    zeros_clip = torch.zeros(3, dtype=torch.float32)

    y_id = apply_loopquant_svh_clip(x, ones, 0, zeros_clip)
    assert torch.equal(y_id, x)

    svh = torch.rand(3, 32, dtype=torch.float32) * 1.5 + 0.5
    clips = torch.tensor([0.0, 2.0, 1.5], dtype=torch.float32)
    for lp in range(3):
        y_op = inkling_loopquant_svh_clip(x, svh, lp, clip_thresh_table=clips)
        y_ref = inkling_loopquant_svh_clip_ref(x, svh, lp, clip_thresh_table=clips)
        assert torch.equal(y_op, y_ref)

        expected = x.float() * svh[lp]
        if float(clips[lp].item()) > 0.0:
            c = float(clips[lp].item())
            expected = expected.clamp(min=-c, max=c)
        assert torch.equal(y_op, expected.to(dtype))


# ---------------------------------------------------------------------------
# 2. Inkling2ExactRunner & Inkling2FusedRunner Integration
# ---------------------------------------------------------------------------


def test_inkling_exact_runner_loopquant_default_bit_identical() -> None:
    model, cfg = _build_mini_exact_model(seed=17)
    tokens = torch.tensor([[1, 5, 9, 12, 3]], dtype=torch.long)

    r_base = Inkling2ExactRunner(model, max_seq_len=32, dtype=torch.float32)
    logits_base = r_base.prefill(tokens)

    # Identity LoopQuantScaleTable (all-ones svh, base q/rel clip scales, unclipped).
    layers_map = {}
    for lid in range(cfg.loop_start, cfg.loop_end):
        attn = model.layers[lid].self_attn
        n_q = cfg.num_attention_heads * cfg.head_dim
        n_kv = cfg.num_key_value_heads * cfg.head_dim
        layers_map[lid] = LoopQuantLayerScales(
            num_loops=cfg.loop_num_passes,
            svh_by_loop={
                "q_proj": torch.ones(cfg.loop_num_passes, n_q),
                "k_proj": torch.ones(cfg.loop_num_passes, n_kv),
                "v_proj": torch.ones(cfg.loop_num_passes, n_kv),
                "o_proj": torch.ones(cfg.loop_num_passes, cfg.hidden_size),
                "mlp_out": torch.ones(cfg.loop_num_passes, cfg.hidden_size),
            },
            q_clip_scale_by_loop=attn.q_clip_scale.unsqueeze(0).repeat(cfg.loop_num_passes, 1, 1),
            rel_clip_scale_by_loop=attn.rel_clip_scale.unsqueeze(0).repeat(cfg.loop_num_passes, 1, 1),
            act_clip_by_loop={
                "o_proj": torch.zeros(cfg.loop_num_passes),
            },
        )
    scale_table = LoopQuantScaleTable(layers_map, num_loops=cfg.loop_num_passes)

    r_id = Inkling2ExactRunner(model, max_seq_len=32, dtype=torch.float32, loop_quant_scales=scale_table)
    logits_id = r_id.prefill(tokens)

    assert torch.equal(logits_base, logits_id)
    assert scale_table.total_scale_bytes() > 0


def test_inkling_exact_and_fused_runner_loopquant_per_pass_conditioning() -> None:
    model, cfg = _build_mini_exact_model(seed=23)
    tokens = torch.tensor([[2, 7, 11, 4]], dtype=torch.long)

    # Record weight object ids to verify 1 shared weight matrix per loop layer.
    shared_w_ids = {
        lid: id(model.layers[lid].self_attn.o_proj.weight)
        for lid in range(cfg.loop_start, cfg.loop_end)
    }

    layers_map = {}
    for lid in range(cfg.loop_start, cfg.loop_end):
        attn = model.layers[lid].self_attn
        n_q = cfg.num_attention_heads * cfg.head_dim
        svh_q = torch.stack(
            [
                torch.full((n_q,), 1.0),
                torch.full((n_q,), 1.15),
                torch.full((n_q,), 0.85),
            ],
            dim=0,
        )
        svh_o = torch.stack(
            [
                torch.full((cfg.hidden_size,), 1.0),
                torch.full((cfg.hidden_size,), 0.9),
                torch.full((cfg.hidden_size,), 1.2),
            ],
            dim=0,
        )
        q_clip_lp = torch.stack(
            [
                attn.q_clip_scale,
                attn.q_clip_scale * 1.1,
                attn.q_clip_scale * 0.9,
            ],
            dim=0,
        )
        layers_map[lid] = LoopQuantLayerScales(
            num_loops=cfg.loop_num_passes,
            svh_by_loop={"q_proj": svh_q, "o_proj": svh_o},
            q_clip_scale_by_loop=q_clip_lp,
            act_clip_by_loop={"o_proj": torch.tensor([0.0, 5.0, 4.0], dtype=torch.float32)},
        )
    scale_table = LoopQuantScaleTable(layers_map, num_loops=cfg.loop_num_passes)

    r_base = Inkling2ExactRunner(model, max_seq_len=32, dtype=torch.float32)
    logits_base = r_base.prefill(tokens)

    r_exact = Inkling2ExactRunner(model, max_seq_len=32, dtype=torch.float32, loop_quant_scales=scale_table)
    logits_exact = r_exact.prefill(tokens)

    r_fused = Inkling2FusedRunner(
        model,
        max_seq_len=32,
        global_kv_mode="bf16",
        sliding_kv_mode="bf16",
        dtype=torch.float32,
        use_cuda_graph=False,
        loop_quant_scales=scale_table,
    )
    logits_fused = r_fused.prefill(tokens)

    assert not torch.allclose(logits_base, logits_exact, atol=1e-4)
    assert torch.allclose(logits_exact, logits_fused, atol=1e-4, rtol=1e-4)

    for lid in range(cfg.loop_start, cfg.loop_end):
        assert id(model.layers[lid].self_attn.o_proj.weight) == shared_w_ids[lid]


# ---------------------------------------------------------------------------
# 3. LoopVQ 0.25-0.50 bpe Looped KV Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "subvec_dim,codebook_bits,expected_bpe",
    [
        (32, 8, 0.25),
        (16, 8, 0.50),
        (16, 4, 0.25),
        (8, 4, 0.50),
    ],
)
def test_loopvq_025_and_050_bpe_compression_and_snr(
    subvec_dim: int,
    codebook_bits: int,
    expected_bpe: float,
) -> None:
    torch.manual_seed(101 + subvec_dim + codebook_bits)
    num_layers = 2
    num_loops = 3
    n_kv_heads = 4
    head_dim = 128
    seq_len = 32

    cache = LoopVQLoopKVCache(
        num_layers=num_layers,
        num_loops=num_loops,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        max_seq_len=64,
        subvec_dim=subvec_dim,
        codebook_bits=codebook_bits,
        device="cpu",
        dtype=torch.float32,
    )
    assert isinstance(cache, KVCacheProtocol)
    assert cache.index_bits_per_elem == pytest.approx(expected_bpe)

    # Generate structured low-rank KV states so VQ codebook fitting has clear clusters.
    basis_k = torch.randn(12, head_dim)
    basis_v = torch.randn(12, head_dim)
    coeffs_k = torch.randn(1, n_kv_heads, seq_len, 12)
    coeffs_v = torch.randn(1, n_kv_heads, seq_len, 12)
    k = torch.matmul(coeffs_k, basis_k)
    v = torch.matmul(coeffs_v, basis_v)

    # Zero-calibration SNR
    cache.write_loop_range(0, 0, k, v, start_pos=0)
    k_zero, v_zero = cache.reconstruct_loop_kv(0, 0)
    snr_k_zero = _snr_db(k, k_zero)
    snr_v_zero = _snr_db(v, v_zero)

    # Fit codebooks and verify SNR improves strictly.
    cache.fit_codebooks(0, k, v, n_iters=15)
    for lp in range(num_loops):
        cache.write_loop_range(0, lp, k, v, start_pos=0)
    k_fit, v_fit = cache.reconstruct_loop_kv(0, 0)
    snr_k_fit = _snr_db(k, k_fit)
    snr_v_fit = _snr_db(v, v_fit)
    assert snr_k_fit > snr_k_zero
    assert snr_v_fit > snr_v_zero

    # Attention output is finite and matches FP32 SDPA with positive SNR.
    q = torch.randn(1, n_kv_heads, seq_len, head_dim)
    scaling = 1.0 / math.sqrt(head_dim)
    out_vq = cache.attend_loop_range(0, 0, q, start_pos=0, scaling=scaling)
    assert torch.isfinite(out_vq).all()
    assert out_vq.shape == q.shape
    out_ref = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scaling)
    assert _snr_db(out_ref, out_vq) > 0.0

    # Memory reduction >= 90% vs FP16.
    stats = cache.memory_stats()
    assert stats["index_bpe"] == pytest.approx(expected_bpe)
    assert stats["memory_reduction_pct"] >= 90.0
    assert stats["compression_ratio"] >= 10.0

    # Crop and reset work cleanly.
    cache.crop(12)
    assert cache.seq_len == 12
    cache.reset()
    assert cache.seq_len == 0


def test_loopvq_loop_residual_mode_and_residualquant_coexistence() -> None:
    torch.manual_seed(77)
    n_kv_heads = 4
    head_dim = 64
    seq_len = 16

    k0 = torch.randn(1, n_kv_heads, seq_len, head_dim)
    v0 = torch.randn(1, n_kv_heads, seq_len, head_dim)
    k1 = 0.92 * k0 + 0.1 * torch.randn_like(k0)
    v1 = 0.92 * v0 + 0.1 * torch.randn_like(v0)

    vq_res = LoopVQLoopKVCache(
        num_layers=1,
        num_loops=2,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        max_seq_len=32,
        subvec_dim=16,
        codebook_bits=8,
        use_loop_residual=True,
        ref_loop_idx=0,
        device="cpu",
        dtype=torch.float32,
    )
    vq_res.fit_codebooks(0, torch.cat([k0, k1 - 0.92 * k0], dim=2), torch.cat([v0, v1 - 0.92 * v0], dim=2))
    vq_res.write_loop_range(0, 0, k0, v0, start_pos=0)
    vq_res.write_loop_range(0, 1, k1, v1, start_pos=0)
    k1_hat, v1_hat = vq_res.reconstruct_loop_kv(0, 1)
    assert torch.isfinite(k1_hat).all()
    assert torch.isfinite(v1_hat).all()
    assert _snr_db(k1, k1_hat) > 0.0

    # Verify ResidualQuantLoopKVCache (Gen-1 Delta Guard item 4) coexists cleanly.
    rq = ResidualQuantLoopKVCache(
        num_layers=1,
        num_loops=2,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        max_seq_len=32,
        device="cpu",
        dtype=torch.float32,
    )
    rq.write_loop_range(0, 0, k0, v0, start_pos=0)
    rq.write_loop_range(0, 1, k1, v1, start_pos=0)
    rq_k1, rq_v1 = rq.reconstruct_loop_kv(0, 1)
    assert _snr_db(k1, rq_k1) > 10.0
    assert _snr_db(v1, rq_v1) > 10.0


def test_loopvq_encode_decode_direct_ops_parity() -> None:
    torch.manual_seed(55)
    for bits, subvec_dim in ((8, 16), (4, 8)):
        cb = loopvq_init_codebook(1 << bits, subvec_dim, seed=99)
        x = torch.randn(2, 4, 64)
        c1, s1 = loopvq_encode_torch(x, cb, codebook_bits=bits)
        c2, s2 = inkling_loopvq_encode(x, cb, codebook_bits=bits)
        c3, s3 = inkling_loopvq_encode_ref(x, cb, codebook_bits=bits)
        assert torch.equal(c1, c2)
        assert torch.equal(c1, c3)
        assert torch.equal(s1, s2)
        assert torch.equal(s1, s3)

        d1 = loopvq_decode_torch(c1, s1, cb, codebook_bits=bits)
        d2 = inkling_loopvq_decode(c1, s1, cb, codebook_bits=bits)
        d3 = inkling_loopvq_decode_ref(c1, s1, cb, codebook_bits=bits)
        assert torch.equal(d1, d2)
        assert torch.equal(d1, d3)


def test_parse_kv_mode_loopvq_and_fused_runner() -> None:
    assert _parse_kv_mode("bf16") == 0
    assert _parse_kv_mode("fp8") == 1
    assert _parse_kv_mode("r4kv") == 2
    assert _parse_kv_mode("r4k_r2v") == KV_MODE_R4K_R2V == 3
    assert _parse_kv_mode("loopvq") == KV_MODE_LOOPVQ == 4
    assert _parse_kv_mode("loopvq_025") == KV_MODE_LOOPVQ == 4
    assert _parse_kv_mode("loopvq_050") == KV_MODE_LOOPVQ == 4

    # Verify Inkling2FusedRunner runs end-to-end with global_kv_mode="loopvq".
    model, _ = _build_mini_exact_model(seed=31, head_dim=16)
    runner = Inkling2FusedRunner(
        model,
        max_seq_len=32,
        global_kv_mode="loopvq",
        sliding_kv_mode="bf16",
        loop_vq_subvec_dim=8,
        loop_vq_codebook_bits=4,
        dtype=torch.float32,
        use_cuda_graph=False,
    )
    tokens = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    logits = runner.prefill(tokens)
    assert logits.shape == (1, model.cfg.unpadded_vocab_size)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize(
    "subvec_dim,codebook_bits",
    [
        (16, 4),
        (8, 4),
        (16, 8),
        (32, 8),
    ],
)
@pytest.mark.parametrize("use_loop_residual", [False, True])
def test_loopvq_crop_zero_reconstruct_empty(
    subvec_dim: int,
    codebook_bits: int,
    use_loop_residual: bool,
) -> None:
    torch.manual_seed(202 + subvec_dim + codebook_bits)
    n_kv_heads = 2
    head_dim = 64
    cache = LoopVQLoopKVCache(
        num_layers=1,
        num_loops=2,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        max_seq_len=16,
        subvec_dim=subvec_dim,
        codebook_bits=codebook_bits,
        use_loop_residual=use_loop_residual,
        ref_loop_idx=0,
        device="cpu",
        dtype=torch.float32,
    )
    k = torch.randn(1, n_kv_heads, 4, head_dim)
    v = torch.randn(1, n_kv_heads, 4, head_dim)
    cache.write_loop_range(0, 0, k, v, start_pos=0)
    cache.write_loop_range(0, 1, k, v, start_pos=0)
    assert cache.seq_len == 4

    cache.crop(0)
    assert cache.seq_len == 0
    for lp in (0, 1):
        kr, vr = cache.reconstruct_loop_kv(0, lp)
        assert kr.shape == (1, n_kv_heads, 0, head_dim)
        assert vr.shape == (1, n_kv_heads, 0, head_dim)
        assert torch.isfinite(kr).all()
        assert torch.isfinite(vr).all()


@pytest.mark.parametrize(
    "subvec_dim,codebook_bits",
    [
        (16, 4),
        (8, 4),
        (16, 8),
    ],
)
@pytest.mark.parametrize("use_loop_residual", [False, True])
def test_loopvq_huge_magnitude_vectors_remain_finite(
    subvec_dim: int,
    codebook_bits: int,
    use_loop_residual: bool,
) -> None:
    torch.manual_seed(303 + subvec_dim + codebook_bits)
    n_kv_heads = 2
    head_dim = 64
    cache = LoopVQLoopKVCache(
        num_layers=1,
        num_loops=2,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        max_seq_len=16,
        subvec_dim=subvec_dim,
        codebook_bits=codebook_bits,
        use_loop_residual=use_loop_residual,
        ref_loop_idx=0,
        device="cpu",
        dtype=torch.float32,
    )
    for mag in (1e5, 1e6, 1e20):
        k0 = torch.randn(1, n_kv_heads, 2, head_dim) * mag
        v0 = torch.randn(1, n_kv_heads, 2, head_dim) * mag
        k1 = torch.randn(1, n_kv_heads, 2, head_dim) * mag
        v1 = torch.randn(1, n_kv_heads, 2, head_dim) * mag
        cache.reset()
        cache.write_loop_range(0, 0, k0, v0, start_pos=0)
        cache.write_loop_range(0, 1, k1, v1, start_pos=0)
        for lp in (0, 1):
            kr, vr = cache.reconstruct_loop_kv(0, lp)
            assert kr.shape == (1, n_kv_heads, 2, head_dim)
            assert vr.shape == (1, n_kv_heads, 2, head_dim)
            assert torch.isfinite(kr).all()
            assert torch.isfinite(vr).all()


# ---------------------------------------------------------------------------
# 4. CUDA Source Contracts & Repo Hygiene
# ---------------------------------------------------------------------------


def _check_balanced_delimiters(text: str) -> None:
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    i = 0
    n = len(text)
    in_line_comment = False
    in_block_comment = False
    in_str: str | None = None
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_str is not None:
            if ch == "\\":
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch in ('"', "'"):
            in_str = ch
            i += 1
            continue
        if ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            assert stack and stack[-1] == pairs[ch], f"Unmatched {ch} at offset {i}"
            stack.pop()
        i += 1
    assert not stack, f"Unclosed delimiters: {stack[-5:]}"


def test_inkling_cuda_u22_source_contracts() -> None:
    cuh = (REPO_ROOT / "mate/csrc/mate_inkling_engine.cuh").read_text(encoding="ascii")
    cu = (REPO_ROOT / "mate/csrc/mate_inkling_engine.cu").read_text(encoding="ascii")

    _check_balanced_delimiters(cuh)
    _check_balanced_delimiters(cu)

    for sym in (
        "KV_MODE_LOOPVQ = 4",
        "mate_cuda_inkling_loopquant_svh_clip",
        "mate_cuda_inkling_loopvq_encode",
        "mate_cuda_inkling_loopvq_decode",
    ):
        assert sym in cuh, f"Missing {sym} in mate_inkling_engine.cuh"

    for sym in (
        "inkling_loopquant_svh_clip_kernel",
        "inkling_loopvq_encode_kernel",
        "inkling_loopvq_decode_kernel",
        "mate_cuda_inkling_loopquant_svh_clip",
        "mate_cuda_inkling_loopvq_encode",
        "mate_cuda_inkling_loopvq_decode",
        "ink_pdl_wait_dependents()",
        "ink_pdl_trigger_launch_completion()",
        "65504.0f",
        "!isfinite(norm_sq)",
        '"mate_cuda_inkling_loopquant_svh_clip"',
        '"mate_cuda_inkling_loopvq_encode"',
        '"mate_cuda_inkling_loopvq_decode"',
    ):
        assert sym in cu, f"Missing {sym} in mate_inkling_engine.cu"

    # Optional U22 ops must NOT be added to _INKLING_OP_NAMES (preserve pre-built .so compat).
    assert "mate_cuda_inkling_loopquant_svh_clip" not in _INKLING_OP_NAMES
    assert "mate_cuda_inkling_loopvq_encode" not in _INKLING_OP_NAMES
    assert "mate_cuda_inkling_loopvq_decode" not in _INKLING_OP_NAMES


def test_u22_repo_hygiene() -> None:
    owned_files = [
        "mate/static_kv.py",
        "mate/inkling2_exact.py",
        "mate/csrc/mate_inkling_engine.cuh",
        "mate/csrc/mate_inkling_engine.cu",
        "mate/cuda_ext/_ops_inkling.py",
        "tests/test_v2_sprint4_loopquant.py",
    ]
    forbidden = "p" + "reset"
    for rel in owned_files:
        raw = (REPO_ROOT / rel).read_bytes()
        non_ascii = [i for i, b in enumerate(raw) if b >= 128]
        assert not non_ascii, f"Non-ASCII byte in {rel} at offset {non_ascii[0]}"

    # Ensure zero occurrences of the forbidden token in the new test file and U22 CUDA/Python additions.
    for rel in (
        "tests/test_v2_sprint4_loopquant.py",
        "mate/csrc/mate_inkling_engine.cuh",
        "mate/cuda_ext/_ops_inkling.py",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="ascii")
        assert forbidden not in text.lower(), f"Forbidden token found in {rel}"
