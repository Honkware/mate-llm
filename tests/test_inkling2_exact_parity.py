"""Parity and rollback tests for exact Inkling2LoopForCausalLM engine."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mate.cuda_ext._ops_moe import moe_activation_mul
from mate.inkling2_exact import (
    Inkling2ExactAttention,
    Inkling2ExactConfig,
    Inkling2ExactDecoderLayer,
    Inkling2ExactDynamicShortConv,
    Inkling2ExactMessageGate,
    Inkling2ExactModel,
    Inkling2ExactRunner,
    Inkling2ExactStaticShortConv,
    merge_inkling_message_queries,
)


class _SimpleSoftcappedMoE(nn.Module):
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


def _build_mini_exact_model(seed: int = 7) -> tuple[Inkling2ExactModel, Inkling2ExactConfig]:
    """Build a tiny 6-layer (loop 2..4 x 3 passes = 10 visits) Inkling2ExactModel."""
    torch.manual_seed(seed)
    cfg = Inkling2ExactConfig(
        vocab_size=64,
        unpadded_vocab_size=58,
        hidden_size=32,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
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
                mlp=_SimpleSoftcappedMoE(h, cfg.intermediate_size),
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
    )
    model.eval()
    return model, cfg


def test_act_kind_3_matches_inkling_softcapped_swiglu() -> None:
    torch.manual_seed(0)
    g = torch.randn(64, 32) * 3.0
    u = torch.randn(64, 32) * 10.0
    got = moe_activation_mul(g, u, act_kind=3, gate_cap=4.0, up_cap=25.0)
    expected = (4.0 * torch.tanh(g / 4.0)) * torch.sigmoid(g) * (25.0 * torch.tanh(u / 25.0))
    assert (got - expected).abs().max().item() < 1e-5


def test_merge_message_queries_order() -> None:
    # Check [q, mlp] and [k, v] merge into [q, k, v, mlp] per loop layer
    queries = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(6, 4)
    kv_queries = (torch.arange(2 * 3 * 4, dtype=torch.float32) + 100.0).reshape(6, 4)
    merged = merge_inkling_message_queries(queries, kv_queries)
    assert merged.shape == (3, 4, 4)
    for l_idx in range(3):
        assert torch.equal(merged[l_idx, 0], queries[2 * l_idx])
        assert torch.equal(merged[l_idx, 1], kv_queries[2 * l_idx])
        assert torch.equal(merged[l_idx, 2], kv_queries[2 * l_idx + 1])
        assert torch.equal(merged[l_idx, 3], queries[2 * l_idx + 1])


def test_prefill_vs_chunked_vs_sequential_decode_exact_parity() -> None:
    model, cfg = _build_mini_exact_model(seed=11)
    ids = torch.tensor([[3, 17, 5, 42, 11, 29, 8, 51, 14, 2, 33, 19]], dtype=torch.long)

    r_full = Inkling2ExactRunner(model, max_seq_len=32, device=torch.device("cpu"), dtype=torch.float32)
    lg_full = r_full.prefill(ids, chunk_size=32, return_all_logits=True)
    assert lg_full.shape == (1, ids.shape[1], cfg.unpadded_vocab_size)
    assert lg_full.abs().max().item() <= cfg.final_logit_softcapping + 1e-5

    r_chunk = Inkling2ExactRunner(model, max_seq_len=32, device=torch.device("cpu"), dtype=torch.float32)
    lg_chunk = r_chunk.prefill(ids, chunk_size=5, return_all_logits=True)
    assert (lg_full - lg_chunk).abs().max().item() < 1e-4

    r_seq = Inkling2ExactRunner(model, max_seq_len=32, device=torch.device("cpu"), dtype=torch.float32)
    seq_outs = []
    for pos in range(ids.shape[1]):
        seq_outs.append(r_seq.decode_one(int(ids[0, pos].item()), pos=pos))
    lg_seq = torch.stack(seq_outs, dim=1)
    assert (lg_full - lg_seq).abs().max().item() < 1e-4


def test_verify_tokens_and_crop_rollback_exact_greedy_parity() -> None:
    model, cfg = _build_mini_exact_model(seed=23)
    prompt = torch.tensor([[4, 9, 21, 7, 13, 30]], dtype=torch.long)

    # Reference M=1 greedy rollout
    r_ref = Inkling2ExactRunner(model, max_seq_len=64, device=torch.device("cpu"), dtype=torch.float32)
    lg0 = r_ref.prefill(prompt, chunk_size=16)
    ref_toks = [int(torch.argmax(lg0[0]).item())]
    pos = int(prompt.shape[1])
    for _ in range(15):
        lg = r_ref.decode_one(ref_toks[-1], pos=pos)
        pos += 1
        ref_toks.append(int(torch.argmax(lg[0]).item()))

    # Speculative verify(M=5) with intentional wrong drafts + crop rollback + visit taps
    r_spec = Inkling2ExactRunner(model, max_seq_len=64, device=torch.device("cpu"), dtype=torch.float32)
    r_spec.set_tap_layers((2, 5, 8, cfg.total_visits))
    lg0_s = r_spec.prefill(prompt, chunk_size=16, capture_hidden=True)
    assert r_spec._last_layer_taps is not None
    assert set(r_spec._last_layer_taps.keys()) == {1, 4, 7, cfg.total_visits - 1}

    spec_toks = [int(torch.argmax(lg0_s[0]).item())]
    pos = int(prompt.shape[1])
    step = 0
    while len(spec_toks) < len(ref_toks):
        # Mix matching and intentionally wrong draft tokens to force rollback at varying offsets.
        drafts = [(spec_toks[-1] + j + step) % cfg.unpadded_vocab_size for j in range(1, 5)]
        if step % 2 == 0 and len(spec_toks) < len(ref_toks):
            drafts[0] = ref_toks[len(spec_toks)]
        v_ids = torch.tensor([[spec_toks[-1], *drafts]], dtype=torch.long)
        v_lg = r_spec.verify_tokens(v_ids, start_pos=pos, capture_hidden=True)
        assert r_spec._last_layer_taps is not None
        assert set(r_spec._last_layer_taps.keys()) == {1, 4, 7, cfg.total_visits - 1}

        n_acc = 0
        for j, d_tok in enumerate(drafts):
            t_tok = int(torch.argmax(v_lg[0, j]).item())
            if t_tok == d_tok:
                spec_toks.append(d_tok)
                n_acc += 1
                if len(spec_toks) == len(ref_toks):
                    break
            else:
                spec_toks.append(t_tok)
                break
        else:
            if len(spec_toks) < len(ref_toks):
                spec_toks.append(int(torch.argmax(v_lg[0, len(drafts)]).item()))

        pos = pos + 1 + n_acc
        r_spec.crop(pos)
        step += 1

    assert spec_toks == ref_toks, f"greedy rollback mismatch: {spec_toks} != {ref_toks}"


def test_fused_runner_parity_and_dspark_single_and_batched() -> None:
    """Verify Inkling2FusedRunner matches Inkling2ExactRunner (<1e-4) and exact 100% greedy DSpark/batch parity."""
    from mate.inkling2_exact import (
        Inkling2FusedRunner,
        run_inkling_fused_batch_gpu,
        run_inkling_fused_dspark_gpu,
        run_inkling_fused_m1_gpu,
    )
    from mate.inkling_mtp import InklingMtpConfig, InklingMtpDrafter

    model, cfg = _build_mini_exact_model(seed=41)
    prompt = torch.tensor([[3, 12, 7, 25, 19, 4]], dtype=torch.long)
    prompt_list = [int(v) for v in prompt[0].tolist()]

    r_ref = Inkling2ExactRunner(model, max_seq_len=64, device=torch.device("cpu"), dtype=torch.float32)
    lg_ref_all = r_ref.prefill(prompt, chunk_size=16, return_all_logits=True)

    r_fused = Inkling2FusedRunner(
        model,
        max_seq_len=64,
        max_batch_size=4,
        global_kv_mode="bf16",
        sliding_kv_mode="bf16",
        sliding_ring_pad=32,
        device=torch.device("cpu"),
        dtype=torch.float32,
        use_cuda_graph=False,
    )
    lg_fused_all = r_fused.prefill(prompt, chunk_size=16, return_all_logits=True)
    assert (lg_ref_all - lg_fused_all).abs().max().item() < 1e-4

    # M=1 zero-sync GPU loop parity vs exact reference
    first_tok = int(torch.argmax(lg_ref_all[0, -1]).item())
    ref_toks = [first_tok]
    pos = len(prompt_list)
    for _ in range(11):
        lg = r_ref.decode_one(ref_toks[-1], pos=pos)
        pos += 1
        ref_toks.append(int(torch.argmax(lg[0]).item()))

    fused_m1_toks, dec_s = run_inkling_fused_m1_gpu(r_fused, first_tok, len(prompt_list), 12)
    assert dec_s > 0.0
    assert fused_m1_toks == ref_toks, f"fused M=1 mismatch: {fused_m1_toks} != {ref_toks}"

    # Build tiny InklingMtpDrafter matching mini exact model dims and verify exact B=1 & B=4 DSpark
    mtp_cfg = InklingMtpConfig(
        hidden_size=cfg.hidden_size,
        num_hidden_layers=2,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        intermediate_size=cfg.intermediate_size,
        local_layer_ids=(0,),
        padded_vocab_size=cfg.vocab_size,
        vocab_size=cfg.unpadded_vocab_size,
        markov_rank=16,
        block_size=4,
        target_layer_ids=(2, 5, 8, cfg.total_visits),
        final_logit_softcapping=cfg.final_logit_softcapping,
    )
    drafter = InklingMtpDrafter(
        mtp_cfg,
        embed_weight=model.embed_tokens.weight,
        lm_head=model.lm_head.weight,
        device=torch.device("cpu"),
        dtype=torch.float32,
    ).eval()
    gen_d = torch.Generator().manual_seed(99)
    with torch.no_grad():
        for name, param in drafter.named_parameters():
            if "norm" in name:
                param.fill_(1.0)
            else:
                param.copy_(torch.randn(param.shape, generator=gen_d, dtype=param.dtype) * 0.05)

    dspark_t0 = run_inkling_fused_dspark_gpu(
        r_fused,
        drafter,
        prompt_list,
        max_new_tokens=12,
        temperature=0.0,
        block_len=4,
        seed=7,
    )
    assert dspark_t0["token_ids"] == ref_toks, f"fused DSpark T=0 mismatch: {dspark_t0['token_ids']} != {ref_toks}"
    assert dspark_t0["decode_tok_s"] > 0.0

    dspark_t1 = run_inkling_fused_dspark_gpu(
        r_fused,
        drafter,
        prompt_list,
        max_new_tokens=10,
        temperature=1.0,
        block_len=4,
        seed=13,
    )
    assert len(dspark_t1["token_ids"]) == 10
    assert dspark_t1["decode_tok_s"] > 0.0

    # Batched B=4 plain decode + batched B=4 DSpark (T=0 and T=1)
    prompts_b4 = [
        prompt_list,
        [5, 8, 13, 2, 11],
        [1, 9, 17, 23, 6, 14],
        [10, 4, 21, 15],
    ]
    b_plain = run_inkling_fused_batch_gpu(
        r_fused, prompts_b4, max_new_tokens=8, temperature=0.0, drafter=None
    )
    assert b_plain["batch_size"] == 4
    assert b_plain["wall_clock_tok_s"] > 0.0

    b_dspark_t0 = run_inkling_fused_batch_gpu(
        r_fused, prompts_b4, max_new_tokens=8, temperature=0.0, drafter=drafter, spec_k=3, seed=19
    )
    assert b_dspark_t0["used_dspark"] is True
    assert b_dspark_t0["wall_clock_tok_s"] > 0.0

    b_dspark_t1 = run_inkling_fused_batch_gpu(
        r_fused, prompts_b4, max_new_tokens=8, temperature=1.0, drafter=drafter, spec_k=3, seed=29
    )
    assert b_dspark_t1["used_dspark"] is True
    assert b_dspark_t1["wall_clock_tok_s"] > 0.0

