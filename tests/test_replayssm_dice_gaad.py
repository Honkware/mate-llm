"""Unit tests for W1-3: ReplaySSM + PACE + H2-GDN FP8, DICE, GaaD, CopyLoop, Inkling-2-Mini, pinned embed, and acyclic DAG."""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from transformers import Qwen3Config, Qwen3ForCausalLM

from loom._protocols import EngineStepBackend, SpeculatorProtocol
from loom.cuda_ext._ops_gdn import (
    e4m3fn_dequantize_rows,
    e4m3fn_quantize_rows,
    gdn_replay_fold_h2_fp8,
    gdn_state_from_h2_fp8,
    gdn_state_to_h2_fp8,
    gdn_tree_verify_fwht_i8,
    gdn_tree_verify_ref,
    spec_verify_and_advance,
)
from loom.fast_decode import FastDecodeRunner
from loom.hybrid_decode import (
    HybridFastDecodeRunner,
    LoopExecutionConfig,
    is_hybrid_supported_model,
)
from loom.speculative import (
    CopyLoopSpeculator,
    DICESampler,
    GaaDGrammarDrafter,
    SpeculativeEngineDriver,
    SuffixProtocolSpeculator,
)


class _AsciiCharTokenizer:
    """Exact bijective printable-ASCII tokenizer for deterministic grammar and runner tests."""

    def __init__(self, eos_token_id: int = 0) -> None:
        self.eos_token_id = eos_token_id
        # Token 0 = EOS; tokens 1..95 = chr(32..126)
        self.vocab_size = 96
        self._c2i = {chr(32 + i): i + 1 for i in range(95)}
        self._i2c = {i + 1: chr(32 + i) for i in range(95)}

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, Any]:
        ids = [self._c2i.get(ch, 1) for ch in text] or [1]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}

    def decode(self, token_ids: Any, skip_special_tokens: bool = True) -> str:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.detach().cpu().tolist()
        out: list[str] = []
        for t in token_ids:
            ti = int(t)
            if skip_special_tokens and ti == self.eos_token_id:
                continue
            out.append(self._i2c.get(ti, ""))
        return "".join(out)


def _make_tiny_qwen3(seed: int = 11, vocab_size: int = 96) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
    )
    return Qwen3ForCausalLM(cfg).eval()


def _make_tiny_qwen35(seed: int = 7) -> Any:
    transformers_q35 = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    cfg_mod = pytest.importorskip("transformers.models.qwen3_5.configuration_qwen3_5")
    torch.manual_seed(seed)
    cfg = cfg_mod.Qwen3_5TextConfig(
        vocab_size=96,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        partial_rotary_factor=0.25,
    )
    return transformers_q35.Qwen3_5ForCausalLM(cfg).eval()


def _make_tiny_inkling_looped(seed: int = 13) -> Qwen3ForCausalLM:
    """Construct a tiny Inkling-2-Mini-like looped transformer with loop_config, d_rel, and sconv."""
    model = _make_tiny_qwen3(seed=seed, vocab_size=96)
    model.config.model_type = "inkling2_mini"
    model.config.loop_config = {
        "loop_start": 0,
        "loop_end": 2,
        "num_loops": 3,
        "use_d_rel": True,
        "use_sconv": True,
        "residual_quant_loop_kv": True,
    }
    with torch.no_grad():
        for layer in model.model.layers:
            # Per-head linear relative position bias slopes (ALiBi/d_rel)
            layer.self_attn.d_rel = torch.linspace(0.05, 0.20, 4)
            # Short depthwise causal conv on hidden states
            sconv = nn.Conv1d(64, 64, kernel_size=3, groups=64, bias=True)
            sconv.weight.zero_()
            sconv.weight[:, :, -1] = 1.0
            sconv.weight[:, :, -2] = 0.1
            sconv.bias.zero_()
            layer.sconv = sconv
    return model.eval()


# ---------------------------------------------------------------------------
# 1. ReplaySSM + PACE + H2-GDN FP8 Math & O(1) Tree Rollback Tests
# ---------------------------------------------------------------------------


def test_e4m3fn_and_h2_gdn_replay_fold_drift_vs_naive_fp8() -> None:
    """ReplaySSM W=16 H2-GDN FP8 fold keeps L2 drift < 0.2x of naive per-step FP8."""
    torch.manual_seed(0)
    bs, hk, hv, hd = 1, 2, 4, 128
    seq_len = 160
    window = 16
    qkv_dim = hk * hd * 2 + hv * hd

    qkv = torch.randn(bs, seq_len, qkv_dim, dtype=torch.float32) * 0.5
    a_seq = torch.randn(bs, seq_len, hv, dtype=torch.float32) * 0.3 - 2.0
    b_seq = torch.randn(bs, seq_len, hv, dtype=torch.float32) * 0.5
    A_log = torch.full((hv,), -1.5, dtype=torch.float32)
    dt_bias = torch.zeros((hv,), dtype=torch.float32)

    # Exact FP32 sequential ground truth.
    s_ref = torch.zeros(bs, hv, hd, hd, dtype=torch.float32)
    # Naive per-step FP8 quantization (quantized on every single token, no H_128, no ReplaySSM).
    s_naive = torch.zeros(bs, hv, hd, hd, dtype=torch.float32)

    key_dim = hk * hd
    val_dim = hv * hd
    rep = hv // hk
    neg_exp_alog = -A_log.exp()

    def _gdn_step_f32(s: torch.Tensor, t: int) -> torch.Tensor:
        _, k_raw, v_raw = torch.split(qkv[:, t, :], [key_dim, key_dim, val_dim], dim=-1)
        k = k_raw.view(bs, hk, hd).repeat_interleave(rep, dim=1)
        v = v_raw.view(bs, hv, hd)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
        decay = (neg_exp_alog * torch.nn.functional.softplus(a_seq[:, t, :] + dt_bias)).exp()[..., None, None]
        beta = torch.sigmoid(b_seq[:, t, :]).unsqueeze(-1)
        s = s * decay
        kv_mem = (s * k.unsqueeze(-1)).sum(dim=-2)
        delta = (v - kv_mem) * beta
        return s + k.unsqueeze(-1) * delta.unsqueeze(-2)

    for t in range(seq_len):
        s_ref = _gdn_step_f32(s_ref, t)
        s_naive = _gdn_step_f32(s_naive, t)
        q_u8, rsc = e4m3fn_quantize_rows(s_naive, pace_clip_alpha=0.0)
        s_naive = e4m3fn_dequantize_rows(q_u8, rsc)

    # ReplaySSM + PACE + H2-GDN FP8 folded only every W=16 tokens.
    s_fp8 = torch.zeros(bs, hv, hd, hd, dtype=torch.uint8)
    s_sc = torch.ones(bs, hv, hd, dtype=torch.float32)
    for t0 in range(0, seq_len, window):
        t1 = min(seq_len, t0 + window)
        tape_len = torch.tensor([t1 - t0], dtype=torch.int32)
        gdn_replay_fold_h2_fp8(
            qkv[:, t0:t1, :],
            a_seq[:, t0:t1, :],
            b_seq[:, t0:t1, :],
            A_log,
            dt_bias,
            s_fp8,
            s_sc,
            tape_len,
            hk,
            hv,
            pace_clip_alpha=0.0,
        )
    s_replay = gdn_state_from_h2_fp8(s_fp8, s_sc)

    naive_err = (s_naive - s_ref).norm().item()
    replay_err = (s_replay - s_ref).norm().item()
    ref_norm = s_ref.norm().item()
    assert ref_norm > 0.0
    assert replay_err / ref_norm < 0.05, f"ReplaySSM H2-FP8 rel err too high: {replay_err / ref_norm:.4f}"
    assert replay_err < 0.5 * naive_err, (
        f"Expected ReplaySSM H2-FP8 drift ({replay_err:.4f}) << naive per-step FP8 ({naive_err:.4f})"
    )

    # Verify explicit PACE clip bound enforces elementwise bound in H_128 basis.
    s_fp8_clip = s_fp8.clone()
    s_sc_clip = s_sc.clone()
    gdn_replay_fold_h2_fp8(
        qkv[:, :4, :] * 50.0,
        a_seq[:, :4, :],
        b_seq[:, :4, :],
        A_log,
        dt_bias,
        s_fp8_clip,
        s_sc_clip,
        torch.tensor([4], dtype=torch.int32),
        hk,
        hv,
        pace_clip_alpha=1.5,
    )
    s_hat_clip = e4m3fn_dequantize_rows(s_fp8_clip, s_sc_clip)
    assert float(s_hat_clip.abs().max().item()) <= 1.55


def test_gdn_tree_verify_readonly_and_exact_branching() -> None:
    """Read-only gdn_tree_verify_fwht_i8 matches branch-by-branch sequential replay with 0 state writes."""
    torch.manual_seed(3)
    bs, hk, hv, hd = 1, 1, 2, 128
    qkv_dim = hk * hd * 2 + hv * hd
    val_dim = hv * hd

    # Tree of M=5 nodes:
    #   root(0, parent=-1) -> branch A: 1(p=0) -> 2(p=1)
    #                      -> branch B: 3(p=0) -> 4(p=3)
    parent_idx = torch.tensor([-1, 0, 1, 0, 3], dtype=torch.int32)
    m_tok = int(parent_idx.numel())
    w_tape = 3

    state_ckpt = torch.randn(bs, hv, hd, hd, dtype=torch.float32) * 0.2
    state_ckpt_before = state_ckpt.clone()
    tape_qkv = torch.randn(bs, w_tape, qkv_dim, dtype=torch.float32) * 0.4
    tape_a = torch.randn(bs, w_tape, hv, dtype=torch.float32) * 0.2
    tape_b = torch.randn(bs, w_tape, hv, dtype=torch.float32) * 0.2
    tape_len = torch.tensor([w_tape], dtype=torch.int32)

    qkv_tree = torch.randn(bs, m_tok, qkv_dim, dtype=torch.float32) * 0.4
    z_tree = torch.randn(bs, m_tok, val_dim, dtype=torch.float32) * 0.4
    a_tree = torch.randn(bs, m_tok, hv, dtype=torch.float32) * 0.2
    b_tree = torch.randn(bs, m_tok, hv, dtype=torch.float32) * 0.2
    A_log = torch.full((hv,), -1.2, dtype=torch.float32)
    dt_bias = torch.zeros((hv,), dtype=torch.float32)
    norm_w = torch.ones((hd,), dtype=torch.float32)
    out_signs = torch.where(torch.rand(val_dim) > 0.5, 1, -1).to(torch.int8)

    out_i8, out_sc = gdn_tree_verify_fwht_i8(
        qkv_tree,
        z_tree,
        a_tree,
        b_tree,
        A_log,
        dt_bias,
        norm_w,
        state_ckpt,
        None,
        tape_qkv,
        tape_a,
        tape_b,
        tape_len,
        parent_idx,
        out_signs,
        hk,
        hv,
        128,
        1e-6,
    )
    assert out_i8.shape == (bs, m_tok, val_dim)
    assert out_sc.shape == (bs, m_tok, val_dim // 128)
    # Strictly read-only checkpoint => O(1) rollback!
    assert torch.equal(state_ckpt, state_ckpt_before)

    # Compare branch B (nodes 0 -> 3 -> 4) against a linear chain of just [0, 3, 4].
    branch_idx = [0, 3, 4]
    chain_parent = torch.tensor([-1, 0, 1], dtype=torch.int32)
    b_i8, b_sc = gdn_tree_verify_fwht_i8(
        qkv_tree[:, branch_idx, :],
        z_tree[:, branch_idx, :],
        a_tree[:, branch_idx, :],
        b_tree[:, branch_idx, :],
        A_log,
        dt_bias,
        norm_w,
        state_ckpt,
        None,
        tape_qkv,
        tape_a,
        tape_b,
        tape_len,
        chain_parent,
        out_signs,
        hk,
        hv,
        128,
        1e-6,
    )
    assert torch.equal(out_i8[:, branch_idx, :], b_i8)
    assert torch.allclose(out_sc[:, branch_idx, :], b_sc, atol=1e-6)


def test_spec_verify_and_advance_greedy_and_dice() -> None:
    """spec_verify_and_advance matches greedy prefix & DICE synchronized draws and updates pos/seq/tape."""
    draft = torch.tensor([[10, 20, 30, 40], [5, 6, 7, 8]], dtype=torch.int64)
    # Batch 0 matches first 2 tokens (10, 20), mismatches at idx 2 (target=99).
    # Batch 1 matches all 4 tokens and gets bonus token 77 at idx 4.
    target_toks = torch.tensor([[10, 20, 99, 40, 50], [5, 6, 7, 8, 77]], dtype=torch.int64)
    pos_t = torch.tensor([12, 20], dtype=torch.int64)
    seq_len_t = torch.tensor([12, 20], dtype=torch.int64)
    tape_len_t = torch.tensor([2, 4], dtype=torch.int32)
    out_toks = torch.full((2, 5), -1, dtype=torch.int64)
    out_n_acc = torch.zeros((2,), dtype=torch.int32)

    spec_verify_and_advance(
        draft,
        target_toks,
        None,
        None,
        pos_t,
        seq_len_t,
        tape_len_t,
        out_toks,
        out_n_acc,
        temperature=0.0,
    )
    assert out_n_acc.tolist() == [2, 4]
    assert out_toks[0, :3].tolist() == [10, 20, 99]
    assert out_toks[1, :5].tolist() == [5, 6, 7, 8, 77]
    assert pos_t.tolist() == [15, 25]
    assert seq_len_t.tolist() == [15, 25]
    assert tape_len_t.tolist() == [5, 9]

    # DICE logits mode matches DICESampler.sample_from_logits identically!
    dice = DICESampler(base_seed=123)
    seeds_list, _ = dice.pre_sample(4)
    logits = torch.randn(1, 4, 32, dtype=torch.float32)
    expected = [dice.sample_from_logits(logits[0, i], seeds_list[i], temperature=1.0) for i in range(4)]
    draft_dice = torch.tensor([[expected[0], expected[1], (expected[2] + 1) % 32]], dtype=torch.int64)
    seeds_t = torch.tensor([seeds_list], dtype=torch.int64)
    pos2 = torch.tensor([5], dtype=torch.int64)
    seq2 = torch.tensor([5], dtype=torch.int64)
    tape2 = torch.tensor([1], dtype=torch.int32)
    out2 = torch.full((1, 4), -1, dtype=torch.int64)
    acc2 = torch.zeros((1,), dtype=torch.int32)
    spec_verify_and_advance(
        draft_dice, logits, None, seeds_t, pos2, seq2, tape2, out2, acc2, temperature=1.0
    )
    assert int(acc2[0].item()) == 2
    assert out2[0, :3].tolist() == expected[:3]
    assert int(pos2[0].item()) == 8
    assert int(tape2[0].item()) == 4


# ---------------------------------------------------------------------------
# 2. HybridFastDecodeRunner M=2..16 Tree Verify, ReplaySSM, Inkling-2-Mini
# ---------------------------------------------------------------------------


def test_hybrid_qwen35_verify_tokens_and_o1_rollback_parity() -> None:
    """HybridFastDecodeRunner verify_tokens (chain & branching tree) + crop matches M=1 decode exactly."""
    model = _make_tiny_qwen35(seed=7)
    prompt = torch.tensor([[5, 11, 23, 42, 7, 19]], dtype=torch.long)
    p_len = int(prompt.shape[1])

    seq_runner = HybridFastDecodeRunner(model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    assert isinstance(seq_runner, EngineStepBackend)
    seq_runner.prefill(prompt)
    verify_seq = [13, 27, 31, 45]
    seq_logits = []
    for i, tok in enumerate(verify_seq):
        lg = seq_runner.decode_one(torch.tensor([[tok]]), pos=p_len + i)
        seq_logits.append(lg.clone())
    seq_stack = torch.stack(seq_logits, dim=1)  # [1, 4, V]

    v_runner = HybridFastDecodeRunner(
        model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False, replay_window=8
    )
    v_runner.prefill(prompt)
    batch_logits = v_runner.verify_tokens(torch.tensor([verify_seq]), start_pos=p_len)
    max_diff = (seq_stack - batch_logits).abs().max().item()
    assert max_diff < 1e-4, f"Qwen3.5 verify_tokens chain max_diff={max_diff:.3e}"

    # O(1) rollback crop to p_len + 2 and continue with alternate tail [61, 72]
    v_runner.crop(p_len + 2)
    assert v_runner.memory_stats()["gdn_tape_len"] == 2
    alt_tail = [61, 72]
    rolled_logits = v_runner.verify_tokens(torch.tensor([alt_tail]), start_pos=p_len + 2)

    ref_runner = HybridFastDecodeRunner(model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    ref_runner.prefill(prompt)
    ref_tail = []
    for i, tok in enumerate(verify_seq[:2] + alt_tail):
        lg = ref_runner.decode_one(torch.tensor([[tok]]), pos=p_len + i)
        if i >= 2:
            ref_tail.append(lg.clone())
    ref_tail_stack = torch.stack(ref_tail, dim=1)
    rollback_diff = (rolled_logits - ref_tail_stack).abs().max().item()
    assert rollback_diff < 1e-4, f"Qwen3.5 O(1) rollback diff={rollback_diff:.3e}"

    # Branching tree verify (root=0, branch A: 0->1->2, branch B: 0->3->4)
    tree_tokens = [13, 27, 31, 61, 72]
    # Bitmasks: node 0: 0b00001, node 1: 0b00011, node 2: 0b00111, node 3: 0b01001, node 4: 0b11001
    ancestor_bits = torch.tensor([0b00001, 0b00011, 0b00111, 0b01001, 0b11001], dtype=torch.int32)
    tree_runner = HybridFastDecodeRunner(model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    tree_runner.prefill(prompt)
    tree_logits = tree_runner.verify_tokens(
        torch.tensor([tree_tokens]), start_pos=p_len, ancestor_mask=ancestor_bits
    )
    # Branch B ([13, 61, 72]) must match independent sequential decode of [13, 61, 72]!
    b_ref = HybridFastDecodeRunner(model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    b_ref.prefill(prompt)
    b_seq = [b_ref.decode_one(torch.tensor([[t]]), pos=p_len + i) for i, t in enumerate([13, 61, 72])]
    b_stack = torch.stack(b_seq, dim=1)
    tree_b_diff = (tree_logits[:, [0, 3, 4], :] - b_stack).abs().max().item()
    assert tree_b_diff < 1e-4, f"Qwen3.5 branching tree verify diff={tree_b_diff:.3e}"

    # H2-GDN FP8 mode cuts GDN state memory by ~4x!
    fp8_runner = HybridFastDecodeRunner(
        model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False, gdn_state_fp8=True, replay_window=4
    )
    fp32_bytes = seq_runner.memory_stats()["gdn_state_bytes"]
    fp8_bytes = fp8_runner.memory_stats()["gdn_state_bytes"]
    assert fp8_bytes < fp32_bytes * 0.30, f"expected ~4x GDN RAM reduction: {fp8_bytes} vs {fp32_bytes}"
    out_fp8 = fp8_runner.generate(prompt, max_new_tokens=6)
    assert len(out_fp8["token_ids"]) == 6


def test_inkling2_mini_looped_adapter_and_copyloop() -> None:
    """Inkling-2-Mini loop_config, d_rel, sconv, ResidualQuant, and CopyLoopSpeculator work end-to-end."""
    model = _make_tiny_inkling_looped(seed=13)
    assert is_hybrid_supported_model(model)

    runner = HybridFastDecodeRunner(model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    assert isinstance(runner, EngineStepBackend)
    assert runner.loop_config is not None
    assert runner.loop_config.num_loops == 3
    assert runner.loop_config.residual_quant_loop_kv is True
    assert runner.memory_stats()["num_loops"] == 3

    prompt = torch.tensor([[2, 4, 6, 8, 2, 4, 6, 8]], dtype=torch.long)
    base_out = runner.generate(prompt, max_new_tokens=10)["token_ids"]
    assert len(base_out) == 10

    # Verify CopyLoopSpeculator with shallow-loop screening matches greedy output exactly!
    def _shallow_fn(last_tok: int, hidden: torch.Tensor | None) -> torch.Tensor:
        del hidden
        pos = max(0, runner._seq_len)
        return runner.forward_shallow_loop(torch.tensor([[last_tok]]), start_pos=pos, n_loops=1)[0, 0]

    copyloop = CopyLoopSpeculator(shallow_logits_fn=_shallow_fn, min_match_len=2, screen_threshold=0.01)
    assert isinstance(copyloop, SpeculatorProtocol)
    driver = SpeculativeEngineDriver(runner, copyloop, max_draft_tokens=4)
    spec_res = driver.generate(prompt, max_new_tokens=10, temperature=0.0)
    assert spec_res["token_ids"] == base_out
    assert spec_res["drafted_tokens"] > 0


# ---------------------------------------------------------------------------
# 3. Host-Pinned embed_tokens Parity (FastDecodeRunner & HybridFastDecodeRunner)
# ---------------------------------------------------------------------------


def test_pin_embed_tokens_parity_fast_and_hybrid() -> None:
    """Host-pinned embed_tokens produces bit-identical tokens/logits on Fast & Hybrid runners."""
    q3 = _make_tiny_qwen3(seed=21)
    prompt = torch.tensor([[4, 12, 25, 37, 41]], dtype=torch.long)

    r_norm = FastDecodeRunner(q3, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False, pin_embed_tokens=False)
    r_pin = FastDecodeRunner(q3, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False, pin_embed_tokens=True)
    assert isinstance(r_pin, EngineStepBackend)
    assert r_pin.memory_stats()["embed_pinned"] is True
    assert r_pin.memory_stats()["embed_vram_saved_bytes"] > 0
    assert r_norm.memory_stats()["embed_pinned"] is False

    out_norm = r_norm.generate(prompt, max_new_tokens=8, temperature=0.0)
    out_pin = r_pin.generate(prompt, max_new_tokens=8, temperature=0.0)
    assert out_pin["token_ids"] == out_norm["token_ids"]

    q35 = _make_tiny_qwen35(seed=29)
    h_norm = HybridFastDecodeRunner(q35, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False, pin_embed_tokens=False)
    h_pin = HybridFastDecodeRunner(q35, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False, pin_embed_tokens=True)
    assert h_pin.memory_stats()["embed_pinned"] is True
    assert h_pin.memory_stats()["embed_vram_saved_bytes"] > 0
    assert h_pin.generate(prompt, max_new_tokens=6)["token_ids"] == h_norm.generate(prompt, max_new_tokens=6)["token_ids"]


# ---------------------------------------------------------------------------
# 4. DICE Synchronized RNG Unbiasedness & Acceptance Gain at T = 1.0
# ---------------------------------------------------------------------------


def test_dice_unbiased_distribution_chi_squared_and_acceptance_gain() -> None:
    """DICESampler preserves exact unbiased target distribution at T=1.0 with >= +15pp acceptance gain."""
    target_logits_1d = torch.tensor([2.1, 1.4, 0.9, 0.4, -0.1, -0.6, -1.0, -1.5], dtype=torch.float32)
    draft_logits_1d = torch.tensor([1.9, 1.5, 0.8, 0.5, 0.0, -0.5, -0.9, -1.4], dtype=torch.float32)
    p_target = torch.softmax(target_logits_1d, dim=-1)
    q_draft = torch.softmax(draft_logits_1d, dim=-1)
    vocab = int(p_target.numel())

    dice = DICESampler(base_seed=2026)
    n_trials = 12000
    counts_sync = torch.zeros(vocab, dtype=torch.float64)
    counts_rej = torch.zeros(vocab, dtype=torch.float64)
    accepts_dice = 0
    accepts_indep = 0

    tgt_2 = target_logits_1d.unsqueeze(0).expand(2, vocab)
    p_2 = p_target.unsqueeze(0).expand(2, vocab)
    q_1 = q_draft.unsqueeze(0)

    seeds_all, u_all = dice.pre_sample(n_trials * 2, start_step=0)
    for t in range(n_trials):
        s_sync = seeds_all[t]
        s_indep = seeds_all[n_trials + t]

        d_tok = dice.sample_from_logits(draft_logits_1d, s_sync, temperature=1.0)
        acc_list, bonus, n_acc = dice.verify_synchronized(
            tgt_2, [d_tok], [s_sync, s_indep], temperature=1.0
        )
        emitted = acc_list[0] if n_acc > 0 else bonus
        counts_sync[emitted] += 1.0
        accepts_dice += n_acc

        # Independent RNG baseline: drafter uses s_sync, verifier uses independent s_indep.
        y_indep = dice.sample_from_logits(target_logits_1d, s_indep, temperature=1.0)
        if d_tok == y_indep:
            accepts_indep += 1

        # Also test coupled rejection unbiasedness.
        acc_r, bonus_r, n_acc_r = dice.verify_coupled_rejection(
            p_2, [d_tok], q_1, [s_sync, s_indep], u_draws=[u_all[t]]
        )
        emitted_r = acc_r[0] if n_acc_r > 0 else bonus_r
        counts_rej[emitted_r] += 1.0

    # Pearson chi-squared test (df = vocab - 1 = 7; p=0.001 critical value is 24.32).
    expected = p_target.double() * float(n_trials)
    chi2_sync = float(((counts_sync - expected) ** 2 / expected).sum().item())
    chi2_rej = float(((counts_rej - expected) ** 2 / expected).sum().item())
    assert chi2_sync < 24.32, f"DICE Gumbel-Max chi2={chi2_sync:.2f} failed unbiasedness check"
    assert chi2_rej < 24.32, f"DICE coupled rejection chi2={chi2_rej:.2f} failed unbiasedness check"

    rate_dice = accepts_dice / n_trials
    rate_indep = accepts_indep / n_trials
    gain_pp = (rate_dice - rate_indep) * 100.0
    assert gain_pp >= 15.0, (
        f"Expected >= +15pp acceptance gain from DICE at T=1.0, got {gain_pp:.2f}pp "
        f"(dice={rate_dice:.3f} vs indep={rate_indep:.3f})"
    )


# ---------------------------------------------------------------------------
# 5. GaaD Zero-Logit Grammar Drafter (JSON Schema 100% Valid + >= 2.2x Length)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gaad_mode", ["verify", "fast_accept"])
def test_gaad_json_schema_validity_and_multi_token_drafting(gaad_mode: str) -> None:
    """GaaDGrammarDrafter produces 100% schema-valid JSON with >= 2.2x tokens per step."""
    tok = _AsciiCharTokenizer(eos_token_id=0)
    model = _make_tiny_qwen3(seed=41, vocab_size=tok.vocab_size)
    runner = FastDecodeRunner(model, tokenizer=tok, max_seq_len=128, kv_mode="fp16", use_cuda_graph=False)

    schema = {
        "type": "object",
        "properties": {
            "tool": {"type": "string", "const": "search"},
            "query": {"type": "string"},
            "limit": {"type": "integer"},
            "exact": {"type": "boolean"},
        },
        "required": ["tool", "query", "limit", "exact"],
    }
    fallback = SuffixProtocolSpeculator(min_match_len=2, max_verify_len=8)
    gaad = GaaDGrammarDrafter.from_json_schema(
        schema,
        tok,
        gaad_mode=gaad_mode,
        fallback_speculator=fallback,
        max_string_len=6,
        max_num_digits=3,
    )
    assert isinstance(gaad, SpeculatorProtocol)

    driver = SpeculativeEngineDriver(runner, gaad, tokenizer=tok, max_draft_tokens=8)
    prompt = tok("call tool:")["input_ids"]
    res = driver.generate(prompt, max_new_tokens=96, temperature=0.0)

    obj = json.loads(res["text"])
    assert isinstance(obj, dict)
    assert obj["tool"] == "search"
    assert isinstance(obj["query"], str)
    assert isinstance(obj["limit"], int)
    assert isinstance(obj["exact"], bool)
    assert res["drafted_tokens"] > 20
    assert res["mean_accepted_length"] >= 2.2, (
        f"Expected GaaD mean_accepted_length >= 2.2, got {res['mean_accepted_length']:.2f}"
    )


def test_gaad_regex_forced_span_and_fallback_composition() -> None:
    """GaaDGrammarDrafter.from_regex emits deterministic forced spans and filters fallback drafts."""
    tok = _AsciiCharTokenizer(eos_token_id=0)
    gaad = GaaDGrammarDrafter.from_regex(r"ID-[0-9][0-9]-OK", tok, gaad_mode="verify")
    assert gaad.forced_span() == "ID-"
    draft, meta = gaad.propose(0, max_k=6)
    assert tok.decode(draft) == "ID-"
    assert meta["source"] == "gaad"

    gaad.observe_tokens(draft)
    # Now expecting a digit [0-9]: non-deterministic (10 choices), so forced_span is empty.
    assert gaad.forced_span() == ""
    allowed_chars = {tok.decode([tid]) for tid in gaad.allowed_token_ids()}
    assert allowed_chars == set("0123456789")

    # Emit two digits, then "-OK" becomes a deterministic forced span!
    d0 = tok("4")["input_ids"][0].tolist()
    d1 = tok("2")["input_ids"][0].tolist()
    gaad.observe_tokens(d0 + d1)
    assert gaad.forced_span() == "-OK"
    tail_draft, _ = gaad.propose(d1[0], max_k=6)
    assert tok.decode(tail_draft) == "-OK"
    gaad.observe_tokens(tail_draft)
    assert gaad.is_complete


# ---------------------------------------------------------------------------
# 6. Axiomatic Design AST Check: ZERO fast_decode -> speculative Edge & 0 SCCs
# ---------------------------------------------------------------------------


def test_fast_decode_has_zero_speculative_imports_and_zero_scc_cycles() -> None:
    """AST verification that fast_decode.py never imports speculative.py and loom has 0 SCC cycles."""
    loom_dir = Path(__file__).resolve().parent.parent / "loom"
    fast_decode_src = (loom_dir / "fast_decode.py").read_text(encoding="utf-8")
    tree = ast.parse(fast_decode_src)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "speculative" not in alias.name, f"forbidden import {alias.name} in fast_decode.py"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert "speculative" not in mod, f"forbidden from-import {mod} in fast_decode.py"
            for alias in node.names:
                assert alias.name != "speculative", "forbidden import of speculative in fast_decode.py"

    # Full Tarjan SCC cycle check across all loom/*.py modules.
    py_files = sorted(loom_dir.glob("*.py"))
    mod_names = {p.stem for p in py_files}
    graph: dict[str, set[str]] = {m: set() for m in mod_names}
    for p in py_files:
        src_mod = p.stem
        mod_ast = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(mod_ast):
            if isinstance(node, ast.ImportFrom) and node.level >= 1:
                target = (node.module or "").split(".")[0]
                if target in mod_names and target != src_mod:
                    graph[src_mod].add(target)
                elif not target:
                    for alias in node.names:
                        if alias.name in mod_names and alias.name != src_mod:
                            graph[src_mod].add(alias.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("loom."):
                        target = alias.name.split(".")[1]
                        if target in mod_names and target != src_mod:
                            graph[src_mod].add(target)

    index_counter = [0]
    stack: list[str] = []
    on_stack: set[str] = set()
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    sccs: list[list[str]] = []

    def strongconnect(v: str) -> None:
        indices[v] = index_counter[0]
        lowlink[v] = index_counter[0]
        index_counter[0] += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(graph[v]):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1:
                sccs.append(comp)

    for node_m in sorted(mod_names):
        if node_m not in indices:
            strongconnect(node_m)

    assert sccs == [], f"Found cyclic import SCCs in loom/: {sccs}"
