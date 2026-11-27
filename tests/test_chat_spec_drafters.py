"""Tests for mate.chat_drafters (HFDFlashDrafter, HFEagle3Drafter, SmallModelDrafter)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import safetensors.torch
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from mate.chat_drafters import (
    DFlashHFConfig,
    Eagle3HFConfig,
    HFDFlashDrafter,
    HFEagle3Drafter,
    SmallModelDrafter,
    _apply_rotary,
    _build_rope_tables,
    _sample_batch_tokens_and_dists,
    _sample_token_and_dist,
    build_target_layer_ids,
    default_eagle3_target_layer_ids,
    detect_draft_model_kind,
    load_chat_drafter,
    wrap_drafter_in_router,
)
from mate.fast_decode import FastDecodeRunner
from mate.linear import TrellisLinear
from mate.speculative import (
    AdaptiveMBudgetConfig,
    AdaptiveMBudgetController,
    UnifiedSpeculatorRouter,
    _DraftDistribution,
    lossless_verify_chain,
)
from mate.static_kv import StaticR4KVCache


def _make_tiny_qwen3(
    seed: int = 17,
    num_layers: int = 8,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 16,
    vocab_size: int = 128,
) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        max_position_embeddings=256,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.q_norm.weight.copy_(0.5 + torch.rand_like(layer.self_attn.q_norm.weight))
            layer.self_attn.k_norm.weight.copy_(0.5 + torch.rand_like(layer.self_attn.k_norm.weight))
    return model


def _randomize_norms(module: nn.Module, seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in module.named_parameters():
            if "norm" in name and name.endswith("weight"):
                param.copy_(0.6 + 0.8 * torch.rand(param.shape, generator=g, dtype=param.dtype))


def _ref_dflash_forward(
    drafter: HFDFlashDrafter,
    all_target_hidden: torch.Tensor,
    last_token: int,
    k_eff: int,
) -> torch.Tensor:
    """Uncached reference DFlash forward matching z-lab/Qwen3-8B-DFlash-b16."""
    cfg = drafter.config
    ctx_len = int(all_target_hidden.shape[1])
    b_sz = cfg.block_size
    total_len = ctx_len + b_sz

    target_ctx = drafter.hidden_norm(drafter.fc(all_target_hidden))
    block_ids = torch.tensor(
        [[int(last_token)] + [cfg.mask_token_id] * (b_sz - 1)],
        dtype=torch.long,
    )
    h = drafter.embed_tokens_module(block_ids)

    cos_all, sin_all = _build_rope_tables(
        head_dim=cfg.head_dim,
        max_seq_len=total_len,
        rope_theta=cfg.rope_theta,
        device=h.device,
    )
    cos_k = cos_all[:total_len].view(1, 1, total_len, cfg.head_dim).to(h.dtype)
    sin_k = sin_all[:total_len].view(1, 1, total_len, cfg.head_dim).to(h.dtype)
    cos_q = cos_k[:, :, ctx_len:, :]
    sin_q = sin_k[:, :, ctx_len:, :]

    gqa = cfg.num_attention_heads // cfg.num_key_value_heads
    scale = 1.0 / math.sqrt(float(cfg.head_dim))

    for layer in drafter.layers:
        residual = h
        h_norm = layer.input_layernorm(h)
        attn = layer.self_attn

        q = attn.q_proj(h_norm).view(1, b_sz, cfg.num_attention_heads, cfg.head_dim)
        if attn.q_norm is not None:
            q = attn.q_norm(q)
        q = _apply_rotary(q.transpose(1, 2), cos_q, sin_q)

        k_cat = torch.cat((attn.k_proj(target_ctx), attn.k_proj(h_norm)), dim=1)
        v_cat = torch.cat((attn.v_proj(target_ctx), attn.v_proj(h_norm)), dim=1)
        k_cat = k_cat.view(1, total_len, cfg.num_key_value_heads, cfg.head_dim)
        if attn.k_norm is not None:
            k_cat = attn.k_norm(k_cat)
        k_cat = _apply_rotary(k_cat.transpose(1, 2), cos_k, sin_k)
        v_cat = v_cat.view(1, total_len, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)

        k_exp = k_cat.repeat_interleave(gqa, dim=1)
        v_exp = v_cat.repeat_interleave(gqa, dim=1)
        scores = torch.matmul(q, k_exp.transpose(-2, -1)) * scale
        weights = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        out = torch.matmul(weights, v_exp)
        out = out.transpose(1, 2).reshape(1, b_sz, cfg.num_attention_heads * cfg.head_dim)
        h = residual + attn.o_proj(out)

        residual = h
        h = residual + layer.mlp(layer.post_attention_layernorm(h))

    h_out = drafter.norm(h)[:, 1 : 1 + k_eff, :]
    return drafter.lm_head_module(h_out)[0]


def _ref_eagle3_propose(
    drafter: HFEagle3Drafter,
    all_raw_features: torch.Tensor,
    all_aligned_tokens: list[int],
    k_steps: int,
) -> tuple[list[int], list[torch.Tensor]]:
    """Uncached reference EAGLE-3 rollout matching both norm_before_residual conventions."""
    cfg = drafter.config
    layer = drafter.layers[0]
    gqa = cfg.num_attention_heads // cfg.num_key_value_heads
    scale = 1.0 / math.sqrt(float(cfg.head_dim))

    h_seq = drafter.fc(all_raw_features)
    emb_seq = drafter._embed(all_aligned_tokens)
    seq_len = int(h_seq.shape[1])

    cos_tbl, sin_tbl = _build_rope_tables(
        head_dim=cfg.head_dim,
        max_seq_len=seq_len + k_steps + 2,
        rope_theta=cfg.rope_theta,
        device=h_seq.device,
    )

    def _run_step(emb: torch.Tensor, hid: torch.Tensor, k_hist: torch.Tensor | None, v_hist: torch.Tensor | None, start_p: int):
        s = int(emb.shape[1])
        if layer.norm_before_residual:
            h_norm = layer.hidden_norm(hid)
            res = h_norm
        else:
            res = hid
            h_norm = layer.hidden_norm(hid)
        e_norm = layer.input_layernorm(emb)
        cat = torch.cat((e_norm, h_norm), dim=-1)

        attn = layer.self_attn
        q = attn.q_proj(cat).view(1, s, cfg.num_attention_heads, cfg.head_dim).transpose(1, 2)
        k = attn.k_proj(cat).view(1, s, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
        v = attn.v_proj(cat).view(1, s, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)

        cos = cos_tbl[start_p : start_p + s].view(1, 1, s, cfg.head_dim).to(q.dtype)
        sin = sin_tbl[start_p : start_p + s].view(1, 1, s, cfg.head_dim).to(q.dtype)
        q = _apply_rotary(q, cos, sin)
        k = _apply_rotary(k, cos, sin)

        k_all = k if k_hist is None else torch.cat((k_hist, k), dim=2)
        v_all = v if v_hist is None else torch.cat((v_hist, v), dim=2)
        total = int(k_all.shape[2])

        k_exp = k_all.repeat_interleave(gqa, dim=1)
        v_exp = v_all.repeat_interleave(gqa, dim=1)
        scores = torch.matmul(q, k_exp.transpose(-2, -1)) * scale
        if s > 1:
            q_idx = torch.arange(start_p, start_p + s).unsqueeze(1)
            k_idx = torch.arange(total).unsqueeze(0)
            scores = scores.masked_fill((k_idx > q_idx).view(1, 1, s, total), float("-inf"))
        w = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        o = torch.matmul(w, v_exp).transpose(1, 2).reshape(1, s, cfg.num_attention_heads * cfg.head_dim)
        h_out = res + attn.o_proj(o)
        h_out = h_out + layer.mlp(layer.post_attention_layernorm(h_out))
        return h_out, k_all, v_all

    h_out, k_hist, v_hist = _run_step(emb_seq, h_seq, None, None, 0)
    cur_h = h_out[:, -1:, :]
    d2t_map = drafter.draft_to_target_ids(device=cur_h.device)

    tokens: list[int] = []
    logits_list: list[torch.Tensor] = []
    pos = seq_len
    for step in range(k_steps):
        logits = drafter.lm_head(drafter.norm(cur_h))[0, 0, :]
        logits_list.append(logits)
        d_id = int(torch.argmax(logits.float()).item())
        t_id = int(d2t_map[d_id].item())
        tokens.append(t_id)
        if step + 1 < k_steps:
            emb_nxt = drafter._embed([t_id])
            cur_h, k_hist, v_hist = _run_step(emb_nxt, cur_h, k_hist, v_hist, pos)
            pos += 1
    return tokens, logits_list


def test_build_target_layer_ids_and_eagle3_defaults() -> None:
    assert build_target_layer_ids(36, 5) == [1, 9, 17, 25, 33]
    assert build_target_layer_ids(36, 1) == [18]
    assert build_target_layer_ids(28, 4) == [1, 9, 17, 25]
    assert default_eagle3_target_layer_ids(36) == (1, 17, 32)
    assert default_eagle3_target_layer_ids(32) == (1, 15, 28)
    assert default_eagle3_target_layer_ids(8) == (1, 3, 4)
    assert default_eagle3_target_layer_ids(4) == (0, 2, 3)

    # DFlashHFConfig keeps z-lab 0-based target_layer_ids verbatim, but converts speculators 1-based aux IDs.
    base_df = {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 5,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
    }
    zlab_cfg = DFlashHFConfig.from_dict(
        {**base_df, "dflash_config": {"target_layer_ids": [1, 9, 17, 25, 33]}},
        num_target_layers=36,
    )
    assert zlab_cfg.target_layer_ids == (1, 9, 17, 25, 33)

    spec_df_cfg = DFlashHFConfig.from_dict(
        {**base_df, "aux_hidden_state_layer_ids": [2, 10, 18, 26, 34]},
        num_target_layers=36,
    )
    assert spec_df_cfg.target_layer_ids == (1, 9, 17, 25, 33)

    e3_aux_cfg = Eagle3HFConfig.from_dict(
        {
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "eagle_aux_hidden_state_layer_ids": [2, 18, 33],
        },
        num_target_layers=36,
    )
    assert e3_aux_cfg.target_layer_ids == (1, 17, 32)


def test_dflash_bit_accurate_against_explicit_reference() -> None:
    target_model = _make_tiny_qwen3(seed=21, num_layers=8, hidden_size=64, vocab_size=128)
    runner = FastDecodeRunner(target_model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)

    cfg = DFlashHFConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        block_size=6,
        mask_token_id=127,
        target_layer_ids=(1, 4, 6),
        vocab_size=128,
    )
    torch.manual_seed(31)
    drafter = HFDFlashDrafter(
        cfg,
        embed_tokens=runner._embed_tokens,
        lm_head=runner._lm_head,
        max_seq_len=64,
        device="cpu",
        dtype=torch.float32,
    ).eval()
    _randomize_norms(drafter, seed=32)

    # Shared target embeddings and lm_head must not be duplicated in state_dict.
    sd_keys = set(drafter.state_dict().keys())
    assert not any("embed_tokens" in k or "lm_head" in k for k in sd_keys)
    assert drafter.target_layer_ids == (1, 4, 6)

    rng = torch.Generator().manual_seed(41)
    ctx_chunks = [
        [torch.randn(1, 5, 64, generator=rng) for _ in range(3)],
        [torch.randn(1, 2, 64, generator=rng) for _ in range(3)],
        [torch.randn(1, 3, 64, generator=rng) for _ in range(3)],
    ]
    anchors = [11, 23, 45]

    accum_feats: list[torch.Tensor] = []
    expected_cache = 0
    for step_idx, (taps, anchor) in enumerate(zip(ctx_chunks, anchors)):
        if step_idx == 1:
            # Also exercise dict[layer_id, tensor] input form.
            drafter.observe_tokens([anchor], {lid: t for lid, t in zip(cfg.target_layer_ids, taps)})
        else:
            drafter.observe_tokens([anchor], taps)
        cat_step = torch.cat(taps, dim=-1)
        accum_feats.append(cat_step)
        expected_cache += int(cat_step.shape[1])

        toks, dists, confs = drafter.propose(anchor, max_k=5, temperature=0.0)
        assert len(toks) == 5
        assert len(dists) == 5
        assert len(confs) == 5
        assert drafter.cache_len == expected_cache
        assert drafter.pending_len == 0

        ref_logits = _ref_dflash_forward(drafter, torch.cat(accum_feats, dim=1), anchor, k_eff=5)
        ref_toks = torch.argmax(ref_logits, dim=-1).tolist()

        assert toks == ref_toks
        assert confs == [1.0] * 5
        assert all(isinstance(d, _DraftDistribution) and d.is_point_mass for d in dists)

    # Re-proposing with a new anchor without new features must overwrite noise slots cleanly.
    toks_alt, _, _ = drafter.propose(77, max_k=4, temperature=0.0)
    ref_alt = torch.argmax(
        _ref_dflash_forward(drafter, torch.cat(accum_feats, dim=1), 77, k_eff=4), dim=-1
    ).tolist()
    assert toks_alt == ref_alt
    assert drafter.cache_len == expected_cache


def test_dflash_crop_rollback_and_reset() -> None:
    target_model = _make_tiny_qwen3(seed=51, num_layers=6, hidden_size=64, vocab_size=128)
    runner = FastDecodeRunner(target_model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    cfg = DFlashHFConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        block_size=5,
        mask_token_id=126,
        target_layer_ids=(1, 3),
        vocab_size=128,
    )
    torch.manual_seed(52)
    drafter = HFDFlashDrafter(
        cfg,
        embed_tokens=runner._embed_tokens,
        lm_head=runner._lm_head,
        max_seq_len=64,
        device="cpu",
        dtype=torch.float32,
    ).eval()
    _randomize_norms(drafter, seed=53)

    g = torch.Generator().manual_seed(54)
    f_prefill = torch.randn(1, 4, 128, generator=g)
    f_verify = torch.randn(1, 3, 128, generator=g)

    drafter.observe_target_features(f_prefill)
    drafter.propose(5, max_k=4)
    assert drafter.cache_len == 4

    # Ingest full 3-token verify features, then crop rejected suffix down to 5 total.
    drafter.observe_target_features(f_verify)
    assert drafter.seq_len == 7
    drafter.crop(5)
    assert drafter.cache_len == 4
    assert drafter.pending_len == 1
    toks_cropped, _, confs_cropped = drafter.propose(9, max_k=4)
    assert drafter.cache_len == 5

    ref_logits = _ref_dflash_forward(
        drafter, torch.cat((f_prefill, f_verify[:, :1, :]), dim=1), 9, k_eff=4
    )
    assert toks_cropped == torch.argmax(ref_logits, dim=-1).tolist()
    assert confs_cropped == [1.0] * 4

    # Rewind inside already-committed KV cache and verify exact parity.
    drafter.crop(2)
    assert drafter.cache_len == 2
    assert drafter.pending_len == 0
    toks_rewound, _, _ = drafter.propose(12, max_k=4)
    ref_rewound = torch.argmax(_ref_dflash_forward(drafter, f_prefill[:, :2, :], 12, k_eff=4), dim=-1).tolist()
    assert toks_rewound == ref_rewound

    drafter.reset()
    assert drafter.cache_len == 0
    assert drafter.pending_len == 0


def test_dflash_from_pretrained_safetensors_and_quantized(tmp_path: Path) -> None:
    target_model = _make_tiny_qwen3(seed=61, num_layers=8, hidden_size=64, vocab_size=128)
    runner = FastDecodeRunner(target_model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)

    cfg = DFlashHFConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        block_size=8,
        mask_token_id=125,
        target_layer_ids=(1, 4, 6),
        vocab_size=128,
    )
    torch.manual_seed(62)
    src = HFDFlashDrafter(
        cfg,
        embed_tokens=runner._embed_tokens,
        lm_head=runner._lm_head,
        max_seq_len=64,
        device="cpu",
        dtype=torch.float32,
    ).eval()
    _randomize_norms(src, seed=63)

    ckpt_dir = tmp_path / "dflash_ckpt"
    ckpt_dir.mkdir()
    hf_cfg = {
        "architectures": ["DFlashDraftModel"],
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "max_position_embeddings": 256,
        "dflash_config": {
            "block_size": 8,
            "mask_token_id": 125,
            "target_layer_ids": [1, 4, 6],
        },
    }
    (ckpt_dir / "config.json").write_text(json.dumps(hf_cfg), encoding="utf-8")
    safetensors.torch.save_file({k: v.cpu() for k, v in src.state_dict().items()}, str(ckpt_dir / "model.safetensors"))

    assert detect_draft_model_kind(ckpt_dir) == "dflash"
    loaded = load_chat_drafter(ckpt_dir, runner)
    assert isinstance(loaded, HFDFlashDrafter)
    assert loaded.target_layer_ids == (1, 4, 6)
    assert loaded.embed_tokens_module is runner._embed_tokens
    assert loaded.lm_head_module is runner._lm_head

    feat = torch.randn(1, 3, 3 * 64)
    src.observe_target_features(feat)
    loaded.observe_target_features(feat)
    t_src, _, c_src = src.propose(7, max_k=5)
    t_ld, _, c_ld = loaded.propose(7, max_k=5)
    assert t_src == t_ld
    assert all(abs(a - b) < 1e-6 for a, b in zip(c_src, c_ld))

    # Checkpoint without final norm.weight falls back to Identity cleanly.
    no_norm_dir = tmp_path / "dflash_no_norm"
    no_norm_dir.mkdir()
    (no_norm_dir / "config.json").write_text(json.dumps(hf_cfg), encoding="utf-8")
    sd_no_norm = {k: v.cpu() for k, v in src.state_dict().items() if k != "norm.weight"}
    safetensors.torch.save_file(sd_no_norm, str(no_norm_dir / "model.safetensors"))
    loaded_no_norm = HFDFlashDrafter.from_pretrained(no_norm_dir, runner)
    assert isinstance(loaded_no_norm.norm, nn.Identity)

    # Optional 4-bit TrellisLinear quantization of the draft head.
    loaded_q4 = load_chat_drafter(ckpt_dir, runner, draft_bits=4)
    assert isinstance(loaded_q4, HFDFlashDrafter)
    assert isinstance(loaded_q4.fc, TrellisLinear)
    assert isinstance(loaded_q4.layers[0].self_attn.q_proj, TrellisLinear)
    assert isinstance(loaded_q4.layers[0].mlp.down_proj, TrellisLinear)
    loaded_q4.observe_target_features(feat)
    q_toks, q_dists, q_confs = loaded_q4.propose(7, max_k=5)
    assert len(q_toks) == 5 and len(q_dists) == 5 and len(q_confs) == 5


@pytest.mark.parametrize("norm_before_residual", [False, True])
def test_eagle3_bit_accurate_both_residual_modes_and_d2t_mapping(norm_before_residual: bool) -> None:
    cfg = Eagle3HFConfig(
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        target_vocab_size=128,
        draft_vocab_size=32,
        target_hidden_size=64,
        norm_before_residual=norm_before_residual,
        target_layer_ids=(1, 3, 4),
    )
    torch.manual_seed(71)
    drafter = HFEagle3Drafter(cfg, max_seq_len=64, device="cpu", dtype=torch.float32).eval()
    _randomize_norms(drafter, seed=72)

    # Non-trivial sparse mapping: draft_id j -> target_id = 3*j + 5 -> d2t[j] = 2*j + 5.
    target_ids = torch.tensor([3 * j + 5 for j in range(32)], dtype=torch.long)
    d2t = target_ids - torch.arange(32, dtype=torch.long)
    t2d = torch.zeros(128, dtype=torch.bool)
    t2d[target_ids] = True
    drafter.d2t.copy_(d2t)
    drafter.t2d.copy_(t2d)

    g = torch.Generator().manual_seed(73)
    # Prefill prompt of length 4 + sampled first_tok (fast_decode.py convention: len(tokens) == len(taps) + 1).
    prompt_taps = [torch.randn(1, 4, 64, generator=g) for _ in range(3)]
    context_ids = [10, 14, 17, 20, 23]  # prompt [10, 14, 17, 20] + first_tok 23
    drafter.observe_tokens(context_ids, prompt_taps)

    toks0, dists0, confs0 = drafter.propose(23, max_k=4, temperature=0.0)
    assert len(toks0) == 4
    assert drafter.committed_len == 4  # speculative KV slots rolled back
    assert all(t in set(target_ids.tolist()) for t in toks0)

    ref_toks0, _ = _ref_eagle3_propose(
        drafter,
        torch.cat(prompt_taps, dim=-1),
        [14, 17, 20, 23],
        k_steps=4,
    )
    assert toks0 == ref_toks0
    assert confs0 == [1.0] * 4
    assert all(isinstance(d, _DraftDistribution) and d.is_point_mass for d in dists0)

    # Second step: observe 2 verified/committed tokens + their 2 target feature steps.
    verify_taps = [torch.randn(1, 2, 64, generator=g) for _ in range(3)]
    committed_step1 = [toks0[0], 35]  # 1 accepted + bonus token 35
    drafter.observe_tokens(committed_step1, verify_taps)
    toks1, _, _ = drafter.propose(35, max_k=4, temperature=0.0)
    assert drafter.committed_len == 6

    all_feats = torch.cat((torch.cat(prompt_taps, dim=-1), torch.cat(verify_taps, dim=-1)), dim=1)
    ref_toks1, _ = _ref_eagle3_propose(
        drafter,
        all_feats,
        [14, 17, 20, 23, toks0[0], 35],
        k_steps=4,
    )
    assert toks1 == ref_toks1


def test_eagle3_norm_before_residual_toggle_changes_output() -> None:
    base_kw = dict(
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        target_vocab_size=128,
        draft_vocab_size=32,
        target_layer_ids=(1, 3, 4),
    )
    torch.manual_seed(81)
    d_false = HFEagle3Drafter(Eagle3HFConfig(norm_before_residual=False, **base_kw), max_seq_len=32).eval()
    _randomize_norms(d_false, seed=82)
    d_true = HFEagle3Drafter(Eagle3HFConfig(norm_before_residual=True, **base_kw), max_seq_len=32).eval()
    d_true.load_state_dict(d_false.state_dict(), strict=True)

    feat = torch.randn(1, 3, 192) * 3.0
    d_false.observe_tokens([1, 2, 3, 4], feat)
    d_true.observe_tokens([1, 2, 3, 4], feat)
    _, dists_false, _ = d_false.propose(4, max_k=3, temperature=1.0, rng=torch.Generator().manual_seed(5))
    _, dists_true, _ = d_true.propose(4, max_k=3, temperature=1.0, rng=torch.Generator().manual_seed(5))
    assert dists_false[0].sub_probs is not None and dists_true[0].sub_probs is not None
    assert float((dists_false[0].sub_probs - dists_true[0].sub_probs).abs().max().item()) > 1e-3


def test_eagle3_from_pretrained_speculators_and_legacy_bin_and_quantized(tmp_path: Path) -> None:
    target_model = _make_tiny_qwen3(seed=91, num_layers=8, hidden_size=64, vocab_size=128)
    runner = FastDecodeRunner(target_model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)

    # Format 1: RedHatAI/speculators format (transformer_layer_config, no embed_tokens -> shares target).
    spec_cfg = Eagle3HFConfig(
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        target_vocab_size=128,
        draft_vocab_size=32,
        norm_before_residual=True,
        target_layer_ids=(1, 3, 4),
    )
    torch.manual_seed(92)
    src_spec = HFEagle3Drafter(
        spec_cfg,
        shared_embed_tokens=runner._embed_tokens,
        own_embed_tokens=False,
        max_seq_len=64,
    ).eval()
    _randomize_norms(src_spec, seed=93)
    src_spec.d2t.copy_(torch.full((32,), 4, dtype=torch.long))

    spec_dir = tmp_path / "eagle3_speculators"
    spec_dir.mkdir()
    (spec_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Eagle3Speculator"],
                "speculators_model_type": "eagle3",
                "draft_vocab_size": 32,
                "norm_before_residual": True,
                "transformer_layer_config": {
                    "hidden_size": 64,
                    "intermediate_size": 128,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 16,
                    "rms_norm_eps": 1e-6,
                    "rope_theta": 1000000.0,
                    "vocab_size": 128,
                },
            }
        ),
        encoding="utf-8",
    )
    safetensors.torch.save_file(
        {k: v.cpu() for k, v in src_spec.state_dict().items()},
        str(spec_dir / "model.safetensors"),
    )

    assert detect_draft_model_kind(spec_dir) == "eagle3"
    loaded_spec = load_chat_drafter(spec_dir, runner)
    assert isinstance(loaded_spec, HFEagle3Drafter)
    assert loaded_spec.embed_tokens is None
    assert loaded_spec.config.norm_before_residual is True
    assert loaded_spec.target_layer_ids == (1, 3, 4)

    feat = torch.randn(1, 3, 192)
    src_spec.observe_tokens([1, 2, 3, 4], feat)
    loaded_spec.observe_tokens([1, 2, 3, 4], feat)
    assert src_spec.propose(4, max_k=3)[0] == loaded_spec.propose(4, max_k=3)[0]

    # Format 2: Flat SGLang/EAGLE-3 pytorch_model.bin with midlayer.* and own embed_tokens.
    flat_dir = tmp_path / "eagle3_flat_bin"
    flat_dir.mkdir()
    flat_cfg = Eagle3HFConfig(
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        target_vocab_size=128,
        draft_vocab_size=32,
        norm_before_residual=False,
        target_layer_ids=(1, 3, 4),
    )
    torch.manual_seed(94)
    src_flat = HFEagle3Drafter(flat_cfg, own_embed_tokens=True, max_seq_len=64).eval()
    src_flat.d2t.copy_(torch.full((32,), 2, dtype=torch.long))
    (flat_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLMEagle3"],
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "vocab_size": 128,
                "draft_vocab_size": 32,
            }
        ),
        encoding="utf-8",
    )
    legacy_sd = {}
    for k, v in src_flat.state_dict().items():
        nk = "midlayer." + k[len("layers.0.") :] if k.startswith("layers.0.") else k
        legacy_sd[nk] = v.cpu()
    torch.save(legacy_sd, str(flat_dir / "pytorch_model.bin"))

    assert detect_draft_model_kind(flat_dir) == "eagle3"
    loaded_flat = load_chat_drafter(flat_dir, runner)
    assert isinstance(loaded_flat, HFEagle3Drafter)
    assert loaded_flat.embed_tokens is not None
    assert loaded_flat.config.norm_before_residual is False
    src_flat.observe_tokens([2, 3, 4, 5], feat)
    loaded_flat.observe_tokens([2, 3, 4, 5], feat)
    assert src_flat.propose(5, max_k=3)[0] == loaded_flat.propose(5, max_k=3)[0]

    # Quantized EAGLE-3 head: linear projections quantized, lm_head preserved as nn.Linear.
    loaded_q4 = load_chat_drafter(spec_dir, runner, draft_bits=4)
    assert isinstance(loaded_q4, HFEagle3Drafter)
    assert isinstance(loaded_q4.fc, TrellisLinear)
    assert isinstance(loaded_q4.layers[0].self_attn.q_proj, TrellisLinear)
    assert isinstance(loaded_q4.lm_head, nn.Linear)
    loaded_q4.observe_tokens([1, 2, 3, 4], feat)
    qt, qd, qc = loaded_q4.propose(4, max_k=3)
    assert len(qt) == 3 and len(qd) == 3 and len(qc) == 3


def test_small_model_drafter_bit_accurate_rollback_and_factory(tmp_path: Path) -> None:
    draft_model = _make_tiny_qwen3(seed=101, num_layers=2, hidden_size=64, vocab_size=128)
    draft_runner = FastDecodeRunner(draft_model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    ref_runner = FastDecodeRunner(draft_model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)

    drafter = SmallModelDrafter(draft_runner)
    assert drafter.target_layer_ids == ()

    prompt = [3, 7, 11, 15]
    ref_logits = ref_runner.prefill(prompt)
    first_tok = int(torch.argmax(ref_logits[0]).item())

    # Reference greedy continuation starting from first_tok.
    ref_chain: list[int] = []
    cur_tok = first_tok
    pos = len(prompt)
    for _ in range(4):
        l_step, nxt_t = ref_runner.decode_step_m1(cur_tok, pos)
        nxt = int(nxt_t.item())
        ref_chain.append(nxt)
        cur_tok = nxt
        pos += 1

    drafter.observe_tokens(prompt + [first_tok])
    d_toks, d_dists, d_confs = drafter.propose(first_tok, max_k=4, temperature=0.0)
    assert d_toks == ref_chain
    assert len(d_dists) == 4 and len(d_confs) == 4
    # Draft KV retains [prompt, first_tok, d_0, d_1, d_2] so accepted slots are reused on the next step.
    assert draft_runner.kv_cache.seq_len == len(prompt) + 4
    assert drafter.seq_len == len(prompt) + 4

    # Simulate 1 accepted token (new_seq_len = len(prompt) + 2) + bonus token.
    drafter.crop(len(prompt) + 2)
    assert draft_runner.kv_cache.seq_len == len(prompt) + 2
    assert drafter.seq_len == len(prompt) + 2
    bonus = 42
    drafter.observe_tokens([d_toks[0], bonus])
    d_toks2, _, _ = drafter.propose(bonus, max_k=3, temperature=0.0)
    assert draft_runner.kv_cache.seq_len == len(prompt) + 5

    ref_runner.reset()
    ref_logits2 = ref_runner.prefill(prompt + [first_tok, d_toks[0], bonus])
    ref_chain2 = [int(torch.argmax(ref_logits2[0]).item())]
    p2 = len(prompt) + 3
    for _ in range(2):
        _, nt = ref_runner.decode_step_m1(ref_chain2[-1], p2)
        ref_chain2.append(int(nt.item()))
        p2 += 1
    assert d_toks2 == ref_chain2

    # Crop and reset invariants.
    drafter.crop(3)
    assert draft_runner.kv_cache.seq_len == 3
    assert drafter.seq_len == 3
    drafter.reset()
    assert draft_runner.kv_cache.seq_len == 0
    assert drafter.seq_len == 0

    # Factory auto-detection + default 4-bit CPTC quantization (including lm_head) from local HF dir.
    lm_dir = tmp_path / "tiny_qwen3"
    draft_model.save_pretrained(lm_dir)
    assert detect_draft_model_kind(lm_dir) == "small_lm"
    loaded_q4 = load_chat_drafter(lm_dir, ref_runner, kv_mode="fp16", use_cuda_graph=False)
    assert isinstance(loaded_q4, SmallModelDrafter)
    assert isinstance(loaded_q4.draft_runner.model.model.layers[0].self_attn.q_proj, TrellisLinear)
    assert isinstance(loaded_q4.draft_runner.lm_head_module, TrellisLinear)
    loaded_q4.observe_tokens(prompt + [first_tok])
    qt, qd, qc = loaded_q4.propose(first_tok, max_k=3, temperature=0.8, top_p=0.95)
    assert len(qt) == 3 and len(qd) == 3 and len(qc) == 3
    assert all(not d.is_point_mass and d.full_probs is not None for d in qd)


def test_router_wiring_tap_layers_and_lossless_verify_t0_and_stochastic() -> None:
    target_model = _make_tiny_qwen3(seed=111, num_layers=8, hidden_size=64, vocab_size=128)
    target_runner = FastDecodeRunner(target_model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)

    tapped_configured: list[tuple[int, ...]] = []

    def _spy_set_tap_layers(layers: Any) -> None:
        tapped_configured.append(tuple(int(x) for x in layers))

    target_runner.set_tap_layers = _spy_set_tap_layers  # type: ignore[attr-defined]

    # 1. DFlash router wiring calls set_tap_layers and passes lossless_verify_chain at T=0 and T>0.
    df_cfg = DFlashHFConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        block_size=6,
        mask_token_id=127,
        target_layer_ids=(1, 4, 6),
        vocab_size=128,
    )
    torch.manual_seed(112)
    df = HFDFlashDrafter(
        df_cfg,
        embed_tokens=target_runner._embed_tokens,
        lm_head=target_runner._lm_head,
        max_seq_len=64,
    ).eval()
    df_router = wrap_drafter_in_router(df, target_runner)
    assert isinstance(df_router, UnifiedSpeculatorRouter)
    assert tapped_configured[-1] == (1, 4, 6)
    assert df_router.needs_hidden_states is True

    df_router.observe_tokens([1, 2, 3, 4], target_features=torch.randn(1, 3, 192))
    prop_df = df_router.propose_route(last_token=4, max_k=4, temperature=0.8, top_p=0.95)
    assert prop_df.draft_tokens
    assert all(not d.is_point_mass for d in prop_df.draft_dists)
    fake_target_logits = torch.randn(len(prop_df.draft_tokens) + 1, 128)
    ver_df = df_router.verify_and_update(
        prop_df,
        fake_target_logits,
        target_kv_len_before=3,
        temperature=0.8,
        top_p=0.95,
        rng=torch.Generator().manual_seed(1),
        anchor_token=4,
    )
    assert len(ver_df.emitted_tokens) == ver_df.n_accepted + 1

    # 2. EAGLE-3 stochastic lossless verification with reduced draft vocab (d2t) preserves exact target law.
    e3_cfg = Eagle3HFConfig(
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        target_vocab_size=128,
        draft_vocab_size=16,
        target_layer_ids=(2, 4, 5),
    )
    torch.manual_seed(113)
    e3 = HFEagle3Drafter(e3_cfg, max_seq_len=64).eval()
    e3_targets = torch.arange(0, 32, 2, dtype=torch.long)  # even IDs 0..30 only
    e3.d2t.copy_(e3_targets - torch.arange(16, dtype=torch.long))
    e3_router = wrap_drafter_in_router(e3, target_runner)
    assert tapped_configured[-1] == (2, 4, 5)

    e3_router.observe_tokens([1, 2, 3, 4], target_features=torch.randn(1, 3, 192))
    prop_e3 = e3_router.propose_route(
        last_token=4, max_k=3, temperature=0.9, top_p=1.0, rng=torch.Generator().manual_seed(2)
    )
    assert len(prop_e3.draft_tokens) == 3
    assert all(t in set(e3_targets.tolist()) for t in prop_e3.draft_tokens)
    assert all(d.sub_probs is not None and d.top_token_ids is not None for d in prop_e3.draft_dists)

    # Target puts all mass on out-of-shortlist token 99: lossless verify must reject and emit 99.
    out_of_vocab_logits = torch.full((4, 128), -50.0)
    out_of_vocab_logits[:, 99] = 50.0
    for use_bv in (True, False):
        ver_e3 = lossless_verify_chain(
            out_of_vocab_logits,
            prop_e3.draft_tokens,
            prop_e3.draft_dists,
            temperature=0.9,
            top_p=1.0,
            rng=torch.Generator().manual_seed(3),
            use_block_verify=use_bv,
        )
        assert ver_e3.n_accepted == 0
        assert ver_e3.next_token == 99

    # 3. End-to-end greedy parity with SmallModelDrafter identical to target -> 100% acceptance.
    draft_runner = FastDecodeRunner(target_model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    sm_drafter = SmallModelDrafter(draft_runner)
    sm_router = wrap_drafter_in_router(sm_drafter, target_runner, max_verify_len=5)

    prompt = [5, 12, 19, 27]
    baseline_runner = FastDecodeRunner(target_model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    base_res = baseline_runner.generate(prompt, max_new_tokens=10, temperature=0.0)
    spec_res = target_runner.generate(
        prompt, max_new_tokens=10, temperature=0.0, speculative=sm_router, max_draft_tokens=4
    )
    assert spec_res["token_ids"] == base_res["token_ids"]
    assert sm_drafter.total_accepted > 0


def test_end_to_end_fast_decode_runner_with_dflash_and_eagle3_routers(tmp_path: Path) -> None:
    target_model = _make_tiny_qwen3(seed=131, num_layers=8, hidden_size=64, vocab_size=128)
    prompt = [4, 9, 15, 22, 31]

    base_runner = FastDecodeRunner(target_model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    base_ids = base_runner.generate(prompt, max_new_tokens=8, temperature=0.0)["token_ids"]

    # End-to-end HFDFlashDrafter through FastDecodeRunner.generate + real set_tap_layers.
    df_runner = FastDecodeRunner(target_model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    df_cfg = DFlashHFConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        block_size=5,
        mask_token_id=127,
        target_layer_ids=(1, 4, 6),
        vocab_size=128,
    )
    torch.manual_seed(132)
    df = HFDFlashDrafter(
        df_cfg,
        embed_tokens=df_runner.embed_tokens_module,
        lm_head=df_runner.lm_head_module,
        max_seq_len=64,
    ).eval()
    df_router = wrap_drafter_in_router(df, df_runner)
    assert df_runner._custom_tap_layers == (1, 4, 6)
    df_ids = df_runner.generate(
        prompt, max_new_tokens=8, temperature=0.0, speculative=df_router, max_draft_tokens=4
    )["token_ids"]
    assert df_ids == base_ids

    # End-to-end HFEagle3Drafter through FastDecodeRunner.generate + real set_tap_layers.
    e3_runner = FastDecodeRunner(target_model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    e3_cfg = Eagle3HFConfig(
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        target_vocab_size=128,
        draft_vocab_size=32,
        norm_before_residual=True,
        target_layer_ids=(2, 4, 5),
    )
    torch.manual_seed(133)
    e3 = HFEagle3Drafter(
        e3_cfg,
        shared_embed_tokens=e3_runner.embed_tokens_module,
        own_embed_tokens=False,
        max_seq_len=64,
    ).eval()
    e3.d2t.copy_(torch.full((32,), 3, dtype=torch.long))
    e3_router = wrap_drafter_in_router(e3, e3_runner)
    assert e3_runner._custom_tap_layers == (2, 4, 5)
    e3_ids = e3_runner.generate(
        prompt, max_new_tokens=8, temperature=0.0, speculative=e3_router, max_draft_tokens=3
    )["token_ids"]
    assert e3_ids == base_ids

    # End-to-end FastDecodeRunner(draft_model=ckpt_dir) auto-loader hook.
    ckpt_dir = tmp_path / "auto_dflash"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DFlashDraftModel"],
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "dflash_config": {
                    "block_size": 5,
                    "mask_token_id": 127,
                    "target_layer_ids": [1, 4, 6],
                },
            }
        ),
        encoding="utf-8",
    )
    safetensors.torch.save_file(
        {k: v.cpu() for k, v in df.state_dict().items()}, str(ckpt_dir / "model.safetensors")
    )
    auto_runner = FastDecodeRunner(
        target_model,
        max_seq_len=64,
        kv_mode="fp16",
        use_cuda_graph=False,
        draft_model=str(ckpt_dir),
    )
    assert isinstance(auto_runner._default_draft_router, UnifiedSpeculatorRouter)
    auto_ids = auto_runner.generate(prompt, max_new_tokens=8, temperature=0.0)["token_ids"]
    assert auto_ids == base_ids


def test_dflash_and_eagle3_full_prefill_alignment_p8() -> None:
    target_model = _make_tiny_qwen3(seed=141, num_layers=8, hidden_size=64, vocab_size=128)
    runner = FastDecodeRunner(target_model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)

    p_len = 8
    prompt_ids = [5, 9, 12, 18, 21, 27, 33, 40]
    first_tok = 55
    context_ids = prompt_ids + [first_tok]
    g = torch.Generator().manual_seed(142)

    # DFlash full [1, P, D] prefill taps: cache_len must equal P with zero RoPE shift.
    df_cfg = DFlashHFConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        block_size=8,
        mask_token_id=127,
        target_layer_ids=(1, 4, 6),
        vocab_size=128,
    )
    torch.manual_seed(143)
    df = HFDFlashDrafter(
        df_cfg,
        embed_tokens=runner.embed_tokens_module,
        lm_head=runner.lm_head_module,
        max_seq_len=64,
        device="cpu",
        dtype=torch.float32,
    ).eval()
    _randomize_norms(df, seed=144)

    prefill_taps = [torch.randn(1, p_len, 64, generator=g) for _ in range(3)]
    df.observe_tokens(context_ids, prefill_taps)
    df_toks0, _, _ = df.propose(first_tok, max_k=7, temperature=0.0)
    assert df.cache_len == p_len
    assert df.pending_len == 0
    ref_df0 = torch.argmax(
        _ref_dflash_forward(df, torch.cat(prefill_taps, dim=-1), first_tok, k_eff=7), dim=-1
    ).tolist()
    assert df_toks0 == ref_df0

    verify_taps = [torch.randn(1, 3, 64, generator=g) for _ in range(3)]
    bonus_tok = 61
    df.crop(p_len + 3)
    df.observe_tokens([df_toks0[0], df_toks0[1], bonus_tok], verify_taps)
    df_toks1, _, _ = df.propose(bonus_tok, max_k=7, temperature=0.0)
    assert df.cache_len == p_len + 3
    all_df_feats = torch.cat((torch.cat(prefill_taps, dim=-1), torch.cat(verify_taps, dim=-1)), dim=1)
    ref_df1 = torch.argmax(_ref_dflash_forward(df, all_df_feats, bonus_tok, k_eff=7), dim=-1).tolist()
    assert df_toks1 == ref_df1

    # EAGLE-3 full [1, P, D] prefill taps + verify alignment.
    e3_cfg = Eagle3HFConfig(
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        target_vocab_size=128,
        draft_vocab_size=32,
        norm_before_residual=True,
        target_layer_ids=(1, 3, 4),
    )
    torch.manual_seed(145)
    e3 = HFEagle3Drafter(
        e3_cfg,
        shared_embed_tokens=runner.embed_tokens_module,
        own_embed_tokens=False,
        max_seq_len=64,
        device="cpu",
        dtype=torch.float32,
    ).eval()
    _randomize_norms(e3, seed=146)
    e3.d2t.copy_(torch.full((32,), 2, dtype=torch.long))

    # Inspect _resolve_pending_inputs directly on prefill [1, P, D] + context_ids (len P + 1).
    e3.observe_tokens(context_ids, prefill_taps)
    resolved_prefill = e3._resolve_pending_inputs(first_tok)
    assert resolved_prefill is not None
    prefill_feat_cat, prefill_aligned = resolved_prefill
    assert tuple(prefill_feat_cat.shape) == (1, p_len, 192)
    assert prefill_aligned == context_ids[1 : p_len + 1]

    # Re-observe and run propose to verify KV length == P and bit-exact match against reference.
    e3.observe_tokens(context_ids, prefill_taps)
    e3_toks0, _, _ = e3.propose(first_tok, max_k=4, temperature=0.0)
    assert e3.committed_len == p_len
    ref_e3_0, _ = _ref_eagle3_propose(
        e3, torch.cat(prefill_taps, dim=-1), context_ids[1 : p_len + 1], k_steps=4
    )
    assert e3_toks0 == ref_e3_0

    # Verify step with a=2 accepted tokens + bonus_tok: aligned tokens == [d_0, d_1, bonus_tok].
    e3_committed = [e3_toks0[0], e3_toks0[1], bonus_tok]
    e3.crop(p_len + 3)
    e3.observe_tokens(e3_committed, verify_taps)
    resolved_verify = e3._resolve_pending_inputs(bonus_tok)
    assert resolved_verify is not None
    assert resolved_verify[1] == e3_committed

    e3.observe_tokens(e3_committed, verify_taps)
    e3_toks1, _, _ = e3.propose(bonus_tok, max_k=4, temperature=0.0)
    assert e3.committed_len == p_len + 3
    all_e3_feats = torch.cat((torch.cat(prefill_taps, dim=-1), torch.cat(verify_taps, dim=-1)), dim=1)
    ref_e3_1, _ = _ref_eagle3_propose(
        e3, all_e3_feats, context_ids[1 : p_len + 1] + e3_committed, k_steps=4
    )
    assert e3_toks1 == ref_e3_1


def test_dflash_vectorized_sampling_parity_t0_and_stochastic() -> None:
    g = torch.Generator().manual_seed(151)
    logits = torch.randn(15, 128, generator=g, dtype=torch.float32)

    # T=0.0 parity with and without valid_vocab_size slice.
    for valid_v in (None, 96):
        b_toks, b_dists, b_confs = _sample_batch_tokens_and_dists(
            logits, temperature=0.0, top_p=1.0, valid_vocab_size=valid_v
        )
        s_toks = []
        for i in range(15):
            tok, dist, conf = _sample_token_and_dist(
                logits[i], temperature=0.0, top_p=1.0, valid_vocab_size=valid_v
            )
            s_toks.append(tok)
            assert dist.is_point_mass and conf == 1.0
        assert b_toks == s_toks
        assert b_confs == [1.0] * 15
        assert all(d.is_point_mass and d.token_id == t for d, t in zip(b_dists, b_toks))
        if valid_v is not None:
            assert all(0 <= t < valid_v for t in b_toks)

    # T>0.0 parity for both full softmax (top_p=1.0) and nucleus filtering (top_p=0.9).
    for temp, top_p, valid_v in ((0.8, 1.0, None), (0.7, 0.9, 100)):
        b_toks, b_dists, b_confs = _sample_batch_tokens_and_dists(
            logits,
            temperature=temp,
            top_p=top_p,
            valid_vocab_size=valid_v,
            rng=torch.Generator().manual_seed(777),
        )
        assert len(b_toks) == 15
        for i in range(15):
            _, ref_dist, _ = _sample_token_and_dist(
                logits[i],
                temperature=temp,
                top_p=top_p,
                valid_vocab_size=valid_v,
                rng=torch.Generator().manual_seed(777 + i),
            )
            assert b_dists[i].full_probs is not None and ref_dist.full_probs is not None
            max_err = float((b_dists[i].full_probs - ref_dist.full_probs).abs().max().item())
            assert max_err < 1e-6
            assert abs(b_confs[i] - float(b_dists[i].full_probs[b_toks[i]].item())) < 1e-6
            assert b_dists[i].prob_of_token == b_confs[i]
            if valid_v is not None:
                assert 0 <= b_toks[i] < valid_v


def test_dflash_router_proposes_full_block_width_under_low_accept_rate() -> None:
    target_model = _make_tiny_qwen3(seed=161, num_layers=8, hidden_size=64, vocab_size=128)
    runner = FastDecodeRunner(target_model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    df_cfg = DFlashHFConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        block_size=16,
        mask_token_id=127,
        target_layer_ids=(1, 4, 6),
        vocab_size=128,
    )
    torch.manual_seed(162)
    df = HFDFlashDrafter(
        df_cfg,
        embed_tokens=runner.embed_tokens_module,
        lm_head=runner.lm_head_module,
        max_seq_len=64,
    ).eval()

    # Low accept rate would make AdaptiveMBudgetController shrink M down to 1 or 4.
    low_ctrl = AdaptiveMBudgetController(AdaptiveMBudgetConfig(init_accept_rate=0.20))
    assert low_ctrl.select_m(max_m=16) <= 4

    router = wrap_drafter_in_router(df, runner, budget_controller=low_ctrl)
    router.observe_tokens([1, 2, 3, 4], target_features=torch.randn(1, 3, 192))

    prop_full = router.propose_route(last_token=4, max_k=15, temperature=0.0)
    assert prop_full.tier == 2
    assert len(prop_full.draft_tokens) == 15
    assert prop_full.verify_m == 16

    # Caller max_k cap is still respected when smaller than block_size - 1.
    prop_capped = router.propose_route(last_token=4, max_k=6, temperature=0.0)
    assert len(prop_capped.draft_tokens) == 6
    assert prop_capped.verify_m == 7


def test_small_model_drafter_kv_retention_greedy_m1_and_r4kv_defaults(tmp_path: Path) -> None:
    draft_model = _make_tiny_qwen3(seed=171, num_layers=2, hidden_size=64, vocab_size=128)
    draft_runner = FastDecodeRunner(draft_model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    ref_runner = FastDecodeRunner(draft_model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)

    forward_tokens_calls = 0
    greedy_m1_calls = 0
    orig_forward_tokens = draft_runner.forward_tokens
    orig_greedy_m1 = draft_runner.decode_step_m1_greedy

    def _spy_forward_tokens(*args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal forward_tokens_calls
        forward_tokens_calls += 1
        return orig_forward_tokens(*args, **kwargs)

    def _spy_greedy_m1(*args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal greedy_m1_calls
        greedy_m1_calls += 1
        return orig_greedy_m1(*args, **kwargs)

    draft_runner.forward_tokens = _spy_forward_tokens  # type: ignore[method-assign]
    draft_runner.decode_step_m1_greedy = _spy_greedy_m1  # type: ignore[method-assign]

    def _ref_greedy_draft(prefix: list[int], k: int) -> list[int]:
        ref_runner.reset()
        l0 = ref_runner.prefill(prefix)
        out = [int(torch.argmax(l0[0]).item())]
        pos = len(prefix)
        for _ in range(k - 1):
            nxt = int(ref_runner.decode_step_m1_greedy(out[-1], pos).item())
            out.append(nxt)
            pos += 1
        return out

    drafter = SmallModelDrafter(draft_runner)
    prompt = [4, 8, 13, 19, 25]
    first_tok = 31
    history = prompt + [first_tok]
    drafter.observe_tokens(history)

    # Initial draft (k=4): KV holds len(history) + 3 tokens.
    d0, _, _ = drafter.propose(first_tok, max_k=4, temperature=0.0)
    assert d0 == _ref_greedy_draft(history, 4)
    assert drafter._kv_synced_len == len(history) + 3
    assert draft_runner.kv_cache.seq_len == len(history) + 3
    assert greedy_m1_calls == 3
    assert forward_tokens_calls == 0

    # Partial acceptance (a=2): crop keeps [prompt, first_tok, d0[0], d0[1]] intact in draft KV.
    bonus1 = 44
    new_kv_len1 = len(prompt) + 2 + 1
    drafter.crop(new_kv_len1)
    assert drafter._kv_synced_len == new_kv_len1
    assert draft_runner.kv_cache.seq_len == new_kv_len1
    drafter.observe_tokens([d0[0], d0[1], bonus1])
    history = history + [d0[0], d0[1], bonus1]

    calls_before = greedy_m1_calls
    d1, _, _ = drafter.propose(bonus1, max_k=4, temperature=0.0)
    assert d1 == _ref_greedy_draft(history, 4)
    assert drafter._kv_synced_len == len(history) + 3
    # Only 1 sync step (bonus1) + 3 draft steps = 4 greedy M=1 calls; zero forward_tokens.
    assert greedy_m1_calls - calls_before == 4
    assert forward_tokens_calls == 0

    # Zero acceptance (a=0): crop keeps prefix up to bonus1, then runs bonus2 + 3 draft steps.
    bonus2 = 52
    new_kv_len2 = len(history)
    drafter.crop(new_kv_len2)
    assert drafter._kv_synced_len == new_kv_len2
    drafter.observe_tokens([bonus2])
    history = history + [bonus2]

    calls_before = greedy_m1_calls
    d2, _, _ = drafter.propose(bonus2, max_k=4, temperature=0.0)
    assert d2 == _ref_greedy_draft(history, 4)
    assert greedy_m1_calls - calls_before == 4
    assert forward_tokens_calls == 0

    # Full acceptance (a=4): crop is a no-op, next step feeds only [d2[3], bonus3] via greedy M=1.
    bonus3 = 67
    new_kv_len3 = len(history) + 4
    drafter.crop(new_kv_len3)
    assert drafter._kv_synced_len == len(history) + 3
    drafter.observe_tokens(d2 + [bonus3])
    history = history + d2 + [bonus3]

    calls_before = greedy_m1_calls
    d3, _, _ = drafter.propose(bonus3, max_k=4, temperature=0.0)
    assert d3 == _ref_greedy_draft(history, 4)
    # 2 unsynced tokens (d2[3], bonus3) + 3 draft steps = 5 greedy M=1 calls; zero forward_tokens.
    assert greedy_m1_calls - calls_before == 5
    assert forward_tokens_calls == 0

    # Default SmallModelDrafter.from_pretrained uses kv_mode="r4kv" and 4-bit quantized lm_head.
    lm_dir = tmp_path / "tiny_r4kv_small_lm"
    draft_model.save_pretrained(lm_dir)
    loaded_default = SmallModelDrafter.from_pretrained(lm_dir, ref_runner, use_cuda_graph=False)
    assert isinstance(loaded_default.draft_runner.kv_cache, StaticR4KVCache)
    assert isinstance(loaded_default.draft_runner.lm_head_module, TrellisLinear)
    loaded_default.observe_tokens(prompt + [first_tok])
    r4_toks, r4_dists, _ = loaded_default.propose(first_tok, max_k=3, temperature=0.0)
    assert len(r4_toks) == 3 and all(d.is_point_mass for d in r4_dists)


