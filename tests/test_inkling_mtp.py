"""Unit tests for mate.inkling_mtp (Inkling-2-Mini DFlare + Markov Head drafter)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file as safetensors_save_file

from mate.inkling_mtp import (
    DEFAULT_TARGET_TAP_INDICES,
    INKLING_MTP_EXPECTED_KEY_COUNT,
    InklingMtpDrafter,
    InklingMtpSpeculatorAdapter,
    expected_inkling_mtp_keys,
    infer_config_from_state_dict,
)


def _build_synthetic_mtp_state_dict(
    *,
    hidden_size: int = 64,
    num_layers: int = 3,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 16,
    intermediate_size: int = 128,
    padded_vocab_size: int = 96,
    markov_rank: int = 16,
    num_taps: int = 4,
    dtype: torch.dtype = torch.float32,
    seed: int = 1234,
    device: str = "cpu",
) -> dict[str, torch.Tensor]:
    """Build a synthetic state dict with the exact 54 Inkling-2-Mini mtp.safetensors keys."""
    is_meta = device == "meta"
    g = torch.Generator().manual_seed(seed)

    def _rand(shape: tuple[int, ...], scale: float = 0.08) -> torch.Tensor:
        if is_meta:
            return torch.empty(shape, dtype=dtype, device="meta")
        return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(dtype=dtype)

    def _norm(shape: tuple[int, ...]) -> torch.Tensor:
        if is_meta:
            return torch.empty(shape, dtype=dtype, device="meta")
        return (1.0 + 0.05 * torch.randn(shape, generator=g, dtype=torch.float32)).to(dtype=dtype)

    q_out = num_heads * head_dim
    kv_out = num_kv_heads * head_dim
    rnn_in = 2 * markov_rank + 2 * hidden_size
    rnn_out = 3 * markov_rank

    sd: dict[str, torch.Tensor] = {
        "fuse_weight": _rand((num_layers + 1, num_taps), scale=0.3),
        "mask_embed": _rand((hidden_size,), scale=0.1),
        "norm.weight": _norm((hidden_size,)),
        "markov_head.dflare_norm.weight": _norm((hidden_size,)),
        "markov_head.markov_w1.weight": _rand((padded_vocab_size, markov_rank), scale=0.1),
        "markov_head.rnn_proj.weight": _rand((rnn_out, rnn_in), scale=0.06),
        "markov_head.rnn_proj.bias": _rand((rnn_out,), scale=0.05),
        "markov_head.hidden_out.weight": _rand((hidden_size, markov_rank), scale=0.06),
        "markov_head.hidden_out.bias": _rand((hidden_size,), scale=0.05),
    }

    for i in range(num_layers):
        p = f"layers.{i}"
        sd[f"{p}.dflare_norm.weight"] = _norm((hidden_size,))
        sd[f"{p}.input_layernorm.weight"] = _norm((hidden_size,))
        sd[f"{p}.post_attention_layernorm.weight"] = _norm((hidden_size,))
        sd[f"{p}.self_attn.q_proj.weight"] = _rand((q_out, hidden_size))
        sd[f"{p}.self_attn.k_proj.weight"] = _rand((kv_out, hidden_size))
        sd[f"{p}.self_attn.v_proj.weight"] = _rand((kv_out, hidden_size))
        sd[f"{p}.self_attn.k_proj_ctx.weight"] = _rand((kv_out, hidden_size))
        sd[f"{p}.self_attn.v_proj_ctx.weight"] = _rand((kv_out, hidden_size))
        sd[f"{p}.self_attn.q_norm.weight"] = _norm((head_dim,))
        sd[f"{p}.self_attn.k_norm.weight"] = _norm((head_dim,))
        sd[f"{p}.self_attn.k_norm_ctx.weight"] = _norm((head_dim,))
        sd[f"{p}.self_attn.o_proj.weight"] = _rand((hidden_size, q_out))
        sd[f"{p}.mlp.gate_proj.weight"] = _rand((intermediate_size, hidden_size))
        sd[f"{p}.mlp.up_proj.weight"] = _rand((intermediate_size, hidden_size))
        sd[f"{p}.mlp.down_proj.weight"] = _rand((hidden_size, intermediate_size))

    return sd


def _make_drafter_fixture(
    tmp_path: Path,
    *,
    hidden_size: int = 64,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 16,
    intermediate_size: int = 128,
    padded_vocab_size: int = 96,
    vocab_size: int = 92,
    markov_rank: int = 16,
    sliding_window_size: int = 1024,
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
    quantize_4bit: bool = False,
) -> tuple[InklingMtpDrafter, torch.Tensor, torch.Tensor, Path]:
    sd = _build_synthetic_mtp_state_dict(
        hidden_size=hidden_size,
        num_layers=3,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=intermediate_size,
        padded_vocab_size=padded_vocab_size,
        markov_rank=markov_rank,
        dtype=dtype,
        seed=seed,
    )
    mtp_path = tmp_path / "mtp.safetensors"
    safetensors_save_file(sd, str(mtp_path))

    g = torch.Generator().manual_seed(seed + 100)
    embed_w = (torch.randn((padded_vocab_size, hidden_size), generator=g) * 0.2).to(dtype=dtype)
    lm_head_w = (torch.randn((padded_vocab_size, hidden_size), generator=g) * 0.2).to(dtype=dtype)

    drafter = InklingMtpDrafter.from_safetensors(
        mtp_path,
        embed_weight=embed_w,
        lm_head=lm_head_w,
        device="cpu",
        dtype=dtype,
        rms_norm_eps=1e-6,
        final_logit_softcapping=30.0,
        vocab_size=vocab_size,
        sliding_window_size=sliding_window_size,
        quantize_4bit=quantize_4bit,
    )
    return drafter, embed_w, lm_head_w, mtp_path


def test_full_inkling2_mini_schema_validation_on_meta_tensors() -> None:
    """Validate exact Inkling-2-Mini 2304/201024 dimensions and all 54 pretrained keys."""
    meta_sd = _build_synthetic_mtp_state_dict(
        hidden_size=2304,
        num_layers=3,
        num_heads=24,
        num_kv_heads=8,
        head_dim=128,
        intermediate_size=9216,
        padded_vocab_size=201024,
        markov_rank=256,
        num_taps=4,
        dtype=torch.bfloat16,
        device="meta",
    )
    assert len(meta_sd) == INKLING_MTP_EXPECTED_KEY_COUNT
    assert tuple(sorted(meta_sd.keys())) == expected_inkling_mtp_keys(3)
    assert tuple(meta_sd["fuse_weight"].shape) == (4, 4)
    assert tuple(meta_sd["markov_head.rnn_proj.weight"].shape) == (768, 5120)
    assert tuple(meta_sd["markov_head.markov_w1.weight"].shape) == (201024, 256)
    assert tuple(meta_sd["markov_head.hidden_out.weight"].shape) == (2304, 256)

    cfg = infer_config_from_state_dict(meta_sd)
    assert cfg.hidden_size == 2304
    assert cfg.num_hidden_layers == 3
    assert cfg.num_attention_heads == 24
    assert cfg.num_key_value_heads == 8
    assert cfg.head_dim == 128
    assert cfg.intermediate_size == 9216
    assert cfg.padded_vocab_size == 201024
    assert cfg.vocab_size == 200058
    assert cfg.markov_rank == 256
    assert cfg.target_layer_ids == DEFAULT_TARGET_TAP_INDICES
    assert cfg.local_layer_ids == (0, 2)
    assert cfg.sliding_window_size == 1024
    assert cfg.block_size == 8
    assert cfg.default_num_draft_tokens == 7
    assert cfg.final_logit_softcapping == 30.0


def test_from_safetensors_loading_and_config_json(tmp_path: Path) -> None:
    """Test loading from a temp mtp.safetensors file and directory with config.json."""
    sd = _build_synthetic_mtp_state_dict(
        hidden_size=48,
        num_layers=3,
        num_heads=4,
        num_kv_heads=2,
        head_dim=12,
        intermediate_size=96,
        padded_vocab_size=80,
        markov_rank=16,
        dtype=torch.bfloat16,
        seed=7,
    )
    safetensors_save_file(sd, str(tmp_path / "mtp.safetensors"))
    cfg_payload = {
        "text_config": {
            "unpadded_vocab_size": 74,
            "final_logit_softcapping": 25.0,
        },
        "mtp_config": {
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "local_layer_ids": [0, 2],
            "sliding_window_size": 512,
            "block_size": 8,
            "target_layer_ids": [5, 23, 41, 48],
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg_payload), encoding="utf-8")

    embed = nn.Embedding(80, 48, dtype=torch.bfloat16)
    lm_head = nn.Linear(48, 80, bias=False, dtype=torch.bfloat16)

    drafter = InklingMtpDrafter.from_safetensors(
        tmp_path,
        embed_weight=embed,
        lm_head=lm_head,
        device="cpu",
        dtype=torch.bfloat16,
    )
    assert drafter.target_tap_indices == (5, 23, 41, 48)
    assert drafter.target_layer_ids == (5, 23, 41, 48)
    assert drafter.config.vocab_size == 74
    assert drafter.config.sliding_window_size == 512
    assert drafter.config.final_logit_softcapping == 25.0
    assert drafter.markov_head._fold_weight is not None
    assert tuple(drafter.markov_head._fold_weight.shape) == (80, 16)
    assert torch.allclose(
        drafter.fuse_alpha,
        torch.softmax(sd["fuse_weight"].float(), dim=-1),
        atol=1e-6,
    )

    # Missing key raises KeyError cleanly.
    bad_sd = dict(sd)
    del bad_sd["layers.1.self_attn.k_proj_ctx.weight"]
    with pytest.raises(KeyError):
        infer_config_from_state_dict(bad_sd)


def test_folded_markov_head_matches_unfolded_lm_head(tmp_path: Path) -> None:
    """Verify fp64 folded hidden_out @ lm_head matches direct lm_head(hidden_out(latent))."""
    drafter, _, lm_head_w, _ = _make_drafter_fixture(tmp_path, dtype=torch.float32, seed=19)
    mh = drafter.markov_head

    g = torch.Generator().manual_seed(99)
    bsz, steps = 3, 5
    draft_h = torch.randn((bsz, steps, drafter.config.hidden_size), generator=g)
    f_rnn = torch.randn((bsz, drafter.config.hidden_size), generator=g)
    prev_toks = torch.randint(0, drafter.config.vocab_size, (bsz,), generator=g)
    state0 = torch.zeros((bsz, drafter.config.markov_rank), dtype=torch.float32)

    static_ctx = mh.compute_static_context(draft_h, f_rnn)
    s_folded, bias_folded = mh.step(state0, prev_toks, static_ctx[:, 0, :])

    # Temporarily disable folded tensors and compute through lm_head_fallback directly.
    saved_w, saved_b = mh._fold_weight, mh._fold_bias
    mh._fold_weight = None
    mh._fold_bias = None
    try:
        s_unfolded, bias_unfolded = mh.step(
            state0, prev_toks, static_ctx[:, 0, :], lm_head_fallback=lm_head_w
        )
    finally:
        mh._fold_weight, mh._fold_bias = saved_w, saved_b

    assert torch.allclose(s_folded, s_unfolded, atol=1e-6)
    assert torch.allclose(bias_folded, bias_unfolded, atol=1e-5)


def test_incremental_context_cache_vs_full_recompute_parity(tmp_path: Path) -> None:
    """Incremental chunked append_context must match single-shot full recompute within <1e-4."""
    drafter_inc, embed_w, lm_head_w, mtp_path = _make_drafter_fixture(
        tmp_path,
        sliding_window_size=8,
        dtype=torch.float32,
        seed=101,
    )
    drafter_full = InklingMtpDrafter.from_safetensors(
        mtp_path,
        embed_weight=embed_w,
        lm_head=lm_head_w,
        device="cpu",
        dtype=torch.float32,
        vocab_size=drafter_inc.config.vocab_size,
        sliding_window_size=8,
    )

    g = torch.Generator().manual_seed(202)
    total_len = 14
    tapped = torch.randn((1, total_len, 4, drafter_inc.config.hidden_size), generator=g)
    anchor_tok = 17

    # Incremental: prefill 5 tokens, then +3, then +1, then +5 (crossing sliding_window=8).
    drafter_inc.append_context(tapped[:, :5])
    drafter_inc.append_context(tapped[:, 5:8])
    drafter_inc.append_context(tapped[:, 8:9])
    ids_inc, probs_inc = drafter_inc.draft_step(
        anchor_tok, tapped[:, 9:total_len], num_draft_tokens=7, temperature=0.0
    )

    # Full recompute in one shot.
    drafter_full.reset()
    ids_full, probs_full = drafter_full.draft_step(
        anchor_tok, tapped, num_draft_tokens=7, temperature=0.0
    )

    assert drafter_inc.context_len == total_len
    assert drafter_full.context_len == total_len
    assert ids_inc == ids_full
    max_diff = float((probs_inc - probs_full).abs().max().item())
    assert max_diff < 1e-4, f"Incremental vs full recompute max diff {max_diff} >= 1e-4"

    # Drafting must not mutate context_len (repeated draft at same context is idempotent).
    ids_inc2, probs_inc2 = drafter_inc.draft_step(
        anchor_tok, None, num_draft_tokens=7, temperature=0.0
    )
    assert drafter_inc.context_len == total_len
    assert ids_inc2 == ids_inc
    assert torch.allclose(probs_inc2, probs_inc, atol=1e-6)


def test_crop_rollback_parity_after_rejected_drafts(tmp_path: Path) -> None:
    """Cropping back after rejected draft tokens must restore bit-exact parity."""
    drafter_rb, embed_w, lm_head_w, mtp_path = _make_drafter_fixture(
        tmp_path,
        sliding_window_size=12,
        dtype=torch.float32,
        seed=303,
    )
    drafter_clean = InklingMtpDrafter.from_safetensors(
        mtp_path,
        embed_weight=embed_w,
        lm_head=lm_head_w,
        device="cpu",
        dtype=torch.float32,
        vocab_size=drafter_rb.config.vocab_size,
        sliding_window_size=12,
    )

    g = torch.Generator().manual_seed(404)
    h = drafter_rb.config.hidden_size
    prefix = torch.randn((1, 6, 4, h), generator=g)
    rejected_tail = torch.randn((1, 5, 4, h), generator=g)
    accepted_new = torch.randn((1, 3, 4, h), generator=g)

    # Append prefix + rejected_tail, then roll back via crop(6), then append accepted_new.
    drafter_rb.append_context(prefix)
    drafter_rb.append_context(rejected_tail)
    assert drafter_rb.context_len == 11
    drafter_rb.crop(6)
    assert drafter_rb.context_len == 6
    drafter_rb.append_context(accepted_new)
    assert drafter_rb.context_len == 9
    ids_rb, probs_rb = drafter_rb.draft_step(23, None, num_draft_tokens=8, temperature=0.0)

    # Clean reference that never saw rejected_tail.
    drafter_clean.append_context(torch.cat((prefix, accepted_new), dim=1))
    ids_clean, probs_clean = drafter_clean.draft_step(23, None, num_draft_tokens=8, temperature=0.0)

    assert ids_rb == ids_clean
    max_diff = float((probs_rb - probs_clean).abs().max().item())
    assert max_diff < 1e-5, f"Crop rollback max diff {max_diff} >= 1e-5"


def test_local_sliding_window_vs_global_layer(tmp_path: Path) -> None:
    """Local layers (0, 2) respect sliding_window_size; global layer 1 attends to full context."""
    drafter, _, _, _ = _make_drafter_fixture(
        tmp_path, sliding_window_size=4, dtype=torch.float32, seed=505
    )
    g = torch.Generator().manual_seed(606)
    h = drafter.config.hidden_size
    tapped_a = torch.randn((1, 10, 4, h), generator=g)
    tapped_b = tapped_a.clone()
    # Perturb positions 0..3 (strictly outside sliding_window=4 from ctx_len=10).
    tapped_b[:, :4] = torch.randn((1, 4, 4, h), generator=g) * 5.0

    # Check layer 0 (local) output is identical for tapped_a vs tapped_b.
    drafter.reset()
    drafter.append_context(tapped_a)
    k0_a = drafter._ctx_k_bufs[0][:, :, :10, :].clone()
    v0_a = drafter._ctx_v_bufs[0][:, :, :10, :].clone()
    k1_a = drafter._ctx_k_bufs[1][:, :, :10, :].clone()
    v1_a = drafter._ctx_v_bufs[1][:, :, :10, :].clone()

    drafter.reset()
    drafter.append_context(tapped_b)
    k0_b = drafter._ctx_k_bufs[0][:, :, :10, :].clone()
    v0_b = drafter._ctx_v_bufs[0][:, :, :10, :].clone()
    k1_b = drafter._ctx_k_bufs[1][:, :, :10, :].clone()
    v1_b = drafter._ctx_v_bufs[1][:, :, :10, :].clone()

    x = torch.randn((1, 5, h), generator=g)
    pos = torch.arange(10, 15, dtype=torch.long)

    out_local_a = drafter.layers[0](x, pos, k0_a, v0_a, drafter.rope)
    out_local_b = drafter.layers[0](x, pos, k0_b, v0_b, drafter.rope)
    assert torch.allclose(out_local_a, out_local_b, atol=1e-6)

    out_global_a = drafter.layers[1](x, pos, k1_a, v1_a, drafter.rope)
    out_global_b = drafter.layers[1](x, pos, k1_b, v1_b, drafter.rope)
    assert not torch.allclose(out_global_a, out_global_b, atol=1e-4)


def test_single_request_draft_step_greedy_and_stochastic(tmp_path: Path) -> None:
    """Verify single-request draft_step for both T=0.0 (greedy) and T=1.0 (stochastic)."""
    drafter, _, _, _ = _make_drafter_fixture(tmp_path, dtype=torch.float32, seed=707)
    g = torch.Generator().manual_seed(808)
    tapped = torch.randn((1, 7, 4, drafter.config.hidden_size), generator=g)
    drafter.append_context(tapped)

    # T = 0.0 (greedy)
    ids_g1, probs_g1 = drafter.draft_step(5, None, num_draft_tokens=8, temperature=0.0)
    ids_g2, probs_g2 = drafter.draft_step(5, None, num_draft_tokens=8, temperature=0.0)
    assert len(ids_g1) == 8
    assert tuple(probs_g1.shape) == (8, drafter.config.vocab_size)
    assert ids_g1 == ids_g2
    assert torch.allclose(probs_g1, probs_g2, atol=1e-6)
    assert torch.allclose(probs_g1.sum(dim=-1), torch.ones(8), atol=1e-5)
    assert probs_g1.argmax(dim=-1).tolist() == ids_g1

    # T = 1.0 (stochastic, reproducible with identical RNG seed)
    rng1 = torch.Generator().manual_seed(1337)
    rng2 = torch.Generator().manual_seed(1337)
    ids_s1, probs_s1 = drafter.draft_step(5, None, num_draft_tokens=8, temperature=1.0, top_p=0.9, rng=rng1)
    ids_s2, probs_s2 = drafter.draft_step(5, None, num_draft_tokens=8, temperature=1.0, top_p=0.9, rng=rng2)
    assert len(ids_s1) == 8
    assert tuple(probs_s1.shape) == (8, drafter.config.vocab_size)
    assert ids_s1 == ids_s2
    assert torch.allclose(probs_s1, probs_s2, atol=1e-6)
    assert torch.allclose(probs_s1.sum(dim=-1), torch.ones(8), atol=1e-5)
    for k, tid in enumerate(ids_s1):
        assert 0 <= tid < drafter.config.vocab_size
        assert float(probs_s1[k, tid].item()) > 0.0


def test_batched_draft_batch_b8_matches_single_request(tmp_path: Path) -> None:
    """Batched draft_batch (B=8) must match 8 independent single-request draft_step runs."""
    drafter_b, embed_w, lm_head_w, mtp_path = _make_drafter_fixture(
        tmp_path,
        sliding_window_size=6,
        dtype=torch.float32,
        seed=909,
    )
    drafter_s = InklingMtpDrafter.from_safetensors(
        mtp_path,
        embed_weight=embed_w,
        lm_head=lm_head_w,
        device="cpu",
        dtype=torch.float32,
        vocab_size=drafter_b.config.vocab_size,
        sliding_window_size=6,
    )

    bsz = 8
    ctx_len = 10
    k_draft = 4
    g = torch.Generator().manual_seed(1010)
    tapped_b = torch.randn((bsz, ctx_len, 4, drafter_b.config.hidden_size), generator=g)
    anchors = torch.randint(0, drafter_b.config.vocab_size, (bsz,), generator=g)

    # Incremental batched append (first 6, then remaining 4 inside draft_batch).
    drafter_b.append_context(tapped_b[:, :6])
    batch_ids, batch_probs = drafter_b.draft_batch(
        anchors, tapped_b[:, 6:], num_draft_tokens=k_draft, temperature=0.0
    )
    assert tuple(batch_ids.shape) == (bsz, k_draft)
    assert tuple(batch_probs.shape) == (bsz, k_draft, drafter_b.config.vocab_size)

    for b in range(bsz):
        drafter_s.reset()
        s_ids, s_probs = drafter_s.draft_step(
            int(anchors[b].item()),
            tapped_b[b : b + 1],
            num_draft_tokens=k_draft,
            temperature=0.0,
        )
        assert batch_ids[b].tolist() == s_ids, f"Mismatch at batch index {b}"
        diff = float((batch_probs[b] - s_probs).abs().max().item())
        assert diff < 1e-4, f"Batch prob mismatch at row {b}: {diff}"

    # Verify stochastic T=1.0 batched drafting produces valid distributions and step-0 parity.
    rng_b = torch.Generator().manual_seed(2026)
    batch_ids_t1, batch_probs_t1 = drafter_b.draft_batch(
        anchors, None, num_draft_tokens=k_draft, temperature=1.0, top_p=0.95, rng=rng_b
    )
    assert tuple(batch_ids_t1.shape) == (bsz, k_draft)
    assert torch.allclose(batch_probs_t1.sum(dim=-1), torch.ones((bsz, k_draft)), atol=1e-5)
    for b in range(bsz):
        drafter_s.reset()
        _, s_probs_t1 = drafter_s.draft_step(
            int(anchors[b].item()),
            tapped_b[b : b + 1],
            num_draft_tokens=k_draft,
            temperature=1.0,
            top_p=0.95,
            rng=torch.Generator().manual_seed(77),
        )
        assert torch.allclose(batch_probs_t1[b, 0], s_probs_t1[0], atol=1e-4)


def test_quantize_4bit_and_bf16_smoke(tmp_path: Path) -> None:
    """Verify optional 4-bit backbone quantization and BF16 execution."""
    drafter_q4, _, _, _ = _make_drafter_fixture(
        tmp_path,
        dtype=torch.bfloat16,
        seed=1111,
        quantize_4bit=True,
    )
    assert drafter_q4.layers[0].self_attn.q_proj.quantized_4bit is True
    assert drafter_q4.layers[0].mlp.gate_proj.quantized_4bit is True

    g = torch.Generator().manual_seed(1212)
    tapped = torch.randn((1, 5, 4, drafter_q4.config.hidden_size), generator=g).to(torch.bfloat16)
    ids, probs = drafter_q4.draft_step(3, tapped, num_draft_tokens=7, temperature=0.0)
    assert len(ids) == 7
    assert torch.isfinite(probs).all()
    assert torch.allclose(probs.sum(dim=-1), torch.ones(7), atol=1e-3)


def test_speculator_adapter_runner_integration(tmp_path: Path) -> None:
    """Verify InklingMtpSpeculatorAdapter propose_route / verify_and_update / observe_accepted / reset."""
    drafter, _, _, _ = _make_drafter_fixture(tmp_path, dtype=torch.float32, seed=1313)
    adapter = InklingMtpSpeculatorAdapter(drafter, max_draft_tokens=6)

    assert adapter.needs_hidden_tap is True
    assert adapter.target_tap_indices == (5, 23, 41, 48)
    assert adapter.target_layer_ids == (5, 23, 41, 48)

    g = torch.Generator().manual_seed(1414)
    h = drafter.config.hidden_size
    v = drafter.config.vocab_size

    # Simulate HybridFastDecodeRunner prefill taps (tuple of 4 tensors [1, P, H] + final norm hidden).
    prompt_len = 5
    taps = tuple(torch.randn((1, prompt_len, h), generator=g) for _ in range(4))
    final_norm_h = torch.randn((1, prompt_len, h), generator=g)
    adapter.reset()
    adapter.observe_tokens([1, 2, 3, 4, 5, 6], hidden=final_norm_h, target_features=taps, target_visits=taps)
    assert drafter.context_len == prompt_len

    # Propose route (greedy).
    prop = adapter.propose_route(last_token=6, max_k=5, temperature=0.0)
    assert prop.tier == 3
    assert prop.source == "inkling_mtp"
    assert len(prop.draft_tokens) == 5
    assert prop.verify_m == 6

    # Construct target logits that accept the first 3 drafted tokens and diverge on token 4.
    tgt_logits = torch.full((6, v), -10.0)
    for idx in range(3):
        tgt_logits[idx, prop.draft_tokens[idx]] = 10.0
    mismatch_tok = (prop.draft_tokens[3] + 1) % v
    tgt_logits[3, mismatch_tok] = 10.0

    ver = adapter.verify_and_update(prop, tgt_logits, target_kv_len_before=prompt_len, temperature=0.0)
    assert ver.n_accepted == 3
    assert ver.accepted_tokens == prop.draft_tokens[:3]
    assert ver.next_token == mismatch_tok
    assert ver.accepted_path_indices == [0, 1, 2, 3]

    # Observe accepted 4 positions (anchor + 3 accepted) with kept_h [1, 1, H] like HybridFastDecodeRunner.
    kept_taps = tuple(torch.randn((1, 4, h), generator=g) for _ in range(4))
    kept_h = torch.randn((1, 1, h), generator=g)
    adapter.observe_tokens(ver.emitted_tokens, hidden=kept_h, target_features=kept_taps, target_visits=kept_taps)
    assert drafter.context_len == prompt_len + 4

    # Stochastic T=1.0 proposal + lossless verification.
    rng = torch.Generator().manual_seed(1515)
    prop_s = adapter.propose_route(last_token=ver.next_token, max_k=4, temperature=1.0, top_p=0.95, rng=rng)
    assert len(prop_s.draft_tokens) == 4
    assert all(not d.is_point_mass for d in prop_s.draft_dists)
    rand_logits = torch.randn((5, v), generator=g)
    ver_s = adapter.verify_and_update(
        prop_s,
        rand_logits,
        target_kv_len_before=drafter.context_len,
        temperature=1.0,
        top_p=0.95,
        rng=rng,
    )
    assert 0 <= ver_s.n_accepted <= 4
    assert 0 <= ver_s.next_token < v

    # Direct observe_accepted rollback + SpeculatorProtocol propose().
    extra_taps = tuple(torch.randn((1, 3, h), generator=g) for _ in range(4))
    adapter.observe_accepted(1, new_seq_len=6, accepted_tapped_hiddens=extra_taps)
    assert drafter.context_len == 9
    toks_proto, meta_proto = adapter.propose(last_token=ver_s.next_token, max_k=3)
    assert len(toks_proto) == 3
    assert meta_proto["source"] == "inkling_mtp"

    st = adapter.stats()
    assert st["steps"] == 3
    assert st["context_len"] == 9
    adapter.reset()
    assert drafter.context_len == 0


def test_draft_block_uses_full_trained_block_size(tmp_path: Path) -> None:
    """Drafting k < block_size - 1 must run full block_size bidirectional attention and slice 1..k."""
    drafter, _, _, _ = _make_drafter_fixture(tmp_path, dtype=torch.float32, seed=1717)
    g = torch.Generator().manual_seed(1818)
    tapped = torch.randn((1, 6, 4, drafter.config.hidden_size), generator=g)
    drafter.append_context(tapped)

    ids_k7, probs_k7 = drafter.draft_step(9, None, num_draft_tokens=7, temperature=0.0)
    ids_k2, probs_k2 = drafter.draft_step(9, None, num_draft_tokens=2, temperature=0.0)

    assert ids_k2 == ids_k7[:2]
    assert torch.allclose(probs_k2, probs_k7[:2], atol=1e-5)


def test_section_1b_cell_mtp_t0_and_t1_with_padded_vocab_and_embed_norm(tmp_path: Path) -> None:
    """Exercise _run_section_1b_cell at T=0.0 and T=1.0 with real InklingMtpDrafter, padded vocab, and _NormedEmbedding."""
    from benchmarks.bench_inkling2_mini import (
        VARIANT_SPECS,
        _NormedEmbedding,
        _SyntheticInkling2Mini,
        _SyntheticTokenizer,
        _run_section_1b_cell,
        _try_load_inkling_mtp_drafter,
    )
    from benchmarks.frontier_showdown_protocol import ShowdownCell

    model = _SyntheticInkling2Mini(seed=17).to(device="cpu", dtype=torch.float32)
    hidden = int(model.config.hidden_size)
    padded_vocab = int(model.config.vocab_size)
    unpadded_vocab = padded_vocab - 6

    norm_w = torch.linspace(0.75, 1.25, hidden, dtype=torch.float32)
    model.model.embed_tokens = _NormedEmbedding(
        model.model.embed_tokens.weight.detach().clone(),
        norm_weight=norm_w,
        eps=1e-6,
    )
    model.eval()

    sd = _build_synthetic_mtp_state_dict(
        hidden_size=hidden,
        num_layers=3,
        num_heads=4,
        num_kv_heads=2,
        head_dim=hidden // 4,
        intermediate_size=hidden * 2,
        padded_vocab_size=padded_vocab,
        markov_rank=16,
        dtype=torch.float32,
        seed=2121,
    )
    mtp_path = tmp_path / "mtp.safetensors"
    safetensors_save_file(sd, str(mtp_path))
    cfg_payload = {
        "text_config": {
            "unpadded_vocab_size": unpadded_vocab,
            "final_logit_softcapping": 30.0,
        },
        "mtp_config": {
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "local_layer_ids": [0, 2],
            "sliding_window_size": 128,
            "block_size": 8,
            "target_layer_ids": [5, 23, 41, 48],
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg_payload), encoding="utf-8")

    meta = {"snap_dir": str(tmp_path), "mtp_safetensors": str(mtp_path)}
    loaded = _try_load_inkling_mtp_drafter(
        model,
        meta=meta,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert isinstance(loaded, InklingMtpDrafter)
    assert loaded._shared_embed_norm is not None
    assert torch.allclose(loaded._shared_embed_norm.cpu(), norm_w, atol=1e-6)
    assert loaded.config.vocab_size == unpadded_vocab

    tok = _SyntheticTokenizer(vocab_size=padded_vocab, eos_token_id=None)
    variant = VARIANT_SPECS["Native-NVFP4-MX8"]

    cell_t0 = ShowdownCell(
        cell_id="test_mtp_t0",
        section="1B",
        model="Inkling-2-Mini",
        engine="MATE",
        variant=variant.name,
        hw_tier="cpu_smoke",
        spec_method="DSpark+Suffix",
        spec_width=4,
        context_depth=32,
        workload="chat",
        temperature=0.0,
    )
    out_t0 = _run_section_1b_cell(
        cell_t0,
        model=model,
        tokenizer=tok,
        variant=variant,
        device=torch.device("cpu"),
        synthetic=True,
        warmup=1,
        trials=1,
        seed=23,
        meta=meta,
    )
    assert out_t0.status == "ok"
    assert out_t0.telemetry["mtp_drafter_loaded"] is True
    assert out_t0.telemetry["tier_counts"].get("inkling_mtp", 0) > 0
    assert out_t0.quality.lossless_verified is True
    assert out_t0.quality.greedy_token_match_rate == 1.0

    cell_t1 = ShowdownCell(
        cell_id="test_mtp_t1",
        section="1B",
        model="Inkling-2-Mini",
        engine="MATE",
        variant=variant.name,
        hw_tier="cpu_smoke",
        spec_method="DSpark+Suffix",
        spec_width=4,
        context_depth=32,
        workload="chat",
        temperature=1.0,
    )
    out_t1 = _run_section_1b_cell(
        cell_t1,
        model=model,
        tokenizer=tok,
        variant=variant,
        device=torch.device("cpu"),
        synthetic=True,
        warmup=1,
        trials=1,
        seed=23,
        meta=meta,
    )
    assert out_t1.status == "ok"
    assert out_t1.telemetry["mtp_drafter_loaded"] is True
    assert out_t1.telemetry["t1_samples"] > 0
    assert out_t1.telemetry["t1_tv_distance"] < 0.1
    assert out_t1.quality.t1_ks_pvalue is not None


def test_live_inkling_loader_sconv_and_interleaved_w13_route_scale(tmp_path: Path) -> None:
    """Verify [4, H_kv*D] static_w sconv loading and interleaved w13 + route_scale + softcap MoE loading."""
    from benchmarks.bench_inkling2_mini import (
        _SafetensorsShardReader,
        _build_inkling_moe_layer,
        _build_inkling_sconv_wiring,
    )
    from mate.cuda_ext._ops_moe import moe_activation_mul, moe_route_topk
    from mate.mlx_import import dequantize_nvfp4

    g = torch.Generator().manual_seed(3131)
    hidden = 32
    inter = 16
    n_exp = 4
    top_k = 2
    n_kv = 2
    head_dim = 8

    static_w = torch.randn((4, n_kv * head_dim), generator=g, dtype=torch.float32)
    gate_w = torch.randn((n_exp, hidden), generator=g, dtype=torch.float32) * 0.2
    gate_b = torch.randn((n_exp,), generator=g, dtype=torch.float32) * 0.1

    w13_packed = torch.randint(0, 256, (n_exp, 2 * inter, hidden // 2), generator=g, dtype=torch.uint8)
    w13_scale = torch.full((n_exp, 2 * inter, hidden // 16), 0x38, dtype=torch.uint8)
    w2_packed = torch.randint(0, 256, (n_exp, hidden, inter // 2), generator=g, dtype=torch.uint8)
    w2_scale = torch.full((n_exp, hidden, inter // 16), 0x38, dtype=torch.uint8)

    shard_path = tmp_path / "model.safetensors"
    safetensors_save_file(
        {
            "model.llm.layers.0.attn.k_sconv.static_w": static_w,
            "model.llm.layers.0.mlp.gate.weight": gate_w,
            "model.llm.layers.0.mlp.gate.e_score_correction_bias": gate_b,
            "model.llm.layers.0.mlp.experts.w13_weight": w13_packed,
            "model.llm.layers.0.mlp.experts.w13_weight_scale": w13_scale,
            "model.llm.layers.0.mlp.experts.w2_weight": w2_packed,
            "model.llm.layers.0.mlp.experts.w2_weight_scale": w2_scale,
        },
        str(shard_path),
    )

    reader = _SafetensorsShardReader(tmp_path)
    try:
        proj, taps = _build_inkling_sconv_wiring(
            reader,
            "model.llm.layers.0.attn.k_sconv",
            hidden_size=hidden,
            num_kv_heads=n_kv,
            head_dim=head_dim,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        assert proj is None
        assert taps is not None
        assert tuple(taps.shape) == (n_kv, head_dim, 4)
        assert torch.allclose(taps, static_w.transpose(0, 1).view(n_kv, head_dim, 4), atol=1e-6)

        moe = _build_inkling_moe_layer(
            reader,
            0,
            hidden_size=hidden,
            inter_size=inter,
            num_experts=n_exp,
            top_k=top_k,
            expert_bits=4,
            trellis_depth=1,
            seed=7,
            device=torch.device("cpu"),
            dtype=torch.float32,
            scoring_func="sigmoid",
            use_native_nvfp4=True,
            route_scale=8.0,
            act_kind=3,
            gate_cap=4.0,
            up_cap=25.0,
            interleaved_w13=True,
        )
    finally:
        reader.close()

    assert moe.route_scale == 8.0
    assert moe.act_kind == 3
    assert moe.gate_cap == 4.0
    assert moe.up_cap == 25.0
    assert moe.router_bias is not None

    x = torch.randn((1, 2, hidden), generator=g, dtype=torch.float32)
    y_got = moe(x)

    # Compute exact reference with interleaved rows (0::2 = gate, 1::2 = up) and route_scale=8.0.
    x2d = x.reshape(-1, hidden)
    topk_ids, topk_weights = moe_route_topk(
        torch.nn.functional.linear(x2d, gate_w),
        top_k,
        routing_mode=1,
        router_bias=gate_b,
        route_scale=8.0,
        renorm=True,
    )
    y_ref = torch.zeros_like(x2d)
    for m in range(x2d.shape[0]):
        for k_i in range(top_k):
            eid = int(topk_ids[m, k_i].item())
            w13_f = dequantize_nvfp4(w13_packed[eid], w13_scale[eid], torch.tensor(1.0))
            w2_f = dequantize_nvfp4(w2_packed[eid], w2_scale[eid], torch.tensor(1.0))
            gu = torch.nn.functional.linear(x2d[m : m + 1], w13_f)
            act = moe_activation_mul(
                gu[:, 0::2],
                gu[:, 1::2],
                act_kind=3,
                gate_cap=4.0,
                up_cap=25.0,
            )
            y_ref[m] += torch.nn.functional.linear(act, w2_f)[0] * float(topk_weights[m, k_i].item())

    assert torch.allclose(y_got.reshape_as(y_ref), y_ref, atol=1e-5)


def test_drafter_clears_draft_graphs_on_lm_head_swap_and_refresh(tmp_path: Path) -> None:
    """Verify switching _shared_lm_head or refreshing derived weights invalidates cached _draft_graphs."""
    drafter, _emb, _lm, _mtp_path = _make_drafter_fixture(tmp_path, seed=709)
    drafter.capture_draft_graph(batch_size=1, block_len=5, max_ctx_len=32, num_draft_tokens=4)
    assert len(drafter._draft_graphs) == 1

    # refresh_derived_weights() must drop captured graphs (prevents dangling folded/lm_head pointers).
    drafter.refresh_derived_weights()
    assert len(drafter._draft_graphs) == 0

    # Re-capture and replace _shared_lm_head directly (e.g. swapping FP8 runner lm_head).
    drafter.capture_draft_graph(batch_size=1, block_len=5, max_ctx_len=32, num_draft_tokens=4)
    assert len(drafter._draft_graphs) == 1
    new_w = torch.randn((drafter.config.vocab_size, drafter.config.hidden_size), dtype=torch.bfloat16) * 0.05
    new_lm = nn.Linear(drafter.config.hidden_size, drafter.config.vocab_size, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        new_lm.weight.copy_(new_w)
    drafter._shared_lm_head = new_lm
    assert len(drafter._draft_graphs) == 0
    # Confirm _shared_lm_head is not registered as a child module.
    assert "_shared_lm_head" not in drafter._modules


def test_softcap_gumbel_sample_fallback_and_stochastic_static_draft(tmp_path: Path) -> None:
    """Verify _softcap_gumbel_sample fallback with strided views, inv_temp_gpu, step counter, and static T=1.0 draft."""
    from mate.inkling_mtp import _softcap_gumbel_sample

    torch.manual_seed(808)
    bsz, k_steps, vocab = 3, 4, 64
    raw_logits = torch.randn((bsz, vocab), dtype=torch.bfloat16) * 12.0
    out_logits_3d = torch.empty((bsz, k_steps, vocab), dtype=torch.bfloat16)
    out_tokens_2d = torch.empty((bsz, k_steps), dtype=torch.int64)
    step_ctr = torch.zeros((1,), dtype=torch.int64)

    used_cuda = _softcap_gumbel_sample(
        raw_logits,
        softcap=30.0,
        temperature=1.0,
        seed=42,
        step_counter=step_ctr,
        out_tokens=out_tokens_2d[:, 1],
        out_softcapped_logits=out_logits_3d[:, 1, :],
    )
    assert used_cuda is False
    assert int(step_ctr[0].item()) == 1
    expected_capped = (torch.tanh(raw_logits.float() / 30.0) * 30.0).to(torch.bfloat16)
    assert torch.equal(out_logits_3d[:, 1, :], expected_capped)
    assert int(out_tokens_2d[:, 1].min().item()) >= 0
    assert int(out_tokens_2d[:, 1].max().item()) < vocab

    # Identical (seed, step_counter) must reproduce identical samples on CPU fallback.
    step_ctr_dup = torch.zeros((1,), dtype=torch.int64)
    out_tok_dup = torch.empty((bsz,), dtype=torch.int64)
    out_lg_dup = torch.empty((bsz, vocab), dtype=torch.bfloat16)
    _softcap_gumbel_sample(
        raw_logits,
        softcap=30.0,
        temperature=1.0,
        seed=42,
        step_counter=step_ctr_dup,
        out_tokens=out_tok_dup,
        out_softcapped_logits=out_lg_dup,
    )
    assert torch.equal(out_tok_dup, out_tokens_2d[:, 1])

    # Sharp inv_temp_gpu (very low temperature) must match exact argmax of softcapped logits.
    inv_temp_sharp = torch.tensor([1e4], dtype=torch.float32)
    out_tok_sharp = torch.empty((bsz,), dtype=torch.int64)
    out_lg_sharp = torch.empty((bsz, vocab), dtype=torch.float32)
    _softcap_gumbel_sample(
        raw_logits,
        softcap=30.0,
        temperature=1.0,
        seed=42,
        step_counter=step_ctr,
        out_tokens=out_tok_sharp,
        out_softcapped_logits=out_lg_sharp,
        inv_temp_gpu=inv_temp_sharp,
    )
    assert int(step_ctr[0].item()) == 2
    picked_vals = out_lg_sharp[torch.arange(bsz), out_tok_sharp]
    assert torch.equal(picked_vals, out_lg_sharp.amax(dim=-1))

    # Exercise InklingMtpDrafter static stochastic path + reset_gpu zeroing in_step_counter.
    drafter, _emb, _lm, _mtp_path = _make_drafter_fixture(tmp_path, dtype=torch.float32, seed=809)
    state = drafter.capture_draft_graph(batch_size=2, block_len=5, max_ctx_len=32, num_draft_tokens=4)
    assert state.in_inv_temp.shape == (1,)
    assert state.in_step_counter.shape == (1,)
    assert int(state.in_step_counter[0].item()) == 0

    g = torch.Generator().manual_seed(810)
    taps = torch.randn((2, 6, 4, drafter.config.hidden_size), generator=g)
    drafter.append_context_gpu(taps, expected_batch=2)

    anchor = torch.tensor([3, 7], dtype=torch.int64)
    pos_t = torch.tensor([6, 6], dtype=torch.int32)
    draft_ids, draft_logits = drafter.draft_block_gpu(
        anchor, pos_t=pos_t, num_draft_tokens=4, block_len=5, temperature=1.0
    )
    assert draft_ids.shape == (2, 4)
    assert draft_logits.shape == (2, 4, drafter.config.vocab_size)
    assert torch.isfinite(draft_logits).all()
    assert int(draft_ids.min().item()) >= 0
    assert int(draft_ids.max().item()) < drafter.config.vocab_size

    # Also invoke _execute_static_stochastic directly (graph capture body) and verify step counter advances & resets.
    state.in_anchor_ids.copy_(anchor)
    state.in_pos_t.copy_(pos_t.to(state.in_pos_t.dtype))
    state.in_inv_temp.fill_(1.0)
    drafter._execute_static_stochastic(state, with_tap_ingest=False)
    assert int(state.in_step_counter[0].item()) == 4
    assert torch.isfinite(state.out_draft_logits).all()

    drafter.reset_gpu()
    assert int(state.in_step_counter[0].item()) == 0



