"""Unit tests for Wave 2B HybridFastDecodeRunner enhancements (M3, D6, M1)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from mate.hybrid_decode import HybridFastDecodeRunner


def _make_tiny_qwen35_runner(*, max_seq_len: int = 64) -> HybridFastDecodeRunner:
    transformers_q35 = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    cfg_mod = pytest.importorskip("transformers.models.qwen3_5.configuration_qwen3_5")

    torch.manual_seed(0)
    cfg = cfg_mod.Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        partial_rotary_factor=0.25,
    )
    model = transformers_q35.Qwen3_5ForCausalLM(cfg).eval()
    return HybridFastDecodeRunner(
        model,
        max_seq_len=max_seq_len,
        kv_mode="fp16",
        use_cuda_graph=False,
        use_screened_head=False,
    )


def _make_tiny_gemma4_runner(*, max_seq_len: int = 64) -> HybridFastDecodeRunner:
    transformers_g4 = pytest.importorskip("transformers.models.gemma4_unified.modeling_gemma4_unified")
    cfg_mod = pytest.importorskip("transformers.models.gemma4_unified.configuration_gemma4_unified")

    torch.manual_seed(0)
    cfg = cfg_mod.Gemma4UnifiedTextConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        global_head_dim=32,
        num_global_key_value_heads=2,
        attention_k_eq_v=True,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention"],
        final_logit_softcapping=30.0,
    )
    model = transformers_g4.Gemma4UnifiedForCausalLM(cfg).eval()
    return HybridFastDecodeRunner(
        model,
        max_seq_len=max_seq_len,
        kv_mode="fp16",
        use_cuda_graph=False,
        use_screened_head=False,
    )


def test_gdn_checkpoint_export_restore_preserves_addresses_and_exact_logits() -> None:
    runner = _make_tiny_qwen35_runner(max_seq_len=64)
    assert runner.has_gdn_layers is True

    prompt = torch.tensor([[5, 11, 23, 42, 7, 19]], dtype=torch.long)
    runner.prefill(prompt)

    rec_ptrs = {k: v.data_ptr() for k, v in runner._gdn_rec_states.items()}
    conv_ptrs = {k: v.data_ptr() for k, v in runner._gdn_conv_states.items()}
    ckpt_conv_ptrs = {k: v.data_ptr() for k, v in runner._gdn_ckpt_conv_states.items()}

    ckpt = runner.export_gdn_checkpoint(to_cpu_pinned=True)
    assert ckpt["has_gdn"] is True
    assert ckpt["num_gdn_layers"] == 3
    assert ckpt["seq_len"] == 6
    assert ckpt["kv_seq_len"] == 6

    # Advance runner by 2 tokens and record reference logits at turn boundary.
    next_tok = torch.tensor([[31]], dtype=torch.long)
    ref_logits_1 = runner.decode_one(next_tok, 6).clone()
    _ = runner.decode_one(torch.tensor([[17]], dtype=torch.long), 7)
    assert runner._seq_len == 8

    # Mutate GDN state further to ensure restore truly overwrites every buffer.
    for v in runner._gdn_rec_states.values():
        v.add_(123.0)
    for v in runner._gdn_conv_states.values():
        v.add_(45.0)

    runner.restore_gdn_checkpoint(ckpt)

    # Static tensor addresses must remain identical (CUDA-Graph safe).
    assert {k: v.data_ptr() for k, v in runner._gdn_rec_states.items()} == rec_ptrs
    assert {k: v.data_ptr() for k, v in runner._gdn_conv_states.items()} == conv_ptrs
    assert {k: v.data_ptr() for k, v in runner._gdn_ckpt_conv_states.items()} == ckpt_conv_ptrs

    assert runner._seq_len == 6
    if runner._uniform_kv is not None:
        assert runner._uniform_kv.seq_len == 6
    for k, saved_rec in ckpt["gdn_rec_states"].items():
        assert torch.equal(runner._gdn_rec_states[k], saved_rec)
    for k, saved_conv in ckpt["gdn_conv_states"].items():
        assert torch.equal(runner._gdn_conv_states[k], saved_conv)

    # Decoding from restored boundary must match original logits exactly.
    restored_logits_1 = runner.decode_one(next_tok, 6)
    assert torch.allclose(restored_logits_1, ref_logits_1, atol=1e-5, rtol=1e-5)


def test_gdn_checkpoint_mid_tape_roundtrip() -> None:
    runner = _make_tiny_qwen35_runner(max_seq_len=64)
    runner.prefill(torch.tensor([[1, 2, 3, 4]], dtype=torch.long))
    # verify_tokens writes into ReplaySSM tape without folding.
    runner.verify_tokens(torch.tensor([[5, 6]], dtype=torch.long), start_pos=4)
    assert runner._gdn_tape_len == 2

    ckpt = runner.export_gdn_checkpoint(to_cpu_pinned=False)
    assert ckpt["gdn_tape_len"] == 2
    assert "gdn_tape_qkv" in ckpt

    # Clobber tape and seq_len, then restore.
    for v in runner._gdn_tape_qkv.values():
        v.zero_()
    runner._seq_len = 0
    runner._gdn_tape_len = 0

    runner.restore_gdn_checkpoint(ckpt)
    assert runner._seq_len == 6
    assert runner._gdn_tape_len == 2
    for k, saved_t in ckpt["gdn_tape_qkv"].items():
        assert torch.equal(runner._gdn_tape_qkv[k][:, :2, :], saved_t)


def test_non_gdn_m_graphs_keyed_by_m_cap_h_and_tap_sig(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _make_tiny_gemma4_runner(max_seq_len=64)
    assert runner.has_gdn_layers is False
    runner.set_tap_layers([0])

    replayed: list[tuple[int, bool, tuple[int, ...]]] = []

    class _FakeGraph:
        def __init__(self, key: tuple[int, bool, tuple[int, ...]]) -> None:
            self.key = key

        def replay(self) -> None:
            replayed.append(self.key)

    def _register_fake(m: int, cap_h: bool, tap_sig: tuple[int, ...]) -> tuple[int, bool, tuple[int, ...]]:
        mkey = (m, cap_h, tap_sig)
        runner._m_graphs[mkey] = _FakeGraph(mkey)
        runner._m_static_inputs[mkey] = {
            "token_ids": torch.zeros((1, m), dtype=torch.long),
            "pos_vec": torch.zeros((m,), dtype=torch.long),
            "seq_len_vec": torch.zeros((m,), dtype=torch.long),
        }
        runner._m_static_logits[mkey] = torch.full((1, m, 128), float(m) + (0.5 if cap_h else 0.0))
        if cap_h:
            runner._m_static_taps[mkey] = (
                torch.full((1, m, 128), 2.0),
                (torch.full((1, m, 128), 3.0),),
                torch.full((1, m, 128), 4.0),
            )
        return mkey

    k_nocap = _register_fake(2, False, ())
    captured_calls: list[tuple[int, bool]] = []

    def _fake_capture_m(m: int, *, capture_hidden: bool = False) -> None:
        captured_calls.append((m, capture_hidden))
        tap_sig = tuple(sorted(runner._resolve_tap_layers())) if capture_hidden else ()
        _register_fake(m, capture_hidden, tap_sig)

    monkeypatch.setattr(runner, "_capture_m_graph", _fake_capture_m)
    runner.use_cuda_graph = True

    # Standard verify (capture_hidden=False) replays k_nocap.
    out_nocap = runner.verify_tokens(torch.tensor([[1, 2]]), start_pos=0, capture_hidden=False)
    assert replayed == [k_nocap]
    assert torch.allclose(out_nocap, torch.full((1, 2, 128), 2.0))

    # Speculative verify (capture_hidden=True) lazily captures & replays (2, True, (0,)) without clobbering k_nocap.
    out_cap = runner.verify_tokens(torch.tensor([[1, 2]]), start_pos=2, capture_hidden=True)
    assert captured_calls == [(2, True)]
    assert replayed[-1] == (2, True, (0,))
    assert k_nocap in runner._m_graphs
    assert torch.allclose(out_cap, torch.full((1, 2, 128), 2.5))
    assert runner._last_hidden_tap is not None and torch.allclose(runner._last_hidden_tap, torch.full((1, 2, 128), 2.0))
    assert runner._last_pre_norm_hidden_tap is not None and torch.allclose(
        runner._last_pre_norm_hidden_tap, torch.full((1, 2, 128), 4.0)
    )
    assert len(runner._last_layer_taps) == 1

    # Single-token fallback (m=1, capture_hidden=True) also lazily captures & replays (1, True, (0,)).
    _ = runner.verify_tokens(torch.tensor([[3]]), start_pos=4, capture_hidden=True)
    assert captured_calls[-1] == (1, True)
    assert replayed[-1] == (1, True, (0,))
    assert runner.captured_graph_widths == [1, 2]


def test_gdn_verify_graphs_supports_m1_with_capture_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _make_tiny_qwen35_runner(max_seq_len=64)
    runner.set_tap_layers([1])
    runner.prefill(torch.tensor([[1, 2, 3]], dtype=torch.long))

    captured: list[tuple[int, bool, bool]] = []
    replayed: list[tuple[int, bool, bool, tuple[int, ...]]] = []

    class _FakeGDNGraph:
        def __init__(self, gkey: tuple[int, bool, bool, tuple[int, ...]]) -> None:
            self.gkey = gkey

        def replay(self) -> None:
            replayed.append(self.gkey)

    def _fake_capture_gdn(m: int, r4_short: bool = True, capture_hidden: bool = False) -> None:
        captured.append((m, r4_short, capture_hidden))
        tap_sig = tuple(sorted(runner._resolve_tap_layers())) if capture_hidden else ()
        gkey = (m, bool(r4_short), bool(capture_hidden), tap_sig)
        runner._gdn_verify_graphs[gkey] = _FakeGDNGraph(gkey)
        runner._gdn_verify_static_inputs[gkey] = {
            "token_ids": torch.zeros((1, m), dtype=torch.long),
            "start_pos": torch.zeros((1,), dtype=torch.long),
            "pos_vec": torch.zeros((m,), dtype=torch.long),
            "tree_mask_bits": torch.zeros((m,), dtype=torch.int32),
            "chain_mask_bits": torch.tensor([(1 << (i + 1)) - 1 for i in range(m)], dtype=torch.int32),
            "parent_idx": torch.zeros((m,), dtype=torch.int32),
            "tape_len": torch.zeros((1,), dtype=torch.int32),
            "arange_b": torch.arange(m, dtype=torch.long),
            "tape_write_idx": torch.arange(m, dtype=torch.long),
        }
        runner._gdn_verify_static_logits[gkey] = torch.full((1, m, 128), 7.0)
        if capture_hidden:
            runner._gdn_verify_static_taps[gkey] = (
                torch.full((1, m, 128), 1.5),
                (torch.full((1, m, 128), 2.5),),
                torch.full((1, m, 128), 3.5),
            )

    monkeypatch.setattr(runner, "_can_capture_gdn_verify_graph", lambda: True)
    monkeypatch.setattr(runner, "_capture_gdn_verify_graph", _fake_capture_gdn)

    out = runner.verify_tokens(torch.tensor([[9]]), start_pos=3, capture_hidden=True)
    assert captured == [(1, True, True)]
    assert replayed == [(1, True, True, (1,))]
    assert out.shape == (1, 1, 128)
    assert runner._last_hidden_tap is not None and runner._last_hidden_tap.shape == (1, 1, 128)
    assert runner._last_pre_norm_hidden_tap is not None and torch.allclose(
        runner._last_pre_norm_hidden_tap, torch.full((1, 1, 128), 3.5)
    )
    assert runner.captured_graph_widths == [1]


def test_pre_norm_hidden_tap_matches_final_norm_and_mtp_attachment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _make_tiny_qwen35_runner(max_seq_len=64)

    # Prefill capture_hidden populates both pre-norm and post-norm hidden taps.
    runner.prefill(torch.tensor([[4, 8, 12, 16]], dtype=torch.long), capture_hidden=True)
    assert runner._last_hidden_tap is not None
    assert runner._last_pre_norm_hidden_tap is not None
    assert runner._last_pre_norm_hidden_tap.shape == runner._last_hidden_tap.shape == (1, 4, 128)
    with torch.no_grad():
        re_normed = runner._norm(runner._last_pre_norm_hidden_tap)
    assert torch.allclose(re_normed, runner._last_hidden_tap, atol=1e-5, rtol=1e-5)

    # Eager verify_tokens capture_hidden also populates pre-norm and post-norm taps.
    runner.verify_tokens(torch.tensor([[20, 24]], dtype=torch.long), start_pos=4, capture_hidden=True)
    assert runner._last_hidden_tap is not None
    assert runner._last_pre_norm_hidden_tap is not None
    assert runner._last_pre_norm_hidden_tap.shape == (1, 2, 128)
    with torch.no_grad():
        re_normed_v = runner._norm(runner._last_pre_norm_hidden_tap)
    assert torch.allclose(re_normed_v, runner._last_hidden_tap, atol=1e-5, rtol=1e-5)

    # attach_native_mtp_drafter returns False when mtp_drafter.safetensors is absent.
    assert runner.attach_native_mtp_drafter(tmp_path) is False

    # Create dummy mtp_drafter.safetensors and mock NativeMTPDrafter.from_safetensors.
    mtp_file = tmp_path / "mtp_drafter.safetensors"
    mtp_file.write_bytes(b"")

    import mate.speculative as spec_mod

    seen_calls: list[tuple[str, dict[str, Any]]] = []

    class _FakeDrafter:
        pre_norm_hidden = True
        needs_hidden_tap = True

    def _fake_from_safetensors(path: str, *, quantize_4bit: bool = True, **kwargs: Any) -> Any:
        seen_calls.append((path, {"quantize_4bit": quantize_4bit, **kwargs}))
        return _FakeDrafter()

    monkeypatch.setattr(spec_mod.NativeMTPDrafter, "from_safetensors", staticmethod(_fake_from_safetensors), raising=False)

    assert runner.attach_native_mtp_drafter(tmp_path, quantize_4bit=True) is True
    assert len(seen_calls) == 1
    assert seen_calls[0][0] == str(mtp_file)
    assert seen_calls[0][1]["quantize_4bit"] is True
    assert runner._native_mtp_drafter is not None
    assert runner._draft_router is not None
    assert runner._want_pre_norm_hidden(runner._draft_router) is True
    assert runner._want_pre_norm_hidden(SimpleNamespace(pre_norm_hidden=False)) is False
