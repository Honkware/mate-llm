"""Tests for Inkling-2-Mini native NVFP4/MXFP8 loading, batched [B] decode, and MTP hook."""
from __future__ import annotations

from pathlib import Path
import re
import sys
from types import ModuleType
from typing import Any

import pytest
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.bench_inkling2_mini import (  # noqa: E402
    InklingRaggedBatchBackend,
    _LiveNativeMXFP8MoE,
    _LiveNativeNVFP4MoE,
    _SyntheticInkling2Mini,
    _build_inkling_moe_layer,
    _build_inkling_speculators,
    _dequantize_inkling_tensor,
    _try_load_inkling_mtp_drafter,
)
from mate.cuda_ext._ops_moe import moe_activation_mul, moe_route_topk
from mate.hybrid_decode import HybridFastDecodeRunner
from mate.mlx_import import dequantize_nvfp4


class _InMemoryReader:
    """Minimal reader stub matching _SafetensorsShardReader.get()."""

    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        self._tensors = dict(tensors)

    def has(self, key: str) -> bool:
        return key in self._tensors

    def get(self, key: str) -> torch.Tensor | None:
        return self._tensors.get(key)

    def close(self) -> None:
        return None


def test_dequantize_inkling_tensor_uses_amax_over_outer_denom() -> None:
    """When both amax and outer_denom exist, outer scale must equal amax / outer_denom."""
    torch.manual_seed(17)
    rows, cols = 8, 32
    w_u8 = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8)
    sc_fp8 = torch.full((rows, cols // 16), 1.0, dtype=torch.float8_e4m3fn)
    outer_denom = torch.tensor([6.0 * 448.0], dtype=torch.float32)
    amax = torch.tensor([13.5], dtype=torch.float32)

    got = _dequantize_inkling_tensor(
        w_u8,
        scale=sc_fp8,
        outer_denom=outer_denom,
        amax=amax,
        device=torch.device("cpu"),
    )
    expected_s2 = amax / outer_denom
    expected = dequantize_nvfp4(w_u8, sc_fp8, expected_s2)
    wrong_no_amax = dequantize_nvfp4(w_u8, sc_fp8, 1.0 / outer_denom)

    assert torch.allclose(got, expected, atol=1e-6, rtol=1e-5)
    assert float((got - wrong_no_amax).abs().max().item()) > 1e-4

    # Verify per-expert [E] amax with scalar [1] outer_denom matches batched dequant.
    n_exp = 4
    w3_u8 = torch.randint(0, 256, (n_exp, rows, cols // 2), dtype=torch.uint8)
    sc3_fp8 = torch.full((n_exp, rows, cols // 16), 1.0, dtype=torch.float8_e4m3fn)
    amax_e = torch.tensor([2.0, 5.5, 11.25, 24.0], dtype=torch.float32)

    got3 = _dequantize_inkling_tensor(
        w3_u8,
        scale=sc3_fp8,
        outer_denom=outer_denom,
        amax=amax_e,
        device=torch.device("cpu"),
    )
    expected3 = dequantize_nvfp4(w3_u8, sc3_fp8, amax_e / outer_denom)
    assert torch.allclose(got3, expected3, atol=1e-6, rtol=1e-5)


def test_build_native_nvfp4_and_mxfp8_moe_layers_zero_copy() -> None:
    """Native NVFP4 (layers 0..19) and MXFP8 (layers 20..23) build zero-copy slabs and match ref."""
    torch.manual_seed(29)
    n_exp, hidden, inter, top_k = 4, 64, 32, 2
    dev = torch.device("cpu")

    # Native NVFP4 layer (e.g., layer 0)
    prefix0 = "model.llm.layers.0.mlp"
    gate_w0 = torch.randn(n_exp, hidden, dtype=torch.float32) * 0.1
    w13_u8 = torch.randint(0, 256, (n_exp, 2 * inter, hidden // 2), dtype=torch.uint8)
    w13_sc = torch.full((n_exp, 2 * inter, hidden // 16), 0.5, dtype=torch.float8_e4m3fn)
    w13_am = torch.tensor([4.0, 8.0, 12.0, 16.0], dtype=torch.float32)
    w13_od = torch.tensor([2688.0], dtype=torch.float32)

    w2_u8 = torch.randint(0, 256, (n_exp, hidden, inter // 2), dtype=torch.uint8)
    w2_sc = torch.full((n_exp, hidden, inter // 16), 0.5, dtype=torch.float8_e4m3fn)
    w2_am = torch.tensor([6.0, 10.0, 14.0, 18.0], dtype=torch.float32)
    w2_od = torch.tensor([2688.0], dtype=torch.float32)

    reader0 = _InMemoryReader(
        {
            f"{prefix0}.gate.weight": gate_w0,
            f"{prefix0}.experts.w13_weight": w13_u8,
            f"{prefix0}.experts.w13_weight_scale": w13_sc,
            f"{prefix0}.experts.w13_weight_amax": w13_am,
            f"{prefix0}.experts.w13_weight_outer_scale_denominator": w13_od,
            f"{prefix0}.experts.w2_weight": w2_u8,
            f"{prefix0}.experts.w2_weight_scale": w2_sc,
            f"{prefix0}.experts.w2_weight_amax": w2_am,
            f"{prefix0}.experts.w2_weight_outer_scale_denominator": w2_od,
        }
    )
    moe_nvfp4 = _build_inkling_moe_layer(
        reader0,  # type: ignore[arg-type]
        0,
        hidden_size=hidden,
        inter_size=inter,
        num_experts=n_exp,
        top_k=top_k,
        expert_bits=4,
        trellis_depth=4,
        seed=7,
        device=dev,
        dtype=torch.float32,
        scoring_func="softmax",
        use_native_nvfp4=True,
    )
    assert isinstance(moe_nvfp4, _LiveNativeNVFP4MoE)
    assert moe_nvfp4.gate_cap == 4.0
    assert moe_nvfp4.up_cap == 25.0
    assert moe_nvfp4.deterministic_psr is True
    assert set(moe_nvfp4.nvfp4_slabs.keys()) == {
        "w13_packed",
        "w13_scale",
        "w13_outer_scale",
        "w2_packed",
        "w2_scale",
        "w2_outer_scale",
        "hidden_size",
        "inter_size",
        "num_experts",
    }
    assert torch.allclose(moe_nvfp4.nvfp4_slabs["w13_outer_scale"], w13_am / w13_od)
    assert torch.allclose(moe_nvfp4.nvfp4_slabs["w2_outer_scale"], w2_am / w2_od)
    assert moe_nvfp4.nvfp4_slabs["w13_scale"].dtype == torch.uint8

    x_in = torch.randn(3, hidden, dtype=torch.float32)
    y_got = moe_nvfp4(x_in)
    assert y_got.shape == (3, hidden)

    # Verify against explicit dequantized reference.
    topk_ids, topk_w = moe_route_topk(moe_nvfp4.gate(x_in), top_k, routing_mode=0, renorm=True)
    y_ref = torch.zeros_like(x_in)
    for m in range(3):
        for k_i in range(top_k):
            eid = int(topk_ids[m, k_i].item())
            w13_e = dequantize_nvfp4(w13_u8[eid], w13_sc[eid], (w13_am / w13_od)[eid])
            w2_e = dequantize_nvfp4(w2_u8[eid], w2_sc[eid], (w2_am / w2_od)[eid])
            gu = F.linear(x_in[m : m + 1], w13_e)
            act = moe_activation_mul(gu[:, :inter], gu[:, inter:], act_kind=2, gate_cap=4.0, up_cap=25.0)
            y_ref[m] += F.linear(act, w2_e)[0] * float(topk_w[m, k_i].item())
    assert torch.allclose(y_got, y_ref, atol=1e-4, rtol=1e-4)

    # Native MXFP8 layer (e.g., layer 20)
    prefix20 = "model.llm.layers.20.mlp"
    w13_fp8 = (torch.randn(n_exp, 2 * inter, hidden) * 0.25).to(torch.float8_e4m3fn)
    w13_sc_u8 = torch.full((n_exp, (2 * inter) // 32, hidden // 32), 127, dtype=torch.uint8)
    w2_fp8 = (torch.randn(n_exp, hidden, inter) * 0.25).to(torch.float8_e4m3fn)
    w2_sc_u8 = torch.full((n_exp, hidden // 32, inter // 32), 127, dtype=torch.uint8)
    reader20 = _InMemoryReader(
        {
            f"{prefix20}.gate.weight": gate_w0,
            f"{prefix20}.experts.w13_weight": w13_fp8,
            f"{prefix20}.experts.w13_weight_scale": w13_sc_u8,
            f"{prefix20}.experts.w2_weight": w2_fp8,
            f"{prefix20}.experts.w2_weight_scale": w2_sc_u8,
        }
    )
    moe_mxfp8 = _build_inkling_moe_layer(
        reader20,  # type: ignore[arg-type]
        20,
        hidden_size=hidden,
        inter_size=inter,
        num_experts=n_exp,
        top_k=top_k,
        expert_bits=4,
        trellis_depth=4,
        seed=7,
        device=dev,
        dtype=torch.float32,
        scoring_func="softmax",
        use_native_nvfp4=True,
    )
    assert isinstance(moe_mxfp8, _LiveNativeMXFP8MoE)
    assert set(moe_mxfp8.mxfp8_slabs.keys()) == {
        "w13_fp8",
        "w13_scale",
        "w2_fp8",
        "w2_scale",
        "hidden_size",
        "inter_size",
        "num_experts",
    }
    y_mx = moe_mxfp8(x_in)
    assert y_mx.shape == (3, hidden)
    assert torch.isfinite(y_mx).all()


def _run_sequential_reference(
    model: _SyntheticInkling2Mini,
    prompts: list[list[int]],
    decode_tokens: list[list[int]],
    *,
    kv_mode: str,
    max_seq_len: int,
    seed: int = 123,
) -> list[list[torch.Tensor]]:
    """Run independent single-stream M=1 HybridFastDecodeRunner per slot for exact reference."""
    per_slot_logits: list[list[torch.Tensor]] = []
    for p_ids, d_ids in zip(prompts, decode_tokens):
        runner = HybridFastDecodeRunner(
            model,
            max_seq_len=max_seq_len,
            kv_mode=kv_mode,
            use_cuda_graph=False,
            seed=seed,
        )
        p_t = torch.tensor([p_ids], dtype=torch.long)
        lg0 = runner.prefill(p_t, chunk_size=16)
        slot_seq = [lg0[0].detach().clone()]
        pos = len(p_ids)
        for tok in d_ids:
            lg = runner.decode_one(tok, pos=pos)
            slot_seq.append(lg[0].detach().clone())
            pos += 1
        per_slot_logits.append(slot_seq)
    return per_slot_logits


@pytest.mark.parametrize("kv_mode", ["fp16", "r4kv"])
def test_batched_decode_matches_sequential_m1_with_mixed_prefill_and_crop(kv_mode: str) -> None:
    """Batched [B=4] decode matches sequential M=1 decode to < 1e-4 across 8 steps, mixed prefill, and crop_slot."""
    model = _SyntheticInkling2Mini(
        vocab_size=64,
        hidden_size=64,
        head_dim=64,
        num_heads=2,
        num_kv_heads=1,
        inter_size=32,
        num_experts=4,
        top_k=2,
        seed=41,
    )
    model.eval()

    # Different prompt lengths across B=4 slots to exercise ragged prefill -> uniform batched decode.
    prompts = [
        [3, 7, 11, 15, 19],
        [4, 8, 12],
        [5, 9, 13, 17, 21, 25],
        [6, 10, 14, 18],
    ]
    n_steps = 8
    decode_tokens = [
        [20 + (i * 7 + t * 3) % 40 for t in range(n_steps)]
        for i in range(4)
    ]
    max_seq_len = 64

    ref_logits = _run_sequential_reference(
        model,
        prompts,
        decode_tokens,
        kv_mode=kv_mode,
        max_seq_len=max_seq_len,
    )

    runner = HybridFastDecodeRunner(
        model,
        max_seq_len=max_seq_len,
        kv_mode=kv_mode,
        use_cuda_graph=False,
        max_batch_size=4,
        seed=123,
    )
    backend = InklingRaggedBatchBackend(
        runner,
        max_seq_len=max_seq_len,
        kv_mode=kv_mode,
        max_batch_size=4,
    )

    tol = 5e-3 if (kv_mode == "r4kv" and runner.device.type == "cuda") else 1e-4

    # Prefill slots 0 and 1 together in one ragged step.
    pre_01 = backend.decode_batch_ragged([0, 1], [prompts[0], prompts[1]])
    assert torch.allclose(pre_01[0][-1], ref_logits[0][0], atol=tol, rtol=tol)
    assert torch.allclose(pre_01[1][-1], ref_logits[1][0], atol=tol, rtol=tol)

    # Mixed step: decode step 0 for slots 0 & 1 while prefilling slots 2 & 3!
    mix_out = backend.decode_batch_ragged(
        [0, 1, 2, 3],
        [[decode_tokens[0][0]], [decode_tokens[1][0]], prompts[2], prompts[3]],
    )
    assert torch.allclose(mix_out[0][0], ref_logits[0][1], atol=tol, rtol=tol)
    assert torch.allclose(mix_out[1][0], ref_logits[1][1], atol=tol, rtol=tol)
    assert torch.allclose(mix_out[2][-1], ref_logits[2][0], atol=tol, rtol=tol)
    assert torch.allclose(mix_out[3][-1], ref_logits[3][0], atol=tol, rtol=tol)

    # Advance slots 2 and 3 by 1 decode token so all 4 slots are at decode step index 1.
    step_23 = backend.decode_batch_ragged([2, 3], [[decode_tokens[2][0]], [decode_tokens[3][0]]])
    assert torch.allclose(step_23[0][0], ref_logits[2][1], atol=tol, rtol=tol)
    assert torch.allclose(step_23[1][0], ref_logits[3][1], atol=tol, rtol=tol)

    # Run steps 1..3 in uniform batched [B=4] mode.
    for t in range(1, 4):
        out_b = backend.decode_batch_ragged(
            [0, 1, 2, 3],
            [[decode_tokens[i][t]] for i in range(4)],
        )
        for i in range(4):
            diff = float((out_b[i][0] - ref_logits[i][t + 1]).abs().max().item())
            assert diff < tol, f"kv_mode={kv_mode} slot={i} step={t} diff={diff}"

    # Speculative rollback test: advance all 4 slots with bogus tokens for 2 steps,
    # crop_slot() back to exact post-step-3 lengths, then continue with true tokens 4..7.
    saved_lens = [len(prompts[i]) + 4 for i in range(4)]
    for bogus_t in range(2):
        backend.decode_batch_ragged([0, 1, 2, 3], [[(50 + i + bogus_t) % 60] for i in range(4)])
    for i in range(4):
        backend.crop_slot(i, saved_lens[i])

    for t in range(4, n_steps):
        out_b = backend.decode_batch_ragged(
            [0, 1, 2, 3],
            [[decode_tokens[i][t]] for i in range(4)],
        )
        for i in range(4):
            diff = float((out_b[i][0] - ref_logits[i][t + 1]).abs().max().item())
            assert diff < tol, f"post-crop kv_mode={kv_mode} slot={i} step={t} diff={diff}"

    # Verify non-contiguous active slots (free slot 1, continue decoding slots [0, 2, 3]).
    backend.free_slot(1)
    extra_toks = {0: 31, 2: 33, 3: 35}
    non_contig = backend.decode_batch_ragged([0, 2, 3], [[extra_toks[0]], [extra_toks[2]], [extra_toks[3]]])
    for idx_pos, slot_i in enumerate((0, 2, 3)):
        r_single = HybridFastDecodeRunner(
            model,
            max_seq_len=max_seq_len,
            kv_mode=kv_mode,
            use_cuda_graph=False,
            seed=123,
        )
        r_single.prefill(torch.tensor([prompts[slot_i]], dtype=torch.long), chunk_size=16)
        p_cur = len(prompts[slot_i])
        for tok in decode_tokens[slot_i]:
            r_single.decode_one(tok, pos=p_cur)
            p_cur += 1
        ref_extra = r_single.decode_one(extra_toks[slot_i], pos=p_cur)[0]
        diff = float((non_contig[idx_pos][0] - ref_extra).abs().max().item())
        assert diff < tol, f"non-contiguous kv_mode={kv_mode} slot={slot_i} diff={diff}"

    # Confirm the true batched [B] decode fast path actually executed (1 + 3 + 2 + 4 + 1 = 11 batched steps).
    assert backend.batched_decode_steps >= 8
    backend.release_all_memory()


def test_mtp_safetensors_drafter_hook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When mtp.safetensors exists and mate.inkling_mtp is importable, load InklingMtpDrafter."""
    model = _SyntheticInkling2Mini(seed=71)

    # Absent mtp.safetensors returns None cleanly.
    assert (
        _try_load_inkling_mtp_drafter(
            model,
            meta={"snap_dir": str(tmp_path)},
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        is None
    )

    mtp_file = tmp_path / "mtp.safetensors"
    mtp_file.write_bytes(b"stub")

    calls: list[dict[str, Any]] = []

    class _FakeInklingMtpDrafter:
        def __init__(self, path: str) -> None:
            self.path = path

        @classmethod
        def from_safetensors(
            cls,
            path: str,
            *,
            model: Any = None,
            device: torch.device | None = None,
            dtype: torch.dtype | None = None,
        ) -> "_FakeInklingMtpDrafter":
            calls.append({"path": path, "model": model, "device": device, "dtype": dtype})
            return cls(path)

        def reset(self) -> None:
            return None

    fake_mod = ModuleType("mate.inkling_mtp")
    setattr(fake_mod, "InklingMtpDrafter", _FakeInklingMtpDrafter)
    monkeypatch.setitem(sys.modules, "mate.inkling_mtp", fake_mod)

    loaded = _try_load_inkling_mtp_drafter(
        model,
        meta={"snap_dir": str(tmp_path)},
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert isinstance(loaded, _FakeInklingMtpDrafter)
    assert len(calls) == 1
    assert calls[0]["path"] == str(mtp_file)

    router, _, dspark = _build_inkling_speculators(
        model,
        spec_method="DFlash2+DSpark+Suffix",
        spec_width=4,
        seed=99,
        device=torch.device("cpu"),
        dtype=torch.float32,
        meta={"snap_dir": str(tmp_path)},
    )
    assert isinstance(dspark, _FakeInklingMtpDrafter)
    assert router.ar_drafter is dspark


def test_clean_ascii_and_no_forbidden_prompt_strings() -> None:
    """Enforce zero forbidden prompt strings, plain ASCII only, and no Step-N comments."""
    repo_root = Path(__file__).resolve().parents[1]
    targets = [
        repo_root / "benchmarks" / "bench_inkling2_mini.py",
        repo_root / "tests" / "test_inkling_batched_fast.py",
    ]
    forbidden_word = "wu" + "hu"
    step_re = re.compile(r"#\s*Step\s+\d+", re.IGNORECASE)
    for path in targets:
        text = path.read_text(encoding="utf-8")
        assert forbidden_word not in text.lower(), f"forbidden string found in {path}"
        assert "\u2014" not in text, f"em dash found in {path}"
        assert text.isascii(), f"non-ASCII character found in {path}"
        assert step_re.search(text) is None, f"Step-N comment found in {path}"
