from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from loom.double_hadamard import DoubleHadamardTrellisLinear, build_dense_signed_hadamard
from loom.hf import export_quantized_model, quantize_model
from loom.linear import TrellisLinear
from loom.moe import RoleQuantPolicy
from loom.quantize import TILE_LEN, load_checkpoint
from loom.scale_tune import (
    ScaleTunableTrellisLinear,
    ScaleTuneReport,
    _TunableTrellisLinearFn,
    _decode_tile_indices_torch,
    cache_reference_logits,
    tune_quantized_scales,
)


def _dense_differentiable_trellis_forward(
    x: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    layer: TrellisLinear,
) -> torch.Tensor:
    """Pure PyTorch differentiable reference for y = x @ W(tile_scales, lut_f32)^T."""
    orig_shape = x.shape
    x2d = x.reshape(-1, layer.in_features).to(torch.float32)
    if layer.padded_in > layer.in_features:
        x_pad = F.pad(x2d, (0, layer.padded_in - layer.in_features))
    else:
        x_pad = x2d

    v_mat = build_dense_signed_hadamard(layer.signs_in.cpu(), layer.subspace_dim).to(
        device=x.device, dtype=torch.float32
    )
    # Forward FWHT applies x_rot = (x_pad * signs_in) @ H = x_pad @ V^T.
    x_rot = x_pad @ v_mat.T

    tile_rows = TILE_LEN // layer.subspace_dim
    n_groups = layer.padded_in // layer.subspace_dim
    n_blocks = (layer.out_features + tile_rows - 1) // tile_rows
    n_tiles = n_blocks * n_groups

    fold, pos = _decode_tile_indices_torch(
        layer.packed, 0, n_tiles, layer.bits, layer.trellis_depth, layer.a0, layer.a1
    )
    vals = lut_f32[fold]
    w_unit = torch.where(pos, -vals, vals)
    w_tiles = w_unit * tile_scales.unsqueeze(1)
    w_rot = (
        w_tiles.view(n_blocks, n_groups, tile_rows, layer.subspace_dim)
        .permute(0, 2, 1, 3)
        .reshape(n_blocks * tile_rows, layer.padded_in)[: layer.out_features]
    )
    y = x_rot @ w_rot.T
    return y.reshape(*orig_shape[:-1], layer.out_features)


def _make_tiny_llama(seed: int = 42, hidden_size: int = 128) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    return LlamaForCausalLM(cfg).eval()


def _make_token_batches(
    seed: int = 123, n_batches: int = 3, batch_size: int = 2, seq_len: int = 16, vocab_size: int = 256
) -> list[dict[str, torch.Tensor]]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return [
        {"input_ids": torch.randint(0, vocab_size, (batch_size, seq_len), generator=gen)}
        for _ in range(n_batches)
    ]


@pytest.mark.parametrize(
    "in_features,out_features,expected_b",
    [
        (100, 130, 64),   # B=64 with both input and output row padding
        (192, 64, 64),    # B=64 aligned
        (256, 128, 128),  # B=128 aligned
        (256, 131, 128),  # B=128 with odd output row padding
    ],
)
@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("tune_lut", [False, True])
def test_tunable_fn_exact_gradients_vs_dense_autograd(
    in_features: int,
    out_features: int,
    expected_b: int,
    bits: int,
    tune_lut: bool,
):
    torch.manual_seed(100 + in_features + out_features + bits * 7 + int(tune_lut))
    lin = nn.Linear(in_features, out_features, bias=False)
    base = TrellisLinear.from_linear(lin, bits=bits, trellis_depth=10, seed=bits + in_features)
    assert base.subspace_dim == expected_b

    # Include a zero-scale tile to verify exact gradient without division by zero.
    base.tile_scales[0] = 0.0

    x_data = torch.randn(2, 3, in_features, dtype=torch.float32)
    dy = torch.randn(2, 3, out_features, dtype=torch.float32)

    # Custom _TunableTrellisLinearFn path.
    x_fn = x_data.clone().requires_grad_(True)
    scales_fn = base.tile_scales.detach().clone().requires_grad_(True)
    lut_fn = base.lut_f32.detach().clone().requires_grad_(tune_lut)

    y_fn = _TunableTrellisLinearFn.apply(
        x_fn,
        scales_fn,
        lut_fn,
        base.packed,
        base.signs_in,
        base.out_features,
        base.in_features,
        base.padded_in,
        base.bits,
        base.trellis_depth,
        base.a0,
        base.a1,
        base.subspace_dim,
        tune_lut,
    )
    loss_fn = (y_fn * dy).sum()
    loss_fn.backward()

    # Pure PyTorch dense-autograd reference.
    x_ref = x_data.clone().requires_grad_(True)
    scales_ref = base.tile_scales.detach().clone().requires_grad_(True)
    lut_ref = base.lut_f32.detach().clone().requires_grad_(tune_lut)
    y_ref = _dense_differentiable_trellis_forward(x_ref, scales_ref, lut_ref, base)
    loss_ref = (y_ref * dy).sum()
    loss_ref.backward()

    assert torch.allclose(y_fn.detach(), y_ref.detach(), atol=1e-4, rtol=1e-4)
    assert x_fn.grad is not None and x_ref.grad is not None
    assert torch.allclose(x_fn.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
    assert scales_fn.grad is not None and scales_ref.grad is not None
    assert torch.isfinite(scales_fn.grad).all()
    assert torch.allclose(scales_fn.grad, scales_ref.grad, atol=1e-4, rtol=1e-4)

    if tune_lut:
        assert lut_fn.grad is not None and lut_ref.grad is not None
        assert torch.allclose(lut_fn.grad, lut_ref.grad, atol=1e-4, rtol=1e-4)
    else:
        assert lut_fn.grad is None


@pytest.mark.parametrize("subspace_in,out_dim,expected_b", [(64, 36, 64), (128, 34, 128)])
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_tunable_fn_finite_difference_gradcheck(subspace_in: int, out_dim: int, expected_b: int, bits: int):
    torch.manual_seed(77 + subspace_in + bits)
    lin = nn.Linear(subspace_in, out_dim, bias=False)
    base = TrellisLinear.from_linear(lin, bits=bits, trellis_depth=10, seed=bits + 11)
    assert base.subspace_dim == expected_b

    x0 = torch.randn(3, subspace_in, dtype=torch.float32)
    s0 = base.tile_scales.detach().clone()
    l0 = base.lut_f32.detach().clone()
    dy = torch.randn(3, out_dim, dtype=torch.float32)

    def eval_scalar(x_t: torch.Tensor, s_t: torch.Tensor, l_t: torch.Tensor) -> float:
        with torch.no_grad():
            y = _TunableTrellisLinearFn.apply(
                x_t,
                s_t,
                l_t,
                base.packed,
                base.signs_in,
                base.out_features,
                base.in_features,
                base.padded_in,
                base.bits,
                base.trellis_depth,
                base.a0,
                base.a1,
                base.subspace_dim,
                True,
            )
            return float((y * dy).sum().item())

    x_req = x0.clone().requires_grad_(True)
    s_req = s0.clone().requires_grad_(True)
    l_req = l0.clone().requires_grad_(True)
    y = _TunableTrellisLinearFn.apply(
        x_req,
        s_req,
        l_req,
        base.packed,
        base.signs_in,
        base.out_features,
        base.in_features,
        base.padded_in,
        base.bits,
        base.trellis_depth,
        base.a0,
        base.a1,
        base.subspace_dim,
        True,
    )
    (y * dy).sum().backward()

    eps = 1e-2

    # Check every tile_scale entry via central finite differences.
    num_ds = torch.zeros_like(s0)
    for i in range(s0.numel()):
        sp = s0.clone()
        sm = s0.clone()
        sp[i] += eps
        sm[i] -= eps
        num_ds[i] = (eval_scalar(x0, sp, l0) - eval_scalar(x0, sm, l0)) / (2.0 * eps)
    assert s_req.grad is not None
    assert torch.allclose(s_req.grad, num_ds, atol=2e-3, rtol=2e-3)

    # Check every LUT entry via central finite differences.
    num_dl = torch.zeros_like(l0)
    for i in range(l0.numel()):
        lp = l0.clone()
        lm = l0.clone()
        lp[i] += eps
        lm[i] -= eps
        num_dl[i] = (eval_scalar(x0, s0, lp) - eval_scalar(x0, s0, lm)) / (2.0 * eps)
    assert l_req.grad is not None
    assert torch.allclose(l_req.grad, num_dl, atol=2e-3, rtol=2e-3)

    # Check a representative slice of input activations dx via central finite differences.
    x_flat = x0.reshape(-1)
    dx_flat = x_req.grad.reshape(-1)
    for idx in range(0, x_flat.numel(), max(1, x_flat.numel() // 16)):
        xp = x_flat.clone()
        xm = x_flat.clone()
        xp[idx] += eps
        xm[idx] -= eps
        num_g = (eval_scalar(xp.view_as(x0), s0, l0) - eval_scalar(xm.view_as(x0), s0, l0)) / (
            2.0 * eps
        )
        assert abs(float(dx_flat[idx].item()) - num_g) <= 2e-3 + 2e-3 * abs(num_g)


def test_wrapper_sync_to_base_trellis_and_double_hadamard():
    torch.manual_seed(31)
    lin = nn.Linear(128, 96, bias=True)
    x = torch.randn(2, 5, 128, dtype=torch.float32)

    # Direct TrellisLinear wrapper with tune_lut=True.
    base = TrellisLinear.from_linear(lin, bits=3, trellis_depth=10, seed=1)
    bytes_before = base.weight_bytes()
    packed_before = base.packed.clone()
    signs_before = base.signs_in.clone()

    wrap = ScaleTunableTrellisLinear(base, tune_lut=True)
    with torch.no_grad():
        wrap.tile_scales.mul_(1.15)
        wrap.lut_f32.add_(0.03)
    y_wrapped = wrap(x).detach()
    wrap.sync_to_base()

    assert base.weight_bytes() == bytes_before
    assert torch.equal(base.packed, packed_before)
    assert torch.equal(base.signs_in, signs_before)
    assert torch.allclose(base.tile_scales, wrap.tile_scales.detach(), atol=1e-6)
    assert torch.allclose(base.lut_f32, wrap.lut_f32.detach(), atol=1e-6)
    assert torch.allclose(
        base.lut_i8.to(torch.float32) * base.i8_scale,
        base.lut_f32,
        atol=base.i8_scale + 1e-5,
    )
    assert torch.allclose(base(x).detach(), y_wrapped, atol=1e-5, rtol=1e-5)

    # Direct DoubleHadamardTrellisLinear wrapper.
    dh = DoubleHadamardTrellisLinear.from_linear(lin, bits=2, trellis_depth=10, seed=2)
    dh_bytes_before = dh.weight_bytes()
    dh_packed_before = dh.inner.packed.clone()
    dh_signs_out_before = dh.signs_out.clone()

    dh_wrap = ScaleTunableTrellisLinear(dh, tune_lut=False)
    with torch.no_grad():
        dh_wrap.tile_scales.mul_(0.9)
    y_dh_wrap = dh_wrap(x).detach()
    dh_wrap.sync_to_base()

    assert dh.weight_bytes() == dh_bytes_before
    assert torch.equal(dh.inner.packed, dh_packed_before)
    assert torch.equal(dh.signs_out, dh_signs_out_before)
    assert torch.allclose(dh(x).detach(), y_dh_wrap, atol=1e-5, rtol=1e-5)


def test_cache_reference_logits_fp16_cpu_temperature_and_topk():
    ref = _make_tiny_llama(seed=11)
    batches = _make_token_batches(seed=12, n_batches=2, batch_size=2, seq_len=10)

    cached_t1 = cache_reference_logits(ref, batches, temperature=1.0)
    cached_t2 = cache_reference_logits(ref, batches, temperature=2.0)
    cached_topk = cache_reference_logits(ref, batches, temperature=1.0, top_k=16)

    assert len(cached_t1) == len(batches)
    for idx, batch in enumerate(batches):
        lp1 = cached_t1[idx]
        lp2 = cached_t2[idx]
        lpk = cached_topk[idx]

        assert lp1.device == torch.device("cpu")
        assert lp1.dtype == torch.float16
        assert lp1.shape == (2, 10, 256)

        with torch.no_grad():
            raw = ref(**batch).logits.to(torch.float32)
        expected_t1 = F.log_softmax(raw, dim=-1).to(torch.float16)
        expected_t2 = F.log_softmax(raw / 2.0, dim=-1).to(torch.float16)
        assert torch.allclose(lp1, expected_t1, atol=1e-3, rtol=1e-3)
        assert torch.allclose(lp2, expected_t2, atol=1e-3, rtol=1e-3)

        finite_counts = torch.isfinite(lpk).sum(dim=-1)
        assert torch.all(finite_counts == 16)
        probs_k = torch.where(torch.isfinite(lpk), torch.exp(lpk.float()), torch.zeros_like(lpk.float()))
        assert torch.allclose(probs_k.sum(dim=-1), torch.ones(2, 10), atol=5e-3)

    # Free reference model before tuning and verify top-k cached KL tuning works cleanly.
    q_model = copy.deepcopy(ref)
    del ref
    quantize_model(q_model, policy=RoleQuantPolicy(dense_bits=2, trellis_depth=10), seed=3)
    rep = tune_quantized_scales(
        q_model,
        batches,
        ref_log_probs=cached_topk,
        steps=10,
        lr=2e-2,
    )
    assert rep.kl_end < rep.kl_start
    assert rep.kl_reduction_pct > 15.0


@pytest.mark.parametrize("bits", [2, 3])
def test_end_to_end_tiny_llama_scale_tune_and_export(bits: int, tmp_path: Path):
    ref_model = _make_tiny_llama(seed=42)
    batches = _make_token_batches(seed=99, n_batches=3, batch_size=2, seq_len=16)

    ref_log_probs = cache_reference_logits(ref_model, batches, temperature=1.0)

    q_model = copy.deepcopy(ref_model)
    quantize_model(
        q_model,
        policy=RoleQuantPolicy(dense_bits=bits, trellis_depth=10),
        seed=0,
    )

    # Snapshot original TrellisLinear modules, packed bytes, and checkpoint size.
    orig_trellis = {
        name: mod
        for name, mod in q_model.named_modules()
        if isinstance(mod, TrellisLinear)
    }
    assert len(orig_trellis) > 0
    bytes_before = sum(m.weight_bytes() for m in orig_trellis.values())
    packed_before = {name: m.packed.clone() for name, m in orig_trellis.items()}
    signs_before = {name: m.signs_in.clone() for name, m in orig_trellis.items()}
    req_grad_before = {name: p.requires_grad for name, p in q_model.named_parameters()}

    pre_ckpt = tmp_path / f"pre_bits{bits}.safetensors"
    export_quantized_model(q_model, str(pre_ckpt))
    pre_size = pre_ckpt.stat().st_size

    report = tune_quantized_scales(
        q_model,
        batches,
        ref_log_probs=ref_log_probs,
        steps=15,
        lr=2e-2,
        tune_lut=False,
        temperature=1.0,
    )

    assert isinstance(report, ScaleTuneReport)
    assert report.steps == 15
    assert report.layers_tuned == len(orig_trellis)
    assert report.tuned_scales_count == sum(m.tile_scales.numel() for m in orig_trellis.values())
    assert report.elapsed_sec >= 0.0
    assert report.kl_end < report.kl_start
    assert report.kl_reduction_pct >= 25.0

    # Verify original module tree is restored cleanly with zero extra bytes.
    assert not any(isinstance(m, ScaleTunableTrellisLinear) for m in q_model.modules())
    restored_trellis = {
        name: mod
        for name, mod in q_model.named_modules()
        if isinstance(mod, TrellisLinear)
    }
    assert set(restored_trellis.keys()) == set(orig_trellis.keys())
    for name, mod in restored_trellis.items():
        assert mod is orig_trellis[name]
        assert torch.equal(mod.packed, packed_before[name])
        assert torch.equal(mod.signs_in, signs_before[name])

    bytes_after = sum(m.weight_bytes() for m in restored_trellis.values())
    assert bytes_after == bytes_before
    assert {name: p.requires_grad for name, p in q_model.named_parameters()} == req_grad_before

    # Verify post-unwrap forward pass reproduces report.kl_end.
    total_kl = 0.0
    total_tok = 0
    with torch.no_grad():
        for batch, ref_lp in zip(batches, ref_log_probs):
            logits = q_model(**batch).logits.to(torch.float32)
            log_q = F.log_softmax(logits, dim=-1)
            log_p = ref_lp.to(torch.float32)
            p = torch.exp(log_p)
            total_kl += float((p * (log_p - log_q)).sum().item())
            total_tok += logits.shape[0] * logits.shape[1]
    assert abs((total_kl / total_tok) - report.kl_end) < 1e-5

    # Verify export_quantized_model round-trip and exact zero extra checkpoint bytes.
    post_ckpt = tmp_path / f"post_bits{bits}.safetensors"
    n_exported = export_quantized_model(q_model, str(post_ckpt))
    assert n_exported == len(orig_trellis)
    assert post_ckpt.stat().st_size == pre_size

    loaded_qms, _, _ = load_checkpoint(post_ckpt)
    assert set(loaded_qms.keys()) == set(orig_trellis.keys())
    for name, mod in restored_trellis.items():
        qm = loaded_qms[name]
        assert torch.equal(qm.packed, mod.packed.cpu())
        assert torch.allclose(qm.tile_scales, mod.tile_scales.cpu(), atol=0.0)
        assert torch.allclose(qm.lut_f32, mod.lut_f32.cpu(), atol=0.0)
        assert qm.compressed_bytes == mod.weight_bytes()


def test_assistant_masked_kl_ignores_prompt_tokens():
    ref_model = _make_tiny_llama(seed=55)
    batches = _make_token_batches(seed=66, n_batches=2, batch_size=2, seq_len=16)

    # Mask: first 8 tokens are prompt (False/0), last 8 tokens are assistant (True/1).
    masks = []
    for _ in batches:
        m = torch.zeros((2, 16), dtype=torch.bool)
        m[:, 8:] = True
        masks.append(m)

    ref_lp_clean = cache_reference_logits(ref_model, batches, temperature=1.0)

    # Corrupt reference log-probs on prompt-only tokens (mask == False).
    ref_lp_corrupted = []
    for lp in ref_lp_clean:
        bad = lp.clone()
        # Shift prompt log-probs to a wildly different valid distribution.
        bad[:, :8, :] = F.log_softmax(
            torch.linspace(-5.0, 5.0, bad.shape[-1]).view(1, 1, -1).expand(2, 8, -1),
            dim=-1,
        ).to(torch.float16)
        ref_lp_corrupted.append(bad)

    q_clean = copy.deepcopy(ref_model)
    quantize_model(q_clean, policy=RoleQuantPolicy(dense_bits=2, trellis_depth=10), seed=5)
    q_corrupt = copy.deepcopy(q_clean)

    rep_clean = tune_quantized_scales(
        q_clean,
        batches,
        ref_log_probs=ref_lp_clean,
        steps=15,
        lr=2e-2,
        assistant_masks=masks,
    )
    rep_corrupt = tune_quantized_scales(
        q_corrupt,
        batches,
        ref_log_probs=ref_lp_corrupted,
        steps=15,
        lr=2e-2,
        assistant_masks=masks,
    )

    assert rep_clean.kl_reduction_pct >= 25.0
    assert abs(rep_clean.kl_start - rep_corrupt.kl_start) < 1e-6
    assert abs(rep_clean.kl_end - rep_corrupt.kl_end) < 1e-6

    for (n1, m1), (n2, m2) in zip(q_clean.named_modules(), q_corrupt.named_modules()):
        assert n1 == n2
        if isinstance(m1, TrellisLinear):
            assert isinstance(m2, TrellisLinear)
            assert torch.allclose(m1.tile_scales, m2.tile_scales, atol=1e-6)


def test_double_hadamard_and_tune_lut_end_to_end(tmp_path: Path):
    ref_model = _make_tiny_llama(seed=73)
    batches = _make_token_batches(seed=74, n_batches=2, batch_size=2, seq_len=16)

    q_model = copy.deepcopy(ref_model)
    quantize_model(
        q_model,
        policy=RoleQuantPolicy(dense_bits=2, trellis_depth=10),
        seed=7,
        double_hadamard=True,
    )

    dh_layers = {
        name: mod
        for name, mod in q_model.named_modules()
        if isinstance(mod, DoubleHadamardTrellisLinear)
    }
    assert len(dh_layers) > 0
    bytes_before = sum(m.weight_bytes() for m in dh_layers.values())
    signs_out_before = {name: m.signs_out.clone() for name, m in dh_layers.items()}
    lut_before = {name: m.inner.lut_f32.clone() for name, m in dh_layers.items()}

    pre_ckpt = tmp_path / "dh_pre.safetensors"
    export_quantized_model(q_model, str(pre_ckpt))

    # Pass ref_model directly (exercising internal cache_reference_logits path) + tune_lut=True.
    report = tune_quantized_scales(
        q_model,
        batches,
        ref_model=ref_model,
        steps=15,
        lr=2e-2,
        tune_lut=True,
    )

    assert report.kl_reduction_pct >= 25.0
    assert report.layers_tuned == len(dh_layers)
    assert report.tuned_lut_params == len(dh_layers) * 64
    assert not any(isinstance(m, ScaleTunableTrellisLinear) for m in q_model.modules())

    for name, mod in dh_layers.items():
        assert isinstance(mod.inner, TrellisLinear)
        assert torch.equal(mod.signs_out, signs_out_before[name])
        assert not torch.equal(mod.inner.lut_f32, lut_before[name])

    assert sum(m.weight_bytes() for m in dh_layers.values()) == bytes_before

    post_ckpt = tmp_path / "dh_post.safetensors"
    export_quantized_model(q_model, str(post_ckpt))

    from safetensors.torch import load_file

    pre_tensors = load_file(str(pre_ckpt), device="cpu")
    post_tensors = load_file(str(post_ckpt), device="cpu")
    assert set(post_tensors.keys()) == set(pre_tensors.keys())
    pre_tensor_bytes = sum(t.numel() * t.element_size() for t in pre_tensors.values())
    post_tensor_bytes = sum(t.numel() * t.element_size() for t in post_tensors.values())
    assert post_tensor_bytes == pre_tensor_bytes

    loaded_qms, loaded_extra, _ = load_checkpoint(post_ckpt)
    assert set(loaded_qms.keys()) == set(dh_layers.keys())
    for name, mod in dh_layers.items():
        assert torch.allclose(loaded_qms[name].tile_scales, mod.inner.tile_scales.cpu(), atol=0.0)
        assert torch.allclose(loaded_qms[name].lut_f32, mod.inner.lut_f32.cpu(), atol=0.0)
        assert torch.equal(loaded_extra[f"{name}.signs_out"], mod.signs_out.cpu())
