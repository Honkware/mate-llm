"""CPU unit tests and CUDA equivalence tests for per-shape M=2..16 autotuning."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from mate import _autotune, cuda_ext
from mate.linear import TrellisLinear
from mate.quantize import quantize_matrix


def _make_dummy_trellis(out_features: int = 128, in_features: int = 128, *, svh=None) -> TrellisLinear:
    torch.manual_seed(0)
    w = torch.randn((out_features, in_features), dtype=torch.float32) * 0.05
    qm = quantize_matrix(w, bits=3, trellis_depth=10, subspace_dim=64, seed=7, poly_alu=True)
    return TrellisLinear(qm, svh=svh)


def test_bucket_for_m():
    for m in (2, 3, 4):
        assert _autotune.bucket_for_m(m) == 4
    for m in (5, 6, 7, 8):
        assert _autotune.bucket_for_m(m) == 8
    for m in (9, 12, 16):
        assert _autotune.bucket_for_m(m) == 16


def test_autotune_enabled_env_precedence(monkeypatch):
    for var in (
        "MATE_AUTOTUNE",
        "MATE_FORCE_T2TC",
        "MATE_USE_IMMA_M8",
        "MATE_BATCHED_KERNEL",
        "MATE_IMMA_STREAMK",
        "MATE_IMMA_COAL",
        "MATE_IMMA_PAIRLUT",
    ):
        monkeypatch.delenv(var, raising=False)

    assert _autotune.autotune_enabled() is True

    for val in ("0", "false", "OFF", "no"):
        monkeypatch.setenv("MATE_AUTOTUNE", val)
        assert _autotune.autotune_enabled() is False
    monkeypatch.delenv("MATE_AUTOTUNE")

    monkeypatch.setenv("MATE_FORCE_T2TC", "1")
    assert _autotune.autotune_enabled() is False
    monkeypatch.delenv("MATE_FORCE_T2TC")

    for var, val in (
        ("MATE_USE_IMMA_M8", "1"),
        ("MATE_BATCHED_KERNEL", "streamk"),
        ("MATE_IMMA_STREAMK", "0"),
        ("MATE_IMMA_COAL", "1"),
        ("MATE_IMMA_PAIRLUT", "1"),
    ):
        monkeypatch.setenv(var, val)
        assert _autotune.autotune_enabled() is False
        monkeypatch.delenv(var)


def test_cache_roundtrip_and_sanitization(tmp_path, monkeypatch):
    monkeypatch.setenv("MATE_AUTOTUNE_CACHE_DIR", str(tmp_path))
    cpath = tmp_path / "autotune_test_v1.json"
    assert _autotune.load_cache(cpath) == {}

    entries = {
        "1024x5120_b3_l10_s64_svh0_dt2_m4": "dp4a",
        "1024x5120_b3_l10_s64_svh0_dt2_m8": "coal",
        "1024x5120_b3_l10_s64_svh0_dt2_m16": "true_t2tc",
    }
    _autotune.save_cache(cpath, entries)
    assert _autotune.load_cache(cpath) == entries

    # Unknown mode values and malformed JSON should be ignored safely.
    cpath.write_text(
        json.dumps({"ok_key": "streamk", "bad_key": "bogus_mode"}),
        encoding="utf-8",
    )
    assert _autotune.load_cache(cpath) == {"ok_key": "streamk"}

    cpath.write_text("{corrupt json", encoding="utf-8")
    assert _autotune.load_cache(cpath) == {}


def test_collect_trellis_linears_handles_fused_specs_and_cycles():
    mod_a = _make_dummy_trellis(64, 64)
    mod_b = _make_dummy_trellis(128, 64)
    mod_c = _make_dummy_trellis(64, 128)

    spec_container = SimpleNamespace(
        fused_linear=mod_b,
        nested={"inner": mod_c, "dup": mod_a},
    )
    root = SimpleNamespace(
        _specs=[spec_container, [mod_a]],
        _lm_head=mod_a,
    )
    root.self_cycle = root
    spec_container.back = root

    collected = _autotune.collect_trellis_linears(root)
    ids = [id(m) for m in collected]
    assert len(ids) == 3
    assert set(ids) == {id(mod_a), id(mod_b), id(mod_c)}


@pytest.mark.skipif(
    not (torch.cuda.is_available() and cuda_ext.is_available()),
    reason="CUDA extension unavailable",
)
@pytest.mark.parametrize("use_svh", [False, True])
@pytest.mark.parametrize("use_xbias", [False, True])
@pytest.mark.parametrize("batch_m", [4, 8, 16])
def test_cuda_batched_modes_equivalence(batch_m: int, use_xbias: bool, use_svh: bool):
    torch.manual_seed(42)
    out_f, in_f = 256, 256
    svh = (torch.randn(out_f, dtype=torch.float32) * 0.25 + 1.0) if use_svh else None
    layer = _make_dummy_trellis(out_f, in_f, svh=svh).cuda()

    x_i8 = torch.randint(-64, 64, (batch_m, layer.padded_in), dtype=torch.int8, device="cuda")
    n_grp = layer.padded_in // layer.subspace_dim
    sc = torch.full((batch_m, n_grp), 0.025, dtype=torch.float32, device="cuda")
    xb = (
        -255 * x_i8.to(torch.int32).reshape(batch_m, -1, 64).sum(dim=-1, dtype=torch.int32)
        if use_xbias
        else None
    )

    ext = cuda_ext.get_cuda_ext()
    code = int(cuda_ext._ops_gemv.dtype_to_code(torch.bfloat16))
    ref = ext.mate_cuda_trellis_gemm_t2tc(
        x_i8, sc, layer.packed, layer.tile_scales, layer.lut_f32, None,
        layer.out_features, layer.padded_in, layer.subspace_dim, layer.bits,
        layer.trellis_depth, layer.a0, layer.a1, code, False, True, 0,
    )
    if layer.svh is not None:
        ref = (ref.to(torch.float32) * layer.svh.to(dtype=torch.float32)).to(torch.bfloat16)

    for mode in _autotune.VALID_MODES:
        out, svh_fused = _autotune.dispatch_batched_mode(layer, x_i8, sc, xb, torch.bfloat16, mode)
        if layer.svh is not None and not svh_fused:
            out = (out.to(torch.float32) * layer.svh.to(dtype=torch.float32)).to(torch.bfloat16)
        assert out.shape == ref.shape
        cos = F.cosine_similarity(
            out.float().reshape(-1), ref.float().reshape(-1), dim=0
        ).item()
        max_abs = (out.float() - ref.float()).abs().max().item()
        assert cos >= 0.999, f"mode={mode} M={batch_m} cos={cos}"
        assert max_abs <= 0.125, f"mode={mode} M={batch_m} max_abs={max_abs}"


@pytest.mark.skipif(
    not (torch.cuda.is_available() and cuda_ext.is_available()),
    reason="CUDA extension unavailable",
)
def test_cuda_autotune_populates_cache_and_dispatches(tmp_path, monkeypatch):
    monkeypatch.setenv("MATE_AUTOTUNE_CACHE_DIR", str(tmp_path))
    for var in (
        "MATE_AUTOTUNE",
        "MATE_FORCE_T2TC",
        "MATE_USE_IMMA_M8",
        "MATE_BATCHED_KERNEL",
        "MATE_IMMA_STREAMK",
        "MATE_IMMA_COAL",
        "MATE_IMMA_PAIRLUT",
    ):
        monkeypatch.delenv(var, raising=False)

    layer1 = _make_dummy_trellis(256, 256).cuda()
    root1 = SimpleNamespace(_specs=[SimpleNamespace(fused_linear=layer1)])
    selected1 = _autotune.autotune_trellis_linears(root1, out_dtype=torch.bfloat16)

    cpath = _autotune.cache_path_for_device(layer1.packed.device)
    assert cpath.exists()
    assert len(selected1) == 3
    assert set(layer1._batched_mode_by_bucket.keys()) == {4, 8, 16}

    # Forward pass uses tuned modes cleanly across all M buckets.
    for batch_m in (4, 8, 16):
        x_i8 = torch.randint(-32, 32, (batch_m, layer1.padded_in), dtype=torch.int8, device="cuda")
        sc = torch.full((batch_m, layer1.padded_in // layer1.subspace_dim), 0.02, dtype=torch.float32, device="cuda")
        y = layer1.forward_from_rotated_i8(x_i8, sc, torch.bfloat16)
        assert y.shape == (batch_m, layer1.out_features)
        assert y.dtype == torch.bfloat16

    # Second call on a fresh layer of matching shape must reuse the disk cache.
    layer2 = _make_dummy_trellis(256, 256).cuda()
    root2 = SimpleNamespace(_specs=[SimpleNamespace(fused_linear=layer2)])

    def _fail_save(*_args, **_kwargs):
        raise AssertionError("warm cache hit should not rewrite disk cache")

    monkeypatch.setattr(_autotune, "save_cache", _fail_save)
    selected2 = _autotune.autotune_trellis_linears(root2, out_dtype=torch.bfloat16)
    assert selected2 == selected1
    assert layer2._batched_mode_by_bucket == layer1._batched_mode_by_bucket
