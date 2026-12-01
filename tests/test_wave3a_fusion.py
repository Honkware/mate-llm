"""Unit tests for Wave 3A: S5 sm_89 R4KV split-KV fix and S2b DoubleHadamard consumer fusions."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from mate import cuda_ext
from mate.double_hadamard import DoubleHadamardTrellisLinear, signed_fwht
from mate.fast_decode import (
    FastDecodeRunner,
    _can_defer_dh_linear,
    _finish_dh_tensor,
    _FusedDoubleHadamardProjection,
    _try_fuse_siblings,
)
from mate.quantize import quantize_matrix

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_dh_linear(in_f: int, out_f: int, seed: int, bias: bool = False) -> DoubleHadamardTrellisLinear:
    torch.manual_seed(seed)
    lin = nn.Linear(in_f, out_f, bias=bias)
    return DoubleHadamardTrellisLinear.from_linear(lin, bits=2, trellis_depth=6, seed=seed)


def test_cuda_source_syntax_and_wave3a_exports():
    from mate.cuda_ext._build import verify_cuda_source_syntax

    verify_cuda_source_syntax()

    r4kv_src = (REPO_ROOT / "mate/csrc/mate_r4kv.cu").read_text(encoding="ascii")
    assert "const bool is_blackwell = (dev_major >= 12);" in r4kv_src
    assert "const bool is_ada_large = (dev_major == 8 && dev_minor == 9 && eff_sm >= 100);" in r4kv_src
    assert 'm.def("mate_cuda_qk_norm_rope_r4_pack_dh"' in r4kv_src
    assert "int min_tok_per_split = is_blackwell ? 512" in r4kv_src

    gdn_src = (REPO_ROOT / "mate/csrc/mate_gdn.cu").read_text(encoding="ascii")
    assert 'm.def("mate_cuda_conv1d_gdn_ab_decode_step_dh_fwht_i8"' in gdn_src
    assert 'pybind11::arg("qkv_dh_signs") = pybind11::none()' in gdn_src
    assert 'pybind11::arg("dh_subspace_dim") = 0' in gdn_src


def test_fused_dh_projection_splits_and_can_defer():
    q = _make_dh_linear(128, 256, seed=11, bias=False)
    k = _make_dh_linear(128, 128, seed=11, bias=False)
    v = _make_dh_linear(128, 128, seed=11, bias=False)
    # Align signs_in across siblings so _try_fuse_siblings fuses them.
    k.inner.signs_in.copy_(q.inner.signs_in)
    v.inner.signs_in.copy_(q.inner.signs_in)

    fused = _try_fuse_siblings([q, k, v])
    assert isinstance(fused, _FusedDoubleHadamardProjection)
    assert fused.has_no_bias is True
    splits = fused.signs_out_splits
    assert len(splits) == 3
    assert splits[0].shape == (256,)
    assert splits[1].shape == (128,)
    assert splits[2].shape == (128,)
    assert torch.equal(splits[0], q.signs_out)
    assert torch.equal(splits[1], k.signs_out)
    assert torch.equal(splits[2], v.signs_out)

    assert _can_defer_dh_linear(q) is True
    q_bias = _make_dh_linear(128, 256, seed=12, bias=True)
    assert _can_defer_dh_linear(q_bias) is False


def test_finish_dh_tensor_matches_signed_fwht_cpu():
    torch.manual_seed(0)
    z = torch.randn(1, 2, 128, dtype=torch.float32)
    signs = torch.where(torch.randn(128) >= 0, 1, -1).to(torch.int8)
    got = _finish_dh_tensor(z, signs, 128)
    ref = signed_fwht(z, signs, 128, inverse=True)
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_runner_dh_helper_dispatch_and_fallback():
    runner = object.__new__(FastDecodeRunner)
    runner._res_rmsnorm_i8_has_dh = True
    runner._res_rmsnorm_i8_dh_sub_kw = "dh_subspace_dim"
    runner._swiglu_packed_i8_has_dh = True
    runner._swiglu_packed_i8_dh_sub_kw = "dh_subspace_dim"

    x = torch.randn(1, 1, 128)
    res = torch.randn(1, 1, 128)
    w = torch.ones(128)
    s_in = torch.ones(128, dtype=torch.int8)
    s_out = torch.where(torch.randn(128) >= 0, 1, -1).to(torch.int8)

    captured_norm: dict[str, object] = {}

    def fake_res_norm(x_arg, r_arg, w_arg, si_arg, **kw):
        captured_norm["x"] = x_arg
        captured_norm["kw"] = kw
        return ("ok",)

    with patch.object(cuda_ext, "residual_rmsnorm_fwht_i8", side_effect=fake_res_norm):
        runner._call_residual_rmsnorm_fwht_i8_dh(
            x, res, w, s_in,
            eps=1e-6, padded_in=128, subspace_dim=128, weight_offset=0.0,
            dh_info=(s_out, 128),
        )
    assert captured_norm["x"] is x
    assert captured_norm["kw"]["dh_out_signs"] is s_out
    assert captured_norm["kw"]["dh_subspace_dim"] == 128

    # Fallback when Wave 3D dh_out_signs is unavailable: materializes inverse FWHT first.
    runner._res_rmsnorm_i8_has_dh = False
    captured_norm.clear()
    with patch.object(cuda_ext, "residual_rmsnorm_fwht_i8", side_effect=fake_res_norm):
        runner._call_residual_rmsnorm_fwht_i8_dh(
            x, res, w, s_in,
            eps=1e-6, padded_in=128, subspace_dim=128, weight_offset=0.0,
            dh_info=(s_out, 128),
        )
    assert "dh_out_signs" not in captured_norm["kw"]
    assert torch.allclose(captured_norm["x"], signed_fwht(x, s_out, 128, inverse=True), atol=1e-5)

    # SwiGLU dispatch + fallback.
    gu = torch.randn(1, 1, 256)
    gu_s = torch.where(torch.randn(256) >= 0, 1, -1).to(torch.int8)
    captured_sw: dict[str, object] = {}

    def fake_swiglu(gu_arg, si_arg, **kw):
        captured_sw["gu"] = gu_arg
        captured_sw["kw"] = kw
        return ("ok",)

    with patch.object(cuda_ext, "swiglu_packed_fwht_i8", side_effect=fake_swiglu):
        runner._call_swiglu_packed_fwht_i8_dh(
            gu, s_in, padded_in=128, subspace_dim=128, dh_info=(gu_s, 128)
        )
    assert captured_sw["gu"] is gu
    assert captured_sw["kw"]["dh_out_signs"] is gu_s
    assert captured_sw["kw"]["dh_subspace_dim"] == 128

    runner._swiglu_packed_i8_has_dh = False
    captured_sw.clear()
    with patch.object(cuda_ext, "swiglu_packed_fwht_i8", side_effect=fake_swiglu):
        runner._call_swiglu_packed_fwht_i8_dh(
            gu, s_in, padded_in=128, subspace_dim=128, dh_info=(gu_s, 128)
        )
    assert "dh_out_signs" not in captured_sw["kw"]
    assert torch.allclose(captured_sw["gu"], signed_fwht(gu, gu_s, 128, inverse=True), atol=1e-5)


def test_runner_r4kv_pack_and_attend_dh_passes_signs():
    runner = object.__new__(FastDecodeRunner)
    q = torch.randn(1, 1, 4, 128)
    k = torch.randn(1, 1, 2, 128)
    v = torch.randn(1, 1, 2, 128)
    qs = torch.ones(4 * 128, dtype=torch.int8)
    ks = torch.ones(2 * 128, dtype=torch.int8)
    vs = torch.ones(2 * 128, dtype=torch.int8)
    pos_t = torch.tensor([0], dtype=torch.long)
    seq_len_t = torch.tensor([1], dtype=torch.long)

    captured: dict[str, object] = {}

    class FakeExt:
        def mate_cuda_qk_norm_rope_r4_pack_dh(self, *args):
            captured["pack_args"] = args
            return torch.zeros(1, 4, 1, 128)

    fake_r4 = SimpleNamespace(
        k_packed=[torch.empty(0)],
        k_scales=[torch.empty(0)],
        v_packed=[torch.empty(0)],
        v_scales=[torch.empty(0)],
        k_bits=4,
        v_bits=4,
        max_seq_len=16,
        padded_dim=128,
        dual_res_q=False,
        _active_carrier=lambda idx: (None, None),
        _ensure_scratch=lambda n_h: (1, None, None, None),
        _ensure_o_i8_scratch=lambda n_h, sd: (torch.zeros(1, 1, n_h * 128, dtype=torch.int8), torch.ones(1, 1, 4)),
    )
    fake_layer = SimpleNamespace(
        q_norm_params=None,
        k_norm_params=None,
        cos_cache=torch.empty(0),
        sin_cache=torch.empty(0),
        num_heads=4,
        head_dim=128,
        scaling=0.125,
    )

    with (
        patch.object(cuda_ext, "get_cuda_ext", return_value=FakeExt()),
        patch.object(cuda_ext, "r4kv_decode_attn", return_value=torch.zeros(1, 4, 128)),
    ):
        o_i8, o_sc = runner._r4kv_pack_and_attend_dh(
            fake_r4,
            0,
            fake_layer,
            q,
            k,
            v,
            pos_t=pos_t,
            seq_len_t=seq_len_t,
            m_tok=1,
            qkv_dh_splits=(qs, ks, vs),
            dh_subspace_dim=128,
            o_signs=qs,
            o_quant_i8=True,
            o_subspace_dim=128,
        )
    assert o_i8.shape == (1, 1, 4 * 128)
    assert o_sc.shape == (1, 1, 4)
    pack_args = captured["pack_args"]
    assert pack_args[-4] is qs
    assert pack_args[-3] is ks
    assert pack_args[-2] is vs
    assert pack_args[-1] == 128
