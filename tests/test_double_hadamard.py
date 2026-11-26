from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from mate._bridge import get_lib, np_ptr
from mate.double_hadamard import (
    DoubleHadamardTrellisLinear,
    build_dense_signed_hadamard,
    compare_single_vs_double_hadamard,
    signed_fwht,
)
from mate.quantize import TILE_LEN, _unpack_from_tiles


def _explicit_dense_w_hat(layer: DoubleHadamardTrellisLinear) -> torch.Tensor:
    """Independently compute W_hat = (U^T W_rot_q V)[:out_features, :in_features]."""
    qm = layer.inner.to_quantized_matrix()
    n_tiles = qm.tile_scales.numel()
    bpt = (TILE_LEN * qm.bits) // 8
    packed = np.ascontiguousarray(qm.packed.cpu().numpy().reshape(n_tiles, bpt), dtype=np.uint8)
    scales = np.ascontiguousarray(qm.tile_scales.cpu().numpy(), dtype=np.float32)
    lut = np.ascontiguousarray(qm.lut_f32.cpu().numpy(), dtype=np.float32)

    out_tiles = np.zeros((n_tiles, TILE_LEN), dtype=np.float32)
    lib = get_lib()
    lib.mate_cptc_decode_tiles_f32(
        np_ptr(packed),
        np_ptr(scales),
        np_ptr(lut),
        np_ptr(out_tiles),
        n_tiles,
        TILE_LEN,
        qm.bits,
        qm.trellis_depth,
        qm.a0,
        qm.a1,
    )
    w_rot_q = torch.from_numpy(
        _unpack_from_tiles(out_tiles, qm.out_features, qm.padded_in, qm.subspace_dim).copy()
    )
    u_mat = build_dense_signed_hadamard(layer.signs_out.cpu(), layer.subspace_dim_out)
    v_mat = build_dense_signed_hadamard(layer.signs_in.cpu(), layer.subspace_dim_in)
    w_hat_full = u_mat.T @ w_rot_q @ v_mat
    return w_hat_full[: layer.out_features, : layer.in_features].contiguous()


@pytest.mark.parametrize(
    "in_features,out_features,expected_b_in,expected_b_out,bias",
    [
        (256, 256, 128, 128, True),
        (192, 192, 64, 64, False),
        (100, 130, 64, 64, True),
    ],
)
def test_double_hadamard_fwd_and_bwd_match_explicit_dense_w_hat(
    in_features: int,
    out_features: int,
    expected_b_in: int,
    expected_b_out: int,
    bias: bool,
):
    torch.manual_seed(17 + in_features + out_features)
    lin = nn.Linear(in_features, out_features, bias=bias)
    layer = DoubleHadamardTrellisLinear.from_linear(
        lin, bits=3, trellis_depth=10, seed=5
    )

    assert layer.subspace_dim_in == expected_b_in
    assert layer.subspace_dim_out == expected_b_out

    w_hat_explicit = _explicit_dense_w_hat(layer)
    w_hat_deq = layer.dequantize()
    assert torch.allclose(w_hat_deq, w_hat_explicit, atol=1e-5, rtol=1e-5)

    # Test 3D batched activations [B, S, in_features] for both forward and backward.
    x = torch.randn(2, 3, in_features, dtype=torch.float32, requires_grad=True)
    y = layer(x)
    assert y.shape == (2, 3, out_features)

    y_ref = x.detach() @ w_hat_explicit.T
    if bias:
        y_ref = y_ref + lin.bias.detach()
    assert torch.allclose(y.detach(), y_ref, atol=1e-4, rtol=1e-4)

    dy = torch.randn_like(y)
    y.backward(dy)
    dx_ref = dy @ w_hat_explicit
    assert x.grad is not None
    assert torch.allclose(x.grad, dx_ref, atol=1e-4, rtol=1e-4)


def test_signed_fwht_and_double_hadamard_gradcheck():
    torch.manual_seed(29)
    # Exact float64 gradcheck on the custom _SignedFWHTFn autograd primitive.
    for block in (64, 128):
        signs = torch.where(torch.randn(block) >= 0, 1, -1).to(torch.int8)
        x64 = torch.randn(2, block, dtype=torch.float64, requires_grad=True)
        for inv in (False, True):
            assert torch.autograd.gradcheck(
                lambda inp: signed_fwht(inp, signs, block, inverse=inv),
                (x64,),
                eps=1e-6,
                atol=1e-5,
                rtol=1e-4,
            )

    # Finite-difference gradcheck on full DoubleHadamardTrellisLinear (non-aligned 100->130).
    # Inner Mojo TrellisLinear executes in FP32, so eps=1e-3 avoids FP32 cancellation noise.
    lin = nn.Linear(100, 130, bias=True)
    layer = DoubleHadamardTrellisLinear.from_linear(lin, bits=3, trellis_depth=10, seed=9)
    x = torch.randn(2, 100, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        layer,
        (x,),
        eps=1e-3,
        atol=5e-3,
        rtol=5e-3,
    )


def test_double_hadamard_2bit_beats_single_sided_on_output_channel_outliers():
    torch.manual_seed(42)
    out_features, in_features = 256, 256
    w = torch.randn(out_features, in_features, dtype=torch.float32)

    # Scale 4% of output rows by 12x, mimicking LLM down_proj output-channel outliers.
    n_outliers = max(1, int(round(0.04 * out_features)))
    outlier_rows = torch.randperm(out_features)[:n_outliers]
    w[outlier_rows] *= 12.0

    stats = compare_single_vs_double_hadamard(
        w, bits=2, trellis_depth=10, seed=0, batch_size=8, warmup=1, iters=3
    )

    assert stats["double_mse"] < stats["single_mse"], (
        f"expected double-sided Hadamard MSE ({stats['double_mse']:.6f}) < "
        f"single-sided MSE ({stats['single_mse']:.6f})"
    )
    assert stats["double_sqnr_db"] > stats["single_sqnr_db"] + 0.5, (
        f"expected meaningful SQNR gain on output-channel outliers, got "
        f"single={stats['single_sqnr_db']:.2f} dB vs double={stats['double_sqnr_db']:.2f} dB"
    )
    assert stats["mse_ratio"] < 1.0
    assert stats["sqnr_gain_db"] > 0.5
    assert stats["forward_overhead_ratio"] > 0.0
    assert stats["relative_speedup"] > 0.0


def test_double_hadamard_int8_compute_mode_accuracy():
    torch.manual_seed(77)
    lin = nn.Linear(256, 128, bias=False)
    layer_f32 = DoubleHadamardTrellisLinear.from_linear(
        lin, bits=3, trellis_depth=10, seed=3, compute_mode="fp32"
    )
    layer_i8 = DoubleHadamardTrellisLinear.from_linear(
        lin, bits=3, trellis_depth=10, seed=3, compute_mode="int8"
    )

    x = torch.randn(4, 256)
    y_f32 = layer_f32(x)
    y_i8 = layer_i8(x)
    rel_err = float(torch.linalg.norm(y_i8 - y_f32) / torch.linalg.norm(y_f32))
    assert rel_err < 0.02, f"INT8 relative error too high: {rel_err:.4f}"
