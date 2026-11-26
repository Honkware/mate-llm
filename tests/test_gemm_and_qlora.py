from __future__ import annotations

import torch
import torch.nn as nn

from mate.linear import TrellisLinear, TrellisQLoRALinear


def test_trellis_linear_fp32_and_int8_match_dequantized_dense_matmul():
    torch.manual_seed(0)
    lin = nn.Linear(256, 129, bias=True)  # odd out_features exercises partial last 2x128 tile
    t_fp32 = TrellisLinear.from_linear(lin, bits=3, trellis_depth=10, compute_mode="fp32", seed=3)
    t_int8 = TrellisLinear(t_fp32.to_quantized_matrix(), bias=lin.bias, compute_mode="int8")

    x = torch.randn(5, 256)
    w_dec = t_fp32.dequantize()
    y_ref = x @ w_dec.T + lin.bias

    y_fp32 = t_fp32(x)
    y_int8 = t_int8(x)

    assert torch.allclose(y_fp32, y_ref, atol=1e-4, rtol=1e-4)
    # INT8 path adds only activation dynamic-int8 rounding noise (< 2% relative L2).
    rel_err = float(torch.linalg.norm(y_int8.detach() - y_ref.detach()) / torch.linalg.norm(y_ref.detach()))
    assert rel_err < 0.02, f"INT8 relative error too high: {rel_err:.4f}"


def test_trellis_linear_handles_64_aligned_zero_pad_and_arbitrary_width():
    torch.manual_seed(11)
    # 192 = 3 * 64 uses B=64 (4x64 tiles) with zero padding overhead (e.g. SmolLM2's 576).
    lin_64 = nn.Linear(192, 65, bias=False)
    tl_64 = TrellisLinear.from_linear(lin_64, bits=3, trellis_depth=10, seed=4)
    assert tl_64.subspace_dim == 64
    assert tl_64.padded_in == 192

    x = torch.randn(2, 4, 192, requires_grad=True)
    y = tl_64(x)
    w_dec = tl_64.dequantize()
    y_ref = x.detach() @ w_dec.T
    assert y.shape == (2, 4, 65)
    assert torch.allclose(y.detach(), y_ref, atol=1e-4, rtol=1e-4)

    dy = torch.randn_like(y)
    y.backward(dy)
    assert torch.allclose(x.grad, dy @ w_dec, atol=1e-4, rtol=1e-4)

    # INT8 path also works on B=64 tiles.
    tl_64_i8 = TrellisLinear(tl_64.to_quantized_matrix(), compute_mode="int8")
    y_i8 = tl_64_i8(x.detach())
    rel_err = float(torch.linalg.norm(y_i8 - y_ref) / torch.linalg.norm(y_ref))
    assert rel_err < 0.02

    # Unaligned non-64 width (100) pads only to 128 (next multiple of 64).
    lin_odd = nn.Linear(100, 33, bias=False)
    tl_odd = TrellisLinear.from_linear(lin_odd, bits=3, trellis_depth=10, seed=6)
    assert tl_odd.subspace_dim == 64 and tl_odd.padded_in == 128
    xo = torch.randn(3, 100)
    assert torch.allclose(tl_odd(xo), xo @ tl_odd.dequantize().T, atol=1e-4, rtol=1e-4)


def test_trellis_qlora_backward_matches_dense_autograd_gradients():
    torch.manual_seed(21)
    base_lin = nn.Linear(256, 128, bias=False)
    tl = TrellisLinear.from_linear(base_lin, bits=3, trellis_depth=10, seed=7)
    qlora = TrellisQLoRALinear(tl, r=8, alpha=16.0)
    with torch.no_grad():
        qlora.lora_B.normal_(0.0, 0.05)

    # Reference dense module with identical quantized base weight and identical LoRA weights.
    w_dec = tl.dequantize().detach()
    a_ref = qlora.lora_A.detach().clone().requires_grad_(True)
    b_ref = qlora.lora_B.detach().clone().requires_grad_(True)

    x_q = torch.randn(4, 256, requires_grad=True)
    x_r = x_q.detach().clone().requires_grad_(True)
    grad_out = torch.randn(4, 128)

    y_q = qlora(x_q)
    y_q.backward(grad_out)

    y_r = x_r @ w_dec.T + ((x_r @ a_ref.T) @ b_ref.T) * (16.0 / 8.0)
    y_r.backward(grad_out)

    assert torch.allclose(y_q.detach(), y_r.detach(), atol=1e-4, rtol=1e-4)
    assert torch.allclose(x_q.grad, x_r.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(qlora.lora_A.grad, a_ref.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(qlora.lora_B.grad, b_ref.grad, atol=1e-4, rtol=1e-4)


def test_trellis_qlora_2bit_cuts_base_memory_well_below_nf4():
    lin = nn.Linear(1024, 1024, bias=False)
    tl_2b = TrellisLinear.from_linear(lin, bits=2, trellis_depth=10)
    qlora = TrellisQLoRALinear(tl_2b, r=8, alpha=16.0)

    # NF4 stores ~4.5 bpw (~590 KB for 1M params); 2-bit CPTC-TQIR stays near ~2.13 bpw.
    nf4_bytes = int(1024 * 1024 * 4.5 / 8)
    assert qlora.base.weight_bytes() < nf4_bytes * 0.52


def test_chunked_gpu_fallback_fwd_and_bwd_match_mojo_cpu_kernels():
    from mate.fused import _chunked_cross_entropy_torch
    from mate.linear import _gpu_fallback_bwd_dx, _gpu_fallback_fwd

    torch.manual_seed(33)
    lin = nn.Linear(256, 130, bias=False)
    tl = TrellisLinear.from_linear(lin, bits=3, trellis_depth=10, seed=5)
    x = torch.randn(4, 256, requires_grad=True)
    dy = torch.randn(4, 130)

    y_cpu = tl(x)
    y_cpu.backward(dy)
    dx_cpu = x.grad.detach().clone()

    y_fb = _gpu_fallback_fwd(
        x.detach(), tl.packed, tl.tile_scales, tl.lut_f32, tl.signs_in,
        tl.out_features, tl.padded_in, tl.bits, tl.trellis_depth, tl.a0, tl.a1, row_chunk=32,
    )
    dx_fb = _gpu_fallback_bwd_dx(
        dy, tl.packed, tl.tile_scales, tl.lut_f32, tl.signs_in,
        tl.out_features, tl.padded_in, tl.bits, tl.trellis_depth, tl.a0, tl.a1, row_chunk=32,
    )
    assert torch.allclose(y_fb, y_cpu.detach(), atol=1e-4, rtol=1e-4)
    assert torch.allclose(dx_fb, dx_cpu, atol=1e-4, rtol=1e-4)

    # Also verify non-CPU chunked cross-entropy matches dense PyTorch exactly.
    h = torch.randn(23, 64, requires_grad=True)
    w = torch.randn(193, 64, requires_grad=True)
    tgt = torch.randint(0, 193, (23,))
    tgt[3] = -100
    loss_chunk = _chunked_cross_entropy_torch(h, w, tgt, chunk_size=7, ignore_index=-100)
    loss_ref = nn.functional.cross_entropy(nn.functional.linear(h, w), tgt, ignore_index=-100)
    assert torch.allclose(loss_chunk, loss_ref, atol=1e-5)
