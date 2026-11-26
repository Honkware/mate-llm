from __future__ import annotations

import torch
import torch.nn.functional as F

from mate.fused import FusedRMSNorm, fused_chunked_cross_entropy, fused_rope, fused_swiglu


def test_fused_rmsnorm_forward_and_backward_match_pytorch():
    torch.manual_seed(1)
    x_m = torch.randn(3, 7, 128, requires_grad=True)
    x_r = x_m.detach().clone().requires_grad_(True)
    grad_out = torch.randn(3, 7, 128)

    norm = FusedRMSNorm(128, eps=1e-6)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
    w_r = norm.weight.detach().clone().requires_grad_(True)

    y_m = norm(x_m)
    y_m.backward(grad_out)

    rstd = torch.rsqrt(x_r.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    y_r = x_r * rstd * w_r
    y_r.backward(grad_out)

    assert torch.allclose(y_m.detach(), y_r.detach(), atol=1e-5)
    assert torch.allclose(x_m.grad, x_r.grad, atol=1e-5)
    assert torch.allclose(norm.weight.grad, w_r.grad, atol=1e-4)


def test_fused_rope_forward_and_backward_match_pytorch_half_rotation():
    torch.manual_seed(2)
    b, s, h, d = 2, 11, 4, 64
    theta = 10000.0
    pos = torch.arange(s, dtype=torch.int32)
    x_m = torch.randn(b, s, h, d, requires_grad=True)
    x_r = x_m.detach().clone().requires_grad_(True)
    grad_out = torch.randn(b, s, h, d)

    y_m = fused_rope(x_m, pos, theta=theta)
    y_m.backward(grad_out)

    half = d // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) * 2.0 / d))
    angles = pos.to(torch.float32)[:, None] * inv_freq[None, :]
    c = torch.cos(angles)[None, :, None, :]
    sn = torch.sin(angles)[None, :, None, :]
    x0, x1 = x_r[..., :half], x_r[..., half:]
    y_r = torch.cat([x0 * c - x1 * sn, x0 * sn + x1 * c], dim=-1)
    y_r.backward(grad_out)

    assert torch.allclose(y_m.detach(), y_r.detach(), atol=1e-5)
    assert torch.allclose(x_m.grad, x_r.grad, atol=1e-5)


def test_fused_swiglu_forward_and_backward_match_pytorch():
    torch.manual_seed(3)
    g_m = torch.randn(8, 256, requires_grad=True)
    u_m = torch.randn(8, 256, requires_grad=True)
    g_r = g_m.detach().clone().requires_grad_(True)
    u_r = u_m.detach().clone().requires_grad_(True)
    grad_out = torch.randn(8, 256)

    y_m = fused_swiglu(g_m, u_m)
    y_m.backward(grad_out)

    y_r = F.silu(g_r) * u_r
    y_r.backward(grad_out)

    assert torch.allclose(y_m.detach(), y_r.detach(), atol=1e-5)
    assert torch.allclose(g_m.grad, g_r.grad, atol=1e-5)
    assert torch.allclose(u_m.grad, u_r.grad, atol=1e-5)


def test_fused_chunked_cross_entropy_matches_pytorch_with_ignore_index():
    torch.manual_seed(4)
    n_tok, h_dim, vocab = 29, 64, 257
    h_m = torch.randn(n_tok, h_dim, requires_grad=True)
    w_m = torch.randn(vocab, h_dim, requires_grad=True)
    h_r = h_m.detach().clone().requires_grad_(True)
    w_r = w_m.detach().clone().requires_grad_(True)

    targets = torch.randint(0, vocab, (n_tok,))
    targets[0] = -100
    targets[17] = -100

    loss_m = fused_chunked_cross_entropy(h_m, w_m, targets, chunk_size=7, ignore_index=-100)
    loss_m.backward()

    logits_r = F.linear(h_r, w_r)
    loss_r = F.cross_entropy(logits_r, targets, ignore_index=-100)
    loss_r.backward()

    assert torch.allclose(loss_m.detach(), loss_r.detach(), atol=1e-4)
    assert torch.allclose(h_m.grad, h_r.grad, atol=1e-4)
    assert torch.allclose(w_m.grad, w_r.grad, atol=1e-4)
