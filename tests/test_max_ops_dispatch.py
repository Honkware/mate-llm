from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from loom._bridge import get_max_gpu_ops
from loom.kv_cache import IsoQuantKVCache
from loom.linear import (
    TrellisLinear,
    TrellisQLoRALinear,
    _fwht_torch_subspace,
    _gpu_fallback_bwd_dx,
    _gpu_fallback_fwd,
)


def test_trellis_linear_op_cfg_buffer_and_b64_chunked_fallback_parity():
    torch.manual_seed(17)
    for in_f, out_f, expected_b in [(256, 129, 128), (192, 67, 64), (100, 35, 64)]:
        lin = nn.Linear(in_f, out_f, bias=False)
        tl = TrellisLinear.from_linear(lin, bits=3, trellis_depth=10, seed=5)
        assert tl.subspace_dim == expected_b
        assert tl.op_cfg.dtype == torch.int32
        assert tl.op_cfg.tolist() == [tl.bits, tl.trellis_depth, tl.a0, tl.a1]
        assert "op_cfg" not in tl.state_dict()

        x = torch.randn(4, in_f, requires_grad=True)
        dy = torch.randn(4, out_f)
        y_cpu = tl(x)
        y_cpu.backward(dy)
        dx_cpu = x.grad.detach().clone()

        x_in = F.pad(x.detach(), (0, tl.padded_in - in_f)).contiguous()
        y_fb = _gpu_fallback_fwd(
            x_in,
            tl.packed,
            tl.tile_scales,
            tl.lut_f32,
            tl.signs_in,
            tl.out_features,
            tl.padded_in,
            tl.bits,
            tl.trellis_depth,
            tl.a0,
            tl.a1,
            subspace_dim=tl.subspace_dim,
            row_chunk=32,
        )
        dx_fb = _gpu_fallback_bwd_dx(
            dy,
            tl.packed,
            tl.tile_scales,
            tl.lut_f32,
            tl.signs_in,
            tl.out_features,
            tl.padded_in,
            tl.bits,
            tl.trellis_depth,
            tl.a0,
            tl.a1,
            subspace_dim=tl.subspace_dim,
            row_chunk=32,
        )[:, :in_f]
        assert torch.allclose(y_fb, y_cpu.detach(), atol=1e-4, rtol=1e-4)
        assert torch.allclose(dx_fb, dx_cpu, atol=1e-4, rtol=1e-4)


def test_disable_max_ops_env_toggle(monkeypatch):
    monkeypatch.setenv("LOOM_DISABLE_MAX_OPS", "1")
    assert get_max_gpu_ops() is None


def test_max_custom_op_library_cpu_parity():
    pytest.importorskip("max.experimental.torch")
    ops = get_max_gpu_ops()
    assert ops is not None
    assert hasattr(ops, "loom_trellis_linear_fwd")
    assert hasattr(ops, "loom_trellis_linear_bwd_dx")
    assert hasattr(ops, "loom_isoquant_decode_attn")

    # Forward + backward dX for both B=128 (2x128 tiles) and B=64 (4x64 tiles) with partial tail rows.
    for in_f, out_f, expected_b in [(256, 129, 128), (192, 67, 64), (100, 35, 64)]:
        torch.manual_seed(in_f + out_f)
        lin = nn.Linear(in_f, out_f, bias=False)
        tl = TrellisLinear.from_linear(lin, bits=3, trellis_depth=10, seed=7)
        assert tl.subspace_dim == expected_b

        x = torch.randn(4, in_f, requires_grad=True)
        dy = torch.randn(4, out_f)
        y_ref = tl(x)
        y_ref.backward(dy)
        dx_ref = x.grad.detach().clone()

        x_in = F.pad(x.detach(), (0, tl.padded_in - in_f)).contiguous()
        x_rot = _fwht_torch_subspace(x_in, tl.signs_in, tl.subspace_dim, inverse=False).contiguous()
        y_max = torch.empty((4, out_f), dtype=torch.float32)
        ops.loom_trellis_linear_fwd[{"subspace_dim": tl.subspace_dim}](
            y_max, x_rot, tl.packed, tl.tile_scales, tl.lut_f32, tl.op_cfg,
        )
        assert torch.allclose(y_max, y_ref.detach(), atol=1e-4, rtol=1e-4)

        dx_rot = torch.empty((4, tl.padded_in), dtype=torch.float32)
        ops.loom_trellis_linear_bwd_dx[{"subspace_dim": tl.subspace_dim}](
            dx_rot, dy.contiguous(), tl.packed, tl.tile_scales, tl.lut_f32, tl.op_cfg,
        )
        dx_max = _fwht_torch_subspace(dx_rot, tl.signs_in, tl.subspace_dim, inverse=True)[:, :in_f]
        assert torch.allclose(dx_max, dx_ref, atol=1e-4, rtol=1e-4)

    # Batched multi-head GQA IsoQuant attention (with seq_len < max_seq_len and non-pow2 head_dim).
    for head_dim in (64, 96, 128):
        torch.manual_seed(head_dim)
        bsz, n_q, n_kv, seq_len, max_seq = 2, 8, 2, 45, 64
        cache = IsoQuantKVCache(
            n_kv_heads=n_kv, head_dim=head_dim, max_seq_len=max_seq, batch_size=bsz, seed=3
        )
        cache.append(torch.randn(bsz, seq_len, n_kv, head_dim), torch.randn(bsz, seq_len, n_kv, head_dim))
        q = torch.randn(bsz, n_q, head_dim)
        out_ref = cache.decode_attention(q)

        q_pad = F.pad(q.to(torch.float32), (0, cache.padded_dim - head_dim)).contiguous()
        kp = torch.from_numpy(cache.k_packed[:, :, :seq_len, :]).contiguous()
        ks = torch.from_numpy(cache.k_scales[:, :, :seq_len]).contiguous()
        vp = torch.from_numpy(cache.v_packed[:, :, :seq_len, :]).contiguous()
        vs = torch.from_numpy(cache.v_scales[:, :, :seq_len]).contiguous()
        qk = torch.from_numpy(cache.quats_k).contiguous()
        qv = torch.from_numpy(cache.quats_v).contiguous()
        cb = torch.from_numpy(cache.codebook).contiguous()
        sc = torch.tensor([1.0 / math.sqrt(float(head_dim))], dtype=torch.float32)
        out_max = torch.empty((bsz, n_q, cache.padded_dim), dtype=torch.float32)
        ops.loom_isoquant_decode_attn(out_max, q_pad, kp, ks, vp, vs, qk, qv, cb, sc)
        assert torch.allclose(out_max[:, :, :head_dim], out_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_cuda_trellis_linear_qlora_and_isoquant_parity(monkeypatch):
    # Test both PyTorch chunked CUDA fallback and (when MAX is installed) MAX Mojo GPU ops.
    modes = [("fallback", "1")]
    if get_max_gpu_ops() is not None:
        modes.append(("max_gpu", None))

    for mode_name, disable_val in modes:
        if disable_val is None:
            monkeypatch.delenv("LOOM_DISABLE_MAX_OPS", raising=False)
        else:
            monkeypatch.setenv("LOOM_DISABLE_MAX_OPS", disable_val)

        for in_f, out_f in [(256, 129), (192, 67)]:
            torch.manual_seed(in_f + out_f)
            lin = nn.Linear(in_f, out_f, bias=True)
            tl_cpu = TrellisLinear.from_linear(lin, bits=3, trellis_depth=10, seed=9)
            qlora_cpu = TrellisQLoRALinear(tl_cpu, r=8, alpha=16.0)
            with torch.no_grad():
                qlora_cpu.lora_B.normal_(0.0, 0.05)

            tl_gpu = TrellisLinear(tl_cpu.to_quantized_matrix(), bias=lin.bias).cuda()
            qlora_gpu = TrellisQLoRALinear(tl_gpu, r=8, alpha=16.0)
            with torch.no_grad():
                qlora_gpu.lora_A.copy_(qlora_cpu.lora_A.cuda())
                qlora_gpu.lora_B.copy_(qlora_cpu.lora_B.cuda())

            x_cpu = torch.randn(4, in_f, requires_grad=True)
            x_gpu = x_cpu.detach().cuda().requires_grad_(True)
            dy_cpu = torch.randn(4, out_f)
            dy_gpu = dy_cpu.cuda()

            y_cpu = qlora_cpu(x_cpu)
            y_cpu.backward(dy_cpu)
            y_gpu = qlora_gpu(x_gpu)
            y_gpu.backward(dy_gpu)

            assert torch.allclose(y_gpu.detach().cpu(), y_cpu.detach(), atol=1e-4, rtol=1e-4), mode_name
            assert torch.allclose(x_gpu.grad.cpu(), x_cpu.grad, atol=1e-4, rtol=1e-4), mode_name
            assert torch.allclose(qlora_gpu.lora_A.grad.cpu(), qlora_cpu.lora_A.grad, atol=1e-4, rtol=1e-4)
            assert torch.allclose(qlora_gpu.lora_B.grad.cpu(), qlora_cpu.lora_B.grad, atol=1e-4, rtol=1e-4)

        for head_dim in (96, 128):
            torch.manual_seed(head_dim + 10)
            cache = IsoQuantKVCache(n_kv_heads=2, head_dim=head_dim, max_seq_len=64, batch_size=2, seed=4)
            cache.append(torch.randn(2, 40, 2, head_dim), torch.randn(2, 40, 2, head_dim))
            q_cpu = torch.randn(2, 8, head_dim)
            out_cpu = cache.decode_attention(q_cpu)
            out_gpu = cache.decode_attention(q_cpu.cuda())
            assert out_gpu.device.type == "cuda"
            assert torch.allclose(out_gpu.cpu(), out_cpu, atol=1e-4, rtol=1e-4), mode_name


def test_collect_hessians_no_cross_layer_aliasing():
    from loom.hf import collect_hessians

    class TwoBlockNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.b0_a = nn.Linear(32, 32, bias=False)
            self.b0_b = nn.Linear(32, 32, bias=False)
            self.block1 = nn.Module()
            self.block1.proj = nn.Linear(32, 32, bias=False)

        def forward(self, x):
            y = self.b0_a(x) + self.b0_b(x)
            return self.block1.proj(y * 3.0)

    torch.manual_seed(0)
    net = TwoBlockNet()
    x = torch.randn(4, 32)
    h = collect_hessians(net, [x], {"b0_a", "b0_b", "block1.proj"})
    assert h["b0_a"] is h["b0_b"]
    assert h["block1.proj"] is not h["b0_a"]
    assert not torch.allclose(h["block1.proj"], h["b0_a"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_cuda_cptc_viterbi_encode_decode_parity(monkeypatch):
    import numpy as np
    from loom.quantize import CPTCTQIRCodec

    ops = get_max_gpu_ops()
    if ops is None or not hasattr(ops, "loom_cptc_encode_tiles"):
        pytest.skip("MAX GPU CPTC encode op unavailable")

    rng = np.random.default_rng(11)
    tiles = rng.standard_normal((64, 256)).astype(np.float32) * 0.05
    for bits in (2, 3, 4):
        codec = CPTCTQIRCodec(bits=bits, trellis_depth=10, beam_width=0)
        p_gpu, s_gpu = codec.encode_tiles_gpu(torch.from_numpy(tiles).cuda())
        d_gpu = codec.decode_tiles_gpu(p_gpu, s_gpu).cpu().numpy()

        monkeypatch.setenv("LOOM_DISABLE_MAX_OPS", "1")
        p_cpu, s_cpu = codec.encode_tiles(tiles)
        d_cpu = codec.decode_tiles(p_cpu, s_cpu)
        monkeypatch.delenv("LOOM_DISABLE_MAX_OPS", raising=False)

        mse_gpu = float(np.mean((tiles - d_gpu) ** 2))
        mse_cpu = float(np.mean((tiles - d_cpu) ** 2))
        assert abs(mse_gpu - mse_cpu) / max(mse_cpu, 1e-12) < 1e-3
        assert np.allclose(s_gpu.cpu().numpy(), s_cpu, atol=1e-5, rtol=1e-5)

