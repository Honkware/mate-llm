"""Tests for native CUDA C++ decode extension (loom.cuda_ext)."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from loom import cuda_ext
from loom.cptc import make_codebook
from loom.e8_kv import (
    E8_RATE_CONFIGS,
    E8RateConfig,
    _E8_G_CPU,
    _E8_G_INV_CPU,
    _decode_e8_blocks,
    _encode_e8_blocks,
    _pack_e8_payload,
    _rotate_forward,
    _rotate_inverse,
)
from loom.kv_cache import random_so4_quaternions
from loom.linear import _fwht_torch_subspace, _gpu_tile_decode_chunk


# ---------------------------------------------------------------------------
# Helpers for E8 rates including q=4 (bpb=16 and bpb=19)
# ---------------------------------------------------------------------------


def _e8_bytes_per_vec(n_blocks: int, bpb: int) -> int:
    if bpb == 24:
        return n_blocks * 3
    if bpb == 32:
        return n_blocks * 4
    if bpb == 27:
        return n_blocks * 3 + ((n_blocks + 7) // 8) * 3
    if bpb == 19:
        return n_blocks * 2 + ((n_blocks + 7) // 8) * 3
    if bpb == 16:
        return n_blocks * 2
    raise ValueError(f"unsupported bpb={bpb}")


def _pack_e8_any(codes: torch.Tensor, beta_idx: torch.Tensor, bpb: int, q: int) -> torch.Tensor:
    if bpb in (24, 27, 32):
        cfg = E8RateConfig(name="test", q=q, bits_per_block=bpb, betas=(1.0,) * 8)
        return _pack_e8_payload(codes, beta_idx, cfg)
    shape = codes.shape
    c = codes.reshape(-1).to(torch.int64)
    n_blocks = shape[-1]
    c_bytes = torch.stack(
        ((c & 0xFF).to(torch.uint8), ((c >> 8) & 0xFF).to(torch.uint8)), dim=-1
    ).reshape(*shape[:-1], n_blocks * 2)
    if bpb == 16:
        return c_bytes
    b = beta_idx.reshape(*shape[:-1], n_blocks).to(torch.int64)
    pad_g = (8 - (n_blocks % 8)) % 8
    if pad_g:
        b = torch.nn.functional.pad(b, (0, pad_g))
    b_grp = b.reshape(*shape[:-1], -1, 8)
    shifts = torch.arange(8, dtype=torch.int64, device=c.device) * 3
    b24 = ((b_grp & 0x7) << shifts).sum(dim=-1)
    b_bytes = torch.stack(
        (
            (b24 & 0xFF).to(torch.uint8),
            ((b24 >> 8) & 0xFF).to(torch.uint8),
            ((b24 >> 16) & 0xFF).to(torch.uint8),
        ),
        dim=-1,
    ).reshape(*shape[:-1], -1)
    return torch.cat((c_bytes, b_bytes), dim=-1)


def _e8_rate_params(q: int, bpb: int) -> tuple[float, ...]:
    if q == 6:
        return E8_RATE_CONFIGS["3.0"].betas
    if q == 8:
        return E8_RATE_CONFIGS["3.375"].betas
    if q == 12:
        return E8_RATE_CONFIGS["4.0"].betas
    if bpb == 16:
        return (1.05,) * 8
    return (0.55, 0.70, 0.85, 1.00, 1.15, 1.30, 1.50, 1.75)


# ---------------------------------------------------------------------------
# Non-CUDA tests (always run on CPU and GPU machines)
# ---------------------------------------------------------------------------


def test_is_available_graceful_and_disable_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    avail = cuda_ext.is_available()
    assert isinstance(avail, bool)
    if not torch.cuda.is_available():
        assert avail is False

    monkeypatch.setenv("LOOM_DISABLE_CUDA_EXT", "1")
    assert cuda_ext.is_available() is False
    with pytest.raises(RuntimeError, match="LOOM_DISABLE_CUDA_EXT"):
        cuda_ext.get_cuda_ext()


def test_cuda_source_presence_syntax_and_ascii() -> None:
    src_path = cuda_ext.cuda_source_path()
    assert src_path.is_file()
    report = cuda_ext.verify_cuda_source_syntax(src_path)
    assert report["ascii_only"] is True
    assert report["balanced_delimiters"] is True
    assert report["lines"] > 200

    # Enforce plain ASCII across all 3 owned files.
    for path in (
        src_path,
        Path(cuda_ext.__file__).resolve(),
        Path(__file__).resolve(),
    ):
        raw = path.read_bytes()
        assert all(b < 128 for b in raw), f"non-ASCII byte found in {path}"


def test_dtype_code_roundtrip() -> None:
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        code = cuda_ext.dtype_to_code(dt)
        assert cuda_ext.code_to_dtype(code) == dt

    with pytest.raises(ValueError):
        cuda_ext.dtype_to_code(torch.int32)
    with pytest.raises(ValueError):
        cuda_ext.code_to_dtype(99)


def test_custom_ops_registered_and_fake_tensor_tracing() -> None:
    for op_name in (
        "signed_fwht",
        "trellis_gemv",
        "e8_decode_attn",
        "e8_pack_token",
        "e8_rotate",
        "rmsnorm_fwht",
    ):
        assert hasattr(torch.ops.loom, op_name), f"missing torch.ops.loom.{op_name}"

    with FakeTensorMode():
        x = torch.empty((4, 256), dtype=torch.bfloat16)
        signs = torch.empty((256,), dtype=torch.int8)
        x_rot = cuda_ext.signed_fwht(x, signs, subspace_dim=128, inverse=False)
        assert x_rot.shape == (4, 256)
        assert x_rot.dtype == torch.float32

        x_unpadded = torch.empty((4, 192), dtype=torch.bfloat16)
        norm_w = torch.empty((192,), dtype=torch.bfloat16)
        x_norm_rot = cuda_ext.rmsnorm_fwht(
            x_unpadded, norm_w, signs, eps=1e-6, subspace_dim=128
        )
        assert x_norm_rot.shape == (4, 256)
        assert x_norm_rot.dtype == torch.float32

        packed = torch.empty((8 * 2 * 96,), dtype=torch.uint8)
        scales = torch.empty((8 * 2,), dtype=torch.float32)
        lut = torch.empty((64,), dtype=torch.float32)
        for dt in (torch.float32, torch.float16, torch.bfloat16):
            y = cuda_ext.trellis_gemv(
                x_rot, packed, scales, lut,
                out_features=16, padded_in=256, bits=3, trellis_depth=12,
                a0=0xD8B5, a1=0xD3BD, subspace_dim=128, out_dtype=dt,
            )
            assert y.shape == (4, 16)
            assert y.dtype == dt

        q_rot = torch.empty((2, 8, 128), dtype=torch.float32)
        kp = torch.empty((2, 2, 64, 54), dtype=torch.uint8)
        kr = torch.empty((2, 2, 64), dtype=torch.float16)
        vp = torch.empty((2, 2, 64, 48), dtype=torch.uint8)
        vr = torch.empty((2, 2, 64), dtype=torch.float16)
        betas = torch.empty((8,), dtype=torch.float32)
        seq_t = torch.empty((1,), dtype=torch.int64)
        attn_out = cuda_ext.e8_decode_attn(
            q_rot, kp, kr, vp, vr, betas, seq_t,
            q_k=8, bpb_k=27, q_v=6, bpb_v=24, attn_scale=1.0 / math.sqrt(128.0),
        )
        assert attn_out.shape == (2, 8, 128)
        assert attn_out.dtype == torch.float32

        x_tok = torch.empty((2, 2, 4, 128), dtype=torch.float32)
        quats_2d = torch.empty((2, 256), dtype=torch.float32)
        rot_fwd = cuda_ext.e8_rotate(x_tok, quats_2d, inverse=False)
        rot_inv = cuda_ext.e8_rotate(rot_fwd, quats_2d.reshape(2, 32, 8), inverse=True)
        assert rot_fwd.shape == (2, 2, 4, 128)
        assert rot_fwd.dtype == torch.float32
        assert rot_inv.shape == (2, 2, 4, 128)
        assert rot_inv.dtype == torch.float32

        pos_t = torch.empty((1,), dtype=torch.int64)
        res = cuda_ext.e8_pack_token(x_tok, betas, kp, kr, pos_t, q_mod=8, bpb=27)
        assert res is None


# ---------------------------------------------------------------------------
# Full CUDA parity + CUDAGraph tests (skipped cleanly when CUDA/nvcc absent)
# ---------------------------------------------------------------------------

_CUDA_SKIP = pytest.mark.skipif(
    not cuda_ext.is_available(), reason="CUDA toolchain unavailable"
)


@_CUDA_SKIP
@pytest.mark.parametrize("subspace_dim", [64, 128])
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("x_dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("sign_dtype", [torch.int8, torch.float32])
def test_cuda_signed_fwht_parity(
    subspace_dim: int,
    inverse: bool,
    x_dtype: torch.dtype,
    sign_dtype: torch.dtype,
) -> None:
    dev = torch.device("cuda")
    rng = torch.Generator(device="cpu").manual_seed(101)
    padded_in = subspace_dim * 4
    x = torch.randn((4, padded_in), generator=rng).to(device=dev, dtype=x_dtype)
    signs = (torch.randint(0, 2, (padded_in,), generator=rng) * 2 - 1).to(
        device=dev, dtype=sign_dtype
    )

    ref = _fwht_torch_subspace(x, signs, subspace_dim, inverse=inverse)
    got = cuda_ext.signed_fwht(x, signs, subspace_dim=subspace_dim, inverse=inverse)
    assert got.dtype == torch.float32
    assert got.shape == ref.shape
    max_err = float((got - ref).abs().max().item())
    assert max_err < 1e-4, f"signed_fwht max_err={max_err}"


@_CUDA_SKIP
@pytest.mark.parametrize("batch_m", [1, 2, 3, 4, 8, 10])
@pytest.mark.parametrize("trellis_depth", [10, 12, 16])
@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("subspace_dim", [64, 128])
def test_cuda_trellis_gemv_parity(
    batch_m: int,
    trellis_depth: int,
    bits: int,
    subspace_dim: int,
) -> None:
    dev = torch.device("cuda")
    rng = torch.Generator(device="cpu").manual_seed(202 + bits * 17 + trellis_depth)
    out_features = 19  # non-multiple of tile_rows (2 or 4)
    padded_in = subspace_dim * 35  # > 32 groups to exercise multi-stage + tail
    tile_rows = 256 // subspace_dim
    total_blocks = (out_features + tile_rows - 1) // tile_rows
    n_groups = padded_in // subspace_dim
    total_tiles = total_blocks * n_groups

    cb = make_codebook(bits=bits, trellis_depth=trellis_depth)
    packed = torch.randint(
        0, 256, (total_tiles * 32 * bits,), dtype=torch.uint8, generator=rng
    ).to(dev)
    scales = (torch.rand((total_tiles,), generator=rng) * 0.5 + 0.1).to(
        device=dev, dtype=torch.float32
    )
    lut = torch.from_numpy(cb.lut_f32.copy()).to(dev)
    x_rot = torch.randn((batch_m, padded_in), generator=rng, dtype=torch.float32).to(dev)

    w_ref = _gpu_tile_decode_chunk(
        packed, scales, lut, 0, out_features, padded_in,
        bits, trellis_depth, cb.a0, cb.a1, subspace_dim,
    )
    y_ref = x_rot @ w_ref.T

    y_f32 = cuda_ext.trellis_gemv(
        x_rot, packed, scales, lut,
        out_features, padded_in, bits, trellis_depth,
        cb.a0, cb.a1, subspace_dim=subspace_dim, out_dtype=torch.float32,
    )
    assert y_f32.dtype == torch.float32
    max_err = float((y_f32 - y_ref).abs().max().item())
    assert max_err < 1e-4, f"trellis_gemv fp32 max_err={max_err}"

    for out_dt, tol in ((torch.float16, 2e-2), (torch.bfloat16, 8e-2)):
        y_cast = cuda_ext.trellis_gemv(
            x_rot, packed, scales, lut,
            out_features, padded_in, bits, trellis_depth,
            cb.a0, cb.a1, subspace_dim=subspace_dim, out_dtype=out_dt,
        )
        assert y_cast.dtype == out_dt
        cast_err = float((y_cast.to(torch.float32) - y_ref.to(out_dt).to(torch.float32)).abs().max().item())
        assert cast_err <= tol


@_CUDA_SKIP
@pytest.mark.parametrize(
    "q_k,bpb_k,q_v,bpb_v",
    [
        (4, 16, 4, 16),
        (4, 19, 4, 19),
        (6, 24, 6, 24),
        (8, 27, 8, 27),
        (12, 32, 12, 32),
        (8, 27, 6, 24),
    ],
)
@pytest.mark.parametrize("rms_dtype", [torch.float16, torch.float32])
def test_cuda_e8_decode_attn_parity(
    q_k: int,
    bpb_k: int,
    q_v: int,
    bpb_v: int,
    rms_dtype: torch.dtype,
) -> None:
    dev = torch.device("cuda")
    rng = torch.Generator(device="cpu").manual_seed(303 + q_k * 13 + q_v)
    b_sz, n_kv_heads, gqa_ratio, max_s, seq_len, dim = 2, 2, 4, 128, 97, 128
    n_q_heads = n_kv_heads * gqa_ratio
    n_blocks = dim // 8
    attn_scale = 1.0 / math.sqrt(float(dim))

    betas_k = torch.tensor(_e8_rate_params(q_k, bpb_k), dtype=torch.float32, device=dev)
    betas_v = torch.tensor(_e8_rate_params(q_v, bpb_v), dtype=torch.float32, device=dev)
    g_mat = _E8_G_CPU.to(dev)
    g_inv = _E8_G_INV_CPU.to(dev)

    k_raw = torch.randn((b_sz, n_kv_heads, seq_len, dim), generator=rng).to(dev)
    v_raw = torch.randn((b_sz, n_kv_heads, seq_len, dim), generator=rng).to(dev)
    q_rot = torch.randn((b_sz, n_q_heads, dim), generator=rng).to(dev)

    k_rms_act = torch.sqrt((k_raw * k_raw).mean(dim=-1).clamp_min(1e-12)).to(rms_dtype)
    v_rms_act = torch.sqrt((v_raw * v_raw).mean(dim=-1).clamp_min(1e-12)).to(rms_dtype)

    cfg_k = E8RateConfig("k", q_k, bpb_k, tuple(betas_k.tolist()))
    cfg_v = E8RateConfig("v", q_v, bpb_v, tuple(betas_v.tolist()))
    bk_enc = betas_k[:1] if bpb_k == 16 else betas_k
    bv_enc = betas_v[:1] if bpb_v == 16 else betas_v

    k_codes, k_bi = _encode_e8_blocks(
        (k_raw / k_rms_act.to(torch.float32).unsqueeze(-1)).reshape(b_sz, n_kv_heads, seq_len, n_blocks, 8),
        cfg_k, g_mat, g_inv, bk_enc,
    )
    v_codes, v_bi = _encode_e8_blocks(
        (v_raw / v_rms_act.to(torch.float32).unsqueeze(-1)).reshape(b_sz, n_kv_heads, seq_len, n_blocks, 8),
        cfg_v, g_mat, g_inv, bv_enc,
    )

    bpv_k = _e8_bytes_per_vec(n_blocks, bpb_k)
    bpv_v = _e8_bytes_per_vec(n_blocks, bpb_v)
    k_packed = torch.zeros((b_sz, n_kv_heads, max_s, bpv_k), dtype=torch.uint8, device=dev)
    v_packed = torch.zeros((b_sz, n_kv_heads, max_s, bpv_v), dtype=torch.uint8, device=dev)
    k_rms = torch.zeros((b_sz, n_kv_heads, max_s), dtype=rms_dtype, device=dev)
    v_rms = torch.zeros((b_sz, n_kv_heads, max_s), dtype=rms_dtype, device=dev)

    k_packed[:, :, :seq_len, :] = _pack_e8_any(k_codes, k_bi, bpb_k, q_k)
    v_packed[:, :, :seq_len, :] = _pack_e8_any(v_codes, v_bi, bpb_v, q_v)
    k_rms[:, :, :seq_len] = k_rms_act
    v_rms[:, :, :seq_len] = v_rms_act

    k_dec = (
        _decode_e8_blocks(k_codes, k_bi, cfg_k, g_mat, bk_enc).reshape(b_sz, n_kv_heads, seq_len, dim)
        * k_rms_act.to(torch.float32).unsqueeze(-1)
    )
    v_dec = (
        _decode_e8_blocks(v_codes, v_bi, cfg_v, g_mat, bv_enc).reshape(b_sz, n_kv_heads, seq_len, dim)
        * v_rms_act.to(torch.float32).unsqueeze(-1)
    )

    q_g = q_rot.reshape(b_sz, n_kv_heads, gqa_ratio, dim)
    scores = torch.einsum("bhgd,bhsd->bhgs", q_g, k_dec) * attn_scale
    probs = torch.softmax(scores, dim=-1)
    out_ref = torch.einsum("bhgs,bhsd->bhgd", probs, v_dec).reshape(b_sz, n_q_heads, dim)

    seq_t = torch.tensor([seq_len], dtype=torch.int64, device=dev)
    out_got = cuda_ext.e8_decode_attn(
        q_rot, k_packed, k_rms, v_packed, v_rms, betas_k, seq_t,
        q_k=q_k, bpb_k=bpb_k, q_v=q_v, bpb_v=bpb_v, attn_scale=attn_scale,
        v_betas=betas_v,
    )
    max_err = float((out_got - out_ref).abs().max().item())
    assert max_err < 1e-4, f"e8_decode_attn max_err={max_err} for ({q_k}/{bpb_k}, {q_v}/{bpb_v})"


@_CUDA_SKIP
@pytest.mark.parametrize("q_mod,bpb", [(4, 16), (4, 19), (6, 24), (8, 27), (12, 32)])
def test_cuda_e8_pack_token_parity(q_mod: int, bpb: int) -> None:
    dev = torch.device("cuda")
    rng = torch.Generator(device="cpu").manual_seed(404 + q_mod * 7 + bpb)
    b_sz, n_kv_heads, seq_add, max_s, dim, pos = 2, 2, 4, 32, 128, 5
    n_blocks = dim // 8
    bpv = _e8_bytes_per_vec(n_blocks, bpb)

    x_rot = torch.randn((b_sz, n_kv_heads, seq_add, dim), generator=rng, dtype=torch.float32).to(dev)
    betas = torch.tensor(_e8_rate_params(q_mod, bpb), dtype=torch.float32, device=dev)
    dst_packed = torch.zeros((b_sz, n_kv_heads, max_s, bpv), dtype=torch.uint8, device=dev)
    dst_rms = torch.zeros((b_sz, n_kv_heads, max_s), dtype=torch.float16, device=dev)

    cuda_ext.e8_pack_token(x_rot, betas, dst_packed, dst_rms, pos=pos, q_mod=q_mod, bpb=bpb)

    rms_ref = torch.sqrt((x_rot * x_rot).mean(dim=-1).clamp_min(1e-12))
    rms_got = dst_rms[:, :, pos : pos + seq_add].to(torch.float32)
    assert float((rms_got - rms_ref.to(torch.float16).to(torch.float32)).abs().max().item()) < 1e-3

    cfg = E8RateConfig("p", q_mod, bpb, tuple(betas.tolist()))
    b_enc = betas[:1] if bpb == 16 else betas
    codes_ref, bi_ref = _encode_e8_blocks(
        (x_rot / rms_ref.unsqueeze(-1)).reshape(b_sz, n_kv_heads, seq_add, n_blocks, 8),
        cfg, _E8_G_CPU.to(dev), _E8_G_INV_CPU.to(dev), b_enc,
    )
    packed_ref = _pack_e8_any(codes_ref, bi_ref, bpb, q_mod)
    packed_got = dst_packed[:, :, pos : pos + seq_add, :]
    assert packed_got.shape == packed_ref.shape

    # Reconstruct each packed token via e8_decode_attn (1-token slices) and verify MSE matches reference.
    dec_ref = (
        _decode_e8_blocks(codes_ref, bi_ref, cfg, _E8_G_CPU.to(dev), b_enc)
        .reshape(b_sz, n_kv_heads, seq_add, dim)
        * dst_rms[:, :, pos : pos + seq_add].to(torch.float32).unsqueeze(-1)
    )
    ref_mse = float(((x_rot - dec_ref) ** 2).mean().item())

    dec_got_tokens = []
    q_zero = torch.zeros((b_sz, n_kv_heads, dim), dtype=torch.float32, device=dev)
    for t_i in range(seq_add):
        one_p = packed_got[:, :, t_i : t_i + 1, :].contiguous()
        one_r = dst_rms[:, :, pos + t_i : pos + t_i + 1].contiguous()
        seq_1 = torch.tensor([1], dtype=torch.int64, device=dev)
        dec_got_tokens.append(
            cuda_ext.e8_decode_attn(
                q_zero, one_p, one_r, one_p, one_r, betas, seq_1,
                q_k=q_mod, bpb_k=bpb, q_v=q_mod, bpb_v=bpb, attn_scale=1.0,
            )
        )
    dec_got = torch.stack(dec_got_tokens, dim=2)
    got_mse = float(((x_rot - dec_got) ** 2).mean().item())
    assert abs(got_mse - ref_mse) < 1e-4, f"pack_token MSE mismatch: got={got_mse} vs ref={ref_mse}"


@_CUDA_SKIP
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("x_dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("quats_3d", [False, True])
def test_cuda_e8_rotate_parity(
    head_dim: int,
    inverse: bool,
    x_dtype: torch.dtype,
    quats_3d: bool,
) -> None:
    dev = torch.device("cuda")
    rng = torch.Generator(device="cpu").manual_seed(606 + head_dim + int(inverse) * 31)
    # Use odd total_vecs (B=1, H=3, S=5 -> 15 vectors) to exercise D=64 half-warp tail guard.
    b_sz, n_heads, s_len = 1, 3, 5
    x = torch.randn((b_sz, n_heads, s_len, head_dim), generator=rng).to(device=dev, dtype=x_dtype)
    quats = torch.from_numpy(random_so4_quaternions(n_heads, head_dim, seed=77)).to(dev)
    q_arg = quats.reshape(n_heads, head_dim // 4, 8) if quats_3d else quats

    x_f32 = x.to(torch.float32)
    ref = _rotate_inverse(x_f32, quats) if inverse else _rotate_forward(x_f32, quats)
    got = cuda_ext.e8_rotate(x, q_arg, inverse=inverse)

    assert got.dtype == torch.float32
    assert got.shape == ref.shape
    max_err = float((got - ref).abs().max().item())
    assert max_err < 1e-5, f"e8_rotate (D={head_dim}, inv={inverse}) max_err={max_err}"

    # Verify exact orthogonality round-trip when x is float32.
    if x_dtype == torch.float32:
        back = cuda_ext.e8_rotate(got, q_arg, inverse=not inverse)
        rt_err = float((back - x_f32).abs().max().item())
        assert rt_err < 1e-5, f"e8_rotate round-trip err={rt_err}"


@_CUDA_SKIP
@pytest.mark.parametrize(
    "in_features,padded_in,subspace_dim",
    [
        (128, 128, 64),
        (128, 128, 128),
        (192, 256, 128),
        (256, 256, 64),
        (256, 256, 128),
        (4096, 4096, 64),
        (4096, 4096, 128),
    ],
)
@pytest.mark.parametrize("x_dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("sign_dtype", [torch.int8, torch.float32])
def test_cuda_rmsnorm_fwht_parity(
    in_features: int,
    padded_in: int,
    subspace_dim: int,
    x_dtype: torch.dtype,
    sign_dtype: torch.dtype,
) -> None:
    dev = torch.device("cuda")
    rng = torch.Generator(device="cpu").manual_seed(707 + in_features + subspace_dim)
    batch_m = 4
    eps = 1e-6

    x = torch.randn((batch_m, in_features), generator=rng).to(device=dev, dtype=x_dtype)
    norm_w = (torch.randn((in_features,), generator=rng) * 0.5 + 1.0).to(
        device=dev, dtype=x_dtype
    )
    signs = (torch.randint(0, 2, (padded_in,), generator=rng) * 2 - 1).to(
        device=dev, dtype=sign_dtype
    )

    x_norm_ref = F.rms_norm(x.to(torch.float32), (in_features,), norm_w.to(torch.float32), eps)
    if padded_in > in_features:
        x_norm_ref = F.pad(x_norm_ref, (0, padded_in - in_features))
    ref = _fwht_torch_subspace(x_norm_ref, signs, subspace_dim, inverse=False)

    got = cuda_ext.rmsnorm_fwht(x, norm_w, signs, eps=eps, subspace_dim=subspace_dim)
    assert got.dtype == torch.float32
    assert got.shape == ref.shape
    max_err = float((got - ref).abs().max().item())
    assert max_err < 1e-4, (
        f"rmsnorm_fwht (in={in_features}, pad={padded_in}, B={subspace_dim}) max_err={max_err}"
    )


@_CUDA_SKIP
def test_cuda_graph_capture_and_replay() -> None:
    dev = torch.device("cuda")
    rng = torch.Generator(device="cpu").manual_seed(505)

    # Static buffers for graph capture across all 6 custom ops (including M=4 GEMV).
    subspace_dim = 128
    padded_in = 256
    out_features = 16
    bits, trellis_depth = 3, 12
    cb = make_codebook(bits=bits, trellis_depth=trellis_depth)
    total_tiles = ((out_features + 1) // 2) * (padded_in // subspace_dim)

    x_in = torch.randn((1, padded_in), generator=rng, dtype=torch.bfloat16).to(dev)
    x_in_m4 = torch.randn((4, padded_in), generator=rng, dtype=torch.bfloat16).to(dev)
    norm_w = (torch.randn((padded_in,), generator=rng) * 0.5 + 1.0).to(
        device=dev, dtype=torch.bfloat16
    )
    signs = (torch.randint(0, 2, (padded_in,), generator=rng) * 2 - 1).to(
        device=dev, dtype=torch.int8
    )
    packed = torch.randint(
        0, 256, (total_tiles * 32 * bits,), dtype=torch.uint8, generator=rng
    ).to(dev)
    scales = (torch.rand((total_tiles,), generator=rng) * 0.5 + 0.1).to(dev)
    lut = torch.from_numpy(cb.lut_f32.copy()).to(dev)

    b_sz, n_kv, n_q, max_s, dim = 1, 2, 4, 64, 128
    gqa = n_q // n_kv
    q_mod, bpb = 8, 27
    bpv = _e8_bytes_per_vec(dim // 8, bpb)
    betas = torch.tensor(_e8_rate_params(q_mod, bpb), dtype=torch.float32, device=dev)
    quats_k = torch.from_numpy(random_so4_quaternions(n_kv, dim, seed=11)).to(dev)
    quats_v = torch.from_numpy(random_so4_quaternions(n_kv, dim, seed=29)).to(dev)
    k_packed = torch.zeros((b_sz, n_kv, max_s, bpv), dtype=torch.uint8, device=dev)
    v_packed = torch.zeros((b_sz, n_kv, max_s, bpv), dtype=torch.uint8, device=dev)
    k_rms = torch.zeros((b_sz, n_kv, max_s), dtype=torch.float16, device=dev)
    v_rms = torch.zeros((b_sz, n_kv, max_s), dtype=torch.float16, device=dev)
    k_new = torch.randn((b_sz, n_kv, 1, dim), generator=rng, dtype=torch.float32).to(dev)
    v_new = torch.randn((b_sz, n_kv, 1, dim), generator=rng, dtype=torch.float32).to(dev)
    q_raw = torch.randn((b_sz, n_kv, gqa, dim), generator=rng, dtype=torch.float32).to(dev)
    pos_t = torch.tensor([0], dtype=torch.int64, device=dev)
    seq_t = torch.tensor([1], dtype=torch.int64, device=dev)

    def step() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_rot = cuda_ext.rmsnorm_fwht(
            x_in, norm_w, signs, eps=1e-6, subspace_dim=subspace_dim
        )
        y = cuda_ext.trellis_gemv(
            x_rot, packed, scales, lut,
            out_features, padded_in, bits, trellis_depth,
            cb.a0, cb.a1, subspace_dim=subspace_dim, out_dtype=torch.bfloat16,
        )
        x_rot_m4 = cuda_ext.signed_fwht(
            x_in_m4, signs, subspace_dim=subspace_dim, inverse=False
        )
        y_m4 = cuda_ext.trellis_gemv(
            x_rot_m4, packed, scales, lut,
            out_features, padded_in, bits, trellis_depth,
            cb.a0, cb.a1, subspace_dim=subspace_dim, out_dtype=torch.bfloat16,
        )
        k_rot = cuda_ext.e8_rotate(k_new, quats_k, inverse=False)
        v_rot = cuda_ext.e8_rotate(v_new, quats_v, inverse=False)
        q_rot = cuda_ext.e8_rotate(q_raw, quats_k, inverse=False).reshape(b_sz, n_q, dim)
        cuda_ext.e8_pack_token(k_rot, betas, k_packed, k_rms, pos_t, q_mod=q_mod, bpb=bpb)
        cuda_ext.e8_pack_token(v_rot, betas, v_packed, v_rms, pos_t, q_mod=q_mod, bpb=bpb)
        attn_rot = cuda_ext.e8_decode_attn(
            q_rot, k_packed, k_rms, v_packed, v_rms, betas, seq_t,
            q_k=q_mod, bpb_k=bpb, q_v=q_mod, bpb_v=bpb,
            attn_scale=1.0 / math.sqrt(float(dim)),
        ).reshape(b_sz, n_kv, gqa, dim)
        attn = cuda_ext.e8_rotate(attn_rot, quats_v, inverse=True).reshape(b_sz, n_q, dim)
        return y, y_m4, attn

    # Warmup on capture stream before CUDA Graph capture.
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            step()
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_graph, y_m4_graph, attn_graph = step()

    # Mutate inputs + dynamic pos/seq_len and replay without re-capturing.
    x_in.copy_(torch.randn((1, padded_in), generator=rng, dtype=torch.bfloat16).to(dev))
    x_in_m4.copy_(torch.randn((4, padded_in), generator=rng, dtype=torch.bfloat16).to(dev))
    k_new.copy_(torch.randn((b_sz, n_kv, 1, dim), generator=rng, dtype=torch.float32).to(dev))
    v_new.copy_(torch.randn((b_sz, n_kv, 1, dim), generator=rng, dtype=torch.float32).to(dev))
    q_raw.copy_(torch.randn((b_sz, n_kv, gqa, dim), generator=rng, dtype=torch.float32).to(dev))
    pos_t.fill_(1)
    seq_t.fill_(2)
    g.replay()
    torch.cuda.synchronize()

    y_eager, y_m4_eager, attn_eager = step()
    assert torch.allclose(y_graph.to(torch.float32), y_eager.to(torch.float32), atol=1e-4)
    assert torch.allclose(y_m4_graph.to(torch.float32), y_m4_eager.to(torch.float32), atol=1e-4)
    assert torch.allclose(attn_graph, attn_eager, atol=1e-4)
