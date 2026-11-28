"""Tests for native CUDA C++ decode extension (mate.cuda_ext)."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from mate import cuda_ext
from mate.cptc import make_codebook
from mate.e8_kv import (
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
from mate.kv_cache import random_so4_quaternions
from mate.linear import _fwht_torch_subspace, _gpu_tile_decode_chunk


# Helpers for E8 rates including q=4 (bpb=16 and bpb=19)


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


# Non-CUDA tests (always run on CPU and GPU machines)


def test_is_available_graceful_and_disable_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    avail = cuda_ext.is_available()
    assert isinstance(avail, bool)
    if not torch.cuda.is_available():
        assert avail is False

    monkeypatch.setenv("MATE_DISABLE_CUDA_EXT", "1")
    assert cuda_ext.is_available() is False
    with pytest.raises(RuntimeError, match="MATE_DISABLE_CUDA_EXT"):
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
        assert hasattr(torch.ops.mate, op_name), f"missing torch.ops.mate.{op_name}"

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


def test_cuda_build_cache_and_prebuilt_guard(tmp_path, monkeypatch) -> None:
    import json
    from mate.cuda_ext import _build

    jobs = _build._default_max_jobs()
    assert 2 <= jobs <= 11

    monkeypatch.setenv("MATE_CUDA_EXT_CACHE", str(tmp_path))
    monkeypatch.delenv("MATE_CUDA_FORCE_REBUILD", raising=False)
    monkeypatch.delenv("MATE_CUDA_EXT_PREBUILT", raising=False)

    fp = _build._cuda_build_fingerprint()
    assert len(fp["src_hash"]) == 16
    assert len(fp["flags_hash"]) == 8

    bdir = _build._cache_build_dir()
    assert bdir.is_dir()
    assert fp["flags_hash"] in bdir.name

    fake_so = bdir / "mate_cuda_ext_native.so"
    fake_meta = bdir / "mate_cuda_meta.json"
    fake_so.write_bytes(b"not-an-elf")
    bad_fp = dict(fp)
    bad_fp["src_hash"] = "0" * 16
    fake_meta.write_text(json.dumps(bad_fp), encoding="utf-8")
    assert _build._meta_matches(fake_meta, fp) is False
    assert _build._try_load_prebuilt(bdir, fp) is None

    fake_meta.write_text(json.dumps(fp), encoding="utf-8")
    assert _build._meta_matches(fake_meta, fp) is True
    # Invalid binary falls back cleanly to None instead of crashing.
    assert _build._try_load_prebuilt(bdir, fp) is None


# Full CUDA parity + CUDAGraph tests (skipped cleanly when CUDA/nvcc absent)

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


@_CUDA_SKIP
@pytest.mark.parametrize(
    "bits,trellis_depth,subspace_dim,out_features,padded_in,with_residual",
    [
        (3, 10, 128, 256, 512, False),
        (3, 10, 128, 2048, 512, True),
        (2, 10, 128, 128, 256, False),
        (4, 10, 128, 256, 512, True),
        (3, 12, 128, 128, 256, False),
        (3, 14, 128, 128, 256, False),
        (3, 10, 64, 192, 256, True),
    ],
)
def test_cuda_trellis_gemv_v3_and_tc_v3_parity(
    bits: int,
    trellis_depth: int,
    subspace_dim: int,
    out_features: int,
    padded_in: int,
    with_residual: bool,
) -> None:
    dev = torch.device("cuda")
    rng = torch.Generator(device="cpu").manual_seed(909 + bits * 17 + trellis_depth * 31 + out_features)
    cb = make_codebook(bits=bits, trellis_depth=trellis_depth)
    tile_rows = 256 // subspace_dim
    n_blocks = (out_features + tile_rows - 1) // tile_rows
    n_groups = padded_in // subspace_dim
    words_per_tile = 8 * bits

    packed = torch.randint(0, 256, (n_blocks * n_groups * words_per_tile * 4,), generator=rng, dtype=torch.uint8).to(dev)
    scales = (torch.rand((n_blocks * n_groups,), generator=rng, dtype=torch.float32) * 0.4 + 0.05).to(dev)
    lut = torch.as_tensor(cb.lut_f32, dtype=torch.float32, device=dev)

    x1 = torch.randn((1, padded_in), generator=rng, dtype=torch.float32).to(dev)
    x4 = torch.randn((4, padded_in), generator=rng, dtype=torch.float32).to(dev)
    res1 = torch.randn((1, out_features), generator=rng, dtype=torch.bfloat16).to(dev) if with_residual else None
    res4 = torch.randn((4, out_features), generator=rng, dtype=torch.bfloat16).to(dev) if with_residual else None

    y_ref1 = cuda_ext.trellis_gemv(
        x1, packed, scales, lut, out_features, padded_in, bits, trellis_depth, cb.a0, cb.a1, subspace_dim, torch.float32
    )
    if res1 is not None:
        y_ref1 = y_ref1 + res1.float()

    y_v3 = cuda_ext.trellis_gemv_v3(
        x1, packed, scales, lut, out_features, padded_in, bits, trellis_depth, cb.a0, cb.a1, subspace_dim, torch.float32,
        residual=res1,
    )
    tol_v3 = 1e-2 if trellis_depth in (11, 12) else 1e-4
    err_v3 = float((y_v3 - y_ref1).abs().max().item())
    assert err_v3 < tol_v3, f"trellis_gemv_v3 err={err_v3} (L={trellis_depth}, K={bits}, B={subspace_dim})"

    y_ref4 = cuda_ext.trellis_gemv(
        x4, packed, scales, lut, out_features, padded_in, bits, trellis_depth, cb.a0, cb.a1, subspace_dim, torch.float32
    )
    if res4 is not None:
        y_ref4 = y_ref4 + res4.float()
    y_tc3 = cuda_ext.trellis_gemv_tc_v3(
        x4, packed, scales, lut, out_features, padded_in, bits, trellis_depth, cb.a0, cb.a1, subspace_dim, torch.float32,
        residual=res4,
    )
    err_tc3 = float((y_tc3 - y_ref4).abs().max().item())
    assert torch.allclose(y_tc3, y_ref4, rtol=1.5e-2, atol=1e-1), (
        f"trellis_gemv_tc_v3 err={err_tc3} (L={trellis_depth}, K={bits}, B={subspace_dim})"
    )


@_CUDA_SKIP
@pytest.mark.parametrize("batch_m", [1, 4, 8])
@pytest.mark.parametrize("in_features", [256, 261])
def test_cuda_nf12_gemv_exact_parity_and_graph(batch_m: int, in_features: int) -> None:
    from mate.nf12 import NF12Linear

    dev = torch.device("cuda")
    torch.manual_seed(77 + batch_m * 13 + in_features)
    out_features = 512
    lin = torch.nn.Linear(in_features, out_features, bias=True, device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        # Inject zeros and extreme finite exponents to exercise escape paths.
        lin.weight[0, :8] = 0.0
        lin.weight[1, 0] = 1e-20
        lin.weight[2, 0] = 1e20
    nf12_lin = NF12Linear.from_linear(lin).to(dev)
    x = torch.randn((batch_m, in_features), device=dev, dtype=torch.bfloat16)

    y_ref_f32 = torch.nn.functional.linear(x.float(), lin.weight.float(), lin.bias.float())
    y_got_f32 = cuda_ext.nf12_gemv(
        x,
        nf12_lin.low_bytes,
        nf12_lin.meta,
        nf12_lin.escapes,
        nf12_lin.exp_base,
        nf12_lin.out_features,
        nf12_lin.in_features,
        bias=nf12_lin.bias,
        out_dtype=torch.float32,
    )
    assert torch.allclose(y_got_f32, y_ref_f32, rtol=1e-4, atol=1e-4)
    y_got_bf16 = nf12_lin(x)
    assert torch.allclose(y_got_bf16.float(), y_ref_f32.to(torch.bfloat16).float(), rtol=1e-2, atol=1e-3)

    # Verify CUDA-Graph capture compatibility.
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _ = nf12_lin(x)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_g = nf12_lin(x)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(y_g, nf12_lin(x))


@_CUDA_SKIP
@pytest.mark.parametrize("m_tok,head_dim,subspace_dim", [(1, 128, 128), (4, 128, 128), (2, 64, 64), (1, 96, 64)])
def test_cuda_bhsd_to_fwht_parity(m_tok: int, head_dim: int, subspace_dim: int) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(313 + m_tok * 11 + head_dim)
    b_sz, n_heads = 1, 8
    in_features = n_heads * head_dim
    padded_in = ((in_features + subspace_dim - 1) // subspace_dim) * subspace_dim
    attn_bhsd = torch.randn((b_sz, n_heads, m_tok, head_dim), device=dev, dtype=torch.bfloat16)
    signs = torch.where(torch.rand((padded_in,), device=dev) > 0.5, 1, -1).to(torch.int8)

    got = cuda_ext.bhsd_to_fwht(attn_bhsd, signs, padded_in=padded_in, subspace_dim=subspace_dim)
    flat = attn_bhsd.transpose(1, 2).reshape(b_sz * m_tok, in_features)
    if padded_in > in_features:
        flat = torch.nn.functional.pad(flat, (0, padded_in - in_features))
    ref = cuda_ext.signed_fwht(flat.contiguous(), signs, subspace_dim).reshape(b_sz, m_tok, padded_in)
    max_err = float((got - ref).abs().max().item())
    assert max_err < 1e-4, f"bhsd_to_fwht max_err={max_err}"


def test_cuda_e8_v3_source_syntax() -> None:
    src = cuda_ext.cuda_source_path().parent / "mate_e8_v3.cu"
    assert src.is_file()
    raw = src.read_bytes()
    assert all(b < 128 for b in raw), "mate_e8_v3.cu must be plain ASCII"
    text = raw.decode("ascii")
    assert "mate_cuda_e8_decode_attn_v3" in text
    assert "e8v3_d8_packed" in text
    assert "e8v3_unpack_warp" in text


@_CUDA_SKIP
@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("subspace_dim", [64, 128])
def test_cuda_trellis_gemv_v3_poly_alu_parity(bits: int, subspace_dim: int) -> None:
    from mate.cptc import is_ih4_dp4a_lut, make_codebook

    dev = torch.device("cuda")
    rng = torch.Generator(device="cpu").manual_seed(909 + bits * 31 + subspace_dim)
    trellis_depth = 10
    cb = make_codebook(trellis_depth=trellis_depth, bits=bits, ih4_dp4a=True)
    assert is_ih4_dp4a_lut(cb.lut_f32)
    out_features = 2048
    padded_in = 1024
    tile_rows = 256 // subspace_dim
    n_blocks = (out_features + tile_rows - 1) // tile_rows
    n_groups = padded_in // subspace_dim
    words_per_tile = 8 * bits

    packed = torch.randint(
        0, 256, (n_blocks * n_groups * words_per_tile * 4,), generator=rng, dtype=torch.uint8
    ).to(dev)
    scales = (torch.rand((n_blocks * n_groups,), generator=rng, dtype=torch.float32) * 0.4 + 0.05).to(dev)
    lut = torch.as_tensor(cb.lut_f32, dtype=torch.float32, device=dev)
    x1 = torch.randn((1, padded_in), generator=rng, dtype=torch.float32).to(dev)
    res1 = torch.randn((1, out_features), generator=rng, dtype=torch.bfloat16).to(dev)

    y_ref = cuda_ext.trellis_gemv_v3(
        x1, packed, scales, lut, out_features, padded_in, bits, trellis_depth,
        cb.a0, cb.a1, subspace_dim, torch.float32, residual=res1, poly_alu=False,
    )
    y_alu = cuda_ext.trellis_gemv_v3(
        x1, packed, scales, lut, out_features, padded_in, bits, trellis_depth,
        cb.a0, cb.a1, subspace_dim, torch.float32, residual=res1, poly_alu=True,
    )
    err = float((y_alu - y_ref).abs().max().item())
    assert err < 2e-4, f"ih4_dp4a M=1 parity err={err} (K={bits}, B={subspace_dim})"

    # Verify M=4 BF16 Tensor Core kernel decodes IH4-DP4A identically (within BF16 tolerance)
    x4 = x1.expand(4, -1).contiguous()
    res4 = res1.expand(4, -1).contiguous()
    y_tc = cuda_ext.trellis_gemv_tc_v3(
        x4, packed, scales, lut, out_features, padded_in, bits, trellis_depth,
        cb.a0, cb.a1, subspace_dim, torch.float32, residual=res4,
    )
    tc_err = float((y_tc[0] - y_alu[0]).abs().max().item())
    assert tc_err < 0.25, f"ih4_dp4a M=4 TC parity err={tc_err} (K={bits}, B={subspace_dim})"


@_CUDA_SKIP
@pytest.mark.parametrize("rate_name", ["3.375", "2.375", "2.0", "3.0"])
@pytest.mark.parametrize("head_dim,seq_len,g_tile", [(128, 513, 2), (128, 513, 4), (64, 131, 2), (256, 67, 2)])
def test_cuda_e8_decode_attn_v3_parity_and_graph(
    rate_name: str, head_dim: int, seq_len: int, g_tile: int
) -> None:
    from mate.e8_kv import E8LatticeKVCache

    dev = torch.device("cuda")
    torch.manual_seed(555 + head_dim + seq_len + g_tile)
    b_sz, n_kv_heads, gqa_ratio = 1, 4, 4
    n_q_heads = n_kv_heads * gqa_ratio
    max_seq = seq_len + 16

    cache = E8LatticeKVCache(
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        max_seq_len=max_seq,
        batch_size=b_sz,
        rate=rate_name,
        device=dev,
    )
    k = torch.randn((b_sz, seq_len, n_kv_heads, head_dim), device=dev, dtype=torch.bfloat16)
    v = torch.randn((b_sz, seq_len, n_kv_heads, head_dim), device=dev, dtype=torch.bfloat16)
    cache.append(k, v)

    q = torch.randn((b_sz, n_q_heads, head_dim), device=dev, dtype=torch.float32)
    seq_t = torch.tensor([seq_len], dtype=torch.int64, device=dev)
    bk = torch.zeros(8, dtype=torch.float32, device=dev)
    bk[: cache.betas_k.numel()] = cache.betas_k.to(device=dev, dtype=torch.float32)
    bv = torch.zeros(8, dtype=torch.float32, device=dev)
    bv[: cache.betas_v.numel()] = cache.betas_v.to(device=dev, dtype=torch.float32)
    scale = 1.0 / (head_dim ** 0.5)

    p_out = torch.empty((b_sz, n_q_heads, 16, head_dim), dtype=torch.float32, device=dev)
    p_m = torch.empty((b_sz, n_q_heads, 16), dtype=torch.float32, device=dev)
    p_l = torch.empty((b_sz, n_q_heads, 16), dtype=torch.float32, device=dev)

    y_ref = cuda_ext.e8_decode_attn_v2(
        q, cache.k_packed, cache.k_rms, cache.v_packed, cache.v_rms,
        bk, seq_t, cache.cfg_k.q, cache.cfg_k.bits_per_block,
        cache.cfg_v.q, cache.cfg_v.bits_per_block, scale,
        v_betas=bv, quats_k=cache.quats_k, quats_v=cache.quats_v,
        partial_out=p_out, partial_m=p_m, partial_l=p_l,
        seq_len_hint=max_seq, max_splits=16,
    )
    y_v3 = cuda_ext.e8_decode_attn_v3(
        q, cache.k_packed, cache.k_rms, cache.v_packed, cache.v_rms,
        bk, seq_t, cache.cfg_k.q, cache.cfg_k.bits_per_block,
        cache.cfg_v.q, cache.cfg_v.bits_per_block, scale,
        v_betas=bv, quats_k=cache.quats_k, quats_v=cache.quats_v,
        partial_out=p_out, partial_m=p_m, partial_l=p_l,
        seq_len_hint=max_seq, max_splits=16, g_tile_mode=g_tile,
    )
    max_err = float((y_v3 - y_ref).abs().max().item())
    assert max_err < 1e-4, f"e8_decode_attn_v3 err={max_err} (rate={rate_name}, D={head_dim}, S={seq_len}, G={g_tile})"

    if rate_name == "3.375" and head_dim == 128 and g_tile == 2:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            _ = cuda_ext.e8_decode_attn_v3(
                q, cache.k_packed, cache.k_rms, cache.v_packed, cache.v_rms,
                bk, seq_t, cache.cfg_k.q, cache.cfg_k.bits_per_block,
                cache.cfg_v.q, cache.cfg_v.bits_per_block, scale,
                v_betas=bv, quats_k=cache.quats_k, quats_v=cache.quats_v,
                partial_out=p_out, partial_m=p_m, partial_l=p_l,
                seq_len_hint=max_seq, max_splits=16, g_tile_mode=g_tile,
            )
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_g = cuda_ext.e8_decode_attn_v3(
                q, cache.k_packed, cache.k_rms, cache.v_packed, cache.v_rms,
                bk, seq_t, cache.cfg_k.q, cache.cfg_k.bits_per_block,
                cache.cfg_v.q, cache.cfg_v.bits_per_block, scale,
                v_betas=bv, quats_k=cache.quats_k, quats_v=cache.quats_v,
                partial_out=p_out, partial_m=p_m, partial_l=p_l,
                seq_len_hint=max_seq, max_splits=16, g_tile_mode=g_tile,
            )
        g.replay()
        torch.cuda.synchronize()
        assert torch.allclose(y_g, y_v3, atol=1e-5, rtol=1e-5)


@_CUDA_SKIP
def test_cuda_gdn_decode_step_parity_and_graph() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(777)
    b_sz, nk, nv, dk, dv, ksz = 1, 16, 48, 128, 128, 4
    c_dim = 2 * nk * dk + nv * dv

    x_new = torch.randn((b_sz, c_dim), device=dev, dtype=torch.bfloat16)
    conv_state_ref = torch.randn((b_sz, c_dim, ksz), device=dev, dtype=torch.bfloat16)
    conv_state_got = conv_state_ref.clone()
    conv_w = torch.randn((c_dim, ksz), device=dev, dtype=torch.bfloat16)

    # Reference conv1d update + silu
    conv_state_ref = torch.cat([conv_state_ref[:, :, 1:], x_new.unsqueeze(-1)], dim=-1)
    y_conv_ref = torch.nn.functional.silu((conv_state_ref.float() * conv_w.float().unsqueeze(0)).sum(dim=-1)).to(torch.bfloat16)
    y_conv_got = cuda_ext.causal_conv1d_update(x_new, conv_state_got, conv_w, None, True)
    assert torch.allclose(conv_state_got, conv_state_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(y_conv_got.float(), y_conv_ref.float(), atol=2e-2, rtol=2e-2)

    # Reference Gated DeltaNet recurrent step + RMSNormGated
    z = torch.randn((b_sz, nv * dv), device=dev, dtype=torch.bfloat16)
    a = torch.randn((b_sz, nv), device=dev, dtype=torch.bfloat16)
    b = torch.randn((b_sz, nv), device=dev, dtype=torch.bfloat16)
    A_log = torch.randn((nv,), device=dev, dtype=torch.float32) * 0.5
    dt_bias = torch.ones((nv,), device=dev, dtype=torch.float32)
    norm_w = torch.ones((dv,), device=dev, dtype=torch.bfloat16) + 0.1 * torch.randn((dv,), device=dev, dtype=torch.bfloat16)
    state_ref = torch.randn((b_sz, nv, dk, dv), device=dev, dtype=torch.float32) * 0.1
    state_got = state_ref.clone()

    q, k, v = torch.split(y_conv_ref.float(), [nk * dk, nk * dk, nv * dv], dim=-1)
    q = q.view(b_sz, nk, dk).repeat_interleave(nv // nk, dim=1)
    k = k.view(b_sz, nk, dk).repeat_interleave(nv // nk, dim=1)
    v = v.view(b_sz, nv, dv)
    q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) / (dk ** 0.5)
    k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
    g = -A_log.exp() * torch.nn.functional.softplus(a.float() + dt_bias)
    decay = g.exp()[..., None, None]
    beta = torch.sigmoid(b.float()).unsqueeze(-1)
    s = state_ref * decay
    kv_mem = (s * k.unsqueeze(-1)).sum(dim=-2)
    delta = (v - kv_mem) * beta
    s = s + k.unsqueeze(-1) * delta.unsqueeze(-2)
    out = (s * q.unsqueeze(-1)).sum(dim=-2)
    out = out * torch.rsqrt((out * out).mean(dim=-1, keepdim=True) + 1e-6)
    out = (out * norm_w.float() * torch.nn.functional.silu(z.float().view(b_sz, nv, dv))).reshape(b_sz, nv * dv).to(torch.bfloat16)

    got_out = cuda_ext.gdn_decode_step(
        y_conv_ref, z, a, b, A_log, dt_bias, norm_w, state_got, nk, nv, dk, dv, 1e-6
    )
    assert float((state_got - s).abs().max().item()) < 1e-4
    assert float((got_out.float() - out.float()).abs().max().item()) < 3e-2


@_CUDA_SKIP
@pytest.mark.parametrize("rate", ["r4v4", "r4v2", "r2v2"])
@pytest.mark.parametrize("head_dim,seq_len", [(128, 257), (64, 129), (256, 65), (512, 65), (512, 1299)])
def test_cuda_r4kv_parity_and_graph(rate: str, head_dim: int, seq_len: int) -> None:
    from mate.fast_decode import StaticR4KVCache

    dev = torch.device("cuda")
    torch.manual_seed(818 + head_dim + seq_len)
    n_kv_heads, gqa_ratio = 4, 4
    n_q_heads = n_kv_heads * gqa_ratio
    max_seq = seq_len + 16

    cache = StaticR4KVCache(
        num_layers=1,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        max_seq_len=max_seq,
        rate=rate,
        device=dev,
        dtype=torch.bfloat16,
    )
    k = torch.randn((1, n_kv_heads, seq_len, head_dim), device=dev, dtype=torch.bfloat16)
    v = torch.randn((1, n_kv_heads, seq_len, head_dim), device=dev, dtype=torch.bfloat16)
    cache.write_range(0, k, v, 0)

    q = torch.randn((1, n_q_heads, 1, head_dim), device=dev, dtype=torch.bfloat16)
    scale = head_dim ** -0.5
    seq_t = torch.tensor([seq_len], dtype=torch.int64, device=dev)
    pos_t = torch.tensor([seq_len - 1], dtype=torch.int64, device=dev)

    # Exact reference over unpacked R4KV tensors (must match kernel bit-tightly!)
    k_unp = cache._unpack_prefix(cache.k_packed[0], cache.k_scales[0], seq_len, cache.k_bits)
    v_unp = cache._unpack_prefix(cache.v_packed[0], cache.v_scales[0], seq_len, cache.v_bits)
    k_exp = k_unp.repeat_interleave(gqa_ratio, dim=1)
    v_exp = v_unp.repeat_interleave(gqa_ratio, dim=1)
    y_ref = torch.nn.functional.scaled_dot_product_attention(
        q.float(), k_exp, v_exp, scale=scale
    )

    y_got = cache.attend_m_graph(0, q, pos_t, seq_t, scaling=scale).float()
    max_err = float((y_got - y_ref).abs().max().item())
    assert max_err < 2e-2, f"r4kv parity err={max_err} (rate={rate}, D={head_dim}, S={seq_len})"

    # Also verify cosine similarity vs unquantized FP32 attention
    y_fp32 = torch.nn.functional.scaled_dot_product_attention(
        q.float(), k.float().repeat_interleave(gqa_ratio, dim=1),
        v.float().repeat_interleave(gqa_ratio, dim=1), scale=scale,
    )
    cos_sim = float(torch.nn.functional.cosine_similarity(y_got.reshape(-1), y_fp32.reshape(-1), dim=0).item())
    min_cos = 0.98 if rate == "r4v4" else (0.90 if rate == "r4v2" else 0.80)
    assert cos_sim > min_cos, f"r4kv quality cos_sim={cos_sim} < {min_cos} (rate={rate})"


@_CUDA_SKIP
@pytest.mark.parametrize("subspace_dim", [64, 128])
def test_cuda_geglu_packed_fwht_i8_parity(subspace_dim: int) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(919 + subspace_dim)
    inter_dim = 512
    gu = torch.randn((1, 1, inter_dim * 2), device=dev, dtype=torch.bfloat16)
    signs = (torch.randint(0, 2, (inter_dim,), device=dev, dtype=torch.int8) * 2 - 1)
    x_i8, x_sc = cuda_ext.geglu_packed_fwht_i8(gu, signs, padded_in=inter_dim, subspace_dim=subspace_dim)

    g, u = gu[..., :inter_dim].float(), gu[..., inter_dim:].float()
    act = torch.nn.functional.gelu(g, approximate="tanh") * u
    rot = cuda_ext.signed_fwht(act.reshape(-1, inter_dim), signs, subspace_dim=subspace_dim).reshape(1, 1, inter_dim)
    deq = (x_i8.float().view(1, 1, -1, subspace_dim) * x_sc.unsqueeze(-1)).reshape_as(rot)
    max_err = float((deq - rot).abs().max().item())
    assert max_err < 5e-2, f"geglu_packed_fwht_i8 max_err={max_err}"


@_CUDA_SKIP
@pytest.mark.parametrize("subspace_dim", [64, 128])
def test_cuda_gdn_decode_step_fwht_i8_parity(subspace_dim: int) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(933 + subspace_dim)
    b_sz, nk, nv, dk, dv = 1, 16, 48, 128, 128
    c_dim = 2 * nk * dk + nv * dv
    qkv = torch.randn((b_sz, c_dim), device=dev, dtype=torch.bfloat16)
    z = torch.randn((b_sz, nv * dv), device=dev, dtype=torch.bfloat16)
    a = torch.randn((b_sz, nv), device=dev, dtype=torch.bfloat16)
    b = torch.randn((b_sz, nv), device=dev, dtype=torch.bfloat16)
    A_log = torch.randn((nv,), device=dev, dtype=torch.float32) * 0.5
    dt_bias = torch.ones((nv,), device=dev, dtype=torch.float32)
    norm_w = torch.ones((dv,), device=dev, dtype=torch.bfloat16) + 0.1 * torch.randn((dv,), device=dev, dtype=torch.bfloat16)
    state_ref = torch.randn((b_sz, nv, dk, dv), device=dev, dtype=torch.float32) * 0.1
    state_got = state_ref.clone()
    signs = (torch.randint(0, 2, (nv * dv,), device=dev, dtype=torch.int8) * 2 - 1)

    y_ref = cuda_ext.gdn_decode_step(qkv, z, a, b, A_log, dt_bias, norm_w, state_ref, nk, nv, dk, dv, 1e-6)
    rot_ref = cuda_ext.signed_fwht(y_ref.float(), signs, subspace_dim=subspace_dim).reshape(b_sz, 1, nv * dv)

    out_i8, out_sc = cuda_ext.gdn_decode_step_fwht_i8(
        qkv, z, a, b, A_log, dt_bias, norm_w, state_got, signs, nk, nv, dk, dv, subspace_dim, 1e-6
    )
    assert float((state_got - state_ref).abs().max().item()) < 1e-5
    deq = (out_i8.float().view(b_sz, 1, -1, subspace_dim) * out_sc.unsqueeze(-1)).reshape_as(rot_ref)
    max_err = float((deq - rot_ref).abs().max().item())
    assert max_err < 5e-2, f"gdn_decode_step_fwht_i8 max_err={max_err} (sub={subspace_dim})"


@_CUDA_SKIP
@pytest.mark.parametrize("head_dim,rope_dim,n_kv_heads,gqa_ratio", [(256, 64, 4, 6), (512, 128, 2, 8)])
def test_cuda_r4kv_partial_rope_and_gtile_parity(
    head_dim: int, rope_dim: int, n_kv_heads: int, gqa_ratio: int
) -> None:
    from mate.fast_decode import StaticR4KVCache
    from mate.hybrid_decode import _apply_partial_rope

    dev = torch.device("cuda")
    torch.manual_seed(977 + head_dim + rope_dim + gqa_ratio)
    n_q_heads = n_kv_heads * gqa_ratio
    seq_len = 1311
    max_seq = seq_len + 16
    cache = StaticR4KVCache(
        num_layers=1, n_kv_heads=n_kv_heads, head_dim=head_dim,
        max_seq_len=max_seq, rate="r4v4", device=dev, dtype=torch.bfloat16,
    )
    k_pre = torch.randn((1, n_kv_heads, seq_len - 1, head_dim), device=dev, dtype=torch.bfloat16)
    v_pre = torch.randn((1, n_kv_heads, seq_len - 1, head_dim), device=dev, dtype=torch.bfloat16)
    cache.write_range(0, k_pre, v_pre, 0)

    q_raw = torch.randn((1, 1, n_q_heads, head_dim), device=dev, dtype=torch.bfloat16)
    k_raw = torch.randn((1, 1, n_kv_heads, head_dim), device=dev, dtype=torch.bfloat16)
    v_raw = torch.randn((1, 1, n_kv_heads, head_dim), device=dev, dtype=torch.bfloat16)
    qw = torch.ones((head_dim,), device=dev, dtype=torch.bfloat16) + 0.1 * torch.randn((head_dim,), device=dev, dtype=torch.bfloat16)
    kw = torch.ones((head_dim,), device=dev, dtype=torch.bfloat16) + 0.1 * torch.randn((head_dim,), device=dev, dtype=torch.bfloat16)
    ang = torch.randn((max_seq, rope_dim), device=dev, dtype=torch.float32)
    cos_c = torch.cos(ang).to(torch.bfloat16)
    sin_c = torch.sin(ang).to(torch.bfloat16)
    pos_t = torch.tensor([seq_len - 1], dtype=torch.int64, device=dev)
    seq_t = torch.tensor([seq_len], dtype=torch.int64, device=dev)
    scale = head_dim ** -0.5

    y_got = cache.fused_qk_norm_rope_pack_and_attend(
        0, q_raw, k_raw, v_raw, (qw, 1e-6, 0.0), (kw, 1e-6, 0.0),
        cos_c, sin_c, pos_t, seq_t, scaling=scale,
    ).float()

    qn = torch.nn.functional.rms_norm(q_raw.float(), (head_dim,), qw.float(), 1e-6).transpose(1, 2)
    kn = torch.nn.functional.rms_norm(k_raw.float(), (head_dim,), kw.float(), 1e-6).transpose(1, 2)
    cos_p = cos_c[seq_len - 1].float().view(1, 1, 1, rope_dim)
    sin_p = sin_c[seq_len - 1].float().view(1, 1, 1, rope_dim)
    q_r, _ = _apply_partial_rope(qn, kn, cos_p, sin_p)

    k_unp = cache._unpack_prefix(cache.k_packed[0], cache.k_scales[0], seq_len, cache.k_bits)
    v_unp = cache._unpack_prefix(cache.v_packed[0], cache.v_scales[0], seq_len, cache.v_bits)
    y_ref = torch.nn.functional.scaled_dot_product_attention(
        q_r, k_unp.repeat_interleave(gqa_ratio, dim=1), v_unp.repeat_interleave(gqa_ratio, dim=1), scale=scale
    )
    max_err = float((y_got - y_ref).abs().max().item())
    assert max_err < 3e-2, f"partial_rope/g_tile parity err={max_err} (D={head_dim}, rot={rope_dim}, gqa={gqa_ratio})"


@_CUDA_SKIP
@pytest.mark.parametrize("subspace_dim", [64, 128])
@pytest.mark.parametrize("use_scalar", [False, True])
def test_cuda_gemma_postnorm_res_rmsnorm_fwht_i8_parity(subspace_dim: int, use_scalar: bool) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(988 + subspace_dim + (10 if use_scalar else 0))
    dim = 3840
    sub = torch.randn((1, 1, dim), device=dev, dtype=torch.bfloat16)
    res = torch.randn((1, 1, dim), device=dev, dtype=torch.bfloat16)
    pw = torch.randn((dim,), device=dev, dtype=torch.bfloat16) * 0.2
    nw = torch.randn((dim,), device=dev, dtype=torch.bfloat16) * 0.2
    sc_t = torch.tensor(0.875, device=dev, dtype=torch.bfloat16) if use_scalar else None
    signs = (torch.randint(0, 2, (dim,), device=dev, dtype=torch.int8) * 2 - 1)

    x_i8, x_sc, res_got = cuda_ext.gemma_postnorm_res_rmsnorm_fwht_i8(
        sub, res, pw, 1e-6, 1.0, sc_t, nw, 1e-6, 1.0, signs, padded_in=dim, subspace_dim=subspace_dim
    )

    sub_n = torch.nn.functional.rms_norm(sub.float(), (dim,), (pw.float() + 1.0), 1e-6)
    res_ref = res.float() + sub_n
    if sc_t is not None:
        res_ref = res_ref * sc_t.float()
    assert float((res_got.float() - res_ref).abs().max().item()) < 5e-2
    pre_n = torch.nn.functional.rms_norm(res_ref, (dim,), (nw.float() + 1.0), 1e-6)
    rot_ref = cuda_ext.signed_fwht(pre_n.reshape(-1, dim), signs, subspace_dim=subspace_dim).reshape(1, 1, dim)
    deq = (x_i8.float().view(1, 1, -1, subspace_dim) * x_sc.unsqueeze(-1)).reshape_as(rot_ref)
    assert float((deq - rot_ref).abs().max().item()) < 8e-2


@_CUDA_SKIP
@pytest.mark.parametrize("head_dim,subspace_dim,seq_len", [(256, 64, 1024), (256, 128, 1024), (512, 128, 1311)])
def test_cuda_r4kv_o_signs_256_512_and_vnorm_parity(head_dim: int, subspace_dim: int, seq_len: int) -> None:
    from mate.fast_decode import StaticR4KVCache

    dev = torch.device("cuda")
    torch.manual_seed(991 + head_dim + subspace_dim)
    n_kv_heads = 8 if head_dim == 256 else 2
    n_q_heads = 16
    max_seq = seq_len if head_dim == 256 else (seq_len + 16)
    cache = StaticR4KVCache(
        num_layers=1, n_kv_heads=n_kv_heads, head_dim=head_dim,
        max_seq_len=max_seq, rate="r4v4", device=dev, dtype=torch.bfloat16,
    )
    k_pre = torch.randn((1, n_kv_heads, seq_len - 1, head_dim), device=dev, dtype=torch.bfloat16)
    v_pre = torch.randn((1, n_kv_heads, seq_len - 1, head_dim), device=dev, dtype=torch.bfloat16)
    cache.write_range(0, k_pre, v_pre, 0)

    q_raw = torch.randn((1, 1, n_q_heads, head_dim), device=dev, dtype=torch.bfloat16)
    k_raw = torch.randn((1, 1, n_kv_heads, head_dim), device=dev, dtype=torch.bfloat16)
    v_raw = torch.randn((1, 1, n_kv_heads, head_dim), device=dev, dtype=torch.bfloat16) * 3.0
    ang = torch.randn((max_seq + 32, head_dim), device=dev, dtype=torch.float32)
    cos_c = torch.cos(ang).to(torch.bfloat16)
    sin_c = torch.sin(ang).to(torch.bfloat16)
    pos_t = torch.tensor([seq_len - 1], dtype=torch.int64, device=dev)
    seq_t = torch.tensor([seq_len], dtype=torch.int64, device=dev)
    o_signs = (torch.randint(0, 2, (n_q_heads * head_dim,), device=dev, dtype=torch.int8) * 2 - 1)
    scale = head_dim ** -0.5

    o_i8, o_sc = cache.fused_qk_norm_rope_pack_and_attend(
        0, q_raw, k_raw, v_raw, None, None, cos_c, sin_c, pos_t, seq_t,
        scaling=scale, o_signs=o_signs, o_quant_i8=True, o_subspace_dim=subspace_dim, v_norm_eps=1e-6,
    )
    v_norm_ref = torch.nn.functional.rms_norm(v_raw, (head_dim,), None, 1e-6)
    y_ref = cache.fused_qk_norm_rope_pack_and_attend(
        0, q_raw, k_raw, v_norm_ref, None, None, cos_c, sin_c, pos_t, seq_t, scaling=scale, keep_f32=True,
    )
    flat_ref = y_ref.transpose(1, 2).reshape(1, n_q_heads * head_dim)
    rot_ref = cuda_ext.signed_fwht(flat_ref, o_signs, subspace_dim=subspace_dim).reshape(1, 1, -1)
    deq = (o_i8.float().view(1, 1, -1, subspace_dim) * o_sc.unsqueeze(-1)).reshape_as(rot_ref)
    max_err = float((deq - rot_ref).abs().max().item())
    assert max_err < 6e-2, f"o_signs_{head_dim}_sub{subspace_dim}_vnorm err={max_err}"


@_CUDA_SKIP
@pytest.mark.parametrize(
    "bits,out_features,padded_in,subspace_dim",
    [
        (3, 512, 5120, 128),
        (3, 5120, 5120, 128),
        (3, 10240, 5120, 128),
        (3, 512, 5120, 64),
        (3, 5120, 5120, 64),
        (3, 10240, 5120, 64),
        (2, 5120, 5120, 128),
        (2, 5120, 5120, 64),
    ],
)
def test_cuda_trellis_gemv_v3_i8_preq_parity(
    bits: int,
    out_features: int,
    padded_in: int,
    subspace_dim: int,
) -> None:
    dev = torch.device("cuda")
    rng = torch.Generator(device="cpu").manual_seed(1101 + bits * 29 + out_features + subspace_dim)
    trellis_depth = 10
    cb = make_codebook(bits=bits, trellis_depth=trellis_depth)
    tile_rows = 256 // subspace_dim
    n_blocks = (out_features + tile_rows - 1) // tile_rows
    n_groups = padded_in // subspace_dim
    words_per_tile = 8 * bits

    packed = torch.randint(
        0, 256, (n_blocks * n_groups * words_per_tile * 4,), generator=rng, dtype=torch.uint8
    ).to(dev)
    scales = (torch.rand((n_blocks * n_groups,), generator=rng, dtype=torch.float32) * 0.4 + 0.05).to(
        device=dev, dtype=torch.float16
    )
    lut = torch.as_tensor(cb.lut_f32, dtype=torch.float32, device=dev)

    x_rot = torch.randn((1, padded_in), generator=rng, dtype=torch.float32).to(dev)
    xg = x_rot.view(1, n_groups, subspace_dim)
    x_sc = (xg.abs().amax(dim=-1) / 127.0).clamp_min(1e-8).contiguous()
    x_i8 = torch.round(xg / x_sc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).reshape(1, padded_in).contiguous()
    x_deq = (x_i8.float().view(1, n_groups, subspace_dim) * x_sc.unsqueeze(-1)).reshape(1, padded_in)

    y_ref = cuda_ext.trellis_gemv(
        x_deq, packed, scales.float(), lut,
        out_features, padded_in, bits, trellis_depth,
        cb.a0, cb.a1, subspace_dim=subspace_dim, out_dtype=torch.float32,
    )
    y_got = cuda_ext.trellis_gemv_v3_i8_preq(
        x_i8, x_sc, packed, scales, lut,
        out_features, padded_in, bits, trellis_depth,
        cb.a0, cb.a1, subspace_dim=subspace_dim, out_dtype=torch.float32,
    )
    cos_sim = float(F.cosine_similarity(y_got.reshape(-1), y_ref.reshape(-1), dim=0).item())
    rel_l2 = float(((y_got - y_ref).norm() / y_ref.norm().clamp_min(1e-6)).item())
    assert cos_sim > 0.999, (
        f"trellis_gemv_v3_i8_preq cos_sim={cos_sim} (K={bits}, out={out_features}, in={padded_in}, B={subspace_dim})"
    )
    assert rel_l2 < 2e-2, (
        f"trellis_gemv_v3_i8_preq rel_l2={rel_l2} (K={bits}, out={out_features}, in={padded_in}, B={subspace_dim})"
    )

    y_bf16 = cuda_ext.trellis_gemv_v3_i8_preq(
        x_i8, x_sc, packed, scales, lut,
        out_features, padded_in, bits, trellis_depth,
        cb.a0, cb.a1, subspace_dim=subspace_dim, out_dtype=torch.bfloat16,
    )
    assert y_bf16.dtype == torch.bfloat16
    assert torch.allclose(y_bf16.float(), y_got.to(torch.bfloat16).float(), rtol=1.5e-2, atol=0.25)


@_CUDA_SKIP
@pytest.mark.parametrize("x_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("subspace_dim", [64, 128])
@pytest.mark.parametrize("with_residual", [True, False])
@pytest.mark.parametrize("weight_offset", [0.0, 1.0])
def test_cuda_residual_rmsnorm_fwht_i8_normed_out_parity(
    x_dtype: torch.dtype,
    subspace_dim: int,
    with_residual: bool,
    weight_offset: float,
) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(1203 + subspace_dim + (17 if with_residual else 0) + int(weight_offset * 5))
    dim = 2048
    eps = 1e-6

    x = (torch.randn((1, 1, dim), device=dev, dtype=torch.float32) * 0.5).to(x_dtype)
    res = (
        (torch.randn((1, 1, dim), device=dev, dtype=torch.float32) * 0.5).to(x_dtype)
        if with_residual
        else None
    )
    nw = (torch.randn((dim,), device=dev, dtype=torch.float32) * 0.25 + (0.0 if weight_offset == 1.0 else 1.0)).to(
        x_dtype
    )
    signs = (torch.randint(0, 2, (dim,), device=dev, dtype=torch.int8) * 2 - 1)

    x_i8_ref, x_sc_ref, res_ref = cuda_ext.residual_rmsnorm_fwht_i8(
        x, res, nw, signs,
        eps=eps, padded_in=dim, subspace_dim=subspace_dim, weight_offset=weight_offset,
    )
    normed_out = torch.empty_like(x)
    x_i8, x_sc, res_got = cuda_ext.residual_rmsnorm_fwht_i8(
        x, res, nw, signs,
        eps=eps, padded_in=dim, subspace_dim=subspace_dim, weight_offset=weight_offset,
        normed_out=normed_out,
    )

    assert torch.equal(x_i8, x_i8_ref)
    assert torch.equal(x_sc, x_sc_ref)
    assert torch.equal(res_got, res_ref)

    h_in = res_got.float() if x_dtype == torch.bfloat16 else ((x.float() + res.float()) if res is not None else x.float())
    eff_w = nw.float() + weight_offset
    norm_ref = F.rms_norm(h_in, (dim,), eff_w, eps)
    if x_dtype == torch.bfloat16:
        norm_ref = norm_ref.to(torch.bfloat16).float()
    atol = 2.5e-2 if x_dtype == torch.bfloat16 else 1e-5
    max_err = float((normed_out.float() - norm_ref).abs().max().item())
    assert max_err < atol, (
        f"residual_rmsnorm_fwht_i8 normed_out max_err={max_err} >= {atol} "
        f"(dtype={x_dtype}, B={subspace_dim}, res={with_residual}, off={weight_offset})"
    )


@_CUDA_SKIP
@pytest.mark.parametrize("subspace_dim", [64, 128])
@pytest.mark.parametrize("with_bias", [False, True])
def test_cuda_conv1d_gdn_decode_step_fwht_i8_parity(subspace_dim: int, with_bias: bool) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(1307 + subspace_dim + (23 if with_bias else 0))
    b_sz, nk, nv, dk, dv, ksz = 1, 16, 48, 128, 128, 4
    c_dim = 2 * nk * dk + nv * dv
    prefill_len = 5
    n_steps = 6

    conv_w = torch.randn((c_dim, ksz), device=dev, dtype=torch.bfloat16) * 0.25
    conv_bias = (
        torch.randn((c_dim,), device=dev, dtype=torch.bfloat16) * 0.1 if with_bias else None
    )
    A_log = torch.randn((nv,), device=dev, dtype=torch.float32) * 0.5
    dt_bias = torch.ones((nv,), device=dev, dtype=torch.float32)
    norm_w = torch.ones((dv,), device=dev, dtype=torch.bfloat16) + 0.1 * torch.randn(
        (dv,), device=dev, dtype=torch.bfloat16
    )
    out_signs = (torch.randint(0, 2, (nv * dv,), device=dev, dtype=torch.int8) * 2 - 1)

    # Simulate a 5-token prefill leaving conv_st_ref in standard shift order [t_1..t_4],
    # then roll conv_st_ring into ring order indexed by pos % ksz.
    prefill_qkv = torch.randn((b_sz, prefill_len, c_dim), device=dev, dtype=torch.bfloat16)
    conv_st_ref = prefill_qkv[:, -ksz:, :].transpose(1, 2).contiguous()
    conv_st_ring = conv_st_ref.clone()
    shift = prefill_len % ksz
    if shift != 0:
        conv_st_ring.copy_(torch.roll(conv_st_ring, shifts=shift, dims=-1))

    state_ref = torch.randn((b_sz, nv, dk, dv), device=dev, dtype=torch.float32) * 0.1
    state_got = state_ref.clone()

    for step in range(n_steps):
        pos = prefill_len + step
        qkv_raw = torch.randn((b_sz, c_dim), device=dev, dtype=torch.bfloat16)
        z = torch.randn((b_sz, nv * dv), device=dev, dtype=torch.bfloat16)
        a = torch.randn((b_sz, nv), device=dev, dtype=torch.bfloat16)
        b = torch.randn((b_sz, nv), device=dev, dtype=torch.bfloat16)

        qkv_conv = cuda_ext.causal_conv1d_update(qkv_raw, conv_st_ref, conv_w, conv_bias, True)
        ref_i8, ref_sc = cuda_ext.gdn_decode_step_fwht_i8(
            qkv_conv, z, a, b, A_log, dt_bias, norm_w, state_ref,
            out_signs, nk, nv, dk, dv, subspace_dim, 1e-6,
        )

        pos_t = torch.tensor([pos], dtype=torch.int64, device=dev)
        got_i8, got_sc = cuda_ext.conv1d_gdn_decode_step_fwht_i8(
            qkv_raw, conv_st_ring, conv_w, conv_bias, pos_t, z, a, b,
            A_log, dt_bias, norm_w, state_got, out_signs,
            nk, nv, dk, dv, subspace_dim, 1e-6,
        )

        state_err = float((state_got - state_ref).abs().max().item())
        assert state_err < 3e-2, f"step {step} state_err={state_err} (sub={subspace_dim}, bias={with_bias})"

        deq_ref = (ref_i8.float().view(b_sz, 1, -1, subspace_dim) * ref_sc.unsqueeze(-1)).reshape(-1)
        deq_got = (got_i8.float().view(b_sz, 1, -1, subspace_dim) * got_sc.unsqueeze(-1)).reshape(-1)
        cos_sim = float(F.cosine_similarity(deq_got, deq_ref, dim=0).item())
        max_err = float((deq_got - deq_ref).abs().max().item())
        assert cos_sim > 0.999, f"step {step} cos_sim={cos_sim} (sub={subspace_dim}, bias={with_bias})"
        assert max_err < 8e-2, f"step {step} max_err={max_err} (sub={subspace_dim}, bias={with_bias})"

    # Verify final ring buffer matches standard shift buffer bit-for-bit after unrolling.
    unroll_shift = -((prefill_len + n_steps) % ksz)
    unrolled = torch.roll(conv_st_ring, shifts=unroll_shift, dims=-1)
    assert torch.equal(unrolled, conv_st_ref)


@_CUDA_SKIP
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("subspace_dim", [64, 128])
@pytest.mark.parametrize("seq_len", [128, 2048])
def test_cuda_r4kv_decode_attn_attn_gate_parity(
    head_dim: int,
    subspace_dim: int,
    seq_len: int,
) -> None:
    from mate.fast_decode import StaticR4KVCache

    dev = torch.device("cuda")
    torch.manual_seed(1409 + head_dim + subspace_dim + seq_len)
    n_kv_heads = 4
    n_q_heads = 16
    max_seq = seq_len + 16
    cache = StaticR4KVCache(
        num_layers=1,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        max_seq_len=max_seq,
        rate="r4v4",
        device=dev,
        dtype=torch.bfloat16,
    )
    k_pre = torch.randn((1, n_kv_heads, seq_len, head_dim), device=dev, dtype=torch.bfloat16)
    v_pre = torch.randn((1, n_kv_heads, seq_len, head_dim), device=dev, dtype=torch.bfloat16)
    cache.write_range(0, k_pre, v_pre, 0)

    # Strided non-contiguous attn_gate sliced from interleaved [q, gate] projection output.
    q_and_gate = torch.randn((1, 1, n_q_heads, head_dim * 2), device=dev, dtype=torch.bfloat16)
    q_in = q_and_gate[:, 0, :, :head_dim].float().contiguous()
    attn_gate = q_and_gate[:, 0, :, head_dim:]
    assert not attn_gate.is_contiguous()
    assert attn_gate.stride(-1) == 1

    o_signs = (torch.randint(0, 2, (n_q_heads * head_dim,), device=dev, dtype=torch.int8) * 2 - 1)
    seq_t = torch.tensor([seq_len], dtype=torch.int64, device=dev)
    scale = head_dim ** -0.5

    eff_max_splits = 1 if seq_len <= 128 else 16
    p_out = torch.empty((1, n_q_heads, eff_max_splits, head_dim), dtype=torch.float32, device=dev)
    p_m = torch.empty((1, n_q_heads, eff_max_splits), dtype=torch.float32, device=dev)
    p_l = torch.empty((1, n_q_heads, eff_max_splits), dtype=torch.float32, device=dev)

    n_groups = (n_q_heads * head_dim) // subspace_dim
    out_i8 = torch.empty((1, 1, n_q_heads * head_dim), dtype=torch.int8, device=dev)
    out_sc = torch.empty((1, 1, n_groups), dtype=torch.float32, device=dev)

    cuda_ext.r4kv_decode_attn(
        q_in,
        cache.k_packed[0], cache.k_scales[0],
        cache.v_packed[0], cache.v_scales[0],
        seq_t, cache.k_bits, cache.v_bits, scale,
        q_is_rotated=False,
        partial_out=p_out, partial_m=p_m, partial_l=p_l,
        seq_len_hint=seq_len, max_splits=eff_max_splits,
        o_signs=o_signs, out_i8=out_i8, out_sc=out_sc,
        attn_gate=attn_gate,
    )

    y_unfused = cuda_ext.r4kv_decode_attn(
        q_in,
        cache.k_packed[0], cache.k_scales[0],
        cache.v_packed[0], cache.v_scales[0],
        seq_t, cache.k_bits, cache.v_bits, scale,
        q_is_rotated=False,
        partial_out=p_out, partial_m=p_m, partial_l=p_l,
        seq_len_hint=seq_len, max_splits=eff_max_splits,
    )
    gated_ref = (y_unfused * torch.sigmoid(attn_gate.float())).reshape(1, n_q_heads * head_dim)
    rot_ref = cuda_ext.signed_fwht(gated_ref, o_signs, subspace_dim=subspace_dim).reshape(1, 1, -1)
    deq_got = (out_i8.float().view(1, 1, -1, subspace_dim) * out_sc.unsqueeze(-1)).reshape_as(rot_ref)

    max_err = float((deq_got - rot_ref).abs().max().item())
    cos_sim = float(F.cosine_similarity(deq_got.reshape(-1), rot_ref.reshape(-1), dim=0).item())
    assert max_err < 5e-2, (
        f"r4kv attn_gate max_err={max_err} (D={head_dim}, sub={subspace_dim}, S={seq_len})"
    )
    assert cos_sim > 0.9995, (
        f"r4kv attn_gate cos_sim={cos_sim} (D={head_dim}, sub={subspace_dim}, S={seq_len})"
    )


@_CUDA_SKIP
def test_cuda_step_advance_parity() -> None:
    dev = torch.device("cuda")
    max_seq_len = 8
    token_id = torch.tensor([[11]], dtype=torch.int64, device=dev)
    next_token = torch.tensor([42], dtype=torch.int64, device=dev)
    pos_t = torch.tensor([5], dtype=torch.int64, device=dev)
    seq_len_t = torch.tensor([6], dtype=torch.int64, device=dev)

    expected = [
        (42, 6, 7),
        (77, 7, 8),
        (99, 7, 8),
        (123, 7, 8),
    ]
    next_vals = [42, 77, 99, 123]
    for nxt_v, (exp_tok, exp_pos, exp_seq) in zip(next_vals, expected):
        next_token.fill_(nxt_v)
        cuda_ext.step_advance(token_id, next_token, pos_t, seq_len_t, max_seq_len)
        assert int(token_id.item()) == exp_tok
        assert int(pos_t.item()) == exp_pos
        assert int(seq_len_t.item()) == exp_seq

    # Verify CUDA-Graph capture + replay safety with 0-d next_token tensor.
    token_id.fill_(0)
    next_tok_0d = torch.tensor(55, dtype=torch.int64, device=dev)
    pos_t.fill_(2)
    seq_len_t.fill_(3)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        cuda_ext.step_advance(token_id, next_tok_0d, pos_t, seq_len_t, max_seq_len)
    torch.cuda.current_stream().wait_stream(s)

    token_id.fill_(0)
    pos_t.fill_(2)
    seq_len_t.fill_(3)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cuda_ext.step_advance(token_id, next_tok_0d, pos_t, seq_len_t, max_seq_len)

    next_tok_0d.fill_(88)
    pos_t.fill_(6)
    seq_len_t.fill_(7)
    g.replay()
    torch.cuda.synchronize()
    assert int(token_id.item()) == 88
    assert int(pos_t.item()) == 7
    assert int(seq_len_t.item()) == 8


@_CUDA_SKIP
@pytest.mark.parametrize(
    "nk,nv,dk,dv",
    [
        (4, 8, 128, 128),
        (4, 8, 64, 64),
    ],
)
def test_cuda_gdn_prefill_chunk_parity(nk: int, nv: int, dk: int, dv: int) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(1511 + dk * 7 + nv)
    b_sz, m = 1, 16
    c_dim = 2 * nk * dk + nv * dv
    norm_eps = 1e-6

    qkv = torch.randn((b_sz, m, c_dim), device=dev, dtype=torch.bfloat16) * 0.5
    z = torch.randn((b_sz, m, nv * dv), device=dev, dtype=torch.bfloat16) * 0.5
    a = torch.randn((b_sz, m, nv), device=dev, dtype=torch.bfloat16) * 0.5
    b = torch.randn((b_sz, m, nv), device=dev, dtype=torch.bfloat16) * 0.5
    A_log = torch.randn((nv,), device=dev, dtype=torch.float32) * 0.5
    dt_bias = torch.ones((nv,), device=dev, dtype=torch.float32)
    norm_w = (torch.ones((dv,), device=dev, dtype=torch.float32) + 0.1 * torch.randn((dv,), device=dev)).to(
        torch.bfloat16
    )

    state_init = torch.randn((b_sz, nv, dk, dv), device=dev, dtype=torch.float32) * 0.1
    state_ref = state_init.clone()
    state_got = state_init.clone()

    ref_outs = []
    for t_i in range(m):
        o_i = cuda_ext.gdn_decode_step(
            qkv[:, t_i, :].contiguous(),
            z[:, t_i, :].contiguous(),
            a[:, t_i, :].contiguous(),
            b[:, t_i, :].contiguous(),
            A_log,
            dt_bias,
            norm_w,
            state_ref,
            nk,
            nv,
            dk,
            dv,
            norm_eps,
        )
        ref_outs.append(o_i)
    out_ref = torch.stack(ref_outs, dim=1)

    out_got = cuda_ext.gdn_prefill_chunk(
        qkv,
        z,
        a,
        b,
        A_log,
        dt_bias,
        norm_w,
        state_got,
        nk,
        nv,
        dk,
        dv,
        norm_eps,
    )

    assert out_got.shape == out_ref.shape
    assert out_got.dtype == out_ref.dtype
    out_err = float((out_got.float() - out_ref.float()).abs().max().item())
    state_err = float((state_got - state_ref).abs().max().item())
    assert out_err < 2e-2, f"gdn_prefill_chunk out_err={out_err} (dk={dk}, dv={dv})"
    assert state_err < 1e-2, f"gdn_prefill_chunk state_err={state_err} (dk={dk}, dv={dv})"


@_CUDA_SKIP
@pytest.mark.parametrize("k_bits,v_bits", [(4, 4), (4, 2), (2, 2)])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_cuda_r4_unpack_range_parity(k_bits: int, v_bits: int, head_dim: int) -> None:
    from mate.fast_decode import StaticR4KVCache

    dev = torch.device("cuda")
    torch.manual_seed(1607 + k_bits * 13 + v_bits * 5 + head_dim)
    rate_map = {(4, 4): "r4v4", (4, 2): "r4v2", (2, 2): "r2v2"}
    n_kv_heads = 4
    max_seq = 48
    seq_len = 35

    cache = StaticR4KVCache(
        num_layers=1,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        max_seq_len=max_seq,
        rate=rate_map[(k_bits, v_bits)],
        device=dev,
        dtype=torch.bfloat16,
    )
    k_in = torch.randn((1, n_kv_heads, seq_len, head_dim), device=dev, dtype=torch.bfloat16)
    v_in = torch.randn((1, n_kv_heads, seq_len, head_dim), device=dev, dtype=torch.bfloat16)
    cache.write_range(0, k_in, v_in, 0)

    for start_pos, end_pos in ((0, seq_len), (7, 29)):
        k_ref = cache._unpack_packed(
            cache.k_packed[0][:, :, start_pos:end_pos, :],
            cache.k_scales[0][:, :, start_pos:end_pos, :],
            k_bits,
        )
        v_ref = cache._unpack_packed(
            cache.v_packed[0][:, :, start_pos:end_pos, :],
            cache.v_scales[0][:, :, start_pos:end_pos, :],
            v_bits,
        )

        k_got_f32, v_got_f32 = cuda_ext.r4_unpack_range(
            cache.k_packed[0],
            cache.k_scales[0],
            cache.v_packed[0],
            cache.v_scales[0],
            start_pos,
            end_pos,
            k_bits,
            v_bits,
            out_dtype=torch.float32,
        )
        assert k_got_f32.shape == k_ref.shape
        assert v_got_f32.shape == v_ref.shape
        assert k_got_f32.dtype == torch.float32
        assert v_got_f32.dtype == torch.float32
        k_err = float((k_got_f32 - k_ref).abs().max().item())
        v_err = float((v_got_f32 - v_ref).abs().max().item())
        assert k_err < 1e-4, f"r4_unpack_range K err={k_err} ({k_bits}/{v_bits}, D={head_dim})"
        assert v_err < 1e-4, f"r4_unpack_range V err={v_err} ({k_bits}/{v_bits}, D={head_dim})"

        k_got_bf16, v_got_bf16 = cuda_ext.r4_unpack_range(
            cache.k_packed[0],
            cache.k_scales[0],
            cache.v_packed[0],
            cache.v_scales[0],
            start_pos,
            end_pos,
            k_bits,
            v_bits,
            out_dtype=torch.bfloat16,
        )
        assert k_got_bf16.dtype == torch.bfloat16
        assert v_got_bf16.dtype == torch.bfloat16
        assert torch.allclose(k_got_bf16.float(), k_ref.to(torch.bfloat16).float(), atol=2e-2, rtol=1e-2)
        assert torch.allclose(v_got_bf16.float(), v_ref.to(torch.bfloat16).float(), atol=2e-2, rtol=1e-2)


@_CUDA_SKIP
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("seq_len", [128, 2048])
def test_cuda_r4kv_skip_o_fwht_parity(head_dim: int, seq_len: int) -> None:
    from mate.fast_decode import StaticR4KVCache, _fwht_last_dim_torch

    dev = torch.device("cuda")
    torch.manual_seed(1709 + head_dim + seq_len)
    n_kv_heads = 4
    n_q_heads = 16
    subspace_dim = 128
    max_seq = seq_len + 16
    cache = StaticR4KVCache(
        num_layers=1,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        max_seq_len=max_seq,
        rate="r4v4",
        device=dev,
        dtype=torch.bfloat16,
    )
    k_pre = torch.randn((1, n_kv_heads, seq_len, head_dim), device=dev, dtype=torch.bfloat16)
    v_pre = torch.randn((1, n_kv_heads, seq_len, head_dim), device=dev, dtype=torch.bfloat16)
    cache.write_range(0, k_pre, v_pre, 0)

    q_in = torch.randn((1, n_q_heads, head_dim), device=dev, dtype=torch.float32)
    seq_t = torch.tensor([seq_len], dtype=torch.int64, device=dev)
    scale = head_dim ** -0.5

    eff_max_splits = 1 if seq_len <= 128 else 16
    p_out = torch.empty((1, n_q_heads, eff_max_splits, head_dim), dtype=torch.float32, device=dev)
    p_m = torch.empty((1, n_q_heads, eff_max_splits), dtype=torch.float32, device=dev)
    p_l = torch.empty((1, n_q_heads, eff_max_splits), dtype=torch.float32, device=dev)

    n_groups = (n_q_heads * head_dim) // subspace_dim
    out_i8 = torch.empty((1, 1, n_q_heads * head_dim), dtype=torch.int8, device=dev)
    out_sc = torch.empty((1, 1, n_groups), dtype=torch.float32, device=dev)

    cuda_ext.r4kv_decode_attn(
        q_in,
        cache.k_packed[0],
        cache.k_scales[0],
        cache.v_packed[0],
        cache.v_scales[0],
        seq_t,
        cache.k_bits,
        cache.v_bits,
        scale,
        q_is_rotated=False,
        partial_out=p_out,
        partial_m=p_m,
        partial_l=p_l,
        seq_len_hint=seq_len,
        max_splits=eff_max_splits,
        out_i8=out_i8,
        out_sc=out_sc,
        skip_o_fwht=True,
    )

    y_unfused = cuda_ext.r4kv_decode_attn(
        q_in,
        cache.k_packed[0],
        cache.k_scales[0],
        cache.v_packed[0],
        cache.v_scales[0],
        seq_t,
        cache.k_bits,
        cache.v_bits,
        scale,
        q_is_rotated=False,
        partial_out=p_out,
        partial_m=p_m,
        partial_l=p_l,
        seq_len_hint=seq_len,
        max_splits=eff_max_splits,
    )
    # y_unfused = H_D * acc_rot, so acc_rot = H_D * y_unfused (H_D is self-inverse).
    acc_rot_ref = _fwht_last_dim_torch(y_unfused).reshape(1, 1, n_q_heads * head_dim)
    ref_g = acc_rot_ref.view(1, 1, n_groups, subspace_dim)
    ref_sc = (ref_g.abs().amax(dim=-1) / 127.0).clamp_min(1e-8)
    ref_i8 = torch.round(ref_g / ref_sc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    deq_ref = (ref_i8.float() * ref_sc.unsqueeze(-1)).reshape_as(acc_rot_ref)
    deq_got = (out_i8.float().view(1, 1, n_groups, subspace_dim) * out_sc.unsqueeze(-1)).reshape_as(acc_rot_ref)

    max_err = float((deq_got - deq_ref).abs().max().item())
    cos_sim = float(F.cosine_similarity(deq_got.reshape(-1), deq_ref.reshape(-1), dim=0).item())
    assert max_err < 5e-2, f"r4kv skip_o_fwht max_err={max_err} (D={head_dim}, S={seq_len})"
    assert cos_sim > 0.9995, f"r4kv skip_o_fwht cos_sim={cos_sim} (D={head_dim}, S={seq_len})"


def test_b2_alu_cptc_bit_exact_cpu() -> None:
    """Verify bit-exactness of v3_b2_alu 10-bit CPTC unpack and IH4-DP4A across all 1024 states."""
    import numpy as np

    ih4_mult = 0x165667B1

    def dp4a_u8u8(a: int, b: int, c: int) -> int:
        total = c
        for k in range(4):
            total += ((a >> (8 * k)) & 0xFF) * ((b >> (8 * k)) & 0xFF)
        return total

    def byte_perm(a: int, b: int, sel: int) -> int:
        arr = [(a >> (8 * k)) & 0xFF for k in range(4)] + [
            (b >> (8 * k)) & 0xFF for k in range(4)
        ]
        out = 0
        for k in range(4):
            out |= arr[(sel >> (4 * k)) & 0x7] << (8 * k)
        return out

    def funnelshift_r(lo: int, hi: int, shift: int) -> int:
        shift &= 31
        if shift == 0:
            return lo & 0xFFFFFFFF
        return ((lo >> shift) | ((hi << (32 - shift)) & 0xFFFFFFFF)) & 0xFFFFFFFF

    def bfe(val: int, pos: int, length: int) -> int:
        return (val >> pos) & ((1 << length) - 1)

    # Check all 1024 CPTC states (L=10): high 16 bits of dp4a(h, 0x40404040, 128) must be 0.
    alu_u8_tbl = []
    for q in range(1024):
        h = (q * ih4_mult) & 0xFFFFFFFF
        s_sum = sum((h >> (8 * k)) & 0xFF for k in range(4))
        r = dp4a_u8u8(h, 0x40404040, 128)
        assert (r >> 16) == 0
        u8_v = (r >> 8) & 0xFF
        alu_u8_tbl.append(u8_v)
        assert abs(2 * (2 * u8_v - 255) - (s_sum - 510)) <= 2

    rng = np.random.default_rng(12345)
    # Two rows x 4 tiles x 16 uint32 words (64 bytes/tile = 4 uint4s/tile).
    tiles_u32 = rng.integers(0, 1 << 32, size=(2, 4, 16), dtype=np.uint64).astype(np.uint32)
    x_i8 = rng.integers(-127, 128, size=(4, 256), dtype=np.int8)

    def ref_tile_states(words16: np.ndarray) -> list[int]:
        bits512 = 0
        for wi in range(16):
            bits512 |= int(words16[wi]) << (32 * wi)
        states = []
        for i in range(256):
            bit_pos = (i * 2 - 8) % 512
            st = 0
            for b in range(10):
                st |= ((bits512 >> ((bit_pos + b) % 512)) & 1) << b
            states.append(st)
        return states

    # Single LDG.128 register c01: lanes 0..15 hold row 0, lanes 16..31 hold row 1.
    c01 = []
    for row in range(2):
        for lane16 in range(16):
            c01.append(
                tuple(int(tiles_u32[row, lane16 // 4, (lane16 % 4) * 4 + c]) for c in range(4))
            )

    def dot16_alu(prev_w: int, cur_w: int, x16: np.ndarray) -> tuple[int, list[int]]:
        win = funnelshift_r(prev_w, cur_w, 24)
        st = [bfe(win, 2 * k, 10) for k in range(12)] + [
            bfe(cur_w, 16, 10),
            bfe(cur_w, 18, 10),
            bfe(cur_w, 20, 10),
            (cur_w >> 22) & 0x3FF,
        ]
        acc = 0
        for g in range(4):
            rs = [
                dp4a_u8u8((st[4 * g + j] * ih4_mult) & 0xFFFFFFFF, 0x40404040, 128)
                for j in range(4)
            ]
            p01 = byte_perm(rs[0], rs[1], 0x3251)
            p23 = byte_perm(rs[2], rs[3], 0x3251)
            pk = (p01 & 0xFFFF) | ((p23 & 0xFFFF) << 16)
            for j in range(4):
                acc += ((pk >> (8 * j)) & 0xFF) * int(x16[4 * g + j])
        return acc, st

    for row in range(2):
        ref_all = [ref_tile_states(tiles_u32[row, t]) for t in range(4)]
        lane_off = row * 16
        for lane in range(32):
            tile_id = lane >> 3
            local = lane & 7
            is_odd = local & 1
            tb = tile_id * 4
            src_a = tb + (local >> 1) + lane_off
            src_w = (src_a if is_odd else (tb + (((local >> 1) + 3) & 3) + lane_off))
            sx, sy, sz = c01[src_a][0], c01[src_a][1], c01[src_a][2]
            sw = c01[src_w][3]
            if is_odd == 0:
                prev_w, w0, w1 = sw, sx, sy
            else:
                prev_w, w0, w1 = sy, sz, sw

            x32 = x_i8[tile_id, local * 32 : (local + 1) * 32]
            ia_a, st_a = dot16_alu(prev_w, w0, x32[:16])
            ia_b, st_b = dot16_alu(w0, w1, x32[16:])
            ia = ia_a + ia_b
            x_sum = int(np.sum(x32, dtype=np.int64))
            got = 2 * ((ia << 1) - 255 * x_sum)
            exp_states = ref_all[tile_id][local * 32 : (local + 1) * 32]
            assert st_a + st_b == exp_states
            ref_dot = sum(2 * (2 * alu_u8_tbl[s] - 255) * int(x) for s, x in zip(exp_states, x32))
            assert got == ref_dot

