from __future__ import annotations

import numpy as np

from loom._bridge import get_lib, np_ptr
from loom.cptc import (
    decode_e2m5_unsigned,
    encode_e2m5_unsigned,
    triangular_gaussian_lut,
)

SUBSPACE_DIM = 128


def test_triangular_lut_matches_paper_outer_tail_and_zero_center():
    lut = triangular_gaussian_lut()
    assert lut.shape == (64,)
    assert abs(float(lut[0]) - (-3.7392)) < 1e-3
    assert float(lut[63]) == 0.0
    assert np.all(np.diff(lut) > 0.0)


def test_e2m5_unsigned_roundtrip_preserves_lut_magnitudes():
    mags = -triangular_gaussian_lut()
    codes = encode_e2m5_unsigned(mags)
    rec = decode_e2m5_unsigned(codes)
    assert codes.dtype == np.uint8
    assert float(np.max(np.abs(rec - mags))) < 0.07
    assert rec[63] == 0.0


def test_subspace_fwht_is_self_inverse_and_norm_preserving():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((16, 256), dtype=np.float32)
    y = x.copy()
    lib = get_lib()
    lib.loom_fwht_rows(np_ptr(y), 16, 256, SUBSPACE_DIM)
    assert np.allclose(np.linalg.norm(y, axis=1), np.linalg.norm(x, axis=1), atol=1e-4)
    lib.loom_fwht_rows(np_ptr(y), 16, 256, SUBSPACE_DIM)
    assert np.allclose(y, x, atol=1e-4)


def test_signed_fwht_inverse_recovers_original_matrix():
    rng = np.random.default_rng(13)
    x = np.ascontiguousarray(rng.standard_normal((8, 256)), dtype=np.float32)
    signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=256)
    rot = np.empty_like(x)
    rec = np.empty_like(x)
    lib = get_lib()
    lib.loom_signed_fwht_rows(np_ptr(x), np_ptr(signs), np_ptr(rot), 8, 256, SUBSPACE_DIM, 0)
    lib.loom_signed_fwht_rows(np_ptr(rot), np_ptr(signs), np_ptr(rec), 8, 256, SUBSPACE_DIM, 1)
    assert np.allclose(rec, x, atol=1e-4)


