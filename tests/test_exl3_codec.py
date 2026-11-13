from __future__ import annotations

import numpy as np
import pytest

from loom.cptc import effective_bits_from_mse
from loom.exl3_codec import (
    EXL3CompatCodec,
    compare_cptc_vs_qtip,
    qtip_1mad_state_table,
)
from loom.quantize import CPTCTQIRCodec, TILE_LEN, TrellisCodec


def _run_via_protocol(codec: TrellisCodec, tiles: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    packed, scales = codec.encode_tiles(tiles)
    reconstructed = codec.decode_tiles(packed, scales)
    return packed, scales, reconstructed


def test_exl3_codec_conforms_to_trellis_codec_protocol():
    rng = np.random.default_rng(11)
    tiles = rng.standard_normal((4, TILE_LEN)).astype(np.float32)

    exl3 = EXL3CompatCodec(bits=3, trellis_depth=10)
    cptc = CPTCTQIRCodec(bits=3, trellis_depth=10)

    assert isinstance(exl3.name, str) and len(exl3.name) > 0
    assert callable(exl3.encode_tiles)
    assert callable(exl3.decode_tiles)

    p_exl3, s_exl3, r_exl3 = _run_via_protocol(exl3, tiles)
    p_cptc, s_cptc, r_cptc = _run_via_protocol(cptc, tiles)

    assert p_exl3.shape == p_cptc.shape
    assert p_exl3.dtype == p_cptc.dtype == np.uint8
    assert s_exl3.shape == s_cptc.shape
    assert s_exl3.dtype == s_cptc.dtype == np.float32
    assert r_exl3.shape == r_cptc.shape == tiles.shape
    assert r_exl3.dtype == r_cptc.dtype == np.float32


def test_qtip_1mad_state_table_is_zero_centered_unit_scale():
    for depth in (8, 10, 12):
        table = qtip_1mad_state_table(depth)
        assert table.shape == (1 << depth,)
        assert table.dtype == np.float32
        assert np.all(np.isfinite(table))
        assert abs(float(table.mean())) < 0.06
        assert 0.90 < float(table.std()) < 1.10


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_exl3_codec_roundtrips_cleanly_at_2_3_4_bits(bits: int):
    rng = np.random.default_rng(100 + bits)
    tiles = rng.standard_normal((12, TILE_LEN)).astype(np.float32)
    codec = EXL3CompatCodec(bits=bits, trellis_depth=10)

    packed, scales = codec.encode_tiles(tiles)
    assert packed.shape == (12, (TILE_LEN * bits) // 8)
    assert packed.dtype == np.uint8
    assert scales.shape == (12,)
    assert scales.dtype == np.float32

    rec = codec.decode_tiles(packed, scales)
    assert rec.shape == tiles.shape
    assert rec.dtype == np.float32
    assert np.all(np.isfinite(rec))

    # Cross-check vectorized decode against explicit scalar tail-biting shift register.
    m_bits = codec.trellis_depth - bits
    flat_bits = np.unpackbits(packed[0], bitorder="little")
    state = 0
    for b in range(m_bits):
        state |= int(flat_bits[TILE_LEN * bits - m_bits + b]) << b
    ref_tile = np.empty(TILE_LEN, dtype=np.float32)
    for t in range(TILE_LEN):
        sym = 0
        for b in range(bits):
            sym |= int(flat_bits[t * bits + b]) << b
        q = state | (sym << m_bits)
        ref_tile[t] = codec.state_table[q] * scales[0]
        state = q >> bits
    assert np.allclose(rec[0], ref_tile, atol=1e-6)

    # Check reconstruction beats scalar uniform rounding at each bit width.
    mse = float(np.mean((tiles - rec) ** 2))
    eff = effective_bits_from_mse(mse, float(np.var(tiles)))
    expected_floor = {2: 1.60, 3: 2.60, 4: 3.55}[bits]
    assert eff > expected_floor, f"K={bits}: expected eff_bits > {expected_floor}, got {eff:.3f}"


def test_exl3_codec_handles_zero_and_empty_tiles():
    codec = EXL3CompatCodec(bits=3, trellis_depth=10)

    empty = np.zeros((0, TILE_LEN), dtype=np.float32)
    p_empty, s_empty = codec.encode_tiles(empty)
    r_empty = codec.decode_tiles(p_empty, s_empty)
    assert p_empty.shape == (0, 96)
    assert s_empty.shape == (0,)
    assert r_empty.shape == (0, TILE_LEN)

    zeros = np.zeros((2, TILE_LEN), dtype=np.float32)
    p_zero, s_zero = codec.encode_tiles(zeros)
    r_zero = codec.decode_tiles(p_zero, s_zero)
    assert np.all(np.isfinite(r_zero))
    assert float(np.mean(r_zero ** 2)) < 0.05


def test_cptc_beats_qtip_1mad_on_iid_gaussian_across_bit_widths():
    rng = np.random.default_rng(2026)
    tiles = rng.standard_normal((32, TILE_LEN)).astype(np.float32)

    prev_cptc_mse = float("inf")
    for bits in (2, 3, 4):
        res = compare_cptc_vs_qtip(tiles, bits=bits, trellis_depth=10)
        assert set(res.keys()) == {"cptc", "qtip"}
        cptc = res["cptc"]
        qtip = res["qtip"]

        assert cptc.mse < qtip.mse, (
            f"K={bits}: expected CPTC MSE ({cptc.mse:.6f}) < QTIP 1MAD MSE ({qtip.mse:.6f})"
        )
        assert cptc.effective_bits > qtip.effective_bits, (
            f"K={bits}: expected CPTC eff_bits ({cptc.effective_bits:.3f}) > "
            f"QTIP 1MAD eff_bits ({qtip.effective_bits:.3f})"
        )
        assert cptc.snr_db > qtip.snr_db
        assert cptc.mse < prev_cptc_mse
        prev_cptc_mse = cptc.mse


def test_cptc_beats_qtip_1mad_at_trellis_depth_12():
    rng = np.random.default_rng(42)
    tiles = rng.standard_normal((24, TILE_LEN)).astype(np.float32)

    res = compare_cptc_vs_qtip(tiles, bits=3, trellis_depth=12)
    assert res["cptc"].mse < res["qtip"].mse
    assert res["cptc"].effective_bits > res["qtip"].effective_bits
    assert res["cptc"].snr_db > res["qtip"].snr_db
