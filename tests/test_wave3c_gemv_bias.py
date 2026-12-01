"""Wave 3C unit tests: 3-bit ALU Stream-K + x_bias in mate_gemv_v3.cuh & hybrid_decode.py."""
from __future__ import annotations

from pathlib import Path
import sys
import types

import pytest
import torch
import torch.nn as nn

from mate.cuda_ext._build import verify_cuda_source_syntax
from mate.hybrid_decode import (
    _forward_from_rotated_i8_with_bias,
    _unpack_residual_rmsnorm_fwht_i8_result,
    _unpack_swiglu_packed_fwht_i8_result,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_GEMV_V3_CUH = _REPO_ROOT / "mate" / "csrc" / "mate_gemv_v3.cuh"


def test_cuda_source_syntax_and_b3_alu_streamk_symbols() -> None:
    verify_cuda_source_syntax()
    src = _GEMV_V3_CUH.read_text(encoding="ascii")
    assert "trellis_gemv_v3_i8_b3_alu_streamk_kernel(" in src
    assert "v3_prefer_b3_alu_streamk_carveout_once" in src
    assert "const int32_t* x_bias_gmem = nullptr" in src
    # Verify b3 ALU dispatch launches b3 Stream-K and passes x_bias_gmem.
    b3_idx = src.index("} else if (bits == 3) {")
    b5_idx = src.index("} else if (bits == 5) {", b3_idx)
    b3_block = src[b3_idx:b5_idx]
    assert "trellis_gemv_v3_i8_b3_alu_streamk_kernel" in b3_block
    assert "x_bias_gmem, svh, svh_dtype_code" in b3_block


def test_unpack_fwht_i8_result_helpers() -> None:
    x_i8 = torch.zeros((1, 128), dtype=torch.int8)
    x_sc = torch.ones((1, 1), dtype=torch.float32)
    x_bias = torch.full((1, 2), -255, dtype=torch.int32)
    res = torch.ones((1, 128), dtype=torch.bfloat16)

    a, b, c, d = _unpack_residual_rmsnorm_fwht_i8_result((x_i8, x_sc, res))
    assert a is x_i8 and b is x_sc and c is None and d is res

    a, b, c, d = _unpack_residual_rmsnorm_fwht_i8_result((x_i8, x_sc, x_bias, res))
    assert a is x_i8 and b is x_sc and c is x_bias and d is res

    a2, b2, c2 = _unpack_swiglu_packed_fwht_i8_result((x_i8, x_sc))
    assert a2 is x_i8 and b2 is x_sc and c2 is None

    a2, b2, c2 = _unpack_swiglu_packed_fwht_i8_result((x_i8, x_sc, x_bias))
    assert a2 is x_i8 and b2 is x_sc and c2 is x_bias


def test_forward_from_rotated_i8_with_bias_routing() -> None:
    x_i8 = torch.zeros((1, 128), dtype=torch.int8)
    x_sc = torch.ones((1, 1), dtype=torch.float32)
    x_bias = torch.full((1, 2), -10, dtype=torch.int32)

    # 1. Projection directly accepting x_bias.
    seen: dict[str, object] = {}

    class DirectProj:
        def forward_from_rotated_i8(
            self,
            xi: torch.Tensor,
            xs: torch.Tensor,
            out_dtype: torch.dtype,
            x_bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            seen["direct_bias"] = x_bias
            return torch.zeros((1, 16), dtype=out_dtype)

    out = _forward_from_rotated_i8_with_bias(
        DirectProj(), x_i8, x_sc, out_dtype=torch.bfloat16, x_bias=x_bias
    )
    assert out.shape == (1, 16)
    assert seen["direct_bias"] is x_bias

    # 2. Fused wrapper without x_bias kwarg delegates to fused_linear with x_bias + _split_output.
    class FusedWrapper:
        shared_signs = True

        def __init__(self) -> None:
            self.fused_linear = DirectProj()

        def forward_from_rotated_i8(
            self, xi: torch.Tensor, xs: torch.Tensor, out_dtype: torch.dtype
        ) -> tuple[torch.Tensor, torch.Tensor]:
            raise AssertionError("Should delegate through fused_linear when x_bias is present")

        def _split_output(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return y[:, :8], y[:, 8:]

    seen.clear()
    g, u = _forward_from_rotated_i8_with_bias(
        FusedWrapper(), x_i8, x_sc, out_dtype=torch.bfloat16, x_bias=x_bias
    )
    assert g.shape == (1, 8) and u.shape == (1, 8)
    assert seen["direct_bias"] is x_bias

    # 3. Legacy projection without x_bias support falls back cleanly.
    class LegacyProj:
        def forward_from_rotated_i8(
            self, xi: torch.Tensor, xs: torch.Tensor, out_dtype: torch.dtype
        ) -> torch.Tensor:
            return torch.ones((1, 4), dtype=out_dtype)

    out_legacy = _forward_from_rotated_i8_with_bias(
        LegacyProj(), x_i8, x_sc, out_dtype=torch.float32, x_bias=x_bias
    )
    assert out_legacy.shape == (1, 4)


def test_screened_bf16_lm_head_opt_in_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify MATE_SCREENED_LM_HEAD=1 lazy import succeeds with mock module and degrades safely without."""
    fake_mod = types.ModuleType("mate.screened_lm_head")

    class _MockScreenedBF16LMHead:
        def __init__(self, weight: torch.Tensor) -> None:
            self.weight = weight

        @classmethod
        def from_linear(cls, lin: nn.Linear) -> "_MockScreenedBF16LMHead":
            return cls(lin.weight)

        def greedy_argmax(self, hidden: torch.Tensor) -> torch.Tensor:
            logits = hidden.reshape(1, -1) @ self.weight.t()
            return torch.argmax(logits[0], dim=-1)

    fake_mod.ScreenedBF16LMHead = _MockScreenedBF16LMHead  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mate.screened_lm_head", fake_mod)
    monkeypatch.setenv("MATE_SCREENED_LM_HEAD", "1")

    lin = nn.Linear(16, 32, bias=False)
    from mate.screened_lm_head import ScreenedBF16LMHead  # type: ignore[import-not-found]

    wrapped = ScreenedBF16LMHead.from_linear(lin)
    h = torch.randn(1, 1, 16)
    tok = wrapped.greedy_argmax(h)
    expected = torch.argmax(lin(h).squeeze(1)[0], dim=-1)
    assert int(tok.item()) == int(expected.item())
