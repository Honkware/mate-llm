"""Tests for warp-coalesced T2TC, Two-Term Residual FP4 activations, and Cauchy-Schwarz Screened LM-Head."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mate import _trellis_dispatch
from mate.cuda_ext import _build, _ops_gemv
from mate.quantize import quantize_matrix


def _check_cpp_file_ascii_and_delimiters(path: Path) -> str:
    raw = path.read_bytes()
    non_ascii = [(i, b) for i, b in enumerate(raw) if b >= 128]
    assert not non_ascii, f"non-ASCII byte {non_ascii[0]} in {path}"
    text = raw.decode("ascii")
    stripped = _build._strip_cpp_comments_and_strings(text)
    pairs = {"{": "}", "(": ")", "[": "]"}
    closing = set(pairs.values())
    stack: list[tuple[str, int]] = []
    line_no = 1
    for ch in stripped:
        if ch == "\n":
            line_no += 1
        elif ch in pairs:
            stack.append((pairs[ch], line_no))
        elif ch in closing:
            assert stack and stack[-1][0] == ch, f"unbalanced {ch!r} at line {line_no} in {path}"
            stack.pop()
    assert not stack, f"unclosed delimiter {stack[-1]} in {path}"
    assert "roundf(" not in stripped, f"roundf() found in {path}; use rintf()"
    assert "tcgen05" not in text, f"tcgen05 forbidden in {path}"
    assert "TMEM" not in text, f"TMEM forbidden in {path}"
    return text


def _full_exact_dp4a_logits(
    x_i8: torch.Tensor,
    x_scales: torch.Tensor,
    qm,
    softcap: float = 0.0,
) -> torch.Tensor:
    vocab_size = int(qm.out_features)
    all_rows = torch.arange(vocab_size, device=x_i8.device, dtype=torch.int64)
    batch_m = int(x_i8.shape[0])
    out = torch.empty((batch_m, vocab_size), dtype=torch.float32, device=x_i8.device)
    for m in range(batch_m):
        sc = _ops_gemv._exact_dp4a_scores_for_rows_ref(
            x_i8[m],
            x_scales[m],
            qm.packed,
            qm.tile_scales,
            qm.lut_f32,
            all_rows,
            qm.padded_in,
            qm.bits,
            qm.trellis_depth,
            qm.a0,
            qm.a1,
            qm.subspace_dim,
        )
        if softcap > 0.0:
            sc = torch.tanh(sc / float(softcap)) * float(softcap)
        out[m] = sc
    return out


# ---------------------------------------------------------------------------
# 1. CUDA source static invariants (ASCII, balanced braces, sm_89 + sm_120a)
# ---------------------------------------------------------------------------


def test_cuda_sources_ascii_balanced_and_t2tc_vectorized():
    csrc = Path(__file__).resolve().parent.parent / "mate" / "csrc"
    cuh_v3 = _check_cpp_file_ascii_and_delimiters(csrc / "mate_gemv_v3.cuh")
    cu_t2tc = _check_cpp_file_ascii_and_delimiters(csrc / "mate_t2tc.cu")
    cuh_sh = _check_cpp_file_ascii_and_delimiters(csrc / "mate_screened_head.cuh")
    cu_sh = _check_cpp_file_ascii_and_delimiters(csrc / "mate_screened_head.cu")

    # T2TC section must use 128-bit uint4 vector weight loads with zero scalar u32 weight loads.
    t2tc_sec = cuh_v3[cuh_v3.index("#ifdef MATE_T2TC_ONLY") :]
    assert "v3_ldg_weight_na_u32" not in t2tc_sec
    assert "v3_ldg_weight_na_u4" in t2tc_sec
    assert "v3_t2tc_stage_w_u4" in t2tc_sec
    assert "TWO_TERM_FP4" in t2tc_sec
    assert "v3_e2m1_nibble_to_f32" in t2tc_sec
    assert "fp4_act_mode" in t2tc_sec
    assert 'py::arg("fp4_act_mode") = 0' in cu_t2tc

    # Screened head TU exports required namespace and pybind11 registrar.
    assert "namespace mate_screened_head" in cuh_sh
    assert "void register_screened_head_ops(pybind11::module_& m);" in cuh_sh
    assert "void register_screened_head_ops(pybind11::module_& m)" in cu_sh
    for sym in (
        "mate_cuda_build_screened_head_index",
        "mate_cuda_screened_head_argmax_i8",
        "mate_cuda_screened_head_topk_i8",
        "sh_ldg_weight_na_u4",
        "sh_f32_to_fp16_round_up_nonneg",
        "__launch_bounds__",
    ):
        assert sym in cu_sh, f"missing {sym} in mate_screened_head.cu"


def test_t2tc_custom_op_fake_registration_with_fp4_act_mode():
    x_i8 = torch.empty((16, 256), dtype=torch.int8, device="meta")
    x_sc = torch.empty((16, 2), dtype=torch.float32, device="meta")
    packed = torch.empty((64 * 96,), dtype=torch.uint8, device="meta")
    scales = torch.empty((64,), dtype=torch.float32, device="meta")
    lut = torch.empty((64,), dtype=torch.float32, device="meta")

    y_auto = torch.ops.mate.trellis_gemm_t2tc(
        x_i8, x_sc, packed, scales, lut, None,
        64, 256, 128, 3, 10, 46513, 5718, 2, True, False, 0,
    )
    y_two = torch.ops.mate.trellis_gemm_t2tc(
        x_i8, x_sc, packed, scales, lut, None,
        64, 256, 128, 3, 10, 46513, 5718, 2, True, False, 2,
    )
    assert y_auto.shape == (16, 64) and y_auto.dtype == torch.bfloat16
    assert y_two.shape == (16, 64) and y_two.dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# 2. Two-Term Residual FP4 activation quantization error (< 0.015 vs BF16)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch_m,hidden_k", [(8, 256), (16, 512), (32, 1024)])
def test_two_term_residual_fp4_quantization_error_vs_bf16(batch_m: int, hidden_k: int):
    torch.manual_seed(100 + batch_m + hidden_k)
    # Mix standard Gaussian with heavy-tail channel outliers.
    x_f32 = torch.randn(batch_m, hidden_k, dtype=torch.float32) * 0.7
    x_f32[:, ::37] *= 5.5
    x_bf16 = x_f32.to(torch.bfloat16)
    x_ref = x_bf16.to(torch.float32)

    q = _ops_gemv.quantize_two_term_fp4_act(x_bf16, group_size=128)
    x_one = _ops_gemv.dequantize_two_term_fp4_act(
        q["q_hi"], q["s_hi"], q["q_lo"], q["s_lo"],
        q["group_scales"], group_size=int(q["group_size"]), include_residual=False,
    )
    x_two = _ops_gemv.dequantize_two_term_fp4_act(
        q["q_hi"], q["s_hi"], q["q_lo"], q["s_lo"],
        q["group_scales"], group_size=int(q["group_size"]), include_residual=True,
    )

    ref_norm = float(torch.linalg.vector_norm(x_ref).item())
    err_one = float(torch.linalg.vector_norm(x_one - x_ref).item()) / ref_norm
    err_two = float(torch.linalg.vector_norm(x_two - x_ref).item()) / ref_norm

    assert err_two < 0.015, f"two-term FP4 rel L2 error {err_two:.5f} >= 0.015"
    assert err_two < err_one * 0.20, f"expected >=5x improvement over 1-term ({err_one:.5f} -> {err_two:.5f})"


def test_two_term_residual_fp4_handles_zero_and_tiny_scales():
    x = torch.zeros((8, 128), dtype=torch.bfloat16)
    x[1] = 1e-4
    x[2, 0] = -12.5
    q = _ops_gemv.quantize_two_term_fp4_act(x, group_size=128)
    rec = _ops_gemv.dequantize_two_term_fp4_act(
        q["q_hi"], q["s_hi"], q["q_lo"], q["s_lo"], q["group_scales"], group_size=128,
    )
    assert torch.all(rec[0] == 0.0)
    assert float((rec[1] - x[1].float()).abs().max().item()) < 5e-6
    assert float((rec[2] - x[2].float()).abs().max().item()) < 0.25


# ---------------------------------------------------------------------------
# 3. Mathematical Soundness of Cauchy-Schwarz Interval Bounds (0% False Pruning)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("subspace_dim", [128, 64])
@pytest.mark.parametrize("coarse_bits", [2, 1])
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_cauchy_schwarz_interval_soundness_random_and_adversarial(
    subspace_dim: int, coarse_bits: int, bits: int
):
    torch.manual_seed(17 + subspace_dim + coarse_bits * 7 + bits * 13)
    vocab_size = 192
    in_features = 256
    w = torch.randn(vocab_size, in_features, dtype=torch.float32) * 0.25
    qm = quantize_matrix(
        w, bits=bits, trellis_depth=10, mode="mse", subspace_dim=subspace_dim, seed=5
    )

    idx = _ops_gemv.build_screened_head_index(
        qm.packed,
        qm.tile_scales,
        qm.lut_f32,
        vocab_size,
        qm.padded_in,
        qm.bits,
        qm.trellis_depth,
        qm.a0,
        qm.a1,
        subspace_dim=qm.subspace_dim,
        coarse_bits=coarse_bits,
    )

    # Decode exact effective weights and coarse weights to construct worst-case adversarial x.
    all_rows = torch.arange(vocab_size, dtype=torch.int64)
    w_i8, w_sc = _ops_gemv._decode_trellis_rows_dp4a_ref(
        qm.packed, qm.tile_scales, qm.lut_f32, all_rows,
        qm.padded_in, qm.bits, qm.trellis_depth, qm.a0, qm.a1, qm.subspace_dim,
    )
    w_eff = (w_i8.float() * w_sc.unsqueeze(-1)).reshape(vocab_size, qm.padded_in)
    qc = _ops_gemv._unpack_coarse_plane_i8_ref(idx["coarse_packed"], qm.padded_in, coarse_bits)
    n_groups = qm.padded_in // qm.subspace_dim
    w_coarse = (
        qc.reshape(vocab_size, n_groups, qm.subspace_dim).float()
        * idx["coarse_scales"].float().unsqueeze(-1)
    ).reshape(vocab_size, qm.padded_in)
    err_mat = w_eff - w_coarse

    # Batch combining: (0,1) random Gaussian, (2,3) adversarial exact residual alignment,
    # (4) adversarial negative residual alignment, (5) peaked on row 37.
    x_list = [
        torch.randn(qm.padded_in, dtype=torch.float32),
        torch.randn(qm.padded_in, dtype=torch.float32) * 3.0,
        err_mat[11] / (err_mat[11].norm() + 1e-6) * 10.0,
        err_mat[97] / (err_mat[97].norm() + 1e-6) * 10.0,
        -err_mat[53] / (err_mat[53].norm() + 1e-6) * 10.0,
        w_eff[37] * 8.0 + 0.05 * torch.randn(qm.padded_in, dtype=torch.float32),
    ]
    x_rot = torch.stack(x_list, dim=0)
    x_i8, x_sc = _trellis_dispatch.quantize_rotated_group_i8(x_rot, subspace_dim=qm.subspace_dim)

    s_exact = _full_exact_dp4a_logits(x_i8, x_sc, qm, softcap=0.0)
    _s_coarse, lb, ub = _ops_gemv.compute_screened_head_intervals_ref(
        x_i8,
        x_sc,
        idx["coarse_packed"],
        idx["coarse_scales"],
        idx["err_norms"],
        qm.padded_in,
        subspace_dim=qm.subspace_dim,
        coarse_bits=coarse_bits,
    )

    # Every single row across every batch element must satisfy lb <= s_exact <= ub strictly.
    assert bool(torch.all(lb <= s_exact).item()), (
        f"lower bound violated by {(lb - s_exact).max().item():.3e}"
    )
    assert bool(torch.all(s_exact <= ub).item()), (
        f"upper bound violated by {(s_exact - ub).max().item():.3e}"
    )


# ---------------------------------------------------------------------------
# 4. Pruning Ratio (>95% on realistic peaked logits) + Exact Fallback on Flat
# ---------------------------------------------------------------------------


def test_screened_head_pruning_ratio_peaked_and_flat_fallback():
    torch.manual_seed(2026)
    vocab_size = 2048
    in_features = 512
    w = torch.randn(vocab_size, in_features, dtype=torch.float32) * 0.2
    qm = quantize_matrix(w, bits=4, trellis_depth=10, mode="mse", subspace_dim=128, seed=9)
    idx = _ops_gemv.build_screened_head_index(
        qm.packed, qm.tile_scales, qm.lut_f32,
        vocab_size, qm.padded_in, qm.bits, qm.trellis_depth, qm.a0, qm.a1,
        subspace_dim=128, coarse_bits=2,
    )

    # Realistic peaked hidden state aligned with target token 777 + mild noise.
    target_row = torch.tensor([777], dtype=torch.int64)
    w_t_i8, w_t_sc = _ops_gemv._decode_trellis_rows_dp4a_ref(
        qm.packed, qm.tile_scales, qm.lut_f32, target_row,
        qm.padded_in, qm.bits, qm.trellis_depth, qm.a0, qm.a1, 128,
    )
    w_target = (w_t_i8.float() * w_t_sc.unsqueeze(-1)).reshape(1, qm.padded_in)
    x_peaked = w_target + 0.08 * torch.randn(1, qm.padded_in, dtype=torch.float32)
    x_i8, x_sc = _trellis_dispatch.quantize_rotated_group_i8(x_peaked, subspace_dim=128)

    cand_counts = torch.zeros((1,), dtype=torch.int32)
    tok = _ops_gemv.screened_head_argmax_i8(
        x_i8, x_sc,
        qm.packed, qm.tile_scales, qm.lut_f32,
        idx["coarse_packed"], idx["coarse_scales"], idx["err_norms"],
        vocab_size, qm.padded_in, qm.bits, qm.trellis_depth, qm.a0, qm.a1,
        subspace_dim=128, coarse_bits=2, cand_counts_out=cand_counts,
    )
    full_logits = _full_exact_dp4a_logits(x_i8, x_sc, qm)
    assert int(tok[0].item()) == int(full_logits.argmax(dim=-1)[0].item()) == 777

    prune_ratio = 1.0 - float(cand_counts[0].item()) / float(vocab_size)
    assert prune_ratio > 0.95, f"expected >95% pruning on peaked logits, got {prune_ratio * 100:.2f}%"

    # Flat distribution (zero input -> all logits == 0.0): exact fallback to lowest index 0.
    x_flat_i8 = torch.zeros_like(x_i8)
    x_flat_sc = torch.ones_like(x_sc)
    flat_counts = torch.zeros((1,), dtype=torch.int32)
    tok_flat = _ops_gemv.screened_head_argmax_i8(
        x_flat_i8, x_flat_sc,
        qm.packed, qm.tile_scales, qm.lut_f32,
        idx["coarse_packed"], idx["coarse_scales"], idx["err_norms"],
        vocab_size, qm.padded_in, qm.bits, qm.trellis_depth, qm.a0, qm.a1,
        subspace_dim=128, coarse_bits=2, cand_counts_out=flat_counts,
    )
    assert int(tok_flat[0].item()) == 0
    assert int(flat_counts[0].item()) == vocab_size


# ---------------------------------------------------------------------------
# 5. Bit-Exact Argmax & Top-K Parity (with/without softcap & step_advance)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("softcap", [0.0, 30.0, 2.0])
@pytest.mark.parametrize("top_k", [1, 5, 16])
@pytest.mark.parametrize("coarse_bits", [2, 1])
def test_screened_head_bit_exact_argmax_and_topk_parity(
    softcap: float, top_k: int, coarse_bits: int
):
    torch.manual_seed(314 + int(softcap) + top_k * 11 + coarse_bits)
    vocab_size = 384
    in_features = 256
    batch_m = 4
    w = torch.randn(vocab_size, in_features, dtype=torch.float32) * 0.4
    qm = quantize_matrix(w, bits=3, trellis_depth=10, mode="mse", subspace_dim=128, seed=13)
    idx = _ops_gemv.build_screened_head_index(
        qm.packed, qm.tile_scales, qm.lut_f32,
        vocab_size, qm.padded_in, qm.bits, qm.trellis_depth, qm.a0, qm.a1,
        subspace_dim=128, coarse_bits=coarse_bits,
    )

    x_rot = torch.randn(batch_m, qm.padded_in, dtype=torch.float32) * 2.0
    x_i8, x_sc = _trellis_dispatch.quantize_rotated_group_i8(x_rot, subspace_dim=128)
    dense_logits = _full_exact_dp4a_logits(x_i8, x_sc, qm, softcap=softcap)

    # Exact top-K reference with deterministic lower-index tie-breaking.
    ref_vals = torch.empty((batch_m, top_k), dtype=torch.float32)
    ref_idxs = torch.empty((batch_m, top_k), dtype=torch.int64)
    all_ids = torch.arange(vocab_size, dtype=torch.int64)
    for m in range(batch_m):
        rv, ri = _ops_gemv._sort_candidates_tiebreak(dense_logits[m], all_ids, top_k)
        ref_vals[m] = rv
        ref_idxs[m] = ri

    vals, idxs, counts = _ops_gemv.screened_head_topk_i8(
        x_i8, x_sc,
        qm.packed, qm.tile_scales, qm.lut_f32,
        idx["coarse_packed"], idx["coarse_scales"], idx["err_norms"],
        vocab_size, qm.padded_in, qm.bits, qm.trellis_depth, qm.a0, qm.a1,
        k=top_k, subspace_dim=128, coarse_bits=coarse_bits,
        final_logit_softcapping=softcap,
    )
    assert torch.equal(idxs, ref_idxs), f"top-{top_k} index mismatch for softcap={softcap}"
    assert torch.equal(vals, ref_vals), f"top-{top_k} value mismatch for softcap={softcap}"
    assert torch.all(counts >= top_k) and torch.all(counts <= vocab_size)

    if top_k == 1:
        next_tok = torch.full((batch_m,), -1, dtype=torch.int64)
        token_id = torch.tensor([-1], dtype=torch.int64)
        pos = torch.tensor([14], dtype=torch.int64)
        seq_len = torch.tensor([15], dtype=torch.int64)
        out = _ops_gemv.screened_head_argmax_i8(
            x_i8, x_sc,
            qm.packed, qm.tile_scales, qm.lut_f32,
            idx["coarse_packed"], idx["coarse_scales"], idx["err_norms"],
            vocab_size, qm.padded_in, qm.bits, qm.trellis_depth, qm.a0, qm.a1,
            subspace_dim=128, coarse_bits=coarse_bits,
            final_logit_softcapping=softcap,
            next_token_out=next_tok,
            token_id_opt=token_id,
            pos_opt=pos,
            seq_len_opt=seq_len,
            max_seq_len=16,
        )
        assert out is next_tok
        assert torch.equal(out, ref_idxs[:, 0])
        assert int(token_id[0].item()) == int(ref_idxs[0, 0].item())
        assert int(pos[0].item()) == 15
        assert int(seq_len[0].item()) == 16


# ---------------------------------------------------------------------------
# 6. Live GPU Parity Tests (run on Ada L4 sm_89 and Blackwell sm_120a)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not torch.cuda.is_available() or not _ops_gemv.has_screened_head_ops(),
    reason="requires CUDA GPU with compiled mate_screened_head ops",
)
@pytest.mark.parametrize("softcap", [0.0, 30.0])
@pytest.mark.parametrize("coarse_bits", [2, 1])
def test_gpu_screened_head_bit_exact_vs_cpu_and_t2tc(softcap: float, coarse_bits: int):
    device = torch.device("cuda")
    torch.manual_seed(77 + int(softcap) + coarse_bits)
    vocab_size, in_features, batch_m = 1024, 256, 2
    w = torch.randn(vocab_size, in_features, dtype=torch.float32) * 0.25
    qm = quantize_matrix(w, bits=4, trellis_depth=10, mode="mse", subspace_dim=128, seed=21)

    idx_gpu = _ops_gemv.build_screened_head_index(
        qm.packed.to(device), qm.tile_scales.to(device), qm.lut_f32.to(device),
        vocab_size, qm.padded_in, qm.bits, qm.trellis_depth, qm.a0, qm.a1,
        subspace_dim=128, coarse_bits=coarse_bits,
    )
    x_rot = torch.randn(batch_m, qm.padded_in, dtype=torch.float32, device=device)
    x_i8, x_sc = _trellis_dispatch.quantize_rotated_group_i8(x_rot, subspace_dim=128)

    dense_gpu = _ops_gemv.trellis_gemm_t2tc(
        x_i8, x_sc,
        qm.packed.to(device), qm.tile_scales.to(device), qm.lut_f32.to(device),
        vocab_size, qm.padded_in, qm.bits, qm.trellis_depth, qm.a0, qm.a1,
        subspace_dim=128, out_dtype=torch.float32, deterministic=True,
    )
    if softcap > 0.0:
        dense_gpu = torch.tanh(dense_gpu / softcap) * softcap
    ref_vals, ref_idxs = torch.topk(dense_gpu, 8, dim=-1)

    vals_gpu, idxs_gpu, counts_gpu = _ops_gemv.screened_head_topk_i8(
        x_i8, x_sc,
        qm.packed.to(device), qm.tile_scales.to(device), qm.lut_f32.to(device),
        idx_gpu["coarse_packed"], idx_gpu["coarse_scales"], idx_gpu["err_norms"],
        vocab_size, qm.padded_in, qm.bits, qm.trellis_depth, qm.a0, qm.a1,
        k=8, subspace_dim=128, coarse_bits=coarse_bits,
        final_logit_softcapping=softcap,
    )
    assert torch.equal(idxs_gpu, ref_idxs)
    assert torch.allclose(vals_gpu, ref_vals, atol=1e-4, rtol=1e-4)
    assert torch.all(counts_gpu >= 8)

    tok_gpu = _ops_gemv.screened_head_argmax_i8(
        x_i8, x_sc,
        qm.packed.to(device), qm.tile_scales.to(device), qm.lut_f32.to(device),
        idx_gpu["coarse_packed"], idx_gpu["coarse_scales"], idx_gpu["err_norms"],
        vocab_size, qm.padded_in, qm.bits, qm.trellis_depth, qm.a0, qm.a1,
        subspace_dim=128, coarse_bits=coarse_bits,
        final_logit_softcapping=softcap,
    )
    assert torch.equal(tok_gpu, ref_idxs[:, 0])
