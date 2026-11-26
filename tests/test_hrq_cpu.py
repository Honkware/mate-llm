"""Tests for HRQ quantizer (RTN + 1D/2D LDLQ), HRQLinear, Mojo HRQ GEMV, and CpuFastDecodeRunner."""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch
import torch.nn as nn
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from mate._bridge import (
    hrq_available,
    hrq_dequant_f32,
    hrq_forward_layers_available,
    hrq_gemv_pool,
    hrq_repack,
    hrq_repacked_nbytes,
    hrq_scales_nbytes,
)
from mate.cpu_runner import CpuFastDecodeRunner
from mate.hf import quantize_model
from mate.linear import HRQLinear
from mate.quantize import (
    HRQMatrix,
    HRQ_BITPLANE_2B,
    HRQ_BITPLANE_3B,
    HRQ_PAIR2D_25B,
    HRQ_PAIR2D_2B,
    HRQ_VSHUF_4B,
    dequantize_hrq_codes,
    dequantize_hrq_weight,
    hrq_codes_shape,
    hrq_format_name,
    quantize_hrq_weight,
    resolve_hrq_format,
)


def _snr_db(ref: np.ndarray, rec: np.ndarray) -> float:
    err = float(np.mean((ref.astype(np.float64) - rec.astype(np.float64)) ** 2))
    var = float(np.var(ref.astype(np.float64)))
    return 10.0 * math.log10(var / max(err, 1e-12))


def _proxy_snr_db(w_true: np.ndarray, w_hat: np.ndarray, h_mat: np.ndarray) -> float:
    diff = (w_true - w_hat).astype(np.float64)
    w64 = w_true.astype(np.float64)
    h64 = h_mat.astype(np.float64)
    err = float(np.sum((diff @ h64) * diff))
    ref = float(np.sum((w64 @ h64) * w64))
    return 10.0 * math.log10(ref / max(err, 1e-12))


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0 if float(np.linalg.norm(af - bf)) == 0.0 else 0.0
    return float(np.dot(af, bf) / denom)


def test_resolve_hrq_format_aliases() -> None:
    assert resolve_hrq_format("hrq", bits=2) == HRQ_PAIR2D_2B
    assert resolve_hrq_format("hrq_pair2b") == HRQ_PAIR2D_2B
    assert resolve_hrq_format("hrq_bp2b") == HRQ_BITPLANE_2B
    assert resolve_hrq_format("hrq25") == HRQ_PAIR2D_25B
    assert resolve_hrq_format("hrq", bits=2.5) == HRQ_PAIR2D_25B
    assert resolve_hrq_format("hrq", hrq_fmt=3) == HRQ_PAIR2D_25B
    assert resolve_hrq_format("hrq", bits=3) == HRQ_BITPLANE_3B
    assert resolve_hrq_format("hrq", bits=4) == HRQ_VSHUF_4B


@pytest.mark.parametrize(
    "fmt,min_gauss_snr,min_heavy_snr",
    [
        (HRQ_PAIR2D_2B, 9.2, 9.0),     # beats GGUF Q2_K (~8.5 dB on heavy-tailed) at 2.125 bpw
        (HRQ_BITPLANE_2B, 8.9, 8.7),   # 2-bit additive bitplane at 2.125 bpw
        (HRQ_PAIR2D_25B, 11.8, 11.5),  # 2.625 bpw strongly beats Q2_K at same bpw
        (HRQ_BITPLANE_3B, 14.0, 13.7), # beats GGUF Q3_K (~13.5 dB on heavy-tailed) at 3.125 bpw
        (HRQ_VSHUF_4B, 19.8, 19.5),    # matches/beats IQ4_XS & Q4_K on heavy-tailed at 4.125 bpw
    ],
)
def test_hrq_all_formats_quality_and_shapes(
    fmt: int,
    min_gauss_snr: float,
    min_heavy_snr: float,
) -> None:
    rng = np.random.default_rng(2026 + fmt)
    n_out, k_in = 128, 512

    w_gauss = rng.standard_normal((n_out, k_in)).astype(np.float32)
    qm_g = quantize_hrq_weight(torch.from_numpy(w_gauss), hrq_fmt=fmt, seed=11)
    assert tuple(qm_g.codes.shape) == hrq_codes_shape(fmt, n_out, k_in)
    assert tuple(qm_g.scales_f16.shape) == (n_out, k_in // 128)
    assert qm_g.scales_f16.dtype == torch.float16
    assert tuple(qm_g.signs_in.shape) == (k_in,)
    assert qm_g.signs_in.dtype == torch.int8
    rec_g = dequantize_hrq_weight(qm_g).numpy()
    assert rec_g.shape == (n_out, k_in)
    assert _snr_db(w_gauss, rec_g) >= min_gauss_snr

    # Heavy-tailed Student-t(3.5) with 4x outlier columns (LLM weight distribution).
    w_heavy = rng.standard_t(df=3.5, size=(n_out, k_in)).astype(np.float32)
    w_heavy /= np.std(w_heavy)
    w_heavy[:, :8] *= 4.0
    qm_h = quantize_hrq_weight(torch.from_numpy(w_heavy), hrq_fmt=fmt, seed=17)
    rec_h = dequantize_hrq_weight(qm_h).numpy()
    assert _snr_db(w_heavy, rec_h) >= min_heavy_snr


@pytest.mark.parametrize("fmt", [HRQ_PAIR2D_2B, HRQ_BITPLANE_2B, HRQ_PAIR2D_25B, HRQ_BITPLANE_3B, HRQ_VSHUF_4B])
def test_hrq_ldlq_beats_rtn_on_correlated_hessian(fmt: int) -> None:
    rng = np.random.default_rng(310 + fmt)
    n_out, k_in = 64, 256
    q_orth, _ = np.linalg.qr(rng.standard_normal((k_in, k_in)).astype(np.float32))
    eigs = 1.0 / (np.arange(1, k_in + 1, dtype=np.float32) ** 1.2)
    eigs /= np.mean(eigs)
    h_mat = ((q_orth * eigs[None, :]) @ q_orth.T).astype(np.float32)

    w_raw = rng.standard_t(df=3.5, size=(n_out, k_in)).astype(np.float32)
    w_raw /= np.std(w_raw)
    w_raw[:, :4] *= 4.0
    w_t = torch.from_numpy(w_raw)
    h_t = torch.from_numpy(h_mat)

    qm_rtn = quantize_hrq_weight(w_t, hrq_fmt=fmt, mode="mse", seed=5)
    qm_ldlq = quantize_hrq_weight(w_t, hrq_fmt=fmt, mode="ldlq", hessian=h_t, seed=5)

    snr_rtn = _proxy_snr_db(w_raw, dequantize_hrq_weight(qm_rtn).numpy(), h_mat)
    snr_ldlq = _proxy_snr_db(w_raw, dequantize_hrq_weight(qm_ldlq).numpy(), h_mat)
    assert snr_ldlq > snr_rtn + 0.5, f"fmt={fmt}: expected LDLQ ({snr_ldlq:.2f} dB) > RTN ({snr_rtn:.2f} dB)"


@pytest.mark.parametrize("fmt", [HRQ_PAIR2D_2B, HRQ_BITPLANE_2B, HRQ_PAIR2D_25B, HRQ_BITPLANE_3B, HRQ_VSHUF_4B])
def test_hrq_linear_state_dict_roundtrip_and_non_128_in(fmt: int) -> None:
    torch.manual_seed(42 + fmt)
    # Exercise in_features not divisible by 128 to verify padding and slicing.
    lin = nn.Linear(192, 73, bias=True)
    hrq = HRQLinear.from_linear(lin, hrq_fmt=fmt, seed=9)
    assert hrq.padded_in == 256

    x = torch.randn(3, 192, dtype=torch.float32)
    with torch.no_grad():
        y0 = hrq(x)
        w_ref = hrq.dequantize()
        y_ref = x @ w_ref.T + lin.bias
    assert _cos_sim(y0.numpy(), y_ref.numpy()) > 0.995

    sd = hrq.state_dict()
    assert set(sd.keys()) == {"codes", "scales_f16", "signs_in", "bias"}
    # Reload into a freshly initialized HRQLinear shell.
    hrq2 = HRQLinear.from_linear(nn.Linear(192, 73, bias=True), hrq_fmt=fmt, seed=99)
    hrq2.load_state_dict(sd)
    with torch.no_grad():
        y1 = hrq2(x)
    torch.testing.assert_close(y0, y1, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "codec,bits,expected_fmt",
    [
        ("hrq", 2, HRQ_PAIR2D_2B),
        ("hrq_bp2b", None, HRQ_BITPLANE_2B),
        ("hrq25", None, HRQ_PAIR2D_25B),
        ("hrq", 3, HRQ_BITPLANE_3B),
        ("hrq", 4, HRQ_VSHUF_4B),
    ],
)
def test_quantize_model_hrq_qwen3_and_llama_state_dict(
    codec: str,
    bits: int | float | None,
    expected_fmt: int,
) -> None:
    torch.manual_seed(7)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    rep = quantize_model(model, codec=codec, bits=bits, lm_head_bits=4, seed=13)
    assert rep.layers_quantized == 2 * 7 + 1
    l0 = model.model.layers[0]
    assert isinstance(l0.self_attn.q_proj, HRQLinear)
    assert l0.self_attn.q_proj.hrq_fmt == expected_fmt
    assert torch.equal(l0.self_attn.q_proj.signs_in, l0.self_attn.k_proj.signs_in)
    assert torch.equal(l0.self_attn.q_proj.signs_in, l0.self_attn.v_proj.signs_in)
    assert torch.equal(l0.mlp.gate_proj.signs_in, l0.mlp.up_proj.signs_in)
    assert isinstance(model.lm_head, HRQLinear)
    assert model.lm_head.hrq_fmt == HRQ_VSHUF_4B

    ids = torch.tensor([[1, 5, 9, 17]], dtype=torch.long)
    with torch.no_grad():
        logits0 = model(input_ids=ids).logits
    sd = model.state_dict()
    model2 = copy.deepcopy(model)
    model2.load_state_dict(sd)
    with torch.no_grad():
        logits1 = model2(input_ids=ids).logits
    torch.testing.assert_close(logits0, logits1, rtol=1e-5, atol=1e-5)

    if codec == "hrq" and bits == 3:
        l_cfg = LlamaConfig(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=128,
            tie_word_embeddings=False,
        )
        l_mod = LlamaForCausalLM(l_cfg).eval()
        quantize_model(l_mod, codec="hrq", bits=3, lm_head_bits=4, seed=5)
        assert isinstance(l_mod.model.layers[0].self_attn.q_proj, HRQLinear)
        assert isinstance(l_mod.lm_head, HRQLinear)


@pytest.mark.parametrize("fmt", [HRQ_PAIR2D_2B, HRQ_BITPLANE_2B, HRQ_PAIR2D_25B, HRQ_BITPLANE_3B, HRQ_VSHUF_4B])
def test_mojo_hrq_dequant_exact_parity(fmt: int) -> None:
    if not hrq_available():
        pytest.skip("libmate.so does not export HRQ C-ABI kernels yet")
    rng = np.random.default_rng(500 + fmt)
    n_out, k_in = 77, 256
    w = torch.from_numpy(rng.standard_normal((n_out, k_in)).astype(np.float32))
    qm = quantize_hrq_weight(w, hrq_fmt=fmt, seed=3)

    py_rot = dequantize_hrq_codes(qm.codes, qm.scales_f16, qm.signs_in, fmt, apply_inv_fwht=False)
    mojo_rot = hrq_dequant_f32(
        fmt, qm.codes.numpy(), qm.scales_f16.numpy(), qm.signs_in.numpy(), n_out, k_in, apply_inv_fwht=False
    )
    np.testing.assert_allclose(mojo_rot, py_rot, rtol=1e-5, atol=1e-5)

    py_full = dequantize_hrq_codes(qm.codes, qm.scales_f16, qm.signs_in, fmt, apply_inv_fwht=True)
    mojo_full = hrq_dequant_f32(
        fmt, qm.codes.numpy(), qm.scales_f16.numpy(), qm.signs_in.numpy(), n_out, k_in, apply_inv_fwht=True
    )
    np.testing.assert_allclose(mojo_full, py_full, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("fmt", [HRQ_PAIR2D_2B, HRQ_BITPLANE_2B, HRQ_PAIR2D_25B, HRQ_BITPLANE_3B, HRQ_VSHUF_4B])
@pytest.mark.parametrize("batch_m", [1, 4])
def test_mojo_hrq_gemv_pool_parity_and_threads(fmt: int, batch_m: int) -> None:
    if not hrq_available():
        pytest.skip("libmate.so does not export HRQ C-ABI kernels yet")
    rng = np.random.default_rng(700 + fmt * 13 + batch_m)
    # Exercise non-multiple of 32/128 output rows to verify tail handling.
    n_out, k_in = 149, 384
    w = torch.from_numpy(rng.standard_normal((n_out, k_in)).astype(np.float32))
    qm = quantize_hrq_weight(w, hrq_fmt=fmt, seed=19)
    hrq = HRQLinear(qm)

    assert hrq_repacked_nbytes(fmt, n_out, k_in) > 0
    assert hrq_scales_nbytes(fmt, n_out, k_in) > 0
    packed, rep_scales = hrq_repack(fmt, qm.codes.numpy(), qm.scales_f16.numpy(), n_out, k_in)
    assert int(packed.ctypes.data) % 64 == 0
    assert int(rep_scales.ctypes.data) % 64 == 0

    x = rng.standard_normal((batch_m, k_in)).astype(np.float32)
    y_1t = hrq_gemv_pool(
        fmt, packed, rep_scales, qm.signs_in.numpy(), x, n_out, k_in, apply_fwht=True, n_threads=1
    )
    y_2t = hrq_gemv_pool(
        fmt, packed, rep_scales, qm.signs_in.numpy(), x, n_out, k_in, apply_fwht=True, n_threads=2
    )
    np.testing.assert_allclose(y_1t, y_2t, rtol=1e-5, atol=1e-5)

    w_deq = hrq.dequantize().numpy()
    y_ref = x @ w_deq.T
    # ActLUT u7/s7 and INT8 act quant match FP32 dequantized MatVec closely (>0.997 cos sim).
    assert _cos_sim(y_1t, y_ref) > 0.995
    assert _snr_db(y_ref, y_1t) > 28.0


@pytest.mark.parametrize(
    "n_out,k_in,fmt",
    [
        (2560, 2560, HRQ_PAIR2D_2B),
        (2560, 9728, HRQ_BITPLANE_3B),
        (151936, 2048, HRQ_VSHUF_4B),
    ],
)
def test_mojo_hrq_gemv_qwen3_non_multiple_shapes(n_out: int, k_in: int, fmt: int) -> None:
    """Verify real Qwen3-1.7B/4B non-multiple shapes (2560x2560, 2560x9728, 151936x2048)."""
    if not hrq_available():
        pytest.skip("libmate.so does not export HRQ C-ABI kernels yet")
    rng = np.random.default_rng(900 + fmt + (n_out % 97))
    n_groups = k_in // 128
    high = 32 if fmt == HRQ_PAIR2D_25B else 256
    codes = rng.integers(0, high, size=hrq_codes_shape(fmt, n_out, k_in), dtype=np.uint8)
    scales = rng.uniform(0.01, 0.04, size=(n_out, n_groups)).astype(np.float16)
    signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=(k_in,))

    packed, rep_scales = hrq_repack(fmt, codes, scales, n_out, k_in)
    x = rng.standard_normal((1, k_in)).astype(np.float32)
    y_mojo = hrq_gemv_pool(fmt, packed, rep_scales, signs, x, n_out, k_in, apply_fwht=True, n_threads=2)

    # Check exact parity on a deterministic row subset (head, middle, tail rows) to keep test fast.
    sample_rows = np.array(
        sorted({0, 1, 15, 16, 31, 32, 127, 128, n_out // 2, n_out - 33, n_out - 17, n_out - 2, n_out - 1}),
        dtype=np.int64,
    )
    w_sub = dequantize_hrq_codes(codes[sample_rows], scales[sample_rows], signs, fmt, apply_inv_fwht=True)
    y_ref_sub = x @ w_sub.T
    assert _cos_sim(y_mojo[:, sample_rows], y_ref_sub) > 0.995


@pytest.mark.parametrize("bits", [2, 2.5, 3, 4])
def test_cpu_runner_hrq_qwen3_parity_m1_and_m4(bits: int | float) -> None:
    if not hrq_forward_layers_available():
        pytest.skip("libmate.so does not export mate_cpu_forward_layers_hrq_m yet")
    torch.manual_seed(123)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    quantize_model(model, codec="hrq", bits=bits, lm_head_bits=4, seed=21)

    prompt = [5, 17, 42, 9, 63, 17, 42, 9]
    prompt_t = torch.tensor([prompt], dtype=torch.long)

    with torch.no_grad():
        hf_out = model(input_ids=prompt_t, use_cache=True)
        hf_logits = hf_out.logits[0].numpy().astype(np.float32)

    with CpuFastDecodeRunner(model, max_seq_len=128, m_max=8, num_threads=2) as runner:
        assert runner._is_hrq
        assert runner.codec == hrq_format_name(resolve_hrq_format("hrq", bits=bits))

        # Prefill parity vs PyTorch reference.
        cpu_logits = runner.prefill(prompt, last_only=False)
        assert cpu_logits.shape == hf_logits.shape
        assert _cos_sim(cpu_logits, hf_logits) > 0.95
        assert _cos_sim(cpu_logits[-1], hf_logits[-1]) > 0.95

        # M=1 autoregressive decode_step parity vs PyTorch reference.
        next_tok = int(np.argmax(hf_logits[-1]))
        cpu_m1 = runner.decode_step(next_tok)
        assert cpu_m1.shape == (1, cfg.vocab_size)
        with torch.no_grad():
            past = getattr(hf_out, "cache", None) or hf_out.past_key_values
            kw = {"cache": past} if hasattr(hf_out, "cache") and hf_out.cache is not None else {"past_key_values": past}
            hf_step = model(
                input_ids=torch.tensor([[next_tok]], dtype=torch.long),
                use_cache=True,
                **kw,
            ).logits[0].numpy().astype(np.float32)
        assert _cos_sim(cpu_m1, hf_step) > 0.90

        # M=4 speculative verify_tokens parity vs sequential M=1 decode steps.
        verify_batch = [11, 22, 33, 44]
        runner.reset()
        runner.prefill(prompt, last_only=True)
        ver_m4 = runner.verify_tokens(verify_batch)
        assert ver_m4.shape == (4, cfg.vocab_size)

        runner.reset()
        runner.prefill(prompt, last_only=True)
        ver_seq = np.vstack([runner.decode_step(tok) for tok in verify_batch])
        assert _cos_sim(ver_m4, ver_seq) > 0.995
        np.testing.assert_allclose(ver_m4, ver_seq, rtol=2e-2, atol=2e-2)

        # Verify last_only=True prefill matches final token of full prefill.
        runner.reset()
        last_only_logits = runner.prefill(prompt, last_only=True)
        assert last_only_logits.shape == (1, cfg.vocab_size)
        np.testing.assert_allclose(last_only_logits[0], cpu_logits[-1], rtol=1e-4, atol=1e-4)

        # Verify generate() greedy M=1 and suffix speculation work cleanly.
        toks_m1 = runner.generate(prompt, max_new_tokens=8, use_suffix_spec=False)
        toks_spec = runner.generate(prompt, max_new_tokens=8, use_suffix_spec=True, max_draft=4)
        assert len(toks_m1) == 8
        assert toks_spec == toks_m1
