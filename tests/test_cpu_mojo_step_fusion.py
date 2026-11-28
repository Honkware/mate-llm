"""Tests for Mojo 1.2 CPU per-token step fusion in mate/libmate.so."""
from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mate._bridge import get_lib
from mate.cpu_runner import (
    FRONTIER_MIXER_GDN,
    InklingCpuDecodeRunner,
    MoEHybridCpuDecodeRunner,
    _configure_frontier_lib,
    cpu_norm_head_argmax_f32,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
LIBMATE_SO = REPO_ROOT / "mate" / "libmate.so"


def _torch_rmsnorm(
    x: torch.Tensor,
    w: torch.Tensor | None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
) -> torch.Tensor:
    inv = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)
    y = x * inv
    if w is not None:
        y = y * (w + weight_offset)
    return y


def _torch_norm_head_argmax(
    hidden: torch.Tensor,
    norm_w: torch.Tensor | None,
    lm_head_w: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    softcap: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = _torch_rmsnorm(hidden, norm_w, eps=eps, weight_offset=weight_offset) if norm_w is not None else hidden
    logits = F.linear(x, lm_head_w, bias)
    if softcap > 0.0:
        logits = softcap * torch.tanh(logits / softcap)
    argmax = torch.argmax(logits, dim=-1).to(torch.int32)
    return logits, argmax


def _torch_rope_apply(
    x: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    pos_start: int,
    max_seq: int,
) -> torch.Tensor:
    out = x.clone()
    m_tok, _, hd = out.shape
    half = hd // 2
    for mt in range(m_tok):
        slot = (pos_start + mt) % max_seq
        c = cos_t[slot].unsqueeze(0)
        s = sin_t[slot].unsqueeze(0)
        x0 = out[mt, :, :half].clone()
        x1 = out[mt, :, half:].clone()
        out[mt, :, :half] = x0 * c - x1 * s
        out[mt, :, half:] = x1 * c + x0 * s
    return out


class _TorchHybridReference:
    """Independent pure-PyTorch FP32 reference for MoEHybridCpuDecodeRunner specs."""

    def __init__(self, spec: dict[str, Any], max_seq_len: int) -> None:
        self.spec = spec
        self.max_seq_len = int(max_seq_len)
        self.hidden_dim = int(spec["hidden_dim"])
        self.rms_eps = float(spec.get("rms_eps", 1e-6))
        self.rope_theta = float(spec.get("rope_theta", 10000.0))
        self.embed_w = torch.from_numpy(spec["embed_weight"].copy()).to(torch.float32)
        self.final_norm_w = torch.from_numpy(spec["final_norm_w"].copy()).to(torch.float32)
        self.lm_head_w = torch.from_numpy(spec["lm_head_w"].copy()).to(torch.float32)
        self.layers = spec["layers"]
        self.reset()

    def reset(self) -> None:
        self.gdn_states: list[torch.Tensor | None] = []
        self.conv_states: list[torch.Tensor | None] = []
        self.k_caches: list[torch.Tensor | None] = []
        self.v_caches: list[torch.Tensor | None] = []
        self.cos_tables: list[torch.Tensor | None] = []
        self.sin_tables: list[torch.Tensor | None] = []

        for layer in self.layers:
            if int(layer["mixer_kind"]) == FRONTIER_MIXER_GDN:
                nv = int(layer["num_v_heads"])
                dk = int(layer["head_k_dim"])
                dv = int(layer["head_v_dim"])
                self.gdn_states.append(torch.zeros((nv, dk, dv), dtype=torch.float32))
                cw = layer.get("conv_w")
                if cw is not None and int(cw.shape[1]) > 1:
                    self.conv_states.append(torch.zeros((int(cw.shape[0]), int(cw.shape[1]) - 1), dtype=torch.float32))
                else:
                    self.conv_states.append(None)
                self.k_caches.append(None)
                self.v_caches.append(None)
                self.cos_tables.append(None)
                self.sin_tables.append(None)
            else:
                h_kv = int(layer["h_kv"])
                hd = int(layer["head_dim"])
                self.gdn_states.append(None)
                self.conv_states.append(None)
                self.k_caches.append(torch.zeros((h_kv, self.max_seq_len, hd), dtype=torch.float32))
                self.v_caches.append(torch.zeros((h_kv, self.max_seq_len, hd), dtype=torch.float32))
                half = hd // 2
                inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, half, dtype=torch.float64) * 2.0 / float(hd)))
                pos = torch.arange(self.max_seq_len, dtype=torch.float64).unsqueeze(1)
                freqs = pos * inv_freq.unsqueeze(0)
                self.cos_tables.append(torch.cos(freqs).to(torch.float32))
                self.sin_tables.append(torch.sin(freqs).to(torch.float32))

    def forward_tokens(self, token_ids: list[int], pos: int) -> torch.Tensor:
        ids = torch.tensor(token_ids, dtype=torch.long)
        m_tok = int(ids.shape[0])
        hidden = self.embed_w[ids].clone()

        for l_idx, layer in enumerate(self.layers):
            in_nw = torch.from_numpy(layer["in_norm_w"].copy())
            x_norm = _torch_rmsnorm(hidden, in_nw, eps=self.rms_eps)

            if int(layer["mixer_kind"]) == FRONTIER_MIXER_GDN:
                nk = int(layer["num_k_heads"])
                nv = int(layer["num_v_heads"])
                dk = int(layer["head_k_dim"])
                dv = int(layer["head_v_dim"])
                rep = nv // nk
                key_dim = nk * dk
                val_dim = nv * dv

                qkv = F.linear(x_norm, torch.from_numpy(layer["qkv_proj"].copy()))
                z = F.linear(x_norm, torch.from_numpy(layer["z_proj"].copy()))
                ab = F.linear(x_norm, torch.from_numpy(layer["ab_proj"].copy()))
                a_in = ab[:, :nv]
                b_in = ab[:, nv:]

                cw_np = layer.get("conv_w")
                if cw_np is not None:
                    cw = torch.from_numpy(cw_np.copy())
                    cb = torch.from_numpy(layer["conv_b"].copy()) if layer.get("conv_b") is not None else None
                    hist_len = int(cw.shape[1]) - 1
                    cs = self.conv_states[l_idx]
                    qkv_eff = torch.empty_like(qkv)
                    for mt in range(m_tok):
                        xc = qkv[mt]
                        val = xc * cw[:, hist_len]
                        if hist_len > 0 and cs is not None:
                            val = val + (cs * cw[:, :hist_len]).sum(dim=1)
                            if hist_len > 1:
                                cs[:, :-1] = cs[:, 1:].clone()
                            cs[:, -1] = xc
                        if cb is not None:
                            val = val + cb
                        if layer.get("conv_apply_silu", True):
                            val = F.silu(val)
                        qkv_eff[mt] = val
                else:
                    qkv_eff = qkv

                state = self.gdn_states[l_idx]
                assert state is not None
                state_is_bf16 = bool(layer.get("state_is_bf16", True))
                neg_exp_a = -torch.exp(torch.from_numpy(layer["a_log"].copy()))
                dt_bias = torch.from_numpy(layer["dt_bias"].copy())
                norm_w = torch.from_numpy(layer["norm_w"].copy())
                gdn_out = torch.empty((m_tok, val_dim), dtype=torch.float32)

                for mt in range(m_tok):
                    row = qkv_eff[mt]
                    q = row[:key_dim].reshape(nk, dk).repeat_interleave(rep, dim=0)
                    k = row[key_dim : 2 * key_dim].reshape(nk, dk).repeat_interleave(rep, dim=0)
                    v = row[2 * key_dim :].reshape(nv, dv)
                    q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * (dk ** -0.5)
                    k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
                    decay = torch.exp(neg_exp_a * F.softplus(a_in[mt] + dt_bias))
                    beta = torch.sigmoid(b_in[mt])
                    s_dec = state * decay[:, None, None]
                    kv_mem = torch.einsum("hkv,hk->hv", s_dec, k)
                    delta = (v - kv_mem) * beta[:, None]
                    state = s_dec + k[:, :, None] * delta[:, None, :]
                    if state_is_bf16:
                        state = state.to(torch.bfloat16).to(torch.float32)
                    o = torch.einsum("hkv,hk->hv", state, q)
                    o_norm = _torch_rmsnorm(o, norm_w, eps=self.rms_eps)
                    zm = z[mt].reshape(nv, dv)
                    gdn_out[mt] = (o_norm * F.silu(zm)).reshape(val_dim)

                self.gdn_states[l_idx] = state
                o_out = F.linear(gdn_out, torch.from_numpy(layer["o_proj"].copy()))
            else:
                h_q = int(layer["h_q"])
                h_kv = int(layer["h_kv"])
                hd = int(layer["head_dim"])
                gqa = h_q // h_kv
                q = F.linear(x_norm, torch.from_numpy(layer["q_proj"].copy())).reshape(m_tok, h_q, hd)
                k = F.linear(x_norm, torch.from_numpy(layer["k_proj"].copy())).reshape(m_tok, h_kv, hd)
                v = F.linear(x_norm, torch.from_numpy(layer["v_proj"].copy())).reshape(m_tok, h_kv, hd)
                if layer.get("q_norm_w") is not None:
                    q = _torch_rmsnorm(q, torch.from_numpy(layer["q_norm_w"].copy()), eps=self.rms_eps)
                if layer.get("k_norm_w") is not None:
                    k = _torch_rmsnorm(k, torch.from_numpy(layer["k_norm_w"].copy()), eps=self.rms_eps)
                cos_t = self.cos_tables[l_idx]
                sin_t = self.sin_tables[l_idx]
                assert cos_t is not None and sin_t is not None
                q = _torch_rope_apply(q, cos_t, sin_t, pos, self.max_seq_len)
                k = _torch_rope_apply(k, cos_t, sin_t, pos, self.max_seq_len)
                kc = self.k_caches[l_idx]
                vc = self.v_caches[l_idx]
                assert kc is not None and vc is not None
                for mt in range(m_tok):
                    slot = (pos + mt) % self.max_seq_len
                    kc[:, slot, :] = k[mt]
                    vc[:, slot, :] = v[mt]

                attn_out = torch.empty((m_tok, h_q, hd), dtype=torch.float32)
                scale = 1.0 / math.sqrt(float(hd))
                ps = max(1, int(layer.get("page_size", 4)))
                topk_b = int(layer.get("top_k_blocks", 512))
                n_sink = int(layer.get("n_sink_blocks", 4))
                n_local = int(layer.get("n_local_blocks", 32))
                for mt in range(m_tok):
                    seq_t = pos + mt + 1
                    n_blks = (seq_t + ps - 1) // ps
                    for qh in range(h_q):
                        kvh = qh // gqa
                        q_row = q[mt, qh]
                        if topk_b > 0 and n_blks > topk_b:
                            sel = set(range(min(n_sink, n_blks)))
                            sel.update(range(max(0, n_blks - n_local), n_blks))
                            rem = topk_b - len(sel)
                            if rem > 0:
                                cands = []
                                for b in range(n_blks):
                                    if b in sel:
                                        continue
                                    t0 = (b * ps) % self.max_seq_len
                                    sc = float(torch.dot(q_row, kc[kvh, t0]).item())
                                    cands.append((-sc, b))
                                cands.sort()
                                for _, b in cands[:rem]:
                                    sel.add(b)
                            blks = sorted(sel)
                        else:
                            blks = list(range(n_blks))
                        toks = []
                        for b in blks:
                            t0 = b * ps
                            toks.extend(range(t0, min(t0 + ps, seq_t)))
                        slots = torch.tensor(toks, dtype=torch.long) % self.max_seq_len
                        ks = kc[kvh, slots]
                        vs = vc[kvh, slots]
                        probs = torch.softmax((ks @ q_row) * scale, dim=-1)
                        attn_out[mt, qh] = probs @ vs
                o_out = F.linear(attn_out.reshape(m_tok, h_q * hd), torch.from_numpy(layer["o_proj"].copy()))

            hidden = hidden + o_out
            x_post = _torch_rmsnorm(hidden, torch.from_numpy(layer["post_norm_w"].copy()), eps=self.rms_eps)

            # MoE FFN with deterministic ascending-ID top-K accumulation.
            rw = torch.from_numpy(layer["router_w"].copy())
            r_logits = F.linear(x_post, rw)
            top_k = int(layer["top_k"])
            n_exp = len(layer["experts_gu"])
            moe_out = torch.zeros_like(hidden)
            for mt in range(m_tok):
                row_l = r_logits[mt]
                order = sorted(range(n_exp), key=lambda e: (-float(row_l[e].item()), e))[:top_k]
                idx_t = torch.tensor(order, dtype=torch.long)
                wts = torch.softmax(row_l[idx_t], dim=-1) * float(layer.get("route_scale", 1.0))
                for eid, wt in sorted(zip(order, wts.tolist()), key=lambda pair: pair[0]):
                    gu = F.linear(x_post[mt : mt + 1], torch.from_numpy(layer["experts_gu"][eid].copy()))
                    inter = gu.shape[-1] // 2
                    mid = F.silu(gu[:, :inter]) * gu[:, inter:]
                    dn = F.linear(mid, torch.from_numpy(layer["experts_dn"][eid].copy()))
                    moe_out[mt] = moe_out[mt] + dn[0] * wt

            if layer.get("shared_gu") is not None and layer.get("shared_dn") is not None:
                sgu = F.linear(x_post, torch.from_numpy(layer["shared_gu"].copy()))
                sh_inter = sgu.shape[-1] // 2
                smid = F.silu(sgu[:, :sh_inter]) * sgu[:, sh_inter:]
                sdn = F.linear(smid, torch.from_numpy(layer["shared_dn"].copy()))
                if layer.get("shared_gate_w") is not None:
                    sgw = torch.from_numpy(layer["shared_gate_w"].copy())
                    sdn = sdn * torch.sigmoid((x_post @ sgw).unsqueeze(-1))
                moe_out = moe_out + sdn

            hidden = hidden + moe_out

        logits, _ = _torch_norm_head_argmax(hidden, self.final_norm_w, self.lm_head_w, eps=self.rms_eps)
        return logits


def test_libmate_zero_libmax_and_exports() -> None:
    """Verify libmate.so has ZERO libmax.so dependency and exports old + new C-ABI symbols."""
    assert LIBMATE_SO.is_file(), f"missing compiled shared library at {LIBMATE_SO}"

    readelf = subprocess.run(
        ["readelf", "-d", str(LIBMATE_SO)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "libmax" not in readelf.stdout.lower(), f"Unexpected libmax dependency in readelf:\n{readelf.stdout}"

    ldd = subprocess.run(["ldd", str(LIBMATE_SO)], capture_output=True, text=True, check=True)
    assert "libmax" not in ldd.stdout.lower(), f"Unexpected libmax dependency in ldd:\n{ldd.stdout}"

    nm = subprocess.run(
        ["nm", "-D", "--defined-only", str(LIBMATE_SO)],
        capture_output=True,
        text=True,
        check=True,
    )
    exported = {line.split()[-1] for line in nm.stdout.splitlines() if line.strip()}
    assert "mate_cpu_forward_frontier_layers_m" in exported
    assert "mate_cpu_norm_head_argmax_f32" in exported
    assert "mate_cpu_decode_step_fused" in exported

    lib = get_lib()
    _configure_frontier_lib(lib)
    assert hasattr(lib, "mate_cpu_forward_frontier_layers_m")
    assert hasattr(lib, "mate_cpu_norm_head_argmax_f32")
    assert hasattr(lib, "mate_cpu_decode_step_fused")


@pytest.mark.parametrize(
    "m_tokens,hidden_dim,vocab_size,with_norm,with_bias,weight_offset,softcap,n_threads",
    [
        (1, 256, 1024, True, False, 0.0, 0.0, 1),
        (1, 256, 1024, True, True, 1.0, 30.0, 2),
        (1, 77, 317, True, True, 0.0, 0.0, 2),
        (1, 128, 512, False, False, 0.0, 0.0, 2),
        (4, 192, 640, True, True, 0.0, 0.0, 2),
        (8, 128, 513, True, False, 0.5, 25.0, 2),
        (11, 96, 257, True, True, 0.0, 0.0, 2),
    ],
)
def test_norm_head_argmax_parity_vs_pytorch(
    m_tokens: int,
    hidden_dim: int,
    vocab_size: int,
    with_norm: bool,
    with_bias: bool,
    weight_offset: float,
    softcap: float,
    n_threads: int,
) -> None:
    """Verify exact numerical parity (< 1e-4) and argmax match vs pure-PyTorch reference."""
    rng = np.random.default_rng(1000 + m_tokens * 31 + hidden_dim * 7 + vocab_size)
    hidden_np = (rng.standard_normal((m_tokens, hidden_dim)) * 0.8).astype(np.float32)
    norm_w_np = (
        (np.ones((hidden_dim,), dtype=np.float32) + rng.normal(0.0, 0.1, hidden_dim)).astype(np.float32)
        if with_norm
        else None
    )
    lm_w_np = (rng.standard_normal((vocab_size, hidden_dim)) * 0.2).astype(np.float32)
    bias_np = (rng.standard_normal((vocab_size,)) * 0.1).astype(np.float32) if with_bias else None

    ref_logits_t, ref_argmax_t = _torch_norm_head_argmax(
        torch.from_numpy(hidden_np),
        torch.from_numpy(norm_w_np) if norm_w_np is not None else None,
        torch.from_numpy(lm_w_np),
        bias=torch.from_numpy(bias_np) if bias_np is not None else None,
        eps=1e-6,
        weight_offset=weight_offset,
        softcap=softcap,
    )
    ref_logits = ref_logits_t.numpy()
    ref_argmax = ref_argmax_t.numpy()

    lib = get_lib()
    mojo_logits, mojo_argmax = cpu_norm_head_argmax_f32(
        hidden_np,
        norm_w_np,
        lm_w_np,
        lm_head_bias=bias_np,
        rms_eps=1e-6,
        weight_offset=weight_offset,
        softcap=softcap,
        num_threads=n_threads,
        return_logits=True,
        return_argmax=True,
        lib=lib,
        use_mojo=True,
    )
    assert mojo_logits is not None and mojo_argmax is not None
    max_diff = float(np.max(np.abs(mojo_logits - ref_logits)))
    assert max_diff < 1e-4, f"max_diff={max_diff} exceeded 1e-4"
    assert np.array_equal(mojo_argmax, ref_argmax)

    # Zero-logits-output mode (streaming argmax without writing [M, V] logits to RAM).
    none_logits, argmax_only = cpu_norm_head_argmax_f32(
        hidden_np,
        norm_w_np,
        lm_w_np,
        lm_head_bias=bias_np,
        rms_eps=1e-6,
        weight_offset=weight_offset,
        softcap=softcap,
        num_threads=n_threads,
        return_logits=False,
        return_argmax=True,
        lib=lib,
        use_mojo=True,
    )
    assert none_logits is None and argmax_only is not None
    assert np.array_equal(argmax_only, ref_argmax)


def test_norm_head_argmax_tie_breaking_and_fallback() -> None:
    """Verify deterministic smallest-index tie-breaking and fallback when symbol is absent."""
    hidden_np = np.ones((2, 64), dtype=np.float32)
    norm_w_np = np.ones((64,), dtype=np.float32)
    lm_w_np = np.zeros((300, 64), dtype=np.float32)
    # Create an exact tie across chunks at indices 17 and 217.
    lm_w_np[17, :] = 0.5
    lm_w_np[217, :] = 0.5

    lib = get_lib()
    _, argmax_mojo = cpu_norm_head_argmax_f32(
        hidden_np,
        norm_w_np,
        lm_w_np,
        num_threads=2,
        return_logits=False,
        return_argmax=True,
        lib=lib,
        use_mojo=True,
    )
    assert argmax_mojo is not None
    assert argmax_mojo.tolist() == [17, 17]

    # Automatic fallback when library lacks mate_cpu_norm_head_argmax_f32.
    class _EmptyLib:
        pass

    fb_logits, fb_argmax = cpu_norm_head_argmax_f32(
        hidden_np,
        norm_w_np,
        lm_w_np,
        return_logits=True,
        return_argmax=True,
        lib=_EmptyLib(),
        use_mojo=True,
    )
    assert fb_logits is not None and fb_argmax is not None
    assert fb_argmax.tolist() == [17, 17]


def test_decode_step_fused_parity_vs_pytorch_and_fallback() -> None:
    """Verify mate_cpu_decode_step_fused matches pure-PyTorch reference (< 1e-4) and fallback."""
    spec = MoEHybridCpuDecodeRunner.build_synthetic_spec(
        vocab_size=96,
        hidden_dim=128,
        num_layers=4,
        num_k_heads=2,
        num_v_heads=4,
        head_k_dim=16,
        head_v_dim=16,
        h_q=4,
        h_kv=2,
        head_dim=32,
        n_experts=8,
        top_k=2,
        inter_dim=32,
        shared_inter_dim=32,
        conv_kernel=4,
        state_is_bf16=False,
        page_size=4,
        top_k_blocks=4,
        n_sink_blocks=1,
        n_local_blocks=2,
        use_ngq2_engram=False,
        seed=4242,
    )
    lib = get_lib()
    runner_fused = MoEHybridCpuDecodeRunner(spec, max_seq_len=64, m_max=4, num_threads=2, lib=lib, use_mojo=True)
    assert runner_fused.has_mojo_single_call
    assert runner_fused.has_mojo_norm_head_argmax
    assert runner_fused.has_mojo_decode_step_fused

    ref = _TorchHybridReference(spec, max_seq_len=64)
    prompt = [3, 17, 41, 8, 52]

    # 1. Prefill + single decode_step logits parity vs pure-PyTorch reference.
    pf_mojo = runner_fused.prefill(prompt, last_only=True)
    pf_ref = ref.forward_tokens(prompt, pos=0)[-1:].numpy()
    assert float(np.max(np.abs(pf_mojo - pf_ref))) < 1e-4

    tok0 = int(np.argmax(pf_ref[0]))
    step_mojo = runner_fused.decode_step(tok0)
    step_ref = ref.forward_tokens([tok0], pos=len(prompt)).numpy()
    step_diff = float(np.max(np.abs(step_mojo - step_ref)))
    assert step_diff < 1e-4, f"decode_step max_diff={step_diff} exceeded 1e-4"
    assert runner_fused.seq_len == len(prompt) + 1

    # 2. Multi-step zero-Python autoregressive loop parity vs pure-PyTorch reference.
    tok1 = int(np.argmax(step_ref[0]))
    n_multi = 10
    mojo_toks, mojo_last_logits = runner_fused.decode_greedy_steps(
        tok1, n_multi, return_last_logits=True
    )
    ref_toks: list[int] = []
    cur = tok1
    cur_pos = len(prompt) + 1
    ref_last_logits = np.empty((0, 96), dtype=np.float32)
    for _ in range(n_multi):
        l_t = ref.forward_tokens([cur], pos=cur_pos).numpy()
        cur = int(np.argmax(l_t[0]))
        cur_pos += 1
        ref_toks.append(cur)
        ref_last_logits = l_t

    assert mojo_toks == ref_toks
    assert runner_fused.seq_len == len(prompt) + 1 + n_multi
    multi_diff = float(np.max(np.abs(mojo_last_logits - ref_last_logits)))
    assert multi_diff < 1e-4, f"multi-step last logits max_diff={multi_diff} exceeded 1e-4"

    # 3. Full generate(use_suffix_spec=False) single-call fused decode + EOS early stopping.
    gen_fused = runner_fused.generate(prompt, max_new_tokens=14, use_suffix_spec=False)
    runner_np = MoEHybridCpuDecodeRunner(spec, max_seq_len=64, m_max=4, num_threads=1, lib=None, use_mojo=False)
    gen_np = runner_np.generate(prompt, max_new_tokens=14, use_suffix_spec=False)
    assert gen_fused == gen_np

    # Trigger EOS at the 5th generated token and confirm early exit inside Mojo loop.
    eos_tok = gen_fused[4]
    gen_eos = runner_fused.generate(prompt, max_new_tokens=14, use_suffix_spec=False, eos_token_id=eos_tok)
    expected_prefix = gen_fused[: gen_fused.index(eos_tok) + 1]
    assert gen_eos == expected_prefix

    # 4. Automatic fallback when mate_cpu_decode_step_fused is absent on lib.
    class _FrontierOnlyLib:
        def __init__(self, inner: Any) -> None:
            self.mate_cpu_forward_frontier_layers_m = inner.mate_cpu_forward_frontier_layers_m

    runner_fb = MoEHybridCpuDecodeRunner(
        spec, max_seq_len=64, m_max=4, num_threads=2, lib=_FrontierOnlyLib(lib), use_mojo=True
    )
    assert runner_fb.has_mojo_single_call
    assert not runner_fb.has_mojo_decode_step_fused
    gen_fb = runner_fb.generate(prompt, max_new_tokens=14, use_suffix_spec=False)
    assert gen_fb == gen_fused


def test_inkling_runner_fused_norm_head_parity() -> None:
    """Verify InklingCpuDecodeRunner uses fused Mojo norm+head+softcap with < 1e-4 parity."""
    spec = InklingCpuDecodeRunner.build_synthetic_spec(
        vocab_size=96,
        hidden_dim=64,
        h_q=4,
        h_kv=2,
        head_dim=16,
        d_rel=16,
        rel_extent=32,
        n_experts=4,
        top_k=2,
        inter_dim=32,
        num_physical_layers=4,
        core_start=1,
        core_end=3,
        num_passes=2,
        gate_rank=16,
        block_res_window=2,
        use_dyn_conv4=True,
        seed=777,
    )
    lib = get_lib()
    r_mojo = InklingCpuDecodeRunner(spec, max_seq_len=48, m_max=4, num_threads=2, lib=lib, use_mojo=True)
    r_ref = InklingCpuDecodeRunner(spec, max_seq_len=48, m_max=4, num_threads=1, lib=None, use_mojo=False)

    prompt = [5, 19, 33, 2, 71]
    l_mojo = r_mojo.prefill(prompt, last_only=True)
    l_ref = r_ref.prefill(prompt, last_only=True)
    assert float(np.max(np.abs(l_mojo - l_ref))) < 1e-4

    gen_mojo = r_mojo.generate(prompt, max_new_tokens=10, use_suffix_spec=False)
    gen_ref = r_ref.generate(prompt, max_new_tokens=10, use_suffix_spec=False)
    assert gen_mojo == gen_ref
