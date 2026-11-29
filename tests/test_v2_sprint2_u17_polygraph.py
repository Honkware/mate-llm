"""Sprint 2 Ticket U17 Core tests: PolyGraph plan-buffered CUDA Graph and DA-MoE SWITCH."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest
import torch

from mate.cuda_ext._ops_spec import (
    POLYGRAPH_PLAN_SIZE,
    POLYGRAPH_SLOT_ACTIVE_BATCH,
    POLYGRAPH_SLOT_ACTIVE_TILES,
    POLYGRAPH_SLOT_ACTIVE_TOKENS,
    POLYGRAPH_SLOT_MAX_BATCH,
    POLYGRAPH_SLOT_MAX_TILES,
    POLYGRAPH_SLOT_MAX_TOKENS,
    POLYGRAPH_SLOT_SEQ_LEN,
    POLYGRAPH_SLOT_START_POS,
    damoe_select_switch_bucket,
    polygraph_tile_guard_copy,
    polygraph_update_plan,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = REPO_ROOT / "mate" / "csrc" / "runtime"
WAVE1_HPP = RUNTIME_DIR / "wave1_runners.hpp"
SPEC_GPU_CUH = REPO_ROOT / "mate" / "csrc" / "mate_spec_gpu.cuh"
SPEC_GPU_CU = REPO_ROOT / "mate" / "csrc" / "mate_spec_gpu.cu"
OPS_SPEC_PY = REPO_ROOT / "mate" / "cuda_ext" / "_ops_spec.py"


def _strip_cpp_comments_and_strings(src: str) -> str:
    """Strip C/C++ comments and string/char literals while preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        elif ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n and src[i] != quote:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _check_balanced_delimiters(path: Path) -> None:
    cleaned = _strip_cpp_comments_and_strings(path.read_text(encoding="utf-8"))
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[tuple[str, int]] = []
    line_no = 1
    for ch in cleaned:
        if ch == "\n":
            line_no += 1
        elif ch in "([{":
            stack.append((ch, line_no))
        elif ch in ")]}":
            assert stack, f"{path}: unmatched closing '{ch}' at line {line_no}"
            top, top_line = stack.pop()
            assert top == pairs[ch], (
                f"{path}: mismatched '{top}' (line {top_line}) and '{ch}' (line {line_no})"
            )
    assert not stack, f"{path}: unclosed delimiters: {stack[:5]}"


def _find_unguarded_cuda128_lines(path: Path) -> list[tuple[int, str]]:
    """Return any lines referencing CUDA 12.8 conditional APIs outside a CUDART_VERSION >= 12080 guard."""
    cleaned = _strip_cpp_comments_and_strings(path.read_text(encoding="utf-8"))
    cond_api_re = re.compile(
        r"\b(cudaGraphConditionalHandle|cudaGraphConditionalHandleCreate|"
        r"cudaGraphNodeTypeConditional|cudaGraphCondTypeSwitch|"
        r"cudaGraphSetConditional|cudaGraphCondAssignDefault)\b"
    )
    guard_re = re.compile(r"CUDART_VERSION\s*>=\s*12080")
    guard_stack: list[bool] = []
    unguarded: list[tuple[int, str]] = []

    for lineno, raw_line in enumerate(cleaned.splitlines(), start=1):
        stripped = raw_line.strip()
        if stripped.startswith("#if"):
            is_12080 = bool(guard_re.search(stripped))
            guard_stack.append(is_12080)
            continue
        if stripped.startswith("#elif"):
            if guard_stack:
                guard_stack[-1] = bool(guard_re.search(stripped))
            continue
        if stripped.startswith("#else"):
            if guard_stack:
                guard_stack[-1] = False
            continue
        if stripped.startswith("#endif"):
            if guard_stack:
                guard_stack.pop()
            continue

        if cond_api_re.search(raw_line) and not any(guard_stack):
            unguarded.append((lineno, stripped))

    return unguarded


def test_cpp20_wave1_polygraph_and_damoe_switch_harness(tmp_path: Path) -> None:
    """Compile and run a C++20 -Wall -Wextra -Werror harness exercising U17 runtime classes."""
    harness_cpp = tmp_path / "test_u17_harness.cpp"
    harness_bin = tmp_path / "test_u17_harness"

    harness_cpp.write_text(
        r"""
#include "wave1_runners.hpp"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    using mate::runtime::CudaGraphRunner;
    using mate::runtime::DaMoeConditionalSwitchRunner;
    using mate::runtime::PolyGraphPlanBuffer;
    using mate::runtime::kHasCudaGraphConditional;

    // CPU build must report kHasCudaGraphConditional == false.
    static_assert(!kHasCudaGraphConditional, "CPU build must disable native CUDA 12.8 conditional");
    static_assert(!DaMoeConditionalSwitchRunner::has_native_conditional());
    static_assert(sizeof(PolyGraphPlanBuffer) == 64);
    static_assert(alignof(PolyGraphPlanBuffer) == 64);

    // 1. PolyGraphPlanBuffer tile early-exit checks.
    PolyGraphPlanBuffer plan{};
    plan.active_batch = 2;
    plan.max_batch = 8;
    plan.active_tokens = 5;
    plan.max_tokens = 16;
    plan.start_pos = 128;
    plan.seq_len = 133;
    plan.active_tiles = 4;
    plan.max_tiles = 16;
    assert(plan.should_tile_exit(-1));
    assert(!plan.should_tile_exit(0));
    assert(!plan.should_tile_exit(3));
    assert(plan.should_tile_exit(4));
    assert(plan.should_tile_exit(15));

    PolyGraphPlanBuffer zero_tiles{};
    zero_tiles.active_tiles = 0;
    assert(zero_tiles.should_tile_exit(0));

    // 2. PolyGraphPlanBuffer DA-MoE switch bucket selection.
    auto check_bucket = [](int32_t active, int32_t total, uint32_t expected) {
        PolyGraphPlanBuffer p{};
        p.active_experts = active;
        p.total_experts = total;
        assert(p.select_damoe_switch_bucket() == expected);
    };
    check_bucket(0, 64, 0u);
    check_bucket(-3, 64, 0u);
    check_bucket(8, 0, 0u);
    check_bucket(16, 64, 0u);  // 25% -> sparse
    check_bucket(17, 64, 1u);  // >25% -> medium
    check_bucket(32, 64, 1u);  // 50% -> medium
    check_bucket(33, 64, 2u);  // >50% -> dense
    check_bucket(64, 64, 2u);  // 100% -> dense
    check_bucket(99, 64, 2u);  // clamped -> dense

    // 3. CudaGraphRunner::run_with_plan single capture + fixed-address replay.
    CudaGraphRunner runner;
    const PolyGraphPlanBuffer* first_ptr = nullptr;
    std::vector<int32_t> observed_tokens;
    std::vector<uint32_t> observed_gens;

    const int32_t token_seq[] = {1, 4, 2, 8, 3, 6};
    for (int32_t idx = 0; idx < 6; ++idx) {
        PolyGraphPlanBuffer step_plan{};
        step_plan.active_batch = 1;
        step_plan.max_batch = 4;
        step_plan.active_tokens = token_seq[idx];
        step_plan.max_tokens = 8;
        step_plan.start_pos = 10 + idx * 4;
        step_plan.seq_len = step_plan.start_pos + token_seq[idx];
        step_plan.active_tiles = token_seq[idx];
        step_plan.max_tiles = 8;

        runner.run_with_plan(step_plan, [&](void* stream, const PolyGraphPlanBuffer* ptr) {
            assert(stream == nullptr);
            assert(ptr != nullptr);
            if (first_ptr == nullptr) {
                first_ptr = ptr;
            } else {
                assert(ptr == first_ptr);
            }
            observed_tokens.push_back(ptr->active_tokens);
            observed_gens.push_back(ptr->plan_generation);
        });
    }

    assert(runner.poly_capture_count() == 1);
    assert(runner.poly_replay_count() == 5);
    assert(runner.plan_buffer_ptr() == first_ptr);
    assert(runner.last_plan().active_tokens == 6);
    assert(runner.last_plan().plan_generation == 6u);
    assert(observed_tokens.size() == 6);
    for (size_t i = 0; i < observed_tokens.size(); ++i) {
        assert(observed_tokens[i] == token_seq[i]);
        assert(observed_gens[i] == static_cast<uint32_t>(i + 1));
    }

    // Legacy run_or_replay remains 100% backwards-compatible.
    int legacy_calls = 0;
    runner.run_or_replay(1, [&](void*) { ++legacy_calls; });
    runner.run_or_replay(1, [&](void*) { ++legacy_calls; });
    runner.run_or_replay(4, [&](void*) { ++legacy_calls; });
    assert(legacy_calls == 3);
    assert(runner.capture_count() == 2);
    assert(runner.replay_count() == 1);

    // clear() resets capture state so next run_with_plan re-captures.
    runner.clear();
    runner.run_with_plan(plan, [&](const PolyGraphPlanBuffer* ptr) {
        assert(ptr->active_tiles == 4);
    });
    assert(runner.poly_capture_count() == 2);
    assert(runner.poly_replay_count() == 5);

    // 4. DaMoeConditionalSwitchRunner branch dispatch.
    DaMoeConditionalSwitchRunner sw;
    int sparse_hits = 0;
    int medium_hits = 0;
    int dense_hits = 0;

    auto run_sw = [&](int32_t active, int32_t total) -> uint32_t {
        PolyGraphPlanBuffer p{};
        p.active_experts = active;
        p.total_experts = total;
        return sw.dispatch(
            p,
            [&](const PolyGraphPlanBuffer& bp) {
                assert(bp.active_experts == active);
                ++sparse_hits;
            },
            [&]() { ++medium_hits; },
            [&](const PolyGraphPlanBuffer& bp) {
                assert(bp.total_experts == total);
                ++dense_hits;
            });
    };

    assert(run_sw(4, 64) == 0u);
    assert(run_sw(16, 64) == 0u);
    assert(run_sw(24, 64) == 1u);
    assert(run_sw(48, 64) == 2u);
    assert(run_sw(64, 64) == 2u);

    assert(sparse_hits == 2);
    assert(medium_hits == 1);
    assert(dense_hits == 2);
    assert(sw.dispatch_count() == 5);
    assert(sw.last_bucket() == 2u);
    assert(sw.bucket_count(0) == 2);
    assert(sw.bucket_count(1) == 1);
    assert(sw.bucket_count(2) == 2);
    assert(sw.bucket_count(3) == 0);

    sw.reset_stats();
    assert(sw.dispatch_count() == 0);
    assert(sw.bucket_count(0) == 0);

    std::cout << "U17_CPP20_HARNESS_OK\n";
    return 0;
}
""",
        encoding="utf-8",
    )

    compile_proc = subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{RUNTIME_DIR}",
            str(harness_cpp),
            "-o",
            str(harness_bin),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compile_proc.returncode == 0, (
        f"C++20 harness compilation failed:\nSTDOUT:\n{compile_proc.stdout}\nSTDERR:\n{compile_proc.stderr}"
    )

    run_proc = subprocess.run(
        [str(harness_bin)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_proc.returncode == 0, (
        f"C++20 harness failed:\nSTDOUT:\n{run_proc.stdout}\nSTDERR:\n{run_proc.stderr}"
    )
    assert "U17_CPP20_HARNESS_OK" in run_proc.stdout


def test_ops_spec_polygraph_update_plan_cpu() -> None:
    """polygraph_update_plan updates all 8 int32 slots in-place without reallocating."""
    plan = torch.zeros((POLYGRAPH_PLAN_SIZE,), dtype=torch.int32)
    orig_ptr = plan.data_ptr()

    out = polygraph_update_plan(
        plan,
        active_batch=2,
        max_batch=8,
        active_tokens=5,
        max_tokens=16,
        active_tiles=3,
        max_tiles=8,
        start_pos=64,
        seq_len=69,
    )
    assert out is plan
    assert plan.data_ptr() == orig_ptr
    assert int(plan[POLYGRAPH_SLOT_ACTIVE_BATCH].item()) == 2
    assert int(plan[POLYGRAPH_SLOT_MAX_BATCH].item()) == 8
    assert int(plan[POLYGRAPH_SLOT_ACTIVE_TOKENS].item()) == 5
    assert int(plan[POLYGRAPH_SLOT_MAX_TOKENS].item()) == 16
    assert int(plan[POLYGRAPH_SLOT_ACTIVE_TILES].item()) == 3
    assert int(plan[POLYGRAPH_SLOT_MAX_TILES].item()) == 8
    assert int(plan[POLYGRAPH_SLOT_START_POS].item()) == 64
    assert int(plan[POLYGRAPH_SLOT_SEQ_LEN].item()) == 69

    with pytest.raises(ValueError, match="int32"):
        polygraph_update_plan(torch.zeros((8,), dtype=torch.int64))
    with pytest.raises(ValueError, match="at least 8"):
        polygraph_update_plan(torch.zeros((4,), dtype=torch.int32))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.int32, torch.int64, torch.uint8])
def test_ops_spec_polygraph_tile_guard_copy_cpu(dtype: torch.dtype) -> None:
    """polygraph_tile_guard_copy copies [0..active_tiles) and leaves inactive tiles untouched."""
    max_tiles = 8
    tile_width = 12
    src = torch.arange(max_tiles * tile_width, dtype=torch.int64).reshape(max_tiles, tile_width).to(dtype=dtype)
    sentinel = 77 if dtype != torch.uint8 else 77
    dst = torch.full_like(src, sentinel)
    plan = torch.zeros((POLYGRAPH_PLAN_SIZE,), dtype=torch.int32)

    polygraph_update_plan(plan, active_tiles=3, max_tiles=max_tiles)
    out = polygraph_tile_guard_copy(src, dst, plan)
    assert out is dst
    assert torch.equal(dst[:3], src[:3])
    assert torch.equal(dst[3:], torch.full_like(dst[3:], sentinel))

    # active_tiles == 0 leaves dst completely unchanged.
    dst_zero = torch.full_like(src, sentinel)
    polygraph_update_plan(plan, active_tiles=0, max_tiles=max_tiles)
    polygraph_tile_guard_copy(src, dst_zero, plan)
    assert torch.equal(dst_zero, torch.full_like(src, sentinel))

    # active_tiles > max_tiles clamps safely to max_tiles.
    dst_over = torch.full_like(src, sentinel)
    polygraph_update_plan(plan, active_tiles=99, max_tiles=max_tiles)
    polygraph_tile_guard_copy(src, dst_over, plan)
    assert torch.equal(dst_over, src)


def test_ops_spec_damoe_select_switch_bucket_cpu_parity() -> None:
    """damoe_select_switch_bucket matches C++ PolyGraphPlanBuffer bucket boundaries."""
    active = torch.tensor([-4, 0, 1, 16, 17, 32, 33, 64, 80], dtype=torch.int32)
    expected = torch.tensor([0, 0, 0, 0, 1, 1, 2, 2, 2], dtype=torch.int32)

    out = damoe_select_switch_bucket(active, total_experts=64)
    assert out.dtype == torch.int32
    assert torch.equal(out, expected)

    # Preallocated output buffer is written in-place.
    prealloc = torch.full_like(active, -1)
    ret = damoe_select_switch_bucket(active, total_experts=64, out_bucket=prealloc)
    assert ret is prealloc
    assert torch.equal(prealloc, expected)

    # Scalar int input works cleanly.
    assert int(damoe_select_switch_bucket(8, total_experts=64).item()) == 0
    assert int(damoe_select_switch_bucket(24, total_experts=64).item()) == 1
    assert int(damoe_select_switch_bucket(48, total_experts=64).item()) == 2

    # Edge cases: total_experts <= 0 and empty tensor.
    assert torch.equal(
        damoe_select_switch_bucket(active, total_experts=0),
        torch.zeros_like(active),
    )
    empty = torch.empty((0,), dtype=torch.int32)
    assert damoe_select_switch_bucket(empty, total_experts=64).numel() == 0


def test_source_balanced_delimiters_and_cuda128_guards() -> None:
    """Verify balanced delimiters and strict CUDART_VERSION >= 12080 guards across U17 sources."""
    for path in (WAVE1_HPP, SPEC_GPU_CUH, SPEC_GPU_CU):
        _check_balanced_delimiters(path)

    assert _find_unguarded_cuda128_lines(WAVE1_HPP) == []
    assert _find_unguarded_cuda128_lines(SPEC_GPU_CU) == []

    hpp_text = WAVE1_HPP.read_text(encoding="utf-8")
    assert "CUDART_VERSION >= 12080" in hpp_text
    assert "cudaGraphConditionalHandleCreate" in hpp_text
    assert "cudaGraphNodeTypeConditional" in hpp_text
    assert "cudaGraphCondTypeSwitch" in hpp_text
    assert "PolyGraphPlanBuffer" in hpp_text
    assert "DaMoeConditionalSwitchRunner" in hpp_text

    cu_text = SPEC_GPU_CU.read_text(encoding="utf-8")
    assert "CUDART_VERSION >= 12080" in cu_text
    assert "damoe_set_conditional_switch_kernel" in cu_text
    assert "cudaGraphSetConditional" in cu_text
    assert "polygraph_update_plan_kernel" in cu_text
    assert "polygraph_tile_guard_copy_kernel" in cu_text
    assert "plan_buf[4]" in cu_text
    assert "mate_cuda_polygraph_update_plan" in cu_text
    assert "mate_cuda_polygraph_tile_guard_copy" in cu_text
    assert "mate_cuda_damoe_select_switch_bucket" in cu_text


def test_u17_files_plain_ascii_hygiene() -> None:
    """Verify plain ASCII and zero em dashes across all U17 core and integration files."""
    cuda_ext_init = REPO_ROOT / "mate" / "cuda_ext" / "__init__.py"
    fast_decode_py = REPO_ROOT / "mate" / "fast_decode.py"
    for path in (
        WAVE1_HPP,
        SPEC_GPU_CUH,
        SPEC_GPU_CU,
        OPS_SPEC_PY,
        cuda_ext_init,
        fast_decode_py,
        Path(__file__),
    ):
        raw = path.read_bytes()
        non_ascii = [(i, b) for i, b in enumerate(raw) if b >= 0x80]
        assert not non_ascii, f"{path} contains non-ASCII bytes: {non_ascii[:5]}"


def test_cuda_ext_reexports_u04_u06_u17_ops() -> None:
    """Verify mate.cuda_ext cleanly re-exports all U04, U06, and U17 ops."""
    import mate.cuda_ext as cuda_ext
    from mate.cuda_ext import _ops_inkling, _ops_kv, _ops_spec

    # U04 Gemma-4 compact FP8 KV ops
    assert cuda_ext.gemma4_compact_fp8_pack is _ops_kv.gemma4_compact_fp8_pack
    assert cuda_ext.gemma4_compact_fp8_decode_attn is _ops_kv.gemma4_compact_fp8_decode_attn

    # U06 Inkling L2 persistence ops
    assert cuda_ext.inkling_set_l2_persistence is _ops_inkling.inkling_set_l2_persistence
    assert cuda_ext.inkling_reset_l2_persistence is _ops_inkling.inkling_reset_l2_persistence
    assert cuda_ext.inkling_set_l2_persistence(torch.zeros(4), hit_ratio=1.0) is False
    assert cuda_ext.inkling_reset_l2_persistence() is False

    # U17 PolyGraph / DA-MoE ops
    assert cuda_ext.polygraph_update_plan is _ops_spec.polygraph_update_plan
    assert cuda_ext.polygraph_tile_guard_copy is _ops_spec.polygraph_tile_guard_copy
    assert cuda_ext.damoe_select_switch_bucket is _ops_spec.damoe_select_switch_bucket
    assert cuda_ext.has_polygraph_ops is _ops_spec.has_polygraph_ops
    assert cuda_ext.POLYGRAPH_PLAN_SIZE == 8
    assert isinstance(cuda_ext.has_polygraph_ops(), bool)

    plan = torch.zeros((cuda_ext.POLYGRAPH_PLAN_SIZE,), dtype=torch.int32)
    cuda_ext.polygraph_update_plan(plan, active_tokens=3, max_tokens=8, active_tiles=3, max_tiles=8)
    assert int(plan[cuda_ext.POLYGRAPH_SLOT_ACTIVE_TOKENS].item()) == 3
    assert int(cuda_ext.damoe_select_switch_bucket(16, total_experts=64).item()) == 0


class _TinyRMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        inv = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (x_f * inv).to(x.dtype) * self.weight


class _TinyRotary(torch.nn.Module):
    def __init__(self, head_dim: int) -> None:
        super().__init__()
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids.float().unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


class _TinyDecoderLayer(torch.nn.Module):
    def __init__(
        self, hidden_size: int, inter_size: int, num_heads: int, num_kv_heads: int, head_dim: int
    ) -> None:
        super().__init__()
        self.input_layernorm = _TinyRMSNorm(hidden_size)
        self.post_attention_layernorm = _TinyRMSNorm(hidden_size)

        attn = torch.nn.Module()
        attn.num_heads = num_heads
        attn.num_key_value_heads = num_kv_heads
        attn.head_dim = head_dim
        attn.scaling = head_dim**-0.5
        attn.q_proj = torch.nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        attn.k_proj = torch.nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        attn.v_proj = torch.nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        attn.o_proj = torch.nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.self_attn = attn

        mlp = torch.nn.Module()
        mlp.gate_proj = torch.nn.Linear(hidden_size, inter_size, bias=False)
        mlp.up_proj = torch.nn.Linear(hidden_size, inter_size, bias=False)
        mlp.down_proj = torch.nn.Linear(inter_size, hidden_size, bias=False)
        mlp.act_fn = torch.nn.SiLU()
        self.mlp = mlp


def _build_tiny_causal_lm(
    *,
    vocab_size: int = 48,
    hidden_size: int = 32,
    inter_size: int = 64,
    num_layers: int = 2,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 8,
) -> torch.nn.Module:
    from types import SimpleNamespace

    model = torch.nn.Module()
    model.config = SimpleNamespace(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
    )
    backbone = torch.nn.Module()
    backbone.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)
    backbone.layers = torch.nn.ModuleList(
        [
            _TinyDecoderLayer(hidden_size, inter_size, num_heads, num_kv_heads, head_dim)
            for _ in range(num_layers)
        ]
    )
    backbone.norm = _TinyRMSNorm(hidden_size)
    backbone.rotary_emb = _TinyRotary(head_dim)
    model.model = backbone
    model.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)
    return model


def test_fast_decode_runner_polygraph_verify_tokens_cpu_parity() -> None:
    """FastDecodeRunner(use_polygraph=True) matches eager verify_tokens across m_eff=1..8 and tracks stats."""
    from mate.fast_decode import FastDecodeRunner

    torch.manual_seed(123)
    model = _build_tiny_causal_lm()

    with pytest.raises(ValueError, match="polygraph_max_m"):
        FastDecodeRunner(
            model,
            max_seq_len=64,
            kv_mode="fp16",
            use_cuda_graph=False,
            fuse_projections=False,
            use_polygraph=True,
            polygraph_max_m=0,
        )

    runner_default = FastDecodeRunner(
        model,
        max_seq_len=64,
        kv_mode="fp16",
        use_cuda_graph=False,
        fuse_projections=False,
    )
    runner_poly = FastDecodeRunner(
        model,
        max_seq_len=64,
        kv_mode="fp16",
        use_cuda_graph=False,
        fuse_projections=False,
        use_polygraph=True,
        polygraph_max_m=8,
    )

    assert runner_default.use_polygraph is False
    assert runner_default.polygraph_stats()["enabled"] is False
    assert runner_poly.use_polygraph is True
    assert runner_poly._polygraph_plan_buf.shape == (POLYGRAPH_PLAN_SIZE,)
    assert runner_poly._polygraph_plan_buf.dtype == torch.int32
    assert runner_poly._polygraph_static_ids is not None
    assert runner_poly._polygraph_static_ids.shape == (1, 8)

    prompt = torch.tensor([[1, 5, 9, 13]], dtype=torch.long)
    prefill_default = runner_default.prefill(prompt)
    prefill_poly = runner_poly.prefill(prompt)
    torch.testing.assert_close(prefill_poly, prefill_default, atol=0.0, rtol=0.0)

    expected_gen = 0
    for m_eff in (1, 2, 3, 4, 5, 6, 7, 8, 9):
        start_pos = 4
        runner_default.crop(start_pos)
        runner_poly.crop(start_pos)
        verify_ids = torch.tensor(
            [[(3 * j + m_eff) % 48 for j in range(m_eff)]],
            dtype=torch.long,
        )

        logits_default = runner_default.verify_tokens(verify_ids, start_pos=start_pos)
        runner_default.crop(start_pos)
        logits_eager = runner_default._forward_range(verify_ids, start_pos=start_pos, last_only=False)
        logits_poly = runner_poly.verify_tokens(verify_ids, start_pos=start_pos)

        assert logits_poly.shape == (1, m_eff, 48)
        torch.testing.assert_close(logits_poly, logits_default, atol=0.0, rtol=0.0)
        torch.testing.assert_close(logits_poly, logits_eager, atol=0.0, rtol=0.0)

        expected_gen += 1
        stats = runner_poly.polygraph_stats()
        assert stats["enabled"] is True
        assert stats["max_m"] == 8
        assert stats["capture_count"] == 0
        assert stats["replay_count"] == 0
        assert stats["plan_generation"] == expected_gen
        assert stats["last_plan"] == {
            "active_batch": 1,
            "max_batch": 1,
            "active_tokens": m_eff,
            "max_tokens": 8,
            "active_tiles": m_eff,
            "max_tiles": 8,
            "start_pos": start_pos,
            "seq_len": start_pos + m_eff,
        }
        assert stats["plan_buf"] == [1, 1, m_eff, 8, m_eff, 8, start_pos, start_pos + m_eff]

    assert runner_default.polygraph_stats()["plan_generation"] == 0

    # Verify set_tap_layers invalidates _polygraph_verify_graph.
    runner_poly._polygraph_verify_graph = object()
    assert runner_poly.polygraph_stats()["graph_captured"] is True
    runner_poly.set_tap_layers([0])
    assert runner_poly._polygraph_verify_graph is None
    assert runner_poly.polygraph_stats()["graph_captured"] is False

