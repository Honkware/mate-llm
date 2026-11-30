"""Sprint 4 M3 (U27) tests: bare-metal C++20 mate-serve Mojo CPU libmate.so,
optional pure-CUDA bridge, and full scheduler parity."""

from __future__ import annotations

import json
import struct
import subprocess
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = REPO_ROOT / "mate" / "csrc" / "runtime"
LIBMATE_SO = REPO_ROOT / "mate" / "libmate.so"


def _compile_and_run_cpp(
    tmp_path: Path,
    name: str,
    source: str,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    src_path = tmp_path / f"{name}.cpp"
    bin_path = tmp_path / name
    src_path.write_text(source, encoding="utf-8")
    compile_res = subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pthread",
            f"-I{RUNTIME_DIR}",
            str(src_path),
            "-o",
            str(bin_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compile_res.returncode == 0, (
        f"Compilation failed:\nstdout:\n{compile_res.stdout}\nstderr:\n{compile_res.stderr}"
    )
    assert compile_res.stderr == "", f"Unexpected compiler warnings:\n{compile_res.stderr}"

    run_res = subprocess.run(
        [str(bin_path)],
        capture_output=True,
        text=True,
        cwd=str(cwd) if cwd is not None else None,
        check=False,
    )
    assert run_res.returncode == 0, (
        f"Test binary failed (rc={run_res.returncode}):\n"
        f"stdout:\n{run_res.stdout}\nstderr:\n{run_res.stderr}"
    )
    return run_res


def _write_tiny_model_dir(model_dir: Path) -> None:
    """Create a minimal aligned safetensors DenseGqa model directory for Wave1Backend."""
    model_dir.mkdir(parents=True, exist_ok=True)
    hidden = 16
    inter = 32
    vocab = 32
    n_heads = 2
    n_kv_heads = 2
    head_dim = 8
    n_layers = 1

    cfg = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    gen = torch.Generator().manual_seed(42)
    tensors = {
        "model.embed_tokens.weight": torch.randn(vocab, hidden, generator=gen, dtype=torch.float32) * 0.25,
        "model.layers.0.input_layernorm.weight": torch.ones(hidden, dtype=torch.float32),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(hidden, hidden, generator=gen, dtype=torch.float32) * 0.15,
        "model.layers.0.self_attn.k_proj.weight": torch.randn(hidden, hidden, generator=gen, dtype=torch.float32) * 0.15,
        "model.layers.0.self_attn.v_proj.weight": torch.randn(hidden, hidden, generator=gen, dtype=torch.float32) * 0.15,
        "model.layers.0.self_attn.o_proj.weight": torch.randn(hidden, hidden, generator=gen, dtype=torch.float32) * 0.15,
        "model.layers.0.post_attention_layernorm.weight": torch.ones(hidden, dtype=torch.float32),
        "model.layers.0.mlp.gate_proj.weight": torch.randn(inter, hidden, generator=gen, dtype=torch.float32) * 0.15,
        "model.layers.0.mlp.up_proj.weight": torch.randn(inter, hidden, generator=gen, dtype=torch.float32) * 0.15,
        "model.layers.0.mlp.down_proj.weight": torch.randn(hidden, inter, generator=gen, dtype=torch.float32) * 0.15,
        "model.norm.weight": torch.ones(hidden, dtype=torch.float32),
        "lm_head.weight": torch.randn(vocab, hidden, generator=gen, dtype=torch.float32) * 0.25,
    }

    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    blobs: list[bytes] = []
    offset = 0
    for name, tensor in tensors.items():
        t = tensor.detach().contiguous().cpu()
        raw = t.view(torch.uint8).numpy().tobytes()
        pad = (-offset) % 64
        if pad:
            blobs.append(b"\x00" * pad)
            offset += pad
        start = offset
        end = start + len(raw)
        header[name] = {
            "dtype": "F32",
            "shape": list(t.shape),
            "data_offsets": [start, end],
        }
        blobs.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hdr_pad = (-(8 + len(header_bytes))) % 64
    if hdr_pad:
        header_bytes += b" " * hdr_pad

    out_path = model_dir / "model.safetensors"
    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for blob in blobs:
            f.write(blob)


def test_cmake_release_cpu_build_zero_warnings(tmp_path: Path) -> None:
    build_dir = tmp_path / "build_release"
    cfg_res = subprocess.run(
        [
            "cmake",
            "-S",
            str(RUNTIME_DIR),
            "-B",
            str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DMATE_WERROR=ON",
            "-DMATE_ENABLE_CUDA=OFF",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cfg_res.returncode == 0, f"cmake configure failed:\n{cfg_res.stdout}\n{cfg_res.stderr}"

    bld_res = subprocess.run(
        ["cmake", "--build", str(build_dir), "--parallel"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bld_res.returncode == 0, f"cmake build failed:\n{bld_res.stdout}\n{bld_res.stderr}"
    assert "warning:" not in bld_res.stderr.lower(), f"Unexpected warnings:\n{bld_res.stderr}"
    assert (build_dir / "mate-serve").is_file()
    assert (build_dir / "libmate_runtime.so").is_file()


def test_cmake_cuda_option_source_verification() -> None:
    cmake_text = (RUNTIME_DIR / "CMakeLists.txt").read_text(encoding="utf-8")
    cu_text = (RUNTIME_DIR / "cuda_runtime_kernels.cu").read_text(encoding="utf-8")

    assert "option(MATE_ENABLE_CUDA" in cmake_text
    assert "option(MATE_WERROR" in cmake_text
    assert "MATE_MOJO_LIB_PATH" in cmake_text
    assert "MATE_CUDA_ARCH" in cmake_text
    assert "${CMAKE_DL_LIBS}" in cmake_text
    assert "find_package(CUDAToolkit REQUIRED)" in cmake_text
    assert "mate_runtime_cuda" in cmake_text
    assert "MATE_HAS_CUDA=1" in cmake_text

    # Zero PyTorch / Python dependencies across the bare-metal runtime directory.
    for path in RUNTIME_DIR.iterdir():
        if path.is_file() and path.suffix in {".hpp", ".h", ".cpp", ".cu"}:
            txt = path.read_text(encoding="utf-8")
            assert "<torch/extension.h>" not in txt, f"Found torch include in {path.name}"
            assert "<Python.h>" not in txt, f"Found Python.h include in {path.name}"

    for sym in (
        "mate_cuda_rt_device_available",
        "mate_cuda_rt_rmsnorm_f32",
        "mate_cuda_rt_swiglu_f32",
        "mate_cuda_rt_rope_f32",
        "mate_cuda_rt_linear_f32",
        "mate_cuda_rt_argmax_f32",
    ):
        assert sym in cu_text

    # Balanced braces and parentheses in cuda_runtime_kernels.cu.
    assert cu_text.count("{") == cu_text.count("}")
    assert cu_text.count("(") == cu_text.count(")")
    assert "float best_val = -INFINITY;" in cu_text
    assert "int32_t best_idx = INT32_MAX;" in cu_text


def test_mojo_libmate_dlopen_fwht_and_cptc_gemv_parity(tmp_path: Path) -> None:
    if not LIBMATE_SO.is_file():
        pytest.skip("mate/libmate.so not present on disk")

    source = f"""
#include "wave1_runners.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace mate::runtime;

int main() {{
    MojoCpuLibrary lib;
    assert(lib.load("{LIBMATE_SO.as_posix()}"));
    assert(lib.is_loaded());
    assert(lib.has_fwht());
    assert(lib.has_rmsnorm());
    assert(lib.has_rope());
    assert(lib.has_swiglu());
    assert(lib.has_argmax());
    assert(lib.has_cptc_tqir_gemv());

    // 1. FWHT involution: FWHT(FWHT(x)) == x.
    constexpr int64_t kDim = 64;
    std::vector<float> orig(kDim);
    for (int64_t i = 0; i < kDim; ++i) {{
        orig[static_cast<size_t>(i)] = std::sin(static_cast<float>(i + 1) * 0.37f);
    }}
    std::vector<float> buf = orig;
    assert(lib.fwht_rows(buf.data(), 1, kDim, kDim));
    assert(lib.fwht_rows(buf.data(), 1, kDim, kDim));
    for (int64_t i = 0; i < kDim; ++i) {{
        assert(std::fabs(buf[static_cast<size_t>(i)] - orig[static_cast<size_t>(i)]) < 1e-4f);
    }}
    assert(lib.fwht_calls() == 2);

    // 2. RMSNorm parity against scalar reference.
    std::vector<float> w(kDim, 1.25f);
    std::vector<float> y_mojo(kDim, 0.0f);
    std::vector<float> y_ref(kDim, 0.0f);
    assert(lib.rmsnorm_f32(orig.data(), w.data(), y_mojo.data(), 1, kDim, 1e-6f, 0.0f));
    double sum_sq = 0.0;
    for (float v : orig) sum_sq += static_cast<double>(v) * static_cast<double>(v);
    const float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(kDim) + 1e-6));
    for (int64_t i = 0; i < kDim; ++i) {{
        y_ref[static_cast<size_t>(i)] = orig[static_cast<size_t>(i)] * inv_rms * w[static_cast<size_t>(i)];
        assert(std::fabs(y_mojo[static_cast<size_t>(i)] - y_ref[static_cast<size_t>(i)]) < 1e-5f);
    }}
    assert(lib.rmsnorm_calls() == 1);

    // 3. RoPE parity against detail::apply_rope_inplace.
    std::vector<float> q_mojo(32);
    for (size_t i = 0; i < q_mojo.size(); ++i) {{
        q_mojo[i] = std::cos(static_cast<float>(i + 1) * 0.21f);
    }}
    std::vector<float> q_ref = q_mojo;
    const int32_t pos_arr[1] = {{7}};
    assert(lib.rope_apply(q_mojo.data(), pos_arr, 1, 1, 2, 16, 10000.0f, 0));
    detail::apply_rope_inplace(q_ref.data(), 2, 16, 7, 10000.0f);
    for (size_t i = 0; i < q_mojo.size(); ++i) {{
        assert(std::fabs(q_mojo[i] - q_ref[i]) < 1e-5f);
    }}
    assert(lib.rope_calls() == 1);

    // 4. SwiGLU parity against scalar SiLU * up.
    std::vector<float> gate(kDim), up(kDim), sw_mojo(kDim, 0.0f);
    for (int64_t i = 0; i < kDim; ++i) {{
        gate[static_cast<size_t>(i)] = static_cast<float>(i - 32) * 0.1f;
        up[static_cast<size_t>(i)] = std::cos(static_cast<float>(i) * 0.3f);
    }}
    assert(lib.swiglu_fwd(gate.data(), up.data(), sw_mojo.data(), kDim));
    for (int64_t i = 0; i < kDim; ++i) {{
        const float g = gate[static_cast<size_t>(i)];
        const float ref = (g / (1.0f + std::exp(-g))) * up[static_cast<size_t>(i)];
        assert(std::fabs(sw_mojo[static_cast<size_t>(i)] - ref) < 1e-5f);
    }}
    assert(lib.swiglu_calls() == 1);

    // 5. Argmax parity.
    std::vector<float> logits(128, -1.0f);
    logits[73] = 4.25f;
    int64_t best = -1;
    assert(lib.argmax_f32(logits.data(), 128, best));
    assert(best == 73);
    assert(lib.argmax_calls() == 1);

    // 6. CPTC-TQIR SIMD GEMV dispatch on a small synthetic 2-bit tile.
    constexpr int64_t kBatchM = 1;
    constexpr int64_t kOutN = 2;
    constexpr int64_t kInK = 16;
    constexpr int64_t kBits = 2;
    constexpr int64_t kDepth = 4;
    std::vector<int8_t> x_i8(kBatchM * kInK, 10);
    std::vector<float> x_scales(kBatchM, 0.1f);
    // 2 bits * 16 weights = 32 bits = 4 bytes per tile per row.
    std::vector<uint8_t> packed_w(kOutN * 4, 0x55u);
    std::vector<float> tile_scales(kOutN, 0.5f);
    std::vector<int8_t> lut_i8(1 << kDepth, 8);
    std::vector<float> y_out(kBatchM * kOutN, 0.0f);
    assert(lib.cptc_tqir_gemv_simd(
        x_i8.data(), x_scales.data(), packed_w.data(), tile_scales.data(),
        lut_i8.data(), 0.25f, y_out.data(),
        kBatchM, kOutN, kInK, kBits, kDepth, 3, 5, 16
    ));
    assert(lib.cptc_gemv_calls() == 1);
    for (float v : y_out) {{
        assert(std::isfinite(v));
        assert(std::fabs(v) > 1e-6f);
    }}

    std::cout << "OK\\n";
    return 0;
}}
"""
    res = _compile_and_run_cpp(tmp_path, "test_mojo_dlopen", source)
    assert "OK" in res.stdout


def test_wave1_backend_mojo_cpu_dispatch_and_fallback(tmp_path: Path) -> None:
    if not LIBMATE_SO.is_file():
        pytest.skip("mate/libmate.so not present on disk")

    model_dir = tmp_path / "tiny_model"
    _write_tiny_model_dir(model_dir)

    source = f"""
#include "wave1_runners.hpp"

#include <cassert>
#include <iostream>
#include <vector>

using namespace mate::runtime;

int main() {{
    Wave1BackendOptions mojo_opts;
    mojo_opts.model_dir = "{model_dir.as_posix()}";
    mojo_opts.mojo_lib_path = "{LIBMATE_SO.as_posix()}";
    mojo_opts.enable_mojo_cpu = true;
    mojo_opts.enable_cuda = false;
    Wave1Backend mojo_backend(mojo_opts);
    assert(mojo_backend.active_backend() == ExecutionBackendKind::MojoCpu);
    assert(!mojo_backend.cuda_dispatcher().is_available());

    Wave1BackendOptions scalar_opts;
    scalar_opts.model_dir = "{model_dir.as_posix()}";
    scalar_opts.enable_mojo_cpu = false;
    scalar_opts.enable_cuda = false;
    Wave1Backend scalar_backend(scalar_opts);
    assert(scalar_backend.active_backend() == ExecutionBackendKind::ScalarCpu);

    auto run_greedy = [](Wave1Backend& be) {{
        BatchScheduler sched(SchedulerConfig{{}});
        RequestState req;
        req.prompt_tokens = {{1, 4, 5, 6, 7}};
        req.max_tokens = 4;
        req.temperature = 0.0f;
        const uint64_t id = sched.enqueue(req);
        for (int step = 0; step < 8; ++step) {{
            if (sched.step_once(be) == 0) break;
        }}
        RequestState done;
        assert(sched.get_request(id, done));
        assert(done.status == RequestStatus::Finished);
        return done.generated_tokens;
    }};

    const auto mojo_toks = run_greedy(mojo_backend);
    const auto scalar_toks = run_greedy(scalar_backend);
    assert(!mojo_toks.empty());
    assert(mojo_toks == scalar_toks);

    assert(mojo_backend.mojo_lib().rmsnorm_calls() > 0);
    assert(mojo_backend.mojo_lib().rope_calls() > 0);
    assert(mojo_backend.mojo_lib().swiglu_calls() > 0);
    assert(mojo_backend.mojo_lib().argmax_calls() > 0);
    assert(scalar_backend.mojo_lib().rmsnorm_calls() == 0);

    // Verify chunked prefill matches single-step prefill tokens on Wave1Backend.
    SchedulerConfig ccfg;
    ccfg.prefill_chunk_size = 2;
    ccfg.max_tokens_per_step = 4;
    BatchScheduler csched(ccfg);
    RequestState creq;
    creq.prompt_tokens = {{1, 4, 5, 6, 7}};
    creq.max_tokens = 4;
    creq.temperature = 0.0f;
    const uint64_t cid = csched.enqueue(creq);
    for (int step = 0; step < 12; ++step) {{
        if (csched.step_once(mojo_backend) == 0) break;
    }}
    RequestState cdone;
    assert(csched.get_request(cid, cdone));
    assert(cdone.status == RequestStatus::Finished);
    assert(cdone.generated_tokens == scalar_toks);
    assert(csched.chunked_prefill_steps() == 3);

    std::cout << "OK\\n";
    return 0;
}}
"""
    res = _compile_and_run_cpp(tmp_path, "test_wave1_mojo_parity", source)
    assert "OK" in res.stdout


def test_scheduler_radix_prefix_cache_rr_evict_lru_and_frontier(tmp_path: Path) -> None:
    source = """
#include "scheduler.hpp"

#include <cassert>
#include <iostream>
#include <vector>

using namespace mate::runtime;

int main() {
    const uint64_t prov_a = fnv1a_provenance_hash("model-a", "base", "fp8");
    const uint64_t prov_b = fnv1a_provenance_hash("model-b", "base", "fp8");
    assert(prov_a != prov_b);

    // 1. Provenance isolation, exact/partial matching, and pin protection.
    RadixPrefixCache cache(4, 4, EvictionPolicy::RrEvict);
    const std::vector<int32_t> p1 = {1, 2, 3, 4, 5, 6, 7, 8};
    const uint64_t leaf1 = cache.insert_prefix(p1, prov_a, "sess-1");
    assert(leaf1 != 0);
    assert(cache.stats().used_pages == 2);

    const PrefixMatch miss_b = cache.match_prefix(p1, prov_b, false);
    assert(miss_b.matched_tokens == 0);

    const PrefixMatch hit_a = cache.match_prefix(p1, prov_a, true);
    assert(hit_a.matched_tokens == 8);
    assert(hit_a.matched_pages == 2);
    assert(hit_a.leaf_node_id == leaf1);

    // Pinned chain cannot be evicted.
    assert(cache.evict(2) == 0);
    assert(cache.stats().used_pages == 2);
    cache.unpin_chain(leaf1);

    // 2. RrEvict round-robins across sessions and evicts deepest tail leaf first.
    const std::vector<int32_t> p2 = {10, 11, 12, 13, 14, 15, 16, 17};
    cache.insert_prefix(p2, prov_a, "sess-2");
    assert(cache.stats().used_pages == 4);

    // Evicting 2 pages removes 1 tail leaf from sess-1 and 1 tail leaf from sess-2,
    // preserving the first chunk (4 tokens) of both sessions.
    assert(cache.evict(2) == 2);
    assert(cache.stats().used_pages == 2);
    const PrefixMatch m1 = cache.match_prefix(p1, prov_a, false);
    const PrefixMatch m2 = cache.match_prefix(p2, prov_a, false);
    assert(m1.matched_tokens == 4);
    assert(m2.matched_tokens == 4);

    // 3. LRU eviction removes oldest accessed leaf first.
    RadixPrefixCache lru_cache(2, 4, EvictionPolicy::Lru);
    const std::vector<int32_t> a_toks = {1, 2, 3, 4};
    const std::vector<int32_t> b_toks = {5, 6, 7, 8};
    const std::vector<int32_t> c_toks = {9, 10, 11, 12};
    lru_cache.insert_prefix(a_toks, prov_a, "s1");
    lru_cache.insert_prefix(b_toks, prov_a, "s2");
    // Touch a_toks so b_toks becomes oldest.
    assert(lru_cache.match_prefix(a_toks, prov_a, false).matched_tokens == 4);
    lru_cache.insert_prefix(c_toks, prov_a, "s3");
    assert(lru_cache.match_prefix(a_toks, prov_a, false).matched_tokens == 4);
    assert(lru_cache.match_prefix(b_toks, prov_a, false).matched_tokens == 0);
    assert(lru_cache.match_prefix(c_toks, prov_a, false).matched_tokens == 4);

    // 4. FrontierReplay SSM checkpoint lookup.
    RadixPrefixCache fr_cache(8, 4, EvictionPolicy::RrEvict);
    const std::vector<int32_t> long_p = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const uint64_t mid_node = fr_cache.insert_prefix({1, 2, 3, 4, 5, 6, 7, 8}, prov_a, "s1");
    assert(fr_cache.attach_ssm_checkpoint(mid_node, 777));
    fr_cache.insert_prefix(long_p, prov_a, "s1");

    const PrefixMatch fm = fr_cache.match_prefix_frontier(long_p, prov_a, false);
    assert(fm.matched_tokens == 12);
    assert(fm.has_ssm_checkpoint);
    assert(fm.frontier_matched_tokens == 8);
    assert(fm.replay_tokens == 4);
    assert(fr_cache.stats().frontier_hits == 1);
    assert(fr_cache.stats().frontier_replay_tokens == 4);

    std::cout << "OK\\n";
    return 0;
}
"""
    res = _compile_and_run_cpp(tmp_path, "test_radix_cache", source)
    assert "OK" in res.stdout


def test_scheduler_chunked_prefill_and_decode_interleaving(tmp_path: Path) -> None:
    source = """
#include "scheduler.hpp"

#include <cassert>
#include <iostream>
#include <vector>

using namespace mate::runtime;

int main() {
    SchedulerConfig cfg;
    cfg.max_batch_size = 4;
    cfg.max_kv_pages = 64;
    cfg.page_size = 16;
    cfg.prefill_chunk_size = 4;
    cfg.max_tokens_per_step = 6;
    cfg.enable_prefix_cache = true;
    cfg.prefix_chunk_size = 4;
    cfg.prefix_eviction_policy = EvictionPolicy::RrEvict;

    BatchScheduler sched(cfg);
    DeterministicMockBackend backend("mock");
    const uint64_t prov = fnv1a_provenance_hash("mock");

    // First request: short prompt, stays in Decode while second request runs chunked prefill.
    RequestState r1;
    r1.prompt_tokens = {1, 2, 3, 4};
    r1.max_tokens = 5;
    r1.provenance_hash = prov;
    r1.session_id = "s1";
    const uint64_t id1 = sched.enqueue(r1);
    assert(sched.step_once(backend) == 1);  // r1 completes prefill -> Decode.

    // Second request: 10-token prompt -> 3 chunked steps (4 + 4 + 2) interleaved with r1 Decode.
    RequestState r2;
    r2.prompt_tokens = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
    r2.max_tokens = 2;
    r2.provenance_hash = prov;
    r2.session_id = "s2";
    const uint64_t id2 = sched.enqueue(r2);

    int steps = 0;
    while (steps < 20) {
        if (sched.step_once(backend) == 0) break;
        ++steps;
    }

    RequestState d1, d2;
    assert(sched.get_request(id1, d1));
    assert(sched.get_request(id2, d2));
    assert(d1.status == RequestStatus::Finished);
    assert(d2.status == RequestStatus::Finished);
    assert(d2.prefill_offset == 10);
    assert(sched.mixed_prefill_decode_steps() >= 3);
    assert(sched.chunked_prefill_steps() >= 4);

    // Third request shares 8-token prefix with r2 -> hits RadixPrefixCache and skips 8 tokens.
    RequestState r3;
    r3.prompt_tokens = {10, 11, 12, 13, 14, 15, 16, 17, 99, 100};
    r3.max_tokens = 2;
    r3.provenance_hash = prov;
    r3.session_id = "s2";
    const uint64_t id3 = sched.enqueue(r3);
    while (sched.step_once(backend) > 0) {
    }
    RequestState d3;
    assert(sched.get_request(id3, d3));
    assert(d3.status == RequestStatus::Finished);
    assert(d3.prefix_cached_tokens == 8);
    assert(sched.prefix_cache().stats().hit_count >= 1);

    std::cout << "OK\\n";
    return 0;
}
"""
    res = _compile_and_run_cpp(tmp_path, "test_chunked_interleave", source)
    assert "OK" in res.stdout


def test_scheduler_speculative_verify_greedy_and_stochastic(tmp_path: Path) -> None:
    source = """
#include "scheduler.hpp"

#include <cassert>
#include <iostream>
#include <vector>

using namespace mate::runtime;

int main() {
    // 1. Greedy verify: all accepted + bonus token.
    {
        const auto r = spec_verify_greedy({10, 20, 30}, {10, 20, 30, 40});
        assert(r.all_accepted);
        assert(r.num_accepted == 3);
        assert((r.accepted_tokens == std::vector<int32_t>{10, 20, 30}));
        assert(r.bonus_or_correction_token == 40);
    }

    // 2. Greedy verify: mid-sequence mismatch emits correction token.
    {
        const auto r = spec_verify_greedy({10, 20, 30}, {10, 99, 30, 40});
        assert(!r.all_accepted);
        assert(r.num_accepted == 1);
        assert((r.accepted_tokens == std::vector<int32_t>{10}));
        assert(r.bonus_or_correction_token == 99);
    }

    // 3. Greedy verify: first-token rejection.
    {
        const auto r = spec_verify_greedy({10, 20}, {7, 20, 30});
        assert(!r.all_accepted);
        assert(r.num_accepted == 0);
        assert(r.accepted_tokens.empty());
        assert(r.bonus_or_correction_token == 7);
    }

    // 4. Stochastic verify: all accepted + bonus token from target_probs[k].
    {
        const std::vector<int32_t> draft = {1, 2};
        const std::vector<std::vector<float>> target_p = {
            {0.1f, 0.8f, 0.1f},
            {0.1f, 0.1f, 0.8f},
            {0.0f, 0.0f, 1.0f},
        };
        const std::vector<std::vector<float>> draft_p = {
            {0.1f, 0.8f, 0.1f},
            {0.1f, 0.1f, 0.8f},
        };
        const auto r = spec_verify_stochastic(draft, target_p, draft_p, {0.5f, 0.5f, 0.5f});
        assert(r.all_accepted);
        assert(r.num_accepted == 2);
        assert(r.bonus_or_correction_token == 2);
    }

    // 5. Stochastic verify: rejection at step 1 samples residual max(0, p - q).
    {
        const std::vector<int32_t> draft = {1, 0};
        // Step 0: p=0.8, q=0.8 -> alpha=1.0 -> accept with r=0.2.
        // Step 1: tok=0 has p=0.1, q=0.8 -> alpha=0.125 -> reject with r=0.9.
        // Residual at step 1: [max(0, 0.1-0.8)=0, max(0, 0.1-0.1)=0, max(0, 0.8-0.1)=0.7] -> token 2.
        const std::vector<std::vector<float>> target_p = {
            {0.1f, 0.8f, 0.1f},
            {0.1f, 0.1f, 0.8f},
            {1.0f, 0.0f, 0.0f},
        };
        const std::vector<std::vector<float>> draft_p = {
            {0.1f, 0.8f, 0.1f},
            {0.8f, 0.1f, 0.1f},
        };
        const auto r = spec_verify_stochastic(draft, target_p, draft_p, {0.2f, 0.9f, 0.5f});
        assert(!r.all_accepted);
        assert(r.num_accepted == 1);
        assert((r.accepted_tokens == std::vector<int32_t>{1}));
        assert(r.bonus_or_correction_token == 2);
    }

    std::cout << "OK\\n";
    return 0;
}
"""
    res = _compile_and_run_cpp(tmp_path, "test_spec_verify", source)
    assert "OK" in res.stdout


def test_radix_prefix_cache_over_capacity_insert_and_scheduler_no_crash(tmp_path: Path) -> None:
    source = """
#include "scheduler.hpp"

#include <cassert>
#include <iostream>
#include <vector>

using namespace mate::runtime;

int main() {
    const uint64_t prov = fnv1a_provenance_hash("model-cap", "base", "fp8");
    const std::vector<int32_t> prompt_12 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};

    // 1. Direct RadixPrefixCache(2, 4) inserting 12 tokens under RrEvict must not throw.
    {
        RadixPrefixCache cache(2, 4, EvictionPolicy::RrEvict);
        const uint64_t leaf = cache.insert_prefix(prompt_12, prov, "sess-rr");
        assert(leaf != 0);
        assert(cache.stats().used_pages == 2);
        const PrefixMatch m = cache.match_prefix(prompt_12, prov, false);
        assert(m.matched_tokens == 8);
    }

    // 2. Direct RadixPrefixCache(2, 4) inserting 12 tokens under Lru must not throw.
    {
        RadixPrefixCache cache(2, 4, EvictionPolicy::Lru);
        const uint64_t leaf = cache.insert_prefix(prompt_12, prov, "sess-lru");
        assert(leaf != 0);
        assert(cache.stats().used_pages == 2);
        const PrefixMatch m = cache.match_prefix(prompt_12, prov, false);
        assert(m.matched_tokens == 8);
    }

    // 3. Partial free capacity (2 pinned + 1 free) inserting 2 chunks must not throw.
    {
        RadixPrefixCache cache(3, 4, EvictionPolicy::RrEvict);
        const std::vector<int32_t> pinned_p = {100, 101, 102, 103, 104, 105, 106, 107};
        const uint64_t pinned_leaf = cache.insert_prefix(pinned_p, prov, "sess-pin");
        cache.pin_chain(pinned_leaf);
        const uint64_t leaf = cache.insert_prefix({200, 201, 202, 203, 204, 205, 206, 207}, prov, "sess-new");
        assert(leaf != 0);
        assert(cache.stats().used_pages == 3);
        cache.unpin_chain(pinned_leaf);
    }

    // 4. End-to-end BatchScheduler with enable_prefix_cache=true, max_kv_pages=2,
    //    prefix_chunk_size=4 on a 16-token prompt must complete cleanly without throwing.
    {
        SchedulerConfig cfg;
        cfg.enable_prefix_cache = true;
        cfg.max_kv_pages = 2;
        cfg.page_size = 32;
        cfg.prefix_chunk_size = 4;
        cfg.prefix_eviction_policy = EvictionPolicy::RrEvict;

        BatchScheduler sched(cfg);
        DeterministicMockBackend backend("mock");
        RequestState req;
        req.prompt_tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        req.max_tokens = 2;
        req.provenance_hash = prov;
        req.session_id = "sess-sched";
        const uint64_t id = sched.enqueue(req);
        for (int step = 0; step < 16; ++step) {
            if (sched.step_once(backend) == 0) break;
        }
        RequestState done;
        assert(sched.get_request(id, done));
        assert(done.status == RequestStatus::Finished);
        assert(sched.prefix_cache().stats().used_pages == 2);
    }

    std::cout << "OK\\n";
    return 0;
}
"""
    res = _compile_and_run_cpp(tmp_path, "test_radix_over_capacity", source)
    assert "OK" in res.stdout


def test_spec_verify_stochastic_zero_prob_never_accepted_at_zero_r(tmp_path: Path) -> None:
    source = """
#include "scheduler.hpp"

#include <cassert>
#include <iostream>
#include <vector>

using namespace mate::runtime;

int main() {
    // Zero-probability target token (p_target == 0.0f, alpha == 0.0f) must never
    // be accepted even when uniform_r == 0.0f.
    {
        const auto r = spec_verify_stochastic(
            {1},
            {{1.0f, 0.0f}},
            {{0.5f, 0.5f}},
            {0.0f, 0.5f}
        );
        assert(!r.all_accepted);
        assert(r.num_accepted == 0);
        assert(r.accepted_tokens.empty());
        assert(r.bonus_or_correction_token == 0);
    }

    // Alpha == 1.0f must still accept even at uniform_r == 1.0f.
    {
        const auto r = spec_verify_stochastic(
            {1},
            {{0.2f, 0.8f}, {1.0f, 0.0f}},
            {{0.2f, 0.8f}},
            {1.0f, 0.5f}
        );
        assert(r.all_accepted);
        assert(r.num_accepted == 1);
        assert((r.accepted_tokens == std::vector<int32_t>{1}));
        assert(r.bonus_or_correction_token == 0);
    }

    std::cout << "OK\\n";
    return 0;
}
"""
    res = _compile_and_run_cpp(tmp_path, "test_spec_zero_prob", source)
    assert "OK" in res.stdout


def test_mojo_explicit_missing_path_does_not_fallthrough_and_falls_back_to_scalar(tmp_path: Path) -> None:
    model_dir = tmp_path / "tiny_model"
    _write_tiny_model_dir(model_dir)

    source = f"""
#include "wave1_runners.hpp"

#include <cassert>
#include <iostream>

using namespace mate::runtime;

int main() {{
    // Even when run from repo root with mate/libmate.so present, an explicit
    // nonexistent path must fail load() rather than falling through to defaults.
    MojoCpuLibrary lib;
    assert(!lib.load("/nonexistent/does_not_exist/libmate.so"));
    assert(!lib.is_loaded());

    Wave1BackendOptions opts;
    opts.model_dir = "{model_dir.as_posix()}";
    opts.mojo_lib_path = "/nonexistent/does_not_exist/libmate.so";
    opts.enable_mojo_cpu = true;
    opts.enable_cuda = false;
    Wave1Backend backend(opts);
    assert(backend.active_backend() == ExecutionBackendKind::ScalarCpu);
    assert(!backend.mojo_lib().is_loaded());

    BatchScheduler sched(SchedulerConfig{{}});
    RequestState req;
    req.prompt_tokens = {{1, 4, 5}};
    req.max_tokens = 2;
    req.temperature = 0.0f;
    const uint64_t id = sched.enqueue(req);
    for (int step = 0; step < 8; ++step) {{
        if (sched.step_once(backend) == 0) break;
    }}
    RequestState done;
    assert(sched.get_request(id, done));
    assert(done.status == RequestStatus::Finished);
    assert(!done.generated_tokens.empty());

    std::cout << "OK\\n";
    return 0;
}}
"""
    res = _compile_and_run_cpp(
        tmp_path,
        "test_mojo_missing_explicit",
        source,
        cwd=REPO_ROOT,
    )
    assert "OK" in res.stdout

