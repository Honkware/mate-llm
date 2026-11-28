# MATE: Memory-Aligned Trellis Engine

`mate` is a Mojo- and CUDA-backed quantization, fine-tuning, and compressed-space inference library for large language models. It combines CPTC-TQIR trellis weight quantization (2 to 4 bits per weight), lossless 12-bit `NF12` and 4-bit trellis `lm_head` compression, exact knapsack dynamic mixed-precision allocation, zero-materialization Trellis-QLoRA and LoftQ training, 8D E8 lattice, dual-scaled `KVarN`, and 3-bit IsoQuant KV caching (up to 6.4x KV compression), bucketed `M=1..8` CUDA-Graph static decode, speculative decoding (suffix tree, FR-Spec, native MTP, and `DFlash 2`), hybrid CPU-GPU MoE serving, and universal checkpoint import (GGUF v2/v3, EXL3, MLX, and Hugging Face).

## Install and build

Requires Python 3.11+ and PyTorch 2.3+. On NVIDIA GPUs with `nvcc` and `ninja`, `mate` runs full quantization and CUDA-Graph decode natively via its JIT-compiled CUDA extension (`mate/csrc/`) without requiring Mojo or MAX to be installed. The Mojo 1.2+ compiler is optional on CUDA machines and is only loaded lazily when calling CPU SIMD or MAX GPU ops (`mate/_bridge.py`).

```bash
pip install -e ".[hf,dev]"
```

When using CPU Mojo kernels, `mate/libmate.so` builds automatically from `mojo/abi.mojo` on first call. To build the shared library or standalone native benchmarker manually:

```bash
mojo build --emit shared-lib -O3 -I mojo mojo/abi.mojo -o mate/libmate.so
mojo build -O3 -I mojo mojo/bench.mojo -o mojo/mate_bench
```

## Architecture

| Subsystem | Design | Core files |
|---|---|---|
| CPTC-TQIR weights and `NF12` | Adaptive 128- or 64-dim signed FWHT with shared sibling `signs_in` across QKV and Gate+Up, `FusedTrellisProjection`, optional double-Hadamard `U W V^T`, XOR-Trellis block energy ordering in LDLQ, 256-weight subspace-aligned tiles, 64-entry symmetric triangular-law Gaussian LUT (E2M5 / INT8), CPTC-IH4 DP4A integer-tiled encode/decode, SIMD Viterbi encoder with optional beam pruning, and lossless 12-bit `NF12` / 4-bit `trellis4` / probability-banded `lm_head` compression. | `mojo/cptc.mojo`, `mojo/hadamard.mojo`, `mojo/gemm.mojo`, `mate/cptc.py`, `mate/quantize.py`, `mate/double_hadamard.py`, `mate/linear.py`, `mate/fused_proj.py`, `mate/nf12.py`, `mate/exl3_codec.py` |
| Native CUDA + CUDA-Graph decode | JIT-compiled `torch.library` custom CUDA ops: `trellis_gemv_v3` (zero-PRMT CPTC-IH4 `dp4a` GEMV for `2b/3b/4b` with INT8 FWHT activations and `L=10` templates), `trellis_gemv_v2` + zero-spill swap-AB `m16n8k16` Tensor-Core `trellis_gemv_tc` for `M=2..8`, zero-spill `r4kv_decode_attn` (`STACK=0`, `G_TILE<=4`, `D=64..512`, up to 128-split Blackwell merge, sliding ring-buffer split-KV, fused partial RoPE, `v_norm`, `attn_gate`, and `o_signs` FWHT-i8), single-pass fused `conv1d+GDN` and chunked GDN prefill (`gdn_prefill_chunk`), and fused norm/activation ops, driven by `FastDecodeRunner` and `HybridFastDecodeRunner` in shared-pool CUDA Graphs. | `mate/csrc/mate_cuda_kernels.cu`, `mate/csrc/mate_gemv_v3.cu`, `mate/csrc/mate_gemv_v3.cuh`, `mate/csrc/mate_gemv_v2.cuh`, `mate/csrc/mate_r4kv.cu`, `mate/csrc/mate_gdn.cu`, `mate/csrc/mate_e8_v3.cu`, `mate/cuda_ext/`, `mate/fast_decode.py`, `mate/hybrid_decode.py` |
| Mojo 1.2 CPU SIMD decode | Pure-Mojo C-ABI whole-model CPU decode (`CpuFastDecodeRunner`): gather-free `IH4-VNNI-BiasHoist` (`vpmulld` + `vpdpbusd` on AVX-512 VNNI, `vpmaddubsw`/`vpmaddwd` + register-only `u7` LUT on AVX2) with `R8` K-interleaved and row-major pre-shifted repacking, decode-once `M=1..8` multi-token verify, persistent POSIX spin-barrier `CpuThreadPool`, static 64B-aligned `CpuDecodeArena`, fused `RMSNorm+FWHT+i16+xsum` and `SwiGLU+FWHT+i16+xsum`, multi-token 4-bit `R4KV` SIMD attention, and zero-alloc `SuffixSpeculator`. | `mojo/cptc_ih4_cpu.mojo`, `mojo/runtime.mojo`, `mojo/cpu_decode.mojo`, `mojo/abi.mojo`, `mate/_bridge.py`, `mate/cpu_runner.py` |
| Dynamic mixed precision and distillation | Scale-invariant Hessian / KL-gradient layer sensitivity, exact Multiple-Choice Knapsack DP bit allocation, probability-banded `lm_head` plans, and joint tile-scale + RMSNorm distillation. | `mate/sensitivity.py`, `mate/scale_tune.py` |
| Trellis-QLoRA and LoftQ training | Frozen 2-4 bit base weights with tile-transposed backward `dX` kernel, alternating Trellis-LoftQ low-rank initialization, trainable LoRA adapters, and fused Mojo autograd ops for RMSNorm, RoPE, SwiGLU, and chunked cross-entropy. | `mojo/gemm.mojo`, `mojo/fused_ops.mojo`, `max_ops/mate_ops.mojo`, `mate/linear.py`, `mate/loftq.py`, `mate/fused.py`, `mate/hf.py` |
| Compressed KV caches (`R4KV`, E8, `KVarN`, IsoQuant) | Rotated 4-bit/2-bit `R4KV` (`r4v4`, `r4v2`, `r2v2`, `dp4a` scores with V-skip, heterogeneous sliding+full grouped cache), 8D E8 lattice KV (`2.0` to `4.0` bits/dim, asymmetric `rate_k`/`rate_v`, `e8_decode_attn_v3`), dual-scaled log-Sinkhorn `KVarN` KV (`k4v2`, `k4v4`, `k2v2`), and 3-bit scalar IsoQuant with Hugging Face `IsoQuantHFCache`. | `mate/csrc/mate_r4kv.cu`, `mate/csrc/mate_e8_v3.cu`, `mate/e8_kv.py`, `mate/kvarn_kv.py`, `mate/static_kv.py`, `mate/fast_decode.py`, `mojo/e8_kv.mojo`, `mate/kv_cache.py`, `mojo/isoquant.mojo`, `mate/hf_cache.py` |
| Speculative decoding and serving | Zero-VRAM `SuffixSpeculator` with session memory, `FRSpecVocabHead`, `NativeMTPDrafter`, `DFlash2Drafter`, `DSparkBucketScheduler`, branchless GPU greedy/rejection verification with O(1) KV rollback, and an OpenAI-compatible HTTP server (`mate serve`). | `mate/speculative.py`, `mate/server.py` |
| Role-based MoE and universal import | Role-based MoE (2-bit routed, 3-4 bit dense, 8-bit shared), LRC expert cache policy, hybrid CPU-GPU cold-expert execution, auto-bypass Safetensors pager, plus pure-Python GGUF v2/v3, EXL3, and MLX importers. | `mate/moe.py`, `mate/gguf_import.py`, `mate/exl3_import.py`, `mate/mlx_import.py`, `mate/cli.py` |

## CLI

Quantize a GGUF v2/v3 file or Hugging Face model to a mate `.safetensors` checkpoint, inspect a checkpoint, serve an OpenAI-compatible API, or run native Mojo kernel benchmarks:

```bash
# Quantize a GGUF file directly
mate quantize model.gguf -o model-3b.safetensors --bits 3 --routed-bits 2 --depth 10 --beam 0

# Quantize a Hugging Face model ID or local directory (requires mate-quant[hf])
mate quantize HuggingFaceTB/SmolLM2-135M -o smollm2-3b.safetensors --bits 3 --depth 10

# Inspect layer counts, bitwidth, compressed size, and metadata
mate inspect model-3b.safetensors

# Serve locally with compressed E8 KV cache
mate serve Qwen/Qwen3-8B --kv-backend e8 --e8-rate 3.375

# Run native Mojo kernel microbenchmarks
mate bench
```

## Python usage

Quantize a Hugging Face model, run single-CUDA-Graph decode with compressed 8D E8 KV cache, or attach Trellis-QLoRA adapters:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mate import FastDecodeRunner, RoleQuantPolicy, quantize_model

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="cuda")
quantize_model(model, policy=RoleQuantPolicy(dense_bits=3, trellis_depth=10), mode="mse")

runner = FastDecodeRunner(model, tok, max_seq_len=4096, kv_mode="e8", e8_rate="3.375", use_cuda_graph=True)
out = runner.generate("Explain E8 lattice quantization in 3 sentences.", max_new_tokens=128, temperature=0.0)
print(out["tok_per_sec"], out["kv_compression_ratio"], out["text"])
```

For Hessian-aware dynamic mixed precision and Trellis-QLoRA training:

```python
from mate import RoleQuantPolicy, attach_trellis_qlora, export_quantized_model, quantize_model

policy = RoleQuantPolicy(dense_bits=3, routed_expert_bits=2, shared_expert_bits=8, trellis_depth=10)
report = quantize_model(model, policy=policy, mode="mse")
trainable, base_bytes = attach_trellis_qlora(model, r=8, alpha=16.0)
export_quantized_model(model, "model-3b-qlora.safetensors")
```

Use the 8D E8 lattice KV cache directly for batched GQA decode attention (supports symmetric rates `"2.0"`, `"2.375"`, `"3.0"`, `"3.375"`, `"4.0"` and asymmetric `rate_k` / `rate_v`):

```python
import torch
from mate import E8LatticeKVCache

cache = E8LatticeKVCache(
    n_kv_heads=8,
    head_dim=128,
    max_seq_len=65536,
    rate_k="3.375",
    rate_v="3.375",
    device="cuda",
)
cache.append(torch.randn(2048, 8, 128, device="cuda"), torch.randn(2048, 8, 128, device="cuda"))
out = cache.decode_attention(torch.randn(32, 128, device="cuda"))
```

## Benchmarks

Full raw-JSON-verified scoreboards across `Inkling-2-Mini`, `Hy4-Flash`, `Qwen3.8-27B`, `Qwen3.8-Flash-Next`, zero-SMEM `2b/3b/4b` `trellis_gemv_v3`, and Mojo 1.2 CPU SIMD are documented in [docs/benchmarks.md](docs/benchmarks.md).

### Blackwell PRO 6000 (`sm_120a`, 1,792 GB/s) highlights

| Model & workload | Precision / KV | Sustained decode | Peak step / E2E | Parity / quality | Peak VRAM |
|---|---|---:|---:|---|---:|
| `Inkling-2-Mini` `B=64 c640 k=7 T=0` | `FP8Dense` + `r4kv` | **6,728.60 tok/s** (`105.1/u`) | **7,679.00 tok/s** peak | `KLD 0.006624` (`96.48%` top-1) | 43.14 GB |
| `Inkling-2-Mini` `B=64 c640 k=7 T=0` | `BF16Dense` (lossless) | **6,514.88 tok/s** (`101.8/u`) | **7,349.68 tok/s** peak | Lossless dense | 43.16 GB |
| `Inkling-2-Mini` `B=48` 3D scene `k=7 T=0` | `BF16Dense` (lossless) | **4,546.95 tok/s** (`94.7/u`) | **8,955.52** peak / **4,271.38** e2e (`3.944s` for `16,848` tok) | Lossless dense | 33.98 GB |
| `Inkling-2-Mini` `1A` `d=128` / `1B` code `w=5` | `FP8Dense` (PDL) | **162.79** / **215.32 tok/s** | -- | **256/256** exact greedy (`8/8` cells) | 19.95 GB |
| `Inkling-2-Mini` `1M` ctx (`1,048,576`) | `FP8Dense` + `r4k_r2v` | **53.68 tok/s** (`18.63 ms`) | -- | Pinned CPU embed offload | **24.28 GB** |
| `Inkling-2-Mini` `CPTC-13GB` (data-free) | `13.39 GB` native L6..17 + 3b/4b `s*` | -- | -- | `PPL 5.4728`, `KLD 0.013914` (`95.21%` top-1) | 13.39 GB |
| `Hy4-Flash` 42L `d=128` / `4K` / `32K` | `CPTC-3b` + NGQ2 Engram + MLA | **50.38** / **43.03** / **41.45 tok/s** | `3.21x-4.19x` over pre-Pass 7 | M=1 CUDA Graphs + Split-K MLA | 60.94 GB |
| `Qwen3.8-27B` `1A` `d=128` (`2b`/`3b`/`4b`) | `CPTC` + `r4kv` | **107.83** / **95.47** / **86.46 tok/s** | Zero-SMEM `b2/b3/b4_alu` (`130.2 us`) | `4b KLD 0.0300`, `3b KLD 0.0950` | 11.6-17.3 GB |

### CPU & rate-distortion (`x86_64` Linux, AVX2, Mojo 1.2.0)

Register SIMD FWHT (`mojo/hadamard.mojo`) runs `512x4096` float32 in **0.905 ms** (`B=64`, **6.85x** faster) and **1.069 ms** (`B=128`, **6.43x** faster), and zero-heap `down_proj` (`2048x18944`, 3b, 2t) runs in **4.005 ms** (**1.24x** faster) with zero `libmax.so` dependency.

#### Native Mojo kernels (`mate bench`)

| Kernel | Shape / config | Measured result |
|---|---|---|
| `fwht_h128` | `1024x1024` | `3.00 ms/iter` (`0.349 Gvals/s`) |
| `cptc` encode + decode (`K=2, L=12`) | 64 tiles x 256 weights | `30.38 ms` enc, `0.507 Gvals/s` dec (`1.897 eff_bits`) |
| `cptc` encode + decode (`K=3, L=12`) | 64 tiles x 256 weights | `26.47 ms` enc, `0.513 Gvals/s` dec (`2.855 eff_bits`) |
| `cptc` encode + decode (`K=4, L=12`) | 64 tiles x 256 weights | `28.62 ms` enc, `0.517 Gvals/s` dec (`3.820 eff_bits`) |
| `trellis_gemm` (`3b, L=10`) | `8x512x512` | `0.612 ms` fwd FP32, `0.757 ms` fwd INT8, `0.610 ms` bwd `dX` |
| `isoquant_3bit_attn` | `T=2048, d=128` | `0.131 ms/head` (`48 B/tok` payload vs `256 B` FP16) |

### Gaussian N(0, 1) rate-distortion (`benchmarks/bench_gaussian.py`)

Measured over 64 tiles x 256 weights (16,384 iid Gaussian weights).

| Quantizer | Storage (bpw) | MSE | Effective bits | SNR (dB) | Encode time |
|---|---:|---:|---:|---:|---:|
| Scalar Lloyd-Max 2b | 2.00 | 0.116207 | 1.557 | 9.38 | - |
| Scalar Lloyd-Max 3b | 3.00 | 0.034069 | 2.442 | 14.70 | - |
| Scalar INT4 (blk=64) | 4.25 | 0.011759 | 3.210 | 19.32 | - |
| Unsloth/bnb NF4 (blk=64) | 4.50 | 0.008505 | 3.443 | 20.73 | - |
| CPTC-TQIR 2b (`L=12`) | 2.12 | 0.072599 | 1.897 | 11.42 | 25.1 ms |
| CPTC-TQIR 3b (`L=12`) | 3.12 | 0.019039 | 2.862 | 17.23 | 25.1 ms |
| CPTC-TQIR 3b (`L=14, beam=512`) | 3.12 | 0.018276 | 2.892 | 17.41 | 2147.4 ms |
| CPTC-TQIR 4b (`L=12`) | 4.12 | 0.005110 | 3.811 | 22.94 | 27.7 ms |
| CPTC-TQIR 4b (`L=14, beam=512`) | 4.12 | 0.004789 | 3.858 | 23.23 | 1435.7 ms |

Head-to-head on identical tiles (`mate.compare_cptc_vs_qtip`), CPTC-TQIR beats the lookup-free EXL3/QTIP 1MAD codec at every tested bitwidth and depth (`+0.074` eff_bits at `K=2, L=12`; `+0.058` at `K=3, L=12`; `+0.096` at `K=4, L=12`).

### Hugging Face `SmolLM2-135M` quantization and Trellis-QLoRA

4 leading decoder blocks (`benchmarks/bench_hf_model.py`, `mode=ldlq`, `L=10`, adaptive `B=64` subspaces for `hidden_size=576`):

| Model variant | Storage (bpw) | Weight mem | PPL (ref 412.165) | KL vs FP32 | Quant time |
|---|---:|---:|---:|---:|---:|
| NF4 baseline (`blk=64`) | 4.50 | 7.59 MB | 436.865 | 0.09980 | - |
| `mate` 4-bit LDLQ | 4.14 | 6.98 MB (-8.1%) | 417.956 | 0.03272 | 45.1 s |
| `mate` 3-bit LDLQ | 3.14 | 5.29 MB (-30.3%) | 489.480 | 0.14199 | 9.0 s |

Trellis-QLoRA vs NF4 QLoRA (`benchmarks/bench_qlora_compare.py`, LoRA `r=8`, `alpha=16`, `L=10`):

| Suite & method | Base weight mem | BPW | vs NF4 | Loss (step 1 -> N) | ms/step |
|---|---:|---:|---:|---|---:|
| Synthetic 4-layer Llama (25 steps): NF4 | 1.41 MB | 4.50 | baseline | 6.3170 -> 1.8097 | 54.22 |
| Synthetic 4-layer Llama (25 steps): `mate` 3-bit | 0.99 MB | 3.16 | -29.9% | 6.2852 -> 1.7487 | 70.31 |
| Synthetic 4-layer Llama (25 steps): `mate` 2-bit | 0.67 MB | 2.16 | -52.1% | 6.3256 -> 1.7892 | 71.28 |
| `SmolLM2-135M` (2 blocks, 5 steps): NF4 | 3.80 MB | 4.50 | baseline | 6.0902 -> 5.0473 | 3276.97 |
| `SmolLM2-135M` (2 blocks, 5 steps): `mate` 3-bit | 2.65 MB | 3.14 | -30.3% | 6.2194 -> 5.1315 | 2874.90 |
| `SmolLM2-135M` (2 blocks, 5 steps): `mate` 2-bit | 1.80 MB | 2.14 | -52.5% | 6.7314 -> 4.9642 | 2852.13 |

### 3-bit IsoQuant KV cache and role-based MoE (`benchmarks/bench_moe_kv.py`)

IsoQuant 3-bit GQA decode attention (8 Q heads, 2 KV heads, `d=128`):

| Context length `T` | Cosine vs FP32 | Pack time | Decode time (8 heads) | KV memory vs FP16 |
|---:|---:|---:|---:|---|
| 512 | 0.98819 | 13.2 ms | 0.73 ms | 108.0 KB vs 512.0 KB (4.74x) |
| 1024 | 0.98064 | 11.9 ms | 1.08 ms | 212.0 KB vs 1024.0 KB (4.83x) |
| 2048 | 0.98509 | 20.8 ms | 1.49 ms | 420.0 KB vs 2048.0 KB (4.88x) |
| 4096 | 0.98144 | 64.3 ms | 2.68 ms | 836.0 KB vs 4096.0 KB (4.90x) |

Role-based MoE block (8 routed experts at 2-bit CPTC-TQIR, 1 shared expert at 8-bit INT8, `d=256`, `d_ff=512`):

- FP16 baseline: `6.38 MB`
- Resident 2b + 8b (`pager_bypassed=True`): `1.00 MB` (`6.40x` smaller), `14.29 ms`
- Paged 2b + 8b (3 of 8 routed experts hot): `0.49 MB` (`12.94x` smaller), `24.94 ms`, `0.0` numerical diff vs resident

### NVIDIA L4 GPU verification

Measured on an NVIDIA L4 (`sm_89`, 24 GB VRAM, 72 W TDP, CUDA 13.0, PyTorch 2.14.1+cu130; `382/382` GPU pytest cases passing with `0/111` kernels spilling to local stack).

#### 5-Model x 4-Engine Single-Stream (`M=1`) Decode Showdown (Same NVIDIA L4)

All four engines (`mate` CPTC-IH4 DP4A + zero-spill `R4KV` 4b/4b, `llama.cpp` CUDA `sm_89`, `ik_llama.cpp` CUDA `sm_89` `-fa 1 -mqkv`, and `ExLlamaV3`) were measured on the exact same NVIDIA L4 at pure autoregressive `M=1` (no speculation) across four context depths (`d = 128 / 4,096 / 16,384 / 32,768`; competitor columns show the fastest of `fp16kv` / `q8kv` / `q4kv` at each depth using `IQ4_XS` for 4b, `Q3_K_M` for 3b, `Q2_K` for 2b, and `4.0/3.0/2.0bpw` for `ExLlamaV3`).

| Model | Bitrate | `mate` (`d128 / 4K / 16K / 32K` tok/s) | `mate` 32K VRAM | `llama.cpp` best | `ik_llama.cpp` best | `ExLlamaV3` best |
|---|---|---|---:|---|---|---|
| `Qwen/Qwen3-8B` | 4b | **56.01 / 50.17 / 43.67 / 37.27** | 8.73 GB | 55.49 / 48.46 / 36.11 / 26.24 | 55.30 / 50.12 / 43.36 / 36.40 | 52.58 / 44.70 / 39.58 / 34.97 |
| `Qwen/Qwen3-8B` | 3b | **64.99 / 58.35 / 48.93 / 40.48** | 7.86 GB | 58.49 / 50.71 / 36.75 / 26.32 | 48.26 / 45.63 / 40.04 / 33.90 | 54.34 / 46.95 / 40.96 / 35.56 |
| `Qwen/Qwen3-8B` | 2b | **77.96 / 69.26 / 56.86 / 45.77** | 6.98 GB | 71.71 / 60.37 / 42.10 / 28.95 | 59.47 / 55.85 / 47.67 / 39.17 | 59.68 / 50.21 / 43.93 / 38.07 |
| `Meta-Llama-3.1-8B-Instruct` | 4b | 56.80 / **52.72 / 47.54 / 41.38** | 6.36 GB | 57.02 / 50.39 / 38.15 / 28.18 | 56.92 / 52.24 / 45.70 / 38.69 | 54.40 / 46.51 / 41.76 / 37.49 |
| `Meta-Llama-3.1-8B-Instruct` | 3b | **66.64 / 59.62 / 51.46 / 42.82** | 7.29 GB | 60.32 / 52.67 / 39.02 / 28.27 | 48.96 / 46.26 / 41.02 / 35.39 | 56.92 / 49.45 / 43.24 / 37.99 |
| `Meta-Llama-3.1-8B-Instruct` | 2b | **83.33 / 72.91 / 61.09 / 50.08** | 6.40 GB | 74.34 / 63.28 / 44.88 / 31.29 | 58.88 / 56.63 / 49.65 / 41.89 | 62.94 / 54.51 / 46.67 / 40.62 |
| `Qwen/Qwen3-14B` | 4b | **31.67 / 29.41 / 26.48 / 22.79** | 11.29 GB | 31.12 / 28.36 / 23.30 / 18.75 | 31.32 / 28.64 / 23.20 / 18.57 | 30.50 / 27.11 / 24.40 / 22.49 |
| `Qwen/Qwen3-14B` | 3b | **36.11 / 32.32 / 28.51 / 24.24** | 9.65 GB | 31.83 / 28.78 / 23.76 / 19.11 | 26.82 / 24.44 / 21.79 / 18.17 | 31.78 / 28.76 / 25.65 / 23.29 |
| `Qwen/Qwen3-14B` | 2b | **44.65 / 39.55 / 33.83 / 27.82** | 7.98 GB | 40.05 / 35.49 / 28.03 / 21.71 | 32.28 / 29.47 / 25.85 / 21.02 | 34.86 / 31.20 / 27.66 / 25.03 |
| `google/gemma-4-12B-it` | 4b | **34.82 / 33.41 / 32.62 / 31.29** | 9.03 GB | 33.98 / 31.71 / 30.79 / 29.80 | 33.47 / 30.56 / 29.40 / 28.54 | 33.25 / 31.42 / 30.71 / 30.27 |
| `google/gemma-4-12B-it` | 3b | **39.64 / 37.18 / 34.91 / 32.20** | 7.67 GB | 35.23 / 32.81 / 31.79 / 30.79 | 29.43 / 27.58 / 27.13 / 26.62 | 33.49 / 31.79 / 30.97 / 30.60 |
| `google/gemma-4-12B-it` | 2b | **48.97 / 45.32 / 42.36 / 38.24** | 6.30 GB | 42.45 / 39.02 / 37.62 / 36.22 | 35.48 / 33.57 / 32.86 / 32.00 | 38.18 / 35.83 / 34.65 / 34.26 |
| `Qwen/Qwen3.8-27B` | 4b | **16.75 / 16.45 / 16.08** / 15.45 | 16.91 GB | 16.00 / 15.68 / 14.92 / 14.06 | 15.95 / 15.69 / 15.30 / 14.77 | 16.65 / 16.06 / 15.94 / 15.54* |
| `Qwen/Qwen3.8-27B` | 3b | **20.10 / 19.51 / 18.62 / 17.62** | 13.87 GB | 17.46 / 17.07 / 16.29 / 15.26 | 13.82 / 13.67 / 13.73 / 13.60 | 19.48 / 18.95 / 18.10 / 17.31 |
| `Qwen/Qwen3.8-27B` | 2b | 22.91 / 22.38 / 21.75 / 20.49 | 10.80 GB | 21.40 / 20.83 / 19.60 / 18.13 | 19.22 / 19.12 / 19.02 / 18.44 | 25.68 / 24.77 / 23.40 / 22.36 |

*Notes: `ExLlamaV3 4.0bpw fp16kv` OOMs on the 24 GB L4 on `Qwen/Qwen3.8-27B` (`4.0bpw q4kv` requires >21.5 GB vs `mate`'s `16.91 GB` at 32K). Across all 60 L4 cells, `mate` wins **59/60 vs `llama.cpp`**, **59/60 vs `ik_llama.cpp`**, **55/60 vs `ExLlamaV3`**, and **54/60** overall 3-way sweeps (sweeping `Qwen3-8B`, `Qwen3-14B`, `Gemma-4-12B`, and `Qwen3.8-27B 3b` cleanly).

### NVIDIA RTX PRO 6000 Blackwell (`sm_120`) verification

Measured on an NVIDIA RTX PRO 6000 Blackwell Server Edition (`sm_120`, 96 GB VRAM, 188 SMs, 600 W TDP, CUDA 13.0, PyTorch 2.14.1+cu130) with all four engines built natively for `sm_120`.

| Model | Bitrate | `mate` (`d128 / 4K / 16K / 32K` tok/s) | `mate` 32K VRAM | `llama.cpp` best | `ik_llama.cpp` best | `ExLlamaV3` best |
|---|---|---|---:|---|---|---|
| `Qwen/Qwen3-8B` | 4b | 228.05 / 212.06 / 190.45 / **168.60** | 6.77 GB | 263.61 / 235.69 / 181.86 / 140.00 | 252.34 / 218.31 / 191.05 / 167.47 | 181.01 / 161.97 / 150.98 / 141.98 |
| `Qwen/Qwen3-8B` | 3b | **275.08 / 251.79 / 214.28 / 185.99** | 5.91 GB | 266.67 / 238.19 / 183.33 / 140.72 | 258.56 / 222.60 / 194.94 / 170.25 | 184.12 / 165.20 / 154.00 / 143.90 |
| `Qwen/Qwen3-8B` | 2b | **324.28 / 292.33 / 249.02 / 210.58** | 5.04 GB | 308.61 / 271.04 / 202.56 / 152.16 | 290.10 / 246.08 / 212.88 / 184.90 | 188.87 / 168.08 / 157.35 / 146.86 |
| `Meta-Llama-3.1-8B-Instruct` | 4b | 232.50 / 220.98 / 198.91 / 177.15 | 6.39 GB | 277.40 / 249.27 / 195.36 / 152.17 | 265.74 / 232.56 / 203.65 / 180.06 | 190.99 / 172.03 / 161.22 / 151.69 |
| `Meta-Llama-3.1-8B-Instruct` | 3b | **294.84 / 269.32 / 234.30 / 203.78** | 5.53 GB | 283.22 / 255.97 / 198.35 / 153.83 | 275.15 / 239.62 / 209.80 / 184.74 | 195.97 / 176.65 / 165.02 / 154.91 |
| `Meta-Llama-3.1-8B-Instruct` | 2b | **346.23 / 312.23 / 271.59 / 229.44** | 4.65 GB | 330.96 / 296.13 / 220.38 / 167.13 | 312.71 / 268.21 / 232.33 / 202.03 | 201.68 / 181.84 / 169.52 / 159.26 |
| `Qwen/Qwen3-14B` | 4b | 137.81 / 127.57 / 117.62 / **103.94** | 10.57 GB | 156.63 / 143.02 / 119.92 / 98.57 | 153.89 / 136.19 / 111.03 / 92.23 | n/a |
| `Qwen/Qwen3-14B` | 3b | **175.68 / 155.86 / 140.51 / 121.37** | 8.89 GB | 162.64 / 148.36 / 123.45 / 101.08 | 161.48 / 142.23 / 114.96 / 94.93 | n/a |
| `Qwen/Qwen3-14B` | 2b | **213.82 / 186.19 / 164.79 / 139.03** | 7.24 GB | 191.86 / 171.85 / 138.98 / 111.38 | 187.06 / 162.31 / 127.29 / 103.29 | n/a |
| `google/gemma-4-12B-it` | 4b | 143.25 / 133.75 / 129.50 / 123.29 | 8.77 GB | 150.67 / 145.72 / 140.97 / 137.09 | 146.32 / 110.38 / 108.45 / 105.17 | 109.22 / 104.80 / 105.08 / 103.69 |
| `google/gemma-4-12B-it` | 3b | **168.47 / 155.84 / 145.99** / 138.42 | 7.41 GB | 157.17 / 151.19 / 145.70 / 141.84 | 148.25 / 111.53 / 109.53 / 105.89 | 110.89 / 105.71 / 105.85 / 104.45 |
| `google/gemma-4-12B-it` | 2b | **206.57 / 185.10 / 172.17 / 160.15** | 6.05 GB | 177.45 / 170.39 / 163.32 / 158.25 | 163.39 / 120.84 / 118.20 / 114.27 | 116.09 / 111.33 / 110.78 / 109.35 |
| `Qwen/Qwen3.8-27B` | 4b | 74.30 / 74.31 / 72.62 / 70.05 | 17.05 GB | 79.12 / 78.25 / 75.55 / 71.55 | 77.61 / 73.34 / 70.18 / 68.51 | 70.57 / 68.43 / 68.28 / 67.15 |
| `Qwen/Qwen3.8-27B` | 3b | **94.14 / 92.04 / 89.50 / 85.64** | 14.02 GB | 86.34 / 85.81 / 82.11 / 77.43 | 83.08 / 78.08 / 74.56 / 72.69 | 80.56 / 78.18 / 77.54 / 76.07 |
| `Qwen/Qwen3.8-27B` | 2b | **114.71 / 111.75 / 108.02 / 102.42** | 10.96 GB | 100.86 / 99.91 / 94.82 / 88.66 | 96.91 / 90.15 / 85.50 / 83.04 | 96.07 / 93.49 / 92.12 / 90.01 |

On Blackwell `sm_120`, `mate` sweeps **60/60 vs `ExLlamaV3`** (all 48 available EXL3 cells, up to `+78%` faster), sweeps **20/20** across all 5 models x 4 depths at `2b` and **19/20** at `3b`, and wins **49/60 vs `ik_llama.cpp`** and **44/60 vs `llama.cpp`**.

### Mojo 1.2 CPU SIMD verification (`CpuFastDecodeRunner`, `benchmarks/bench_cpu_showdown.py`)

Measured on an idle 2-vCPU Haswell Xeon (`2.30 GHz`, AVX2 + FMA + BMI2, no AVX-512; STREAM Triad `22.56 GB/s`, Read-only `18.59 GB/s` on 2 threads; Mojo 1.2.0). On AVX-512 VNNI targets (`icelake-server`), `mojo/cptc_ih4_cpu.mojo` compiles `ih4_bytesum_u32` and the `R8` inner loop directly to `vpdpbusd` (`3,361` instructions emitted).

Single-layer `4096x4096` CPTC-IH4 GEMV (`L=10`, `B=128`, 2-thread persistent `CpuThreadPool`) reaches `1.82 ms` (`2b`), `1.84 ms` (`3b`), and `1.91 ms` (`4b`) at `M=1` in `R8` (`25x` to `48x` faster than the prior single-threaded FP32 loop), and `0.48 ms/tok` (`2b`) / `0.60 ms/tok` (`4b`) at `M=8` with the AVX2 register-only `u7` LUT (`vpmaddubsw + vpmaddwd` + `-63.75 * x_sum` bias hoisting).

End-to-end 2-thread `Qwen3-1.7B` and `Qwen3-4B` CPU decode (`tok/s`; `llama.cpp` `-DGGML_NATIVE=ON --repack 1 -fa on`, `ik_llama.cpp` `-DGGML_NATIVE=ON -rtr 1 -fa 1`; `mate` reports `R8` for `M=1` and `u7_lut` for decode-once `M=4`/`M=8` speculative verify):

| Model & Bitrate | `mate` `M=1` (`d0 / d1024`) | `mate` `M=4` verify (`d0 / d1024`) | `mate` `M=8` verify (`d0 / d1024`) | `llama.cpp` `M=1` (`d0 / d1024`) | `ik_llama.cpp` `M=1` (`d0 / d1024`) |
|---|---|---|---|---|---|
| `Qwen3-1.7B` 2b / `Q2_K` | 5.31 / 4.84 | **13.36 / 10.57** | **16.10 / 13.50** | 12.30 / 7.65 | 13.00 / 10.37 |
| `Qwen3-1.7B` 3b / `IQ4_XS` | 3.64 / 3.76 | 11.36 / 8.51 | **14.14 / 12.90** | 9.51 / 6.38 | 11.53 / 9.03 |
| `Qwen3-1.7B` 4b / `Q4_K_M` | 3.53 / 3.20 | 11.17 / **10.21** | **15.37 / 13.33** | 10.25 / 7.23 | 11.34 / 9.59 |
| `Qwen3-4B` 2b / `Q2_K` | 1.95 / 1.74 | 5.74 / **5.20** | **7.06 / 6.02** | 5.65 / 3.55 | 5.86 / 5.15 |
| `Qwen3-4B` 3b / `IQ4_XS` | 1.86 / 1.58 | 5.29 / **4.54** | **6.80 / 5.80** | 4.41 / 3.14 | 5.31 / 4.37 |
| `Qwen3-4B` 4b / `Q4_K_M` | 1.49 / 1.46 | 5.07 / 4.45 | **6.40 / 5.33** | 4.91 / 3.39 | 5.43 / 4.55 |

`Qwen/Qwen3-8B` CPTC-IH4 DP4A + `R4KV` 4b/4b WikiText-2 quality check (32 chunks x 512 tokens = 16,384 tokens, MSE mode, L4):

| Variant | Avg bpw | Full 16K PPL (vs BF16 `11.7250`) | First-512 TC PPL | First-512 DP4A + `R4KV` PPL | DP4A + `R4KV` drift |
|---|---:|---:|---:|---:|---:|
| `mate` IH4 4b | 4.127 | 12.1377 (`+0.4127`) | 9.1739 | 9.2289 | `+0.0550` |
| `mate` IH4 3b | 3.127 | 14.5216 (`+2.7966`) | 11.4841 | 11.3405 | `-0.1437` |
| `mate` IH4 2b | 2.127 | 57.4914 (`+45.7664`) | 37.1739 | 38.7600 | `+1.5862` |

#### Native CUDA `trellis_gemv_v2` (`M=1`) and swap-AB Tensor-Core `trellis_gemv_tc` (`M=2..8`)

All shapes taken from `Qwen/Qwen3-8B` (`subspace_dim=128`, `bfloat16` activations, `L=10`, CUDA-Graph timed). Every `trellis_gemv_v2` shape matches v1 within `5.96e-7` max absolute error, while `trellis_gemv_tc` reads packed weights once across `M=2..8` so 4-token and 8-token speculative verify stay within `1.07x` to `1.51x` of `M=1`:

| Shape | Bits | `v1 M=1` (us) | `v2 M=1` (us) | `v1 M=4` (us) | `tc M=4` (us) | `tc M=8` (us) | `tc M=4` vs `v1 M=4` | `M=4 / M=1` ratio | BF16 `M=1` (us) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `q_proj` (`4096x4096`) | 3b | 44.35 | 39.25 | 401.22 | 56.73 | 58.97 | 7.07x | 1.45x (was 9.05x) | 29.12* |
| `k_proj` (`1024x4096`) | 3b | 17.93 | 13.85 | 59.88 | 18.05 | 18.45 | 3.32x | 1.30x (was 3.34x) | 10.05* |
| `o_proj` (`4096x4096`) | 3b | 44.51 | 40.19 | 401.91 | 56.60 | 58.98 | 7.10x | 1.41x (was 9.03x) | 29.31* |
| `gate_proj` (`12288x4096`) | 3b | 137.01 | 113.79 | 1320.85 | 168.78 | 172.15 | 7.83x | 1.48x (was 9.64x) | 380.80 (`3.35x` slower) |
| `down_proj` (`4096x12288`) | 3b | 137.28 | 125.57 | 1262.24 | 175.00 | 177.91 | 7.21x | 1.39x (was 9.20x) | 372.77 (`2.97x` slower) |
| `lm_head` (`151936x4096`) | 4b | 2623.15 | 2321.05 | 15197.36 | 2490.80 | 2620.20 | 6.10x | 1.07x (was 5.79x) | 4905.75 (`2.11x` slower) |

*Note: single-layer BF16 microbenchmarks at `4096x4096` (32 MB) and `1024x4096` (8 MB) fit inside L4's 48 MB L2 cache across repeated replays; matrices larger than L2 (`gate_proj`, `down_proj`, `lm_head`) stream from HBM and run `2.11x` to `3.35x` slower than `trellis_gemv_v2`.

#### End-to-end `Qwen/Qwen3-8B` CUDA-Graph decode (`FastDecodeRunner`, L4)

All `mate` 3-bit (`L=10`, `3.127 bpw`, `5.12x` weight compression) runs automatically fuse all 36 QKV and 36 Gate+Up projection groups using shared sibling `signs_in`, `residual_rmsnorm_fwht`, `swiglu_fwht`, and `qk_norm_rope_e8_pack`:

| Configuration | Context | Decode tok/s | Speedup vs BF16 | KV compression | VRAM (GB) |
|---|---|---:|---:|---:|---:|
| Dense BF16 (`FastDecodeRunner`, CUDA Graph) | short (prose / code) | 15.37 / 15.36 | 1.00x | 1.00x | 16.57 |
| `mate` 3-bit + FP16 static KV (CUDA Graph, BF16 `lm_head`) | short (prose) | 29.43 | 1.91x | 1.00x | 7.22 |
| `mate` 3-bit + E8 `3.375` static KV (CUDA Graph, BF16 `lm_head`) | short (prose / code) | 31.05 / 30.05 | 2.02x | 4.56x | 7.17 |
| `mate` 3-bit + E8 `3.375` + bucketed CG `SuffixSpeculator` (BF16 `lm_head`) | short (prose / code) | 35.86 / 53.12 | 2.33x / 3.46x | 4.56x | 7.17 |
| `mate` 3-bit + E8 `3.375` + 4-bit `trellis4` `lm_head` (CUDA Graph) | short (prose) | 33.44 | 2.18x | 4.56x | 7.46 |
| `mate` 3-bit + E8 `3.375` + 4-bit `trellis4` `lm_head` + `SuffixSpeculator` | short (code, 2.27 tok/step) | 56.47 | 3.68x | 4.56x | 7.46 |
| `mate` 3-bit + E8 `3.375` + lossless `NF12` `lm_head` (1.000 exact match) | short (prose) | 3.29* | 0.21x | 4.56x | 6.84 |
| `mate` 3-bit + E8 `3.375` static KV (CUDA Graph, BF16 `lm_head`) | 16,384 tokens | 18.65 | 1.21x | 4.57x | 7.65 |

*Note: `NF12` `lm_head` reproduces 100.0% bit-exact greedy tokens vs BF16 while cutting total model VRAM to `6.84 GB`, but currently unpacks row chunks in PyTorch rather than a fused CUDA GEMV kernel. The 16,384-token row reports pure autoregressive decode throughput (`64` completion tokens after 16,384-token prefill).

#### Fused CUDA E8 v2 and `KVarN` KV attention (`32 Q / 8 KV / d=128`, L4)

CUDA-Graph decode attention microbenchmarks across 512 to 65,536 tokens (`e8_decode_attn_v2` with integer cosets and 512 KB `q=4` L2 LUT, plus `kvarn_decode_attn` with algebraic scale absorption):

| Context `T` | FP16 SDPA (us) | E8 `3.375` v2 (us / comp) | E8 `2.375` v2 `q=4` LUT (us / comp) | `KVarN` `k4v2` (us / comp) | `KVarN` `k4v4` (us / comp) |
|---:|---:|---|---|---|---|
| 512 | 12.67 | 51.15 (`4.41x`) | 47.28 (`6.09x`) | 73.60 (`2.45x`) | 73.19 (`2.20x`) |
| 2,048 | 19.97 | 72.96 (`4.53x`) | 57.11 (`6.32x`) | 83.15 (`3.84x`) | 82.94 (`3.14x`) |
| 8,192 | 37.22 | 243.17 (`4.56x`) | 175.16 (`6.38x`) | 183.24 (`4.48x`) | 183.53 (`3.51x`) |
| 32,768 | 517.89 | 929.15 (`4.57x`) | 642.28 (`6.39x`) | 592.46 (`4.67x`) | 615.58 (`3.62x`) |
| 65,536 | 1025.54 | 2157.13 (`4.57x`) | 1296.46 (`6.40x`) | 1452.11 (`4.71x`) | 1463.86 (`3.64x`) |

#### Full-model WikiText-2 quality and Trellis-QLoRA (`Qwen3-8B` and `Qwen3.5-9B`, L4)

Evaluated on 4,088 WikiText-2 tokens (`L=10`, all decoder linear layers quantized):

| Model & variant | Storage (bpw) | Weight mem | PPL | KL vs BF16 | Top-1 acc |
|---|---:|---:|---:|---:|---:|
| `Qwen/Qwen3-8B` BF16 reference (252 layers) | 16.000 | - | 14.0179 | 0.0000 | 100.00% |
| `Qwen/Qwen3-8B` `mate` 3b LDLQ | 3.127 | 2,588.8 MB | 15.6659 | 0.2022 | 83.37% |
| `Qwen/Qwen3-8B` `mate` dyn-3.00bpw LDLQ | 3.000 | 2,484.3 MB | 16.1650 | 0.2863 | 81.46% |
| `Qwen/Qwen3-8B` `mate` dyn-2.50bpw LDLQ | 2.501 | 2,070.8 MB | 19.1819 | 0.5544 | 72.02% |
| `Qwen/Qwen3-8B` `mate` 2b LDLQ | 2.127 | 1,760.8 MB | 23.9044 | 0.8650 | 66.68% |
| `Qwen/Qwen3.5-9B` BF16 reference (248 layers) | 16.000 | - | 11.2699 | 0.0000 | 100.00% |
| `Qwen/Qwen3.5-9B` NF4 (`blk=64`) | 4.500 | 3,711.4 MB | 11.8659 | 0.0594 | 89.48% |
| `Qwen/Qwen3.5-9B` `mate` 4b LDLQ | 4.126 | 3,403.3 MB | 11.5087 | 0.0379 | 92.12% |
| `Qwen/Qwen3.5-9B` `mate` 3b LDLQ | 3.126 | 2,578.6 MB | 12.3976 | 0.1321 | 85.52% |
| `Qwen/Qwen3.5-9B` `mate` dyn-2.50bpw LDLQ | 2.500 | 2,061.9 MB | 14.4654 | 0.3245 | 76.86% |
| `Qwen/Qwen3.5-9B` `mate` 2b LDLQ | 2.126 | 1,753.8 MB | 18.2338 | 0.5919 | 70.21% |

Trellis-QLoRA training on L4 (`r=8`, chunked MAX GPU prefill):
- `Qwen/Qwen3-8B` (10 steps): `2,237.5 ms/step` steady (`3.7x` faster than `8,325.6 ms/step` before chunked prefill), loss `3.6875 -> 0.0576`, peak VRAM `10.10 GB`.
- `Qwen/Qwen3.5-9B` (8 steps): `2,331.6 ms/step` steady, loss `3.9688 -> 0.2910`, peak VRAM `7.39 GB`.

#### Real GGUF checkpoint conversion (L4)

| Source GGUF | Input MB | Output mate MB | Disk savings | Layers | Avg bpw | Convert time |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-0.6B-Q8_0.gguf` | 609.8 | 461.6 | -24.3% | 196 | 3.13 | 20.5 s |
| `Inkling-2-Mini-UD-Q4_K_M.gguf` (incl. 48 3D MoE tensors) | 15,841.1 | 8,254.9 | -47.9% | 336 | 2.15 | 574.2 s |

#### MAX Mojo GPU training ops and `SmolLM2-135M` (`notebooks/colab_gpu_verify.ipynb`)

`TrellisLinear` 3-bit (`L=10`, batch `M=32`) steady-state GPU latency and temporary VRAM delta vs CPU `libmate.so`:

| Layer / backend | Packed vs FP16 | Fwd err | Bwd err | Fwd ms | Fwd+Bwd ms | Peak VRAM delta |
|---|---|---:|---:|---:|---:|---:|
| `1024->2048` (`B=128`): PyTorch CUDA fallback | 801 KB vs 4096 KB | `7.15e-7` | `2.07e-6` | 29.131 | 49.359 | 5.95 MB |
| `1024->2048` (`B=128`): MAX Mojo GPU op | 801 KB vs 4096 KB | `7.15e-7` | `9.69e-7` | 2.829 | 4.294 | 0.50 MB |
| `576->1536` (`B=64`): PyTorch CUDA fallback | 338 KB vs 1728 KB | `7.15e-7` | `2.86e-6` | 17.501 | 33.731 | 3.40 MB |
| `576->1536` (`B=64`): MAX Mojo GPU op | 338 KB vs 1728 KB | `7.15e-7` | `3.34e-6` | 1.821 | 2.504 | 0.33 MB |

Full 30-layer `SmolLM2-135M` on L4 (`L=10`, all 210 decoder linears; reference FP32 PPL `412.170`):

| Variant | Storage (bpw) | Weight mem | PPL | KL vs FP32 | Peak QLoRA VRAM (10 steps, `r=8`) |
|---|---:|---:|---:|---:|---:|
| NF4 (`blk=64`) | 4.50 | 56.95 MB | 565.880 | 0.55973 | 724.0 MB (loss `6.56 -> 0.19`) |
| `mate` 4-bit LDLQ | 4.14 | 52.36 MB (-8.1%) | 448.057 | 0.24103 | - |
| `mate` 3-bit LDLQ / QLoRA | 3.14 | 39.71 MB (-30.3%) | 807.479 | 0.66514 | 285.3 MB (-60.6%, loss `7.57 -> 0.25`) |
| `mate` 2-bit QLoRA | 2.14 | 27.05 MB (-52.5%) | - | - | 272.7 MB (-62.3%, loss `11.57 -> 0.28`) |

Reproduce any table from the repository root:

```bash
pytest
mate bench
python benchmarks/bench_gaussian.py
python benchmarks/bench_qlora_compare.py
python benchmarks/bench_qlora_compare.py --mode hf --hf-layers 2 --steps 5 --depth 10
python benchmarks/bench_hf_model.py --model HuggingFaceTB/SmolLM2-135M --layers 4 --bits 4 --depth 10 --mode ldlq --steps 6
python benchmarks/bench_moe_kv.py
python benchmarks/bench_kv_longctx.py
```

## Scope and design notes

### CPU C-ABI, native CUDA decode, MAX GPU ops, and fallback path

CPU execution runs through `mate/libmate.so` compiled from `mojo/abi.mojo` with no Modular MAX runtime required, and offline CPTC tile encoding scales across CPU cores (`MATE_NUM_THREADS`, defaulting to `os.cpu_count()`). On NVIDIA GPUs, low-batch inference (`M=1` via `trellis_gemv_v2` and `2 <= M <= 16` via swap-AB Tensor-Core `trellis_gemv_tc` for `trellis_depth` 8 to 16 and `bits` 1 to 6) and compressed E8 / `KVarN` KV operations dispatch to the JIT-compiled `mate/csrc/mate_cuda_kernels.cu` extension registered via `torch.library.custom_op` so they remain compatible with `torch.cuda.CUDAGraph` and `torch.compile` (set `MATE_USE_GEMV_V1=1` to fall back to the v1 GEMV kernel). High-batch prefill and training (`TrellisLinear` forward/backward `dX`) dispatch to `max_ops/mate_ops.mojo` when Modular MAX 26.7 is installed (set `MATE_DISABLE_MAX_OPS=1` to force the chunked PyTorch fallback).

### Compressed KV cache trade-offs

`E8LatticeKVCache` packs rotated 8D blocks into E8 lattice cosets at 2.0 to 4.0 bits/dim (`3.88x` to `6.40x` compression vs FP16, including asymmetric `rate_k`/`rate_v`), with optional softmax-invariant key centering (`center_k`), FP16 sink+recent windows (`n_sink`, `n_recent`), and closed-form NOVA-KV preconditioning (`fit_nova_key_preconditioner`). `KVarNKVCache` adds tiled dual-scaled log-Sinkhorn (`VarN`) affine KV quantization (`k4v2`, `k4v4`, `k2v2`, up to `6.45x` compression) with algebraic scale absorption and Layer-0 bypass. `IsoQuantKVCache` provides a 3-bit scalar fallback (`4.9x` compression) with adaptive `fp16_token_budget` promotion. E8 and IsoQuant are available in Hugging Face via `IsoQuantHFCache`, and FP16, E8, and `KVarN` are selectable in `FastDecodeRunner`.

### Universal checkpoint import

`mate/gguf_import.py` parses little-endian and big-endian GGUF v2/v3 metadata (including 3D MoE expert tensors) and decodes all 36 active GGML tensor types from `ggml.h` with zero extra dependencies (`F32`, `F16`, `BF16`, `F64`, `F8_E4M3`, `I8`/`I16`/`I32`/`I64`, legacy `Q4_0`..`Q8_1`, `Q1_0`, `Q2_0`, K-quants `Q2_K`..`Q8_K`, importance quants `IQ1_S`..`IQ4_XS`, ternary `TQ1_0`/`TQ2_0`, and microscaling `MXFP4`/`NVFP4`). `mate/exl3_import.py` loads EXL3 checkpoints (`EXL3Linear` + native conversion), `mate/mlx_import.py` imports MLX affine-quantized checkpoints, and `mate/hf.py` handles Hugging Face BF16/FP16/FP8/MXFP4/AWQ/GPTQ/BNB models.

### Bitwidth bounds and subspace sizing

CPTC-TQIR supports `bits` in `[1, 6]` and `trellis_depth` in `[6, 16]`. `choose_subspace_dim` picks `B=128` (`2x128` tiles) when `in_features % 128 == 0` and `B=64` (`4x64` tiles) otherwise, eliminating padding overhead on 64-aligned models like `SmolLM2-135M`. Dimensions not divisible by 64 are zero-padded to the next multiple of 64.

## License

Apache-2.0. See `LICENSE`.
