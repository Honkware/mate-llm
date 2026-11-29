# MATE Benchmarks

All numbers below are measured directly from live runs and saved JSON artifacts on NVIDIA RTX PRO 6000 Blackwell (`sm_120a`, 188 SMs, 96 GB VRAM, 1,792 GB/s memory bandwidth, CUDA 13.0, PyTorch 2.14+) and x86_64 Linux CPU (Mojo 1.2.0, AVX2).

Every table explicitly distinguishes:
- Weight precision (`BF16Dense` lossless dense + native NVFP4/MXFP8 MoE vs `FP8Dense` rowwise FP8 dense vs `CPTC` 2b/3b/4b trellis weights).
- Throughput basis (decode-only sustained `tok/s`, end-to-end `prefill + decode` wall-clock `tok/s`, and per-step peak `tok/s` measured with non-blocking CUDA events).
- Parity and quality (256-token greedy exact-match verification, 32-window x 512-token = 16,352-token PPL, KLD vs reference, and top-1 agreement).

---

## 1. `Inkling-2-Mini` (Blackwell PRO 6000, `sm_120a`)

### 1A. Batched Speculative Decode (`B=48` and `B=64`, Native DSpark Drafter)

| Config | Precision | `B` | `k` | `T` | Decode Sustained (`tok/s`) | Per-User (`tok/s`) | E2E `prefill+decode` (`tok/s`) | Peak Step (`tok/s`) | `p95` Step (`tok/s`) | Mean `tau` | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Code `c640` | `FP8Dense` (`KLD 0.0066`) | 64 | 7 | 0.0 | **6,728.60** | 105.13 | 3,866.64* | **7,679.00** | 7,452.44 | 6.892 | 43.14 GB |
| Code `c640` | `BF16Dense` (lossless) | 64 | 7 | 0.0 | **6,514.88** | 101.79 | 3,729.96* | **7,349.68** | 7,296.68 | 6.880 | 43.16 GB |
| Code `c640` | `FP8Dense` | 64 | 4 | 0.0 | **5,976.90** | 93.39 | -- | -- | -- | 4.824 | 42.68 GB |
| Code `c640` | `BF16Dense` (lossless) | 64 | 4 | 0.0 | **5,823.42** | 90.99 | -- | -- | -- | 4.812 | 42.75 GB |
| Code `c4096` | `FP8Dense` | 64 | 4 | 0.0 | **4,376.90** | 68.39 | -- | -- | -- | 4.848 | 48.84 GB |
| Code `c640` | `FP8Dense` | 48 | 7 | 0.0 | **5,628.70** | 117.26 | -- | -- | -- | 6.784 | 37.92 GB |
| Code `c640` | `BF16Dense` (lossless) | 48 | 7 | 0.0 | **5,133.49** | 106.95 | 3,216.74 | **6,328.54** | 6,112.06 | 6.489 | 37.20 GB |
| Low-poly 3D HTML (`340` tok) | `BF16Dense` (lossless) | 48 | 7 | 0.0 | **4,546.95** | 94.73 | **4,271.38** (`16,848` tok in `3.944s`) | **8,955.52** | 8,769.24 | 4.388 | 33.98 GB |
| Low-poly 3D HTML (`340` tok) | `BF16Dense` (lossless) | 48 | 4 | 1.0 | **2,457.97** | 51.21 | **2,395.48** (`22,145` tok in `9.189s`) | **6,038.97** | 3,885.64 | 2.672 | 33.98 GB |
| Code `c640` | `FP8Dense` | 64 | 4 | 1.0 | **2,540.79** | 39.70 | 1,968.61* | **4,954.84** | 3,161.92 | 2.433 | 43.10 GB |

*Note: E2E and Peak Step rows marked with `*` come from the Pass 8 CUDA-event instrumentation run (`6,629.86` FP8 / `6,424.67` BF16 decode sustained with event tracking enabled; `6,728.60` / `6,514.88` without event tracking).*

### 1B. Single-Stream `1A` and Long Context (Up to 1,048,576 Tokens)

| Precision | Context `d` | Global KV Mode | Decode (`tok/s`) | `ms/tok` | Peak VRAM |
|---|---:|---|---:|---:|---:|
| `FP8Dense` (PDL) | 128 | `r4kv` | **162.79** | 6.143 | 19.95 GB |
| `FP8Dense` | 4,096 | `r4kv` | **143.57** | 6.965 | 20.00 GB |
| `FP8Dense` | 32,768 | `r4kv` | **132.35** | 7.556 | 24.84 GB* |
| `FP8Dense` | 260,096 | `fp8` | **94.01** | 10.637 | 24.84 GB* |
| `FP8Dense` | 260,096 | `r4kv` | **92.68** | 10.790 | 24.84 GB* |
| `FP8Dense` (`release_bf16_dense`, `embed_offload_cpu`) | **1,048,576** | `r4k_r2v` | **53.68** | 18.629 | **24.28 GB** |
| `FP8Dense` (`release_bf16_dense`) | **1,048,576** | `r4kv` | **52.70** | 18.974 | 27.71 GB |
| `BF16Dense` (lossless) | 128 | `bf16` | **138.15** | 7.239 | 19.41 GB |
| `BF16Dense` (lossless) | 260,096 | `r4kv` | **84.05** | 11.898 | **21.70 GB** |

*Note: `32K` and `260K` `FP8Dense` rows were measured in Pass 5b before Pass 7 chunked `_quantize_rowwise_fp8` cut the 4.8 GB FP32 peak spike (as seen at `d=128/4096`: `24.84 -> 19.95 GB`).*

### 1C. Single-Stream `1B` Greedy Exact-Match Parity (256 Tokens, Zero Drift)

All 8 tested cells (prose & code, `w=5` & `w=8`, `FP8Dense` & `BF16Dense`) achieved **256 / 256 (`100.0%`, `first_diff=None`)** exact greedy match against `M=1`:

| Mode | Workload | Block `w` | Decode (`tok/s`) | Mean `tau` | Exact Match |
|---|---|---:|---:|---:|---|
| `FP8Dense` | Code | 5 | **215.32** | 3.119 | **256 / 256** |
| `BF16Dense` | Code | 5 | **206.34** | 3.333 | **256 / 256** |
| `FP8Dense` | Code | 8 | **184.76** | 3.700 | **256 / 256** |
| `BF16Dense` | Code | 8 | **181.40** | 3.809 | **256 / 256** |
| `FP8Dense` | Prose | 5 | **149.76** | 2.246 | **256 / 256** |
| `BF16Dense` | Prose | 5 | **128.49** | 2.081 | **256 / 256** |

### 1D. `Inkling-2-Mini` Quality (32 Windows x 512 Tokens = 16,352 Tokens, 100% Data-Free)

| Variant | Footprint (dec GB) | PPL (Ref `5.426-5.431`) | `delta PPL` | KLD vs Ref | Top-1 Agreement |
|---|---:|---:|---:|---:|---:|
| `FP8Dense` | ~18.1 GB | **5.4429** | +0.0172 | **0.006624** | **96.48%** |
| `CPTC-13GB` (Pass 8, native NVFP4 L6..17 + 3b-L11/4b-L12 `s*`) | **13.39 GB** | **5.4728** | +0.0416 | **0.013914** | **95.21%** |
| `CPTC-13GB` (Pass 5b baseline, `L=8`) | 11.68 GB | 5.5192 | +0.0935 | 0.037103 | 91.62% |
| `CPTC-8.3GB` (Pass 8, mixed 2b-L10/3b-L11 `s*`) | **8.37 GB** | **5.8130** | +0.3818 | **0.120073** | **86.78%** |

---

## 2. `Hy4-Flash` (42-Layer LatentMoE + MLA + IHC4 + NGQ2 Engram, PRO 6000)

Resident 3-bit CPTC + NGQ2 Engram (`~59-61 GB` VRAM):

| Context `d` | Pre-Pass 7 | Pass 7 (Split-K MLA + Fused FWHT) | Pass 8 (+ M=1 CUDA Graphs + 12-CTA IHC4 + GPU Engram) | Total Speedup |
|---:|---:|---:|---:|---:|
| 128 | 15.71 tok/s (`63.65 ms`) | 24.02 tok/s (`41.64 ms`) | **50.38 tok/s** (`19.85 ms`) | **3.21x** |
| 4,096 | 10.26 tok/s (`97.47 ms`) | 23.96 tok/s (`41.74 ms`) | **43.03 tok/s** (`23.24 ms`) | **4.19x** |
| 32,768 | -- | 23.90 tok/s (`41.84 ms`) | **41.45 tok/s** (`24.13 ms`) | Flat to 32K |

---

## 3. `Qwen3.8-27B` (64-Layer GDN + Full-Attention Hybrid, PRO 6000)

### 3A. Single-Stream `1A` Decode (Measured Pre-Pass 7 `b3_alu`)

| Variant | `d=128` | `d=4,096` | `d=32,768` | `d=131,072` | Peak VRAM (`d=128` / `131K`) |
|---|---:|---:|---:|---:|---|
| `CPTC-2b` (`r4kv`) | **107.83 tok/s** | 106.37 tok/s | 99.51 tok/s | 81.85 tok/s | 11.58 / 12.24 GB |
| `CPTC-3b` (`r4kv`) | **95.47 tok/s** | 94.34 tok/s | 88.86 tok/s | 74.44 tok/s | 14.44 / 15.09 GB |
| `CPTC-4b` (`r4kv`) | **86.46 tok/s** | 85.51 tok/s | 81.02 tok/s | 68.94 tok/s | 17.29 / 17.94 GB |

### 3B. `Qwen3.8-27B` Quality (32 Windows x 512 Tokens = 16,352 Tokens, 100% Data-Free)

| Variant | PPL (BF16 Ref `6.7537`) | `delta PPL` | KLD vs BF16 | Top-1 Agreement |
|---|---:|---:|---:|---:|
| `CPTC-4b` | **6.9195** | +0.1659 | **0.029975** | **91.76%** |
| `CPTC-3b` | **7.4030** | +0.6493 | **0.094983** | **86.81%** |
| `CPTC-2b` | 10.4792 | +3.7255 | 0.471034 | 71.37% |

---

## 4. `Qwen3.8-Flash-Next` (48-Layer 512-Expert MoE + Sparse-QSA + NGQ2 Engram, PRO 6000)

Measured pre-Pass-8 CUDA-Graph unlock (resident in `46.7-48.0 GB` VRAM):

| Variant | `d=128` | `d=4,096` | `d=32,768` | `d=131,072` | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `mixed-45.45GB` | 29.43 tok/s | 29.14 tok/s | 28.91 tok/s | 29.03 tok/s | 46.67 - 47.96 GB |
| `cptc-3b` | 29.80 tok/s | 29.48 tok/s | 29.26 tok/s | 28.88 tok/s | 46.74 - 47.96 GB |
| `cptc-4b` | 29.63 tok/s | 29.04 tok/s | 29.10 tok/s | 29.15 tok/s | 46.74 - 47.96 GB |

*Pass 8 unlocked M=1 CUDA Graphs for Sparse-QSA + decoupled GPU Engram + single-pass CTA-switched mixed-bit MoE (288 -> 96 launches/tok) + real MTP wiring; verified in unit/GPU kernel tests.*

---

## 5. Core Kernel Microbenchmarks (`sm_120a` Blackwell & Mojo 1.2 CPU)

### Zero-SMEM Pure-ALU `trellis_gemv_v3` (`M=1`, PRO 6000 `sm_120a`)

All three bitwidths (`2b`, `3b`, `4b`) now run zero-SMEM pure-ALU IH4-DP4A kernels (`LDG.128`, 8 CTAs/SM):

| Bitwidth | `4096x4096` | `14336x4096` | `5120x5120` | `17408x5120` | Sum (4 shapes) |
|---|---:|---:|---:|---:|---:|
| `2-bit` (`b2_alu`) | 32.62 us | 32.46 us | 32.28 us | 32.86 us | **130.23 us** |
| `3-bit` (`b3_alu`) | 31.97 us | 32.75 us | 32.66 us | 32.91 us | **130.29 us** |
| `4-bit` (`b4_alu`) | 32.05 us | 32.51 us | 32.34 us | 33.46 us | **130.36 us** |

### Mojo 1.2 CPU SIMD (`mate/libmate.so`, Zero `libmax.so` Dependency)

Measured on x86_64 Linux (AVX2/FMA; AVX-512 VNNI `vpdpbusd.512` cross-compile verified for `icelake-server`):

| Kernel | Before Pass 8 | Pass 8 | Speedup |
|---|---:|---:|---:|
| Register FWHT `512x4096` (`B=64`) | 6.200 ms | **0.905 ms** | **6.85x** |
| Register FWHT `512x4096` (`B=128`) | 6.875 ms | **1.069 ms** | **6.43x** |
| Register FWHT `512x4096` (`B=256`) | 7.353 ms | **1.198 ms** | **6.14x** |
| `down_proj` `2048x18944` (`3b, M=1, 2t`) | 4.980 ms | **4.005 ms** | **1.24x** (zero worker heap allocs) |

---

## 6. `Qwen/Qwen3-8B` v2 Quality & Decode Speed (RTX 5090, `sm_120a`, 32 GB)

Measured on NVIDIA GeForce RTX 5090 (`sm_120a`, 170 SMs, 31.36 GB VRAM, CUDA 12.8, PyTorch 2.8) with sequential GPTAQ asymmetric LDLQ, exact GPU conditional Schur-Hessian `S_gg` scale refit, per-row `svh` balance, lossless `up_proj -> down_proj` AWQ smoothing, per-head V-O Hadamard folding (`R2`), and joint `tile_scales + svh` KL distillation (`steps=12, lr=5e-4`) evaluated on `wikitext-2-raw-v1:test` (32 x 512 = 16,352 tokens, BF16 reference PPL = `11.3825`). Decode speed measured with `FastDecodeRunner` (`R4KV` 4-bit KV cache, CUDA Graphs enabled):

| Variant | Config (`L`, `B`) | WT-2 PPL (`delta PPL`) | KLD (top-64) | Top-1 | `d=128` (`tok/s`) | `d=32,768` (`tok/s`) | Peak VRAM (`d=128` / `d=32K`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `CPTC-4b` (v2-MAX) | `L=10, B=64` | **11.4499** (**+0.0674**) | **0.043230** | **92.29%** | -- | -- | 6.84 GB (eval) |
| `CPTC-4b` (fast path) | `L=10, B=128` | 11.5811 (+0.1986)* | 0.047966* | 91.73%* | **223.15** (4.481 ms/tok) | **148.40** (6.738 ms/tok) | **6.36 GB** / 13.52 GB |
| `CPTC-4b` (deep trellis) | `L=12, B=128` | 11.5091 (+0.1266) | 0.047277 | 91.84% | 172.72 (5.790 ms/tok) | 123.97 (8.066 ms/tok) | **6.36 GB** / 13.52 GB |
| `CPTC-3b` | `L=11, B=128` | **11.9132** (+0.5307) | **0.156078** | **85.21%** | 168.45 (5.936 ms/tok) | 120.13 (8.324 ms/tok) | **5.58 GB** / 12.75 GB |
| `CPTC-2b` (v2-MAX) | `L=10, B=64` | **14.9323** (+3.5498) | **0.563943** | **72.58%** | -- | -- | 5.22 GB (eval) |
| `CPTC-2b` (fast path) | `L=10, B=128` | 15.1109 (+3.7284) | 0.583872 | 72.12% | **354.84** (2.818 ms/tok) | **194.36** (5.145 ms/tok) | **4.78 GB** / 11.94 GB |

*Note: `CPTC-4b (L=10, B=128)` quality row shows pre-tune sequential GPTAQ (`90.6s` total quantize time); `CPTC-4b (L=10, B=64)` achieves `+0.0674` PPL delta vs BF16 in `104.6s` quantize + `85.3s` tune; `trellis6 L=12` CUDA `lm_head` encoding achieves `0.02094` relative L2 error.*

