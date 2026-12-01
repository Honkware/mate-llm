# MATE Benchmarks

All numbers below are measured directly from live GPU and CPU runs on NVIDIA RTX PRO 6000 Blackwell (`sm_120a`, 188 SMs, 96 GB VRAM, CUDA 13.0, PyTorch 2.14+), NVIDIA L4 Ada (`sm_89`, 24 GB VRAM), NVIDIA GeForce RTX 5090 (`sm_120a`, 32 GB VRAM), and x86_64 Linux CPU (Mojo 1.2.0, AVX2).

Every table explicitly distinguishes:
- Weight precision (`BF16Dense` lossless dense + native NVFP4/MXFP8 MoE vs `FP8Dense` rowwise FP8 dense vs `CPTC` 2b/3b/4b trellis weights with BF16 `lm_head`).
- Throughput basis (decode-only sustained `tok/s`, end-to-end `prefill + decode` wall-clock `tok/s`, and per-step peak `tok/s` measured with non-blocking CUDA events).
- Quality evaluation (`wikitext-2-raw-v1:test` at `seq_len=2048` across 100 windows, KLD vs BF16 reference, and top-1 agreement; 256-token greedy exact-match verification for speculative decode).

---

## 1. Dense & Hybrid Models (2-to-4 Bit CPTC-TQIR, PRO 6000 `sm_120a`)

All checkpoints below use uniform `4b`/`3b`/`2b` CPTC-TQIR (`L=10, B=64`, double-sided randomized Hadamard rotation, curvature-weighted Viterbi, per-head V-O Hadamard folding `R2` on standard attention, lossless MLP AWQ smoothing, pure-KL tile-scale distillation, BF16 `lm_head`). Single-stream decode runs with `R4KV` 4-bit KV cache and CUDA Graphs.

### 1A. `Qwen/Qwen3-8B` (BF16 Ref `9.5705` PPL at `seq_len=2048`)

| Variant | Size | WT-2 PPL (`delta`) | KLD | Top-1 | `d=128` (`tok/s`) | `d=4,096` (`tok/s`) | `d=32,768` (`tok/s`) | Peak VRAM (`128` / `32K`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `CPTC-4b` | 5.67 GiB | **9.581** (+0.11%) | **0.0315** | **93.23%** | **196.2** | 155.1 | **123.6** | 5.88 / 7.36 GB |
| `CPTC-3b` | 4.86 GiB | **10.009** (+4.58%) | **0.1119** | **87.29%** | **244.9** | 180.9 | **142.2** | 5.19 / 6.67 GB |
| `CPTC-2b` | 4.05 GiB | **11.857** (+23.89%) | **0.3980** | **76.91%** | **285.6** | 202.3 | **154.4** | 4.51 / 5.99 GB |

Batched ragged decode on `Qwen3-8B` `CPTC-4b` (`d=128`, `R4KV`):
- `B=16`: **478.67 tok/s** (`29.92 tok/s` per user, `7.48 GB` peak VRAM)
- `B=48`: **803.08 tok/s** (`16.73 tok/s` per user, `8.73 GB` peak VRAM)

### 1B. `meta-llama/Llama-3.1-8B-Instruct` (BF16 Ref `7.2172` PPL at `seq_len=2048`)

| Variant | Size | WT-2 PPL (`delta`) | KLD | Top-1 | `d=128` (`tok/s`) | `d=4,096` (`tok/s`) | `d=32,768` (`tok/s`) | Peak VRAM (`128` / `32K`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `CPTC-4b` | 5.33 GiB | **7.378** (+2.23%) | **0.0277** | **93.13%** | **208.4** | 163.8 | **134.2** | 5.91 / 7.25 GB |
| `CPTC-3b` | 4.52 GiB | **7.895** (+9.38%) | **0.1035** | **86.87%** | **263.3** | 196.5 | **155.6** | 5.22 / 6.56 GB |
| `CPTC-2b` | 3.70 GiB | **11.002** (+52.43%) | **0.4850** | **73.34%** | **313.1** | 223.4 | **171.0** | 4.53 / 5.87 GB |

### 1C. `Qwen/Qwen3-14B` (BF16 Ref `8.4506` PPL at `seq_len=2048`)

| Variant | Size | WT-2 PPL (`delta`) | KLD | Top-1 | `d=128` (`tok/s`) | `d=4,096` (`tok/s`) | `d=32,768` (`tok/s`) | Peak VRAM (`128` / `32K`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `CPTC-4b` | 9.26 GiB | **8.505** (+0.65%) | **0.0231** | **94.08%** | **124.2** | 100.3 | **95.1** | 10.18 / 11.82 GB |
| `CPTC-3b` | 7.72 GiB | **8.774** (+3.82%) | **0.0826** | **89.34%** | **157.1** | 122.0 | **113.2** | 8.77 / 10.38 GB |
| `CPTC-2b` | 6.19 GiB | **10.341** (+22.37%) | **0.3490** | **78.33%** | **189.4** | 138.5 | **128.3** | 7.30 / 8.84 GB |

### 1D. `google/gemma-4-12B-it` (BF16 Ref `13.2954` PPL at `seq_len=2048`, Sliding + Global Hybrid)

Measured with fused double-Hadamard sibling projections in `HybridFastDecodeRunner` (`R4KV`, CUDA Graphs):

| Variant | Size | WT-2 PPL (`delta`) | KLD | Top-1 | `d=128` (`tok/s`) | `d=4,096` (`tok/s`) | `d=32,768` (`tok/s`) | Peak VRAM (`128` / `32K`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `CPTC-4b` | 7.15 GiB | **13.283** (-0.09%) | **0.0682** | **90.97%** | **113.8** | 83.6 | **78.9** | 9.52 / 9.90 GB |
| `CPTC-3b` | 5.88 GiB | **14.011** (+5.38%) | **0.1704** | **85.79%** | **142.0** | 97.6 | **89.9** | 8.47 / 8.77 GB |
| `CPTC-2b` | 4.61 GiB | **18.504** (+39.17%) | **0.6316** | **72.47%** | **163.9** | 106.4 | **98.4** | 7.17 / 7.55 GB |

### 1E. `Qwen3.8-27B` (64-Layer GDN + Full-Attention Hybrid, BF16 Ref `6.7627` PPL at `seq_len=2048`)

Measured with fused double-Hadamard sibling projections in `HybridFastDecodeRunner` (`R4KV`, CUDA Graphs):

| Variant | Size | WT-2 PPL (`delta`) | KLD | Top-1 | `d=128` (`tok/s`) | `d=4,096` (`tok/s`) | `d=32,768` (`tok/s`) | `d=131,072` (`tok/s`) | Peak VRAM (`128` / `131K`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `CPTC-4b` | 16.50 GiB | **6.714** (-0.72%) | **0.0245** | **94.25%** | **64.8** | 61.5 | **60.3** | **51.7** | 16.85 / 19.22 GB |
| `CPTC-3b` | 13.67 GiB | **6.922** (+2.36%) | **0.0662** | **90.03%** | **80.6** | 75.6 | **73.9** | **61.6** | 14.07 / 16.46 GB |
| `CPTC-2b` | 10.84 GiB | **7.923** (+17.16%) | **0.2392** | **81.29%** | **96.2** | 89.5 | **87.0** | **70.5** | 11.36 / 13.74 GB |

---

## 2. NVIDIA L4 Ada (`sm_89`, 24 GB) & RTX 5090 (`sm_120a`, 32 GB)

### 2A. `Qwen/Qwen3-8B` on NVIDIA L4 (`sm_89`, 24 GB)

Evaluated on `wikitext-2-raw-v1:test` (`seq_len=512`, BF16 reference `11.3693`) with `FastDecodeRunner` (`R4KV`, CUDA Graphs):

| Variant | WT-2 PPL (512) | KLD | Top-1 | `d=128` (`tok/s`) | `d=32,768` (`tok/s`) | Peak VRAM (`128` / `32K`) |
|---|---:|---:|---:|---:|---:|---|
| `CPTC-4b` | **11.4384** | **0.0440** | **92.10%** | **45.82** | **33.07** | 6.36 / 7.75 GB |
| `CPTC-3b` | **11.7486** | **0.1269** | **86.72%** | **53.66** | **36.54** | 5.57 / 6.98 GB |
| `CPTC-2b` | **14.2892** | **0.4577** | **75.43%** | **67.67** | **42.46** | 4.78 / 6.17 GB |

### 2B. `Qwen/Qwen3-8B` on RTX 5090 (`sm_120a`, 32 GB, Single-Sided Fast Path)

Measured on NVIDIA GeForce RTX 5090 (`sm_120a`, 170 SMs, 31.36 GB VRAM, `L=10, B=128`, `FastDecodeRunner`, `R4KV`, CUDA Graphs):

| Variant | `d=128` (`tok/s`) | `d=32,768` (`tok/s`) | Peak VRAM (`128` / `32K`) |
|---|---:|---:|---|
| `CPTC-4b` (`L=10, B=128`) | **223.15** (4.481 ms/tok) | **148.40** (6.738 ms/tok) | 6.36 / 13.52 GB |
| `CPTC-3b` (`L=11, B=128`) | **168.45** (5.936 ms/tok) | **120.13** (8.324 ms/tok) | 5.58 / 12.75 GB |
| `CPTC-2b` (`L=10, B=128`) | **354.84** (2.818 ms/tok) | **194.36** (5.145 ms/tok) | 4.78 / 11.94 GB |

---

## 3. `Inkling-2-Mini` (Looped MoE, PRO 6000 `sm_120a`)

### 3A. Batched Speculative Decode (`B=48` and `B=64`, Native DSpark Drafter)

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

*Note: E2E and Peak Step rows marked with `*` were measured with per-step CUDA-event instrumentation enabled (`6,629.86` FP8 / `6,424.67` BF16 decode sustained with event tracking; `6,728.60` / `6,514.88` without event tracking).*

### 3B. Single-Stream `1A` and Long Context (Up to 1,048,576 Tokens)

| Precision | Context `d` | Global KV Mode | Decode (`tok/s`) | `ms/tok` | Peak VRAM |
|---|---:|---|---:|---:|---:|
| `FP8Dense` (PDL) | 128 | `r4kv` | **162.79** | 6.143 | 19.95 GB |
| `FP8Dense` | 4,096 | `r4kv` | **143.57** | 6.965 | 20.00 GB |
| `FP8Dense` | 32,768 | `r4kv` | **132.35** | 7.556 | 21.84 GB |
| `FP8Dense` | 260,096 | `fp8` | **94.01** | 10.637 | 24.84 GB |
| `FP8Dense` | 260,096 | `r4kv` | **92.68** | 10.790 | 24.84 GB |
| `FP8Dense` (`embed_offload_cpu`) | **1,048,576** | `r4k_r2v` | **54.00** | 18.519 | **23.04 GB** |
| `FP8Dense` | **1,048,576** | `r4kv` | **52.70** | 18.974 | 27.71 GB |
| `BF16Dense` (lossless) | 128 | `bf16` | **138.15** | 7.239 | 19.41 GB |
| `BF16Dense` (lossless) | 260,096 | `r4kv` | **84.05** | 11.898 | **21.70 GB** |

### 3C. Single-Stream `1B` Greedy Exact-Match Parity (256 Tokens, Zero Drift)

All tested cells (prose & code, `w=5` & `w=8`, `FP8Dense` & `BF16Dense`) achieved **256 / 256 (`100.0%`, `first_diff=None`)** exact greedy match against `M=1`:

| Mode | Workload | Block `w` | Decode (`tok/s`) | Mean `tau` | Exact Match |
|---|---|---:|---:|---:|---|
| `FP8Dense` | Code | 5 | **215.32** | 3.119 | **256 / 256** |
| `BF16Dense` | Code | 5 | **206.34** | 3.333 | **256 / 256** |
| `FP8Dense` | Code | 8 | **184.76** | 3.700 | **256 / 256** |
| `BF16Dense` | Code | 8 | **181.40** | 3.809 | **256 / 256** |
| `FP8Dense` | Prose | 5 | **149.76** | 2.246 | **256 / 256** |
| `BF16Dense` | Prose | 5 | **128.49** | 2.081 | **256 / 256** |

### 3D. `Inkling-2-Mini` Quality (32 Windows x 512 Tokens = 16,352 Tokens, Data-Free)

| Variant | File Size | PPL (Ref `5.426-5.431`) | `delta PPL` | KLD vs Ref | Top-1 Agreement |
|---|---:|---:|---:|---:|---:|
| `FP8Dense` | ~18.1 GiB | **5.4429** | +0.0172 | **0.006624** | **96.48%** |
| `CPTC-13GB` (native NVFP4 L6..17 + 3b/4b CPTC) | **13.09 GiB** | **5.4728** | +0.0416 | **0.013914** | **95.21%** |
| `CPTC-8.3GB` (mixed 2b/3b CPTC) | **7.82 GiB** | **5.8130** | +0.3818 | **0.120073** | **86.78%** |

---

## 4. `Hy4-Flash` & `Qwen3.8-Flash-Next` (Frontier MoE, PRO 6000)

### 4A. `Hy4-Flash` (42-Layer LatentMoE + MLA + IHC4 + NGQ2 Engram)

Resident 3-bit CPTC + NGQ2 Engram (`58.71 GB` VRAM, M=1 CUDA Graphs + Split-K MLA + 12-CTA IHC4 + GPU Engram):

| Context `d` | Decode (`tok/s`) | `ms/tok` |
|---:|---:|---:|
| 128 | **50.38** | 19.85 |
| 4,096 | **43.03** | 23.24 |
| 32,768 | **41.45** | 24.13 |

### 4B. `Qwen3.8-Flash-Next` (48-Layer 512-Expert MoE + Sparse-QSA + NGQ2 Engram)

Resident in `43.2-48.0 GB` VRAM:

| Variant | `d=128` | `d=4,096` | `d=32,768` | `d=131,072` | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `mixed-45GB` | 29.43 tok/s | 29.14 tok/s | 28.91 tok/s | 29.03 tok/s | 43.17 - 47.96 GB |
| `cptc-3b` | 29.80 tok/s | 29.48 tok/s | 29.26 tok/s | 28.88 tok/s | 46.74 - 47.96 GB |
| `cptc-4b` | 29.63 tok/s | 29.04 tok/s | 29.10 tok/s | 29.15 tok/s | 46.74 - 47.96 GB |

---

## 5. Core Kernel Microbenchmarks (`sm_120a` Blackwell & Mojo 1.2 CPU)

### Zero-SMEM Pure-ALU `trellis_gemv_v3` (`M=1`, PRO 6000 `sm_120a`)

All three bitwidths (`2b`, `3b`, `4b`) run zero-SMEM pure-ALU IH4-DP4A kernels (`LDG.128`, 8 CTAs/SM):

| Bitwidth | `4096x4096` | `14336x4096` | `5120x5120` | `17408x5120` | Sum (4 shapes) |
|---|---:|---:|---:|---:|---:|
| `2-bit` (`b2_alu`) | 32.62 us | 32.46 us | 32.28 us | 32.86 us | **130.23 us** |
| `3-bit` (`b3_alu`) | 31.97 us | 32.75 us | 32.66 us | 32.91 us | **130.29 us** |
| `4-bit` (`b4_alu`) | 32.05 us | 32.51 us | 32.34 us | 33.46 us | **130.36 us** |

### Mojo 1.2 CPU SIMD (`mate/libmate.so`, Zero `libmax.so` Dependency)

Measured on x86_64 Linux (AVX2/FMA; AVX-512 VNNI `vpdpbusd.512` cross-compile verified for `icelake-server`):

| Kernel | Baseline | Register-Blocked SIMD | Speedup |
|---|---:|---:|---:|
| Register FWHT `512x4096` (`B=64`) | 6.200 ms | **0.905 ms** | **6.85x** |
| Register FWHT `512x4096` (`B=128`) | 6.875 ms | **1.069 ms** | **6.43x** |
| Register FWHT `512x4096` (`B=256`) | 7.353 ms | **1.198 ms** | **6.14x** |
| `down_proj` `2048x18944` (`3b, M=1, 2t`) | 4.980 ms | **4.005 ms** | **1.24x** |
