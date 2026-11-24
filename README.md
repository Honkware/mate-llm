# loom

`loom` is a Mojo-backed quantization, fine-tuning, and compressed-space inference library for large language models. It combines CPTC-TQIR trellis weight quantization (2 to 4 bits per weight), zero-materialization Trellis-QLoRA training with fused PyTorch autograd ops, adaptive 3-bit IsoQuant KV caching, role-based MoE compression, and pure-Python GGUF v2/v3 import.

## Install and build

Requires Python 3.11+ and the Mojo 1.2+ compiler on `PATH` or inside the active virtual environment.

```bash
pip install -e ".[hf,dev]"
```

`loom/libloom.so` builds automatically from `mojo/abi.mojo` on first import. To build the shared library or standalone native benchmarker manually:

```bash
mojo build --emit shared-lib -O3 -I mojo mojo/abi.mojo -o loom/libloom.so
mojo build -O3 -I mojo mojo/bench.mojo -o mojo/loom_bench
```

## Architecture

| Subsystem | Design | Core files |
|---|---|---|
| CPTC-TQIR weights | Adaptive 128- or 64-dim signed FWHT rotation, 256-weight subspace-aligned tiles (`2x128` or `4x64`), 64-entry symmetric triangular-law Gaussian LUT (E2M5 / INT8), SIMD Viterbi encoder with optional beam pruning, zero-materialization FP32/INT8 forward kernels, and pluggable `TrellisCodec` protocol (with an EXL3/QTIP 1MAD comparison codec). | `mojo/cptc.mojo`, `mojo/hadamard.mojo`, `mojo/gemm.mojo`, `loom/cptc.py`, `loom/quantize.py`, `loom/linear.py`, `loom/exl3_codec.py` |
| Trellis-QLoRA training | Frozen 2-4 bit base weights with tile-transposed backward `dX` kernel, trainable low-rank LoRA adapters, and fused Mojo autograd ops for RMSNorm, RoPE, SwiGLU, and chunked cross-entropy (with native/chunked PyTorch GPU fallbacks). | `mojo/gemm.mojo`, `mojo/fused_ops.mojo`, `max_ops/loom_ops.mojo`, `loom/linear.py`, `loom/fused.py`, `loom/hf.py` |
| 3-bit IsoQuant KV and MoE | FWHT + block-diagonal SO(4) quaternion rotation into 3-bit Lloyd-Max KV storage (`48 bytes + 4-byte FP32 norm` vs `256 bytes` FP16 at `d=128`) with compressed-space decode attention, adaptive FP16-to-3-bit promotion, role-based MoE (2-bit routed, 3-4 bit dense, 8-bit shared INT8), and an auto-bypass LRU Safetensors expert pager. | `mojo/isoquant.mojo`, `max_ops/loom_ops.mojo`, `loom/kv_cache.py`, `loom/moe.py` |
| Checkpoints and GGUF import | Safetensors serialization for packed trellis layers, adapters, and extra tensors, plus a pure-Python GGUF v2/v3 reader and converter (little- and big-endian). | `loom/quantize.py`, `loom/gguf_import.py`, `loom/cli.py` |

## CLI

Quantize a GGUF v2/v3 file or Hugging Face model to a loom `.safetensors` checkpoint, inspect a checkpoint, or run native Mojo kernel benchmarks:

```bash
# Quantize a GGUF file directly
loom quantize model.gguf -o model-3b.safetensors --bits 3 --routed-bits 2 --depth 10 --beam 0

# Quantize a Hugging Face model ID or local directory (requires loom-quant[hf])
loom quantize HuggingFaceTB/SmolLM2-135M -o smollm2-3b.safetensors --bits 3 --depth 10

# Inspect layer counts, bitwidth, compressed size, and metadata
loom inspect model-3b.safetensors

# Run native Mojo kernel microbenchmarks
loom bench
```

## Python usage

Quantize a PyTorch or Hugging Face model, attach Trellis-QLoRA adapters, and export to Safetensors:

```python
import torch
from transformers import AutoModelForCausalLM

from loom import RoleQuantPolicy, attach_trellis_qlora, export_quantized_model, quantize_model

model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M", dtype=torch.float32)
policy = RoleQuantPolicy(dense_bits=3, routed_expert_bits=2, shared_expert_bits=8, trellis_depth=10)

# Pass mode="ldlq" with calibration_batches for Hessian-aware quantization.
report = quantize_model(model, policy=policy, mode="mse")
trainable, base_bytes = attach_trellis_qlora(model, r=8, alpha=16.0)
export_quantized_model(model, "smollm2-3b-qlora.safetensors")
```

Convert a GGUF v2/v3 checkpoint directly in Python:

```python
from loom import RoleQuantPolicy, quantize_gguf_to_loom

policy = RoleQuantPolicy(dense_bits=3, routed_expert_bits=2, trellis_depth=10)
report = quantize_gguf_to_loom("model.gguf", "model-3b.safetensors", policy=policy)
```

Use the 3-bit IsoQuant KV cache for batched GQA decode attention (set `fp16_token_budget > 0` to keep short contexts in FP16 and promote automatically once `seq_len` exceeds the budget):

```python
import torch
from loom import IsoQuantKVCache

cache = IsoQuantKVCache(
    n_kv_heads=2,
    head_dim=128,
    max_seq_len=4096,
    batch_size=1,
    fp16_token_budget=512,
)
cache.append(torch.randn(512, 2, 128), torch.randn(512, 2, 128))
out = cache.decode_attention(torch.randn(8, 128))
```

## Benchmarks

All numbers below were measured on an `x86_64` Linux VM (2 vCPUs, AVX2 8-wide float32, Mojo 1.2.0, PyTorch 2.15.0+cpu).

### Native Mojo kernels (`loom bench`)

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

Head-to-head on identical tiles (`loom.compare_cptc_vs_qtip`), CPTC-TQIR beats the lookup-free EXL3/QTIP 1MAD codec at every tested bitwidth and depth (`+0.074` eff_bits at `K=2, L=12`; `+0.058` at `K=3, L=12`; `+0.096` at `K=4, L=12`).

### Hugging Face `SmolLM2-135M` quantization and Trellis-QLoRA

4 leading decoder blocks (`benchmarks/bench_hf_model.py`, `mode=ldlq`, `L=10`, adaptive `B=64` subspaces for `hidden_size=576`):

| Model variant | Storage (bpw) | Weight mem | PPL (ref 412.165) | KL vs FP32 | Quant time |
|---|---:|---:|---:|---:|---:|
| NF4 baseline (`blk=64`) | 4.50 | 7.59 MB | 436.865 | 0.09980 | - |
| `loom` 4-bit LDLQ | 4.14 | 6.98 MB (-8.1%) | 417.956 | 0.03272 | 45.1 s |
| `loom` 3-bit LDLQ | 3.14 | 5.29 MB (-30.3%) | 489.480 | 0.14199 | 9.0 s |

Trellis-QLoRA vs NF4 QLoRA (`benchmarks/bench_qlora_compare.py`, LoRA `r=8`, `alpha=16`, `L=10`):

| Suite & method | Base weight mem | BPW | vs NF4 | Loss (step 1 -> N) | ms/step |
|---|---:|---:|---:|---|---:|
| Synthetic 4-layer Llama (25 steps): NF4 | 1.41 MB | 4.50 | baseline | 6.3170 -> 1.8097 | 54.22 |
| Synthetic 4-layer Llama (25 steps): `loom` 3-bit | 0.99 MB | 3.16 | -29.9% | 6.2852 -> 1.7487 | 70.31 |
| Synthetic 4-layer Llama (25 steps): `loom` 2-bit | 0.67 MB | 2.16 | -52.1% | 6.3256 -> 1.7892 | 71.28 |
| `SmolLM2-135M` (2 blocks, 5 steps): NF4 | 3.80 MB | 4.50 | baseline | 6.0902 -> 5.0473 | 3276.97 |
| `SmolLM2-135M` (2 blocks, 5 steps): `loom` 3-bit | 2.65 MB | 3.14 | -30.3% | 6.2194 -> 5.1315 | 2874.90 |
| `SmolLM2-135M` (2 blocks, 5 steps): `loom` 2-bit | 1.80 MB | 2.14 | -52.5% | 6.7314 -> 4.9642 | 2852.13 |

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

### NVIDIA L4 GPU verification (`notebooks/colab_gpu_verify.ipynb`)

Measured on an NVIDIA L4 (`sm_89`, 24 GB VRAM, CUDA 13.0, driver 580.82.07, PyTorch 2.14.1+cu130, Modular MAX 26.7.0; `49/49` pytest passing with zero skips).

`TrellisLinear` 3-bit (`L=10`, batch `M=32`) steady-state GPU latency and temporary VRAM delta vs CPU `libloom.so`:

| Layer / backend | Packed vs FP16 | Fwd err | Bwd err | Fwd ms | Fwd+Bwd ms | Peak VRAM delta |
|---|---|---:|---:|---:|---:|---:|
| `1024->2048` (`B=128`): PyTorch CUDA fallback | 801 KB vs 4096 KB | `7.15e-7` | `2.07e-6` | 29.131 | 49.359 | 5.95 MB |
| `1024->2048` (`B=128`): MAX Mojo GPU op | 801 KB vs 4096 KB | `7.15e-7` | `9.69e-7` | 2.829 | 4.294 | 0.50 MB |
| `576->1536` (`B=64`): PyTorch CUDA fallback | 338 KB vs 1728 KB | `7.15e-7` | `2.86e-6` | 17.501 | 33.731 | 3.40 MB |
| `576->1536` (`B=64`): MAX Mojo GPU op | 338 KB vs 1728 KB | `7.15e-7` | `3.34e-6` | 1.821 | 2.504 | 0.33 MB |

Batched GQA 3-bit `IsoQuantKVCache` on L4 (`16 Q / 4 KV`, `d=128`, `T=2048`): `7.64e-8` max diff vs CPU, `2.586 ms` latency (including host-to-device copy of packed KV), `4.88x` compression vs FP16.

Full 30-layer `SmolLM2-135M` on L4 (`L=10`, all 210 decoder linears; reference FP32 PPL `412.170`):

| Variant | Storage (bpw) | Weight mem | PPL | KL vs FP32 | Peak QLoRA VRAM (10 steps, `r=8`) |
|---|---:|---:|---:|---:|---:|
| NF4 (`blk=64`) | 4.50 | 56.95 MB | 565.880 | 0.55973 | 724.0 MB (loss `6.56 -> 0.19`) |
| `loom` 4-bit LDLQ | 4.14 | 52.36 MB (-8.1%) | 448.057 | 0.24103 | - |
| `loom` 3-bit LDLQ / QLoRA | 3.14 | 39.71 MB (-30.3%) | 807.479 | 0.66514 | 285.3 MB (-60.6%, loss `7.57 -> 0.25`) |
| `loom` 2-bit QLoRA | 2.14 | 27.05 MB (-52.5%) | - | - | 272.7 MB (-62.3%, loss `11.57 -> 0.28`) |

Reproduce any table from the repository root:

```bash
pytest
loom bench
python benchmarks/bench_gaussian.py
python benchmarks/bench_qlora_compare.py
python benchmarks/bench_qlora_compare.py --mode hf --hf-layers 2 --steps 5 --depth 10
python benchmarks/bench_hf_model.py --model HuggingFaceTB/SmolLM2-135M --layers 4 --bits 4 --depth 10 --mode ldlq --steps 6
python benchmarks/bench_moe_kv.py
```

## Scope and design notes

### CPU C-ABI, MAX GPU ops, and PyTorch GPU fallback

CPU execution runs through `loom/libloom.so` compiled from `mojo/abi.mojo` with no Modular MAX runtime required, and offline CPTC tile encoding scales across CPU cores (`LOOM_NUM_THREADS`, defaulting to `os.cpu_count()`). On CUDA, ROCm, or Metal tensors, `TrellisLinear` (forward and backward `dX` for both `subspace_dim=64` and `subspace_dim=128`) and batched GQA `IsoQuantKVCache` (`padded_dim <= 256`) dispatch to `max_ops/loom_ops.mojo` when Modular MAX 26.7 (`max.experimental.torch.CustomOpLibrary`) is installed (set `LOOM_DISABLE_MAX_OPS=1` to force the fallback path). When MAX is absent, `TrellisLinear` uses an on-device chunked PyTorch fallback that decodes 64 output rows at a time without materializing the full weight matrix, and fused training ops (`FusedRMSNorm`, `fused_rope`, `fused_swiglu`, `fused_chunked_cross_entropy`) run native or chunked PyTorch device paths. GPU verification and multi-model Colab benchmark notebooks live in `notebooks/colab_gpu_verify.ipynb` and `notebooks/colab_flagship_bench.ipynb`.

### IsoQuant KV throughput trade-off

3-bit IsoQuant reduces KV storage by up to 4.9x relative to FP16, which helps when long context windows or high concurrency are memory-bound. `IsoQuantKVCache` supports `batch_size >= 1`, GQA, arbitrary `head_dim` (zero-padded internally to the next power of 2 >= 8), and an optional `fp16_token_budget` that stays in dense FP16 until `seq_len` crosses the threshold. When `fp16_token_budget=0` and an FP16 KV cache already fits in memory, rotating queries and unpacking 3-bit blocks adds compute overhead per token relative to dense FP16 attention.

### GGUF reader coverage

`loom/gguf_import.py` parses little-endian and big-endian GGUF v2/v3 metadata and decodes all 36 active GGML tensor types from `ggml.h` with zero extra dependencies: scalar `F32`, `F16`, `BF16`, `F64`, `F8_E4M3`, and `I8`/`I16`/`I32`/`I64`; legacy and 1-2 bit `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `Q1_0`, and `Q2_0`; K-quants `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, and `Q8_K`; importance quants `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, and `IQ4_XS`; ternary `TQ1_0` and `TQ2_0`; and microscaling `MXFP4` and `NVFP4`. Only removed legacy types (such as `Q4_2`, `Q4_3`, and repacked `Q4_0_4_4`) or unknown future type IDs raise `NotImplementedError`. GGUF import quantizes in data-free `mse` mode because GGUF files store static weights without a calibration forward graph for LDLQ Hessians.

### Bitwidth bounds and subspace sizing

CPTC-TQIR supports `bits` in `[1, 6]` and `trellis_depth` in `[6, 16]`. `choose_subspace_dim` picks `B=128` (`2x128` tiles) when `in_features % 128 == 0` and `B=64` (`4x64` tiles) otherwise, eliminating padding overhead on 64-aligned models like `SmolLM2-135M`. Dimensions not divisible by 64 are zero-padded to the next multiple of 64.

## License

Apache-2.0. See `LICENSE`.
