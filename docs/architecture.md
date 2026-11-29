# Architecture

MATE (Memory-Aligned Trellis Engine) is a quantization, kernel, and serving runtime built around three components:

1. **Apache-2.0 Mojo 1.2 native library (`mate/libmate.so`)**: AVX-512 VNNI / NEON CPU kernels, trellis Viterbi quantizer, Hadamard transforms, and lock-free suffix matching with zero `libmax.so` dependency.
2. **Native CUDA extension (`mate/csrc/`)**: compiled for Ada (`sm_89`) and Blackwell (`sm_120a`), covering CPTC-TQIR GEMV/GEMM, native zero-copy NVFP4/MXFP8 grouped MoE, R4KV/E8/Sparse-MLA compressed KV attention, Gated DeltaNet (GDN) TreeWY recurrence, Inkling looped control + dynamic causal conv4, and 3-tier Doorbell MoE offload.
3. **Python serving and verification runtime (`mate/`)**: `FastDecodeRunner`, `HybridFastDecodeRunner`, lossless speculative decoding, continuous batching (`ForeSparkBatchScheduler`), hardware auto-fit (`mate/auto_fit.py`), and headless OpenAI + Anthropic HTTP serving (`mate/server.py`, `mate/anthropic_api.py`).

## Repository Layout

```text
mate/
  mojo/                  Mojo 1.2 source compiled into mate/libmate.so
  csrc/
    mate_cuda_kernels.cu Core CPTC dequant, Hadamard, and fused utility kernels
    mate_gemv_v3.cu      M=1 warp-cooperative CPTC GEMV
    mate_t2tc.cu         T2TC fused 2/3/4-bit Tensor-Core GEMM
    mate_e8_v3.cu        E8 nested-lattice KV compression kernels
    mate_r4kv.cu         R4KV 4-bit paged/static KV attention + Inkling attn + dyn_conv4
    mate_gdn.cu          Gated DeltaNet (GDN) TreeWY commit + H2-FP8 state kernels
    mate_moe_gemv.cu     Packed CPTC trellis MoE GEMV
    mate_nvfp4_moe.cu    Native zero-copy NVFP4 and MXFP8 grouped MoE (M=1, M<=8, M>=9 TC)
    mate_hyper_res.cu    mHC / Hyper-Res / Inkling looped control and block attention residual
    mate_sparse_r4kv.cu  Sparse QSA and FP4-MLA latent KV kernels
    mate_screened_head.cu Screened LM-head top-k projection
    mate_doorbell_moe.cu 3-tier VRAM/RAM/NVMe pinned-DMA expert offload
    runtime/             Bare-metal C++20 mate-serve binary and libmate_runtime.so (mmap, BPE/Unigram, Jinja2, epoll HTTP/SSE)
  cuda_ext/              PyTorch custom_op wrappers and prebuilt/JIT loader
  hybrid_decode.py       Unified decode/verify/prefill runner for hybrid GDN, MoE, and looped models
  inkling_mtp.py         Pretrained DFlare + Markov Head drafter for Inkling-2-Mini (mtp.safetensors)
  speculative.py         Lossless chain/tree verification, Joint Block Verification, DFlash-2, router
  auto_fit.py            Offline hardware memory planner (mate fit / mate run)
  stream_parser.py       Incremental think/tool-call streaming FSM
  anthropic_api.py       Anthropic /v1/messages translator and SSE emitter
  server.py              Headless HTTP server and ForeSparkBatchScheduler
```

## Weight Formats and Quantization

### CPTC-TQIR (Cache-Aligned Packed Trellis Coding)

Weights undergo randomized Walsh-Hadamard preconditioning (`H W H^T` or `U W V^T` with `--double-hadamard`) followed by exact or beamed Viterbi trellis encoding (`L in [6, 16]`, 2/3/4-bit rates). Blocks are packed in cache-line-aligned tiles so both CPU AVX-512 VNNI (`mate/libmate.so`) and CUDA (`mate_gemv_v3.cu`, `mate_t2tc.cu`) decode directly in registers without materializing full BF16 matrices at `M=1`.

### Native Zero-Copy NVFP4 and MXFP8 MoE

Models published in native FP4/FP8 (such as `thinkingmachines/Inkling-2-Mini`, which ships layers `0..19` in NVFP4 with `amax / outer_scale_denominator` scales and layers `20..23` in 2D `[32, 32]` MXFP8 with `ue8m0` scales) execute directly on their native packed tensors via `mate/csrc/mate_nvfp4_moe.cu` with zero dequantization copy:

- **`M == 1` (single-stream decode):** fused gate+up+activation kernel followed by a 2-row warp-parallel down+PSR reduce kernel with Blackwell `sm_120a` programmatic dependent launch (PDL).
- **`2 <= M <= 8` (speculative verify):** FP32-intermediate zero-idle-lane grouped kernel that preserves numerical parity with `M == 1` (`< 5e-4` max error) so greedy speculative verification matches plain decode.
- **`M >= 9` (batched decode / prefill):** software-pipelined Swap-AB `mma.sync.aligned.m16n8k16` BF16 Tensor-Core grouped kernel over active experts only.

All three paths support deterministic Per-Expert Slot Reduction (PSR) so outputs are invariant to top-k expert ordering.

## Long-Context KV Cache and Hybrid Recurrence

- **R4KV (`mate_r4kv.cu`):** 4-bit Hadamard-rotated KV compression (`~3.56x` memory reduction over FP16) supporting both static ring caches and paged slab caches for `B >= 8` batched decode. Includes fused `inkling_dyn_conv4` (4-tap dynamic causal convolution with in-kernel history ring update for O(1) speculative rollback) and fused split-K relative-bias Inkling attention (`r4kv_inkling_decode_attn`).
- **E8 and Sparse/MLA KV (`mate_e8_v3.cu`, `mate_sparse_r4kv.cu`):** optional 3.0-4.0 bpw E8 nested-lattice KV compression, top-k sparse QSA attention, and FP4-quantized MLA latent caches (`512 B/tok`).
- **Gated DeltaNet (`mate_gdn.cu`):** hybrid linear-attention models (`Qwen3.8-27B`, `Qwen3.8-Flash-Next`) store recurrent state in H2-FP8 and support exact O(1) speculative rollback via ReplaySSM tape folding (`gdn_treewy_commit`).

## Looped Depth and Inkling-2-Mini Execution

`HybridFastDecodeRunner` supports arbitrary layer execution schedules (including looped cores where 24 physical layers execute 48 logical visits):

- Per-visit dynamic KV slots and per-visit `dyn_conv4` ring buffers with O(1) `crop()` rollback.
- Split-grid fused `inkling_ctrl` (`mate_hyper_res.cu`) combining pass memory and block attention residuals without per-token host sync.
- Fused zero-extra-VRAM `[q, gate, q_rel, k, v]` input projections (`_run_inkling_in_proj`) shared across M=1 CUDA graphs, speculative verification, and uniform `B >= 8` batched CUDA graphs.

## Lossless Speculative Decoding

MATE enforces strict lossless verification across all speculative backends (`mate/speculative.py`, `mate/inkling_mtp.py`). At `T = 0.0`, greedy verification checks exact token identity against target logits on every verified step. At `T > 0.0`, stochastic verification uses rejection sampling and Joint Block Verification (Sun et al., ICLR 2025) over exact target and draft distributions, including automatic zero-padding between unpadded and padded vocabulary sizes (for example `200058` vs `201024`).

For `Inkling-2-Mini`, `mate/inkling_mtp.py` implements the exact 54-tensor pretrained DFlare + recurrent Markov Head drafter (`mtp.safetensors`) with 1-based layer visit tap resolution (`(5, 23, 41, 48)` -> 0-indexed `(4, 22, 40, 47)`), full `block_size=8` bidirectional draft blocks, and float64-folded Markov `lm_head` projection. Across models, adaptive routing combines lock-free suffix matching, neural drafters (MTP / DFlare / DFlash-2), and automatic M=1 fallback when acceptance drops below break-even; at `B >= 8` batched serving, it switches to CUDA-graphed uniform batched decode to avoid per-slot ragged overhead.

## 3-Tier Offload for 100B+ MoE Models

When total MoE weights exceed GPU VRAM (for example serving `Qwen3.8-Flash-Next` on a 24 GB L4 or 32 GB RTX 5090), `mate/doorbell_offload.py` and `mate/csrc/mate_doorbell_moe.cu` keep dense layers, attention, GDN state, and hot routed experts in VRAM (Tier 1), pin warm experts and NGQ2 Engram tables in host RAM (Tier 2), and page cold experts from NVMe (Tier 3) via async DMA with exact PSR accumulation parity against resident execution.

## License and Runtime Dependencies

`mate/libmate.so` is compiled from Apache-2.0 Mojo 1.2 sources and links only standard system libraries plus `libKGENCompilerRTShared.so`, `libMSupportGlobals.so`, and `libAsyncRTRuntimeGlobals.so` (zero `libmax.so` dependency).
