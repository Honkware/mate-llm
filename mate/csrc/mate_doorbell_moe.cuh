#pragma once

#include <torch/extension.h>
#include <c10/util/Optional.h>

#include <cstdint>

namespace mate_doorbell {

// Host-mapped pinned int32_t doorbell mailbox layout:
//   [0] kick_seq     : monotonically incremented by GPU KICK kernel
//   [1] done_seq     : updated by CPU miss-servicing worker to match kick_seq
//   [2] miss_count   : number of unique cold expert IDs written into miss_eids
//   [3] layer_id     : layer identifier written by GPU KICK kernel
//   [4] status_flags : bit 0 = has_misses, bit 1 = wait_timeout
//   [5] max_misses   : capacity K_max of miss_eids[]
//   [6] reserved0    : reserved for 32-byte alignment
//   [7] reserved1    : reserved for 32-byte alignment
//   [8 .. 8 + K_max - 1] miss_eids[K_max] : strictly ascending unique cold expert IDs
constexpr int64_t DOORBELL_MAILBOX_HEADER_WORDS = 8;
constexpr int64_t DOORBELL_OFF_KICK_SEQ = 0;
constexpr int64_t DOORBELL_OFF_DONE_SEQ = 1;
constexpr int64_t DOORBELL_OFF_MISS_COUNT = 2;
constexpr int64_t DOORBELL_OFF_LAYER_ID = 3;
constexpr int64_t DOORBELL_OFF_STATUS_FLAGS = 4;
constexpr int64_t DOORBELL_OFF_MAX_MISSES = 5;
constexpr int64_t DOORBELL_OFF_MISS_EIDS = 8;

constexpr int32_t DOORBELL_FLAG_HAS_MISSES = 1;
constexpr int32_t DOORBELL_FLAG_TIMEOUT = 2;

// 1-thread CUDA-Graph-safe GPU KICK kernel.
// Scans topk_ids against slot_table (slot < 0 or slot == zero_slot_id => cold),
// writes strictly ascending unique cold expert IDs into the host-mapped pinned mailbox,
// issues __threadfence_system(), and publishes kick_seq with system-release ordering.
void mate_cuda_doorbell_kick(
    torch::Tensor mailbox,
    torch::Tensor topk_ids,
    torch::Tensor slot_table,
    int64_t layer_id = 0,
    int64_t expected_seq = -1,
    bool skip_if_no_miss = false,
    int64_t zero_slot_id = -1);

// CUDA-Graph-safe mapping from logical topk_ids to physical VRAM slab slot indices,
// remapping cold experts (slot < 0 or zero_slot_id) to the reserved all-zero dummy slot.
torch::Tensor mate_cuda_build_graph_slot_ids(
    torch::Tensor topk_ids,
    torch::Tensor slot_table,
    int64_t zero_slot_id);

// 1-thread CUDA-Graph-safe GPU WAIT kernel.
// Polls mailbox[done_seq] using ld.acquire.sys with __nanosleep(sleep_ns) until
// done_seq reaches kick_seq (or expected_seq when >= 0), then issues
// __threadfence_system() so CPU/PCIe cold partials are visible to subsequent GPU kernels.
void mate_cuda_doorbell_wait(
    torch::Tensor mailbox,
    int64_t expected_seq = -1,
    int64_t sleep_ns = 64,
    int64_t max_spins = 0);

// Deterministic Parallel Sum Reduction (PSR) merge of 3-way MoE partials:
//   source 0: VRAM-resident hot expert partials  [M, K_hot, H]
//   source 1: PCIe-streamed cold expert partials [M, K_pcie, H]
//   source 2: CPU-Mojo-HRQ cold expert partials  [M, K_cpu, H] (CUDA or pinned host-mapped)
// Accumulates FP32 contributions in strictly ascending logical expert_id order
// using non-FMA IEEE-754 addition (__fadd_rn) for 0.000e+00 diff vs 100% resident execution.
torch::Tensor mate_cuda_psr_merge_partials(
    c10::optional<torch::Tensor> hot_partials_opt,
    c10::optional<torch::Tensor> hot_eids_opt,
    c10::optional<torch::Tensor> pcie_partials_opt = c10::nullopt,
    c10::optional<torch::Tensor> pcie_eids_opt = c10::nullopt,
    c10::optional<torch::Tensor> cpu_partials_opt = c10::nullopt,
    c10::optional<torch::Tensor> cpu_eids_opt = c10::nullopt,
    c10::optional<torch::Tensor> hot_weights_opt = c10::nullopt,
    c10::optional<torch::Tensor> pcie_weights_opt = c10::nullopt,
    c10::optional<torch::Tensor> cpu_weights_opt = c10::nullopt,
    c10::optional<torch::Tensor> shared_out_opt = c10::nullopt,
    c10::optional<torch::Tensor> out_opt = c10::nullopt,
    int64_t out_dtype_code = 0);

void register_doorbell_ops(pybind11::module_& m);

}  // namespace mate_doorbell
