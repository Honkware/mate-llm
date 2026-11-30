#pragma once

#include <torch/extension.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace mate_offload_async {

constexpr int32_t TIER_NONE = 0;
constexpr int32_t TIER_VRAM = 1;
constexpr int32_t TIER_RAM = 2;
constexpr int32_t TIER_NVME = 3;

struct OffloadStats {
    int64_t vram_hits = 0;
    int64_t ram_hits = 0;
    int64_t nvme_hits = 0;
    int64_t bytes_h2d = 0;
    int64_t bytes_nvme = 0;
    int64_t vram_evictions = 0;
    int64_t ram_evictions = 0;
    int64_t prefetch_issued = 0;
    int64_t vram_used = 0;
    int64_t vram_capacity = 0;
    int64_t ram_used = 0;
    int64_t ram_capacity = 0;
    int64_t pinned_count = 0;
};

// Zero-GIL C++/CUDA 3-tier (VRAM / Pinned Host RAM / NVMe) async expert offload manager.
// Manages fixed-capacity contiguous VRAM and pinned host RAM expert slab pools,
// an O(1) intrusive LRU + hot-expert pinning table, a dedicated non-blocking CUDA H2D
// copy stream with per-slot cudaEvent_t completion tracking, and background C++ std::thread
// workers performing positional pread() from a read-only NVMe file descriptor.
class MateAsyncOffloadManager {
public:
    MateAsyncOffloadManager(
        int64_t vram_slots,
        int64_t ram_slots,
        int64_t expert_bytes,
        int64_t device_index = 0,
        const std::string& nvme_path = "",
        int64_t io_threads = 2,
        bool reserve_zero_slot = false);

    ~MateAsyncOffloadManager();

    MateAsyncOffloadManager(const MateAsyncOffloadManager&) = delete;
    MateAsyncOffloadManager& operator=(const MateAsyncOffloadManager&) = delete;

    // Open a read-only NVMe backing file (O_RDONLY, or O_RDONLY | O_DIRECT when requested).
    // If parse_experts_mate is true and the file starts with "MATEEXP1", automatically
    // indexes all expert descriptors. Returns the number of indexed entries (0 for raw files).
    int64_t open_nvme_file(
        const std::string& path,
        bool parse_experts_mate = true,
        bool use_direct_io = false);

    // Register an explicit (layer_id, expert_id) -> (file_offset, payload_bytes) mapping.
    void register_nvme_expert(
        int64_t layer_id,
        int64_t expert_id,
        int64_t file_offset,
        int64_t payload_bytes);

    // Copy a 1D uint8 CPU tensor into a pinned RAM slab slot and return ram_slot.
    int64_t stage_ram_expert(int64_t layer_id, int64_t expert_id, torch::Tensor data);

    // Copy a 1D uint8 tensor into a VRAM slab slot and return vram_slot.
    int64_t stage_vram_expert(
        int64_t layer_id,
        int64_t expert_id,
        torch::Tensor data,
        bool pin = false);

    // Mark/unmark hot experts as pinned so they are never evicted from VRAM.
    bool pin_expert(int64_t layer_id, int64_t expert_id);
    bool unpin_expert(int64_t layer_id, int64_t expert_id);
    int64_t pin_experts(int64_t layer_id, const std::vector<int64_t>& expert_ids);
    bool is_pinned(int64_t layer_id, int64_t expert_id) const;

    // Non-blocking async prefetch: issues cudaMemcpyAsync on the dedicated H2D stream
    // and dispatches NVMe misses to background C++ std::thread pread() workers.
    // Returns reserved VRAM slot indices aligned 1:1 with expert_ids.
    std::vector<int64_t> prefetch_experts(
        int64_t layer_id,
        const std::vector<int64_t>& expert_ids);

    // Ensures all requested experts are in VRAM and inserts cudaStreamWaitEvent on the
    // compute stream (zero CPU spin/sync when resident or in-flight H2D).
    // If stream_ptr == 0, uses the current PyTorch CUDA stream on device_index.
    std::vector<int64_t> wait_and_get_slots(
        int64_t layer_id,
        const std::vector<int64_t>& expert_ids,
        int64_t stream_ptr = 0);

    // Record compute-stream completion events on the given VRAM slots so subsequent
    // evictions wait on GPU stream order before overwriting them via H2D DMA.
    void record_compute_done(const std::vector<int64_t>& slots, int64_t stream_ptr = 0);

    // O(1) residency queries.
    int32_t tier_of(int64_t layer_id, int64_t expert_id) const;
    std::pair<int32_t, int64_t> get_slot(int64_t layer_id, int64_t expert_id) const;

    // Slab pool tensor accessors (zero-copy views).
    torch::Tensor vram_slab() const;
    torch::Tensor ram_slab() const;
    torch::Tensor get_vram_slot_tensor(int64_t slot_idx) const;
    torch::Tensor get_ram_slot_tensor(int64_t slot_idx) const;
    torch::Tensor get_zero_slot_tensor() const;

    // Telemetry and lifecycle controls.
    OffloadStats stats() const;
    void reset_stats();
    void flush();
    void close();

    int64_t vram_capacity() const;
    int64_t ram_capacity() const;
    int64_t expert_bytes() const;
    int64_t device_index() const;
    bool has_zero_slot() const;
    int64_t zero_slot_index() const;
    bool direct_io_active() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

void register_offload_async_ops(pybind11::module_& m);

}  // namespace mate_offload_async
