// Zero-GIL C++/CUDA 3-tier async expert offload manager (VRAM / Pinned RAM / NVMe).
//
// Provides:
//   - Fixed-capacity contiguous CUDA VRAM expert slab pool [vram_slots, expert_bytes]
//   - Fixed-capacity pinned host RAM slab pool via cudaHostAlloc [ram_slots, expert_bytes]
//   - Read-only NVMe file descriptor (open(..., O_RDONLY) + positional pread())
//     with automatic experts.mate ("MATEEXP1") header/index parsing and explicit registration
//   - O(1) intrusive doubly-linked LRU + hot-expert pinning for VRAM and RAM tiers
//   - Dedicated non-blocking CUDA H2D copy stream (cudaStreamNonBlocking) and per-slot
//     cudaEvent_t completion tracking with zero-CPU-sync cudaStreamWaitEvent handoff
//   - Background C++ std::thread NVMe pread() worker pool overlapping disk I/O and PCIe DMA
//     100% with GPU compute under py::gil_scoped_release

#include "mate_offload_async.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#else
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#endif

#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace mate_offload_async {

namespace {

constexpr uint64_t kExpertsMateHeaderSize = 56;
constexpr uint64_t kExpertsMateIndexEntrySize = 40;
constexpr const char kExpertsMateMagic[8] = {'M', 'A', 'T', 'E', 'E', 'X', 'P', '1'};

static inline uint64_t pack_key(int64_t layer_id, int64_t expert_id) {
    if (layer_id < 0 || layer_id > 0xFFFFFFFFLL || expert_id < 0 || expert_id > 0xFFFFFFFFLL) {
        throw std::invalid_argument(
            "layer_id and expert_id must be in [0, 2^32 - 1]");
    }
    return (static_cast<uint64_t>(static_cast<uint32_t>(layer_id)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(expert_id));
}

static inline uint32_t read_u32_le(const uint8_t* ptr) {
    uint32_t val = 0;
    std::memcpy(&val, ptr, sizeof(uint32_t));
    return val;
}

static inline uint64_t read_u64_le(const uint8_t* ptr) {
    uint64_t val = 0;
    std::memcpy(&val, ptr, sizeof(uint64_t));
    return val;
}

#ifdef _WIN32
using NvmeFileHandle = HANDLE;

static inline NvmeFileHandle invalid_nvme_handle() {
    return INVALID_HANDLE_VALUE;
}

static inline bool is_valid_nvme_handle(NvmeFileHandle handle) {
    return handle != INVALID_HANDLE_VALUE && handle != nullptr;
}

static inline void close_nvme_handle(NvmeFileHandle handle) {
    if (is_valid_nvme_handle(handle)) {
        ::CloseHandle(handle);
    }
}

static inline int pread_all(NvmeFileHandle handle, uint8_t* dst, size_t nbytes, int64_t offset) {
    if (offset < 0) {
        return EINVAL;
    }
    size_t done = 0;
    while (done < nbytes) {
        const size_t remaining = nbytes - done;
        const DWORD chunk =
            (remaining > 0x7FFFFFFFu) ? 0x7FFFFFFFu : static_cast<DWORD>(remaining);
        const uint64_t cur_off = static_cast<uint64_t>(offset) + static_cast<uint64_t>(done);
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(cur_off & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>((cur_off >> 32) & 0xFFFFFFFFULL);
        DWORD bytes_read = 0;
        BOOL ok = ::ReadFile(handle, dst + done, chunk, &bytes_read, &ov);
        if (!ok || bytes_read == 0) {
            return EIO;
        }
        done += static_cast<size_t>(bytes_read);
    }
    return 0;
}
#else
using NvmeFileHandle = int;

static inline constexpr NvmeFileHandle invalid_nvme_handle() {
    return -1;
}

static inline bool is_valid_nvme_handle(NvmeFileHandle fd) {
    return fd >= 0;
}

static inline void close_nvme_handle(NvmeFileHandle fd) {
    if (fd >= 0) {
        ::close(fd);
    }
}

static inline int pread_all(int fd, uint8_t* dst, size_t nbytes, int64_t offset) {
    size_t done = 0;
    while (done < nbytes) {
        ssize_t n = ::pread(
            fd,
            dst + done,
            nbytes - done,
            static_cast<off_t>(offset) + static_cast<off_t>(done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return errno;
        }
        if (n == 0) {
            return EIO;
        }
        done += static_cast<size_t>(n);
    }
    return 0;
}
#endif

static inline void check_cuda_call(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string(what) + " failed: " + cudaGetErrorString(err));
    }
}

// O(1) allocation-free intrusive doubly-linked LRU over fixed slot indices [0 .. capacity - 1].
// head = most recently used (MRU), tail = least recently used (LRU).
struct IntrusiveLru {
    int32_t capacity = 0;
    int32_t head = -1;
    int32_t tail = -1;
    int32_t size = 0;
    std::vector<int32_t> prev;
    std::vector<int32_t> next;
    std::vector<uint8_t> in_list;

    void init(int32_t cap) {
        capacity = cap;
        head = -1;
        tail = -1;
        size = 0;
        prev.assign(static_cast<size_t>(cap), -1);
        next.assign(static_cast<size_t>(cap), -1);
        in_list.assign(static_cast<size_t>(cap), 0);
    }

    bool contains(int32_t s) const {
        return s >= 0 && s < capacity && in_list[static_cast<size_t>(s)] != 0;
    }

    void remove(int32_t s) {
        if (!contains(s)) {
            return;
        }
        const size_t su = static_cast<size_t>(s);
        int32_t p = prev[su];
        int32_t n = next[su];
        if (p >= 0) {
            next[static_cast<size_t>(p)] = n;
        } else {
            head = n;
        }
        if (n >= 0) {
            prev[static_cast<size_t>(n)] = p;
        } else {
            tail = p;
        }
        prev[su] = -1;
        next[su] = -1;
        in_list[su] = 0;
        size--;
    }

    void push_front(int32_t s) {
        if (s < 0 || s >= capacity) {
            return;
        }
        if (contains(s)) {
            remove(s);
        }
        const size_t su = static_cast<size_t>(s);
        prev[su] = -1;
        next[su] = head;
        if (head >= 0) {
            prev[static_cast<size_t>(head)] = s;
        } else {
            tail = s;
        }
        head = s;
        in_list[su] = 1;
        size++;
    }

    void touch(int32_t s) {
        if (!contains(s) || head == s) {
            return;
        }
        remove(s);
        push_front(s);
    }

    int32_t pop_lru() {
        if (tail < 0) {
            return -1;
        }
        int32_t victim = tail;
        remove(victim);
        return victim;
    }
};

enum class SlotState : uint8_t {
    EMPTY = 0,
    LOADING_NVME = 1,
    IN_FLIGHT_H2D = 2,
    READY = 3,
};

struct NvmeEntry {
    int64_t file_offset = 0;
    int64_t payload_bytes = 0;
};

struct VramSlotMeta {
    uint64_t key = 0;
    SlotState state = SlotState::EMPTY;
    int32_t ram_slot = -1;
    int64_t payload_bytes = 0;
    uint64_t generation = 0;
    int32_t active_waiters = 0;
    bool pinned = false;
    bool has_event = false;
    bool has_use_event = false;
    int32_t io_error = 0;
};

struct RamSlotMeta {
    uint64_t key = 0;
    SlotState state = SlotState::EMPTY;
    int64_t payload_bytes = 0;
    uint64_t generation = 0;
    int32_t pin_refcount = 0;
    bool has_dma_event = false;
    int32_t io_error = 0;
};

struct NvmeJob {
    uint64_t key = 0;
    int32_t vram_slot = -1;
    int32_t ram_slot = -1;
    uint64_t vram_gen = 0;
    uint64_t ram_gen = 0;
    int64_t file_offset = 0;
    int64_t payload_bytes = 0;
    bool need_ram_dma_sync = false;
};

struct PinnedHostDeleter {
    void operator()(void* ptr) const noexcept {
        if (ptr != nullptr) {
            cudaFreeHost(ptr);
        }
    }
};

}  // namespace

struct MateAsyncOffloadManager::Impl {
    int64_t vram_slots = 0;
    int64_t ram_slots = 0;
    int64_t expert_bytes = 0;
    int64_t device_index = 0;
    int64_t io_threads = 2;
    bool reserve_zero_slot = false;
    int64_t zero_slot_idx = -1;

    torch::Tensor vram_slab;
    uint8_t* vram_base = nullptr;

    std::shared_ptr<void> ram_host_owner;
    uint8_t* ram_base = nullptr;
    torch::Tensor ram_slab;

    cudaStream_t h2d_stream = nullptr;
    std::vector<cudaEvent_t> vram_events;
    std::vector<cudaEvent_t> vram_use_events;
    std::vector<cudaEvent_t> ram_dma_done_events;

    NvmeFileHandle nvme_fd = invalid_nvme_handle();
    bool direct_io_active = false;
    bool closed = false;

    mutable std::mutex mu;
    std::condition_variable state_cv;

    std::vector<VramSlotMeta> vram_meta;
    std::vector<int32_t> vram_free;
    IntrusiveLru vram_lru;
    std::unordered_map<uint64_t, int32_t> vram_map;

    std::vector<RamSlotMeta> ram_meta;
    std::vector<int32_t> ram_free;
    IntrusiveLru ram_lru;
    std::unordered_map<uint64_t, int32_t> ram_map;

    std::unordered_map<uint64_t, NvmeEntry> nvme_map;
    std::unordered_set<uint64_t> pinned_keys;

    // Telemetry counters (protected by mu).
    int64_t vram_hits = 0;
    int64_t ram_hits = 0;
    int64_t nvme_hits = 0;
    int64_t bytes_h2d = 0;
    int64_t bytes_nvme = 0;
    int64_t vram_evictions = 0;
    int64_t ram_evictions = 0;
    int64_t prefetch_issued = 0;
    int64_t pending_nvme_jobs = 0;

    // Background NVMe pread() thread pool (lock order: always mu -> io_mu, never reversed).
    std::mutex io_mu;
    std::condition_variable io_cv;
    std::deque<NvmeJob> io_queue;
    bool stop_workers = false;
    std::vector<std::thread> workers;

    uint8_t* vram_ptr(int32_t slot) const {
        return vram_base + static_cast<size_t>(slot) * static_cast<size_t>(expert_bytes);
    }

    uint8_t* ram_ptr(int32_t slot) const {
        return ram_base + static_cast<size_t>(slot) * static_cast<size_t>(expert_bytes);
    }

    // RAII guard protecting VRAM slots active in the current prefetch/wait call from eviction.
    struct BatchSlotGuard {
        Impl* self = nullptr;
        std::vector<int32_t> slots;

        explicit BatchSlotGuard(Impl* s) : self(s) {}

        void add_locked(int32_t slot) {
            self->vram_lru.remove(slot);
            self->vram_meta[static_cast<size_t>(slot)].active_waiters++;
            slots.push_back(slot);
        }

        void release_locked() {
            for (int32_t s : slots) {
                auto& meta = self->vram_meta[static_cast<size_t>(s)];
                if (meta.active_waiters > 0) {
                    meta.active_waiters--;
                }
                if (meta.active_waiters == 0 &&
                    !meta.pinned &&
                    meta.state != SlotState::EMPTY &&
                    meta.state != SlotState::LOADING_NVME) {
                    self->vram_lru.push_front(s);
                }
            }
            slots.clear();
        }

        ~BatchSlotGuard() {
            if (!slots.empty() && self != nullptr) {
                std::lock_guard<std::mutex> lk(self->mu);
                release_locked();
            }
        }
    };

    void enqueue_nvme_job(const NvmeJob& job) {
        {
            std::lock_guard<std::mutex> iolk(io_mu);
            io_queue.push_back(job);
        }
        io_cv.notify_one();
    }

    int32_t acquire_ram_slot_locked(std::unique_lock<std::mutex>& lk, bool& need_dma_sync) {
        if (ram_slots <= 0) {
            throw std::runtime_error(
                "MateAsyncOffloadManager: ram_slots must be >= 1 for RAM/NVMe operations");
        }
        while (true) {
            if (!ram_free.empty()) {
                int32_t r = ram_free.back();
                ram_free.pop_back();
                need_dma_sync = false;
                return r;
            }
            if (ram_lru.size > 0) {
                int32_t r = ram_lru.pop_lru();
                auto& meta = ram_meta[static_cast<size_t>(r)];
                ram_map.erase(meta.key);
                ram_evictions++;
                need_dma_sync = meta.has_dma_event;
                meta.has_dma_event = false;
                meta.state = SlotState::EMPTY;
                meta.io_error = 0;
                return r;
            }
            bool any_pinned_io = false;
            for (int64_t i = 0; i < ram_slots; ++i) {
                if (ram_meta[static_cast<size_t>(i)].pin_refcount > 0) {
                    any_pinned_io = true;
                    break;
                }
            }
            if (!any_pinned_io) {
                throw std::runtime_error(
                    "MateAsyncOffloadManager: no evictable RAM slots available");
            }
            state_cv.wait(lk);
        }
    }

    int32_t acquire_vram_slot_locked(std::unique_lock<std::mutex>& lk) {
        while (true) {
            if (!vram_free.empty()) {
                int32_t v = vram_free.back();
                vram_free.pop_back();
                return v;
            }
            if (vram_lru.size > 0) {
                int32_t v = vram_lru.pop_lru();
                auto& meta = vram_meta[static_cast<size_t>(v)];
                const uint64_t old_key = meta.key;
                const int64_t old_bytes = meta.payload_bytes;

                // If the evicted VRAM expert has no RAM copy and no NVMe backing, demote D2H
                // into a pinned RAM slot on h2d_stream_ (FIFO ordered before the next H2D).
                if (meta.state != SlotState::EMPTY &&
                    ram_slots > 0 &&
                    ram_map.find(old_key) == ram_map.end() &&
                    nvme_map.find(old_key) == nvme_map.end() &&
                    (!ram_free.empty() || ram_lru.size > 0)) {
                    int32_t r = -1;
                    if (!ram_free.empty()) {
                        r = ram_free.back();
                        ram_free.pop_back();
                    } else {
                        r = ram_lru.pop_lru();
                        ram_map.erase(ram_meta[static_cast<size_t>(r)].key);
                        ram_evictions++;
                    }
                    auto& rmeta = ram_meta[static_cast<size_t>(r)];
                    rmeta.key = old_key;
                    rmeta.state = SlotState::READY;
                    rmeta.payload_bytes = old_bytes;
                    rmeta.generation++;
                    rmeta.pin_refcount = 0;
                    rmeta.io_error = 0;

                    if (meta.has_use_event) {
                        check_cuda_call(
                            cudaStreamWaitEvent(h2d_stream, vram_use_events[static_cast<size_t>(v)], 0),
                            "cudaStreamWaitEvent(h2d_stream, vram_use_event)");
                    }
                    if (old_bytes > 0) {
                        check_cuda_call(
                            cudaMemcpyAsync(
                                ram_ptr(r),
                                vram_ptr(v),
                                static_cast<size_t>(old_bytes),
                                cudaMemcpyDeviceToHost,
                                h2d_stream),
                            "cudaMemcpyAsync(D2H demote)");
                        check_cuda_call(
                            cudaEventRecord(ram_dma_done_events[static_cast<size_t>(r)], h2d_stream),
                            "cudaEventRecord(ram_dma_done_event)");
                        rmeta.has_dma_event = true;
                    }
                    ram_map[old_key] = r;
                    ram_lru.push_front(r);
                }

                vram_map.erase(old_key);
                vram_evictions++;
                meta.state = SlotState::EMPTY;
                meta.ram_slot = -1;
                meta.payload_bytes = 0;
                meta.pinned = false;
                meta.has_event = false;
                meta.io_error = 0;
                return v;
            }
            bool any_loading = false;
            for (int64_t i = 0; i < vram_slots; ++i) {
                if (vram_meta[static_cast<size_t>(i)].state == SlotState::LOADING_NVME) {
                    any_loading = true;
                    break;
                }
            }
            if (!any_loading) {
                throw std::runtime_error(
                    "MateAsyncOffloadManager: no evictable VRAM slots (all slots pinned or active)");
            }
            state_cv.wait(lk);
        }
    }

    void issue_h2d_locked(int32_t vram_slot, int32_t ram_slot, int64_t nbytes) {
        auto& vmeta = vram_meta[static_cast<size_t>(vram_slot)];
        auto& rmeta = ram_meta[static_cast<size_t>(ram_slot)];

        if (vmeta.has_use_event) {
            check_cuda_call(
                cudaStreamWaitEvent(h2d_stream, vram_use_events[static_cast<size_t>(vram_slot)], 0),
                "cudaStreamWaitEvent(h2d_stream, vram_use_event)");
            vmeta.has_use_event = false;
        }
        if (nbytes > 0) {
            check_cuda_call(
                cudaMemcpyAsync(
                    vram_ptr(vram_slot),
                    ram_ptr(ram_slot),
                    static_cast<size_t>(nbytes),
                    cudaMemcpyHostToDevice,
                    h2d_stream),
                "cudaMemcpyAsync(H2D)");
        }
        check_cuda_call(
            cudaEventRecord(vram_events[static_cast<size_t>(vram_slot)], h2d_stream),
            "cudaEventRecord(vram_event)");
        check_cuda_call(
            cudaEventRecord(ram_dma_done_events[static_cast<size_t>(ram_slot)], h2d_stream),
            "cudaEventRecord(ram_dma_done_event)");
        vmeta.has_event = true;
        vmeta.state = SlotState::IN_FLIGHT_H2D;
        rmeta.has_dma_event = true;
    }

    void worker_loop() {
        // Ensure this C++ worker thread targets the manager's CUDA device.
        cudaSetDevice(static_cast<int>(device_index));

        while (true) {
            NvmeJob job;
            {
                std::unique_lock<std::mutex> iolk(io_mu);
                io_cv.wait(iolk, [this]() { return stop_workers || !io_queue.empty(); });
                if (stop_workers && io_queue.empty()) {
                    return;
                }
                job = io_queue.front();
                io_queue.pop_front();
            }

            // Wait for any previous H2D DMA reading from this recycled RAM slot before overwriting.
            int io_err = 0;
            if (job.need_ram_dma_sync) {
                cudaError_t cerr = cudaEventSynchronize(
                    ram_dma_done_events[static_cast<size_t>(job.ram_slot)]);
                if (cerr != cudaSuccess) {
                    io_err = EIO;
                }
            }

            // Blocking positional pread() directly into pinned host RAM (zero GIL, zero mutex).
            if (io_err == 0) {
                NvmeFileHandle fd_local = invalid_nvme_handle();
                bool use_direct = false;
                {
                    std::lock_guard<std::mutex> lk(mu);
                    fd_local = nvme_fd;
                    use_direct = direct_io_active;
                }
                if (!is_valid_nvme_handle(fd_local)) {
                    io_err = EBADF;
                } else {
                    size_t read_len = static_cast<size_t>(job.payload_bytes);
                    if (use_direct && (job.file_offset & 4095LL) == 0) {
                        size_t aligned_len = static_cast<size_t>((job.payload_bytes + 4095LL) & ~4095LL);
                        if (aligned_len <= static_cast<size_t>(expert_bytes)) {
                            read_len = aligned_len;
                        }
                    }
                    io_err = pread_all(
                        fd_local,
                        ram_ptr(job.ram_slot),
                        read_len,
                        job.file_offset);
                }
            }

            // Publish loaded RAM slab and enqueue async H2D DMA on the dedicated non-blocking stream.
            {
                std::lock_guard<std::mutex> lk(mu);
                auto& rmeta = ram_meta[static_cast<size_t>(job.ram_slot)];
                auto& vmeta = vram_meta[static_cast<size_t>(job.vram_slot)];

                if (io_err != 0) {
                    if (rmeta.generation == job.ram_gen) {
                        rmeta.io_error = io_err;
                        rmeta.state = SlotState::EMPTY;
                        if (rmeta.pin_refcount > 0) {
                            rmeta.pin_refcount--;
                        }
                        if (ram_map.find(job.key) != ram_map.end() &&
                            ram_map[job.key] == job.ram_slot) {
                            ram_map.erase(job.key);
                        }
                        ram_free.push_back(job.ram_slot);
                    }
                    if (vmeta.generation == job.vram_gen) {
                        vmeta.io_error = io_err;
                        vmeta.state = SlotState::EMPTY;
                    }
                } else {
                    if (rmeta.generation == job.ram_gen) {
                        rmeta.state = SlotState::READY;
                        rmeta.io_error = 0;
                    }
                    if (vmeta.generation == job.vram_gen &&
                        rmeta.generation == job.ram_gen) {
                        try {
                            issue_h2d_locked(job.vram_slot, job.ram_slot, job.payload_bytes);
                        } catch (...) {
                            vmeta.io_error = EIO;
                            vmeta.state = SlotState::EMPTY;
                        }
                    }
                    if (rmeta.generation == job.ram_gen) {
                        if (rmeta.pin_refcount > 0) {
                            rmeta.pin_refcount--;
                        }
                        if (rmeta.pin_refcount == 0 && rmeta.state == SlotState::READY) {
                            ram_lru.push_front(job.ram_slot);
                        }
                    }
                    if (vmeta.generation == job.vram_gen &&
                        vmeta.state == SlotState::IN_FLIGHT_H2D &&
                        vmeta.active_waiters == 0 &&
                        !vmeta.pinned) {
                        vram_lru.push_front(job.vram_slot);
                    }
                }

                if (pending_nvme_jobs > 0) {
                    pending_nvme_jobs--;
                }
            }
            state_cv.notify_all();
        }
    }

    void close_impl() {
        {
            std::lock_guard<std::mutex> lk(mu);
            if (closed) {
                return;
            }
            closed = true;
        }

        // Stop and join background NVMe threads before releasing CUDA/FD resources.
        {
            std::lock_guard<std::mutex> iolk(io_mu);
            stop_workers = true;
        }
        io_cv.notify_all();
        for (auto& t : workers) {
            if (t.joinable()) {
                t.join();
            }
        }
        workers.clear();

        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_index));
        if (h2d_stream != nullptr) {
            cudaStreamSynchronize(h2d_stream);
        }
        for (auto ev : vram_events) {
            if (ev != nullptr) {
                cudaEventDestroy(ev);
            }
        }
        vram_events.clear();
        for (auto ev : vram_use_events) {
            if (ev != nullptr) {
                cudaEventDestroy(ev);
            }
        }
        vram_use_events.clear();
        for (auto ev : ram_dma_done_events) {
            if (ev != nullptr) {
                cudaEventDestroy(ev);
            }
        }
        ram_dma_done_events.clear();
        if (h2d_stream != nullptr) {
            cudaStreamDestroy(h2d_stream);
            h2d_stream = nullptr;
        }
        if (is_valid_nvme_handle(nvme_fd)) {
            close_nvme_handle(nvme_fd);
            nvme_fd = invalid_nvme_handle();
        }
    }
};

MateAsyncOffloadManager::MateAsyncOffloadManager(
    int64_t vram_slots,
    int64_t ram_slots,
    int64_t expert_bytes,
    int64_t device_index,
    const std::string& nvme_path,
    int64_t io_threads,
    bool reserve_zero_slot)
    : impl_(std::make_unique<Impl>()) {
    if (vram_slots <= 0) {
        throw std::invalid_argument("vram_slots must be >= 1");
    }
    if (ram_slots < 0) {
        throw std::invalid_argument("ram_slots must be >= 0");
    }
    if (expert_bytes <= 0) {
        throw std::invalid_argument("expert_bytes must be >= 1");
    }
    if (io_threads <= 0) {
        throw std::invalid_argument("io_threads must be >= 1");
    }

    impl_->vram_slots = vram_slots;
    impl_->ram_slots = ram_slots;
    impl_->expert_bytes = expert_bytes;
    impl_->device_index = device_index;
    impl_->io_threads = io_threads;
    impl_->reserve_zero_slot = reserve_zero_slot;
    impl_->zero_slot_idx = reserve_zero_slot ? vram_slots : -1;

    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_index));

    // Allocate contiguous GPU VRAM expert slab pool [vram_slots (+ 1 zero slot), expert_bytes].
    const int64_t alloc_vram_slots = vram_slots + (reserve_zero_slot ? 1 : 0);
    auto cuda_opts = torch::TensorOptions()
                         .dtype(torch::kUInt8)
                         .device(torch::kCUDA, static_cast<c10::DeviceIndex>(device_index));
    impl_->vram_slab = torch::empty({alloc_vram_slots, expert_bytes}, cuda_opts);
    impl_->vram_base = impl_->vram_slab.data_ptr<uint8_t>();
    if (reserve_zero_slot) {
        check_cuda_call(
            cudaMemset(
                impl_->vram_ptr(static_cast<int32_t>(vram_slots)),
                0,
                static_cast<size_t>(expert_bytes)),
            "cudaMemset(zero_slot)");
    }

    // Allocate contiguous pinned host RAM slab pool via cudaHostAlloc.
    if (ram_slots > 0) {
        const size_t total_ram_bytes =
            static_cast<size_t>(ram_slots) * static_cast<size_t>(expert_bytes);
        void* raw_pinned = nullptr;
        check_cuda_call(
            cudaHostAlloc(&raw_pinned, total_ram_bytes, cudaHostAllocPortable),
            "cudaHostAlloc(ram_slab)");
        std::memset(raw_pinned, 0, total_ram_bytes);
        impl_->ram_host_owner = std::shared_ptr<void>(raw_pinned, PinnedHostDeleter{});
        impl_->ram_base = static_cast<uint8_t*>(raw_pinned);

        std::shared_ptr<void> keep_alive = impl_->ram_host_owner;
        auto cpu_opts = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU);
        impl_->ram_slab = torch::from_blob(
            raw_pinned,
            {ram_slots, expert_bytes},
            [keep_alive](void*) mutable { keep_alive.reset(); },
            cpu_opts);
    } else {
        impl_->ram_slab = torch::empty(
            {0, expert_bytes},
            torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
    }

    // Create dedicated non-blocking H2D CUDA copy stream and per-slot completion events.
    check_cuda_call(
        cudaStreamCreateWithFlags(&impl_->h2d_stream, cudaStreamNonBlocking),
        "cudaStreamCreateWithFlags(h2d_stream)");

    impl_->vram_events.assign(static_cast<size_t>(vram_slots), nullptr);
    impl_->vram_use_events.assign(static_cast<size_t>(vram_slots), nullptr);
    for (int64_t i = 0; i < vram_slots; ++i) {
        check_cuda_call(
            cudaEventCreateWithFlags(
                &impl_->vram_events[static_cast<size_t>(i)], cudaEventDisableTiming),
            "cudaEventCreateWithFlags(vram_event)");
        check_cuda_call(
            cudaEventCreateWithFlags(
                &impl_->vram_use_events[static_cast<size_t>(i)], cudaEventDisableTiming),
            "cudaEventCreateWithFlags(vram_use_event)");
    }

    impl_->ram_dma_done_events.assign(static_cast<size_t>(ram_slots), nullptr);
    for (int64_t i = 0; i < ram_slots; ++i) {
        check_cuda_call(
            cudaEventCreateWithFlags(
                &impl_->ram_dma_done_events[static_cast<size_t>(i)], cudaEventDisableTiming),
            "cudaEventCreateWithFlags(ram_dma_done_event)");
    }

    // Initialize O(1) slot pools and intrusive LRU structures.
    // The reserved all-zero slot (if enabled) is pinned and READY, never pushed to free/LRU.
    impl_->vram_meta.resize(static_cast<size_t>(alloc_vram_slots));
    if (reserve_zero_slot) {
        auto& zmeta = impl_->vram_meta[static_cast<size_t>(vram_slots)];
        zmeta.pinned = true;
        zmeta.state = SlotState::READY;
    }
    impl_->vram_lru.init(static_cast<int32_t>(vram_slots));
    impl_->vram_free.reserve(static_cast<size_t>(vram_slots));
    for (int64_t i = vram_slots - 1; i >= 0; --i) {
        impl_->vram_free.push_back(static_cast<int32_t>(i));
    }

    impl_->ram_meta.resize(static_cast<size_t>(ram_slots));
    impl_->ram_lru.init(static_cast<int32_t>(ram_slots));
    impl_->ram_free.reserve(static_cast<size_t>(ram_slots));
    for (int64_t i = ram_slots - 1; i >= 0; --i) {
        impl_->ram_free.push_back(static_cast<int32_t>(i));
    }

    // Launch background C++ std::thread NVMe pread() workers.
    impl_->workers.reserve(static_cast<size_t>(io_threads));
    for (int64_t t = 0; t < io_threads; ++t) {
        impl_->workers.emplace_back([this]() { impl_->worker_loop(); });
    }

    if (!nvme_path.empty()) {
        open_nvme_file(nvme_path, true, false);
    }
}

MateAsyncOffloadManager::~MateAsyncOffloadManager() {
    try {
        if (impl_) {
            impl_->close_impl();
        }
    } catch (...) {
    }
}

int64_t MateAsyncOffloadManager::open_nvme_file(
    const std::string& path,
    bool parse_experts_mate,
    bool use_direct_io) {
    if (path.empty()) {
        throw std::invalid_argument("nvme path must be non-empty");
    }

    // Drain any in-flight NVMe reads before swapping the backing file descriptor.
    flush();

#ifdef _WIN32
    NvmeFileHandle new_fd = ::CreateFileA(
        path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (!is_valid_nvme_handle(new_fd)) {
        DWORD win_err = ::GetLastError();
        throw std::runtime_error(
            "failed to open NVMe file '" + path + "': Win32 error " + std::to_string(win_err));
    }
#else
    NvmeFileHandle new_fd = ::open(path.c_str(), O_RDONLY);
    if (new_fd < 0) {
        throw std::runtime_error(
            "failed to open NVMe file '" + path + "': " + std::strerror(errno));
    }
#endif

    std::vector<std::pair<uint64_t, NvmeEntry>> parsed_entries;
    if (parse_experts_mate) {
        uint8_t hdr[kExpertsMateHeaderSize];
        int hdr_err = pread_all(new_fd, hdr, sizeof(hdr), 0);
        if (hdr_err == 0 && std::memcmp(hdr, kExpertsMateMagic, 8) == 0) {
            uint32_t version = read_u32_le(hdr + 8);
            uint32_t num_entries = read_u32_le(hdr + 24);
            uint64_t index_offset = read_u64_le(hdr + 32);
            uint64_t index_bytes = read_u64_le(hdr + 40);
            if (version != 1) {
                close_nvme_handle(new_fd);
                throw std::runtime_error("unsupported experts.mate version");
            }
            if (index_bytes < static_cast<uint64_t>(num_entries) * kExpertsMateIndexEntrySize) {
                close_nvme_handle(new_fd);
                throw std::runtime_error("truncated experts.mate index table");
            }
            if (index_bytes > 0) {
                std::vector<uint8_t> idx_buf(static_cast<size_t>(index_bytes));
                int idx_err = pread_all(
                    new_fd, idx_buf.data(), idx_buf.size(), static_cast<int64_t>(index_offset));
                if (idx_err != 0) {
                    close_nvme_handle(new_fd);
                    throw std::runtime_error("failed to read experts.mate index table");
                }
                parsed_entries.reserve(num_entries);
                for (uint32_t i = 0; i < num_entries; ++i) {
                    const uint8_t* eptr =
                        idx_buf.data() + static_cast<size_t>(i) * kExpertsMateIndexEntrySize;
                    uint32_t lid = read_u32_le(eptr + 0);
                    uint32_t eid = read_u32_le(eptr + 4);
                    uint64_t f_off = read_u64_le(eptr + 8);
                    uint64_t p_bytes = read_u64_le(eptr + 16);
                    if (static_cast<int64_t>(p_bytes) > impl_->expert_bytes) {
                        close_nvme_handle(new_fd);
                        throw std::runtime_error(
                            "experts.mate entry payload_bytes exceeds manager expert_bytes");
                    }
                    NvmeEntry ne;
                    ne.file_offset = static_cast<int64_t>(f_off);
                    ne.payload_bytes = static_cast<int64_t>(p_bytes);
                    parsed_entries.emplace_back(pack_key(lid, eid), ne);
                }
            }
        }
    }

    bool direct_active = false;
#if !defined(_WIN32) && defined(O_DIRECT)
    if (use_direct_io && (impl_->expert_bytes % 4096 == 0)) {
        int direct_fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        if (direct_fd >= 0) {
            ::close(new_fd);
            new_fd = direct_fd;
            direct_active = true;
        }
    }
#else
    (void)use_direct_io;
#endif

    NvmeFileHandle old_fd = invalid_nvme_handle();
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        if (impl_->closed) {
            close_nvme_handle(new_fd);
            throw std::runtime_error("MateAsyncOffloadManager is closed");
        }
        old_fd = impl_->nvme_fd;
        impl_->nvme_fd = new_fd;
        impl_->direct_io_active = direct_active;
        for (const auto& kv : parsed_entries) {
            impl_->nvme_map[kv.first] = kv.second;
        }
    }
    if (is_valid_nvme_handle(old_fd)) {
        close_nvme_handle(old_fd);
    }
    return static_cast<int64_t>(parsed_entries.size());
}

void MateAsyncOffloadManager::register_nvme_expert(
    int64_t layer_id,
    int64_t expert_id,
    int64_t file_offset,
    int64_t payload_bytes) {
    if (file_offset < 0) {
        throw std::invalid_argument("file_offset must be non-negative");
    }
    if (payload_bytes <= 0 || payload_bytes > impl_->expert_bytes) {
        throw std::invalid_argument("payload_bytes must be in [1, expert_bytes]");
    }
    uint64_t key = pack_key(layer_id, expert_id);
    std::lock_guard<std::mutex> lk(impl_->mu);
    NvmeEntry entry;
    entry.file_offset = file_offset;
    entry.payload_bytes = payload_bytes;
    impl_->nvme_map[key] = entry;
}

int64_t MateAsyncOffloadManager::stage_ram_expert(
    int64_t layer_id,
    int64_t expert_id,
    torch::Tensor data) {
    if (!data.is_cpu() || data.scalar_type() != torch::kUInt8) {
        throw std::invalid_argument("stage_ram_expert expects a CPU uint8 tensor");
    }
    torch::Tensor flat = data.contiguous().view({-1});
    const int64_t nbytes = flat.numel();
    if (nbytes <= 0 || nbytes > impl_->expert_bytes) {
        throw std::invalid_argument("data numel must be in [1, expert_bytes]");
    }

    uint64_t key = pack_key(layer_id, expert_id);
    int32_t ram_slot = -1;
    bool need_sync = false;
    uint64_t ram_gen = 0;

    {
        std::unique_lock<std::mutex> lk(impl_->mu);
        if (impl_->closed) {
            throw std::runtime_error("MateAsyncOffloadManager is closed");
        }
        auto it = impl_->ram_map.find(key);
        if (it != impl_->ram_map.end()) {
            ram_slot = it->second;
            auto& rmeta = impl_->ram_meta[static_cast<size_t>(ram_slot)];
            impl_->ram_lru.remove(ram_slot);
            rmeta.pin_refcount++;
            need_sync = rmeta.has_dma_event;
            rmeta.has_dma_event = false;
            rmeta.payload_bytes = nbytes;
            rmeta.generation++;
            ram_gen = rmeta.generation;
        } else {
            ram_slot = impl_->acquire_ram_slot_locked(lk, need_sync);
            auto& rmeta = impl_->ram_meta[static_cast<size_t>(ram_slot)];
            rmeta.key = key;
            rmeta.state = SlotState::LOADING_NVME;
            rmeta.payload_bytes = nbytes;
            rmeta.generation++;
            rmeta.pin_refcount = 1;
            rmeta.io_error = 0;
            ram_gen = rmeta.generation;
            impl_->ram_map[key] = ram_slot;
        }
    }

    if (need_sync) {
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(impl_->device_index));
        check_cuda_call(
            cudaEventSynchronize(impl_->ram_dma_done_events[static_cast<size_t>(ram_slot)]),
            "cudaEventSynchronize(ram_dma_done_event)");
    }

    std::memcpy(impl_->ram_ptr(ram_slot), flat.data_ptr<uint8_t>(), static_cast<size_t>(nbytes));

    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        auto& rmeta = impl_->ram_meta[static_cast<size_t>(ram_slot)];
        if (rmeta.generation == ram_gen) {
            rmeta.state = SlotState::READY;
            if (rmeta.pin_refcount > 0) {
                rmeta.pin_refcount--;
            }
            if (rmeta.pin_refcount == 0) {
                impl_->ram_lru.push_front(ram_slot);
            }
        }
    }
    impl_->state_cv.notify_all();
    return static_cast<int64_t>(ram_slot);
}

int64_t MateAsyncOffloadManager::stage_vram_expert(
    int64_t layer_id,
    int64_t expert_id,
    torch::Tensor data,
    bool pin) {
    if (data.scalar_type() != torch::kUInt8) {
        throw std::invalid_argument("stage_vram_expert expects a uint8 tensor");
    }
    torch::Tensor flat = data.contiguous().view({-1});
    const int64_t nbytes = flat.numel();
    if (nbytes <= 0 || nbytes > impl_->expert_bytes) {
        throw std::invalid_argument("data numel must be in [1, expert_bytes]");
    }

    uint64_t key = pack_key(layer_id, expert_id);
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(impl_->device_index));

    std::unique_lock<std::mutex> lk(impl_->mu);
    if (impl_->closed) {
        throw std::runtime_error("MateAsyncOffloadManager is closed");
    }
    if (pin) {
        impl_->pinned_keys.insert(key);
    }

    int32_t vram_slot = -1;
    auto it = impl_->vram_map.find(key);
    if (it != impl_->vram_map.end()) {
        vram_slot = it->second;
        impl_->vram_lru.remove(vram_slot);
    } else {
        vram_slot = impl_->acquire_vram_slot_locked(lk);
        impl_->vram_map[key] = vram_slot;
    }

    auto& vmeta = impl_->vram_meta[static_cast<size_t>(vram_slot)];
    vmeta.key = key;
    vmeta.ram_slot = -1;
    vmeta.payload_bytes = nbytes;
    vmeta.generation++;
    vmeta.pinned = (impl_->pinned_keys.find(key) != impl_->pinned_keys.end());
    vmeta.io_error = 0;

    if (vmeta.has_use_event) {
        check_cuda_call(
            cudaStreamWaitEvent(
                impl_->h2d_stream, impl_->vram_use_events[static_cast<size_t>(vram_slot)], 0),
            "cudaStreamWaitEvent(h2d_stream, vram_use_event)");
        vmeta.has_use_event = false;
    }

    if (flat.is_cuda()) {
        check_cuda_call(
            cudaMemcpyAsync(
                impl_->vram_ptr(vram_slot),
                flat.data_ptr<uint8_t>(),
                static_cast<size_t>(nbytes),
                cudaMemcpyDeviceToDevice,
                impl_->h2d_stream),
            "cudaMemcpyAsync(D2D stage)");
        check_cuda_call(
            cudaEventRecord(impl_->vram_events[static_cast<size_t>(vram_slot)], impl_->h2d_stream),
            "cudaEventRecord(vram_event)");
        vmeta.has_event = true;
        vmeta.state = SlotState::IN_FLIGHT_H2D;
    } else {
        check_cuda_call(
            cudaMemcpyAsync(
                impl_->vram_ptr(vram_slot),
                flat.data_ptr<uint8_t>(),
                static_cast<size_t>(nbytes),
                cudaMemcpyHostToDevice,
                impl_->h2d_stream),
            "cudaMemcpyAsync(H2D stage)");
        check_cuda_call(
            cudaStreamSynchronize(impl_->h2d_stream),
            "cudaStreamSynchronize(H2D stage)");
        impl_->bytes_h2d += nbytes;
        vmeta.has_event = false;
        vmeta.state = SlotState::READY;
    }
    if (!vmeta.pinned && vmeta.active_waiters == 0) {
        impl_->vram_lru.push_front(vram_slot);
    }
    return static_cast<int64_t>(vram_slot);
}

bool MateAsyncOffloadManager::pin_expert(int64_t layer_id, int64_t expert_id) {
    uint64_t key = pack_key(layer_id, expert_id);
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->pinned_keys.insert(key);
    auto it = impl_->vram_map.find(key);
    if (it != impl_->vram_map.end()) {
        int32_t s = it->second;
        impl_->vram_meta[static_cast<size_t>(s)].pinned = true;
        impl_->vram_lru.remove(s);
        return true;
    }
    return false;
}

bool MateAsyncOffloadManager::unpin_expert(int64_t layer_id, int64_t expert_id) {
    uint64_t key = pack_key(layer_id, expert_id);
    std::lock_guard<std::mutex> lk(impl_->mu);
    size_t erased = impl_->pinned_keys.erase(key);
    auto it = impl_->vram_map.find(key);
    if (it != impl_->vram_map.end()) {
        int32_t s = it->second;
        auto& vmeta = impl_->vram_meta[static_cast<size_t>(s)];
        vmeta.pinned = false;
        if (vmeta.active_waiters == 0 &&
            vmeta.state != SlotState::EMPTY &&
            vmeta.state != SlotState::LOADING_NVME) {
            impl_->vram_lru.push_front(s);
        }
    }
    return erased > 0;
}

int64_t MateAsyncOffloadManager::pin_experts(
    int64_t layer_id,
    const std::vector<int64_t>& expert_ids) {
    int64_t resident_pinned = 0;
    std::lock_guard<std::mutex> lk(impl_->mu);
    for (int64_t eid : expert_ids) {
        uint64_t key = pack_key(layer_id, eid);
        impl_->pinned_keys.insert(key);
        auto it = impl_->vram_map.find(key);
        if (it != impl_->vram_map.end()) {
            int32_t s = it->second;
            impl_->vram_meta[static_cast<size_t>(s)].pinned = true;
            impl_->vram_lru.remove(s);
            resident_pinned++;
        }
    }
    return resident_pinned;
}

bool MateAsyncOffloadManager::is_pinned(int64_t layer_id, int64_t expert_id) const {
    uint64_t key = pack_key(layer_id, expert_id);
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->pinned_keys.find(key) != impl_->pinned_keys.end();
}

std::vector<int64_t> MateAsyncOffloadManager::prefetch_experts(
    int64_t layer_id,
    const std::vector<int64_t>& expert_ids) {
    if (expert_ids.empty()) {
        return {};
    }

    // Deduplicate expert keys while keeping a 1:1 index mapping.
    std::vector<uint64_t> unique_keys;
    std::unordered_map<uint64_t, size_t> key_to_uidx;
    std::vector<size_t> req_to_uidx;
    req_to_uidx.reserve(expert_ids.size());
    unique_keys.reserve(expert_ids.size());
    for (int64_t eid : expert_ids) {
        uint64_t key = pack_key(layer_id, eid);
        auto it = key_to_uidx.find(key);
        if (it == key_to_uidx.end()) {
            size_t uidx = unique_keys.size();
            key_to_uidx[key] = uidx;
            unique_keys.push_back(key);
            req_to_uidx.push_back(uidx);
        } else {
            req_to_uidx.push_back(it->second);
        }
    }

    if (static_cast<int64_t>(unique_keys.size()) > impl_->vram_slots) {
        throw std::invalid_argument(
            "prefetch_experts requested more unique experts than vram_slots capacity");
    }

    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(impl_->device_index));
    std::vector<int64_t> unique_slots(unique_keys.size(), -1);

    {
        std::unique_lock<std::mutex> lk(impl_->mu);
        if (impl_->closed) {
            throw std::runtime_error("MateAsyncOffloadManager is closed");
        }
        Impl::BatchSlotGuard batch_guard(impl_.get());

        for (size_t i = 0; i < unique_keys.size(); ++i) {
            const uint64_t key = unique_keys[i];

            // Tier 1: VRAM hit (already resident or in-flight).
            auto vit = impl_->vram_map.find(key);
            if (vit != impl_->vram_map.end()) {
                int32_t v = vit->second;
                batch_guard.add_locked(v);
                unique_slots[i] = static_cast<int64_t>(v);
                continue;
            }

            // Tier 2: Pinned RAM hit -> issue async H2D DMA on h2d_stream_.
            auto rit = impl_->ram_map.find(key);
            if (rit != impl_->ram_map.end()) {
                int32_t r = rit->second;
                auto& rmeta = impl_->ram_meta[static_cast<size_t>(r)];
                const int64_t nbytes = rmeta.payload_bytes;
                impl_->ram_lru.touch(r);

                int32_t v = impl_->acquire_vram_slot_locked(lk);
                auto& vmeta = impl_->vram_meta[static_cast<size_t>(v)];
                vmeta.key = key;
                vmeta.ram_slot = r;
                vmeta.payload_bytes = nbytes;
                vmeta.generation++;
                vmeta.pinned = (impl_->pinned_keys.find(key) != impl_->pinned_keys.end());
                vmeta.io_error = 0;
                impl_->vram_map[key] = v;
                batch_guard.add_locked(v);

                impl_->issue_h2d_locked(v, r, nbytes);
                impl_->ram_hits++;
                impl_->bytes_h2d += nbytes;
                impl_->prefetch_issued++;
                unique_slots[i] = static_cast<int64_t>(v);
                continue;
            }

            // Tier 3: NVMe miss -> reserve RAM + VRAM slots and dispatch background std::thread pread().
            auto nit = impl_->nvme_map.find(key);
            if (nit != impl_->nvme_map.end()) {
                if (!is_valid_nvme_handle(impl_->nvme_fd)) {
                    throw std::runtime_error(
                        "MateAsyncOffloadManager: NVMe file descriptor is not open");
                }
                const NvmeEntry nentry = nit->second;
                bool need_ram_dma_sync = false;
                int32_t r = impl_->acquire_ram_slot_locked(lk, need_ram_dma_sync);
                int32_t v = impl_->acquire_vram_slot_locked(lk);

                auto& rmeta = impl_->ram_meta[static_cast<size_t>(r)];
                rmeta.key = key;
                rmeta.state = SlotState::LOADING_NVME;
                rmeta.payload_bytes = nentry.payload_bytes;
                rmeta.generation++;
                rmeta.pin_refcount = 1;
                rmeta.io_error = 0;
                impl_->ram_map[key] = r;

                auto& vmeta = impl_->vram_meta[static_cast<size_t>(v)];
                vmeta.key = key;
                vmeta.state = SlotState::LOADING_NVME;
                vmeta.ram_slot = r;
                vmeta.payload_bytes = nentry.payload_bytes;
                vmeta.generation++;
                vmeta.pinned = (impl_->pinned_keys.find(key) != impl_->pinned_keys.end());
                vmeta.has_event = false;
                vmeta.io_error = 0;
                impl_->vram_map[key] = v;
                batch_guard.add_locked(v);

                impl_->nvme_hits++;
                impl_->bytes_nvme += nentry.payload_bytes;
                impl_->bytes_h2d += nentry.payload_bytes;
                impl_->prefetch_issued++;
                impl_->pending_nvme_jobs++;

                NvmeJob job;
                job.key = key;
                job.vram_slot = v;
                job.ram_slot = r;
                job.vram_gen = vmeta.generation;
                job.ram_gen = rmeta.generation;
                job.file_offset = nentry.file_offset;
                job.payload_bytes = nentry.payload_bytes;
                job.need_ram_dma_sync = need_ram_dma_sync;
                impl_->enqueue_nvme_job(job);

                unique_slots[i] = static_cast<int64_t>(v);
                continue;
            }

            throw std::runtime_error(
                "MateAsyncOffloadManager: requested expert is not in VRAM, RAM, or NVMe");
        }

        batch_guard.release_locked();
    }

    std::vector<int64_t> out;
    out.reserve(expert_ids.size());
    for (size_t uidx : req_to_uidx) {
        out.push_back(unique_slots[uidx]);
    }
    return out;
}

std::vector<int64_t> MateAsyncOffloadManager::wait_and_get_slots(
    int64_t layer_id,
    const std::vector<int64_t>& expert_ids,
    int64_t stream_ptr) {
    if (expert_ids.empty()) {
        return {};
    }

    std::vector<uint64_t> unique_keys;
    std::unordered_map<uint64_t, size_t> key_to_uidx;
    std::vector<size_t> req_to_uidx;
    req_to_uidx.reserve(expert_ids.size());
    unique_keys.reserve(expert_ids.size());
    for (int64_t eid : expert_ids) {
        uint64_t key = pack_key(layer_id, eid);
        auto it = key_to_uidx.find(key);
        if (it == key_to_uidx.end()) {
            size_t uidx = unique_keys.size();
            key_to_uidx[key] = uidx;
            unique_keys.push_back(key);
            req_to_uidx.push_back(uidx);
        } else {
            req_to_uidx.push_back(it->second);
        }
    }

    if (static_cast<int64_t>(unique_keys.size()) > impl_->vram_slots) {
        throw std::invalid_argument(
            "wait_and_get_slots requested more unique experts than vram_slots capacity");
    }

    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(impl_->device_index));
    cudaStream_t compute_stream =
        (stream_ptr != 0)
            ? reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream_ptr))
            : at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(impl_->device_index))
                  .stream();

    std::vector<int64_t> unique_slots(unique_keys.size(), -1);
    std::vector<uint64_t> unique_gens(unique_keys.size(), 0);

    {
        std::unique_lock<std::mutex> lk(impl_->mu);
        if (impl_->closed) {
            throw std::runtime_error("MateAsyncOffloadManager is closed");
        }
        Impl::BatchSlotGuard batch_guard(impl_.get());

        // Pass 1: resolve all unique experts and dispatch any missing NVMe/RAM loads in parallel.
        for (size_t i = 0; i < unique_keys.size(); ++i) {
            const uint64_t key = unique_keys[i];

            auto vit = impl_->vram_map.find(key);
            if (vit != impl_->vram_map.end()) {
                int32_t v = vit->second;
                batch_guard.add_locked(v);
                impl_->vram_hits++;
                unique_slots[i] = static_cast<int64_t>(v);
                unique_gens[i] = impl_->vram_meta[static_cast<size_t>(v)].generation;
                continue;
            }

            auto rit = impl_->ram_map.find(key);
            if (rit != impl_->ram_map.end()) {
                int32_t r = rit->second;
                auto& rmeta = impl_->ram_meta[static_cast<size_t>(r)];
                const int64_t nbytes = rmeta.payload_bytes;
                impl_->ram_lru.touch(r);

                int32_t v = impl_->acquire_vram_slot_locked(lk);
                auto& vmeta = impl_->vram_meta[static_cast<size_t>(v)];
                vmeta.key = key;
                vmeta.ram_slot = r;
                vmeta.payload_bytes = nbytes;
                vmeta.generation++;
                vmeta.pinned = (impl_->pinned_keys.find(key) != impl_->pinned_keys.end());
                vmeta.io_error = 0;
                impl_->vram_map[key] = v;
                batch_guard.add_locked(v);

                impl_->issue_h2d_locked(v, r, nbytes);
                impl_->ram_hits++;
                impl_->bytes_h2d += nbytes;
                unique_slots[i] = static_cast<int64_t>(v);
                unique_gens[i] = vmeta.generation;
                continue;
            }

            auto nit = impl_->nvme_map.find(key);
            if (nit != impl_->nvme_map.end()) {
                if (!is_valid_nvme_handle(impl_->nvme_fd)) {
                    throw std::runtime_error(
                        "MateAsyncOffloadManager: NVMe file descriptor is not open");
                }
                const NvmeEntry nentry = nit->second;
                bool need_ram_dma_sync = false;
                int32_t r = impl_->acquire_ram_slot_locked(lk, need_ram_dma_sync);
                int32_t v = impl_->acquire_vram_slot_locked(lk);

                auto& rmeta = impl_->ram_meta[static_cast<size_t>(r)];
                rmeta.key = key;
                rmeta.state = SlotState::LOADING_NVME;
                rmeta.payload_bytes = nentry.payload_bytes;
                rmeta.generation++;
                rmeta.pin_refcount = 1;
                rmeta.io_error = 0;
                impl_->ram_map[key] = r;

                auto& vmeta = impl_->vram_meta[static_cast<size_t>(v)];
                vmeta.key = key;
                vmeta.state = SlotState::LOADING_NVME;
                vmeta.ram_slot = r;
                vmeta.payload_bytes = nentry.payload_bytes;
                vmeta.generation++;
                vmeta.pinned = (impl_->pinned_keys.find(key) != impl_->pinned_keys.end());
                vmeta.has_event = false;
                vmeta.io_error = 0;
                impl_->vram_map[key] = v;
                batch_guard.add_locked(v);

                impl_->nvme_hits++;
                impl_->bytes_nvme += nentry.payload_bytes;
                impl_->bytes_h2d += nentry.payload_bytes;
                impl_->pending_nvme_jobs++;

                NvmeJob job;
                job.key = key;
                job.vram_slot = v;
                job.ram_slot = r;
                job.vram_gen = vmeta.generation;
                job.ram_gen = rmeta.generation;
                job.file_offset = nentry.file_offset;
                job.payload_bytes = nentry.payload_bytes;
                job.need_ram_dma_sync = need_ram_dma_sync;
                impl_->enqueue_nvme_job(job);

                unique_slots[i] = static_cast<int64_t>(v);
                unique_gens[i] = vmeta.generation;
                continue;
            }

            throw std::runtime_error(
                "MateAsyncOffloadManager: requested expert is not in VRAM, RAM, or NVMe");
        }

        // Pass 2: wait only if a background NVMe pread() is still running, then insert
        // GPU-side cudaStreamWaitEvent(compute_stream, slot_event, 0) with zero CPU sync.
        for (size_t i = 0; i < unique_slots.size(); ++i) {
            const int32_t v = static_cast<int32_t>(unique_slots[i]);
            const uint64_t expected_gen = unique_gens[i];
            auto& vmeta = impl_->vram_meta[static_cast<size_t>(v)];

            while (vmeta.generation == expected_gen && vmeta.state == SlotState::LOADING_NVME) {
                impl_->state_cv.wait(lk);
            }
            if (vmeta.io_error != 0) {
                int err = vmeta.io_error;
                if (impl_->vram_map.find(vmeta.key) != impl_->vram_map.end() &&
                    impl_->vram_map[vmeta.key] == v) {
                    impl_->vram_map.erase(vmeta.key);
                }
                vmeta.state = SlotState::EMPTY;
                vmeta.io_error = 0;
                impl_->vram_free.push_back(v);
                throw std::runtime_error(
                    std::string("MateAsyncOffloadManager: NVMe pread failed: ") +
                    std::strerror(err));
            }
            if (vmeta.has_event) {
                check_cuda_call(
                    cudaStreamWaitEvent(
                        compute_stream, impl_->vram_events[static_cast<size_t>(v)], 0),
                    "cudaStreamWaitEvent(compute_stream, slot_event)");
            }
        }

        batch_guard.release_locked();
    }

    std::vector<int64_t> out;
    out.reserve(expert_ids.size());
    for (size_t uidx : req_to_uidx) {
        out.push_back(unique_slots[uidx]);
    }
    return out;
}

void MateAsyncOffloadManager::record_compute_done(
    const std::vector<int64_t>& slots,
    int64_t stream_ptr) {
    if (slots.empty()) {
        return;
    }
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(impl_->device_index));
    cudaStream_t compute_stream =
        (stream_ptr != 0)
            ? reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream_ptr))
            : at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(impl_->device_index))
                  .stream();

    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->closed) {
        return;
    }
    for (int64_t s : slots) {
        if (s < 0 || s >= impl_->vram_slots) {
            throw std::invalid_argument("record_compute_done: slot index out of range");
        }
        check_cuda_call(
            cudaEventRecord(impl_->vram_use_events[static_cast<size_t>(s)], compute_stream),
            "cudaEventRecord(vram_use_event)");
        impl_->vram_meta[static_cast<size_t>(s)].has_use_event = true;
    }
}

int32_t MateAsyncOffloadManager::tier_of(int64_t layer_id, int64_t expert_id) const {
    uint64_t key = pack_key(layer_id, expert_id);
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->vram_map.find(key) != impl_->vram_map.end()) {
        return TIER_VRAM;
    }
    if (impl_->ram_map.find(key) != impl_->ram_map.end()) {
        return TIER_RAM;
    }
    if (impl_->nvme_map.find(key) != impl_->nvme_map.end()) {
        return TIER_NVME;
    }
    return TIER_NONE;
}

std::pair<int32_t, int64_t> MateAsyncOffloadManager::get_slot(
    int64_t layer_id,
    int64_t expert_id) const {
    uint64_t key = pack_key(layer_id, expert_id);
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto vit = impl_->vram_map.find(key);
    if (vit != impl_->vram_map.end()) {
        return {TIER_VRAM, static_cast<int64_t>(vit->second)};
    }
    auto rit = impl_->ram_map.find(key);
    if (rit != impl_->ram_map.end()) {
        return {TIER_RAM, static_cast<int64_t>(rit->second)};
    }
    if (impl_->nvme_map.find(key) != impl_->nvme_map.end()) {
        return {TIER_NVME, -1};
    }
    return {TIER_NONE, -1};
}

torch::Tensor MateAsyncOffloadManager::vram_slab() const {
    return impl_->vram_slab;
}

torch::Tensor MateAsyncOffloadManager::ram_slab() const {
    return impl_->ram_slab;
}

torch::Tensor MateAsyncOffloadManager::get_vram_slot_tensor(int64_t slot_idx) const {
    const int64_t max_slots = impl_->vram_slots + (impl_->reserve_zero_slot ? 1 : 0);
    if (slot_idx < 0 || slot_idx >= max_slots) {
        throw std::invalid_argument("vram slot_idx out of range");
    }
    return impl_->vram_slab.select(0, slot_idx);
}

torch::Tensor MateAsyncOffloadManager::get_ram_slot_tensor(int64_t slot_idx) const {
    if (slot_idx < 0 || slot_idx >= impl_->ram_slots) {
        throw std::invalid_argument("ram slot_idx out of range");
    }
    return impl_->ram_slab.select(0, slot_idx);
}

torch::Tensor MateAsyncOffloadManager::get_zero_slot_tensor() const {
    if (!impl_->reserve_zero_slot || impl_->zero_slot_idx < 0) {
        throw std::runtime_error("zero_slot is not reserved on this MateAsyncOffloadManager");
    }
    return impl_->vram_slab.select(0, impl_->zero_slot_idx);
}

OffloadStats MateAsyncOffloadManager::stats() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    OffloadStats st;
    st.vram_hits = impl_->vram_hits;
    st.ram_hits = impl_->ram_hits;
    st.nvme_hits = impl_->nvme_hits;
    st.bytes_h2d = impl_->bytes_h2d;
    st.bytes_nvme = impl_->bytes_nvme;
    st.vram_evictions = impl_->vram_evictions;
    st.ram_evictions = impl_->ram_evictions;
    st.prefetch_issued = impl_->prefetch_issued;
    st.vram_used = static_cast<int64_t>(impl_->vram_map.size());
    st.vram_capacity = impl_->vram_slots;
    st.ram_used = static_cast<int64_t>(impl_->ram_map.size());
    st.ram_capacity = impl_->ram_slots;
    st.pinned_count = static_cast<int64_t>(impl_->pinned_keys.size());
    return st;
}

void MateAsyncOffloadManager::reset_stats() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->vram_hits = 0;
    impl_->ram_hits = 0;
    impl_->nvme_hits = 0;
    impl_->bytes_h2d = 0;
    impl_->bytes_nvme = 0;
    impl_->vram_evictions = 0;
    impl_->ram_evictions = 0;
    impl_->prefetch_issued = 0;
}

void MateAsyncOffloadManager::flush() {
    {
        std::unique_lock<std::mutex> lk(impl_->mu);
        impl_->state_cv.wait(lk, [this]() {
            return impl_->pending_nvme_jobs == 0 || impl_->closed;
        });
        if (impl_->closed) {
            return;
        }
    }
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(impl_->device_index));
    if (impl_->h2d_stream != nullptr) {
        check_cuda_call(cudaStreamSynchronize(impl_->h2d_stream), "cudaStreamSynchronize(h2d)");
    }
}

void MateAsyncOffloadManager::close() {
    impl_->close_impl();
}

int64_t MateAsyncOffloadManager::vram_capacity() const {
    return impl_->vram_slots;
}

int64_t MateAsyncOffloadManager::ram_capacity() const {
    return impl_->ram_slots;
}

int64_t MateAsyncOffloadManager::expert_bytes() const {
    return impl_->expert_bytes;
}

int64_t MateAsyncOffloadManager::device_index() const {
    return impl_->device_index;
}

bool MateAsyncOffloadManager::has_zero_slot() const {
    return impl_->reserve_zero_slot;
}

int64_t MateAsyncOffloadManager::zero_slot_index() const {
    return impl_->zero_slot_idx;
}

bool MateAsyncOffloadManager::direct_io_active() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->direct_io_active;
}

void register_offload_async_ops(pybind11::module_& m) {
    namespace py = pybind11;

    m.attr("OFFLOAD_TIER_NONE") = py::int_(TIER_NONE);
    m.attr("OFFLOAD_TIER_VRAM") = py::int_(TIER_VRAM);
    m.attr("OFFLOAD_TIER_RAM") = py::int_(TIER_RAM);
    m.attr("OFFLOAD_TIER_NVME") = py::int_(TIER_NVME);

    py::class_<MateAsyncOffloadManager, std::shared_ptr<MateAsyncOffloadManager>>(
        m,
        "MateAsyncOffloadManager",
        "Zero-GIL C++/CUDA 3-tier (VRAM / Pinned RAM / NVMe) async expert offload manager")
        .def(
            py::init<int64_t, int64_t, int64_t, int64_t, const std::string&, int64_t, bool>(),
            py::arg("vram_slots"),
            py::arg("ram_slots"),
            py::arg("expert_bytes"),
            py::arg("device_index") = 0,
            py::arg("nvme_path") = "",
            py::arg("io_threads") = 2,
            py::arg("reserve_zero_slot") = false)
        .def(
            "open_nvme_file",
            [](MateAsyncOffloadManager& self,
               const std::string& path,
               bool parse_experts_mate,
               bool use_direct_io) {
                py::gil_scoped_release nogil;
                return self.open_nvme_file(path, parse_experts_mate, use_direct_io);
            },
            py::arg("path"),
            py::arg("parse_experts_mate") = true,
            py::arg("use_direct_io") = false)
        .def(
            "register_nvme_expert",
            [](MateAsyncOffloadManager& self,
               int64_t layer_id,
               int64_t expert_id,
               int64_t file_offset,
               int64_t payload_bytes) {
                py::gil_scoped_release nogil;
                self.register_nvme_expert(layer_id, expert_id, file_offset, payload_bytes);
            },
            py::arg("layer_id"),
            py::arg("expert_id"),
            py::arg("file_offset"),
            py::arg("payload_bytes"))
        .def(
            "stage_ram_expert",
            [](MateAsyncOffloadManager& self,
               int64_t layer_id,
               int64_t expert_id,
               torch::Tensor data) {
                py::gil_scoped_release nogil;
                return self.stage_ram_expert(layer_id, expert_id, std::move(data));
            },
            py::arg("layer_id"),
            py::arg("expert_id"),
            py::arg("data"))
        .def(
            "stage_vram_expert",
            [](MateAsyncOffloadManager& self,
               int64_t layer_id,
               int64_t expert_id,
               torch::Tensor data,
               bool pin) {
                py::gil_scoped_release nogil;
                return self.stage_vram_expert(layer_id, expert_id, std::move(data), pin);
            },
            py::arg("layer_id"),
            py::arg("expert_id"),
            py::arg("data"),
            py::arg("pin") = false)
        .def(
            "pin_expert",
            [](MateAsyncOffloadManager& self, int64_t layer_id, int64_t expert_id) {
                py::gil_scoped_release nogil;
                return self.pin_expert(layer_id, expert_id);
            },
            py::arg("layer_id"),
            py::arg("expert_id"))
        .def(
            "unpin_expert",
            [](MateAsyncOffloadManager& self, int64_t layer_id, int64_t expert_id) {
                py::gil_scoped_release nogil;
                return self.unpin_expert(layer_id, expert_id);
            },
            py::arg("layer_id"),
            py::arg("expert_id"))
        .def(
            "pin_experts",
            [](MateAsyncOffloadManager& self,
               int64_t layer_id,
               const std::vector<int64_t>& expert_ids) {
                py::gil_scoped_release nogil;
                return self.pin_experts(layer_id, expert_ids);
            },
            py::arg("layer_id"),
            py::arg("expert_ids"))
        .def(
            "is_pinned",
            [](const MateAsyncOffloadManager& self, int64_t layer_id, int64_t expert_id) {
                py::gil_scoped_release nogil;
                return self.is_pinned(layer_id, expert_id);
            },
            py::arg("layer_id"),
            py::arg("expert_id"))
        .def(
            "prefetch_experts",
            [](MateAsyncOffloadManager& self,
               int64_t layer_id,
               const std::vector<int64_t>& expert_ids) {
                py::gil_scoped_release nogil;
                return self.prefetch_experts(layer_id, expert_ids);
            },
            py::arg("layer_id"),
            py::arg("expert_ids"))
        .def(
            "wait_and_get_slots",
            [](MateAsyncOffloadManager& self,
               int64_t layer_id,
               const std::vector<int64_t>& expert_ids,
               int64_t stream_ptr) {
                py::gil_scoped_release nogil;
                return self.wait_and_get_slots(layer_id, expert_ids, stream_ptr);
            },
            py::arg("layer_id"),
            py::arg("expert_ids"),
            py::arg("stream_ptr") = 0)
        .def(
            "record_compute_done",
            [](MateAsyncOffloadManager& self,
               const std::vector<int64_t>& slots,
               int64_t stream_ptr) {
                py::gil_scoped_release nogil;
                self.record_compute_done(slots, stream_ptr);
            },
            py::arg("slots"),
            py::arg("stream_ptr") = 0)
        .def(
            "tier_of",
            [](const MateAsyncOffloadManager& self, int64_t layer_id, int64_t expert_id) {
                py::gil_scoped_release nogil;
                return self.tier_of(layer_id, expert_id);
            },
            py::arg("layer_id"),
            py::arg("expert_id"))
        .def(
            "get_slot",
            [](const MateAsyncOffloadManager& self, int64_t layer_id, int64_t expert_id) {
                py::gil_scoped_release nogil;
                return self.get_slot(layer_id, expert_id);
            },
            py::arg("layer_id"),
            py::arg("expert_id"))
        .def("vram_slab", &MateAsyncOffloadManager::vram_slab)
        .def("ram_slab", &MateAsyncOffloadManager::ram_slab)
        .def("get_vram_slot_tensor", &MateAsyncOffloadManager::get_vram_slot_tensor, py::arg("slot_idx"))
        .def("get_ram_slot_tensor", &MateAsyncOffloadManager::get_ram_slot_tensor, py::arg("slot_idx"))
        .def("get_zero_slot_tensor", &MateAsyncOffloadManager::get_zero_slot_tensor)
        .def(
            "stats",
            [](const MateAsyncOffloadManager& self) {
                OffloadStats st;
                {
                    py::gil_scoped_release nogil;
                    st = self.stats();
                }
                py::dict d;
                d["vram_hits"] = st.vram_hits;
                d["ram_hits"] = st.ram_hits;
                d["nvme_hits"] = st.nvme_hits;
                d["bytes_h2d"] = st.bytes_h2d;
                d["bytes_nvme"] = st.bytes_nvme;
                d["vram_evictions"] = st.vram_evictions;
                d["ram_evictions"] = st.ram_evictions;
                d["prefetch_issued"] = st.prefetch_issued;
                d["vram_used"] = st.vram_used;
                d["vram_capacity"] = st.vram_capacity;
                d["ram_used"] = st.ram_used;
                d["ram_capacity"] = st.ram_capacity;
                d["pinned_count"] = st.pinned_count;
                return d;
            })
        .def(
            "reset_stats",
            [](MateAsyncOffloadManager& self) {
                py::gil_scoped_release nogil;
                self.reset_stats();
            })
        .def(
            "flush",
            [](MateAsyncOffloadManager& self) {
                py::gil_scoped_release nogil;
                self.flush();
            })
        .def(
            "close",
            [](MateAsyncOffloadManager& self) {
                py::gil_scoped_release nogil;
                self.close();
            })
        .def_property_readonly("vram_capacity", &MateAsyncOffloadManager::vram_capacity)
        .def_property_readonly("ram_capacity", &MateAsyncOffloadManager::ram_capacity)
        .def_property_readonly("expert_bytes", &MateAsyncOffloadManager::expert_bytes)
        .def_property_readonly("device_index", &MateAsyncOffloadManager::device_index)
        .def_property_readonly("has_zero_slot", &MateAsyncOffloadManager::has_zero_slot)
        .def_property_readonly("zero_slot_index", &MateAsyncOffloadManager::zero_slot_index)
        .def_property_readonly("direct_io_active", &MateAsyncOffloadManager::direct_io_active);
}

}  // namespace mate_offload_async
