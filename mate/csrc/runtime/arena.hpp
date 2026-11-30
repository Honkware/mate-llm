#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef MATE_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

#ifdef __linux__
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace mate::runtime {

constexpr size_t kDefaultArenaAlignment = 256;
constexpr size_t kHugePageBytes = 2ULL * 1024ULL * 1024ULL;

struct NumaAllocOptions {
    int numa_node = -1;
    bool use_thp_2m = true;
    bool strict_bind = false;
};

inline int numa_mbind_range(void* ptr, size_t len, int numa_node) noexcept {
    if (ptr == nullptr || len == 0 || numa_node < 0) {
        return 0;
    }
#if defined(__linux__) && defined(SYS_mbind)
    constexpr int kMpolBind = 2;
    unsigned long nodemask[16] = {};
    const size_t bits_per_word = sizeof(unsigned long) * 8;
    const size_t word = static_cast<size_t>(numa_node) / bits_per_word;
    const size_t bit = static_cast<size_t>(numa_node) % bits_per_word;
    if (word >= 16) {
        return -1;
    }
    nodemask[word] = 1UL << bit;
    const unsigned long maxnode = static_cast<unsigned long>(numa_node) + 2UL;
    const long rc = ::syscall(SYS_mbind, ptr, len, kMpolBind, nodemask, maxnode, 0UL);
    return (rc == 0) ? 0 : -1;
#else
    (void)ptr;
    (void)len;
    (void)numa_node;
    return -1;
#endif
}

inline size_t align_up(size_t value, size_t alignment) {
    if (alignment <= 1) {
        return value;
    }
    const size_t mask = alignment - 1;
    return (value + mask) & ~mask;
}

inline bool is_power_of_two(size_t value) {
    return value != 0 && (value & (value - 1)) == 0;
}

struct ArenaMark {
    size_t offset = 0;
};

// Static bump-allocated VRAM arena (falls back to 256B-aligned host memory or
// NUMA-bound 2 MiB THP mmap when built without CUDA).
class VramArena {
public:
    VramArena() = default;

    explicit VramArena(size_t capacity_bytes) {
        init(capacity_bytes);
    }

    VramArena(size_t capacity_bytes, NumaAllocOptions opts) {
        init_numa(capacity_bytes, opts);
    }

    ~VramArena() {
        release();
    }

    VramArena(const VramArena&) = delete;
    VramArena& operator=(const VramArena&) = delete;

    VramArena(VramArena&& other) noexcept
        : base_(other.base_),
          capacity_(other.capacity_),
          offset_(other.offset_),
          is_device_(other.is_device_),
          is_mmap_(other.is_mmap_),
          numa_node_(other.numa_node_),
          thp_advised_(other.thp_advised_) {
        other.base_ = nullptr;
        other.capacity_ = 0;
        other.offset_ = 0;
        other.is_device_ = false;
        other.is_mmap_ = false;
        other.numa_node_ = -1;
        other.thp_advised_ = false;
    }

    VramArena& operator=(VramArena&& other) noexcept {
        if (this != &other) {
            release();
            base_ = other.base_;
            capacity_ = other.capacity_;
            offset_ = other.offset_;
            is_device_ = other.is_device_;
            is_mmap_ = other.is_mmap_;
            numa_node_ = other.numa_node_;
            thp_advised_ = other.thp_advised_;
            other.base_ = nullptr;
            other.capacity_ = 0;
            other.offset_ = 0;
            other.is_device_ = false;
            other.is_mmap_ = false;
            other.numa_node_ = -1;
            other.thp_advised_ = false;
        }
        return *this;
    }

    void init(size_t capacity_bytes) {
        release();
        if (capacity_bytes == 0) {
            return;
        }
        const size_t alloc_bytes = align_up(capacity_bytes, kDefaultArenaAlignment);
#ifdef MATE_HAS_CUDA
        void* ptr = nullptr;
        cudaError_t err = cudaMalloc(&ptr, alloc_bytes);
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("VramArena cudaMalloc failed: ") + cudaGetErrorString(err));
        }
        base_ = static_cast<uint8_t*>(ptr);
        is_device_ = true;
#else
        void* ptr = nullptr;
        if (posix_memalign(&ptr, kDefaultArenaAlignment, alloc_bytes) != 0 || ptr == nullptr) {
            throw std::bad_alloc();
        }
        base_ = static_cast<uint8_t*>(ptr);
        is_device_ = false;
#endif
        capacity_ = alloc_bytes;
        offset_ = 0;
        is_mmap_ = false;
        numa_node_ = -1;
        thp_advised_ = false;
    }

    void init_numa(size_t capacity_bytes, NumaAllocOptions opts = {}) {
        release();
        if (capacity_bytes == 0) {
            return;
        }
#ifdef MATE_HAS_CUDA
        (void)opts;
        init(capacity_bytes);
        return;
#elif defined(__linux__)
        constexpr size_t kPageAlign = 4096;
        const size_t alloc_bytes = align_up(capacity_bytes, kPageAlign);
        void* ptr = ::mmap(
            nullptr,
            alloc_bytes,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0);
        if (ptr == MAP_FAILED) {
            throw std::bad_alloc();
        }

        // Apply THP advice and NUMA mbind BEFORE first touch so pages fault on target node.
        bool thp_ok = false;
#ifdef MADV_HUGEPAGE
        if (opts.use_thp_2m) {
            thp_ok = (::madvise(ptr, alloc_bytes, MADV_HUGEPAGE) == 0);
        }
#endif
        int bound_node = -1;
        if (opts.numa_node >= 0) {
            const int rc = numa_mbind_range(ptr, alloc_bytes, opts.numa_node);
            if (rc == 0) {
                bound_node = opts.numa_node;
            } else if (opts.strict_bind) {
                ::munmap(ptr, alloc_bytes);
                throw std::runtime_error(
                    "VramArena::init_numa strict mbind failed for NUMA node " +
                    std::to_string(opts.numa_node));
            }
        }

        base_ = static_cast<uint8_t*>(ptr);
        capacity_ = alloc_bytes;
        offset_ = 0;
        is_device_ = false;
        is_mmap_ = true;
        numa_node_ = bound_node;
        thp_advised_ = thp_ok;
#else
        (void)opts;
        init(capacity_bytes);
#endif
    }

    void release() noexcept {
        if (base_ != nullptr) {
#ifdef MATE_HAS_CUDA
            if (is_device_) {
                cudaFree(base_);
            } else {
                std::free(base_);
            }
#elif defined(__linux__)
            if (is_mmap_) {
                ::munmap(base_, capacity_);
            } else {
                std::free(base_);
            }
#else
            std::free(base_);
#endif
            base_ = nullptr;
        }
        capacity_ = 0;
        offset_ = 0;
        is_device_ = false;
        is_mmap_ = false;
        numa_node_ = -1;
        thp_advised_ = false;
    }

    void* try_alloc(size_t bytes, size_t alignment = kDefaultArenaAlignment) noexcept {
        if (alignment == 0) {
            alignment = kDefaultArenaAlignment;
        }
        if (!is_power_of_two(alignment)) {
            return nullptr;
        }
        if (base_ == nullptr) {
            return nullptr;
        }
        const uintptr_t base_addr = reinterpret_cast<uintptr_t>(base_);
        const uintptr_t cur_addr = base_addr + offset_;
        const uintptr_t aligned_addr = align_up(cur_addr, alignment);
        if (aligned_addr < cur_addr) {
            return nullptr;
        }
        const size_t aligned_offset = static_cast<size_t>(aligned_addr - base_addr);
        if (aligned_offset > capacity_ || bytes > capacity_ - aligned_offset) {
            return nullptr;
        }
        offset_ = aligned_offset + bytes;
        return base_ + aligned_offset;
    }

    void* alloc(size_t bytes, size_t alignment = kDefaultArenaAlignment) {
        if (alignment == 0) {
            alignment = kDefaultArenaAlignment;
        }
        if (!is_power_of_two(alignment)) {
            throw std::invalid_argument("VramArena alignment must be a power of two");
        }
        void* ptr = try_alloc(bytes, alignment);
        if (ptr == nullptr) {
            throw std::bad_alloc();
        }
        return ptr;
    }

    template <typename T>
    T* alloc_typed(size_t count, size_t alignment = kDefaultArenaAlignment) {
        const size_t effective_align = alignment < alignof(T) ? alignof(T) : alignment;
        return static_cast<T*>(alloc(count * sizeof(T), effective_align));
    }

    ArenaMark mark() const noexcept {
        return ArenaMark{offset_};
    }

    void reset(const ArenaMark& m) {
        if (m.offset > offset_) {
            throw std::out_of_range("ArenaMark offset exceeds current arena offset");
        }
        offset_ = m.offset;
    }

    void reset() noexcept {
        offset_ = 0;
    }

    void* base_ptr() noexcept { return base_; }
    const void* base_ptr() const noexcept { return base_; }
    size_t capacity() const noexcept { return capacity_; }
    size_t used() const noexcept { return offset_; }
    size_t remaining() const noexcept { return capacity_ - offset_; }
    bool is_device() const noexcept { return is_device_; }
    bool is_mmap() const noexcept { return is_mmap_; }
    int numa_node() const noexcept { return numa_node_; }
    bool thp_advised() const noexcept { return thp_advised_; }

private:
    uint8_t* base_ = nullptr;
    size_t capacity_ = 0;
    size_t offset_ = 0;
    bool is_device_ = false;
    bool is_mmap_ = false;
    int numa_node_ = -1;
    bool thp_advised_ = false;
};

class ScopedArenaMark {
public:
    explicit ScopedArenaMark(VramArena& arena) noexcept
        : arena_(arena), mark_(arena.mark()) {}

    ~ScopedArenaMark() noexcept {
        if (active_) {
            arena_.reset(mark_);
        }
    }

    ScopedArenaMark(const ScopedArenaMark&) = delete;
    ScopedArenaMark& operator=(const ScopedArenaMark&) = delete;

    void release() noexcept { active_ = false; }
    ArenaMark mark() const noexcept { return mark_; }

private:
    VramArena& arena_;
    ArenaMark mark_;
    bool active_ = true;
};

// Fixed-size KV cache page allocator backed by a contiguous slab with an O(1)
// stack-based free list.
class KvPagePool {
public:
    static constexpr int32_t kInvalidPage = -1;

    KvPagePool() = default;

    KvPagePool(VramArena& arena, uint32_t num_pages, size_t page_bytes,
               size_t page_alignment = kDefaultArenaAlignment) {
        init_from_arena(arena, num_pages, page_bytes, page_alignment);
    }

    KvPagePool(uint32_t num_pages, size_t page_bytes,
               size_t page_alignment = kDefaultArenaAlignment) {
        init_owned(num_pages, page_bytes, page_alignment);
    }

    void init_from_arena(VramArena& arena, uint32_t num_pages, size_t page_bytes,
                         size_t page_alignment = kDefaultArenaAlignment) {
        owned_arena_.release();
        if (page_alignment == 0 || !is_power_of_two(page_alignment)) {
            throw std::invalid_argument("KvPagePool alignment must be a power of two");
        }
        page_bytes_ = page_bytes;
        page_stride_ = align_up(page_bytes, page_alignment);
        num_pages_ = num_pages;
        if (num_pages_ == 0 || page_stride_ == 0) {
            base_ = nullptr;
            free_stack_.clear();
            allocated_.clear();
            return;
        }
        const size_t total_bytes = static_cast<size_t>(num_pages_) * page_stride_;
        base_ = static_cast<uint8_t*>(arena.alloc(total_bytes, page_alignment));
        init_free_list();
    }

    void init_owned(uint32_t num_pages, size_t page_bytes,
                    size_t page_alignment = kDefaultArenaAlignment) {
        if (page_alignment == 0 || !is_power_of_two(page_alignment)) {
            throw std::invalid_argument("KvPagePool alignment must be a power of two");
        }
        page_bytes_ = page_bytes;
        page_stride_ = align_up(page_bytes, page_alignment);
        num_pages_ = num_pages;
        if (num_pages_ == 0 || page_stride_ == 0) {
            owned_arena_.release();
            base_ = nullptr;
            free_stack_.clear();
            allocated_.clear();
            return;
        }
        const size_t total_bytes = static_cast<size_t>(num_pages_) * page_stride_;
        owned_arena_.init(total_bytes + page_alignment);
        base_ = static_cast<uint8_t*>(owned_arena_.alloc(total_bytes, page_alignment));
        init_free_list();
    }

    int32_t alloc_page() noexcept {
        if (free_top_ == 0) {
            return kInvalidPage;
        }
        const int32_t page_id = free_stack_[--free_top_];
        allocated_[static_cast<size_t>(page_id)] = 1;
        return page_id;
    }

    bool free_page(int32_t page_id) noexcept {
        if (page_id < 0 || static_cast<uint32_t>(page_id) >= num_pages_) {
            return false;
        }
        const size_t idx = static_cast<size_t>(page_id);
        if (allocated_[idx] == 0) {
            return false;
        }
        allocated_[idx] = 0;
        free_stack_[free_top_++] = page_id;
        return true;
    }

    void reset() noexcept {
        init_free_list();
    }

    void* page_ptr(int32_t page_id) noexcept {
        if (base_ == nullptr || page_id < 0 || static_cast<uint32_t>(page_id) >= num_pages_) {
            return nullptr;
        }
        return base_ + static_cast<size_t>(page_id) * page_stride_;
    }

    const void* page_ptr(int32_t page_id) const noexcept {
        if (base_ == nullptr || page_id < 0 || static_cast<uint32_t>(page_id) >= num_pages_) {
            return nullptr;
        }
        return base_ + static_cast<size_t>(page_id) * page_stride_;
    }

    uint32_t total_pages() const noexcept { return num_pages_; }
    uint32_t free_count() const noexcept { return free_top_; }
    uint32_t used_count() const noexcept { return num_pages_ - free_top_; }
    size_t page_bytes() const noexcept { return page_bytes_; }
    size_t page_stride() const noexcept { return page_stride_; }

private:
    void init_free_list() {
        free_stack_.resize(num_pages_);
        allocated_.assign(num_pages_, 0);
        // Push in reverse so the first allocations hand out pages 0, 1, 2, ...
        for (uint32_t i = 0; i < num_pages_; ++i) {
            free_stack_[i] = static_cast<int32_t>(num_pages_ - 1 - i);
        }
        free_top_ = num_pages_;
    }

    VramArena owned_arena_;
    uint8_t* base_ = nullptr;
    uint32_t num_pages_ = 0;
    size_t page_bytes_ = 0;
    size_t page_stride_ = 0;
    std::vector<int32_t> free_stack_;
    std::vector<uint8_t> allocated_;
    uint32_t free_top_ = 0;
};

// U30: FlatCake flat peer DRAM / NVMe layer-major 4 KiB-aligned KV pool with
// a ping-pong HBM/compute staging window.
constexpr size_t kFlatCakePageAlign = 4096;

enum class FlatCakeTier : uint8_t {
    kNone = 0,
    kDram = 1,
    kNvme = 2,
};

struct FlatCakeConfig {
    uint32_t num_layers = 0;
    uint32_t slots_per_layer = 0;
    size_t page_bytes = kFlatCakePageAlign;
    uint32_t dram_slots_per_layer = 0;
    uint32_t ping_pong_slots = 2;
    uint32_t window_pages = 16;
    NumaAllocOptions numa_opts = {};
    std::string nvme_backing_path = {};
    bool use_direct_io = false;
};

class FlatCakeKvPool {
public:
    FlatCakeKvPool() = default;

    explicit FlatCakeKvPool(const FlatCakeConfig& cfg) {
        init(cfg);
    }

    ~FlatCakeKvPool() {
        release();
    }

    FlatCakeKvPool(const FlatCakeKvPool&) = delete;
    FlatCakeKvPool& operator=(const FlatCakeKvPool&) = delete;

    FlatCakeKvPool(FlatCakeKvPool&& other) noexcept
        : dram_arena_(std::move(other.dram_arena_)),
          window_arena_(std::move(other.window_arena_)),
          io_bounce_arena_(std::move(other.io_bounce_arena_)),
          dram_base_(other.dram_base_),
          window_base_(other.window_base_),
          io_bounce_(other.io_bounce_),
          num_layers_(other.num_layers_),
          slots_per_layer_(other.slots_per_layer_),
          dram_slots_per_layer_(other.dram_slots_per_layer_),
          nvme_slots_per_layer_(other.nvme_slots_per_layer_),
          ping_pong_slots_(other.ping_pong_slots_),
          window_pages_(other.window_pages_),
          page_bytes_(other.page_bytes_),
          page_stride_(other.page_stride_),
          nvme_fd_(other.nvme_fd_),
          nvme_direct_fd_(other.nvme_direct_fd_),
          direct_io_active_(other.direct_io_active_),
          dram_hits_(other.dram_hits_),
          nvme_reads_(other.nvme_reads_),
          nvme_writes_(other.nvme_writes_),
          ping_pong_stages_(other.ping_pong_stages_) {
        other.dram_base_ = nullptr;
        other.window_base_ = nullptr;
        other.io_bounce_ = nullptr;
        other.num_layers_ = 0;
        other.slots_per_layer_ = 0;
        other.dram_slots_per_layer_ = 0;
        other.nvme_slots_per_layer_ = 0;
        other.ping_pong_slots_ = 0;
        other.window_pages_ = 0;
        other.page_bytes_ = 0;
        other.page_stride_ = 0;
        other.nvme_fd_ = -1;
        other.nvme_direct_fd_ = -1;
        other.direct_io_active_ = false;
        other.dram_hits_ = 0;
        other.nvme_reads_ = 0;
        other.nvme_writes_ = 0;
        other.ping_pong_stages_ = 0;
    }

    FlatCakeKvPool& operator=(FlatCakeKvPool&& other) noexcept {
        if (this != &other) {
            release();
            dram_arena_ = std::move(other.dram_arena_);
            window_arena_ = std::move(other.window_arena_);
            io_bounce_arena_ = std::move(other.io_bounce_arena_);
            dram_base_ = other.dram_base_;
            window_base_ = other.window_base_;
            io_bounce_ = other.io_bounce_;
            num_layers_ = other.num_layers_;
            slots_per_layer_ = other.slots_per_layer_;
            dram_slots_per_layer_ = other.dram_slots_per_layer_;
            nvme_slots_per_layer_ = other.nvme_slots_per_layer_;
            ping_pong_slots_ = other.ping_pong_slots_;
            window_pages_ = other.window_pages_;
            page_bytes_ = other.page_bytes_;
            page_stride_ = other.page_stride_;
            nvme_fd_ = other.nvme_fd_;
            nvme_direct_fd_ = other.nvme_direct_fd_;
            direct_io_active_ = other.direct_io_active_;
            dram_hits_ = other.dram_hits_;
            nvme_reads_ = other.nvme_reads_;
            nvme_writes_ = other.nvme_writes_;
            ping_pong_stages_ = other.ping_pong_stages_;

            other.dram_base_ = nullptr;
            other.window_base_ = nullptr;
            other.io_bounce_ = nullptr;
            other.num_layers_ = 0;
            other.slots_per_layer_ = 0;
            other.dram_slots_per_layer_ = 0;
            other.nvme_slots_per_layer_ = 0;
            other.ping_pong_slots_ = 0;
            other.window_pages_ = 0;
            other.page_bytes_ = 0;
            other.page_stride_ = 0;
            other.nvme_fd_ = -1;
            other.nvme_direct_fd_ = -1;
            other.direct_io_active_ = false;
            other.dram_hits_ = 0;
            other.nvme_reads_ = 0;
            other.nvme_writes_ = 0;
            other.ping_pong_stages_ = 0;
        }
        return *this;
    }

    void init(const FlatCakeConfig& cfg) {
        release();
        if (cfg.num_layers == 0 || cfg.slots_per_layer == 0 || cfg.page_bytes == 0) {
            throw std::invalid_argument(
                "FlatCakeKvPool requires num_layers > 0, slots_per_layer > 0, and page_bytes > 0");
        }
        if (cfg.ping_pong_slots < 2) {
            throw std::invalid_argument("FlatCakeKvPool requires ping_pong_slots >= 2");
        }

        num_layers_ = cfg.num_layers;
        slots_per_layer_ = cfg.slots_per_layer;
        dram_slots_per_layer_ = std::min(cfg.dram_slots_per_layer, cfg.slots_per_layer);
        nvme_slots_per_layer_ = slots_per_layer_ - dram_slots_per_layer_;
        ping_pong_slots_ = cfg.ping_pong_slots;
        window_pages_ = cfg.window_pages > 0 ? cfg.window_pages : 1U;
        page_bytes_ = cfg.page_bytes;
        page_stride_ = align_up(cfg.page_bytes, kFlatCakePageAlign);

        // Layer-major flat peer DRAM slab via NUMA + 2 MiB THP mmap.
        if (dram_slots_per_layer_ > 0) {
            const size_t total_dram_bytes =
                static_cast<size_t>(num_layers_) *
                static_cast<size_t>(dram_slots_per_layer_) *
                page_stride_;
            dram_arena_.init_numa(total_dram_bytes + kFlatCakePageAlign, cfg.numa_opts);
            dram_base_ = static_cast<uint8_t*>(
                dram_arena_.alloc(total_dram_bytes, kFlatCakePageAlign));
            std::memset(dram_base_, 0, total_dram_bytes);
        }

        // Ping-pong HBM/compute staging window (4 KiB aligned).
        {
            const size_t total_window_bytes =
                static_cast<size_t>(ping_pong_slots_) *
                static_cast<size_t>(window_pages_) *
                page_stride_;
            window_arena_.init(total_window_bytes + kFlatCakePageAlign);
            window_base_ = static_cast<uint8_t*>(
                window_arena_.alloc(total_window_bytes, kFlatCakePageAlign));
            std::memset(window_base_, 0, total_window_bytes);
        }

        // Optional 4 KiB-aligned peer NVMe backing file for overflow/cold slots.
        if (nvme_slots_per_layer_ > 0 && !cfg.nvme_backing_path.empty()) {
#ifdef __linux__
            io_bounce_arena_.init(page_stride_ + kFlatCakePageAlign);
            io_bounce_ = static_cast<uint8_t*>(
                io_bounce_arena_.alloc(page_stride_, kFlatCakePageAlign));
            std::memset(io_bounce_, 0, page_stride_);

            const int fd = ::open(cfg.nvme_backing_path.c_str(), O_RDWR | O_CREAT, 0600);
            if (fd < 0) {
                release();
                throw std::runtime_error(
                    "FlatCakeKvPool failed to open NVMe backing file: " + cfg.nvme_backing_path);
            }
            nvme_fd_ = fd;

            const uint64_t total_nvme_bytes =
                static_cast<uint64_t>(num_layers_) *
                static_cast<uint64_t>(nvme_slots_per_layer_) *
                static_cast<uint64_t>(page_stride_);
            if (::ftruncate(nvme_fd_, static_cast<off_t>(total_nvme_bytes)) != 0) {
                release();
                throw std::runtime_error(
                    "FlatCakeKvPool ftruncate failed for NVMe backing file: " +
                    cfg.nvme_backing_path);
            }

            if (cfg.use_direct_io) {
#ifdef O_DIRECT
                const int dfd = ::open(cfg.nvme_backing_path.c_str(), O_RDWR | O_DIRECT, 0600);
                if (dfd >= 0) {
                    nvme_direct_fd_ = dfd;
                    direct_io_active_ = true;
                } else {
                    nvme_direct_fd_ = -1;
                    direct_io_active_ = false;
                }
#else
                nvme_direct_fd_ = -1;
                direct_io_active_ = false;
#endif
            }
#else
            (void)cfg;
#endif
        }
    }

    void release() noexcept {
#ifdef __linux__
        if (nvme_direct_fd_ >= 0) {
            ::close(nvme_direct_fd_);
            nvme_direct_fd_ = -1;
        }
        if (nvme_fd_ >= 0) {
            ::close(nvme_fd_);
            nvme_fd_ = -1;
        }
#endif
        direct_io_active_ = false;
        dram_arena_.release();
        window_arena_.release();
        io_bounce_arena_.release();
        dram_base_ = nullptr;
        window_base_ = nullptr;
        io_bounce_ = nullptr;
        num_layers_ = 0;
        slots_per_layer_ = 0;
        dram_slots_per_layer_ = 0;
        nvme_slots_per_layer_ = 0;
        ping_pong_slots_ = 0;
        window_pages_ = 0;
        page_bytes_ = 0;
        page_stride_ = 0;
        dram_hits_ = 0;
        nvme_reads_ = 0;
        nvme_writes_ = 0;
        ping_pong_stages_ = 0;
    }

    FlatCakeTier tier_of(uint32_t layer_id, uint32_t slot_id) const noexcept {
        if (layer_id >= num_layers_ || slot_id >= slots_per_layer_) {
            return FlatCakeTier::kNone;
        }
        if (slot_id < dram_slots_per_layer_ && dram_base_ != nullptr) {
            return FlatCakeTier::kDram;
        }
        if (slot_id >= dram_slots_per_layer_ && nvme_fd_ >= 0) {
            return FlatCakeTier::kNvme;
        }
        return FlatCakeTier::kNone;
    }

    void* dram_page_ptr(uint32_t layer_id, uint32_t slot_id) noexcept {
        if (tier_of(layer_id, slot_id) != FlatCakeTier::kDram) {
            return nullptr;
        }
        const size_t flat_idx =
            static_cast<size_t>(layer_id) * static_cast<size_t>(dram_slots_per_layer_) +
            static_cast<size_t>(slot_id);
        return dram_base_ + flat_idx * page_stride_;
    }

    const void* dram_page_ptr(uint32_t layer_id, uint32_t slot_id) const noexcept {
        if (tier_of(layer_id, slot_id) != FlatCakeTier::kDram) {
            return nullptr;
        }
        const size_t flat_idx =
            static_cast<size_t>(layer_id) * static_cast<size_t>(dram_slots_per_layer_) +
            static_cast<size_t>(slot_id);
        return dram_base_ + flat_idx * page_stride_;
    }

    uint64_t nvme_page_offset(uint32_t layer_id, uint32_t slot_id) const noexcept {
        if (layer_id >= num_layers_ || slot_id < dram_slots_per_layer_ ||
            slot_id >= slots_per_layer_) {
            return 0;
        }
        const uint64_t nvme_slot = static_cast<uint64_t>(slot_id - dram_slots_per_layer_);
        const uint64_t flat_idx =
            static_cast<uint64_t>(layer_id) * static_cast<uint64_t>(nvme_slots_per_layer_) +
            nvme_slot;
        return flat_idx * static_cast<uint64_t>(page_stride_);
    }

    bool write_page(uint32_t layer_id, uint32_t slot_id, const void* src, size_t nbytes) noexcept {
        if (src == nullptr || nbytes > page_stride_) {
            return false;
        }
        const FlatCakeTier tier = tier_of(layer_id, slot_id);
        if (tier == FlatCakeTier::kDram) {
            uint8_t* dst = static_cast<uint8_t*>(dram_page_ptr(layer_id, slot_id));
            if (dst == nullptr) {
                return false;
            }
            if (nbytes > 0) {
                std::memcpy(dst, src, nbytes);
            }
            if (nbytes < page_stride_) {
                std::memset(dst + nbytes, 0, page_stride_ - nbytes);
            }
            ++dram_hits_;
            return true;
        }
        if (tier == FlatCakeTier::kNvme) {
#ifdef __linux__
            if (io_bounce_ == nullptr) {
                return false;
            }
            if (nbytes > 0) {
                std::memcpy(io_bounce_, src, nbytes);
            }
            if (nbytes < page_stride_) {
                std::memset(io_bounce_ + nbytes, 0, page_stride_ - nbytes);
            }
            const off_t file_off = static_cast<off_t>(nvme_page_offset(layer_id, slot_id));
            if (!pwrite_aligned_page(io_bounce_, page_stride_, file_off)) {
                return false;
            }
            ++nvme_writes_;
            return true;
#else
            return false;
#endif
        }
        return false;
    }

    bool read_page(uint32_t layer_id, uint32_t slot_id, void* dst, size_t nbytes) noexcept {
        if (dst == nullptr || nbytes > page_stride_) {
            return false;
        }
        const FlatCakeTier tier = tier_of(layer_id, slot_id);
        if (tier == FlatCakeTier::kDram) {
            const uint8_t* src = static_cast<const uint8_t*>(dram_page_ptr(layer_id, slot_id));
            if (src == nullptr) {
                return false;
            }
            if (nbytes > 0) {
                std::memcpy(dst, src, nbytes);
            }
            ++dram_hits_;
            return true;
        }
        if (tier == FlatCakeTier::kNvme) {
#ifdef __linux__
            if (io_bounce_ == nullptr) {
                return false;
            }
            const off_t file_off = static_cast<off_t>(nvme_page_offset(layer_id, slot_id));
            if (!pread_aligned_page(io_bounce_, page_stride_, file_off)) {
                return false;
            }
            if (nbytes > 0) {
                std::memcpy(dst, io_bounce_, nbytes);
            }
            ++nvme_reads_;
            return true;
#else
            return false;
#endif
        }
        return false;
    }

    uint32_t window_slot(uint32_t layer_id) const noexcept {
        return ping_pong_slots_ > 0 ? (layer_id % ping_pong_slots_) : 0U;
    }

    void* window_ptr(uint32_t win_slot, size_t page_idx = 0) noexcept {
        if (window_base_ == nullptr || win_slot >= ping_pong_slots_ || page_idx >= window_pages_) {
            return nullptr;
        }
        const size_t flat_idx =
            static_cast<size_t>(win_slot) * static_cast<size_t>(window_pages_) + page_idx;
        return window_base_ + flat_idx * page_stride_;
    }

    const void* window_ptr(uint32_t win_slot, size_t page_idx = 0) const noexcept {
        if (window_base_ == nullptr || win_slot >= ping_pong_slots_ || page_idx >= window_pages_) {
            return nullptr;
        }
        const size_t flat_idx =
            static_cast<size_t>(win_slot) * static_cast<size_t>(window_pages_) + page_idx;
        return window_base_ + flat_idx * page_stride_;
    }

    void* stage_to_ping_pong(
        uint32_t layer_id,
        uint32_t slot_id,
        uint32_t win_slot,
        size_t page_idx = 0) noexcept {
        void* dst = window_ptr(win_slot, page_idx);
        if (dst == nullptr) {
            return nullptr;
        }
        if (!read_page(layer_id, slot_id, dst, page_stride_)) {
            return nullptr;
        }
        ++ping_pong_stages_;
        return dst;
    }

    size_t stage_layer_to_window(
        uint32_t layer_id,
        const int32_t* slot_ids,
        size_t count) noexcept {
        if (slot_ids == nullptr || count == 0 || window_base_ == nullptr) {
            return 0;
        }
        const uint32_t wslot = window_slot(layer_id);
        const size_t limit = std::min(count, static_cast<size_t>(window_pages_));
        size_t staged = 0;
        for (size_t i = 0; i < limit; ++i) {
            if (slot_ids[i] < 0) {
                continue;
            }
            const uint32_t sid = static_cast<uint32_t>(slot_ids[i]);
            if (stage_to_ping_pong(layer_id, sid, wslot, staged) != nullptr) {
                ++staged;
            }
        }
        return staged;
    }

    uint32_t num_layers() const noexcept { return num_layers_; }
    uint32_t slots_per_layer() const noexcept { return slots_per_layer_; }
    uint32_t dram_slots_per_layer() const noexcept { return dram_slots_per_layer_; }
    uint32_t nvme_slots_per_layer() const noexcept { return nvme_slots_per_layer_; }
    uint32_t ping_pong_slots() const noexcept { return ping_pong_slots_; }
    uint32_t window_pages() const noexcept { return window_pages_; }
    size_t page_bytes() const noexcept { return page_bytes_; }
    size_t page_stride() const noexcept { return page_stride_; }
    uint64_t dram_hits() const noexcept { return dram_hits_; }
    uint64_t nvme_reads() const noexcept { return nvme_reads_; }
    uint64_t nvme_writes() const noexcept { return nvme_writes_; }
    uint64_t ping_pong_stages() const noexcept { return ping_pong_stages_; }
    bool is_direct_io_active() const noexcept { return direct_io_active_; }
    bool dram_thp_advised() const noexcept { return dram_arena_.thp_advised(); }
    int dram_numa_node() const noexcept { return dram_arena_.numa_node(); }

private:
#ifdef __linux__
    static bool pwrite_all(int fd, const uint8_t* buf, size_t nbytes, off_t off, int* err_out) noexcept {
        size_t written = 0;
        while (written < nbytes) {
            const ssize_t rc = ::pwrite(
                fd,
                buf + written,
                nbytes - written,
                off + static_cast<off_t>(written));
            if (rc < 0) {
                if (errno == EINTR) {
                    continue;
                }
                if (err_out != nullptr) {
                    *err_out = errno;
                }
                return false;
            }
            if (rc == 0) {
                if (err_out != nullptr) {
                    *err_out = EIO;
                }
                return false;
            }
            written += static_cast<size_t>(rc);
        }
        return true;
    }

    static bool pread_all(int fd, uint8_t* buf, size_t nbytes, off_t off, int* err_out) noexcept {
        size_t total_read = 0;
        while (total_read < nbytes) {
            const ssize_t rc = ::pread(
                fd,
                buf + total_read,
                nbytes - total_read,
                off + static_cast<off_t>(total_read));
            if (rc < 0) {
                if (errno == EINTR) {
                    continue;
                }
                if (err_out != nullptr) {
                    *err_out = errno;
                }
                return false;
            }
            if (rc == 0) {
                if (err_out != nullptr) {
                    *err_out = EIO;
                }
                return false;
            }
            total_read += static_cast<size_t>(rc);
        }
        return true;
    }

    bool pwrite_aligned_page(const uint8_t* buf, size_t nbytes, off_t off) noexcept {
        if (direct_io_active_ && nvme_direct_fd_ >= 0) {
            int err = 0;
            if (pwrite_all(nvme_direct_fd_, buf, nbytes, off, &err)) {
                return true;
            }
            if (err == EINVAL) {
                // Clean buffered fallback if filesystem rejects O_DIRECT at runtime.
                ::close(nvme_direct_fd_);
                nvme_direct_fd_ = -1;
                direct_io_active_ = false;
            } else {
                return false;
            }
        }
        return pwrite_all(nvme_fd_, buf, nbytes, off, nullptr);
    }

    bool pread_aligned_page(uint8_t* buf, size_t nbytes, off_t off) noexcept {
        if (direct_io_active_ && nvme_direct_fd_ >= 0) {
            int err = 0;
            if (pread_all(nvme_direct_fd_, buf, nbytes, off, &err)) {
                return true;
            }
            if (err == EINVAL) {
                // Clean buffered fallback if filesystem rejects O_DIRECT at runtime.
                ::close(nvme_direct_fd_);
                nvme_direct_fd_ = -1;
                direct_io_active_ = false;
            } else {
                return false;
            }
        }
        return pread_all(nvme_fd_, buf, nbytes, off, nullptr);
    }
#endif

    VramArena dram_arena_;
    VramArena window_arena_;
    VramArena io_bounce_arena_;
    uint8_t* dram_base_ = nullptr;
    uint8_t* window_base_ = nullptr;
    uint8_t* io_bounce_ = nullptr;
    uint32_t num_layers_ = 0;
    uint32_t slots_per_layer_ = 0;
    uint32_t dram_slots_per_layer_ = 0;
    uint32_t nvme_slots_per_layer_ = 0;
    uint32_t ping_pong_slots_ = 0;
    uint32_t window_pages_ = 0;
    size_t page_bytes_ = 0;
    size_t page_stride_ = 0;
    int nvme_fd_ = -1;
    int nvme_direct_fd_ = -1;
    bool direct_io_active_ = false;
    uint64_t dram_hits_ = 0;
    uint64_t nvme_reads_ = 0;
    uint64_t nvme_writes_ = 0;
    uint64_t ping_pong_stages_ = 0;
};

}  // namespace mate::runtime
