#pragma once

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
#include <sys/mman.h>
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

}  // namespace mate::runtime
