// Standalone CUDA TU for 3-tier strictly-lossless MoE offload:
//   1. mate_cuda_doorbell_kick      - 1-thread GPU KICK into host-mapped pinned mailbox
//   2. mate_cuda_doorbell_wait      - 1-thread GPU WAIT via ld.acquire.sys + __nanosleep
//   3. mate_cuda_psr_merge_partials - deterministic ascending logical expert_id PSR merge
//
// Targets sm_89 (Ada) and sm_120a (Blackwell) with CUDA-Graph safety and STACK == 0.

#include "mate_doorbell_moe.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace mate_doorbell {

namespace {

constexpr int DOORBELL_SH_MAX_MISSES = 512;
constexpr int PSR_MAX_ENTRIES = 256;
constexpr int PSR_THREADS = 256;

static inline int doorbell_dtype_to_code(c10::ScalarType st) {
    if (st == torch::kFloat32) return 0;
    if (st == torch::kFloat16) return 1;
    if (st == torch::kBFloat16) return 2;
    TORCH_CHECK(false, "unsupported dtype (expected float32, float16, or bfloat16)");
    return 0;
}

static inline c10::ScalarType doorbell_code_to_dtype(int64_t code) {
    if (code == 0) return torch::kFloat32;
    if (code == 1) return torch::kFloat16;
    if (code == 2) return torch::kBFloat16;
    TORCH_CHECK(false, "unsupported out_dtype_code (expected 0=f32, 1=f16, 2=bf16)");
    return torch::kFloat32;
}

// Resolve a device-accessible pointer from either a CUDA tensor or a pinned host-mapped tensor.
// Safe during CUDA Graph capture because cudaHostGetDevicePointer is a pure host query.
static inline void* resolve_device_accessible_ptr(const torch::Tensor& t, const char* name) {
    if (t.is_cuda()) {
        return t.data_ptr();
    }
    TORCH_CHECK(
        t.is_cpu() && t.is_pinned(),
        name,
        " must be a CUDA tensor or a pinned host-mapped CPU tensor");
    void* dev_ptr = nullptr;
    cudaError_t err = cudaHostGetDevicePointer(&dev_ptr, t.data_ptr(), 0);
    TORCH_CHECK(
        err == cudaSuccess && dev_ptr != nullptr,
        "cudaHostGetDevicePointer failed for ",
        name,
        ": ",
        cudaGetErrorString(err));
    return dev_ptr;
}

__device__ __forceinline__ int32_t ld_acquire_sys_i32(const int32_t* addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    int32_t val;
    asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
    return val;
#else
    __threadfence_system();
    return *reinterpret_cast<const volatile int32_t*>(addr);
#endif
}

__device__ __forceinline__ void st_release_sys_i32(int32_t* addr, int32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.sys.global.s32 [%0], %1;" : : "l"(addr), "r"(val) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile int32_t*>(addr) = val;
    __threadfence_system();
#endif
}

__device__ __forceinline__ float psr_load_f32(
    const void* __restrict__ ptr,
    int64_t idx,
    int dtype_code) {
    if (dtype_code == 0) {
        return reinterpret_cast<const float*>(ptr)[idx];
    }
    if (dtype_code == 1) {
        return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
    }
    return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
}

__device__ __forceinline__ void psr_store_f32(
    void* __restrict__ ptr,
    int64_t idx,
    float val,
    int dtype_code) {
    if (dtype_code == 0) {
        reinterpret_cast<float*>(ptr)[idx] = val;
    } else if (dtype_code == 1) {
        reinterpret_cast<__half*>(ptr)[idx] = __float2half(val);
    } else {
        reinterpret_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16(val);
    }
}

// 1-thread KICK kernel. Uses static __shared__ buffer for sorting so local stack is 0 bytes.
__global__ __launch_bounds__(1, 1) void doorbell_kick_kernel(
    int32_t* __restrict__ mailbox,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ slot_table,
    int32_t total_routes,
    int32_t num_experts,
    int32_t max_misses,
    int32_t layer_id,
    int32_t expected_seq,
    int32_t skip_if_no_miss,
    int32_t zero_slot_id) {
    __shared__ int32_t sh_misses[DOORBELL_SH_MAX_MISSES];

    int32_t cap = max_misses;
    if (cap > DOORBELL_SH_MAX_MISSES) {
        cap = DOORBELL_SH_MAX_MISSES;
    }
    if (cap < 0) {
        cap = 0;
    }

    int32_t n_miss = 0;
    for (int32_t i = 0; i < total_routes; ++i) {
        const int32_t eid = topk_ids[i];
        if (eid < 0 || eid >= num_experts) {
            continue;
        }
        const int32_t slot_val = slot_table[eid];
        const bool is_zero_dummy =
            (zero_slot_id >= 0) && ((slot_val & 0x1FFFFFFF) == zero_slot_id);
        if (slot_val >= 0 && !is_zero_dummy) {
            continue;
        }
        // Check duplicate and find sorted insertion position in SMEM (ascending logical eid).
        bool dup = false;
        int32_t pos = n_miss;
        for (int32_t j = 0; j < n_miss; ++j) {
            const int32_t cur = sh_misses[j];
            if (cur == eid) {
                dup = true;
                break;
            }
            if (cur > eid) {
                pos = j;
                break;
            }
        }
        if (!dup && n_miss < cap) {
            for (int32_t j = n_miss; j > pos; --j) {
                sh_misses[j] = sh_misses[j - 1];
            }
            sh_misses[pos] = eid;
            ++n_miss;
        }
    }

    for (int32_t i = 0; i < n_miss; ++i) {
        mailbox[DOORBELL_OFF_MISS_EIDS + i] = sh_misses[i];
    }
    mailbox[DOORBELL_OFF_MISS_COUNT] = n_miss;
    mailbox[DOORBELL_OFF_LAYER_ID] = layer_id;
    mailbox[DOORBELL_OFF_STATUS_FLAGS] = (n_miss > 0) ? DOORBELL_FLAG_HAS_MISSES : 0;

    int32_t next_seq = expected_seq;
    if (next_seq < 0) {
        const int32_t prev_seq = ld_acquire_sys_i32(&mailbox[DOORBELL_OFF_KICK_SEQ]);
        next_seq = prev_seq + 1;
    }

    if (skip_if_no_miss != 0 && n_miss == 0) {
        // Fast path: 0 cold misses => advance done_seq alongside kick_seq so WAIT exits immediately.
        __threadfence_system();
        st_release_sys_i32(&mailbox[DOORBELL_OFF_DONE_SEQ], next_seq);
        st_release_sys_i32(&mailbox[DOORBELL_OFF_KICK_SEQ], next_seq);
        return;
    }

    __threadfence_system();
    st_release_sys_i32(&mailbox[DOORBELL_OFF_KICK_SEQ], next_seq);
}

// 1-thread WAIT kernel using ld.acquire.sys + __nanosleep to overlap CPU/PCIe miss servicing
// with VRAM-resident Shared+Hot GPU compute inside a single CUDA Graph replay.
__global__ __launch_bounds__(1, 1) void doorbell_wait_kernel(
    int32_t* __restrict__ mailbox,
    int32_t expected_seq,
    uint32_t sleep_ns,
    int64_t max_spins) {
    int32_t target = expected_seq;
    if (target < 0) {
        target = ld_acquire_sys_i32(&mailbox[DOORBELL_OFF_KICK_SEQ]);
    }

    int64_t spins = 0;
    while (true) {
        const int32_t done = ld_acquire_sys_i32(&mailbox[DOORBELL_OFF_DONE_SEQ]);
        if (static_cast<int32_t>(done - target) >= 0) {
            break;
        }
        if (max_spins > 0 && spins >= max_spins) {
            const int32_t flags = ld_acquire_sys_i32(&mailbox[DOORBELL_OFF_STATUS_FLAGS]);
            st_release_sys_i32(&mailbox[DOORBELL_OFF_STATUS_FLAGS], flags | DOORBELL_FLAG_TIMEOUT);
            break;
        }
        ++spins;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        __nanosleep(sleep_ns);
#endif
    }
    __threadfence_system();
}

__device__ __forceinline__ void psr_insert_sorted(
    int32_t* sh_eid,
    int16_t* sh_src,
    int16_t* sh_k,
    int32_t& count,
    int32_t eid,
    int16_t src,
    int16_t k_idx) {
    if (eid < 0 || count >= PSR_MAX_ENTRIES) {
        return;
    }
    int32_t pos = count;
    for (int32_t j = 0; j < count; ++j) {
        const int32_t cur_e = sh_eid[j];
        if (cur_e > eid ||
            (cur_e == eid && (sh_src[j] > src || (sh_src[j] == src && sh_k[j] > k_idx)))) {
            pos = j;
            break;
        }
    }
    for (int32_t j = count; j > pos; --j) {
        sh_eid[j] = sh_eid[j - 1];
        sh_src[j] = sh_src[j - 1];
        sh_k[j] = sh_k[j - 1];
    }
    sh_eid[pos] = eid;
    sh_src[pos] = src;
    sh_k[pos] = k_idx;
    ++count;
}

// Deterministic PSR merge kernel: 1 CTA per token row m, 256 threads striding across H.
// Thread 0 builds the strictly ascending (logical_expert_id, source_id, k_index) schedule
// in static SMEM (zero local stack spills), then all threads accumulate in exact IEEE-754 order.
__global__ __launch_bounds__(PSR_THREADS, 2) void psr_merge_partials_kernel(
    const void* __restrict__ hot_ptr,
    const int32_t* __restrict__ hot_eids,
    const float* __restrict__ hot_weights,
    int32_t k_hot,
    int32_t hot_dtype,
    const void* __restrict__ pcie_ptr,
    const int32_t* __restrict__ pcie_eids,
    const float* __restrict__ pcie_weights,
    int32_t k_pcie,
    int32_t pcie_dtype,
    const void* __restrict__ cpu_ptr,
    const int32_t* __restrict__ cpu_eids,
    const float* __restrict__ cpu_weights,
    int32_t k_cpu,
    int32_t cpu_dtype,
    const void* __restrict__ shared_ptr,
    int32_t shared_dtype,
    void* __restrict__ out_ptr,
    int32_t out_dtype,
    int32_t hidden_size) {
    __shared__ int32_t sh_eid[PSR_MAX_ENTRIES];
    __shared__ int16_t sh_src[PSR_MAX_ENTRIES];
    __shared__ int16_t sh_k[PSR_MAX_ENTRIES];
    __shared__ int32_t sh_count;

    const int32_t m = static_cast<int32_t>(blockIdx.x);

    if (threadIdx.x == 0) {
        int32_t count = 0;

        if (hot_ptr != nullptr && hot_eids != nullptr && k_hot > 0) {
            const int64_t row_off = static_cast<int64_t>(m) * k_hot;
            for (int32_t k = 0; k < k_hot; ++k) {
                psr_insert_sorted(
                    sh_eid, sh_src, sh_k, count,
                    hot_eids[row_off + k], static_cast<int16_t>(0), static_cast<int16_t>(k));
            }
        }
        if (pcie_ptr != nullptr && pcie_eids != nullptr && k_pcie > 0) {
            const int64_t row_off = static_cast<int64_t>(m) * k_pcie;
            for (int32_t k = 0; k < k_pcie; ++k) {
                psr_insert_sorted(
                    sh_eid, sh_src, sh_k, count,
                    pcie_eids[row_off + k], static_cast<int16_t>(1), static_cast<int16_t>(k));
            }
        }
        if (cpu_ptr != nullptr && cpu_eids != nullptr && k_cpu > 0) {
            const int64_t row_off = static_cast<int64_t>(m) * k_cpu;
            for (int32_t k = 0; k < k_cpu; ++k) {
                psr_insert_sorted(
                    sh_eid, sh_src, sh_k, count,
                    cpu_eids[row_off + k], static_cast<int16_t>(2), static_cast<int16_t>(k));
            }
        }

        sh_count = count;
    }

    __syncthreads();

    const int32_t n_active = sh_count;
    const int64_t h_stride = static_cast<int64_t>(hidden_size);
    const int64_t out_row_off = static_cast<int64_t>(m) * h_stride;

    for (int32_t h = static_cast<int32_t>(threadIdx.x); h < hidden_size; h += PSR_THREADS) {
        float acc = 0.0f;
        for (int32_t i = 0; i < n_active; ++i) {
            const int16_t src = sh_src[i];
            const int32_t k_idx = static_cast<int32_t>(sh_k[i]);
            float val = 0.0f;
            if (src == 0) {
                const int64_t slot = static_cast<int64_t>(m) * k_hot + k_idx;
                val = psr_load_f32(hot_ptr, slot * h_stride + h, hot_dtype);
                if (hot_weights != nullptr) {
                    val = __fmul_rn(val, hot_weights[slot]);
                }
            } else if (src == 1) {
                const int64_t slot = static_cast<int64_t>(m) * k_pcie + k_idx;
                val = psr_load_f32(pcie_ptr, slot * h_stride + h, pcie_dtype);
                if (pcie_weights != nullptr) {
                    val = __fmul_rn(val, pcie_weights[slot]);
                }
            } else {
                const int64_t slot = static_cast<int64_t>(m) * k_cpu + k_idx;
                val = psr_load_f32(cpu_ptr, slot * h_stride + h, cpu_dtype);
                if (cpu_weights != nullptr) {
                    val = __fmul_rn(val, cpu_weights[slot]);
                }
            }
            acc = __fadd_rn(acc, val);
        }
        if (shared_ptr != nullptr) {
            const float sv = psr_load_f32(shared_ptr, out_row_off + h, shared_dtype);
            acc = __fadd_rn(acc, sv);
        }
        psr_store_f32(out_ptr, out_row_off + h, acc, out_dtype);
    }
}

__global__ void build_graph_slot_ids_kernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ slot_table,
    int32_t* __restrict__ out_slot_ids,
    int32_t total_routes,
    int32_t num_experts,
    int32_t zero_slot_id) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total_routes) {
        return;
    }
    const int32_t eid = topk_ids[idx];
    if (eid < 0 || eid >= num_experts) {
        out_slot_ids[idx] = zero_slot_id;
        return;
    }
    const int32_t slot_val = slot_table[eid];
    if (slot_val < 0) {
        out_slot_ids[idx] = zero_slot_id;
        return;
    }
    const int32_t phys_slot = slot_val & 0x1FFFFFFF;
    out_slot_ids[idx] = (phys_slot == zero_slot_id) ? zero_slot_id : phys_slot;
}

}  // namespace

void mate_cuda_doorbell_kick(
    torch::Tensor mailbox,
    torch::Tensor topk_ids,
    torch::Tensor slot_table,
    int64_t layer_id,
    int64_t expected_seq,
    bool skip_if_no_miss,
    int64_t zero_slot_id) {
    TORCH_CHECK(mailbox.scalar_type() == torch::kInt32, "mailbox must be int32");
    TORCH_CHECK(mailbox.is_contiguous(), "mailbox must be contiguous");
    TORCH_CHECK(
        mailbox.numel() >= DOORBELL_MAILBOX_HEADER_WORDS,
        "mailbox must have at least ",
        DOORBELL_MAILBOX_HEADER_WORDS,
        " int32 words");
    TORCH_CHECK(topk_ids.is_cuda(), "topk_ids must be a CUDA tensor");
    TORCH_CHECK(slot_table.is_cuda(), "slot_table must be a CUDA tensor");
    TORCH_CHECK(topk_ids.scalar_type() == torch::kInt32, "topk_ids must be int32");
    TORCH_CHECK(slot_table.scalar_type() == torch::kInt32, "slot_table must be int32");

    c10::cuda::CUDAGuard device_guard(topk_ids.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(topk_ids.get_device()).stream();

    auto topk_c = topk_ids.contiguous();
    auto slot_c = slot_table.contiguous();
    int32_t* mailbox_dev = reinterpret_cast<int32_t*>(
        resolve_device_accessible_ptr(mailbox, "mailbox"));

    const int32_t total_routes = static_cast<int32_t>(topk_c.numel());
    const int32_t num_experts = static_cast<int32_t>(slot_c.numel());
    const int32_t max_misses = static_cast<int32_t>(mailbox.numel() - DOORBELL_MAILBOX_HEADER_WORDS);

    doorbell_kick_kernel<<<1, 1, 0, stream>>>(
        mailbox_dev,
        topk_c.data_ptr<int32_t>(),
        slot_c.data_ptr<int32_t>(),
        total_routes,
        num_experts,
        max_misses,
        static_cast<int32_t>(layer_id),
        static_cast<int32_t>(expected_seq),
        skip_if_no_miss ? 1 : 0,
        static_cast<int32_t>(zero_slot_id));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor mate_cuda_build_graph_slot_ids(
    torch::Tensor topk_ids,
    torch::Tensor slot_table,
    int64_t zero_slot_id) {
    TORCH_CHECK(topk_ids.is_cuda(), "topk_ids must be a CUDA tensor");
    TORCH_CHECK(slot_table.is_cuda(), "slot_table must be a CUDA tensor");
    TORCH_CHECK(topk_ids.scalar_type() == torch::kInt32, "topk_ids must be int32");
    TORCH_CHECK(slot_table.scalar_type() == torch::kInt32, "slot_table must be int32");
    TORCH_CHECK(zero_slot_id >= 0, "zero_slot_id must be >= 0");

    c10::cuda::CUDAGuard device_guard(topk_ids.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(topk_ids.get_device()).stream();

    auto topk_c = topk_ids.contiguous();
    auto slot_c = slot_table.contiguous();
    auto out = torch::empty_like(topk_c);

    const int32_t total_routes = static_cast<int32_t>(topk_c.numel());
    if (total_routes > 0) {
        const int32_t num_experts = static_cast<int32_t>(slot_c.numel());
        constexpr int32_t kThreads = 256;
        const int32_t blocks = (total_routes + kThreads - 1) / kThreads;
        build_graph_slot_ids_kernel<<<blocks, kThreads, 0, stream>>>(
            topk_c.data_ptr<int32_t>(),
            slot_c.data_ptr<int32_t>(),
            out.data_ptr<int32_t>(),
            total_routes,
            num_experts,
            static_cast<int32_t>(zero_slot_id));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

void mate_cuda_doorbell_wait(
    torch::Tensor mailbox,
    int64_t expected_seq,
    int64_t sleep_ns,
    int64_t max_spins) {
    TORCH_CHECK(mailbox.scalar_type() == torch::kInt32, "mailbox must be int32");
    TORCH_CHECK(mailbox.is_contiguous(), "mailbox must be contiguous");
    TORCH_CHECK(
        mailbox.numel() >= DOORBELL_MAILBOX_HEADER_WORDS,
        "mailbox must have at least ",
        DOORBELL_MAILBOX_HEADER_WORDS,
        " int32 words");
    TORCH_CHECK(sleep_ns >= 0, "sleep_ns must be non-negative");
    TORCH_CHECK(max_spins >= 0, "max_spins must be non-negative");

    const int dev_idx = mailbox.is_cuda() ? mailbox.get_device() : at::cuda::current_device();
    c10::cuda::CUDAGuard device_guard(torch::Device(torch::kCUDA, dev_idx));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_idx).stream();

    int32_t* mailbox_dev = reinterpret_cast<int32_t*>(
        resolve_device_accessible_ptr(mailbox, "mailbox"));

    const uint32_t clamped_sleep = static_cast<uint32_t>(sleep_ns > 1000000 ? 1000000 : sleep_ns);

    doorbell_wait_kernel<<<1, 1, 0, stream>>>(
        mailbox_dev,
        static_cast<int32_t>(expected_seq),
        clamped_sleep,
        max_spins);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor mate_cuda_psr_merge_partials(
    c10::optional<torch::Tensor> hot_partials_opt,
    c10::optional<torch::Tensor> hot_eids_opt,
    c10::optional<torch::Tensor> pcie_partials_opt,
    c10::optional<torch::Tensor> pcie_eids_opt,
    c10::optional<torch::Tensor> cpu_partials_opt,
    c10::optional<torch::Tensor> cpu_eids_opt,
    c10::optional<torch::Tensor> hot_weights_opt,
    c10::optional<torch::Tensor> pcie_weights_opt,
    c10::optional<torch::Tensor> cpu_weights_opt,
    c10::optional<torch::Tensor> shared_out_opt,
    c10::optional<torch::Tensor> out_opt,
    int64_t out_dtype_code) {
    int64_t batch_m = -1;
    int64_t hidden_size = -1;
    c10::optional<torch::Device> cuda_dev = c10::nullopt;

    auto inspect_source = [&](
        const c10::optional<torch::Tensor>& p_opt,
        const c10::optional<torch::Tensor>& e_opt,
        const c10::optional<torch::Tensor>& w_opt,
        const char* label,
        torch::Tensor& p_out,
        torch::Tensor& e_out,
        torch::Tensor& w_out,
        const void*& p_ptr,
        const int32_t*& e_ptr,
        const float*& w_ptr,
        int32_t& k_out,
        int32_t& dtype_out) {
        p_ptr = nullptr;
        e_ptr = nullptr;
        w_ptr = nullptr;
        k_out = 0;
        dtype_out = 0;
        if (!p_opt.has_value() || p_opt->numel() == 0) {
            return;
        }
        TORCH_CHECK(e_opt.has_value(), label, "_eids must be provided when ", label, "_partials is non-empty");
        p_out = p_opt->contiguous();
        e_out = e_opt->contiguous();
        TORCH_CHECK(p_out.dim() == 3, label, "_partials must have shape [M, K, H]");
        TORCH_CHECK(e_out.dim() == 2, label, "_eids must have shape [M, K]");
        TORCH_CHECK(e_out.scalar_type() == torch::kInt32, label, "_eids must be int32");
        TORCH_CHECK(
            p_out.size(0) == e_out.size(0) && p_out.size(1) == e_out.size(1),
            label,
            "_partials and ",
            label,
            "_eids shape mismatch");

        if (batch_m < 0) {
            batch_m = p_out.size(0);
            hidden_size = p_out.size(2);
        } else {
            TORCH_CHECK(p_out.size(0) == batch_m, label, "_partials batch size mismatch");
            TORCH_CHECK(p_out.size(2) == hidden_size, label, "_partials hidden_size mismatch");
        }
        if (p_out.is_cuda() && !cuda_dev.has_value()) {
            cuda_dev = p_out.device();
        }
        if (e_out.is_cuda() && !cuda_dev.has_value()) {
            cuda_dev = e_out.device();
        }

        k_out = static_cast<int32_t>(p_out.size(1));
        dtype_out = doorbell_dtype_to_code(p_out.scalar_type());
        p_ptr = resolve_device_accessible_ptr(p_out, label);
        e_ptr = reinterpret_cast<const int32_t*>(resolve_device_accessible_ptr(e_out, label));

        if (w_opt.has_value() && w_opt->numel() > 0) {
            w_out = w_opt->contiguous();
            TORCH_CHECK(w_out.scalar_type() == torch::kFloat32, label, "_weights must be float32");
            TORCH_CHECK(
                w_out.dim() == 2 && w_out.size(0) == batch_m && w_out.size(1) == k_out,
                label,
                "_weights must have shape [M, K]");
            w_ptr = reinterpret_cast<const float*>(resolve_device_accessible_ptr(w_out, label));
        }
    };

    torch::Tensor hot_p, hot_e, hot_w;
    torch::Tensor pcie_p, pcie_e, pcie_w;
    torch::Tensor cpu_p, cpu_e, cpu_w;
    const void* hot_ptr = nullptr;
    const int32_t* hot_eids_ptr = nullptr;
    const float* hot_w_ptr = nullptr;
    int32_t k_hot = 0;
    int32_t hot_dtype = 0;

    const void* pcie_ptr = nullptr;
    const int32_t* pcie_eids_ptr = nullptr;
    const float* pcie_w_ptr = nullptr;
    int32_t k_pcie = 0;
    int32_t pcie_dtype = 0;

    const void* cpu_ptr = nullptr;
    const int32_t* cpu_eids_ptr = nullptr;
    const float* cpu_w_ptr = nullptr;
    int32_t k_cpu = 0;
    int32_t cpu_dtype = 0;

    inspect_source(
        hot_partials_opt, hot_eids_opt, hot_weights_opt, "hot",
        hot_p, hot_e, hot_w, hot_ptr, hot_eids_ptr, hot_w_ptr, k_hot, hot_dtype);
    inspect_source(
        pcie_partials_opt, pcie_eids_opt, pcie_weights_opt, "pcie",
        pcie_p, pcie_e, pcie_w, pcie_ptr, pcie_eids_ptr, pcie_w_ptr, k_pcie, pcie_dtype);
    inspect_source(
        cpu_partials_opt, cpu_eids_opt, cpu_weights_opt, "cpu",
        cpu_p, cpu_e, cpu_w, cpu_ptr, cpu_eids_ptr, cpu_w_ptr, k_cpu, cpu_dtype);

    torch::Tensor shared_c;
    const void* shared_ptr = nullptr;
    int32_t shared_dtype = 0;
    if (shared_out_opt.has_value() && shared_out_opt->numel() > 0) {
        shared_c = shared_out_opt->contiguous();
        TORCH_CHECK(shared_c.dim() == 2, "shared_out must have shape [M, H]");
        if (batch_m < 0) {
            batch_m = shared_c.size(0);
            hidden_size = shared_c.size(1);
        } else {
            TORCH_CHECK(
                shared_c.size(0) == batch_m && shared_c.size(1) == hidden_size,
                "shared_out shape mismatch");
        }
        if (shared_c.is_cuda() && !cuda_dev.has_value()) {
            cuda_dev = shared_c.device();
        }
        shared_dtype = doorbell_dtype_to_code(shared_c.scalar_type());
        shared_ptr = resolve_device_accessible_ptr(shared_c, "shared_out");
    }

    if (out_opt.has_value() && out_opt->numel() > 0 && out_opt->is_cuda() && !cuda_dev.has_value()) {
        cuda_dev = out_opt->device();
    }
    TORCH_CHECK(batch_m >= 0 && hidden_size >= 0, "at least one partial or shared_out tensor must be provided");
    TORCH_CHECK(
        static_cast<int64_t>(k_hot) + static_cast<int64_t>(k_pcie) + static_cast<int64_t>(k_cpu) <= PSR_MAX_ENTRIES,
        "total partials per token exceeds PSR_MAX_ENTRIES (",
        PSR_MAX_ENTRIES,
        ")");

    const torch::Device target_dev = cuda_dev.has_value()
        ? *cuda_dev
        : torch::Device(torch::kCUDA, at::cuda::current_device());
    c10::cuda::CUDAGuard device_guard(target_dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(target_dev.index()).stream();

    const c10::ScalarType out_st = doorbell_code_to_dtype(out_dtype_code);
    torch::Tensor out;
    if (out_opt.has_value() && out_opt->numel() > 0) {
        out = *out_opt;
        TORCH_CHECK(out.is_cuda() && out.is_contiguous(), "out_opt must be contiguous CUDA tensor");
        TORCH_CHECK(
            out.dim() == 2 && out.size(0) == batch_m && out.size(1) == hidden_size,
            "out_opt must have shape [M, H]");
        TORCH_CHECK(out.scalar_type() == out_st, "out_opt dtype must match out_dtype_code");
    } else {
        out = torch::empty(
            {batch_m, hidden_size},
            torch::TensorOptions().dtype(out_st).device(target_dev));
    }

    if (batch_m == 0 || hidden_size == 0) {
        return out;
    }

    const dim3 grid(static_cast<unsigned int>(batch_m));
    const dim3 block(PSR_THREADS);
    psr_merge_partials_kernel<<<grid, block, 0, stream>>>(
        hot_ptr,
        hot_eids_ptr,
        hot_w_ptr,
        k_hot,
        hot_dtype,
        pcie_ptr,
        pcie_eids_ptr,
        pcie_w_ptr,
        k_pcie,
        pcie_dtype,
        cpu_ptr,
        cpu_eids_ptr,
        cpu_w_ptr,
        k_cpu,
        cpu_dtype,
        shared_ptr,
        shared_dtype,
        out.data_ptr(),
        static_cast<int32_t>(out_dtype_code),
        static_cast<int32_t>(hidden_size));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

void register_doorbell_ops(pybind11::module_& m) {
    namespace py = pybind11;

    m.def("mate_cuda_doorbell_kick", &mate_cuda_doorbell_kick,
          "1-thread CUDA-Graph-safe GPU doorbell KICK into host-mapped pinned mailbox",
          py::arg("mailbox"),
          py::arg("topk_ids"),
          py::arg("slot_table"),
          py::arg("layer_id") = 0,
          py::arg("expected_seq") = -1,
          py::arg("skip_if_no_miss") = false,
          py::arg("zero_slot_id") = -1);

    m.def("mate_cuda_build_graph_slot_ids", &mate_cuda_build_graph_slot_ids,
          "CUDA-Graph-safe mapping from logical topk_ids to VRAM slot indices with zero-slot fallback",
          py::arg("topk_ids"),
          py::arg("slot_table"),
          py::arg("zero_slot_id"));

    m.def("mate_cuda_doorbell_wait", &mate_cuda_doorbell_wait,
          "1-thread CUDA-Graph-safe GPU doorbell WAIT polling done_seq via ld.acquire.sys",
          py::arg("mailbox"),
          py::arg("expected_seq") = -1,
          py::arg("sleep_ns") = 64,
          py::arg("max_spins") = 0);

    m.def("mate_cuda_psr_merge_partials", &mate_cuda_psr_merge_partials,
          "Deterministic ascending logical expert_id PSR merge across VRAM hot, PCIe cold, and CPU HRQ partials",
          py::arg("hot_partials_opt") = c10::nullopt,
          py::arg("hot_eids_opt") = c10::nullopt,
          py::arg("pcie_partials_opt") = c10::nullopt,
          py::arg("pcie_eids_opt") = c10::nullopt,
          py::arg("cpu_partials_opt") = c10::nullopt,
          py::arg("cpu_eids_opt") = c10::nullopt,
          py::arg("hot_weights_opt") = c10::nullopt,
          py::arg("pcie_weights_opt") = c10::nullopt,
          py::arg("cpu_weights_opt") = c10::nullopt,
          py::arg("shared_out_opt") = c10::nullopt,
          py::arg("out_opt") = c10::nullopt,
          py::arg("out_dtype_code") = 0);
}

}  // namespace mate_doorbell
