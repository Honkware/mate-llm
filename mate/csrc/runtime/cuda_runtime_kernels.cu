// Pure-CUDA runtime kernels for bare-metal C++20 mate-serve.
// Zero PyTorch and zero Python dependencies: uses only CUDA Runtime API.

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kBlockThreads = 256;
constexpr int kWarpSize = 32;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int wid = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem[wid] = val;
    }
    __syncthreads();
    const int num_warps = (blockDim.x + kWarpSize - 1) / kWarpSize;
    val = (threadIdx.x < num_warps) ? smem[lane] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__ void rmsnorm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int32_t rows,
    int32_t cols,
    float eps,
    float weight_offset
) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows || cols <= 0) {
        return;
    }
    __shared__ float smem[kBlockThreads / kWarpSize];
    __shared__ float s_inv_rms;

    const float* x_row = x + static_cast<int64_t>(row) * static_cast<int64_t>(cols);
    float* out_row = out + static_cast<int64_t>(row) * static_cast<int64_t>(cols);

    float local_sq = 0.0f;
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < cols; c += static_cast<int32_t>(blockDim.x)) {
        const float v = x_row[c];
        local_sq += v * v;
    }
    const float total_sq = block_reduce_sum(local_sq, smem);
    if (threadIdx.x == 0) {
        s_inv_rms = rsqrtf(total_sq / static_cast<float>(cols) + eps);
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < cols; c += static_cast<int32_t>(blockDim.x)) {
        const float weight = (w != nullptr) ? (w[c] + weight_offset) : (1.0f + weight_offset);
        out_row[c] = x_row[c] * inv_rms * weight;
    }
}

__global__ void swiglu_f32_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int32_t n
) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n) {
        return;
    }
    const float g = gate[idx];
    const float silu = g / (1.0f + expf(-g));
    out[idx] = silu * up[idx];
}

__global__ void rope_f32_kernel(
    float* __restrict__ x,
    int32_t n_heads,
    int32_t head_dim,
    int32_t pos,
    float theta
) {
    const int32_t half = head_dim / 2;
    const int32_t tid = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t total = n_heads * half;
    if (tid >= total || half <= 0) {
        return;
    }
    const int32_t h = tid / half;
    const int32_t i = tid % half;
    const float freq = powf(theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
    const float angle = static_cast<float>(pos) * freq;
    float s = 0.0f;
    float c = 1.0f;
    sincosf(angle, &s, &c);

    float* head = x + static_cast<int64_t>(h) * static_cast<int64_t>(head_dim);
    const float x0 = head[i];
    const float x1 = head[i + half];
    head[i] = x0 * c - x1 * s;
    head[i + half] = x0 * s + x1 * c;
}

__global__ void linear_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ svh,
    float* __restrict__ out,
    int32_t out_dim,
    int32_t in_dim
) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= out_dim || in_dim <= 0) {
        return;
    }
    __shared__ float smem[kBlockThreads / kWarpSize];

    const float* w_row = w + static_cast<int64_t>(row) * static_cast<int64_t>(in_dim);
    float acc = 0.0f;
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < in_dim; c += static_cast<int32_t>(blockDim.x)) {
        acc += x[c] * w_row[c];
    }
    const float total = block_reduce_sum(acc, smem);
    if (threadIdx.x == 0) {
        const float scale = (svh != nullptr) ? svh[row] : 1.0f;
        out[row] = total * scale;
    }
}

__global__ void argmax_f32_kernel(
    const float* __restrict__ logits,
    int32_t vocab_size,
    int32_t* __restrict__ out_idx
) {
    if (vocab_size <= 0) {
        if (threadIdx.x == 0) {
            *out_idx = 0;
        }
        return;
    }
    __shared__ float s_val[kBlockThreads / kWarpSize];
    __shared__ int32_t s_idx[kBlockThreads / kWarpSize];

    float best_val = -INFINITY;
    int32_t best_idx = INT32_MAX;
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < vocab_size; i += static_cast<int32_t>(blockDim.x)) {
        const float v = logits[i];
        if (v > best_val || (v == best_val && i < best_idx)) {
            best_val = v;
            best_idx = i;
        }
    }

    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        const float other_val = __shfl_down_sync(0xFFFFFFFFu, best_val, offset);
        const int32_t other_idx = __shfl_down_sync(0xFFFFFFFFu, best_idx, offset);
        if (other_val > best_val || (other_val == best_val && other_idx < best_idx)) {
            best_val = other_val;
            best_idx = other_idx;
        }
    }

    const int lane = threadIdx.x & (kWarpSize - 1);
    const int wid = threadIdx.x >> 5;
    if (lane == 0) {
        s_val[wid] = best_val;
        s_idx[wid] = best_idx;
    }
    __syncthreads();

    if (wid == 0) {
        const int num_warps = (blockDim.x + kWarpSize - 1) / kWarpSize;
        float w_val = (lane < num_warps) ? s_val[lane] : -INFINITY;
        int32_t w_idx = (lane < num_warps) ? s_idx[lane] : INT32_MAX;
        for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
            const float other_val = __shfl_down_sync(0xFFFFFFFFu, w_val, offset);
            const int32_t other_idx = __shfl_down_sync(0xFFFFFFFFu, w_idx, offset);
            if (other_val > w_val || (other_val == w_val && other_idx < w_idx)) {
                w_val = other_val;
                w_idx = other_idx;
            }
        }
        if (lane == 0) {
            *out_idx = (w_idx == INT32_MAX) ? 0 : w_idx;
        }
    }
}

}  // namespace

extern "C" {

int32_t mate_cuda_rt_device_available() {
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    return (err == cudaSuccess && count > 0) ? 1 : 0;
}

int32_t mate_cuda_rt_rmsnorm_f32(
    const float* x,
    const float* w,
    float* out,
    int32_t rows,
    int32_t cols,
    float eps,
    float weight_offset,
    void* stream
) {
    if (!x || !out || rows <= 0 || cols <= 0) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    const cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    rmsnorm_f32_kernel<<<static_cast<uint32_t>(rows), kBlockThreads, 0, cu_stream>>>(
        x, w, out, rows, cols, eps, weight_offset
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t mate_cuda_rt_swiglu_f32(
    const float* gate,
    const float* up,
    float* out,
    int32_t n,
    void* stream
) {
    if (!gate || !up || !out || n <= 0) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    const cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const uint32_t grid = static_cast<uint32_t>((n + kBlockThreads - 1) / kBlockThreads);
    swiglu_f32_kernel<<<grid, kBlockThreads, 0, cu_stream>>>(gate, up, out, n);
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t mate_cuda_rt_rope_f32(
    float* x,
    int32_t n_heads,
    int32_t head_dim,
    int32_t pos,
    float theta,
    void* stream
) {
    if (!x || n_heads <= 0 || head_dim <= 1) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    const int32_t total = n_heads * (head_dim / 2);
    const cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const uint32_t grid = static_cast<uint32_t>((total + kBlockThreads - 1) / kBlockThreads);
    rope_f32_kernel<<<grid, kBlockThreads, 0, cu_stream>>>(x, n_heads, head_dim, pos, theta);
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t mate_cuda_rt_linear_f32(
    const float* x,
    const float* w,
    const float* svh,
    float* out,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
) {
    if (!x || !w || !out || out_dim <= 0 || in_dim <= 0) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    const cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    linear_f32_kernel<<<static_cast<uint32_t>(out_dim), kBlockThreads, 0, cu_stream>>>(
        x, w, svh, out, out_dim, in_dim
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t mate_cuda_rt_argmax_f32(
    const float* logits,
    int32_t vocab_size,
    int32_t* out_idx,
    void* stream
) {
    if (!logits || !out_idx || vocab_size <= 0) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    const cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    argmax_f32_kernel<<<1, kBlockThreads, 0, cu_stream>>>(logits, vocab_size, out_idx);
    return static_cast<int32_t>(cudaGetLastError());
}

}  // extern "C"
