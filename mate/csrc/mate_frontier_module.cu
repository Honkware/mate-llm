// Lazy-compiled frontier CUDA extension module for mate.
// Registers the 9 frontier translation units separately from mate_cuda_ext_core
// so cold JIT compilation of core decode kernels stays fast (<45s).

#include <torch/extension.h>

#include "mate_e8_v3.cuh"
#include "mate_moe_gemv.cuh"
#include "mate_hyper_res.cuh"
#include "mate_sparse_r4kv.cuh"
#include "mate_doorbell_moe.cuh"
#include "mate_nvfp4_moe.cuh"
#include "mate_spec_gpu.cuh"
#include "mate_inkling_engine.cuh"
#include "mate_offload_async.cuh"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mate_cuda_e8_decode_attn_v3", &mate_e8_v3::mate_cuda_e8_decode_attn_v3,
          "Warp-coalesced zero-spill pure-ALU E8 decode attention v3 (M_Q=1)");

    mate_moe::register_moe_ops(m);
    mate_hyper::register_hyper_res_ops(m);
    mate_sparse_kv::register_sparse_kv_ops(m);
    mate_doorbell::register_doorbell_ops(m);
    mate_nvfp4_moe::register_nvfp4_moe_ops(m);
    mate_spec_gpu::register_spec_gpu_ops(m);
    mate_inkling::register_inkling_engine_ops(m);
    mate_offload_async::register_offload_async_ops(m);
}
