// Separate CUDA translation unit for T2TC IMMA/NVFP4 GEMM and fused row-split head_sample kernels.
// Compiled in parallel with mate_gemv_v3.cu via ninja to keep per-TU cicc compile time low.
#define MATE_T2TC_ONLY 1
#include "mate_gemv_v3.cuh"

namespace mate_v3 {

void register_gemv_v3_ops(pybind11::module_& m) {
    namespace py = pybind11;
    m.def("mate_cuda_trellis_gemm_t2tc", &mate_v3::mate_cuda_trellis_gemm_t2tc,
          "Direct-to-register Trellis-to-TensorCore GEMM (IMMA.16832 / sm_120a NVFP4 m16n8k64)",
          py::arg("x_rot_i8"),
          py::arg("x_scales"),
          py::arg("packed_u32"),
          py::arg("tile_scales"),
          py::arg("lut_f32"),
          py::arg("residual_opt"),
          py::arg("out_features"),
          py::arg("padded_in"),
          py::arg("subspace_dim"),
          py::arg("bits"),
          py::arg("trellis_depth"),
          py::arg("a0"),
          py::arg("a1"),
          py::arg("out_dtype_code"),
          py::arg("use_nvfp4_sm120a") = false,
          py::arg("deterministic") = false,
          py::arg("fp4_act_mode") = 0);

    m.def("mate_cuda_head_sample_trellis", &mate_v3::mate_cuda_head_sample_trellis,
          "Row-split fused CPTC-TQIR lm_head + top-k/top-p/DICE sampler (zero [M, V] HBM buffer)",
          py::arg("x_rot_i8"),
          py::arg("x_scales"),
          py::arg("packed_u32"),
          py::arg("tile_scales"),
          py::arg("lut_f32"),
          py::arg("vocab_size"),
          py::arg("padded_in"),
          py::arg("subspace_dim"),
          py::arg("bits"),
          py::arg("trellis_depth"),
          py::arg("a0"),
          py::arg("a1"),
          py::arg("temperature"),
          py::arg("top_k"),
          py::arg("top_p"),
          py::arg("rng_seeds_i64"),
          py::arg("out_tokens_opt") = py::none(),
          py::arg("out_probs_opt") = py::none());
}

}  // namespace mate_v3
