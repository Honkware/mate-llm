// Separate CUDA translation unit for T2TC IMMA/NVFP4 GEMM and fused row-split head_sample kernels.
// Compiled in parallel with mate_gemv_v3.cu via ninja to keep per-TU cicc compile time low.
#define MATE_T2TC_ONLY 1
#include "mate_gemv_v3.cuh"
#include "mate_imma_m8.cuh"

namespace mate_imma_m8 {

void register_t2tc_ops(pybind11::module_& m) {
    namespace py = pybind11;
    m.def("mate_cuda_trellis_ih4_imma_m8", &mate_imma_m8::mate_cuda_trellis_ih4_imma_m8,
          "Register-unpacked Poly-ALU Swap-AB IMMA.16832 GEMV/GEMM for M=1..8",
          py::arg("x_rot_i8"),
          py::arg("x_scales"),
          py::arg("packed"),
          py::arg("tile_scales"),
          py::arg("lut_f32"),
          py::arg("out_features"),
          py::arg("padded_in"),
          py::arg("bits"),
          py::arg("trellis_depth"),
          py::arg("a0"),
          py::arg("a1"),
          py::arg("subspace_dim"),
          py::arg("residual") = py::none(),
          py::arg("out_dtype_code") = 0,
          py::arg("svh") = py::none(),
          py::arg("x_bias") = py::none(),
          py::arg("kernel_mode") = 0);

    m.def("mate_cuda_quantize_rotated_i8", &mate_imma_m8::mate_cuda_quantize_rotated_i8,
          "Single-launch warp-reduced per-group symmetric INT8 activation quantizer",
          py::arg("x_rot"),
          py::arg("subspace_dim") = 128);

    m.def("mate_cuda_signed_fwht_i8", &mate_imma_m8::mate_cuda_signed_fwht_i8,
          "Single-launch fused zero-pad + signs_in + warp-butterfly FWHT + INT8 quantizer",
          py::arg("x"),
          py::arg("signs_in"),
          py::arg("padded_in"),
          py::arg("subspace_dim") = 128);
}

}  // namespace mate_imma_m8

namespace mate_v3 {

torch::Tensor mate_cuda_trellis_gemv_v3_i8_batched_preq(
    torch::Tensor x_i8,
    torch::Tensor x_scales,
    torch::Tensor packed,
    torch::Tensor tile_scales,
    torch::Tensor lut_f32,
    int64_t out_features,
    int64_t padded_in,
    int64_t bits,
    int64_t trellis_depth,
    int64_t a0,
    int64_t a1,
    int64_t subspace_dim,
    int64_t out_dtype_code,
    c10::optional<torch::Tensor> residual,
    c10::optional<torch::Tensor> x_bias,
    c10::optional<torch::Tensor> svh);

void register_gemv_v3_ops(pybind11::module_& m) {
    namespace py = pybind11;
    m.def("mate_cuda_trellis_gemv_v3_i8_batched_preq",
          &mate_v3::mate_cuda_trellis_gemv_v3_i8_batched_preq,
          "Batched M=2..16 Stream-K / DP4A INT8 trellis GEMV from pre-quantized activations",
          py::arg("x_i8"),
          py::arg("x_scales"),
          py::arg("packed"),
          py::arg("tile_scales"),
          py::arg("lut_f32"),
          py::arg("out_features"),
          py::arg("padded_in"),
          py::arg("bits"),
          py::arg("trellis_depth"),
          py::arg("a0"),
          py::arg("a1"),
          py::arg("subspace_dim"),
          py::arg("out_dtype_code"),
          py::arg("residual") = c10::nullopt,
          py::arg("x_bias") = c10::nullopt,
          py::arg("svh") = c10::nullopt);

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

    mate_imma_m8::register_t2tc_ops(m);
}

}  // namespace mate_v3
