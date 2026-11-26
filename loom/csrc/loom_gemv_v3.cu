// Separate CUDA translation unit for Speed-of-Light v3 GEMV, TC v3, NF12, and BHSD-FWHT kernels.
// Compiled in parallel with loom_cuda_kernels.cu via ninja.
#include "loom_gemv_v3.cuh"

namespace loom_v3 {

void register_gemv_v3_ops(pybind11::module_& m) {
    (void)m;
}

}  // namespace loom_v3
