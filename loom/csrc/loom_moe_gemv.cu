// Separate CUDA translation unit for grouped MoE CPTC-TQIR kernels.
#include "loom_moe_gemv.cuh"

namespace loom_moe {

void register_moe_ops(pybind11::module_& m) {
    (void)m;
}

}  // namespace loom_moe
