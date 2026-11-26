// Separate CUDA translation unit for Speed-of-Light v3 GEMV, NF12, and BHSD-FWHT kernels.
// Compiled in parallel with loom_t2tc.cu and loom_cuda_kernels.cu via ninja.
#include "loom_gemv_v3.cuh"

