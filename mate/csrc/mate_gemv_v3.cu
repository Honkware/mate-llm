// Separate CUDA translation unit for Speed-of-Light v3 GEMV, NF12, and BHSD-FWHT kernels.
// Compiled in parallel with mate_t2tc.cu and mate_cuda_kernels.cu via ninja.
#include "mate_gemv_v3.cuh"

