// Glue kernels used between cuBLAS calls: bias add and residual add.
// Spec: include/kernels.h. Tests: ./build/test_kernels add_bias residual
#include "common.h"
#include "kernels.h"

// TODO(Nihad, A2, feature/cuda-kernels)
void launch_add_bias(float* x, const float* bias, int N, int C,
                     cudaStream_t stream) {
    (void)x; (void)bias; (void)N; (void)C; (void)stream;
    NOT_IMPLEMENTED();
}

// TODO(Nihad, A2, feature/cuda-kernels)
void launch_residual_add(float* x, const float* y, int N, cudaStream_t stream) {
    (void)x; (void)y; (void)N; (void)stream;
    NOT_IMPLEMENTED();
}
