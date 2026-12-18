// LayerNorm kernel (eps = 1e-5, biased variance, as in PyTorch).
// Spec: include/kernels.h. Tests: ./build/test_kernels layernorm
#include "common.h"
#include "kernels.h"

// TODO(Nihad, A2, feature/cuda-kernels)
// Hint: one warp (or block) per row; reduce sum and sum of squares with
// __shfl_down_sync. C = 768 = 24 floats per lane.
void launch_layernorm(float* out, const float* in, const float* weight,
                      const float* bias, int N, int C, cudaStream_t stream) {
    (void)out; (void)in; (void)weight; (void)bias; (void)N; (void)C; (void)stream;
    NOT_IMPLEMENTED();
}
