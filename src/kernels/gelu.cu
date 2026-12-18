// GELU, tanh approximation (HF "gelu_new").
// Spec: include/kernels.h. Tests: ./build/test_kernels gelu
#include "common.h"
#include "kernels.h"

// TODO(Nihad, A2, feature/cuda-kernels)
void launch_gelu(float* out, const float* in, int N, cudaStream_t stream) {
    (void)out; (void)in; (void)N; (void)stream;
    NOT_IMPLEMENTED();
}
