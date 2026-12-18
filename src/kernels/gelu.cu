// GELU, tanh approximation (HF "gelu_new").
// Spec: include/kernels.h. Tests: ./build/test_kernels gelu
#include "common.h"
#include "kernels.h"

__global__ void gelu_kernel(float* out, const float* in, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float k = 0.7978845608028654f; // sqrt(2 / pi)
    float x = in[i];
    out[i] = 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
}

void launch_gelu(float* out, const float* in, int N, cudaStream_t stream) {
    const int block = 256;
    gelu_kernel<<<ceil_div(N, block), block, 0, stream>>>(out, in, N);
}
