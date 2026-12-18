// Glue kernels used between cuBLAS calls: bias add and residual add.
// Spec: include/kernels.h. Tests: ./build/test_kernels add_bias residual
#include "common.h"
#include "kernels.h"

__global__ void add_bias_kernel(float* x, const float* __restrict__ bias, int N, int C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N * C) return;
    x[i] += bias[i % C];
}

__global__ void residual_add_kernel(float* x, const float* __restrict__ y, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    x[i] += y[i];
}

void launch_add_bias(float* x, const float* bias, int N, int C,
                     cudaStream_t stream) {
    const int block = 256;
    add_bias_kernel<<<ceil_div(N * C, block), block, 0, stream>>>(x, bias, N, C);
}

void launch_residual_add(float* x, const float* y, int N, cudaStream_t stream) {
    const int block = 256;
    residual_add_kernel<<<ceil_div(N, block), block, 0, stream>>>(x, y, N);
}
