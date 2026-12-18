// LayerNorm kernel (eps = 1e-5, biased variance, as in PyTorch).
// Spec: include/kernels.h. Tests: ./build/test_kernels layernorm
#include "common.h"
#include "kernels.h"
#include "reduce.cuh"

// One warp per row. Two passes over the row (mean, then variance around the
// mean) are numerically safer than sum / sum-of-squares, and a 768-float row
// is only 3 KB, so the second read hits L1/L2.
// In-place (out == in) is safe: each lane reads x[i] before writing out[i],
// and the statistics are complete before any write.
__global__ void layernorm_kernel(float* out, const float* in, const float* __restrict__ weight,
                                 const float* __restrict__ bias, int N, int C) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (row >= N) return;

    const float* x = in + (size_t)row * C;
    float* y = out + (size_t)row * C;

    float sum = 0.0f;
    for (int i = lane; i < C; i += WARP_SIZE) sum += x[i];
    const float mean = warp_sum(sum) / C;

    float var = 0.0f;
    for (int i = lane; i < C; i += WARP_SIZE) {
        float d = x[i] - mean;
        var += d * d;
    }
    const float rstd = rsqrtf(warp_sum(var) / C + 1e-5f);

    for (int i = lane; i < C; i += WARP_SIZE)
        y[i] = (x[i] - mean) * rstd * weight[i] + bias[i];
}

void launch_layernorm(float* out, const float* in, const float* weight,
                      const float* bias, int N, int C, cudaStream_t stream) {
    const int block = 256, rows_per_block = block / WARP_SIZE;
    layernorm_kernel<<<ceil_div(N, rows_per_block), block, 0, stream>>>(out, in, weight, bias, N, C);
}
