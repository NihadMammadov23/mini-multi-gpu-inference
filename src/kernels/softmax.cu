// Scaled causal softmax over attention scores.
// Spec: include/kernels.h. Tests: ./build/test_kernels softmax
#include <cfloat>

#include "common.h"
#include "kernels.h"
#include "reduce.cuh"

// One warp per row of att [BNH * Tq, Tk]. Query row i (absolute position
// q_offset + i) may attend keys 0..q_offset + i. Subtracting the row max
// before exp keeps exp() in range; masked entries are written as 0 so the
// following att @ V matmul can run over all Tk columns.
__global__ void causal_softmax_kernel(float* att, int rows, int Tq, int Tk, int q_offset,
                                      float scale) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (row >= rows) return;

    float* x = att + (size_t)row * Tk;
    const int last = min(q_offset + row % Tq, Tk - 1); // last key this query may see

    float mx = -FLT_MAX;
    for (int j = lane; j <= last; j += WARP_SIZE) mx = fmaxf(mx, x[j] * scale);
    mx = warp_max(mx);

    float sum = 0.0f;
    for (int j = lane; j <= last; j += WARP_SIZE) sum += expf(x[j] * scale - mx);
    const float inv = 1.0f / warp_sum(sum);

    for (int j = lane; j < Tk; j += WARP_SIZE)
        x[j] = (j <= last) ? expf(x[j] * scale - mx) * inv : 0.0f;
}

void launch_causal_softmax(float* att, int BNH, int Tq, int Tk, int q_offset,
                           float scale, cudaStream_t stream) {
    const int rows = BNH * Tq, block = 256, rows_per_block = block / WARP_SIZE;
    causal_softmax_kernel<<<ceil_div(rows, rows_per_block), block, 0, stream>>>(
        att, rows, Tq, Tk, q_offset, scale);
}
