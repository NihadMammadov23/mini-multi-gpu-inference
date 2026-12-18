// Embedding kernel: token embedding + positional embedding.
// Spec: include/kernels.h. Tests: ./build/test_kernels embedding
#include "common.h"
#include "kernels.h"

// One thread per output element. Consecutive threads read consecutive
// columns of the same wte / wpe row, so loads are coalesced.
__global__ void embedding_kernel(float* __restrict__ out, const int* __restrict__ tokens,
                                 const float* __restrict__ wte, const float* __restrict__ wpe,
                                 int BT, int T, int C, int pos_offset) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= BT * C) return;
    int bt = idx / C;
    int c = idx - bt * C;
    int t = bt % T;
    out[idx] = wte[(size_t)tokens[bt] * C + c] + wpe[(size_t)(pos_offset + t) * C + c];
}

void launch_embedding(float* out, const int* tokens, const float* wte,
                      const float* wpe, int B, int T, int C, int pos_offset,
                      cudaStream_t stream) {
    const int n = B * T * C, block = 256;
    embedding_kernel<<<ceil_div(n, block), block, 0, stream>>>(out, tokens, wte, wpe,
                                                               B * T, T, C, pos_offset);
}
