// Next-token selection: greedy argmax and temperature sampling.
// Spec: include/kernels.h. Tests: ./build/test_kernels argmax
#include "common.h"
#include "kernels.h"

// TODO(Nihad, A2, feature/cuda-kernels)
// Hint: one block per batch row, block-wide (value, index) max reduction.
// Ties: pick the smallest index (matches torch.argmax).
void launch_argmax(int* out, const float* logits, int B, int V,
                   cudaStream_t stream) {
    (void)out; (void)logits; (void)B; (void)V; (void)stream;
    NOT_IMPLEMENTED();
}

// TODO(Nihad, A2, feature/cuda-kernels)
// Hint: one block per row: max-reduce, sum exp((x - max) / T), then draw
// u ~ U(0,1) with curand (seed, subsequence = b, offset = step) and scan the CDF.
void launch_sample(int* out, const float* logits, int B, int V,
                   float temperature, unsigned long long seed, int step,
                   cudaStream_t stream) {
    (void)out; (void)logits; (void)B; (void)V; (void)temperature; (void)seed;
    (void)step; (void)stream;
    NOT_IMPLEMENTED();
}
