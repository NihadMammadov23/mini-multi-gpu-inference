// Scaled causal softmax over attention scores.
// Spec: include/kernels.h. Tests: ./build/test_kernels softmax
#include "common.h"
#include "kernels.h"

// TODO(Nihad, A2, feature/cuda-kernels)
// Hint: one warp per row (BNH * Tq rows). Valid keys: j <= q_offset + i.
// Subtract the row max before exp for numerical stability; write 0 to masked entries.
void launch_causal_softmax(float* att, int BNH, int Tq, int Tk, int q_offset,
                           float scale, cudaStream_t stream) {
    (void)att; (void)BNH; (void)Tq; (void)Tk; (void)q_offset; (void)scale; (void)stream;
    NOT_IMPLEMENTED();
}
