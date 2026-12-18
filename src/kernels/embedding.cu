// Embedding kernel: token embedding + positional embedding.
// Spec: include/kernels.h. Tests: ./build/test_kernels embedding
#include "common.h"
#include "kernels.h"

// TODO(Nihad, A2, feature/cuda-kernels)
// Hint: one thread per output element (B*T*C); use float4 loads once it works.
void launch_embedding(float* out, const int* tokens, const float* wte,
                      const float* wpe, int B, int T, int C, int pos_offset,
                      cudaStream_t stream) {
    (void)out; (void)tokens; (void)wte; (void)wpe; (void)B; (void)T; (void)C;
    (void)pos_offset; (void)stream;
    NOT_IMPLEMENTED();
}
