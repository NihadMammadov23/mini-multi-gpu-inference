// Next-token selection: greedy argmax and temperature sampling.
// Spec: include/kernels.h. Tests: ./build/test_kernels argmax sample
#include <cfloat>
#include <curand_kernel.h>

#include "common.h"
#include "kernels.h"

constexpr int SAMPLE_BLOCK = 256;

// (value, index) pair that prefers the larger value, then the smaller index,
// so ties resolve like torch.argmax.
struct ArgMax {
    float val;
    int idx;
};

__device__ __forceinline__ ArgMax better(ArgMax a, ArgMax b) {
    if (b.val > a.val || (b.val == a.val && b.idx < a.idx)) return b;
    return a;
}

// Block-wide argmax; the result is valid in every thread.
__device__ ArgMax block_argmax(ArgMax mine) {
    __shared__ float s_val[SAMPLE_BLOCK];
    __shared__ int s_idx[SAMPLE_BLOCK];
    s_val[threadIdx.x] = mine.val;
    s_idx[threadIdx.x] = mine.idx;
    __syncthreads();
    for (int stride = SAMPLE_BLOCK / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            ArgMax r = better({s_val[threadIdx.x], s_idx[threadIdx.x]},
                              {s_val[threadIdx.x + stride], s_idx[threadIdx.x + stride]});
            s_val[threadIdx.x] = r.val;
            s_idx[threadIdx.x] = r.idx;
        }
        __syncthreads();
    }
    ArgMax r = {s_val[0], s_idx[0]};
    __syncthreads(); // shared memory may be reused by the caller
    return r;
}

// One block per batch row.
__global__ void argmax_kernel(int* out, const float* __restrict__ logits, int V) {
    const float* x = logits + (size_t)blockIdx.x * V;
    ArgMax best = {-FLT_MAX, V};
    for (int v = threadIdx.x; v < V; v += SAMPLE_BLOCK) // ascending v: strict > keeps the first
        if (x[v] > best.val) best = {x[v], v};
    ArgMax r = block_argmax(best);
    if (threadIdx.x == 0) out[blockIdx.x] = r.idx;
}

// One block per batch row. Each thread owns a contiguous chunk of the
// vocabulary, so the CDF can be searched chunk by chunk:
//   1. row max (for a stable exp),
//   2. each chunk's sum of exp((x - max) / T),
//   3. thread 0 draws u ~ U(0, 1], scans the chunk sums, picks the chunk,
//   4. that chunk's owner scans its own elements for the token.
__global__ void sample_kernel(int* out, const float* __restrict__ logits, int V,
                              float inv_temp, unsigned long long seed, int step) {
    __shared__ float s_sum[SAMPLE_BLOCK];
    __shared__ int s_chunk;
    __shared__ float s_target;

    const float* x = logits + (size_t)blockIdx.x * V;
    const int chunk = ceil_div(V, SAMPLE_BLOCK);
    const int begin = min(threadIdx.x * chunk, V), end = min(begin + chunk, V);

    ArgMax m = {-FLT_MAX, V};
    for (int v = begin; v < end; ++v)
        if (x[v] > m.val) m = {x[v], v};
    const float mx = block_argmax(m).val;

    float local = 0.0f;
    for (int v = begin; v < end; ++v) local += expf((x[v] - mx) * inv_temp);
    s_sum[threadIdx.x] = local;
    __syncthreads();

    if (threadIdx.x == 0) {
        curandStatePhilox4_32_10_t rng;
        curand_init(seed, blockIdx.x, step, &rng); // reproducible per (seed, row, step)
        float total = 0.0f;
        for (int t = 0; t < SAMPLE_BLOCK; ++t) total += s_sum[t];
        float target = curand_uniform(&rng) * total;
        int c = 0;
        while (c < SAMPLE_BLOCK - 1 && (target > s_sum[c] || s_sum[c] == 0.0f)) {
            target -= s_sum[c];
            ++c;
        }
        s_chunk = c;
        s_target = target;
    }
    __syncthreads();

    if (threadIdx.x == s_chunk) {
        float target = s_target;
        int pick = end - 1; // fallback if rounding leaves target just above the chunk sum
        for (int v = begin; v < end; ++v) {
            target -= expf((x[v] - mx) * inv_temp);
            if (target <= 0.0f) { pick = v; break; }
        }
        out[blockIdx.x] = max(pick, 0);
    }
}

void launch_argmax(int* out, const float* logits, int B, int V,
                   cudaStream_t stream) {
    argmax_kernel<<<B, SAMPLE_BLOCK, 0, stream>>>(out, logits, V);
}

void launch_sample(int* out, const float* logits, int B, int V,
                   float temperature, unsigned long long seed, int step,
                   cudaStream_t stream) {
    sample_kernel<<<B, SAMPLE_BLOCK, 0, stream>>>(out, logits, V, 1.0f / temperature,
                                                  seed, step);
}
