// Custom CUDA kernels. Each launch_* function is a host wrapper that picks the
// grid/block size and launches on `stream`. All tensors are fp32 row-major
// device pointers unless stated otherwise.
//
// Owner: Nihad Mammadov. Unit tests: tests/test_kernels.cu
#pragma once

#include <cuda_runtime.h>

// ---------------------------------------------------------------------------
// Required kernels (project brief)
// ---------------------------------------------------------------------------

// out[b, t, :] = wte[tokens[b, t], :] + wpe[pos_offset + t, :]
//   out [B, T, C], tokens [B, T] (int32), wte [V, C], wpe [Tmax, C]
// pos_offset = number of tokens already in the KV cache (0 for prefill).
void launch_embedding(float* out, const int* tokens, const float* wte,
                      const float* wpe, int B, int T, int C, int pos_offset,
                      cudaStream_t stream);

// out[n, :] = (in[n, :] - mean) / sqrt(var + 1e-5) * weight + bias
//   out, in [N, C]; weight, bias [C]. out may alias in.
void launch_layernorm(float* out, const float* in, const float* weight,
                      const float* bias, int N, int C, cudaStream_t stream);

// In-place causal softmax over attention scores, with scaling.
//   att [B*NH, Tq, Tk]: raw scores Q·Kᵀ
//   Query row i is absolute position (q_offset + i); it may attend keys
//   j <= q_offset + i. Masked entries must be written as 0.
//   att[i, j] = softmax_j(scale * att[i, j])
// Prefill: Tq = Tk = T, q_offset = 0. Decode: Tq = 1, Tk = past + 1, q_offset = past.
void launch_causal_softmax(float* att, int BNH, int Tq, int Tk, int q_offset,
                           float scale, cudaStream_t stream);

// GPT-2 GELU (tanh approximation):
//   out = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
// out may alias in.
void launch_gelu(float* out, const float* in, int N, cudaStream_t stream);

// Greedy decoding: out[b] = argmax_v logits[b, v]. logits [B, V], out [B] int32.
void launch_argmax(int* out, const float* logits, int B, int V,
                   cudaStream_t stream);

// Temperature sampling: out[b] ~ softmax(logits[b, :] / temperature).
// `seed` + `step` make it deterministic and reproducible.
void launch_sample(int* out, const float* logits, int B, int V,
                   float temperature, unsigned long long seed, int step,
                   cudaStream_t stream);

// ---------------------------------------------------------------------------
// Glue kernels (needed between cuBLAS calls)
// ---------------------------------------------------------------------------

// x[n, c] += bias[c]            x [N, C]
void launch_add_bias(float* x, const float* bias, int N, int C,
                     cudaStream_t stream);

// x[i] += y[i]                  residual connection, N elements
void launch_residual_add(float* x, const float* y, int N, cudaStream_t stream);
