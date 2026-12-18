// GPT-2 model: weights, activation buffers, and the forward pass.
//
// The same code path serves 1, 2 and 4 GPUs: a GPT2Model holds ONE rank's
// shard. With tp.world_size == 1 it is the full single-GPU model.
//
// Owners: Nihad Mammadov (forward pass), Huseyn Aliyev (sharding / TP).
#pragma once

#include <vector>
#include <cublas_v2.h>

#include "config.h"
#include "distributed.h"
#include "kv_cache.h"

// Pointers into one contiguous device buffer. Shapes are for this rank's shard
// (W = tp.world_size; W = 1 gives the full shapes from ARCHITECTURE.md section 2).
struct LayerWeights {
    float* ln1_w;     // [C]
    float* ln1_b;     // [C]
    float* qkv_w;     // [C, 3C/W]   columns [Q | K | V] of this rank's heads
    float* qkv_b;     // [3C/W]
    float* attn_proj_w; // [C/W, C]
    float* attn_proj_b; // [C]        add once, after AllReduce
    float* ln2_w;     // [C]
    float* ln2_b;     // [C]
    float* fc_w;      // [C, 4C/W]
    float* fc_b;      // [4C/W]
    float* fc_proj_w; // [4C/W, C]
    float* fc_proj_b; // [C]          add once, after AllReduce
};

struct GPT2Weights {
    float* wte = nullptr; // [V, C]     replicated, also the tied LM head
    float* wpe = nullptr; // [Tmax, C]  replicated
    std::vector<LayerWeights> layers;
    float* lnf_w = nullptr; // [C]
    float* lnf_b = nullptr; // [C]

    float* d_buffer = nullptr; // owns all of the above
    size_t num_floats = 0;     // floats on this GPU
};

// Scratch activations, sized for (max_batch, max_seq) where max_seq <= Tmax.
struct Activations {
    float* x = nullptr;      // residual stream     [B, T, C]
    float* h = nullptr;      // layernorm output    [B, T, C]
    float* qkv = nullptr;    // fused projection    [B, T, 3C/W]
    float* q = nullptr;      // queries             [B, NH/W, T, HD]
    float* att = nullptr;    // attention scores    [B, NH/W, T, max_seq]
    float* y = nullptr;      // att @ V             [B, NH/W, T, HD]
    float* y_merged = nullptr; //                   [B, T, C/W]
    float* proj = nullptr;   // partial sums        [B, T, C]
    float* fc = nullptr;     // MLP hidden          [B, T, 4C/W]
    float* logits = nullptr; // last position only [B, V]
    int* tokens = nullptr;   // input token ids     [B, T]
    int* next = nullptr;     // sampled ids         [B]
};

struct GPT2Model {
    GPT2Config cfg;
    GPT2Weights w;
    Activations act;
    KVCache kv;
    TPContext tp;
    cublasHandle_t cublas = nullptr;
    int max_batch = 0;
    int max_seq = 0;   // prompt + generated tokens must fit
};

// Load weights from `path`, keeping only this rank's shard, and allocate
// activations + KV cache. Implemented in src/weights.cu and src/model.cu.
void load_weights(const char* path, const TPContext& tp, GPT2Config* cfg,
                  GPT2Weights* w);
void model_init(GPT2Model* m, const char* weights_path, const TPContext& tp,
                int max_batch, int max_seq);
void model_free(GPT2Model* m);

// Prefill: run T prompt tokens (host array [B, T]) through the model, fill the
// KV cache, and leave next-token logits for the last position in act.logits.
void model_prefill(GPT2Model* m, const int* h_tokens, int B, int T);

// Decode: one new token per batch element (device array [B]), using and
// extending the KV cache. Leaves logits in act.logits.
void model_decode_step(GPT2Model* m, const int* d_tokens, int B);
