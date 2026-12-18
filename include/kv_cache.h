// Per-GPU KV cache. Each GPU stores keys/values only for its own heads.
// Layout of k and v: [L, B, NH_local, Tmax, HD]  (see docs/ARCHITECTURE.md section 4)
//
// Owner: Nihad Mammadov
#pragma once

#include <cuda_runtime.h>

struct KVCache {
    float* k = nullptr;
    float* v = nullptr;
    int n_layer = 0;
    int batch = 0;
    int n_head_local = 0;
    int max_seq_len = 0;
    int head_dim = 0;
    int len = 0; // number of positions currently filled (same for every layer)

    size_t layer_stride() const {
        return (size_t)batch * n_head_local * max_seq_len * head_dim;
    }
    float* k_layer(int l) const { return k + (size_t)l * layer_stride(); }
    float* v_layer(int l) const { return v + (size_t)l * layer_stride(); }
};

void kv_cache_alloc(KVCache* cache, int n_layer, int batch, int n_head_local,
                    int max_seq_len, int head_dim);
void kv_cache_free(KVCache* cache);
void kv_cache_reset(KVCache* cache); // start a new sequence (len = 0)

// Split a fused qkv activation [B, T, 3 * NH_local * HD] (columns [Q | K | V])
// into q [B, NH_local, T, HD] and append K, V at positions
// [cache->len, cache->len + T) of layer `layer`. Does NOT advance cache->len;
// the model does that once per forward pass after all layers.
void launch_qkv_to_cache(float* q, const float* qkv, KVCache* cache, int layer,
                         int B, int T, cudaStream_t stream);

// Merge heads: y [B, NH_local, T, HD] -> out [B, T, NH_local * HD]
void launch_merge_heads(float* out, const float* y, int B, int NH_local, int T,
                        int HD, cudaStream_t stream);
