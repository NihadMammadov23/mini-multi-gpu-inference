// KV cache storage. Layout: docs/ARCHITECTURE.md section 4.
#include "common.h"
#include "kv_cache.h"

void kv_cache_alloc(KVCache* c, int n_layer, int batch, int n_head_local,
                    int max_seq_len, int head_dim) {
    c->n_layer = n_layer;
    c->batch = batch;
    c->n_head_local = n_head_local;
    c->max_seq_len = max_seq_len;
    c->head_dim = head_dim;
    c->len = 0;
    size_t bytes = (size_t)n_layer * c->layer_stride() * sizeof(float);
    CUDA_CHECK(cudaMalloc(&c->k, bytes));
    CUDA_CHECK(cudaMalloc(&c->v, bytes));
}

void kv_cache_free(KVCache* c) {
    cudaFree(c->k);
    cudaFree(c->v);
    c->k = c->v = nullptr;
}

void kv_cache_reset(KVCache* c) { c->len = 0; }

// TODO(Nihad, A4, feature/kv-cache)
void launch_qkv_to_cache(float* q, const float* qkv, KVCache* cache, int layer,
                         int B, int T, cudaStream_t stream) {
    (void)q; (void)qkv; (void)cache; (void)layer; (void)B; (void)T; (void)stream;
    NOT_IMPLEMENTED();
}

// TODO(Nihad, A4, feature/kv-cache)
void launch_merge_heads(float* out, const float* y, int B, int NH_local, int T,
                        int HD, cudaStream_t stream) {
    (void)out; (void)y; (void)B; (void)NH_local; (void)T; (void)HD; (void)stream;
    NOT_IMPLEMENTED();
}
