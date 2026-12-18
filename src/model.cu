// GPT-2 forward pass. See docs/ARCHITECTURE.md section 3 for the data flow and
// section 2 for how to call cuBLAS on our row-major tensors.
#include "common.h"
#include "kernels.h"
#include "model.h"

static float* dalloc(size_t n) {
    float* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(float)));
    return p;
}

void model_init(GPT2Model* m, const char* weights_path, const TPContext& tp,
                int max_batch, int max_seq) {
    m->tp = tp;
    CUDA_CHECK(cudaSetDevice(tp.device));
    load_weights(weights_path, tp, &m->cfg, &m->w);

    const GPT2Config& c = m->cfg;
    if (max_seq > c.max_seq_len) {
        fprintf(stderr, "max_seq %d exceeds model limit %d\n", max_seq, c.max_seq_len);
        exit(EXIT_FAILURE);
    }
    m->max_batch = max_batch;
    m->max_seq = max_seq;

    const size_t B = max_batch, T = max_seq, C = c.n_embd, W = tp.world_size;
    const size_t NHl = c.n_head / W, HD = c.head_dim();

    Activations& a = m->act;
    a.x        = dalloc(B * T * C);
    a.h        = dalloc(B * T * C);
    a.qkv      = dalloc(B * T * 3 * C / W);
    a.q        = dalloc(B * NHl * T * HD);
    a.att      = dalloc(B * NHl * T * T);
    a.y        = dalloc(B * NHl * T * HD);
    a.y_merged = dalloc(B * T * C / W);
    a.proj     = dalloc(B * T * C);
    a.fc       = dalloc(B * T * 4 * C / W);
    a.logits   = dalloc(B * c.vocab_size);
    CUDA_CHECK(cudaMalloc(&a.tokens, B * T * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&a.next, B * sizeof(int)));

    kv_cache_alloc(&m->kv, c.n_layer, max_batch, (int)NHl, max_seq, (int)HD);

    CUBLAS_CHECK(cublasCreate(&m->cublas));
    CUBLAS_CHECK(cublasSetStream(m->cublas, tp.stream));
}

void model_free(GPT2Model* m) {
    Activations& a = m->act;
    float* bufs[] = {a.x, a.h, a.qkv, a.q, a.att, a.y, a.y_merged, a.proj, a.fc, a.logits};
    for (float* p : bufs) cudaFree(p);
    cudaFree(a.tokens);
    cudaFree(a.next);
    kv_cache_free(&m->kv);
    cudaFree(m->w.d_buffer);
    if (m->cublas) cublasDestroy(m->cublas);
}

// Shared by prefill (T = prompt length) and decode (T = 1).
// Expects token ids already in m->act.tokens.
static void forward(GPT2Model* m, int B, int T) {
    // TODO(Nihad, A3, feature/single-gpu-inference):
    //  1. launch_embedding(act.x, act.tokens, wte, wpe, B, T, C, kv.len, stream)
    //  2. for each layer l:
    //       launch_layernorm(h, x, ln1)
    //       qkv = h @ qkv_w (cuBLAS), launch_add_bias(qkv, qkv_b)
    //       launch_qkv_to_cache(q, qkv, &kv, l, B, T)
    //       att = q @ Kᵀ   (cublasSgemmStridedBatched over B*NH_local, Tk = kv.len + T)
    //       launch_causal_softmax(att, B*NHl, T, kv.len + T, kv.len, 1/sqrt(HD))
    //       y = att @ V    (cublasSgemmStridedBatched)
    //       launch_merge_heads(y_merged, y)
    //       proj = y_merged @ attn_proj_w            (partial sum when W > 1)
    //       tp_allreduce_sum(proj, B*T*C, tp)         (no-op when W == 1)
    //       launch_add_bias(proj, attn_proj_b); launch_residual_add(x, proj)
    //       launch_layernorm(h, x, ln2)
    //       fc = h @ fc_w, add_bias(fc_b), launch_gelu(fc)
    //       proj = fc @ fc_proj_w; tp_allreduce_sum; add_bias(fc_proj_b); residual_add
    //  3. launch_layernorm on the LAST position of each sequence only
    //  4. logits = h_last @ wteᵀ  (cuBLAS, CUBLAS_OP_T)
    //  5. kv.len += T
    (void)m; (void)B; (void)T;
    NOT_IMPLEMENTED();
}

void model_prefill(GPT2Model* m, const int* h_tokens, int B, int T) {
    if (B > m->max_batch || T > m->max_seq) {
        fprintf(stderr, "prefill shape B=%d T=%d exceeds allocation\n", B, T);
        exit(EXIT_FAILURE);
    }
    kv_cache_reset(&m->kv);
    CUDA_CHECK(cudaMemcpyAsync(m->act.tokens, h_tokens, (size_t)B * T * sizeof(int),
                               cudaMemcpyHostToDevice, m->tp.stream));
    forward(m, B, T);
}

void model_decode_step(GPT2Model* m, const int* d_tokens, int B) {
    if (m->kv.len + 1 > m->max_seq) {
        fprintf(stderr, "KV cache full (%d positions)\n", m->max_seq);
        exit(EXIT_FAILURE);
    }
    CUDA_CHECK(cudaMemcpyAsync(m->act.tokens, d_tokens, (size_t)B * sizeof(int),
                               cudaMemcpyDeviceToDevice, m->tp.stream));
    forward(m, B, 1);
}
