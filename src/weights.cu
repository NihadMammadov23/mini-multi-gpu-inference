// Load the binary weight file written by scripts/convert_weights.py into one
// contiguous device buffer. Format: docs/ARCHITECTURE.md section 2.
#include <cstdio>
#include <vector>

#include "common.h"
#include "model.h"

static size_t floats_per_layer(size_t C) {
    return 2 * C            // ln_1 w, b
         + C * 3 * C + 3 * C // c_attn w, b
         + C * C + C         // attn c_proj w, b
         + 2 * C             // ln_2 w, b
         + C * 4 * C + 4 * C // c_fc w, b
         + 4 * C * C + C;    // mlp c_proj w, b
}

void load_weights(const char* path, const TPContext& tp, GPT2Config* cfg,
                  GPT2Weights* w) {
    if (tp.world_size != 1) {
        // TODO(Huseyn, B3, feature/tensor-parallel): read the full tensors, then copy
        // only this rank's shard (see ARCHITECTURE.md section 6 for the slices).
        throw std::runtime_error("sharded weight loading is not implemented yet");
    }

    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open weight file '%s'\n", path);
        exit(EXIT_FAILURE);
    }

    int header[GPT2_HEADER_INTS];
    if (fread(header, sizeof(int), GPT2_HEADER_INTS, f) != GPT2_HEADER_INTS ||
        header[0] != GPT2_MAGIC || header[1] != GPT2_VERSION) {
        fprintf(stderr, "'%s' is not a version-%d GPT-2 weight file\n", path,
                GPT2_VERSION);
        exit(EXIT_FAILURE);
    }
    cfg->max_seq_len = header[2];
    cfg->vocab_size  = header[3];
    cfg->n_layer     = header[4];
    cfg->n_head      = header[5];
    cfg->n_embd      = header[6];

    const size_t C = cfg->n_embd, V = cfg->vocab_size, T = cfg->max_seq_len;
    const size_t L = cfg->n_layer;
    const size_t total = V * C + T * C + L * floats_per_layer(C) + 2 * C;

    std::vector<float> host(total);
    size_t got = fread(host.data(), sizeof(float), total, f);
    bool trailing = fgetc(f) != EOF;
    fclose(f);
    if (got != total || trailing) {
        fprintf(stderr, "weight file size mismatch: expected %zu floats, read %zu%s\n",
                total, got, trailing ? " (plus trailing data)" : "");
        exit(EXIT_FAILURE);
    }

    CUDA_CHECK(cudaMalloc(&w->d_buffer, total * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(w->d_buffer, host.data(), total * sizeof(float),
                          cudaMemcpyHostToDevice));
    w->num_floats = total;

    // Carve the buffer in file order.
    float* p = w->d_buffer;
    auto take = [&p](size_t n) { float* r = p; p += n; return r; };

    w->wte = take(V * C);
    w->wpe = take(T * C);
    w->layers.resize(L);
    for (auto& lw : w->layers) {
        lw.ln1_w       = take(C);
        lw.ln1_b       = take(C);
        lw.qkv_w       = take(C * 3 * C);
        lw.qkv_b       = take(3 * C);
        lw.attn_proj_w = take(C * C);
        lw.attn_proj_b = take(C);
        lw.ln2_w       = take(C);
        lw.ln2_b       = take(C);
        lw.fc_w        = take(C * 4 * C);
        lw.fc_b        = take(4 * C);
        lw.fc_proj_w   = take(4 * C * C);
        lw.fc_proj_b   = take(C);
    }
    w->lnf_w = take(C);
    w->lnf_b = take(C);

    if ((size_t)(p - w->d_buffer) != total) {
        fprintf(stderr, "internal error: weight layout does not add up\n");
        exit(EXIT_FAILURE);
    }
}
