// GPT-2 hyperparameters, read from the weight file header.
#pragma once

struct GPT2Config {
    int max_seq_len = 1024;  // Tmax
    int vocab_size  = 50257; // V
    int n_layer     = 12;    // L
    int n_head      = 12;    // NH
    int n_embd      = 768;   // C

    int head_dim() const { return n_embd / n_head; } // HD = 64
    int ffn_dim()  const { return 4 * n_embd; }      // 3072
};

// Weight file header constants (see docs/ARCHITECTURE.md section 2).
constexpr int GPT2_MAGIC       = 0x47505432; // "GPT2"
constexpr int GPT2_VERSION     = 1;
constexpr int GPT2_HEADER_INTS = 256;
