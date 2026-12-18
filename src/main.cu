// GPT-2 inference CLI.
//
//   ./build/gpt2 --weights models/gpt2_124M.bin --tokens "464 3616 286 1204 318" \
//                [--max-new-tokens 20] [--batch 1] [--temperature 0] [--seed 42]
//                [--load-only]
//
// Output protocol (parsed by tests and benchmarks): docs/ARCHITECTURE.md section 5.
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "common.h"
#include "kernels.h"
#include "model.h"

struct Args {
    std::string weights = "models/gpt2_124M.bin";
    std::string tokens;
    int max_new_tokens = 20;
    int batch = 1;
    float temperature = 0.0f; // 0 = greedy (use for HF comparison)
    unsigned long long seed = 42;
    bool load_only = false;
};

static void usage() {
    fprintf(stderr,
            "usage: gpt2 --weights FILE --tokens \"ID ID ...\" [--max-new-tokens N]\n"
            "            [--batch B] [--temperature T] [--seed S] [--load-only]\n");
    exit(EXIT_FAILURE);
}

static Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        auto next = [&]() -> const char* { if (i + 1 >= argc) usage(); return argv[++i]; };
        if (!strcmp(argv[i], "--weights")) a.weights = next();
        else if (!strcmp(argv[i], "--tokens")) a.tokens = next();
        else if (!strcmp(argv[i], "--max-new-tokens")) a.max_new_tokens = atoi(next());
        else if (!strcmp(argv[i], "--batch")) a.batch = atoi(next());
        else if (!strcmp(argv[i], "--temperature")) a.temperature = (float)atof(next());
        else if (!strcmp(argv[i], "--seed")) a.seed = strtoull(next(), nullptr, 10);
        else if (!strcmp(argv[i], "--load-only")) a.load_only = true;
        else usage();
    }
    return a;
}

static std::vector<int> parse_tokens(const std::string& s) {
    std::vector<int> ids;
    std::istringstream in(s);
    int id;
    while (in >> id) ids.push_back(id);
    return ids;
}

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);
    std::vector<int> prompt = parse_tokens(args.tokens);
    if (prompt.empty() && !args.load_only) {
        fprintf(stderr, "no prompt tokens given (use scripts/tokenizer_tool.py encode)\n");
        usage();
    }

    const int B = args.batch, T = (int)prompt.size();
    const int max_seq = args.load_only ? 1 : T + args.max_new_tokens;

    // Single GPU for now; Phase 3 launches one thread per rank instead.
    std::vector<TPContext> tp = tp_init(1);

    GPT2Model model;
    model_init(&model, args.weights.c_str(), tp[0], B, max_seq);

    size_t free_b, total_b;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, tp[0].device));
    const GPT2Config& c = model.cfg;
    fprintf(stderr,
            "[gpt2] GPU %d: %s\n"
            "[gpt2] config: L=%d NH=%d C=%d V=%d Tmax=%d\n"
            "[gpt2] parameters on GPU: %zu (%.1f MB)\n"
            "[gpt2] GPU memory used: %.1f / %.1f GB\n",
            tp[0].device, prop.name, c.n_layer, c.n_head, c.n_embd, c.vocab_size,
            c.max_seq_len, model.w.num_floats, model.w.num_floats * 4.0 / 1e6,
            (total_b - free_b) / 1e9, total_b / 1e9);
    if (args.load_only) {
        model_free(&model);
        tp_destroy(tp);
        return 0;
    }

    // Same prompt replicated across the batch (enough for benchmarking).
    std::vector<int> h_tokens((size_t)B * T);
    for (int b = 0; b < B; ++b)
        std::copy(prompt.begin(), prompt.end(), h_tokens.begin() + (size_t)b * T);

    cudaStream_t s = tp[0].stream;
    auto pick_next = [&](int step) {
        if (args.temperature <= 0.0f)
            launch_argmax(model.act.next, model.act.logits, B, c.vocab_size, s);
        else
            launch_sample(model.act.next, model.act.logits, B, c.vocab_size,
                          args.temperature, args.seed, step, s);
    };

    std::vector<std::vector<int>> generated(B);
    std::vector<int> h_next(B);
    auto collect = [&]() {
        CUDA_CHECK(cudaMemcpyAsync(h_next.data(), model.act.next, B * sizeof(int),
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        for (int b = 0; b < B; ++b) generated[b].push_back(h_next[b]);
    };

    cudaEvent_t t0, t1, t2;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventCreate(&t2));

    try {
        CUDA_CHECK(cudaEventRecord(t0, s));
        model_prefill(&model, h_tokens.data(), B, T);
        pick_next(0);
        CUDA_CHECK(cudaEventRecord(t1, s));
        collect();

        for (int step = 1; step < args.max_new_tokens; ++step) {
            model_decode_step(&model, model.act.next, B);
            pick_next(step);
            collect(); // TODO(Huseyn, B5): keep tokens on GPU and copy once, for cleaner timing
        }
        CUDA_CHECK(cudaEventRecord(t2, s));
        CUDA_CHECK(cudaEventSynchronize(t2));
    } catch (const std::exception& e) {
        fprintf(stderr, "[gpt2] stopped: %s\n", e.what());
        model_free(&model);
        tp_destroy(tp);
        return 2;
    }

    float prefill_ms = 0, decode_ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&prefill_ms, t0, t1));
    CUDA_CHECK(cudaEventElapsedTime(&decode_ms, t1, t2));
    int decode_steps = args.max_new_tokens - 1;

    for (int b = 0; b < B; ++b) {
        printf("generated:");
        for (int id : generated[b]) printf(" %d", id);
        printf("\n");
    }
    printf("prefill_ms: %.3f\n", prefill_ms);
    printf("decode_ms_per_token: %.3f\n", decode_steps > 0 ? decode_ms / decode_steps : 0.0f);
    printf("prefill_tokens_per_s: %.1f\n", B * T / (prefill_ms / 1000.0f));

    model_free(&model);
    tp_destroy(tp);
    return 0;
}
