// NCCL smoke test + AllReduce latency sweep.
//
//   ./build/nccl_smoke 4
//
// 1. Checks that N GPUs are visible and can AllReduce (one host thread per GPU,
//    the same process model the engine uses).
// 2. Measures AllReduce latency at the message sizes our model produces:
//    decode sends B*C floats per AllReduce (tiny, latency-bound), prefill sends
//    B*T*C (larger, bandwidth-bound). Useful for the report's scaling analysis.
#include <thread>
#include <vector>

#include "common.h"
#include "distributed.h"

int main(int argc, char** argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 2;
    if (n < 2) { fprintf(stderr, "need at least 2 GPUs\n"); return 1; }

    printf("Peer access matrix (1 = direct P2P, typically NVLink or same PCIe switch):\n    ");
    for (int j = 0; j < n; ++j) printf(" %d", j);
    printf("\n");
    for (int i = 0; i < n; ++i) {
        printf("  %d ", i);
        for (int j = 0; j < n; ++j) {
            int ok = 1;
            if (i != j) CUDA_CHECK(cudaDeviceCanAccessPeer(&ok, i, j));
            printf(" %d", ok);
        }
        printf("\n");
    }

    std::vector<TPContext> ctxs = tp_init(n);

    // floats per AllReduce, with the scenario it corresponds to (C = 768)
    const std::vector<std::pair<size_t, const char*>> sizes = {
        {768, "decode  B=1"},
        {768 * 8, "decode  B=8"},
        {768 * 32, "decode  B=32"},
        {768 * 128, "prefill B=1  T=128"},
        {768 * 1024, "prefill B=1  T=1024"},
        {768 * 8 * 1024, "prefill B=8  T=1024"},
    };
    const size_t max_count = sizes.back().first;
    const int warmup = 5, iters = 50;

    std::vector<int> correct(n, 0);
    std::vector<std::vector<float>> us(n, std::vector<float>(sizes.size()));

    auto worker = [&](int r) {
        const TPContext& c = ctxs[r];
        CUDA_CHECK(cudaSetDevice(c.device));
        float* buf;
        CUDA_CHECK(cudaMalloc(&buf, max_count * sizeof(float)));

        // Correctness: every rank contributes (rank + 1); expect n(n+1)/2.
        std::vector<float> h(max_count, (float)(r + 1));
        CUDA_CHECK(cudaMemcpy(buf, h.data(), max_count * sizeof(float), cudaMemcpyHostToDevice));
        tp_allreduce_sum(buf, max_count, c);
        CUDA_CHECK(cudaStreamSynchronize(c.stream));
        CUDA_CHECK(cudaMemcpy(h.data(), buf, max_count * sizeof(float), cudaMemcpyDeviceToHost));
        const float expect = n * (n + 1) / 2.0f;
        correct[r] = 1;
        for (float v : h) if (v != expect) { correct[r] = 0; break; }

        // Latency sweep.
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        for (size_t s = 0; s < sizes.size(); ++s) {
            for (int i = 0; i < warmup; ++i) tp_allreduce_sum(buf, sizes[s].first, c);
            CUDA_CHECK(cudaEventRecord(e0, c.stream));
            for (int i = 0; i < iters; ++i) tp_allreduce_sum(buf, sizes[s].first, c);
            CUDA_CHECK(cudaEventRecord(e1, c.stream));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            us[r][s] = ms * 1000.0f / iters;
        }
        cudaFree(buf);
    };

    std::vector<std::thread> threads;
    for (int r = 0; r < n; ++r) threads.emplace_back(worker, r);
    for (auto& t : threads) t.join();

    bool all_ok = true;
    for (int r = 0; r < n; ++r) all_ok &= correct[r] == 1;
    printf("\nAllReduce correctness on %d GPUs: %s\n\n", n, all_ok ? "OK" : "FAILED");

    printf("%-22s %12s %12s %14s\n", "scenario", "bytes", "latency_us", "busbw_GB/s");
    for (size_t s = 0; s < sizes.size(); ++s) {
        double bytes = sizes[s].first * 4.0;
        double t = us[0][s] * 1e-6;
        double busbw = bytes * 2.0 * (n - 1) / n / t / 1e9; // nccl-tests convention
        printf("%-22s %12.0f %12.1f %14.2f\n", sizes[s].second, bytes, us[0][s], busbw);
    }

    tp_destroy(ctxs);
    return all_ok ? 0 : 1;
}
