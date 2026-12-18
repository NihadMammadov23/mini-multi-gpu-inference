// Unit tests: every custom kernel vs a straightforward CPU reference.
//
//   ./build/test_kernels               run all tests
//   ./build/test_kernels layernorm gelu run selected tests
//
// Unimplemented kernels are reported as SKIP; the binary fails only on a
// numerical mismatch.
#include <cmath>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "common.h"
#include "kernels.h"

static std::mt19937 rng(1234);

static std::vector<float> randn(size_t n, float scale = 1.0f, float shift = 0.0f) {
    std::normal_distribution<float> d(0.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng) * scale + shift;
    return v;
}

template <typename T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;
    explicit DevBuf(const std::vector<T>& h) : n(h.size()) {
        CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
        CUDA_CHECK(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    explicit DevBuf(size_t count) : n(count) {
        CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
        CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
    }
    ~DevBuf() { cudaFree(p); }
    std::vector<T> host() const {
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<T> h(n);
        CUDA_CHECK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
};

static bool compare(const char* what, const std::vector<float>& got,
                    const std::vector<float>& ref, float tol) {
    float max_err = 0.0f;
    size_t worst = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        float e = std::fabs(got[i] - ref[i]);
        if (!(e <= max_err)) { max_err = e; worst = i; } // also catches NaN
    }
    bool ok = max_err <= tol;
    printf("    %-28s max_abs_err=%.3e (tol %.0e)%s\n", what, max_err, tol,
           ok ? "" : "  <-- MISMATCH");
    if (!ok)
        printf("    first worst index %zu: got %f, expected %f\n", worst, got[worst], ref[worst]);
    return ok;
}

// ---------------------------------------------------------------------------

static bool test_embedding() {
    const int B = 2, T = 5, C = 768, V = 100, Tmax = 16, off = 3;
    auto wte = randn((size_t)V * C), wpe = randn((size_t)Tmax * C);
    std::vector<int> tok(B * T);
    for (auto& t : tok) t = rng() % V;

    std::vector<float> ref((size_t)B * T * C);
    for (int b = 0; b < B; ++b)
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < C; ++c)
                ref[((size_t)b * T + t) * C + c] =
                    wte[(size_t)tok[b * T + t] * C + c] + wpe[(size_t)(off + t) * C + c];

    DevBuf<float> d_out(ref.size()), d_wte(wte), d_wpe(wpe);
    DevBuf<int> d_tok(tok);
    launch_embedding(d_out.p, d_tok.p, d_wte.p, d_wpe.p, B, T, C, off, 0);
    CUDA_CHECK_LAST();
    return compare("B=2 T=5 pos_offset=3", d_out.host(), ref, 1e-6f);
}

static bool test_layernorm() {
    const int N = 37, C = 768;
    auto in = randn((size_t)N * C, 3.0f, 1.0f), w = randn(C), b = randn(C);
    std::vector<float> ref(in.size());
    for (int n = 0; n < N; ++n) {
        const float* x = &in[(size_t)n * C];
        double mean = 0, var = 0;
        for (int c = 0; c < C; ++c) mean += x[c];
        mean /= C;
        for (int c = 0; c < C; ++c) var += (x[c] - mean) * (x[c] - mean);
        var /= C;
        double rstd = 1.0 / std::sqrt(var + 1e-5);
        for (int c = 0; c < C; ++c)
            ref[(size_t)n * C + c] = (float)((x[c] - mean) * rstd * w[c] + b[c]);
    }
    DevBuf<float> d_in(in), d_out(in.size()), d_w(w), d_b(b);
    launch_layernorm(d_out.p, d_in.p, d_w.p, d_b.p, N, C, 0);
    CUDA_CHECK_LAST();
    bool ok = compare("N=37 C=768", d_out.host(), ref, 1e-4f);

    launch_layernorm(d_in.p, d_in.p, d_w.p, d_b.p, N, C, 0); // in-place must work
    CUDA_CHECK_LAST();
    return compare("in-place", d_in.host(), ref, 1e-4f) && ok;
}

static std::vector<float> softmax_ref(const std::vector<float>& att, int BNH, int Tq,
                                      int Tk, int q_off, float scale) {
    std::vector<float> out(att.size(), 0.0f);
    for (int r = 0; r < BNH * Tq; ++r) {
        int i = r % Tq, limit = q_off + i;
        const float* x = &att[(size_t)r * Tk];
        float* y = &out[(size_t)r * Tk];
        double mx = -1e30, sum = 0;
        for (int j = 0; j <= limit; ++j) mx = std::max(mx, (double)x[j] * scale);
        for (int j = 0; j <= limit; ++j) sum += std::exp(x[j] * scale - mx);
        for (int j = 0; j <= limit; ++j) y[j] = (float)(std::exp(x[j] * scale - mx) / sum);
    }
    return out;
}

static bool test_softmax() {
    struct Case { const char* name; int BNH, Tq, Tk, q_off; };
    const Case cases[] = {
        {"prefill  Tq=Tk=9", 4, 9, 9, 0},
        {"decode   Tq=1 Tk=10", 4, 1, 10, 9},
        {"chunk    Tq=3 Tk=10", 4, 3, 10, 7},
        {"long     Tq=Tk=300", 2, 300, 300, 0},
    };
    bool ok = true;
    for (const auto& k : cases) {
        auto att = randn((size_t)k.BNH * k.Tq * k.Tk, 4.0f);
        auto ref = softmax_ref(att, k.BNH, k.Tq, k.Tk, k.q_off, 0.125f);
        DevBuf<float> d(att);
        launch_causal_softmax(d.p, k.BNH, k.Tq, k.Tk, k.q_off, 0.125f, 0);
        CUDA_CHECK_LAST();
        ok = compare(k.name, d.host(), ref, 1e-5f) && ok;
    }
    return ok;
}

static bool test_gelu() {
    const int N = 100000;
    auto in = randn(N, 3.0f);
    std::vector<float> ref(N);
    const double k = std::sqrt(2.0 / 3.14159265358979323846);
    for (int i = 0; i < N; ++i) {
        double x = in[i];
        ref[i] = (float)(0.5 * x * (1.0 + std::tanh(k * (x + 0.044715 * x * x * x))));
    }
    DevBuf<float> d_in(in), d_out(N);
    launch_gelu(d_out.p, d_in.p, N, 0);
    CUDA_CHECK_LAST();
    return compare("N=100000", d_out.host(), ref, 1e-5f);
}

static bool test_argmax() {
    const int B = 3, V = 50257;
    auto logits = randn((size_t)B * V);
    std::vector<int> expect = {0, 31337, V - 1}; // edges matter
    for (int b = 0; b < B; ++b) logits[(size_t)b * V + expect[b]] = 100.0f;
    DevBuf<float> d_l(logits);
    DevBuf<int> d_out(B);
    launch_argmax(d_out.p, d_l.p, B, V, 0);
    CUDA_CHECK_LAST();
    auto got = d_out.host();
    bool ok = got == expect;
    printf("    %-28s got [%d %d %d], expected [%d %d %d]%s\n", "B=3 V=50257", got[0],
           got[1], got[2], expect[0], expect[1], expect[2], ok ? "" : "  <-- MISMATCH");
    return ok;
}

static bool test_sample() {
    // A dominant logit must be drawn with probability ~1 at temperature 1.
    const int B = 2, V = 50257;
    auto logits = randn((size_t)B * V);
    std::vector<int> expect = {123, 45678};
    for (int b = 0; b < B; ++b) logits[(size_t)b * V + expect[b]] = 50.0f;
    DevBuf<float> d_l(logits);
    DevBuf<int> d_out(B);
    bool ok = true;
    for (int step = 0; step < 5; ++step) {
        launch_sample(d_out.p, d_l.p, B, V, 1.0f, 42, step, 0);
        CUDA_CHECK_LAST();
        ok = ok && d_out.host() == expect;
    }
    printf("    %-28s %s\n", "dominant logit, 5 draws", ok ? "ok" : "<-- MISMATCH");
    return ok;
}

// Draw many samples (one per batch row, so each row gets its own random
// stream) and compare token frequencies with the expected distribution.
static bool sample_frequencies(const char* what, const std::vector<float>& row_logits,
                               float temperature, const std::vector<double>& expect,
                               double tol) {
    const int B = 20000, V = (int)row_logits.size();
    std::vector<float> logits((size_t)B * V);
    for (int b = 0; b < B; ++b)
        std::copy(row_logits.begin(), row_logits.end(), logits.begin() + (size_t)b * V);
    DevBuf<float> d_l(logits);
    DevBuf<int> d_out(B);
    launch_sample(d_out.p, d_l.p, B, V, temperature, 7, 0, 0);
    CUDA_CHECK_LAST();
    auto got = d_out.host();
    std::vector<double> freq(V, 0.0);
    for (int id : got) {
        if (id < 0 || id >= V) { printf("    %-28s out-of-range id %d\n", what, id); return false; }
        freq[id] += 1.0 / B;
    }
    double worst = 0.0;
    for (int v = 0; v < V; ++v) worst = std::max(worst, std::fabs(freq[v] - expect[v]));
    bool ok = worst <= tol;
    printf("    %-28s max |freq - p| = %.4f (tol %.2f)%s\n", what, worst, tol,
           ok ? "" : "  <-- MISMATCH");
    return ok;
}

static bool test_sample_dist() {
    // p = [0.1, 0.2, 0.3, 0.4]; at T = 0.5 the distribution becomes p^2 / sum(p^2).
    const std::vector<double> p = {0.1, 0.2, 0.3, 0.4};
    std::vector<float> logits;
    for (double x : p) logits.push_back((float)std::log(x));
    std::vector<double> p_sq;
    double z = 0.0;
    for (double x : p) z += x * x;
    for (double x : p) p_sq.push_back(x * x / z);

    bool ok = sample_frequencies("V=4, T=1", logits, 1.0f, p, 0.02);
    ok = sample_frequencies("V=4, T=0.5", logits, 0.5f, p_sq, 0.02) && ok;

    // Uniform over the full vocabulary: exercises the chunked CDF search.
    // Check the mean id and the share of the upper half (tolerances ~4 sigma).
    const int V = 50257, B = 4000;
    std::vector<float> flat((size_t)B * V, 0.0f);
    DevBuf<float> d_l(flat);
    DevBuf<int> d_out(B);
    launch_sample(d_out.p, d_l.p, B, V, 1.0f, 11, 0, 0);
    CUDA_CHECK_LAST();
    auto got = d_out.host();
    double mean = 0.0, upper = 0.0;
    for (int id : got) { mean += (double)id / B; upper += (id >= V / 2) ? 1.0 / B : 0.0; }
    bool uni = std::fabs(mean / (V - 1) - 0.5) < 0.02 && std::fabs(upper - 0.5) < 0.03;
    printf("    %-28s mean id / V = %.4f, upper half = %.4f%s\n", "uniform, V=50257",
           mean / (V - 1), upper, uni ? "" : "  <-- MISMATCH");
    return ok && uni;
}

static bool test_add_bias() {
    const int N = 13, C = 2304;
    auto x = randn((size_t)N * C), b = randn(C);
    std::vector<float> ref(x);
    for (int n = 0; n < N; ++n)
        for (int c = 0; c < C; ++c) ref[(size_t)n * C + c] += b[c];
    DevBuf<float> d_x(x), d_b(b);
    launch_add_bias(d_x.p, d_b.p, N, C, 0);
    CUDA_CHECK_LAST();
    return compare("N=13 C=2304", d_x.host(), ref, 1e-6f);
}

static bool test_residual() {
    const int N = 12345;
    auto x = randn(N), y = randn(N);
    std::vector<float> ref(N);
    for (int i = 0; i < N; ++i) ref[i] = x[i] + y[i];
    DevBuf<float> d_x(x), d_y(y);
    launch_residual_add(d_x.p, d_y.p, N, 0);
    CUDA_CHECK_LAST();
    return compare("N=12345", d_x.host(), ref, 1e-6f);
}

// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    const std::vector<std::pair<std::string, std::function<bool()>>> tests = {
        {"embedding", test_embedding}, {"layernorm", test_layernorm},
        {"softmax", test_softmax},     {"gelu", test_gelu},
        {"argmax", test_argmax},       {"sample", test_sample},
        {"sample_dist", test_sample_dist},
        {"add_bias", test_add_bias},   {"residual", test_residual},
    };
    int pass = 0, fail = 0, skip = 0;
    for (const auto& [name, fn] : tests) {
        bool selected = argc == 1;
        for (int i = 1; i < argc; ++i) selected |= name == argv[i];
        if (!selected) continue;
        printf("[%s]\n", name.c_str());
        try {
            if (fn()) { ++pass; printf("  PASS\n"); }
            else      { ++fail; printf("  FAIL\n"); }
        } catch (const std::runtime_error& e) {
            ++skip;
            printf("  SKIP (%s)\n", e.what());
        }
    }
    printf("\n%d passed, %d failed, %d skipped\n", pass, fail, skip);
    return fail ? 1 : 0;
}
