// tests/kernels/kda_scan_parity.cpp - kda_scan over a window of tokens against one kda_step a token, bit for bit, and its
// window forms: started from `src` with the state left alone (state null) or written elsewhere (state != src), and the
// state after the first token (`first`). Ling's geometry (16 heads of 128) and GLM's (64 of 128), 1 to 32 tokens.
#include "basalt/kernels/kda.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

struct Rng {
    uint64_t s;
    float next() {   // [-1, 1)
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (float) ((s >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f;
    }
};

float* dev(const std::vector<float>& h) {
    float* p = nullptr;
    cudaMalloc(&p, h.size() * sizeof(float));
    cudaMemcpy(p, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);
    return p;
}

std::vector<float> host(const float* d, size_t n) {
    std::vector<float> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost);
    return h;
}

bool same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// fronts as kda_front_rows lays them out: per token qn, kn, v, g ([n_heads * dk] each), beta [n_heads], dot(qn, kn)
// [n_heads] folded in kda_step's order (ascending j, fmaf)
void run(int n_heads, int rows, uint64_t seed) {
    constexpr int dk = 128, dv = 128;
    const size_t n = (size_t) n_heads * dk, front = 4 * n + 2 * (size_t) n_heads, S = n * dv;
    Rng r{seed};
    std::vector<float> state(S), fronts((size_t) rows * front);
    for (float& x : state) x = 0.1f * r.next();
    for (int t = 0; t < rows; ++t) {
        float* f = fronts.data() + (size_t) t * front;
        for (int h = 0; h < n_heads; ++h) {
            double sq = 0, sk = 0;
            float* q = f + (size_t) h * dk;
            float* k = f + n + (size_t) h * dk;
            for (int j = 0; j < dk; ++j) {
                q[j] = r.next();
                k[j] = r.next();
                sq += (double) q[j] * q[j];
                sk += (double) k[j] * k[j];
            }
            for (int j = 0; j < dk; ++j) {
                q[j] = (float) (q[j] / std::sqrt(sq) / std::sqrt((double) dk));
                k[j] = (float) (k[j] / std::sqrt(sk));
            }
            for (int j = 0; j < dv; ++j) f[2 * n + (size_t) h * dv + j] = r.next();
            for (int j = 0; j < dk; ++j) f[3 * n + (size_t) h * dk + j] = std::exp(-5.0f * (0.5f + 0.5f * r.next()));
            f[4 * n + h] = 0.5f + 0.5f * r.next();
            float acc = 0.0f;
            for (int j = 0; j < dk; ++j) acc = std::fmaf(q[j], k[j], acc);
            f[4 * n + n_heads + h] = acc;
        }
    }
    char what[160];
    float* d_fr = dev(fronts);
    float* d_out = nullptr;
    cudaMalloc(&d_out, (size_t) rows * n * sizeof(float));

    // one kda_step a token: the reference bits
    float* d_step = dev(state);
    std::vector<float> step_out((size_t) rows * n);
    for (int t = 0; t < rows; ++t) {
        const float* f = d_fr + (size_t) t * front;
        basalt::kernels::kda_step(d_step, f, f + n, f + 2 * n, f + 3 * n, f + 4 * n, d_out + (size_t) t * n, n_heads, dk, dv, 0);
    }
    cudaDeviceSynchronize();
    step_out = host(d_out, (size_t) rows * n);
    const std::vector<float> step_state = host(d_step, S);

    // in place, with `first`
    float* d_in = dev(state);
    float* d_first = nullptr;
    cudaMalloc(&d_first, S * sizeof(float));
    cudaMemset(d_out, 0, (size_t) rows * n * sizeof(float));
    check(basalt::kernels::kda_scan(d_in, d_fr, d_out, rows, n_heads, dk, dv, 0, d_first), "kda_scan launches");
    cudaDeviceSynchronize();
    std::snprintf(what, sizeof what, "%d heads, %d tokens: in place = one step a token (outputs, state)", n_heads, rows);
    check(same(host(d_out, (size_t) rows * n), step_out) && same(host(d_in, S), step_state), what);
    {
        float* d_one = dev(state);
        basalt::kernels::kda_step(d_one, d_fr, d_fr + n, d_fr + 2 * n, d_fr + 3 * n, d_fr + 4 * n, d_out, n_heads, dk, dv, 0);
        cudaDeviceSynchronize();
        std::snprintf(what, sizeof what, "%d heads, %d tokens: first = the state after token 0", n_heads, rows);
        check(same(host(d_first, S), host(d_one, S)), what);
        cudaFree(d_one);
    }

    // from src, state not written
    float* d_src = dev(state);
    cudaMemset(d_out, 0, (size_t) rows * n * sizeof(float));
    check(basalt::kernels::kda_scan(nullptr, d_fr, d_out, rows, n_heads, dk, dv, 0, nullptr, d_src), "kda_scan (src) launches");
    cudaDeviceSynchronize();
    std::snprintf(what, sizeof what, "%d heads, %d tokens: from src, no write: outputs as in place, src untouched", n_heads, rows);
    check(same(host(d_out, (size_t) rows * n), step_out) && same(host(d_src, S), state), what);

    // from src into another state
    float* d_dst = nullptr;
    cudaMalloc(&d_dst, S * sizeof(float));
    cudaMemset(d_dst, 0xff, S * sizeof(float));
    check(basalt::kernels::kda_scan(d_dst, d_fr, d_out, rows, n_heads, dk, dv, 0, nullptr, d_src), "kda_scan (src, dst) launches");
    cudaDeviceSynchronize();
    std::snprintf(what, sizeof what, "%d heads, %d tokens: from src into dst: dst = the state after, src untouched", n_heads, rows);
    check(same(host(d_dst, S), step_state) && same(host(d_src, S), state), what);

    check(!basalt::kernels::kda_scan(nullptr, d_fr, d_out, rows, n_heads, dk, dv, 0), "kda_scan refuses no state and no src");
    for (float* p : {d_fr, d_out, d_step, d_in, d_first, d_src, d_dst}) cudaFree(p);
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    uint64_t seed = 1;
    for (int heads : {16, 64})
        for (int rows : {1, 2, 3, 8, 17, 32}) run(heads, rows, seed++);
    if (g_failures) {
        std::printf("KDA SCAN PARITY: %d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("KDA SCAN PARITY: ok\n");
    return 0;
}
