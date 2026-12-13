// tests/kernels/short_conv_parity.cpp - short_conv and norm_add_rows (kernels/short_conv.hpp) against a double-precision
// CPU reference: a chunk's rows and their history at 7 taps (LFM3) and 4, and the same rows run as two windows one after
// the other, which must give the one run's values and history bitwise; then the sandwich norm's add into BF16 rows.
#include "basalt/kernels/short_conv.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {

template <class T> T* dev(const std::vector<T>& v) {
    T* d = nullptr;
    cudaMalloc(&d, v.size() * sizeof(T));
    cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
float from_bf(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t to_bf(float f) {   // round to nearest even
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
double worst_rel(const std::vector<float>& a, const std::vector<double>& r) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        num = std::fmax(num, std::fabs(a[i] - r[i]));
        den = std::fmax(den, std::fabs(r[i]));
    }
    return num / (den > 0 ? den : 1);
}

bool check_conv(int taps, int H, int T, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> bcx((size_t) T * 3 * H), w((size_t) H * taps), hist((size_t) H * (taps - 1));
    for (auto& v : bcx) v = nd(rng);
    for (auto& v : w) v = 0.3f * nd(rng);
    for (auto& v : hist) v = nd(rng);
    std::vector<double> ro((size_t) T * H), rh((size_t) H * (taps - 1));
    for (int c = 0; c < H; ++c) {
        std::vector<double> u((size_t) (taps - 1 + T));
        for (int i = 0; i < taps - 1; ++i) u[(size_t) i] = hist[(size_t) c * (taps - 1) + i];
        for (int t = 0; t < T; ++t)
            u[(size_t) (taps - 1 + t)] = (double) bcx[(size_t) t * 3 * H + c] * bcx[(size_t) t * 3 * H + 2 * H + c];
        for (int t = 0; t < T; ++t) {
            double y = 0;
            for (int j = 0; j < taps; ++j) y += (double) w[(size_t) c * taps + j] * u[(size_t) (t + j)];
            ro[(size_t) t * H + c] = (double) bcx[(size_t) t * 3 * H + H + c] * y;
        }
        for (int i = 0; i < taps - 1; ++i) rh[(size_t) c * (taps - 1) + i] = u[(size_t) (T + i)];
    }
    float *dbcx = dev(bcx), *dw = dev(w), *dh = dev(hist), *dout = dev(std::vector<float>((size_t) T * H));
    k::short_conv(dbcx, T, H, taps, dw, dh, dout, nullptr);
    const auto out = down(dout, (size_t) T * H), h1 = down(dh, (size_t) H * (taps - 1));
    // the same rows as windows of at most 16 from the same history (the row-by-row kernel, where a run past
    // kShortConvRowsFrom rows takes the all-rows one): bitwise the one run
    float *dh2 = dev(hist), *dout2 = dev(std::vector<float>((size_t) T * H));
    for (int t0 = 0; t0 < T; t0 += 16) {
        const int n = std::min(16, T - t0);
        k::short_conv(dbcx + (size_t) t0 * 3 * H, n, H, taps, dw, dh2, dout2 + (size_t) t0 * H, nullptr);
    }
    const auto out2 = down(dout2, (size_t) T * H), h2 = down(dh2, (size_t) H * (taps - 1));
    const double eo = worst_rel(out, ro);
    std::vector<double> rhv(rh.begin(), rh.end());
    const double eh = worst_rel(h1, rhv);
    const bool split_same = std::memcmp(out.data(), out2.data(), out.size() * 4) == 0 && std::memcmp(h1.data(), h2.data(), h1.size() * 4) == 0;
    // a decode window: the same outputs with the history left alone and the inputs pending; then its commit of K rows
    // (two layers in one launch) against the in-place run of those K rows alone
    const int K = std::max(1, T / 2);
    float *dh3 = dev(hist), *dout3 = dev(std::vector<float>((size_t) T * H));
    float* dpend = dev(std::vector<float>((size_t) 2 * T * H));
    float* dh4 = dev(std::vector<float>((size_t) 2 * H * (taps - 1)));
    cudaMemcpy(dh4, hist.data(), hist.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dh4 + hist.size(), hist.data(), hist.size() * 4, cudaMemcpyHostToDevice);
    k::short_conv(dbcx, T, H, taps, dw, dh3, dout3, nullptr, dpend);
    cudaMemcpy(dpend + (size_t) T * H, dpend, (size_t) T * H * 4, cudaMemcpyDeviceToDevice);
    const auto out3 = down(dout3, (size_t) T * H), h3 = down(dh3, hist.size());
    k::short_conv_commit(dh4, dpend, K, H, taps, 2, hist.size(), (size_t) T * H, nullptr);
    float *dh5 = dev(hist), *dout5 = dev(std::vector<float>((size_t) K * H));
    k::short_conv(dbcx, K, H, taps, dw, dh5, dout5, nullptr);
    const auto h4 = down(dh4, 2 * hist.size()), h5 = down(dh5, hist.size());
    const bool pend_same = std::memcmp(out.data(), out3.data(), out.size() * 4) == 0 &&
                           std::memcmp(h3.data(), hist.data(), hist.size() * 4) == 0;
    const bool commit_same = std::memcmp(h4.data(), h5.data(), h5.size() * 4) == 0 &&
                             std::memcmp(h4.data() + hist.size(), h5.data(), h5.size() * 4) == 0;
    const bool ok = eo < 1e-5 && eh < 1e-6 && split_same && pend_same && commit_same && cudaGetLastError() == cudaSuccess;
    std::printf("short_conv taps=%d H=%d T=%d: output worst rel %.2e, history %.2e, windows of 16 rows %s, pending rows %s, "
                "commit of %d rows %s: %s\n", taps, H, T, eo, eh, split_same ? "bitwise the same" : "DIFFER",
                pend_same ? "bitwise the same, history untouched" : "DIFFER", K,
                commit_same ? "bitwise the in-place history" : "DIFFERS", ok ? "ok" : "FAIL");
    for (float* p : {dbcx, dw, dh, dout, dh2, dout2, dh3, dout3, dpend, dh4, dh5, dout5}) cudaFree(p);
    return ok;
}

bool check_norm_add(int H, int T, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> y((size_t) T * H), w(H);
    std::vector<uint16_t> x((size_t) T * H);
    for (auto& v : y) v = 3.0f * nd(rng);
    for (auto& v : w) v = 1.0f + 0.1f * nd(rng);
    for (auto& v : x) v = to_bf(nd(rng));
    float *dy = dev(y), *dw = dev(w);
    uint16_t* dx = dev(x);
    k::norm_add_rows(dy, dw, 1e-5f, dx, T, H, nullptr);
    const auto got = down(dx, x.size());
    int off = 0;
    for (int t = 0; t < T; ++t) {
        double ss = 0;
        for (int i = 0; i < H; ++i) ss += (double) y[(size_t) t * H + i] * y[(size_t) t * H + i];
        const double r = 1.0 / std::sqrt(ss / H + 1e-5);
        for (int i = 0; i < H; ++i) {
            const double want = from_bf(x[(size_t) t * H + i]) + y[(size_t) t * H + i] * r * w[i];
            const double ulp = std::fabs(want) * (1.0 / 128) + 1e-6;   // one BF16 step
            if (std::fabs(from_bf(got[(size_t) t * H + i]) - want) > ulp) ++off;
        }
    }
    const bool ok = off == 0 && cudaGetLastError() == cudaSuccess;
    std::printf("norm_add_rows H=%d T=%d: %d values past one BF16 step: %s\n", H, T, off, ok ? "ok" : "FAIL");
    cudaFree(dy);
    cudaFree(dw);
    cudaFree(dx);
    return ok;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    bool ok = true;
    ok &= check_conv(7, 2048, 100, 1u);
    ok &= check_conv(7, 2048, 1, 2u);
    ok &= check_conv(4, 1024, 37, 3u);
    ok &= check_norm_add(2048, 9, 4u);
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
