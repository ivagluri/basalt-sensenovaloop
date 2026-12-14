// tests/kernels/tier_handoff_test.cpp - kernels::tier_ring / tier_merge (dense/tier.hpp's decode hand-off) against a host
// model of them, bitwise: MiniCPM5's geometry (160 experts, top 16, width 2048) at window widths 1 .. kTierRows, a random
// half of the experts off the card. The ring publishes the choices and exactly the rows with a pair off the card (and
// rings once, with the next ticket), nothing when every pair is on the card; the merge takes the host's row for each pair
// off the card and leaves the card's pairs as they were. A pair's result never depends on the window's width.
#include "basalt/kernels/dense_ops.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace bk = basalt::kernels;

namespace {
int fails = 0;
void expect(bool ok, const char* what, int rows) {
    if (!ok) {
        std::printf("FAIL %s (rows %d)\n", what, rows);
        ++fails;
    }
}
}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    constexpr int E = 160, K = 16, W = 2048, L = 3;
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> uf(-4.f, 4.f);
    // tables: a random half of the experts off the card (0) per layer, the rest a nonzero address
    std::vector<unsigned long long> tab((size_t) L * E);
    for (auto& t : tab) t = (rng() & 1) ? 0x1000ull + (rng() & 0xffff) * 256 : 0;
    unsigned long long* d_tab = nullptr;
    cudaMalloc(&d_tab, tab.size() * 8);
    cudaMemcpy(d_tab, tab.data(), tab.size() * 8, cudaMemcpyHostToDevice);
    // mapped hand-off memory, as TierExperts makes it
    const unsigned mapped = cudaHostAllocMapped | cudaHostAllocPortable;
    bk::TierBell* bell = nullptr;
    float *x_m = nullptr, *rows_m = nullptr;
    int32_t* ids_m = nullptr;
    cudaHostAlloc((void**) &bell, sizeof(bk::TierBell), mapped);
    cudaHostAlloc((void**) &x_m, (size_t) bk::kTierRows * W * 4, mapped);
    cudaHostAlloc((void**) &ids_m, (size_t) bk::kTierPairs * 4, mapped);
    cudaHostAlloc((void**) &rows_m, (size_t) bk::kTierPairs * W * 4, mapped);
    bk::TierBell* bell_d = nullptr;
    float *x_d = nullptr, *rows_d = nullptr;
    int32_t* ids_d = nullptr;
    cudaHostGetDevicePointer((void**) &bell_d, bell, 0);
    cudaHostGetDevicePointer((void**) &x_d, x_m, 0);
    cudaHostGetDevicePointer((void**) &ids_d, ids_m, 0);
    cudaHostGetDevicePointer((void**) &rows_d, rows_m, 0);
    uint32_t* seq = nullptr;
    cudaMalloc(&seq, 4);
    cudaMemset(seq, 0, 4);
    std::memset(bell, 0, sizeof(bk::TierBell));
    uint32_t expect_ticket = 0;
    for (int rows : {1, 2, 3, 8, 16, 33, 64, 127, 128}) {
        for (int pass = 0; pass < 2; ++pass) {   // pass 1: every choice on the card, nothing may ring
            const int layer = rows % L, n = rows * K;
            std::vector<int32_t> ids((size_t) n);
            for (int i = 0; i < n; ++i) {
                int e = (int) (rng() % E);
                if (pass == 1)
                    while (!tab[(size_t) layer * E + e]) e = (int) (rng() % E);
                ids[(size_t) i] = e;
            }
            std::vector<float> x((size_t) rows * W), y((size_t) n * W), host((size_t) n * W);
            for (auto& v : x) v = uf(rng);
            for (auto& v : y) v = uf(rng);
            for (auto& v : host) v = uf(rng);
            int32_t* ids_dev = nullptr;
            float *x_dev = nullptr, *y_dev = nullptr;
            cudaMalloc(&ids_dev, (size_t) n * 4);
            cudaMalloc(&x_dev, x.size() * 4);
            cudaMalloc(&y_dev, y.size() * 4);
            cudaMemcpy(ids_dev, ids.data(), (size_t) n * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(x_dev, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(y_dev, y.data(), y.size() * 4, cudaMemcpyHostToDevice);
            std::memset(x_m, 0, (size_t) bk::kTierRows * W * 4);
            bell->ring = 0;
            bk::tier_ring(ids_dev, rows, K, d_tab + (size_t) layer * E, x_dev, W, layer, x_d, ids_d, bell_d, seq, nullptr);
            cudaDeviceSynchronize();
            std::vector<bool> off_row((size_t) rows, false);
            bool any = false;
            for (int i = 0; i < n; ++i)
                if (!tab[(size_t) layer * E + ids[(size_t) i]]) off_row[(size_t) (i / K)] = any = true;
            if (!any) {
                expect(bell->ring == 0, "no ring when every pair is on the card", rows);
            } else {
                ++expect_ticket;
                expect(bell->ring == (1u | (uint32_t) layer << 8 | (uint32_t) rows << 16), "ring word", rows);
                expect(bell->ticket == expect_ticket, "ticket", rows);
                expect(std::memcmp(ids_m, ids.data(), (size_t) n * 4) == 0, "published choices", rows);
                bool rows_ok = true;
                for (int r = 0; r < rows; ++r) {
                    const float* got = x_m + (size_t) r * W;
                    if (off_row[(size_t) r]) rows_ok = rows_ok && std::memcmp(got, x.data() + (size_t) r * W, (size_t) W * 4) == 0;
                    else
                        for (int c = 0; c < W && rows_ok; ++c) rows_ok = got[c] == 0.f;   // a row without such a pair stays unwritten
                }
                expect(rows_ok, "published rows", rows);
                // the host's side: its rows, then done = the ticket
                std::memcpy(rows_m, host.data(), host.size() * 4);
                bell->done = bell->ticket;
            }
            bk::tier_merge(ids_dev, rows, K, d_tab + (size_t) layer * E, rows_d, y_dev, W, bell_d, seq, nullptr);
            cudaDeviceSynchronize();
            std::vector<float> out(y.size());
            cudaMemcpy(out.data(), y_dev, out.size() * 4, cudaMemcpyDeviceToHost);
            bool merge_ok = true;
            for (int p = 0; p < n && merge_ok; ++p) {
                const bool off = !tab[(size_t) layer * E + ids[(size_t) p]];
                const float* want = (off ? host.data() : y.data()) + (size_t) p * W;
                merge_ok = std::memcmp(out.data() + (size_t) p * W, want, (size_t) W * 4) == 0;
            }
            expect(merge_ok, "merged pairs", rows);
            expect(cudaGetLastError() == cudaSuccess, "launches", rows);
            cudaFree(ids_dev);
            cudaFree(x_dev);
            cudaFree(y_dev);
        }
    }
    std::printf("tier hand-off: %s\n", fails ? "FAILED" : "passed (bitwise, window widths 1 .. 128)");
    return fails ? 1 : 0;
}
