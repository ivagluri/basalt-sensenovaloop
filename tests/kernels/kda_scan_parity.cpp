// tests/kernels/kda_scan_parity.cpp - kda_scan over a window of tokens against one kda_step a token, bit for bit, and its
// window forms: started from `src` with the state left alone (state null) or written elsewhere (state != src), and the
// state after the first token (`first`). Ling's geometries (Tiny 16 heads of 128, Air 32) and GLM's (64 of 128), 1 to 32
// tokens.
// A batch window's segments (kda_front_segs, kda_scan_segs) against each segment's own kda_front_rows and kda_scan, and
// the conv history's move (kda_hist_shift).
#include "basalt/kernels/kda.hpp"
#include "basalt/kernels/kda_front.hpp"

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

// Three sessions' segments of 1, 3 and 2 rows in one call. A slot is two layers' [state | conv history]; the second
// layer's is the one in use (state_off).
void run_segs(int n_heads, uint64_t seed) {
    constexpr int hc = 128, S = 3;
    const int T[S] = {1, 3, 2}, row0[S] = {0, 1, 4}, rows = 6;
    const size_t n = (size_t) n_heads * hc, C = 3 * n, front = 4 * n + 2 * (size_t) n_heads, st = n * hc, slot = st + 3 * C;
    Rng r{seed};
    const auto rnd = [&](size_t count, float scale) {
        std::vector<float> v(count);
        for (float& a : v) a = scale * r.next();
        return v;
    };
    const std::vector<float> conv = rnd(3 * 4 * n, 0.5f), dt = rnd(n, 1.0f), a_neg = rnd((size_t) n_heads, 1.0f);
    const std::vector<float> x = rnd((size_t) rows * C, 1.0f), a = rnd((size_t) rows * n, 1.0f), b_raw = rnd((size_t) rows * n_heads, 1.0f);
    std::vector<std::vector<float>> slots;
    for (int k = 0; k < S; ++k) slots.push_back(rnd(2 * slot, 0.1f));
    float *d_conv = dev(conv), *d_dt = dev(dt), *d_an = dev(a_neg), *d_x = dev(x), *d_a = dev(a), *d_b = dev(b_raw);
    float *d_fr = nullptr, *d_out = nullptr, *d_fr1 = nullptr, *d_out1 = nullptr, *d_ext = nullptr;
    cudaMalloc(&d_fr, (size_t) rows * front * sizeof(float));
    cudaMalloc(&d_out, (size_t) rows * n * sizeof(float));
    cudaMalloc(&d_fr1, (size_t) rows * front * sizeof(float));
    cudaMalloc(&d_out1, (size_t) rows * n * sizeof(float));
    cudaMalloc(&d_ext, (size_t) (rows + 3) * C * sizeof(float));
    std::vector<basalt::kernels::SegRow> tab(S);
    std::vector<float*> d_slot(S);
    bool fronts_ok = true, out_ok = true, state_ok = true, hist_ok = true;
    for (int k = 0; k < S; ++k) {
        d_slot[(size_t) k] = dev(slots[(size_t) k]);
        tab[(size_t) k] = {d_slot[(size_t) k], row0[k], 0, T[k], T[k], k, 0, nullptr};
    }
    basalt::kernels::SegRow* d_tab = nullptr;
    cudaMalloc(&d_tab, S * sizeof(basalt::kernels::SegRow));
    cudaMemcpy(d_tab, tab.data(), S * sizeof(basalt::kernels::SegRow), cudaMemcpyHostToDevice);
    basalt::kernels::kda_front_segs(d_x, d_tab, S, slot + st, d_conv, d_a, d_dt, d_an, d_b, d_fr, rows, n_heads, hc, 0);
    check(basalt::kernels::kda_scan_segs(d_tab, S, slot, d_fr, d_out, n_heads, hc, hc, 0), "kda_scan_segs launches");
    cudaDeviceSynchronize();
    for (int k = 0; k < S; ++k) {   // the segment alone: its history then its rows, its fronts, its scan from its state
        const std::vector<float>& s0 = slots[(size_t) k];
        float* d_own = dev(s0);
        cudaMemcpy(d_ext, d_own + slot + st, 3 * C * sizeof(float), cudaMemcpyDeviceToDevice);
        cudaMemcpy(d_ext + 3 * C, d_x + (size_t) row0[k] * C, (size_t) T[k] * C * sizeof(float), cudaMemcpyDeviceToDevice);
        basalt::kernels::kda_front_rows(d_ext, d_conv, d_a + (size_t) row0[k] * n, d_dt, d_an, d_b + (size_t) row0[k] * n_heads,
                                        d_fr1, T[k], n_heads, hc, 0);
        basalt::kernels::kda_scan(d_own + slot, d_fr1, d_out1, T[k], n_heads, hc, hc, 0);
        basalt::kernels::kda_hist_shift(d_own + slot + st, d_ext + 3 * C, T[k], (int) C, 0);
        cudaDeviceSynchronize();
        fronts_ok = fronts_ok && same(host(d_fr + (size_t) row0[k] * front, (size_t) T[k] * front), host(d_fr1, (size_t) T[k] * front));
        out_ok = out_ok && same(host(d_out + (size_t) row0[k] * n, (size_t) T[k] * n), host(d_out1, (size_t) T[k] * n));
        // a one-row segment's slot is as after its row; a longer one's is untouched; the other layer's is untouched
        const std::vector<float> got = host(d_slot[(size_t) k], 2 * slot), after = host(d_own, 2 * slot);
        state_ok = state_ok && same(got, T[k] == 1 ? after : s0);
        // the history's move: the last 3 of [history | rows]
        std::vector<float> want(3 * C);
        for (int j = 0; j < 3; ++j)
            for (size_t i = 0; i < C; ++i)
                want[(size_t) j * C + i] = j + T[k] < 3 ? s0[slot + st + (size_t) (j + T[k]) * C + i]
                                                        : x[(size_t) (row0[k] + j + T[k] - 3) * C + i];
        hist_ok = hist_ok && std::memcmp(&after[slot + st], want.data(), want.size() * sizeof(float)) == 0;
        cudaFree(d_own);
    }
    // the rows a segment of several keeps for its commit: its fronts and its q|k|v rows in its own store, at an offset
    {
        const size_t off = 7, cap = 4, store = off + cap * (front + C);
        std::vector<basalt::kernels::SegDst> dst(S);
        std::vector<float*> d_store(S);
        for (int k = 0; k < S; ++k) {
            cudaMalloc(&d_store[(size_t) k], store * sizeof(float));
            cudaMemset(d_store[(size_t) k], 0, store * sizeof(float));
            dst[(size_t) k] = {d_store[(size_t) k] + cap * front, d_store[(size_t) k], nullptr, nullptr};
        }
        basalt::kernels::SegDst* d_dst = nullptr;
        cudaMalloc(&d_dst, S * sizeof(basalt::kernels::SegDst));
        cudaMemcpy(d_dst, dst.data(), S * sizeof(basalt::kernels::SegDst), cudaMemcpyHostToDevice);
        basalt::kernels::kda_keep_segs(d_tab, d_dst, S, off, d_fr, d_x, n_heads, hc, 0);
        cudaDeviceSynchronize();
        bool keep_ok = true;
        for (int k = 0; k < S; ++k) {
            const std::vector<float> got = host(d_store[(size_t) k], store);
            std::vector<float> want(store, 0.0f);
            if (T[k] > 1) {
                const std::vector<float> f = host(d_fr + (size_t) row0[k] * front, (size_t) T[k] * front);
                std::memcpy(&want[off], f.data(), f.size() * sizeof(float));
                std::memcpy(&want[off + cap * front], &x[(size_t) row0[k] * C], (size_t) T[k] * C * sizeof(float));
            }
            keep_ok = keep_ok && same(got, want);
            cudaFree(d_store[(size_t) k]);
        }
        cudaFree(d_dst);
        char w[160];
        std::snprintf(w, sizeof w, "%d heads, segments: a segment of several rows keeps its fronts and rows, a one-row one nothing", n_heads);
        check(keep_ok, w);
    }
    char what[160];
    std::snprintf(what, sizeof what, "%d heads, segments: each segment's fronts are its own call's", n_heads);
    check(fronts_ok, what);
    std::snprintf(what, sizeof what, "%d heads, segments: each segment's reads are its own scan's", n_heads);
    check(out_ok, what);
    std::snprintf(what, sizeof what, "%d heads, segments: a one-row segment's slot is written, a longer one's left", n_heads);
    check(state_ok, what);
    std::snprintf(what, sizeof what, "%d heads, segments: the history moves on to the last 3 rows", n_heads);
    check(hist_ok, what);
    for (float* p : {d_conv, d_dt, d_an, d_x, d_a, d_b, d_fr, d_out, d_fr1, d_out1, d_ext}) cudaFree(p);
    for (float* p : d_slot) cudaFree(p);
    cudaFree(d_tab);
}

}  // namespace

// A batch window whose second segment is a draft tree (nodes in an order that is no walk of it): each node's front and
// read are the last row's of its own chain from the root, run alone from the segment's slot, and the slot is left alone.
void run_tree(int n_heads, uint64_t seed) {
    constexpr int hc = 128, S = 2, N = 9;
    const int T[S] = {2, N}, row0[S] = {0, 2}, rows = 2 + N;
    const int32_t parent[N] = {-1, 0, 0, 1, 1, 2, 3, 0, 5};
    const size_t n = (size_t) n_heads * hc, C = 3 * n, front = 4 * n + 2 * (size_t) n_heads, st = n * hc, slot = st + 3 * C;
    Rng r{seed};
    const auto rnd = [&](size_t count, float scale) {
        std::vector<float> v(count);
        for (float& a : v) a = scale * r.next();
        return v;
    };
    const std::vector<float> conv = rnd(3 * 4 * n, 0.5f), dt = rnd(n, 1.0f), a_neg = rnd((size_t) n_heads, 1.0f);
    const std::vector<float> x = rnd((size_t) rows * C, 1.0f), a = rnd((size_t) rows * n, 1.0f), b_raw = rnd((size_t) rows * n_heads, 1.0f);
    const std::vector<float> s0 = rnd(slot, 0.1f), s1 = rnd(slot, 0.1f);
    float *d_conv = dev(conv), *d_dt = dev(dt), *d_an = dev(a_neg), *d_x = dev(x), *d_a = dev(a), *d_b = dev(b_raw);
    float *d_s0 = dev(s0), *d_s1 = dev(s1), *d_own = dev(s1);
    float *d_fr = nullptr, *d_out = nullptr, *d_snap = nullptr, *d_fr1 = nullptr, *d_out1 = nullptr, *d_ext = nullptr, *d_a1 = nullptr,
          *d_b1 = nullptr;
    int32_t* d_parent = nullptr;
    cudaMalloc(&d_fr, (size_t) rows * front * sizeof(float));
    cudaMalloc(&d_out, (size_t) rows * n * sizeof(float));
    cudaMalloc(&d_snap, (size_t) rows * st * sizeof(float));
    cudaMalloc(&d_fr1, (size_t) N * front * sizeof(float));
    cudaMalloc(&d_out1, (size_t) N * n * sizeof(float));
    cudaMalloc(&d_ext, (size_t) (N + 3) * C * sizeof(float));
    cudaMalloc(&d_a1, (size_t) N * n * sizeof(float));
    cudaMalloc(&d_b1, (size_t) N * n_heads * sizeof(float));
    cudaMalloc(&d_parent, sizeof parent);
    cudaMemcpy(d_parent, parent, sizeof parent, cudaMemcpyHostToDevice);
    const basalt::kernels::SegRow tab[S] = {{d_s0, row0[0], 0, T[0], T[0], 0, 0, nullptr}, {d_s1, row0[1], 0, T[1], T[1], 1, 0, d_parent}};
    basalt::kernels::SegRow* d_tab = nullptr;
    cudaMalloc(&d_tab, sizeof tab);
    cudaMemcpy(d_tab, tab, sizeof tab, cudaMemcpyHostToDevice);
    basalt::kernels::kda_front_segs(d_x, d_tab, S, st, d_conv, d_a, d_dt, d_an, d_b, d_fr, rows, n_heads, hc, 0);
    check(basalt::kernels::kda_scan_segs(d_tab, S, 0, d_fr, d_out, n_heads, hc, hc, 0, d_snap), "kda_scan_segs launches with a tree");
    cudaDeviceSynchronize();
    const std::vector<float> fr = host(d_fr, (size_t) rows * front), out = host(d_out, (size_t) rows * n);
    bool fronts_ok = true, out_ok = true;
    for (int node = 0; node < N; ++node) {
        int path[N], len = 0;
        for (int u = node; u >= 0; u = parent[u]) path[len++] = u;
        cudaMemcpy(d_ext, d_own + st, 3 * C * sizeof(float), cudaMemcpyDeviceToDevice);
        for (int i = 0; i < len; ++i) {   // the chain's rows, the root first
            const size_t src = (size_t) (row0[1] + path[len - 1 - i]);
            cudaMemcpy(d_ext + (size_t) (3 + i) * C, d_x + src * C, C * sizeof(float), cudaMemcpyDeviceToDevice);
            cudaMemcpy(d_a1 + (size_t) i * n, d_a + src * n, n * sizeof(float), cudaMemcpyDeviceToDevice);
            cudaMemcpy(d_b1 + (size_t) i * n_heads, d_b + src * n_heads, (size_t) n_heads * sizeof(float), cudaMemcpyDeviceToDevice);
        }
        basalt::kernels::kda_front_rows(d_ext, d_conv, d_a1, d_dt, d_an, d_b1, d_fr1, len, n_heads, hc, 0);
        basalt::kernels::kda_scan(nullptr, d_fr1, d_out1, len, n_heads, hc, hc, 0, nullptr, d_own);
        cudaDeviceSynchronize();
        const std::vector<float> f1 = host(d_fr1 + (size_t) (len - 1) * front, front), o1 = host(d_out1 + (size_t) (len - 1) * n, n);
        fronts_ok = fronts_ok && std::memcmp(f1.data(), &fr[(size_t) (row0[1] + node) * front], front * sizeof(float)) == 0;
        out_ok = out_ok && std::memcmp(o1.data(), &out[(size_t) (row0[1] + node) * n], n * sizeof(float)) == 0;
    }
    // the chain beside it is its own call's
    cudaMemcpy(d_ext, d_s0 + st, 3 * C * sizeof(float), cudaMemcpyDeviceToDevice);
    cudaMemcpy(d_ext + 3 * C, d_x, (size_t) T[0] * C * sizeof(float), cudaMemcpyDeviceToDevice);
    basalt::kernels::kda_front_rows(d_ext, d_conv, d_a, d_dt, d_an, d_b, d_fr1, T[0], n_heads, hc, 0);
    basalt::kernels::kda_scan(nullptr, d_fr1, d_out1, T[0], n_heads, hc, hc, 0, nullptr, d_s0);
    cudaDeviceSynchronize();
    const bool chain_ok = same(host(d_out1, (size_t) T[0] * n), std::vector<float>(out.begin(), out.begin() + (ptrdiff_t) ((size_t) T[0] * n)));
    char what[160];
    std::snprintf(what, sizeof what, "%d heads, tree: each node's front is its chain's last row's", n_heads);
    check(fronts_ok, what);
    std::snprintf(what, sizeof what, "%d heads, tree: each node's read is its chain's last row's", n_heads);
    check(out_ok, what);
    std::snprintf(what, sizeof what, "%d heads, tree: the chain segment beside it is its own scan's", n_heads);
    check(chain_ok, what);
    std::snprintf(what, sizeof what, "%d heads, tree: the slots are left as they were", n_heads);
    check(same(host(d_s1, slot), s1) && same(host(d_s0, slot), s0), what);
    for (void* d : {(void*) d_conv, (void*) d_dt, (void*) d_an, (void*) d_x, (void*) d_a, (void*) d_b, (void*) d_s0, (void*) d_s1,
                    (void*) d_own, (void*) d_fr, (void*) d_out, (void*) d_snap, (void*) d_fr1, (void*) d_out1, (void*) d_ext,
                    (void*) d_a1, (void*) d_b1, (void*) d_parent, (void*) d_tab})
        cudaFree(d);
}

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    uint64_t seed = 1;
    for (int heads : {16, 32, 64})   // Ling-3.0-tiny's, Ling-3.2-air's, GLM's
        for (int rows : {1, 2, 3, 8, 17, 32}) run(heads, rows, seed++);
    for (int heads : {16, 32, 64}) run_segs(heads, seed++);
    for (int heads : {16, 32, 64}) run_tree(heads, seed++);
    if (g_failures) {
        std::printf("KDA SCAN PARITY: %d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("KDA SCAN PARITY: ok\n");
    return 0;
}
