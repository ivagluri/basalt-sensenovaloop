// tests/kernels/mla_latent_parity.cpp - the dense stack's latent attention kernels (kernels/mla_latent.hpp) against a CPU
// reference in double: prep (the q_a rows, the cells), query, attend and heads_out, for rows appended at cells that cross
// the 64-cell chunks and the row groups, past 8,192 cells (fewer rows a launch, fewer heads a merge block) up to the
// last cell of 131,072; the same bits when the cells sit `cell_bytes` apart in a pooled range (other caches' bytes
// between them left alone), and whatever the cells the launch is sized for. A batch window's rows (several conversations'
// segments in one call, each on its own cache) give each conversation's own bits.
#include "basalt/kernels/mla_latent.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

namespace mla = basalt::kernels::mla;
constexpr int kLatent = mla::kLatent, kRope = mla::kRope, kRow = mla::kRow;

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

template <class T> T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, h.size() * sizeof(T));
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T> std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
template <class T> bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

float half_value(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 0 ? std::ldexp((float) m, -24) : std::ldexp((float) (m + 1024), e - 25);
    return (h & 0x8000) ? -v : v;
}

// Q8_0 rows: blocks of an fp16 scale and 32 int8 codes; `vals` gets what they hold
std::vector<uint8_t> q8_rows(Rng& r, size_t rows, int cols, std::vector<double>& vals) {
    std::vector<uint8_t> raw(rows * (size_t) (cols / 32) * 34);
    vals.resize(rows * (size_t) cols);
    for (size_t b = 0; b < rows * (size_t) (cols / 32); ++b) {
        const __half d = __float2half(0.002f + 0.001f * (r.next() + 1.0f));
        std::memcpy(&raw[b * 34], &d, 2);
        for (int j = 0; j < 32; ++j) {
            const int8_t q = (int8_t) std::lround(127.0f * r.next());
            raw[b * 34 + 2 + (size_t) j] = (uint8_t) q;
            vals[b * 32 + (size_t) j] = (double) __half2float(d) * q;
        }
    }
    return raw;
}

// max |a - b| over max |b|
double rel_err(const std::vector<float>& a, const std::vector<double>& b) {
    double e = 0, m = 0;
    for (size_t i = 0; i < b.size(); ++i) {
        e = std::max(e, std::fabs((double) a[i] - b[i]));
        m = std::max(m, std::fabs(b[i]));
    }
    return m > 0 ? e / m : e;
}

// pair i's angle at a position, in fp32 as the checkpoint's code forms it (inv_freq, then the product)
double angle(int pos, int i, float theta) {
    const float inv = 1.0f / std::pow(theta, (float) (2 * i) / (float) kRope);
    return (double) ((float) pos * inv);
}
// the test's positions of cell c on axis a (T, H, W): all c without an mRoPE map, else H and W apart from T (and below 0
// near the start, as an image's first rows can be)
int axis_pos(int c, int a, int hw) { return hw == 0 ? c : a == 0 ? c : a == 1 ? c + 3 : c - 2; }
// pair i's position under an mRoPE map of hw pairs (mla::prep / query's)
int pair_pos(int c, int i, int hw) { return axis_pos(c, i < hw ? 1 + (i & 1) : 0, hw); }

/// `P` cells already in the cache, `T` rows appended; `max_cells` sizes the launch; `qr` the query's rank (0: none, Ling
/// 3.2), `hw` the mRoPE map's H/W pairs. Returns attend's rows.
std::vector<float> run(int heads, int P, int T, int max_cells, uint64_t seed, int qr = 256, int hw = 0) {
    constexpr int nope = 128, v = 128;
    constexpr float eps = 1e-6f, theta = 6e6f;
    const int ld = qr + kRow, n_cells = P + T;
    const float scale = 1.0f / std::sqrt((float) (nope + kRope));
    Rng r{seed};
    char what[200];
    std::vector<float> q_norm(qr), kv_norm(kLatent);
    for (float& x : q_norm) x = 1.0f + 0.3f * r.next();
    for (float& x : kv_norm) x = 1.0f + 0.3f * r.next();
    std::vector<double> kb_vals, vb_vals;
    const std::vector<uint8_t> kb = q8_rows(r, (size_t) heads * kLatent, nope, kb_vals);
    const std::vector<uint8_t> vb = q8_rows(r, (size_t) heads * v, kLatent, vb_vals);
    // every cell's row goes through prep (the earlier ones in one call at cell 0, the test's rows at cell P)
    std::vector<float> x((size_t) n_cells * ld), qb((size_t) T * heads * (nope + kRope)), gate((size_t) T * heads);
    for (float& a : x) a = r.next();
    for (float& a : qb) a = r.next();
    for (float& a : gate) a = 3.0f * r.next();
    std::vector<int32_t> pos((size_t) n_cells * 3);
    for (int c = 0; c < n_cells; ++c)
        for (int a = 0; a < 3; ++a) pos[(size_t) c * 3 + a] = axis_pos(c, a, hw);
    const int32_t first0[2] = {0, 0}, firstP[2] = {P, 0};

    float* d_x = dev(x);
    float* d_qn = dev(q_norm);
    float* d_kvn = dev(kv_norm);
    float* d_qb = dev(qb);
    float* d_gate = dev(gate);
    uint8_t* d_kb = dev(kb);
    uint8_t* d_vb = dev(vb);
    int32_t* d_pos = dev(pos);
    int32_t* d_first0 = dev(std::vector<int32_t>(first0, first0 + 2));
    int32_t* d_firstP = dev(std::vector<int32_t>(firstP, firstP + 2));
    float *d_qa = nullptr, *d_qcur = nullptr, *d_olat = nullptr, *d_y = nullptr, *d_work = nullptr;
    cudaMalloc(&d_qa, (size_t) n_cells * (qr > 0 ? qr : 1) * sizeof(float));
    cudaMalloc(&d_qcur, (size_t) T * heads * kRow * sizeof(float));
    cudaMalloc(&d_olat, (size_t) T * heads * kLatent * sizeof(float));
    cudaMalloc(&d_y, (size_t) T * heads * v * sizeof(float));
    cudaMalloc(&d_work, mla::attend_scratch_floats(heads, max_cells, T) * sizeof(float));

    // the cells end to end, then `stride` bytes apart with 0xff (FP16 NaNs) between them
    const int64_t stride = 3 * (int64_t) kRow * 2 + 16;
    std::vector<float> olat[2], y[2], qa[2];
    std::vector<uint16_t> cells[2];
    for (int form = 0; form < 2; ++form) {
        const int64_t cs = form ? stride : 0, step = form ? stride : kRow * 2;
        const size_t bytes = (size_t) n_cells * (size_t) step;
        uint8_t* d_cache = nullptr;
        cudaMalloc(&d_cache, bytes);
        cudaMemset(d_cache, 0xff, bytes);
        if (P > 0) mla::prep(d_x, ld, P, qr, d_qn, d_kvn, eps, d_pos, d_first0, theta, d_qa, (uint16_t*) d_cache, 0, cs, {}, hw);
        mla::prep(d_x + (size_t) P * ld, ld, T, qr, d_qn, d_kvn, eps, d_pos + (size_t) P * 3, d_firstP, theta, d_qa + (size_t) P * qr,
                  (uint16_t*) d_cache, 0, cs, {}, hw);
        mla::query(d_qb, d_kb, d_pos + (size_t) P * 3, theta, T, heads, nope, d_qcur, 0, hw);
        mla::attend(d_qcur, (const uint16_t*) d_cache, d_firstP, T, heads, max_cells, scale, d_work, d_olat, 0, cs);
        mla::heads_out(d_olat, d_vb, d_gate, T, heads, v, d_y, 0);
        const cudaError_t launched = cudaGetLastError(), ran = cudaDeviceSynchronize();
        if (launched != cudaSuccess || ran != cudaSuccess)
            std::printf("  launch: %s, run: %s\n", cudaGetErrorString(launched), cudaGetErrorString(ran));
        check(launched == cudaSuccess && ran == cudaSuccess, "the kernels launch and run");
        const std::vector<uint8_t> raw = host(d_cache, bytes);
        cells[form].resize((size_t) n_cells * kRow);
        bool gaps = true;
        for (int c = 0; c < n_cells; ++c) {
            std::memcpy(&cells[form][(size_t) c * kRow], &raw[(size_t) c * (size_t) step], (size_t) kRow * 2);
            for (size_t i = (size_t) kRow * 2; i < (size_t) step; ++i) gaps = gaps && raw[(size_t) c * (size_t) step + i] == 0xff;
        }
        std::snprintf(what, sizeof what, "%d heads, %d + %d cells: the bytes between spaced cells are left alone", heads, P, T);
        check(gaps, what);
        olat[form] = host(d_olat, (size_t) T * heads * kLatent);
        y[form] = host(d_y, (size_t) T * heads * v);
        qa[form] = host(d_qa, (size_t) n_cells * qr);
        cudaFree(d_cache);
    }
    std::snprintf(what, sizeof what, "%d heads, %d + %d cells: spaced cells give the bits of end-to-end ones", heads, P, T);
    check(same(cells[0], cells[1]) && same(olat[0], olat[1]) && same(y[0], y[1]) && same(qa[0], qa[1]), what);

    // the reference: prep
    std::vector<double> ref_qa((size_t) n_cells * qr), ref_cell((size_t) n_cells * kRow);
    for (int c = 0; c < n_cells; ++c) {
        const float* row = &x[(size_t) c * ld];
        double sq = 0, sl = 0;
        for (int i = 0; i < qr; ++i) sq += (double) row[i] * row[i];
        for (int i = 0; i < kLatent; ++i) sl += (double) row[qr + i] * row[qr + i];
        const double qs = qr > 0 ? 1.0 / std::sqrt(sq / qr + eps) : 0.0, ls = 1.0 / std::sqrt(sl / kLatent + eps);
        for (int i = 0; i < qr; ++i) ref_qa[(size_t) c * qr + i] = row[i] * qs * q_norm[i];
        for (int i = 0; i < kLatent; ++i) ref_cell[(size_t) c * kRow + i] = row[qr + i] * ls * kv_norm[i];
        for (int i = 0; i < kRope / 2; ++i) {
            const double ang = angle(pair_pos(c, i, hw), i, theta);
            const double a = row[qr + kLatent + 2 * i], b = row[qr + kLatent + 2 * i + 1];
            ref_cell[(size_t) c * kRow + kLatent + 2 * i] = a * std::cos(ang) - b * std::sin(ang);
            ref_cell[(size_t) c * kRow + kLatent + 2 * i + 1] = b * std::cos(ang) + a * std::sin(ang);
        }
    }
    std::vector<float> cellf(cells[0].size());
    for (size_t i = 0; i < cellf.size(); ++i) cellf[i] = half_value(cells[0][i]);
    const double e_qa = rel_err(qa[0], ref_qa), e_cell = rel_err(cellf, ref_cell);
    std::snprintf(what, sizeof what, "%d heads, %d + %d cells: prep's q_a rows (%.2e) and cells (%.2e, FP16)", heads, P, T, e_qa, e_cell);
    check(e_qa < 1e-5 && e_cell < 1e-3, what);

    // query, attend over the cells as stored, heads_out
    std::vector<double> ref_qcur((size_t) T * heads * kRow), ref_olat((size_t) T * heads * kLatent), ref_y((size_t) T * heads * v);
    std::vector<double> sc((size_t) n_cells);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < heads; ++h) {
            const float* q = &qb[((size_t) t * heads + h) * (nope + kRope)];
            double* qc = &ref_qcur[((size_t) t * heads + h) * kRow];
            for (int l = 0; l < kLatent; ++l) {
                double acc = 0;
                for (int j = 0; j < nope; ++j) acc += kb_vals[((size_t) h * kLatent + l) * nope + j] * q[j];
                qc[l] = acc;
            }
            for (int i = 0; i < kRope / 2; ++i) {
                const double ang = angle(pair_pos(P + t, i, hw), i, theta);
                const double a = q[nope + 2 * i], b = q[nope + 2 * i + 1];
                qc[kLatent + 2 * i] = a * std::cos(ang) - b * std::sin(ang);
                qc[kLatent + 2 * i + 1] = b * std::cos(ang) + a * std::sin(ang);
            }
            const int last = P + t;
            double mx = -1e300;
            for (int c = 0; c <= last; ++c) {
                double acc = 0;
                for (int i = 0; i < kRow; ++i) acc += qc[i] * cellf[(size_t) c * kRow + i];
                sc[(size_t) c] = acc * scale;
                mx = std::max(mx, sc[(size_t) c]);
            }
            double sum = 0;
            for (int c = 0; c <= last; ++c) sum += (sc[(size_t) c] = std::exp(sc[(size_t) c] - mx));
            double* o = &ref_olat[((size_t) t * heads + h) * kLatent];
            for (int c = 0; c <= last; ++c)
                for (int i = 0; i < kLatent; ++i) o[i] += sc[(size_t) c] / sum * cellf[(size_t) c * kRow + i];
            const double g = 1.0 / (1.0 + std::exp(-(double) gate[(size_t) t * heads + h]));
            for (int rr = 0; rr < v; ++rr) {
                double acc = 0;
                for (int i = 0; i < kLatent; ++i) acc += vb_vals[((size_t) h * v + rr) * kLatent + i] * o[i];
                ref_y[((size_t) t * heads + h) * v + rr] = g * acc;
            }
        }
    const double e_q = rel_err(host(d_qcur, (size_t) T * heads * kRow), ref_qcur), e_o = rel_err(olat[0], ref_olat),
                 e_y = rel_err(y[0], ref_y);
    std::snprintf(what, sizeof what, "%d heads, %d + %d cells of %d: query %.2e, attend %.2e, heads_out %.2e", heads, P, T, max_cells, e_q,
                  e_o, e_y);
    // more rows than a window's on 16 heads run on the tensor cores: the query and the weights in FP16
    const double tol = T > mla::kWindowRows && heads % 16 == 0 ? 2e-3 : 1e-4;
    check(e_q < 1e-5 && e_o < tol && e_y < tol, what);
    // the halves a prompt's chunk takes around its own products: the turned part of a query row beside the caller's latent
    // part, and the gate over the caller's output rows
    {
        const std::vector<float> q_all = host(d_qcur, (size_t) T * heads * kRow);
        std::vector<float> q_lat = q_all, ones(gate.size(), 1e4f);
        for (size_t r = 0; r < (size_t) T * heads; ++r)
            for (int i = kLatent; i < kRow; ++i) q_lat[r * kRow + (size_t) i] = -7.0f;
        float* d_q2 = dev(q_lat);
        float* d_ones = dev(ones);
        mla::query(d_qb, nullptr, d_pos + (size_t) P * 3, theta, T, heads, nope, d_q2, 0, hw);
        mla::heads_out(d_olat, d_vb, d_ones, T, heads, v, d_y, 0);      // sigmoid(1e4) is 1: the products alone
        mla::heads_out(d_olat, nullptr, d_gate, T, heads, v, d_y, 0);
        cudaDeviceSynchronize();
        std::snprintf(what, sizeof what, "%d heads, %d + %d cells: query's turned part and the gate alone give the whole kernels' bits",
                      heads, P, T);
        check(same(host(d_q2, q_all.size()), q_all) && same(host(d_y, y[1].size()), y[1]), what);
        cudaFree(d_q2);
        cudaFree(d_ones);
    }
    for (void* p : {(void*) d_x, (void*) d_qn, (void*) d_kvn, (void*) d_qb, (void*) d_gate, (void*) d_kb, (void*) d_vb, (void*) d_pos,
                    (void*) d_first0, (void*) d_firstP, (void*) d_qa, (void*) d_qcur, (void*) d_olat, (void*) d_y, (void*) d_work})
        cudaFree(p);
    return olat[0];
}

// A batch window: three conversations' rows in one call (mla::Segs), each on its own cache, against each conversation's
// rows alone: the cells prep writes and attend's rows, bit for bit, with the launch sized for other cells than alone.
void run_segs(int heads, uint64_t seed) {
    constexpr int qr = 256, S = 3;
    constexpr float eps = 1e-6f, theta = 6e6f, scale = 0.0722f;
    const int ld = qr + kRow, P[S] = {70, 0, 4100}, T[S] = {3, 1, 2}, rows = 6;
    Rng r{seed};
    std::vector<float> q_norm(qr), kv_norm(kLatent);
    for (float& a : q_norm) a = 1.0f + 0.3f * r.next();
    for (float& a : kv_norm) a = 1.0f + 0.3f * r.next();
    float* d_qn = dev(q_norm);
    float* d_kvn = dev(kv_norm);
    float *d_qa = nullptr, *d_olat = nullptr, *d_work = nullptr;
    cudaMalloc(&d_qa, (size_t) 4200 * qr * sizeof(float));
    cudaMalloc(&d_olat, (size_t) rows * heads * kLatent * sizeof(float));
    cudaMalloc(&d_work, mla::attend_scratch_floats(heads, 8192) * sizeof(float));
    std::vector<float> x_all, q_all;
    std::vector<int32_t> pos_all;
    std::vector<uint16_t*> alone(S), company(S);
    std::vector<std::vector<float>> o_alone(S);
    for (int k = 0; k < S; ++k) {
        const int n = P[k] + T[k];
        std::vector<float> x((size_t) n * ld), q((size_t) T[k] * heads * kRow);
        for (float& a : x) a = r.next();
        for (float& a : q) a = r.next();
        std::vector<int32_t> pos((size_t) n * 3, 0);
        for (int c = 0; c < n; ++c) pos[(size_t) c * 3] = c;
        const std::vector<int32_t> first0 = {0, 0}, firstP = {P[k], 0};
        float* d_x = dev(x);
        float* d_q = dev(q);
        int32_t* d_pos = dev(pos);
        int32_t* d_f0 = dev(first0);
        int32_t* d_fp = dev(firstP);
        for (uint16_t** c : {&alone[(size_t) k], &company[(size_t) k]}) {   // the cells before the window, in both caches
            cudaMalloc(c, (size_t) n * kRow * 2);
            cudaMemset(*c, 0, (size_t) n * kRow * 2);
            mla::prep(d_x, ld, P[k], qr, d_qn, d_kvn, eps, d_pos, d_f0, theta, d_qa, *c, 0);
        }
        mla::prep(d_x + (size_t) P[k] * ld, ld, T[k], qr, d_qn, d_kvn, eps, d_pos + (size_t) P[k] * 3, d_fp, theta, d_qa,
                  alone[(size_t) k], 0);
        mla::attend(d_q, alone[(size_t) k], d_fp, T[k], heads, 4096 * (k == 2 ? 2 : 1), scale, d_work, d_olat, 0);
        cudaDeviceSynchronize();
        o_alone[(size_t) k] = host(d_olat, (size_t) T[k] * heads * kLatent);
        x_all.insert(x_all.end(), x.begin() + (size_t) P[k] * ld, x.end());
        q_all.insert(q_all.end(), q.begin(), q.end());
        pos_all.insert(pos_all.end(), pos.begin() + (size_t) P[k] * 3, pos.end());
        for (void* p : {(void*) d_x, (void*) d_q, (void*) d_pos, (void*) d_f0, (void*) d_fp}) cudaFree(p);
    }
    // the segments' table: bounds, first cells, and the caches' addresses 16 bytes apart
    const std::vector<int32_t> row0 = {0, T[0], T[0] + T[1], rows}, first = {P[0], P[1], P[2]};
    std::vector<uint64_t> table((size_t) S * 2, 0);
    for (int k = 0; k < S; ++k) table[(size_t) k * 2] = (uint64_t) (uintptr_t) company[(size_t) k];
    int32_t* d_row0 = dev(row0);
    int32_t* d_first = dev(first);
    uint64_t* d_table = dev(table);
    float* d_x = dev(x_all);
    float* d_q = dev(q_all);
    int32_t* d_pos = dev(pos_all);
    const mla::Segs sg{d_row0, d_first, d_table, 16, S};
    mla::prep(d_x, ld, rows, qr, d_qn, d_kvn, eps, d_pos, nullptr, theta, d_qa, nullptr, 0, 0, sg);
    mla::attend(d_q, nullptr, nullptr, rows, heads, 8192, scale, d_work, d_olat, 0, 0, sg);
    cudaDeviceSynchronize();
    const std::vector<float> o = host(d_olat, (size_t) rows * heads * kLatent);
    bool cells = true, out = true;
    for (int k = 0; k < S; ++k) {
        const size_t n = (size_t) (P[k] + T[k]) * kRow;
        cells = cells && same(host(company[(size_t) k], n), host(alone[(size_t) k], n));
        const size_t at = (size_t) row0[(size_t) k] * heads * kLatent;
        out = out && std::memcmp(&o[at], o_alone[(size_t) k].data(), o_alone[(size_t) k].size() * sizeof(float)) == 0;
    }
    check(cells, heads == 16 ? "16 heads: a batch window's cells are each conversation's own" : "8 heads: a batch window's cells are each conversation's own");
    check(out, heads == 16 ? "16 heads: a batch window's attention rows are each conversation's own" : "8 heads: a batch window's attention rows are each conversation's own");
    for (int k = 0; k < S; ++k) {
        cudaFree(alone[(size_t) k]);
        cudaFree(company[(size_t) k]);
    }
    for (void* p : {(void*) d_qn, (void*) d_kvn, (void*) d_qa, (void*) d_olat, (void*) d_work, (void*) d_row0, (void*) d_first,
                    (void*) d_table, (void*) d_x, (void*) d_q, (void*) d_pos})
        cudaFree(p);
}

}  // namespace

// A draft tree as a batch window's segment (its cells from `P`, so 60 puts the window across two chunks): each node
// attends the cells before the window and its ancestors' alone, the bits of the last row of its own chain laid out
// after them.
void run_tree(int heads, int P, uint64_t seed) {
    constexpr int qr = 256, N = 7;
    constexpr float eps = 1e-6f, theta = 6e6f, scale = 0.0722f;
    const int ld = qr + kRow;
    const int parent[N] = {-1, 0, 0, 1, 1, 2, 4};
    int depth[N];
    std::vector<uint32_t> mask(N);
    for (int t = 0; t < N; ++t) {
        depth[t] = t ? depth[parent[t]] + 1 : 0;
        mask[(size_t) t] = (t ? mask[(size_t) parent[t]] : 0u) | (1u << t);
    }
    Rng r{seed};
    std::vector<float> q_norm(qr), kv_norm(kLatent), x((size_t) (P + N) * ld), q((size_t) N * heads * kRow);
    for (float& a : q_norm) a = 1.0f + 0.3f * r.next();
    for (float& a : kv_norm) a = 1.0f + 0.3f * r.next();
    for (float& a : x) a = r.next();
    for (float& a : q) a = r.next();
    std::vector<int32_t> pos((size_t) (P + N) * 3, 0);
    for (int c = 0; c < P; ++c) pos[(size_t) c * 3] = c;
    for (int t = 0; t < N; ++t) pos[(size_t) (P + t) * 3] = P + depth[t];   // a node's position is its depth's
    float *d_qn = dev(q_norm), *d_kvn = dev(kv_norm), *d_x = dev(x), *d_q = dev(q);
    int32_t* d_pos = dev(pos);
    const std::vector<int32_t> first0 = {0, 0}, firstP = {P, 0}, row0 = {0, N};
    int32_t *d_f0 = dev(first0), *d_fp = dev(firstP), *d_row0 = dev(row0);
    uint32_t* d_mask = dev(mask);
    float *d_qa = nullptr, *d_olat = nullptr, *d_o1 = nullptr, *d_work = nullptr, *d_x1 = nullptr, *d_q1 = nullptr;
    uint16_t *tree = nullptr, *chain = nullptr;
    cudaMalloc(&d_qa, (size_t) (P + N) * qr * sizeof(float));
    cudaMalloc(&d_olat, (size_t) N * heads * kLatent * sizeof(float));
    cudaMalloc(&d_o1, (size_t) N * heads * kLatent * sizeof(float));
    cudaMalloc(&d_work, mla::attend_scratch_floats(heads, 4096) * sizeof(float));
    cudaMalloc(&d_x1, (size_t) N * ld * sizeof(float));
    cudaMalloc(&d_q1, (size_t) N * heads * kRow * sizeof(float));
    for (uint16_t** c : {&tree, &chain}) {
        cudaMalloc(c, (size_t) (P + N) * kRow * 2);
        cudaMemset(*c, 0, (size_t) (P + N) * kRow * 2);
        mla::prep(d_x, ld, P, qr, d_qn, d_kvn, eps, d_pos, d_f0, theta, d_qa, *c, 0);
    }
    const std::vector<uint64_t> caches = {(uint64_t) (uintptr_t) tree}, masks = {(uint64_t) (uintptr_t) d_mask};
    uint64_t *d_caches = dev(caches), *d_masks = dev(masks);
    const mla::Segs sg{d_row0, d_fp, d_caches, 8, 1, reinterpret_cast<const uint32_t* const*>(d_masks)};
    mla::prep(d_x + (size_t) P * ld, ld, N, qr, d_qn, d_kvn, eps, d_pos + (size_t) P * 3, nullptr, theta, d_qa, nullptr, 0, 0, sg);
    mla::attend(d_q, nullptr, nullptr, N, heads, 4096, scale, d_work, d_olat, 0, 0, sg);
    cudaDeviceSynchronize();
    const std::vector<float> o = host(d_olat, (size_t) N * heads * kLatent);
    bool same_bits = true;
    for (int node = 0; node < N; ++node) {
        int path[N], len = 0;
        for (int u = node; u >= 0; u = parent[u]) path[len++] = u;
        for (int i = 0; i < len; ++i) {   // the chain's rows and queries, the root first
            const size_t src = (size_t) path[len - 1 - i];
            cudaMemcpy(d_x1 + (size_t) i * ld, d_x + (size_t) (P + src) * ld, (size_t) ld * sizeof(float), cudaMemcpyDeviceToDevice);
            cudaMemcpy(d_q1 + (size_t) i * heads * kRow, d_q + src * heads * kRow, (size_t) heads * kRow * sizeof(float),
                       cudaMemcpyDeviceToDevice);
        }
        std::vector<int32_t> p1((size_t) len * 3, 0);
        for (int i = 0; i < len; ++i) p1[(size_t) i * 3] = P + i;
        int32_t* d_p1 = dev(p1);
        mla::prep(d_x1, ld, len, qr, d_qn, d_kvn, eps, d_p1, d_fp, theta, d_qa, chain, 0);
        mla::attend(d_q1, chain, d_fp, len, heads, 4096, scale, d_work, d_o1, 0);
        cudaDeviceSynchronize();
        const std::vector<float> o1 = host(d_o1 + (size_t) (len - 1) * heads * kLatent, (size_t) heads * kLatent);
        same_bits = same_bits && std::memcmp(o1.data(), &o[(size_t) node * heads * kLatent], o1.size() * sizeof(float)) == 0;
        cudaFree(d_p1);
    }
    char what[160];
    std::snprintf(what, sizeof what, "tree from cell %d: each node's attention row is its chain's last row's", P);
    check(same_bits, what);
    for (void* p : {(void*) d_qn, (void*) d_kvn, (void*) d_x, (void*) d_q, (void*) d_pos, (void*) d_f0, (void*) d_fp, (void*) d_row0,
                    (void*) d_mask, (void*) d_qa, (void*) d_olat, (void*) d_o1, (void*) d_work, (void*) d_x1, (void*) d_q1, (void*) tree,
                    (void*) chain, (void*) d_caches, (void*) d_masks})
        cudaFree(p);
}

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    uint64_t seed = 1;
    struct Case {
        int P, T, max_cells;
    };
    // a lone first row; rows from an empty cache past a chunk; rows across a chunk's end; a row at each side of it; more rows
    // than a group; rows across cell 8,192 (4 rows a launch); the merge of 8 heads a block (2 rows a launch) and of 4. More
    // than a window's rows on 16 heads are a prompt's chunk, on the tensor cores: from an empty cache, and across its tiles of
    // 32 cells deep in a cache
    for (const Case c : {Case{0, 1, 4096}, Case{0, 65, 4096}, Case{62, 3, 4096}, Case{63, 1, 256}, Case{64, 1, 256},
                         Case{200, 17, 4096}, Case{1015, 40, 4096}, Case{8183, 9, 8192}, Case{8190, 5, 16384}, Case{30000, 3, 32768}, Case{60000, 2, 65536}})
        for (int heads : {16, 8}) run(heads, c.P, c.T, c.max_cells, seed++);
    run(16, mla::kMaxCells - 2, 2, mla::kMaxCells, seed++);   // the last cells of the widest launch (a row a launch)
    for (int heads : {16, 8}) {   // a window's rows are the same whatever the launch is sized for
        const std::vector<float> a = run(heads, 200, 7, 4096, 99), b = run(heads, 200, 7, 32768, 99),
                                 c = run(heads, 200, 7, mla::kMaxCells, 99);
        check(same(a, b) && same(a, c), heads == 16 ? "16 heads: attend's bits do not depend on max_cells"
                                                    : "8 heads: attend's bits do not depend on max_cells");
    }
    // Ling 3.2: 32 heads, no query rank, the mRoPE map (H and W apart from T, negative near the start), a window and a
    // prompt's chunk on the tensor cores, across 8,192, 32,768 and 131,072 cells; the widest launch's last cells (the
    // merge of 1 head a block, position 262,143); a window's bits whatever the launch is sized for
    for (const Case c : {Case{0, 1, 4096}, Case{0, 3, 4096}, Case{0, 4, 4096}, Case{0, 65, 4096}, Case{60, 6, 4096}, Case{200, 7, 4096},
                         Case{8190, 5, 16384}, Case{32766, 3, 65536}, Case{131070, 3, 262144}})
        run(32, c.P, c.T, c.max_cells, seed++, 0, 24);
    run(32, mla::kMaxCells - 2, 2, mla::kMaxCells, seed++, 0, 24);
    {
        const std::vector<float> a = run(32, 200, 7, 4096, 77, 0, 24), b = run(32, 200, 7, mla::kMaxCells, 77, 0, 24);
        check(same(a, b), "32 heads: attend's bits do not depend on max_cells");
    }
    for (int heads : {16, 8}) run_segs(heads, seed++);
    for (int first : {70, 60}) run_tree(16, first, seed++);
    if (g_failures) {
        std::printf("MLA LATENT PARITY: %d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("MLA LATENT PARITY: ok\n");
    return 0;
}
