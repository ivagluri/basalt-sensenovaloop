// src/dense/tier_peer.cpp - see tier_peer.hpp.
#include "tier_peer.hpp"

#include "chunk_experts.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/kernels/elementwise.hpp"

#include <algorithm>

namespace basalt::dense {
namespace fp4 = prefill::fp4;

namespace {
constexpr unsigned kMapped = cudaHostAllocMapped | cudaHostAllocPortable;
size_t align(size_t b) { return (b + 255) & ~(size_t) 255; }
int64_t max_tokens(const PeerPrompt::Dims& d) { return PeerPrompt::kMaxPairs / std::max(d.K, 1); }
}  // namespace

struct PeerPrompt::Impl {
    Dims d;
    int main = -1, peer = -1;
    // host: the tables, the pinned inputs and groupings, and the mapped rows coming back
    std::vector<unsigned long long> tab;   // [layer][E]
    int32_t* h_ids = nullptr;              // [pairs] the main card's choices
    uint8_t* h_a4x = nullptr;              // its token planes, then scales
    float* h_gsx = nullptr;
    int32_t* h_main = nullptr;             // the main card's bounds [E + 1], tok [pairs], dst [pairs]
    int32_t* h_peer = nullptr;             // the second card's bounds [E + 1], tok [pairs]
    int32_t* h_pidx = nullptr;             // [pairs] each of its rows' pair
    uint16_t* h_out = nullptr;             // [pairs][H] its rows (mapped)
    uint16_t* h_out_dev = nullptr;
    // main card
    int32_t* d_pidx = nullptr;
    cudaEvent_t ev_ids = nullptr, ev_scatter = nullptr;
    // second card
    unsigned long long* d_tab = nullptr;
    uint8_t* d_a4x = nullptr;
    float* d_gsx = nullptr;
    int32_t *d_bounds = nullptr, *d_tile = nullptr, *d_blk = nullptr, *d_tok = nullptr;
    uint16_t* d_h16 = nullptr;
    uint8_t* d_a4h = nullptr;
    float* d_gsh = nullptr;
    uint16_t* d_out = nullptr;
    cudaStream_t c1 = nullptr;
    cudaEvent_t ev_in = nullptr, ev_out = nullptr;
    bool have_in = false, have_scatter = false;
    int64_t np = 0;   // the open layer's rows on the second card

    ~Impl() {
        if (peer >= 0) {
            const core::OnDevice on(peer);
            if (c1) cudaStreamSynchronize(c1);
            for (void* q : {(void*) d_tab, (void*) d_a4x, (void*) d_gsx, (void*) d_bounds, (void*) d_tile, (void*) d_blk,
                            (void*) d_tok, (void*) d_h16, (void*) d_a4h, (void*) d_gsh, (void*) d_out})
                if (q) cudaFree(q);
            for (cudaEvent_t e : {ev_in, ev_out})
                if (e) cudaEventDestroy(e);
            if (c1) cudaStreamDestroy(c1);
        }
        if (main >= 0) {
            const core::OnDevice on(main);
            if (d_pidx) cudaFree(d_pidx);
            for (cudaEvent_t e : {ev_ids, ev_scatter})
                if (e) cudaEventDestroy(e);
        }
        for (void* q : {(void*) h_ids, (void*) h_a4x, (void*) h_main, (void*) h_peer, (void*) h_pidx, (void*) h_out})
            if (q) cudaFreeHost(q);
    }
};

uint64_t PeerPrompt::peer_bytes(const Dims& d) {
    const int64_t P = kMaxPairs, T = max_tokens(d);
    return align(fp4::token_bytes(T, 2 * (int64_t) d.H)) + align((size_t) T * 4) + 3 * align((size_t) (d.E + 1) * 4) +
           align((size_t) P * 4) + align((size_t) P * d.F * 2) + align(fp4::a4_bytes(P, 2 * (int64_t) d.F, d.E)) +
           align(fp4::scale_count(P, d.E) * 4) + align((size_t) P * d.H * 2) + align((size_t) d.n_layers * d.E * 8);
}

PeerPrompt::PeerPrompt() : p_(std::make_unique<Impl>()) {}
PeerPrompt::~PeerPrompt() = default;
int PeerPrompt::peer_device() const { return p_->peer; }
unsigned long long* PeerPrompt::table(int tl) { return p_->tab.data() + (size_t) tl * p_->d.E; }

bool PeerPrompt::open(int main_device, int peer_device, const Dims& d, std::string& err) {
    Impl& p = *p_;
    p.d = d;
    const int64_t P = kMaxPairs, T = max_tokens(d);
    const size_t a4x_b = fp4::token_bytes(T, 2 * (int64_t) d.H);
    p.tab.assign((size_t) d.n_layers * d.E, 0);
    const auto fail = [&](const char* what) {
        cudaGetLastError();
        err = std::string("the second card's prompt share: ") + what;
        return false;
    };
    {
        const core::OnDevice on(main_device);
        p.main = main_device;
        if (cudaHostAlloc((void**) &p.h_ids, (size_t) P * 4, cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &p.h_a4x, a4x_b + (size_t) T * 4, cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &p.h_main, (size_t) (d.E + 1 + 2 * P) * 4, cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &p.h_peer, (size_t) (d.E + 1 + P) * 4, cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &p.h_pidx, (size_t) P * 4, cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &p.h_out, (size_t) P * d.H * 2, kMapped) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &p.h_out_dev, p.h_out, 0) != cudaSuccess ||
            cudaMalloc(&p.d_pidx, (size_t) P * 4) != cudaSuccess ||
            cudaEventCreateWithFlags(&p.ev_ids, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&p.ev_scatter, cudaEventDisableTiming) != cudaSuccess)
            return fail("host buffers");
        p.h_gsx = reinterpret_cast<float*>(p.h_a4x + a4x_b);
    }
    const core::OnDevice on(peer_device);
    p.peer = peer_device;
    if (cudaMalloc(&p.d_tab, (size_t) d.n_layers * d.E * 8) != cudaSuccess || cudaMalloc(&p.d_a4x, a4x_b) != cudaSuccess ||
        cudaMalloc(&p.d_gsx, (size_t) T * 4) != cudaSuccess || cudaMalloc(&p.d_bounds, (size_t) (d.E + 1) * 4) != cudaSuccess ||
        cudaMalloc(&p.d_tile, (size_t) (d.E + 1) * 4) != cudaSuccess || cudaMalloc(&p.d_blk, (size_t) (d.E + 1) * 4) != cudaSuccess ||
        cudaMalloc(&p.d_tok, (size_t) P * 4) != cudaSuccess || cudaMalloc(&p.d_h16, (size_t) P * d.F * 2) != cudaSuccess ||
        cudaMalloc(&p.d_a4h, fp4::a4_bytes(P, 2 * (int64_t) d.F, d.E)) != cudaSuccess ||
        cudaMalloc(&p.d_gsh, fp4::scale_count(P, d.E) * 4) != cudaSuccess || cudaMalloc(&p.d_out, (size_t) P * d.H * 2) != cudaSuccess ||
        cudaStreamCreateWithFlags(&p.c1, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&p.ev_in, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&p.ev_out, cudaEventDisableTiming) != cudaSuccess)
        return fail("device buffers on the second card");
    return true;
}

bool PeerPrompt::upload(std::string& err) {
    Impl& p = *p_;
    const core::OnDevice on(p.peer);
    if (cudaStreamSynchronize(p.c1) != cudaSuccess ||   // no layer still reads the tables
        cudaMemcpy(p.d_tab, p.tab.data(), p.tab.size() * 8, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = std::string("the second card's expert table: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool PeerPrompt::split(int tl, int n, const int32_t* idx, const void* a4x, size_t a4x_bytes, const float* gsx, int32_t* bounds,
                       int32_t* tok, int32_t* dst, cudaStream_t s, std::string& err) {
    Impl& p = *p_;
    const Dims& d = p.d;
    const int K = d.K, E = d.E;
    const int64_t P = (int64_t) n * K;
    if (P > kMaxPairs || n <= 0) {
        err = "the second card's prompt share: a chunk of " + std::to_string(n) + " rows";
        return false;
    }
    // the choices and token planes to the host, once the second card has read the last layer's from its buffers
    if (p.have_in) cudaStreamWaitEvent(s, p.ev_in, 0);
    cudaMemcpyAsync(p.h_ids, idx, (size_t) P * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(p.h_a4x, a4x, a4x_bytes, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(p.h_gsx, gsx, (size_t) n * 4, cudaMemcpyDeviceToHost, s);
    cudaEventRecord(p.ev_ids, s);
    if (cudaEventSynchronize(p.ev_ids) != cudaSuccess) {
        err = std::string("the second card's prompt share: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    // each card's pairs by expert (moe::group's form: an expert's entries in no fixed order, a pair's bits the same)
    const unsigned long long* on_peer = table(tl);
    int32_t* mb = p.h_main;
    int32_t *mt = mb + E + 1, *md = mt + P;
    int32_t* pb = p.h_peer;
    int32_t* pt = pb + E + 1;
    std::fill(mb, mb + E + 1, 0);
    std::fill(pb, pb + E + 1, 0);
    for (int64_t i = 0; i < P; ++i) {
        const int32_t e = p.h_ids[i];
        if (e < 0 || e >= E) {
            err = "the router chose expert " + std::to_string(e);
            return false;
        }
        ++(on_peer[e] ? pb : mb)[e + 1];
    }
    for (int e = 0; e < E; ++e) {
        mb[e + 1] += mb[e];
        pb[e + 1] += pb[e];
    }
    std::vector<int32_t> mc(mb, mb + E), pc(pb, pb + E);
    for (int64_t i = 0; i < P; ++i) {
        const int32_t e = p.h_ids[i];
        if (on_peer[e]) {
            const int32_t at = pc[(size_t) e]++;
            pt[at] = (int32_t) (i / K);
            p.h_pidx[at] = (int32_t) i;
        } else {
            const int32_t at = mc[(size_t) e]++;
            mt[at] = (int32_t) (i / K);
            md[at] = (int32_t) i;
        }
    }
    const int64_t nm = mb[E];
    p.np = pb[E];
    cudaMemcpyAsync(bounds, mb, (size_t) (E + 1) * 4, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(tok, mt, (size_t) nm * 4, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(dst, md, (size_t) nm * 4, cudaMemcpyHostToDevice, s);
    if (p.np == 0) return true;
    cudaMemcpyAsync(p.d_pidx, p.h_pidx, (size_t) p.np * 4, cudaMemcpyHostToDevice, s);
    // the second card: its inputs once the main card has laid out the last layer's rows, then the products
    const core::OnDevice on(p.peer);
    const cudaStream_t c = p.c1;
    if (p.have_scatter) cudaStreamWaitEvent(c, p.ev_scatter, 0);
    cudaMemcpyAsync(p.d_a4x, p.h_a4x, a4x_bytes, cudaMemcpyHostToDevice, c);
    cudaMemcpyAsync(p.d_gsx, p.h_gsx, (size_t) n * 4, cudaMemcpyHostToDevice, c);
    cudaMemcpyAsync(p.d_bounds, pb, (size_t) (E + 1) * 4, cudaMemcpyHostToDevice, c);
    cudaMemcpyAsync(p.d_tok, pt, (size_t) p.np * 4, cudaMemcpyHostToDevice, c);
    cudaEventRecord(p.ev_in, c);
    p.have_in = true;
    ChunkExperts x;
    x.H = d.H;
    x.F = d.F;
    x.E = E;
    x.limit = (size_t) tl < d.limit.size() ? d.limit[(size_t) tl] : 0.0f;
    x.blobs = p.d_tab + (size_t) tl * E;
    x.a4x = p.d_a4x;
    x.gsx = p.d_gsx;
    x.bounds = p.d_bounds;
    x.tok = p.d_tok;
    x.tokens = n;
    x.pairs = p.np;
    x.tile_off = p.d_tile;
    x.blk_off = p.d_blk;
    x.h16 = p.d_h16;
    x.a4h = p.d_a4h;
    x.gsh = p.d_gsh;
    x.y = p.d_out;   // compact: row r is the second card's entry r
    chunk_experts(x, c);
    cudaMemcpyAsync(p.h_out, p.d_out, (size_t) p.np * d.H * 2, cudaMemcpyDeviceToHost, c);
    cudaEventRecord(p.ev_out, c);
    if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
        err = std::string("the second card's prompt share: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

void PeerPrompt::join(uint16_t* y, cudaStream_t s) {
    Impl& p = *p_;
    if (p.np == 0) return;
    cudaStreamWaitEvent(s, p.ev_out, 0);
    // FP16 rows of H as H / 2 floats: the copy moves 16 bytes at a time
    kernels::scatter_rows_f32(reinterpret_cast<const float*>(p.h_out_dev), reinterpret_cast<float*>(y), p.d_pidx, p.np, p.d.H / 2, s);
    cudaEventRecord(p.ev_scatter, s);
    p.have_scatter = true;
    p.np = 0;
}

}  // namespace basalt::dense
