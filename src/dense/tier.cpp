// src/dense/tier.cpp - see basalt/dense/tier.hpp. The hand-off and its host thread follow Gemma 4's
// (models/gemma4/experts.cpp); the second card's share and the prompt staging are this file's.
#include "basalt/dense/tier.hpp"

#include "tier_peer.hpp"

#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/cpu.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::dense {
namespace cpu = kernels::cpu;

namespace {
// The host's thread spins this long after its last visit or window, then naps a step at a time until the next.
constexpr std::chrono::milliseconds kSpin{20}, kNap{1};
constexpr int kTypeNvfp4 = 40;   // the experts' blobs (kernels/moe_ffn.hpp), GGML_TYPE_NVFP4 to the CPU and the second card
enum Where : uint8_t { kMain = 0, kPeer = 1, kHost = 2 };
}  // namespace

struct TierExperts::Impl {
    core::ExpertTier* tier = nullptr;
    Spec sp;
    bool off = false;
    std::vector<kernels::NativeExpertLayout> layouts{};   // per routed layer (its SwiGLU limit)
    // placement, written between windows: the decode and prompt tables and their pinned staging; each expert's place
    unsigned long long* d_tab = nullptr;
    unsigned long long* h_tab = nullptr;
    unsigned long long* d_ptab = nullptr;
    unsigned long long* h_ptab = nullptr;
    std::vector<uint8_t> where;           // [layer * n_expert + e]
    std::vector<const uint8_t*> src;      // the host blob (kHost) or the second card's slot (kPeer)
    std::vector<int> peer_dev;            // [layer] the second card holding the layer's peer experts, -1 none
    bool tables = false;
    // the windows' choices: device [layer][kTierPairs] and pinned host; the rows of the window whose log is pending
    int32_t* d_log = nullptr;
    int32_t* h_log = nullptr;
    int log_rows = 0;
    std::vector<cudaEvent_t> done_ev;     // [layer] behind the layer's merge
    // prompts: two layers' staging buffers, a copy stream, per layer its staging and its experts' end; the last chunk's end
    uint8_t* stage = nullptr;
    int stage_cap = 0;
    cudaStream_t copy = nullptr, join = nullptr;
    std::vector<cudaEvent_t> staged_ev, used_ev, join_ev;
    cudaEvent_t prompt_ev = nullptr;
    bool prompt_seen = false;
    // a chunk is being enqueued (prompt_begin .. prompt_end): its prompt tables name the places as they stood at its start,
    // so windows read beside it (paced) neither learn nor promote, and no copy is queued that could land under its layers
    bool prompt_open = false;
    bool handoff = false;   // the open chunk reads through the hand-off (prompt_begin), its layers staged otherwise
    // a staged chunk's second-card experts computed there (tier_peer.hpp), not staged; null: staged with the rest
    std::unique_ptr<PeerPrompt> pp;
    // mapped: the bell, the experts' inputs [kTierRows][width], the choices [kTierPairs], the host's rows [kTierPairs][width]
    kernels::TierBell* bell = nullptr;
    kernels::TierBell* bell_dev = nullptr;
    uint32_t* seq = nullptr;
    float* x_m = nullptr;
    float* x_dev = nullptr;
    int32_t* ids_m = nullptr;
    int32_t* ids_dev = nullptr;
    float* out_m = nullptr;
    float* out_dev = nullptr;
    uint8_t* acts = nullptr;              // [kTierRows][kNativeActBytes]
    std::vector<cpu::ExpertJobMulti> jobs;
    std::vector<int> job_of;
    std::vector<int32_t> kind;            // [kTierPairs] the second card's share (2) of a layer's pairs
    std::thread server;
    std::atomic<bool> stop{false}, napping{false};
    std::atomic<uint32_t> wakes{0};
    std::mutex nap_mu;
    std::condition_variable nap_cv;
    mutable std::mutex err_mu;
    std::string error;

    ~Impl() {
        if (server.joinable()) {
            std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
            stop.store(true, std::memory_order_seq_cst);
            {
                std::lock_guard<std::mutex> lk(nap_mu);
                nap_cv.notify_all();
            }
            server.join();
        }
        for (auto* v : {&done_ev, &staged_ev, &used_ev, &join_ev})
            for (cudaEvent_t e : *v)
                if (e) cudaEventDestroy(e);
        if (prompt_ev) cudaEventDestroy(prompt_ev);
        if (copy) cudaStreamDestroy(copy);
        if (join) cudaStreamDestroy(join);
        for (void* p : {(void*) seq, (void*) d_tab, (void*) d_ptab, (void*) d_log, (void*) stage})
            if (p) cudaFree(p);
        for (void* p : {(void*) bell, (void*) x_m, (void*) ids_m, (void*) h_tab, (void*) h_ptab, (void*) h_log})
            if (p) cudaFreeHost(p);
        if (acts) platform::free_aligned(acts);
    }

    void fail(const std::string& why) {
        {
            std::lock_guard<std::mutex> lk(err_mu);
            if (error.empty()) error = why;
        }
        basalt::log::error("basalt dense", "experts off the card: %s", why.c_str());
        std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
    }

    // On the host's thread: the second card starts its pairs, the pool computes those in RAM (each expert's rows in jobs
    // of up to cpu::MAXT), both into the mapped rows of their pairs.
    void run(int layer, int rows) {
        const int n = rows * sp.k;
        const size_t base = (size_t) layer * sp.n_expert;
        std::fill(job_of.begin(), job_of.end(), -1);
        bool quant[kernels::kTierRows] = {};
        bool any_peer = false;
        int nj = 0;
        for (int p = 0; p < n; ++p) {
            const int e = ids_m[p], r = p / sp.k;
            kind[(size_t) p] = 0;
            if (e < 0 || e >= sp.n_expert || where[base + e] == kMain) continue;
            if (where[base + e] == kPeer) {
                kind[(size_t) p] = 2;
                any_peer = true;
                continue;
            }
            int& j = job_of[(size_t) e];
            if (j < 0 || jobs[(size_t) j].nt == cpu::MAXT) {
                j = nj++;
                jobs[(size_t) j] = cpu::ExpertJobMulti{};
                jobs[(size_t) j].blob = src[base + e];
            }
            cpu::ExpertJobMulti& job = jobs[(size_t) j];
            job.nact[job.nt] = acts + (size_t) r * cpu::kNativeActBytes;
            job.out[job.nt++] = out_m + (size_t) p * sp.width;
            quant[r] = true;
        }
        core::PeerExperts* peer = any_peer ? tier->peer_for(layer) : nullptr;
        std::string pe;
        if (any_peer && (!peer || !peer->launch_layout(layer, layouts[(size_t) layer], x_m, ids_m, rows, sp.k, kind.data(), pe, out_m))) {
            fail(pe.empty() ? "the second card's experts" : pe);
            return;
        }
        if (nj > 0) {
            const cpu::NativeFmt& f = tier->fmt(layer);
            for (int r = 0; r < rows; ++r)
                if (quant[r]) cpu::native_quant_act(f, x_m + (size_t) r * sp.width, acts + (size_t) r * cpu::kNativeActBytes);
            tier->pool()->start_split_multi_native(f, jobs.data(), nj);
            tier->pool()->finish_split_multi_native();
        }
        if (peer && !peer->finish(nullptr, pe)) fail(pe);
    }

    void serve() {
        cudaSetDevice(sp.device);
        std::atomic_ref<uint32_t> ring(bell->ring), ticket(bell->ticket), fin(bell->done);
        auto busy = std::chrono::steady_clock::now();
        uint32_t seen = wakes.load(std::memory_order_relaxed), spins = 0;
        for (;;) {
            if (const uint32_t w = ring.load(std::memory_order_acquire)) {
                const uint32_t visit = ticket.load(std::memory_order_relaxed);
                ring.store(0, std::memory_order_relaxed);
                run((int) (w >> 8 & 0xffu), (int) (w >> 16));
                fin.store(visit, std::memory_order_release);
                busy = std::chrono::steady_clock::now();
                continue;
            }
            if (stop.load(std::memory_order_relaxed)) return;
            basalt::platform::cpu_relax();
            if ((++spins & 63u) != 0) continue;
            const auto now = std::chrono::steady_clock::now();
            if (const uint32_t wk = wakes.load(std::memory_order_acquire); wk != seen) {
                seen = wk;
                busy = now;
            }
            if (now - busy < kSpin) continue;
            std::unique_lock<std::mutex> lk(nap_mu);
            napping.store(true, std::memory_order_seq_cst);
            nap_cv.wait_for(lk, kNap, [&] {
                return wakes.load(std::memory_order_seq_cst) != seen || stop.load(std::memory_order_relaxed) ||
                       ring.load(std::memory_order_acquire) != 0;
            });
            napping.store(false, std::memory_order_relaxed);
        }
    }

    void wake() {
        wakes.fetch_add(1, std::memory_order_seq_cst);
        if (napping.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(nap_mu);
            nap_cv.notify_one();
        }
    }

    // The tier's placement into the tables; false when an expert has no place at all, or a layer more experts off the
    // card than its staging holds.
    bool place(cudaStream_t stream, std::string& err) {
        bool changed = !tables;
        for (int l = 0; l < sp.n_layers; ++l) {
            const size_t base = (size_t) l * sp.n_expert;
            uint8_t* buf = stage ? stage + (size_t) (l & 1) * stage_cap * sp.blob : nullptr;
            int staged = 0;
            peer_dev[(size_t) l] = -1;
            if (core::PeerExperts* p = tier->peer_for(l)) peer_dev[(size_t) l] = p->device();
            for (int e = 0; e < sp.n_expert; ++e) {
                const core::ExpertTier::Source s = tier->locate(l, e);
                unsigned long long t = 0, pt = 0;
                uint8_t w = kMain;
                const uint8_t* from = nullptr;
                if (s.dev) {
                    t = pt = (unsigned long long) s.dev;
                } else if (s.peer) {
                    w = kPeer;
                    from = s.peer;
                } else if ((from = tier->host_blob(l, e))) {
                    w = kHost;
                } else {
                    err = "expert " + std::to_string(e) + " of routed layer " + std::to_string(l) + " has no place";
                    return false;
                }
                if (pp) {   // the second card's own slot, in its table
                    const unsigned long long pv = w == kPeer ? (unsigned long long) from : 0;
                    changed = changed || pp->table(l)[e] != pv;
                    pp->table(l)[e] = pv;
                }
                if (w == kHost || (w == kPeer && !pp)) {
                    if (staged == stage_cap && stage) {
                        err = "routed layer " + std::to_string(l) + " has more experts off the card than its staging holds (" +
                              std::to_string(stage_cap) + ")";
                        return false;
                    }
                    if (buf) pt = (unsigned long long) (buf + (size_t) staged * sp.blob);
                    ++staged;
                }
                changed = changed || h_tab[base + e] != t || h_ptab[base + e] != pt;
                h_tab[base + e] = t;
                h_ptab[base + e] = pt;
                where[base + e] = w;
                src[base + e] = from;
            }
        }
        tables = true;
        if (!changed) return true;
        const size_t bytes = (size_t) sp.n_layers * sp.n_expert * sizeof(unsigned long long);
        if (const cudaError_t ce = cudaMemcpyAsync(d_tab, h_tab, bytes, cudaMemcpyHostToDevice, stream); ce != cudaSuccess) {
            err = std::string("expert tables: ") + cudaGetErrorString(ce);
            return false;
        }
        if (const cudaError_t ce = cudaMemcpyAsync(d_ptab, h_ptab, bytes, cudaMemcpyHostToDevice, stream); ce != cudaSuccess) {
            err = std::string("prompt expert tables: ") + cudaGetErrorString(ce);
            return false;
        }
        // the tables are pinned host memory the next place() rewrites: the copies land before the host goes on
        if (const cudaError_t ce = cudaStreamSynchronize(stream); ce != cudaSuccess) {
            err = std::string("expert tables: ") + cudaGetErrorString(ce);
            return false;
        }
        return !pp || pp->upload(err);
    }

    // The pending window's choices through the tier's lookups and promotions, after the copies the window before carried
    // landed and the tables took them.
    bool learn(cudaStream_t stream, std::string& err) {
        tier->settle();
        if (!place(stream, err)) return false;
        if (log_rows <= 0) return true;
        const int n = log_rows * sp.k;
        tier->begin_token(log_rows);
        int32_t uniq[core::ExpertTier::kMaxK];
        for (int l = 0; l < sp.n_layers; ++l) {
            const int32_t* ids = h_log + (size_t) l * kernels::kTierPairs;
            int nu = 0;
            for (int i = 0; i < n; ++i) {
                const int32_t e = ids[i];
                if (e < 0 || e >= sp.n_expert) continue;
                bool seen = false;
                for (int j = 0; j < nu && !seen; ++j) seen = uniq[j] == e;
                if (!seen && nu < core::ExpertTier::kMaxK) uniq[nu++] = e;
            }
            if (nu == 0) continue;
            core::ExpertTier::Lookup lk;
            if (!tier->lookup(l, uniq, nu, lk, err)) return false;
            tier->promote(l, lk);
        }
        log_rows = 0;
        return true;
    }

    // Layer tl's experts off the card into its staging buffer, behind the end of the layer that used the buffer last.
    void stage_layer(int tl) {
        if (tl >= sp.n_layers || !stage) return;
        cudaStreamWaitEvent(copy, used_ev[(size_t) (tl & 1)], 0);
        const size_t base = (size_t) tl * sp.n_expert;
        for (int e = 0; e < sp.n_expert; ++e) {
            if (where[base + e] == kMain || (where[base + e] == kPeer && pp)) continue;
            void* dst = (void*) (uintptr_t) h_ptab[base + e];
            cudaError_t ce = where[base + e] == kPeer
                                 ? cudaMemcpyPeerAsync(dst, sp.device, src[base + e], peer_dev[(size_t) tl], sp.blob, copy)
                                 : cudaMemcpyAsync(dst, src[base + e], sp.blob, cudaMemcpyHostToDevice, copy);
            if (ce != cudaSuccess) {
                fail(std::string("prompt staging: ") + cudaGetErrorString(ce));
                return;
            }
        }
        cudaEventRecord(staged_ev[(size_t) tl], copy);
    }
};

TierExperts::TierExperts() : impl_(std::make_unique<Impl>()) {}
TierExperts::~TierExperts() = default;

std::unique_ptr<TierExperts> TierExperts::make(core::ExpertTier& tier, const Spec& spec, float* rows, int stage_cap, std::string& err) {
    // a window's pairs within the hand-off's, a layer's id within the ring word, a row's activation within kNativeActBytes
    if (spec.n_layers <= 0 || spec.n_layers > 0xff + 1 || spec.k <= 0 || kernels::kTierRows * spec.k > kernels::kTierPairs ||
        spec.width <= 0 || spec.width > 4096) {
        err = "dense: the experts off the card do not fit this geometry";
        return nullptr;
    }
    std::unique_ptr<TierExperts> out(new TierExperts());
    Impl& p = *out->impl_;
    p.tier = &tier;
    p.sp = spec;
    p.layouts.assign((size_t) spec.n_layers, kernels::native_expert_layout(kTypeNvfp4, kTypeNvfp4, spec.width, spec.ff));
    for (size_t l = 0; l < spec.limit.size() && l < p.layouts.size(); ++l)
        if (spec.limit[l] > 0.0f) {
            p.layouts[l].swiglu_limit = spec.limit[l];
            p.layouts[l].swiglu_after = true;
        }
    const size_t tab_n = (size_t) spec.n_layers * spec.n_expert;
    p.where.assign(tab_n, kMain);
    p.src.assign(tab_n, nullptr);
    p.peer_dev.assign((size_t) spec.n_layers, -1);
    p.jobs.resize((size_t) kernels::kTierPairs);
    p.job_of.assign((size_t) spec.n_expert, -1);
    p.kind.assign((size_t) kernels::kTierPairs, 0);
    p.stage_cap = stage_cap;
    p.acts = (uint8_t*) platform::alloc_aligned((size_t) kernels::kTierRows * cpu::kNativeActBytes, 64);
    const unsigned mapped = cudaHostAllocMapped | cudaHostAllocPortable;
    const size_t tab_b = tab_n * sizeof(unsigned long long), log_b = (size_t) spec.n_layers * kernels::kTierPairs * sizeof(int32_t);
    if (!p.acts || cudaMalloc(&p.d_tab, tab_b) != cudaSuccess || cudaMalloc(&p.d_ptab, tab_b) != cudaSuccess ||
        cudaHostAlloc((void**) &p.h_tab, tab_b, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &p.h_ptab, tab_b, cudaHostAllocDefault) != cudaSuccess || cudaMalloc(&p.d_log, log_b) != cudaSuccess ||
        cudaHostAlloc((void**) &p.h_log, log_b, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &p.bell, sizeof(kernels::TierBell), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.bell_dev, p.bell, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &p.x_m, (size_t) kernels::kTierRows * spec.width * sizeof(float), mapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.x_dev, p.x_m, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &p.ids_m, (size_t) kernels::kTierPairs * sizeof(int32_t), mapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.ids_dev, p.ids_m, 0) != cudaSuccess || !(p.out_m = rows) ||
        cudaHostGetDevicePointer((void**) &p.out_dev, p.out_m, 0) != cudaSuccess || cudaMalloc(&p.seq, sizeof(uint32_t)) != cudaSuccess ||
        cudaMemset(p.seq, 0, sizeof(uint32_t)) != cudaSuccess ||
        (stage_cap > 0 && cudaMalloc(&p.stage, (size_t) 2 * stage_cap * spec.blob) != cudaSuccess) ||
        cudaStreamCreateWithFlags(&p.copy, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&p.join, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&p.prompt_ev, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "dense: cannot set up the experts' tables, staging and hand-off";
        return nullptr;
    }
    for (auto* v : {&p.done_ev, &p.staged_ev, &p.join_ev}) {
        v->assign((size_t) spec.n_layers, nullptr);
        for (cudaEvent_t& e : *v)
            if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
                err = "dense: cannot create the experts' events";
                return nullptr;
            }
    }
    p.used_ev.assign(2, nullptr);
    for (cudaEvent_t& e : p.used_ev)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "dense: cannot create the experts' events";
            return nullptr;
        }
    std::memset(p.h_tab, 0, tab_b);
    std::memset(p.h_ptab, 0, tab_b);
    *p.bell = kernels::TierBell{};
    tier.settle();
    if (!p.place(nullptr, err) || cudaDeviceSynchronize() != cudaSuccess) {
        if (err.empty()) err = "dense: cannot write the expert tables";
        return nullptr;
    }
    p.off = std::any_of(p.where.begin(), p.where.end(), [](uint8_t w) { return w != kMain; });
    // one second card holding experts: it computes its share of a staged chunk (the tables placed again without them)
    int peer = -1;
    bool one_peer = true;
    for (int d : p.peer_dev)
        if (d >= 0) {
            one_peer = one_peer && (peer < 0 || peer == d);
            peer = d;
        }
    if (peer >= 0 && one_peer) {
        p.pp = std::make_unique<PeerPrompt>();
        std::string pe;
        if (!p.pp->open(spec.device, peer, PeerPrompt::Dims{spec.n_layers, spec.n_expert, spec.k, spec.width, spec.ff, spec.limit}, pe)) {
            basalt::log::info("basalt dense", "%s: prompt chunks stage the second card's experts", pe.c_str());
            p.pp.reset();
        } else {
            p.tables = false;
            if (!p.place(nullptr, err) || cudaDeviceSynchronize() != cudaSuccess) {
                if (err.empty()) err = "dense: cannot write the expert tables";
                return nullptr;
            }
        }
    }
    if (p.off && stage_cap <= 0) {
        err = "dense: experts off the card without a prompt staging buffer";
        return nullptr;
    }
    if (p.off) {
        p.server = std::thread([&p] { p.serve(); });
        int peers = 0;
        for (int d : p.peer_dev) peers += d >= 0;
        basalt::log::info("basalt dense", "experts: the card's from its tables, the others through the doorbell (%d pool workers%s); "
                          "prompts stage up to %d a layer", tier.pool()->workers(), peers ? ", a second card" : "", stage_cap);
    }
    return out;
}

bool TierExperts::off_card() const { return impl_->off; }
core::ExpertTier& TierExperts::tier() const { return *impl_->tier; }
const unsigned long long* TierExperts::tab(int tl) const { return impl_->d_tab + (size_t) tl * impl_->sp.n_expert; }
const unsigned long long* TierExperts::prompt_tab(int tl) const { return impl_->d_ptab + (size_t) tl * impl_->sp.n_expert; }

bool TierExperts::begin_window(cudaStream_t stream, std::string& err) {
    Impl& p = *impl_;
    if (!p.off) return true;
    if (failed(err)) return false;
    p.wake();
    if (p.prompt_open) return true;   // the window's choices wait in the log for the first window after the chunk
    return p.learn(stream, err);
}

void TierExperts::ring(int tl, int rows, const float* x, const int32_t* ids, cudaStream_t stream, bool log) {
    Impl& p = *impl_;
    kernels::tier_ring(ids, rows, p.sp.k, tab(tl), x, p.sp.width, tl, p.x_dev, p.ids_dev, p.bell_dev, p.seq, stream);
    if (!log) return;
    if (const cudaError_t ce = cudaMemcpyAsync(p.d_log + (size_t) tl * kernels::kTierPairs, ids, (size_t) rows * p.sp.k * sizeof(int32_t),
                                               cudaMemcpyDeviceToDevice, stream);
        ce != cudaSuccess)
        p.fail(std::string("choice log copy: ") + cudaGetErrorString(ce));
}

void TierExperts::merge(int tl, int rows, const int32_t* ids, float* out, cudaStream_t stream) {
    Impl& p = *impl_;
    kernels::tier_merge(ids, rows, p.sp.k, tab(tl), p.out_dev, out, p.sp.width, p.bell_dev, p.seq, stream);
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cs);   // a captured window records the event as its own node
    if (const cudaError_t ce = cudaEventRecordWithFlags(p.done_ev[(size_t) tl], stream,
                                                        cs == cudaStreamCaptureStatusActive ? cudaEventRecordExternal : cudaEventRecordDefault);
        ce != cudaSuccess)
        p.fail(std::string("merge event: ") + cudaGetErrorString(ce));
}

void TierExperts::issue_copies() {
    Impl& p = *impl_;
    if (!p.off) return;
    for (int l = 0; l < p.sp.n_layers; ++l) {
        cudaStreamWaitEvent(p.join, p.done_ev[(size_t) l], 0);
        if (p.prompt_seen) cudaStreamWaitEvent(p.join, p.prompt_ev, 0);   // no slot or RAM place moves under a prompt's reads
        cudaEventRecord(p.join_ev[(size_t) l], p.join);
        p.tier->issue_after(l, p.join_ev[(size_t) l]);
    }
}

void TierExperts::end_window(int rows, cudaStream_t stream) {
    Impl& p = *impl_;
    if (!p.off) return;
    p.log_rows = rows;
    if (const cudaError_t ce = cudaMemcpyAsync(p.h_log, p.d_log, (size_t) p.sp.n_layers * kernels::kTierPairs * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, stream);
        ce != cudaSuccess)
        p.fail(std::string("choice log read-back: ") + cudaGetErrorString(ce));
}

int TierExperts::handoff_rows() { return 512; }

bool TierExperts::prompt_handoff() const { return impl_->off && impl_->handoff; }

bool TierExperts::prompt_peer(int tl) const {
    const Impl& p = *impl_;
    return p.pp && p.off && !p.handoff && p.peer_dev[(size_t) tl] >= 0;
}

void TierExperts::prompt_split(int tl, int rows, const int32_t* ids, const void* a4x, size_t a4x_bytes, const float* gsx,
                               int32_t* bounds, int32_t* tok, int32_t* dst, cudaStream_t stream) {
    Impl& p = *impl_;
    if (std::string e; !p.pp->split(tl, rows, ids, a4x, a4x_bytes, gsx, bounds, tok, dst, stream, e)) p.fail(e);
}

void TierExperts::prompt_join(int tl, uint16_t* y, cudaStream_t stream) {
    (void) tl;
    impl_->pp->join(y, stream);
}

uint64_t TierExperts::peer_prompt_bytes(const Spec& spec) {
    return PeerPrompt::peer_bytes(PeerPrompt::Dims{spec.n_layers, spec.n_expert, spec.k, spec.width, spec.ff, spec.limit});
}

bool TierExperts::prompt_begin(cudaStream_t stream, int rows, std::string& err) {
    Impl& p = *impl_;
    if (!p.off) return true;
    if (failed(err)) return false;
    p.handoff = rows <= handoff_rows();
    if (p.handoff) p.wake();   // the host's thread spins for the chunk's rings
    // the copies under way land and the tables follow; a window's choices still pending wait for the first window after
    // the chunk (their promotions would queue copies a later window could issue under the chunk's layers)
    p.tier->settle();
    if (!p.place(stream, err)) return false;
    p.prompt_open = true;
    if (p.handoff) return true;   // nothing staged: the layers read the slots and ring for the rest
    cudaEvent_t ev = p.prompt_ev;
    cudaEventRecord(ev, stream);   // the staging starts behind whatever the stream ran before this chunk
    cudaStreamWaitEvent(p.copy, ev, 0);
    p.stage_layer(0);
    p.stage_layer(1);
    return !failed(err);
}

void TierExperts::prompt_end() {
    impl_->prompt_open = false;
    impl_->handoff = false;
}

void TierExperts::prompt_layer(int tl, cudaStream_t stream) {
    Impl& p = *impl_;
    if (!p.off || p.handoff) return;
    cudaStreamWaitEvent(stream, p.staged_ev[(size_t) tl], 0);
}

void TierExperts::prompt_layer_done(int tl, cudaStream_t stream) {
    Impl& p = *impl_;
    if (!p.off) return;
    cudaEventRecord(p.prompt_ev, stream);   // the chunk's reads of the slots end here: no promotion's copy lands before
    p.prompt_seen = true;
    if (p.handoff) return;
    cudaEventRecord(p.used_ev[(size_t) (tl & 1)], stream);
    p.stage_layer(tl + 2);
}

bool TierExperts::failed(std::string& err) const {
    std::lock_guard<std::mutex> lk(impl_->err_mu);
    if (impl_->error.empty()) return false;
    err = "dense: experts off the card: " + impl_->error;
    return true;
}

}  // namespace basalt::dense
