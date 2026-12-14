// src/dense/forward_ops_windowed.hpp - the dense stack's short convolutions and windowed attention (Mixer::ShortConv and
// Geometry::attn_windowed) in decode windows, prompt chunks and batch windows; the sandwich norms they end in (win_out,
// chunk_out) are forward_ops.hpp's.
#pragma once

#include "forward_ops.hpp"

namespace basalt::dense {
namespace forward_detail {

// ---- decode windows

// a short convolution's layer (Mixer::ShortConv): its history in st.conv (index ci), moved by the window's commit
static inline void win_conv(Model& m, SessionState& st, const Layer& L, int ci, int T, cudaStream_t s) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const int H = g.n_embd;
    const void* xq = wnorm(m, b.x, L.attn_norm, b.xn, L.qkv.type, H, T, g.eps, s);
    prod(m, L.qkv, xq, b.cv, T, s);
    // the history moves at the commit: the window's inputs wait in the session's conv_pend
    kernels::short_conv(b.cv, T, H, g.conv_taps, L.conv, st.conv + (size_t) ci * st.conv_floats, b.cvo, s,
                        st.conv_pend + (size_t) ci * kWindow * H);
    win_out(m, L.out, wact(m, b.cvo, L.out.type, H, T, s), L.post_mixer_norm, T, s);
}

// one segment of windowed attention: rows at positions pos0 + t (t < T), each attending causally back over its window
// (the whole context for 0); `pos_dev` the position read from the device in a captured window
static inline kernels::GqaWindowSeg window_seg(const Model& m, int il, uint16_t* kc, uint16_t* vc, kernels::KvInt8 q8,
                                               int64_t pos0, int T, const int32_t* pos_dev) {
    kernels::GqaWindowSeg sg;
    const int w = m.g.window_of(il);
    sg.k_cache = kc;
    sg.v_cache = vc;
    sg.pos0 = pos0;
    sg.T = T;
    sg.hi = pos0 + T;
    sg.window = w > 0 ? w : m.o.max_context;
    sg.cap = m.o.max_context;
    sg.causal = true;
    sg.q8 = q8;
    sg.pos_dev = pos_dev;
    return sg;
}

// attention on the windowed kernels (Geometry::attn_windowed): any head width they take, a layer's sliding window
static inline void win_attn_windowed(Model& m, const Layer& L, int il, uint16_t* kc, uint16_t* vc, int T, int64_t pos,
                                     cudaStream_t s, kernels::KvInt8 q8) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const int H = g.n_embd, hd = g.head_dim;
    const bool all_wg = on_wg(L.q.type) && L.k.type == L.q.type && L.v.type == L.q.type;
    const void* xq = wnorm(m, b.x, L.attn_norm, all_wg ? nullptr : b.xn, L.q.type, H, T, g.eps, s);
    prod_group(m, all_wg ? nullptr : b.xn, xq, L.q.type, {{&L.q, b.qfull}, {&L.k, b.k}, {&L.v, b.v}}, T, s);
    kernels::attn_qk_prepare(b.qfull, b.k, b.v, L.q_norm, L.k_norm, g.eps, g.window_of(il) > 0 ? g.rope_window : g.rope, b.pos,
                             T, g.n_head, g.n_kv, b.qo, kc, vc, pos, s, hd, g.gated_attention, 0, b.pos0, q8);
    const kernels::GqaWindowSeg sg = window_seg(m, il, kc, vc, q8, pos, T, b.pos0);
    kernels::gqa_window_attn_segs(b.qo, g.n_head, g.n_kv, hd, &sg, 1, b.attn, m.o.max_context, b.ao, s);
    if (g.gated_attention) kernels::attn_gate(b.ao, b.qfull, b.ag, T, g.n_head, s, hd);
    win_out(m, L.o, wact(m, g.gated_attention ? b.ag : b.ao, L.o.type, (int64_t) g.n_head * hd, T, s), L.post_mixer_norm, T, s);
}

// The routed-expert FFN's second half for T rows whose normed FP32 rows are xn and whose shared expert's output is `shared`

// ---- prompt chunks

static inline void chunk_conv(Model& m, SessionState& st, const Layer& L, int ci, int T, cudaStream_t s) {
    const Geometry& g = m.g;
    ChunkScratch& b = m.cs;
    const int H = g.n_embd;
    kernels::rms_norm_rows(residual(b), L.attn_norm, b.xn, T, H, g.eps, s);
    chunk_act(m, b.xn, L.qkv.type, H, T, s);
    gemm(m, L.qkv, b.cv, T, s);
    if (const float* sc = post_scale(L.qkv)) kernels::scale_values(b.cv, sc, (int64_t) T * L.qkv.rows, s);
    kernels::short_conv(b.cv, T, H, g.conv_taps, L.conv, st.conv + (size_t) ci * st.conv_floats, b.cvo, s);
    chunk_out(m, L.out, b.cvo, H, L.post_mixer_norm, T, s);
}

static inline void chunk_attn_windowed(Model& m, const Layer& L, int il, uint16_t* kc, uint16_t* vc, int T, int64_t pos,
                                       cudaStream_t s, kernels::KvInt8 q8) {
    const Geometry& g = m.g;
    ChunkScratch& b = m.cs;
    const int H = g.n_embd, hd = g.head_dim, AQ = g.n_head * hd;
    kernels::rms_norm_rows(residual(b), L.attn_norm, b.xn, T, H, g.eps, s);
    chunk_act(m, b.xn, L.q.type, H, T, s);
    gemm(m, L.q, b.qfull, T, s);
    if (L.k.type != L.q.type) chunk_act(m, b.xn, L.k.type, H, T, s);
    gemm(m, L.k, b.k, T, s);
    if (L.v.type != L.k.type) chunk_act(m, b.xn, L.v.type, H, T, s);
    gemm(m, L.v, b.v, T, s);
    for (const Linear* l : {&L.q, &L.k, &L.v})
        if (const float* sc = post_scale(*l))
            kernels::scale_values(l == &L.q ? b.qfull : l == &L.k ? b.k : b.v, sc, (int64_t) T * l->rows, s);
    kernels::attn_qk_prepare(b.qfull, b.k, b.v, L.q_norm, L.k_norm, g.eps, g.window_of(il) > 0 ? g.rope_window : g.rope, b.pos,
                             T, g.n_head, g.n_kv, b.qo, kc, vc, pos, s, hd, g.gated_attention, 0, nullptr, q8);
    if (hd == 128) {   // the prompt kernel, the whole chunk in one launch (an int8 cache decoded tile by tile)
        const int w = g.window_of(il);
        kernels::gqa_prompt_attn_window(b.qo, kc, vc, g.n_head, g.n_kv, hd, pos, T, w > 0 ? w : m.o.max_context, q8, b.ao, s);
    } else {
        for (int r0 = 0; r0 < T; r0 += kernels::kGqaMaxWindow) {   // the window kernels take kGqaMaxWindow rows a call
            const int n = std::min(T - r0, kernels::kGqaMaxWindow);
            const kernels::GqaWindowSeg sg = window_seg(m, il, kc, vc, q8, pos + r0, n, nullptr);
            kernels::gqa_window_attn_segs(b.qo + (size_t) r0 * AQ, g.n_head, g.n_kv, hd, &sg, 1, b.wattn, m.o.max_context,
                                          b.ao + (size_t) r0 * AQ, s);
        }
    }
    if (g.gated_attention) kernels::attn_gate(b.ao, b.qfull, b.ag, T, g.n_head, s, hd);
    chunk_out(m, L.o, g.gated_attention ? b.ag : b.ao, AQ, L.post_mixer_norm, T, s);
}

// ---- batch windows

// A batch window's short convolution: the products over every row, each segment's rows run on with its own session's
// history. The histories are host pointers in the launch: a captured window of such a model is keyed by its sessions too
// (batch_graph_key).
static inline void batch_conv(Model& m, const Layer& L, int ci, const BatchSeg* segs, int S, int rows, cudaStream_t s) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const int H = g.n_embd;
    const void* xq = wnorm(m, b.x, L.attn_norm, b.xn, L.qkv.type, H, rows, g.eps, s);
    prod(m, L.qkv, xq, b.cv, rows, s);
    for (int k = 0, r0 = 0; k < S; r0 += segs[k].T, ++k) {
        SessionState& st = *segs[k].st;
        kernels::short_conv(b.cv + (size_t) r0 * 3 * H, segs[k].T, H, g.conv_taps, L.conv, st.conv + (size_t) ci * st.conv_floats,
                            b.cvo + (size_t) r0 * H, s, st.conv_pend + (size_t) ci * kWindow * H);
    }
    win_out(m, L.out, wact(m, b.cvo, L.out.type, H, rows, s), L.post_mixer_norm, rows, s);
}

// A batch window's attention on the windowed kernels (Geometry::attn_windowed): the products over every row, each
// segment's q and k prepared into its session's cells at the position the batch table holds, then every segment's
// attention in one launch. Cache addresses are host pointers in the launch, as batch_conv's histories.
static inline void batch_attn_windowed(Model& m, const Layer& L, int il, int ai, const BatchSeg* segs, int S, int rows,
                                       cudaStream_t s) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const int H = g.n_embd, hd = g.head_dim;
    const bool all_wg = on_wg(L.q.type) && L.k.type == L.q.type && L.v.type == L.q.type;
    const void* xq = wnorm(m, b.x, L.attn_norm, all_wg ? nullptr : b.xn, L.q.type, H, rows, g.eps, s);
    prod_group(m, all_wg ? nullptr : b.xn, xq, L.q.type, {{&L.q, b.qfull}, {&L.k, b.k}, {&L.v, b.v}}, rows, s);
    const kernels::AttnBatchMeta* meta = batch_ameta(m);
    const kernels::RopeSpec& rope = g.window_of(il) > 0 ? g.rope_window : g.rope;
    // every segment's queries and cache cells in one launch (cells from the batch table's pos0), then every segment's attention
    kernels::GqaWindowSeg sg[kernels::kWindowSegsMax];
    kernels::PrepSegs ps;
    ps.n = S;
    for (int k = 0, r0 = 0; k < S; r0 += segs[k].T, ++k) {
        SessionState& st = *segs[k].st;
        uint16_t *kc = st.kc[(size_t) ai], *vc = st.vc[(size_t) ai];
        const kernels::KvInt8 q8 = st.kq[(size_t) ai];
        const int32_t* pos_dev = &meta->pos0[k];
        ps.row0[k] = r0;
        ps.row0[k + 1] = r0 + segs[k].T;
        ps.kc[k] = kc;
        ps.vc[k] = vc;
        ps.cell0[k] = pos_dev;
        ps.q8[k] = q8;
        sg[k] = window_seg(m, il, kc, vc, q8, segs[k].pos, segs[k].T, pos_dev);
    }
    kernels::attn_qk_prepare_segs(b.qfull, b.k, b.v, L.q_norm, L.k_norm, g.eps, rope, b.pos, g.n_head, g.n_kv, b.qo, ps, s, hd, g.gated_attention);
    kernels::gqa_window_attn_segs(b.qo, g.n_head, g.n_kv, hd, sg, S, b.attn, m.o.max_context, b.ao, s);
    if (g.gated_attention) kernels::attn_gate(b.ao, b.qfull, b.ag, rows, g.n_head, s, hd);
    win_out(m, L.o, wact(m, g.gated_attention ? b.ag : b.ao, L.o.type, (int64_t) g.n_head * hd, rows, s), L.post_mixer_norm, rows, s);
}

}  // namespace forward_detail
}  // namespace basalt::dense
