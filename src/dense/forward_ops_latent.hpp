// src/dense/forward_ops_latent.hpp - the dense stack's Kimi delta attention and latent attention layers (Mixer::Kda and
// Mixer::Mla) in decode windows and prompt chunks, on the shared KDA and latent attention kernels.
#pragma once

#include "forward_ops.hpp"

#include "basalt/kernels/mla_latent.hpp"

namespace basalt::dense {
namespace forward_detail {

// ---- decode windows

// A KDA layer's window (Mixer::Kda): q|k|v, the decay and the gate in one product; the raw betas from the bf16 rows; the
// fronts (conv from the slot's 3 past rows, the l2 norms, the bounded decay, sigmoid beta) kept for the commit; the delta
// rule over the window's rows from the committed state, which it leaves alone (a one-row window writes the state and conv
// history after its row into the other buffer, gdn_alt, as GDN's does); the sigmoid-gated norm; the output product.
// A KDA slot: the state [h_v][S][S] (value-major rows, kernels/kda.hpp), then the conv history [3][C] (q|k|v, oldest first).
static inline void win_kda(Model& m, SessionState& st, const Layer& L, int gi, int T, cudaStream_t s) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const int H = g.n_embd, C = g.conv_channels(), VD = g.value_width(), HV = g.gdn_v_heads, S = g.gdn_state;
    const size_t hist_at = (size_t) HV * S * S;
    float* state = st.gdn + (size_t) gi * st.gdn_floats;
    float* ext = b.rec_qkv + (size_t) gi * (m.rows + 3) * C;   // the conv's 3 past rows, then the window's raw q|k|v
    float* fr = b.rec_h + (size_t) gi * m.rows * kda_front_floats(g);
    const void* xq = wnorm(m, b.x, L.attn_norm, b.xn, L.qkv.type, H, T, g.eps, s);
    cudaMemcpyAsync(ext, state + hist_at, (size_t) 3 * C * sizeof(float), cudaMemcpyDeviceToDevice, s);
    prod_group(m, b.xn, xq, L.qkv.type, {{&L.qkv, ext + (size_t) 3 * C}, {&L.f, b.kf}, {&L.z, b.z}}, T, s);
    kernels::bf16_rows_dot(b.xn, L.w_ab, b.kb, T, HV, H, s);
    kernels::kda_front_rows(ext, L.conv, b.kf, L.dt, L.ssm_a, b.kb, fr, T, HV, S, s);
    float* alt = T == 1 && st.gdn_alt ? st.gdn_alt + (size_t) gi * st.gdn_floats : nullptr;
    kernels::kda_scan(alt, fr, b.y, T, HV, S, S, s, nullptr, state);
    if (alt) cudaMemcpyAsync(alt + hist_at, ext + C, (size_t) 3 * C * sizeof(float), cudaMemcpyDeviceToDevice, s);
    kernels::kda_norm(b.y, b.z, L.gamma, b.y, T * HV, S, g.eps, s);
    prod_add(m, L.out, wact(m, b.y, L.out.type, VD, T, s), b.x, T, s);
}

// An MLA window's down projections from the normed rows (xn, xq): the query's latent and the key's in one product, or with no
// query rank the latent's and the whole query's (q_b, into qb) side by side
static inline void mla_down(Model& m, const Layer& L, const float* xn, const void* xq, int T, cudaStream_t s) {
    MlaScratch& a = m.ws.mla;
    if (m.g.mla_q_rank > 0) prod(m, L.mla.qkv_a, xq, a.down, T, s);
    else prod_group(m, xn, xq, L.mla.qkv_a.type, {{&L.mla.qkv_a, a.down}, {&L.mla.q_b, a.qb}}, T, s);
}

// An MLA layer's window (Mixer::Mla): the query's and the latent's down projections in one product, the head gates' logits
// from the normed rows, the rows' cells (the latent normed, the key's rope dims turned) at the window's cells, q_b, the
// absorbed query heads, the attention over each row's cells up to its own, the heads' values gated, the output product.
// `cells`: the layer's FP16 latent cells (kernels/mla_latent.hpp), `cs` bytes from one to the next (0: end to end).
static inline void win_mla(Model& m, const Layer& L, uint16_t* cells, int64_t cs, int T, cudaStream_t s) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    MlaScratch& a = b.mla;
    const int H = g.n_embd, qr = g.mla_q_rank, nh = g.n_head;
    const float scale = 1.0f / std::sqrt((float) (g.mla_nope + g.mla_rope));
    const void* xq = wnorm(m, b.x, L.attn_norm, b.xn, L.mla.qkv_a.type, H, T, g.eps, s);
    mla_down(m, L, b.xn, xq, T, s);
    kernels::bf16_rows_dot(b.xn, L.mla.gate, a.gate, T, nh, H, s);
    kernels::mla::prep(a.down, qr + g.mla_row(), T, qr, L.mla.q_a_norm, L.mla.kv_a_norm, g.eps, b.pos, b.pos0, g.mla_theta, a.qa,
                       cells, s, cs, {}, g.mla_mrope_hw);
    if (qr > 0) prod(m, L.mla.q_b, wact(m, a.qa, L.mla.q_b.type, qr, T, s), a.qb, T, s);
    kernels::mla::query(a.qb, L.mla.k_b.w, b.pos, g.mla_theta, T, nh, g.mla_nope, a.qcur, s, g.mla_mrope_hw);
    kernels::mla::attend(a.qcur, cells, b.pos0, T, nh, (int) m.o.max_context, scale, a.work, a.olat, s, cs);
    kernels::mla::heads_out(a.olat, L.mla.v_b.w, a.gate, T, nh, g.mla_v, a.out, s);
    prod_add(m, L.o, wact(m, a.out, L.o.type, (int64_t) nh * g.mla_v, T, s), b.x, T, s);
}

/// A KDA window's commit of its first n rows into the slot: the delta rule replayed in place from the fronts the window
/// kept, the conv history moved on its q|k|v rows 0 .. n-1: a lone window's rows in the window scratch, a batch
/// window's segment in the session's own store (st.rec_own), which windows of other sessions leave alone.
static inline void commit_kda(Model& m, SessionState& st, int n, cudaStream_t s) {
    const Geometry& g = m.g;
    const WindowScratch& b = m.ws;
    const int C = g.conv_channels(), HV = g.gdn_v_heads, S = g.gdn_state;
    const size_t ff = kda_front_floats(g);
    for (int gi = 0; gi < m.n_gdn; ++gi) {
        float* state = st.gdn + (size_t) gi * st.gdn_floats;
        const float* own = st.rec_own ? st.kda_pend + (size_t) gi * kWindow * kda_pend_floats(g) : nullptr;
        const float* fronts = own ? own : b.rec_h + (size_t) gi * m.rows * ff;
        const float* rows = own ? own + (size_t) kWindow * ff : b.rec_qkv + ((size_t) gi * (m.rows + 3) + 3) * C;
        kernels::kda_scan(state, fronts, nullptr, n, HV, S, S, s);
        kernels::kda_hist_shift(state + (size_t) HV * S * S, rows, n, C, s);
    }
}

// ---- batch windows

// A KDA layer's batch window: win_kda over several sessions' rows. The products take every row at once; the fronts and
// the delta rule read each segment's history and state from the device table (b.btab->first), so the captured graph
// serves any sessions. A one-row segment's state and history are written in place (SessionState::state_written); a
// longer segment's stay as they were for its commit, and its fronts and raw rows go to its session's own store
// (kda_pend, through b.btab->sdst), so a window the session sits out leaves them alone. A segment with a draft tree
// (SegRow::tree_parent) runs each node on its own path's history and state (b.kda_snap holds the branches' states).
static inline void batch_kda(Model& m, const Layer& L, int gi, size_t gdn_floats, int S, int rows, int max_n, cudaStream_t s) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const int H = g.n_embd, C = g.conv_channels(), VD = g.value_width(), HV = g.gdn_v_heads, SD = g.gdn_state;
    float* x = b.rec_qkv + ((size_t) gi * (m.rows + 3) + 3) * C;   // the rows' raw q|k|v, where a lone window's are
    float* fr = b.rec_h + (size_t) gi * m.rows * kda_front_floats(g);
    const void* xq = wnorm(m, b.x, L.attn_norm, b.xn, L.qkv.type, H, rows, g.eps, s);
    prod_group(m, b.xn, xq, L.qkv.type, {{&L.qkv, x}, {&L.f, b.kf}, {&L.z, b.z}}, rows, s);
    kernels::bf16_rows_dot(b.xn, L.w_ab, b.kb, rows, HV, H, s);
    kernels::kda_front_segs(x, b.btab->first, S, (size_t) gi * gdn_floats + (size_t) HV * SD * SD, L.conv, b.kf, L.dt, L.ssm_a,
                            b.kb, fr, rows, HV, SD, s);
    kernels::kda_scan_segs(b.btab->first, S, (size_t) gi * gdn_floats, fr, b.y, HV, SD, SD, s, b.kda_snap);
    if (max_n > 1)   // (a window of one-row segments keeps nothing; the graph's key holds the segments' most rows)
        kernels::kda_keep_segs(b.btab->first, b.btab->sdst, S, (size_t) gi * kWindow * kda_pend_floats(g), fr, x, HV, SD, s);
    kernels::kda_norm(b.y, b.z, L.gamma, b.y, rows * HV, SD, g.eps, s);
    prod_add(m, L.out, wact(m, b.y, L.out.type, VD, rows, s), b.x, rows, s);
}

/// The cells a batch window's latent attention sizes its launches for: the segments' last rows' cells, up to a power of
/// two (the graph's key holds it), or the context where that many cells' scratch would pass the context's.
static inline int batch_mla_cells(const Model& m, const BatchSeg* segs, int S) {
    int64_t last = 0;
    for (int k = 0; k < S; ++k) last = std::max<int64_t>(last, segs[k].pos + segs[k].T);
    int64_t cells = 4096;
    while (cells < last) cells *= 2;
    const int max_cells = (int) m.o.max_context, nh = m.g.n_head;
    if (cells >= max_cells || kernels::mla::attend_scratch_floats(nh, (int) cells) > kernels::mla::attend_scratch_floats(nh, max_cells))
        return max_cells;
    return (int) cells;
}

// An MLA layer's batch window: win_mla over several sessions' rows, each row's cell and the cells it attends its own
// session's (the segments' bounds, first cells and cache addresses from the device tables); a draft tree's rows attend
// their ancestors' cells of the window alone (the table's masks).
static inline void batch_mla(Model& m, const Layer& L, int ai, int64_t cs, int S, int rows, int cells, cudaStream_t s) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    MlaScratch& a = b.mla;
    const int H = g.n_embd, qr = g.mla_q_rank, nh = g.n_head;
    const float scale = 1.0f / std::sqrt((float) (g.mla_nope + g.mla_rope));
    const kernels::mla::Segs sg{b.btab->ameta.row0, b.btab->ameta.pos0, b.attn_kv + ai,
                                (int64_t) ((size_t) m.n_attn * sizeof(kernels::AttnSegKv)), S, b.btab->ameta.tree_mask};
    const void* xq = wnorm(m, b.x, L.attn_norm, b.xn, L.mla.qkv_a.type, H, rows, g.eps, s);
    mla_down(m, L, b.xn, xq, rows, s);
    kernels::bf16_rows_dot(b.xn, L.mla.gate, a.gate, rows, nh, H, s);
    kernels::mla::prep(a.down, qr + g.mla_row(), rows, qr, L.mla.q_a_norm, L.mla.kv_a_norm, g.eps, b.pos, b.pos0, g.mla_theta, a.qa,
                       nullptr, s, cs, sg, g.mla_mrope_hw);
    if (qr > 0) prod(m, L.mla.q_b, wact(m, a.qa, L.mla.q_b.type, qr, rows, s), a.qb, rows, s);
    kernels::mla::query(a.qb, L.mla.k_b.w, b.pos, g.mla_theta, rows, nh, g.mla_nope, a.qcur, s, g.mla_mrope_hw);
    kernels::mla::attend(a.qcur, nullptr, b.pos0, rows, nh, cells, scale, a.work, a.olat, s, cs, sg);
    kernels::mla::heads_out(a.olat, L.mla.v_b.w, a.gate, rows, nh, g.mla_v, a.out, s);
    prod_add(m, L.o, wact(m, a.out, L.o.type, (int64_t) nh * g.mla_v, rows, s), b.x, rows, s);
}

// ---- prompt chunks

// A KDA layer's prompt chunk: as its window, the delta rule run in place over the chunk's rows and the conv history moved
// to the chunk's last 3 rows.
static inline void chunk_kda(Model& m, SessionState& st, const Layer& L, int gi, int T, cudaStream_t s) {
    const Geometry& g = m.g;
    ChunkScratch& b = m.cs;
    const int H = g.n_embd, C = g.conv_channels(), VD = g.value_width(), HV = g.gdn_v_heads, S = g.gdn_state;
    float* state = st.gdn + (size_t) gi * st.gdn_floats;
    float* hist = state + (size_t) HV * S * S;
    kernels::rms_norm_rows(residual(b), L.attn_norm, b.xn, T, H, g.eps, s);
    cudaMemcpyAsync(b.kext, hist, (size_t) 3 * C * sizeof(float), cudaMemcpyDeviceToDevice, s);
    chunk_act(m, b.xn, L.qkv.type, H, T, s);
    gemm(m, L.qkv, b.kext + (size_t) 3 * C, T, s);
    if (L.f.type != L.qkv.type) chunk_act(m, b.xn, L.f.type, H, T, s);
    gemm(m, L.f, b.kf, T, s);
    if (L.z.type != L.f.type) chunk_act(m, b.xn, L.z.type, H, T, s);
    gemm(m, L.z, b.z, T, s);
    kernels::bf16_rows_dot(b.xn, L.w_ab, b.kb, T, HV, H, s);
    kernels::kda_front_rows(b.kext, L.conv, b.kf, L.dt, L.ssm_a, b.kb, b.kfr, T, HV, S, s);
    kernels::kda_scan(state, b.kfr, b.y, T, HV, S, S, s);
    cudaMemcpyAsync(hist, b.kext + (size_t) T * C, (size_t) 3 * C * sizeof(float), cudaMemcpyDeviceToDevice, s);
    kernels::kda_norm(b.y, b.z, L.gamma, b.y, T * HV, S, g.eps, s);
    chunk_residual(m, L.out, b.y, VD, T, s);
}

// A prompt chunk's product per head, the heads one launch's groups: y[t][h] (ld_y floats a row) = w[h] ([rows][cols]) .
// x[t][h][0 .. cols) (ld_x floats a row)
static inline void heads_product(Model& m, const Linear& l, const float* x, int64_t ld_x, int64_t cols, int64_t rows, float* y,
                                 int64_t ld_y, int T, cudaStream_t s) {
    const MlaScratch& a = m.cs.mla;
    const int64_t n = (int64_t) T * m.g.n_head;
    prefill::mmq::quantize(x, a.ids, a.xq, l.type, cols, ld_x, n, s);
    prefill::mmq::Product p;
    p.w = l.w;
    p.type = l.type;
    p.w_rows = rows;
    p.w_cols = cols;
    p.expert_bytes = prefill::mmq::matrix_bytes(l.type, rows, cols);
    p.n = m.g.n_head;
    p.xq = a.xq;
    p.bounds = a.bounds;
    p.ids = a.ids;
    p.total_rows = n;
    p.max_rows = T;
    p.dst = y;
    p.ld_dst = ld_y;
    m.mmq_chunk->run(p, s);
}

// An MLA layer's prompt chunk, as its window (its per-head products one launch each); `cells_only`: the chunk's cells alone
// (a last layer nothing reads). The rope turns by b.pos, the cells are counted from b.cell0 (an image's rows move the
// positions away from the cells).
static inline void chunk_mla(Model& m, const Layer& L, uint16_t* cells, int64_t cs, int T, cudaStream_t s, bool cells_only = false) {
    const Geometry& g = m.g;
    ChunkScratch& b = m.cs;
    MlaScratch& a = b.mla;
    const int H = g.n_embd, qr = g.mla_q_rank, nh = g.n_head;
    const float scale = 1.0f / std::sqrt((float) (g.mla_nope + g.mla_rope));
    kernels::rms_norm_rows(residual(b), L.attn_norm, b.xn, T, H, g.eps, s);
    chunk_act(m, b.xn, L.mla.qkv_a.type, H, T, s);
    gemm(m, L.mla.qkv_a, a.down, T, s);
    kernels::mla::prep(a.down, qr + g.mla_row(), T, qr, L.mla.q_a_norm, L.mla.kv_a_norm, g.eps, b.pos, b.cell0, g.mla_theta, a.qa,
                       cells, s, cs, {}, g.mla_mrope_hw);
    if (cells_only) return;
    kernels::bf16_rows_dot(b.xn, L.mla.gate, a.gate, T, nh, H, s);
    if (qr > 0) {
        chunk_act(m, a.qa, L.mla.q_b.type, qr, T, s);
    } else if (L.mla.q_b.type != L.mla.qkv_a.type) {   // no query rank: the whole query from the normed rows
        chunk_act(m, b.xn, L.mla.q_b.type, H, T, s);
    }
    gemm(m, L.mla.q_b, a.qb, T, s);
    prefill::mmq::head_major(a.ids, a.bounds, nh, T, s);
    heads_product(m, L.mla.k_b, a.qb, g.mla_nope + g.mla_rope, g.mla_nope, kernels::mla::kLatent, a.qcur, kernels::mla::kRow, T, s);
    kernels::mla::query(a.qb, nullptr, b.pos, g.mla_theta, T, nh, g.mla_nope, a.qcur, s, g.mla_mrope_hw);
    kernels::mla::attend(a.qcur, cells, b.cell0, T, nh, (int) m.o.max_context, scale, a.work, a.olat, s, cs);
    heads_product(m, L.mla.v_b, a.olat, kernels::mla::kLatent, kernels::mla::kLatent, g.mla_v, a.out, g.mla_v, T, s);
    kernels::mla::heads_out(a.olat, nullptr, a.gate, T, nh, g.mla_v, a.out, s);
    chunk_residual(m, L.o, a.out, (int64_t) nh * g.mla_v, T, s);
}

}  // namespace forward_detail
}  // namespace basalt::dense
