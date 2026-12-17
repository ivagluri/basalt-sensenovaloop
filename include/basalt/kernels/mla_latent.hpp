// include/basalt/kernels/mla_latent.hpp - multi-head latent attention, absorbed (the dense stack's Mixer::Mla): a cell is
// one FP16 row of the normed latent (kLatent values) and the key's rotated dims (kRope); a query head is its unrotated part
// carried into the latent by the head's key map (k_b) and its rotated part; the attention's value is the latent, carried
// out by the head's value map (v_b). Rotary pairs are (2i, 2i + 1), frequency theta^(-2i / kRope); no attention sinks.
//
//   prep      a row's q_a normed (its own rows), its latent normed and its key dims turned, into its cell
//   query     the rows' query heads: k_b . q_nope then q_rope turned, [T][heads][kLatent + kRope]
//   attend    each row over cells [0, its own] (causal): the latent output. Up to kWindowRows rows (a decode window) in
//             chunks of 64 cells merged in order; more rows (a prompt's chunk) on the tensor cores (mla_mma.cuh: the
//             query and the weights in fp16, so its rows differ from the window's in the last bits)
//   heads_out each head's latent output through v_b, times the sigmoid of its gate logit
//
// k_b and v_b are Q8_0 blocks (34 bytes a 32 values): k_b [heads][kLatent][nope], v_b [heads][v][kLatent].
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::mla {

constexpr int kLatent = 512;
constexpr int kRope = 64;
constexpr int kRow = kLatent + kRope;    ///< a cell's values
constexpr int kMaxCells = 262144;        ///< the cells attend takes (4,096 chunks of 64, what its merge of 1 head a block holds)
constexpr int kWindowRows = 8;           ///< the most rows a call runs in chunks (more: the tensor-core kernel)
/// The rows attend runs at once over `max_cells` cells: kWindowRows up to 8,192 cells, fewer past it (the scratch of a
/// launch stays that of 8 rows of 8,192 cells), 1 from 65,536 on.
constexpr int row_group(int max_cells) {
    const int n_ch = (max_cells + 63) / 64, g = kWindowRows * 128 / (n_ch > 0 ? n_ch : 1);
    return g > kWindowRows ? kWindowRows : g < 1 ? 1 : g;
}

/// A batch window's segments (device memory, read by the kernels): segment k is rows row0[k] .. row0[k + 1] - 1 of the
/// call, its first row's cell first[k] of its own cache, whose address is the pointer `k * caches_stride` bytes into
/// `caches`. n = 0: the call is one conversation's (row t is cell first[0] + t of `cache`).
struct Segs {
    const int32_t* row0 = nullptr;
    const int32_t* first = nullptr;
    const void* caches = nullptr;
    int64_t caches_stride = 0;
    int n = 0;
    /// per segment, a tree's masks or null (device memory): a segment's row p then attends the cells before its segment's
    /// first and, of the segment's own, cell j where bit j of tree[k][p] is set (its ancestors and itself), in that order
    /// as if they were the cells first .. first + depth: the row's bits are those of the chain from the root down to it
    const uint32_t* const* tree = nullptr;
};

/// x: [T] rows of ld floats, q_a (q_rank values) then the latent's raw kLatent + kRope. q_out [T][q_rank]: q_a normed by
/// q_norm. The latent normed by kv_norm and the rope dims turned at pos[3 t] go to cell `first[0] + t` of `cache` (FP16,
/// kRow values a cell). eps: the norms' epsilon. cell_bytes: the bytes from a cell of `cache` to its next (a multiple of 16;
/// 0: end to end, kRow * 2), as attend's.
void prep(const float* x, int ld, int T, int q_rank, const float* q_norm, const float* kv_norm, float eps, const int32_t* pos,
          const int32_t* first, float theta, float* q_out, uint16_t* cache, void* stream, int64_t cell_bytes = 0, Segs segs = {},
          int hw = 0);

/// q: [T][heads][nope + kRope] (q_b's rows). qcur [T][heads][kRow]: k_b[h] . q_nope, then q_rope turned at pos[3 t]; with
/// `hw` > 0 (an mRoPE map, prep's too) rope pair i < hw at pos[3 t + 1] (i even: H) or pos[3 t + 2] (i odd: W).
/// k_b null: the caller's own product left the first kLatent of each row (a prompt's chunk), the turned part alone here.
void query(const float* q, const void* k_b, const int32_t* pos, float theta, int T, int heads, int nope, float* qcur, void* stream,
           int hw = 0);

/// The scratch attend takes for calls of up to max_rows rows: floats.
size_t attend_scratch_floats(int heads, int max_cells, int max_rows = kWindowRows);

/// o_lat [T][heads][kLatent]: row t (cell first[0] + t) over cells 0 .. first[0] + t, softmax of scale * (qcur . cell).
/// max_cells: the session's cells (at most kMaxCells), which sizes the launch (chunks past a row's cell are empty and the
/// merge stops at the row's own chunk: a row's bits and its cost do not depend on max_cells).
/// heads: 8 or 16 (or a multiple of 16).
/// segs (a batch window): each row over its own segment's cells, in chunks whatever T is (a row's bits are those of its
/// conversation's own window); max_cells then need only cover the segments' rows, and `scratch` is
/// attend_scratch_floats of it.
void attend(const float* qcur, const uint16_t* cache, const int32_t* first, int T, int heads, int max_cells, float scale,
            float* scratch, float* o_lat, void* stream, int64_t cell_bytes = 0, Segs segs = {});

/// y [T][heads][v]: sigmoid(gate[t][h]) * (v_b[h] . o_lat[t][h]). v_b null: y holds the caller's products, gated in place.
void heads_out(const float* o_lat, const void* v_b, const float* gate, int T, int heads, int v, float* y, void* stream);

}  // namespace basalt::kernels::mla
