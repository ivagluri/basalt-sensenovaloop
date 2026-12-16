// include/basalt/kernels/kda_front.hpp - see kda_front.cu: the KDA per-token front, the work in front of the
// recurrence (kda.hpp) on the raw projections of one token.
//
// The model's KDA block projects q, k and v at 64 heads x 128 (8192 channels each, tensor names attn_q/k/v), runs a
// depthwise causal conv1d of width 4 over each stream (ssm_conv1d_q/k/v, weights [4, 1, 8192]) with SiLU, L2-normalizes
// q and k and scales q by 1/sqrt(128), and computes the gates: the per-channel decay
//
//   g_raw = kGateLowerBound * sigmoid(-(ssm_a[head] * (a + ssm_dt_bias)))   (a = ssm_f_b(ssm_f_a(x)), one f32
//   g     = exp(g_raw)                                                      per channel, dt bias per channel)
//
// (the reference's bounded smooth form when the model sets a KDA gate lower bound; ssm_a stores -exp(A_log), so the
// sigmoid sees exp(A_log) * (a + dt)). beta = sigmoid(ssm_beta(x)) per head (ssm_beta.weight, 64 rows). The out
// gate z (ssm_g_a/g_b) and the gated RMS norm belong behind the recurrence, not here.
#pragma once

#include <cuda_runtime.h>

#include "basalt/kernels/gdn_window.hpp"

namespace basalt::kernels {

/// One token's front for `n_heads` heads of `hc` channels each (the model: 64 heads x 128).
///   x      [3 * n_heads * hc] f32   this token's raw q projection; `x + s * x_stride` is stream s (q, k, v)
///   x_stride                     the gap between the streams. The projections arrive as one [T][hc*n_heads] slab
///                                  per stream, so it is the window's token count; a single token whose q|k|v sit
///                                  side by side passes n_heads * hc.
///   hist   [3][3 * n_heads * hc] f32  the conv's 3 past positions, oldest first; each row holds that position's
///                                  q|k|v contiguously, n_heads * hc channels per stream (the cache's layout)
///   conv   [3][4][n_heads * hc] f32  ssm_conv1d_q then _k then _v, tap-major within each stream
///   a      [n_heads * hc] f32       the decay projection (ssm_f path) for this token
///   dt     [n_heads * hc] f32       ssm_dt.bias
///   a_neg  [n_heads] f32            ssm_a = -exp(A_log), per head
///   b_raw  [n_heads] f32            the ssm_beta projection for this token
///   qn/kn  [n_heads * hc] f32       the conv'd, L2-normalized (q scaled) streams - the recurrence's q and k
///   vout   [n_heads * hc] f32       the conv'd v stream
///   g      [n_heads * hc] f32       the per-channel decay FACTOR exp(g_raw), in (exp(-5), 1)
///   beta   [n_heads] f32            sigmoid(b_raw)
constexpr float kGateLowerBound = -5.0f;
/// The FLA l2norm epsilon, inside the root: x / sqrt(sum(x^2) + kL2Eps) (modeling_kimi_linear.l2norm).
constexpr float kL2Eps = 1e-6f;

void kda_front(const float* x, size_t x_stride, const float* hist, const float* conv, const float* a, const float* dt,
               const float* a_neg, const float* b_raw, float* qn, float* kn, float* vout, float* g, float* beta,
               int n_heads, int hc, cudaStream_t stream);

/// The fronts of `rows` consecutive tokens in one launch, each token's the same bits as its own kda_front:
///   ext    [3 + rows][3 * n_heads * hc] f32  the conv's 3 past positions, then the tokens' q|k|v rows, oldest first
///   a      [rows][n_heads * hc], b_raw [rows][n_heads]   the tokens' decay and beta projections
///   fronts [rows][4 * n_heads * hc + 2 * n_heads]        per token: qn, kn, vout, g, beta, then each head's
///                                                         dot(qn, kn) as kda_step folds it
void kda_front_rows(const float* ext, const float* conv, const float* a, const float* dt, const float* a_neg,
                    const float* b_raw, float* fronts, int rows, int n_heads, int hc, cudaStream_t stream);


/// kda_front_rows for a batch window's rows, each token's the same bits as in a call of its segment alone:
///   x     [rows][3 * n_heads * hc] f32   the tokens' q|k|v rows, the segments' one after another
///   segs  [n_segs], device memory        segment k's rows are row0 .. row0 + n - 1; the conv's 3 past positions before
///                                        its first are at `gdn + hist_off` floats (its state's history, oldest first)
/// A one-row segment's history is moved on its row in place (its state is written in place too: kda_scan_segs); a
/// longer segment's is left for its commit (kda_hist_shift). A segment with a tree (SegRow::tree_parent) takes each
/// node's past positions along its path: its parent, the parent's parent and so on, then the history's newest rows.
void kda_front_segs(const float* x, const SegRow* segs, int n_segs, size_t hist_off, const float* conv, const float* a,
                    const float* dt, const float* a_neg, const float* b_raw, float* fronts, int rows, int n_heads, int hc,
                    cudaStream_t stream);

/// A batch window's segments of several rows kept for their commits: segment k's fronts (rows row0 .. row0 + n - 1 of
/// `fronts`) to dst[k].h + off and its q|k|v rows (of `x`) to dst[k].qkv + off, row after row. One-row segments keep
/// nothing (they are written in place).
void kda_keep_segs(const SegRow* segs, const SegDst* dst, int n_segs, size_t off, const float* fronts, const float* x,
                   int n_heads, int hc, cudaStream_t stream);

/// A conv history `hist` [3][c] (oldest first) moved on `n` rows: the last 3 of [hist | rows [n][c]], in place.
void kda_hist_shift(float* hist, const float* rows, int n, int c, cudaStream_t stream);

}  // namespace basalt::kernels
