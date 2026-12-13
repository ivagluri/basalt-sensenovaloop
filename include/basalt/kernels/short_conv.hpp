// include/basalt/kernels/short_conv.hpp - a gated short convolution's token mixing, and the sandwich norm
// that adds a sublayer's normed output into a BF16 residual.
//
//   short_conv     rows [T][3 H] of the input projection (B | C | x, H channels each), the depthwise causal kernel
//                  w [H][taps] and each channel's history [H][taps - 1] (its last inputs, oldest first): per row t and
//                  channel c, u = B x, y = C sum_k w[k] u[t - (taps - 1) + k] (the history before row 0); the history
//                  then holds the last taps - 1 inputs (FP32 throughout).  The rows run in order, so a window and a
//                  prompt chunk give a channel's values alike at any T.  `pend` (a decode window): the history is
//                  left as it is and row t's inputs u go to pend [T][H] instead, for short_conv_commit.
//   short_conv_commit  each of n_layers histories (at hist_stride floats) after its first n pending rows (pend, rows of
//                  H at pend_stride floats a layer): the window's kept rows.
//   norm_add_rows  x[t] = bf16(x[t] + rmsnorm(y[t]) * w): a sublayer's FP32 output y normed and added into the BF16
//                  residual x, the sum in FP32 rounded once.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// The most taps a short convolution's kernel may have.
constexpr int kShortConvMaxTaps = 8;
/// Above this many rows short_conv runs every row at once (a thread a row and channel, the same sums bit for bit) and moves
/// the history after; up to it, a thread a channel runs the rows in order.
constexpr int64_t kShortConvRowsFrom = 32;

void short_conv(const float* bcx, int64_t T, int H, int taps, const float* w, float* hist, float* out, void* stream,
                float* pend = nullptr);
void short_conv_commit(float* hist, const float* pend, int n, int H, int taps, int n_layers, size_t hist_stride,
                       size_t pend_stride, void* stream);
void norm_add_rows(const float* y, const float* w, float eps, uint16_t* x, int64_t T, int H, void* stream);

}  // namespace basalt::kernels
