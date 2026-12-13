// include/basalt/kernels/short_conv.hpp - a gated short convolution's token mixing, and the sandwich norm
// that adds a sublayer's normed output into a BF16 residual.
//
//   short_conv     rows [T][3 H] of the input projection (B | C | x, H channels each), the depthwise causal kernel
//                  w [H][taps] and each channel's history [H][taps - 1] (its last inputs, oldest first): per row t and
//                  channel c, u = B x, y = C sum_k w[k] u[t - (taps - 1) + k] (the history before row 0); the history
//                  then holds the last taps - 1 inputs (FP32 throughout).  The rows run in order, so a window and a
//                  prompt chunk give a channel's values alike at any T.
//   norm_add_rows  x[t] = bf16(x[t] + rmsnorm(y[t]) * w): a sublayer's FP32 output y normed and added into the BF16
//                  residual x, the sum in FP32 rounded once.
#pragma once

#include <cstdint>

namespace basalt::kernels {

/// The most taps a short convolution's kernel may have.
constexpr int kShortConvMaxTaps = 8;

void short_conv(const float* bcx, int64_t T, int H, int taps, const float* w, float* hist, float* out, void* stream);
void norm_add_rows(const float* y, const float* w, float eps, uint16_t* x, int64_t T, int H, void* stream);

}  // namespace basalt::kernels
