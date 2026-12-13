// src/kernels/cuda/short_conv.cu - see basalt/kernels/short_conv.hpp.
#include "basalt/kernels/short_conv.hpp"

#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdlib>

namespace basalt::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// channel c = blk * blockDim.x + thread: its T rows in order, its history in registers
template <int TAPS>
__device__ void short_conv_stage(int blk, const float* __restrict__ bcx, int64_t T, int H, const float* __restrict__ w,
                                 float* __restrict__ hist, float* __restrict__ out, float* __restrict__ pend) {
    const int c = blk * (int) blockDim.x + (int) threadIdx.x;
    if (c >= H) return;
    float k[TAPS], win[TAPS - 1];
#pragma unroll
    for (int i = 0; i < TAPS; ++i) k[i] = w[(size_t) c * TAPS + i];
#pragma unroll
    for (int i = 0; i < TAPS - 1; ++i) win[i] = hist[(size_t) c * (TAPS - 1) + i];
    for (int64_t t = 0; t < T; ++t) {
        const float* r = bcx + (size_t) t * 3 * H;
        const float u = r[c] * r[2 * H + c];
        float y = k[TAPS - 1] * u;
#pragma unroll
        for (int i = 0; i < TAPS - 1; ++i) y += k[i] * win[i];
        out[(size_t) t * H + c] = r[H + c] * y;
        if (pend) pend[(size_t) t * H + c] = u;
#pragma unroll
        for (int i = 0; i < TAPS - 2; ++i) win[i] = win[i + 1];
        win[TAPS - 2] = u;
    }
    if (pend) return;   // a decode window: the history moves at its commit (short_conv_commit)
#pragma unroll
    for (int i = 0; i < TAPS - 1; ++i) hist[(size_t) c * (TAPS - 1) + i] = win[i];
}

template <int TAPS>
__global__ void short_conv_kernel(const float* bcx, int64_t T, int H, const float* w, float* hist, float* out, float* pend) {
    short_conv_stage<TAPS>((int) blockIdx.x, bcx, T, H, w, hist, out, pend);
}

// A long run of rows (a prompt chunk), every row at once: thread (t, c) sums its row's taps in short_conv_stage's order
// (the newest input first, then the window oldest first), so its value is that kernel's bit for bit; the history moves
// after, by short_conv_tail_kernel.
template <int TAPS>
__global__ void short_conv_rows_kernel(const float* __restrict__ bcx, int64_t T, int H, const float* __restrict__ w,
                                       const float* __restrict__ hist, float* __restrict__ out, float* __restrict__ pend) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * H) return;
    const int64_t t = i / H;
    const int c = (int) (i % H);
    const auto u = [&](int64_t r) {   // row r's input, the history's before row 0
        if (r < 0) return hist[(size_t) c * (TAPS - 1) + (size_t) (TAPS - 1 + r)];
        const float* x = bcx + (size_t) r * 3 * H;
        return x[c] * x[2 * H + c];
    };
    const float ut = u(t);
    float y = w[(size_t) c * TAPS + TAPS - 1] * ut;
#pragma unroll
    for (int k = 0; k < TAPS - 1; ++k) y += w[(size_t) c * TAPS + k] * u(t - (TAPS - 1) + k);
    out[(size_t) t * H + c] = bcx[(size_t) t * 3 * H + H + c] * y;
    if (pend) pend[(size_t) t * H + c] = ut;
}

// channel c's history after T rows (short_conv_rows_kernel read the old one first)
template <int TAPS>
__global__ void short_conv_tail_kernel(const float* __restrict__ bcx, int64_t T, int H, float* __restrict__ hist) {
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= H) return;
    float win[TAPS - 1];
#pragma unroll
    for (int j = 0; j < TAPS - 1; ++j) {
        const int64_t r = T - (TAPS - 1) + j;
        if (r < 0) win[j] = hist[(size_t) c * (TAPS - 1) + (size_t) (TAPS - 1 + r)];
        else {
            const float* x = bcx + (size_t) r * 3 * H;
            win[j] = x[c] * x[2 * H + c];
        }
    }
#pragma unroll
    for (int j = 0; j < TAPS - 1; ++j) hist[(size_t) c * (TAPS - 1) + j] = win[j];
}

// layer blockIdx.y, channel c: the history after its first n pending inputs
template <int TAPS>
__global__ void short_conv_commit_kernel(float* hist, const float* pend, int n, int H, size_t hist_stride, size_t pend_stride) {
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= H) return;
    float* h = hist + (size_t) blockIdx.y * hist_stride + (size_t) c * (TAPS - 1);
    const float* p = pend + (size_t) blockIdx.y * pend_stride + c;
    float win[TAPS - 1];
#pragma unroll
    for (int i = 0; i < TAPS - 1; ++i) win[i] = h[i];
    for (int t = 0; t < n; ++t) {
#pragma unroll
        for (int i = 0; i < TAPS - 2; ++i) win[i] = win[i + 1];
        win[TAPS - 2] = p[(size_t) t * H];
    }
#pragma unroll
    for (int i = 0; i < TAPS - 1; ++i) h[i] = win[i];
}

// row `row`: its RMS over H values, then x += bf16 of the sum (a block of 256 threads per row)
__device__ void norm_add_stage(int row, const float* __restrict__ y, const float* __restrict__ w, float eps,
                               uint16_t* __restrict__ x, int H) {
    __shared__ float part[32];
    const float* yr = y + (size_t) row * H;
    float ss = 0.0f;
    for (int i = (int) threadIdx.x; i < H; i += (int) blockDim.x) ss += yr[i] * yr[i];
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        ss = threadIdx.x < (blockDim.x >> 5) ? part[threadIdx.x] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (threadIdx.x == 0) part[0] = ss;
    }
    __syncthreads();
    const float r = rsqrtf(part[0] / (float) H + eps);
    __nv_bfloat16* xr = reinterpret_cast<__nv_bfloat16*>(x) + (size_t) row * H;
    for (int i = (int) threadIdx.x; i < H; i += (int) blockDim.x)
        xr[i] = __float2bfloat16(__bfloat162float(xr[i]) + yr[i] * r * w[i]);
}

__global__ void norm_add_kernel(const float* y, const float* w, float eps, uint16_t* x, int H) {
    norm_add_stage((int) blockIdx.x, y, w, eps, x, H);
}

}  // namespace

void short_conv(const float* bcx, int64_t T, int H, int taps, const float* w, float* hist, float* out, void* stream,
                float* pend) {
    if (T <= 0) return;
    const dim3 grid((unsigned) ((H + 127) / 128));
    const cudaStream_t s = (cudaStream_t) stream;
    if (T > kShortConvRowsFrom) {   // a prompt chunk: every row at once, then the history
        const unsigned blocks = (unsigned) ((T * H + 255) / 256);
        const auto run = [&](auto rows_k, auto tail_k) {
            rows_k<<<blocks, 256, 0, s>>>(bcx, T, H, w, hist, out, pend);
            if (!pend) tail_k<<<grid, 128, 0, s>>>(bcx, T, H, hist);
        };
        switch (taps) {
            case 3: run(short_conv_rows_kernel<3>, short_conv_tail_kernel<3>); break;
            case 4: run(short_conv_rows_kernel<4>, short_conv_tail_kernel<4>); break;
            case 7: run(short_conv_rows_kernel<7>, short_conv_tail_kernel<7>); break;
            case 8: run(short_conv_rows_kernel<8>, short_conv_tail_kernel<8>); break;
            default:
                basalt::log::error("basalt", "short_conv: a kernel of %d taps (3, 4, 7 or 8)", taps);
                std::exit(1);
        }
        check("short_conv");
        return;
    }
    switch (taps) {
        case 3: short_conv_kernel<3><<<grid, 128, 0, s>>>(bcx, T, H, w, hist, out, pend); break;
        case 4: short_conv_kernel<4><<<grid, 128, 0, s>>>(bcx, T, H, w, hist, out, pend); break;
        case 7: short_conv_kernel<7><<<grid, 128, 0, s>>>(bcx, T, H, w, hist, out, pend); break;
        case 8: short_conv_kernel<8><<<grid, 128, 0, s>>>(bcx, T, H, w, hist, out, pend); break;
        default:
            basalt::log::error("basalt", "short_conv: a kernel of %d taps (3, 4, 7 or 8)", taps);
            std::exit(1);
    }
    check("short_conv");
}

void short_conv_commit(float* hist, const float* pend, int n, int H, int taps, int n_layers, size_t hist_stride,
                       size_t pend_stride, void* stream) {
    if (n <= 0 || n_layers <= 0) return;
    const dim3 grid((unsigned) ((H + 127) / 128), (unsigned) n_layers);
    const cudaStream_t s = (cudaStream_t) stream;
    switch (taps) {
        case 3: short_conv_commit_kernel<3><<<grid, 128, 0, s>>>(hist, pend, n, H, hist_stride, pend_stride); break;
        case 4: short_conv_commit_kernel<4><<<grid, 128, 0, s>>>(hist, pend, n, H, hist_stride, pend_stride); break;
        case 7: short_conv_commit_kernel<7><<<grid, 128, 0, s>>>(hist, pend, n, H, hist_stride, pend_stride); break;
        case 8: short_conv_commit_kernel<8><<<grid, 128, 0, s>>>(hist, pend, n, H, hist_stride, pend_stride); break;
        default:
            basalt::log::error("basalt", "short_conv_commit: a kernel of %d taps (3, 4, 7 or 8)", taps);
            std::exit(1);
    }
    check("short_conv_commit");
}

void norm_add_rows(const float* y, const float* w, float eps, uint16_t* x, int64_t T, int H, void* stream) {
    if (T <= 0) return;
    norm_add_kernel<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(y, w, eps, x, H);
    check("norm_add_rows");
}

}  // namespace basalt::kernels
