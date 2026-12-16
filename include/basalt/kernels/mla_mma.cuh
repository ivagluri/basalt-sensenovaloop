// include/basalt/kernels/mla_mma.cuh - tensor-core latent attention over a prompt's rows: a block per row and 16 heads (G
// groups of them), 8 warps. A cell is a 512-wide latent and 64 more dims that only the scores read, 576 values; the row's
// cells go through shared memory 32 at a time as fp16; S = Q K^T and O += P V run on mma.m16n8k16 with the scaled query
// and the probabilities in fp16, accumulated in fp32, as llama.cpp's flash attention does. The softmax is a running one,
// the sink its first element (-inf: none). Device code only: include from a .cu.
//
// A row type R tells how a cell is read:
//   R::Cache                                  the cache's element type
//   R::load8(cache, cell, ch, cell_bytes)     the cell's values 8 ch .. 8 ch + 7 as raw words (ch < 72)
//   R::to_half8(raw, ch)                      the same as eight fp16 values
// Row t attends counts[t] cells: cells[t * cells_stride + j] when `cells` is given (and fill[t] is not set), else
// firsts[t] + j (modulo `ring` when it is set). o_lat [rows][heads][512].
#pragma once

#include "basalt/kernels/mma_f16.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace basalt::kernels::mla_mma {

using basalt::kernels::mma_f16::ldsm4;
using basalt::kernels::mma_f16::ldsm4t;
using basalt::kernels::mma_f16::mma16816h;

constexpr int kLatent = 512;
constexpr int kMmaCells = 32, kLd = 584, kPLd = 40;   // smem row strides in fp16 elements (avoid bank conflicts)

/// FP16 cells, `cell_bytes` from one to the next (576 * 2 end to end).
struct F16Cells {
    using Cache = uint16_t;
    static __device__ __forceinline__ uint4 load8(const uint16_t* cache, size_t cell, int ch, int64_t cell_bytes) {
        return *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(cache) + cell * (size_t) cell_bytes + (size_t) ch * 16);
    }
    static __device__ __forceinline__ uint4 to_half8(uint4 v, int) { return v; }
};

// G groups of 16 heads a block share each tile of cells (the cells are the row's for every head: one load, one conversion);
// every output element sums its products in the same order whatever G is, so the groups only change how the work is shared.
template <int G> constexpr size_t smem() {
    return (size_t) (16 * G * kLd + kMmaCells * kLd + 16 * G * kPLd) * 2 + (2 * 16 * G * 32 + 2 * 16 * G) * sizeof(float);
}
template <class R, int G>
__global__ void __launch_bounds__(256) attend_kernel(const float* __restrict__ qcur, const typename R::Cache* __restrict__ cache,
                                                     const int32_t* __restrict__ firsts, const int32_t* __restrict__ counts,
                                                     const int32_t* __restrict__ cells, int cells_stride, const int32_t* __restrict__ fill,
                                                     const float* __restrict__ sinks, int heads, float scale, int ring, int64_t cell_bytes,
                                                     float* __restrict__ o_lat) {
    extern __shared__ __align__(16) unsigned char smraw[];
    constexpr int W = 576, M = 16 * G;
    uint16_t* qh = (uint16_t*) smraw;
    uint16_t* ks = qh + M * kLd;
    uint16_t* ph = ks + kMmaCells * kLd;
    float* sp = (float*) (ph + M * kPLd);   // [2][M][32]
    float* alpha_s = sp + 2 * M * 32;
    float* l_s = alpha_s + M;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int t = blockIdx.y, h0 = blockIdx.x * M;
    const int n = counts[t], first = firsts[t];
    const int32_t* cl = cells && !(fill && fill[t] > 0) ? cells + (size_t) t * cells_stride : nullptr;
    for (int i = tid; i < M * W; i += 256) {
        const int h = i / W, e = i - h * W;
        qh[h * kLd + e] = __half_as_ushort(__float2half_rn(qcur[((size_t) t * heads + h0) * W + i] * scale));
    }
    // the softmax: a warp keeps 2G heads
    float m[2 * G], l[2 * G];
#pragma unroll
    for (int hh = 0; hh < 2 * G; ++hh) {
        m[hh] = sinks[h0 + w * 2 * G + hh];
        l[hh] = 1.f;
    }
    if (tid < M) l_s[tid] = 1.f;
    // O: a warp keeps the 16 heads of group rg and 64G latent dimensions
    float acc[8 * G][4];
#pragma unroll
    for (int j = 0; j < 8 * G; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    const int id = lane >> 3, r8 = lane & 7, rg = w % G, dq = w / G;
    // S: a warp takes the heads of group rg, half kh of the 576 dimensions and G tiles of 8 cells from cell 8G cp
    const int kh = (w / G) & 1, cp = w / (2 * G);
    // a thread's share of a tile, loaded a tile ahead: the next tile's reads are in flight while this one computes
    constexpr int kPer = kMmaCells * (W / 8) / 256;
    uint4 pre[kPer];
    auto fetch = [&](int j0) {
        const int tn = min(kMmaCells, n - j0);
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            const int i = tid + k * 256, c = i / (W / 8), ch = i - c * (W / 8);
            pre[k] = make_uint4(0, 0, 0, 0);
            if (c < tn) {
                const int j = j0 + c;
                const int cell = cl ? cl[j] : ring ? (first + j) % ring : first + j;
                pre[k] = R::load8(cache, (size_t) cell, ch, cell_bytes);
            }
        }
    };
    fetch(0);
    for (int j0 = 0; j0 < n; j0 += kMmaCells) {
        const int tn = min(kMmaCells, n - j0);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            const int i = tid + k * 256, c = i / (W / 8), ch = i - c * (W / 8);
            *reinterpret_cast<uint4*>(ks + c * kLd + ch * 8) = R::to_half8(pre[k], ch);
        }
        __syncthreads();
        if (j0 + kMmaCells < n) fetch(j0 + kMmaCells);
        {
            float c[G][4];
#pragma unroll
            for (int nt = 0; nt < G; ++nt) c[nt][0] = c[nt][1] = c[nt][2] = c[nt][3] = 0.f;
            for (int kk = 0; kk < 9; ++kk) {
                const int kb = (kh * 18 + kk * 2) * 16;
                uint32_t b[G][4];
#pragma unroll
                for (int nt = 0; nt < G; ++nt) ldsm4(b[nt], ks + ((cp * G + nt) * 8 + r8) * kLd + kb + id * 8);
#pragma unroll
                for (int s2 = 0; s2 < 2; ++s2) {
                    const int kd = kb + s2 * 16;
                    uint32_t ah[4];
                    ldsm4(ah, qh + (rg * 16 + (id & 1) * 8 + r8) * kLd + kd + (id >> 1) * 8);
#pragma unroll
                    for (int nt = 0; nt < G; ++nt) mma16816h(c[nt], ah, b[nt][2 * s2], b[nt][2 * s2 + 1]);
                }
            }
            const int row = rg * 16 + (lane >> 2);
#pragma unroll
            for (int nt = 0; nt < G; ++nt) {
                const int col = (cp * G + nt) * 8 + (lane & 3) * 2;
                sp[(kh * M + row) * 32 + col] = c[nt][0];
                sp[(kh * M + row) * 32 + col + 1] = c[nt][1];
                sp[(kh * M + row + 8) * 32 + col] = c[nt][2];
                sp[(kh * M + row + 8) * 32 + col + 1] = c[nt][3];
            }
        }
        __syncthreads();
        // the running softmax: a lane a cell
#pragma unroll
        for (int hh = 0; hh < 2 * G; ++hh) {
            const int h = w * 2 * G + hh;
            const bool valid = lane < tn;
            const float sc = valid ? sp[h * 32 + lane] + sp[(M + h) * 32 + lane] : -INFINITY;
            float mx = sc;
            for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float nm = fmaxf(m[hh], mx);
            const float alpha = expf(m[hh] - nm);
            const float p = valid ? expf(sc - nm) : 0.f;
            float sum = p;
            for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            l[hh] = l[hh] * alpha + sum;
            m[hh] = nm;
            ph[h * kPLd + lane] = __half_as_ushort(__float2half_rn(p));
            if (lane == 0) {
                alpha_s[h] = alpha;
                l_s[h] = l[hh];
            }
        }
        __syncthreads();
        // O = O * alpha + P V
        {
            const float a0 = alpha_s[rg * 16 + (lane >> 2)], a1 = alpha_s[rg * 16 + (lane >> 2) + 8];
#pragma unroll
            for (int j = 0; j < 8 * G; ++j) {
                acc[j][0] *= a0; acc[j][1] *= a0;
                acc[j][2] *= a1; acc[j][3] *= a1;
            }
#pragma unroll
            for (int s2 = 0; s2 < 2; ++s2) {
                uint32_t ah[4];
                ldsm4(ah, ph + (rg * 16 + (id & 1) * 8 + r8) * kPLd + s2 * 16 + (id >> 1) * 8);
#pragma unroll
                for (int jj = 0; jj < 4 * G; ++jj) {
                    uint32_t b[4];
                    ldsm4t(b, ks + (s2 * 16 + (id & 1) * 8 + r8) * kLd + dq * 64 * G + jj * 16 + (id >> 1) * 8);
                    mma16816h(acc[2 * jj], ah, b[0], b[1]);
                    mma16816h(acc[2 * jj + 1], ah, b[2], b[3]);
                }
            }
        }
    }
    __syncthreads();
    const int row = rg * 16 + (lane >> 2);
    const float i0 = 1.f / l_s[row], i1 = 1.f / l_s[row + 8];
#pragma unroll
    for (int j = 0; j < 8 * G; ++j) {
        const int d = dq * 64 * G + j * 8 + (lane & 3) * 2;
        float* o0 = o_lat + ((size_t) t * heads + h0 + row) * kLatent + d;
        float* o1 = o_lat + ((size_t) t * heads + h0 + row + 8) * kLatent + d;
        o0[0] = acc[j][0] * i0; o0[1] = acc[j][1] * i0;
        o1[0] = acc[j][2] * i1; o1[1] = acc[j][3] * i1;
    }
}

}  // namespace basalt::kernels::mla_mma
