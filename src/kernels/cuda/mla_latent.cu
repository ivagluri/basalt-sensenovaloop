// src/kernels/cuda/mla_latent.cu - see mla_latent.hpp: absorbed multi-head latent attention over FP16 latent cells.
//
// prep, query and heads_out are a block a row (a row and head); attend scores 64-cell chunks of each row with the shared
// latent MQA chunk (mqa_chunk.cuh) and merges a row's chunks in order with no sink, row_group(max_cells) rows a launch
// pair. The merge runs as many heads a block (16, 8, 4 or 2) as have their chunks' weights in the shared memory a kernel
// takes without asking (a head's sums run over its chunks in order whatever the block holds, so the bits are the same).
// More than kWindowRows rows (a prompt's chunk) take the tensor-core kernel (mla_mma.cuh), a block per row and 16 heads,
// each row's span filled here.
#include "basalt/kernels/mla_latent.hpp"
#include "basalt/kernels/mla_mma.cuh"
#include "basalt/kernels/mqa_chunk.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>

namespace basalt::kernels::mla {
namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float s = 0.f;
    for (int w = 0; w < (int) (blockDim.x >> 5); ++w) s += red[w];
    return s;
}

// pair i of a row's rope dims turned by pos * theta^(-2i / kRope) (the reference's fp32 inv_freq and angle)
__device__ __forceinline__ void turn(float a, float b, int i, float pos, float theta, float& oa, float& ob) {
    const float inv = 1.0f / powf(theta, (float) (2 * i) / (float) kRope);
    const float ang = pos * inv;
    const float c = cosf(ang), s = sinf(ang);
    oa = a * c - b * s;
    ob = b * c + a * s;
}

// the position rope pair i of row t turns by: pos[3 t] (T), or for an mRoPE map's first hw pairs H (even pair) and W (odd)
__device__ __forceinline__ float pair_pos(const int32_t* pos, int t, int i, int hw) {
    return (float) pos[3 * t + (i < hw ? 1 + (i & 1) : 0)];
}

// row t's cache and its own cell there
struct RowCells {
    uint8_t* cache;
    int last;       // the last cell the row attends, counted along its own path (its own cell there)
    int own;        // where its cell is in the cache
    int first;      // its segment's first cell
    uint32_t mask;  // a tree's: the segment's cells on the row's path (bit j: cell first + j), 0 without a tree
};
__device__ __forceinline__ RowCells row_cells(const Segs& sg, int t, const int32_t* first, const uint8_t* cache) {
    if (sg.n <= 0) return {const_cast<uint8_t*>(cache), first[0] + t, first[0] + t, first[0], 0u};
    int k = 0;
    while (k + 1 < sg.n && t >= sg.row0[k + 1]) ++k;
    uint8_t* c = *reinterpret_cast<uint8_t* const*>(reinterpret_cast<const uint8_t*>(sg.caches) + (size_t) k * sg.caches_stride);
    const int p = t - sg.row0[k];
    const uint32_t m = sg.tree && sg.tree[k] ? sg.tree[k][p] : 0u;
    // a tree's node of depth d attends as the chain's row d would: its path's cells count as cells first .. first + d
    return {c, sg.first[k] + (m ? __popc(m) - 1 : p), sg.first[k] + p, sg.first[k], m};
}
// the cache's cell for the row's cell `cell` (at or past its segment's first): a tree's j-th cell is its path's j-th node
__device__ __forceinline__ int path_cell(const RowCells& rc, int cell) {
    if (rc.mask == 0u || cell < rc.first) return cell;
    uint32_t m = rc.mask;
    for (int j = cell - rc.first; j > 0; --j) m &= m - 1;
    return rc.first + __ffs((int) m) - 1;
}

__global__ void __launch_bounds__(kThreads) prep_kernel(const float* __restrict__ x, int ld, int q_rank,
                                                        const float* __restrict__ q_norm, const float* __restrict__ kv_norm,
                                                        float eps, const int32_t* __restrict__ pos,
                                                        const int32_t* __restrict__ first, float theta,
                                                        float* __restrict__ q_out, uint8_t* __restrict__ cache,
                                                        int64_t cell_bytes, Segs segs, int hw) {
    __shared__ float red[kThreads / 32];
    const int t = blockIdx.x, tid = threadIdx.x;
    const float* r = x + (size_t) t * ld;
    float sq = 0.f;
    for (int i = tid; i < q_rank; i += kThreads) sq = fmaf(r[i], r[i], sq);
    const float qs = rsqrtf(block_sum(sq, red) / (float) q_rank + eps);
    for (int i = tid; i < q_rank; i += kThreads) q_out[(size_t) t * q_rank + i] = r[i] * qs * q_norm[i];
    const float* lat = r + q_rank;
    float sl = 0.f;
    for (int i = tid; i < kLatent; i += kThreads) sl = fmaf(lat[i], lat[i], sl);
    const float ls = rsqrtf(block_sum(sl, red) / (float) kLatent + eps);
    const RowCells rc = row_cells(segs, t, first, cache);
    __half* cell = reinterpret_cast<__half*>(rc.cache + (size_t) rc.own * cell_bytes);
    for (int i = tid; i < kLatent; i += kThreads) cell[i] = __float2half_rn(lat[i] * ls * kv_norm[i]);
    if (tid < kRope / 2) {
        float a, b;
        turn(lat[kLatent + 2 * tid], lat[kLatent + 2 * tid + 1], tid, pair_pos(pos, t, tid, hw), theta, a, b);
        cell[kLatent + 2 * tid] = __float2half_rn(a);
        cell[kLatent + 2 * tid + 1] = __float2half_rn(b);
    }
}

// a Q8_0 row's dot with x (cols values): blocks of an fp16 scale and 32 int8 codes
__device__ __forceinline__ float q8_dot(const uint8_t* row, const float* x, int cols) {
    float acc = 0.f;
    for (int b = 0; b < cols / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 34;
        const float d = __half2float(*reinterpret_cast<const __half*>(blk));
        const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
        float s = 0.f;
#pragma unroll 8
        for (int j = 0; j < 32; ++j) s = fmaf((float) q[j], x[b * 32 + j], s);
        acc = fmaf(d, s, acc);
    }
    return acc;
}

__global__ void __launch_bounds__(kThreads) query_kernel(const float* __restrict__ q, const uint8_t* __restrict__ k_b,
                                                         const int32_t* __restrict__ pos, float theta, int heads, int nope,
                                                         float* __restrict__ qcur, int hw) {
    extern __shared__ float qn[];   // the head's nope values
    const int t = blockIdx.y, h = blockIdx.x, tid = threadIdx.x;
    const float* qh = q + ((size_t) t * heads + h) * (nope + kRope);
    float* out = qcur + ((size_t) t * heads + h) * kRow;
    if (k_b) {
        for (int i = tid; i < nope; i += kThreads) qn[i] = qh[i];
        __syncthreads();
        const size_t row_bytes = (size_t) nope / 32 * 34;
        const uint8_t* kh = k_b + (size_t) h * kLatent * row_bytes;
        for (int r = tid; r < kLatent; r += kThreads) out[r] = q8_dot(kh + (size_t) r * row_bytes, qn, nope);
    }
    if (tid < kRope / 2) {
        float a, b;
        turn(qh[nope + 2 * tid], qh[nope + 2 * tid + 1], tid, pair_pos(pos, t, tid, hw), theta, a, b);
        out[kLatent + 2 * tid] = a;
        out[kLatent + 2 * tid + 1] = b;
    }
}

// a cell: kRow FP16 values. The chunk's row ids count kCellUnit bytes (a cell every `cell_bytes` of them: a session's
// pooled caches keep a position's cells side by side, each at a 16-byte offset)
constexpr int kCellUnit = 16;
struct RowF16 {
    using Raw4 = uint2;
    using Raw2 = uint32_t;
    using RawR = uint32_t;
    using Scales = mqa::NoScales;
    static constexpr int kRowBytes = kCellUnit;
    static __device__ __forceinline__ Scales scales(const uint8_t*) { return {}; }
    static __device__ __forceinline__ Raw4 load4(const uint8_t* r, int i) { return reinterpret_cast<const uint2*>(r)[i]; }
    static __device__ __forceinline__ Raw2 load2(const uint8_t* r, int i) { return reinterpret_cast<const uint32_t*>(r)[i]; }
    static __device__ __forceinline__ RawR loadr(const uint8_t* r, int i) { return reinterpret_cast<const uint32_t*>(r + kLatent * 2)[i]; }
    static __device__ __forceinline__ void f16x2(uint32_t v, float k[2]) {
        const __half2 h = *reinterpret_cast<const __half2*>(&v);
        const float2 f = __half22float2(h);
        k[0] = f.x;
        k[1] = f.y;
    }
    static __device__ __forceinline__ void cvt4(const Raw4& v, const Scales&, int, float k[4]) { f16x2(v.x, k); f16x2(v.y, k + 2); }
    static __device__ __forceinline__ void cvt2(const Raw2& v, float k[2]) { f16x2(v, k); }
    static __device__ __forceinline__ void cvtr(const RawR& v, float k[2]) { f16x2(v, k); }
};

// block (chunk c, head group g, row t0 + ty): HB heads' scores of the chunk's cells up to the row's own, their softmax
// statistics and weighted latent sums, into the row group's partials [row][head][chunk]
template <int HB>
__global__ void __launch_bounds__(mqa::kThreads) chunk_kernel(const float* __restrict__ qcur, const uint8_t* __restrict__ cache,
                                                             const int32_t* __restrict__ first, int t0, int heads, int n_ch,
                                                             float scale, float* __restrict__ op, float* __restrict__ ml,
                                                             int cell_units, Segs segs) {
    __shared__ __align__(16) float4 qs[HB * kRow / 4];
    __shared__ float sc[HB][mqa::kChunk];
    __shared__ int rowid[mqa::kChunk];
    const int c = blockIdx.x, h0 = blockIdx.y * HB, ty = blockIdx.z, tid = threadIdx.x;
    const int t = t0 + ty;
    const RowCells rc = row_cells(segs, t, first, cache);
    const int last = rc.last;   // the row's own cell
    const size_t head0 = (size_t) ty * heads + h0;
    float* mlp0 = ml + (head0 * n_ch + c) * 2;
    float* o0 = op + (head0 * n_ch + c) * kLatent;
    if (c * mqa::kChunk > last) {   // past the row: an empty chunk (the merge skips it)
        if (tid < HB) {
            mlp0[(size_t) tid * n_ch * 2] = -INFINITY;
            mlp0[(size_t) tid * n_ch * 2 + 1] = 0.f;
        }
        return;
    }
    const float4* qg = reinterpret_cast<const float4*>(qcur + ((size_t) t * heads + h0) * kRow);
    for (int i = tid; i < HB * kRow / 4; i += mqa::kThreads) qs[i] = qg[i];
    if (tid < mqa::kChunk) {
        const int cell = c * mqa::kChunk + tid;
        rowid[tid] = cell <= last ? path_cell(rc, cell) * cell_units : -1;
    }
    __syncthreads();
    mqa::chunk<RowF16, RowF16, HB, kRope>(false, rc.cache, scale, qs, sc, rowid, mlp0, (size_t) n_ch * 2, o0, (size_t) n_ch * kLatent);
}

template <int HB>
__global__ void __launch_bounds__(kLatent / 2) merge_kernel(const float* __restrict__ op, const float* __restrict__ ml,
                                                            const int32_t* __restrict__ first, int t0, int heads, int n_ch,
                                                            float* __restrict__ o_lat, Segs segs) {
    extern __shared__ float scratch[];
    __shared__ float sinks[HB];
    const int h0 = blockIdx.x * HB, ty = blockIdx.y, tid = threadIdx.x;
    if (tid < HB) sinks[tid] = -INFINITY;   // no sink: it adds nothing to the denominator
    __syncthreads();
    const size_t head0 = (size_t) ty * heads + h0;
    const int live = min(n_ch, row_cells(segs, t0 + ty, first, nullptr).last / mqa::kChunk + 1);   // the chunks up to the row's own: the rest are empty
    float2 out[HB];
    mqa::merge<HB, false>(op + head0 * n_ch * kLatent, (size_t) n_ch * kLatent, ml + head0 * n_ch * 2, (size_t) n_ch * 2, live,
                          sinks, scratch, out);
    const size_t row = (size_t) (t0 + ty) * heads + h0;
#pragma unroll
    for (int h = 0; h < HB; ++h) reinterpret_cast<float2*>(o_lat + (row + h) * kLatent)[tid] = out[h];
}

__global__ void __launch_bounds__(128) heads_out_kernel(const float* __restrict__ o_lat, const uint8_t* __restrict__ v_b,
                                                        const float* __restrict__ gate, int heads, int v, float* __restrict__ y) {
    __shared__ float lat[kLatent];
    const int t = blockIdx.y, h = blockIdx.x, tid = threadIdx.x;
    const float g = 1.0f / (1.0f + expf(-gate[(size_t) t * heads + h]));
    float* yh = y + ((size_t) t * heads + h) * v;
    if (!v_b) {   // the products are the caller's
        for (int r = tid; r < v; r += blockDim.x) yh[r] *= g;
        return;
    }
    const float* l = o_lat + ((size_t) t * heads + h) * kLatent;
    for (int i = tid; i < kLatent; i += blockDim.x) lat[i] = l[i];
    __syncthreads();
    const size_t row_bytes = (size_t) kLatent / 32 * 34;
    const uint8_t* vh = v_b + (size_t) h * v * row_bytes;
    for (int r = tid; r < v; r += blockDim.x) yh[r] = g * q8_dot(vh + (size_t) r * row_bytes, lat, kLatent);
}

}  // namespace

void prep(const float* x, int ld, int T, int q_rank, const float* q_norm, const float* kv_norm, float eps, const int32_t* pos,
          const int32_t* first, float theta, float* q_out, uint16_t* cache, void* stream, int64_t cell_bytes, Segs segs, int hw) {
    if (T <= 0) return;
    prep_kernel<<<T, kThreads, 0, (cudaStream_t) stream>>>(x, ld, q_rank, q_norm, kv_norm, eps, pos, first, theta, q_out,
                                                           reinterpret_cast<uint8_t*>(cache), cell_bytes > 0 ? cell_bytes : kRow * 2,
                                                           segs, hw);
}

void query(const float* q, const void* k_b, const int32_t* pos, float theta, int T, int heads, int nope, float* qcur, void* stream,
           int hw) {
    if (T <= 0) return;
    query_kernel<<<dim3((unsigned) heads, (unsigned) T), kThreads, (size_t) nope * sizeof(float), (cudaStream_t) stream>>>(
        q, (const uint8_t*) k_b, pos, theta, heads, nope, qcur, hw);
}

size_t attend_scratch_floats(int heads, int max_cells, int max_rows) {
    const size_t n_ch = (size_t) (max_cells + mqa::kChunk - 1) / mqa::kChunk;
    // the tensor-core kernel's inputs after the chunks' sums: each row's first cell and count, then the heads' sinks
    const size_t spans = max_rows > kWindowRows ? 2 * (size_t) max_rows + (size_t) heads : 0;
    return (size_t) row_group(max_cells) * heads * n_ch * (kLatent + 2) + spans;
}

namespace {

constexpr size_t kPlainSmem = 48 * 1024;   // what a kernel takes without asking

// row t attends cells 0 .. first[0] + t, and no head has a sink
__global__ void spans_kernel(const int32_t* __restrict__ first, int T, int heads, int32_t* __restrict__ firsts,
                             int32_t* __restrict__ counts, float* __restrict__ sinks) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T) {
        firsts[i] = 0;
        counts[i] = first[0] + i + 1;
    }
    if (i < heads) sinks[i] = -INFINITY;
}

template <int HB> bool merge_fits(int n_ch) { return (size_t) mqa::merge_scratch_floats(HB, n_ch) * sizeof(float) <= kPlainSmem; }

template <int HB> void merge_launch(const float* op, const float* ml, const int32_t* first, int t0, int n, int heads, int n_ch,
                                    float* o_lat, cudaStream_t s, const Segs& segs) {
    const size_t smem = (size_t) mqa::merge_scratch_floats(HB, n_ch) * sizeof(float);
    merge_kernel<HB><<<dim3((unsigned) (heads / HB), (unsigned) n), kLatent / 2, smem, s>>>(op, ml, first, t0, heads, n_ch, o_lat,
                                                                                            segs);
}

}  // namespace

void attend(const float* qcur, const uint16_t* cache, const int32_t* first, int T, int heads, int max_cells, float scale,
            float* scratch, float* o_lat, void* stream, int64_t cell_bytes, Segs segs) {
    const cudaStream_t s = (cudaStream_t) stream;
    const int units = (int) ((cell_bytes > 0 ? cell_bytes : kRow * 2) / kCellUnit);
    const int n_ch = (max_cells + mqa::kChunk - 1) / mqa::kChunk, rows = row_group(max_cells);
    float* op = scratch;
    float* ml = scratch + (size_t) rows * heads * n_ch * kLatent;
    const int hb = heads % 16 == 0 ? 16 : 8;
    if (T > kWindowRows && hb == 16 && segs.n == 0) {   // a prompt's chunk, on the tensor cores where the card gives the kernel its shared memory
        static mma_f16::MmaSmemCache ready;
        if (mma_f16::mma_smem_ready(ready, mla_mma::attend_kernel<mla_mma::F16Cells, 1>, mla_mma::smem<1>())) {
            int32_t* firsts = reinterpret_cast<int32_t*>(scratch + (size_t) rows * heads * n_ch * (kLatent + 2));
            int32_t* counts = firsts + T;
            float* sinks = reinterpret_cast<float*>(counts + T);
            const int n = T > heads ? T : heads;
            spans_kernel<<<(n + 255) / 256, 256, 0, s>>>(first, T, heads, firsts, counts, sinks);
            mla_mma::attend_kernel<mla_mma::F16Cells, 1><<<dim3((unsigned) (heads / 16), (unsigned) T), 256, mla_mma::smem<1>(), s>>>(
                qcur, cache, firsts, counts, nullptr, 0, nullptr, sinks, heads, scale, 0, (int64_t) units * kCellUnit, o_lat);
            return;
        }
    }
    for (int t0 = 0; t0 < T; t0 += rows) {
        const int n = T - t0 < rows ? T - t0 : rows;
        // qcur and o_lat are the whole window's: the group's rows are read and written at t0 .. t0 + n - 1
        if (hb == 16)
            chunk_kernel<16><<<dim3((unsigned) n_ch, (unsigned) (heads / 16), (unsigned) n), mqa::kThreads, 0, s>>>(
                qcur, (const uint8_t*) cache, first, t0, heads, n_ch, scale, op, ml, units, segs);
        else
            chunk_kernel<8><<<dim3((unsigned) n_ch, (unsigned) (heads / 8), (unsigned) n), mqa::kThreads, 0, s>>>(
                qcur, (const uint8_t*) cache, first, t0, heads, n_ch, scale, op, ml, units, segs);
        if (hb == 16 && merge_fits<16>(n_ch)) merge_launch<16>(op, ml, first, t0, n, heads, n_ch, o_lat, s, segs);
        else if (merge_fits<8>(n_ch)) merge_launch<8>(op, ml, first, t0, n, heads, n_ch, o_lat, s, segs);
        else if (merge_fits<4>(n_ch)) merge_launch<4>(op, ml, first, t0, n, heads, n_ch, o_lat, s, segs);
        else if (merge_fits<2>(n_ch)) merge_launch<2>(op, ml, first, t0, n, heads, n_ch, o_lat, s, segs);
        else merge_launch<1>(op, ml, first, t0, n, heads, n_ch, o_lat, s, segs);   // (kMaxCells' chunks fit)
    }
}

void heads_out(const float* o_lat, const void* v_b, const float* gate, int T, int heads, int v, float* y, void* stream) {
    if (T <= 0) return;
    heads_out_kernel<<<dim3((unsigned) heads, (unsigned) T), 128, 0, (cudaStream_t) stream>>>(o_lat, (const uint8_t*) v_b, gate,
                                                                                            heads, v, y);
}

}  // namespace basalt::kernels::mla
