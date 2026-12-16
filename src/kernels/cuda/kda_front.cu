// src/kernels/cuda/kda_front.cu - see kda_front.hpp: the KDA front for one token (conv+SiLU, q/k L2 norm,
// the per-channel decay and beta).
//
// One block per head, one thread per channel. The thread convolves its channel in all three streams (the window is
// the block's shared history of 3 positions plus this token), SiLU's it, and takes the head's L2 sums by warp
// butterfly. Then the gates: the decay is exp(kGateLowerBound * sigmoid(-a[head] * (a + dt))) - the bounded smooth
// form of the reference with a gate lower bound (a = ssm_a = -exp(A_log), per head), beta is sigmoid.
// hc <= 1024 (the model's is 128).
#include "basalt/kernels/kda_front.hpp"

#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

// Token blockIdx.y of a run reads and writes `tok`'s strides past the first token's pointers (all zero for one token).
struct FrontStrides {
    size_t x = 0, hist = 0, a = 0, b = 0, out = 0, beta = 0;
    float* dot = nullptr;   ///< a run's: dot(qn, kn) of each head, the recurrence's fold of it, at beta + n_heads
    /// a batch window's: token t is a row of one of these segments, and the conv's past rows before its segment's first
    /// are the segment's own history, 3 rows `hist_off` floats into its state
    const SegRow* segs = nullptr;
    int n_segs = 0;
    size_t hist_off = 0;
};

// SEGS: a batch window's form (kda_front_segs), compiled apart so a lone run's kernel carries none of it.
template <bool SEGS>
__global__ void kda_front_kernel(const float* __restrict__ x, size_t x_stride, const float* __restrict__ hist,
                                 const float* __restrict__ conv, const float* __restrict__ a, const float* __restrict__ dt,
                                 const float* __restrict__ a_neg, const float* __restrict__ b_raw, float* __restrict__ qn,
                                 float* __restrict__ kn, float* __restrict__ vout, float* __restrict__ g,
                                 float* __restrict__ beta, int hc, FrontStrides tok) {
    const size_t t = blockIdx.y;
    x += t * tok.x;
    hist += t * tok.hist;
    a += t * tok.a;
    b_raw += t * tok.b;
    qn += t * tok.out;
    kn += t * tok.out;
    vout += t * tok.out;
    g += t * tok.out;
    beta += t * tok.beta;
    const int head = blockIdx.x, ch = threadIdx.x;
    const int c = head * hc + ch;
    const int n = gridDim.x * hc;

    // the conv's 3 past rows, oldest first: rows of the whole 3-stream token (3n values)
    const float* past[3] = {hist, hist + (size_t) 3 * n, hist + (size_t) 6 * n};
    float* own_hist = nullptr;   // a one-row segment's history, moved on its row in place
    if (SEGS) {
        int k = 0;
        while (k + 1 < tok.n_segs && (int) t >= tok.segs[k + 1].row0) ++k;
        const SegRow sg = tok.segs[k];
        const int p = (int) t - sg.row0;   // the token's row in its segment
        float* sh = sg.gdn + tok.hist_off;
        if (sg.tree_parent != nullptr) {   // a tree: the taps are the node's ancestors, then the history's newest rows
            int anc = p, gone = 0;
#pragma unroll
            for (int d = 1; d <= 3; ++d) {
                if (anc >= 0) anc = sg.tree_parent[anc];
                if (anc >= 0) past[3 - d] = x - (size_t) (p - anc) * tok.x;
                else past[3 - d] = sh + (size_t) (2 - gone++) * 3 * n;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 3; ++j)   // tap j is the segment's row p - 3 + j, or its history's row p + j before the segment
                past[j] = p - 3 + j >= 0 ? x - (size_t) (3 - j) * tok.x : sh + (size_t) (p + j) * 3 * n;
        }
        if (sg.n == 1) own_hist = sh;
    }

    float y[3];
#pragma unroll
    for (int s = 0; s < 3; ++s) {  // q, k, v: causal width-4 conv over [hist(3) | x], then SiLU. Each stream is
        const float* xs = x + (size_t) s * x_stride;   // n channels; conv taps stride by n (the GGUF's [4, 1,
        const float* wv = conv + (size_t) s * 4 * n;   // channels] layout).
        const float h0 = past[0][(size_t) s * n + c], h1 = past[1][(size_t) s * n + c], h2 = past[2][(size_t) s * n + c];
        float acc = wv[3 * n + c] * xs[c];  // tap 3 is the current token
        acc = fmaf(wv[2 * n + c], h2, acc);
        acc = fmaf(wv[1 * n + c], h1, acc);
        acc = fmaf(wv[0 * n + c], h0, acc);
        y[s] = acc / (1.0f + expf(-acc));  // SiLU
        if (SEGS && own_hist != nullptr) {   // (this thread alone reads and writes its channel of the segment's history)
            own_hist[(size_t) s * n + c] = h1;
            own_hist[(size_t) 3 * n + (size_t) s * n + c] = h2;
            own_hist[(size_t) 6 * n + (size_t) s * n + c] = xs[c];
        }
    }

    // the head's L2 sums, folded in warp butterfly order
    float sq = y[0] * y[0], sk = y[1] * y[1];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sq += __shfl_down_sync(0xffffffffu, sq, o);
        sk += __shfl_down_sync(0xffffffffu, sk, o);
    }
    __shared__ float ssum_q[32], ssum_k[32], snorm_q, snorm_k;
    const int lane = ch & 31, warp = ch >> 5;
    const int nwarps = (hc + 31) >> 5;
    if (lane == 0) { ssum_q[warp] = sq; ssum_k[warp] = sk; }
    __syncthreads();
    if (ch == 0) {
        float aq = 0.0f, ak = 0.0f;
        for (int w = 0; w < nwarps; ++w) { aq += ssum_q[w]; ak += ssum_k[w]; }
        // the FLA l2norm: x / sqrt(sum + kL2Eps) - the epsilon is inside the root (modeling_kimi_linear.l2norm)
        snorm_q = rsqrtf(aq + kL2Eps);
        snorm_k = rsqrtf(ak + kL2Eps);
    }
    __syncthreads();
    const float qscale = rsqrtf((float) hc);
    qn[c] = y[0] * snorm_q * qscale;
    kn[c] = y[1] * snorm_k;
    vout[c] = y[2];

    // the reference's bounded decay with a gate lower bound (llama.cpp glm5-next): g = lb * sigmoid(-(ssm_a * S))
    // with S = a + dt and ssm_a = -exp(A_log), so the exponent argument is exp(A_log) * S
    const float gr = kGateLowerBound * sigmoid_f(-(a_neg[head] * (a[c] + dt[c])));
    g[c] = expf(gr);
    if (ch == 0) beta[head] = sigmoid_f(b_raw[head]);
    if (tok.dot) {
        // the head's dot(q, k) the step folds first - thread 0, ascending, the values it reads back from memory - taken
        // here, where nothing waits on it
        __syncthreads();
        if (ch == 0) {
            const float* qh = qn + (size_t) head * hc;
            const float* kh = kn + (size_t) head * hc;
            float acc = 0.0f;
            for (int j = 0; j < hc; ++j) acc = fmaf(qh[j], kh[j], acc);
            tok.dot[t * tok.out + head] = acc;
        }
    }
}

// a conv history [3][c] moved on n rows: the last 3 of [history | rows]. A thread a channel, ascending, so each value is
// read before its place is written.
__global__ void kda_hist_shift_kernel(float* __restrict__ hist, const float* __restrict__ rows, int n, int c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c) return;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int from = j + n;
        hist[(size_t) j * c + i] = from < 3 ? hist[(size_t) from * c + i] : rows[(size_t) (from - 3) * c + i];
    }
}

// block (chunk of a row's values, segment): the segment's rows' fronts, then their q|k|v rows, to its own store
__global__ void kda_keep_segs_kernel(const SegRow* __restrict__ segs, const SegDst* __restrict__ dst, size_t off,
                                     const float* __restrict__ fronts, const float* __restrict__ x, int front, int c) {
    const SegRow sg = segs[blockIdx.y];
    if (sg.n <= 1) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < front) {
        const float* f = fronts + (size_t) sg.row0 * front + i;
        float* o = dst[blockIdx.y].h + off + i;
        for (int j = 0; j < sg.n; ++j) o[(size_t) j * front] = f[(size_t) j * front];
    } else if (i < front + c) {
        const float* r = x + (size_t) sg.row0 * c + (i - front);
        float* o = dst[blockIdx.y].qkv + off + (i - front);
        for (int j = 0; j < sg.n; ++j) o[(size_t) j * c] = r[(size_t) j * c];
    }
}

}  // namespace

void kda_keep_segs(const SegRow* segs, const SegDst* dst, int n_segs, size_t off, const float* fronts, const float* x,
                   int n_heads, int hc, cudaStream_t stream) {
    if (n_segs <= 0 || n_heads <= 0 || hc <= 0) return;
    const int n = n_heads * hc, front = 4 * n + 2 * n_heads, c = 3 * n;
    kda_keep_segs_kernel<<<dim3((unsigned) ((front + c + 255) / 256), (unsigned) n_segs), 256, 0, stream>>>(segs, dst, off, fronts, x,
                                                                                                         front, c);
}

void kda_hist_shift(float* hist, const float* rows, int n, int c, cudaStream_t stream) {
    if (n <= 0 || c <= 0) return;
    kda_hist_shift_kernel<<<(c + 255) / 256, 256, 0, stream>>>(hist, rows, n, c);
}

void kda_front_segs(const float* x, const SegRow* segs, int n_segs, size_t hist_off, const float* conv, const float* a,
                    const float* dt, const float* a_neg, const float* b_raw, float* fronts, int rows, int n_heads, int hc,
                    cudaStream_t stream) {
    if (rows <= 0 || n_segs <= 0 || n_heads <= 0 || hc <= 0 || hc > 1024) return;
    const size_t n = (size_t) n_heads * hc, row = 3 * n, front = 4 * n + 2 * (size_t) n_heads;
    FrontStrides tok;
    tok.x = row;
    tok.a = n;
    tok.b = (size_t) n_heads;
    tok.out = front;
    tok.beta = front;
    tok.dot = fronts + 4 * n + (size_t) n_heads;
    tok.segs = segs;
    tok.n_segs = n_segs;
    tok.hist_off = hist_off;
    kda_front_kernel<true><<<dim3((unsigned) n_heads, (unsigned) rows), hc, 0, stream>>>(
        x, n, x, conv, a, dt, a_neg, b_raw, fronts, fronts + n, fronts + 2 * n, fronts + 3 * n, fronts + 4 * n, hc, tok);
}

void kda_front(const float* x, size_t x_stride, const float* hist, const float* conv, const float* a, const float* dt,
               const float* a_neg, const float* b_raw, float* qn, float* kn, float* vout, float* g, float* beta,
               int n_heads, int hc, cudaStream_t stream) {
    if (n_heads <= 0 || hc <= 0 || hc > 1024) return;
    kda_front_kernel<false><<<n_heads, hc, 0, stream>>>(x, x_stride, hist, conv, a, dt, a_neg, b_raw, qn, kn, vout, g, beta,
                                                 hc, FrontStrides{});
}

void kda_front_rows(const float* ext, const float* conv, const float* a, const float* dt, const float* a_neg,
                    const float* b_raw, float* fronts, int rows, int n_heads, int hc, cudaStream_t stream) {
    if (rows <= 0 || n_heads <= 0 || hc <= 0 || hc > 1024) return;
    const size_t n = (size_t) n_heads * hc, row = 3 * n, front = 4 * n + 2 * (size_t) n_heads;
    FrontStrides tok;
    tok.x = row;
    tok.hist = row;
    tok.a = n;
    tok.b = (size_t) n_heads;
    tok.out = front;
    tok.beta = front;
    tok.dot = fronts + 4 * n + (size_t) n_heads;
    kda_front_kernel<false><<<dim3((unsigned) n_heads, (unsigned) rows), hc, 0, stream>>>(
        ext + 3 * row, n, ext, conv, a, dt, a_neg, b_raw, fronts, fronts + n, fronts + 2 * n, fronts + 3 * n,
        fronts + 4 * n, hc, tok);
}

}  // namespace basalt::kernels
