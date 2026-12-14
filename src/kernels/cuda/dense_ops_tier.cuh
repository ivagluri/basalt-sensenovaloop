// src/kernels/cuda/dense_ops_tier.cuh - a decode window's routed experts off the card (dense_ops.hpp tier_ring / tier_merge):
// the hand-off to the host through mapped memory, Gemma 4's (models/gemma4/kernels/glue.cu) for a window of up to kTierRows
// rows and kTierPairs pairs, the experts' input being the layer's normed rows as they are.
#include "basalt/kernels/doorbell.cuh"

namespace basalt::kernels {
namespace {

constexpr int kTierThreads = 256;

// One block: the rows with a pair off the card, then (when any) the ticket, the choices, those rows and the ring.
__global__ void __launch_bounds__(kTierThreads) tier_ring_kernel(const int32_t* __restrict__ ids, int rows, int k,
                                                                 const unsigned long long* __restrict__ tab,
                                                                 const float* __restrict__ x, int width, int layer, float* x_m,
                                                                 int32_t* ids_m, TierBell* bell, uint32_t* seq) {
    __shared__ uint8_t off_row[kTierRows];
    __shared__ int any;
    __shared__ uint32_t stopped;
    const int n = rows * k;
    for (int r = threadIdx.x; r < rows; r += kTierThreads) off_row[r] = 0;
    if (threadIdx.x == 0) any = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += kTierThreads) {
        const int e = ids[i];
        if (e >= 0 && !tab[e]) {
            off_row[i / k] = 1;
            any = 1;
        }
    }
    __syncthreads();
    if (!any) return;
    uint32_t ticket = 0;
    if (threadIdx.x == 0) {
        ticket = *seq + 1;
        if (!ticket) ticket = 1;
        *seq = ticket;
        stopped = doorbell_load_acquire(&bell->abort);
    }
    __syncthreads();
    if (stopped) return;
    for (int i = threadIdx.x; i < n; i += kTierThreads) ids_m[i] = ids[i];
    for (int r = 0; r < rows; ++r)
        if (off_row[r])
            for (int c = threadIdx.x; c < width; c += kTierThreads) x_m[(size_t) r * width + c] = x[(size_t) r * width + c];
    if (threadIdx.x == 0) doorbell_store_relaxed(&bell->ticket, ticket);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) doorbell_store_release(&bell->ring, 1u | (uint32_t) layer << 8 | (uint32_t) rows << 16);
}

// Block p: a pair off the card takes row p of the host's rows once its ticket is done; the card's pairs stay.
__global__ void __launch_bounds__(kTierThreads) tier_merge_kernel(const int32_t* __restrict__ ids,
                                                                  const unsigned long long* __restrict__ tab,
                                                                  const float* host_rows, float* __restrict__ out, int width,
                                                                  TierBell* bell, const uint32_t* seq) {
    const int p = blockIdx.x, e = ids[p];
    if (e < 0 || tab[e]) return;
    __shared__ uint32_t taken;
    if (threadIdx.x == 0) taken = doorbell_spin(&bell->done, *seq, &bell->abort, 8);
    __syncthreads();
    if (!taken) return;
    float* o = out + (size_t) p * width;
    for (int c = threadIdx.x; c < width; c += kTierThreads) o[c] = __ldcv(host_rows + (size_t) p * width + c);
}

}  // namespace

void tier_ring(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* x, int width, int layer,
               float* x_m, int32_t* ids_m, TierBell* bell, uint32_t* seq, void* stream) {
    if (rows <= 0) return;
    if (rows > kTierRows || rows * k > kTierPairs || layer < 0 || layer > 0xff) {
        basalt::log::error("basalt", "tier_ring: %d rows of %d, layer %d", rows, k, layer);
        std::abort();
    }
    tier_ring_kernel<<<1, kTierThreads, 0, (cudaStream_t) stream>>>(ids, rows, k, tab, x, width, layer, x_m, ids_m, bell, seq);
    check("tier_ring");
}

void tier_merge(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* host_rows, float* out, int width,
                TierBell* bell, const uint32_t* seq, void* stream) {
    if (rows <= 0) return;
    if (rows * k > kTierPairs) {
        basalt::log::error("basalt", "tier_merge: %d pairs", rows * k);
        std::abort();
    }
    tier_merge_kernel<<<rows * k, kTierThreads, 0, (cudaStream_t) stream>>>(ids, tab, host_rows, out, width, bell, seq);
    check("tier_merge");
}

}  // namespace basalt::kernels
