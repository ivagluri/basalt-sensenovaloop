// src/dense/chunk_experts.hpp - a prompt chunk's routed experts as two FP4 block-scaled products: the gate/up with the
// tail-scaled SwiGLU (and an after-activation limit), its rows rounded to FP4 by expert tile, then the down into FP16
// pair rows. The main card (forward_ops.hpp moe_apply) and a second card's share of a layer (tier_peer.cpp) run these
// same products on the same token planes, so a pair's bits do not depend on which card computed it.
#pragma once

#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/prefill/moe_fp4.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::dense {

struct ChunkExperts {
    int H = 0, F = 0, E = 0;               ///< hidden, an expert's width, the layer's experts
    float limit = 0.0f;                    ///< the SwiGLU limit after the activation (Ling 3.2), 0: none
    const unsigned long long* blobs = nullptr;   ///< expert j's blob at blobs[j] (device), or else at base + j * stride
    const uint8_t* base = nullptr;
    size_t stride = 0;
    const void* a4x = nullptr;             ///< the chunk's token planes (quantize_tokens, two terms) and their scales
    const float* gsx = nullptr;
    const int32_t* bounds = nullptr;       ///< [E + 1] each expert's first entry; entry i reads token row tok[i]
    const int32_t* tok = nullptr;
    int tokens = 0;
    int64_t pairs = 0;                     ///< entries at most (the products' grid)
    int32_t *tile_off = nullptr, *blk_off = nullptr;   ///< [E + 1] each, written here
    uint16_t* h16 = nullptr;               ///< [pairs][F] the SwiGLU rows
    void* a4h = nullptr;                   ///< and their FP4 planes and scales
    float* gsh = nullptr;
    uint16_t* y = nullptr;                 ///< entry i's row at y row dst_ids[i] (null: i)
    const int32_t* dst_ids = nullptr;
};

inline void chunk_experts(const ChunkExperts& c, cudaStream_t s) {
    namespace fp4 = prefill::fp4;
    fp4::plan_blocks(c.bounds, c.E, c.tile_off, c.blk_off, s);
    fp4::Product p;
    p.blobs = c.blobs;
    p.base = c.base;
    p.stride = c.stride;
    p.blk_off = c.blk_off;
    p.blocks = fp4::max_blocks(c.pairs, c.E);
    p.n = c.E;
    p.w_rows = 2 * c.F;
    p.w_cols = c.H;
    p.a4 = c.a4x;
    p.gs = c.gsx;
    p.bounds = c.bounds;
    p.ids = c.tok;
    p.tokens = c.tokens;
    p.swiglu = true;   // each NVFP4 blob ends in its {s_gate, s_up, s_down, 0}: the SwiGLU applies them
    p.swiglu_limit = c.limit;
    p.swiglu_after = c.limit > 0.0f;
    p.tail_off = kernels::moe::tail_offset(c.H, c.F);
    p.dst_f16 = c.h16;
    p.ld_dst = c.F;
    p.two = true;
    fp4::run(p, s);
    fp4::quantize_f16(c.h16, c.bounds, c.tile_off, c.E, c.a4h, c.gsh, c.F, c.F, c.pairs, s);
    fp4::Product d = p;
    d.swiglu = false;
    d.ids = nullptr;
    d.w_off = 2 * (size_t) c.F * ((size_t) c.H / 64 * 36);
    d.w_rows = c.H;
    d.w_cols = c.F;
    d.a4 = c.a4h;
    d.gs = c.gsh;
    d.tile_off = c.tile_off;
    d.dst_f16 = c.y;   // the pairs' rows as FP16, half the traffic of the combine's reads
    d.dst = nullptr;
    d.dst_ids = c.dst_ids;
    d.ld_dst = c.H;
    fp4::run(d, s);
}

}  // namespace basalt::dense
