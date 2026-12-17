// src/dense/geometry.cpp - the dense stack's geometry: its layer counts and the checks a model's geometry must pass.
#include "internal.hpp"

#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/kda_front.hpp"
#include "basalt/kernels/short_conv.hpp"

#include <algorithm>

namespace basalt::dense {

int Geometry::gdn_layers() const { return (int) std::count(kinds.begin(), kinds.end(), Mixer::Gdn); }
int Geometry::attn_layers() const { return (int) std::count(kinds.begin(), kinds.end(), Mixer::Attention); }
int Geometry::short_conv_layers() const { return (int) std::count(kinds.begin(), kinds.end(), Mixer::ShortConv); }
int Geometry::kda_layers() const { return (int) std::count(kinds.begin(), kinds.end(), Mixer::Kda); }
int Geometry::mla_layers() const { return (int) std::count(kinds.begin(), kinds.end(), Mixer::Mla); }
bool Geometry::attn_windowed() const {
    return attn_layers() > 0 && (head_dim != 256 || std::any_of(windows.begin(), windows.end(), [](int w) { return w > 0; }));
}

std::string Geometry::check() const {
    if ((int) kinds.size() != n_layers || n_layers <= 0) return "the layer kinds do not cover the layers";
    if (norm_before != -1 && (physical.empty() || norm_before <= 0 || norm_before >= n_layers || hc_streams))
        return "intermediate output norm requires an interior visit of a single-stream loop";
    if (!gated_attention && !attn_windowed()) return "ungated attention requires the windowed attention path";
    if (!physical.empty()) {
        if ((int) physical.size() != n_layers) return "the loop's plan does not cover the layer visits";
        std::vector<char> run((size_t) n_layers, 0);
        for (size_t il = 0; il < physical.size(); ++il) {
            const int p = physical[il];
            if (p < 0 || p >= n_layers) return "the loop's plan names a layer out of range";
            run[(size_t) p] = 1;
            if (kinds[il] != stored_kind(p)) return "the loop's plan runs a layer as two kinds";
        }
        if (std::count(run.begin(), run.end(), 1) != stored_layers()) return "the loop's plan leaves a stored layer unrun";
    }
    if (hc_streams != 0 && (hc_streams != 2 || hc_iters < 1 || !(hc_pre_scale > 0.0f) || n_embd % 8 || hc_begin < 0 ||
                            hc_begin >= hc_end || hc_end > stored_layers()))
        return "hyper-connections: two streams over a range of the stored layers only";
    if ((hc_streams || !physical.empty()) && moe_experts > 0) return "a loop or hyper-connections run on the dense FFN only";
    if (n_embd % 256 || n_ff % 256) return "widths must be whole 256-value blocks";
    if (attn_layers() > 0) {
        if (head_dim != 256 && head_dim != 128) return "attention heads must be 128 or 256 wide";
        if (n_kv <= 0 || n_head % n_kv || n_head / n_kv > kernels::kGqaMaxGroup) return "attention head grouping not supported";
        if (rope.rot <= 0 || rope.rot > head_dim || rope.rot % 2 || rope.rot / 2 > 64) return "rotary width not supported";
    }
    if (!windows.empty()) {
        if ((int) windows.size() != n_layers) return "the sliding windows do not cover the layers";
        for (int il = 0; il < n_layers; ++il)
            if (windows[(size_t) il] < 0 || (windows[(size_t) il] > 0 && kinds[(size_t) il] != Mixer::Attention))
                return "a sliding window on a layer that is not attention";
        if (attn_windowed() && (rope_window.rot <= 0 || rope_window.rot > head_dim || rope_window.rot % 2 || rope_window.rot / 2 > 64))
            return "the sliding-window layers' rotary width is not supported";
    }
    if (short_conv_layers() > 0) {
        if (conv_taps < 2 || conv_taps > kernels::kShortConvMaxTaps) return "a short convolution of 2-8 taps only";
        if (hc_streams || !physical.empty() || moe_experts > 0) return "short convolutions run without loops, hyper-connections or experts";
    }
    if (moe_experts > 0 && (moe_used <= 0 || moe_used > moe_experts || moe_used > 16 || moe_experts > 512 || moe_ff % 64 || n_embd % 64))
        return "routed experts: used 1-16 of at most 512, widths in 64-value blocks";
    if (moe_experts > 0 && moe_sigmoid && (moe_shared_gate || moe_experts % 32 || !(moe_scale > 0.0f)))
        return "a sigmoid router: its logits alone (no shared expert gate row), experts in 32s, a positive scale";
    if (moe_experts > 0 && !moe_sigmoid && moe_scale != 1.0f) return "a softmax router's weights are not scaled";
    if (moe_experts > 0 && (moe_first < 0 || moe_first >= n_layers)) return "the first routed-expert layer is out of range";
    for (const std::vector<float>* v : {&exp_limit, &shexp_limit})
        if (!v->empty() && ((int) v->size() != n_layers || moe_experts <= 0 ||
                            std::any_of(v->begin(), v->end(), [](float x) { return !(x >= 0.0f); })))
            return "SwiGLU limits: one non-negative value a layer, with routed experts";
    if (moe_experts > 0 && (moe_shared_ff < 0 || moe_shared_ff > n_ff || moe_shared_ff % 64))
        return "the shared expert at most the dense FFN's width, in 64-value blocks";
    if (gdn_layers() > 0) {
        if (!kernels::gdn_prompt_supported(gdn_state, gdn_k_heads, gdn_v_heads, gdn_conv)) return "GDN geometry not supported";
        if (!kernels::dec_gdn_rec_supported(n_embd)) return "GDN window kernel not built for this width";
    }
    if (moe_groups != 1 || moe_groups_used != 1) {
        if (moe_experts <= 0 || !moe_sigmoid || moe_groups < 2 || moe_experts % moe_groups || moe_experts / moe_groups < 2 ||
            moe_groups_used < 1 || moe_groups_used > moe_groups || moe_used > moe_experts / moe_groups * moe_groups_used)
            return "group-limited routing: a sigmoid router, groups of at least two experts that hold the experts used";
    }
    if (kda_layers() > 0) {
        if (gdn_layers() > 0) return "a model of GDN and KDA layers both";
        if (gdn_state != 128 || gdn_k_heads != gdn_v_heads || gdn_v_heads <= 0 || gdn_conv != 4 ||
            kda_lower_bound != kernels::kGateLowerBound)
            return "KDA: heads of 128 (as many key as value heads), four conv taps and the decay bound the kernels are built for";
        if (hc_streams || !physical.empty()) return "KDA layers run without loops or hyper-connections";
    }
    if (mla_layers() > 0) {
        if (attn_layers() > 0) return "a model of attention and MLA layers both";
        if (mla_mrope_hw < 0 || mla_mrope_hw > mla_rope / 2) return "MLA: an mRoPE map of more pairs than the rope has";
        if (mla_kv_rank != 512 || mla_rope != 64 || mla_nope <= 0 || mla_nope % 32 || mla_v <= 0 || mla_v % 32 || n_head <= 0 ||
            mla_q_rank < 0 || mla_q_rank % 32 || !(mla_theta > 0.0f))
            return "MLA: a 512-wide latent and 64 rotated dims (the latent kernels'), head dims in 32s";
        if (!windows.empty() || hc_streams || !physical.empty()) return "MLA layers run without sliding windows, loops or hyper-connections";
    }
    return {};
}

}  // namespace basalt::dense
