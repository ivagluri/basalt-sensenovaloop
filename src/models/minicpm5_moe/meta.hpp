// src/models/minicpm5_moe/meta.hpp - a minicpm5_moe pack's metadata (keys as llama.cpp's minicpm5_moe GGUF writes them):
// validation and the shared dense stack's geometry.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/dense/model.hpp"
#include "basalt/model/adapter.hpp"

#include <string>

namespace basalt::models::minicpm5_moe {

inline constexpr const char* kArch = "minicpm5_moe";
inline constexpr uint64_t kGatingSigmoid = 2;   // llama.cpp's LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID

inline const MetaValue* key(const GgufFile& g, const char* suffix) { return g.get(std::string(kArch) + "." + suffix); }
inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = key(g, suffix);
    return v ? v->u : 0;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch) return "architecture is '" + arch->s + "', this adapter requires 'minicpm5_moe'";
    for (const char* k : {"block_count", "embedding_length", "feed_forward_length", "attention.head_count",
                          "attention.head_count_kv", "attention.key_length", "rope.dimension_count", "expert_count",
                          "expert_used_count", "expert_feed_forward_length", "expert_shared_count"})
        if (key_u(g, k) == 0) return std::string("missing or zero minicpm5_moe.") + k;
    if (!key(g, "rope.freq_base") || !key(g, "expert_weights_scale")) return "missing minicpm5_moe.rope.freq_base or expert_weights_scale";
    if (key_u(g, "expert_gating_func") != kGatingSigmoid) return "minicpm5_moe.expert_gating_func: a sigmoid router (2) only";
    const MetaValue* norm = key(g, "expert_weights_norm");
    if (!norm || norm->u == 0) return "minicpm5_moe.expert_weights_norm: normalised expert weights only";
    if (key_u(g, "expert_shared_count") != 1) return "minicpm5_moe.expert_shared_count: one shared expert only";
    if (key_u(g, "attention.key_length") != key_u(g, "rope.dimension_count")) return "minicpm5_moe: a partial rotary";
    if (!g.get("tokenizer.ggml.tokens")) return "missing tokenizer.ggml.tokens";
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = kArch;
    d.n_layers = (int64_t) key_u(g, "block_count");
    d.n_embd = (int64_t) key_u(g, "embedding_length");
    d.context_length = (int64_t) key_u(g, "context_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    return d;
}

/// Every layer attention (no q/k norm, every head dimension rotated); layer 0 to leading_dense_block_count a dense FFN
/// (feed_forward_length, the dense stack's n_ff), the rest routed experts with a sigmoid-plus-bias router and an ungated
/// shared expert.
inline dense::Geometry geometry(const GgufFile& g, std::string& err) {
    dense::Geometry o;
    if (err = validate_meta(g); !err.empty()) return o;
    o.n_layers = (int) key_u(g, "block_count");
    o.n_embd = (int) key_u(g, "embedding_length");
    o.n_ff = (int) key_u(g, "feed_forward_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) o.n_vocab = (int) t->count;
    o.n_head = (int) key_u(g, "attention.head_count");
    o.n_kv = (int) key_u(g, "attention.head_count_kv");
    o.head_dim = (int) key_u(g, "attention.key_length");
    o.context_length = (int64_t) key_u(g, "context_length");
    if (const MetaValue* e = key(g, "attention.layer_norm_rms_epsilon")) o.eps = (float) e->num();
    o.grid_positions = false;   // text only
    o.rope.rot = (int) key_u(g, "rope.dimension_count");
    o.rope.theta = (float) key(g, "rope.freq_base")->num();
    o.kinds.assign((size_t) o.n_layers, dense::Mixer::Attention);
    o.moe_experts = (int) key_u(g, "expert_count");
    o.moe_used = (int) key_u(g, "expert_used_count");
    o.moe_ff = (int) key_u(g, "expert_feed_forward_length");
    o.moe_shared_ff = (int) (key_u(g, "expert_shared_count") * key_u(g, "expert_feed_forward_length"));
    o.moe_first = (int) key_u(g, "leading_dense_block_count");
    o.moe_sigmoid = true;
    o.moe_scale = (float) key(g, "expert_weights_scale")->num();
    o.moe_shared_gate = false;
    err = o.check();
    return o;
}

}  // namespace basalt::models::minicpm5_moe
