// src/models/ling3/meta.hpp - a ling3 pack's metadata (keys as llama.cpp's bailingmoe3 GGUF writes them, tools/convert/
// checkpoint_ling3.py): validation and the shared dense stack's geometry.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/dense/model.hpp"
#include "basalt/model/adapter.hpp"

#include <string>
#include <utility>

namespace basalt::models::ling3 {

inline constexpr const char* kArch = "ling3";
inline constexpr uint64_t kGatingSigmoid = 2;   // llama.cpp's LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID

inline const MetaValue* key(const GgufFile& g, const char* suffix) { return g.get(std::string(kArch) + "." + suffix); }
inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = key(g, suffix);
    return v ? v->u : 0;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch) return "architecture is '" + arch->s + "', this adapter requires 'ling3'";
    if (!key(g, "attention.q_lora_rank")) return "missing ling3.attention.q_lora_rank";   // 0: no query rank (Ling 3.2)
    for (const char* k : {"block_count", "embedding_length", "feed_forward_length", "attention.head_count",
                          "attention.kv_lora_rank", "attention.key_length_mla",
                          "attention.value_length_mla", "rope.dimension_count", "ssm.conv_kernel", "kda.head_dim",
                          "expert_count", "expert_used_count", "expert_group_count", "expert_group_used_count",
                          "expert_feed_forward_length", "expert_shared_count", "leading_dense_block_count"})
        if (key_u(g, k) == 0) return std::string("missing or zero ling3.") + k;
    for (const char* k : {"rope.freq_base", "expert_weights_scale", "kda.gate_lower_bound", "attention.layer_norm_rms_epsilon"})
        if (!key(g, k)) return std::string("missing ling3.") + k;
    if (key_u(g, "expert_gating_func") != kGatingSigmoid) return "ling3.expert_gating_func: a sigmoid router (2) only";
    const MetaValue* norm = key(g, "expert_weights_norm");
    if (!norm || norm->u == 0) return "ling3.expert_weights_norm: normalised expert weights only";
    if (key_u(g, "expert_shared_count") != 1) return "ling3.expert_shared_count: one shared expert only";
    const MetaValue* kinds = key(g, "attention.head_count_kv");
    if (!kinds || kinds->items.size() != key_u(g, "block_count")) return "ling3.attention.head_count_kv: one entry a layer (1 MLA, 0 KDA)";
    if (!g.get("tokenizer.ggml.tokens")) return "missing tokenizer.ggml.tokens";
    for (const char* k : {"swiglu_clamp_exp", "swiglu_clamp_shexp"})
        if (const MetaValue* v = key(g, k); v && v->items.size() != key_u(g, "block_count"))
            return std::string("ling3.") + k + ": one limit a layer";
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

/// The layers KDA or MLA by attention.head_count_kv (1: MLA); the KDA state in the GDN fields (kda.head_dim wide heads, as
/// many key as value heads, ssm.conv_kernel taps); layer 0 to leading_dense_block_count a dense FFN, the rest routed experts
/// with a group-limited sigmoid-plus-bias router and an ungated shared expert.
inline dense::Geometry geometry(const GgufFile& g, std::string& err) {
    dense::Geometry o;
    if (err = validate_meta(g); !err.empty()) return o;
    o.n_layers = (int) key_u(g, "block_count");
    o.n_embd = (int) key_u(g, "embedding_length");
    o.n_ff = (int) key_u(g, "feed_forward_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) o.n_vocab = (int) t->count;
    o.n_head = (int) key_u(g, "attention.head_count");
    o.context_length = (int64_t) key_u(g, "context_length");
    o.eps = (float) key(g, "attention.layer_norm_rms_epsilon")->num();
    o.grid_positions = false;   // text only (Ling 3.2: images, set with the mRoPE map below)
    const MetaValue* kinds = key(g, "attention.head_count_kv");
    o.kinds.resize((size_t) o.n_layers);
    for (int il = 0; il < o.n_layers; ++il)
        o.kinds[(size_t) il] = kinds->items[(size_t) il].u ? dense::Mixer::Mla : dense::Mixer::Kda;
    // KDA
    o.gdn_state = (int) key_u(g, "kda.head_dim");
    o.gdn_k_heads = o.gdn_v_heads = o.n_head;
    o.gdn_conv = (int) key_u(g, "ssm.conv_kernel");
    o.kda_lower_bound = (float) key(g, "kda.gate_lower_bound")->num();
    // MLA
    o.mla_q_rank = (int) key_u(g, "attention.q_lora_rank");
    o.mla_kv_rank = (int) key_u(g, "attention.kv_lora_rank");
    o.mla_rope = (int) key_u(g, "rope.dimension_count");
    o.mla_nope = (int) key_u(g, "attention.key_length_mla") - o.mla_rope;
    o.mla_v = (int) key_u(g, "attention.value_length_mla");
    o.mla_theta = (float) key(g, "rope.freq_base")->num();
    // the mRoPE split [T, H, W, 0] (Ling 3.2): the checkpoint's map puts H and W, interleaved, in the first H + W pairs
    if (const MetaValue* sec = key(g, "rope.dimension_sections"); sec && sec->items.size() >= 3)
        o.mla_mrope_hw = (int) (sec->items[1].u + sec->items[2].u);
    // images (Ling 3.2's vision tower) at the checkpoint's centred grid positions; text only otherwise
    o.grid_positions = o.grid_centred = o.mla_mrope_hw > 0;
    // the run's rotary settings (rope scaling, the longest context) read the dense stack's rope: MLA's
    o.rope.rot = o.mla_rope;
    o.rope.theta = o.mla_theta;
    // experts
    o.moe_experts = (int) key_u(g, "expert_count");
    o.moe_used = (int) key_u(g, "expert_used_count");
    o.moe_groups = (int) key_u(g, "expert_group_count");
    o.moe_groups_used = (int) key_u(g, "expert_group_used_count");
    o.moe_ff = (int) key_u(g, "expert_feed_forward_length");
    o.moe_shared_ff = (int) (key_u(g, "expert_shared_count") * key_u(g, "expert_shared_feed_forward_length"));
    o.moe_first = (int) key_u(g, "leading_dense_block_count");
    o.moe_sigmoid = true;
    o.moe_scale = (float) key(g, "expert_weights_scale")->num();
    o.moe_shared_gate = false;
    // Ling 3.2: SwiGLU limits a layer, applied after the activation (the converter's swiglu_clamp_exp / _shexp)
    for (auto [k, v] : {std::pair{"swiglu_clamp_exp", &o.exp_limit}, std::pair{"swiglu_clamp_shexp", &o.shexp_limit}})
        if (const MetaValue* a = key(g, k))
            for (const MetaValue& x : a->items) v->push_back((float) x.num());
    err = o.check();
    return o;
}

}  // namespace basalt::models::ling3
