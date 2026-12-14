// Nanbeige 4.2 and 4.3 share the same physical stack and loop schedule.
#pragma once

#include "models/qwen35/meta.hpp"

namespace basalt::models::nanbeige {

inline constexpr const char* kArch = "nanbeige";

inline std::string validate_meta(const GgufFile& g) {
    using qwen35::key_u;
    if (qwen35::arch_of(g) != kArch) return "expected a nanbeige pack";
    if (key_u(g, "block_count") != 22 || key_u(g, "loop_count") != 2)
        return "nanbeige requires two passes over 22 stored layers";
    if (key_u(g, "embedding_length") != 3072 || key_u(g, "feed_forward_length") != 10752 ||
        key_u(g, "attention.head_count") != 48 || key_u(g, "attention.head_count_kv") != 8 ||
        key_u(g, "attention.key_length") != 128 || key_u(g, "attention.value_length") != 128 ||
        key_u(g, "rope.dimension_count") != 128)
        return "unsupported nanbeige geometry";
    const auto* theta = qwen35::key(g, "rope.freq_base");
    const auto* eps = qwen35::key(g, "attention.layer_norm_rms_epsilon");
    const auto ctx = key_u(g, "context_length");
    if (!theta || !((ctx == 524288 && theta->num() == 120000000) || (ctx == 262144 && theta->num() == 70000000)))
        return "unsupported nanbeige context and rotary base";
    if (!eps || (float) eps->num() != 1e-5f) return "unsupported nanbeige RMS epsilon";
    const auto* tokens = g.get("tokenizer.ggml.tokens");
    if (!tokens || tokens->count != 166144) return "expected 166144 nanbeige vocabulary rows";
    return {};
}

inline dense::Geometry geometry(const GgufFile& g, std::string& err) {
    dense::Geometry o;
    if (err = validate_meta(g); !err.empty()) return o;
    using qwen35::key_u;
    const auto d = qwen35::describe_meta(g);
    o.n_embd = (int) d.n_embd;
    o.n_vocab = (int) d.n_vocab;
    o.context_length = d.context_length;
    o.n_ff = (int) key_u(g, "feed_forward_length");
    o.n_head = (int) key_u(g, "attention.head_count");
    o.n_kv = (int) key_u(g, "attention.head_count_kv");
    o.head_dim = (int) key_u(g, "attention.key_length");
    o.gated_attention = false;
    o.grid_positions = false;
    o.rope.rot = o.head_dim;
    o.rope.theta = (float) qwen35::key(g, "rope.freq_base")->num();
    o.eps = (float) qwen35::key(g, "attention.layer_norm_rms_epsilon")->num();
    o.kinds.assign((size_t) d.n_layers, dense::Mixer::Attention);
    o.norm_before = (int) d.n_layers;
    o.repeat_layers(0, (int) d.n_layers, (int) key_u(g, "loop_count"));
    err = o.check();
    return o;
}

}  // namespace basalt::models::nanbeige
