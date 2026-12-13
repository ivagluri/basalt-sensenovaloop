// src/models/lfm3/meta.hpp - an lfm3 pack's metadata (LiquidAI LFM3, keys as Liquid's GGUF writes them): validation and
// the shared dense stack's geometry.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/dense/model.hpp"
#include "basalt/model/adapter.hpp"

#include <string>

namespace basalt::models::lfm3 {

inline constexpr const char* kArch = "lfm3";

inline const MetaValue* key(const GgufFile& g, const char* suffix) { return g.get(std::string(kArch) + "." + suffix); }
inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = key(g, suffix);
    return v ? v->u : 0;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch) return "architecture is '" + arch->s + "', this adapter requires 'lfm3'";
    for (const char* k : {"block_count", "embedding_length", "feed_forward_length", "attention.head_count", "attention.key_length",
                          "rope.dimension_count", "shortconv.l_cache", "attention.sliding_window"})
        if (key_u(g, k) == 0) return std::string("missing or zero lfm3.") + k;
    const MetaValue* kv = key(g, "attention.head_count_kv");
    const MetaValue* swa = key(g, "attention.sliding_window_pattern");
    const size_t n = (size_t) key_u(g, "block_count");
    if (!kv || kv->items.size() != n) return "lfm3.attention.head_count_kv: one entry per layer";
    if (!swa || swa->items.size() != n) return "lfm3.attention.sliding_window_pattern: one entry per layer";
    if (!key(g, "rope.freq_base") || !key(g, "rope.freq_base_swa")) return "missing lfm3.rope.freq_base(_swa)";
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

/// Layer kinds from attention.head_count_kv (0: a short convolution) and attention.sliding_window_pattern; every head
/// dimension rotated, theta per kind (rope.freq_base, rope.freq_base_swa).
inline dense::Geometry geometry(const GgufFile& g, std::string& err) {
    dense::Geometry o;
    if (err = validate_meta(g); !err.empty()) return o;
    o.n_layers = (int) key_u(g, "block_count");
    o.n_embd = (int) key_u(g, "embedding_length");
    o.n_ff = (int) key_u(g, "feed_forward_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) o.n_vocab = (int) t->count;
    o.n_head = (int) key_u(g, "attention.head_count");
    o.head_dim = (int) key_u(g, "attention.key_length");
    o.context_length = (int64_t) key_u(g, "context_length");
    if (const MetaValue* e = key(g, "attention.layer_norm_rms_epsilon")) o.eps = (float) e->num();
    o.conv_taps = (int) key_u(g, "shortconv.l_cache");
    o.grid_positions = false;   // an image's rows are text positions (no M-RoPE)
    o.rope.rot = o.rope_window.rot = (int) key_u(g, "rope.dimension_count");
    o.rope.theta = (float) key(g, "rope.freq_base")->num();
    o.rope_window.theta = (float) key(g, "rope.freq_base_swa")->num();
    // the zero-tail partial rotary (partial_rotary_factor): the first `angles` pairs turn, at the whole head's progression
    if (const MetaValue* a = key(g, "rope.angles")) o.rope.angles = (int) a->u;
    if (const MetaValue* a = key(g, "rope.angles_swa")) o.rope_window.angles = (int) a->u;
    if (o.rope.angles < 0 || o.rope.angles > o.rope.rot / 2 || o.rope_window.angles < 0 || o.rope_window.angles > o.rope_window.rot / 2) {
        err = "lfm3.rope.angles(_swa) outside the rotary's pairs";
        return o;
    }
    const MetaValue* kv = key(g, "attention.head_count_kv");
    const MetaValue* swa = key(g, "attention.sliding_window_pattern");
    const int window = (int) key_u(g, "attention.sliding_window");
    for (int il = 0; il < o.n_layers; ++il) {
        const int heads = (int) kv->items[(size_t) il].u;
        const bool sliding = swa->items[(size_t) il].u != 0;
        if (heads > 0 && o.n_kv > 0 && heads != o.n_kv) {
            err = "lfm3: attention layers with different KV head counts";
            return o;
        }
        if (heads > 0) o.n_kv = heads;
        if (sliding && heads == 0) {
            err = "lfm3: a sliding window on a short-convolution layer";
            return o;
        }
        o.kinds.push_back(heads > 0 ? dense::Mixer::Attention : dense::Mixer::ShortConv);
        o.windows.push_back(sliding ? window : 0);
    }
    err = o.check();
    return o;
}

}  // namespace basalt::models::lfm3
