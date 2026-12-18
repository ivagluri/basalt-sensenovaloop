// src/models/qwen35/adapter.hpp - the qwen35 (Qwen3.5-family dense hybrid) adapter.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/dense/model.hpp"
#include "basalt/model/adapter.hpp"

#include <memory>
#include <string>

namespace basalt::models::qwen35 {
std::unique_ptr<model::ModelAdapter> make_adapter();
/// The routed-expert variant (`qwen35moe`: the same hybrid layers with a routed-expert FFN), registered as `qwen35moe` from this library.
std::unique_ptr<model::ModelAdapter> make_moe_adapter();

/// A model on the qwen35 layers (the pack's tensors and keys named as qwen35's, its keys under its own `<arch>.` prefix) that
/// its own library registers through this adapter: what differs from qwen35's.  The adapter keeps the pointer.
struct Variant {
    const char* arch = "";                            ///< general.architecture
    model::ModelAdapter::PreTokenizer pretok;
    int mtp_spec = 16;                                ///< the default window with the pack's MTP layer
    bool one_card = false;                            ///< no gpu-mode peer or split
    const char* projector = "qwen3vl_merger";         ///< the vision/mmproj section's clip.projector_type
    bool decode_planes = false;                       ///< dense::Options::decode_planes
    /// The routed experts where core::ExpertTier keeps them (dense::TierExperts): the main card's slots, pinned RAM and a
    /// second card in gpu-mode peer, in place of one allocation on the main card.
    bool tier = false;
    bool moe = false;                                 ///< routed experts (the qwen35moe layout: experts sections, _shexp tensors)
    bool no_qk_norm = false;                          ///< attention without q/k norms (no attn_q_norm / attn_k_norm)
    bool byte_fallback_text = false;                  ///< grammar::ToolForm::byte_fallback_text
    /// A block drafter that attends the whole context keeps its cells by position (dense::Options::drafter_cells).
    bool drafter_cells = false;
    /// The --kv formats, default first, when they are not qwen35's (ModelAdapter::kv_formats); empty: qwen35's.
    model::KvFormats kv;
    std::string (*validate)(const GgufFile&) = nullptr;
    /// The dense stack's geometry from the pack (qwen35's geometry() and what the variant lays over it); empty err when whole.
    dense::Geometry (*geometry)(const GgufFile&, std::string& err) = nullptr;
};
std::unique_ptr<model::ModelAdapter> make_variant_adapter(const Variant* v);
}  // namespace basalt::models::qwen35
