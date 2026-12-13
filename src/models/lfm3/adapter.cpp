// src/models/lfm3/adapter.cpp - LiquidAI LFM3: gated short convolutions and attention (over the whole context or a
// sliding window) with sandwich norms, on the shared dense stack. Its own adapter (tokenizer, tokens, flags); the pack is
// loaded by the dense stack's loader (qwen35's Loaded) with this model's geometry.
//
//   - the pre-tokenizer is lfm2 (llama.cpp's LLAMA_VOCAB_PRE_TYPE_LFM2): the glm4 split, with ignore_merges
//   - up to 64 running requests (the dense stack's batch windows run short convolutions and windowed attention)
//   - no drafter, so no speculative decoding; one card
#include "models/lfm3/adapter.hpp"

#include "basalt/program/glm_forms.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "models/lfm3/meta.hpp"
#include "models/qwen35/loaded.hpp"

namespace basalt::models::lfm3 {
namespace {

dense::Geometry pack_geometry(const GgufFile& g, std::string& err) { return geometry(g, err); }

const qwen35::Variant kVariant = [] {
    qwen35::Variant v;
    v.arch = kArch;
    v.pretok = {"lfm2", program::tokenizer::pretok_glm4, true};
    v.mtp_spec = 0;
    v.one_card = true;
    v.projector = "lfm3_vl";
    v.decode_planes = true;   // a small model: its Q8_0 weights twice cost little and decode reads them at the window gemm's speed
    v.validate = validate_meta;
    v.geometry = pack_geometry;
    return v;
}();

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<qwen35::Loaded>(&kVariant); }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "qwen"}; }
    PreTokenizer pretokenizer() const override { return kVariant.pretok; }
    model::TokenNames token_names() const override {
        return {{"<|endoftext|>", "<|im_end|>"}, "<|im_start|>", "<|image|>", "<|video|>", "assistant", "system"};
    }
    program::grammar::ToolForm tool_form() const override { return program::qwen_tool_form(); }
    // with the KV pool the slots are state slots (conv histories), their windows packed into batch windows, as qwen35's
    int max_slots() const override { return 64; }
    int quality_window() const override { return 0; }
    bool pooled_slots(const program::CommonOptions& o) const override { return o.kv_resident == 0; }
    bool reads_beside(const program::CommonOptions&) const override { return true; }
    program::GpuModes gpu_modes() const override { return program::GpuModes{0, 0, 0}; }
    int planned_spec(const program::CommonOptions&) const override { return 0; }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (!o.kv.empty() && o.kv != "fp16" && o.kv != "int8") {
            basalt::log::error("basalt lfm3", "--kv %s: fp16 (the default) or int8", o.kv.c_str());
            return 2;
        }
        // no drafter: --spec only sizes the windows a caller fills itself (basalt-bench's KLD gate verifies rows in windows)
        if (o.spec_given && (o.spec < 0 || o.spec > 16)) {
            basalt::log::error("basalt lfm3", "--spec %d: 0 to 16 rows a window (the model has no drafter)", o.spec);
            return 2;
        }
        if (!o.spec_given) o.spec = 0;
        return std::nullopt;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::lfm3
