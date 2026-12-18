// src/models/ling3/adapter.cpp - inclusionAI's Ling 3.0 hybrid (Ling-3.0-tiny): Kimi delta attention layers with a latent
// attention layer every fourth, a dense first FFN, then routed experts under a group-limited sigmoid router, on the shared
// dense stack. Its own adapter (tokenizer, tokens, flags); the pack is loaded by the dense stack's loader (qwen35's Loaded)
// with this model's geometry.
//
//   - the pre-tokenizer is Qwen2's split (the checkpoint's tokenizer.json writes it with possessive quantifiers, which split
//     the same text the same way); no NFC normaliser, as for the Qwen models
//   - the routed experts where core::ExpertTier keeps them (the card, pinned RAM, a second card in gpu-mode peer)
//   - FP16 latent cells
//   - drafting: inclusionAI's UBTree drafter when the pack carries it (dflash.*): a tree of --spec nodes a window
#include "models/ling3/adapter.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "models/ling3/meta.hpp"
#include "models/qwen35/loaded.hpp"

namespace basalt::models::ling3 {
namespace {

dense::Geometry pack_geometry(const GgufFile& g, std::string& err) { return geometry(g, err); }

const qwen35::Variant kVariant = [] {
    qwen35::Variant v;
    v.arch = kArch;
    v.pretok = {"qwen2", program::tokenizer::pretok_qwen2};
    v.mtp_spec = 0;
    v.moe = true;
    v.tier = true;
    v.drafter_cells = true;   // the UBTree drafter's cells from the KV pool, parked with the conversation's   // the experts where core::ExpertTier keeps them: the card, pinned RAM, a second card (gpu-mode peer)
    v.validate = validate_meta;
    v.geometry = pack_geometry;
    return v;
}();

/// `<tool_call>NAME` and a newline, then per argument `<arg_key>K</arg_key>\n<arg_value>V</arg_value>` with nothing
/// between two of them, then `\n</tool_call>`: a call as the checkpoint's chat template writes one back (a value that
/// is not a string as JSON).
program::grammar::ToolForm tool_form_ling3() {
    program::grammar::ToolForm f;
    f.call_open = "<tool_call>";
    f.call_close = "\n</tool_call>";
    f.fn_open = "";
    f.fn_mid = "\n";
    f.fn_close = "";
    f.param_open = "<arg_key>";
    f.param_mid_text = f.param_mid_value = "</arg_key>\n<arg_value>";
    f.param_close = "</arg_value>";
    f.text_end = "</arg_value>";
    f.trigger = "<tool_call>";
    return f;
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<qwen35::Loaded>(&kVariant); }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "ling3"}; }
    PreTokenizer pretokenizer() const override { return kVariant.pretok; }
    // the template's role markup (<role>HUMAN</role> ...) is text, not tokens: no turn token to name. Ling-3.2-air's
    // pictures and video groups as Qwen-VL's pads (the template's and its processor's); Tiny reads neither
    model::TokenNames token_names() const override {
        return {{"<|role_end|>", "<|endoftext|>"}, "", "<|image_pad|>", "<|video_pad|>", "", ""};
    }
    program::grammar::ToolForm tool_form() const override { return tool_form_ling3(); }
    int max_slots() const override { return 64; }   // segments of one batch window
    int quality_window() const override { return 0; }
    bool pooled_slots(const program::CommonOptions& o) const override { return o.kv_resident == 0; }
    bool reads_beside(const program::CommonOptions&) const override { return true; }
    // peer: a second card holds experts (the tier deals them); no layer split
    program::GpuModes gpu_modes() const override { return program::GpuModes{2, 0, 0}; }
    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec >= 2 ? o.spec : 0;
        return has_drafter(o.model) ? kDraftSpec : 0;
    }

    // fp16 only: the latent attention's cells
    model::KvFormats kv_formats() const override { return {{"fp16"}}; }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt ling3")) return code;
        // without a drafter --spec only sizes the windows a caller fills itself (basalt-bench's KLD gate verifies rows in
        // windows); with the UBTree drafter it is the tree's nodes, the anchor among them
        if (o.spec_given && (o.spec < 0 || o.spec > 16)) {
            basalt::log::error("basalt ling3", "--spec %d: 0 (off) to 16 rows a window", o.spec);
            return 2;
        }
        if (!o.spec_given) o.spec = has_drafter(o.model) ? kDraftSpec : 0;
        return std::nullopt;
    }

private:
    static constexpr int kDraftSpec = 8;   // the tree's nodes a window by default (16, the most: best on structured output)
    static bool has_drafter(const std::string& path) {
        core::ModelFile file;
        std::string err;
        if (path.empty() || !file.open(path, err) || !file.load_meta(err)) return false;
        const core::Json* t = file.meta().get("tensors");
        return t != nullptr && t->get("dflash.fc.0.weight") != nullptr;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::ling3
