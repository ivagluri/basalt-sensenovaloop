// src/models/minicpm5_moe/adapter.cpp - openbmb's MiniCPM5 mixture of experts (MiniCPM5-15B-A2.5B) on the shared dense
// stack: attention layers without q/k norm, a dense first layer, then routed experts chosen by a sigmoid-plus-bias router
// beside an ungated shared expert. Its own adapter (tokenizer, tokens, tool form, flags); the pack is loaded by the dense
// stack's loader (qwen35's Loaded) with this model's geometry.
//
//   - the pre-tokenizer is minicpm5 (llama.cpp's LLAMA_VOCAB_PRE_TYPE_MINICPM5): digit runs isolated three at a time,
//     then the glm4 split, without ignore_merges
//   - tools: <function name="N"><param name="P">V</param></function>, a text value in CDATA, no wrapper around a call
//   - up to 64 running requests; the routed experts on the card, in pinned RAM and on a second card (gpu-mode peer)
//     where core::ExpertTier places them (dense::TierExperts)
//   - drafting: openbmb's DSpark drafter when the pack carries it (dflash.*), windows of 8 by default
#include "models/minicpm5_moe/adapter.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/program/glm_forms.hpp"
#include "models/minicpm5_moe/meta.hpp"
#include "models/qwen35/loaded.hpp"

namespace basalt::models::minicpm5_moe {
namespace {

dense::Geometry pack_geometry(const GgufFile& g, std::string& err) { return geometry(g, err); }

const qwen35::Variant kVariant = [] {
    qwen35::Variant v;
    v.arch = kArch;
    v.pretok = {"minicpm5", program::tokenizer::pretok_glm4_digits, false};
    v.mtp_spec = 0;
    v.moe = true;
    v.tier = true;   // the experts where core::ExpertTier keeps them: the card, pinned RAM, a second card (gpu-mode peer)
    v.no_qk_norm = true;
    v.drafter_cells = true;   // the DSpark drafter's cells from the KV pool, parked with the conversation's
    v.validate = validate_meta;
    v.geometry = pack_geometry;
    return v;
}();

/// `<function name="N"><param name="P">VALUE</param></function>`: the checkpoint's chat template writes a value holding
/// `<`, `&` or a newline in CDATA, other values bare and non-strings as JSON; under a grammar a text value is always CDATA.
program::grammar::ToolForm tool_form_minicpm5() {
    program::grammar::ToolForm f;
    f.fn_open = "<function name=\"";
    f.fn_mid = "\">";
    f.fn_close = "</function>";
    f.param_open = "<param name=\"";
    f.param_mid_text = "\"><![CDATA[";
    f.param_close_text = "]]></param>";
    f.param_mid_value = "\">";
    f.param_close = "</param>";
    f.text_end = "]]>";
    f.trigger = f.fn_open;
    return f;
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<qwen35::Loaded>(&kVariant); }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "minicpm5"}; }
    PreTokenizer pretokenizer() const override { return kVariant.pretok; }
    model::TokenNames token_names() const override {
        return {{"</s>", "<|im_end|>"}, "<|im_start|>", "", "", "assistant", "system"};
    }
    program::grammar::ToolForm tool_form() const override { return tool_form_minicpm5(); }
    int max_slots() const override { return 64; }
    int quality_window() const override { return 0; }
    bool pooled_slots(const program::CommonOptions& o) const override { return o.kv_resident == 0; }
    bool reads_beside(const program::CommonOptions&) const override { return true; }
    // peer: a second card holds experts (the tier deals them); no layer split
    program::GpuModes gpu_modes() const override { return program::GpuModes{2, 0, 0}; }
    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec >= 2 ? o.spec : 0;
        return has_drafter(o.model) ? kDraftSpec : 0;
    }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (!o.kv.empty() && o.kv != "fp16" && o.kv != "int8") {
            basalt::log::error("basalt minicpm5_moe", "--kv %s: fp16 (the default) or int8", o.kv.c_str());
            return 2;
        }
        // without a drafter --spec only sizes the windows a caller fills itself (basalt-bench's KLD gate verifies rows in windows)
        if (o.spec_given && (o.spec < 0 || o.spec > 16)) {
            basalt::log::error("basalt minicpm5_moe", "--spec %d: 0 (off) to 16 rows a window", o.spec);
            return 2;
        }
        if (!o.spec_given) o.spec = has_drafter(o.model) ? kDraftSpec : 0;
        return std::nullopt;
    }

private:
    // a DSpark block drafts 7 tokens: with the anchor, 8 rows; a routed-expert window reads a different expert set per row
    static constexpr int kDraftSpec = 8;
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

}  // namespace basalt::models::minicpm5_moe
