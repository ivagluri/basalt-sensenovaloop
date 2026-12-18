// src/models/qwen35/adapter.cpp - the Qwen3.5-family dense hybrid (Qwen3.8-27B): registers the architecture and hands out its loader.
#include "models/qwen35/loaded.hpp"

namespace basalt::models::qwen35 {
namespace {

class Adapter final : public model::ModelAdapter {
public:
    explicit Adapter(bool moe, const Variant* v = nullptr) : moe_(moe), variant_(v) {}
    const char* arch() const override { return variant_ ? variant_->arch : moe_ ? "qwen35moe" : "qwen35"; }
    std::string validate(const GgufFile& g) const override { return variant_ ? variant_->validate(g) : validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }

    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Loaded>(variant_); }
    // a variant's stack (a layer plan, hyper-connections) is not qwen35's geometry: no dry run for it
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override {
        if (variant_) model::ModelAdapter::plan_memory(ask, out);
        else qwen35::plan_memory(ask, out);
    }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "qwen"}; }
    PreTokenizer pretokenizer() const override {
        return variant_ ? variant_->pretok : PreTokenizer{"qwen35", program::tokenizer::pretok_qwen35};
    }
    model::TokenNames token_names() const override { return program::qwen_token_names(); }
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f = program::qwen_tool_form();
        f.byte_fallback_text = variant_ && variant_->byte_fallback_text;
        return f;
    }
    // with the KV pool the slots are state slots, as many as kMaxRunning, their windows packed into batch windows of
    // kBatch rows
    int max_slots() const override { return kMaxRunning; }
    int quality_window() const override { return 0; }
    // the slots cost their recurrent state alone while every cell backs from the KV pool (not with --kv-resident, nor on a
    // layer split, whose later layers' cells sit on the cards that hold them)
    bool pooled_slots(const program::CommonOptions& o) const override {
        const size_t b = o.gpu_mode.find_first_not_of(" \t"), e = o.gpu_mode.find_last_not_of(" \t");
        const bool split = b != std::string::npos && o.gpu_mode.compare(b, e - b + 1, "split") == 0;   // (--gpu-mode, as given)
        return o.kv_resident == 0 && !split;
    }
    // with a second card (a peer's prompt split or a layer split) a prompt reads alone (dense prefill_window_rows)
    bool reads_beside(const program::CommonOptions& o) const override { return o.gpu_mode.find_first_not_of(" \t") == std::string::npos; }
    // peer: one prompt stage; split: up to 8 cards
    program::GpuModes gpu_modes() const override { return variant_ && variant_->one_card ? program::GpuModes{0, 0, 0} : program::GpuModes{2, 8, 0}; }


    // the pack's drafter runs in windows of up to 16 unless --spec says otherwise (0 or 1: plain decode)
    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec >= 2 ? o.spec : 0;
        return has_drafter(o.model) ? default_spec(o.model) : 0;
    }

    model::KvFormats kv_formats() const override {
        if (variant_ && !variant_->kv.empty()) return variant_->kv;
        return {{"fp16"}, {"int8"}, {"nvfp4"}, {"k8v5", true}};
    }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt qwen35")) return code;
        if ((o.kv == "nvfp4" || o.kv == "k8v5") && o.kv_resident > 0) {
            basalt::log::error("basalt qwen35", "--kv %s keeps every cell on the card: leave --kv-resident off", o.kv.c_str());
            return 2;
        }
        if (const auto code = model::check_rope_flags(o.rope, "basalt qwen35")) return code;
        if (o.kv_resident < 0) {
            basalt::log::error("basalt qwen35", "--kv-resident %lld: cells per attention layer kept in VRAM, or 0 (all)",
                               (long long) o.kv_resident);
            return 2;
        }
        int spec_limit = 16;
        if (o.spec_given && o.spec > 16 && !moe_) {
            core::ModelFile file;
            std::string err;
            if (file.open(o.model, err) && file.load_meta(err)) {
                const core::Json* tensors = file.meta().get("tensors");
                if (tensors && tensors->get("dflash.selector.unary_scale")) spec_limit = 32;
            }
        }
        if (o.spec_given && (o.spec < 0 || o.spec > spec_limit)) {
            basalt::log::error("basalt qwen35", "--spec %d: 0 (off) to %d", o.spec, spec_limit);
            return 2;
        }
        if (!o.spec_given) o.spec = has_drafter(o.model) ? default_spec(o.model) : 0;
        if (o.spec >= 2 && !has_drafter(o.model)) {
            basalt::log::warn("basalt qwen35", "--spec %d off: the pack has no drafter layer", o.spec);
            o.spec = 0;
        }
        return std::nullopt;
    }

private:
    static constexpr int kMaxRunning = 64;
    // a routed-expert layer reads a different expert set for each row of a window, so its best window is shorter; a
    // variant's MTP layer has its own (a block drafter, the dense default)
    int default_spec(const std::string& path) const {
        if (moe_) return 8;
        return variant_ && !has_tensor(path, "dflash.fc.0.weight") ? variant_->mtp_spec : 16;
    }
    static bool has_tensor(const std::string& path, const char* name) {
        core::ModelFile file;
        std::string err;
        if (path.empty() || !file.open(path, err) || !file.load_meta(err)) return false;
        const core::Json* t = file.meta().get("tensors");
        return t != nullptr && t->get(name) != nullptr;
    }
    static bool has_drafter(const std::string& path) {
        core::ModelFile file;
        std::string err;
        if (path.empty() || !file.open(path, err) || !file.load_meta(err)) return false;
        const core::Json* t = file.meta().get("tensors");
        return t != nullptr && (t->get("mtp.fc.weight") != nullptr || t->get("dflash.fc.0.weight") != nullptr);
    }
    bool moe_;
    const Variant* variant_;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(false); }
std::unique_ptr<model::ModelAdapter> make_moe_adapter() { return std::make_unique<Adapter>(true); }
std::unique_ptr<model::ModelAdapter> make_variant_adapter(const Variant* v) { return std::make_unique<Adapter>(false, v); }

}  // namespace basalt::models::qwen35

// The routed-expert variant is the same adapter and layers with a routed-expert FFN, so it is registered from this library
// as its own architecture id; the composition root finds it as basalt::models::qwen35moe::make_adapter().
namespace basalt::models::qwen35moe {
std::unique_ptr<model::ModelAdapter> make_adapter() { return qwen35::make_moe_adapter(); }
}  // namespace basalt::models::qwen35moe
