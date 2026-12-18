#include "models/nanbeige/adapter.hpp"

#include "basalt/program/tokenizer.hpp"
#include "models/nanbeige/meta.hpp"
#include "models/qwen35/adapter.hpp"

namespace basalt::models::nanbeige {

std::unique_ptr<model::ModelAdapter> make_adapter() {
    static const qwen35::Variant variant = [] {
        qwen35::Variant v;
        v.arch = kArch;
        v.pretok = {"metaspace", program::tokenizer::whole_span, false, true, true};
        v.one_card = true;
        v.no_qk_norm = true;
        v.byte_fallback_text = true;   // its tool markup's newline is a byte-fallback token
        v.drafter_cells = true;
        v.kv = {{"fp16"}, {"int8"}};   // nvfp4 and k8v5 need 256-wide heads; Nanbeige's are 128
        v.mtp_spec = 0;
        v.validate = validate_meta;
        v.geometry = geometry;
        return v;
    }();
    return qwen35::make_variant_adapter(&variant);
}

}  // namespace basalt::models::nanbeige
