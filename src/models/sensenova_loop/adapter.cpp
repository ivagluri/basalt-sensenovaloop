// src/models/sensenova_loop/adapter.cpp - SenseNova Loop: the qwen35 layers with a loop and two-stream hyper-connections,
// loaded and run by the qwen35 adapter on the shared dense stack (qwen35::Variant); here is only what differs.
#include "models/sensenova_loop/adapter.hpp"

#include "basalt/program/qwen_forms.hpp"
#include "models/qwen35/adapter.hpp"
#include "models/sensenova_loop/meta.hpp"

namespace basalt::models::sensenova_loop {
namespace {

dense::Geometry pack_geometry(const GgufFile& g, std::string& err) { return geometry(g, err); }

const qwen35::Variant kVariant = [] {
    qwen35::Variant v;
    v.arch = kArch;
    v.name = "SenseNova-Loop-9B";
    // Qwen2 / Qwen3's split (no combining marks in a letter run), as the checkpoint's tokenizer.json gives it
    v.pretok = {"qwen2", program::tokenizer::pretok_qwen2};
    // each MTP draft reads the whole head, and past the second position few are kept (docs/models/sensenova-loop.md)
    v.mtp_spec = 3;
    // the loop runs some layers more than once: a layer cut or a prompt stage would need them on both cards
    v.one_card = true;
    v.validate = validate_meta;
    v.geometry = pack_geometry;
    return v;
}();

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return qwen35::make_variant_adapter(&kVariant); }

}  // namespace basalt::models::sensenova_loop
