// src/models/qwen35/loaded_tensors.cpp - Loaded's tensor reads: a pack tensor checked and placed on the card (split
// from loaded.cpp).
#include "models/qwen35/loaded.hpp"

namespace basalt::models::qwen35 {

const uint16_t* Loaded::bf16(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err) {
    const TensorInfo* t = need(gg, name, kTypeBf16, elems, err);
    return t ? (const uint16_t*) upload(gg, *t, err) : nullptr;
}

const TensorInfo* Loaded::need(const GgufFile& gg, const std::string& name, int type, int64_t elems, std::string& err) {
    (void) gg;
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        err = "qwen35: the pack has no " + name;
        return nullptr;
    }
    const TensorInfo* t = &it->second;
    if ((int) t->type != type || (int64_t) t->elements() != elems) {
        err = "qwen35: " + name + " is not the expected type and size";
        return nullptr;
    }
    return t;
}

// `bytes` of the current device's block (256-byte aligned)
void* Loaded::take(uint64_t bytes, const std::string& name, std::string& err) {
    int dev = 0;
    cudaGetDevice(&dev);
    const auto it = blocks_.find(dev);
    const uint64_t need = (bytes + 255) & ~(uint64_t) 255;
    if (it == blocks_.end() || it->second.used + need > it->second.size) {
        err = "qwen35: " + name + " does not fit the weights' block on CUDA" + std::to_string(dev);
        return nullptr;
    }
    void* d = it->second.base + it->second.used;
    it->second.used += need;
    ++n_tensors_;
    return d;
}

// `t`'s bytes to device memory `dst` on the current device, read in the start's one pass
void Loaded::queue(const GgufFile& gg, const TensorInfo& t, void* dst) {
    core::LoadItem it;
    it.file = queue_to_ == &plan_ ? plan_file_ : stage_file_;
    it.off = gg.data_start() + t.offset;
    it.bytes = tensor_payload_bytes(t);
    it.dev = dst;
    cudaGetDevice(&it.device);
    queue_to_->add(it);
}

const float* Loaded::floats(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err) {
    const TensorInfo* t = need(gg, name, kTypeF32, elems, err);
    return t ? (const float*) upload(gg, *t, err) : nullptr;
}

// two BF16 tensors in one buffer, the first then the second
const uint16_t* Loaded::bf16_pair(const GgufFile& gg, const std::string& a, const std::string& b, int64_t elems, std::string& err) {
    const TensorInfo* ta = need(gg, a, kTypeBf16, elems, err);
    const TensorInfo* tb = ta ? need(gg, b, kTypeBf16, elems, err) : nullptr;
    if (!tb) return nullptr;
    void* d = take(tensor_payload_bytes(*ta) + tensor_payload_bytes(*tb), a, err);
    if (!d) return nullptr;
    uint64_t at = 0;
    for (const TensorInfo* t : {ta, tb}) {
        queue(gg, *t, (char*) d + at);
        at += tensor_payload_bytes(*t);
    }
    dev_bytes_ += at;
    return (const uint16_t*) d;
}

// `<base>.weight` (Q8_0, NVFP4_PLANES or F8_E4M3, rows x cols) and, for the last two, its tensor scale `<base>.scale`
// (F32 [1]; the F8 head's may be F32 [rows], a scale per row)
bool Loaded::linear(const GgufFile& gg, const std::string& base, int64_t rows, int64_t cols, dense::Linear& l, std::string& err) {
    auto it = tensors_.find(base + ".weight");
    if (it == tensors_.end()) {
        err = "qwen35: the pack has no " + base + ".weight";
        return false;
    }
    const int type = (int) it->second.type;
    if (err = linear_type_error(base, it->second.type, rows, cols); !err.empty()) return false;
    const TensorInfo* t = need(gg, base + ".weight", type, rows * cols, err);
    if (!t || (int64_t) t->shape[0] != cols) {
        if (err.empty()) err = "qwen35: " + base + ".weight has the wrong shape";
        return false;
    }
    l.type = type;
    l.rows = rows;
    l.cols = cols;
    l.w = upload(gg, *t, err);
    if (!l.w) return false;
    if (type == kTypeNvfp4Planes || type == kTypeF8) {
        auto sc = tensors_.find(base + ".scale");
        if (type == kTypeF8 && base == "output" && sc != tensors_.end() && (int64_t) sc->second.elements() == rows && rows > 1) {
            l.row_scales = floats(gg, base + ".scale", rows, err);
            return l.row_scales != nullptr;
        }
        l.scale = floats(gg, base + ".scale", 1, err);
        if (!l.scale) return false;
    }
    return true;
}

// one Linear over several Q8_0 matrices' rows, each read in the start's pass to its place after the one before (Q8_0 rows
// are whole blocks, so the stacked rows are the matrix a product of all their outputs reads)
bool Loaded::linear_rows(const GgufFile& gg, const std::vector<std::string>& bases, const std::vector<int64_t>& rows, int64_t cols,
                         dense::Linear& l, std::string& err) {
    std::vector<const TensorInfo*> ts;
    uint64_t bytes = 0;
    int64_t all = 0;
    for (size_t i = 0; i < bases.size(); ++i) {
        const TensorInfo* t = need(gg, bases[i] + ".weight", kTypeQ8_0, rows[i] * cols, err);
        if (!t || (int64_t) t->shape[0] != cols) {
            if (err.empty()) err = "qwen35: " + bases[i] + ".weight has the wrong shape";
            return false;
        }
        ts.push_back(t);
        bytes += tensor_payload_bytes(*t);
        all += rows[i];
    }
    void* d = take(bytes, bases.front(), err);
    if (!d) return false;
    uint64_t at = 0;
    for (const TensorInfo* t : ts) {
        queue(gg, *t, (char*) d + at);
        at += tensor_payload_bytes(*t);
    }
    dev_bytes_ += at;
    l.type = kTypeQ8_0;
    l.rows = all;
    l.cols = cols;
    l.w = d;
    return true;
}

const float* Loaded::floats_rows(const GgufFile& gg, const std::vector<std::string>& names, int64_t elems, std::string& err) {
    std::vector<const TensorInfo*> ts;
    for (const std::string& n : names) {
        const TensorInfo* t = need(gg, n, kTypeF32, elems, err);
        if (!t) return nullptr;
        ts.push_back(t);
    }
    void* d = take((uint64_t) names.size() * elems * 4, names.front(), err);
    if (!d) return nullptr;
    for (size_t i = 0; i < ts.size(); ++i) queue(gg, *ts[i], (char*) d + i * elems * 4);
    dev_bytes_ += (uint64_t) names.size() * elems * 4;
    return (const float*) d;
}

}  // namespace basalt::models::qwen35
