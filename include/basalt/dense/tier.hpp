// include/basalt/dense/tier.hpp - a dense-stack model's routed experts where core::ExpertTier keeps them: the main card's
// slots, a second card's (gpu-mode peer) and pinned RAM.
//
// Decode windows (Gemma 4's hand-off, models/gemma4/experts.hpp): each routed layer's device table holds the card address
// of every expert on the main card and 0 for the others; the window's grouped kernels compute the pairs whose expert has
// an address (moe_plan leaves the others out); when any pair's expert is off the card the layer rings a doorbell in mapped
// memory (kernels::tier_ring) and a host thread has the second card compute the pairs of the experts it holds and the CPU
// pool the rest, into mapped rows the card's merge (kernels::tier_merge) takes. The tables follow the placement a window
// late: a window's choices go through the tier's lookups and promotions when the next one begins, the promotions' copies
// go out behind each layer's merge in that window (and behind the last prompt chunk's experts) and land before the one
// after it, so no copy sits between two windows and nothing reads a slot being written.
//
// Prompt chunks: every expert off the main card is copied to it before its layer (two layers' staging buffers, the next
// layer's copies under the current layer's products), so a prompt's experts all run on the main card's FP4 products; a
// prompt table per layer names each expert's place, its slot or its staging buffer.
//
// With every expert on the main card (off_card() false) none of this runs: the tables are the slots and nothing moves.
#pragma once

#include "basalt/core/expert_tier.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>

namespace basalt::dense {

class TierExperts {
public:
    struct Spec {
        int n_layers = 0;     ///< the routed layers the tier holds (tier layer 0 is the model's first routed layer)
        int n_expert = 0, k = 0, width = 0, ff = 0;
        size_t blob = 0;      ///< one expert's bytes
        int device = 0;       ///< the main card
    };
    ~TierExperts();
    /// `rows`: mapped, portable host rows [kTierPairs][width] the host's pairs land in (the rows the tier was opened with).
    /// `stage_cap`: the experts a layer's staging buffer holds (0: none; then a prompt needs every expert on the card).
    static std::unique_ptr<TierExperts> make(core::ExpertTier& tier, const Spec& spec, float* rows, int stage_cap, std::string& err);

    /// Some expert is (or may be) off the main card: windows hand those pairs off and prompts stage them.
    bool off_card() const;
    /// Routed layer tl's decode table: n_expert blob addresses on the main card, 0 off it.
    const unsigned long long* tab(int tl) const;
    /// Routed layer tl's prompt table: every expert's address on the main card, its slot or its staging place.
    const unsigned long long* prompt_tab(int tl) const;

    /// Before a decode window: the last window's choices through the tier's lookups and promotions, the copies the one
    /// before it carried landed and the tables written again (on `stream`) when the placement moved.
    bool begin_window(cudaStream_t stream, std::string& err);
    /// After routed layer tl's router: the rows and choices of the pairs off the card to the host, and into the log.
    void ring(int tl, int rows, const float* x, const int32_t* ids, cudaStream_t stream);
    /// After the card's own pairs: the host's rows of layer tl into `out` (row r * k + slot); then the layer's event.
    void merge(int tl, int rows, const int32_t* ids, float* out, cudaStream_t stream);
    /// Once the window is launched: each layer's queued copies go out behind its event and the last prompt's experts.
    void issue_copies();
    /// At the window's end: the choices' log to the host, for the next begin_window.
    void end_window(int rows, cudaStream_t stream);

    /// Before a prompt chunk: every queued copy lands, the tables follow, and the first routed layers' staging starts.
    /// Until prompt_end windows neither learn nor promote (the chunk's tables hold).
    bool prompt_begin(cudaStream_t stream, std::string& err);
    /// Once the chunk's layers are all enqueued.
    void prompt_end();
    /// Before routed layer tl's experts in a chunk: its staging has landed (on `stream`).
    void prompt_layer(int tl, cudaStream_t stream);
    /// After them: its buffer may take layer tl + 2's experts, whose copies are queued now.
    void prompt_layer_done(int tl, cudaStream_t stream);

    /// Whether the host's thread hit an error: the bell is aborted for good.
    bool failed(std::string& err) const;
    core::ExpertTier& tier() const;

private:
    struct Impl;
    TierExperts();
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::dense
