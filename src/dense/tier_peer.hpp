// src/dense/tier_peer.hpp - a second card's share of a prompt chunk's routed experts (TierExperts' staged chunks).
//
// Without it a chunk copies every expert off the main card to it before the layer, the second card's included (through
// page-locked memory: the cards have no peer access). With it the second card computes its own experts where they
// are: once a layer the main card's choices and token planes come to the host, which groups the pairs for both cards
// (the main card's without the second card's experts), the second card runs the same FP4 products (chunk_experts.hpp)
// on its slots into compact FP16 rows, and the main card lays them into its pair rows before the combine. Only the
// chunk's token planes and the rows cross the second card's link, and the main card stages the RAM experts alone.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::dense {

class PeerPrompt {
public:
    struct Dims {
        int n_layers = 0, E = 0, K = 0, H = 0, F = 0;
        std::vector<float> limit{};   ///< per routed layer, the after-activation SwiGLU limit, or empty
    };
    /// The most pairs a chunk's layer has (moe::group's bound).
    static constexpr int64_t kMaxPairs = 32768;
    /// Device bytes the second card's buffers take (ExpertTierSpec::peer_prefill_reserve_bytes).
    static uint64_t peer_bytes(const Dims& d);

    PeerPrompt();
    ~PeerPrompt();
    bool open(int main_device, int peer_device, const Dims& d, std::string& err);
    int peer_device() const;

    /// Routed layer tl's experts on the second card: blob addresses there (null: not there), [E] each. On the host;
    /// upload() writes them to the second card.
    unsigned long long* table(int tl);
    bool upload(std::string& err);

    /// After layer tl's router (idx [n][K]) and its token planes (a4x, a4x_bytes, scales gsx [n]) on `s`: the host groups
    /// the pairs, the main card's into bounds / tok / dst (device, as moe::group gives them, its second-card experts
    /// left out), and the second card starts its share.
    bool split(int tl, int n, const int32_t* idx, const void* a4x, size_t a4x_bytes, const float* gsx, int32_t* bounds,
               int32_t* tok, int32_t* dst, cudaStream_t s, std::string& err);
    /// After the main card's products: the second card's rows into their pair rows of y [pairs][H] (FP16), on `s`.
    void join(uint16_t* y, cudaStream_t s);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace basalt::dense
