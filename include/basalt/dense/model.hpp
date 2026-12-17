// include/basalt/dense/model.hpp - a dense decoder of hybrid layers: each layer a token mixer (gated delta-net, gated
// grouped-query attention over the whole context or a sliding window, or a gated short convolution) and a dense SwiGLU
// FFN, with RMS norms (offsets folded) before each sublayer and optionally after it, an fp32 residual and its own head.
//
// Shared code: a model folder reads its pack into `Geometry` and `Weights` (device pointers it owns) and gets
// sessions from `make_session`, which the shared session engine serves (parallel slots, conversation cache,
// drafting, grammar, logprobs, images).  Nothing here names a model; every width comes from the geometry.
//
// Products: decode windows (up to 8 rows) on q8_1 activations through the shared MMVQ (Q8_0, NVFP4); prompt chunks
// through llama.cpp's MMQ on int8 tensor cores.  An NVFP4 matrix's fp32 tensor scale is applied after its product.
#pragma once

#include "basalt/model/batch_rows.hpp"
#include "basalt/core/kv_floor.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/model/multi_gpu.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/model/adapter.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::dense {

// the most rows a batch window (several sessions' windows) holds: two of the window products' groups (wgemm::kRows), so
// many sessions' windows share one read of the weights; a start holds window_rows(sessions) of them
constexpr int kBatch = 128;
constexpr int kWindow = 32;   // rows one session's decode window holds
/// The rows a batch window of `sessions` sessions holds (model::batch_window_rows): every session's window side by side, at
/// most kBatch, in whole groups of the window products.
constexpr int window_rows(int sessions) {
    return (model::batch_window_rows(sessions, kWindow, kBatch) + kernels::wgemm::kRows - 1) / kernels::wgemm::kRows *
           kernels::wgemm::kRows;
}

/// Kda: Kimi delta attention (the gated delta rule with a decay per key channel), its state in a GDN slot; Mla: multi-head
/// latent attention, absorbed (one latent row of kv_lora_rank + rope values a cell, no V), a sigmoid gate per head.
enum class Mixer { Gdn, Attention, ShortConv, Kda, Mla };

/// One projection: `rows` outputs of `cols` inputs, ggml blocks of `type` (Q8_0 8, NVFP4 40, F8_E4M3 44: one E4M3 code
/// per value, rows of `cols` bytes) on the device; `scale` an NVFP4 or F8 matrix's fp32 tensor scale (device), null for 1.
/// An NVFP4 product leaves the scale to the step after it; an F8 product applies it itself.  The head alone may be F8
/// with a scale per row (`row_scales`, fp32 [rows] on the device, `scale` then null): it runs on the window gemm only.
struct Linear {
    int type = -1;
    const void* w = nullptr;
    int64_t rows = 0, cols = 0;
    const float* scale = nullptr;
    const float* row_scales = nullptr;
};

struct Layer {
    Mixer kind = Mixer::Gdn;
    const float* attn_norm = nullptr;   ///< the mixer's input norm, offset folded (1 + w)
    const float* ffn_norm = nullptr;    ///< the FFN's
    // gated delta-net: value heads in the order where value head h meets key head h % k_heads
    Linear qkv, z, out;
    const uint16_t* w_ab = nullptr;     ///< bf16 [2 v_heads][n_embd]: the alpha rows, then the beta rows
    const float *dt = nullptr, *ssm_a = nullptr, *conv = nullptr, *gamma = nullptr;
    // attention: q gives [query | gate] per head
    Linear q, k, v, o;
    const float *q_norm = nullptr, *k_norm = nullptr;
    // Kimi delta attention (Mixer::Kda): qkv [q | k | v] [3 h_v S][n_embd], f the per-channel decay projection [h_v S][n_embd],
    // z the output gate's [h_v S][n_embd], out; w_ab the beta rows alone (bf16 [h_v][n_embd]); dt [h_v S]; ssm_a -exp(A_log)
    // [h_v]; conv the causal convs tap-major [3][conv][h_v S] (q, k, v); gamma the gated norm's [S]
    Linear f;
    // multi-head latent attention (Mixer::Mla): qkv_a [q_rank | kv_rank + rope][n_embd] (the query's and the latent's down
    // projections), their norms, q_b [n_head (nope + rope)][q_rank], k_b [n_head][kv_rank][nope] and v_b [n_head][v][kv_rank]
    // (the absorbed key and value maps), gate bf16 [n_head][n_embd] (one sigmoid a head on its output); o the output
    struct Mla {
        Linear qkv_a, q_b, k_b, v_b;
        const float *q_a_norm = nullptr, *kv_a_norm = nullptr;
        const uint16_t* gate = nullptr;
    } mla;
    // gated short convolution (Mixer::ShortConv): qkv the input projection [3 n_embd][n_embd] giving B, C, x; conv the
    // depthwise causal kernel [n_embd][Geometry::conv_taps] (fp32); out the output projection: out(C * conv(B * x))
    /// Sandwich norms: the mixer's and the FFN's output RMS-normed before it joins the residual (null: added as it is).
    const float *post_mixer_norm = nullptr, *post_ffn_norm = nullptr;
    // FFN (for a routed-expert layer, Geometry::moe_experts > 0, the shared expert: Geometry::shared_ff() wide); a layer
    // without experts in a routed-expert model runs it as a dense FFN of its own width (gate.rows)
    Linear gate, up, down;
    /// Two-stream hyper-connections (mHC) around the layer's mixer and FFN, null without: per sublayer an fp32 router
    /// [8][2 n_embd] (pre 2, post 2, mix 2x2 as mix[dst][src]) and its bias [8] (kernels/mhc.hpp, hc2_pre and hc2_merge).
    /// `enter`: the layer opens the streams from the residual (each stream a copy); `leave`: it closes them into their mean.
    struct Hc {
        const float *attn_w = nullptr, *attn_b = nullptr, *ffn_w = nullptr, *ffn_b = nullptr;
        bool enter = false, leave = false;
    } hc;
    // routed experts: the router's rows then, with Geometry::moe_shared_gate, the shared expert's gate row (bf16
    // [moe_experts (+ 1)][n_embd]), and the experts' blobs (kernels/moe_ffn.hpp); null experts: a dense layer
    const uint16_t* router = nullptr;
    const float* router_bias = nullptr;   ///< fp32 [moe_experts]: a sigmoid router's choice bias (Geometry::moe_sigmoid)
    const uint8_t* experts = nullptr;
    const unsigned long long* expert_blobs = nullptr;   ///< device [moe_experts]: each expert's blob address (moe_plan's)
    /// >= 0: the layer's experts are where a TierExperts keeps them (its routed layer tier_layer; `experts` null)
    int tier_layer = -1;
    /// > 0: the layer's SwiGLU caps silu(gate) at it and clamps up to +-it (Geometry::swiglu_limits): the routed
    /// experts' and the shared expert's
    float exp_limit = 0.0f, shexp_limit = 0.0f;
    bool routed() const { return experts != nullptr || tier_layer >= 0; }
};

/// The drafter layer a pack may carry (multi-token prediction): fc(concat(norm_e(embed(next)), norm_h(hidden))),
/// one attention layer with its FFN, a final norm, the main head.
struct Mtp {
    bool present = false;
    Linear fc;
    const float *norm_e = nullptr, *norm_h = nullptr, *norm = nullptr;
    Layer layer;
};

/// A block drafter (DFlash 2): the target's rows at a few layers, projected and normed, are the context (K/V in a
/// sliding window) of a few non-causal attention layers that read a block [anchor, mask, ...] and give every slot's
/// candidates at once; a selector walks one path through them.  The head is the target's.
struct BlockDrafter {
    struct Layer {
        const float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
        const float *base_a = nullptr, *base_f = nullptr;   // the two convolutions' base kernels [2][2][n_embd]
        Linear q, k, v, o, gate, up, down, conv_a, conv_f;
        int window = 0;                      ///< its own sliding window (0: the drafter's); the context's length attends it all
    };
    bool present = false;
    int block = 0, mask_id = 0, conv_group = 0, rank = 0, top_k = 0, window = 0;
    int n_head = 0, n_kv = 0, head_dim = 0;
    float theta = 0.0f, eps = 1e-6f;
    std::vector<int> target_layers;          ///< the target layers (layer visits) whose outputs it reads, in order
    bool final_norm = false;                 ///< then, as a last feature, the target's final normed rows (the head's input)
    /// The anchor's row drafts too (DSpark): a block of B rows gives B drafts, row i the token after row i's position.
    /// Without it the anchor's row only reads (DFlash): rows 1 .. B-1 give B - 1 drafts, row i the token at its position.
    bool from_anchor = false;
    std::vector<Linear> fc;                  ///< per feature, its block of the feature projection
    const float *hidden_norm = nullptr, *norm = nullptr;
    std::vector<Layer> layers;
    // bf16 [rank][n_embd], [vocab][rank] x 2; sel_h null: the selector's hidden is 1 (DSpark's Markov bias, pred . succ)
    const uint16_t *sel_h = nullptr, *pred = nullptr, *succ = nullptr;
    const float *sel_u_scale = nullptr, *sel_c_scale = nullptr;          // optional fp32 [block - 1] depth scales (UBTree)

    int layer_window(size_t l) const { return layers[l].window > 0 ? layers[l].window : window; }
    /// Cells layer l's context ring holds: its window's and a block's.
    int64_t ring_cells(size_t l) const { return (int64_t) layer_window(l) + 256; }
    /// Every layer attends the whole context of `max_context` cells (clamp_windows): cell p of a ring is position p, so
    /// the rings can be per-position caches as the model's own (backed, parked and restored by position, where the
    /// model opts in: Options::drafter_cells).
    bool whole_context(int64_t max_context) const { return present && narrowest_window() >= max_context; }
    /// One cell of one ring (a layer's K or V), in bytes.
    uint64_t ring_row_bytes() const { return (uint64_t) n_kv * head_dim * 2; }
    /// One position's cells across the rings.
    uint64_t position_bytes() const { return 2 * layers.size() * ring_row_bytes(); }
    int64_t widest_ring() const {
        int64_t w = (int64_t) window + 256;
        for (size_t l = 0; l < layers.size(); ++l) w = std::max(w, ring_cells(l));
        return w;
    }
    int narrowest_window() const {
        int w = window;
        for (size_t l = 0; l < layers.size(); ++l) w = std::min(w, layer_window(l));
        return w;
    }
    /// What a layer split's or prompt stage's cards do not carry: the final rows as a feature, or a layer of its own window.
    bool one_card() const {
        bool own = false;
        for (const Layer& L : layers) own = own || L.window > 0;
        return final_norm || own;
    }
};

struct Geometry {
    int n_layers = 0, n_embd = 0, n_ff = 0, n_vocab = 0;
    int moe_experts = 0, moe_used = 0, moe_ff = 0;   ///< routed experts a layer holds, those a token uses, their width (0: dense FFN)
    /// The router: false, a softmax over the logits whose top moe_used are renormalised; true, the top moe_used of
    /// sigmoid(logit) + Layer::router_bias, weighed by their sigmoids normalised to sum 1 (kernels::router_select).
    /// Either way the weights are then times moe_scale.
    bool moe_sigmoid = false;
    float moe_scale = 1.0f;
    /// Group-limited routing (sigmoid router): the experts in moe_groups contiguous groups, a group scored by the sum of its two
    /// best biased scores, the best moe_groups_used groups' experts alone eligible. 1 and 1: every expert.
    int moe_groups = 1, moe_groups_used = 1;
    /// The shared expert is gated by a sigmoid of its own router row (false: added as it is, the router then E rows).
    bool moe_shared_gate = true;
    /// Per stored layer, the SwiGLU limits of its routed and shared experts, applied after the activation: silu(gate)
    /// capped, up clamped (Ling 3.2's last layers). Empty: none (every other model).
    std::vector<float> exp_limit, shexp_limit;
    /// The shared expert's width (0: n_ff); n_ff is then the dense layers' FFN, the widest.
    int moe_shared_ff = 0;
    int shared_ff() const { return moe_shared_ff > 0 ? moe_shared_ff : n_ff; }
    /// The first layer with routed experts: the layers before it run a dense FFN n_ff wide (Layer::experts null).
    int moe_first = 0;
    int n_head = 0, n_kv = 0, head_dim = 0;
    kernels::RopeSpec rope;
    /// The sliding-window attention layers' rotary (a layer whose `windows` entry is non-zero); the others take `rope`.
    kernels::RopeSpec rope_window;
    /// Per layer visit: an attention layer's sliding window, the positions each row attends back to itself included
    /// (0: the whole context).  Empty: none.
    std::vector<int> windows;
    int window_of(int il) const { return windows.empty() ? 0 : windows[(size_t) il]; }
    /// A ShortConv layer's kernel taps; it keeps the last conv_taps - 1 inputs of every channel as its history.
    int conv_taps = 0;
    /// An image's merged rows take M-RoPE grid positions (t, row, column) and the text after it resumes past the grid;
    /// false: one position a row, as text.
    bool grid_positions = true;
    /// With grid_positions: an image's rows at Ling 3.2's centred ("body-diagonal") positions, (t, h, w) = (p, p + r -
    /// (ny - 1) / 2, p + c - (nx - 1) / 2) for merged row r and column c, the text after it at p + 1; false: Qwen-VL's grid
    /// (p, p + r, p + c), the text after it at p + max(nx, ny)
    bool grid_centred = false;
    int gdn_state = 0, gdn_k_heads = 0, gdn_v_heads = 0, gdn_conv = 0;
    kernels::GdnGate gdn_gate = kernels::GdnGate::Silu;
    float eps = 1e-6f;
    /// Mixer::Kda: its state in the GDN fields (gdn_state the head width, gdn_k_heads == gdn_v_heads, gdn_conv taps), the decay
    /// lower_bound * sigmoid(-ssm_a (f + dt)).
    float kda_lower_bound = 0.0f;
    /// Mixer::Mla: the query's low rank (0: none), the latent's rank, each head's unrotated and rotated query/key dims and its
    /// value dims; the rotary (theta, mla_rope dims) turns pairs (2i, 2i + 1).
    int mla_q_rank = 0, mla_kv_rank = 0, mla_nope = 0, mla_rope = 0, mla_v = 0;
    /// MLA's mRoPE map (Ling 3.2): its first mla_mrope_hw rope pairs turn by the H (even pair) and W (odd) positions, the
    /// rest by T; 0: every pair by T (positions of text rows are the same on all three axes, so text gives the same bits)
    int mla_mrope_hw = 0;
    float mla_theta = 0.0f;
    std::vector<Mixer> kinds;            ///< per layer visit
    /// A looped model: per layer visit (the layers a token runs through, in order; n_layers of them) the stored layer whose
    /// weights it runs (Weights::layers holds the stored layers).  Each visit keeps its own cells and recurrent state.
    /// Empty: visit il runs layer il.
    std::vector<int> physical;
    int norm_before = -1;   ///< apply the shared output norm before this visit
    bool gated_attention = true;   ///< query projection carries a sigmoid gate per value
    /// Expand a validated range of stored layers into visits. Each visit owns its cache.
    void repeat_layers(int first, int end, int passes) {
        const auto stored = kinds;
        physical.clear();
        kinds.clear();
        const auto append = [&](int begin, int limit) {
            for (int i = begin; i < limit; ++i) {
                physical.push_back(i);
                kinds.push_back(stored[(size_t) i]);
            }
        };
        append(0, first);
        for (int pass = 0; pass < passes; ++pass) append(first, end);
        append(end, (int) stored.size());
        n_layers = (int) physical.size();
    }
    int layer_of(int il) const { return physical.empty() ? il : physical[(size_t) il]; }
    /// The stored layers (Weights::layers' size), and the kind of stored layer `p`.
    int stored_layers() const;
    Mixer stored_kind(int p) const;
    /// Hyper-connections (Layer::hc) over the stored layers [hc_begin, hc_end), opened at the first and closed at the last
    /// on every visit: their streams (0 none, else 2), Sinkhorn iterations and the branch's scale.
    int hc_streams = 0, hc_iters = 20, hc_begin = 0, hc_end = 0;
    float hc_pre_scale = 1.0f;
    int64_t context_length = 0;          ///< the longest context the model supports
    int gdn_layers() const;
    int attn_layers() const;
    int short_conv_layers() const;
    int kda_layers() const;
    int mla_layers() const;
    /// The layers whose state is a GDN slot (GDN or KDA) and those with per-position cells (attention or MLA).
    int recurrent_layers() const { return gdn_layers() + kda_layers(); }
    int cell_layers() const { return attn_layers() + mla_layers(); }
    /// An MLA cell's values: the normed latent, then its rotated key dims (FP16).
    int mla_row() const { return mla_kv_rank + mla_rope; }
    /// Attention runs on the windowed kernels (gqa_window_attn_segs): heads other than 256 wide, or sliding windows.
    bool attn_windowed() const;
    int conv_channels() const { return 2 * gdn_k_heads * gdn_state + gdn_v_heads * gdn_state; }
    int value_width() const { return gdn_v_heads * gdn_state; }
    /// Empty when the shared kernels take this geometry, else why not.
    std::string check() const;
};

struct Weights {
    std::vector<Layer> layers;
    const uint16_t* embd = nullptr;     ///< bf16 [n_vocab][n_embd], device-visible (may be mapped host memory)
    const float* out_norm = nullptr;
    Linear head;
    Mtp mtp;
    BlockDrafter dflash;
};

/// Which drafter a model's sessions run.
enum class Drafter { None, Mtp, Block };

struct Options {
    int64_t max_context = 0;            ///< cells each session holds
    int sessions = 1;
    int spec = 0;                       ///< rows a decode window may hold (0 or 1: one)
    bool draft = false;                 ///< run the pack's drafter
    Drafter drafter = Drafter::None;    ///< which one
    uint64_t host_embedding_bytes = 0;  ///< the token embedding the adapter keeps in page-locked RAM (a row lookup per token)
    uint64_t gpu_weight_bytes = 0;      ///< the weights the adapter put on the main card (its "GiB on the GPU" load figure, no KV cache)
    std::vector<uint64_t> layer_bytes;  ///< each layer's weight bytes in the pack (the server's weight map; empty: none)
    bool vision = false;                ///< requests may carry images
    bool kv_int8 = false;               ///< the attention layers' K/V as int8 codes with a scale per 64 values
    bool kv_fp4 = false;                ///< with kv_int8: NVFP4 codes in those buffers instead (kernels::KvInt8::fp4)
    bool kv_k8v5 = false;               ///< rotated Q8_0 K + rotated Q5_1 V blocks (kernels::KvInt8::k8v5)
    /// The attention cache is quantized (int8, NVFP4 or K8V5) instead of fp16.
    bool kv_quantized() const { return kv_int8 || kv_k8v5; }
    /// The cache format the size helpers take: 0 fp16, 1 int8, 2 NVFP4, 3 K8V5.
    int kv_format() const { return kv_k8v5 ? 3 : kv_fp4 ? 2 : kv_int8 ? 1 : 0; }
    /// K/V streaming: each attention layer keeps its first kv_resident cells on the card and the rest in page-locked RAM,
    /// read over the bus by every decode window and staged to the card for each prompt chunk (0, or at least max_context:
    /// all on the card)
    int64_t kv_resident = 0;
    /// The KV pool: every session's per-position cells (the attention layers' and the MTP drafter's) are backed from one
    /// pool on the card as its conversation grows (core::ElasticArray over the whole context, core::KvPool), so a session
    /// costs its recurrent state and small buffers alone until it holds cells. One card, every cell on it.
    bool kv_pool = false;
    /// With the KV pool: --kv-pool full|N, the KV held from start as a floor (core/kv_floor.hpp; 0: none, the pool is elastic).
    int64_t kv_floor = 0;
    /// The layers this card holds and runs, [layer_begin, layer_end) (layer_end 0: to the last); its sessions keep the cells
    /// and recurrent state of those layers only.
    int layer_begin = 0, layer_end = 0;
    core::FileRange mmproj;             ///< the vision projector (vision/mmproj)
    std::string projector = "qwen3vl_merger";   ///< its clip.projector_type
    /// Decode windows read the Q8_0 matrices (the head too) from copies in Q8 planes on the window gemm, as a routed-expert
    /// model's dense matrices: about the weights' bytes again in VRAM, decode at the window gemm's speed (prompt chunks
    /// keep reading the blocks through MMQ)
    bool decode_planes = false;
    /// A routed-expert model's dense matrices as Q8 planes for decode windows (copies, about the dense weights again).
    /// False: the windows read the Q8_0 blocks, and an expert tier has that room for more experts on the card (dense/tier.hpp).
    bool expert_planes = true;
    /// A block drafter that attends the whole context (BlockDrafter::whole_context) keeps its cells by position: with
    /// the KV pool its rings are pool arrays, parked and restored with the conversation's cells, and a batch window that
    /// drafts nothing leaves its context rows waiting (written together later). False: the rings are reserved whole,
    /// kept in the running state and written every window, for any drafter.
    bool drafter_cells = false;
    std::string arch;                  ///< the architecture name, for messages
};

class Model;
void destroy(Model* m);
struct ModelDeleter {
    void operator()(Model* m) const { destroy(m); }
};
using ModelPtr = std::unique_ptr<Model, ModelDeleter>;

/// The model's shared state: geometry, weights, and what its sessions use one at a time (scratch, the image encoder).
/// Sessions run one after another on the serving thread; each call leaves its stream idle. The decode windows of several
/// sessions (at most kWindow rows in all) run as one batch through `ModelSession::decode_batch`.
ModelPtr make_model(const Geometry& g, const Weights& w, const Options& o, std::string& err);
/// Once the weights have landed (make_model takes them still to be read): the forms decode windows read made from them
/// (the block drafter's planes and copies).
bool attach_drafter(Model& m, std::string& err);
class TierExperts;
/// A model whose routed experts a TierExperts places (Layer::tier_layer): windows and prompt chunks read its tables. Owned
/// by the caller, which keeps it past the model.
void attach_tier(Model& m, TierExperts* tier);
/// Once made: the device bytes its start still takes past `reserve` (the prompt workspaces, the windows' graphs and one
/// conversation of the whole context from the KV pool), what an expert tier opened now leaves free.
uint64_t start_room(const Model& m, uint64_t reserve);
std::unique_ptr<model::ModelSession> make_session(Model& m, std::string& err);
/// With the KV pool, once every session is made: the prompt workspaces placed, then the pool sized from the device memory
/// left past `reserve` bytes and the spare the batch windows' graphs take; it holds one session of the whole context and the
/// floor --kv-pool asks for the slots asked (kv_floor_shape) beside their graphs, or fails (core::kv_pool_context_refusal,
/// core::check_kv_floors: the floor's refusal names the largest count this start holds). Without it nothing.
bool size_kv_pool(Model& m, uint64_t reserve, std::string& err);
/// With the KV pool: the device memory a slot's own window graphs take while it runs (one per window length it runs
/// alone, a few MiB each), counted in the pool's budget beside its pages (core::PooledKv::set_unmapped).
constexpr uint64_t kSessionGraphs = 32ull << 20;
/// With the KV pool: the per-position caches of a session on the card that holds layers [o.layer_begin, o.layer_end), each
/// one's bytes a position in the order the session lays them side by side (core::PooledKv::add_cells): every attention
/// layer's K and V (and their scales), then the MTP drafter's on the card that holds layer 0.
std::vector<uint64_t> pool_cells(const Geometry& g, const Options& o);
/// With the KV pool: the KV floor (--kv-pool full|N, core::KvFloorShape) from the geometry and the options alone, the one
/// size_kv_pool holds and --gpu-plan lays out. A conversation maps the first session's own region (its recurrent state with
/// the second GDN buffer, logits, drafters' state) and its cells, in whole granules of `gran`; the floor is held last.
core::KvFloorShape kv_floor_shape(const Geometry& g, const Options& o, const BlockDrafter& bd, uint64_t gran);
/// With the KV pool: whether one more session (its device memory outside the pool) still leaves the pool one conversation of
/// the whole context (true without). A floor (--kv-pool full|N) is not counted: it is sized for
/// the slots asked and refused in size_kv_pool, so a refused start and one with the count it names make the same slots. Sessions
/// cost the pool nothing idle: running ones are admitted by its pages, and the newest give way to a conversation the pool
/// cannot otherwise hold (preemption).
bool room_for_session(Model& m, uint64_t reserve);
/// Layers a prompt split's card may hold (the last ones): the most its share's cut puts there.
constexpr int kPromptSplitLayers = 20;
/// The prompt split: CUDA device `dev` reads layers [l_min, n_layers) of long prompts' chunks while the main card reads the
/// next chunk's first layers.  `w` holds the weights of those layers on `dev` (the others empty), still to be read.
/// Allocates the stage (its session, buffers and hand-off memory); called with the main card current, before any session
/// is made.  True with no stage when the context is too short for one.
bool plan_prompt_split(Model& m, int dev, int l_min, const Weights& w, std::string& err);
/// Once the stage's weights have landed: one chunk of zero rows through its layers, so that its kernels are loaded before the first
/// prompt reads them (a lazily loaded kernel stalls the main card's queue).  Its state is left empty.  True with no stage.
bool warm_prompt_split(Model& m, std::string& err);
/// The layer split: CUDA device `dev` holds layers [cut, end) of `w` (their weights already on `dev`, the others empty) with
/// their cells and recurrent state, and runs them in every decode window and prompt chunk of `m`, which holds the layers
/// before `cut`.  `end` 0 runs through the last layer.  A card that already forwards to another keeps that hand-off; the
/// card attached here takes the new one.  Called with the parent card current (the main card, for the first stage), before
/// any session is made.  Products are planned as the card that holds layer 0, so every stage matches that card to the bit.
bool attach_split(Model& m, int dev, int cut, const Weights& w, std::string& err, int layer_end = 0);
/// Layers across `n_cards` (3 or more). `bounds` has `n_cards + 1` entries (0 .. n_layers), `devs[c]` is the CUDA device of
/// card c (`devs[0]` is the main card), and `ws[c]` holds that card's layers. Card 0 is `m`, already built.
bool attach_split_chain(Model& m, const int* devs, const int* bounds, const Weights* ws, int n_cards, std::string& err);
/// Main-card bytes a second card's stage keeps (its hand-off buffers and the drafter features it holds back).
uint64_t stage_main_bytes(const Geometry& g, const BlockDrafter& drafter);
/// Main-card bytes a prompt split keeps (its hand-off buffers and the drafter features it holds back); 0 when a context of
/// `max_context` cells is too short for one.
uint64_t prompt_split_main_bytes(const Geometry& g, const BlockDrafter& drafter, int64_t max_context);
/// The cells of each attention layer a session keeps on the card (kv_resident's rule).
int64_t resident_cells(int64_t max_context, int64_t kv_resident);
/// Device bytes one session takes (its KV cells on the card, recurrent states and window rows) on a card that holds layers
/// [lb, le) (le 0: to the last); the logits and the drafter's state on the card that holds layer 0.
uint64_t session_bytes(const Geometry& g, int64_t max_context, bool mtp, int kv = 0, int64_t kv_resident = 0, int lb = 0,
                       int le = 0);
/// Device bytes one session's cells and recurrent state take in layer `il`.
uint64_t session_layer_bytes(const Geometry& g, int il, int64_t max_context, int kv, int64_t kv_resident);
/// Page-locked host bytes one session's streamed K/V takes (0 without streaming).
uint64_t session_host_bytes(const Geometry& g, int64_t max_context, int kv, int64_t kv_resident);
/// Device bytes the model's shared scratch takes for `sessions` sessions (with streaming, the VRAM copy a prompt chunk reads
/// one layer's far cells from).
uint64_t shared_bytes(const Geometry& g, int64_t max_context, int sessions, int kv = 0, int64_t kv_resident = 0);
/// Device bytes a session's block drafter keeps (its context ring and its window rows); 0 without one. `cells_apart`:
/// without the rings of a drafter that attends the whole context (BlockDrafter::whole_context), which the KV pool backs
/// as the conversation grows.
uint64_t block_session_bytes(const Geometry& g, const BlockDrafter& bd, bool cells_apart = false);
/// Device bytes one position of context takes from the KV pool: every attention layer's cell on the card, and the MTP
/// drafter's.
uint64_t position_bytes(const Geometry& g, const Options& o);
/// What the KV pool leaves free beside the reserve for what the engine allocates later (the batch windows' graphs, the image
/// encoder's per-request buffers).
uint64_t pool_spare_bytes(const Options& o);
/// The bytes of the Q8_0 planes copy the decode windows read of a matrix of `type` (decode_planes, decode_drafter): a
/// Q8_0 matrix whose rows are whole 256-value groups; 0 for any other, which they read as it is.
uint64_t q8_planes_bytes(int type, int64_t rows, int64_t cols);
/// The rows of the MTP drafter's head (mtp_vocab): the first 65536 tokens of an F8 or NVFP4-planes head, else every row.
int64_t mtp_head_rows(int head_type, int64_t head_rows, int64_t n_vocab);
/// Device bytes a one-card start of `o` holds beside its weights and its sessions: the decode windows' arena, the prompt
/// workspaces of a full chunk, the routed experts' scratch, and the prompt copies of streamed or NVFP4 cells.
uint64_t start_scratch_bytes(const Geometry& g, const Options& o, const BlockDrafter& bd);
/// What a two-card layer split divides for `o` (its sessions, context and drafter): per layer its weights (`layer_weights`)
/// and every slot's cells and state there; per card what it holds whatever its layers: the main card `main_weights` (head,
/// norms, drafter), the shared scratch, each slot's rest and the hand-off buffers, the second card its scratch and landing
/// residuals. The rooms are the caller's.
model::SplitSpec split_spec(const Geometry& g, const Options& o, const BlockDrafter& bd, const std::vector<uint64_t>& layer_weights,
                            uint64_t main_weights, int n_cards = 2);

}  // namespace basalt::dense
