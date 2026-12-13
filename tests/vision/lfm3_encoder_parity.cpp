// tests/vision/lfm3_encoder_parity.cpp - the LFM3-VL tower on the shared encoder, on random weights (no model file).
//
//   lfm3_encoder_parity
//
// Writes a projector GGUF of the lfm3_vl layout (two layers at the real widths: a gated 3 x 3 convolution, then grouped-query
// attention; the converter's tensor names and types) and checks each of the tower's own kernels against double precision on
// the host: the RMS norm, the gated depthwise convolution over the patch grid (merge order in and out, zero padding at the
// edges), the per-head norms, axial turns and key/value expansion of q, k and v, and the SiLU gate. Then the CUDA encoder
// against a host reference of the whole tower (double products of the same bf16 inputs, double norms and softmax) per stage on
// grids of 2 x 2, 6 x 10 and 16 x 12 patches; a video group (both taps of every patch the picture's own) against the picture;
// and a microbench line for each of the tower's own kernels at the largest picture (4096 merged tokens: 16384 patches).
// Exit status 1 when a gate fails.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "basalt/core/model_file.hpp"
#include "basalt/vision/encoder_cuda.hpp"
#include "vision_kernels.cuh"

using namespace basalt::vision;

namespace {

constexpr int E = 1024, F = 2560, LAYERS = 2, PROJ = 256, H = 16, KV = 8, D = 64, QKV = (H + 2 * KV) * D;
constexpr float kEps = 1e-5f, kTheta = 1e6f;
int g_fail = 0;
std::mt19937 rng(37);

void verdict(const std::string& what, double got, double gate) {
    const bool ok = got <= gate;
    std::printf("%-62s %10.3e (<= %.1e) %s\n", what.c_str(), got, gate, ok ? "ok" : "FAIL");
    g_fail += !ok;
}

// ---- a GGUF writer ----------------------------------------------------------------------------------------------------
struct Gguf {
    std::string kv, infos;
    std::vector<uint8_t> data;
    int n_kv = 0, n_t = 0;
    template <class T> static void put(std::string& s, T v) { s.append((const char*) &v, sizeof v); }
    static void str(std::string& s, const std::string& v) { put<uint64_t>(s, v.size()); s += v; }
    void kv_str(const char* k, const char* v) { str(kv, k); put<uint32_t>(kv, 8); str(kv, v); ++n_kv; }
    void kv_u32(const char* k, uint32_t v) { str(kv, k); put<uint32_t>(kv, 4); put(kv, v); ++n_kv; }
    void kv_f32(const char* k, float v) { str(kv, k); put<uint32_t>(kv, 6); put(kv, v); ++n_kv; }
    void kv_f32s(const char* k, std::vector<float> v) {
        str(kv, k); put<uint32_t>(kv, 9); put<uint32_t>(kv, 6); put<uint64_t>(kv, v.size());
        for (float x : v) put(kv, x);
        ++n_kv;
    }
    void tensor(const std::string& name, std::vector<uint64_t> ne, uint32_t type, const void* p, size_t bytes) {
        str(infos, name); put<uint32_t>(infos, (uint32_t) ne.size());
        for (uint64_t d : ne) put(infos, d);
        put(infos, type); put<uint64_t>(infos, data.size());
        data.insert(data.end(), (const uint8_t*) p, (const uint8_t*) p + bytes);
        data.resize((data.size() + 31) / 32 * 32);
        ++n_t;
    }
    std::string bytes() const {
        std::string h = "GGUF";
        put<uint32_t>(h, 3); put<uint64_t>(h, (uint64_t) n_t); put<uint64_t>(h, (uint64_t) n_kv);
        h += kv; h += infos;
        h.resize((h.size() + 31) / 32 * 32);
        return h + std::string((const char*) data.data(), data.size());
    }
};

uint16_t bf16(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1)) >> 16);
}
float unbf16(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}
float rb(float v) { return unbf16(bf16(v)); }
float rh(float v) { return __half2float(__float2half_rn(v)); }

std::vector<float> randn(size_t n, float sd, float mean = 0.f) {
    std::normal_distribution<float> nd(mean, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = rb(nd(rng));
    return v;
}

std::map<std::string, std::vector<float>> W;   // the weights as the file keeps them

void add_f32(Gguf& g, const std::string& name, std::vector<uint64_t> ne, std::vector<float> v) {
    g.tensor(name, ne, 0, v.data(), v.size() * 4);
    W[name] = std::move(v);
}
void add_bf16(Gguf& g, const std::string& name, std::vector<uint64_t> ne, std::vector<float> v) {
    std::vector<uint16_t> b(v.size());
    for (size_t i = 0; i < v.size(); ++i) { b[i] = bf16(v[i]); v[i] = unbf16(b[i]); }
    g.tensor(name, ne, 30, b.data(), b.size() * 2);
    W[name] = std::move(v);
}

void write_gguf(const char* path) {
    Gguf g;
    g.kv_str("general.architecture", "clip");
    g.kv_str("clip.projector_type", "lfm3_vl");
    g.kv_u32("clip.vision.image_size", 512);
    g.kv_u32("clip.vision.patch_size", 16);
    g.kv_u32("clip.vision.embedding_length", E);
    g.kv_u32("clip.vision.feed_forward_length", F);
    g.kv_u32("clip.vision.block_count", LAYERS);
    g.kv_u32("clip.vision.attention.head_count", H);
    g.kv_u32("clip.vision.attention.head_count_kv", KV);
    g.kv_u32("clip.vision.spatial_merge_size", 2);
    g.kv_u32("clip.vision.projection_dim", PROJ);
    g.kv_f32("clip.vision.attention.layer_norm_epsilon", kEps);
    g.kv_f32("clip.vision.rope.freq_base", kTheta);
    g.kv_f32s("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
    g.kv_f32s("clip.vision.image_std", {0.5f, 0.5f, 0.5f});
    add_f32(g, "v.patch_embd.weight", {1536, E}, randn((size_t) E * 1536, 0.03f));
    add_f32(g, "v.embd_norm.weight", {E}, randn(E, 0.1f, 1.f));
    add_f32(g, "mm.ln.weight", {E}, randn(E, 0.1f, 1.f));
    add_f32(g, "mm.ln.bias", {E}, randn(E, 0.1f));
    add_bf16(g, "mm.1.weight", {4 * E, 4 * E}, randn((size_t) 16 * E * E, 0.02f));
    add_f32(g, "mm.1.bias", {4 * E}, randn(4 * E, 0.1f));
    add_bf16(g, "mm.2.weight", {4 * E, PROJ}, randn((size_t) 4 * E * PROJ, 0.02f));
    add_f32(g, "mm.2.bias", {PROJ}, randn(PROJ, 0.1f));
    for (int l = 0; l < LAYERS; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        add_f32(g, p + "ln1.weight", {E}, randn(E, 0.1f, 1.f));
        add_f32(g, p + "ln2.weight", {E}, randn(E, 0.1f, 1.f));
        if (l == 0) {   // a convolution
            add_bf16(g, p + "conv_in.weight", {E, 3 * E}, randn((size_t) 3 * E * E, 0.04f));
            add_f32(g, p + "conv_dw.weight", {9, E}, randn((size_t) 9 * E, 0.3f));
            add_bf16(g, p + "conv_out.weight", {E, E}, randn((size_t) E * E, 0.03f));
        } else {        // attention
            add_bf16(g, p + "attn_q.weight", {E, E}, randn((size_t) E * E, 0.03f));
            add_bf16(g, p + "attn_k.weight", {E, KV * D}, randn((size_t) KV * D * E, 0.03f));
            add_bf16(g, p + "attn_v.weight", {E, KV * D}, randn((size_t) KV * D * E, 0.03f));
            add_bf16(g, p + "attn_out.weight", {E, E}, randn((size_t) E * E, 0.03f));
            add_f32(g, p + "attn_q_norm.weight", {D}, randn(D, 0.1f, 1.f));
            add_f32(g, p + "attn_k_norm.weight", {D}, randn(D, 0.1f, 1.f));
        }
        add_bf16(g, p + "ffn_gate.weight", {E, F}, randn((size_t) F * E, 0.03f));
        add_bf16(g, p + "ffn_up.weight", {E, F}, randn((size_t) F * E, 0.03f));
        add_bf16(g, p + "ffn_down.weight", {F, E}, randn((size_t) E * F, 0.02f));
    }
    const std::string b = g.bytes();
    FILE* f = std::fopen(path, "wb");
    std::fwrite(b.data(), 1, b.size(), f);
    std::fclose(f);
}

double rel_l2(const float* a, const float* b, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) { num += ((double) a[i] - b[i]) * ((double) a[i] - b[i]); den += (double) b[i] * b[i]; }
    return std::sqrt(num / std::max(den, 1e-300));
}

// ---- host reference ---------------------------------------------------------------------------------------------------
void patch_pos(int t, int gx, int& py, int& px) {
    const int g = t >> 2, r = t & 3, per = gx >> 1;
    py = (g / per) * 2 + (r >> 1);
    px = (g % per) * 2 + (r & 1);
}
int merge_row(int py, int px, int gx) { return (((py >> 1) * (gx >> 1) + (px >> 1)) << 2) + ((py & 1) << 1) + (px & 1); }

// Y[M][N] = X[M][K] . W[N][K]^T in double
std::vector<float> mm(const std::vector<float>& X, const float* Wt, int M, int N, int K) {
    std::vector<float> Y((size_t) M * N);
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            double s = 0;
            const float* x = X.data() + (size_t) i * K;
            const float* w = Wt + (size_t) j * K;
            for (int k = 0; k < K; ++k) s += (double) x[k] * w[k];
            Y[(size_t) i * N + j] = (float) s;
        }
    return Y;
}
std::vector<float> rms(const std::vector<float>& x, const float* w, int n, int cols, bool round) {
    std::vector<float> y(x.size());
    for (int t = 0; t < n; ++t) {
        double q = 0;
        for (int c = 0; c < cols; ++c) q += (double) x[(size_t) t * cols + c] * x[(size_t) t * cols + c];
        const double inv = 1.0 / std::sqrt(q / cols + kEps);
        for (int c = 0; c < cols; ++c) {
            const float r = (float) (x[(size_t) t * cols + c] * inv * w[c]);
            y[(size_t) t * cols + c] = round ? rb(r) : r;
        }
    }
    return y;
}
// the gated 3 x 3 convolution from g [n][3E]
std::vector<float> conv_ref(const std::vector<float>& g, const float* w9, int gx, int gy) {
    const int n = gx * gy;
    std::vector<float> y((size_t) n * E);
    for (int t = 0; t < n; ++t) {
        int py, px;
        patch_pos(t, gx, py, px);
        for (int c = 0; c < E; ++c) {
            double s = 0;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int qy = py + dy, qx = px + dx;
                    if (qy < 0 || qy >= gy || qx < 0 || qx >= gx) continue;
                    const float* r = g.data() + (size_t) merge_row(qy, qx, gx) * 3 * E;
                    s += (double) w9[c * 9 + (dy + 1) * 3 + (dx + 1)] * ((double) r[c] * r[2 * E + c]);
                }
            y[(size_t) t * E + c] = rb((float) (g[(size_t) t * 3 * E + E + c] * s));
        }
    }
    return y;
}
// q, k, v [16][n][64] (fp16 values) from g [n][2048]
void qkv_ref(const std::vector<float>& g, const float* qn, const float* kn, int n, int gx, std::vector<float>& q,
             std::vector<float>& k, std::vector<float>& v) {
    q.assign((size_t) H * n * D, 0.f); k.assign(q.size(), 0.f); v.assign(q.size(), 0.f);
    for (int t = 0; t < n; ++t) {
        int py, px;
        patch_pos(t, gx, py, px);
        const float* row = g.data() + (size_t) t * QKV;
        for (int hh = 0; hh < H + KV; ++hh) {
            const float* src = row + hh * D;
            const float* nw = hh < H ? qn : kn;
            double ss = 0;
            for (int d = 0; d < D; ++d) ss += (double) src[d] * src[d];
            const double inv = 1.0 / std::sqrt(ss / D + kEps);
            for (int d = 0; d < D; ++d) {
                const int d2 = d < 32 ? d + 32 : d - 32, j = d & 31, fi = j & 15;
                const double a = src[d] * inv * nw[d], b = src[d2] * inv * nw[d2];
                const double ang = (double) (j < 16 ? py : px) * std::pow((double) kTheta, -(2.0 * fi) / 32.0);
                const float r = rh((float) (a * std::cos(ang) + (d < 32 ? -b : b) * std::sin(ang)));
                if (hh < H) q[((size_t) hh * n + t) * D + d] = r;
                else
                    for (int rep = 0; rep < 2; ++rep) k[((size_t) (2 * (hh - H) + rep) * n + t) * D + d] = r;
            }
        }
        for (int i = 0; i < KV * D; ++i) {
            const int kh = i / D, d = i % D;
            for (int rep = 0; rep < 2; ++rep) v[((size_t) (2 * kh + rep) * n + t) * D + d] = rh(row[(H + KV) * D + i]);
        }
    }
}
std::vector<float> attention_ref(const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v, int n) {
    std::vector<float> out((size_t) n * H * D);
    std::vector<double> s(n);
    for (int h = 0; h < H; ++h)
        for (int i = 0; i < n; ++i) {
            const float* qi = q.data() + ((size_t) h * n + i) * D;
            double mx = -1e300;
            for (int j = 0; j < n; ++j) {
                const float* kj = k.data() + ((size_t) h * n + j) * D;
                double d = 0;
                for (int c = 0; c < D; ++c) d += (double) qi[c] * kj[c];
                s[j] = d / 8.0;
                mx = std::max(mx, s[j]);
            }
            double z = 0;
            for (int j = 0; j < n; ++j) { s[j] = std::exp(s[j] - mx); z += s[j]; }
            for (int c = 0; c < D; ++c) {
                double o = 0;
                for (int j = 0; j < n; ++j) o += s[j] * v[((size_t) h * n + j) * D + c];
                out[(size_t) i * H * D + h * D + c] = rb((float) (o / z));
            }
        }
    return out;
}
// the merge-order patch rows (both taps the same: a picture) of the tower, every stage the encoder taps
std::map<std::string, std::vector<float>> reference(const std::vector<float>& patches, int gx, int gy) {
    const int n = gx * gy, m = n / 4;
    std::map<std::string, std::vector<float>> out;
    std::vector<float> wsum((size_t) E * 768);
    const std::vector<float>& wp = W["v.patch_embd.weight"];
    for (int r = 0; r < E; ++r)
        for (int c = 0; c < 3; ++c)
            for (int i = 0; i < 256; ++i)
                wsum[(size_t) r * 768 + c * 256 + i] = wp[(size_t) r * 1536 + c * 512 + i] + wp[(size_t) r * 1536 + c * 512 + 256 + i];
    std::vector<float> x = rms(mm(patches, wsum.data(), n, E, 768), W["v.embd_norm.weight"].data(), n, E, false);
    out["embed"] = x;
    for (int l = 0; l < LAYERS; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        const std::vector<float> a = rms(x, W[p + "ln1.weight"].data(), n, E, true);
        std::vector<float> y;
        if (l == 0) {
            y = conv_ref(mm(a, W[p + "conv_in.weight"].data(), n, 3 * E, E), W[p + "conv_dw.weight"].data(), gx, gy);
            y = mm(y, W[p + "conv_out.weight"].data(), n, E, E);
        } else {
            std::vector<float> wqkv(W[p + "attn_q.weight"]);
            wqkv.insert(wqkv.end(), W[p + "attn_k.weight"].begin(), W[p + "attn_k.weight"].end());
            wqkv.insert(wqkv.end(), W[p + "attn_v.weight"].begin(), W[p + "attn_v.weight"].end());
            std::vector<float> q, k, v;
            qkv_ref(mm(a, wqkv.data(), n, QKV, E), W[p + "attn_q_norm.weight"].data(), W[p + "attn_k_norm.weight"].data(), n, gx, q, k, v);
            y = mm(attention_ref(q, k, v, n), W[p + "attn_out.weight"].data(), n, E, E);
        }
        for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
        const std::vector<float> a2 = rms(x, W[p + "ln2.weight"].data(), n, E, true);
        const std::vector<float> gg = mm(a2, W[p + "ffn_gate.weight"].data(), n, F, E), uu = mm(a2, W[p + "ffn_up.weight"].data(), n, F, E);
        std::vector<float> hh((size_t) n * F);
        for (size_t i = 0; i < hh.size(); ++i) hh[i] = rb((float) (gg[i] / (1.0 + std::exp(-(double) gg[i])) * uu[i]));
        const std::vector<float> dn = mm(hh, W[p + "ffn_down.weight"].data(), n, E, F);
        for (size_t i = 0; i < x.size(); ++i) x[i] += dn[i];
        out["layer_out." + std::to_string(l)] = x;
    }
    std::vector<float> a((size_t) n * E);
    for (int t = 0; t < n; ++t) {
        double s = 0, q = 0;
        for (int c = 0; c < E; ++c) s += x[(size_t) t * E + c];
        const double mean = s / E;
        for (int c = 0; c < E; ++c) q += (x[(size_t) t * E + c] - mean) * (x[(size_t) t * E + c] - mean);
        const double inv = 1.0 / std::sqrt(q / E + 1e-6);
        for (int c = 0; c < E; ++c)
            a[(size_t) t * E + c] = rb((float) ((x[(size_t) t * E + c] - mean) * inv * W["mm.ln.weight"][c] + W["mm.ln.bias"][c]));
    }
    out["post_ln"] = a;
    std::vector<float> h1 = mm(a, W["mm.1.weight"].data(), m, 4 * E, 4 * E);
    for (int t = 0; t < m; ++t)
        for (int c = 0; c < 4 * E; ++c) {
            const double z = (double) h1[(size_t) t * 4 * E + c] + W["mm.1.bias"][c];
            h1[(size_t) t * 4 * E + c] = rb((float) (0.5 * z * (1.0 + std::erf(z / std::sqrt(2.0)))));
        }
    std::vector<float> o = mm(h1, W["mm.2.weight"].data(), m, PROJ, 4 * E);
    for (int t = 0; t < m; ++t)
        for (int c = 0; c < PROJ; ++c) o[(size_t) t * PROJ + c] += W["mm.2.bias"][c];
    out["out"] = o;
    return out;
}

// ---- the kernels alone ------------------------------------------------------------------------------------------------
template <class T>
T* dev(const std::vector<float>& h) {
    T* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(T));
    if constexpr (sizeof(T) == 4) cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
    return d;
}
std::vector<float> back_bf16(const __nv_bfloat16* d, size_t n) {
    std::vector<__nv_bfloat16> b(n);
    cudaMemcpy(b.data(), d, n * 2, cudaMemcpyDeviceToHost);
    std::vector<float> h(n);
    for (size_t i = 0; i < n; ++i) h[i] = __bfloat162float(b[i]);
    return h;
}
std::vector<float> back_half(const __half* d, size_t n) {
    std::vector<__half> b(n);
    cudaMemcpy(b.data(), d, n * 2, cudaMemcpyDeviceToHost);
    std::vector<float> h(n);
    for (size_t i = 0; i < n; ++i) h[i] = __half2float(b[i]);
    return h;
}

void check_kernels(int gx, int gy) {
    const int n = gx * gy;
    const std::string tag = " (" + std::to_string(gx) + " x " + std::to_string(gy) + " patches)";
    // RMS norm, bf16 out and fp32 in place
    {
        const std::vector<float> x = randn((size_t) n * E, 1.f), w = randn(E, 0.1f, 1.f);
        float *dx = dev<float>(x), *dw = dev<float>(w);
        __nv_bfloat16* dy = nullptr;
        cudaMalloc(&dy, (size_t) n * E * 2);
        launch_gconv_rmsnorm(dx, dw, dy, n, kEps, nullptr);
        launch_gconv_rmsnorm(dx, dw, nullptr, n, kEps, nullptr);
        std::vector<float> got_inplace((size_t) n * E);
        cudaMemcpy(got_inplace.data(), dx, got_inplace.size() * 4, cudaMemcpyDeviceToHost);
        verdict("RMS norm to bf16, against the host" + tag, rel_l2(back_bf16(dy, (size_t) n * E).data(), rms(x, w.data(), n, E, true).data(), (size_t) n * E), 4e-3);
        verdict("RMS norm in place, against the host" + tag, rel_l2(got_inplace.data(), rms(x, w.data(), n, E, false).data(), (size_t) n * E), 1e-6);
        cudaFree(dx); cudaFree(dw); cudaFree(dy);
    }
    // the gated convolution
    {
        const std::vector<float> g = randn((size_t) n * 3 * E, 1.f), w9 = randn((size_t) 9 * E, 0.3f);
        float *dg = dev<float>(g), *dw = dev<float>(w9);
        __nv_bfloat16* dy = nullptr;
        cudaMalloc(&dy, (size_t) n * E * 2);
        launch_gconv_conv(dg, dw, dy, gx, gy, nullptr);
        verdict("gated 3 x 3 convolution, against the host" + tag, rel_l2(back_bf16(dy, (size_t) n * E).data(), conv_ref(g, w9.data(), gx, gy).data(), (size_t) n * E), 4e-3);
        cudaFree(dg); cudaFree(dw); cudaFree(dy);
    }
    // q, k and v: normed, turned, the key/value heads expanded
    {
        const std::vector<float> g = randn((size_t) n * QKV, 1.f), qn = randn(D, 0.1f, 1.f), kn = randn(D, 0.1f, 1.f);
        float *dg = dev<float>(g), *dq = dev<float>(qn), *dk = dev<float>(kn);
        __half *q = nullptr, *k = nullptr, *v = nullptr;
        for (__half** p : {&q, &k, &v}) cudaMalloc(p, (size_t) H * n * D * 2);
        launch_gconv_qkv(dg, dq, dk, q, k, v, n, gx, kTheta, kEps, nullptr);
        std::vector<float> rq, rk, rv;
        qkv_ref(g, qn.data(), kn.data(), n, gx, rq, rk, rv);
        verdict("q normed and turned, against the host" + tag, rel_l2(back_half(q, rq.size()).data(), rq.data(), rq.size()), 2e-3);
        verdict("k normed, turned and expanded, against the host" + tag, rel_l2(back_half(k, rk.size()).data(), rk.data(), rk.size()), 2e-3);
        verdict("v expanded, against the host" + tag, rel_l2(back_half(v, rv.size()).data(), rv.data(), rv.size()), 1e-3);
        cudaFree(dg); cudaFree(dq); cudaFree(dk); cudaFree(q); cudaFree(k); cudaFree(v);
    }
    // the SiLU gate
    {
        const std::vector<float> g = randn((size_t) n * 2 * F, 2.f);
        float* dg = dev<float>(g);
        __nv_bfloat16* dy = nullptr;
        cudaMalloc(&dy, (size_t) n * F * 2);
        launch_gconv_silu_gate(dg, dy, n, F, nullptr);
        std::vector<float> ref((size_t) n * F);
        for (int t = 0; t < n; ++t)
            for (int c = 0; c < F; ++c) {
                const double a = g[(size_t) t * 2 * F + c], b = g[(size_t) t * 2 * F + F + c];
                ref[(size_t) t * F + c] = rb((float) (a / (1.0 + std::exp(-a)) * b));
            }
        verdict("SiLU gate, against the host" + tag, rel_l2(back_bf16(dy, ref.size()).data(), ref.data(), ref.size()), 4e-3);
        cudaFree(dg); cudaFree(dy);
    }
}

// ---- the encoder --------------------------------------------------------------------------------------------------------
void check_encoder(const basalt::core::FileRange& fr, int gx, int gy) {
    Mmproj mp;
    std::string err;
    if (!mp.open(fr, err, "lfm3_vl")) { std::printf("open: %s\n", err.c_str()); g_fail++; return; }
    const int n = gx * gy, m = n / 4;
    CudaEncoder gpu;
    if (!gpu.init(mp, m, err)) { std::printf("cuda init: %s\n", err.c_str()); g_fail++; return; }
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<float> patches((size_t) n * 768);
    for (float& v : patches) v = u(rng);
    std::map<std::string, std::vector<float>> d;
    std::vector<float> od;
    const Size canvas{gx * 16, gy * 16};
    if (!gpu.encode(patches, canvas, od, [&](const std::string& nm, const float* p, size_t k) { d[nm].assign(p, p + k); })) {
        std::printf("encode failed: %s\n", gpu.last_error().c_str());
        g_fail++;
        return;
    }
    const std::map<std::string, std::vector<float>> c = reference(patches, gx, gy);
    const std::string tag = " (" + std::to_string(gx) + " x " + std::to_string(gy) + " patches)";
    for (const auto& kv : c) {
        const std::vector<float>& got = kv.first == "out" ? od : d[kv.first];
        if (got.size() != kv.second.size()) { verdict(kv.first + tag + " (size)", (double) got.size(), (double) kv.second.size()); continue; }
        verdict(kv.first + ", GPU against the host" + tag, rel_l2(got.data(), kv.second.data(), got.size()), kv.first == "embed" ? 1e-5 : 3e-2);
    }
    // a video group whose two taps are the picture's patch: the patch product of the taps apart equals the summed one's up
    // to float rounding, which the later bf16 roundings carry to the output at the level of the host comparisons
    std::vector<float> pair((size_t) n * 1536), op;
    for (int t = 0; t < n; ++t)
        for (int ch = 0; ch < 3; ++ch)
            for (int tap = 0; tap < 2; ++tap)
                std::memcpy(&pair[(size_t) t * 1536 + ch * 512 + tap * 256], &patches[(size_t) t * 768 + ch * 256], 256 * 4);
    std::vector<float> pe;
    if (!gpu.encode(pair, canvas, op, [&](const std::string& nm, const float* p, size_t k) { if (nm == "embed") pe.assign(p, p + k); })) {
        std::printf("encode (video group) failed\n");
        g_fail++;
        return;
    }
    verdict("video group of the picture twice: embed, against the picture" + tag, rel_l2(pe.data(), d["embed"].data(), pe.size()), 1e-5);
    verdict("video group of the picture twice: out, against the picture" + tag, rel_l2(op.data(), od.data(), od.size()), 3e-2);
}

template <class Fn>
double time_us(Fn fn) {
    fn();
    cudaDeviceSynchronize();
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < 10; ++i) fn();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms * 1000.0 / 10;
}

void bench() {
    const int gx = 128, gy = 128, n = gx * gy;
    float *x = nullptr, *g = nullptr, *vec = nullptr;
    __nv_bfloat16* act = nullptr;
    __half *q = nullptr, *k = nullptr, *v = nullptr;
    cudaMalloc(&x, (size_t) n * E * 4);
    cudaMalloc(&g, (size_t) n * 2 * F * 4);
    cudaMalloc(&vec, (size_t) 9 * E * 4);
    cudaMalloc(&act, (size_t) n * F * 2);
    for (__half** p : {&q, &k, &v}) cudaMalloc(p, (size_t) H * n * D * 2);
    cudaMemset(x, 0, (size_t) n * E * 4);
    cudaMemset(g, 0, (size_t) n * 2 * F * 4);
    cudaMemset(vec, 0, (size_t) 9 * E * 4);
    auto line = [](const char* what, double us, double bytes) {
        std::printf("  bench %-44s %9.1f us/call  %6.0f GB/s\n", what, us, bytes / (us * 1e-6) / 1e9);
    };
    line("RMS norm to bf16 (16384 x 1024)", time_us([&] { launch_gconv_rmsnorm(x, vec, act, n, kEps, nullptr); }), (double) n * E * 6);
    line("gated 3 x 3 convolution (128 x 128 patches)", time_us([&] { launch_gconv_conv(g, vec, act, gx, gy, nullptr); }),
         (double) n * 3 * E * 4 + (double) n * E * 2);
    line("q, k, v normed, turned, expanded (16384 rows)",
         time_us([&] { launch_gconv_qkv(g, vec, vec, q, k, v, n, gx, kTheta, kEps, nullptr); }),
         (double) n * QKV * 4 + (double) n * 3 * H * D * 2);
    line("SiLU gate (16384 x 2560)", time_us([&] { launch_gconv_silu_gate(g, act, n, F, nullptr); }), (double) n * F * 10);
    line("residual add (16384 x 1024)", time_us([&] { launch_add(x, g, (size_t) n * E, nullptr); }), (double) n * E * 12);
    for (void* p : {(void*) x, (void*) g, (void*) vec, (void*) act, (void*) q, (void*) k, (void*) v}) cudaFree(p);
}

}  // namespace

int main() {
    if (cudaFree(nullptr) != cudaSuccess) { std::printf("no CUDA device\n"); return 77; }
    const std::string path = "lfm3_encoder_parity.gguf";
    write_gguf(path.c_str());
    check_kernels(2, 2);
    check_kernels(6, 10);
    check_kernels(32, 22);
    basalt::core::FileRange fr;
    fr.path = path;
    check_encoder(fr, 2, 2);
    check_encoder(fr, 6, 10);
    check_encoder(fr, 16, 12);
    std::remove(path.c_str());
    bench();
    std::printf("%s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
