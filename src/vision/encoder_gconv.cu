// src/vision/encoder_gconv.cu - the gated-convolution tower of CudaEncoder (encoder_cuda_impl.cuh): its weight image and its run.
#include "encoder_cuda_impl.cuh"

namespace basalt::vision {

// The gated-convolution tower's weight image: the patch product F32 (the taps summed for a picture, apart for a video group), the
// matrices bf16 (q, k and v one, the MLP's gate and up one), the norms, the convolution kernels and the biases F32.
bool CudaEncoder::Impl::stage_gconv(const Mmproj& m, bool pinned, std::string& e) {
    const Hparams& h = m.hp();
    layers = h.layers;
    proj = h.proj;
    eps = h.eps;
    theta = h.rope_theta;
    if (theta <= 0.f) { e = "unexpected projector hyper-parameters"; return false; }
    lattn.assign(layers, 0);
    for (int l = 0; l < layers; ++l) lattn[l] = m.find("v.blk." + std::to_string(l) + ".attn_q.weight") != nullptr;
    const int KV = kGconvKv * D, QKV = E + 2 * KV;
    size_t cur = 0;
    auto take = [&](size_t bytes) { const size_t o = cur; cur += up(bytes); return o; };
    o_wpatch = take((size_t) E * 768 * 4);
    o_wpatch2 = take((size_t) E * 1536 * 4);
    o_embn = take((size_t) E * 4);
    o_postw = take((size_t) E * 4);
    o_postb = take((size_t) E * 4);
    o_bm0 = take((size_t) 4 * E * 4);
    o_bm2 = take((size_t) proj * 4);
    o_wm0 = take((size_t) 4 * E * 4 * E * 2);
    o_wm2 = take((size_t) 4 * E * proj * 2);
    LO.assign(layers, {});
    for (int l = 0; l < layers; ++l) {
        LayerOff& y = LO[l];
        y.ln1w = take(E * 4); y.ln2w = take(E * 4);
        if (lattn[l]) {
            y.qn = take(D * 4); y.kn = take(D * 4);
            y.wqkv = take((size_t) QKV * E * 2);
        } else {
            y.apost = take((size_t) E * 9 * 4);
            y.wqkv = take((size_t) 3 * E * E * 2);
        }
        y.wo = take((size_t) E * E * 2);
        y.wup = take((size_t) 2 * F * E * 2); y.wdown = take((size_t) E * F * 2);
    }
    wbytes = cur;
    release_image();
    if (pinned) {
        int img_dev = -1;
        if (cudaGetDevice(&img_dev) == cudaSuccess) image_device = img_dev;
        else { (void) cudaGetLastError(); image_device = -1; }
        if (cudaHostAlloc((void**) &image, wbytes, cudaHostAllocDefault) != cudaSuccess) {
            (void) cudaGetLastError();
            image = nullptr;
            image_device = -1;
            e = "cannot pin the encoder weights";
            return false;
        }
        image_pinned = true;
    } else {
        image = (uint8_t*) std::malloc(wbytes);
        image_pinned = false;
        image_device = -1;
        if (!image) { e = "out of memory"; return false; }
    }
    std::memset(image, 0, wbytes);
    std::string er;
    bool ok = true;
    auto put = [&](size_t off, const std::string& n, uint32_t type, int64_t count, size_t esize) {
        const auto* t = m.need(n, type, count, er);
        if (!t) { ok = false; return; }
        std::memcpy(image + off, t->data, (size_t) count * esize);
    };
    auto f32 = [&](size_t off, const std::string& n, int64_t c) { put(off, n, 0, c, 4); };
    auto b16 = [&](size_t off, const std::string& n, int64_t c) { put(off, n, 30, c, 2); };
    if (const auto* w = m.need("v.patch_embd.weight", 0, (int64_t) E * 1536, er)) {   // [E][channel][tap][16][16]
        const float* src = (const float*) w->data;
        std::memcpy(image + o_wpatch2, src, (size_t) E * 1536 * 4);
        float* sum = (float*) (image + o_wpatch);
        for (size_t r = 0; r < (size_t) E; ++r)
            for (size_t c = 0; c < 3; ++c)
                for (size_t i = 0; i < 256; ++i)
                    sum[r * 768 + c * 256 + i] = src[r * 1536 + c * 512 + i] + src[r * 1536 + c * 512 + 256 + i];
    } else ok = false;
    f32(o_embn, "v.embd_norm.weight", E);
    f32(o_postw, "mm.ln.weight", E);
    f32(o_postb, "mm.ln.bias", E);
    f32(o_bm0, "mm.1.bias", 4 * E);
    f32(o_bm2, "mm.2.bias", proj);
    b16(o_wm0, "mm.1.weight", (int64_t) 4 * E * 4 * E);
    b16(o_wm2, "mm.2.weight", (int64_t) 4 * E * proj);
    for (int l = 0; ok && l < layers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        const LayerOff& y = LO[l];
        f32(y.ln1w, p + "ln1.weight", E); f32(y.ln2w, p + "ln2.weight", E);
        if (lattn[l]) {
            f32(y.qn, p + "attn_q_norm.weight", D); f32(y.kn, p + "attn_k_norm.weight", D);
            b16(y.wqkv, p + "attn_q.weight", (int64_t) E * E);
            b16(y.wqkv + (size_t) E * E * 2, p + "attn_k.weight", (int64_t) KV * E);
            b16(y.wqkv + (size_t) (E + KV) * E * 2, p + "attn_v.weight", (int64_t) KV * E);
            b16(y.wo, p + "attn_out.weight", (int64_t) E * E);
        } else {
            f32(y.apost, p + "conv_dw.weight", (int64_t) E * 9);
            b16(y.wqkv, p + "conv_in.weight", (int64_t) 3 * E * E);
            b16(y.wo, p + "conv_out.weight", (int64_t) E * E);
        }
        b16(y.wup, p + "ffn_gate.weight", (int64_t) F * E);
        b16(y.wup + (size_t) F * E * 2, p + "ffn_up.weight", (int64_t) F * E);
        b16(y.wdown, p + "ffn_down.weight", (int64_t) E * F);
    }
    if (!ok) { e = er; release_image(); return false; }
    return true;
}

// The gated-convolution tower on one picture's (or one video group's) patch rows in merge order.
bool CudaEncoder::Impl::run_gconv(const std::vector<float>& patches, Size canvas, std::vector<float>& out, const TapFn& tap) {
    if (!arena || nmax <= 0 || canvas.w <= 0 || canvas.h <= 0) {
        fail("image outside the sized range");
        return false;
    }
    const int gx = canvas.w / 16, gy = canvas.h / 16;
    const int64_t n64 = (int64_t) gx * (int64_t) gy;
    if (gx <= 0 || gy <= 0 || (gx & 1) != 0 || (gy & 1) != 0 || n64 > nmax) {
        fail("image outside the sized range");
        return false;
    }
    const int n = (int) n64, m = n / 4;
    const bool pair = (int64_t) patches.size() == (int64_t) n * 1536;   // a video group: the two taps apart
    if (!pair && (int64_t) patches.size() != (int64_t) n * 768) {
        fail("image outside the sized range");
        return false;
    }
    const basalt::core::OnDevice od(device);
    StreamSyncOnFail guard{stream};
    auto host_tap = [&](const std::string& name, const void* dev, size_t count, bool bf) -> bool {
        if (!tap) return true;
        CK(cudaStreamSynchronize(stream));
        std::vector<float> h(count);
        if (!bf) CK(basalt::core::device_copy(h.data(), dev, count * 4, cudaMemcpyDeviceToHost));
        else {
            std::vector<__nv_bfloat16> b(count);
            CK(basalt::core::device_copy(b.data(), dev, count * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < count; ++i) h[i] = __bfloat162float(b[i]);
        }
        tap(name, h.data(), count);
        return true;
    };
    float* in = pair ? g : d_patches;   // a video group's rows are twice as wide: the product buffer is free until the first layer
    CK(cudaMemcpyAsync(in, patches.data(), patches.size() * 4, cudaMemcpyHostToDevice, stream));
    if (!gemm_f32(in, pair ? wpatch2 : wpatch, x, n, E, pair ? 1536 : 768)) return false;
    launch_gconv_rmsnorm(x, embn, nullptr, n, eps, stream);
    if (!host_tap("embed", x, (size_t) n * E, false)) return false;
    const int QKV = E + 2 * kGconvKv * D;
    const float scale_log2 = (1.0f / sqrtf((float) D)) * 1.4426950408889634f;
    for (int l = 0; l < layers; ++l) {
        const Layer& y = L[l];
        launch_gconv_rmsnorm(x, y.ln1w, act, n, eps, stream);
        if (lattn[l]) {
            if (!gemm_bf16(act, y.wqkv, g, n, QKV, E)) return false;
            launch_gconv_qkv(g, y.qn, y.kn, qh, kh, vh, n, gx, theta, eps, stream);
            launch_attention(qh, kh, vh, act, n, 0, n, D, scale_log2, stream);
        } else {
            if (!gemm_bf16(act, y.wqkv, g, n, 3 * E, E)) return false;
            launch_gconv_conv(g, y.apost, act, gx, gy, stream);
        }
        if (!gemm_bf16(act, y.wo, g, n, E, E)) return false;
        launch_add(x, g, (size_t) n * E, stream);
        launch_gconv_rmsnorm(x, y.ln2w, act, n, eps, stream);
        if (!gemm_bf16(act, y.wup, g, n, 2 * F, E)) return false;
        launch_gconv_silu_gate(g, act, n, F, stream);
        if (!gemm_bf16(act, y.wdown, g, n, E, F)) return false;
        launch_add(x, g, (size_t) n * E, stream);
        if (!host_tap("layer_out." + std::to_string(l), x, (size_t) n * E, false)) return false;
    }
    // a merge block's four rows follow each other: the normed rows are the first product's [m][4E] input
    launch_layernorm(x, postw, postb, act, n, E, 1e-6f, stream);
    if (!host_tap("post_ln", act, (size_t) n * E, true)) return false;
    if (!gemm_bf16(act, wm0, g, m, 4 * E, 4 * E)) return false;
    launch_bias_gelu_erf(g, bm0, act, m, 4 * E, stream);
    if (!gemm_bf16(act, wm2, g, m, proj, 4 * E)) return false;
    launch_bias_copy(g, bm2, d_out, m, proj, stream);
    out.resize((size_t) m * proj);
    CK(cudaMemcpyAsync(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost, stream));
    CK(cudaStreamSynchronize(stream));
    CK(cudaGetLastError());
    guard.ok = true;
    if (tap) tap("out", out.data(), out.size());
    return true;
}

}  // namespace basalt::vision
