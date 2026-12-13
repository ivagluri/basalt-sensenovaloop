"""An lfm3 pack (LiquidAI's LFM3 family) from its checkpoint, for tools/convert/convert.py: the language model on the shared
dense stack, named as the qwen35 pack names the parts it shares (checkpoint_qwen35.py's plan converts it), and what LFM3
adds. The family's checkpoints hold the same language model in different places (LAYOUTS, put into LFM3-VL's by adopt):
LFM3-1.7B alone, LFM3-VL-2B and LFM3-Omni-2B beside a vision tower (and Omni's audio parts), LFM3-Audio-2B beside audio
parts. The language model and any vision tower are converted; the audio encoder, depth decoder and codec are not.

  layers           24 of three kinds (config.json layer_types): a gated short convolution (conv), attention over the
                   whole context (full_attention) or over a sliding window (sliding_attention); a SwiGLU FFN in each
  short conv       in_proj [3 H][H] (B, C, x), the depthwise causal kernel [H][L_cache] (F32), out_proj [H][H]:
                   out_proj(C * conv(B * x)) (shortconv.in_proj / .conv / .out_proj)
  norms            plain RMS norms as stored (the dense stack folds no offset), around each sublayer: its input norm and
                   its output's (sandwich: post_mixer_norm, post_ffn_norm)
  attention gate   one sigmoid gate per head (self_attn.gate_proj, [n_head][H]): attn_q is written as the dense stack's
                   [query | gate] per head, the head's gate row repeated over its head_dim rows, so sigmoid(gate) is the
                   head's gate on every value (attn_q has 2 n_head head_dim rows)
  rotary           all head dimensions paired (d, d + head_dim / 2); a layer kind's partial_rotary_factor turns only the first
                   factor * head_dim / 2 pairs, at the whole head's progression (rope.angles, rope.angles_swa: the checkpoint's
                   modeling_lfm3.py and Liquid's GGUF; transformers' native lfm3 ignores the factor); theta per kind
  head             tied: output.weight is the embedding's rows, Q8_0 (--head nvfp4: NVFP4)
  MLP              Q8_0 from BF16; --mlp-nvfp4: NVFP4 (tensor scale amax / (6 x 448), UE4M3 per 16 values)
  keys             lfm3.* as Liquid's GGUF writes them (llama.cpp's lfm3): attention.head_count_kv per layer (0: a
                   conv layer), attention.sliding_window_pattern, attention.sliding_window, rope.freq_base(_swa),
                   shortconv.l_cache
  tokenizer        byte-level BPE with ignore_merges, the lfm2 split (the glm4 split's rules with (?i:...) contractions)

A vision tower and its projector go to vision/mmproj as a clip GGUF of projector type lfm3_vl (see mmproj below), the
text model's metadata to vision/text_vocab; a checkpoint without one gives a text pack. Needs numpy.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

import checkpoint as C
import checkpoint_qwen35 as Q
import model_sections as S
from gguf_writer import GGUFWriter  # noqa: E402

ARCH = "lfm3"
# tokenizer.json's Split (llama.cpp's LLAMA_VOCAB_PRE_TYPE_LFM2): the engine's lfm2 pre-tokenizer
LFM2_HF_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
                 r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
KINDS = ("conv", "full_attention", "sliding_attention")

# checkpoint tensor after `model.language_model.layers.N.` -> (pack name, form, transform)
LAYER = {
    "operator_norm.weight": ("attn_norm.weight", "F32", "id"),
    "post_operator_norm.weight": ("post_mixer_norm.weight", "F32", "id"),
    "ffn_norm.weight": ("post_attention_norm.weight", "F32", "id"),   # the FFN's input norm, as qwen35 names it
    "post_ffn_norm.weight": ("post_ffn_norm.weight", "F32", "id"),
    "conv.in_proj.weight": ("shortconv.in_proj.weight", "Q8", "id"),
    "conv.conv.weight": ("shortconv.conv.weight", "F32", "sconv"),
    "conv.out_proj.weight": ("shortconv.out_proj.weight", "Q8", "id"),
    "self_attn.q_proj.weight": ("attn_q.weight", "Q8", "qgate"),
    "self_attn.k_proj.weight": ("attn_k.weight", "Q8", "id"),
    "self_attn.v_proj.weight": ("attn_v.weight", "Q8", "id"),
    "self_attn.o_proj.weight": ("attn_output.weight", "Q8", "id"),
    "self_attn.q_norm.weight": ("attn_q_norm.weight", "F32", "id"),
    "self_attn.k_norm.weight": ("attn_k_norm.weight", "F32", "id"),
    "feed_forward.w1.weight": ("ffn_gate.weight", "Q8", "id"),
    "feed_forward.w3.weight": ("ffn_up.weight", "Q8", "id"),
    "feed_forward.w2.weight": ("ffn_down.weight", "Q8", "id"),
}
GLOBAL = {
    "model.language_model.embed_tokens.weight": ("token_embd.weight", "BF16", "id"),
    "model.language_model.embedding_norm.weight": ("output_norm.weight", "F32", "id"),
}
GATE = "self_attn.gate_proj.weight"   # read into attn_q (qgate), not a tensor of its own
MIXER = {"conv": ("conv.",), "full_attention": ("self_attn.",), "sliding_attention": ("self_attn.",)}
Q.METHODS.update(sconv="the depthwise kernel [H][1][L] as [H][L]",
                 qgate="q_proj's rows per head, each head's gate_proj row repeated head_dim times after them")


# a family checkpoint's config.json model_type -> (the key its text model's config is under, None: the whole config; the
# prefix of the text model's tensors)
LM = "model.language_model."   # LFM3-VL's: what the plan reads
LAYOUTS = {
    "lfm3_vl": ("text_config", LM),
    "lfm3_omni": ("text_config", LM),
    "lfm3": (None, "model."),
    "lfm3_audio": ("lfm", "lfm.model."),
}
VISION_PARTS = ("model.vision_tower.", "model.multi_modal_projector.")


def text_config(config: dict) -> dict:
    """The text model's config of a family checkpoint ({} for another model)."""
    lay = LAYOUTS.get(config.get("model_type"))
    if lay is None:
        return {}
    return config if lay[0] is None else config.get(lay[0], {})


def is_lfm3(config: dict) -> bool:
    return text_config(config).get("model_type") == ARCH


def adopt(ck) -> bool:
    """`ck` in LFM3-VL's layout: the text model's tensors under LM, its config as ck.text, and only they and a vision
    tower in ck.order (the audio parts are left out). True when it holds a vision tower."""
    if not is_lfm3(ck.config):
        raise S.ConvertError(f"config.json: model_type {ck.config.get('model_type')}, expected an LFM3 family checkpoint "
                             f"({', '.join(LAYOUTS)}) whose text model is {ARCH}")
    prefix = LAYOUTS[ck.config["model_type"]][1]
    ck.text = text_config(ck.config)
    if prefix != LM:
        ren = {k: LM + k[len(prefix):] for k in ck.t if k.startswith(prefix)}
        if any(r in ck.t for r in ren.values()):
            raise S.ConvertError(f"the checkpoint holds both {prefix}* and {LM}* tensors")
        ck.t = {ren.get(k, k): v for k, v in ck.t.items()}
        ck.order = [ren.get(k, k) for k in ck.order]
    vision = "vision_config" in ck.config and any(k.startswith(VISION_PARTS[0]) for k in ck.t)
    ck.order = [k for k in ck.order if k.startswith(LM) or (vision and k.startswith(VISION_PARTS))]
    return vision


def token_id(ck, key: str, content: str) -> int:
    """config.json's `key`, else the id of the tokenizer's added token `content` (Omni's config names no vision start)."""
    if key in ck.config:
        return int(ck.config[key])
    tj = ck.dir / "tokenizer.json"
    added = json.loads(tj.read_text(encoding="utf-8")).get("added_tokens", []) if tj.is_file() else []
    for t in added:
        if t.get("content") == content:
            return int(t["id"])
    raise S.ConvertError(f"config.json has no {key} and tokenizer.json no {content}")


class Lfm3Plan(Q.Plan):
    ARCH = ARCH
    TEXT_TYPE = ARCH
    RULES, GLOBALS = LAYER, GLOBAL

    def __init__(self, ck, head=None, mlp_nvfp4=False):
        self.has_vision = adopt(ck)
        if mlp_nvfp4:
            self.RULES = {k: (r[0], "FP4Q" if k.startswith("feed_forward.") else r[1], r[2]) for k, r in LAYER.items()}
        super().__init__(ck, None)
        tc = ck.text
        H, nh, hd = int(tc["hidden_size"]), int(tc["num_attention_heads"]), int(tc["head_dim"])
        self.nh, self.hd = nh, hd
        for t in self.tensors.values():
            if t.how == "sconv":
                t.ne = [int(tc["conv_L_cache"]), H]
            if t.how == "qgate":
                ck.need(t.src[:-len("q_proj.weight")] + "gate_proj.weight", "BF16", (nh, H))
                t.ne = [H, 2 * nh * hd]
        # the tied head: the embedding's rows, rounded as a projection
        emb = "model.language_model.embed_tokens.weight"
        form = "FP4Q" if head == "nvfp4" else "Q8"
        if head not in (None, "q8", "nvfp4"):
            raise S.ConvertError(f"--head {head}: an lfm3 head is q8 (default) or nvfp4")
        t = self.tensors["output.weight"] = Q.Tensor("output.weight", form, emb, "id", [H, int(tc["vocab_size"])])
        if form == "FP4Q":
            self.amax["output.weight"] = Q._bf16_amax(ck.t[emb][0], ck.t[emb][1], ck.t[emb][3])
        del t

    def keys(self, ck):
        return [k for k in ck.order if not k.startswith(VISION_PARTS) and not k.endswith(GATE)]

    def _check_config(self, tc):
        if tc.get("model_type") != ARCH:
            raise S.ConvertError(f"config.json: text model_type {tc.get('model_type')}, expected {ARCH}")
        kinds = tc.get("layer_types", [])
        if len(kinds) != int(tc["num_hidden_layers"]) or any(k not in KINDS for k in kinds):
            raise S.ConvertError(f"config.json: layer_types {kinds}: conv, full_attention and sliding_attention only")
        if tc.get("conv_bias") or tc.get("attention_bias") or not tc.get("use_sandwich_norm") or \
                not tc.get("use_attention_gate", True) or tc.get("tie_word_embeddings") is False:
            raise S.ConvertError("config.json: biases, no sandwich norms, no attention gate or an untied head: "
                                 "not the lfm3 this converter knows")
        for kind, p in tc.get("rope_parameters", {}).items():
            if p.get("rope_type", "default") != "default":
                raise S.ConvertError(f"config.json: {kind} rope_type {p.get('rope_type')}")

    def _check_complete(self, tc):
        need = [r[0] for r in self.GLOBALS.values()]
        for l, kind in enumerate(tc["layer_types"]):
            for key, rule in self.RULES.items():
                part = key.split(".")[0] + "."
                if part in ("conv.", "self_attn.") and part not in MIXER[kind]:
                    continue
                need.append(f"blk.{l}.{rule[0]}")
        missing = [n for n in need if n not in self.tensors]
        extra = [n for n in self.tensors if n.startswith("blk.") and n not in need]
        if missing or extra:
            raise S.ConvertError(f"the checkpoint's tensors differ from layer_types: missing {missing[:6]}, "
                                 f"in a layer of another kind {extra[:6]}")

    # ---- values
    def values(self, name) -> np.ndarray:
        t = self.tensors[name]
        if t.how == "sconv":
            return np.ascontiguousarray(self.ck.values(t.src)[:, 0, :], dtype=np.float32)
        if t.how == "qgate":
            q = self.ck.values(t.src).astype(np.float32).reshape(self.nh, self.hd, -1)
            g = self.ck.values(t.src[:-len("q_proj.weight")] + "gate_proj.weight").astype(np.float32)
            gates = np.repeat(g[:, None, :], self.hd, axis=1)
            return np.ascontiguousarray(np.concatenate([q, gates], axis=1).reshape(2 * self.nh * self.hd, -1))
        return super().values(name)

    def chunks(self, name, pool, depth: int = 64):
        t = self.tensors[name]
        if t.how != "qgate":
            yield from super().chunks(name, pool, depth)
            return
        x = self.values(name)
        if t.form != "Q8" or not np.isfinite(x).all():
            raise S.ConvertError(f"{name}: a merged query/gate projection is Q8_0 from finite BF16 values")
        yield S.q8_0(x.reshape(-1))

    # ---- keys
    def make_kv(self, name):
        ck, c, tc = self.ck, self.ck.config, self.ck.text
        A = ARCH + "."
        d = ck.dir
        gen = json.loads((d / "generation_config.json").read_text(encoding="utf-8")) if (d / "generation_config.json").is_file() else {}
        card = C.front_matter(d / "README.md")
        kinds = tc["layer_types"]
        rope = tc["rope_parameters"]
        kv = {"general.architecture": ARCH, "general.type": "model"}
        for k, g in (("top_k", "top_k"), ("top_p", "top_p"), ("temp", "temperature"), ("penalty_repeat", "repetition_penalty")):
            if g in gen:
                kv[f"general.sampling.{k}"] = int(gen[g]) if k == "top_k" else C.f32(gen[g])
        if name:
            kv["general.name"] = name
        if "license" in card:
            kv["general.license"] = card["license"]
        hd = int(tc["head_dim"])
        kv.update({
            A + "block_count": int(tc["num_hidden_layers"]),
            A + "context_length": int(tc["max_position_embeddings"]),
            A + "embedding_length": int(tc["hidden_size"]),
            A + "feed_forward_length": int(tc["intermediate_size"]),
            A + "attention.head_count": int(tc["num_attention_heads"]),
            A + "attention.head_count_kv": [0 if k == "conv" else int(tc["num_key_value_heads"]) for k in kinds],
            A + "attention.key_length": hd,
            A + "attention.value_length": hd,
            A + "attention.layer_norm_rms_epsilon": C.f32(tc["norm_eps"]),
            A + "attention.sliding_window": int(tc["sliding_window"]),
            A + "attention.sliding_window_pattern": [k == "sliding_attention" for k in kinds],
            A + "rope.dimension_count": hd,
            # Liquid's zero-tail partial rotary (the checkpoint's own modeling_lfm3.py, and its GGUF's rope_freqs): the first
            # partial_rotary_factor * head_dim / 2 pairs turn at the whole head's progression, the rest not at all
            A + "rope.angles": int(float(rope["full_attention"].get("partial_rotary_factor", 1.0)) * hd) // 2,
            A + "rope.angles_swa": int(float(rope["sliding_attention"].get("partial_rotary_factor", 1.0)) * hd) // 2,
            A + "rope.freq_base": C.f32(rope["full_attention"]["rope_theta"]),
            A + "rope.freq_base_swa": C.f32(rope["sliding_attention"]["rope_theta"]),
            A + "shortconv.l_cache": int(tc["conv_L_cache"]),
            "general.file_type": 7,
            "general.quantization_version": 2,
        })
        if self.has_vision:
            kv.update({A + "image_token_id": int(c["image_token_id"]), A + "video_token_id": int(c["video_token_id"]),
                       A + "vision_start_token_id": token_id(ck, "vision_start_token_id", "<|vision_start|>")})
        if float(tc.get("rms_norm_eps", tc["norm_eps"])) != float(tc["norm_eps"]):
            raise S.ConvertError("config.json: the q/k norms' eps differs from the layers' (the pack keeps one)")
        kv.update(C.tokenizer_kv(ck, "lfm2", LFM2_HF_SPLIT))
        return kv

    def vision(self, job, tmp: pathlib.Path, name: str, kv: dict) -> dict:
        """The LFM3 vision tower as vision/mmproj, the text vocabulary beside it; the `meta` entries (none: a text pack)."""
        if not self.has_vision:
            return {}
        mp = tmp / "mmproj.gguf"
        mmproj(self.ck, mp, name)
        job.file("vision/mmproj", mp)
        tv = tmp / "text_vocab.gguf"
        Q.text_vocab(kv, tv)
        job.file("vision/text_vocab", tv)
        return {"vision": {"projector": PROJECTOR, "source": "the checkpoint's BF16 vision tower"}}


PROJECTOR = "lfm3_vl"
# vision tower tensor (after `model.vision_tower.layers.N.`) -> (clip name, type); a block holds the conv or the attention ones
VISION_BLOCK = {
    "operator_norm.weight": ("ln1.weight", "F32"), "ffn_norm.weight": ("ln2.weight", "F32"),
    "conv.in_proj.weight": ("conv_in.weight", "BF16"), "conv.out_proj.weight": ("conv_out.weight", "BF16"),
    "self_attn.q_proj.weight": ("attn_q.weight", "BF16"), "self_attn.k_proj.weight": ("attn_k.weight", "BF16"),
    "self_attn.v_proj.weight": ("attn_v.weight", "BF16"), "self_attn.out_proj.weight": ("attn_out.weight", "BF16"),
    "self_attn.q_layernorm.weight": ("attn_q_norm.weight", "F32"), "self_attn.k_layernorm.weight": ("attn_k_norm.weight", "F32"),
    "feed_forward.w1.weight": ("ffn_gate.weight", "BF16"), "feed_forward.w3.weight": ("ffn_up.weight", "BF16"),
    "feed_forward.w2.weight": ("ffn_down.weight", "BF16"),
}
VISION_GLOBAL = {
    "model.vision_tower.embedding_norm.weight": ("v.embd_norm.weight", "F32"),
    "model.multi_modal_projector.layer_norm.weight": ("mm.ln.weight", "F32"),
    "model.multi_modal_projector.layer_norm.bias": ("mm.ln.bias", "F32"),
    "model.multi_modal_projector.linear_1.weight": ("mm.1.weight", "BF16"),
    "model.multi_modal_projector.linear_1.bias": ("mm.1.bias", "F32"),
    "model.multi_modal_projector.linear_2.weight": ("mm.2.weight", "BF16"),
    "model.multi_modal_projector.linear_2.bias": ("mm.2.bias", "F32"),
}


def mmproj(ck: C.Checkpoint, out: pathlib.Path, name: str) -> None:
    """The LFM3 vision tower as a clip GGUF (projector lfm3_vl), the engine's own layout:

      v.patch_embd.weight     [E][3 * 2 * 16 * 16] F32, a row's values as the processor flattens a patch (channel,
                              temporal tap, row, column)
      v.embd_norm.weight      the RMS norm after the patch product
      v.blk.N.ln1 / ln2       the RMS norms before the mixer and the MLP
      v.blk.N.conv_in / conv_dw / conv_out
                              a conv layer: in_proj [3E][E] (input gate, output gate, input), the depthwise 3 x 3 kernel
                              [E][9] F32, out_proj; out(C * conv3x3(B * x)) over the patch grid in raster order
      v.blk.N.attn_q / k / v / out, attn_q_norm / attn_k_norm
                              an attention layer: grouped queries (k and v have fewer rows), q and k RMS-normed per head
                              and turned by the axial 2D rotary; bidirectional
      v.blk.N.ffn_gate / up / down
                              silu(gate) * up, down
      mm.ln (weight, bias), mm.1, mm.2
                              the projector: a LayerNorm (eps 1e-6) per patch, a merge block's 4 rows into one, linear_1
                              + bias, erf GELU, linear_2 + bias
    """
    vc = ck.config["vision_config"]
    cfg = ck.config
    if vc.get("model_type") != "lfm3_vl_vision" or int(vc.get("temporal_patch_size", 2)) != 2 \
            or int(vc.get("conv_kernel_size", 3)) != 3 or vc.get("rope_parameters", {}).get("rope_type") != "axial":
        raise S.ConvertError("config.json: the vision tower is not LFM3-VL's (axial rope, 3 x 3 convs, two temporal taps)")
    if cfg.get("projector_hidden_act") != "gelu" or not cfg.get("projector_bias", False) \
            or float(cfg.get("projector_layer_norm_eps", 1e-6)) != 1e-6:
        raise S.ConvertError("config.json: a projector other than LFM3-VL's (erf GELU, biases, LayerNorm eps 1e-6)")
    pp = json.loads((ck.dir / "processor_config.json").read_text(encoding="utf-8")).get("image_processor", {})
    if int(pp.get("patch_size", 16)) != 16 or int(pp.get("merge_size", 2)) != 2:
        raise S.ConvertError("processor_config.json: patches other than 16 pixels in 2 x 2 merge blocks")
    E, L = int(vc["hidden_size"]), int(vc["num_hidden_layers"])
    types = list(vc["layer_types"])
    if len(types) != L or any(t not in ("conv", "full_attention") for t in types):
        raise S.ConvertError("config.json: vision layer_types other than conv and full_attention")
    w = GGUFWriter()
    for k, v, t in (("general.architecture", "clip", "string"), ("general.type", "mmproj", "string"),
                    ("general.name", name + " (mmproj)", "string"), ("clip.has_vision_encoder", True, "bool"),
                    ("clip.projector_type", PROJECTOR, "string"),
                    ("clip.vision.projection_dim", int(ck.text["hidden_size"]), "u32"),
                    ("clip.vision.image_size", 512, "u32"),   # unused
                    ("clip.vision.patch_size", int(vc["patch_size"]), "u32"),
                    ("clip.vision.embedding_length", E, "u32"),
                    ("clip.vision.feed_forward_length", int(vc["intermediate_size"]), "u32"),
                    ("clip.vision.block_count", L, "u32"),
                    ("clip.vision.attention.head_count", int(vc["num_attention_heads"]), "u32"),
                    ("clip.vision.attention.head_count_kv", int(vc["num_key_value_heads"]), "u32"),
                    ("clip.vision.attention.layer_norm_epsilon", C.f32(vc["norm_eps"]), "f32"),
                    ("clip.vision.rope.freq_base", C.f32(vc["rope_parameters"]["rope_theta"]), "f32"),
                    ("clip.vision.spatial_merge_size", int(vc["spatial_merge_size"]), "u32"),
                    ("clip.vision.projector.hidden_size", int(cfg["projector_hidden_size"]), "u32")):
        w.add(k, v, t)
    w.add("clip.vision.image_mean", [float(x) for x in pp.get("image_mean", [0.5] * 3)], "array:f32")
    w.add("clip.vision.image_std", [float(x) for x in pp.get("image_std", [0.5] * 3)], "array:f32")
    w.add("clip.vision.is_attention_layer", [t != "conv" for t in types], "array:bool")

    def put(gname, x, ty):
        if ty == "BF16":
            u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32) >> 16
            w.add_raw(gname, list(reversed(x.shape)), "BF16", u.astype("<u2").tobytes())
        else:
            a = np.ascontiguousarray(x, dtype="<f4")
            w.add_raw(gname, list(reversed(a.shape)), "F32", a.tobytes())

    pw = ck.values("model.vision_tower.patchifier.weight")
    if pw.shape != (E, 3 * 2 * 16 * 16):
        raise S.ConvertError(f"the patch product has shape {list(pw.shape)}")
    put("v.patch_embd.weight", pw, "F32")
    for k, (g, ty) in VISION_GLOBAL.items():
        put(g, ck.values(k), ty)
    for l, kind in enumerate(types):
        p = f"model.vision_tower.layers.{l}."
        for k, (g, ty) in VISION_BLOCK.items():
            if k.startswith("conv." if kind != "conv" else "self_attn."):
                continue
            put(f"v.blk.{l}.{g}", ck.values(p + k), ty)
        if kind == "conv":
            dw = ck.values(p + "conv.spatial_conv.weight")
            if dw.shape != (E, 1, 3, 3):
                raise S.ConvertError(f"{p}conv.spatial_conv.weight has shape {list(dw.shape)}")
            put(f"v.blk.{l}.conv_dw.weight", dw.reshape(E, 9), "F32")
    w.write(out)


def build(a, Job, fingerprint, die) -> None:
    Q.build(a, Job, fingerprint, die, lambda ck, head: Lfm3Plan(ck, head, getattr(a, "mlp_nvfp4", False)))
