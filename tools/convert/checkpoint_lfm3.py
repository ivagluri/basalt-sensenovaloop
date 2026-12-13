"""An lfm3 pack (LiquidAI LFM3-VL) from its checkpoint, for tools/convert/convert.py: the language model on the shared
dense stack, named as the qwen35 pack names the parts it shares (checkpoint_qwen35.py's plan converts it), and what LFM3
adds:

  layers           24 of three kinds (config.json layer_types): a gated short convolution (conv), attention over the
                   whole context (full_attention) or over a sliding window (sliding_attention); a SwiGLU FFN in each
  short conv       in_proj [3 H][H] (B, C, x), the depthwise causal kernel [H][L_cache] (F32), out_proj [H][H]:
                   out_proj(C * conv(B * x)) (shortconv.in_proj / .conv / .out_proj)
  norms            plain RMS norms as stored (the dense stack folds no offset), around each sublayer: its input norm and
                   its output's (sandwich: post_mixer_norm, post_ffn_norm)
  attention gate   one sigmoid gate per head (self_attn.gate_proj, [n_head][H]): attn_q is written as the dense stack's
                   [query | gate] per head, the head's gate row repeated over its head_dim rows, so sigmoid(gate) is the
                   head's gate on every value (attn_q has 2 n_head head_dim rows)
  rotary           every head dimension rotated (as Liquid's GGUF and transformers' native lfm3 do), theta per kind
  head             tied: output.weight is the embedding's rows, Q8_0 (--head nvfp4: NVFP4)
  MLP              Q8_0 from BF16; --mlp-nvfp4: NVFP4 (tensor scale amax / (6 x 448), UE4M3 per 16 values)
  keys             lfm3.* as Liquid's GGUF writes them (llama.cpp's lfm3): attention.head_count_kv per layer (0: a
                   conv layer), attention.sliding_window_pattern, attention.sliding_window, rope.freq_base(_swa),
                   shortconv.l_cache
  tokenizer        byte-level BPE with ignore_merges, the lfm2 split (the glm4 split's rules with (?i:...) contractions)

The vision tower and projector are left out (a text pack). Needs numpy.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

import checkpoint as C
import checkpoint_qwen35 as Q
import model_sections as S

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


def is_lfm3(config: dict) -> bool:
    return config.get("model_type") == "lfm3_vl" and config.get("text_config", {}).get("model_type") == ARCH


class Lfm3Plan(Q.Plan):
    ARCH = ARCH
    TEXT_TYPE = ARCH
    RULES, GLOBALS = LAYER, GLOBAL

    def __init__(self, ck, head=None, mlp_nvfp4=False):
        if not is_lfm3(ck.config):
            raise S.ConvertError(f"config.json: model_type {ck.config.get('model_type')}, expected lfm3_vl with an lfm3 text model")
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
        return [k for k in ck.order
                if not k.startswith(("model.vision_tower.", "model.multi_modal_projector.")) and not k.endswith(GATE)]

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
            A + "rope.freq_base": C.f32(rope["full_attention"]["rope_theta"]),
            A + "rope.freq_base_swa": C.f32(rope["sliding_attention"]["rope_theta"]),
            A + "shortconv.l_cache": int(tc["conv_L_cache"]),
            A + "image_token_id": int(c["image_token_id"]),
            A + "video_token_id": int(c["video_token_id"]),
            A + "vision_start_token_id": int(c["vision_start_token_id"]),
            "general.file_type": 7,
            "general.quantization_version": 2,
        })
        if float(tc.get("rms_norm_eps", tc["norm_eps"])) != float(tc["norm_eps"]):
            raise S.ConvertError("config.json: the q/k norms' eps differs from the layers' (the pack keeps one)")
        kv.update(C.tokenizer_kv(ck, "lfm2", LFM2_HF_SPLIT))
        return kv

    def vision(self, job, tmp: pathlib.Path, name: str, kv: dict) -> dict:
        return {}


def build(a, Job, fingerprint, die) -> None:
    Q.build(a, Job, fingerprint, die, lambda ck, head: Lfm3Plan(ck, head, getattr(a, "mlp_nvfp4", False)))
