"""A minicpm5_moe pack (openbmb's MiniCPM5 mixture of experts, MiniCPM5-15B-A2.5B) from its BF16 checkpoint, for
tools/convert/convert.py: the language model on the shared dense stack, its tensors named as the qwen35moe pack names
them (checkpoint_qwen35moe.py writes the experts) and its keys as llama.cpp's minicpm5_moe GGUF writes them.

  layers           28 attention layers (no recurrent ones); layer 0 has a dense SwiGLU FFN (feed_forward_length),
                   the others (leading_dense_block_count on) routed experts and one shared expert
  attention        grouped-query, no q/k norm; q_proj's rows are already the dense stack's [query | gate] per head
                   (the checkpoint's view(-1, 2 head_dim).chunk(2)): attn_q has 2 n_head head_dim rows, the gate a sigmoid
                   on each value of the attention's output
  rotary           every head dimension, paired (d, d + head_dim / 2) as transformers' rotate_half, theta rope_theta
  norms            plain RMS norms, as stored (the dense stack folds no offset)
  router           ffn_gate_inp (BF16 [experts][H]) and exp_probs_b.bias (e_score_correction_bias, F32): a token's experts
                   are the top expert_used_count of sigmoid(logit) + bias, weighed by the unbiased sigmoids normalised to
                   sum 1 and times expert_weights_scale (routed_scaling_factor); expert_gating_func 2 (sigmoid)
  shared expert    ffn_{gate,up,down}_shexp, Q8_0, added ungated (no ffn_gate_inp_shexp)
  experts          NVFP4 blobs as qwen35moe's, for the MoE layers only (their layout rows carry their layer ids)
  head             untied lm_head: Q8_0 (--head nvfp4: NVFP4)
  projections      Q8_0 from BF16
  tokenizer        byte-level BPE, no ignore_merges; the minicpm5 split: digit runs isolated three at a time, then a
                   glm4-shaped expression (the engine's pretok_glm4_digits)

Needs numpy.
"""
from __future__ import annotations

import json
import re

import checkpoint as C
import checkpoint_qwen35 as Q
import checkpoint_qwen35moe as M
import model_sections as S

ARCH = "minicpm5_moe"
MODEL_TYPE = "minicpm5_moe"
# tokenizer.json's two Split regexes, in order (llama.cpp's LLAMA_VOCAB_PRE_TYPE_MINICPM5)
HF_SPLITS = [r"\p{N}{1,3}",
             r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"]
LM = "model.language_model."   # where the plan reads the text model (the checkpoint's model.* is renamed to it)

LAYER = {
    "input_layernorm.weight": ("attn_norm.weight", "F32", "id"),
    "post_attention_layernorm.weight": ("post_attention_norm.weight", "F32", "id"),   # the FFN's input norm
    "self_attn.q_proj.weight": ("attn_q.weight", "Q8", "id"),
    "self_attn.k_proj.weight": ("attn_k.weight", "Q8", "id"),
    "self_attn.v_proj.weight": ("attn_v.weight", "Q8", "id"),
    "self_attn.o_proj.weight": ("attn_output.weight", "Q8", "id"),
    # a dense layer's FFN
    "mlp.gate_proj.weight": ("ffn_gate.weight", "Q8", "id"),
    "mlp.up_proj.weight": ("ffn_up.weight", "Q8", "id"),
    "mlp.down_proj.weight": ("ffn_down.weight", "Q8", "id"),
    # an MoE layer's router and shared expert (its routed experts are written by write_sections)
    "mlp.gate.weight": ("ffn_gate_inp.weight", "BF16", "id"),
    "mlp.gate.e_score_correction_bias": ("exp_probs_b.bias", "F32", "id"),
    "mlp.shared_experts.gate_proj.weight": ("ffn_gate_shexp.weight", "Q8", "id"),
    "mlp.shared_experts.up_proj.weight": ("ffn_up_shexp.weight", "Q8", "id"),
    "mlp.shared_experts.down_proj.weight": ("ffn_down_shexp.weight", "Q8", "id"),
}
DENSE_FFN = ("mlp.gate_proj.", "mlp.up_proj.", "mlp.down_proj.")
GLOBAL = {
    LM + "embed_tokens.weight": ("token_embd.weight", "BF16", "id"),
    LM + "norm.weight": ("output_norm.weight", "F32", "id"),
    "lm_head.weight": ("output.weight", "Q8", "id"),
}


def is_minicpm5(config: dict) -> bool:
    return config.get("model_type") == MODEL_TYPE


def adopt(ck) -> None:
    """The checkpoint's text model (model.*) under LM, where the qwen35 plan reads it."""
    ren = {k: LM + k[len("model."):] for k in ck.t if k.startswith("model.")}
    if any(r in ck.t for r in ren.values()):
        raise S.ConvertError(f"the checkpoint holds both model.* and {LM}* tensors")
    ck.t = {ren.get(k, k): v for k, v in ck.t.items()}
    ck.order = [ren.get(k, k) for k in ck.order]


class MiniCPM5Plan(M.MoePlan):
    ARCH = ARCH
    TEXT_TYPE = MODEL_TYPE
    RULES = LAYER
    DENSE = False

    def __init__(self, ck, head=None):
        adopt(ck)
        tc = ck.text
        self.n_layers = int(tc["num_hidden_layers"])
        self.n_dense = int(tc.get("first_k_dense_replace", 1))
        self.n_expert, self.ff, self.hidden = int(tc["n_routed_experts"]), int(tc["moe_intermediate_size"]), int(tc["hidden_size"])
        self.experts = {}   # MoE layer id -> its prefix (the experts are stored one by one)
        for l in range(self.n_dense, self.n_layers):
            prefix = f"{LM}layers.{l}."
            for e in range(self.n_expert):
                for k, shape in (("gate_proj", (self.ff, self.hidden)), ("up_proj", (self.ff, self.hidden)),
                                 ("down_proj", (self.hidden, self.ff))):
                    ck.need(f"{prefix}mlp.experts.{e}.{k}.weight", "BF16", shape)
            self.experts[l] = prefix
        if head not in (None, "q8", "nvfp4"):
            raise S.ConvertError(f"--head {head}: a minicpm5 head is q8 (default) or nvfp4")
        if head == "nvfp4":
            self.GLOBALS = dict(GLOBAL, **{"lm_head.weight": ("output.weight", "FP4Q", "id")})
        else:
            self.GLOBALS = GLOBAL
        Q.Plan.__init__(self, ck, None)
        if self.ff % 64 or self.hidden % 64:
            raise S.ConvertError("NVFP4 expert rows must be whole 64-value blocks")
        mats = (self.ff, self.hidden), (self.ff, self.hidden), (self.hidden, self.ff)
        raw = sum(r * S.nvfp4_row_bytes(c) for r, c in mats) + S.NVFP4_TAIL
        self.blob = -(-raw // M.BLOB_ALIGN) * M.BLOB_ALIGN
        self.pad = self.blob - raw

    def keys(self, ck):
        return [k for k in ck.order if not re.fullmatch(r".*\.mlp\.experts\.\d+\..*", k)]

    def _check_config(self, tc):
        if tc.get("model_type") != MODEL_TYPE:
            raise S.ConvertError(f"config.json: model_type {tc.get('model_type')}, expected {MODEL_TYPE}")
        if tc.get("use_gated_attention", True) is not True or tc.get("attention_bias") or tc.get("tie_word_embeddings"):
            raise S.ConvertError("config.json: attention without its gate, attention biases or a tied head: not the "
                                 "minicpm5_moe this converter knows")
        if tc.get("rope_scaling") or (tc.get("rope_parameters") or {}).get("rope_type", "default") != "default":
            raise S.ConvertError("config.json: a scaled rotary")
        if int(tc.get("n_group", 1)) != 1 or int(tc.get("topk_group", 1)) != 1 or tc.get("norm_topk_prob", True) is not True:
            raise S.ConvertError("config.json: grouped routing or unnormalised expert weights")
        if int(tc.get("n_shared_experts", 1)) != 1 or tc.get("hidden_act", "silu") != "silu":
            raise S.ConvertError("config.json: not one shared expert, or an activation other than SiLU")
        if int(tc["num_experts_per_tok"]) > int(tc["n_routed_experts"]):
            raise S.ConvertError("config.json: more experts used than there are")
        if int(tc["head_dim"]) * int(tc["num_attention_heads"]) * 2 != self.ck.t[f"{LM}layers.0.self_attn.q_proj.weight"][3][0]:
            raise S.ConvertError("q_proj: not [query | gate] rows for every head")

    def _check_complete(self, tc):
        need = [r[0] for r in self.GLOBALS.values()]
        for l in range(self.n_layers):
            dense = l < self.n_dense
            for key, rule in self.RULES.items():
                if key.startswith(DENSE_FFN) != dense and key.startswith("mlp."):
                    continue
                need.append(f"blk.{l}.{rule[0]}")
        missing = [n for n in need if n not in self.tensors]
        extra = [n for n in self.tensors if n not in need]
        if missing or extra:
            raise S.ConvertError(f"the checkpoint's tensors differ from its config: missing {missing[:6]}, unexpected {extra[:6]}")

    def vision(self, job, tmp, name, kv) -> dict:
        return {}

    def make_kv(self, name):
        ck, tc = self.ck, self.ck.text
        A = ARCH + "."
        d = ck.dir
        gen = json.loads((d / "generation_config.json").read_text(encoding="utf-8")) if (d / "generation_config.json").is_file() else {}
        card = C.front_matter(d / "README.md")
        kv = {"general.architecture": ARCH, "general.type": "model"}
        for k, g in (("top_k", "top_k"), ("top_p", "top_p"), ("temp", "temperature")):
            if g in gen:
                kv[f"general.sampling.{k}"] = int(gen[g]) if k == "top_k" else C.f32(gen[g])
        if name:
            kv["general.name"] = name
        if "license" in card:
            kv["general.license"] = card["license"]
        hd = int(tc["head_dim"])
        theta = (tc.get("rope_parameters") or {}).get("rope_theta", tc.get("rope_theta"))
        kv.update({
            A + "block_count": self.n_layers,
            A + "context_length": int(tc["max_position_embeddings"]),
            A + "embedding_length": self.hidden,
            A + "feed_forward_length": int(tc["intermediate_size"]),
            A + "attention.head_count": int(tc["num_attention_heads"]),
            A + "attention.head_count_kv": int(tc["num_key_value_heads"]),
            A + "attention.key_length": hd,
            A + "attention.value_length": hd,
            A + "attention.layer_norm_rms_epsilon": C.f32(tc["rms_norm_eps"]),
            A + "rope.dimension_count": hd,
            A + "rope.freq_base": C.f32(theta),
            A + "expert_count": self.n_expert,
            A + "expert_used_count": int(tc["num_experts_per_tok"]),
            A + "expert_shared_count": int(tc.get("n_shared_experts", 1)),
            A + "expert_feed_forward_length": self.ff,
            A + "leading_dense_block_count": self.n_dense,
            A + "expert_weights_norm": True,
            A + "expert_weights_scale": C.f32(tc["routed_scaling_factor"]),
            A + "expert_gating_func": 2,   # llama.cpp's LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID
            "general.file_type": 7,
            "general.quantization_version": 2,
        })
        kv.update(C.tokenizer_kv(ck, "minicpm5", HF_SPLITS))
        return kv

    def write_sections(self, job, w, pool):
        layers = sorted(self.experts)
        total, layout = self._layout(layers)
        job.chunks("experts", self._chunks(pool, layers), total)
        if w.entries[-1][2] != total:
            raise S.ConvertError(f"experts: {w.entries[-1][2]} bytes written, {total} planned")
        job.bytes("experts.layout", layout)
        return {"experts": {
            "format": "nvfp4", "count": self.n_expert, "used": int(self.ck.text["num_experts_per_tok"]), "ff": self.ff,
            "blob_bytes": self.blob, "layers": len(layers), "first_layer": layers[0], "mtp_layers": 0,
            "source": "the checkpoint's BF16 mlp.experts.N.{gate,up,down}_proj, rounded once: per matrix the tensor scale "
                      "amax / (6 x 448), per 16 values the UE4M3 scale of least squared error among half to four times "
                      "amax / 6, E2M1 to nearest"}}


def build(a, Job, fingerprint, die) -> None:
    Q.build(a, Job, fingerprint, die, MiniCPM5Plan)
