"""A ling3 pack (inclusionAI's Ling 3.0 hybrid, Ling-3.0-tiny: config model_type bailing_hybrid) from its BF16
checkpoint, for tools/convert/convert.py: the language model on the shared dense stack, its keys and tensor names as
llama.cpp's bailingmoe3 GGUF writes them, its routed experts as the dense stack's NVFP4 blobs (checkpoint_qwen35moe.py).

  layers           num_hidden_layers; every layer_group_size-th one (zero-based 3, 7, ...) multi-head latent attention
                   (MLA), the others Kimi delta attention (KDA); attention.head_count_kv holds 1 for an MLA layer, 0 for
                   a KDA one (llama.cpp's schedule)
  KDA              attn_q / attn_k / attn_v [n_head * head_dim][H] (Q8_0), their causal convs ssm_conv1d_q / _k / _v
                   (F32 [taps][channels], tap 0 the oldest: the KDA kernels' layout), the decay projection ssm_f and output gate ssm_g ([n_head * head_dim][H],
                   Q8_0), ssm_beta (BF16 [n_head][H]), ssm_a = -exp(A_log) and ssm_dt.bias (F32), the gated norm
                   ssm_norm (F32 [head_dim]) and ssm_out; the decay is gate_lower_bound * sigmoid(-ssm_a * (f + dt))
  MLA              attn_q_a [q_lora_rank][H], attn_q_a_norm, attn_q_b [n_head * (nope + rope)][q_lora_rank],
                   attn_kv_a_mqa [kv_lora_rank + rope][H], attn_kv_a_norm, and kv_b_proj split per head into attn_k_b
                   (each head's key map transposed: [n_head][kv_lora_rank][nope]) and attn_v_b ([n_head][v][kv_lora_rank]),
                   both Q8_0 as llama.cpp's absorbed layout; attn_gate (BF16 [n_head][H]: one sigmoid per head on the
                   attention output) and attn_output; rotary on the last rope dims, pairs (2i, 2i + 1), theta rope_theta
  norms            plain RMS norms, as stored (the dense stack folds no offset)
  FFN              the first leading_dense_block_count layers a dense SwiGLU (ffn_gate / up / down, Q8_0); the others
                   one shared expert (ffn_*_shexp, Q8_0, ungated) and routed experts chosen by a grouped sigmoid router:
                   ffn_gate_inp (BF16 [experts][H]) and exp_probs_b.bias (F32); experts in expert_group_count groups,
                   a group scored by its two best sigmoid(logit) + bias, the best expert_group_used_count groups kept,
                   the top expert_used_count of their experts weighed by the unbiased sigmoids normalised to sum 1,
                   times expert_weights_scale
  experts          NVFP4 blobs as qwen35moe's ([gate | up | down] + FP32 tail), the MoE layers only
  head             untied lm_head: Q8_0 (--head nvfp4: NVFP4)
  drafter          --drafter DIR: the model's UBTree drafter (Ling3UBTreeModel) as dflash.* tensors, converted by
                   checkpoint_qwen35's Drafter; its token tables are made from this checkpoint's BF16 word embeddings
  tokenizer        byte-level BPE; the split is Qwen2's (the engine's pretok_qwen2; the checkpoint writes it with
                   possessive quantifiers and `\\s*[\\r\\n]`, which split the same), no normalizer in the engine

Needs numpy.
"""
from __future__ import annotations

import json
import re

import numpy as np

import checkpoint as C
import checkpoint_qwen35 as Q
import checkpoint_qwen35moe as M
import model_sections as S

ARCH = "ling3"
MODEL_TYPE = "bailing_hybrid"
# tokenizer.json's Split regex (llama.cpp's LLAMA_VOCAB_PRE_TYPE_BAILINGMOE2)
HF_SPLITS = [r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"]

# after `model.layers.N.`, with the layer's attention renamed `kda.` or `mla.` (adopt) since both kinds have a g_proj
LAYER = {
    "input_layernorm.weight": ("attn_norm.weight", "F32", "id"),
    "post_attention_layernorm.weight": ("post_attention_norm.weight", "F32", "id"),   # the FFN's input norm
    "kda.q_proj.weight": ("attn_q.weight", "Q8", "id"),
    "kda.k_proj.weight": ("attn_k.weight", "Q8", "id"),
    "kda.v_proj.weight": ("attn_v.weight", "Q8", "id"),
    "kda.q_conv1d.weight": ("ssm_conv1d_q.weight", "F32", "gconv"),
    "kda.k_conv1d.weight": ("ssm_conv1d_k.weight", "F32", "gconv"),
    "kda.v_conv1d.weight": ("ssm_conv1d_v.weight", "F32", "gconv"),
    "kda.f_proj.weight": ("ssm_f.weight", "Q8", "id"),
    "kda.g_proj.weight": ("ssm_g.weight", "Q8", "id"),
    "kda.b_proj.weight": ("ssm_beta.weight", "BF16", "id"),
    "kda.A_log": ("ssm_a", "F32", "negexp"),
    "kda.dt_bias": ("ssm_dt.bias", "F32", "id"),
    "kda.o_norm.weight": ("ssm_norm.weight", "F32", "id"),
    "kda.o_proj.weight": ("ssm_out.weight", "Q8", "id"),
    "mla.q_a_proj.weight": ("attn_q_a.weight", "Q8", "id"),
    "mla.q_a_layernorm.weight": ("attn_q_a_norm.weight", "F32", "id"),
    "mla.q_b_proj.weight": ("attn_q_b.weight", "Q8", "id"),
    "mla.kv_a_proj_with_mqa.weight": ("attn_kv_a_mqa.weight", "Q8", "id"),
    "mla.kv_a_layernorm.weight": ("attn_kv_a_norm.weight", "F32", "id"),
    "mla.g_proj.weight": ("attn_gate.weight", "BF16", "id"),
    "mla.dense.weight": ("attn_output.weight", "Q8", "id"),
    # the dense layers' FFN
    "mlp.gate_proj.weight": ("ffn_gate.weight", "Q8", "id"),
    "mlp.up_proj.weight": ("ffn_up.weight", "Q8", "id"),
    "mlp.down_proj.weight": ("ffn_down.weight", "Q8", "id"),
    # an MoE layer's router and shared expert (its routed experts are written by write_sections)
    "mlp.gate.weight": ("ffn_gate_inp.weight", "BF16", "id"),
    "mlp.gate.expert_bias": ("exp_probs_b.bias", "F32", "id"),
    "mlp.shared_experts.gate_proj.weight": ("ffn_gate_shexp.weight", "Q8", "id"),
    "mlp.shared_experts.up_proj.weight": ("ffn_up_shexp.weight", "Q8", "id"),
    "mlp.shared_experts.down_proj.weight": ("ffn_down_shexp.weight", "Q8", "id"),
}
KV_B = "mla.kv_b_proj.weight"   # split into attn_k_b and attn_v_b (Ling3Plan.__init__), not a rule
DENSE_FFN = ("mlp.gate_proj.", "mlp.up_proj.", "mlp.down_proj.")
GLOBAL = {
    "model.word_embeddings.weight": ("token_embd.weight", "BF16", "id"),
    "model.norm.weight": ("output_norm.weight", "F32", "id"),
    "lm_head.weight": ("output.weight", "Q8", "id"),
}
METHODS = {"taps": "a depthwise conv's [channels][1][taps] as [taps][channels]",
           "kb": "kv_b_proj's key rows of each head, transposed: [kv_lora_rank][nope] a head",
           "vb": "kv_b_proj's value rows of each head: [v][kv_lora_rank] a head"}


def is_ling3(config: dict) -> bool:
    return config.get("model_type") == MODEL_TYPE


def mla_layers(tc: dict) -> list[bool]:
    """Per layer, whether it is an MLA layer: the last of each layer_group_size (the checkpoint's is_linear test)."""
    g = int(tc["layer_group_size"])
    return [(l + 1) % g == 0 for l in range(int(tc["num_hidden_layers"]))]


def adopt(ck) -> None:
    """Each layer's attention.* under kda.* or mla.*, by the layer's kind."""
    mla = mla_layers(ck.text)
    ren = {}
    for k in ck.t:
        m = re.fullmatch(r"model\.layers\.(\d+)\.attention\.(.+)", k)
        if m and int(m.group(1)) < len(mla):
            ren[k] = f"model.layers.{m.group(1)}.{'mla' if mla[int(m.group(1))] else 'kda'}.{m.group(2)}"
    ck.t = {ren.get(k, k): v for k, v in ck.t.items()}
    ck.order = [ren.get(k, k) for k in ck.order]


class Ling3Plan(M.MoePlan):
    ARCH = ARCH
    TEXT_TYPE = MODEL_TYPE
    LAYER_KEY = r"model\.layers\.(\d+)\.(.+)"
    RULES = LAYER
    GLOBALS = GLOBAL
    DENSE = False
    EMBED = "model.word_embeddings.weight"
    UBTREE = "Ling3UBTreeModel"   # inclusionAI's Ling-3.0-tiny-UBTree: five full-attention layers, the bigram selector

    def __init__(self, ck, head=None):
        tc = ck.text
        adopt(ck)
        self.n_layers = int(tc["num_hidden_layers"])
        self.mla = mla_layers(tc)
        self.n_dense = int(tc.get("first_k_dense_replace", 1))
        self.n_expert, self.ff, self.hidden = int(tc["num_experts"]), int(tc["moe_intermediate_size"]), int(tc["hidden_size"])
        self.n_head, self.rank = int(tc["num_attention_heads"]), int(tc["kv_lora_rank"])
        self.nope, self.rope, self.vdim = int(tc["qk_nope_head_dim"]), int(tc["qk_rope_head_dim"]), int(tc["v_head_dim"])
        self.experts = {}
        for l in range(self.n_dense, self.n_layers):
            prefix = f"model.layers.{l}."
            for e in range(self.n_expert):
                for k, shape in (("gate_proj", (self.ff, self.hidden)), ("up_proj", (self.ff, self.hidden)),
                                 ("down_proj", (self.hidden, self.ff))):
                    ck.need(f"{prefix}mlp.experts.{e}.{k}.weight", "BF16", shape)
            self.experts[l] = prefix
        if head not in (None, "q8", "nvfp4"):
            raise S.ConvertError(f"--head {head}: a ling3 head is q8 (default) or nvfp4")
        self.GLOBALS = dict(GLOBAL, **{"lm_head.weight": ("output.weight", "FP4Q", "id")}) if head == "nvfp4" else GLOBAL
        Q.Plan.__init__(self, ck, None)
        # kv_b_proj: [n_head * (nope + v)][kv_lora_rank], per head its nope key rows then its value rows
        for l in range(self.n_layers):
            if not self.mla[l]:
                continue
            src = f"model.layers.{l}.{KV_B}"
            ck.need(src, "BF16", (self.n_head * (self.nope + self.vdim), self.rank))
            for name, how, ne in ((f"blk.{l}.attn_k_b.weight", "kb", [self.nope, self.rank * self.n_head]),
                                  (f"blk.{l}.attn_v_b.weight", "vb", [self.rank, self.vdim * self.n_head])):
                if ne[0] % 32:
                    raise S.ConvertError(f"{name}: rows of {ne[0]} values cannot be Q8_0")
                self.tensors[name] = Q.Tensor(name, "Q8", src, how, ne)
        for t in self.tensors.values():   # the convs tap-major: [taps][channels]
            if t.how == "gconv":
                t.how, t.ne = "taps", [t.ne[1], t.ne[0]]
        if self.ff % 64 or self.hidden % 64:
            raise S.ConvertError("NVFP4 expert rows must be whole 64-value blocks")
        mats = (self.ff, self.hidden), (self.ff, self.hidden), (self.hidden, self.ff)
        raw = sum(r * S.nvfp4_row_bytes(c) for r, c in mats) + S.NVFP4_TAIL
        self.blob = -(-raw // M.BLOB_ALIGN) * M.BLOB_ALIGN
        self.pad = self.blob - raw

    def keys(self, ck):
        return [k for k in ck.order if not re.fullmatch(r".*\.mlp\.experts\.\d+\..*", k) and not k.endswith(KV_B)]

    def _check_config(self, tc):
        if tc.get("model_type") != MODEL_TYPE:
            raise S.ConvertError(f"config.json: model_type {tc.get('model_type')}, expected {MODEL_TYPE}")
        want = {"tie_word_embeddings": False, "use_qkv_bias": False, "use_bias": False, "rope_interleave": True,
                "no_kda_lora": True, "kda_safe_gate": True, "norm_topk_prob": True, "score_function": "sigmoid",
                "topk_method": "noaux_tc", "router_dtype": "fp32", "gated_attention_proj_granularity_type": "head_wise",
                "moe_router_enable_expert_bias": True, "hidden_act": "silu", "use_mla_nope": False,
                "num_kv_heads_for_linear_attn": 0, "group_norm_size": 1, "use_nGPT": False, "value_norm": False,
                "up_proj_norm": False, "scale_router_input": False, "linear_silu": True}
        bad = [f"{k}={tc.get(k)!r}" for k, v in want.items() if tc.get(k) != v]
        for k in ("rope_scaling", "expert_swiglu_limit_list", "share_expert_swiglu_limit_list"):
            if tc.get(k):
                bad.append(f"{k}={tc[k]!r}")
        if int(tc.get("num_nextn_predict_layers", 0)):
            bad.append(f"num_nextn_predict_layers={tc['num_nextn_predict_layers']}")
        if int(tc.get("num_shared_experts", 1)) != 1 or int(tc["moe_shared_expert_intermediate_size"]) != int(tc["moe_intermediate_size"]):
            bad.append("not one shared expert of the routed experts' width")
        if int(tc["num_experts"]) % int(tc["n_group"]) or int(tc["topk_group"]) > int(tc["n_group"]) \
                or int(tc["num_experts_per_tok"]) > int(tc["num_experts"]) // int(tc["n_group"]) * int(tc["topk_group"]):
            bad.append("expert groups that do not divide the experts or hold the choice")
        if int(tc["qk_nope_head_dim"]) + int(tc["qk_rope_head_dim"]) != int(tc["qk_head_dim"]) \
                or int(tc["qk_rope_head_dim"]) != int(tc.get("rotary_dim", tc["qk_rope_head_dim"])):
            bad.append("an MLA head that is not nope + rope")
        if int(tc["head_dim"]) % 32 or int(tc["short_conv_kernel_size"]) != 4 or float(tc["kda_lower_bound"]) >= 0:
            bad.append("a KDA geometry other than 4 conv taps, head_dim a multiple of 32 and a negative decay bound")
        if not any(mla_layers(tc)) or all(mla_layers(tc)):
            bad.append("no layer of one of the two kinds")
        if bad:
            raise S.ConvertError("config.json: not the ling3 this converter knows: " + ", ".join(bad))

    def _check_complete(self, tc):
        need = [r[0] for r in self.GLOBALS.values()]
        for l in range(self.n_layers):
            dense = l < self.n_dense
            kind = "mla." if self.mla[l] else "kda."
            for key, rule in self.RULES.items():
                if key.startswith(("kda.", "mla.")) and not key.startswith(kind):
                    continue
                if key.startswith("mlp.") and key.startswith(DENSE_FFN) != dense:
                    continue
                need.append(f"blk.{l}.{rule[0]}")
        missing = [n for n in need if n not in self.tensors]
        extra = [n for n in self.tensors if n not in need]
        if missing or extra:
            raise S.ConvertError(f"the checkpoint's tensors differ from its config: missing {missing[:6]}, unexpected {extra[:6]}")

    def values(self, name) -> np.ndarray:
        """A float tensor's values in the checkpoint's own head order (no GDN reorder: KDA heads are as stored)."""
        t = self.tensors[name]
        x = self.ck.values(t.src)
        if t.how == "taps":
            x = x[:, 0, :].T
        elif t.how == "negexp":
            x = (-np.exp(x.astype(np.float64))).astype(np.float32)
        elif t.how != "id":
            raise S.ConvertError(f"{name}: transform {t.how} is not a ling3 one")
        return np.ascontiguousarray(x, dtype=np.float32)

    def _kv_b_part(self, name) -> np.ndarray:
        """attn_k_b / attn_v_b's values, [n_head * rows][cols] row-major."""
        t = self.tensors[name]
        H, nope, v, R = self.n_head, self.nope, self.vdim, self.rank
        x = self.ck.values(t.src).astype(np.float32).reshape(H, nope + v, R)
        if t.how == "kb":
            return np.ascontiguousarray(x[:, :nope, :].transpose(0, 2, 1)).reshape(H * R, nope)
        return np.ascontiguousarray(x[:, nope:, :]).reshape(H * v, R)

    def chunks(self, name, pool, depth: int = 64):
        if self.tensors[name].how in ("kb", "vb"):
            x = self._kv_b_part(name)
            if not np.isfinite(x).all():
                raise S.ConvertError(f"{name}: a non-finite value")
            yield S.q8_0(x.reshape(-1))
            return
        yield from super().chunks(name, pool, depth)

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
        kv.update({
            A + "block_count": self.n_layers,
            A + "context_length": int(tc["max_position_embeddings"]),
            A + "embedding_length": self.hidden,
            A + "feed_forward_length": int(tc["intermediate_size"]),
            A + "vocab_size": int(tc["vocab_size"]),
            A + "attention.head_count": self.n_head,
            A + "attention.head_count_kv": [1 if m else 0 for m in self.mla],
            A + "attention.layer_norm_rms_epsilon": C.f32(tc["rms_norm_eps"]),
            A + "attention.q_lora_rank": int(tc["q_lora_rank"]),
            A + "attention.kv_lora_rank": self.rank,
            A + "attention.key_length": self.rank + self.rope,      # llama.cpp's absorbed MLA: the latent row
            A + "attention.value_length": self.vdim,
            A + "attention.key_length_mla": self.nope + self.rope,
            A + "attention.value_length_mla": self.vdim,
            A + "rope.dimension_count": self.rope,
            A + "rope.freq_base": C.f32(tc["rope_theta"]),
            A + "ssm.conv_kernel": int(tc["short_conv_kernel_size"]),
            A + "kda.head_dim": int(tc["head_dim"]),
            A + "kda.gate_lower_bound": C.f32(tc["kda_lower_bound"]),
            A + "expert_count": self.n_expert,
            A + "expert_used_count": int(tc["num_experts_per_tok"]),
            A + "expert_group_count": int(tc["n_group"]),
            A + "expert_group_used_count": int(tc["topk_group"]),
            A + "expert_gating_func": 2,   # llama.cpp's LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID
            A + "expert_weights_norm": True,
            A + "expert_weights_scale": C.f32(tc["routed_scaling_factor"]),
            A + "expert_feed_forward_length": self.ff,
            A + "expert_shared_feed_forward_length": int(tc["moe_shared_expert_intermediate_size"]),
            A + "expert_shared_count": 1,
            A + "leading_dense_block_count": self.n_dense,
            "general.file_type": 7,
            "general.quantization_version": 2,
        })
        kv.update(C.tokenizer_kv(ck, "bailingmoe2", HF_SPLITS))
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


Q.METHODS.update(METHODS)


def build(a, Job, fingerprint, die) -> None:
    Q.build(a, Job, fingerprint, die, Ling3Plan)
