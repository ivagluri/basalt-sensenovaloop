"""Nanbeige 4.2/4.3 BF16 checkpoint to a single set of dense weights for two passes."""
from __future__ import annotations

import json
import pathlib

import checkpoint as C
import checkpoint_qwen35 as Q
import model_sections as S


class NanbeigePlan(Q.Plan):
    ARCH = "nanbeige"
    LAYER_KEY = r"model\.layers\.(\d+)\.(.+)"
    GLOBALS = {
        "model.embed_tokens.weight": ("token_embd.weight", "BF16", "id"),
        "model.norm.weight": ("output_norm.weight", "F32", "id"),
        "lm_head.weight": Q.GLOBAL["lm_head.weight"],
    }
    SHAPES = {
        "input_layernorm.weight": (3072,),
        "post_attention_layernorm.weight": (3072,),
        "self_attn.q_proj.weight": (6144, 3072),
        "self_attn.k_proj.weight": (1024, 3072),
        "self_attn.v_proj.weight": (1024, 3072),
        "self_attn.o_proj.weight": (3072, 6144),
        "mlp.gate_proj.weight": (10752, 3072),
        "mlp.up_proj.weight": (10752, 3072),
        "mlp.down_proj.weight": (3072, 10752),
    }

    def __init__(self, ck, head=None, nvfp4=False, mlp_nvfp4=False):
        if nvfp4 and mlp_nvfp4:
            raise S.ConvertError("--nvfp4 already includes the MLP")
        self.RULES = {}
        for key, shape in self.SHAPES.items():
            quant = nvfp4 or (mlp_nvfp4 and key.startswith("mlp."))
            form = "F32" if len(shape) == 1 else "FP4Q" if quant else "Q8"
            self.RULES[key] = (Q.LAYER[key][0], form, "id")
        super().__init__(ck, head or "q8")

    def _check_config(self, tc):
        expected = dict(model_type=self.ARCH, num_hidden_layers=22, num_loops=2, hidden_size=3072,
                        intermediate_size=10752, num_attention_heads=48, num_key_value_heads=8,
                        head_dim=128, vocab_size=166144, hidden_act="silu", rms_norm_eps=1e-5,
                        skip_loop_final_norm=False, tie_word_embeddings=False, attention_bias=False)
        for key, value in expected.items():
            if tc.get(key) != value:
                raise S.ConvertError(f"config.json: expected {key}={value}, got {tc.get(key)}")
        if tc.get("loop_loss_weights") or tc.get("rope_scaling") or tc.get("quantization_config") or \
                (tc.get("max_position_embeddings"), tc.get("rope_theta")) not in ((524288, 120000000), (262144, 70000000)):
            raise S.ConvertError("expected a Nanbeige 4.2 or 4.3 BF16 loop and rotary configuration")
        ck = self.ck
        for key in self.GLOBALS:
            ck.need(key, "BF16", (3072,) if key == "model.norm.weight" else (166144, 3072))
        for i in range(tc["num_hidden_layers"]):
            for key, shape in self.SHAPES.items():
                ck.need(f"model.layers.{i}.{key}", "BF16", shape)
        if len(ck.order) != len(self.GLOBALS) + len(self.SHAPES) * tc["num_hidden_layers"]:
            raise S.ConvertError("unexpected tensors in Nanbeige checkpoint")

    def _check_complete(self, tc):
        if len(self.tensors) != len(self.ck.order):
            raise S.ConvertError("incomplete Nanbeige tensor mapping")

    def layer_visits(self):
        return self.ck.text["num_hidden_layers"] * self.ck.text["num_loops"]

    def make_kv(self, name):
        tc = self.ck.text
        kv = {"general.architecture": self.ARCH, "general.type": "model", "general.name": name,
              "general.quantization_version": 2}
        for key, field in (("block_count", "num_hidden_layers"), ("loop_count", "num_loops"),
                           ("context_length", "max_position_embeddings"), ("embedding_length", "hidden_size"),
                           ("feed_forward_length", "intermediate_size"), ("attention.head_count", "num_attention_heads"),
                           ("attention.head_count_kv", "num_key_value_heads"), ("attention.key_length", "head_dim"),
                           ("attention.value_length", "head_dim"), ("rope.dimension_count", "head_dim")):
            kv[self.ARCH + "." + key] = int(tc[field])
        kv["nanbeige.rope.freq_base"] = C.f32(tc["rope_theta"])
        kv["nanbeige.attention.layer_norm_rms_epsilon"] = C.f32(tc["rms_norm_eps"])
        gen = self.ck.dir / "generation_config.json"
        if gen.is_file():
            config = json.loads(gen.read_text(encoding="utf-8"))
            for k, field in (("top_k", "top_k"), ("top_p", "top_p"), ("temp", "temperature")):
                if field in config:
                    kv["general.sampling." + k] = int(config[field]) if k == "top_k" else C.f32(config[field])
        card = C.front_matter(self.ck.dir / "README.md")
        if "license" in card:
            kv["general.license"] = card["license"]
        kv.update(C.sentencepiece_kv(self.ck, "metaspace", metaspace=True))
        return kv

    def vision(self, job, tmp, name, kv):
        return {}


def build(a, Job, fingerprint, die):
    if a.drafter or a.dflash2 or a.dfly or a.dense_q6k:
        die("Nanbeige takes a BF16 checkpoint without a drafter or Q6_K projections")
    if not a.name:
        a.name = pathlib.Path(a.checkpoint).name + (" NVFP4" if a.nvfp4 else " MLP-NVFP4" if a.mlp_nvfp4 else " Q8_0")
    Q.build(a, Job, fingerprint, die, lambda ck, head: NanbeigePlan(ck, head, a.nvfp4, a.mlp_nvfp4))
