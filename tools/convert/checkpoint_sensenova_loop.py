"""A sensenova_loop pack (SenseNova Loop) from its checkpoint, for tools/convert/convert.py. The checkpoint is a qwen3_5
text model (config.json model_type sensenova_loop; 32 GDN value heads) with a loop over some of its layers and two-stream
hyper-connections, so the qwen35 plan (checkpoint_qwen35.py) converts it; what this module adds:

  projections      Q8_0 from a BF16 checkpoint (an NVFP4 or FP8 one keeps its codes, as for the 27B)
  routers          each hyper-connected layer's mhc_attn / mhc_ffn weight and bias as hc_attn_fn / hc_ffn_fn, FP32 as stored
  keys             sensenova_loop.loop.{start,end,count} and sensenova_loop.mhc.{start,end,streams,iterations,fixed_identity,
                   pre_scale} (the official GGUF's names), and the YaRN rope as the checkpoint is configured
                   (sensenova_loop.rope.scaling.*)
  tokenizer        Qwen2 / Qwen3's pre-tokenizer split (qwen2), which the checkpoint's tokenizer.json keeps

The loop's gate (loop_gate.logits) is not used at a fixed pass count and is left out. Needs numpy.
"""
from __future__ import annotations

import checkpoint as C
import checkpoint_qwen35 as Q
import model_sections as S

ARCH = "sensenova_loop"
# Qwen2 / Qwen3's split (no \p{M}): the engine's qwen2 pre-tokenizer
QWEN2_HF_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
                  r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
# the hyper-connection routers of a layer (FP32 [8][2 n_embd] and [8])
ROUTERS = {
    "mhc_attn.weight": ("hc_attn_fn.weight", "F32", "id"),
    "mhc_attn.bias": ("hc_attn_fn.bias", "F32", "id"),
    "mhc_ffn.weight": ("hc_ffn_fn.weight", "F32", "id"),
    "mhc_ffn.bias": ("hc_ffn_fn.bias", "F32", "id"),
}
SKIP = {"model.language_model.loop_gate.logits"}   # the loop's gate: unused at a fixed pass count


def is_loop(config: dict) -> bool:
    return config.get("model_type") == ARCH


def routers(ck: C.Checkpoint) -> list:
    """The router tensors the engine reads: every layer the hyper-connections span."""
    mhc = ck.config["mhc"]
    return [f"blk.{l}.hc_{p}_fn.{w}" for l in range(int(mhc["start"]), int(mhc["end"]))
            for p in ("attn", "ffn") for w in ("weight", "bias")]


def loop_kv(ck: C.Checkpoint, A: str) -> dict:
    """The loop and hyper-connection keys, checked: a fixed pass count, two streams, the hyper-connections inside one phase
    of the loop."""
    c, tc = ck.config, ck.text
    n = int(tc["num_hidden_layers"])
    loop, mhc = c.get("loop_settings"), c.get("mhc")
    if not isinstance(loop, dict) or not isinstance(mhc, dict):
        raise S.ConvertError("config.json: a sensenova_loop checkpoint without loop_settings or mhc")
    start, end, count = (int(loop[k]) for k in ("start", "end", "eval_count"))
    if not (0 <= start < end <= n and count >= 1) or loop.get("counts") != [count]:
        raise S.ConvertError(f"config.json: loop_settings {loop}: a fixed pass count over layers inside the model only")
    ms, me, streams, iters = (int(mhc[k]) for k in ("start", "end", "streams", "iterations"))
    scale = float(mhc.get("pre_scale", 1.0))
    if streams != 2 or iters < 1 or mhc.get("fixed_identity") is not False or not (scale > 0) or \
            set(mhc) - {"start", "end", "streams", "iterations", "fixed_identity", "pre_scale"}:
        raise S.ConvertError(f"config.json: mhc {mhc}: two streams with a learnt mix only")
    if not any(a <= ms < me <= b for a, b in ((0, start), (start, end), (end, n))):
        raise S.ConvertError("config.json: the hyper-connections cross a phase of the loop")
    return {A + "loop.start": start, A + "loop.end": end, A + "loop.count": count,
            A + "mhc.start": ms, A + "mhc.end": me, A + "mhc.streams": streams, A + "mhc.iterations": iters,
            A + "mhc.fixed_identity": False, A + "mhc.pre_scale": C.f32(scale)}


def yarn_kv(tc: dict, A: str) -> dict:
    """YaRN at every position, as the checkpoint is configured; nothing for a plain rope."""
    rope = tc.get("rope_parameters", {})
    kind = rope.get("rope_type", "default")
    if kind == "default":
        return {}
    if kind != "yarn":
        raise S.ConvertError(f"config.json: rope_type {kind}")
    orig = int(rope.get("original_max_position_embeddings", 0))
    if not (float(rope.get("factor", 0)) > 1 and orig > 0):
        raise S.ConvertError(f"config.json: a YaRN rope without its factor or original context: {rope}")
    if any(k in rope for k in ("beta_fast", "beta_slow", "attention_factor", "mscale", "mscale_all_dim", "truncate")):
        raise S.ConvertError(f"config.json: YaRN knobs this converter does not carry: {rope}")
    return {A + "rope.scaling.type": "yarn", A + "rope.scaling.factor": C.f32(rope["factor"]),
            A + "rope.scaling.original_context_length": orig}


# the 27B's rules with the MLP read as Q8_0 from BF16 (an NVFP4 or FP8 checkpoint's codes are kept all the same), and the
# routers
DENSE_RULES = {k: (r[0], "Q8" if r[1] == "FP4" else r[1], r[2]) for k, r in Q.LAYER.items()}


class LoopPlan(Q.Plan):
    ARCH = ARCH
    RULES = {**DENSE_RULES, **ROUTERS}
    V_HEADS = 32

    def keys(self, ck):
        return [k for k in ck.order if k not in SKIP]

    def __init__(self, ck, head=None):
        if not is_loop(ck.config):
            raise S.ConvertError(f"config.json: model_type {ck.config.get('model_type')}, expected {ARCH}")
        super().__init__(ck, head)
        want = set(routers(ck))
        have = {n for n in self.tensors if ".hc_" in n}
        if have != want:
            raise S.ConvertError("the hyper-connection routers do not cover exactly the layers config.json's mhc spans: "
                                 + ", ".join(sorted(have ^ want)[:8]))

    def _check_complete(self, tc):
        rules, self.RULES = self.RULES, DENSE_RULES   # every layer's tensors (the routers: __init__, for the layers they span)
        try:
            super()._check_complete(tc)
        finally:
            self.RULES = rules

    def make_kv(self, name):
        A = ARCH + "."
        kv = Q.model_kv(self.ck, name, ARCH, QWEN2_HF_SPLIT, "qwen2")
        kv.update(yarn_kv(self.ck.text, A))
        kv.update(loop_kv(self.ck, A))
        return kv

    def layer_visits(self):
        loop = loop_kv(self.ck, ARCH + ".")
        n = int(self.ck.text["num_hidden_layers"])
        return n + (loop[ARCH + ".loop.count"] - 1) * (loop[ARCH + ".loop.end"] - loop[ARCH + ".loop.start"])


def build(a, Job, fingerprint, die) -> None:
    Q.build(a, Job, fingerprint, die, LoopPlan)
