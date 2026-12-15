"""Nanbeige 4.2/4.3 BF16 checkpoint to a single set of dense weights for two passes."""
from __future__ import annotations

import json
import pathlib

import numpy as np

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
    if a.dflash2 or a.dfly or a.dense_q6k:
        die("Nanbeige takes a BF16 checkpoint, optionally with --drafter (its DFlash 2 block drafter), and no Q6_K projections")
    if not a.name:
        a.name = pathlib.Path(a.checkpoint).name + (" NVFP4" if a.nvfp4 else " MLP-NVFP4" if a.mlp_nvfp4 else " Q8_0")
    Q.build(a, Job, fingerprint, die, lambda ck, head: NanbeigePlan(ck, head, a.nvfp4, a.mlp_nvfp4))


# ------------------------------------------------------------------ Nanbeige's own GGUF weights in a pack
# The official Q6_K and Q4_K_M GGUFs hold quantization-aware-trained weights (QAD + RL-QAT) that round-to-nearest from
# BF16 does not reach (docs/precision/nanbeige.md). Their k-quant blocks go into the pack as stored; the engine reads
# them through MMQ. Their norms differ from the BF16 checkpoint's (scales folded into them), so every layer tensor comes
# from the GGUF. The token embedding was not retrained, so the base pack's BF16 rows stay.
GRAFT_TYPES = {"F32", "Q8_0", "Q4_K", "Q5_K", "Q6_K"}
GRAFT_NAMES = {"post_attention_norm": "ffn_norm"}     # pack name -> llama.cpp's
HEAD_DIM = 128
ROPE_HEADS = {"attn_q": 48, "attn_k": 8}


def gguf_name(pack_name: str) -> str:
    parts = pack_name.split(".")
    if len(parts) == 4 and parts[0] == "blk":
        parts[2] = GRAFT_NAMES.get(parts[2], parts[2])
    return ".".join(parts)


def unpermute_rows(rows: int) -> np.ndarray:
    """The GGUF row each checkpoint row of q or k is: llama.cpp's converter interleaves each head's two rotary halves
    (row h*128 + 2i + j of the GGUF is row h*128 + 64j + i of the checkpoint)."""
    r = np.arange(rows)
    h, rem = r // HEAD_DIM, r % HEAD_DIM
    j, i = rem // (HEAD_DIM // 2), rem % (HEAD_DIM // 2)
    return h * HEAD_DIM + 2 * i + j


def graft_gguf(a, die) -> None:
    """BASE (a Nanbeige pack from the BF16 checkpoint) with its layer tensors, output norm and head taken from Nanbeige's
    GGUF as stored (q and k rows put back in checkpoint order); the token embedding, the block drafter's dflash.* tensors
    and every other section kept."""
    import time

    from convert_job import fingerprint
    from gguf_reader import GGUFFile
    from model_file import TENSOR_ALIGN, ModelFile, Stream

    src, gpath, out = pathlib.Path(a.base), pathlib.Path(a.graft_gguf), pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    for p in (src, gpath):
        if not p.is_file():
            die(f"missing input: {p}")
    base = ModelFile(str(src))
    meta = json.loads(base.read("meta"))
    if meta.get("arch") != "nanbeige":
        die(f"{src} is not a nanbeige pack")
    g = GGUFFile(gpath)
    if g.metadata.get("general.architecture") != "nanbeige" or g.metadata.get("nanbeige.num_loops") != 2:
        die(f"{gpath} is not a two-loop nanbeige GGUF")
    gt = {t.name: t for t in g.tensors}
    gguf_off, _ = base.section("gguf")
    tensors = meta["tensors"]
    order = sorted(tensors, key=lambda n: tensors[n]["offset"])
    used, parts, new = set(), [], {}
    for n in order:
        info = dict(tensors[n])
        if n == "token_embd.weight" or n.startswith("dflash."):   # the embedding and the block drafter stay the base's
            parts.append((str(src), gguf_off + info["offset"], info["bytes"]))
            new[n] = info
            continue
        t = gt.get(gguf_name(n))
        if t is None:
            die(f"{gpath.name} has no {gguf_name(n)}")
        used.add(t.name)
        if t.shape != info["shape"] or t.type_name not in GRAFT_TYPES:
            die(f"{t.name}: {t.type_name} {t.shape}, expected one of {sorted(GRAFT_TYPES)} of {info['shape']}")
        size = t.expected_bytes()
        if len(t.shape) == 2 and t.type_name != "F32" and t.shape[0] % 256:
            die(f"{t.name}: rows of {t.shape[0]} values (MMQ reads whole 256-value blocks)")
        at = g.data_start + t.offset
        kind = n.split(".")[2] if n.startswith("blk.") else ""
        if kind in ROPE_HEADS:
            rows = t.shape[1]
            if rows != ROPE_HEADS[kind] * HEAD_DIM:
                die(f"{t.name}: {rows} rows, expected {ROPE_HEADS[kind]} heads of {HEAD_DIM}")
            rb = size // rows

            def permuted(at=at, rows=rows, rb=rb):
                m = np.fromfile(gpath, dtype=np.uint8, count=rows * rb, offset=at).reshape(rows, rb)
                yield np.ascontiguousarray(m[unpermute_rows(rows)]).tobytes()
            parts.append(Stream(size, permuted()))
        else:
            parts.append((str(gpath), at, size))
        info.update({"type": t.type_name, "type_id": t.type_id, "bytes": size})
        new[n] = info
    extra = sorted(set(gt) - used - {"token_embd.weight"})
    if extra:
        die(f"{gpath.name} has tensors the pack does not: {', '.join(extra[:8])}")
    partial, w = S.stage_pack(out)
    ok = False
    try:
        t0 = time.time()
        for name in base.names():
            if name == "meta":
                continue
            if name != "gguf":
                off, size = base.section(name)
                w.add_file(name, str(src), off, size)
                continue
            for n, o in zip(order, w.add_parts("gguf", parts, TENSOR_ALIGN)):
                new[n]["offset"] = o
        meta["tensors"] = new
        meta["name"] = meta["gguf_kv"]["general.name"] = a.name or f"{gpath.stem} (official GGUF weights)"
        counts = {}
        for i in new.values():
            counts[i["type"]] = counts.get(i["type"], 0) + 1
        meta["gguf_graft"] = {"base": src.name, "gguf": gpath.name, "size": gpath.stat().st_size,
                              "fingerprint_sha256_first_last_64mib_and_size": fingerprint(gpath),
                              "types": counts,
                              "method": "layer tensors, output norm and head as stored in the GGUF (q and k rows back in "
                                        "checkpoint order); token embedding (BF16) and any dflash.* drafter from the base pack"}
        w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    finally:
        if not ok:
            w.f.close()
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {out.stat().st_size / (1 << 30):.3f} GiB, {counts}, {time.time() - t0:.1f} s -> {out}")
