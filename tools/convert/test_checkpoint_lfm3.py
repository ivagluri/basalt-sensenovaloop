"""Tests for checkpoint_lfm3.py on a tiny synthetic BF16 LFM3-VL checkpoint: four text layers (a conv, full attention, a
conv, sliding attention) with narrow matrices, a two-layer vision tower (a conv, then attention) and its projector, and
tokenizer files; and the same text model as the family's other checkpoints hold it (LFM3-1.7B alone, Omni with the tower
and audio parts, Audio with audio parts), which give the VL checkpoint's plan. The plan and the metadata read headers and config files only; the vision tower is written as its
projector GGUF and read back; the merged query/gate rows and the conv kernels are checked on values.

    python3 tools/convert/test_checkpoint_lfm3.py"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint as C  # noqa: E402
import checkpoint_lfm3 as L  # noqa: E402
import model_sections as S  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from test_checkpoint import write_safetensors  # noqa: E402

H, FF, VOCAB, NHEAD, NKV, HD, LC = 128, 128, 128, 2, 1, 64, 3
KINDS = ["conv", "full_attention", "conv", "sliding_attention"]
VE, VF, VH, VKV = 64, 96, 4, 2                     # the vision tower: width, MLP, heads, key/value heads
VKINDS = ["conv", "full_attention"]
TEXT = {
    "model_type": "lfm3", "num_hidden_layers": 4, "layer_types": KINDS, "hidden_size": H, "intermediate_size": FF,
    "num_attention_heads": NHEAD, "num_key_value_heads": NKV, "head_dim": HD, "norm_eps": 1e-5, "conv_L_cache": LC,
    "conv_bias": False, "use_sandwich_norm": True, "tie_word_embeddings": True, "max_position_embeddings": 4096,
    "vocab_size": VOCAB, "sliding_window": 256,
    "rope_parameters": {"full_attention": {"rope_theta": 1e6, "rope_type": "default", "partial_rotary_factor": 0.5},
                        "sliding_attention": {"rope_theta": 1e4, "rope_type": "default"}},
}
VISION = {
    "model_type": "lfm3_vl_vision", "hidden_size": VE, "intermediate_size": VF, "num_hidden_layers": 2, "layer_types": VKINDS,
    "num_attention_heads": VH, "num_key_value_heads": VKV, "patch_size": 16, "temporal_patch_size": 2, "conv_kernel_size": 3,
    "spatial_merge_size": 2, "norm_eps": 1e-5, "rope_parameters": {"rope_theta": 1e6, "rope_type": "axial"},
}
TOKENS = list("abcdefghijkl") + ["<|startoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|image|>"]


def bf(*shape):
    n = 1
    for s in shape:
        n *= s
    return ("BF16", list(shape), bytes(2 * n))


def bf_values(a):
    """BF16 bytes of float values (exact for values bf16 holds)."""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32) >> 16
    return ("BF16", list(a.shape), u.astype("<u2").tobytes())


def layer(p, kind):
    t = {p + n: bf(H) for n in ("operator_norm.weight", "post_operator_norm.weight", "ffn_norm.weight", "post_ffn_norm.weight")}
    t.update({p + "feed_forward.w1.weight": bf(FF, H), p + "feed_forward.w3.weight": bf(FF, H),
              p + "feed_forward.w2.weight": bf(H, FF)})
    if kind == "conv":
        t.update({p + "conv.in_proj.weight": bf(3 * H, H), p + "conv.out_proj.weight": bf(H, H),
                  p + "conv.conv.weight": bf_values((np.arange(H * LC, dtype=np.float32) % 200).reshape(H, 1, LC))})
    else:
        q = np.arange(NHEAD * HD * H, dtype=np.float32).reshape(NHEAD * HD, H) % 7
        g = (np.arange(NHEAD * H, dtype=np.float32).reshape(NHEAD, H) % 5) + 10
        t.update({p + "self_attn.q_proj.weight": bf_values(q), p + "self_attn.gate_proj.weight": bf_values(g),
                  p + "self_attn.k_proj.weight": bf(NKV * HD, H), p + "self_attn.v_proj.weight": bf(NKV * HD, H),
                  p + "self_attn.o_proj.weight": bf(H, NHEAD * HD), p + "self_attn.q_norm.weight": bf(HD),
                  p + "self_attn.k_norm.weight": bf(HD)})
    return t


def vision_tensors():
    vt = "model.vision_tower."
    t = {vt + "patchifier.weight": bf(VE, 1536), vt + "embedding_norm.weight": bf(VE),
         "model.multi_modal_projector.layer_norm.weight": bf(VE), "model.multi_modal_projector.layer_norm.bias": bf(VE),
         "model.multi_modal_projector.linear_1.weight": bf(4 * VE, 4 * VE),
         "model.multi_modal_projector.linear_1.bias": bf(4 * VE),
         "model.multi_modal_projector.linear_2.weight": bf(H, 4 * VE), "model.multi_modal_projector.linear_2.bias": bf(H)}
    for l, kind in enumerate(VKINDS):
        p = f"{vt}layers.{l}."
        t.update({p + "operator_norm.weight": bf(VE), p + "ffn_norm.weight": bf(VE), p + "feed_forward.w1.weight": bf(VF, VE),
                  p + "feed_forward.w3.weight": bf(VF, VE), p + "feed_forward.w2.weight": bf(VE, VF)})
        if kind == "conv":
            t.update({p + "conv.in_proj.weight": bf(3 * VE, VE), p + "conv.out_proj.weight": bf(VE, VE),
                      p + "conv.spatial_conv.weight": bf_values((np.arange(VE * 9, dtype=np.float32) % 200).reshape(VE, 1, 3, 3))})
        else:
            hd = VE // VH
            t.update({p + "self_attn.q_proj.weight": bf(VE, VE), p + "self_attn.k_proj.weight": bf(VKV * hd, VE),
                      p + "self_attn.v_proj.weight": bf(VKV * hd, VE), p + "self_attn.out_proj.weight": bf(VE, VE),
                      p + "self_attn.q_layernorm.weight": bf(hd), p + "self_attn.k_layernorm.weight": bf(hd)})
    return t


# audio parts the converter leaves out (a few of each kind the Omni and Audio checkpoints hold)
AUDIO = {"lfm3_omni": ("model.audio_encoder.lfm.layers.0.operator_norm.weight", "model.audio_projector.linear_1.weight",
                       "model.depth_decoder.model.layers.0.operator_norm.weight", "model.codebook_embedding.weight"),
         "lfm3_audio": ("encoder.lfm.lfm.layers.0.operator_norm.weight", "depthformer.model.layers.0.operator_norm.weight",
                        "codebook_embedding.weight", "depth_linear.weight")}


def fixture(d: Path, edit=None, drop=(), layout="lfm3_vl"):
    """The checkpoint as `layout` (checkpoint_lfm3.LAYOUTS) holds it."""
    prefix = {"lfm3_vl": "model.language_model.", "lfm3_omni": "model.language_model.", "lfm3": "model.",
              "lfm3_audio": "lfm.model."}[layout]
    vision = layout in ("lfm3_vl", "lfm3_omni")
    if vision:
        cfg = {"model_type": layout, "image_token_id": 16, "video_token_id": 17, "projector_hidden_act": "gelu",
               "projector_bias": True, "projector_layer_norm_eps": 1e-6, "projector_hidden_size": 4 * VE,
               "text_config": dict(TEXT), "vision_config": json.loads(json.dumps(VISION))}
        if layout == "lfm3_vl":   # Omni's config names no vision start: the tokenizer's <|vision_start|> (id 15)
            cfg["vision_start_token_id"] = 15
    elif layout == "lfm3":
        cfg = dict(TEXT)
    else:
        cfg = {"model_type": "lfm3_audio", "lfm": dict(TEXT), "codebooks": 12}
    if edit:
        edit(cfg)
    t = {prefix + "embed_tokens.weight": bf(VOCAB, H), prefix + "embedding_norm.weight": bf(H)}
    for l, kind in enumerate(KINDS):
        t.update(layer(f"{prefix}layers.{l}.", kind))
    if vision:
        t.update(vision_tensors())
    t.update({k: bf(H, H) for k in AUDIO.get(layout, ())})
    for k in drop:
        del t[k]
    write_safetensors(d / "model.safetensors", t)
    (d / "config.json").write_text(json.dumps(cfg))
    (d / "generation_config.json").write_text(json.dumps({"temperature": 0.1, "top_k": 50, "repetition_penalty": 1.1}))
    (d / "processor_config.json").write_text(json.dumps({"image_processor": {
        "patch_size": 16, "merge_size": 2, "image_mean": [0.5] * 3, "image_std": [0.5] * 3}}))
    vocab = {s: i for i, s in enumerate(TOKENS[:12])}
    (d / "tokenizer.json").write_text(json.dumps({
        "model": {"type": "BPE", "vocab": vocab, "merges": [["a", "b"], ["c", "d"]], "ignore_merges": True},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": L.LFM2_HF_SPLIT}}, {"type": "ByteLevel"}]},
        "added_tokens": [{"id": 12 + i, "content": s, "special": True} for i, s in enumerate(TOKENS[12:])]}))
    (d / "tokenizer_config.json").write_text(json.dumps(
        {"bos_token": "<|startoftext|>", "eos_token": "<|im_end|>", "add_bos_token": False, "chat_template": "{{ messages }}"}))


class Lfm3PlanTest(unittest.TestCase):
    def plan(self, head=None, mlp_nvfp4=False, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            fixture(d, **kw)
            ck = C.Checkpoint(d)
            plan = L.Lfm3Plan(ck, head, mlp_nvfp4)
            return plan, plan.make_kv("LFM3 test")

    def test_plan(self):
        plan, _ = self.plan()
        t = plan.tensors
        self.assertEqual(plan.ARCH, "lfm3")
        self.assertIn("blk.0.shortconv.in_proj.weight", t)
        self.assertNotIn("blk.0.attn_q.weight", t)
        self.assertIn("blk.1.attn_q.weight", t)
        self.assertNotIn("blk.1.shortconv.in_proj.weight", t)
        self.assertEqual(t["blk.1.attn_q.weight"].ne, [H, 2 * NHEAD * HD])   # [query | gate] per head
        self.assertEqual(t["blk.0.shortconv.conv.weight"].ne, [LC, H])
        self.assertEqual(t["blk.0.post_mixer_norm.weight"].type_name, "F32")
        self.assertEqual(t["output.weight"].type_name, "Q8_0")                # the tied head
        self.assertEqual(t["output.weight"].src, "model.language_model.embed_tokens.weight")
        self.assertFalse(any("vision" in n or "gate_proj" in n for n in t))

    def test_heads_and_mlp(self):
        plan, _ = self.plan("nvfp4", mlp_nvfp4=True)
        self.assertEqual(plan.tensors["output.weight"].form, "FP4Q")
        self.assertEqual(plan.tensors["blk.0.ffn_gate.weight"].form, "FP4Q")
        self.assertEqual(plan.tensors["blk.0.shortconv.in_proj.weight"].form, "Q8")
        with self.assertRaises(S.ConvertError):
            self.plan("fp8")

    def test_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            fixture(d)
            plan = L.Lfm3Plan(C.Checkpoint(d))
            q = plan.values("blk.1.attn_q.weight").reshape(NHEAD, 2 * HD, H)
            src_q = (np.arange(NHEAD * HD * H, dtype=np.float32).reshape(NHEAD, HD, H) % 7)
            src_g = (np.arange(NHEAD * H, dtype=np.float32).reshape(NHEAD, H) % 5) + 10
            np.testing.assert_array_equal(q[:, :HD], src_q)
            for h in range(NHEAD):   # the head's gate row on each of its head_dim rows
                np.testing.assert_array_equal(q[h, HD:], np.broadcast_to(src_g[h], (HD, H)))
            np.testing.assert_array_equal(plan.values("blk.0.shortconv.conv.weight"),
                                          (np.arange(H * LC, dtype=np.float32) % 200).reshape(H, LC))

    def test_keys(self):
        _, kv = self.plan()
        A = "lfm3."
        self.assertEqual(kv["general.architecture"], "lfm3")
        self.assertEqual(kv[A + "attention.head_count_kv"], [0, NKV, 0, NKV])
        self.assertEqual(kv[A + "attention.sliding_window_pattern"], [False, False, False, True])
        self.assertEqual(kv[A + "rope.dimension_count"], HD)                 # every head dimension paired
        self.assertEqual((kv[A + "rope.angles"], kv[A + "rope.angles_swa"]), (HD // 4, HD // 2))   # partial_rotary_factor 0.5 on full
        self.assertEqual((kv[A + "rope.freq_base"], kv[A + "rope.freq_base_swa"]), (1e6, 1e4))
        self.assertEqual(kv[A + "shortconv.l_cache"], LC)
        self.assertEqual(kv["tokenizer.ggml.pre"], "lfm2")
        self.assertAlmostEqual(kv["general.sampling.penalty_repeat"], 1.1, places=6)

    def test_family_layouts(self):
        """LFM3-1.7B, Omni and Audio give the VL checkpoint's plan; only VL and Omni carry a vision tower."""
        vl, vl_kv = self.plan()
        for layout in ("lfm3", "lfm3_omni", "lfm3_audio"):
            with self.subTest(layout=layout):
                plan, kv = self.plan(layout=layout)
                self.assertEqual({n: (t.form, t.src, t.ne) for n, t in plan.tensors.items()},
                                 {n: (t.form, t.src, t.ne) for n, t in vl.tensors.items()})
                vision = layout == "lfm3_omni"
                self.assertEqual(plan.has_vision, vision)
                self.assertEqual("lfm3.image_token_id" in kv, vision)
                if vision:
                    self.assertEqual(kv["lfm3.vision_start_token_id"], 15)   # from the tokenizer
                same = {k: v for k, v in kv.items() if "token_id" not in k and k != "general.name"}
                self.assertEqual(same, {k: v for k, v in vl_kv.items() if k in same})
        with tempfile.TemporaryDirectory() as tmp:   # the audio parts are not in the order the plan reads
            d = Path(tmp)
            fixture(d, layout="lfm3_audio")
            ck = C.Checkpoint(d)
            self.assertFalse(L.adopt(ck))
            self.assertTrue(all(k.startswith(L.LM) for k in ck.order))
            self.assertEqual(len(ck.order), sum(1 for k in ck.t if k.startswith(L.LM)))

    def test_family_refusals(self):
        def other_text(c):
            (c["lfm"] if "lfm" in c else c)["model_type"] = "lfm2"
        for layout in ("lfm3", "lfm3_audio"):
            with self.subTest(layout=layout), self.assertRaises(S.ConvertError):
                self.plan(layout=layout, edit=other_text)

    def test_mmproj(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            fixture(d)
            out = d / "mmproj.gguf"
            L.mmproj(C.Checkpoint(d), out, "LFM3 test")
            g = GGUFFile(out)
            md, names = g.metadata, {t.name: t for t in g.tensors}
        self.assertEqual(md["clip.projector_type"], "lfm3_vl")
        self.assertEqual((md["clip.vision.embedding_length"], md["clip.vision.feed_forward_length"]), (VE, VF))
        self.assertEqual((md["clip.vision.attention.head_count"], md["clip.vision.attention.head_count_kv"]), (VH, VKV))
        self.assertEqual(md["clip.vision.projection_dim"], H)
        self.assertEqual(names["v.patch_embd.weight"].shape, [1536, VE])
        self.assertEqual(names["v.patch_embd.weight"].type_name, "F32")
        self.assertEqual(names["v.blk.0.conv_dw.weight"].shape, [9, VE])
        self.assertIn("v.blk.0.conv_in.weight", names)
        self.assertNotIn("v.blk.0.attn_q.weight", names)
        self.assertIn("v.blk.1.attn_q.weight", names)
        self.assertNotIn("v.blk.1.conv_in.weight", names)
        self.assertEqual(names["v.blk.1.attn_k.weight"].shape, [VE, VKV * VE // VH])
        for n in ("mm.ln.weight", "mm.ln.bias", "mm.1.weight", "mm.1.bias", "mm.2.weight", "mm.2.bias", "v.embd_norm.weight"):
            self.assertIn(n, names)

    def test_refusals(self):
        with self.assertRaisesRegex(S.ConvertError, "layer_types"):
            self.plan(edit=lambda c: c["text_config"].update(layer_types=["conv", "mamba", "conv", "conv"]))
        with self.assertRaisesRegex(S.ConvertError, "sandwich"):
            self.plan(edit=lambda c: c["text_config"].update(use_sandwich_norm=False))
        with self.assertRaisesRegex(S.ConvertError, "lfm3_vl"):
            self.plan(edit=lambda c: c.update(model_type="lfm2_vl"))
        with tempfile.TemporaryDirectory() as tmp:   # a vision tower of another kind
            d = Path(tmp)
            fixture(d, edit=lambda c: c["vision_config"]["rope_parameters"].update(rope_type="default"))
            with self.assertRaisesRegex(S.ConvertError, "axial"):
                L.mmproj(C.Checkpoint(d), d / "m.gguf", "x")


if __name__ == "__main__":
    unittest.main()
