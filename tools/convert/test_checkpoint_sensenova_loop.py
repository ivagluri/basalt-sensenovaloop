"""Tests for checkpoint_sensenova_loop.py on a tiny synthetic BF16 SenseNova Loop checkpoint: four layers (three GDN at
32 value heads, then gated attention) with narrow matrices, a loop over layers 1-2 run twice, two-stream hyper-connection
routers over the same layers, an MTP layer and tokenizer files. The plan and the metadata read headers and config files
only, so nothing is converted.

    python3 tools/convert/test_checkpoint_sensenova_loop.py"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint as C  # noqa: E402
import checkpoint_sensenova_loop as L  # noqa: E402
import model_sections as S  # noqa: E402
from test_checkpoint import write_safetensors  # noqa: E402

H, FF, VOCAB, NHEAD, NKV, HD = 256, 128, 128, 2, 1, 64
VH = 32                                                           # GDN value heads
QKV, VALUE = 2 * S.GDN_K_HEADS * S.GDN_HEAD + VH * S.GDN_HEAD, VH * S.GDN_HEAD
KINDS = ["linear_attention"] * 3 + ["full_attention"]
TEXT = {
    "model_type": "qwen3_5_text", "num_hidden_layers": 4, "layer_types": KINDS, "hidden_size": H, "intermediate_size": FF,
    "num_attention_heads": NHEAD, "num_key_value_heads": NKV, "head_dim": HD, "rms_norm_eps": 1e-6,
    "max_position_embeddings": 4096, "vocab_size": VOCAB, "attn_output_gate": True,
    "rope_parameters": {"rope_theta": 1e7, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10], "rope_type": "yarn",
                        "factor": 2.0, "original_max_position_embeddings": 2048},
    "linear_num_key_heads": 16, "linear_num_value_heads": VH, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4, "full_attention_interval": 4, "mtp_num_hidden_layers": 1,
}
TOKENS = list("abcdefghijkl") + ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>"]


def bf(*shape):
    n = 1
    for s in shape:
        n *= s
    return ("BF16", list(shape), bytes(2 * n))


def f32(*shape):
    n = 1
    for s in shape:
        n *= s
    return ("F32", list(shape), bytes(4 * n))


def layer(p, kind, routers):
    t = {p + "input_layernorm.weight": bf(H), p + "post_attention_layernorm.weight": bf(H),
         p + "mlp.gate_proj.weight": bf(FF, H), p + "mlp.up_proj.weight": bf(FF, H), p + "mlp.down_proj.weight": bf(H, FF)}
    if kind == "linear_attention":
        t.update({p + "linear_attn.in_proj_qkv.weight": bf(QKV, H), p + "linear_attn.in_proj_z.weight": bf(VALUE, H),
                  p + "linear_attn.out_proj.weight": bf(H, VALUE), p + "linear_attn.in_proj_a.weight": bf(VH, H),
                  p + "linear_attn.in_proj_b.weight": bf(VH, H), p + "linear_attn.A_log": bf(VH),
                  p + "linear_attn.dt_bias": bf(VH), p + "linear_attn.conv1d.weight": bf(QKV, 1, 4),
                  p + "linear_attn.norm.weight": bf(128)})
    else:
        t.update({p + "self_attn.q_proj.weight": bf(2 * NHEAD * HD, H), p + "self_attn.k_proj.weight": bf(NKV * HD, H),
                  p + "self_attn.v_proj.weight": bf(NKV * HD, H), p + "self_attn.o_proj.weight": bf(H, NHEAD * HD),
                  p + "self_attn.q_norm.weight": bf(HD), p + "self_attn.k_norm.weight": bf(HD)})
    if routers:
        t.update({p + "mhc_attn.weight": f32(8, 2 * H), p + "mhc_attn.bias": f32(8),
                  p + "mhc_ffn.weight": f32(8, 2 * H), p + "mhc_ffn.bias": f32(8)})
    return t


def fixture(d: Path, edit=None, extra=None, drop=()):
    cfg = {"model_type": "sensenova_loop", "image_token_id": 13, "video_token_id": 14, "vision_start_token_id": 15,
           "loop_settings": {"start": 1, "end": 3, "eval_count": 2, "counts": [2]},
           "mhc": {"start": 1, "end": 3, "streams": 2, "iterations": 20, "fixed_identity": False, "pre_scale": 1.0},
           "text_config": dict(TEXT)}
    if edit:
        edit(cfg)
    t = {"model.language_model.embed_tokens.weight": bf(VOCAB, H), "model.language_model.loop_gate.logits": f32(2)}
    for l, kind in enumerate(KINDS):
        t.update(layer(f"model.language_model.layers.{l}.", kind, 1 <= l < 3))
    t.update({"model.language_model.norm.weight": bf(H), "lm_head.weight": bf(VOCAB, H)})
    t.update(layer("mtp.layers.0.", "full_attention", False))
    t.update({"mtp.fc.weight": bf(H, 2 * H), "mtp.norm.weight": bf(H), "mtp.pre_fc_norm_embedding.weight": bf(H),
              "mtp.pre_fc_norm_hidden.weight": bf(H)})
    t.update(extra or {})
    for k in drop:
        del t[k]
    write_safetensors(d / "model-00001-of-00001.safetensors", t)
    (d / "config.json").write_text(json.dumps(cfg))
    vocab = {s: i for i, s in enumerate(TOKENS[:12])}
    (d / "tokenizer.json").write_text(json.dumps({
        "model": {"type": "BPE", "vocab": vocab, "merges": [["a", "b"], ["c", "d"]]},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": L.QWEN2_HF_SPLIT}}, {"type": "ByteLevel"}]},
        "added_tokens": [{"id": 12 + i, "content": s, "special": True} for i, s in enumerate(TOKENS[12:])]}))
    (d / "tokenizer_config.json").write_text(json.dumps(
        {"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "add_bos_token": False, "chat_template": "{{ messages }}"}))


class LoopPlanTest(unittest.TestCase):
    def plan(self, head=None, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            fixture(d, **kw)
            ck = C.Checkpoint(d)
            plan = L.LoopPlan(ck, head)
            return plan, plan.make_kv("SenseNova test")

    def test_plan(self):
        plan, _ = self.plan()
        t = plan.tensors
        self.assertEqual(plan.ARCH, "sensenova_loop")
        self.assertEqual(sorted(n for n in t if ".hc_" in n),
                         sorted(f"blk.{l}.hc_{p}_fn.{w}" for l in (1, 2) for p in ("attn", "ffn") for w in ("weight", "bias")))
        self.assertEqual(t["blk.1.hc_attn_fn.weight"].type_name, "F32")
        self.assertEqual(t["blk.1.hc_attn_fn.weight"].ne, [2 * H, 8])
        self.assertEqual(t["blk.0.ffn_gate.weight"].type_name, "Q8_0")      # a BF16 checkpoint's MLP: Q8_0
        self.assertEqual(t["blk.0.attn_qkv.weight"].type_name, "Q8_0")
        self.assertEqual(t["output.weight"].form, "F8Q")                    # a BF16 head: FP8 rows by default
        self.assertNotIn("loop_gate", " ".join(t))

    def test_q8_head(self):
        plan, _ = self.plan("q8")
        self.assertEqual(plan.tensors["output.weight"].type_name, "Q8_0")

    def test_keys(self):
        _, kv = self.plan()
        A = "sensenova_loop."
        self.assertEqual(kv["general.architecture"], "sensenova_loop")
        self.assertEqual((kv[A + "loop.start"], kv[A + "loop.end"], kv[A + "loop.count"]), (1, 3, 2))
        self.assertEqual((kv[A + "mhc.start"], kv[A + "mhc.end"], kv[A + "mhc.streams"], kv[A + "mhc.iterations"]), (1, 3, 2, 20))
        self.assertIs(kv[A + "mhc.fixed_identity"], False)
        self.assertEqual(kv[A + "ssm.time_step_rank"], VH)
        self.assertEqual(kv[A + "rope.scaling.type"], "yarn")
        self.assertEqual(kv[A + "rope.scaling.original_context_length"], 2048)
        self.assertEqual(kv["tokenizer.ggml.pre"], "qwen2")
        self.assertNotIn("qwen35.block_count", kv)

    def test_refusals(self):
        def crossing(c):
            c["mhc"].update(start=0, end=3)
        def three_streams(c):
            c["mhc"]["streams"] = 3
        def variable_passes(c):
            c["loop_settings"]["counts"] = [1, 2]
        for edit in (crossing, three_streams, variable_passes):
            with self.assertRaises(S.ConvertError, msg=edit.__name__):
                self.plan(edit=edit)
        with self.assertRaisesRegex(S.ConvertError, "routers"):   # a router outside the span
            self.plan(extra={"model.language_model.layers.3.mhc_attn.weight": f32(8, 2 * H)})
        with self.assertRaisesRegex(S.ConvertError, "routers"):   # a layer of the span without its routers
            self.plan(drop=[f"model.language_model.layers.2.mhc_ffn.{w}" for w in ("weight", "bias")])
        with self.assertRaisesRegex(S.ConvertError, "sensenova_loop"):   # a plain qwen3_5 checkpoint
            self.plan(edit=lambda c: c.update(model_type="qwen3_5"))


if __name__ == "__main__":
    unittest.main()
