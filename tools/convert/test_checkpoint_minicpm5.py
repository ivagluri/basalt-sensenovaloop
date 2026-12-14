"""Tests for checkpoint_minicpm5.py on a tiny synthetic BF16 MiniCPM5 MoE checkpoint: three layers (layer 0 a dense FFN,
layers 1 and 2 routed experts with a shared expert) with narrow matrices and tokenizer files. The plan and the metadata
read headers and config files only; one end-to-end conversion writes a pack whose tensors, experts and layout are read
back, the expert blobs against checkpoint_qwen35moe's rounding of the same values.

    python3 tools/convert/test_checkpoint_minicpm5.py"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint as C  # noqa: E402
import checkpoint_minicpm5 as P  # noqa: E402
import checkpoint_qwen35 as Q  # noqa: E402
import checkpoint_qwen35moe as M  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import write_safetensors  # noqa: E402

H, FF, EFF, VOCAB, NHEAD, NKV, HD, E, K, LAYERS = 128, 256, 64, 128, 2, 1, 64, 4, 2, 3
CONFIG = {
    "architectures": ["MiniCPM5MoEForCausalLM"], "model_type": "minicpm5_moe", "num_hidden_layers": LAYERS,
    "hidden_size": H, "intermediate_size": FF, "moe_intermediate_size": EFF, "num_attention_heads": NHEAD,
    "num_key_value_heads": NKV, "head_dim": HD, "rms_norm_eps": 1e-6, "rope_theta": 5000000, "rope_scaling": None,
    "max_position_embeddings": 524288, "vocab_size": VOCAB, "tie_word_embeddings": False, "n_routed_experts": E,
    "n_shared_experts": 1, "num_experts_per_tok": K, "first_k_dense_replace": 1, "routed_scaling_factor": 3.66,
    "use_gated_attention": True, "hidden_act": "silu", "bos_token_id": 0, "eos_token_id": [1, 125],
}
TOKENS = list("abcdefghijkl") + ["<s>", "</s>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]


def bf(*shape, seed=None):
    n = int(np.prod(shape))
    if seed is None:
        return ("BF16", list(shape), bytes(2 * n))
    x = (np.arange(n, dtype=np.float32) * 0.013 + seed) % 1.7 - 0.85     # bf16-representable after the cut below
    u = (np.ascontiguousarray(x).view(np.uint32) >> 16).astype("<u2")
    return ("BF16", list(shape), u.tobytes())


def fixture(d: Path, edit=None, drop=()):
    cfg = json.loads(json.dumps(CONFIG))
    if edit:
        edit(cfg)
    t = {"model.embed_tokens.weight": bf(VOCAB, H)}
    for l in range(LAYERS):
        p = f"model.layers.{l}."
        t.update({p + "input_layernorm.weight": bf(H), p + "post_attention_layernorm.weight": bf(H),
                  p + "self_attn.q_proj.weight": bf(2 * NHEAD * HD, H), p + "self_attn.k_proj.weight": bf(NKV * HD, H),
                  p + "self_attn.v_proj.weight": bf(NKV * HD, H), p + "self_attn.o_proj.weight": bf(H, NHEAD * HD)})
        if l == 0:
            t.update({p + "mlp.gate_proj.weight": bf(FF, H), p + "mlp.up_proj.weight": bf(FF, H),
                      p + "mlp.down_proj.weight": bf(H, FF)})
            continue
        t.update({p + "mlp.gate.weight": bf(E, H), p + "mlp.gate.e_score_correction_bias": ("F32", [E], bytes(4 * E)),
                  p + "mlp.shared_experts.gate_proj.weight": bf(EFF, H), p + "mlp.shared_experts.up_proj.weight": bf(EFF, H),
                  p + "mlp.shared_experts.down_proj.weight": bf(H, EFF)})
        for e in range(E):
            s = 0.1 * (l * E + e)
            t.update({p + f"mlp.experts.{e}.gate_proj.weight": bf(EFF, H, seed=s),
                      p + f"mlp.experts.{e}.up_proj.weight": bf(EFF, H, seed=s + 0.03),
                      p + f"mlp.experts.{e}.down_proj.weight": bf(H, EFF, seed=s + 0.07)})
    t.update({"model.norm.weight": bf(H), "lm_head.weight": bf(VOCAB, H)})
    for k in drop:
        del t[k]
    write_safetensors(d / "model.safetensors", t)
    (d / "config.json").write_text(json.dumps(cfg))
    (d / "generation_config.json").write_text(json.dumps({"temperature": 1.0, "top_p": 0.95}))
    (d / "README.md").write_text("---\nlicense: apache-2.0\n---\n")
    vocab = {s: i for i, s in enumerate(TOKENS[:12])}
    (d / "tokenizer.json").write_text(json.dumps({
        "model": {"type": "BPE", "vocab": vocab, "merges": [["a", "b"], ["c", "d"]], "ignore_merges": False},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": P.HF_SPLITS[0]}, "behavior": "Isolated"},
            {"type": "Split", "pattern": {"Regex": P.HF_SPLITS[1]}, "behavior": "Isolated"}, {"type": "ByteLevel"}]},
        "added_tokens": [{"id": 12 + i, "content": s, "special": True} for i, s in enumerate(TOKENS[12:])]}))
    (d / "tokenizer_config.json").write_text(json.dumps(
        {"bos_token": "<s>", "eos_token": "</s>", "pad_token": "</s>", "add_bos_token": False}))
    (d / "chat_template.jinja").write_text("{{- bos_token }}{{ messages }}")


class PlanTest(unittest.TestCase):
    def plan(self, head=None, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            fixture(d, **kw)
            plan = P.MiniCPM5Plan(C.Checkpoint(d), head)
            return plan, plan.make_kv("MiniCPM5 test")

    def test_plan(self):
        plan, _ = self.plan()
        t = plan.tensors
        self.assertEqual(plan.ARCH, "minicpm5_moe")
        self.assertEqual(t["blk.0.attn_q.weight"].ne, [H, 2 * NHEAD * HD])      # [query | gate] per head, as stored
        self.assertEqual(t["blk.0.attn_q.weight"].type_name, "Q8_0")
        self.assertIn("blk.0.ffn_gate.weight", t)                              # the dense layer
        self.assertNotIn("blk.0.ffn_gate_inp.weight", t)
        for l in (1, 2):                                                       # the MoE layers
            self.assertEqual(t[f"blk.{l}.ffn_gate_inp.weight"].type_name, "BF16")
            self.assertEqual((t[f"blk.{l}.exp_probs_b.bias"].type_name, t[f"blk.{l}.exp_probs_b.bias"].ne), ("F32", [E]))
            self.assertEqual(t[f"blk.{l}.ffn_up_shexp.weight"].ne, [H, EFF])
            self.assertNotIn(f"blk.{l}.ffn_gate.weight", t)
            self.assertNotIn(f"blk.{l}.ffn_gate_inp_shexp.weight", t)          # the shared expert is ungated
        self.assertFalse(any("q_norm" in n or "k_norm" in n or "experts" in n for n in t))
        self.assertEqual(t["blk.0.attn_norm.weight"].how, "id")   # plain RMS norms
        self.assertEqual((t["output.weight"].type_name, t["output.weight"].src), ("Q8_0", "lm_head.weight"))
        self.assertEqual(sorted(plan.experts), [1, 2])

    def test_head_nvfp4(self):
        plan, _ = self.plan("nvfp4")
        self.assertEqual(plan.tensors["output.weight"].form, "FP4Q")
        with self.assertRaises(S.ConvertError):
            self.plan("fp8")

    def test_keys(self):
        _, kv = self.plan()
        A = "minicpm5_moe."
        self.assertEqual(kv["general.architecture"], "minicpm5_moe")
        self.assertEqual((kv[A + "block_count"], kv[A + "embedding_length"], kv[A + "feed_forward_length"]), (LAYERS, H, FF))
        self.assertEqual((kv[A + "attention.head_count"], kv[A + "attention.head_count_kv"], kv[A + "attention.key_length"]),
                         (NHEAD, NKV, HD))
        self.assertEqual((kv[A + "rope.dimension_count"], kv[A + "rope.freq_base"]), (HD, 5e6))
        self.assertEqual((kv[A + "expert_count"], kv[A + "expert_used_count"], kv[A + "expert_feed_forward_length"],
                          kv[A + "expert_shared_count"], kv[A + "leading_dense_block_count"]), (E, K, EFF, 1, 1))
        self.assertAlmostEqual(kv[A + "expert_weights_scale"], 3.66, places=6)
        self.assertEqual((kv[A + "expert_gating_func"], kv[A + "expert_weights_norm"]), (2, True))
        self.assertEqual(kv["tokenizer.ggml.pre"], "minicpm5")
        self.assertEqual((kv["tokenizer.ggml.bos_token_id"], kv["tokenizer.ggml.eos_token_id"]), (12, 13))
        self.assertFalse(kv["tokenizer.ggml.add_bos_token"])
        self.assertEqual(kv["general.license"], "apache-2.0")

    def test_refusals(self):
        with self.assertRaisesRegex(S.ConvertError, "gate"):
            self.plan(edit=lambda c: c.update(use_gated_attention=False))
        with self.assertRaisesRegex(S.ConvertError, "grouped"):
            self.plan(edit=lambda c: c.update(n_group=2, topk_group=1))
        with self.assertRaisesRegex(S.ConvertError, "rotary"):
            self.plan(edit=lambda c: c.update(rope_scaling={"rope_type": "yarn", "factor": 4.0}))
        with self.assertRaisesRegex(S.ConvertError, "tied"):
            self.plan(edit=lambda c: c.update(tie_word_embeddings=True))
        with self.assertRaisesRegex(S.ConvertError, "experts.1.up_proj"):
            self.plan(drop=("model.layers.2.mlp.experts.1.up_proj.weight",))
        with self.assertRaisesRegex(S.ConvertError, "missing"):
            self.plan(drop=("model.layers.1.mlp.gate.e_score_correction_bias",))


class PackTest(unittest.TestCase):
    """One conversion end to end: the pack's tensors and expert sections read back."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        (t / "ck").mkdir()
        fixture(t / "ck")
        cls.out = t / "x.basalt"
        r = subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(t / "ck"), "--out", str(cls.out),
                            "--name", "MiniCPM5 test", "--workers", "2"], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stdout + r.stderr)
        cls.mf = ModelFile(str(cls.out))
        cls.meta = json.loads(cls.mf.read("meta"))
        cls.ck = t / "ck"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_sections(self):
        names = self.mf.names()
        for s in ("gguf", "experts", "experts.layout", "meta", "tokenizer/vocab.json"):
            self.assertIn(s, names)
        self.assertNotIn("mtp/experts", names)
        self.assertEqual(self.meta["arch"], "minicpm5_moe")
        ex = self.meta["experts"]
        self.assertEqual((ex["count"], ex["used"], ex["ff"], ex["layers"], ex["first_layer"]), (E, K, EFF, 2, 1))
        self.assertEqual(self.mf.section("experts")[1], 2 * E * ex["blob_bytes"])

    def test_layout_names_moe_layers(self):
        layout = self.mf.read("experts.layout").decode()
        rows = [l.split() for l in layout.splitlines() if l and l[0].isdigit()]
        self.assertEqual([int(r[0]) for r in rows], [1, 2])

    def test_expert_blobs(self):
        """Layer 2's expert 3 is the blob qwen35moe's expert job makes of the same matrices."""
        ck = C.Checkpoint(self.ck)
        P.adopt(ck)
        mats = []
        for k in ("gate_proj", "up_proj", "down_proj"):
            p, off = ck.t[f"{P.LM}layers.2.mlp.experts.3.{k}.weight"][:2]
            mats.append((str(p), off))
        blob = self.meta["experts"]["blob_bytes"]
        raw = sum(r * S.nvfp4_row_bytes(c) for r, c in ((EFF, H), (EFF, H), (H, EFF))) + S.NVFP4_TAIL
        want = M._expert_job(([(3, tuple(mats))], EFF, H, blob - raw))
        off, _ = self.mf.section("experts")
        with open(self.out, "rb") as f:
            f.seek(off + (1 * E + 3) * blob)
            got = f.read(blob)
        self.assertEqual(got, want)

    def test_tensors(self):
        T = self.meta["tensors"]
        self.assertEqual((T["blk.1.exp_probs_b.bias"]["type"], T["blk.1.exp_probs_b.bias"]["shape"]), ("F32", [E]))
        self.assertEqual((T["blk.0.ffn_down.weight"]["type"], T["blk.0.ffn_down.weight"]["shape"]), ("Q8_0", [FF, H]))
        self.assertEqual((T["output.weight"]["type"], T["output.weight"]["shape"]), ("Q8_0", [H, VOCAB]))
        self.assertNotIn("output.scale", T)


RANK, DL = 32, 2   # the DSpark drafter's Markov rank and layers


def dspark_fixture(d: Path, edit=None):
    """openbmb's DSpark drafter for MiniCPM5 (Qwen3DSparkModel), narrowed: two full-attention layers, five target layers."""
    cfg = {"architectures": ["Qwen3DSparkModel"], "projector_type": "dspark", "attention_mode": "gqa", "block_size": 7,
           "mask_token_id": 5, "target_layer_ids": [0, 1, 2, 1, 2], "num_target_layers": LAYERS, "hidden_size": H,
           "intermediate_size": FF, "num_attention_heads": NHEAD, "num_key_value_heads": NKV, "head_dim": HD,
           "num_hidden_layers": DL, "layer_types": ["full_attention"] * DL, "use_sliding_window": False,
           "sliding_window": None, "max_position_embeddings": 524288, "vocab_size": VOCAB, "draft_vocab_size": VOCAB,
           "markov_rank": RANK, "markov_head_type": "vanilla", "enable_confidence_head": True, "rms_norm_eps": 1e-6,
           "rope_parameters": {"rope_theta": 5000000, "rope_type": "default"}}
    if edit:
        edit(cfg)
    t = {"fc.weight": bf(H, 5 * H), "hidden_norm.weight": bf(H), "norm.weight": bf(H),
         "markov_head.markov_w1.weight": bf(VOCAB, RANK), "markov_head.markov_w2.weight": bf(VOCAB, RANK),
         "confidence_head.proj.weight": bf(1, H + RANK), "confidence_head.proj.bias": bf(1)}
    for l in range(DL):
        p = f"layers.{l}."
        t.update({p + "input_layernorm.weight": bf(H), p + "post_attention_layernorm.weight": bf(H),
                  p + "self_attn.q_proj.weight": bf(NHEAD * HD, H), p + "self_attn.k_proj.weight": bf(NKV * HD, H),
                  p + "self_attn.v_proj.weight": bf(NKV * HD, H), p + "self_attn.o_proj.weight": bf(H, NHEAD * HD),
                  p + "self_attn.q_norm.weight": bf(HD), p + "self_attn.k_norm.weight": bf(HD),
                  p + "mlp.gate_proj.weight": bf(FF, H), p + "mlp.up_proj.weight": bf(FF, H), p + "mlp.down_proj.weight": bf(H, FF)})
    write_safetensors(d / "model.safetensors", t)
    (d / "config.json").write_text(json.dumps(cfg))


class DSparkTest(unittest.TestCase):
    def drafter(self, edit=None):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "ck").mkdir()
            (t / "ds").mkdir()
            fixture(t / "ck")
            dspark_fixture(t / "ds", edit)
            ck = C.Checkpoint(t / "ck")
            P.adopt(ck)
            return Q.Drafter(t / "ds", ck, LAYERS)

    def test_tensors_and_keys(self):
        d = self.drafter()
        T = d.tensors
        self.assertEqual([f"dflash.fc.{j}.weight" for j in range(5)], [n for n in T if n.startswith("dflash.fc.")])
        self.assertEqual((T["dflash.selector.pred"].type_name, T["dflash.selector.pred"].ne), ("BF16", [RANK, VOCAB]))
        self.assertEqual(T["dflash.selector.succ"].src, "markov_head.markov_w2.weight")
        self.assertNotIn("dflash.selector.hidden.weight", T)              # DSpark's bias needs no hidden projection
        self.assertFalse(any("conf" in n for n in T))                     # the confidence head is left out
        self.assertFalse(any("conv" in n for n in T))
        kv = d.kv("minicpm5_moe")
        A = "minicpm5_moe.dflash."
        self.assertEqual((kv[A + "block_size"], kv[A + "mask_token_id"], kv[A + "target_layers"]), (7, 5, [0, 1, 2, 1, 2]))
        self.assertEqual((kv[A + "conv_kernel"], kv[A + "selector_rank"], kv[A + "selector_top_k"]), (0, RANK, 64))
        self.assertEqual((kv[A + "sliding_window"], kv[A + "sample_from_anchor"]), (524288, True))   # the whole context
        self.assertNotIn(A + "full_attention_layers", kv)

    def test_refusals(self):
        with self.assertRaisesRegex(S.ConvertError, "vanilla-Markov"):
            self.drafter(lambda c: c.update(markov_head_type="rnn"))
        with self.assertRaisesRegex(S.ConvertError, "reduced draft vocabulary"):
            self.drafter(lambda c: c.update(draft_vocab_size=64))


if __name__ == "__main__":
    unittest.main()
