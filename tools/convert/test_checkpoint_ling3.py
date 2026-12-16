"""Tests for checkpoint_ling3.py on a tiny synthetic BF16 Ling 3.0 checkpoint: four layers (KDA at 0-2, MLA at 3; layer 0
a dense FFN, layers 1-3 routed experts in groups with a shared expert) with narrow matrices and tokenizer files. The plan
and the metadata read headers and config files only; one end-to-end conversion writes a pack whose tensors, the split
kv_b and the experts are read back.

    python3 tools/convert/test_checkpoint_ling3.py"""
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
import checkpoint_ling3 as P  # noqa: E402
import checkpoint_qwen35moe as M  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import write_safetensors  # noqa: E402

H, FF, EFF, VOCAB, NHEAD, HD, E, K, LAYERS = 128, 256, 64, 128, 2, 64, 8, 2, 4
QR, KVR, NOPE, ROPE, VD = 64, 64, 32, 32, 32
CONFIG = {
    "architectures": ["BailingMoeV3ForCausalLM"], "model_type": "bailing_hybrid", "num_hidden_layers": LAYERS,
    "hidden_size": H, "intermediate_size": FF, "moe_intermediate_size": EFF, "moe_shared_expert_intermediate_size": EFF,
    "num_attention_heads": NHEAD, "num_key_value_heads": NHEAD, "head_dim": HD, "rms_norm_eps": 1e-6, "rope_theta": 6000000,
    "rope_scaling": None, "rope_interleave": True, "rotary_dim": ROPE, "partial_rotary_factor": 0.5,
    "max_position_embeddings": 131072, "vocab_size": VOCAB, "tie_word_embeddings": False, "num_experts": E,
    "num_shared_experts": 1, "num_experts_per_tok": K, "n_group": 4, "topk_group": 2, "first_k_dense_replace": 1,
    "routed_scaling_factor": 2.5, "score_function": "sigmoid", "scoring_func": "sigmoid", "topk_method": "noaux_tc",
    "router_dtype": "fp32", "norm_topk_prob": True, "moe_router_enable_expert_bias": True, "hidden_act": "silu",
    "layer_group_size": 4, "q_lora_rank": QR, "kv_lora_rank": KVR, "qk_nope_head_dim": NOPE, "qk_rope_head_dim": ROPE,
    "qk_head_dim": NOPE + ROPE, "v_head_dim": VD, "gated_attention_proj_granularity_type": "head_wise",
    "kda_lower_bound": -5, "kda_safe_gate": True, "short_conv_kernel_size": 4, "no_kda_lora": True,
    "num_kv_heads_for_linear_attn": 0, "num_nextn_predict_layers": 0, "use_qkv_bias": False, "use_bias": False,
    "use_mla_nope": False, "group_norm_size": 1, "use_nGPT": False, "value_norm": False, "up_proj_norm": False,
    "scale_router_input": False, "linear_silu": True, "expert_swiglu_limit_list": None,
    "share_expert_swiglu_limit_list": None, "use_qk_norm": True, "eos_token_id": 13, "pad_token_id": 12,
}
TOKENS = list("abcdefghijkl") + ["<|endoftext|>", "<|role_end|>", "<think>", "</think>"]


def bf(*shape, seed=None):
    n = int(np.prod(shape))
    if seed is None:
        return ("BF16", list(shape), bytes(2 * n))
    x = (np.arange(n, dtype=np.float32) * 0.013 + seed) % 1.7 - 0.85     # bf16-representable after the cut below
    u = (np.ascontiguousarray(x).view(np.uint32) >> 16).astype("<u2")
    return ("BF16", list(shape), u.tobytes())


def bf_values(t):
    u = np.frombuffer(t[2], dtype="<u2").astype(np.uint32) << 16
    return u.view(np.float32).reshape(t[1])


def fixture(d: Path, edit=None, drop=()):
    cfg = json.loads(json.dumps(CONFIG))
    if edit:
        edit(cfg)
    t = {"model.word_embeddings.weight": bf(VOCAB, H)}
    C_ = NHEAD * HD
    for l in range(LAYERS):
        p = f"model.layers.{l}."
        a = p + "attention."
        t.update({p + "input_layernorm.weight": bf(H), p + "post_attention_layernorm.weight": bf(H)})
        if (l + 1) % 4:   # KDA
            t.update({a + "q_proj.weight": bf(C_, H), a + "k_proj.weight": bf(C_, H), a + "v_proj.weight": bf(C_, H),
                      a + "q_conv1d.weight": bf(C_, 1, 4), a + "k_conv1d.weight": bf(C_, 1, 4),
                      a + "v_conv1d.weight": bf(C_, 1, 4, seed=0.21), a + "f_proj.weight": bf(C_, H), a + "g_proj.weight": bf(C_, H),
                      a + "b_proj.weight": bf(NHEAD, H), a + "A_log": ("F32", [NHEAD], np.log(np.arange(1, NHEAD + 1, dtype="<f4")).astype("<f4").tobytes()),
                      a + "dt_bias": ("F32", [C_], bytes(4 * C_)), a + "o_norm.weight": bf(HD), a + "o_proj.weight": bf(H, C_)})
        else:             # MLA
            t.update({a + "q_a_proj.weight": bf(QR, H), a + "q_a_layernorm.weight": bf(QR),
                      a + "q_b_proj.weight": bf(NHEAD * (NOPE + ROPE), QR), a + "kv_a_proj_with_mqa.weight": bf(KVR + ROPE, H),
                      a + "kv_a_layernorm.weight": bf(KVR), a + "kv_b_proj.weight": bf(NHEAD * (NOPE + VD), KVR, seed=0.37),
                      a + "g_proj.weight": bf(NHEAD, H), a + "dense.weight": bf(H, NHEAD * VD)})
        if l == 0:
            t.update({p + "mlp.gate_proj.weight": bf(FF, H), p + "mlp.up_proj.weight": bf(FF, H),
                      p + "mlp.down_proj.weight": bf(H, FF)})
            continue
        t.update({p + "mlp.gate.weight": bf(E, H), p + "mlp.gate.expert_bias": ("F32", [E], bytes(4 * E)),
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
    (d / "generation_config.json").write_text(json.dumps({"temperature": 1.0, "top_p": 0.95, "top_k": 20}))
    (d / "README.md").write_text("---\nlicense: mit\n---\n")
    vocab = {s: i for i, s in enumerate(TOKENS[:12])}
    (d / "tokenizer.json").write_text(json.dumps({
        "normalizer": {"type": "NFC"},
        "model": {"type": "BPE", "vocab": vocab, "merges": [["a", "b"], ["c", "d"]], "ignore_merges": False},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": P.HF_SPLITS[0]}, "behavior": "Isolated"}, {"type": "ByteLevel"}]},
        "added_tokens": [{"id": 12 + i, "content": s, "special": True} for i, s in enumerate(TOKENS[12:])]}))
    (d / "tokenizer_config.json").write_text(json.dumps(
        {"eos_token": "<|role_end|>", "pad_token": "<|endoftext|>", "add_bos_token": False}))
    (d / "chat_template.jinja").write_text("{{ messages }}")
    return t


def ubtree_fixture(d: Path, arch="Ling3UBTreeModel", rank=32, width=16):
    """A one-layer UBTree drafter for the fixture: token MLPs that pick `width` embedding columns each."""
    cfg = {"architectures": [arch], "hidden_size": H, "vocab_size": VOCAB, "num_hidden_layers": 1,
           "layer_types": ["full_attention"], "max_position_embeddings": 131072, "num_attention_heads": 2,
           "num_key_value_heads": 2, "head_dim": 64, "intermediate_size": FF, "rms_norm_eps": 1e-6,
           "rope_parameters": {"rope_theta": 6000000}, "num_target_layers": LAYERS,
           "dflash_config": {"target_layer_ids": [1, 3], "block_size": 16, "mask_token_id": 12},
           "ubtree_config": {"token_factorizer": "target_embedding_mlp", "hidden_projection_type": "shared",
                             "rank": rank, "candidate_k": 64}}
    (d / "config.json").write_text(json.dumps(cfg))
    t = {"fc.weight": bf(H, 2 * H), "hidden_norm.weight": bf(H), "norm.weight": bf(H),
         "ubtree_selector.hidden_projection.weight": bf(rank, H)}
    for k, shape in (("input_layernorm.weight", (H,)), ("post_attention_layernorm.weight", (H,)),
                     ("self_attn.q_proj.weight", (128, H)), ("self_attn.k_proj.weight", (128, H)),
                     ("self_attn.v_proj.weight", (128, H)), ("self_attn.o_proj.weight", (H, 128)),
                     ("self_attn.q_norm.weight", (64,)), ("self_attn.k_norm.weight", (64,)),
                     ("mlp.gate_proj.weight", (FF, H)), ("mlp.up_proj.weight", (FF, H)), ("mlp.down_proj.weight", (H, FF))):
        t["layers.0." + k] = bf(*shape)
    for role in ("predecessor", "successor"):
        t[f"ubtree_selector.tied_token_factorizer.{role}_mlp.input_projection.weight"] = bf(width, H, seed=0.1)
        t[f"ubtree_selector.tied_token_factorizer.{role}_mlp.output_projection.weight"] = bf(rank, width, seed=0.2)
    for name in ("unary", "correction"):
        t[f"ubtree_selector.depth_conditioner.{name}_log_scale"] = bf(15)
    write_safetensors(d / "model.safetensors", t)


class DrafterTest(unittest.TestCase):
    def test_ubtree(self):
        import checkpoint_qwen35 as Q
        with tempfile.TemporaryDirectory() as tmp:
            target, draft = Path(tmp) / "target", Path(tmp) / "draft"
            target.mkdir()
            draft.mkdir()
            fixture(target)
            ck = C.Checkpoint(target)
            plan = P.Ling3Plan(ck)
            ubtree_fixture(draft)
            d = Q.Drafter(draft, ck, plan.layer_visits(), plan.EMBED, plan.UBTREE)
            kv = d.kv(P.ARCH)
            self.assertEqual(kv["ling3.dflash.target_layers"], [1, 3])
            self.assertEqual(kv["ling3.dflash.selector_rank"], 32)
            self.assertEqual(kv["ling3.dflash.sliding_window"], 131072)
            self.assertEqual(kv["ling3.dflash.attention.head_count_kv"], 2)
            self.assertEqual(d.tensors["dflash.selector.pred"].ne, [32, VOCAB])   # from the target's word embeddings
            self.assertEqual(len(d.float_bytes("dflash.selector.succ")), VOCAB * 32 * 2)
            self.assertIn("dflash.selector.unary_scale", d.tensors)
            self.assertEqual(d.tensors["dflash.fc.1.weight"].ne, [H, H])
            ubtree_fixture(draft, arch="Qwen3UBTreeModel")   # another model's drafter
            with self.assertRaisesRegex(S.ConvertError, "this model's is Ling3UBTreeModel"):
                Q.Drafter(draft, ck, plan.layer_visits(), plan.EMBED, plan.UBTREE)


class PlanTest(unittest.TestCase):
    def plan(self, head=None, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            fixture(d, **kw)
            plan = P.Ling3Plan(C.Checkpoint(d), head)
            return plan, plan.make_kv("Ling test")

    def test_schedule(self):
        self.assertEqual(P.mla_layers({"layer_group_size": 4, "num_hidden_layers": 24}),
                         [(l + 1) % 4 == 0 for l in range(24)])
        self.assertEqual([l for l, m in enumerate(P.mla_layers({"layer_group_size": 4, "num_hidden_layers": 24})) if m],
                         [3, 7, 11, 15, 19, 23])

    def test_plan(self):
        plan, _ = self.plan()
        t = plan.tensors
        self.assertEqual(plan.ARCH, "ling3")
        for l in (0, 1, 2):   # KDA
            self.assertEqual(t[f"blk.{l}.attn_q.weight"].ne, [H, NHEAD * HD])
            self.assertEqual((t[f"blk.{l}.ssm_conv1d_k.weight"].type_name, t[f"blk.{l}.ssm_conv1d_k.weight"].ne),
                             ("F32", [NHEAD * HD, 4]))
            self.assertEqual(t[f"blk.{l}.ssm_conv1d_k.weight"].how, "taps")
            self.assertEqual((t[f"blk.{l}.ssm_a"].how, t[f"blk.{l}.ssm_beta.weight"].type_name), ("negexp", "BF16"))
            self.assertEqual(t[f"blk.{l}.ssm_g.weight"].src, f"model.layers.{l}.kda.g_proj.weight")
            self.assertNotIn(f"blk.{l}.attn_gate.weight", t)
        self.assertEqual(t["blk.3.attn_gate.weight"].src, "model.layers.3.mla.g_proj.weight")
        self.assertEqual((t["blk.3.attn_gate.weight"].type_name, t["blk.3.attn_gate.weight"].ne), ("BF16", [H, NHEAD]))
        self.assertEqual(t["blk.3.attn_k_b.weight"].ne, [NOPE, KVR * NHEAD])
        self.assertEqual(t["blk.3.attn_v_b.weight"].ne, [KVR, VD * NHEAD])
        self.assertEqual(t["blk.3.attn_kv_a_mqa.weight"].ne, [H, KVR + ROPE])
        self.assertNotIn("blk.3.ssm_a", t)
        self.assertIn("blk.0.ffn_gate.weight", t)
        self.assertNotIn("blk.0.ffn_gate_inp.weight", t)
        for l in (1, 2, 3):
            self.assertEqual(t[f"blk.{l}.ffn_gate_inp.weight"].type_name, "BF16")
            self.assertEqual((t[f"blk.{l}.exp_probs_b.bias"].type_name, t[f"blk.{l}.exp_probs_b.bias"].ne), ("F32", [E]))
            self.assertNotIn(f"blk.{l}.ffn_gate.weight", t)
        self.assertEqual(t["blk.0.attn_norm.weight"].how, "id")   # plain RMS norms
        self.assertEqual((t["output.weight"].type_name, t["token_embd.weight"].type_name), ("Q8_0", "BF16"))
        self.assertEqual(sorted(plan.experts), [1, 2, 3])

    def test_kv_b_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = fixture(Path(tmp))["model.layers.3.attention.kv_b_proj.weight"]
            plan = P.Ling3Plan(C.Checkpoint(Path(tmp)))
            x = bf_values(src).reshape(NHEAD, NOPE + VD, KVR)
            kb, vb = plan._kv_b_part("blk.3.attn_k_b.weight"), plan._kv_b_part("blk.3.attn_v_b.weight")
            for h in range(NHEAD):
                np.testing.assert_array_equal(kb[h * KVR:(h + 1) * KVR], x[h, :NOPE].T)
                np.testing.assert_array_equal(vb[h * VD:(h + 1) * VD], x[h, NOPE:])

    def test_head_nvfp4(self):
        plan, _ = self.plan("nvfp4")
        self.assertEqual(plan.tensors["output.weight"].form, "FP4Q")
        with self.assertRaises(S.ConvertError):
            self.plan("fp8")

    def test_keys(self):
        _, kv = self.plan()
        A = "ling3."
        self.assertEqual(kv["general.architecture"], "ling3")
        self.assertEqual((kv[A + "block_count"], kv[A + "embedding_length"], kv[A + "feed_forward_length"]), (LAYERS, H, FF))
        self.assertEqual(kv[A + "attention.head_count_kv"], [0, 0, 0, 1])
        self.assertEqual((kv[A + "attention.q_lora_rank"], kv[A + "attention.kv_lora_rank"]), (QR, KVR))
        self.assertEqual((kv[A + "attention.key_length"], kv[A + "attention.key_length_mla"],
                          kv[A + "attention.value_length_mla"]), (KVR + ROPE, NOPE + ROPE, VD))
        self.assertEqual((kv[A + "rope.dimension_count"], kv[A + "rope.freq_base"]), (ROPE, 6e6))
        self.assertEqual((kv[A + "kda.head_dim"], kv[A + "kda.gate_lower_bound"], kv[A + "ssm.conv_kernel"]), (HD, -5.0, 4))
        self.assertEqual((kv[A + "expert_count"], kv[A + "expert_used_count"], kv[A + "expert_group_count"],
                          kv[A + "expert_group_used_count"]), (E, K, 4, 2))
        self.assertEqual((kv[A + "expert_feed_forward_length"], kv[A + "expert_shared_count"],
                          kv[A + "leading_dense_block_count"]), (EFF, 1, 1))
        self.assertAlmostEqual(kv[A + "expert_weights_scale"], 2.5, places=6)
        self.assertEqual(kv["tokenizer.ggml.pre"], "bailingmoe2")
        self.assertEqual(kv["general.license"], "mit")

    def test_refusals(self):
        for edit, what in ((lambda c: c.update(rope_scaling={"type": "yarn", "factor": 4.0}), "rope_scaling"),
                           (lambda c: c.update(tie_word_embeddings=True), "tie_word_embeddings"),
                           (lambda c: c.update(num_nextn_predict_layers=1), "nextn"),
                           (lambda c: c.update(expert_swiglu_limit_list=[7.0] * LAYERS), "swiglu"),
                           (lambda c: c.update(gated_attention_proj_granularity_type="element_wise"), "granularity"),
                           (lambda c: c.update(n_group=3), "groups"),
                           (lambda c: c.update(no_kda_lora=False), "no_kda_lora")):
            with self.assertRaisesRegex(S.ConvertError, what):
                self.plan(edit=edit)
        with self.assertRaisesRegex(S.ConvertError, "experts.1.up_proj"):
            self.plan(drop=("model.layers.2.mlp.experts.1.up_proj.weight",))
        with self.assertRaisesRegex(S.ConvertError, "missing"):
            self.plan(drop=("model.layers.1.mlp.gate.expert_bias",))
        with self.assertRaisesRegex(S.ConvertError, "kv_b_proj"):
            self.plan(drop=("model.layers.3.attention.kv_b_proj.weight",))


class PackTest(unittest.TestCase):
    """One conversion end to end: the pack's tensors and expert sections read back."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        (t / "ck").mkdir()
        cls.src = fixture(t / "ck")
        cls.out = t / "x.basalt"
        r = subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(t / "ck"), "--out", str(cls.out),
                            "--name", "Ling test", "--workers", "2"], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stdout + r.stderr)
        cls.mf = ModelFile(str(cls.out))
        cls.meta = json.loads(cls.mf.read("meta"))
        cls.ck = t / "ck"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def tensor(self, name):
        T = self.meta["tensors"][name]
        off, _ = self.mf.section("gguf")
        with open(self.out, "rb") as f:
            f.seek(off + T["offset"])
            return T, np.frombuffer(f.read(T["bytes"]), dtype=np.uint8)

    def test_sections(self):
        names = self.mf.names()
        for s in ("gguf", "experts", "experts.layout", "meta", "tokenizer/vocab.json"):
            self.assertIn(s, names)
        self.assertEqual(self.meta["arch"], "ling3")
        ex = self.meta["experts"]
        self.assertEqual((ex["count"], ex["used"], ex["ff"], ex["layers"], ex["first_layer"]), (E, K, EFF, 3, 1))
        self.assertEqual(self.mf.section("experts")[1], 3 * E * ex["blob_bytes"])
        layout = self.mf.read("experts.layout").decode()
        self.assertEqual([int(r.split()[0]) for r in layout.splitlines() if r and r[0].isdigit()], [1, 2, 3])

    def test_kv_b_in_pack(self):
        x = bf_values(self.src["model.layers.3.attention.kv_b_proj.weight"]).reshape(NHEAD, NOPE + VD, KVR)
        T, raw = self.tensor("blk.3.attn_k_b.weight")
        self.assertEqual((T["type"], T["shape"]), ("Q8_0", [NOPE, KVR * NHEAD]))
        kb = S.q8_0_values(raw).reshape(NHEAD, KVR, NOPE)
        T, raw = self.tensor("blk.3.attn_v_b.weight")
        vb = S.q8_0_values(raw).reshape(NHEAD, VD, KVR)
        for h in range(NHEAD):
            np.testing.assert_allclose(kb[h], x[h, :NOPE].T, atol=np.abs(x).max() / 100)
            np.testing.assert_allclose(vb[h], x[h, NOPE:], atol=np.abs(x).max() / 100)

    def test_conv_taps(self):
        T, raw = self.tensor("blk.1.ssm_conv1d_v.weight")
        want = bf_values(self.src["model.layers.1.attention.v_conv1d.weight"])[:, 0, :].T
        np.testing.assert_array_equal(raw.view("<f4").reshape(4, NHEAD * HD), want)

    def test_ssm_a(self):
        T, raw = self.tensor("blk.1.ssm_a")
        np.testing.assert_allclose(raw.view("<f4"), -np.arange(1, NHEAD + 1, dtype=np.float32), rtol=1e-6)

    def test_expert_blobs(self):
        """Layer 2's expert 3 is the blob qwen35moe's expert job makes of the same matrices."""
        ck = C.Checkpoint(self.ck)
        mats = [tuple(map(lambda v: v, (str(ck.t[f"model.layers.2.mlp.experts.3.{k}.weight"][0]),
                                         ck.t[f"model.layers.2.mlp.experts.3.{k}.weight"][1])))
                for k in ("gate_proj", "up_proj", "down_proj")]
        blob = self.meta["experts"]["blob_bytes"]
        raw = sum(r * S.nvfp4_row_bytes(c) for r, c in ((EFF, H), (EFF, H), (H, EFF))) + S.NVFP4_TAIL
        want = M._expert_job(([(3, tuple(mats))], EFF, H, blob - raw))
        off, _ = self.mf.section("experts")
        with open(self.out, "rb") as f:
            f.seek(off + (1 * E + 3) * blob)
            got = f.read(blob)
        self.assertEqual(got, want)


if __name__ == "__main__":
    unittest.main()
