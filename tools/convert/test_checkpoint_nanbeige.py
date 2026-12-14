"""Nanbeige checkpoint mapping at the released shapes, without allocating the weights."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkpoint_nanbeige as N  # noqa: E402


class NanbeigeTest(unittest.TestCase):
    def setUp(self):
        ck = self.ck = object.__new__(N.C.Checkpoint)
        ck.dir = Path(__file__).parent
        ck.config = ck.text = dict(model_type="nanbeige", num_hidden_layers=22, num_loops=2, hidden_size=3072,
                                   intermediate_size=10752, num_attention_heads=48, num_key_value_heads=8,
                                   head_dim=128, vocab_size=166144, hidden_act="silu", rms_norm_eps=1e-5,
                                   skip_loop_final_norm=False, tie_word_embeddings=False, attention_bias=False,
                                   max_position_embeddings=524288, rope_theta=120000000)
        shapes = {"model.embed_tokens.weight": [166144, 3072], "model.norm.weight": [3072],
                  "lm_head.weight": [166144, 3072]}
        for i in range(22):
            for key, shape in N.NanbeigePlan.SHAPES.items():
                shapes[f"model.layers.{i}.{key}"] = list(shape)
        ck.t = {k: (None, 0, "BF16", v, 0) for k, v in shapes.items()}
        ck.order = list(ck.t)

    def test_control(self):
        p = N.NanbeigePlan(self.ck)
        self.assertEqual((len(p.tensors), p.layer_visits()), (201, 44))
        self.assertEqual(p.tensors["blk.21.attn_q.weight"].ne, [3072, 6144])
        self.assertEqual(p.tensors["blk.0.attn_norm.weight"].how, "id")
        self.assertEqual(p.tensors["output_norm.weight"].how, "id")
        self.assertEqual(p.tensors["output.weight"].type_name, "Q8_0")
        self.assertEqual(p.tensors["token_embd.weight"].type_name, "BF16")
        self.assertFalse(p.amax)

    def test_candidates(self):
        with patch.object(N.Q, "_bf16_amax", return_value=1.0):
            for opt, count in (("nvfp4", 154), ("mlp_nvfp4", 66)):
                p = N.NanbeigePlan(self.ck, **{opt: True})
                self.assertEqual(len(p.amax), count)
                self.assertEqual("blk.0.attn_q.weight" in p.amax, opt == "nvfp4")
                self.assertIn("blk.21.ffn_down.weight", p.amax)
                self.assertNotIn("output.weight", p.amax)

    def test_versions(self):
        with patch.object(N.C, "sentencepiece_kv", return_value={}):
            for ctx, theta in ((262144, 70000000), (524288, 120000000)):
                self.ck.text.update(max_position_embeddings=ctx, rope_theta=theta)
                kv = N.NanbeigePlan(self.ck).make_kv("test")
                self.assertEqual(kv["nanbeige.context_length"], ctx)
                self.assertEqual(kv["nanbeige.rope.freq_base"], theta)
                self.assertEqual(kv["nanbeige.block_count"], 22)
                self.assertEqual(kv["nanbeige.loop_count"], 2)

    def test_invalid(self):
        for key, value in (("num_loops", 1), ("skip_loop_final_norm", True), ("loop_loss_weights", [1, 2]),
                           ("num_hidden_layers", 44), ("rope_theta", 70000000)):
            with patch.dict(self.ck.text, {key: value}), self.assertRaises(N.S.ConvertError):
                N.NanbeigePlan(self.ck)
        del self.ck.t["model.layers.21.self_attn.q_proj.weight"]
        with self.assertRaises(N.S.ConvertError):
            N.NanbeigePlan(self.ck)


if __name__ == "__main__":
    unittest.main()
