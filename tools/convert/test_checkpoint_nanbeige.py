"""Nanbeige checkpoint mapping at the released shapes, without allocating the weights."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import checkpoint_nanbeige as N  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402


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


def llama_permute(w, n_head):
    """convert_hf_to_gguf's LlamaModel.permute: each head's two rotary halves interleaved."""
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def die(msg):
    raise SystemExit(msg)


class GraftTest(unittest.TestCase):
    """--graft-gguf: Nanbeige's GGUF blocks as stored, q and k rows back in checkpoint order, the BF16 embedding and the
    block drafter kept."""
    COLS, VOCAB = 256, 10
    # pack name -> (GGUF type, rows, bytes per row); the base pack holds Q8_0 / F32 / BF16 at the same shapes
    GGUF = {"token_embd.weight": ("Q6_K", VOCAB, 210), "blk.0.attn_q.weight": ("Q4_K", 6144, 144),
            "blk.0.attn_k.weight": ("Q6_K", 1024, 210), "blk.0.post_attention_norm.weight": ("F32", 1, 4 * COLS),
            "output.weight": ("Q5_K", VOCAB, 176)}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self.rng = np.random.default_rng(3)

    def tearDown(self):
        self.tmp.cleanup()

    def base(self):
        parts, tens = [], {}
        for n, (gt, rows, _) in self.GGUF.items():
            kind = "BF16" if n == "token_embd.weight" else "F32" if gt == "F32" else "Q8_0"
            nb = {"BF16": 2 * self.COLS, "F32": 4 * self.COLS, "Q8_0": self.COLS // 32 * 34}[kind] * rows
            parts.append(self.rng.integers(0, 256, nb, dtype=np.uint8).tobytes())
            shape = [self.COLS] if gt == "F32" else [self.COLS, rows]
            tens[n] = {"type": kind, "type_id": {"BF16": 30, "F32": 0, "Q8_0": 8}[kind], "shape": shape, "bytes": nb}
        drafter = self.rng.integers(0, 256, 4 * self.COLS // 32 * 34, dtype=np.uint8).tobytes()   # not in the GGUF
        parts.append(drafter)
        tens["dflash.fc.0.weight"] = {"type": "Q8_0", "type_id": 8, "shape": [self.COLS, 4], "bytes": len(drafter)}
        w = ModelWriter(str(self.t / "base.basalt"))
        w.add_bytes("tokenizer/vocab.json", b"{}")
        for n, o in zip(tens, w.add_parts("gguf", parts, 32)):
            tens[n]["offset"] = o
        w.add_bytes("meta", json.dumps({"arch": "nanbeige", "name": "base", "gguf_kv": {"general.name": "base"},
                                        "tensors": tens}).encode())
        w.close()
        return dict(zip(tens, parts))

    def gguf(self, drop=(), extra=False, arch="nanbeige"):
        g = GGUFWriter()
        g.add("general.architecture", arch)
        g.add("nanbeige.num_loops", 2, "u32")
        blobs = {}
        for n, (gt, rows, rb) in self.GGUF.items():
            name = N.gguf_name(n)
            if name in drop:
                continue
            raw = self.rng.integers(0, 256, (rows, rb), dtype=np.uint8)
            blobs[n] = raw
            g.add_raw(name, [self.COLS] if gt == "F32" else [self.COLS, rows], gt, raw.tobytes())
        if extra:
            g.add_raw("blk.0.ffn_up.weight", [self.COLS, 4], "Q4_K", bytes(4 * 144))
        g.write(self.t / "official.gguf")
        return blobs

    def graft(self, out="out.basalt"):
        a = type("A", (), {"base": str(self.t / "base.basalt"), "graft_gguf": str(self.t / "official.gguf"),
                           "out": str(self.t / out), "force": False, "name": None})
        N.graft_gguf(a, die)
        m = ModelFile(str(self.t / out))
        return m, json.loads(m.read("meta"))

    def test_unpermute_inverts_llama_permute(self):
        for heads in (48, 8):
            w = np.arange(heads * 128 * 3).reshape(heads * 128, 3)
            np.testing.assert_array_equal(llama_permute(w, heads)[N.unpermute_rows(heads * 128)], w)

    def test_graft(self):
        base, blobs = self.base(), self.gguf()
        m, meta = self.graft()
        t, g = meta["tensors"], m.read("gguf")
        part = lambda n: g[t[n]["offset"]:t[n]["offset"] + t[n]["bytes"]]
        self.assertEqual(m.read("tokenizer/vocab.json"), b"{}")
        self.assertEqual((t["token_embd.weight"]["type"], part("token_embd.weight")), ("BF16", base["token_embd.weight"]))
        self.assertEqual((t["dflash.fc.0.weight"]["type"], part("dflash.fc.0.weight")), ("Q8_0", base["dflash.fc.0.weight"]))
        self.assertEqual(part("blk.0.post_attention_norm.weight"), blobs["blk.0.post_attention_norm.weight"].tobytes())
        self.assertEqual((t["output.weight"]["type"], t["output.weight"]["type_id"]), ("Q5_K", 13))
        self.assertEqual(part("output.weight"), blobs["output.weight"].tobytes())
        for n, heads in (("blk.0.attn_q.weight", 48), ("blk.0.attn_k.weight", 8)):
            rows = np.frombuffer(part(n), np.uint8).reshape(blobs[n].shape)
            np.testing.assert_array_equal(llama_permute(rows, heads), blobs[n])
        self.assertEqual(t["blk.0.attn_q.weight"]["type"], "Q4_K")
        self.assertEqual(meta["gguf_graft"]["types"], {"BF16": 1, "Q4_K": 1, "Q6_K": 1, "F32": 1, "Q5_K": 1, "Q8_0": 1})

    def test_rejects(self):
        self.base()
        for kw in ({"drop": ("blk.0.attn_k.weight",)}, {"extra": True}, {"arch": "llama"}):
            self.gguf(**kw)
            with self.subTest(**{k: str(v) for k, v in kw.items()}), self.assertRaises(SystemExit):
                self.graft("bad.basalt")
            self.assertFalse((self.t / "bad.basalt").exists())


if __name__ == "__main__":
    unittest.main()
