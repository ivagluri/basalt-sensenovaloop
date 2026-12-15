# basalt-small

A fork of [Basalt](https://github.com/jesdga95/basalt) that adds
[SenseNova-Loop-9B](https://huggingface.co/sensenova/SenseNova-Loop-9B): a dense 9B model whose middle 24 layers run twice
(56 layer passes a token) with two-stream hyper-connections. It is an experiment, not part of Basalt and not supported by
its maintainers. The model's own project, with its code, architecture and evaluations:
[OpenSenseNova/SenseNova-Loop](https://github.com/OpenSenseNova/SenseNova-Loop).

It also adds LiquidAI's LFM3 family: [LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B) with images and video, and
LFM3-1.7B, Omni-2B and Audio-2B (Omni with images and video; neither reads or writes audio). See LFM3-VL-2B below.
And openbmb's [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B), a mixture of experts, with its DSpark
drafter. See MiniCPM5 below.

The fork is a small set of commits on Basalt's `main`. SenseNova runs as a variant of Basalt's `qwen35` adapter, and LFM3
has its own adapter on the same loader, with gated short convolutions, sliding-window attention and sandwich norms added to
the dense stack; MiniCPM5 has its own adapter there too, with a sigmoid router, a dense first layer and DSpark added. The
other models in Basalt are unchanged.

**Status:** built and run on an RTX 5070 Ti (Linux, CUDA 13.4). Quality against BF16 matches the fork's earlier build
(2-chunk KL divergence 0.0032, same top-1 98.24%), and so does speed (about 4,000 tokens/s reading a prompt, 46
decoding without drafting, 71 to 106 with MTP); numbers in the [model guide](docs/models/sensenova-loop.md#measured).
With `--drafter`, the pack carries the official DFlash 2 drafter: 157 tokens/s after a short coding prompt and 225
after a 4,757-token one, against 46 without drafting.

**LFM3-VL-2B** (with LFM3-1.7B, LFM3-Omni-2B and LFM3-Audio-2B as language models on the same engine
model, Omni with images and video too): LiquidAI's small vision-language model, with text, images and video on one card. It
adds gated short convolutions, sliding-window attention and sandwich norms to the dense stack, and an `lfm3_vl` tower to the
vision encoder. Its greedy text and image descriptions match the checkpoint's reference. With 16 conversations at once it
reads the 76-image photo test at 32.1 images/s on an RTX 5070 Ti (llama.cpp: 16.3 on the same card); one stream reads
prompts and decodes at about llama.cpp's speed. Guide:
[docs/models/lfm3-vl.md](docs/models/lfm3-vl.md).

**MiniCPM5-15B-A2.5B**: openbmb's 15B mixture of experts (2.5B used a token), text, on one 16 GB card
with NVFP4 experts (8.8 GiB pack), or with its experts in RAM or on a second card where the card holds less (an 8 GB card
decodes at about 120 tokens/s; the full 524,288-token context runs on one 16 GB card). Its KL divergence against the BF16 checkpoint is 0.034, against llama.cpp's Q8_0 at
0.031 and Q4_K_M at 0.063. On an RTX 5070 Ti it reads a 4K prompt at 14.9K tokens/s and decodes at 296 tokens/s
(llama.cpp Q4_K_M: 9.5K and 263); with openbmb's DSpark drafter 384, 895 and 363 tokens/s on the conversation, JSON and
essay fixtures (llama.cpp with the same drafter: 167, 530 and 146). Guide: [docs/models/minicpm5.md](docs/models/minicpm5.md).

**[Nanbeige 4.3 and 4.2 3B](docs/models/nanbeige.md)** are experimental text targets on one card. The dense stack
runs all 22 layers twice with a shared RMSNorm between passes and separate KV cells per visit. The converter offers
a Q8_0 default, two opt-in NVFP4 variants and `--graft-gguf`, which reads Nanbeige's own quantization-trained Q6_K or
Q4_K_M GGUF blocks into a pack, and `--drafter` for Nanbeige's DFlash 2 block drafter. Use Q6_K for 4.3 based on the
[BF16 comparison](docs/precision/nanbeige.md). GPU validation of 4.2 is pending.

## Quick start

```sh
git clone https://github.com/ivagluri/basalt-small && cd basalt-small
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=sensenova_loop
cmake --build build -j
pip install -r requirements.txt

hf download sensenova/SenseNova-Loop-9B --revision 3cc220e9c14bd7a74813c1299765e22147b1a3d5 --local-dir models/SenseNova-Loop-9B
hf download sensenova/SenseNova-Loop-9B-DFlash2 --local-dir models/SenseNova-Loop-9B-DFlash2
python3 tools/convert/convert.py --checkpoint models/SenseNova-Loop-9B --drafter models/SenseNova-Loop-9B-DFlash2 --head q8 \
    --name "SenseNova-Loop-9B Q8_0 DFlash2" --out models/SenseNova-Loop-9B-Q8_0-DFlash2.basalt
bin/basalt serve models/SenseNova-Loop-9B-Q8_0-DFlash2.basalt
```

`-DBASALT_MODELS=sensenova_loop` compiles the `qwen35` adapter it runs on, without registering `qwen35` packs (add
`qwen35` to the list for those). The model guide, with the architecture and
the measurements: [docs/models/sensenova-loop.md](docs/models/sensenova-loop.md).

## Limits

- One GPU: the loop runs some layers twice, so Basalt's two-card modes are refused.
- Images and video use the 27B's vision path and are not checked against the reference.
- DFlash 2 after a long prompt is 6.6% slower than on the earlier upstream base (the drafter's drafts are kept less
  often); see [Open](docs/models/sensenova-loop.md#open).

## What the fork changes in Basalt

Model code in `src/models/sensenova_loop`, `serve/models/sensenova_loop.py` and
`tools/convert/checkpoint_sensenova_loop.py`. In shared code, each change is meant to be inert for the models Basalt ships:

- `src/dense`: a layer plan (layer visits over stored layers, each visit with its own KV and recurrent state) and
  two-stream hyper-connections around each sublayer (`src/kernels/cuda/mhc2.cu`); both are refused with experts or a
  second card.
- `src/models/qwen35`: a `Variant` hook (architecture name, pre-tokenizer, MTP window, one card, metadata check and layer
  plan), and keys read under the pack's own architecture name.
- The GDN window kernel at width 4096 (32 value heads); the tokenizer's `qwen2` split, in the engine and in
  `tools/tokenizer.py`.
- `src/dense` and the qwen35 adapter's drafter loader: a block drafter may read the target's final normed rows as a
  last feature and give each layer its own window (a full-attention layer's is the context's length); its keys are read
  under the pack's own architecture name. The converter's `Drafter` counts target layers as layer visits. A pack that
  sets neither keeps the old paths (not yet measured on a 27B pack).
- `src/dense/session.cpp`: with MTP drafting, a prompt of one token no longer writes the drafter's KV one cell before
  the cache (a Basalt bug; this model always drafts with MTP, so it meets it on any one-token completion).
- The converter: `--head q8`, F32 tensors kept as F32, and shards found through `model.safetensors.index.json`.
- For MiniCPM5 (`src/models/minicpm5_moe`, `serve/models/minicpm5.py`, `tools/convert/checkpoint_minicpm5.py`):
  `attn_qk_prepare` without q/k norms; in `src/dense` a sigmoid router with a correction bias (the shared
  `router_select`), a shared expert added ungated, dense layers before the first expert layer, a prompt chunk's expert
  tile within `moe::group`'s 32,768 pairs (top-16), and a block drafter that drafts from its anchor row with a Markov
  head as its selector (DSpark); the tokenizer's `glm4` split after digit runs (`pretok_glm4_digits`); a tool grammar for
  calls with nothing around them. Each is off for the models above.
- MiniCPM5's experts off the card (`include/basalt/dense/tier.hpp`, `src/dense/tier.cpp`, `src/kernels/cuda/dense_ops_tier.cuh`):
  a routed layer of the dense stack may take its experts from `core::ExpertTier` (Gemma 4's doorbell hand-off for decode
  windows, the CPU pool and a second card computing the rest; prompts stage them on the card), opted into by
  `qwen35::Variant::tier`; with the experts not all on the card the decode windows drop their Q8 planes of the dense
  matrices for expert room (`Options::expert_planes`). Without a tier nothing changes: 14 packs' greedy ids are the
  same as before it (Qwen3.8-27B, LFM3 x4, SenseNova x2, MiniCPM5 x2 on this stack; Qwen4-35B, Flash-Next, Hy4-Flash,
  Inkling 2 Mini and Gemma 4 26B-A4B, whose engines do not link it). Qwen3.6-35B-A3B, which the earlier build could not
  start on a 16 GB card, now starts there with its experts in the tier (`--spec 0`). Also identical: ERNIE 5.5 Flash
  (peer, experts in RAM and on the SSD, tiers pinned) and DeepSeek V4.1 Flash UD-IQ1_M (peer, RAM and SSD); GLM-5.3-Flash,
  which has no published pack, on its tiny test pack (`tools/convert/glm5next_tiny_pack.py`).

## Keeping up with Basalt

The fork is Basalt's release plus its own commits. At an upstream point release it takes (not necessarily every one),
the fork's commits are rebased onto the release tag as a new branch, and `main` moves forward to it with a merge that
keeps the rebased tree (`git merge -s ours` of the old `main`), so nothing is force-pushed. Before a sync reaches
production: the build and the full test suite, the smoke test of every pack against the previous build, the fork
models' greedy references and KLD gate, and the serving check of the production configuration against the current
production image. Upstream commits are not cherry-picked, and upstream is not merged in between releases.

## Licences and credits

Basalt is MIT. SenseNova-Loop-9B is Apache-2.0 (SenseTime / OpenSenseNova). The implementation follows the checkpoint's
own remote code. MiniCPM5-15B-A2.5B and its DSpark drafter are Apache-2.0 (openbmb); the port follows transformers'
`minicpm5_moe` and llama.cpp's DSpark (MIT).
