# basalt-small

A fork of [Basalt](https://github.com/jesdga95/basalt) that adds five model families Basalt doesn't run. It is an
experiment, not part of Basalt and not supported by its maintainers. Basalt's own models are unchanged.

| Model | What it is | Pack we use | Decode on an RTX 5070 Ti | Guide |
| --- | --- | --- | --- | --- |
| [SenseNova-Loop-9B](#sensenova-loop-9b) | dense 9B, middle 24 layers run twice, images and video | Q8_0 + DFlash 2, 12.0 GiB | 157 to 225 tok/s | [guide](docs/models/sensenova-loop.md) |
| [LFM3 family](#lfm3-family) | LiquidAI's 2B models: VL-2B (images, video), 1.7B, Omni-2B, Audio-2B | Q8_0, 2.3 to 2.6 GiB | 335 tok/s | [guide](docs/models/lfm3-vl.md) |
| [MiniCPM5-15B-A2.5B](#minicpm5-15b-a25b) | mixture of experts, 2.5B active, text | NVFP4 experts + DSpark, 9.3 GiB | 363 to 895 tok/s | [guide](docs/models/minicpm5.md) |
| [Nanbeige 4.3 3B](#nanbeige-43) | dense 3B, all 22 layers run twice, text | Nanbeige's Q6_K + DFlash 2, 4.9 GiB | 148 to 600 tok/s | [guide](docs/models/nanbeige.md) |
| [Ling-3.0-tiny](#ling-30-tiny) | mixture of experts over recurrent (KDA) and latent attention layers, text | NVFP4 experts, 4.8 GiB | 342 to 370 tok/s, 530 to 1,226 with its UBTree drafter | [guide](docs/models/ling3.md) |
| [Ling-3.2-air](#ling-32-air) | Tiny's big sibling, 104B (8 of 512 experts), images and video | NVFP4 experts, 67.6 GiB, both cards + RAM | 44 to 65 tok/s | [guide](docs/models/ling3.md#ling-32-air) |

Decode ranges are the chat-to-structured-output spread with each model's drafter (`basalt-bench`, 300 W). Everything
was built and run on Linux with CUDA 13.4, on an RTX 5070 Ti and an RTX 5060 Ti.

## Build

```sh
git clone https://github.com/ivagluri/basalt-small && cd basalt-small
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS="sensenova_loop;lfm3;minicpm5_moe;nanbeige"
cmake --build build -j
pip install -r requirements.txt
```

List only the models you want in `BASALT_MODELS`. `sensenova_loop` and `nanbeige` compile the `qwen35` adapter they run
on without registering `qwen35` packs (add `qwen35` for those). Every pack then runs the same way:
`bin/basalt serve PACK.basalt`.

## SenseNova-Loop-9B

```sh
hf download sensenova/SenseNova-Loop-9B --revision 3cc220e9c14bd7a74813c1299765e22147b1a3d5 --local-dir models/SenseNova-Loop-9B
hf download sensenova/SenseNova-Loop-9B-DFlash2 --local-dir models/SenseNova-Loop-9B-DFlash2
python3 tools/convert/convert.py --checkpoint models/SenseNova-Loop-9B --drafter models/SenseNova-Loop-9B-DFlash2 --head q8 \
    --name "SenseNova-Loop-9B Q8_0 DFlash2" --out models/SenseNova-Loop-9B-Q8_0-DFlash2.basalt
bin/basalt serve models/SenseNova-Loop-9B-Q8_0-DFlash2.basalt
```

Leave out `--drafter` for a 10.9 GiB pack that drafts with the checkpoint's own MTP layer instead.

| | Prompt | Decode, no drafting | MTP | DFlash 2 | KLD vs BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | ~4,000 tok/s | 46 tok/s | 71 to 106 | 157 (short prompt), 225 (4,757-token prompt) | 0.0032 (2 chunks) |

KLD is a two-chunk first look (same top-1 98.24%). These match the fork's earlier build. Numbers: [model guide](docs/models/sensenova-loop.md#measured).

### Notes

- What it is: a dense 9B whose middle 24 layers run twice (56 layer passes a token), with two-stream
  hyper-connections. It runs as a variant of Basalt's `qwen35` adapter. The model's own project:
  [OpenSenseNova/SenseNova-Loop](https://github.com/OpenSenseNova/SenseNova-Loop).
- One GPU only: the loop runs some layers twice, so Basalt's two-card modes are refused.
- Images and video use the 27B's vision path. They describe correctly but are not checked token for token against the
  reference.
- Open: DFlash 2 after a long prompt is 6.6% slower than on the earlier upstream base (the drafter's drafts are kept
  less often); see [Open](docs/models/sensenova-loop.md#open).

## LFM3 family

```sh
hf download LiquidAI/LFM3-VL-2B --local-dir models/LFM3-VL-2B
python3 tools/convert/convert.py --checkpoint models/LFM3-VL-2B --name "LFM3-VL-2B" --out models/LFM3-VL-2B-Q8_0.basalt
bin/basalt serve models/LFM3-VL-2B-Q8_0.basalt
```

LFM3-1.7B, LFM3-Omni-2B and LFM3-Audio-2B convert with the same command.

| Pack | Size | KLD vs BF16 | Decode | Photo test, 16 at once |
| --- | ---: | ---: | ---: | ---: |
| LFM3-VL-2B Q8_0 | 2.63 GiB | 0.0024 | 335 tok/s | 32.1 images/s (llama.cpp: 16.3) |

One stream reads prompts and decodes at about llama.cpp's speed. Numbers: [model guide](docs/models/lfm3-vl.md#measurements).

### Notes

- One engine model runs all four. VL-2B and Omni-2B read text, images and video; 1.7B and Audio-2B are text. Neither
  Omni nor Audio reads or writes audio here: Basalt has no audio input or output, so they run as language models.
- It adds gated short convolutions, sliding-window attention and sandwich norms to the dense stack, and an `lfm3_vl`
  tower to the vision encoder. Greedy text and image descriptions match the checkpoint's reference.
- Q8_0 stays the pack: `--mlp-nvfp4` (KLD 0.100) and Liquid's own 4-bit GGUF (0.141) both lose far more.
- No drafting (`--spec 0`).

## MiniCPM5-15B-A2.5B

```sh
hf download openbmb/MiniCPM5-15B-A2.5B --revision 7fb38b9e --local-dir models/MiniCPM5-15B-A2.5B
hf download openbmb/MiniCPM5-15B-A2.5B-DSpark --local-dir models/MiniCPM5-15B-A2.5B-DSpark
python3 tools/convert/convert.py --checkpoint models/MiniCPM5-15B-A2.5B --drafter models/MiniCPM5-15B-A2.5B-DSpark \
    --name "MiniCPM5-15B-A2.5B NVFP4 DSpark" --out models/MiniCPM5-15B-A2.5B-NVFP4-DSpark.basalt
bin/basalt serve models/MiniCPM5-15B-A2.5B-NVFP4-DSpark.basalt
```

Leave out `--drafter` for an 8.8 GiB pack. On Linux the expert rounding takes about 35 minutes.

| | Prompt 4k | Decode conv / struct / prose | KLD vs BF16 |
| --- | ---: | ---: | ---: |
| this pack, no drafter | 14,920 | 296 / 282 / 296 | 0.034 |
| this pack with DSpark | 14,007 | 384 / 895 / 363 | 0.034 |
| llama.cpp Q4_K_M | 9,489 | 263 (tg128) | 0.063 |
| llama.cpp Q4_K_M with DSpark | | 167 / 530 / 146 | |

llama.cpp's Q8_0 scores KLD 0.031. Numbers: [model guide](docs/models/minicpm5.md#measurements).

### Notes

- openbmb's 15B mixture of experts (2.5B used a token), text only. The routed experts are NVFP4; everything else Q8_0.
- It fits one 16 GB card whole. Where the card holds less (an 8 GB card, or the full 524,288-token context), the
  experts' tier keeps the rest in RAM or on a second card: an 8 GB card decodes at about 120 tok/s, and the full context
  runs on one 16 GB card.
- It has its own adapter on the dense stack, which gains a sigmoid router, a dense first layer and the DSpark drafter
  (a block drafter with a Markov head).

## Nanbeige 4.3

```sh
# the BF16 model, Nanbeige's GGUF quants and its drafter
hf download Nanbeige/Nanbeige4.3-3B --local-dir models/Nanbeige4.3-3B
hf download Nanbeige/Nanbeige4.3-3B-GGUF --include "*Q6_K.gguf" --local-dir models/Nanbeige4.3-3B-GGUF
hf download Nanbeige/Nanbeige4.3-3B-Dflash2 --local-dir models/Nanbeige4.3-3B-Dflash2

# 1. a Q8_0 pack with the drafter, from the BF16 model
python3 tools/convert/convert.py --checkpoint models/Nanbeige4.3-3B --drafter models/Nanbeige4.3-3B-Dflash2 \
    --out models/Nanbeige4.3-3B-Q8_0.basalt
# 2. the same pack with Nanbeige's Q6_K weights in place of ours
python3 tools/convert/convert.py --graft-gguf models/Nanbeige4.3-3B-GGUF/Nanbeige4.3-3B-Q6_K.gguf \
    --base models/Nanbeige4.3-3B-Q8_0.basalt --out models/Nanbeige4.3-3B-Q6_K.basalt

bin/basalt serve models/Nanbeige4.3-3B-Q6_K.basalt
```

For the smaller tier, download `*Q4_K_M.gguf` and graft that instead. Step 1's pack also runs on its own (Q8_0).

| Pack | Size | KLD vs BF16 | Decode tok/s: chat / structured, with drafter | Without drafter |
| --- | ---: | ---: | ---: | ---: |
| Q8_0 | 5.5 GiB | 0.011 | | 85 |
| Q6_K (recommended) | 4.9 GiB | 0.014 | 166 / 600 | 87 |
| Q4_K_M | 4.1 GiB | 0.080 | 214 / 690 | 115 |

Sizes include the 0.94 GiB drafter. RTX 5070 Ti at 300 W; KLD is the 20-chunk WikiText-2 screen. Full numbers:
[model guide](docs/models/nanbeige.md) and [precision](docs/precision/nanbeige.md). 4.2 converts the same way
(without GGUF or drafter) but has not run on a GPU.

### Why it's done this way

- **Nanbeige's quants, not ours.** Nanbeige trained its Q6_K and Q4_K_M for their formats (quantization-aware
  distillation and RL) and stored them as GGUF. Rounding the BF16 model to 4 bits ourselves loses far more: NVFP4 scored
  KLD 0.23 and agreed with BF16 on the top token 80% of the time, against Q4_K_M's 0.08 and 88%. Their training only
  fits their own formats, so converting their weights to NVFP4 lands back at 0.17 to 0.19. The `--nvfp4` and
  `--mlp-nvfp4` options remain for comparison.
- **This model is sensitive to rounding.** Even the trained 4-bit tiers sit near 0.08 KLD, likely because every weight
  is read twice per token.
- **Why graft.** `--graft-gguf` copies the GGUF's blocks into our pack byte for byte. llama.cpp stores the q and k rows of
  each attention head in a different order (for its rotary layout), so the graft puts those rows back. Nanbeige folded
  scales into the norm weights, so the norms come from the GGUF too. The token embedding and the drafter stay from the
  Q8_0 pack: Nanbeige did not retrain the embedding, and the engine reads it as BF16.
- **Which kernel runs the K-quants.** The engine runs Q4_K, Q5_K and Q6_K on the same MMQ kernels it uses for Q8_0. The
  alternative, MMVQ, is faster for one token at a time (Q6_K 115 tok/s without the drafter instead of 87) but slower
  once the drafter verifies several tokens at once (Q6_K structured 475 instead of 600). Picking the kernel by window
  size would make a token's result depend on how many tokens share its window, which Basalt avoids, so MMQ runs
  everything.
- **The drafter.** Nanbeige's DFlash 2 drafter reads five of the 44 layer passes (1, 10, 22, 32, 40) and drafts 7
  tokens a block. It needed only converter changes: all its layers attend the whole context and its config leaves
  `is_causal` out. Greedy output with it matches decoding without it, and batched sessions match a session alone.

## Ling-3.0-tiny

```sh
hf download inclusionAI/Ling-3.0-tiny --revision 9a98e35f --local-dir models/Ling-3.0-tiny
hf download inclusionAI/Ling-3.0-tiny-UBTree --revision b66e47ee --local-dir models/Ling-3.0-tiny-UBTree
python3 tools/convert/convert.py --checkpoint models/Ling-3.0-tiny --drafter models/Ling-3.0-tiny-UBTree \
    --name "Ling-3.0-tiny NVFP4 UBTree" --out models/Ling-3.0-tiny-NVFP4-UBTree.basalt
bin/basalt serve models/Ling-3.0-tiny-NVFP4-UBTree.basalt
```

The pack is 5.15 GiB (4.8 without `--drafter`); the conversion takes about 18 minutes on Linux. `--spec 0` turns
drafting off; the server stops drafting by itself deep in a long context and from 8 conversations at once.

| | Prompt 4k | Prompt 16k | Decode conv / struct / prose |
| --- | ---: | ---: | ---: |
| this pack, no drafter | 16,385 | 10,112 | 369 / 342 / 370 |
| with UBTree | | 9,321 | 641 to 759 / 1,226 / 531 to 610 |
| llama.cpp Q8_0 | | | 228 to 239 |

RTX 5070 Ti, 300 W. On the same 6,153-token prompt llama.cpp's Q8_0 reads 7.6k t/s and this pack 14.1k. Against the
BF16 checkpoint the pack scores KLD 0.0192 and 96.0% same top-1 on the quality suite. Up to 64 conversations decode
together (2,485 tok/s at 64). Numbers: [model guide](docs/models/ling3.md#measurements).

### Notes

- inclusionAI's hybrid mixture of experts, text only: 18 of its 24 layers are Kimi delta attention, which keeps a
  small state and no cache, and 6 are latent attention, so a long context costs little memory. The whole 131,072-token
  context fits one 16 GB card.
- The routed experts are NVFP4, everything else Q8_0. It has its own adapter on the dense stack.
- Not done yet: several conversations at once, experts in RAM or on a second card (wired, never run), a drafter, and
  the quality gate. Deep prompts slow down with the square of their length (2.6k t/s at 64k tokens).
- Prompt speed was first half of llama.cpp's. The time was in the latent attention, which read a prompt with the
  one-row decode kernels; it now uses the tensor-core kernel Hy4 already had, and one batched product for all heads.

## Ling-3.2-air

```sh
hf download inclusionAI/Ling-3.2-air --local-dir models/Ling-3.2-air
python3 tools/convert/convert.py --checkpoint models/Ling-3.2-air --name "Ling 3.2 Air" --out models/Ling-3.2-air-NVFP4.basalt
python3 tools/convert/convert.py --requant-dense-q6k models/Ling-3.2-air-NVFP4.basalt --out models/Ling-3.2-air-NVFP4-DQ6K.basalt
python3 tools/convert/convert.py --requant-head-nvfp4 models/Ling-3.2-air-NVFP4-DQ6K.basalt --checkpoint models/Ling-3.2-air \
    --out models/Ling-3.2-air-NVFP4-DQ6K-H4.basalt
bin/basalt serve models/Ling-3.2-air-NVFP4-DQ6K-H4.basalt --gpu 0,1 --gpu-mode peer --vision dynamic
```

The pack is 67.6 GiB; the conversion takes about 6 hours on Linux and the two requants about 10 minutes each (each
writes a full copy, so keep room for two packs). It needs both cards and about 48 GB of free RAM
(the experts that fit on neither card). In a server config: `"gpu": "0,1", "gpu-mode": "peer", "vision": "dynamic"`.

| | Prompt 512 | Prompt 4k | Prompt 16k | Decode conv / struct / prose |
| --- | ---: | ---: | ---: | ---: |
| this pack | 163 | 658-690 | 921 | 44 / 64 / 49-50 |
| llama.cpp Q4_K_M | 162 | 241 | 238 | 27 / 25 / 27 |

RTX 5070 Ti (300 W) + RTX 5060 Ti (180 W) on PCIe 3.0. A short question's first token comes in about 0.3 s. Against the FP8 checkpoint the pack scores KLD 0.0272 and 95.7% same
top-1 on the full quality suite (417 conversations). Numbers: [model guide](docs/models/ling3.md#measurements-ling-32-air).

### Notes

- Prompts of up to 512 tokens run their experts where they live (the main card, the second card, the CPU for those
  in RAM), as decode does: a short question starts in about 0.3 s. A longer chunk copies the RAM experts to the main
  card (about 3.7 s a chunk of up to 4,096 tokens on PCIe 3.0) while the second card computes its own; before this
  every chunk copied every expert off the main card, about 8.7 s. A picture of ~1,600 tokens starts in about 4 s.
- With more than 2 conversations at once give the KV pool room: `--expert-cache 1200` (30 experts a layer on the
  main card) fits 4.
- Its MTP layer is left out of the pack (no drafting yet). The two requants (Q6_K projections, NVFP4 head) save
  0.53 GiB for +0.0005 KLD on the smoke set; the experts are 94% of the pack. A KDA layer's q, k and v stay Q8_0 (the
  engine reads them as one product).
- Video sampling, sizes and timestamps follow the checkpoint's own processor, including its timestamps (group k at
  k / 2 s), which are not the frames' real times.

## Adding a model

Upstream's docs stay as they are; this file is written for a person. A new model's section here follows the others:

1. **Commands first:** download, convert and `basalt serve`, copy-pasteable, with one line per variant (no drafter, a
   smaller tier).
2. **A small results table:** size, KLD against BF16, decode and prompt speed, with the GPU and power limit, linking to
   the full numbers in `docs/models/` and `docs/precision/`.
3. **Then the reasoning** (`### Notes` or `### Why it's done this way`): why this pack, what was tried and lost, limits
   and open issues, in plain sentences.

Add its row to the table at the top too, and a bullet for any shared-code change under "What the fork changes in
Basalt". The detail lives in the model's guide; this file keeps the steps short.

## What the fork changes in Basalt

Each model keeps its own code in three places: the engine model, the server's template and the converter.

| Model | Engine | Server | Converter |
| --- | --- | --- | --- |
| SenseNova-Loop-9B | `src/models/sensenova_loop` | `serve/models/sensenova_loop.py` | `tools/convert/checkpoint_sensenova_loop.py` |
| LFM3 family | `src/models/lfm3` | `serve/models/lfm3.py` | `tools/convert/checkpoint_lfm3.py` |
| MiniCPM5-15B-A2.5B | `src/models/minicpm5_moe` | `serve/models/minicpm5.py` | `tools/convert/checkpoint_minicpm5.py` |
| Nanbeige 4.3 | `src/models/nanbeige` | `serve/models/nanbeige.py` | `tools/convert/checkpoint_nanbeige.py` |
| Ling-3.0-tiny | `src/models/ling3` | `serve/models/ling3.py` | `tools/convert/checkpoint_ling3.py` |

The rest is in code the models share with Basalt's own (mostly the dense stack, `src/dense`). Each change there is
meant to be inert for the models Basalt ships. By the model that needed it:

### SenseNova-Loop-9B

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
### LFM3 family

- `src/dense`: gated short convolutions, sliding-window attention and sandwich norms as layer kinds.
- The vision encoder: an `lfm3_vl` tower.

### MiniCPM5-15B-A2.5B

- `attn_qk_prepare` without q/k norms; in `src/dense` a sigmoid router with a correction bias (the shared
  `router_select`), a shared expert added ungated, dense layers before the first expert layer, a prompt chunk's expert
  tile within `moe::group`'s 32,768 pairs (top-16), and a block drafter that drafts from its anchor row with a Markov
  head as its selector (DSpark); the tokenizer's `glm4` split after digit runs (`pretok_glm4_digits`); a tool grammar for
  calls with nothing around them. Each is off for every other model.
- Its experts off the card (`include/basalt/dense/tier.hpp`, `src/dense/tier.cpp`, `src/kernels/cuda/dense_ops_tier.cuh`):
  a routed layer of the dense stack may take its experts from `core::ExpertTier` (Gemma 4's doorbell hand-off for decode
  windows, the CPU pool and a second card computing the rest; prompts stage them on the card), opted into by
  `qwen35::Variant::tier`; with the experts not all on the card the decode windows drop their Q8 planes of the dense
  matrices for expert room (`Options::expert_planes`). Without a tier nothing changes: 14 packs' greedy ids are the
  same as before it (Qwen3.8-27B, LFM3 x4, SenseNova x2, MiniCPM5 x2 on this stack; Qwen4-35B, Flash-Next, Hy4-Flash,
  Inkling 2 Mini and Gemma 4 26B-A4B, whose engines do not link it). Qwen3.6-35B-A3B, which the earlier build could not
  start on a 16 GB card, now starts there with its experts in the tier (`--spec 0`). Also identical: ERNIE 5.5 Flash
  (peer, experts in RAM and on the SSD, tiers pinned) and DeepSeek V4.1 Flash UD-IQ1_M (peer, RAM and SSD); GLM-5.3-Flash,
  which has no published pack, on its tiny test pack (`tools/convert/glm5next_tiny_pack.py`).

### Nanbeige 4.3

- The dense stack repeats the whole layer stack with the output norm between passes; the qwen35 loader accepts Q4_K, Q5_K and
  Q6_K projections (run on MMQ, as Q8_0); the converter's `Drafter` accepts a DFlash 2 drafter of only full-attention
  layers; `--graft-gguf` copies a Nanbeige GGUF's blocks into a pack; its byte-fallback tokens are text to the tool grammar
  and the script filter (`ToolForm::byte_fallback_text`, set by `qwen35::Variant::byte_fallback_text`), so a trigger spelled
  with a byte newline matches. Each is off for every other model.

### Ling-3.0-tiny

- The dense stack gains two mixer kinds, KDA (GLM's KDA kernels, shared in place) and latent attention (`kernels/mla_latent`), grouped routing,
  1,536-wide expert tiles and a Q8_0 dense FFN pair. Hy4's tensor-core latent attention moved to
  `include/basalt/kernels/mla_mma.cuh` so both models launch the same kernel, and its head-major row map to
  `prefill::mmq::head_major`. The qwen35 loader zeroes the few bytes the prompt products read past a matrix whose rows
  are not whole 256 values (no existing pack has one). Other packs' greedy ids are the same as before it (11 packs
  against the production image; Hy4's hybrid pack, with experts in RAM and on the SSD, differs run to run on either
  build).
- Its UBTree drafter: the block drafter's tree runs through KDA and latent attention (the batch kernels read a
  segment's tree; a lone window of two rows or more on such a model runs as a one-segment batch window), the converter's
  `Drafter` takes the model's embedding name and UBTree class from its plan, and a model with no attention layers gets
  the drafter's prompt scratch. One change reaches every UBTree pack: a batch window now runs a draft as a tree only
  where its rows branch, as a lone window does. Before, a draft the session had turned into a chain (a tree that was
  nearly one path) still ran with the tree's masks in a batch window. LFM3, MiniCPM5, Nanbeige and SenseNova write the
  same greedy ids as on the production image; no Qwen3.8 UBTree pack was at hand to run.
- Serve gains a draft rule a model opts into (`ModelSession::solo_draft_arms`, `SoloSpecPolicy` in `src/program/serve/batch_plan.hpp`): a lone
  conversation drafts only while its drafts pay at its depth. Only Ling turns it on, and for it this rule stands in for
  upstream's `DraftPolicy::draft_next` (v0.9.0: stop drafting while plain rounds are faster, every model): on Ling's
  chat decode upstream's rule alone was 13% slower.
- Two changes for a block drafter that attends the whole context, opted into by `qwen35::Variant::drafter_cells`
  (`dense::Options::drafter_cells`; MiniCPM5's DSpark, Nanbeige's DFlash2, Ling's UBTree): the drafter's cells come from
  the KV pool by position and are parked and restored with the conversation's cells, not reserved and checkpointed
  whole; and a batch window that drafts nothing lets its context rows wait, written together once in 31 rounds. Other
  models' drafters (Qwen3.8's UBTree and DFlash 2, which a short `--max-context` also makes whole-context) keep the
  old paths.

### Ling-3.2-air

- Experts 2560 x 768 on the cards' tiles (gate/up and down forms; the 512-expert plan is upstream's since v0.9.0) and a
  SwiGLU limited after the activation (`NativeExpertLayout::swiglu_after`, the CPU pool's `SwiGlu::after`, the prompt
  GEMM's epilogue, the shared expert's `dense_ops::swiglu_after`); the existing limit (before the activation) is
  unchanged.
- Latent attention without query compression, a three-axis rotation (`mla::prep` / `query` take the H/W pair count),
  cells to 262,144 (merges of 2 and 1 heads a block), and a prompt chunk's first cell apart from its rope positions.
- Pictures at the checkpoint's centred positions (`Geometry::grid_centred`); the projector's mean/std and pixel
  bounds when its file states them; the vision encoder takes a merger width other than 4E (Air's `linear_proj`, exact
  GELU); Qwen-VL packs read as before.
- Video: `VideoOptions::ling` (frame count, sizes, OpenCV's cubic resize, timestamps of the checkpoint's processor)
  chosen by the session (`ModelSession::video_options`); Qwen's rules are the default.
- Serve: a dialect may write text after each picture (`image_marker` / `image_suffix`, spliced like videos); Ling's
  dialect writes Air's video text.
- Prompt chunks of a dense-stack model whose experts are partly off the main card: up to 512 rows read through the
  decode windows' hand-off (`TierExperts::handoff_rows`, such chunks never read beside windows); a longer chunk's
  second-card experts are computed on the second card by the same FP4 products (`dense/tier_peer.cpp`,
  `dense/chunk_experts.hpp`) instead of being staged through host memory. Every expert on one card: unchanged.
- Converter: block-FP8 checkpoints (`weight_scale_inv`) read as Q8_0 and as NVFP4 experts; `--requant-dense-q6k` covers
  ling3's own projections (from the pack's values) and `--requant-head-nvfp4` rounds a pack's head from the BF16
  checkpoint head; the quality suite's `gen.py`
  can write its corpus with a Basalt pack (`--basalt`) when vLLM cannot run the checkpoint.

## Keeping up with Basalt

The fork is Basalt's release plus its own commits; its base is Basalt v0.9.0 (synced 2026-12-18). At an upstream point
release it takes (not necessarily every one),
the fork's commits are rebased onto the release tag as a new branch, and `main` moves forward to it with a merge that
keeps the rebased tree (`git merge -s ours` of the old `main`), so nothing is force-pushed. Before a sync reaches
production: the build and the full test suite, the smoke test of every pack against the previous build, the fork
models' greedy references and KLD gate, and the serving check of the production configuration against the current
production image. Upstream commits are not cherry-picked, and upstream is not merged in between releases.

### Drift checks at a sync

Most of what the fork keeps apart from upstream fails loudly when upstream moves: a conflict, a build error, a test.
The places below don't, so each sync goes through them by hand. `OLD..NEW` is the upstream range the sync takes.

1. **The adapter interface.** `git diff OLD..NEW -- include/basalt/model/adapter.hpp`. LFM3, MiniCPM5 and Ling have
   adapters of their own (`src/models/{lfm3,minicpm5_moe,ling3}/adapter.cpp`) and inherit nothing from qwen35's, so a
   new or changed method compiles without them and quietly takes the default. For each one qwen35's adapter overrides,
   add the right version to those three. SenseNova and Nanbeige go through `qwen35::make_variant_adapter` and inherit
   qwen35's answer: check it is right for a looped stack and for Nanbeige's repeated one. Done at v0.9.0:
   `kv_formats()` (LFM3, MiniCPM5 and Nanbeige fp16 and int8, Ling fp16; SenseNova takes qwen35's list, nvfp4 and k8v5
   included) and `plan_memory()` (no dry run for the own adapters, and the variants opt out of qwen35's, which reads
   the stored stack, not the visits).
2. **Copied upstream code.** The dense stack's expert tier (`src/dense/tier.cpp`, `src/kernels/cuda/dense_ops_tier.cuh`)
   is a copy of Gemma 4's hand-off. `git log OLD..NEW -- src/models/gemma4/experts.cpp src/models/gemma4/kernels/glue.cu`:
   carry any fix there into the copy.
3. **Moved upstream code.** Upstream edits to these land as rename or delete conflicts, to be redone by hand in the
   file the code now lives in: GLM-5-Next's KDA kernels (`src/models/glm5next/kernels/kda*` -> `src/kernels/cuda/kda*.cu`,
   `include/basalt/kernels/kda*.hpp`), Hy4-flash's tensor-core latent attention (`src/models/hy4flash/kernels/mla.cu` ->
   `include/basalt/kernels/mla_mma.cuh`) and the vision encoder (`src/vision/encoder_cuda.cu` ->
   `src/vision/encoder_cuda_impl.cuh`).
4. **Lists kept by hand, one entry per fork model.** `BASALT_BUILTIN_MODELS` (`cmake/models.cmake`), the dense stack's
   `if(BASALT_MODEL_...)` in `cmake/model_libs.cmake` and `cmake/programs.cmake`, the model lists in `data/flags.toml`
   (then `tools/flags/gen.py`: an upstream model added to the built-in list moves every flag's bits),
   `VARIANTS` in `tools/check_model_layering.py` and the `case` in `tools/check_model_layering.sh` (the two must agree).
5. **The dense stack's pool sizing.** Upstream sizes the KV pool from `pool_cells`, `position_bytes` and
   `kv_floor_shape` (`src/dense/model.cpp`; the `--gpu-plan` dry run reads them too), which count attention layers. The
   fork adds latent-attention cells (Ling) and a whole-context drafter's pooled rings (`pooled_rings` in
   `src/dense/internal.hpp`). A new sizing function there, or a change to one, needs the same.
6. **Fork changes in shared code stay off for upstream's models.** Each is behind a switch only fork models turn on:
   `qwen35::Variant` (`one_card`, `no_qk_norm`, `tier`, `byte_fallback_text`, `drafter_cells`, `pretok`, `geometry`),
   `ModelSession::solo_draft_arms` (on for KDA layers with a block drafter), and the dense stack's layer kinds (KDA,
   latent attention, short convolutions), which only fork packs carry. A model upstream adds on qwen35's adapter or the
   dense stack must come up with none of them on. New fork work in shared code follows the same rule: a switch, off by
   default, and the greedy ids of upstream's packs unchanged. Compare those with `--reproducible`: upstream's draft
   policy times its rounds, so two builds of different speed draft differently (Inkling 2 Mini moved at v0.9.0 without
   it, and matched with it).

## Licences and credits

Basalt is MIT. SenseNova-Loop-9B is Apache-2.0 (SenseTime / OpenSenseNova); the implementation follows the checkpoint's
own remote code. LiquidAI's LFM3 models are under the LFM Open License v1.0. MiniCPM5-15B-A2.5B and its DSpark drafter
are Apache-2.0 (openbmb); the port follows transformers' `minicpm5_moe` and llama.cpp's DSpark (MIT). Nanbeige 4.3,
its GGUF quants and its DFlash 2 drafter are Apache-2.0 (Nanbeige). Ling-3.0-tiny is MIT (inclusionAI); the port follows the checkpoint's own
remote code and llama.cpp's `bailingmoe3` (MIT).
