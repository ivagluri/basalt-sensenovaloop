# MiniCPM5-15B-A2.5B

openbmb's mixture-of-experts language model (`minicpm5_moe`), on the shared dense stack: 15B parameters, 2.5B used a
token, text only. It runs with the same command as any model: `basalt serve PACK`. The pack fits one 16 GB card whole,
with up to 64 conversations at once, and drafts with openbmb's DSpark drafter when the pack carries it. Where the card
holds less (an 8 GB card, or the full 524,288-token context), the experts' tier keeps the rest in RAM or on a second
card. There is no published pack.

## Pack

Build it from the BF16 checkpoint ([openbmb/MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B),
revision `7fb38b9e`), with the drafter ([openbmb/MiniCPM5-15B-A2.5B-DSpark](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark))
or without it:

```sh
python3 tools/convert/convert.py --checkpoint MiniCPM5-15B-A2.5B --drafter MiniCPM5-15B-A2.5B-DSpark \
    --name "MiniCPM5-15B-A2.5B NVFP4 DSpark" --out MiniCPM5-15B-A2.5B-NVFP4-DSpark.basalt
```

- The routed experts (layers 1 to 27, 160 a layer) are NVFP4, rounded once as qwen35moe's are: a tensor scale per
  matrix, a UE4M3 scale of least squared error per 16 values. Everything else is Q8_0 from BF16: attention, layer 0's
  dense FFN, the shared experts and the untied head (`--head nvfp4` makes the head NVFP4). The router is BF16, its
  correction bias and the norms F32 (plain RMS norms, as stored).
- `q_proj` is already the dense stack's `[query | gate]` per head, and is kept as it is.
- The drafter goes in as `dflash.*` tensors: its five layers Q8_0, its Markov head's two tables BF16. Its confidence head
  is left out.
- Sizes: 8.78 GiB without the drafter and 9.26 GiB with it. The token embedding (0.5 GiB) stays in page-locked RAM.
- On Linux the expert rounding runs in numpy: about 35 minutes with 12 workers (the GPU helper is a Windows DLL).

## Architecture

- 28 attention layers, 32 query heads over 2 KV heads, 128 wide, no q/k norm, every head dimension rotated (theta
  5,000,000, context 524,288). The output is gated per value by a sigmoid of the query projection's second half.
- Layer 0 has a dense SwiGLU FFN 8,192 wide. Layers 1 to 27 take 16 of 160 experts (512 wide) beside one shared expert
  added ungated. The router is DeepSeek-V3's: the choice is the top 16 of sigmoid(logit) + bias, the weights the
  unbiased sigmoids normalised, times 3.66 (`kernels::router_select`).
- The tokenizer splits digit runs three at a time before glm4's expression (`pretok_glm4_digits`, llama.cpp's
  `minicpm5`): whitespace before a number is one piece. It gives the Hugging Face tokenizer's ids on every text checked.
- Chat: ChatML opened with `<s>`, thinking on unless `enable_thinking` is false, earlier reasoning always kept. Tool
  calls have nothing around them, `<function name="N"><param name="P">V</param></function>`, a value with `<`, `&` or a
  newline in CDATA; the tool grammar writes every text value in CDATA.

## Drafting

DSpark is a block drafter of five full-attention layers that read the target's layers 1, 7, 13, 19 and 25, with a
Markov head over the draft rows: each row's logits plus `markov_w2 . markov_w1[prev]`. On the dense stack it is the block
drafter with its selector's tables set to the Markov head's and its hidden 1, and its anchor row drafting too
(`sample_from_anchor`): a block of 7 rows gives 7 drafts. `--spec` defaults to 8 when the pack carries it.

## Cards, experts and context

The routed experts are placed by the experts' tier (`core::ExpertTier`, through `dense::TierExperts`), as the large
mixtures of experts are:

- **Everything fits** (a 16 GB card at an ordinary context): every expert lives on the card and nothing else runs, as
  before the tier (the same tokens and speed).
- **One card that does not hold them all** (an 8 GB card, or the full context on 16 GB): every expert is pinned in RAM
  and the card's slots hold copies the tier keeps by use (per-layer LRU, admitted on a second use). A decode window
  computes the experts it holds; the others go to the CPU pool through a doorbell in mapped memory and come back
  before the layer's sum. A prompt chunk copies each layer's experts off the card to the card before that layer (two
  layers' staging buffers, the next under the current one's products), so prompts run every expert on the card. The
  decode windows then read the dense matrices' Q8_0 blocks rather than Q8 plane copies of them: the copies' room
  (about the dense weights again) holds experts.
- **A second card** (`--gpu 0,1 --gpu-mode peer`): it takes homes first, every expert it has room for (`--gpu-share`
  caps its part); a decode window hands the pairs of its experts to it, which computes them with the main card's
  kernels; prompts copy them to the main card (through the host on cards without peer-to-peer).

`--kv fp16` (default) or `int8`; int8 measured at the same KLD. With everything on an RTX 5070 Ti (16 GB), one
conversation, the largest contexts that start are about 90k tokens with fp16 KV and 160k with int8. Past that the tier
moves experts off the card: the full 524,288-token context starts on the same card with `--kv int8` (7.74 GiB of KV
beside 75 of 160 experts a layer).

## Measurements## Measurements

RTX 5070 Ti (300 W), Linux, CUDA 13.4, CPU idle, one run each.

Quality against the checkpoint in BF16 (transformers 5.27 on the CPU, BF16 weights and compute; wikitext-2 test, 20
chunks of 512, 5,100 rows):

| | KLD mean | median | p99 | same top-1 | PPL / base |
| --- | --- | --- | --- | --- | --- |
| this pack (NVFP4 experts) | 0.0344 | 0.0175 | 0.299 | 91.2% | +1.0% |
| this pack, `--kv int8` | 0.0343 | 0.0178 | 0.300 | 91.0% | +1.0% |
| llama.cpp Q8_0 (openbmb's GGUF) | 0.0307 | 0.0164 | 0.241 | 92.0% | -1.3% |
| llama.cpp Q4_K_M (openbmb's GGUF) | 0.0625 | 0.0370 | 0.423 | 88.2% | +1.1% |

Q8_0 scores below the base's perplexity: the BF16 reference computed on the CPU carries its own error, about the size of
Q8_0's divergence, so read the KLD of this pack against Q8_0's rather than against zero. Greedy, the pack writes the
reference's 64 tokens on a short coding prompt; on raw wikitext it parts where the reference's best two are within 0.13
(1,500-token prompt, token 14) or tied (5,000 tokens, token 6). The batch check passes at 4 and 16 conversations
without the drafter and at 4 with it, the mixed-step check at 4 with and without; drafting writes the same greedy tokens
as decoding without it.

Speed, `basalt-bench` (fixtures in `data/bench/minicpm5_moe`) against llama.cpp b13235's `llama bench` and its server:

| t/s | prompt 4k | prompt 16k | decode conv | struct | prose |
| --- | --- | --- | --- | --- | --- |
| this pack | 14,920 | 11,297 | 296 | 282 | 296 |
| this pack with DSpark | 14,007 | 11,134 | 384 | 895 | 363 |
| llama.cpp Q4_K_M | 9,489 | 7,581 | 263 (tg128) | | |
| llama.cpp Q4_K_M with DSpark (7 drafts a window) | | | 167 | 530 | 146 |

DSpark's acceptance on the conv, struct and prose fixtures is 43.6%, 98.4% and 41.3%; on the coding prompt 59 of 63
drafts (llama.cpp, the same drafter: 54 of 58).

### Several conversations

`basalt serve`, the DSpark pack, `max-context 32768`, `max-running 4`, fp16 KV, one RTX 5070 Ti, thinking off, one run
each:

| at once | DSpark: tok/s in all (each) | `--spec 0`: tok/s in all (each) |
| --- | --- | --- |
| 1 | 421 (433) | 295 (300) |
| 2 | 499 (257-312) | 449 (230) |
| 4 | 699 (182-215) | 664 (169-172) |

Short prompts, 512 tokens out each. Drafting pays most alone: a batch window already reads the weights once for every
conversation, and a draft's verify rows add work for each. Long prompts are read one after another: three new
prompts of about 25k tokens each, at once, took 9.9 s to every first token with DSpark (about 7,400 t/s) and 8.0 s
without (about 9,200 t/s); one alone reads at about 9,100 t/s.

### Experts off the card

The same RTX 5070 Ti with a process holding all but 8,151 MiB of it (7.85 GB free, an 8 GB card's room), the CPU a
Ryzen 5 5600G (6 cores, DDR4, PCIe 3.0), `--max-context 32768`, `basalt-bench`:

| | experts on the main card | prompt 4k | decode conv | struct | prose |
| --- | --- | --- | --- | --- | --- |
| RAM | 48 of 160 a layer (70% of lookups) | 4,886 | 118 | 127 | 115 |
| RAM, DSpark | | 4,298 | 103 | 183 | 107 |
| a second card (RTX 5060 Ti) holds them | none (all on the second card) | 748 | 119 | 117 | 118 |
| second card, DSpark | | 747 | 153 | 261 | 141 |
| llama.cpp Q4_K_M, `-ncmoe 11` (6.5 GB) | 16 of 27 layers' | 1,679 | 86 (tg128) | | |

KLD against the BF16 base: 0.0350 (top-1 90.9%) with RAM, 0.0351 (91.1%) with the second card, against 0.0344 (91.2%)
with every expert on the card: the CPU's experts run 8-bit activations and the windows read the Q8_0 blocks. The batch
and mixed-step checks pass with experts off the card (`--diag-tier-frozen`). With experts in RAM a DSpark window's 8
rows read about 54 experts a layer, so drafting pays only on structured output there (`--spec 0` turns it off).

The full context on one 16 GB card (`--max-context 524288 --kv int8`, 75 of 160 experts a layer on the card): a
131,071-token prompt in 66 s, then 83 tok/s; a 519,999-token prompt (wikitext and this repository's source) in 1,000 s,
then 40 tok/s with 85% of lookups on the card.

## Open

- The reference: a GPU-computed base (BF16 weights, FP32 sums, the two cards) would take the reference's own error out
  of the KLD.
- Throughput with many conversations at once is not measured yet.
- Experts off the card: a prompt stages every expert off the card, whether its chunk routes to it or not (a short prompt
  pays the full staging, ~0.3 s at 85 experts a layer over PCIe 3.0); with a second card, prompts copy its experts
  through the host. Computing a prompt's second-card share there (the tier's prompt shares) is not wired.
- A shipped routing profile (`--expert-profile`) would seed the card's copies; they start from the tier's default order.
- Qwen3.6-35B-A3B could run on the same path (`Variant::tier`); not enabled or measured.
- DSpark's confidence head (an early stop on a block) is not used.
