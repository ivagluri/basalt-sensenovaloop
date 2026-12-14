# MiniCPM5-15B-A2.5B

openbmb's mixture-of-experts language model (`minicpm5_moe`), on the shared dense stack: 15B parameters, 2.5B used a
token, text only. It runs with the same command as any model: `basalt serve PACK`. The pack fits one 16 GB card whole,
with up to 64 conversations at once, and drafts with openbmb's DSpark drafter when the pack carries it. There is no
published pack.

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

## Cards and slots

One card (no `gpu-mode`). `--kv fp16` (default) or `int8`; int8 measured at the same KLD. On an RTX 5070 Ti (16 GB), one
conversation, the largest contexts that start: about 90k tokens with fp16 KV and at least 160k with int8 (the drafter
pack: about 80k with fp16, under 144k with int8). The weights leave more, but a routed-expert model on the dense stack
also keeps Q8 copies of its dense matrices for decode windows.

## Measurements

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

## Open

- The reference: a GPU-computed base (BF16 weights, FP32 sums, the two cards) would take the reference's own error out
  of the KLD.
- Throughput with many conversations at once is not measured yet.
- Context: dropping the decode windows' Q8 copies of the dense matrices would leave about 1 GiB more for KV.
- DSpark's confidence head (an early stop on a block) is not used.
