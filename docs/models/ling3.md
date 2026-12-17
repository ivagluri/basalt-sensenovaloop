# Ling-3.0-tiny

Ling-3.2-air, the family's larger model (images and video too), is [below](#ling-32-air).

inclusionAI's hybrid mixture-of-experts language model (`bailing_hybrid`; the pack's architecture is `ling3`), on the
shared dense stack: 24 layers, 18 of them Kimi delta attention (a recurrent state, no cache) and 6 latent attention,
text only. It runs with the same command as any model: `basalt serve PACK`. The pack is 4.8 GiB and fits one card whole
at the model's full 131,072-token context, serves up to 64 conversations at once, and drafts with inclusionAI's UBTree
drafter when the pack carries it. There is no published pack.

## Pack

Build it from the BF16 checkpoint ([inclusionAI/Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny),
revision `9a98e35f`):

```sh
python3 tools/convert/convert.py --checkpoint Ling-3.0-tiny --name "Ling-3.0-tiny NVFP4" --out Ling-3.0-tiny-NVFP4.basalt
```

- The routed experts (layers 1 to 23, 128 a layer, 512 wide) are NVFP4, rounded once as the other expert packs' are.
  The other projections, layer 0's dense FFN, the shared experts and the untied head are Q8_0 from BF16 (`--head nvfp4`
  makes the head NVFP4). The token embedding and the router are BF16, the norms F32.
- The latent attention's per-head maps are stored a head at a time: `attn_k_b` `[head][512][128]` (each head's key map
  transposed, so a query goes straight into the latent) and `attn_v_b` `[head][v][512]`.
- Size: 4.82 GiB, 457 tensors. On Linux the conversion took 18 minutes.

With the drafter ([inclusionAI/Ling-3.0-tiny-UBTree](https://huggingface.co/inclusionAI/Ling-3.0-tiny-UBTree), revision
`b66e47ee`):

```sh
python3 tools/convert/convert.py --checkpoint Ling-3.0-tiny --drafter Ling-3.0-tiny-UBTree \
    --name "Ling-3.0-tiny NVFP4 UBTree" --out Ling-3.0-tiny-NVFP4-UBTree.basalt
```

- The drafter goes in as `dflash.*` tensors, as Qwen3.8's UBTree does: its five layers Q8_0, the selector's tables
  BF16, its two token tables made from the checkpoint's BF16 word embeddings. A drafter trained for another model
  (`Qwen3UBTreeModel`) is refused.
- Size: 5.15 GiB.

## Architecture

- Hidden 1,536, 16 heads, vocabulary 157,184 (untied head), RMS norms with epsilon 1e-6.
- Layers 3, 7, 11, 15, 19 and 23 are latent attention (MLA): a cell per position of a 512-wide latent and 64 rotated
  dims, FP16, read by every head through its own key map; scores scaled by 1/sqrt(192), no sinks, a sigmoid gate per
  head on the output. `--kv fp16` is the only cache format.
- The other 18 layers are KDA (Kimi delta attention): a convolution over the last 4 rows, then a delta-rule scan that
  keeps one state matrix per head. They keep no per-position cache, so only the 6 MLA layers grow with the context.
- Layer 0 has a dense SwiGLU FFN 4,608 wide. Layers 1 to 23 route in groups: the 128 experts are 8 groups of 16, the
  best 4 groups stay, 8 experts are taken from them, and one shared expert is added ungated.
- Chat: every prompt opens with a SYSTEM turn that ends in `detailed thinking on` or `off` (`enable_thinking`), a turn
  is `<role>NAME</role>` up to `<|role_end|>`, earlier reasoning is always kept. Tool calls are
  `<tool_call>NAME`, then `<arg_key>K</arg_key>` and `<arg_value>V</arg_value>` lines, then `</tool_call>`: GLM's
  markers, read by GLM's parser (`serve/models/ling3.py`). The server's prompts equal the release tokenizer's own on
  the cases in `serve/tests/fixtures/ling3_golden.json`.

## Drafting

UBTree is a block drafter of five full-attention layers that read the target's layers 4, 8, 12, 16 and 22: a block of
16 positions with 64 candidates each, from which a selector builds a tree of the likeliest continuations. The target
verifies the tree in one window and keeps the longest path it agrees with. On the dense stack it is the block drafter
Qwen3.8's UBTree uses; what Ling adds is a tree through its two mixers:

- KDA keeps a state per head and not a row per position, so a node that does not follow its parent directly reloads
  the parent's state after its row, which the scan saves for every node with such a child (1 MiB a row, in the window's
  scratch). Its convolution reads a node's ancestors, then the history.
- Latent attention reads, for a node, the cells before the window and its ancestors' cells in path order, so a node's
  output has the bits of a chain's row at its depth.
- The tree forms live in the batch kernels alone: a lone window of two rows or more runs as a batch window of one
  conversation.

`--spec N` sets the tree's nodes a window: 8 by default with the drafter in the pack, 16 at most, 0 turns drafting off.
Whether a window drafts is decided as it runs (`--reproducible` turns the first rule off: every window drafts):

- One conversation: a draft row attends every cell, so drafts that pay on a short context lose on a long one. The
  server keeps a round's time by depth (below 4,096 tokens, then each doubling) and, for each request, the tokens a
  drafting round returns. It drafts while those tokens times a plain round's time pass a drafting round's time; below
  that it runs one row, and tries a few drafting rounds again after a wait (64 to 1,024 rounds, longer the further the
  drafts were from paying).
- From 8 conversations at once every round takes one row a conversation, no drafts.

Drafting writes the same greedy tokens as decoding without it (256 tokens on three prompts, at 16 nodes), and the kernel
tests hold every node of a tree to the bits of its own chain (`kda_scan_parity`, `mla_latent_parity`). The drafter
keeps its own keys and values for every position, 40 KiB a token beside the model's 6.8 KiB. They come from the KV pool
as the conversation grows, like the model's cells, so a slot costs what its conversation holds whatever
`--max-context` is: a 600-token answer to a short prompt peaked at 7,160 MiB on the card at a context of 131,072 and at
7,092 MiB at 8,192. A conversation that leaves its slot for another takes the drafter's cells with it and brings them
back (checked: three turns of an 11,000-token conversation, another conversation in the slot between them, the same
text as left in place). Without the pool (`--kv-pool off`) they are reserved for the whole context, 5.1 GiB a slot at
131,072.

## Measurements

RTX 5070 Ti at 300 W, Linux, CUDA 13.4, `basalt-bench` with the fixtures in `data/bench/ling3` (the bench's user turns
through Ling's template and tokenizer), default flags (context 131,072), two runs each. llama.cpp is its server image on
the same card over inclusionAI's GGUFs (`-c 8192`, `/completion`).

| t/s | prompt 4k | prompt 16k | prompt 32k | prompt 64k | decode conv | struct | prose |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| this pack | 16,385 | 10,112 | 5,869 | 2,578 | 369 | 342 | 370 |
| with UBTree, 8 nodes (default) | | 9,321 | | | 641 to 759 | 1,226 | 531 to 610 |
| with UBTree, `--spec 16` | | | | | 556 to 766 | 1,767 | 436 to 444 |

The same fixtures with `--seed 7` (the same text every run), and behind a 32,000-token prompt, on the drafter's pack:

| t/s | conv | struct | prose | 32k deep: conv | struct | prose |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--spec 0` | 370 | 345 | 371 | 228 | 215 | 227 |
| every window drafts (`--reproducible`) | 698 | 1,256 | 492 | 147 | 352 | 125 |
| default | 691 | 1,257 | 493 | 214 | 352 | 218 |
| llama.cpp Q8_0 | | | | | 228 to 239 | | |
| llama.cpp Q4_K_M | | | | | 218 to 236 | | |

The same two prompts on both engines (1,800 and 6,153 tokens): this pack reads them at 13.0k and 14.1k t/s, llama.cpp
at 12.3k and 7.6k (Q8_0) or 11.1k (Q4_K_M).

- UBTree's acceptance at 8 nodes is 46%, 98% and 33% of the drafts on conv, struct and prose, at 16 nodes 30%, 93% and
  17%. The conv and prose runs write different text each time (their token counts differ, without the drafter too), so
  their rates spread; struct repeats within 0.3%. The drafter's pack with `--spec 0` decodes at the plain pack's rates
  (370, 345, 371), and reads a prompt 8% slower: the drafter's keys and values are computed for every row.
- A deep prompt is bound by the latent attention, whose cost grows with the square of the length: 2.6k t/s at 65,536
  tokens. llama.cpp was not measured at those depths.
- A prompt at the bench's 131,072 depth cannot be run: with its margin the bench asks for more cells than the model's
  native context.
- Greedy output against the checkpoint in fp32 (5 fixed prompts, 64 tokens): two prompts agree in full, the others
  leave it at a near-tie between two tokens (their logits within about 0.1), as llama.cpp's Q8_0 does at the same
  places. Against a reference that uses the pack's own rounded weights, two of four agree in full and two leave it at
  such a near-tie.

Long prompts, against a reference on the CPU in fp32 with the pack's own rounded weights (the prompt read in chunks of
256 through its cache, then 64 greedy tokens; the bench's prefill text repeated to the length):

| prompt | read in | against the reference |
| ---: | ---: | --- |
| 32,704 | 5.1 s | 11 tokens, then a near-tie (logits 25.19 and 25.17); with its token given, the other 18 to the end |
| 80,000 | 35.2 s | 11 tokens, then the same near-tie (25.31 and 25.28); with its token given, the other 21 to the end |
| 131,008 | 94.7 s | all 33 tokens to the end of the answer, with the drafter and without |

- The reference at 131,008 took 2 h 13 min on 12 cores, its routed experts' weights in a file mapped into memory (the
  same values) so that the prompt's cache fits the machine's 62 GB.
- The 131,008-token prompt and its 64 tokens fill the context to its last position (131,071). With the drafter the
  tokens at 32,704 and 131,008 are the same as without it and as the plain pack's.
- A draft row costs more at depth: at 32,704 a token alone takes 4.3 ms, a window of 4 rows 10.0 ms and of 8 rows
  17.6 ms (each row attends every cell), plus 3.5 ms for the draft. The server stops drafting where that does not pay
  (the table above): 4 to 6% below `--spec 0` on text whose drafts lose, for the rounds that find it out.

Quality against the BF16 checkpoint, on the [quality suite](../precision/quality-suite.md) (417 conversations,
198,581 assistant rows; the reference from vLLM 0.35.0 on the checkpoint at `9a98e35f`, 4 GB of it offloaded to the CPU;
`basalt-bench --quality ref_assistant.safetensors --quality-max-context 34000`):

| | KLD | same top-1 | PPL ratio |
| --- | ---: | ---: | ---: |
| this pack | 0.0192 ± 0.0007 | 96.02 ± 0.13 % | 1.0209 ± 0.0009 |

llama.cpp's GGUFs were not scored on it.

Several conversations at once (`--max-running`, up to 64), 256 tokens each, the bench fixtures in turn, default flags;
every slot's tokens equal its run alone (`tools/batch_identity.py`):

| slots | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tok/s together, 256 tokens each | 369 | 603 | 937 | 1,315 | 1,671 | 2,053 | 2,485 |
| tok/s together, 512 tokens each | 371 | 629 | | 1,370 | | 2,245 | 2,666 |
| ms a decode step, steady | 2.7 | 3.0 | | 5.6 | | 12.9 | 22.3 |

- The together numbers count the wall time from the first request to the last one's end, prompts and admission
  included; the steady step is the time the second 256 tokens took (the 512-token run less the 256-token run).
- A step costs about 2.4 ms plus 0.31 ms a conversation, so many slots approach about 3,200 tok/s and 64 slots give 7.8
  times one slot's steady rate.
- Where a step's time goes, by a build that waits for the card between a window's parts (so one conversation's 3.8 ms
  is above its 2.7 ms step; at 64 the sum is the step):

  | ms a step | 1 | 8 | 16 | 64 |
  | --- | ---: | ---: | ---: | ---: |
  | KDA, 18 layers: the projections | 0.89 | 0.86 | 0.96 | 1.81 |
  | KDA: the convolution and gates | 0.20 | 0.27 | 0.32 | 0.69 |
  | KDA: the state scan | 0.30 | 1.31 | 2.22 | 7.35 |
  | KDA: the norm and output | 0.35 | 0.37 | 0.49 | 0.77 |
  | latent attention, 6 layers | 0.49 | 0.64 | 1.22 | 5.45 |
  | experts, 23 layers: router and shared | 0.48 | 0.54 | 0.64 | 1.05 |
  | experts: the routed ones | 0.71 | 2.44 | 3.39 | 4.92 |
  | output head | 0.33 | 0.33 | 0.50 | 0.51 |
  | sum | 3.8 | 6.8 | 9.8 | 22.6 |

  A conversation more costs 0.11 ms in the scan, 0.09 in the latent attention and 0.05 in the experts. At 64 the
  routed experts read nearly all 3.6 GiB in 4.9 ms, close to the card's memory bandwidth (896 GB/s). The scan moves
  each conversation's 18 MiB of state in and out, 2.3 GiB a step, at about 340 GB/s. The latent attention reads little
  (a few hundred short cells a conversation) and still takes a quarter of the step; sizing its launches for 512 cells
  in place of 4,096 took 6% off it, so the padding is not the cause, which was not found.
- `--diag-batch-check` passes (224 windows of 4 sessions, and a 10,243-token prompt read beside their rounds). A
  session keeps a batch window's rows of its own until its commit, 32 MiB a slot (a slot's own buffers are 124 MiB).

With the drafter, 512 tokens each, the same run at the engine's default context of 8,192 (`--spec 0` beside it, on the
drafter's pack):

| slots | 1 | 2 | 4 | 8 | 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| tok/s together, UBTree (8 nodes) | 676 | 980 | 951 | 1,319 | 1,702 |
| tok/s together, `--spec 0` | 354 | 626 | 962 | 1,370 | 1,765 |

- Drafting pays for one or two conversations and is even at four. Every row of a window moves a KDA state for each
  head, so a draft row costs what another conversation's row does: from 8 conversations a round takes one row each.
  The drafter's context is still kept up there so that drafting can resume: each conversation's rows wait and are
  written together once in 31 rounds (the same bits as written every round, compared cell by cell), and the features
  they are made from are computed every round. That leaves 4% below `--spec 0`. Drafting through 8 and 16 gave 1,213
  and 1,353.
- Every slot's tokens equal its run alone at 8 and at 16 nodes, and the batch and mixed-step checks pass with the
  drafter (224 and 40 windows).
- One slot's 354 without drafts is 371 in other runs of the same command; the cause of the spread was not looked for.

Experts off the card (`--expert-cache N` holds N of the 2,944 experts on the card; the rest are computed from RAM by
the CPU pool, or by a second card with `--gpu 0,1 --gpu-mode peer`), same card and bench, two runs each (the second
card's row: one run):

| experts on the card | prompt 4k | prompt 16k | decode conv | struct | prose |
| --- | ---: | ---: | ---: | ---: | ---: |
| all (128 a layer) | 16,134 | 10,126 | 369 | 344 | 371 |
| 96 a layer, rest in RAM | 14,255 | 10,084 | 320 | 323 | 338 |
| 64 a layer, rest in RAM | 11,608 | 9,956 | 267 | 315 | 299 |
| 32 a layer, rest in RAM | 9,779 | 9,727 | 177 | 264 | 232 |
| 32 a layer, all 128 on an RTX 5060 Ti | 1,712 | 2,671 | 209 | 201 | 208 |
| 9 a layer, rest in RAM (the least memory) | 8,148 | | 121 | 150 | 141 |

- KLD on the suite's smoke slice (21 conversations, 11,898 rows): 0.0194 ± 0.0037 with every expert on the card, the
  same with 32 a layer and the rest in RAM, and the same to the last digit with the second card.
- The batch and mixed-step checks pass with experts in RAM and on the second card (`--diag-tier-frozen`).
- With the second card a prompt copies its experts to the main card through the host, which is what slows it.
- The least memory: with `--max-context 9216` the model starts with 4.8 GiB of the card free
  (`--vram-reserve-mib 11400` on the 16 GiB card: 9 experts a layer on the card, 0.67 GiB of cells) and does not with
  4.6 GiB ("not enough device memory for the expert tier"). Its structured run wrote 7,629 tokens where the others
  write 8,031; not looked into.

- The RTX 5060 Ti gives other last bits than the RTX 5070 Ti from the same build (greedy output leaves the references at
  different near-ties); the cause has not been looked for.

## Open

- Many slots: the latent attention's cost a conversation (0.09 ms, a quarter of a 64-slot step) has no cause found, and
  the KDA scan runs at about 40% of the memory bandwidth.
- With 8 conversations or more the drafter's pack is 4% slower than with `--spec 0`: the drafter's features are
  computed for every row without drafting.
- The engine's measured round policy (`measured_rounds`) is off for Ling: it cuts a round into several windows, and a
  session other than the first then loses a one-row window's state row to another session's window (with the KV pool
  only the first session has the second state buffer). It was also slower at 4 and 8 conversations.
- The drafter's cells are FP16, 40 KiB a token: six times the model's own. A quantized format was not tried.
- For a short prompt the KDA layers are now the largest share of the time.

# Ling-3.2-air

inclusionAI's multimodal mixture-of-experts model (`bailing_moe_v3_vl`, about 104B parameters, 8 of 512 experts a
token) on the same stack and the same `ling3` architecture as Tiny: 42 layers, 35 of them Kimi delta attention and 7
latent attention, text, images and video. Its pack is 68.1 GiB, so it runs across both cards and system RAM:
`--gpu 0,1 --gpu-mode peer`. There is no published pack.

## Pack (Ling-3.2-air)

Build it from the FP8 checkpoint ([inclusionAI/Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air)):

```sh
python3 tools/convert/convert.py --checkpoint Ling-3.2-air --name "Ling 3.2 Air" --out Ling-3.2-air-NVFP4.basalt
python3 tools/convert/convert.py --requant-dense-q6k Ling-3.2-air-NVFP4.basalt --out Ling-3.2-air-NVFP4-DQ6K.basalt
python3 tools/convert/convert.py --requant-head-nvfp4 Ling-3.2-air-NVFP4-DQ6K.basalt --checkpoint Ling-3.2-air \
    --out Ling-3.2-air-NVFP4-DQ6K-H4.basalt
```

- The checkpoint is FP8 E4M3 with 128 x 128 block scales (`weight_scale_inv`); there is no BF16 release. The routed
  experts (layers 2 to 41) are dequantized and rounded once to NVFP4; the other projections and the head are Q8_0
  from the dequantized values. The vision tower and its projector are a GGUF section (`vision/mmproj`).
- The MTP layer (layer 42) is left out: the engine does not draft with it yet.
- Size: 68.12 GiB (experts 63.28, projections and head 3.99, vision 0.82), 11 sections. On Linux with 11 workers the
  conversion took 5.9 hours.
- The two requants make the shipped pack, 67.59 GiB: `--requant-dense-q6k` rounds 245 projections to Q6_K from the
  pack's Q8_0 values (the KDA f/g and output, the latent's down projection, attention outputs, the dense and shared
  FFNs; a KDA layer's q, k and v stay Q8_0, read as one product), and `--requant-head-nvfp4` rounds the head to NVFP4
  from the checkpoint's BF16 `lm_head` (0.211 GiB from 0.398). Smoke KLD: 0.0193 before, 0.0201 with Q6_K, 0.0198
  with both.

## Architecture (Ling-3.2-air)

- Hidden 2,560, 32 heads, vocabulary 157,184. Latent attention at layers 5, 11, ..., 41 with no query compression (a
  direct `q_proj`), latent 512, rotated 64. KDA heads of 128.
- Two leading dense FFNs (6,144 wide), then 512 experts 768 wide in 8 groups (4 kept), 8 a token, one shared expert,
  a sigmoid router with a bias, scale 2.5.
- The SwiGLU is limited after the activation: `min(silu(g), L) * clamp(u, -L, L)`, routed experts L = 4 on layers 35
  to 41, the shared expert 5 on 34 to 39 and 7 on 40 and 41.
- Positions are three-axis (mRoPE sections 8, 12, 12): text uses one position for all three; an image's rows sit
  about the grid's centre, `(t, h, w) = (p, p + r - (ny - 1) / 2, p + c - (nx - 1) / 2)`, and the text after it
  goes on at `p + 1`. A video is two-frame groups, each placed as a picture.
- Images: a Qwen3-VL vision tower (27 blocks of 1,152) whose merger is its norm only, then the checkpoint's projector
  (4,608 to 2,560, exact GELU, 2,560 to 2,560). CLIP mean and std, 4,096 to 4,194,304 pixels, sides multiples of 32.
  The processor writes a newline after each picture.
- Video follows the checkpoint's processor: 2 frames a second, at most 32, sized so all frames hold 9.4 megapixels,
  OpenCV's cubic resize, and each two-frame group written as `<t seconds><|vision_start|>...<|vision_end|>`. Its
  timestamps are the processor's (group k at k / 2 s at the default rate), which is not the group's real time.
- Chat: the template is Tiny's with image and video parts and `preserve_thinking` (a request's
  `preserve_reasoning`). The server's prompts equal the release's own on the cases in
  `serve/tests/fixtures/ling3air_golden.json`.

## Measurements (Ling-3.2-air)

RTX 5070 Ti (300 W, PCIe 3.0 x16) and RTX 5060 Ti (180 W, PCIe 3.0 x4, no peer access between the cards), 62 GB of
RAM, 12 cores (Ryzen 5 5600G), driver 620.85.02; `--gpu 0,1 --gpu-mode peer`. Placement a layer: 43 experts on the
5070 Ti, 117 on the 5060 Ti, 352 in RAM. The shipped pack (sha256 eff3942f...5329), `basalt-bench -p 128,512,4096,16384
-t conv,struct,prose`, two cold runs. llama.cpp is its server image over inclusionAI's Q4_K_M GGUF on the same token
streams (`-c 20480 -fitt 768 -fitc 20480 -lm none`), two runs.

| t/s | prompt 128 | prompt 512 | prompt 4k | prompt 16k | decode conv | struct | prose |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| this pack | 121-130 | 163 | 658-690 | 921 | 44 | 64 | 49-50 |
| llama.cpp Q4_K_M | | 162 | 241 | 238 | 27 | 25 | 27 |

- A prompt chunk of up to 512 tokens runs its experts where they are, as a decode window does (the second card's
  there, the RAM ones on the CPU pool): about 0.4 s for 32 tokens, 1.0 s for 128, 3.6 s for 512. A longer chunk
  (up to 4,096 tokens) copies the RAM experts to the main card, about 46 GB at the link's 12.6 GB/s, while the second
  card computes its own: about 3.7-3.9 s a chunk. Through the server: a short question's first token 0.3 s, a
  picture (1,567 tokens) 4.3 s, a four-group clip (2,507 tokens) 16.1 s. Before this every chunk copied every
  expert off the main card (about 63 GB, the second card's through host memory): 8.7 s a chunk, prompt 512 70,
  4k 258, 16k 410 t/s.
- Quality against the checkpoint (fp32, its FP8 weights dequantized), on conversations the pack wrote itself: the
  full suite (417 conversations, 189,259 scored rows) KLD 0.0272 +- 0.0011, median 0.0001, p99 0.39, top-1 95.7%,
  for the shipped pack; the smoke set (10) 0.0198 +- 0.0048, top-1 97.3% (0.0204 +- 0.0048, 97.3% with the
  prompt paths above). The greedy text below was measured on the 68.12 GiB pack. Teacher-forced greedy text: 271 of 288 tokens are the reference's top
  choice; images and video 116 of 128; every difference is the reference's second to fourth choice.
