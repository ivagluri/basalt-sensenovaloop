# Ling-3.0-tiny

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
Drafting writes the same greedy tokens as decoding without it (256 tokens on three prompts, at 16 nodes), and the kernel
tests hold every node of a tree to the bits of its own chain (`kda_scan_parity`, `mla_latent_parity`). A slot's own
buffers are 454 MiB with the drafter (124 MiB without): the drafter's keys and values of the whole context.

## Measurements

RTX 5070 Ti at 300 W, Linux, CUDA 13.4, `basalt-bench` with the fixtures in `data/bench/ling3` (the bench's user turns
through Ling's template and tokenizer), default flags (context 131,072), two runs each. llama.cpp is its server image on
the same card over inclusionAI's GGUFs (`-c 8192`, `/completion`).

| t/s | prompt 4k | prompt 16k | prompt 32k | prompt 64k | decode conv | struct | prose |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| this pack | 16,385 | 10,112 | 5,869 | 2,578 | 369 | 342 | 370 |
| with UBTree, 8 nodes (default) | | 9,321 | | | 641 to 759 | 1,226 | 531 to 610 |
| with UBTree, `--spec 16` | | | | | 556 to 766 | 1,767 | 436 to 444 |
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
  times one slot's steady rate. Not profiled by layer. An estimate of why: one conversation reads 9 of a layer's 128
  experts a step and 64 read nearly all of them (3.6 GiB), and each conversation's KDA states are 18 MiB read and
  written a step, so a 64-slot step moves about 7 GiB.
- `--diag-batch-check` passes (224 windows of 4 sessions, and a 10,243-token prompt read beside their rounds). A
  session keeps a batch window's rows of its own until its commit, 32 MiB a slot (a slot's own buffers are 124 MiB).

With the drafter, 512 tokens each, the same run (`--spec 0` beside it, on the drafter's pack):

| slots | 1 | 2 | 4 | 8 | 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| tok/s together, UBTree (8 nodes) | 663 | 985 | 955 | 1,213 | 1,353 |
| tok/s together, `--spec 0` | 354 | 626 | 962 | 1,370 | 1,765 |

- Drafting pays for one or two conversations; from four on `--spec 0` is faster, by 30% at 16. Every row of a window
  moves a KDA state for each head, so a draft row costs what another conversation's row does. The engine does not turn
  drafting off by itself there.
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

- KLD on the suite's smoke slice (21 conversations, 11,898 rows): 0.0194 ± 0.0037 with every expert on the card, the
  same with 32 a layer and the rest in RAM, and the same to the last digit with the second card.
- The batch and mixed-step checks pass with experts in RAM and on the second card (`--diag-tier-frozen`).
- With the second card a prompt copies its experts to the main card through the host, which is what slows it.
- `--vram-reserve-mib 13000` (3 GiB left of 16) does not start: "not enough device memory for the expert tier". The
  smallest card the model starts on has not been found.

- The RTX 5060 Ti gives other last bits than the RTX 5070 Ti from the same build (greedy output leaves the references at
  different near-ties); the cause has not been looked for.

## Open

- The smallest card: how little VRAM the model starts with, and the speed there.
- A per-layer profile of a many-slot step (the estimate above is not measured).
- Prompts of 32k and 128k against a reference.
- Drafting with four conversations or more: slower than without, and still on. Not looked into: fewer draft rows a
  slot there, or none.
- The drafter's memory: 330 MiB a slot for its keys and values at the full context.
- For a short prompt the KDA layers are now the largest share of the time.
