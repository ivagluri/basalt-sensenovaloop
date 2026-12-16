# Ling-3.0-tiny

inclusionAI's hybrid mixture-of-experts language model (`bailing_hybrid`; the pack's architecture is `ling3`), on the
shared dense stack: 24 layers, 18 of them Kimi delta attention (a recurrent state, no cache) and 6 latent attention,
text only. It runs with the same command as any model: `basalt serve PACK`. The pack is 4.8 GiB and fits one card whole
at the model's full 131,072-token context. One conversation at a time for now, and no drafter. There is no published
pack.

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

## Measurements

RTX 5070 Ti at 300 W, Linux, CUDA 13.4, `basalt-bench` with the fixtures in `data/bench/ling3` (the bench's user turns
through Ling's template and tokenizer), default flags (context 131,072), two runs each. llama.cpp is its server image on
the same card over inclusionAI's GGUFs (`-c 8192`, `/completion`).

| t/s | prompt 4k | prompt 16k | prompt 32k | prompt 64k | decode conv | struct | prose |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| this pack | 16,385 | 10,112 | 5,869 | 2,578 | 369 | 342 | 370 |
| llama.cpp Q8_0 | | | | | 228 to 239 | | |
| llama.cpp Q4_K_M | | | | | 218 to 236 | | |

The same two prompts on both engines (1,800 and 6,153 tokens): this pack reads them at 13.0k and 14.1k t/s, llama.cpp
at 12.3k and 7.6k (Q8_0) or 11.1k (Q4_K_M).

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
| tok/s together | 369 | 603 | 937 | 1,315 | 1,671 | 2,053 | 2,485 |

- The together numbers count the wall time from the first request to the last one's end, prompts included. 64 slots
  give under 7 times one slot; where the rest goes has not been profiled.
- `--diag-batch-check` passes while every session runs every window. A session that sits a window out after a window
  of several rows comes back with a wrong KDA state: its commit reads rows of the shared scratch that the later window
  overwrote. Served decoding without a drafter runs one row a window, which is written in place.
- The RTX 5060 Ti gives other last bits than the RTX 5070 Ti from the same build (greedy output leaves the references at
  different near-ties); the cause has not been looked for.

## Open

- A batch window's rows of several per session kept past the next window (the batch check's sitting-out case), which
  the UBTree drafter will need.
- Experts off the card: the adapter opts into the dense stack's expert tier (RAM, a second card in `--gpu-mode peer`),
  but neither has been run on this model.
- Prompts of 32k and 128k against a reference; the UBTree drafter.
- For a short prompt the KDA layers are now the largest share of the time.
