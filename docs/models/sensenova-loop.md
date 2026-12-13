# SenseNova-Loop-9B (in progress)

A dense model with a loop (`sensenova_loop`). Runs with the same command as any model: `basalt serve PACK`. Status: it is
ported onto Basalt's current stack as a variant of the `qwen35` adapter, but **this port has not yet been built or run on a
GPU**. The measurements below are from the fork's earlier build (`ivagluri/basalt-sensenovaloop` at `81b457d8`, before the
port), and are to be repeated on this one. There is no published pack.

## Pack

Build it from the BF16 checkpoint ([sensenova/SenseNova-Loop-9B](https://huggingface.co/sensenova/SenseNova-Loop-9B),
Apache-2.0, revision `3cc220e9`):

```sh
python3 tools/convert/convert.py --checkpoint SenseNova-Loop-9B --head q8 \
    --name "SenseNova-Loop-9B Q8_0" --out SenseNova-Loop-9B-Q8_0.basalt
```

- Every projection (GDN, attention, MLP, the MTP layer and with `--head q8` the head) Q8_0 from BF16; without `--head`
  the head becomes FP8 rows with a scale per row.
- The hyper-connection routers FP32 as stored; GDN a / b and the token embedding BF16; norms F32 with the offset folded in.
- The loop, the hyper-connections and the YaRN rope from `config.json`, under the official GGUF's key names
  (`sensenova_loop.loop.*`, `sensenova_loop.mhc.*`, `sensenova_loop.rope.scaling.*`). `loop_gate` is not used at a fixed
  pass count and is left out. The converter refuses a layout the engine does not run: loop and hyper-connection spans
  that differ, more than two streams, or per-token pass counts.
- The vision tower as for the 27B. About 10.9 GiB; the embedding (1.9 GiB) stays in page-locked RAM.

`--drafter SenseNova-Loop-9B-DFlash2` adds the official DFlash 2 drafter
([sensenova/SenseNova-Loop-9B-DFlash2](https://huggingface.co/sensenova/SenseNova-Loop-9B-DFlash2), revision `02eb882d`)
as `dflash.*` tensors, its projections Q8_0: a 12.0 GiB pack. Its target layers are layer visits (3, 27, 51 and 54 of
56), its fifth feature the target's final normed rows (`sensenova_loop.dflash.feature.final_norm`), and its last layer
attends the whole context (`sensenova_loop.dflash.full_attention_layers`).

## Architecture

Code in `src/models/sensenova_loop`: the metadata and the layer plan. The `qwen35` adapter loads and runs it
(`qwen35::Variant`) on the shared dense stack (`src/dense`).

- **Layers:** 32 stored, hidden 4096, FFN 12288; 3 gated delta-net layers to 1 gated attention layer (16 query heads, 4 KV
  heads of 256; GDN 16 key and 32 value heads of 128).
- **Loop:** layers 0 to 3, then 4 to 27 twice, then 28 to 31: 56 layer visits a token. Each visit keeps its own KV cells (14
  attention visits) and recurrent state (42 GDN visits); the weights are shared. `dense::Geometry::physical` maps a visit
  to its stored layer.
- **Hyper-connections:** two residual streams over layers 4 to 27, opened from the residual at layer 4 and closed into their
  mean at layer 27 on each visit. Each sublayer's FP32 router reads the RMS-normalised streams and gives the branch weights,
  the output weights and a 2x2 mix from 20 rounds of log-space Sinkhorn (`kernels::hc2_pre`, `hc2_merge`, with the
  reference's BF16 roundings).
- **Rope:** interleaved M-RoPE over 64 of the 256 head dims, YaRN factor 2 over an original 262,144 at every position, as
  the checkpoint is configured: up to 524,288 positions.
- **Tokenizer:** the Qwen vocabulary with Qwen2 / Qwen3's pre-tokenizer split (`qwen2`: combining marks are not joined to
  letters), as the checkpoint's `tokenizer.json` gives it.
- **Chat:** the Qwen dialect without what the checkpoint's template lacks: thinking is on or off (`enable_thinking`), with
  no effort levels and no switch that keeps earlier turns' thinking (`serve/models/sensenova_loop.py`).

## Cards

One card. A second card in either `gpu-mode` is refused: the loop's layers run twice, so a cut or a prompt stage would
need some layers on both cards.

## Drafting

The checkpoint's MTP layer, on by default with `--spec 3`. Each MTP draft reads the whole head, and past the second
position few drafts are kept; on an RTX 5070 Ti (Q8_0 pack, greedy, 128 tokens after a 49-token coding prompt, through
the server): `--spec 4` 1.47 s, `--spec 3` 1.53 s, `--spec 2` 1.69 s, `--spec 0` 2.82 s. Drafted output is plain
decoding's, token for token. `basalt-bench --seed 1 -r 2` with `--spec 3`: conv 82, struct 106, prose 71 tokens/s
(drafts kept 56%, 88%, 42%), against the fork's earlier build on the same pack 77, 106 and 68.

With the DFlash 2 drafter in the pack, that drafter instead, on by default with `--spec 16` as for the 27B. It runs on
the dense stack's block drafter with two additions any drafter may use: the final normed rows as a last feature, and a
window per layer (a full-attention layer's is the context's length). A conversation restored from a checkpoint keeps
the last 2,304 cells of that layer's context, as of the others, until it grows again. On an RTX 5070 Ti (Q8_0, greedy,
256 tokens through the server): 1.63 s after a 49-token coding prompt (157 tokens/s) and 1.14 s after a 4,757-token
one, its prompt read from the cache (225 tokens/s), against about 5.6 s without drafting; the fork's earlier build took
1.56 s and 1.22 s. Drafted output is
plain decoding's, token for token, on eight chat prompts with thinking on and off.

With `--kv nvfp4 --max-context 131072` (the context fits the 16 GB card beside the drafter), greedy, 256 tokens, each
prompt read fresh (the server's own rates): 170 tokens/s after 49 tokens; 4,401 tokens/s reading 4,757 and 254
generating; 4,165 reading 21,851 and 142 generating (the fork's earlier build: 164, 210 and 152). `--spec 8` gives
176, 226 and 144. The same 21,851-token conversation continued from the prompt cache generates at 113 (drafts kept 32%
against 44%): restored, the full-attention layer reads only the last 2,304 cells, as above.

## Measured

On an RTX 5070 Ti (Linux, CUDA 13.4), the Q8_0 pack:

- Greedy tokens against the BF16 reference (transformers 5.18 and the checkpoint's own remote code, on the CPU): on a
  49-token coding prompt all 48 generated tokens match, with `--kv fp16` and `--kv int8`. On a 1,500-token prompt of
  raw text they part at the fourth token, where the reference's top two are 0.13 nats apart (" of" -1.716, " and"
  -1.841).
- `--kv fp16` and `--kv int8` give the same 128 tokens on a 4,757-token prompt; on the 1,500-token prompt they part
  after about 35 tokens, at the choice of the next item in a list of pictures. KL divergence on the 2-chunk base: int8
  0.0036 (same top-1 97.65%), nvfp4 0.0103 (95.49%), as the fork's earlier build had them.
- A prompt reads at about 4,000 tokens/s (16,384 tokens: 4,025 without drafting, 3,932 with); decoding without
  drafting at 46 tokens/s (Q8_0 reads about 13.8 GB a token).
- Six requests at once (one of 2,094 prompt tokens, thinking on in two) give each request's own greedy text, with and
  without drafting: 216 tokens/s in all with `--spec 3`, 159 with `--spec 0`.

Quality against BF16 (wikitext-2 test, 512-token chunks, two chunks: a first look, not the gate's 100):

| Pack | Size | PPL (base 11.922) | Mean KLD | Same top-1 |
| --- | --- | --- | --- | --- |
| Q8_0 from BF16 (`--head q8`) | 10.9 GiB | 11.912 | 0.0032 | 98.24% |
| [Kaleto/SenseNova-Loop-9B-NVFP4-MLP](https://huggingface.co/Kaleto/SenseNova-Loop-9B-NVFP4-MLP), converted as it is | 8.2 GiB | 11.956 | 0.0905 | 87.45% |
| [Kaleto/SenseNova-Loop-9B-NVFP4](https://huggingface.co/Kaleto/SenseNova-Loop-9B-NVFP4), converted as it is | 7.2 GiB | 12.097 | 0.1396 | 86.67% |

## Open

- DFlash 2 after a long prompt is 6.6% slower on upstream main `cf9bae44c` than on the earlier base (`ecbc548c4`):
  RTX 5070 Ti, Q8_0 + DFlash 2, `long5000.ids` (4,757 tokens), 256 tokens greedy at `--spec 8`: 1,313 ms against 1,232
  (three runs each, within 0.5%). The output is the same and a window costs the same (draft 2.7 ms, verify 23 ms); the
  drafter's drafts are kept less often, 208 of 357 against 213 of 329, so 51 windows against 47. After the 49-token
  `code.ids` the two are level (62 windows against 61). Not found yet; a guess is the BF16 prompt path of upstream's GDN
  recurrence (conv fused in) moving the features the drafter reads from the prompt. The KLD gate moved the other way
  (0.00352 against 0.00361, top-1 98.63% against 97.65%).

## Not checked yet

- A `qwen35` pack before and after, unchanged in tokens and speed (the shared changes are meant to be inert for it).
- The refusal of a second card (measured on a one-card machine).
- Images and video against the reference: with `--vision dynamic` a photo is described correctly, but no tokens are
  compared.
