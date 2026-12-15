# Nanbeige 4.3 and 4.2 3B

Experimental single-GPU text adapter for the BF16 chat checkpoints
[Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) and
[Nanbeige4.2-3B](https://huggingface.co/Nanbeige/Nanbeige4.2-3B).
For 4.3, use Nanbeige's own Q6_K weights (near Q8_0's quality, 20% smaller) or Q4_K_M for the small tier, with
Nanbeige's DFlash 2 block drafter.
Rounding BF16 to NVFP4 loses far more top-1 agreement ([precision](../precision/nanbeige.md)). Only 4.3 has run on GPU.

## Build and convert

Use a separate build directory for the model. The converter reads the physical layer count from the raw config.

```sh
cmake -S . -B build-nanbeige -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=nanbeige
cmake --build build-nanbeige -j
hf download Nanbeige/Nanbeige4.3-3B --revision 2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12 --local-dir models/Nanbeige4.3-3B
hf download Nanbeige/Nanbeige4.3-3B-Dflash2 --revision 0cf2149218bd5ea806c0e7c0760b146b036bd2c4 --local-dir models/Nanbeige4.3-3B-Dflash2
python3 tools/convert/convert.py --checkpoint models/Nanbeige4.3-3B --drafter models/Nanbeige4.3-3B-Dflash2 \
    --out models/Nanbeige4.3-3B-Q8.basalt
python3 tools/convert/convert.py --checkpoint models/Nanbeige4.3-3B --nvfp4 --out models/Nanbeige4.3-3B-NVFP4.basalt
python3 tools/convert/convert.py --checkpoint models/Nanbeige4.3-3B --mlp-nvfp4 --out models/Nanbeige4.3-3B-MLP-NVFP4.basalt
hf download Nanbeige/Nanbeige4.3-3B-GGUF --revision fe50591c889c2beeb957f0bc39a9bec23783846f \
    --include "*Q6_K.gguf" "*Q4_K_M.gguf" --local-dir models/Nanbeige4.3-3B-GGUF
python3 tools/convert/convert.py --graft-gguf models/Nanbeige4.3-3B-GGUF/Nanbeige4.3-3B-Q6_K.gguf \
    --base models/Nanbeige4.3-3B-Q8.basalt --out models/Nanbeige4.3-3B-Q6_K.basalt
python3 tools/convert/convert.py --graft-gguf models/Nanbeige4.3-3B-GGUF/Nanbeige4.3-3B-Q4_K_M.gguf \
    --base models/Nanbeige4.3-3B-Q8.basalt --out models/Nanbeige4.3-3B-Q4_K_M.basalt
bin/basalt --model models/Nanbeige4.3-3B-Q6_K.basalt --tokens-file data/bench/nanbeige/conv.ids --max-new 32 --stop-eos
```

`--drafter` adds the block drafter (five full-attention layers reading target layer visits 1, 10, 22, 32 and 40, its
projections Q8_0, 0.94 GiB); leave it out for a pack without one. `--graft-gguf` takes the Q8_0 pack as the base and
replaces every layer tensor, the output norm and the head with the GGUF's blocks as stored, a few seconds' work; the
drafter comes along from the base. Nanbeige trained these tiers for their K-quant grids and folded scales into
the norm weights, so the norms come from the GGUF too. llama.cpp's converter interleaves the rotary halves of each q and
k head; the graft puts those rows back in checkpoint order (whole rows, so the blocks are unchanged). The token
embedding stays the base pack's BF16 rows: Nanbeige did not retrain it, and the engine reads BF16 embeddings.

The Q8_0 control and NVFP4 candidates keep BF16 embeddings, F32 norms and a Q8_0 output head.
`--nvfp4` rounds the seven projections per stored layer directly from BF16.
`--mlp-nvfp4` rounds only gate, up and down to NVFP4 and keeps attention Q8_0.
Compare the candidates with the [quality suite](../precision/quality-suite.md) against the same BF16
reference for each checkpoint before choosing a pack.

## Execution

The pack stores 22 dense layers. Both passes use the same positions, full causal attention and the same weights.
Each of the 44 visits owns its KV cells. The first pass ends with the shared output RMSNorm on every row.
The second pass starts with layer zero's usual input norm and ends with the output norm before the head.

4.3 uses rotary base 120,000,000 and a 524,288-token position limit. 4.2 uses 70,000,000 and 262,144.
Memory limits the usable context. FP16 KV alone needs 176 KiB per token, or 5.5 GiB at 32,768 tokens.
The adapter uses the checkpoint's chat template, Metaspace BPE and XML tool syntax. No vision tower.

With the drafter, each verify window holds the last accepted token and up to 7 drafts of an 8-token block; the engine
sizes each window by the drafts' joint chance. Projections of every type run on MMQ in decode windows and prompt
chunks; the K-quants read their blocks as stored. Decode on an RTX 5070 Ti at 300 W (`basalt-bench`, tok/s, the
engine's mean draft length in brackets):

| Pack | conv | struct | prose | conv, no drafter | Prefill 16k t/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | | | | 85 | 4,171 |
| Q6_K | 166 (4.8) | 600 (14.3) | 148 (3.7) | 87 | 3,590 |
| Q4_K_M | 214 (4.3) | 690 (14.3) | 187 (3.5) | 115 | 3,984 |
| NVFP4 | | | | 164 | 6,153 |

The drafted rows are two runs each, alternated (ABBA), within 1% of each other. Run on MMVQ (`native_mmvq`), the
K-quants decoded faster without the drafter (Q6_K 115, Q4_K_M 149) and on short drafted windows (Q6_K conv 179, prose
170), but slower on long ones (Q6_K struct 475, Q4_K_M 552): MMVQ's time grows with the window's rows. For a
10752 x 3072 Q4_K matrix it takes 13.3 us for one row, 24.5 us for three and 62.8 us for eight, against 24.1 us for
MMQ's eight-row tile (`dense_window_bench`, weights warm in L2). Choosing the kernel by window width would make a row's
numbers depend on the rows beside it, so every width runs MMQ.

## 4.3 smoke checks

Q8_0 matched the BF16 reference for the first 32 greedy tokens of `conv.ids` on a 5070 Ti.
On a 5060 Ti, the engine returned the exact requested code from one 20,346-token prompt.
This leaves the maximum usable length untested. The server passed concurrent constrained tool calls,
including forced enums, and the two- and four-slot batch identity checks. With the drafter, Q6_K's greedy output matched
decoding without it for 256 tokens of `conv.ids`, and the Q6_K and Q4_K_M packs passed the batch identity check at 2,
4, 8 and 16 slots (64 tokens per slot).

Resuming a cached prefix can change generation. In `prompt_cache_resume_drift_test.py`, five requests
reused 3,374 tokens each. Four matched the first token of full recomputation, with mean absolute
first-token log probability drift of 0.0166. The shared greedy prefixes covered 55 of 80 tokens.
