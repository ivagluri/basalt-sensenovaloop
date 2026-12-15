# Nanbeige 4.3 and 4.2 3B

Experimental single-GPU text adapter for the BF16 chat checkpoints
[Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) and
[Nanbeige4.2-3B](https://huggingface.co/Nanbeige/Nanbeige4.2-3B).
For 4.3, use Nanbeige's own Q6_K weights (near Q8_0's quality, 35% faster decode) or Q4_K_M for the small tier.
Rounding BF16 to NVFP4 loses far more top-1 agreement ([precision](../precision/nanbeige.md)). Only 4.3 has run on GPU.

## Build and convert

Use a separate build directory for the model. The converter reads the physical layer count from the raw config.

```sh
cmake -S . -B build-nanbeige -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=nanbeige
cmake --build build-nanbeige -j
hf download Nanbeige/Nanbeige4.3-3B --revision 2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12 --local-dir models/Nanbeige4.3-3B
python3 tools/convert/convert.py --checkpoint models/Nanbeige4.3-3B --out models/Nanbeige4.3-3B-Q8.basalt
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

`--graft-gguf` takes the Q8_0 pack as the base and replaces every layer tensor, the output norm and the head with the
GGUF's blocks as stored, a few seconds' work. Nanbeige trained these tiers for their K-quant grids and folded scales into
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
The adapter uses the checkpoint's chat template, Metaspace BPE and XML tool syntax. No drafter or vision tower yet.

Q4_K, Q5_K and Q6_K projections run on llama.cpp's MMVQ in decode windows (`native_mmvq` on q8_1 activations) and on
MMQ in prompt chunks. Q8_0 projections run on MMQ in both. One-session decode on an RTX 5070 Ti at 300 W
(`basalt-bench`, conv / struct tok/s):

| Pack | MMQ decode | MMVQ decode | Weights read per token | Prefill 16k t/s |
| --- | ---: | ---: | ---: | ---: |
| Q8_0 | 85 / 78 | - | 7.23 GB | 4,171 |
| Q6_K | 87 / 79 | 115 / 103 | 5.81 GB | 3,590 |
| Q4_K_M | 115 / 103 | 149 / 130 | 4.32 GB | 3,984 |
| NVFP4 | - | - | 4.08 GB | 6,153 |

NVFP4 decodes at 164 / 139 on the window GEMM. On MMVQ the K-quants read their weights at 644 to 668 GB/s, as NVFP4
does (669); on MMQ they reached about 500. MMVQ's time grows with the window's rows: for a 10752 x 3072 Q4_K matrix it
takes 13.3 us for one row, 24.5 us for three and 62.8 us for eight, against 24.1 us for MMQ's eight-row tile
(`dense_window_bench`, weights warm in L2). One-session decode reads one row per window, but drafted verify windows and
batched sessions read more, so the routing needs measuring again when a drafter lands. Every window size runs the same
kernel, which keeps a session's tokens identical however many sessions share the window.

## 4.3 smoke checks

Q8_0 matched the BF16 reference for the first 32 greedy tokens of `conv.ids` on a 5070 Ti.
On a 5060 Ti, the engine returned the exact requested code from one 20,346-token prompt.
This leaves the maximum usable length untested. The server passed concurrent constrained tool calls,
including forced enums, and the two- and four-slot batch identity checks. The Q6_K and Q4_K_M packs passed the
batch identity check at 2, 4, 8 and 16 slots (64 tokens per slot).

Resuming a cached prefix can change generation. In `prompt_cache_resume_drift_test.py`, five requests
reused 3,374 tokens each. Four matched the first token of full recomputation, with mean absolute
first-token log probability drift of 0.0166. The shared greedy prefixes covered 55 of 80 tokens.
