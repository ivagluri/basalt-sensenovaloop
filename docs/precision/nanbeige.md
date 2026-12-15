# Nanbeige 4.3 3B precision

Use Nanbeige's own [Q6_K GGUF weights](../models/nanbeige.md#build-and-convert) for 4.3. In the 20-chunk BOS
screen below they stay within the error bars of our Q8_0 (KLD 0.0146 against 0.0110) at 3.9 GiB instead of 4.6.
Their Q4_K_M is the small tier (KLD 0.083 at 3.2 GiB). Rounding BF16 straight to NVFP4 loses far more (0.226), and
calibration cannot close that gap: Nanbeige trained its 4- and 6-bit tiers for their grids, and round-to-nearest from
BF16 is not what they ship. The 100-chunk check and the full [chat quality suite](quality-suite.md) are pending.
These measurements cover 4.3 only.

All packs use BF16 embeddings, F32 norm weights and FP16 KV. The Q8_0 and NVFP4 packs keep a Q8_0 head; the GGUF tiers
keep the GGUF's (Q8_0 in Q6_K, Q6_K in Q4_K_M). Each of the 22 stored layers runs twice, and the two passes read the
same quantized weights. Output RMSNorm rounds the first pass's residual to BF16 before layer zero runs again. On disk:
Q8_0 4.594 GiB, Q6_K 3.932 GiB, FFN-only NVFP4 3.581 GiB, Q4_K_M 3.182 GiB, full NVFP4 3.129 GiB.

## Nanbeige's quantized tiers

Nanbeige's [GGUF repository](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/tree/fe50591c889c2beeb957f0bc39a9bec23783846f)
ships Q6_K and Q4_K_M made with quantization-aware distillation and RL (QAD + RL-QAT) and per-layer mixed precision:
Q4_K_M keeps most attention in Q6_K or Q8_0 and layer 1's `ffn_down` in Q8_0, and Q6_K keeps seven layers' attention in
Q8_0. The [INT4 checkpoint](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-INT4/tree/d2c7a54be718722cdf961401321c10e4df7423c7)
is trained the same way (asymmetric INT4 in groups of 32; INT8 for ten layers' attention and layer 1's down projection). All of these export weights
with scales folded into the RMSNorm weights, so most of their norms and projections differ from the BF16 checkpoint's by
40% to 160% (relative L2) while computing nearly the same function: the GGUF's Q8_0 alone scores KLD 0.008 below.

Basalt reads the GGUF blocks as stored (`convert.py --graft-gguf`). Same rows, reference and setup as the
[WikiText-2 check](#wikitext-2-quick-check), BOS input, a build of this change:

| Pack | Mean KLD | Top-1 agreement (%) | PPL / stored BF16 | Decode conv tok/s |
| --- | ---: | ---: | ---: | ---: |
| Q8_0 (BF16 rounded) | 0.0110 ± 0.0029 | 95.55 ± 0.27 | 1.028 ± 0.005 | 85 |
| Q6_K (Nanbeige) | 0.0146 ± 0.0022 | 95.37 ± 0.31 | 1.035 ± 0.005 | 115 |
| Q4_K_M (Nanbeige) | 0.0832 ± 0.0087 | 88.53 ± 0.37 | 1.023 ± 0.012 | 149 |
| Full NVFP4 (BF16 rounded) | 0.2256 ± 0.0160 | 80.12 ± 0.74 | 1.023 ± 0.016 | 164 |

Decode is the `basalt-bench` conv fixture with one session, at 300 W ([execution](../models/nanbeige.md#execution)).
The K-quant decode windows run on MMVQ. On MMQ, which prompt chunks still use, the gate gave 0.0141 ± 0.0020 (Q6_K) and
0.0797 ± 0.0083 (Q4_K_M); the paired change from MMQ to MMVQ is +0.0005 ± 0.0009 and +0.0035 ± 0.0016.

### Why rounding BF16 to 4 bits loses more

Replaying each weight set in the BF16 Transformers model (BF16 activations, no KV rounding) on the same BOS rows, against
that model's own output, separates the weights from the engine. The GGUF q and k rows are put back in checkpoint order
first (llama.cpp's converter interleaves each head's rotary halves).

| Weights | Mean KLD | Top-1 agreement (%) | PPL / BF16 |
| --- | ---: | ---: | ---: |
| GGUF Q8_0 (Nanbeige) | 0.0083 ± 0.0019 | 96.84 ± 0.29 | 1.004 ± 0.002 |
| GGUF Q6_K (Nanbeige) | 0.0153 ± 0.0029 | 95.76 ± 0.32 | 1.010 ± 0.004 |
| GGUF Q4_K_M (Nanbeige) | 0.0795 ± 0.0085 | 88.67 ± 0.38 | 1.000 ± 0.012 |
| INT4 (Nanbeige) | 0.0870 ± 0.0063 | 87.24 ± 0.54 | 0.940 ± 0.011 |
| INT4, then NVFP4 | 0.1662 ± 0.0127 | 82.20 ± 0.73 | 0.920 ± 0.017 |
| Q4_K_M, then NVFP4 | 0.1923 ± 0.0142 | 82.10 ± 0.72 | 1.016 ± 0.017 |
| BF16 to NVFP4 (the converter's rounding) | 0.1976 ± 0.0126 | 80.98 ± 0.80 | 1.011 ± 0.019 |

The replayed NVFP4 (0.198) is close to the engine's (0.226), with the same 0.081 relative weight error in every
projection, so the conversion is sound: this model is unusually sensitive to 4-bit rounding, likely because the loop
reads every weight twice. Even the trained 4-bit tiers sit near 0.08. Their weights fit their own grids only:
rounding them again to NVFP4 lands back at 0.17 to 0.19. The INT4 checkpoint's lower WikiText perplexity also shows the
training moved the model, so part of every trained tier's KLD is intended drift, not rounding error. A GPTQ-calibrated
NVFP4 run was stopped unfinished. Even if GPTQ removed half of round-to-nearest's KLD (untested here), it would stay
above Q4_K_M at a similar size.

## WikiText-2 quick check

The packs rounded from BF16. Basalt `e9e18a28d`, RTX 5070 Ti (300 W), single GPU, CUDA 13.4. Reference and conversions use
[Nanbeige4.3-3B at 2840e39](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/tree/2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12).
The reference uses the checkpoint's BF16 forward pass with eager attention, PyTorch 2.8.0 and
Transformers 4.51.1. Each run scores 5,100 rows through the [decode gate](quality.md#wikitext-kld).
Errors are one bootstrap standard error across 10,000 resamples of 20 whole chunks (seed 43).

| Input | Projections | Mean KLD | Top-1 agreement (%) | PPL | PPL / stored BF16 |
| --- | --- | ---: | ---: | ---: | ---: |
| Raw | Q8_0 | 0.0499 ± 0.0334 | 92.55 ± 1.85 | 52.07 | 1.050 ± 0.040 |
| Raw | FFN NVFP4 | 0.4168 ± 0.1736 | 76.24 ± 3.20 | 66.32 | 1.337 ± 0.198 |
| Raw | Full NVFP4 | 0.5642 ± 0.1774 | 70.53 ± 3.33 | 60.84 | 1.227 ± 0.205 |
| BOS | Q8_0 | 0.0110 ± 0.0029 | 95.55 ± 0.27 | 38.89 | 1.028 ± 0.005 |
| BOS | FFN NVFP4 | 0.1432 ± 0.0115 | 84.80 ± 0.62 | 40.51 | 1.070 ± 0.017 |
| BOS | Full NVFP4 | 0.2256 ± 0.0160 | 80.12 ± 0.74 | 38.73 | 1.023 ± 0.016 |

Raw uses the first 20 consecutive 512-token chunks of the joined WikiText-2 raw test text without
special tokens. Chunk 14 (zero-based) accounts for about 70% of raw Q8_0 KLD. On a four-chunk
diagnostic, BF16 itself diverged there between full forward and a cached 256-token prefix (KLD 2.21).
Chunks 14 and 18 contributed most of both NVFP4 variants' raw log perplexity increase.

For a sensitivity check the BOS run replaced only the first token of each chunk with ID 166100,
preserving the scored text. On these rows full NVFP4 lost 15.43 ± 0.66 percentage points of top-1
agreement versus Q8_0, and FFN-only lost 10.75 ± 0.52 (paired). Replaying the unpacked full NVFP4
weights in Transformers on BOS chunks 0, 9, 11 and 14 also gave substantial KLD (0.118 to 0.368).

The reference file clips log probabilities at the row maximum minus 16 before encoding them.
Stored BF16 PPL is 49.60 raw and 37.85 with BOS. Direct BF16 PPL before clipping is 50.20 and 38.56.
The small BOS PPL differences alone give a misleading impression of full NVFP4 fidelity.

Run each pack against each corresponding reference with
`bin/basalt-bench --model PACK --kld 20 --kld-base BASE --logs DIR`. Reference SHA-256 values
are `fe255a9d9a4a474ef7a5a1e059c03ed4aa3dc1380f5fc627ff14eb46d390c1a7` (raw)
and `43b3241cb217b172572790dc04209d8af23d5b0a61ff07130061150b5e95d123` (BOS).
