# Nanbeige 4.3 3B precision

Keep Q8_0 as the experimental [converter default](../models/nanbeige.md). Rounding just the FFN to
NVFP4 recovered some top-1 agreement over rounding all projections. Both lost substantial agreement
against BF16. This is a 20-chunk screening run. The 100-chunk check and the full
[chat quality suite](quality-suite.md) are pending. These measurements cover 4.3 only.

All three packs use BF16 embeddings, F32 norm weights, a Q8_0 head and FP16 KV. Each of the 22
stored layers runs twice. Output RMSNorm rounds the first pass's residual to BF16 before layer zero
runs again. The two passes read the same quantized weights. Q8_0 occupies 4.594 GiB on disk,
FFN-only NVFP4 3.581 GiB and full NVFP4 3.129 GiB.

## WikiText-2 quick check

Basalt `e9e18a28d`, RTX 5070 Ti (300 W), single GPU, CUDA 13.4. Reference and conversions use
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
