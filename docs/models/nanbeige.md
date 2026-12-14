# Nanbeige 4.3 and 4.2 3B

Experimental single-GPU text adapter for the BF16 chat checkpoints
[Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) and
[Nanbeige4.2-3B](https://huggingface.co/Nanbeige/Nanbeige4.2-3B).
Full conversion, GPU execution, generation quality and performance remain unverified.

## Build and convert

Use a separate build directory for the model. The converter reads the physical layer count from the raw config.

```sh
cmake -S . -B build-nanbeige -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=nanbeige
cmake --build build-nanbeige -j
hf download Nanbeige/Nanbeige4.3-3B --revision 2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12 --local-dir models/Nanbeige4.3-3B
python3 tools/convert/convert.py --checkpoint models/Nanbeige4.3-3B --out models/Nanbeige4.3-3B-Q8.basalt
python3 tools/convert/convert.py --checkpoint models/Nanbeige4.3-3B --nvfp4 --out models/Nanbeige4.3-3B-NVFP4.basalt
```

The Q8_0 control and NVFP4 candidate keep BF16 embeddings, F32 norms and a Q8_0 output head.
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
The adapter uses the checkpoint's chat template, Metaspace BPE and XML tool syntax. No drafter or vision tower.
