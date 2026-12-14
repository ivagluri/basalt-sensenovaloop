# LFM3-VL-2B

LiquidAI's small vision-language model (`lfm3`), on the shared dense stack. It runs with the same command as any model:
`basalt serve PACK` (`vision: dynamic` for images and video). It reads text, images and video on one card, with up to 64
conversations at once. There is no published pack. The same engine model runs the rest of the LFM3 family (LFM3-1.7B,
LFM3-Omni-2B and LFM3-Audio-2B; see [The LFM3 family](#the-lfm3-family)).

## Pack

Build it from the BF16 checkpoint ([LiquidAI/LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B)):

```sh
python3 tools/convert/convert.py --checkpoint LFM3-VL-2B --name "LFM3-VL-2B" --out LFM3-VL-2B-Q8_0.basalt
```

- Every projection is Q8_0 from BF16, the tied head included. `--mlp-nvfp4` makes the MLP NVFP4, and `--head nvfp4` does
  the same for the head.
- The per-head sigmoid gate (`gate_proj`, one row a head) is folded into `attn_q` as the dense stack's `[query | gate]`
  rows: the head's gate row is repeated over its 128 rows.
- The conv kernels are F32 `[H][7]`. Norms are F32 as stored (plain RMS norms, with no offset).
- The vision tower and projector go to `vision/mmproj` as a clip GGUF of projector type `lfm3_vl`. Its matrices are BF16,
  and its patch product, norms and conv kernels F32.
- Sizes: Q8_0 2.63 GiB, of which the vision tower is 0.36 GiB. The token embedding (0.49 GiB) stays in page-locked RAM.

## The LFM3 family

LiquidAI's other LFM3 checkpoints hold the same language model (24 layers of the same kinds and widths, the same
tokenizer), beside other parts. `convert.py --checkpoint` takes each of them as it takes LFM3-VL-2B
(`checkpoint_lfm3.LAYOUTS`): it converts the language model, and a vision tower where there is one.

| Checkpoint | Its language model | The pack | Input |
|---|---|---|---|
| [LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B) | `model.language_model.*` | text and `vision/mmproj` | text, images, video |
| [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) | `model.*` (alone) | text, 2.27 GiB | text |
| [LFM3-Omni-2B](https://huggingface.co/LiquidAI/LFM3-Omni-2B) | `model.language_model.*` | text and `vision/mmproj`, 2.63 GiB | text, images, video |
| [LFM3-Audio-2B](https://huggingface.co/LiquidAI/LFM3-Audio-2B) | `lfm.model.*` | text, 2.27 GiB | text |

- Omni's audio encoder, depth decoder and codec, and Audio's, are not converted: Basalt has no audio input or output, so
  these run as language models. Omni's vision tower is LFM3-VL's kind, and its config names no vision-start token (the
  converter takes `<|vision_start|>` from its tokenizer).
- Each pack carries its own chat template. Omni's turns thinking off unless asked; Audio's has no thinking switch (the
  model still thinks when the request asks for it).
- Checked against transformers' native `Lfm3ForCausalLM` on each checkpoint's language model (zero-tail rotary, FP32,
  no cache; the same script gives the LFM3-VL reference exactly): greedy Q8_0 64 of 64 tokens on a code prompt and 16 of
  16 after a 1,500-token prompt, for each. `--diag-batch-check` and the mixed-step check pass at 4 conversations; tool
  calls parse; Omni describes the 76-picture photo test (14.4 images/s at 16 at once on the 5070 Ti, its answers twice
  VL-2B's length), its 16-at-once answers the same as one at a time. Omni reads video as VL-2B does (the same 388-token clip; its
  description notes the motion VL-2B's leaves out).
- LFM3-1.7B on the 5070 Ti decodes and reads prompts as LFM3-VL-2B does (325-331 tok/s; 26,770 t/s at 16,384 tokens).

## Architecture

The code is in `src/models/lfm3`: the metadata and an adapter of its own. LFM3 has its own tokenizer, token names and tied
head. The `qwen35` loader (`qwen35::Loaded`) loads it onto the dense stack (`src/dense`).

- **Layers:** 24, hidden 2048, FFN 7680 (SwiGLU). There are three kinds:
  - 13 gated short convolutions, `out(C * conv7(B * x))` (`Mixer::ShortConv`, `kernels::short_conv`), each keeping its last
    6 inputs as state;
  - 6 layers of full attention;
  - 5 of attention over a 256-position sliding window.

  The attention layers have 16 query heads and 4 KV heads of 128, with q/k RMS norms and a per-head sigmoid gate.
- **Norms:** a sandwich around each sublayer: an input norm, and a norm on its output before the residual add
  (`post_mixer_norm`, `post_ffn_norm`).
- **Rope:** dims d and d + 64 are paired. On full-attention layers only the first 32 pairs turn, at the whole head's
  progression (θ^(-2i/128)), and the other 32 keep frequency 0: the checkpoint's `partial_rotary_factor` 0.5 as its own
  `modeling_lfm3.py` and Liquid's GGUF (`rope_freqs`) apply it (`RopeSpec::angles`, pack keys `lfm3.rope.angles` and
  `rope.angles_swa`). Windowed layers turn all 64. θ is 1e6 on full layers and 1e4 on windowed ones
  (`Geometry::rope_window`). transformers' native `lfm3` ignores the factor and turns every pair.
- **Windowed attention:** the layers keep every cell, as the full layers do, and attend over the last 256 positions
  (`Geometry::windows`). Ring buffers would save about 11 KiB a token per windowed layer; they are not built.
- **Tokenizer:** byte-level BPE with ignore_merges and the `lfm2` split (glm4's rules with case-blind contractions). The
  template opens with `<|startoftext|>`, which the dialect supplies as `bos_token`.
- **Chat:** the Qwen dialect (ChatML turns, `<tool_call><function=...>` calls), with thinking on or off and no effort
  levels (`serve/models/lfm3.py`).

## Vision

The tower is the encoder's gated-convolution tower (`src/vision/encoder_cuda.cu`, `gconv`), with its kernels in
`src/vision/vision_kernels.cu` (`gconv_*`). The projector file's type is `lfm3_vl`.

- **Input:** Qwen3-VL's preprocessing as is: smart resize to 32-pixel cells, mean and std 0.5, 16-pixel patches in 2 x 2
  merge order, and a picture's two temporal taps summed.
- **Tower:** 14 pre-norm layers at width 1024, each with a SwiGLU MLP (2560). There are two kinds:
  - 8 gated depthwise 3 x 3 convolutions over the patch grid in raster order, with zero padding;
  - 6 bidirectional attention layers: 16 query and 8 KV heads of 64, q/k RMS norms, and an axial 2D rotary (θ 1e6; patch
    row on dims 0-15 and 32-47, column on 16-31 and 48-63).
- **Projector:** a LayerNorm per patch, then each 2 x 2 block into one row, then linear + erf GELU + linear (4096, 4096,
  2048).
- **Positions:** an image's rows take one text position each, with no M-RoPE (`Geometry::grid_positions` false).
- **Video:** groups of two frames, as Qwen3-VL's processor writes them: `<t seconds><|vision_start|>` + rows +
  `<|vision_end|>`. It needs the FFmpeg libraries at run time.

## Cards and slots

It runs on one card, with up to 64 conversations at once (`max-running`), their decode windows packed into batch windows:
- the short convolutions run each conversation's rows on its own history, and each keeps a window's inputs in its own
  buffer until the window's commit keeps the accepted rows (`kernels::short_conv_commit`);
- the windowed attention prepares each conversation's q and k into its own cells, then runs every conversation in one
  launch (`gqa_window_attn_segs`).

Both read cache and history addresses from the host, so a batch window is captured as a graph per set of conversations
(`batch_key_per_seg`). `--diag-batch-check` passes bitwise at 4 and 16 conversations, the mixed-step check too.

Drafting is refused (`--spec 0`). The KV cache is fp16 or int8 (`--kv nvfp4`, `k8v5` and `--kv-resident` are refused for
the windowed layers). A prompt chunk reads either on the prompt kernel (an int8 cache's tiles decoded to fp16 as they are
staged), at about the same speed: 30,266 t/s int8 against 29,971 fp16 at 4,096 tokens, 17,936 against 19,757 at 65,536.

Decode windows read the Q8_0 matrices and the head from copies in Q8 planes on the window gemm (`Options::decode_planes`,
made at load), as the routed-expert models' dense matrices: about 1.5 GiB more VRAM, decode at about 330 rather than 275
tok/s, and KLD lower (the window gemm keeps the activations wider than MMQ's 8-bit rounding).

## Measurements

These are 2026-12-13 runs of the `lfm3` branch on the 5060 Ti (180 W limit) and 5070 Ti (300 W limit). The references use
transformers 5.27.1's native `lfm3_vl` in FP32 on the CPU, with its full-attention layers' rotary patched to the
checkpoint's zero-tail rule: its logits then equal the checkpoint's own remote code exactly (written for 5.21, that code
loops on one token under 5.27's cache, so it cannot generate).

- **Greedy text (Q8_0):** 64 of 64 tokens on a code prompt match the reference's uncached forward; after a 1,500-token
  prompt, 48 of 48 (40 before the prompt kernel took the windowed layers, up to a near-tie with a top-2 gap of 0.19). transformers' cached `generate()` drifts once a prompt passes the
  256-position window, so use the uncached forward as the reference.
- **Quality:** on 20 chunks of wikitext against the BF16 reference (5060 Ti; decode speed from the 5070 Ti):

  | Pack | KLD | Same top-1 | PPL vs BF16 | Decode, 256 tokens |
  |---|---|---|---|---|
  | Q8_0 | 0.00240 | 97.3% | -0.8% | 335 tok/s (512 tokens) |
  | Q8_0, before decode read Q8 planes | 0.00365 | 96.4% | -0.4% | 279 tok/s |
  | NVFP4 MLP | 0.100 | 81.6% | -0.2% | 438 tok/s |
  | NVFP4 MLP + head | 0.110 | 80.8% | -1.2% | 468 tok/s |
  | Liquid's QAD Q4_0 GGUF, every projection 4-bit (as Q8_0 blocks, exact) | 0.141 | 78.8% | +0.6% | |
  | Liquid's Q8_0 GGUF (as a pack) | 0.00332 | 96.7% | -0.4% | |

  The QAD and Liquid Q8_0 rows were measured before decode read Q8 planes (the NVFP4 packs then: KLD 0.104 and 0.114,
  391 and 416 tok/s).

  llama.cpp b12004 on Liquid's Q8_0 GGUF scores KLD 0.0032 (same top-1 96.5%) on the same base.

  The NVFP4 MLP is plain round-to-nearest. Liquid's own NVFP4 checkpoint (NVIDIA Model Optimizer, MLP only) is too: its
  MLP weights are as far from BF16 as ours (relative error 0.095 on every tensor checked), and it adds 4-bit activations.
  Its GGUF needs llama.cpp b12088 or newer (b12004 gives KLD 7.1, NaN on the CPU). Liquid's quantization-aware distilled
  Q4_0 is further from BF16 than the NVFP4 MLP pack. Liquid publishes no NVFP4 quality numbers.
- **One stream** (`basalt-bench -t conv,struct,prose -p 512,4096,16384,65536 -r 3`, fp16 cache, 5070 Ti at 300 W, Q8_0,
  mean of 3), against llama.cpp b12004's `llama-bench` on Liquid's Q8_0 GGUF (flash attention, warm mean of 5):

  | Test | Basalt | Basalt, `--prompt-cache 0` | llama.cpp |
  |---|---|---|---|
  | Prompt 512 | 11,408 t/s | 29,778 t/s | 28,465 t/s |
  | Prompt 4,096 | 29,971 t/s | 33,392 t/s | 29,690 t/s |
  | Prompt 16,384 | 26,741 t/s | 29,732 t/s | 27,003 t/s |
  | Prompt 65,536 | 19,757 t/s | 21,222 t/s | |
  | Decode | 325-332 tok/s (conv, struct, prose: 700 to 8,192 tokens each) | the same | 337 tok/s (tg128) |

  llama-bench times the forward pass alone. basalt-bench's engine runs one slot, and a one-slot server first parks the
  outgoing conversation in RAM so its next turn can resume (about 8 ms for a 536-token one); a server of two slots or more
  does not (`--max-running 2`: pp512 25,524 t/s, every run). A request also takes a turn checkpoint (the prompt cache, on
  by default): the prompt read to its last turn boundary, the convolutions' state saved, then the few tokens after it as
  a second chunk, about 3 ms at 512 tokens; `--prompt-cache 0` leaves both out.

  Before the performance pass: prompt 13,400 / 19,505 / 16,336 / 10,234 t/s and decode 270-275 tok/s (int8 cache, one
  cold run). The pass:
  - the windowed and full attention layers read a prompt chunk on the fp16 prompt kernel (`gqa_prompt_attn_window`,
    width 128 with a sliding window) in place of the window kernels 128 rows at a time;
  - a long short-convolution run computes every row at once (`short_conv`, bitwise the row-by-row kernel);
  - decode reads Q8 planes (above).
- **Image embeddings** against the reference on a 512 x 384 picture:
  - mean cosine similarity 0.99991, relative L2 1.1% (bf16 activations);
  - on a 512 x 512 photo, 0.9998.
- **Greedy image descriptions** match the reference word for word on the photos checked. Where they differ, it is at a
  near-tie: a top-2 log-probability gap of 0.06 to 0.14.
- **Photo test:** 76 images, a one-sentence description each, about 207 prompt and 23 answer tokens, 5070 Ti, Q8_0:

  | Engine | GPU | One at a time | 16 at once |
  |---|---|---|---|
  | Basalt, 16 slots | 5070 Ti | 10.4 img/s | 32.1 img/s |
  | Basalt, 16 slots (before the performance pass) | 5070 Ti | 9.2 img/s | 28.6 img/s |
  | Basalt, 16 slots | 5060 Ti | 5.8 img/s | 18.8 img/s |
  | Basalt, one slot (before batch windows) | 5070 Ti | 9.2 img/s | 9.4 img/s |
  | llama.cpp (b12004, Q8_0 + BF16 mmproj) | 5070 Ti | 8.2 img/s | 16.3 img/s |

  With 16 slots, the 76 answers at 16 at once are the same as one at a time, word for word. After the performance pass,
  51 of 76 answers are word for word the ones before it and 64 start with the same five words. The two engines agree on the
  first five words for 55 of 76 pictures (before the rotary fix).
