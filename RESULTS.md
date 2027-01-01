# Results

All numbers on one NVIDIA GeForce RTX 2080 Ti (Turing, sm_75, 11 GB), torch 2.15 + CUDA 13.2,
on a lab server with 8x RTX 2080 Ti. Timings are steady state (warm-up excluded).

## Why: bf16 on Turing is slower than fp32

`bench/baseline.py`, dense `a @ b`, TFLOPS:

| (M, K, N) | fp32 | fp16 (tensor cores) | bf16 |
|---|---|---|---|
| 4096, 4096, 4096 | 12.2 | 56.9 | 7.8 |
| 8192, 3072, 12288 | 13.4 | 55.4 | 7.6 |
| 16384, 5120, 5120 | 13.3 | 55.8 | 7.6 |

bf16 also loses its GEMV path at M = 2-32 (~4x slower than M = 1). Attention is worse:
torch has no fused bf16 attention kernel for sm_75, so SDPA runs the math path, which
materializes the S x S matrix (5 TFLOPS, 4-7 GB at 4-8k tokens, OOM at 16k).

## How

bf16 has 8 significand bits and fp16 has 11, so a bf16 value converts to fp16 exactly
if it is inside fp16's range. Each row (activations) and each output channel (weights)
gets an exact power-of-two scale that puts its max in [0.5, 1), the GEMM runs on fp16
tensor cores with fp32 accumulation, and the scales are undone in the epilogue. For
attention, Q is scaled by 2^a and K by 2^-a (logits unchanged) and V per head.

## Linear (`bench/linear.py --cool`)

TFLOPS, median of 3 runs, GPU cooled to 50 C before each measurement (see notes). "cuBLAS
path" = quantize + cuBLAS fp16 + epilogue, "fused" = one GEMM kernel (below), "tbf16" = the
default, fused from M = 256 rows up.

| (M, K, N) | torch bf16 | tbf16 cuBLAS path | tbf16 fused | tbf16 | speedup | fp16 ceiling |
|---|---|---|---|---|---|---|
| 4096, 4096, 4096 | 7.9 | 50.0 | 52.3 | 52.1 | 6.6x | 55.3 |
| 8192, 3072, 3072 | 7.9 | 48.9 | 50.5 | 50.8 | 6.4x | 54.3 |
| 8192, 3072, 12288 | 7.8 | 52.2 | 52.7 | 52.7 | 6.7x | 56.0 |
| 8192, 12288, 3072 | 7.8 | 50.5 | 52.2 | 52.1 | 6.6x | 55.3 |
| 16384, 5120, 5120 | 7.8 | 52.7 | 53.8 | 53.7 | 6.9x | 56.7 |
| 32760, 5120, 13824 | 6.2 | 53.0 | 54.0 | 53.8 | 8.7x | 54.3 |
| 512, 4096, 4096 | 7.7 | 50.8 | 53.4 | 53.2 | 7.0x | 55.5 |
| 64, 4096, 11008 | 6.9 | 29.7 | 18.6 | 30.7 | 4.4x | 29.5 |
| 1, 4096, 4096 | 0.46 | 0.47 | - | 0.47 | ~1x (memory bound) | 0.42 |

### Fused GEMM (`tbf16/csrc/gemm_sm75.cu`)

A pre-pass reads x once and writes each row's power-of-two scale (M floats). The GEMM loads
bf16 x tiles and fp16 W tiles with 16-byte loads into registers, converts x to fp16 with the
row scale on the way to shared memory (bit-identical to `quantize_rows`), and runs
`mma.m16n8k8` (fp32 accumulate) from `ldmatrix` fragments. No cp.async on sm_75, so it is
register-staged double buffering: two swizzled smem stages, one barrier per 32-wide k-tile,
next tile's loads issued a full k-tile before use. The epilogue applies `acc * sa * sb + bias`
in fp32 and writes bf16 once; no fp16 C, so its error is slightly lower than the cuBLAS path's
(1.65e-3 vs 1.70e-3 at 4096x3072x3072). Tiles: 128x256 (8 warps, 64x64 warp tiles) or 128x128
(4 warps, 2 blocks/SM), picked by wave count.

It is 1-5% faster than the cuBLAS path from M = 256 up (M sweep over LLM shapes: 1.03-1.66x,
the larger gains where cuBLAS's own heuristics dip at M = 256-1024) and slower below M = 128
(0.4-0.8x at M = 16-64: too few tiles, and cuBLAS uses sliced-K kernels there). It stays
3-6% under cuBLAS fp16 itself. Where that goes, from ablations at 16384x5120x5120:

| | TFLOPS |
|---|---|
| fused | 54.5 |
| without the bf16 -> fp16 conversion | +0.5 |
| without the row-scale pre-pass (0.30 ms, at DRAM bandwidth) | +1.0 (est.) |
| all CTAs load the same tiles (L2 hits only) | +2.0 |
| no global loads at all (constant operands) | 63 (also less power) |
| cuBLAS fp16 | 58.5 |

So the bf16 handling is nearly free; what is left is DRAM latency on the one-tile-deep
register pipeline and the extra read of x.

## Attention (`tests/test_attention.py`)

Forward, with the fused per-head amax and scale-cast kernels:

| (B, H, S, D) | torch bf16 | tbf16 | fp16 ceiling |
|---|---|---|---|
| 1, 24, 4096, 128 | 5.1 TFLOPS, 3.9 GB | 30.6 TFLOPS, 0.5 GB | 31.4 |
| 1, 12, 8192, 128 | 4.1 TFLOPS, 7.3 GB | 31.8 TFLOPS, 0.5 GB | 32.4 |
| 1, 24, 16384, 64 | OOM | 33.0 TFLOPS, 0.7 GB | 33.2 |
| 4, 32, 2048, 128 | 5.0 TFLOPS, 5.4 GB | 28.4 TFLOPS, 0.8 GB | 29.5 |

Forward + backward, causal (`tests/test_autograd.py`):

| (H, S, D) | torch bf16 | tbf16 |
|---|---|---|
| 16, 2048, 128 | 17.3 ms, 1.78 GB | 5.5 ms, 0.82 GB (3.2x) |
| 16, 4096, 64 | 52.6 ms, 4.78 GB | 7.6 ms, 0.82 GB (6.9x) |

## Accuracy

Relative error vs an fp64 reference from the same bf16 inputs (`tests/test_accuracy.py`):

| case | torch bf16 | naive `.half()` | tbf16 |
|---|---|---|---|
| gaussian | 1.66e-3 | 2.1e-4 | 1.70e-3 |
| outlier tokens x3e4 | 1.65e-3 | NaN/inf | 1.69e-3 |
| all x1e6 | 1.66e-3 | NaN/inf | 1.70e-3 |
| all x1e-8 | 1.66e-3 | 1.0 (underflow) | 1.70e-3 |

The error is the bf16 rounding of the output; tbf16 adds no measurable error of its own.

## Unmodified Hugging Face models (`bench/e2e_llm.py`)

`tbf16.convert(model)`, single 2080 Ti, prefill = one forward over the prompt.

**Gemma 3 4B** (`unsloth/gemma-3-4b-it`), the case where fp16 breaks:

| | prefill 512 | prefill 2048 | prefill 4096 | decode | KL vs fp32 (top-1 agree) |
|---|---|---|---|---|---|
| `model.half()` | | | | | NaN/inf logits |
| native bf16 | 478 ms | 2084 ms | OOM | 11.5 tok/s | 4.7e-4 (99.80%) |
| tbf16 | 144 ms | 484 ms | 1120 ms | 12.1 tok/s | 4.0e-4 (99.51%) |

Greedy generation identical to native bf16 over 128 tokens.

**Qwen3-1.7B**:

| | prefill 512 | 2048 | 4096 | 8192 | decode | peak @4096 |
|---|---|---|---|---|---|---|
| native bf16 | 214 ms | 1002 ms | 2455 ms | OOM | 17.9 tok/s | 6.61 GB |
| tbf16 | 87 ms | 202 ms | 423 ms | 982 ms | 18.7 tok/s | 4.30 GB |

**Gemma 3 1B**: prefill 1.3x / 3.1x / 3.3x / 4.0x at 512 / 2k / 4k / 8k tokens, decode
15.3 vs 14.9 tok/s.

KL vs fp32 for tbf16 is within run-to-run spread of native bf16 on all three models.

## Training (`bench/train_llm.py`, `tests/test_autograd.py`)

`tbf16.convert(model, train=True)`. Gradients (dX, dW, db, dQ, dK, dV, with GQA and
bool/float masks) match torch's bf16 autograd against an fp64 reference, including
gradients scaled by 1e-12 (fp16 would flush them to zero) and by 1e8. Linear fwd+bwd runs
at 48-50 TFLOPS against torch bf16's 8 (6.0-6.4x).

Recipes, same init and same batches, two runs at a time on the 2080 Tis
(raw data: `results/train_final.jsonl`):

- **bf16**: fp32 master weights + `torch.autocast(bf16)`, the usual bf16 mixed precision.
- **bf16+tbf16**: the same, after `tbf16.convert(model, train=True)`.
- **fp16-amp**: fp32 master + `autocast(fp16)` + `GradScaler`, the usual Turing recipe.

| task | bf16 | bf16+tbf16 | fp16-amp | fp32 | eval loss (bf16 / tbf16 / fp16) |
|---|---|---|---|---|---|
| 75M byte-level LM from scratch, 4 x 1024 tokens | 527 ms, 6.16 GB | 218 ms (2.4x), 3.35 GB | 142 ms, 3.27 GB | 347 ms | 1.8183 / 1.8167 / 1.8168 |
| LoRA r=16 all-linear, Qwen3-1.7B, 2 x 512, grad ckpt | 2251 ms | 862 ms (2.6x) | 530 ms | | 1.4524 / 1.4528 / 1.4523 |
| LoRA r=16 all-linear, Gemma 3 1B, 2 x 512, grad ckpt | 1323 ms | 868 ms (1.5x) | 639 ms, 2 skipped steps | | 1.7221 / 1.7223 / 1.7216 |

![from-scratch loss curves](docs/images/train_scratch.png)
![LoRA loss curves](docs/images/train_lora_qwen.png)

Honest reading: tbf16 gives bf16 training semantics (no loss scaling, no skipped steps, no
overflow) at 1.5-2.6x the speed of native bf16, with matching loss curves. When a model
trains fine in fp16 (both models above do at this scale), fp16 AMP is still 1.4-1.6x faster.
The gap is mostly host overhead: at these small batches the step is CPU bound on our lab server's
2.2 GHz Xeons (LoRA: 970 ms wall vs 563 ms of GPU kernels for tbf16, 551 vs 392 for fp16),
and tbf16 launches more kernels per layer. Larger batches shrink the gap.

What made the difference while building this:
- Attention backward must keep its tensors in `save_for_backward` (calling torch's
  efficient-attention ops directly). An earlier version kept an inner autograd graph on
  `ctx`, which activation checkpointing could not drop: ~0.7 GB leaked per step and each
  layer was recomputed twice (1118 -> 862 ms/step once fixed).
- Q/K/V and gate/up share one quantized copy of their input (3x/2x less memory for those
  saved activations).
- LoRA adapters (rank 16) are skinny GEMMs where torch's bf16 path is ~20x slower than it
  should be (`magma_sgemmEx`, ~115 ms/step). They now run as fp32 SGEMM.
- Caching frozen base weights in fp16 saved only ~7% for +3.2 GB, so it was dropped.

## Convolutions (`bench/conv.py`)

cuDNN has no fast bf16 convolution on sm_75 either. `tbf16/conv.py` uses the same trick as
the linear layers: a pow2 scale per output channel for the weight, one per sample for the
input, an fp16 cuDNN conv with fp32 accumulation, and one fused multiply-add back to bf16.
1x1 convs go through `scaled_linear`. Time in ms; error vs fp32 conv of the same bf16 inputs.

| conv (input) | bf16 | fp16 | fp32 | tbf16 | rel err tbf16 / bf16 |
|---|---|---|---|---|---|
| 2d 3x3 512ch, 128^2 (VAE) | 13.2 | 1.65 | 3.88 | 1.86 | 1.68e-3 / 1.66e-3 |
| 2d 3x3 256ch, 256^2 (VAE) | 11.0 | 1.92 | 4.03 | 2.27 | 1.67e-3 / 1.66e-3 |
| 2d 3x3 128ch, 512^2 (VAE) | 11.9 | 2.38 | 4.56 | 3.02 | 1.68e-3 / 1.66e-3 |
| 2d 1x1 2240->11200, 2x32^2 (Sana FFN) | 13.2 | 2.02 | 8.74 | 2.14 | 1.68e-3 / 1.66e-3 |
| 2d depthwise 3x3 11200ch, 2x32^2 (Sana FFN) | 0.62 | 0.42 | 0.60 | 0.97 | 1.69e-3 / 1.66e-3 |
| 3d 3x3x3 384ch, 6x60x104 (Wan VAE) | 41.3 | 5.73 | 24.2 | 6.03 | 1.68e-3 / 1.66e-3 |
| 3d 3x3x3 192ch, 6x240x416 (Wan VAE) | OOM | 26.1 | 138 | 39.7 | 1.67e-3 / - |
| 3d 3x3x3 96ch, 6x480x832 (Wan VAE) | OOM | 39.6 | 193 | 48.0 | 1.67e-3 / - |

bf16 convs are 6-8x slower than fp16, large bf16 Conv3d OOMs (5.8 GB requested at 96ch
6x480x832), and some bf16 convs have no cuDNN engine at all: Sana's DC-AE VAE fails with
"GET was unable to find an engine" on a 5x5 depthwise conv over a channels-last input.
`tests/test_conv.py` checks 1d/2d/3d, groups, strides, padding modes, channels-last,
subclasses with their own `forward` (Wan's causal conv), and inputs that overflow fp16.
Depthwise convs are memory bound and get slower (0.97 vs 0.62 ms). They are still
converted because the native bf16 path can fail outright.

## Diffusion models (`bench/e2e_diffusion.py`)

diffusers 0.42.1, unmodified pipelines, `tbf16.convert(pipe)` (transformer and VAE). Same
prompt, seed and initial noise for every variant, 20 steps with CFG. The prompt is encoded
once and cached, so the text encoder never shares the GPU (UMT5-XXL runs on the CPU).
s/step is the median step after a warm-up step, decode time is after a warm-up decode,
and peak memory is `max_memory_allocated`. `fp16` loads the pipeline with
`torch_dtype=float16` (diffusers keeps its fp32 modules in fp32). The fp32 reference runs
on a second 2080 Ti, and its timings varied by up to 1.5x between runs.

**Wan2.1-T2V-1.3B** (`Wan-AI/Wan2.1-T2V-1.3B-Diffusers`, CFG 5 = two transformer passes per step):

| frames x H x W (tokens) | native bf16 | tbf16 | fp16 | fp32 | tbf16 vs native |
|---|---|---|---|---|---|
| 17x320x512 (3,200) | 3.72 s/step | 0.74 | 0.79 | 3.17 | 5.0x |
| 17x480x832 (7,800) | 15.2 | 2.71 | 2.51 | 10.9 | 5.6x |
| 33x480x832 (14,040) | OOM | 6.58 | 6.08 | 22.0 | native OOM |
| 81x480x832 (32,760, the default) | OOM | 28.9 | 27.9 | not run | native OOM |

Total for 20 steps + VAE decode, and peak memory:

| | native bf16 | tbf16 | fp16 | fp32 |
|---|---|---|---|---|
| 17x320x512 | 72.8 + 5.9 s, 7.5 GB | 15.2 + 1.3 s, 4.8 GB | 16.0 + 1.3 s, 4.6 GB | 60.5 + 4.4 s, 8.8 GB |
| 17x480x832 | 304 s + VAE OOM, 9.3 GB | 54.1 + 3.4 s, 7.6 GB | 50.4 + 3.2 s, 7.1 GB | 218 s + VAE OOM |
| 33x480x832 | OOM | 131 + 6.8 s, 7.6 GB | 122 + 6.1 s, 7.2 GB | 467 s + VAE OOM |
| 81x480x832 | OOM | 569 + 16.5 s, 7.7 GB | 563 + 14.8 s, 7.3 GB | |

The peaks are set by the VAE decode. Denoising alone peaks at 3.1 / 3.3 / 3.7 / 4.6 GB
with tbf16 (about fp16's) and 4.1 / 9.3 GB natively. Native bf16 attention is the S x S
math path, so it OOMs from 14k tokens. The native bf16 VAE (bf16 Conv3d) and the fp32 VAE
both OOM at 480x832. Those latents were decoded with an fp32 VAE on the CPU (~90 s for 17
frames) so they could still be compared.

Accuracy vs fp32. "One forward" is the transformer on identical inputs (captured from the
fp32 run at step 10), which the sampler does not amplify. PSNR/SSIM are over all decoded
frames after 20 steps:

| | one forward, rel err | 17x320x512 | 17x480x832 | 33x480x832 |
|---|---|---|---|---|
| native bf16 | 8.8e-3 | 26.5 dB / 0.953 | 29.6 dB / 0.967 | OOM |
| tbf16 | 8.9e-3 | 27.0 dB / 0.955 | 29.8 dB / 0.966 | 23.3 dB / 0.903 |
| fp16 | 1.1e-3 | 47.2 dB / 0.998 | 40.7 dB / 0.997 | 39.0 dB / 0.994 |
| tbf16 vs native bf16 | | 33.1 dB / 0.981 | 37.5 dB / 0.987 | |

tbf16 reproduces native bf16, not fp32. It has the same single-forward error, and where
both run it sits as far from fp32 as native bf16 does (closer to native than either is to
fp32). The 20 sampler steps amplify bf16's 8-bit rounding into a visibly different (equally
plausible) sample. fp16 keeps 11 bits, so its trajectory stays near fp32. At 33 frames
there is no native bf16 to compare against. At 81 frames the middle frames of tbf16 and
fp16 are 30.2 dB apart.

![Wan2.1 17x480x832, middle frame](docs/images/wan2.1_17x480x832.png)
![Wan2.1 81x480x832, middle frame](docs/images/wan2.1_81x480x832.png)

**Sana 1600M** (`Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers`, the checkpoint
trained in bf16, DC-AE VAE, CFG 4.5 batched). This run is incomplete: GPU 5 fell off the bus
(Xid 79) during the full 1024/2048 run, so only these numbers exist:

| | native bf16 | tbf16 | fp16 | fp32 |
|---|---|---|---|---|
| 512x512, s/step (4-step smoke run) | 0.258 | 0.110 | 0.057 | 0.175 |
| 1024x1024, s/step | 0.85 | 0.20 (profiled forward) | 0.17 (profiled forward) | 0.60 |
| 2048x2048, s/step | | | | 3.08 |
| VAE decode 1024x1024 | fails (no cuDNN engine) | 0.40 s (profiled) | 0.34 s (profiled) | 0.83 s |
| one forward vs fp32 (512x512) | 2.7e-2 | 2.6e-2 | 5.6e-3 | |

Native bf16 cannot decode at all, because the DC-AE VAE needs a bf16 conv that cuDNN does
not have on sm_75. tbf16 is about 4x faster per step than native at 1024px (wall time vs a profiled
forward) but 17% slower than fp16, and 2x slower at 512px. With 256 tokens per image the GEMMs are small and the
quantize/epilogue/scaling passes dominate. fp16 gave finite output at 512px. 1024px in fp16
was not verified before the GPU failed.

![Sana 1600M, 512px, 4 steps (smoke run)](docs/images/sana1600m_512px_4steps.png)

**`.half()`**: neither model broke in fp16. Wan2.1 1.3B and Sana 1600M (at 512px) give
finite, normal-looking output in fp16, closer to fp32 than bf16. For these two models, fp16
is the faster and more accurate choice when it is available. tbf16's job here is to run a
bf16 checkpoint as published, at near-fp16 speed, without having to validate fp16 range
first. A model that actually overflows fp16 is still to be found and tested (SD3.5 is gated,
and Flux does not fit on 11 GB).

**What broke and was fixed** (tests in `tests/test_conv.py`, `tests/test_sdpa_api.py`):

- diffusers calls `F.scaled_dot_product_attention(query=..., key=..., value=...)` with
  keywords. tbf16's replacement only took positional `q, k, v` (TypeError), and `patch()`
  indexed `args[:3]`. Both now accept torch's signature.
- fp32 additive masks with bf16 q failed in the fp16 kernel. Any non-fp16 float mask is now
  cast.
- bf16 convs: slow, OOM or missing (see above). Now `tbf16.conv`, converted by `convert()`.
- `tbf16.convert(pipe)` takes a diffusers pipeline and converts every `nn.Module` component.

These were checked and worked as they were: permuted (non-contiguous) q/k/v, head dims 64,
112 (Sana cross-attention) and 128, and bool or additive masks broadcast over heads and
queries with key length 300. Wan's LayerNorms already run in fp32 in diffusers, and Sana's
ReLU linear self-attention is computed in fp32 by diffusers, so neither is affected.
Norms, GELU and RoPE are memory bound and were not bottlenecks.

**Open problems**:

- Sana at 1024/2048 for 20 steps with tbf16 and fp16, and PSNR at those sizes (interrupted
  by the GPU failure). `python -m bench.e2e_diffusion --model sana --sizes 1024x1024,2048x2048 --png 1024x1024`.
- Test a DiT that really overflows in fp16.
- The overhead vs fp16 at small token counts (Sana 512px: 2x). The separate
  quantize/epilogue/scaling passes would have to be fused into neighbouring ops.
- `convert()` only converts modules that are already on the GPU, so it does not combine
  with `enable_model_cpu_offload()`.

## Tesla T4 (Modal, `bench/modal_app.py`)

Data-center Turing: 16 GB, 70 W cap, fp16 tensor cores at full rate with fp32 accumulation.
torch 2.15 / CUDA 13.2, driver 610. The full test suite passes.

Dense GEMM, TFLOPS (`bench/baseline.py`, `bench/linear.py --cool`). torch's bf16 path is even
slower here than on the 2080 Ti:

| (M, K, N) | torch bf16 | fp32 | tbf16 | fp16 (cuBLAS) | speedup |
|---|---|---|---|---|---|
| 4096, 4096, 4096 | 2.9 | 4.2 | 28.3 | 31.2 | 9.9x |
| 8192, 3072, 12288 | 2.9 | 4.0 | 24.5 | 26.0 | 8.4x |
| 16384, 5120, 5120 | 2.9 | 4.0 | 25.6 | 23.9 | 8.9x |
| 512, 4096, 4096 | 3.0 | | 30.4 | 30.0 | 10.2x |
| 64, 4096, 11008 | 3.0 | | 11.2 | 11.3 | 3.8x |
| 1, 4096, 4096 | 0.23 | | 0.24 | 0.23 | 1.05x |

The T4's 70 W power cap makes runs vary by ~10%.

- **Attention forward:** tbf16 runs at 97-101% of fp16 SDPA (12.6-14.5 TFLOPS).
- **Training, forward + backward:** linear layers are 8.8x faster than torch bf16, and causal
  attention is 5.4-9.2x faster, with 0.8 GB of memory instead of 4.8 GB.

LLM prefill (`bench/e2e_llm.py --ref`, fp32 reference on two more T4s):

| model | 512 | 2048 | 4096 | 8192 | decode | KL vs fp32 (bf16 / tbf16) |
|---|---|---|---|---|---|---|
| Qwen3-1.7B | 565 -> 146 ms (3.9x) | 2605 -> 396 ms (6.6x) | 6319 -> 852 ms (7.4x) | OOM -> 1940 ms | 22.3 / 22.9 tok/s | 4.3e-4 / 4.2e-4 |
| Gemma 3 4B | 1229 -> 208 ms (5.9x) | 5286 -> 874 ms (6.0x) | 11623 -> 2027 ms (5.7x) | | 14.9 / 14.9 tok/s | 4.6e-4 / 4.0e-4 |

- **Gemma 3 4B:** `model.half()` gives NaN logits, and tbf16's greedy output is identical to
  native bf16's.

Sana 1600M (`bench/e2e_diffusion.py --model sana`, 20 steps), seconds per step:

| | 1024x1024 | 2048x2048 |
|---|---|---|
| native bf16 | 2.24 (VAE cannot decode: no cuDNN bf16 engine) | 10.1 (same) |
| tbf16 | 0.40 (5.6x) | 1.56 (6.5x) |
| fp16 | 0.52 | 1.62 |
| fp32 | 1.59 | |

- **Output:** tbf16 matches native bf16 (PSNR 29.6 dB at 1024, 35.8 dB at 2048).
- **Sana is sensitive to precision:** native bf16 itself is only 20.6 dB from fp32, while fp16 is
  28.8 dB from fp32.

Wan2.1 T2V 1.3B (`bench/e2e_diffusion.py --model wan`, 20 steps), seconds per step:

| | 17x480x832 | 81x480x832 (the default video) |
|---|---|---|
| native bf16 | 27.2 (VAE OOM) | OOM |
| tbf16 | 4.45 (6.1x) | 41.1 (823 s denoise + 34 s decode) |
| fp16 | 4.16 | 46.0 |
| fp32 | 17.6 (VAE OOM) | |

- **Accuracy:** tbf16 matches native bf16 (PSNR 36.3 dB / SSIM 0.984 to it). On one transformer
  forward against fp32, the error is 9.0e-3 for both bf16 and tbf16, and 1.1e-3 for fp16.

Ampere check (A10G): `convert()` is a no-op with a warning, as intended. The kernels still build
(PTX) and the tests pass. Native bf16 runs at 90 TFLOPS there against tbf16's 73.

### T5-family text encoders and outlier channels (`bench/e2e_text_encoder.py`, `tests/test_outliers.py`)

UMT5-XXL (Wan2.1's text encoder) and Flan-T5-XL reach activations of 3.8e5 and 4.3e5 inside the
fp32 model, far above fp16's 65504. Encoding 8 prompts x 512 tokens on a T4:

| | UMT5-XXL | Flan-T5-XL |
|---|---|---|
| native bf16 | 14.8 s | 4.0 s |
| tbf16 | 2.8 s (5.3x) | 1.0 s (3.9x) |
| fp16 (HF clamps activations) | 4.0 s | 1.2 s |

Accuracy, end to end:
- **fp16 is the most accurate**, at 3e-3 (UMT5) and 1e-3 (Flan-T5) relative error against fp32.
  Hugging Face's T5 code clamps activations in fp16, and fp16 keeps 3 more mantissa bits than
  bf16 between layers.
- **Every bf16 computation lands in a noisy 2-8e-2 band on UMT5, native or tbf16.** Changing only
  a prompt suffix moves native bf16's worst-token cosine between 0.15 and 0.77. Over four prompt
  sets, the mean error was ~6.6e-2 for native bf16 and 5.4e-2 to 7.0e-2 for tbf16, with no
  consistent ranking.
- **Flan-T5 is stable:** 1.2e-2 for bf16 and 1.2-1.4e-2 for tbf16.

For T5 encoders on Turing, use fp16 for accuracy and tbf16 for bf16 semantics at about fp16 speed.

What this uncovered, and fixed: when a row has a few huge channels, scaling the row's max to ~1
pushed channels 1e5x smaller into fp16 subnormals. On synthetic outlier rows, tbf16 was up to 5.8x
worse than torch bf16 in linear layers and 57x worse in attention (an outlier channel in V).
- **Fused GEMM:** row max is now in [2^14, 2^15). It accumulates in fp32 and writes bf16, so only
  the fp16 inputs must fit.
- **cuBLAS path (inference) and dX:** rows are scaled by their L1 norm into [2^14, 2^15). With
  |w16| <= 1, the fp16 output still provably fits.
- **Inference attention:** V's per-head max is now near 2^13. The output is a convex combination
  of V rows, so it cannot overflow.

Small-channel error now matches torch bf16. On UMT5's real block-20 `wo` inputs, every path (torch
bf16, fused, cuBLAS) is at 1.64-1.70e-3 against fp64.

## Serving engines on a T4 (`bench/serving_compare.py`)

How do vLLM and SGLang handle the same bf16 checkpoints on a Tesla T4? Setup:
- One request at a time.
- Prompts of exactly 2,048 and 4,096 tokens, with the token ids passed directly.
- Prefix caching off, and a different prompt for each timed run.
- Decode measured over 128 tokens after a warm-up.
- Run on 2026-11-03.

| | Qwen3-1.7B prompt 2k / 4k | decode | Gemma 3 4B prompt 2k / 4k | Gemma output |
|---|---|---|---|---|
| SGLang 0.5.23 | 265 / 590 ms | 60 tok/s | 577 / 1,214 ms | only token 0 (`<pad>`) x128 |
| vLLM 0.33 (warns, falls back to fp16; fp32 for Gemma) | 853 / 3,060 ms | 47 tok/s | fails to load: fp32 needs ~17 GB | |
| HF transformers + tbf16 | 381 / 838 ms | 17 tok/s | 875 / 2,076 ms | " Paris." (correct) |
| HF transformers, native bf16 | 2,605 / 6,319 ms | 22 tok/s | 5,286 / 11,623 ms | correct |

Reading it:
- **fp16-safe models (Qwen3): SGLang is the fastest.** Its prompt processing is 1.4x faster than
  HF + tbf16, and its decode is 3.5x faster (CUDA graphs and a serving scheduler, against HF's
  eager `generate`).
- **vLLM:** prefill is 2.2-3.6x slower than tbf16. FlashAttention 2 needs sm_80, so vLLM falls back
  to Triton attention kernels, and Triton has no tensor-core path on sm_75. Its decode is fast.
- **Models that overflow in fp16 (Gemma 3 4B):**
  - vLLM upcasts to fp32 ("Falling back to torch.float32"), which does not fit in 16 GB.
  - SGLang loads it but returns only `<pad>` tokens, which means NaN logits.
  - HF + tbf16 is the only one of the three that answers, at 6x native bf16 speed.
- **SGLang's precision is unclear.** Its "auto" dtype keeps the checkpoint's bf16 (from its source:
  no Turing special case), but bf16 GEMMs run at under 3 TFLOPS on a T4, while its Qwen3 prefill
  implies ~22. Its speed and the Gemma failure point to fp16 kernels somewhere in the stack. We did
  not profile which.
- **tbf16 is a library, not a serving engine.** For serving fp16-safe models on Turing, use an
  engine. tbf16's place is bf16 correctness at tensor-core speed in plain PyTorch, and it could be
  integrated into engines.
- **Mistake caught along the way:** a first run left vLLM's default prefix caching on and measured
  48 ms for a 2,048-token prompt (only the last token was computed). Those numbers were discarded.

## Dead ends and notes

- Triton 3.9 emits no `mma` for sm_75 (`tl.dot` falls back to FMAs, ~0.2 TFLOPS), so the
  GEMM itself is cuBLAS fp16. Triton is fine for the elementwise kernels.
- Triton's Python launcher costs ~45 us per call on our lab server's 2.2 GHz Xeons, which made
  decoding 30% slower than native. The memory-bound kernels are plain CUDA now.
- Fused GEMM: storing mma fragments straight to global memory (16 bytes per row per
  instruction) made the output write ~5x slower than cuBLAS's and cost 6% end to end; the
  epilogue now stages each warp's rows through smem and writes whole 128-byte rows.
- Fused GEMM: a `load()` under `if (more)` put the global loads in their own basic block, so
  ptxas scheduled the bf16 conversion right after them and every k-tile waited on DRAM. The
  main loop is branch-free (predicated loads) for that reason.
- Fused GEMM, no gain: `__ldcg`/plain loads instead of `__ldg`, launch-order group sizes 4/16
  (8 is used; none at all drops 32760x5120x13824 to 22 TFLOPS), dropping the barrier
  (ablation), explicit `prefetch.global.L2` 2-4 tiles ahead (slower, erratic). The
  `ld.global.nc.L2::128B` hint gives ~+1%; `L2::256B` needs sm_80. Per-K-block activation
  scales would need rescaling the fp32 accumulators every k-tile, so the scale is per row.
- Benchmarks on our lab server: a 2080 Ti in that chassis goes from 45 C to 88 C in ~15 s of
  back-to-back GEMMs and thermal-throttles to ~1.1-1.3 GHz (also capped at 250 W), so later
  columns of a plain run read 10-30% low. `bench/linear.py --cool` waits for 50 C before each
  measurement. When one GPU drops off the bus, CUDA renumbers the rest; pin by UUID.
- `patch()` (TorchFunctionMode) is convenient but caches an fp16 copy of every weight
  and adds per-op Python overhead; `convert()` is the real path.

## Volta: Tesla V100S (fork)

One Tesla V100S-PCIE-32GB (sm_70, 150 W cap), torch 2.14.1+cu126, nvcc 12.9, driver 580.
Small kernels built for sm_70; no fused GEMM (needs sm_75), so linear = quantize + cuBLAS fp16
GEMM + epilogue.

`python -m tbf16`: linear and attention rel err 1.70e-03; 4096^3 GEMM torch bf16 9.1 TFLOPS,
tbf16 69.0 TFLOPS (7.6x).

Linear, one call, ms (bf16 in, bf16 out; weight prepared once):

| M x K -> N | fp16 GEMM | fp32 GEMM | bf16 GEMM | tbf16 | quantize x | epilogue | prepare_weight |
|---|---|---|---|---|---|---|---|
| 8192 x 3072 -> 3072 | 1.78 | 12.64 | 18.43 | 2.21 | 0.14 | 0.11 | 0.05 |
| 8192 x 3072 -> 12288 | 11.65 | 53.97 | 74.29 | 15.35 | 0.23 | 0.63 | 0.30 |
| 8192 x 12288 -> 3072 | 11.46 | 55.23 | 73.19 | 11.26 | 0.59 | 0.11 | 0.23 |
| 4096 x 3072 -> 3072 | 0.96 | 6.67 | 10.36 | 1.21 | 0.08 | 0.07 | 0.06 |
| 1024 x 3072 -> 3072 | 0.37 | 1.99 | 2.76 | 0.39 | 0.02 | 0.02 | 0.06 |
| 256 x 3072 -> 3072 | 0.16 | 0.54 | 0.81 | 0.15 | 0.02 | 0.01 | 0.05 |

tbf16 is at 75-100% of the bare fp16 GEMM, so a Volta fused kernel (mma.m8n8k4, no ldmatrix)
was not written: it would have to beat cuBLAS (87 TFLOPS at 8192x3072x3072) to gain anything.

Attention (tests.test_attention): fp16 SDPA 25-27 TFLOPS, tbf16 23-26 TFLOPS.
Training ops (tests.test_autograd): linear fwd+bwd (8192, 6144, 2048) 8.1 -> 54.0 TFLOPS
(6.65x); sdpa fwd+bwd causal H=16 S=4096 D=64 41.8 -> 9.0 ms, 4.80 -> 0.84 GB. For a real
fine-tune see "LoRA training, SDXL family" below.

Qwen-Image-Edit 2511 (fp8mixed file, Lightning 4-step LoRA) in ComfyUI 0.47 with
`--fp16-unet`, 832x1216, one reference picture, through the ComfyUI-Turing-BF16 extension
(`patch()` under inference_mode, so weights are converted on every call):

| | s/step | s/picture, models loaded | picture |
|---|---|---|---|
| ComfyUI as it is (bf16 not offered on Volta: fp32) | 19.2 | 80 | reference |
| bf16 forced, native | 24.3 | 99 | same figure, small background differences |
| tbf16, CUDA kernels | 5.05 | 23 | as native bf16 |
| tbf16, Triton fallback (no compiler) | 5.1 | 23 | pixel-identical to the CUDA kernels |

Models ComfyUI already computes in fp16 (SDXL, Qwen-Image-2.1 with `--fp16-unet`) are not
touched: pictures pixel-identical with the extension on and off.

Negative results and bugs found on the way:
- The Triton quantize kernel returned NaN for an all-zero row with the L1 target (scale
  2^125 * 2^15 = inf, 0 * inf). Qwen-Image has such rows (padding tokens), and with
  `TBF16_BACKEND=triton` every picture came out black, 14% "faster". Fixed by clamping the
  scale's exponent as the CUDA kernel does; `tests.test_zero_rows` covers both backends.
- `._version` raises on inference tensors; ComfyUI samples under `torch.inference_mode()`.
- sm_75-only kernels fail on Volta with "no kernel image is available for execution".

### Whole program, unmodified: See-through layer diffusion (V100S, autoload)

The ComfyUI See-through plugin computes in bf16 and was not changed. 1280 px, 30 steps, same picture and seed, card to itself:

| run | time | card peak |
|---|---|---|
| bf16, autoload on (fallback kernels) | 515 s | 15.3 GB |
| plugin hand-edited to fp16 | 424 s | 14.4 GB |
| bf16, autoload off | out of memory after 15 s | 32 GB |

The previews of the first two differ by 2.2/255 on average.

### Where the remaining gap to fp16 comes from (V100S)

Stand-in for the model above: an SDXL-shaped diffusers UNet with random weights (1.3 B parameters), one forward at latent 160, compiled kernels.

| | time | |
|---|---|---|
| plain bf16 | 1.177 s | |
| bf16 through `enable()` | 0.235 s | 1.17x fp16 |
| fp16 | 0.201 s | |

GPU time by kernel: the fp16 GEMM, attention and convolution kernels take the same time in both (about 41 ms GEMM, 64 ms attention). The extra 34 ms is the conversion around each operation: about 14 ms in this library's own kernels (row quantise, epilogue, head scale) and about 18 ms in elementwise passes of the convolution and attention paths. It is the price of leaving the program's tensors in bf16 between operations.

Memory: the fp16 copy of every routed weight is cached beside the bf16 original, so routed weights take twice the room (2.5 GB -> 4.94 GB after one pass here).

### ComfyUI forced to bf16 (V100S, autoload, no extension)

Stock ComfyUI 0.47 with `--bf16-unet --bf16-vae --bf16-text-enc`, no custom nodes, models already loaded:

| | autoload on | off |
|---|---|---|
| Illustrious SDXL picture | 19 s | 47 s |
| Qwen-Image-Edit 2511, 4 steps | 79 s | 94 s |
| Qwen-Image-2.1 Turbo | 78 s | 80 s |

Pictures match (mean difference 0.2-0.3 of 255). ComfyUI reads the card's generation itself and, even when told to keep bf16 weights, casts the diffusion model's computation to fp32 ("manual cast: torch.float32") or fp16 (SDXL). So autoload only reaches the text encoder and VAE there; the diffusion model needs the ComfyUI extension, which tells ComfyUI that bf16 is fine (Qwen-Image-Edit: 23 s). A program that chooses its own precision from the card model needs such an adapter; one that simply computes in bf16 does not.

### A bf16 language model outside ComfyUI (V100S, autoload)

Qwen2.5-1.5B-Instruct (weights stored in bf16), loaded the model card's way with transformers (`torch_dtype="auto"`); the test script contains no tbf16 code. Four runs back to back on an otherwise empty card:

| | plain bf16 | bf16, autoload on | fp16 | fp32 |
|---|---|---|---|---|
| read 8 x 1024 tokens | 3.45 s | 0.67 s | 0.63 s | 2.64 s |
| write 200 tokens, one at a time | 23.9 tokens/s | 20.6 | 30.0 | 24.3 |
| peak memory | 5.4 GB | 10.7 GB | 5.4 GB | 15.5 GB |

Last-token logits against fp32: mean difference 0.017 with autoload, 0.020 plain bf16, 0.003 fp16 (spread 1.8). Writing one token at a time is too little work per call to route (78,408 linear calls stayed native, 1,180 were routed); it is limited by the CPU, varied between rounds (fp32 gave 30.5 in another), and came out about 14% slower with autoload in this round: the cost of checking each small call.

### Flan-T5 in bf16 (V100S, autoload)

Plain transformers code, no tbf16 code in the test script, empty card. Reading 16 x 512 tokens through encoder and one decoder step:

| | fp32 | fp16 | plain bf16 | bf16, autoload on |
|---|---|---|---|---|
| Flan-T5-Large (0.78 B) | 0.95 s, 4.7 GB | 0.46 s, 2.6 GB | 0.99 s, 2.4 GB | 0.43 s, 3.8 GB |
| Flan-T5-XL (2.85 B) | 2.81 s, 13.8 GB | 1.33 s, 7.9 GB | 3.31 s, 7.0 GB | 1.03 s, 12.2 GB |

Four generated answers are word for word the same in all four modes for both sizes. Logits against fp32 (XL, spread 6.05): autoload 0.170, plain bf16 0.172, fp16 0.018. With transformers 5.17 fp16 did not overflow on either size, so this is not a case where fp16 fails.

### LoRA training, SDXL family (V100S)

kohya sd-scripts v0.13.1, `sdxl_train_network.py` unchanged, Illustrious XL 2.0, U-Net only, rank 32, batch 2, 1024 px, gradient checkpointing, `--sdpa`, 30 steps, same seed, eight pictures.

| `--mixed_precision` | s/step | card peak |
|---|---|---|
| fp16 | 1.67 | 9.0 GB |
| bf16 | 7.61 | 13.7 GB |
| bf16 + `tbf16.convert(unet, train=True)` | 4.17 | 9.5 GB |

The loss is the same step for step in all three (largest difference 0.0003). Train mode converts linear layers and attention only; the U-Net's convolutions still run forward and backward in native bf16, which is most of what is left.

sd-scripts picks the layers to wrap by class name (`Linear`), so convert after `network.apply_to(...)`, then point each LoRA layer's saved `org_forward` at the converted layer: `lora.org_forward = TrainLinear.forward.__get__(lora.org_forward.__self__)`.

### IndexTTS-2, speech (V100S)

IndexTTS-2 at `d9e41aa`, PyTorch 2.8.0+cu126, loaded as usual; for bf16 the GPT stage was cast to bf16 and its autocast set to bf16 (its own switch only knows fp16). Three sentences, about 16 s of speech, one public sample voice. The card was shared with an idle ComfyUI that began a job during the runs, so the times are rough.

| GPT stage | time | peak memory |
|---|---|---|
| fp32 | 36.7 s | 8.8 GB |
| fp16 | 30.0 s | 6.8 GB |
| bf16 | 56.3 s | 6.8 GB |
| bf16 + `enable()` | 47.9 s | 7.5 GB |

All twelve files transcribe word for word (Whisper large-v3-turbo). The GPT stage writes one token at a time (19,848 attention calls stayed native, 192 were routed), and the stage after it always runs in fp32, so there is little for the fork to convert.

### VAEs in ComfyUI (V100S)

Stock ComfyUI 0.47, no custom nodes: one picture encoded and decoded again (for the video VAEs the picture repeated as frames). ComfyUI's own choice on this card is fp16 for the Qwen-Image, FLUX.2 and Wan 2.1 VAEs and fp32 for the SDXL and LTX-2.5 video VAEs. `bf16 + autoload` is `--bf16-vae` with autoload on.

| VAE, size | ComfyUI's choice | fp16 | plain bf16 | bf16 + autoload |
|---|---|---|---|---|
| SDXL, 1024x1536 | 2.5 s (fp32) | 1.5 s | 4.5 s | 2.0 s |
| LTX-2.5 video, 768x512 x 33 | 7.0 s, 10.2 GB (fp32) | black frames | 11.0 s | 2.0 s, 6.1 GB |
| LTX-2.5 video, 768x512 x 121 | 24.1 s (fp32) | | | 6.5 s |
| LTX-2.5 video, 1280x704 x 121 | 55.3 s (fp32) | | | 14.3 s |
| Wan 2.1, 832x480 x 33 | 6.5 s (fp16) | 6.5 s | 31.1 s | 7.0 s |

Decoded frames differ from fp32 by 0.4 to 0.7 of 255 on average (largest single value 8). The LTX-2.5 video VAE is a model that fails in fp16 and works in bf16.
