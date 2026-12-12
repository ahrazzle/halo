# Submission

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: `modal`
- Team lead: `@ahrazzle`
- Branch of the public fork that holds the final code: `opt-inkling`

## What changed and why

Inkling-2-Mini repeatedly dequantizes frozen quantized expert banks across its recurrent loop passes and runs unfused softcapped SwiGLU, attention-residual, and output-head operations. We added a two-tier versioned frozen expert bank cache (`halo/kernels/lowp/frozen_bank_cache.py`, `frozen_bank.py`, `dequant_triton.py`) that tracks source buffers and mutation counters without double-charging memory, fused Triton kernels for softcapped SwiGLU and tiled attention/message residuals (`halo/kernels/fused_glu.py`, `halo/kernels/inkling2_triton.py`, `halo/models/families/inkling2.py`), a widened chunked softcapped head (`halo/model_loading/inkling2_head.py`, `halo/model_loading/liger/cross_entropy.py`), and calibrated adaptive activation checkpointing (`halo/entrypoints/model_setup.py`, `halo/model_loading/parallel/loader.py`). Across the 1k to 32k sweep this speeds up every fitting point, cuts peak memory at max batch, and unlocks `seq 32k, batch 1` where the base runs out of memory.

## Result

Headline geometric mean across the 9 mutually fitting points of `inkling2-mini-sft-lora-1gpu` (1x NVIDIA H200, stock `hopper-1.3.1`, seed 42, 3 interleaved repeats per side, 25 steps, base `f46dfdbb0bd1217101ed308fd449485d0602d01e`): **2427.1 -> 3178.3 tokens/s/GPU** (**1.3095x**, `+30.95%`), with all checks (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`) passing on every repeat and 240/240 updated parameters matching base. Full report: [inkling2-mini-sft-lora-1gpu-result.json](artifacts/inkling2-mini-sft-lora-1gpu-result.json). Writeup: https://huggingface.co/spaces/ahrazzle/halo-orthtriad-writeup

- `seq 1k, batch 1`: 1113.3 -> 1535.7 tokens/s/GPU (peak 53.6 -> 80.4 GiB)
- `seq 1k, largest batch that fits (16)`: 2704.7 -> 3483.3 tokens/s/GPU (peak 119.2 -> 89.5 GiB)
- `seq 2k, batch 1`: 2152.1 -> 2607.0 tokens/s/GPU (peak 58.0 -> 80.9 GiB)
- `seq 2k, largest batch that fits (8)`: 2872.1 -> 3763.0 tokens/s/GPU (peak 119.2 -> 89.5 GiB)
- `seq 4k, batch 1`: 2677.7 -> 3710.5 tokens/s/GPU (peak 66.7 -> 82.6 GiB)
- `seq 4k, largest batch that fits (5)`: 2902.4 -> 3803.1 tokens/s/GPU (peak 136.6 -> 95.9 GiB)
- `seq 8k, batch 1`: 2743.2 -> 3654.2 tokens/s/GPU (peak 84.2 -> 84.3 GiB)
- `seq 8k, largest batch that fits (2)`: 2817.0 -> 3670.0 tokens/s/GPU (peak 119.2 -> 89.5 GiB)
- `seq 16k, batch 1` / `largest batch that fits (1)`: 2614.8 -> 3332.8 tokens/s/GPU (peak 119.2 -> 89.5 GiB)
- `seq 32k, batch 1` / `largest batch that fits (1)`: does not fit on base -> 2783.5 tokens/s/GPU (peak 112.0 GiB)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 8192x2
```

Requires 1 NVIDIA H200 GPU on `hopper-1.3.1`. Measured cold-cache time is 5 minutes for head (`254.87s`; base `291.95s`, `18.23` minutes for two cold runs per side).

## What it builds on

- https://github.com/whitecircle/halo
- https://github.com/linkedin/Liger-Kernel

## Limits

The versioned frozen-bank cache and adaptive checkpointing trade free H200 memory at short batch-1 lengths (1k to 4k, peak at most 82.6 GiB) to eliminate repeated dequantization across loop passes, then back off automatically at larger token counts (saving up to 40.7 GiB at `seq 4k, batch 5` and fitting `seq 32k, batch 1` at 112.0 GiB). Only the Inkling-2-Mini 1x H200 LoRA SFT row (`HuggingFaceH4/ultrachat_200k`, `train_sft`) is measured.

## Acknowledgment

- Rules read and accepted by: `@ahrazzle`, 2026-12-12
