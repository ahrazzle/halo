# Submission

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `muse-glimmer-30b-sft-lora-1gpu`
- Best-use tracks: `modal`
- Team lead: `@ahrazzle`
- Branch of the public fork that holds the final code: `opt-meta`

## What changed and why

Muse-Glimmer-30B LoRA SFT spent heavy memory bandwidth on its 202k-vocabulary softcapped language-modeling head and repeated unfused layer-norm, SwiGLU, and recomputation work. In `halo/model_loading/muse_glimmer_head.py`, `halo/model_loading/liger/cross_entropy.py`, `halo/model_loading/model_preparation.py`, and `halo/models/families/muse_glimmer.py`, we added fused sandwich RMSNorm and SwiGLU paths alongside the existing LoRA adapters, widened the chunked frozen-head Liger cross-entropy tiles so the output weight matrix is read fewer times across token rows, and added memory-budgeted adaptive activation checkpointing to retain decoder activations when free VRAM permits. Across the 1k to 32k sweep this raises throughput on every fitting point, cuts peak memory at max batch, and unlocks `seq 32k, batch 1` where the base runs out of memory.

## Result

Headline geometric mean across the 9 mutually fitting points of `muse-glimmer-30b-sft-lora-1gpu` (1x NVIDIA H200, stock `hopper-1.3.1`, seed 42, 3 interleaved repeats per side, 25 steps, base `f46dfdbb0bd1217101ed308fd449485d0602d01e`): **2340.8 -> 3158.7 tokens/s/GPU** (**1.3494x**, `+34.94%`), with all checks (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`) passing on every repeat and 728/728 updated parameters matching base. Full report: [muse-glimmer-30b-sft-lora-1gpu-result.json](artifacts/muse-glimmer-30b-sft-lora-1gpu-result.json). Writeup: https://huggingface.co/spaces/ahrazzle/halo-orthtriad-writeup

- `seq 1k, batch 1`: 1614.6 -> 2663.4 tokens/s/GPU (peak 61.1 -> 75.0 GiB)
- `seq 1k, largest batch that fits (16)`: 2575.5 -> 3248.9 tokens/s/GPU (peak 111.8 -> 94.6 GiB)
- `seq 2k, batch 1`: 2171.9 -> 3541.5 tokens/s/GPU (peak 64.4 -> 85.7 GiB)
- `seq 2k, largest batch that fits (8)`: 2555.2 -> 3209.7 tokens/s/GPU (peak 111.8 -> 94.6 GiB)
- `seq 4k, batch 1`: 2390.3 -> 3327.7 tokens/s/GPU (peak 71.2 -> 87.1 GiB)
- `seq 4k, largest batch that fits (5)`: 2531.2 -> 3160.3 tokens/s/GPU (peak 125.3 -> 97.5 GiB)
- `seq 8k, batch 1`: 2462.7 -> 3164.0 tokens/s/GPU (peak 84.7 -> 88.7 GiB)
- `seq 8k, largest batch that fits (2)`: 2497.6 -> 3126.1 tokens/s/GPU (peak 111.8 -> 94.6 GiB)
- `seq 16k, batch 1` / `largest batch that fits (1)`: 2457.0 -> 3059.2 tokens/s/GPU (peak 111.8 -> 94.4 GiB)
- `seq 32k, batch 1` / `largest batch that fits (1)`: does not fit on base -> 2924.5 tokens/s/GPU (peak 101.2 GiB)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 16384x1
```

Requires 1 NVIDIA H200 GPU on `hopper-1.3.1`. Measured cold-cache time is 5 minutes for head (`288.50s`; base `322.37s`, `20.36` minutes for two cold runs per side).

## What it builds on

- https://github.com/whitecircle/halo
- https://github.com/linkedin/Liger-Kernel

## Limits

Wider frozen-head output tiles can change floating-point rounding slightly while remaining within all reference loss checks. Adaptive activation checkpointing uses free H200 memory at short batch-1 lengths (1k to 4k, peak at most 87.1 GiB) and restores full checkpointing at larger token counts (saving up to 27.8 GiB at `seq 4k, batch 5` and fitting `seq 32k, batch 1` at 101.2 GiB). Measured on 1x H200 LoRA SFT (`HuggingFaceH4/ultrachat_200k`, `train_sft`).

## Acknowledgment

- Rules read and accepted by: `@ahrazzle`, 2026-12-12
