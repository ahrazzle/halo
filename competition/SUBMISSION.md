# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): `other`
- Reference row (optimization tracks): `qwen3-4b-offline-grpo-1gpu`
- Best-use tracks: `modal`
- Team lead: `@ahrazzle`
- Branch of the public fork that holds the final code: `opt-hf`

## What changed and why

Offline GRPO on Qwen3 previously scored padded batches and materialized redundant full-vocabulary slices before computing completion log-probabilities. We added padding-free varlen and depth-1 shared-prefix star-tree packing in `halo/trainers/grpo/offline_packed.py` and `halo/trainers/grpo/offline/trainer.py`, trimmed the extra vocabulary projection slice in `halo/trainers/head_projection.py`, and skipped offline varlen policy checks on context-parallel runs in `scripts/training/grpo/offline.py`. We also added memory-budgeted adaptive activation checkpointing (`halo/models/adaptive_checkpointing.py`), native Qwen3 RMSNorm wiring (`halo/model_loading/liger/family_specs.py`), Hopper multi-tensor `AdamWBF16` batching (`halo/optimizers/adamw_bf16.py`), and precision-preserving deferred gradient clipping (`halo/trainers/parallelism/grad_clipping.py`). Every step trains the same rows and updates the same 398 parameters while cutting padding and launch overhead.

## Result

Headline geometric mean on `qwen3-4b-offline-grpo-1gpu` (1x NVIDIA H200, stock `hopper-1.3.1`, seed 42, 3 interleaved repeats per side, 100 steps, base `f46dfdbb0bd1217101ed308fd449485d0602d01e`): **7.18 -> 16.9 samples/s/GPU** (**2.3537x**, `+135.37%`), with `finite_loss`, `batch_digests`, `step1_loss`, and `loss_mean` passing on every repeat and 398/398 updated parameters matching base. Full report: [qwen3-4b-offline-grpo-1gpu-result.json](artifacts/qwen3-4b-offline-grpo-1gpu-result.json). Writeup: https://huggingface.co/spaces/ahrazzle/halo-orthtriad-writeup

- `seq 6k, batch 1`: 4.51 -> 7.94 samples/s/GPU (peak 31.5 -> 31.5 GiB)
- `seq 6k, batch 8`: 11.4 -> 36.0 samples/s/GPU (peak 31.6 -> 50.0 GiB)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8
```

Requires 1 NVIDIA H200 GPU on `hopper-1.3.1`. Measured cold-cache time is 2 minutes for head (`101.46s`; base `150.09s`, `8.39` minutes for two cold runs per side).

## What it builds on

- https://github.com/whitecircle/halo
- https://github.com/linkedin/Liger-Kernel

## Limits

Measured on fixed offline rollouts (`openbmb/UltraFeedback`, split `train`); no online rollout serving rate follows from this run. At `seq 6k, batch 8`, adaptive checkpointing uses free H200 memory (31.6 to 50.0 GiB) for higher throughput and restores checkpointing automatically when headroom is tighter.

## Acknowledgment

- Rules read and accepted by: `@ahrazzle`, 2026-12-12
