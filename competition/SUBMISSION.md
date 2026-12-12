# Inkling Mini LoRA with versioned expert banks

Team lead @ahrazzle · Track and planned public branch `opt-inkling` · `thinkingmachines/Inkling-2-Mini`

A two-tier cache reuses frozen expert weights across loop passes. It tracks all source buffers and their mutation counters and charges each new bank once. Tiled residuals and a wider softcapped head reduce temporary storage and repeated projection work.

## Measurement status

This candidate awaits a full comparison against Halo 1.3.1. The reference row uses `HuggingFaceH4/ultrachat_200k` and subset `train_sft`.
The cache trades live memory for dequantization work. Only the Mini SFT row is in scope.

## Reproduce the selected workload

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 8192x2
```

This work builds on Halo and the libraries in its public image. The team must verify cold launch time and publish the matching writeup before final review.

## Acknowledgment

- Rules read and accepted by: `@ahrazzle`, 2026-12-11
