# Packed Qwen3 offline GRPO with fewer projection copies

Team lead @ahrazzle · Track and planned public branch `opt-hf` · `Qwen/Qwen3-4B-Instruct-2507`

Variable-length scoring preserves the completion targets and grouping. The projection avoids a redundant full vocabulary slice. The optimizer batches Hopper updates and preserves gradient clipping precision.

## Measurement status

This candidate awaits a full comparison against Halo 1.3.1. The reference row uses `openbmb/UltraFeedback` and subset `train`.
This measures fixed offline rollouts. No online serving rate follows from this run.

## Reproduce the selected workload

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8
```

This work builds on Halo and the libraries in its public image. The team must verify cold launch time and publish the matching writeup before final review.

## Acknowledgment

- Rules read and accepted by: `@ahrazzle`, 2026-12-11
