# Muse Glimmer LoRA with larger frozen output tiles

Team lead @ahrazzle · Track and planned public branch `opt-meta` · `meta-models/Muse-Glimmer-30B`

Fused sandwich norms and SwiGLU run with the existing adapters. The softcapped Liger head reads fewer weight tiles across the token rows. A memory budget keeps more decoder activations when there is room.

## Measurement status

This candidate awaits a full comparison against Halo 1.3.1. The reference row uses `HuggingFaceH4/ultrachat_200k` and subset `train_sft`.
Wider GEMMs may round differently. Longer contexts can use more activation memory.

## Reproduce the selected workload

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 16384x1
```

This work builds on Halo and the libraries in its public image. The team must verify cold launch time and publish the matching writeup before final review.

## Acknowledgment

- Rules read and accepted by: `@ahrazzle`, 2026-12-11
