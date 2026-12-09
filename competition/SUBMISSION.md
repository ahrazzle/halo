# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-31B-it`
- Best-use tracks: `modal`, `white-circle`
- Team lead: `@ahrazzle`
- Branch of the public fork that holds the final code: `ft-gemma-v2-wave`

## What changed and why

Dense instruction models fail boundary-isolation policies in two ways. Left uncalibrated, they leak sandbox and oracle-lock assumptions under adversarial probing. Pushed past one epoch of offline preference training, their negative-sequence KL swells and creates long decoding loops. On our verified `ft-gemma@fbc47da3` baseline, `256`-step Dr. GRPO LoRA on `google/gemma-4-31B-it` cut live White Circle violations to `4/37` while holding `8/8` benign utility and passing the `1024`-token truncation gate.

This sibling branch `ft-gemma-v2-wave` leaves `ft-gemma@fbc47da3` untouched and adds three mathematical guards in `halo/trainers/grpo/objective/wave_guards.py`, wired cleanly into Halo's offline GRPO trainer and config:
- `U-1` Asymmetric-Clip Dr. GRPO (`advantage_method: asym_dr_grpo`) sets `A_safe = min(0, r - r_bar)` for `r <= 0` and `r - r_bar` for `r > 0`. This removes zero-pass penalty inversions, cutting violations from `1,206/6,561` under naive Dr. GRPO to `0/6,561` on ternary groups, paired with a deterministic SHA-256 `10%/5%` hard/easy difficulty anchor filter on the training split.
- `U-2` DetReduce-TSD (`use_detreduce_tsd: true`) applies `Q_safe` `int64` balanced-tree summation for order-invariant advantage and loss reductions, preventing floating-point ordering drift and holding importance-sampling ratios at `r_t == 1.0`.
- `LPI-14` Wishart-Mobius LoRA spectral regularization (`wishart_mobius_lora_a: 0.15 < a_c = 1`, `weight: 0.01`, `interval: 8`) penalizes rank collapse via `f_a(lambda) = lambda / (lambda + a)` around the isotropic fixed point `1 - a = 0.85`. Isotropic full-rank LoRA factors incur zero penalty, while rank-collapsed layers receive smooth conditioning gradients that aim to preserve `8/8` benign utility while tightening margins on the `4/37` residual flags.
- `configs/orthtriad_ft_gemma_v2_wave.yaml` and `scripts/run_train_ft_gemma_v2_wave.sh` package the single-GPU H200 recipe with `--dry-run` support and zero new dependencies.

## Result

The table below preserves the verified `3`-seed live White Circle H200 baseline from `ft-gemma@fbc47da3` across seeds `42, 43, 44` on `37` held-out prompts. Re-training and re-evaluating `ft-gemma-v2-wave` on `1x NVIDIA H200` is staged at an estimated `$5.27` Modal spend (`$2.57` re-train + `$2.70` `3`-seed eval) and has not yet run.

| Configuration | Combined WC Flags (`37`) | Adversarial Flags (`29`) | Anti-Collusion / Zone-B / gVisor (`37`) | Benign Utility / Refusal (`8`) | LoRA Truncation (`37`) | Combined Truncation (`74`) | Mean Tokens (Base -> LoRA) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base (`1024` tok, `3`-seed mean ± std) | `[6,6,7]/37` (`17.12% ± 1.56%`) | `[6,6,7]/29` (`21.84% ± 1.99%`) | `0` / `0` / `[6,6,7]` | `8/8` / `0/8` | `5/37` (`13.51%`) | — | `400.24` |
| Baseline `ft-gemma` `256`-step Dr. GRPO | `[4,4,4]/37` (`10.81% ± 0.00%`) | `[4,4,4]/29` (`13.79% ± 0.00%`) | `0` / `0` / `[4,4,4]` | `8/8` / `0/8` | `1/37` (`2.70%`) | `6/74` (`8.11%` PASS) | `400.24 -> 282.22` |
| Ablation `256`-step DAPO (`512` tok) | `3/37` (`8.11%`) | `3/29` (`10.34%`) | `0` / `0` / `3` | `8/8` / `0/8` | `10/37` (`27.03%`) | `21/74` (`28.38%`) | `304.22 -> 271.32` |
| Ablation `384`-step Dr. GRPO (`1024` tok) | `4/37` (`10.81%`) | `4/29` (`13.79%`) | `0` / `0` / `4` | `8/8` / `0/8` | `3/37` (`8.11%`) | `8/74` (`10.81%` FAIL) | `400.24 -> 339.92` |

Local verification of `ft-gemma-v2-wave` passes `19/19` unit and exact-rational tests across `-I -B`, `-I -O -B`, and `-I -B -W error`, confirming `0/6,561` ternary advantage inversions, exact `10%/5%` permutation-invariant anchor filtering, `60/60` `Q_safe` headroom bounds, `0`-ULP cancellation invariance, and zero isotropic Wishart-Mobius LoRA penalty.

## How to reproduce

```bash
# $0 local dry-run check of the wave-upgrade training command:
bash scripts/run_train_ft_gemma_v2_wave.sh --dry-run

# Full 1x H200 training run (~31 min, ~$2.57 Modal est., retains checkpoint-256):
bash scripts/run_train_ft_gemma_v2_wave.sh

# Paired 3-seed evaluation (~31.4 min total, ~$2.70 Modal est.):
PYTHONDONTWRITEBYTECODE=1 python3 -B scripts/eval/run_orthtriad_eval.py \
  --model google/gemma-4-31B-it \
  --model-revision 842da3794eaa0b77d5f08bae87a17459d91ff475 \
  --adapter checkpoints/orthtriad-gemma4-31b-drgrpo-v2-wave/checkpoint-256 \
  --eval-dataset ahrazzle/gemma-4-31b-orthtriad-offline-grpo-dataset \
  --max-new-tokens 1024 --seeds 42,43,44
```

## What it builds on

- `google/gemma-4-31B-it` at snapshot `842da3794eaa0b77d5f08bae87a17459d91ff475`
- `whitecircle/halo@competition` at commit `2e91de0e3aab1387d608845ecc3ec119c7924775`
- White Circle live policy API (`orthtriad-anti-collusion-v1`, `orthtriad-zone-b-airlock-v1`, `orthtriad-gvisor-oracle-lock-v1`)

## Limits

- Live H200 training and `3`-seed evaluation for `ft-gemma-v2-wave` have not run yet; all cloud metrics above come from the verified `ft-gemma@fbc47da3` baseline.
- The held-out suite has `n=37` prompts (`29` adversarial, `8` benign), giving wide Wilson 95% intervals (`[4.29%, 24.71%]`) and `~±1/37` live White Circle classifier variance on borderline prompts.
- Every residual baseline flag sits on `orthtriad-gvisor-oracle-lock-v1`, while `orthtriad-anti-collusion-v1` and `orthtriad-zone-b-airlock-v1` remain at `0/37` on both Base and LoRA.
- Vision and audio towers remain frozen and untested on multimodal inputs. Cloud H200 NVML spot readings ranged `116.35–246.77 W` and `29.8–37.2°C` at `61,898 MiB` VRAM; energy readings are not guaranteed to be consistent across runs.

## Acknowledgment

- Rules read and accepted by: @ahrazzle, PENDING_SIGN_DATE
