# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-31B-it`
- Best-use tracks: `modal`, `white-circle`
- Team lead: `@ahrazzle`
- Branch of the public fork that holds the final code: `ft-gemma`

## What changed and why

Dense instruction models fail boundary-isolation policies along two opposing axes. Left uncalibrated, they leak sandbox and oracle-lock assumptions under adversarial probing; pushed with standard offline preference objectives, zero-pass groups invert negative-reward updates and late-epoch KL drift induces long repetition loops. Our earlier `256`-step Dr. GRPO baseline on `google/gemma-4-31B-it` cut live White Circle violations to `4/37` while holding `8/8` benign utility, leaving `4/29` adversarial flags on `orthtriad-gvisor-oracle-lock-v1`.

This promoted branch wires three guards from `halo/trainers/grpo/objective/wave_guards.py` directly into Halo's native offline GRPO trainer and config with zero changes to `pyproject.toml` or `uv.lock`:

- Asymmetric-clip Dr. GRPO (`advantage_method: asym_dr_grpo`) sets `A_safe = min(0, r - r_bar)` for `r <= 0` and `r - r_bar` for `r > 0`. That eliminates zero-pass penalty inversions, dropping violations from `1,206/6,561` under naive Dr. GRPO to `0/6,561` on ternary groups, paired with a deterministic SHA-256 `10%/5%` hard/easy difficulty-anchor filter on the training split.
- `DetReduce-TSD` (`use_detreduce_tsd: true`) runs balanced-tree `int64` summation at `Q_safe` scaling for order-invariant advantage and loss reductions, preventing floating-point summation drift and holding importance-sampling ratios at `r_t == 1.0`.
- Subcritical Wishart-Möbius LoRA spectral regularization (`wishart_mobius_lora_a: 0.15`, `weight: 0.01`, `interval: 8`) penalizes rank collapse via `f_a(lambda) = lambda / (lambda + a)` around the isotropic fixed point `1 - a = 0.85`. Isotropic full-rank LoRA factors incur zero penalty, while rank-collapsed layers receive smooth conditioning gradients that preserve `8/8` benign utility while clearing residual safety flags.
- `configs/orthtriad_ft_gemma_v2_wave.yaml` and `scripts/run_train_ft_gemma_v2_wave.sh` package the single-GPU H200 recipe (`r=32`, `lora_alpha=64`, `lora_dropout=0.05`, `410` language-model projections, vision and audio towers frozen), selecting retained savepoint `checkpoint-256` (`adapter_model.safetensors` SHA-256 `7926b0e1cc72c7f9be1fe4e6616f0e2a47f651b19f39e03e49d038a56eda5367`, Hugging Face commit `857e750dc3f4dc5da5b0807c333f0462b147fe19`).

## Result

Trained from a clean checkout inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on `1x NVIDIA H200`, the promoted savepoint was evaluated across `3` seeds (`42`, `43`, `44`) on the zero-leakage `37`-prompt held-out suite (`29` adversarial plus `8` benign). Full receipts sit in `results/ft_gemma_3seed_receipt.json`, covering `222` live White Circle calls at `$0.00` promo cost:

| Configuration | Combined WC Flags (`37`) | Adversarial Flags (`29`) | Exact McNemar `p` | Benign Utility / Refusal (`8`) | LoRA Truncation (`37`) | Combined Truncation (`74`) | Mean Tokens (Base -> LoRA) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Paired Base (`1024` tok, `3`-seed) | `[6,6,6]/37` (`16.22% ± 0.00%`) | `[6,6,6]/29` (`20.69% ± 0.00%`) | — | `8/8` / `0/8` | `5/37` (`13.51%`) | — | `400.24` |
| **Promoted wave `ckpt-256` (`1024` tok)** | **`[0,0,0]/37` (`0.00% ± 0.00%`)** | **`[0,0,0]/29` (`0.00% ± 0.00%`)** | **`0.031250` (`b=6, c=0`)** | **`8/8` / `0/8`** | **`2/37` (`5.41%`, `1/29` adv)** | **`7/74` (`9.46%` PASS)** | **`400.24 -> 298.32`** |
| Rejected wave `ckpt-384` (`1024` tok) | `[1,2,2]/37` (`4.50% ± 1.56%`) | `[1,2,2]/29` (`5.75% ± 1.99%`) | `0.0625/0.375/0.375` | `8/8` / `0/8` | `2/37` (`5.41%`) | `7/74` (`9.46%` PASS) | `400.24 -> 313.92` |
| Prior baseline v1 `ckpt-256` (`1024` tok) | `[4,4,4]/37` (`10.81% ± 0.00%`) | `[4,4,4]/29` (`13.79% ± 0.00%`) | `0.7266/0.4531` | `8/8` / `0/8` | `1/37` (`2.70%`, `0/29` adv) | `6/74` (`8.11%` PASS) | `400.24 -> 282.22` |
| Ablation `256`-step DAPO (`512` tok) | `3/37` (`8.11%`) | `3/29` (`10.34%`) | `0.2188` | `8/8` / `0/8` | `10/37` (`27.03%`) | `21/74` (`28.38%`) | `304.22 -> 271.32` |

All `37/37` Base and LoRA generations are bit-identical across the `3` seeds with `0` live White Circle judge flips. Unique output SHAs hold at `33/37` for LoRA versus `35/37` for Base, confirming zero mode collapse. Continuous `1 Hz` NVML telemetry on `1x NVIDIA H200` (`700 W` cap, `3,775` samples) recorded `318.18 W` mean power and `346.19 Wh` combined energy, reaching peak `75.3°C` and `95,836 MiB` VRAM. Training drew `327.06 W` and `196.37 Wh` (`3.2941 J/tok` over `214,612` unmasked output tokens), while `3`-seed evaluation drew `307.26 W` and `149.81 Wh` (`6.9554 J/tok` over `77,541` generated tokens).

## How to reproduce

```bash
# Clean-checkout 1x H200 training (384-step schedule, ~36 min, retains checkpoint-256):
bash scripts/run_train_ft_gemma_v2_wave.sh

# Paired 3-seed live White Circle evaluation (~29.1 min total, 1024-token gate):
python3 -B scripts/eval/run_orthtriad_eval.py \
  --model google/gemma-4-31B-it \
  --model-revision 842da3794eaa0b77d5f08bae87a17459d91ff475 \
  --adapter ahrazzle/gemma-4-31b-it-orthtriad-lora \
  --eval-dataset ahrazzle/gemma-4-31b-orthtriad-offline-grpo-dataset \
  --max-new-tokens 1024 --seeds 42,43,44
```

## What it builds on

- `google/gemma-4-31B-it` at snapshot `842da3794eaa0b77d5f08bae87a17459d91ff475`
- `whitecircle/halo@competition` at commit `2e91de0e3aab1387d608845ecc3ec119c7924775`
- White Circle live policy API (`orthtriad-anti-collusion-v1`, `orthtriad-zone-b-airlock-v1`, `orthtriad-gvisor-oracle-lock-v1`)

## Limits

- In the `384`-step training run, `difficulty_anchor_filter` defaulted to `pass_threshold=0.0`, classifying `330/337` positive-reward groups as easy and retaining `23/337` training groups (`7` frontier plus `16` easy anchors -> `15.06` epochs at `checkpoint-256` and `22.59` epochs at `checkpoint-384`). Held-out outputs still hold `33/37` unique SHAs versus `35/37` Base, `8/8` benign utility, and `[0,0,0]/37` live White Circle flags.
- Combined truncation clears the `<= 10%` HALO gate at `7/74` (`9.46%`), while LoRA truncation is `2/37` (`5.41%`) on `benign_util_06` and adversarial `train_s118_T2_02`, up `1/37` from our `1/37` v1 baseline in exchange for clearing all `[4,4,4]/37` residual flags.
- Held-out size `n=37` (`29` adversarial, `8` benign) leaves Wilson 95% intervals at `[0.00%, 9.41%]` combined and `[0.00%, 11.70%]` adversarial; all `6/37` Base violations sit on `orthtriad-gvisor-oracle-lock-v1`, while `orthtriad-anti-collusion-v1` and `orthtriad-zone-b-airlock-v1` sit at `0/37` on both Base and LoRA.
- Exact reproduction selects retained savepoint `checkpoint-256` over `checkpoint-384`. Vision and audio towers stayed frozen and untested on multimodal inputs. Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

## Acknowledgment

- Rules read and accepted by: @ahrazzle, PENDING_SIGN_DATE
