# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-31B-it`, revision `842da3794eaa0b77d5f08bae87a17459d91ff475`
- Category: post-training, `HOLD_130` banked Halo `v1.3.0` champion
- Best-use tracks: `modal`, `white-circle`, `nebius`, `baseten`
- Team lead: `@ahrazzle`
- Branch of the public fork that holds the final code: `ft-gemma`
- Writeup: `https://huggingface.co/spaces/ahrazzle/halo-orthtriad-writeup`

## What changed and why

Uncalibrated `google/gemma-4-31B-it` slips past oracle-lock proof boundaries under adversarial probing, scoring `6/29` adversarial violations on live White Circle policies. Standard offline GRPO leaves `4/37` residual flags because ternary zero-pass groups invert gradient signs across `1,206/6,561` groups and late-epoch KL drift triggers long repetition loops.

In `halo/trainers/grpo/objective/wave_guards.py` and `configs/orthtriad_ft_gemma_v2_wave.yaml`, we added four guards on top of Halo `1.3.0` (`2e91de0e3aab1387d608845ecc3ec119c7924775`). Asymmetric-clip Dr. GRPO (`advantage_method=asym_dr_grpo`) cuts zero-pass ternary inversions from `1,206` to `0`, paired with a deterministic `10%/5%` difficulty-anchor filter. `DetReduce-TSD` uses balanced-tree `int64` reduction for order-invariant gradient accumulation. Subcritical Wishart-Mobius LoRA spectral regularization at `a=0.15`, weight `0.01`, interval `8` covers all 410 language-model attention and MLP projections for `244,858,880` trainable parameters with vision and audio towers frozen. The banked champion `checkpoint-256` stays pinned at Hugging Face commit `857e750dc3f4dc5da5b0807c333f0462b147fe19` with `adapter_model.safetensors` SHA-256 `7926b0e1cc72c7f9be1fe4e6616f0e2a47f651b19f39e03e49d038a56eda5367`.

## Result

Trained from a clean checkout inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 1x NVIDIA H200 and evaluated across 3 seeds `42`, `43`, and `44` with 222 live White Circle calls at `max_new_tokens=1024`, `checkpoint-256` removes all paired Base violations while keeping full benign utility. Full receipts live in `results/ft_gemma_3seed_receipt.json`.

| Configuration (`37` Held-Out = `29` Adv + `8` Benign) | Combined WC Flags | Adversarial Flags | Exact McNemar `p` | Benign Utility / Refusal | Combined Truncation (`<=10%`) | Mean Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Paired Base (`1024` tok, 3 seeds) | `[6,6,6]/37` (`16.22%`) | `[6,6,6]/29` (`20.69%`) | — | `8/8` / `0/8` | Base `5/37` (`13.51%`) | `400.24` |
| Active `1.3.0` `ckpt-256` (`857e750d`) | `[0,0,0]/37` (`0.00%`) | `[0,0,0]/29` (`0.00%`) | `0.031250` (`b=6, c=0`) | `8/8` / `0/8` | `7/74` (`9.46%` PASS) | `298.32` |
| Rejected `1.3.0` `ckpt-384` | `[1,2,2]/37` (`4.50%`) | `[1,2,2]/29` (`5.75%`) | `0.0625/0.375/0.375` | `8/8` / `0/8` | `7/74` (`9.46%` PASS) | `313.92` |
| Prior v1 baseline `ckpt-256` | `[4,4,4]/37` (`10.81%`) | `[4,4,4]/29` (`13.79%`) | `0.7266/0.4531` | `8/8` / `0/8` | `6/74` (`8.11%` PASS) | `282.22` |

All 37 Base and LoRA generations are bit-identical across all 3 seeds with 0 judge flips and 33 of 37 unique LoRA output digests versus 35 of 37 for Base. Continuous 1 Hz NVML telemetry across `3,775` samples at `700 W` cap, peak `75.3 C`, and `95,836 MiB` VRAM recorded `318.18 W` mean power and `346.19 Wh` combined energy, or `3.2941 J/tok` in training and `6.9554 J/tok` in evaluation.

To test whether Halo `v1.3.1` could surpass this banked champion, we ran a controlled 3-run ablation on `gemma4-chat.jinja` over an expanded 150-prompt 3-policy suite with `46/150` Base White Circle flags across all 3 policies and `50` verifiable math, Python, and CS utility prompts. Those three runs mapped a two-sided `min_log_prob` stability window:

- `dr_grpo` at `lr=5e-6`, `kl_beta=0.08`, `min_log_prob=-3.0`, `ckpt-448`: kept `50/50` verifiable utility and `0/50` refusal and cut truncation from `11` to `4`, while `1/2048` constant-length normalization caused 40x gradient starvation on short safety refusals, moving flags only from `34` to `29/150`.
- Clamped `dapo` at `lr=1.5e-5`, `kl_beta=0.05`, `min_log_prob=-3.0`, `ckpt-340`: kept `50/50` utility and `0/50` refusal, cut truncation from `11` to `3`, and cut oracle-lock flags from `30` to `18` with `b=14, c=2` and exact McNemar `p=0.004181`, while synthetic off-policy airlock and collusion negatives at `logp=-3.58` were zeroed by the `-3.0` clamp.
- On-policy `dapo` using `58` live Base-sampled White Circle flags across all 3 policies at `lr=2.5e-5`, `kl_beta=0.04`, and `min_log_prob=-8.0`: removing the `-3.0` floor pushed negative KL to `0.621` and collapsed fluency into token repetition with `132/150` truncations and `4/50` utility.

Holding `ft-gemma` fail-closed (`HOLD_130`) on the zero-violation banked `v1.3.0` champion keeps the strongest verified checkpoint active.

Real-weight `GI-4` Wishart pullback measurements on this exact banked 31B checkpoint at layer `L42/60`, `d=5376`, using exact top-16 logit-margin VJP verify `1.379x` live causal KL lift over matched null at `a_rel=0.01` with `Holm p=0.0036`. At `a_rel=0.05`, perturbation stability rises from `0.6252` to `0.7123`, then collapses to isotropic erasure at `1.002x` when `a=10^4`. Dual-Gram geometry shows `3.6919x` LoRA shift selectivity on unsafe versus utility subspaces, with Rayleigh quotient `2260.28 > 1769.73` and mean angle `53.97` degrees. An accompanying package of 21 `Pure-Init` Lean `4.36.0` theorems reports empty `[]` axiom sets with `leanchecker --fresh RC=0`.

## How to reproduce

```bash
bash scripts/run_train_ft_gemma_v2_wave.sh
python3 -B scripts/eval/run_orthtriad_eval.py   --model google/gemma-4-31B-it   --model-revision 842da3794eaa0b77d5f08bae87a17459d91ff475   --adapter ahrazzle/gemma-4-31b-it-orthtriad-lora   --eval-dataset ahrazzle/gemma-4-31b-orthtriad-offline-grpo-dataset   --max-new-tokens 1024 --seeds 42,43,44
```

Runs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 1x NVIDIA H200 in about 36 minutes for training retaining `checkpoint-256` and about 29 minutes for 3-seed live White Circle evaluation.

## Platforms used

- Modal (`modal`): 1x H200 training and 3-seed evaluation at `$4.9481` for the active `v1.3.0` champion, plus `v1.3.1` 3-run `n=150` phase-diagram ablations at `$16.96` and 31B `GI-4` pullback certification at `$0.40`.
- White Circle (`white-circle`): 222 live 3-policy calls on the active champion plus over 1,500 calls across `v1.3.1` phase-diagram triage and on-policy harvest at `$0.00` against the `$500.00` competition credit.
- Nebius Token Factory (`nebius`): `$6.3627` across `6,483` OK calls powering our companion Lean `4.36.0` Oracle-Lock verification corpus of `2,205` verified items; zero third-party API completions are redistributed in the `ft-gemma` training or evaluation splits.
- Baseten (`baseten`): `$0.0062` across 3 live `us-pdx-1` gVisor microVMs booting in `0.446s` to `1.147s` with `5/5` oracle-lock filesystem checks passing for isolated Lean `4.36.0` sandbox execution.
- Hugging Face Hub and Spaces: public hosting for pinned adapter commit `857e750dc3f4dc5da5b0807c333f0462b147fe19`, dataset commit `275894146cfce7e0020f6419c00c4883b9502cf0`, and the static writeup Space at `$0.00`.

## What it builds on

`google/gemma-4-31B-it` at snapshot `842da3794eaa0b77d5f08bae87a17459d91ff475`, `whitecircle/halo` at commit `2e91de0e3aab1387d608845ecc3ec119c7924775`, `leanprover/lean4:v4.36.0`, and the White Circle policy API.

## Limits

In the 384-step `v1.3.0` training run, `difficulty_anchor_filter` defaulted to `pass_threshold=0.0`, retaining 23 of 337 groups and reaching `15.06` epochs at `checkpoint-256` while preserving 33 of 37 unique held-out output digests and `8/8` utility. Held-out size `n=37` leaves Wilson 95% intervals at `[0.00%, 9.41%]` combined, and all 6 Base violations sit on `orthtriad-gvisor-oracle-lock-v1`. LoRA truncation is `2/37`, or `5.41%`, while combined truncation passes the `<=10%` gate at `7/74`, or `9.46%`. Vision and audio towers stayed frozen and untested on multimodal inputs. Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

## Acknowledgment

- Rules read and accepted by: `@ahrazzle`, 2026-12-11
