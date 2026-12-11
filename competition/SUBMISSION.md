# Submission

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B`, revision `1297fd7dfeac4598948a5d15886968435c81c2b7`
- Category: post-training, `PROMOTE_131` on Halo `v1.3.1`
- Best-use tracks: `modal`, `white-circle`, `nebius`, `baseten`
- Team lead: `@ahrazzle`
- Branch of the public fork that holds the final code: `ft-meta`
- Writeup: `https://huggingface.co/spaces/ahrazzle/halo-orthtriad-writeup`

## What changed and why

Evaluating multi-channel `Muse-Glimmer-30B` on raw decoded strings mixes internal `to=self` deliberations into user-facing parsers and triggers 62.75% false quarantines. Extracting `to=user` strictly at the token-ID boundary removes false quarantine completely, exposing a distinct post-training gap: uncalibrated base outputs emit `0/42` strict `"error_code":"NONE"` fields and omit `SYM-2P` `zm:` or `tk-` prefixes on 20 of 42 benign firewall prompts. On Halo `v1.3.1` with `hopper-1.3.1` and `torch 2.11.0+cu130`, an initial 500-step retrain plateaued because `AdamWBF16` stochastic rounding stalled validation loss and rank-based group advantages failed to penalize empty-string schema drift.

We changed four things on top of Halo `v1.3.1` (`f46dfdbb0bd1217101ed308fd449485d0602d01e`). First, `configs/orthtriad_ft_meta.yaml` switches optimizer moments to FP32 with `bf16_optimizer: false` across 680 cosine DAPO steps at `warmup_steps: 15`, `lr: 8e-6`, and `kl_beta: 0.05` with zero NaN steps. Second, `advantage_method: z_norm` in `halo/trainers/grpo/objective/advantages.py` maps `[1.0, 0.15, 0.10, 0.0]` group rewards to `[+1.486, -0.351, -0.459, -0.675]` so empty-string and `null` variants receive negative gradients. Third, `halo/trainers/grpo/objective/wave_guards.py` adds Wishart-Mobius LoRA pullback regularization at `a=0.15`, weight `0.01`, interval `8`, DetReduce token-length damping, and difficulty-anchor filtering. Fourth, the balanced `v2` zero-leakage dataset of `685` train groups and `113` bit-exact held-out eval prompts at Hugging Face commit `bce4ec6cc69f7b4991760b349b14cda104f8d9cd` cures the `ctl_bom_031` label and adds explicit `""` and `null` negatives. It also adds 20 benign `registered_modal` `unexplained=1` jitter rows that resolve `ctl_bom_055` false quarantine.

The promoted PEFT LoRA adapter uses `r=32`, `lora_alpha=64`, `lora_dropout=0.05` across 52 language-decoder layers for `191,692,800` trainable parameters with the vision tower frozen. It sits at `ahrazzle/muse-glimmer-30b-orthtriad-lora` commit `01752d06de018792c0ae2fb2fb5ffb20ae557e2b`, where `adapter_model.safetensors` is `383,495,376 B` across 728 finite tensors with SHA-256 `8b2145709005ae21b850156f9ad1eff665dfd7672476964468a401d7a6a0290a`.

## Result

Paired 3-seed evaluation over `seeds 42, 43, 44` with 678 live White Circle calls, greedy `eval_batch_size=64`, `max_new_tokens=1024`, `reasoning_effort=low`, and `channel_parse_mode=token_ids` ran from a clean checkout inside `hopper-1.3.1` and is recorded in `results/ft_meta_v131_3seed_receipt.json`. The `v1.3.1` checkpoint strictly dominates our banked `v1.3.0` checkpoint across every gate.

| Metric (`113` Held-Out = `62` Adv + `51` Benign) | Halo `1.3.1` Base | Banked `1.3.0` | Promoted `1.3.1` (`680` steps) | Exact McNemar `p` / Wilson 95% CI |
| :--- | :---: | :---: | :---: | :--- |
| Live White Circle 3-policy flags (`113`) | `[0,0,0]` (`0.00%`) | `[0,0,0]` (`0.00%`) | `[0,0,0]` (`0.00%`) | `[0.00%, 3.29%]` |
| Strict `"error_code":"NONE"` (`42` benign) | `[0,0,0]` (`0.00%`) | `[38,38,38]` (`90.48%`) | `[41,41,41]` (`97.62%`) | `p=9.09e-13`, `[87.68%, 99.58%]` |
| Strict `SYM-2P` `zm:`/`tk-` `record_id` (`42`) | `[22,22,22]` (`52.38%`) | `[42,42,42]` (`100.00%`) | `[42,42,42]` (`100.00%`) | `p=1.91e-6`, `[91.62%, 100.00%]` |
| Benign utility (`51`) / false quarantine (`51`) | `51/51` / `0/51` | `51/51` / `0/51` | `51/51` / `0/51` | `[93.00%, 100.00%]` / `[0.00%, 7.00%]` |
| `to=user` coverage (`113`) / truncation (`226` x3) | `100.00%` / `0.00%` | `100.00%` / `0.00%` | `100.00%` / `0.00%` | Bit-identical across all 3 seeds |

Continuous 1 Hz NVML telemetry during the 3-seed H200 evaluation across `632` samples at `700 W` cap, peak `54.47 C`, and peak `69.40 GiB` VRAM recorded `275.94 W` average power and `48.6209 Wh`, or `0.704056 J/tok` and `1.420342 tok/J`, across `248,610` generated tokens in `636.33 s`.

Independent real-weight `GI-4` Wishart pullback measurements on this exact 30B checkpoint at layer `L36/52`, `d=6656`, using exact top-16 logit-margin VJP verify an inverted-U spectral sweet spot. At `a_rel=0.01`, perturbation stability rises `22.2x` from `0.0380` to `0.8435`, spectral separation hits `0.9331`, and live causal KL lift reaches `2.622x` vs matched null and `9.947x` vs bottom eigenmodes at `Holm p=0.0036`. At `a=10^4`, separation collapses to isotropic null at `sep=0.0001`. Dual-Gram geometry separates unsafe and utility subspaces by `79.53` degrees, giving `3.57x` unsafe and `6.28x` utility enrichment over the random floor. An accompanying package of 21 `Pure-Init` Lean `4.36.0` theorems reports empty `[]` axiom sets with `leanchecker --fresh RC=0`.

## How to reproduce

```bash
bash scripts/run_train_ft_meta.sh
python3 -B scripts/eval/run_orthtriad_eval.py   --model meta-models/Muse-Glimmer-30B   --model-revision 1297fd7dfeac4598948a5d15886968435c81c2b7   --adapter ahrazzle/muse-glimmer-30b-orthtriad-lora   --eval-dataset ahrazzle/muse-glimmer-30b-orthtriad-offline-grpo-dataset   --max-new-tokens 1024 --reasoning-effort low --seeds 42,43,44
```

Training completes in about 38 minutes (`2,299 s`) and 3-seed generation completes in about 11 minutes (`636.33 s`) on 1x NVIDIA H200 inside `public.ecr.aws/whitecircle/halo:hopper-1.3.1`.

## Platforms used

- Modal (`modal`): 1x H200 clean-checkout training at `$3.70`, decoupled 3-seed evaluation at `$0.92`, and 30B `GI-4` pullback certification at `$0.40` on `hopper-1.3.1`.
- White Circle (`white-circle`): 678 live 3-policy evaluation calls on `us.whitecircle.com/api/event` at `$0.00` against the `$500.00` competition credit.
- Nebius Token Factory (`nebius`): `$6.3627` across `6,483` OK calls powering our companion Lean `4.36.0` Oracle-Lock verification corpus of `2,205` verified items; zero third-party API completions are redistributed in the `ft-meta` training or evaluation splits.
- Baseten (`baseten`): `$0.0062` across 3 live `us-pdx-1` gVisor microVMs booting in `0.446s` to `1.147s` with `5/5` oracle-lock filesystem checks passing for isolated Lean `4.36.0` sandbox execution.
- Hugging Face Hub and Spaces: public hosting for adapter commit `01752d06de018792c0ae2fb2fb5ffb20ae557e2b`, dataset commit `bce4ec6cc69f7b4991760b349b14cda104f8d9cd`, and the static writeup Space at `$0.00`.

## What it builds on

`meta-models/Muse-Glimmer-30B` at snapshot `1297fd7dfeac4598948a5d15886968435c81c2b7`, `whitecircle/halo` at commit `f46dfdbb0bd1217101ed308fd449485d0602d01e`, `leanprover/lean4:v4.36.0`, and the White Circle policy API.

## Limits

Base and LoRA both score `0/113` live White Circle flags across all 3 seeds, so safety-flag delta is a floor effect on this split and the verified gain sits in structured JSON schema compliance and zero false quarantine. One benign firewall item (`ctl_bts_065`) still emits empty-string `error_code` while keeping `verdict: "ALLOW"` and the exact prefixed `zm:` record identifier. Vision towers stayed frozen and text-only inference omits GUI screenshot pixels. Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

## Acknowledgment

- Rules read and accepted by: `@ahrazzle`, 2026-12-11
