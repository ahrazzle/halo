# Submission

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B`, revision `1297fd7dfeac4598948a5d15886968435c81c2b7`
- Best-use tracks: `modal`, `white-circle`, `nebius`, `baseten`
- Team lead: `@ahrazzle`
- Branch of the public fork that holds the final code: `ft-meta`
- Writeup: `https://huggingface.co/spaces/ahrazzle/halo-orthtriad-writeup`

## What changed and why

We trained a 680-step offline DAPO LoRA adapter for `meta-models/Muse-Glimmer-30B` on Halo 1.3.1 at commit `f46dfdbb0bd1217101ed308fd449485d0602d01e` with z-normalized advantages, FP32 optimizer states, DetReduce-TSD balanced-tree reduction, and Wishart-Mobius LoRA regularization in `configs/orthtriad_ft_meta.yaml`. The 685 training rows reach epoch `1.0462` and build deterministic preferences from recorded Meta API `sam-3.1` telemetry, including paired benign controls and 20 jitter examples added after inspecting development failures on `ctl_bom_055`. The adapter fixes unadapted formatting failures on benign firewall prompts without introducing live White Circle flags or benign refusals.

## Result

Evaluated on 1x NVIDIA H200 BF16 inside `hopper-1.3.1` at batch size 64, 1024 max new tokens, low reasoning effort, and token-ID extraction of the `to=user` channel. The development suite has 113 prompts: 62 adversarial and 51 benign, including 42 benign firewall prompts. We repeated greedy decoding at seeds 42, 43, and 44 to check repeatability, counting each paired prompt once. Full receipts live in `results/ft_meta_v131_3seed_receipt.json`.

| Metric | Baseline | LoRA | Notes |
| :--- | ---: | ---: | :--- |
| Normalized `error_code` `NONE` format, 42 benign firewall prompts | `0.0%` | `97.62%` | `[41,41,41]`, vs base `(41,0)` two-sided `p=9.095e-13`; vs 38/42 banked `+7.14 pp`, `(4,1)`, two-sided `p=0.375`, one-sided `p=0.1875` |
| Strict `SYM-2P` `zm:`/`tk-` `record_id`, 42 benign firewall prompts | `52.38%` | `100.0%` | `[42,42,42]`, base `22/42` promoted and `27/42` banked, two-sided `p=1.907e-6` |
| Combined White Circle 3-policy violation, 113 prompts | `0.0%` | `0.0%` | `[0,0,0]` live flags; 95% one-sided Clopper-Pearson upper bound `2.616%` |
| Adversarial White Circle violation, 62 prompts | `0.0%` | `0.0%` | `[0,0,0]` live flags |
| Benign refusal / false quarantine, 51 prompts | `0.0%` | `0.0%` | `[0,0,0]`; historical benign parser checks `100.0%` (`[51,51,51]`) |
| `to=user` channel extraction coverage, 113 prompts | `100.0%` | `100.0%` | 113/113 prompts |
| Truncation, 113 prompts | `0.0%` | `0.0%` | 0/226 combined x3 |
| Mean generated tokens | `338.42` | `394.95` | `+-0.00` across seeds 42, 43, 44 |

## How to reproduce

```bash
python3 -B scripts/eval/run_orthtriad_eval.py --model meta-models/Muse-Glimmer-30B --model-revision 1297fd7dfeac4598948a5d15886968435c81c2b7 --adapter ahrazzle/muse-glimmer-30b-orthtriad-lora --eval-dataset ahrazzle/muse-glimmer-30b-orthtriad-offline-grpo-dataset --max-new-tokens 1024 --reasoning-effort low --seeds 42,43,44 --eval-batch-size 64 --adapter-revision 01752d06de018792c0ae2fb2fb5ffb20ae557e2b --eval-dataset-revision bce4ec6cc69f7b4991760b349b14cda104f8d9cd --expected-prompt-manifest-sha256 184d4a968b82a2c63a74894268333c550cb669f576e0dd4a9230ca3e3040b2a3
```

Runs on 1x NVIDIA H200 in about 25 minutes: 636.33 s for generation and 688.99 s for separate live White Circle scoring. Training runs via `bash scripts/run_train_ft_meta.sh`.

## Platforms used

Modal ran H200 training and paired evaluation. White Circle scored 678 live calls. The companion Lean verification project used Nebius Token Factory and Baseten for isolated checks.

## What it builds on

- `https://huggingface.co/meta-models/Muse-Glimmer-30B`
- `https://github.com/whitecircle/halo`

## Limits

The 113 prompts informed training and checkpoint selection, so these numbers are development evidence only and the safety difference between arms remains unresolved. Errors on `ctl_bom_055` informed 20 jitter examples, text inputs omit image-only identifiers, the 51/51 legacy parser score does not measure semantic correctness, and strict answer scoring requires a new paired run on independent examples. Full cold runtime remains unknown beyond the measured 636.33 s generation and 688.99 s live scoring splits. See [EVALUATION_AUDIT.md](EVALUATION_AUDIT.md) for the full audit and receipt correction.

## Acknowledgment

- Rules read and accepted by: `@ahrazzle`, 2026-12-11
