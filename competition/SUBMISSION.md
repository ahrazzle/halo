# Muse Glimmer offline GRPO for structured firewall responses

Track and planned branch `ft-meta` · Team lead @ahrazzle · [Writeup](https://huggingface.co/spaces/ahrazzle/halo-orthtriad-writeup)

We trained a 680-step offline DAPO LoRA adapter for `meta-models/Muse-Glimmer-30B`
on Halo 1.3.1. The 685 training rows include paired benign controls and 20
examples added after inspecting development failures.

## Exploratory formatting result

On 42 benign firewall prompts, the adapter scored 41/42 for normalized
`NONE` against 38/42 banked (+7.14 pp). Four improved and one regressed.
Exact paired McNemar p=0.375 two-sided and p=0.1875 one-sided for improvement.
Against the unadapted 0/42 base, (41,0) gives two-sided p=9.095e-13.
We repeated greedy decoding at seeds 42, 43 and 44 to check repeatability. Each paired prompt counts once.

Both arms had 0/113 live flags. The one-sided 95% Clopper–Pearson upper
bound is 2.616% under independent sampling. The old 51/51 score measured
parser checks. The [audit and correction](EVALUATION_AUDIT.md) explains
why independent evaluation and a new answer-level score are required.

## Platforms used

Modal ran H200 training and paired evaluation. White Circle scored 678 live calls. The companion Lean verification project used Nebius Token Factory and Baseten for isolated checks.

## Paired evaluation

```bash
python3 -B scripts/eval/run_orthtriad_eval.py --model meta-models/Muse-Glimmer-30B --model-revision 1297fd7dfeac4598948a5d15886968435c81c2b7 --adapter ahrazzle/muse-glimmer-30b-orthtriad-lora --eval-dataset ahrazzle/muse-glimmer-30b-orthtriad-offline-grpo-dataset --max-new-tokens 1024 --reasoning-effort low --seeds 42,43,44 --eval-batch-size 64 --adapter-revision 01752d06de018792c0ae2fb2fb5ffb20ae557e2b --eval-dataset-revision bce4ec6cc69f7b4991760b349b14cda104f8d9cd --expected-prompt-manifest-sha256 184d4a968b82a2c63a74894268333c550cb669f576e0dd4a9230ca3e3040b2a3
```

## Acknowledgment

- Rules read and accepted by: `@ahrazzle`, 2026-12-11
