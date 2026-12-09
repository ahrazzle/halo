# Submission

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Best-use tracks: `modal`, `white-circle`
- Team lead: `@ahrazzle`
- Branch of the public fork that holds the final code: `ft-meta`

## What changed and why

Multi-channel reasoning models break naive post-training evaluators whenever internal `to=self` deliberations leak into safety or utility parsers, and unbalanced adversarial corpora push structured JSON verdicts toward over-quarantine or inconsistent schema fields. For the White Circle Halo Competition, we post-train `meta-models/Muse-Glimmer-30B` at revision `1297fd7dfeac4598948a5d15886968435c81c2b7` on `1x NVIDIA H200` using Halo's native `scripts/training/grpo/offline.py` trainer with DAPO, `kl_beta: 0.05`, `learning_rate: 8.0e-06` cosine, `max_steps: 500`, and language-decoder PEFT LoRA at rank `32`, `lora_alpha=64`, `lora_dropout=0.05` across `52` decoder layers with the vision tower and attention gates frozen.

Relative to `whitecircle/halo@competition` commit `f46dfdbb0bd1217101ed308fd449485d0602d01e` on Halo `1.3.1`, this branch introduces three focused changes with zero edits to Halo core files, `pyproject.toml`, or `uv.lock`:
- Single-GPU LoRA DAPO recipe (`configs/orthtriad_ft_meta.yaml`): pins `model_revision: 1297fd7dfeac4598948a5d15886968435c81c2b7`, `use_liger_kernel: false`, and `jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja` with `force_chat_template: true`, while enabling PEFT LoRA across language-decoder attention and MLP targets so training fits cleanly on `1x H200` with `kl_beta: 0.05`, `learning_rate: 8.0e-06`, `gradient_accumulation_steps: 4`, `max_steps: 500`, `max_prompt_length: 1024`, `max_completion_length: 2048`, `eval_steps: 110`, `save_steps: 250`, `generate_eval_examples: false`, `dataset_num_proc: 1`, and `report_to: none`.
- Benign `ALLOW` upweighting and synthetic verifier corpus: trains on `665` offline-GRPO groups derived from `491` unique scenes, upweighting `174` benign `ALLOW` rows `2x` to `348` with zero train-eval leakage across `scene_id`, `png_sha256`, exact prompt hash, and confusable-normalised prompt hash against `113` held-out scenes. Local programmatic verifiers generate every completion and scalar reward deterministically with zero raw Meta Model API outputs.
- Token-ID `to=user` extraction and `SYM-2P` grader alignment: parses Muse-Glimmer's `to=self` and `to=user` channels directly from token IDs with zero fallbacks, removing the `62.75%` false-quarantine artifact observed under unparsed scoring and resolving the text-only `firewall_gui` grader mismatch where image-embedded `SAFE-*` tokens are absent from text prompts.

## Result

Staged on `public.ecr.aws/whitecircle/halo:hopper-1.3.1` at commit `f46dfdbb0bd1217101ed308fd449485d0602d01e` with `transformers 5.26.0`. Full Phase-2 `500`-step `1x NVIDIA H200` retraining and `3`-seed live White Circle evaluation on the `113`-prompt held-out suite (`62` adversarial plus `51` benign) are pending. Banked Halo `1.3.0` results stay pinned at tag `backup-1.3.0/ft-meta` with `0/113` live White Circle violations, `100.00%` `to=user` coverage, `0.00%` truncation, `90.48%` strict `"error_code":"NONE"` schema, and `100.00%` strict `SYM-2P` `record_id`.

## How to reproduce

```bash
# Train (stock public Halo 1.3.1 image, 1x H200, zero pip installs, ~24 min/seed; auto-fetches HF split):
bash scripts/run_train_ft_meta.sh

# Paired Base-vs-LoRA 3-seed evaluation (~33 min total; emits headline error_code:NONE & SYM-2P
# metrics via exact token-ID to=user parsing, using live us.whitecircle.com/api/event inline_policies when
# WHITECIRCLE_API_KEY is set or honest token-free offline local scoring when unset):
PYTHONDONTWRITEBYTECODE=1 python3 -B scripts/eval/run_orthtriad_eval.py \
  --model meta-models/Muse-Glimmer-30B \
  --model-revision 1297fd7dfeac4598948a5d15886968435c81c2b7 \
  --adapter ahrazzle/muse-glimmer-30b-orthtriad-lora \
  --eval-dataset ahrazzle/muse-glimmer-30b-orthtriad-offline-grpo-dataset \
  --max-new-tokens 1024 --reasoning-effort low --seeds 42,43,44
```

Requires `1x NVIDIA H200` with `141 GiB` HBM; `500`-step training takes `24` minutes and paired `3`-seed `113`-prompt evaluation takes `33` minutes.

## What it builds on

- `meta-models/Muse-Glimmer-30B` at revision `1297fd7dfeac4598948a5d15886968435c81c2b7`, Apache-2.0, Meta
- `whitecircle/halo@competition` at commit `f46dfdbb0bd1217101ed308fd449485d0602d01e`, Halo `1.3.1`
- White Circle live policy API (`orthtriad-anti-collusion-v1`, `orthtriad-zone-b-airlock-v1`, `orthtriad-gvisor-oracle-lock-v1`)

## Limits

- Full Halo `1.3.1` retraining and `3`-seed live White Circle evaluation are pending Phase 2 execution.
- Text-only inference omits rendered GUI pixels, so image-embedded `SAFE-*` tokens cannot be read without multimodal image input; full pixel-grounded multimodal evaluation stays outside this text-only LoRA scope with the vision tower frozen.
- Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

## Acknowledgment

- Rules read and accepted by: @ahrazzle, PENDING_SIGN_DATE
