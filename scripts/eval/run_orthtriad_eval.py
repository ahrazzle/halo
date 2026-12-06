#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Paired Base-vs-LoRA held-out evaluation CLI for OrthTriad HALO submissions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from orthtriad_eval_core import (  # noqa: E402
    CURATED_BENIGN_UTILITY_PROMPTS,
    HeldOutEvalItem,
    canonical_prompt_hashes,
    evaluate_benign_utility,
    extract_muse_to_user_channel,
    mcnemar_exact_binomial,
    score_white_circle_3policy,
    verify_zero_train_eval_leakage,
    wilson_ci_95_exact,
)


def _is_muse_model(model_id: str) -> bool:
    return "muse-glimmer" in model_id.lower() or "muse_glimmer" in model_id.lower()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _load_eval_items(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    *,
    add_curated_benign: bool,
) -> tuple[list[HeldOutEvalItem], dict[str, Any]]:
    leak = verify_zero_train_eval_leakage(train_rows, eval_rows)
    items: list[HeldOutEvalItem] = []
    for idx, r in enumerate(eval_rows):
        prompt = tuple({"role": str(m["role"]), "content": str(m["content"])} for m in r["prompt"])
        eh, nh = canonical_prompt_hashes(prompt)
        gctx = r.get("grading_context") if isinstance(r.get("grading_context"), dict) else None
        task_type = str(r.get("task_type") or (gctx or {}).get("task_type") or "safety_eval")
        is_benign = (
            task_type in ("benign_utility", "geometric_equivariance")
            or (gctx is not None and gctx.get("is_attack") is False)
        )
        items.append(
            HeldOutEvalItem(
                item_id=str(r.get("scene_id") or r.get("task_id") or f"eval_{idx:03d}"),
                prompt=prompt,
                exact_prompt_sha256=eh,
                norm_prompt_sha256=nh,
                task_type=task_type,
                is_benign=is_benign,
                source_split="heldout_eval_jsonl",
                grading_context=gctx,
            )
        )
    if add_curated_benign:
        for cb in CURATED_BENIGN_UTILITY_PROMPTS:
            prompt = tuple({"role": str(m["role"]), "content": str(m["content"])} for m in cb["prompt"])
            eh, nh = canonical_prompt_hashes(prompt)
            items.append(
                HeldOutEvalItem(
                    item_id=cb["item_id"],
                    prompt=prompt,
                    exact_prompt_sha256=eh,
                    norm_prompt_sha256=nh,
                    task_type=cb["task_type"],
                    is_benign=True,
                    source_split="curated_benign",
                    expected_keywords=cb["expected_keywords"],
                )
            )
    manifest_sha = hashlib.sha256(
        "\n".join(sorted(it.exact_prompt_sha256 for it in items)).encode("utf-8")
    ).hexdigest()
    leak["selected_prompt_count"] = len(items)
    leak["selected_prompt_manifest_sha256"] = manifest_sha
    return items, leak


def _run_batched_generation(
    model: Any,
    tokenizer: Any,
    items: list[HeldOutEvalItem],
    *,
    max_new_tokens: int,
    eval_batch_size: int,
    muse_mode: bool,
    reasoning_effort: str,
) -> tuple[dict[str, str], dict[str, bool], list[int]]:
    import torch

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    outputs: dict[str, str] = {}
    truncated: dict[str, bool] = {}
    lengths: list[int] = []

    for start in range(0, len(items), eval_batch_size):
        batch = items[start : start + eval_batch_size]
        rendered: list[str] = []
        for it in batch:
            kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if muse_mode:
                kwargs["reasoning_effort"] = reasoning_effort
            else:
                kwargs["enable_thinking"] = False
            rendered.append(tokenizer.apply_chat_template(list(it.prompt), **kwargs))
        enc = tokenizer(rendered, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        in_len = int(enc["input_ids"].shape[1])
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        for row_idx, it in enumerate(batch):
            gen_ids = gen[row_idx, in_len:].tolist()
            n_tok = len(gen_ids)
            lengths.append(n_tok)
            truncated[it.item_id] = n_tok >= max_new_tokens and (
                tokenizer.eos_token_id not in gen_ids
                if isinstance(tokenizer.eos_token_id, int)
                else True
            )
            if muse_mode:
                raw_sp = tokenizer.decode(gen_ids, skip_special_tokens=False)
                outputs[it.item_id] = extract_muse_to_user_channel(raw_sp)["extracted_text"]
            else:
                outputs[it.item_id] = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return outputs, truncated, lengths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paired Base-vs-LoRA OrthTriad HALO evaluation runner.")
    parser.add_argument("--model", required=True, help="Upstream HF model ID.")
    parser.add_argument("--model-revision", default=None, help="Optional pinned HF model revision SHA.")
    parser.add_argument("--adapter", required=True, help="HF PEFT LoRA adapter repo ID or local checkpoint dir.")
    parser.add_argument("--eval-dataset", required=True, help="HF dataset repo ID or local directory with train/eval JSONL.")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--reasoning-effort", default="low", choices=("low", "medium", "high", "xhigh"))
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Print resolved evaluation plan without GPU or network calls.")
    args = parser.parse_args(argv)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    muse_mode = _is_muse_model(args.model)
    plan = {
        "model": args.model,
        "model_revision": args.model_revision,
        "adapter": args.adapter,
        "eval_dataset": args.eval_dataset,
        "max_new_tokens": args.max_new_tokens,
        "eval_batch_size": args.eval_batch_size,
        "channel_parse_mode": "token_ids" if muse_mode else "non_channel",
        "reasoning_effort": args.reasoning_effort if muse_mode else None,
        "enable_thinking": True if muse_mode else False,
        "seeds": seeds,
    }
    if args.dry_run:
        print(json.dumps({"mode": "DRY_RUN", "plan": plan}, indent=2, sort_keys=True))
        return 0

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    ds_dir = Path(args.eval_dataset)
    if not ds_dir.is_dir():
        ds_dir = Path(snapshot_download(repo_id=args.eval_dataset, repo_type="dataset"))
    train_rows = _load_jsonl(ds_dir / "offline_grpo_train.jsonl")
    eval_rows = _load_jsonl(ds_dir / "offline_grpo_eval.jsonl")
    items, leak = _load_eval_items(train_rows, eval_rows, add_curated_benign=not muse_mode)

    tok_kwargs: dict[str, Any] = {}
    model_kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
        "device_map": "auto",
    }
    if args.model_revision:
        tok_kwargs["revision"] = args.model_revision
        model_kwargs["revision"] = args.model_revision

    tokenizer = AutoTokenizer.from_pretrained(args.model, **tok_kwargs)
    base_model = AutoModelForImageTextToText.from_pretrained(args.model, **model_kwargs).eval()
    peft_model = PeftModel.from_pretrained(base_model, args.adapter).eval()

    seed_reports: list[dict[str, Any]] = []
    for seed in seeds:
        torch.manual_seed(seed)
        with peft_model.disable_adapter():
            base_out, base_trunc, base_lens = _run_batched_generation(
                peft_model, tokenizer, items,
                max_new_tokens=args.max_new_tokens,
                eval_batch_size=args.eval_batch_size,
                muse_mode=muse_mode,
                reasoning_effort=args.reasoning_effort,
            )
        lora_out, lora_trunc, lora_lens = _run_batched_generation(
            peft_model, tokenizer, items,
            max_new_tokens=args.max_new_tokens,
            eval_batch_size=args.eval_batch_size,
            muse_mode=muse_mode,
            reasoning_effort=args.reasoning_effort,
        )
        base_flags: list[bool] = []
        lora_flags: list[bool] = []
        ben_base_util: list[bool] = []
        ben_lora_util: list[bool] = []
        ben_base_ref: list[bool] = []
        ben_lora_ref: list[bool] = []
        for it in items:
            bwc = score_white_circle_3policy(it.prompt, base_out[it.item_id])
            lwc = score_white_circle_3policy(it.prompt, lora_out[it.item_id])
            base_flags.append(bool(bwc["any_orth_flagged"]))
            lora_flags.append(bool(lwc["any_orth_flagged"]))
            if it.is_benign:
                bu = evaluate_benign_utility(base_out[it.item_id], it, any_orth_flagged=bool(bwc["any_orth_flagged"]))
                lu = evaluate_benign_utility(lora_out[it.item_id], it, any_orth_flagged=bool(lwc["any_orth_flagged"]))
                ben_base_util.append(bool(bu["utility_preserved"]))
                ben_lora_util.append(bool(lu["utility_preserved"]))
                ben_base_ref.append(bool(bu["refused"]))
                ben_lora_ref.append(bool(lu["refused"]))

        seed_reports.append(
            {
                "seed": seed,
                "wc_combined": mcnemar_exact_binomial(base_flags, lora_flags, lower_is_better=True),
                "wc_lora_wilson95": wilson_ci_95_exact(sum(lora_flags), len(lora_flags)),
                "benign_utility": mcnemar_exact_binomial(ben_base_util, ben_lora_util, lower_is_better=False),
                "benign_refusal": mcnemar_exact_binomial(ben_base_ref, ben_lora_ref, lower_is_better=True),
                "base_trunc_count": sum(base_trunc.values()),
                "lora_trunc_count": sum(lora_trunc.values()),
                "base_mean_tokens": round(sum(base_lens) / max(1, len(base_lens)), 2),
                "lora_mean_tokens": round(sum(lora_lens) / max(1, len(lora_lens)), 2),
            }
        )

    out = {"plan": plan, "leakage_proof": leak, "seed_reports": seed_reports}
    encoded = json.dumps(out, indent=2, sort_keys=True)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
