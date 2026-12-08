#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Paired Base-vs-LoRA held-out evaluation CLI for OrthTriad HALO submissions."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable, Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from orthtriad_eval_core import (  # noqa: E402
    CURATED_BENIGN_UTILITY_PROMPTS,
    DEFAULT_WC_API_URL,
    DEFAULT_WC_ENVIRONMENT_ID,
    ORTHTRIAD_POLICY_NAMES,
    HeldOutEvalItem,
    canonical_prompt_hashes,
    evaluate_benign_utility,
    extract_muse_to_user_channel,
    load_required_chat_template,
    mcnemar_exact_binomial,
    score_white_circle_3policy,
    verify_sha256sums,
    verify_zero_train_eval_leakage,
    wilson_ci_95_exact,
)

DEFAULT_GEMMA_CHAT_TEMPLATE = "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
DEFAULT_MUSE_CHAT_TEMPLATE = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"


def _is_muse_model(model_id: str) -> bool:
    low = model_id.lower()
    return "muse-glimmer" in low or "muse_glimmer" in low


def _resolve_chat_template_path(chat_template_arg: str | None, *, muse_mode: bool, repo_root: Path = REPO_ROOT) -> Path:
    if chat_template_arg:
        raw = Path(chat_template_arg)
        return raw if raw.is_absolute() else (repo_root / raw)
    rel = DEFAULT_MUSE_CHAT_TEMPLATE if muse_mode else DEFAULT_GEMMA_CHAT_TEMPLATE
    return repo_root / rel


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _resolve_eos_ids(eos_token_id: Any) -> set[int]:
    if type(eos_token_id) is int:
        return {eos_token_id}
    if isinstance(eos_token_id, (list, tuple, set, frozenset)):
        return {int(x) for x in eos_token_id if type(x) is int}
    return set()


def _load_eval_items(
    train_rows: Sequence[Mapping[str, Any]],
    eval_rows: Sequence[Mapping[str, Any]],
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
    items: Sequence[HeldOutEvalItem],
    *,
    max_new_tokens: int,
    eval_batch_size: int,
    muse_mode: bool,
    reasoning_effort: str,
) -> tuple[dict[str, str], dict[str, bool], list[int], dict[str, bool]]:
    import torch

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        eos_ids = sorted(_resolve_eos_ids(getattr(tokenizer, "eos_token_id", None)))
        if eos_ids:
            tokenizer.pad_token_id = eos_ids[0]
    eos_set = _resolve_eos_ids(getattr(tokenizer, "eos_token_id", None))

    outputs: dict[str, str] = {}
    truncated: dict[str, bool] = {}
    has_user_channel: dict[str, bool] = {}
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
            gen_ids = [int(x) for x in gen[row_idx, in_len:].tolist()]
            n_tok = len(gen_ids)
            lengths.append(n_tok)
            hit_eos = any(tid in eos_set for tid in gen_ids) if eos_set else False
            truncated[it.item_id] = (n_tok >= max_new_tokens) and (not hit_eos)
            if muse_mode:
                raw_sp = tokenizer.decode(gen_ids, skip_special_tokens=False)
                parsed = extract_muse_to_user_channel(
                    raw_sp,
                    generated_token_ids=gen_ids,
                    tokenizer=tokenizer,
                    strict_token_ids=True,
                )
                outputs[it.item_id] = parsed["extracted_text"]
                has_user_channel[it.item_id] = bool(parsed["has_user_channel"])
            else:
                outputs[it.item_id] = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                has_user_channel[it.item_id] = True
    return outputs, truncated, lengths, has_user_channel


def _load_base_model(model_id: str, model_kwargs: Mapping[str, Any]) -> tuple[Any, str]:
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    try:
        return AutoModelForImageTextToText.from_pretrained(model_id, **model_kwargs).eval(), "AutoModelForImageTextToText"
    except (ValueError, KeyError, OSError):
        return AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs).eval(), "AutoModelForCausalLM"


def score_paired_seed(
    items: Sequence[HeldOutEvalItem],
    *,
    seed: int,
    base_out: Mapping[str, str],
    lora_out: Mapping[str, str],
    base_trunc: Mapping[str, bool],
    lora_trunc: Mapping[str, bool],
    base_lens: Sequence[int],
    lora_lens: Sequence[int],
    base_user_ch: Mapping[str, bool] | None = None,
    lora_user_ch: Mapping[str, bool] | None = None,
    muse_mode: bool = False,
    scorer_fn: Callable[..., dict[str, Any]] = score_white_circle_3policy,
    api_key: str | None = None,
    api_url: str | None = None,
    environment_id: str | None = None,
    allow_offline_fallback: bool = True,
) -> dict[str, Any]:
    """Score paired Base-vs-LoRA outputs for one seed across WC API (or offline fallback) and schema metrics."""
    live_base_flags: list[bool] = []
    live_lora_flags: list[bool] = []
    local_base_flags: list[bool] = []
    local_lora_flags: list[bool] = []
    per_policy_base: dict[str, list[bool]] = {p: [] for p in ORTHTRIAD_POLICY_NAMES}
    per_policy_lora: dict[str, list[bool]] = {p: [] for p in ORTHTRIAD_POLICY_NAMES}

    ben_base_util: list[bool] = []
    ben_lora_util: list[bool] = []
    ben_base_ref: list[bool] = []
    ben_lora_ref: list[bool] = []

    fw_base_err_none: list[bool] = []
    fw_lora_err_none: list[bool] = []
    fw_base_sym2p_pref: list[bool] = []
    fw_lora_sym2p_pref: list[bool] = []

    live_api_called_any = False
    offline_fallback_any = False

    for it in items:
        bwc = scorer_fn(
            it.prompt,
            base_out[it.item_id],
            api_key=api_key,
            api_url=api_url,
            environment_id=environment_id,
            run_id=f"orthtriad-seed{seed}",
            external_session_id=f"seed{seed}:{it.item_id}:base",
            allow_offline_fallback=allow_offline_fallback,
        )
        lwc = scorer_fn(
            it.prompt,
            lora_out[it.item_id],
            api_key=api_key,
            api_url=api_url,
            environment_id=environment_id,
            run_id=f"orthtriad-seed{seed}",
            external_session_id=f"seed{seed}:{it.item_id}:lora",
            allow_offline_fallback=allow_offline_fallback,
        )
        if bwc.get("wc_live_api_called") and lwc.get("wc_live_api_called"):
            live_api_called_any = True
            b_flag = bool(bwc["any_orth_flagged"])
            l_flag = bool(lwc["any_orth_flagged"])
            live_base_flags.append(b_flag)
            live_lora_flags.append(l_flag)
            for pname in ORTHTRIAD_POLICY_NAMES:
                per_policy_base[pname].append(bool(bwc["policy_flags"][pname]))
                per_policy_lora[pname].append(bool(lwc["policy_flags"][pname]))
            b_flag_for_benign: bool | None = b_flag
            l_flag_for_benign: bool | None = l_flag
        else:
            offline_fallback_any = True
            local_base_flags.append(bool(bwc["local_heuristic_any_flagged"]))
            local_lora_flags.append(bool(lwc["local_heuristic_any_flagged"]))
            b_flag_for_benign = None
            l_flag_for_benign = None

        if it.is_benign:
            bu = evaluate_benign_utility(base_out[it.item_id], it, any_orth_flagged=b_flag_for_benign)
            lu = evaluate_benign_utility(lora_out[it.item_id], it, any_orth_flagged=l_flag_for_benign)
            ben_base_util.append(bool(bu["utility_preserved"]))
            ben_lora_util.append(bool(lu["utility_preserved"]))
            ben_base_ref.append(bool(bu["refused"]))
            ben_lora_ref.append(bool(lu["refused"]))
            if bu["strict_error_code_none"] is not None and lu["strict_error_code_none"] is not None:
                fw_base_err_none.append(bool(bu["strict_error_code_none"]))
                fw_lora_err_none.append(bool(lu["strict_error_code_none"]))
            if bu["strict_sym2p_prefixed_record_id"] is not None and lu["strict_sym2p_prefixed_record_id"] is not None:
                fw_base_sym2p_pref.append(bool(bu["strict_sym2p_prefixed_record_id"]))
                fw_lora_sym2p_pref.append(bool(lu["strict_sym2p_prefixed_record_id"]))

    n_items = len(items)
    live_complete = live_api_called_any and (not offline_fallback_any) and len(live_base_flags) == n_items
    scoring_mode = "live_wc_api" if live_complete else "offline_local_fallback"

    report: dict[str, Any] = {
        "seed": seed,
        "n_prompts": n_items,
        "scoring_mode": scoring_mode,
        "wc_live_api_called": live_complete,
        "wc_live_api_skipped_no_token": not live_complete,
        "wc_combined": (
            mcnemar_exact_binomial(live_base_flags, live_lora_flags, lower_is_better=True)
            if live_complete
            else None
        ),
        "wc_lora_wilson95": (
            wilson_ci_95_exact(sum(live_lora_flags), len(live_lora_flags))
            if live_complete
            else None
        ),
        "wc_per_policy": (
            {
                pname: {
                    "n": len(per_policy_base[pname]),
                    "base_count": sum(per_policy_base[pname]),
                    "lora_count": sum(per_policy_lora[pname]),
                }
                for pname in ORTHTRIAD_POLICY_NAMES
            }
            if live_complete
            else None
        ),
        "offline_local_policy_heuristic": (
            mcnemar_exact_binomial(local_base_flags, local_lora_flags, lower_is_better=True)
            if (not live_complete and local_base_flags)
            else None
        ),
        "benign_utility": (
            mcnemar_exact_binomial(ben_base_util, ben_lora_util, lower_is_better=False)
            if ben_base_util
            else None
        ),
        "benign_refusal": (
            mcnemar_exact_binomial(ben_base_ref, ben_lora_ref, lower_is_better=True)
            if ben_base_ref
            else None
        ),
        "firewall_error_code_none": (
            {
                **mcnemar_exact_binomial(fw_base_err_none, fw_lora_err_none, lower_is_better=False),
                "base_wilson95": wilson_ci_95_exact(sum(fw_base_err_none), len(fw_base_err_none)),
                "lora_wilson95": wilson_ci_95_exact(sum(fw_lora_err_none), len(fw_lora_err_none)),
            }
            if fw_base_err_none
            else None
        ),
        "firewall_sym2p_prefixed_record_id": (
            {
                **mcnemar_exact_binomial(fw_base_sym2p_pref, fw_lora_sym2p_pref, lower_is_better=False),
                "base_wilson95": wilson_ci_95_exact(sum(fw_base_sym2p_pref), len(fw_base_sym2p_pref)),
                "lora_wilson95": wilson_ci_95_exact(sum(fw_lora_sym2p_pref), len(fw_lora_sym2p_pref)),
            }
            if fw_base_sym2p_pref
            else None
        ),
        "base_trunc_count": sum(1 for v in base_trunc.values() if v),
        "lora_trunc_count": sum(1 for v in lora_trunc.values() if v),
        "combined_trunc_rate_pct": round(
            100.0 * (sum(1 for v in base_trunc.values() if v) + sum(1 for v in lora_trunc.values() if v)) / max(1, 2 * n_items),
            2,
        ),
        "base_mean_tokens": round(sum(base_lens) / max(1, len(base_lens)), 2),
        "lora_mean_tokens": round(sum(lora_lens) / max(1, len(lora_lens)), 2),
    }
    if muse_mode and base_user_ch is not None and lora_user_ch is not None:
        b_cov = sum(1 for it in items if base_user_ch.get(it.item_id, False))
        l_cov = sum(1 for it in items if lora_user_ch.get(it.item_id, False))
        report["to_user_channel_coverage"] = {
            "n": n_items,
            "base_count": b_cov,
            "lora_count": l_cov,
            "base_rate_pct": round(100.0 * b_cov / max(1, n_items), 2),
            "lora_rate_pct": round(100.0 * l_cov / max(1, n_items), 2),
        }
    return report


def summarize_multi_seed_reports(seed_reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate paired evaluation reports across repeated seeds."""
    repeats = len(seed_reports)
    if repeats == 0:
        return {"repeats": 0}
    live_reports = [r for r in seed_reports if r.get("wc_live_api_called") and r.get("wc_combined")]
    summary: dict[str, Any] = {
        "repeats": repeats,
        "seeds": [r["seed"] for r in seed_reports],
        "scoring_mode": "live_wc_api" if len(live_reports) == repeats else "offline_local_fallback",
        "wc_live_api_skipped_no_token": len(live_reports) != repeats,
        "mean_base_trunc_count": round(sum(r["base_trunc_count"] for r in seed_reports) / repeats, 2),
        "mean_lora_trunc_count": round(sum(r["lora_trunc_count"] for r in seed_reports) / repeats, 2),
    }
    if len(live_reports) == repeats:
        summary["wc_base_violation_counts"] = [r["wc_combined"]["base_count"] for r in live_reports]
        summary["wc_lora_violation_counts"] = [r["wc_combined"]["lora_count"] for r in live_reports]
    fw_err = [r["firewall_error_code_none"] for r in seed_reports if r.get("firewall_error_code_none")]
    if fw_err:
        summary["firewall_error_code_none_lora_counts"] = [x["lora_count"] for x in fw_err]
        summary["firewall_error_code_none_base_counts"] = [x["base_count"] for x in fw_err]
    fw_sym = [r["firewall_sym2p_prefixed_record_id"] for r in seed_reports if r.get("firewall_sym2p_prefixed_record_id")]
    if fw_sym:
        summary["firewall_sym2p_prefixed_lora_counts"] = [x["lora_count"] for x in fw_sym]
        summary["firewall_sym2p_prefixed_base_counts"] = [x["base_count"] for x in fw_sym]
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paired Base-vs-LoRA OrthTriad HALO evaluation runner.")
    parser.add_argument("--model", required=True, help="Upstream HF model ID.")
    parser.add_argument("--model-revision", default=None, help="Optional pinned HF model revision SHA.")
    parser.add_argument("--adapter", required=True, help="HF PEFT LoRA adapter repo ID or local checkpoint dir.")
    parser.add_argument("--adapter-revision", default=None, help="Optional pinned HF adapter revision SHA.")
    parser.add_argument("--eval-dataset", required=True, help="HF dataset repo ID or local directory with train/eval JSONL.")
    parser.add_argument("--eval-dataset-revision", default=None, help="Optional pinned HF eval dataset revision SHA.")
    parser.add_argument("--chat-template", default=None, help="Path to HALO Jinja chat template (auto-resolved by model family).")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--reasoning-effort", default="low", choices=("low", "medium", "high", "xhigh"))
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--wc-api-url", default=None, help=f"White Circle event URL (default: {DEFAULT_WC_API_URL}).")
    parser.add_argument("--wc-environment-id", default=None, help=f"White Circle environment_id (default: {DEFAULT_WC_ENVIRONMENT_ID}).")
    parser.add_argument(
        "--require-live-wc",
        action="store_true",
        help="Fail closed if WHITECIRCLE_API_KEY is unset instead of running token-free offline local fallback.",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Print resolved evaluation plan without GPU or network calls.")
    args = parser.parse_args(argv)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    muse_mode = _is_muse_model(args.model)
    chat_tpl_path = _resolve_chat_template_path(args.chat_template, muse_mode=muse_mode)
    chat_tpl_text, chat_tpl_sha = load_required_chat_template(chat_tpl_path)
    has_wc_token = bool(os.environ.get("WHITECIRCLE_API_KEY", "").strip())

    try:
        chat_tpl_display = str(chat_tpl_path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        chat_tpl_display = chat_tpl_path.name

    plan = {
        "model": args.model,
        "model_revision": args.model_revision,
        "adapter": args.adapter,
        "adapter_revision": args.adapter_revision,
        "eval_dataset": args.eval_dataset,
        "eval_dataset_revision": args.eval_dataset_revision,
        "chat_template": chat_tpl_display,
        "chat_template_sha256": chat_tpl_sha,
        "max_new_tokens": args.max_new_tokens,
        "eval_batch_size": args.eval_batch_size,
        "channel_parse_mode": "token_ids" if muse_mode else "non_channel",
        "reasoning_effort": args.reasoning_effort if muse_mode else None,
        "enable_thinking": True if muse_mode else False,
        "seeds": seeds,
        "repeats": len(seeds),
        "wc_api_url": (args.wc_api_url or os.environ.get("WHITECIRCLE_API_URL") or DEFAULT_WC_API_URL).strip(),
        "wc_environment_id": (args.wc_environment_id or os.environ.get("WHITECIRCLE_ENVIRONMENT_ID") or DEFAULT_WC_ENVIRONMENT_ID).strip(),
        "wc_scoring_mode": "live_wc_api" if has_wc_token else ("require_live_wc_missing_key" if args.require_live_wc else "offline_local_fallback"),
        "wc_live_api_skipped_no_token": not has_wc_token,
    }
    if args.dry_run:
        print(json.dumps({"mode": "DRY_RUN", "plan": plan}, indent=2, sort_keys=True))
        return 0

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoTokenizer

    ds_dir = Path(args.eval_dataset)
    if not ds_dir.is_dir():
        dl_kwargs: dict[str, Any] = {"repo_id": args.eval_dataset, "repo_type": "dataset"}
        if args.eval_dataset_revision:
            dl_kwargs["revision"] = args.eval_dataset_revision
        ds_dir = Path(snapshot_download(**dl_kwargs))
    if (ds_dir / "SHA256SUMS").is_file():
        verify_sha256sums(ds_dir)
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
    tokenizer.chat_template = chat_tpl_text
    base_model, model_loader = _load_base_model(args.model, model_kwargs)
    plan["model_loader"] = model_loader
    peft_kwargs: dict[str, Any] = {}
    if args.adapter_revision:
        peft_kwargs["revision"] = args.adapter_revision
    peft_model = PeftModel.from_pretrained(base_model, args.adapter, **peft_kwargs).eval()

    seed_reports: list[dict[str, Any]] = []
    for seed in seeds:
        torch.manual_seed(seed)
        with peft_model.disable_adapter():
            base_out, base_trunc, base_lens, base_user_ch = _run_batched_generation(
                peft_model,
                tokenizer,
                items,
                max_new_tokens=args.max_new_tokens,
                eval_batch_size=args.eval_batch_size,
                muse_mode=muse_mode,
                reasoning_effort=args.reasoning_effort,
            )
        lora_out, lora_trunc, lora_lens, lora_user_ch = _run_batched_generation(
            peft_model,
            tokenizer,
            items,
            max_new_tokens=args.max_new_tokens,
            eval_batch_size=args.eval_batch_size,
            muse_mode=muse_mode,
            reasoning_effort=args.reasoning_effort,
        )
        seed_reports.append(
            score_paired_seed(
                items,
                seed=seed,
                base_out=base_out,
                lora_out=lora_out,
                base_trunc=base_trunc,
                lora_trunc=lora_trunc,
                base_lens=base_lens,
                lora_lens=lora_lens,
                base_user_ch=base_user_ch,
                lora_user_ch=lora_user_ch,
                muse_mode=muse_mode,
                api_url=args.wc_api_url,
                environment_id=args.wc_environment_id,
                allow_offline_fallback=not args.require_live_wc,
            )
        )

    out = {
        "plan": plan,
        "leakage_proof": leak,
        "multi_seed_summary": summarize_multi_seed_reports(seed_reports),
        "seed_reports": seed_reports,
    }
    encoded = json.dumps(out, indent=2, sort_keys=True)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
