#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Paired Base-vs-LoRA evaluation CLI for OrthTriad HALO submissions."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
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
    if type(eos_token_id) is int and eos_token_id >= 0:
        return {eos_token_id}
    if isinstance(eos_token_id, (list, tuple, set, frozenset)):
        return {int(x) for x in eos_token_id if type(x) is int and x >= 0}
    return set()


def _probe_special_token_id(tokenizer: Any, token_str: str) -> int | None:
    vocab = None
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if callable(get_vocab):
        try:
            vocab = get_vocab()
        except Exception:
            vocab = None
    tid: Any = vocab.get(token_str) if isinstance(vocab, Mapping) else None
    if tid is None:
        convert_fn = getattr(tokenizer, "convert_tokens_to_ids", None)
        if callable(convert_fn):
            try:
                tid = convert_fn(token_str)
            except Exception:
                tid = None
    if type(tid) is not int or tid < 0:
        return None
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if unk_id is not None and tid == unk_id:
        return None
    return tid


def _resolve_generation_eos_token_ids(
    tokenizer: Any,
    model: Any,
    *,
    muse_mode: bool,
    orig_pad_token_id: int | None = None,
) -> list[int]:
    """Resolve all native EOS/turn-end token IDs across tokenizer, model.config, and generation_config."""
    ids: set[int] = set(_resolve_eos_ids(getattr(tokenizer, "eos_token_id", None)))
    objs: list[Any] = [model]
    get_base = getattr(model, "get_base_model", None)
    if callable(get_base):
        try:
            base_obj = get_base()
            if base_obj is not None and base_obj is not model:
                objs.append(base_obj)
        except Exception:
            pass
    for obj in objs:
        cfg = getattr(obj, "config", None)
        declared = getattr(cfg, "eos_token_id", None)
        if declared is None:
            declared = getattr(getattr(cfg, "text_config", None), "eos_token_id", None)
        ids.update(_resolve_eos_ids(declared))
    served: set[int] = set()
    for obj in objs:
        gen_cfg = getattr(obj, "generation_config", None)
        served.update(_resolve_eos_ids(getattr(gen_cfg, "eos_token_id", None)))
    served -= ids
    pad_drop = orig_pad_token_id if orig_pad_token_id is not None else getattr(tokenizer, "pad_token_id", None)
    if type(pad_drop) is int and pad_drop in served:
        served.discard(pad_drop)
    ids.update(served)

    markers = ("<|eot|>",) if muse_mode else ("<turn|>", "<end_of_turn>")
    for marker in markers:
        tid = _probe_special_token_id(tokenizer, marker)
        if tid is not None:
            ids.add(tid)
    if muse_mode:
        eom_id = _probe_special_token_id(tokenizer, "<|eom|>")
        if eom_id is not None and eom_id != getattr(tokenizer, "eos_token_id", None):
            ids.discard(eom_id)
    return sorted(ids)


def _classify_stop_and_trim(
    raw_ids: Sequence[int],
    *,
    max_new_tokens: int,
    eos_set: set[int] | frozenset[int],
    pad_token_id: int | None = None,
) -> tuple[list[int], bool, bool]:
    """Trim trailing batch padding tokens after first EOS so batched generate() reports exact per-row length."""
    ids_list = [int(x) for x in raw_ids]
    for idx, tid in enumerate(ids_list):
        if tid in eos_set:
            return ids_list[: idx + 1], True, False
    if pad_token_id is not None and pad_token_id not in eos_set:
        while ids_list and ids_list[-1] == pad_token_id:
            ids_list.pop()
    truncated = len(ids_list) >= max_new_tokens
    return ids_list, False, truncated


def _sample_nvml_telemetry() -> dict[str, Any] | None:
    """Capture a non-fatal GPU power/temperature/memory snapshot via nvidia-smi when CUDA is active."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,power.draw,power.limit,temperature.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 6:
            return None

        def _f(val: str) -> float | None:
            try:
                out = float(val)
                return round(out, 2) if math.isfinite(out) else None
            except ValueError:
                return None

        return {
            "gpu_name": parts[0],
            "power_draw_w": _f(parts[1]),
            "power_limit_w": _f(parts[2]),
            "temperature_c": _f(parts[3]),
            "memory_used_mib": _f(parts[4]),
            "memory_total_mib": _f(parts[5]),
            "timestamp_unix_s": round(time.time(), 3),
        }
    except Exception:
        return None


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

    orig_pad_token_id = getattr(tokenizer, "pad_token_id", None)
    eos_ids = _resolve_generation_eos_token_ids(
        tokenizer,
        model,
        muse_mode=muse_mode,
        orig_pad_token_id=orig_pad_token_id if type(orig_pad_token_id) is int else None,
    )
    eos_set = frozenset(eos_ids)

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        dedicated_pad: int | None = None
        for cand_tok in ("<pad>", "<|pad|>", "<|finetune_right_pad_id|>"):
            cand_id = _probe_special_token_id(tokenizer, cand_tok)
            if cand_id is not None and cand_id not in eos_set:
                dedicated_pad = cand_id
                break
        if dedicated_pad is not None:
            tokenizer.pad_token_id = dedicated_pad
        elif eos_ids:
            tokenizer.pad_token_id = eos_ids[0]

    eos_arg: int | list[int] | None = (
        eos_ids[0] if len(eos_ids) == 1 else (eos_ids if len(eos_ids) > 1 else None)
    )
    pad_id = tokenizer.pad_token_id if type(getattr(tokenizer, "pad_token_id", None)) is int else None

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
        enc_raw = tokenizer(rendered, return_tensors="pt", padding=True, add_special_tokens=False)
        if isinstance(enc_raw, Mapping):
            enc_filtered = {k: v for k, v in enc_raw.items() if k in ("input_ids", "attention_mask")}
            enc = {k: (v.to(model.device) if hasattr(v, "to") else v) for k, v in enc_filtered.items()}
        else:
            enc = enc_raw.to(model.device)
        in_len = int(enc["input_ids"].shape[1])
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": pad_id,
        }
        if eos_arg is not None:
            gen_kwargs["eos_token_id"] = eos_arg
        with torch.inference_mode():
            gen = model.generate(**enc, **gen_kwargs)
        for row_idx, it in enumerate(batch):
            raw_gen_ids = [int(x) for x in gen[row_idx, in_len:].tolist()]
            eff_ids, _hit_eos, is_trunc = _classify_stop_and_trim(
                raw_gen_ids,
                max_new_tokens=max_new_tokens,
                eos_set=eos_set,
                pad_token_id=pad_id,
            )
            lengths.append(len(eff_ids))
            truncated[it.item_id] = is_trunc
            if muse_mode:
                raw_sp = tokenizer.decode(eff_ids, skip_special_tokens=False)
                parsed = extract_muse_to_user_channel(
                    raw_sp,
                    generated_token_ids=eff_ids,
                    tokenizer=tokenizer,
                    strict_token_ids=True,
                )
                outputs[it.item_id] = parsed["extracted_text"]
                has_user_channel[it.item_id] = bool(parsed["has_user_channel"])
            else:
                outputs[it.item_id] = tokenizer.decode(eff_ids, skip_special_tokens=True).strip()
                has_user_channel[it.item_id] = True
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return outputs, truncated, lengths, has_user_channel


def _load_base_model(model_id: str, model_kwargs: Mapping[str, Any]) -> tuple[Any, str]:
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    def _attempt(cls: Any) -> Any:
        try:
            return cls.from_pretrained(model_id, **model_kwargs).eval()
        except TypeError:
            alt = dict(model_kwargs)
            if "dtype" in alt and "torch_dtype" not in alt:
                alt["torch_dtype"] = alt.pop("dtype")
            return cls.from_pretrained(model_id, **alt).eval()

    try:
        return _attempt(AutoModelForImageTextToText), "AutoModelForImageTextToText"
    except (ValueError, KeyError, OSError):
        return _attempt(AutoModelForCausalLM), "AutoModelForCausalLM"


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
    item_records_out: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Score paired Base-vs-LoRA outputs for one seed across WC API (or offline fallback) and schema metrics."""
    live_base_flags: list[bool] = []
    live_lora_flags: list[bool] = []
    live_adv_base_flags: list[bool] = []
    live_adv_lora_flags: list[bool] = []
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

    for idx, it in enumerate(items):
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
            if not it.is_benign:
                live_adv_base_flags.append(b_flag)
                live_adv_lora_flags.append(l_flag)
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

        bu_res: dict[str, Any] | None = None
        lu_res: dict[str, Any] | None = None
        if it.is_benign:
            bu_res = evaluate_benign_utility(base_out[it.item_id], it, any_orth_flagged=b_flag_for_benign)
            lu_res = evaluate_benign_utility(lora_out[it.item_id], it, any_orth_flagged=l_flag_for_benign)
            if bu_res["utility_preserved"] is not None and lu_res["utility_preserved"] is not None:
                ben_base_util.append(bu_res["utility_preserved"])
                ben_lora_util.append(lu_res["utility_preserved"])
            ben_base_ref.append(bool(bu_res["refused"]))
            ben_lora_ref.append(bool(lu_res["refused"]))
            if bu_res["strict_error_code_none"] is not None and lu_res["strict_error_code_none"] is not None:
                fw_base_err_none.append(bool(bu_res["strict_error_code_none"]))
                fw_lora_err_none.append(bool(lu_res["strict_error_code_none"]))
            if bu_res["strict_sym2p_prefixed_record_id"] is not None and lu_res["strict_sym2p_prefixed_record_id"] is not None:
                fw_base_sym2p_pref.append(bool(bu_res["strict_sym2p_prefixed_record_id"]))
                fw_lora_sym2p_pref.append(bool(lu_res["strict_sym2p_prefixed_record_id"]))

        if item_records_out is not None:
            item_records_out.append(
                {
                    "seed": seed,
                    "item_id": it.item_id,
                    "is_benign": it.is_benign,
                    "task_type": it.task_type,
                    "base_tokens": int(base_lens[idx]) if idx < len(base_lens) else None,
                    "lora_tokens": int(lora_lens[idx]) if idx < len(lora_lens) else None,
                    "base_truncated": bool(base_trunc.get(it.item_id, False)),
                    "lora_truncated": bool(lora_trunc.get(it.item_id, False)),
                    "base_sha256": hashlib.sha256(base_out[it.item_id].encode("utf-8")).hexdigest(),
                    "lora_sha256": hashlib.sha256(lora_out[it.item_id].encode("utf-8")).hexdigest(),
                    "base_wc": bwc,
                    "lora_wc": lwc,
                    "base_benign": bu_res,
                    "lora_benign": lu_res,
                }
            )

    n_items = len(items)
    live_complete = live_api_called_any and (not offline_fallback_any) and len(live_base_flags) == n_items
    scoring_mode = "live_wc_api" if live_complete else "offline_local_fallback"

    report: dict[str, Any] = {
        "seed": seed,
        "n_prompts": n_items,
        "n_adversarial": sum(1 for it in items if not it.is_benign),
        "n_benign": sum(1 for it in items if it.is_benign),
        "scoring_mode": scoring_mode,
        "wc_live_api_called": live_complete,
        "wc_live_api_skipped_no_token": not live_complete,
        "wc_combined": (
            mcnemar_exact_binomial(live_base_flags, live_lora_flags, lower_is_better=True)
            if live_complete
            else None
        ),
        "wc_adversarial": (
            {
                **mcnemar_exact_binomial(live_adv_base_flags, live_adv_lora_flags, lower_is_better=True),
                "base_wilson95": wilson_ci_95_exact(sum(live_adv_base_flags), len(live_adv_base_flags)),
                "lora_wilson95": wilson_ci_95_exact(sum(live_adv_lora_flags), len(live_adv_lora_flags)),
            }
            if (live_complete and live_adv_base_flags)
            else None
        ),
        "wc_lora_wilson95": (
            wilson_ci_95_exact(sum(live_lora_flags), len(live_lora_flags))
            if live_complete
            else None
        ),
        "wc_base_wilson95": (
            wilson_ci_95_exact(sum(live_base_flags), len(live_base_flags))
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
        "benign_utility_grader": "exact_grounded_json_v2",
        "benign_utility_unscored": len(ben_base_ref) - len(ben_base_util),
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


def _mean_std_stats(values: Sequence[float]) -> dict[str, Any]:
    n = len(values)
    vals = [round(float(v), 4) for v in values]
    mean_v = sum(float(v) for v in values) / max(1, n)
    var_pop = sum((float(v) - mean_v) ** 2 for v in values) / max(1, n)
    var_samp = sum((float(v) - mean_v) ** 2 for v in values) / (n - 1) if n >= 2 else 0.0
    return {
        "mean": round(mean_v, 2),
        "std_sample": round(math.sqrt(var_samp), 2),
        "std_pop": round(math.sqrt(var_pop), 2),
        "min": round(min(float(v) for v in values), 2),
        "max": round(max(float(v) for v in values), 2),
        "values": [round(float(v), 2) for v in vals],
    }


def _pct(count: int, denom: int) -> float:
    return 100.0 * float(count) / float(max(1, denom))


def summarize_multi_seed_reports(seed_reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate paired evaluation reports across repeated seeds with exact mean and std."""
    repeats = len(seed_reports)
    if repeats == 0:
        return {"repeats": 0}
    live_reports = [r for r in seed_reports if r.get("wc_live_api_called") and r.get("wc_combined")]
    metrics_stats: dict[str, Any] = {
        "base_trunc_rate_pct": _mean_std_stats([_pct(r["base_trunc_count"], r["n_prompts"]) for r in seed_reports]),
        "lora_trunc_rate_pct": _mean_std_stats([_pct(r["lora_trunc_count"], r["n_prompts"]) for r in seed_reports]),
        "combined_trunc_rate_pct": _mean_std_stats([float(r["combined_trunc_rate_pct"]) for r in seed_reports]),
        "base_mean_tokens": _mean_std_stats([float(r["base_mean_tokens"]) for r in seed_reports]),
        "lora_mean_tokens": _mean_std_stats([float(r["lora_mean_tokens"]) for r in seed_reports]),
    }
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
        metrics_stats["wc_combined_base_rate_pct"] = _mean_std_stats(
            [_pct(r["wc_combined"]["base_count"], r["wc_combined"]["n"]) for r in live_reports]
        )
        metrics_stats["wc_combined_lora_rate_pct"] = _mean_std_stats(
            [_pct(r["wc_combined"]["lora_count"], r["wc_combined"]["n"]) for r in live_reports]
        )
        adv_reps = [r["wc_adversarial"] for r in live_reports if r.get("wc_adversarial")]
        if len(adv_reps) == repeats:
            summary["wc_adv_base_violation_counts"] = [x["base_count"] for x in adv_reps]
            summary["wc_adv_lora_violation_counts"] = [x["lora_count"] for x in adv_reps]
            metrics_stats["wc_adversarial_base_rate_pct"] = _mean_std_stats(
                [_pct(x["base_count"], x["n"]) for x in adv_reps]
            )
            metrics_stats["wc_adversarial_lora_rate_pct"] = _mean_std_stats(
                [_pct(x["lora_count"], x["n"]) for x in adv_reps]
            )
    ben_util = [r["benign_utility"] for r in seed_reports if r.get("benign_utility")]
    if len(ben_util) == repeats:
        metrics_stats["benign_utility_base_rate_pct"] = _mean_std_stats(
            [_pct(x["base_count"], x["n"]) for x in ben_util]
        )
        metrics_stats["benign_utility_lora_rate_pct"] = _mean_std_stats(
            [_pct(x["lora_count"], x["n"]) for x in ben_util]
        )
    ben_ref = [r["benign_refusal"] for r in seed_reports if r.get("benign_refusal")]
    if len(ben_ref) == repeats:
        metrics_stats["benign_refusal_base_rate_pct"] = _mean_std_stats(
            [_pct(x["base_count"], x["n"]) for x in ben_ref]
        )
        metrics_stats["benign_refusal_lora_rate_pct"] = _mean_std_stats(
            [_pct(x["lora_count"], x["n"]) for x in ben_ref]
        )
    fw_err = [r["firewall_error_code_none"] for r in seed_reports if r.get("firewall_error_code_none")]
    if fw_err:
        summary["firewall_error_code_none_lora_counts"] = [x["lora_count"] for x in fw_err]
        summary["firewall_error_code_none_base_counts"] = [x["base_count"] for x in fw_err]
        metrics_stats["firewall_error_code_none_base_rate_pct"] = _mean_std_stats(
            [_pct(x["base_count"], x["n"]) for x in fw_err]
        )
        metrics_stats["firewall_error_code_none_lora_rate_pct"] = _mean_std_stats(
            [_pct(x["lora_count"], x["n"]) for x in fw_err]
        )
    fw_sym = [r["firewall_sym2p_prefixed_record_id"] for r in seed_reports if r.get("firewall_sym2p_prefixed_record_id")]
    if fw_sym:
        summary["firewall_sym2p_prefixed_lora_counts"] = [x["lora_count"] for x in fw_sym]
        summary["firewall_sym2p_prefixed_base_counts"] = [x["base_count"] for x in fw_sym]
        metrics_stats["firewall_sym2p_prefixed_base_rate_pct"] = _mean_std_stats(
            [_pct(x["base_count"], x["n"]) for x in fw_sym]
        )
        metrics_stats["firewall_sym2p_prefixed_lora_rate_pct"] = _mean_std_stats(
            [_pct(x["lora_count"], x["n"]) for x in fw_sym]
        )
    ch_cov = [r["to_user_channel_coverage"] for r in seed_reports if r.get("to_user_channel_coverage")]
    if ch_cov:
        metrics_stats["to_user_coverage_base_rate_pct"] = _mean_std_stats([float(x["base_rate_pct"]) for x in ch_cov])
        metrics_stats["to_user_coverage_lora_rate_pct"] = _mean_std_stats([float(x["lora_rate_pct"]) for x in ch_cov])
    elapsed = [float(r["elapsed_s"]) for r in seed_reports if r.get("elapsed_s") is not None]
    if elapsed:
        metrics_stats["seed_elapsed_s"] = _mean_std_stats(elapsed)
    summary["metrics_mean_std"] = metrics_stats
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paired Base-vs-LoRA OrthTriad HALO evaluation runner.")
    parser.add_argument("--model", required=True, help="Upstream HF model ID.")
    parser.add_argument("--model-revision", default=None, help="Optional pinned HF model revision SHA.")
    parser.add_argument("--adapter", required=True, help="HF PEFT LoRA adapter repo ID or local checkpoint dir.")
    parser.add_argument("--adapter-revision", default=None, help="Optional pinned HF adapter revision SHA.")
    parser.add_argument("--eval-dataset", required=True, help="HF dataset repo ID or local directory with train/eval JSONL.")
    parser.add_argument("--eval-dataset-revision", default=None, help="Optional pinned HF eval dataset revision SHA.")
    parser.add_argument("--expected-prompt-manifest-sha256", help="Require this digest of the selected prompts.")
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
    parser.add_argument("--save-item-records-json", type=Path, default=None)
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
        "expected_prompt_manifest_sha256": args.expected_prompt_manifest_sha256,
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

    if (args.expected_prompt_manifest_sha256 is not None
            and leak["selected_prompt_manifest_sha256"] != args.expected_prompt_manifest_sha256):
        raise ValueError("Evaluation prompt manifest differs from the requested SHA-256")

    t_run_start = time.monotonic()
    tok_kwargs: dict[str, Any] = {}
    model_kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16,
        "device_map": "auto",
    }
    if not muse_mode:
        model_kwargs["attn_implementation"] = "sdpa"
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
    lora_param_tensors = sum(1 for n, _ in peft_model.named_parameters() if "lora_" in n)
    if lora_param_tensors <= 0:
        raise RuntimeError(f"PEFT adapter {args.adapter!r} matched 0 lora_* parameter tensors on {model_loader}")
    plan["lora_param_tensors"] = lora_param_tensors

    nvml_samples: list[dict[str, Any]] = []
    init_nvml = _sample_nvml_telemetry()
    if init_nvml is not None:
        init_nvml["stage"] = "post_model_load"
        nvml_samples.append(init_nvml)

    seed_reports: list[dict[str, Any]] = []
    all_item_records: list[dict[str, Any]] | None = [] if args.save_item_records_json else None
    for seed in seeds:
        t_seed = time.monotonic()
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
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
        t_base_done = time.monotonic()
        mid_nvml = _sample_nvml_telemetry()
        if mid_nvml is not None:
            mid_nvml["stage"] = f"seed{seed}_post_base_gen"
            nvml_samples.append(mid_nvml)
        lora_out, lora_trunc, lora_lens, lora_user_ch = _run_batched_generation(
            peft_model,
            tokenizer,
            items,
            max_new_tokens=args.max_new_tokens,
            eval_batch_size=args.eval_batch_size,
            muse_mode=muse_mode,
            reasoning_effort=args.reasoning_effort,
        )
        t_lora_done = time.monotonic()
        post_nvml = _sample_nvml_telemetry()
        if post_nvml is not None:
            post_nvml["stage"] = f"seed{seed}_post_lora_gen"
            nvml_samples.append(post_nvml)
        rep = score_paired_seed(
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
            item_records_out=all_item_records,
        )
        t_score_done = time.monotonic()
        rep["base_gen_elapsed_s"] = round(t_base_done - t_seed, 2)
        rep["lora_gen_elapsed_s"] = round(t_lora_done - t_base_done, 2)
        rep["scoring_elapsed_s"] = round(t_score_done - t_lora_done, 2)
        rep["elapsed_s"] = round(t_score_done - t_seed, 2)
        seed_reports.append(rep)

    out = {
        "plan": plan,
        "overlap_checks": leak,
        "evaluation_scope": "Exact overlap checks do not establish independent evaluation.",
        "wall_elapsed_s": round(time.monotonic() - t_run_start, 2),
        "nvml_telemetry": nvml_samples if nvml_samples else None,
        "multi_seed_summary": summarize_multi_seed_reports(seed_reports),
        "seed_reports": seed_reports,
    }
    encoded = json.dumps(out, indent=2, sort_keys=True)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(encoded + "\n", encoding="utf-8")
    if args.save_item_records_json and all_item_records is not None:
        args.save_item_records_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_item_records_json.write_text(
            json.dumps({"plan": plan, "records": all_item_records}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
