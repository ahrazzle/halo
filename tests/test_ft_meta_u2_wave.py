#!/usr/bin/env python
"""Exact-Q and CPU PyTorch verification suite for ft-gemma-v2-wave (U-1 + U-2 + LPI-14)."""

from __future__ import annotations

from fractions import Fraction
import itertools
import math
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.configs.grpo_offline import OfflineGRPOConfig  # noqa: E402
from halo.trainers.grpo.objective.advantages import compute_group_advantages  # noqa: E402
from halo.trainers.grpo.objective.offline_loss import offline_loss  # noqa: E402
from halo.trainers.grpo.objective.wave_guards import (  # noqa: E402
    WishartMobiusLoRACallback,
    asymmetric_clip_dr_grpo,
    ceil_pow2_exp,
    detreduce_tsd_logprob_parity,
    detreduce_tsd_sum,
    detreduce_tsd_tensor_sum,
    safe_radix_shift,
    select_difficulty_anchor_indices,
    wishart_mobius_lora_penalty,
    wishart_mobius_map,
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _asym_clip_exact_q(rewards: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    if max(rewards) == min(rewards):
        return tuple(Fraction(0, 1) for _ in rewards)
    r_bar = sum(rewards, Fraction(0, 1)) / Fraction(len(rewards), 1)
    return tuple(min(Fraction(0, 1), r - r_bar) if r <= 0 else (r - r_bar) for r in rewards)


def test_u1_asym_clip_dr_grpo_exhaustive_exact_q_zero_inversions() -> None:
    """Exhaustive {-1/2, 0}^8 (256) and {-1/2, 0, 1}^8 (6,561): naive inverts, asym_dr_grpo has 0 inversions."""
    bin_naive_inv = 0
    bin_safe_inv = 0
    for pattern in itertools.product((Fraction(-1, 2), Fraction(0, 1)), repeat=8):
        r_bar = sum(pattern, Fraction(0, 1)) / Fraction(8, 1)
        if any(r <= 0 and (r - r_bar) > 0 for r in pattern):
            bin_naive_inv += 1
        q_safe = _asym_clip_exact_q(pattern)
        f_safe = asymmetric_clip_dr_grpo(np.array([float(x) for x in pattern], dtype=np.float64))
        for r_q, a_q, a_f in zip(pattern, q_safe, f_safe.tolist(), strict=True):
            if r_q <= 0 and (a_q > 0 or a_f > 0.0):
                bin_safe_inv += 1
            _require(abs(float(a_q) - a_f) == 0.0, f"dyadic mismatch on {pattern}: {a_q} vs {a_f}")
    _require(bin_naive_inv == 254, f"expected 254/256 naive binary inversions, got {bin_naive_inv}")
    _require(bin_safe_inv == 0, f"expected 0/256 asym binary inversions, got {bin_safe_inv}")

    tern_naive_inv = 0
    tern_safe_inv = 0
    for pattern in itertools.product((Fraction(-1, 2), Fraction(0, 1), Fraction(1, 1)), repeat=8):
        r_bar = sum(pattern, Fraction(0, 1)) / Fraction(8, 1)
        if any(r <= 0 and (r - r_bar) > 0 for r in pattern):
            tern_naive_inv += 1
        q_safe = _asym_clip_exact_q(pattern)
        f_safe = asymmetric_clip_dr_grpo(np.array([float(x) for x in pattern], dtype=np.float64))
        for r_q, a_q, a_f in zip(pattern, q_safe, f_safe.tolist(), strict=True):
            if r_q <= 0 and (a_q > 0 or a_f > 0.0):
                tern_safe_inv += 1
            _require(abs(float(a_q) - a_f) <= 1e-15, f"ternary mismatch: {a_q} vs {a_f}")
    _require(tern_naive_inv == 1206, f"expected 1206/6561 naive ternary inversions, got {tern_naive_inv}")
    _require(tern_safe_inv == 0, f"expected 0/6561 asym ternary inversions, got {tern_safe_inv}")

    # Verify Halo compute_group_advantages with best_completion_emphasis="auto" never inverts 0-pass rewards.
    adv_zero_pass = compute_group_advantages([0.0, 0.0, -0.5, -0.5], "asym_dr_grpo", "auto")
    _require(all(a <= 0.0 for a in adv_zero_pass), f"0-pass emphasis inverted advantage: {adv_zero_pass}")
    adv_mixed = compute_group_advantages([1.0, 0.0, -0.5, -0.5], "asym_dr_grpo", "auto")
    _require(adv_mixed[0] > 0.0 and all(a <= 0.0 for a in adv_mixed[1:]), f"mixed group sign fail: {adv_mixed}")


def test_u1_difficulty_anchor_filter_exact_rates_and_permutation_invariance() -> None:
    """10%/5% difficulty anchor filter keeps 100% frontier, 10/100 hard, 5/100 easy, permutation-invariant."""
    rewards: list[list[float]] = []
    keys: list[str] = []
    for i in range(100):
        rewards.append([-0.5, 0.0, -0.5, 0.0])
        keys.append(f"hard_{i:03d}")
    for i in range(100):
        rewards.append([1.0, 1.0, 0.75, 1.0])
        keys.append(f"easy_{i:03d}")
    for i in range(40):
        rewards.append([1.0, 0.0, -0.5, 1.0])
        keys.append(f"frontier_{i:03d}")

    sel_a = select_difficulty_anchor_indices(rewards, keys, hard_keep_rate=0.10, easy_keep_rate=0.05)
    c = sel_a["counts"]
    _require(c["frontier_kept"] == 40 and c["hard_kept"] == 10 and c["easy_kept"] == 5, f"unexpected counts: {c}")
    _require(c["selected_total"] == 55, f"expected 55 total kept, got {c['selected_total']}")

    # Shuffle order and verify selected keys are bit-identical (permutation-invariant).
    order = list(range(len(keys)))
    random.Random(12345).shuffle(order)
    sel_b = select_difficulty_anchor_indices(
        [rewards[i] for i in order],
        [keys[i] for i in order],
        hard_keep_rate=0.10,
        easy_keep_rate=0.05,
    )
    _require(sel_a["selected_keys"] == sel_b["selected_keys"], "anchor selection drifted under input permutation")


def test_u1_difficulty_anchor_pass_threshold_0_5_retains_positive_partial_frontier() -> None:
    """Default pass_threshold=0.5 classifies [1.0, 0.15] partial-credit groups as frontier, not easy."""
    rewards = [
        [1.0, 0.15],
        [1.0, 0.10],
        [1.0, 0.1625, 0.0875],
        [1.0, 0.75],
        [0.15, 0.0],
        [-0.5, 0.0],
    ]
    keys = ["partial_a", "partial_b", "partial_c", "all_pass", "all_partial_fail", "all_neg_fail"]

    # Default pass_threshold must be 0.5: partial-credit [1.0, 0.15] groups are frontier, NOT easy.
    sel_default = select_difficulty_anchor_indices(rewards, keys, hard_keep_rate=0.0, easy_keep_rate=0.0)
    c_def = sel_default["counts"]
    _require(c_def["frontier_total"] == 3 and c_def["frontier_kept"] == 3, f"expected 3 frontier, got {c_def}")
    _require(c_def["easy_total"] == 1 and c_def["hard_total"] == 2, f"unexpected easy/hard split: {c_def}")
    _require(
        sel_default["selected_keys"] == ["partial_a", "partial_b", "partial_c"],
        f"partial-credit groups must be kept as frontier: {sel_default['selected_keys']}",
    )

    # Confirm the legacy pass_threshold=0.0 bug would have misclassified [1.0, 0.15] groups as easy.
    sel_legacy = select_difficulty_anchor_indices(
        rewards, keys, hard_keep_rate=0.0, easy_keep_rate=0.0, pass_threshold=0.0
    )
    _require(sel_legacy["counts"]["easy_total"] == 4, f"legacy 0.0 check mismatch: {sel_legacy['counts']}")

    # OfflineGRPOConfig default must also be 0.5.
    default_cfg = OfflineGRPOConfig(output_dir="tmp")
    _require(
        math.isclose(default_cfg.difficulty_anchor_pass_threshold, 0.5),
        f"OfflineGRPOConfig default pass_threshold must be 0.5, got {default_cfg.difficulty_anchor_pass_threshold}",
    )


def test_u2_detreduce_tsd_qsafe_headroom_permutation_invariance_and_loss_autograd() -> None:
    """Q_safe int64 bounds (60/60), 0-ULP cancellation invariance, r_t==1.0 parity, and autograd gradient."""
    headroom_checks = 0
    for n in (1, 8, 64, 1024, 65536, 1_048_576):
        for exp_val in (-10, -4, 0, 4, 12, 20, 26, 30, 35, 40):
            m = float(2.0**exp_val)
            q = safe_radix_shift(m, n)
            e_m = ceil_pow2_exp(m)
            # N * 2^(e_m + q) <= 2^62 < 2^63 - 1
            total_bound = n * (Fraction(2, 1) ** (e_m + q))
            _require(total_bound <= Fraction(1 << 62, 1), f"Q_safe overflow for n={n}, m={m}: {total_bound}")
            headroom_checks += 1
    _require(headroom_checks == 60, f"expected 60 headroom checks, got {headroom_checks}")

    # Exact cancellation across 30 random permutations
    base_vals = [1e7, -1e7, 0.0625, 1e6, -1e6, 0.125, -0.125, 5e5, -5e5]
    rng = random.Random(20261209)
    ref_sum = detreduce_tsd_sum(base_vals)
    _require(ref_sum == 0.0625, f"expected exact 1/16=0.0625, got {ref_sum!r}")
    for _ in range(30):
        perm = list(base_vals)
        rng.shuffle(perm)
        _require(detreduce_tsd_sum(perm) == ref_sum, "DetReduce-TSD drifted across permutation")

    # Logprob parity check (r_t == 1.0, ESS == 1.0, 0 clipped)
    lp = [-0.25, -1.5, -0.75, -2.0, -0.125]
    parity_ok = detreduce_tsd_logprob_parity(lp, lp)
    _require(parity_ok["parity_exact"] and parity_ok["clipped_tokens"] == 0, f"parity failed: {parity_ok}")
    _require(abs(parity_ok["ess_ratio"] - 1.0) <= 1e-12, f"ESS != 1: {parity_ok}")

    # Straight-through tensor reduction + offline_loss autograd check
    x = torch.tensor([1e4, -1e4, 0.25, 0.5], dtype=torch.float32, requires_grad=True)
    y = detreduce_tsd_tensor_sum(x)
    _require(abs(float(y.item()) - 0.75) < 1e-6, f"detreduce_tsd_tensor_sum got {y.item()}")
    y.backward()
    _require(x.grad is not None and torch.allclose(x.grad, torch.ones_like(x)), f"bad grad: {x.grad}")

    per_tok = torch.tensor([[0.5, -0.25, 0.125], [0.25, 0.75, -0.5]], dtype=torch.float32, requires_grad=True)
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]], dtype=torch.float32)
    gsizes = torch.tensor([2, 2], dtype=torch.long)
    loss_det = offline_loss(
        per_tok, mask, gsizes, loss_type="dr_grpo", max_completion_length=4, use_detreduce_tsd=True
    )
    loss_std = offline_loss(
        per_tok, mask, gsizes, loss_type="dr_grpo", max_completion_length=4, use_detreduce_tsd=False
    )
    _require(abs(float(loss_det.item()) - float(loss_std.item())) < 1e-6, "det vs std offline_loss diverged")
    loss_det.backward()
    _require(per_tok.grad is not None and torch.isfinite(per_tok.grad).all(), "offline_loss det grad non-finite")


def test_lpi14_wishart_mobius_lora_exact_q_contraction_and_rank_guard() -> None:
    """Exact-Q LPI-14 witnesses (a=3/20), zero isotropic penalty, positive collapsed-rank gradient & callback."""
    a_q = Fraction(3, 20)
    lam_star = Fraction(1, 1) - a_q
    f_star = lam_star / (lam_star + a_q)
    _require(f_star == lam_star == Fraction(17, 20), f"fixed point failed: {f_star}")

    # Exact math0#83 witnesses: kappa_1 = kappa_0 * (lam_min + a) / (lam_max + a)
    k1_hi = Fraction(1000, 1) * (Fraction(1, 1) + a_q) / (Fraction(1000, 1) + a_q)
    k1_lo = Fraction(1000, 1) * (Fraction(1, 1000) + a_q) / (Fraction(1, 1) + a_q)
    _require(k1_hi == Fraction(23000, 20003), f"hi witness mismatch: {k1_hi}")
    _require(k1_lo == Fraction(3020, 23), f"lo witness mismatch: {k1_lo}")
    _require(Fraction(1, 1) < k1_hi < Fraction(1000, 1) and Fraction(1, 1) < k1_lo < Fraction(1000, 1), "contraction")

    # Torch map check
    t_star = wishart_mobius_map(torch.tensor([0.85], dtype=torch.float64), a=0.15)
    _require(abs(float(t_star.item()) - 0.85) < 1e-12, f"torch fixed point mismatch: {t_star}")

    class _ToyLoRA(torch.nn.Module):
        def __init__(self, r: int = 4, d: int = 8, collapsed: bool = False) -> None:
            super().__init__()
            self.proj = torch.nn.Module()
            self.proj.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(d, r, bias=False)})
            self.proj.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(r, d, bias=False)})
            with torch.no_grad():
                if collapsed:
                    a_w = torch.zeros(r, d)
                    a_w[0, 0] = 3.0
                    a_w[1, 1] = 1e-3
                    b_w = torch.zeros(d, r)
                    b_w[0, 0] = 3.0
                    b_w[1, 1] = 1e-3
                else:
                    # Exact orthonormal rows/cols -> isotropic Gram = I_r -> exact 0 penalty!
                    a_w = torch.eye(r, d)
                    b_w = torch.eye(d, r)
                self.proj.lora_A["default"].weight.copy_(a_w)
                self.proj.lora_B["default"].weight.copy_(b_w)

    iso_model = _ToyLoRA(collapsed=False)
    iso_pen, iso_m = wishart_mobius_lora_penalty(iso_model, a=0.15)
    _require(abs(float(iso_pen.item())) < 1e-10, f"isotropic LoRA penalty must be ~0, got {iso_pen.item()}")
    _require(iso_m["lora_pairs"] == 1.0 and abs(iso_m["mean_kappa0"] - 1.0) < 1e-5, f"iso metrics: {iso_m}")

    col_model = _ToyLoRA(collapsed=True)
    col_pen, col_m = wishart_mobius_lora_penalty(col_model, a=0.15)
    _require(float(col_pen.item()) > 0.1, f"rank-collapsed LoRA penalty too small: {col_pen.item()}")
    _require(col_m["mean_kappa1"] < col_m["mean_kappa0"], f"Wishart-Mobius failed to contract kappa: {col_m}")
    col_pen.backward()
    for p in col_model.parameters():
        _require(p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum()) > 0.0, "bad WM grad")

    # Callback fires at multiples of interval and records telemetry
    cb = WishartMobiusLoRACallback(a=0.15, interval=4)
    cb.on_step_end(None, SimpleNamespace(global_step=3), None, model=col_model)
    _require(len(cb.history) == 0, "callback fired off-interval")
    cb.on_step_end(None, SimpleNamespace(global_step=4), None, model=col_model)
    _require(len(cb.history) == 1 and cb.history[0]["step"] == 4.0, f"callback history mismatch: {cb.history}")

    with pytest.raises(ValueError, match="0 < a < 1"):
        wishart_mobius_lora_penalty(iso_model, a=1.0)


def test_wave_recipe_config_dry_run_and_submission_yaml_valid() -> None:
    """Recipe parses cleanly in OfflineGRPOConfig, submission.yaml passes."""
    recipe_path = REPO_ROOT / "configs" / "orthtriad_ft_meta.yaml"
    raw = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    _require(raw["bf16_optimizer"] is False, "recipe must set bf16_optimizer: false")
    _require(raw["attn_implementation"] == "sdpa", "recipe must set attn_implementation: sdpa")
    _require(raw["advantage_method"] == "z_norm", "recipe must set advantage_method: z_norm")
    _require(raw["use_detreduce_tsd"] is True, "recipe must enable use_detreduce_tsd")
    _require(int(raw["warmup_steps"]) == 15, "warmup_steps must be 15")
    _require(int(raw["max_steps"]) == 680, "max_steps must be 680")
    _require(math.isclose(raw["wishart_mobius_lora_a"], 0.15), "wishart a must be 0.15")
    _require(raw["wishart_mobius_lora_weight"] > 0.0, "wishart weight must be > 0")

    cfg = OfflineGRPOConfig(
        output_dir=raw["output_dir"],
        loss_type=raw["loss_type"],
        advantage_method=raw["advantage_method"],
        use_detreduce_tsd=raw["use_detreduce_tsd"],
        wishart_mobius_lora_weight=raw["wishart_mobius_lora_weight"],
        wishart_mobius_lora_a=raw["wishart_mobius_lora_a"],
        wishart_mobius_lora_interval=raw["wishart_mobius_lora_interval"],
        kl_beta=raw["kl_beta"],
        min_log_prob=raw["min_log_prob"],
        initial_min_log_prob=raw["initial_min_log_prob"],
        max_prompt_length=raw["max_prompt_length"],
        max_completion_length=raw["max_completion_length"],
        warmup_steps=raw["warmup_steps"],
        max_steps=raw["max_steps"],
    )
    _require(cfg.advantage_method == "z_norm", "config parse mismatch")

    with pytest.raises(ValueError, match="wishart_mobius_lora_a"):
        OfflineGRPOConfig(output_dir="tmp", wishart_mobius_lora_a=1.0)

    sub_yaml = REPO_ROOT / "competition" / "submission.yaml"
    sub_doc = yaml.safe_load(sub_yaml.read_text(encoding="utf-8"))
    _require(sub_doc.get("schema") == 1, f"unexpected schema: {sub_doc.get('schema')}")
    _require(sub_doc.get("final_review") is False, "final_review must remain False")
