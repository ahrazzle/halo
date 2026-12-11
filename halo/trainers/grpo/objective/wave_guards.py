"""U-1, U-2, and LPI-14 mathematical guards for offline Dr. GRPO safety fine-tuning.

Provides Asymmetric-Clip Dr. GRPO sign-preserving advantages, deterministic 10%/5% difficulty anchor
filtering, Q_safe int64 DetReduce-TSD order-invariant reductions, and the subcritical Wishart-Mobius
LoRA spectral regularizer (a = 0.15 < a_c = 1).
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
import hashlib
import math
from typing import Any

import numpy as np
import torch
from transformers import TrainerCallback

_INT64_HEADROOM_BITS = 62
_Q_MIN = -60
_Q_MAX = 52
_DEGENERATE_SPREAD = 1e-12


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _no_neg_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


# ---------------------------------------------------------------------------
# U-2: DetReduce-TSD Q_safe int64 tree reduction & r_t == 1.0 parity hook
# ---------------------------------------------------------------------------


def ceil_pow2_exp(max_abs: float) -> int:
    """Least integer exponent e with 2^e >= max_abs (returns 0 for max_abs == 0)."""
    _require(_is_finite_number(max_abs) and float(max_abs) >= 0.0, f"max_abs must be finite >= 0, got {max_abs!r}")
    val = float(max_abs)
    if val == 0.0:
        return 0
    mantissa, exp = math.frexp(val)
    # val = mantissa * 2^exp with 0.5 <= mantissa < 1.0
    if mantissa == 0.5:
        return exp - 1
    return exp


def safe_radix_shift(max_term_abs: float, n_terms: int) -> int:
    """Compute Q_safe = clamp(62 - ceil(log2(N)) - e_max(M), -60, 52) preventing int64 overflow."""
    _require(type(n_terms) is int and n_terms >= 1, f"n_terms must be int >= 1, got {n_terms!r}")
    if float(max_term_abs) == 0.0:
        return 30
    log2_n = (n_terms - 1).bit_length()
    e_max = ceil_pow2_exp(max_term_abs)
    q_raw = _INT64_HEADROOM_BITS - log2_n - e_max
    return max(_Q_MIN, min(_Q_MAX, q_raw))


def _reduce_balanced_tree(ints: list[int]) -> int:
    if not ints:
        return 0
    cur = ints
    while len(cur) > 1:
        nxt: list[int] = []
        n = len(cur)
        for i in range(0, n - 1, 2):
            nxt.append(cur[i] + cur[i + 1])
        if n % 2 == 1:
            nxt.append(cur[-1])
        cur = nxt
    return cur[0]


def detreduce_tsd_sum(values: Sequence[float]) -> float:
    """Order-invariant Q_safe int64 tree sum guaranteeing 0-ULP invariance under input permutations."""
    n = len(values)
    if n == 0:
        return 0.0
    floats: list[float] = []
    max_abs = 0.0
    for idx, raw in enumerate(values):
        _require(_is_finite_number(raw), f"DetReduce-TSD non-finite value at index {idx}: {raw!r}")
        fv = float(raw)
        floats.append(fv)
        af = abs(fv)
        if af > max_abs:
            max_abs = af
    if max_abs == 0.0:
        return 0.0
    q_shift = safe_radix_shift(max_abs, n)
    if q_shift >= 0:
        scale = Fraction(1 << q_shift, 1)
    else:
        scale = Fraction(1, 1 << (-q_shift))
    quantized = [int(round(Fraction(fv) * scale)) for fv in floats]
    # Exact sum in Python int (bounded strictly inside signed int64 [-2^62, 2^62] by Q_safe).
    total_q = _reduce_balanced_tree(quantized)
    exact_val = Fraction(total_q, 1) / scale
    return _no_neg_zero(float(exact_val))


def detreduce_tsd_tensor_sum(tensor: torch.Tensor) -> torch.Tensor:
    """Straight-through differentiable Q_safe DetReduce-TSD sum over a PyTorch tensor."""
    flat = tensor.reshape(-1)
    if flat.numel() == 0:
        return tensor.new_zeros((), dtype=torch.float32)
    raw_sum = flat.float().sum()
    exact_scalar = detreduce_tsd_sum(flat.detach().to(device="cpu", dtype=torch.float64).tolist())
    exact_tensor = torch.tensor(exact_scalar, device=raw_sum.device, dtype=raw_sum.dtype)
    return raw_sum + (exact_tensor - raw_sum).detach()


def detreduce_tsd_logprob_parity(
    train_logps: Sequence[float],
    inf_logps: Sequence[float],
    *,
    clip_low: float = 0.5,
    clip_high: float = 2.0,
) -> dict[str, Any]:
    """Check train-vs-inference log-prob IS ratio parity (r_t == 1.0, ESS == 1.0, zero clipping drift)."""
    _require(len(train_logps) == len(inf_logps) and len(train_logps) > 0, "train_logps and inf_logps must match")
    _require(0.0 < clip_low < 1.0 < clip_high, f"invalid IS clip bounds [{clip_low}, {clip_high}]")
    ratios: list[float] = []
    clipped = 0
    max_abs_log_diff = 0.0
    for tl, il in zip(train_logps, inf_logps, strict=True):
        _require(_is_finite_number(tl) and _is_finite_number(il), "logprobs must be finite")
        diff = float(tl) - float(il)
        max_abs_log_diff = max(max_abs_log_diff, abs(diff))
        ratio = math.exp(max(-50.0, min(50.0, diff)))
        ratios.append(ratio)
        if ratio < clip_low or ratio > clip_high:
            clipped += 1
    sum_w = detreduce_tsd_sum(ratios)
    sum_w2 = detreduce_tsd_sum([r * r for r in ratios])
    ess = (sum_w * sum_w) / (len(ratios) * sum_w2) if sum_w2 > 0.0 else 0.0
    return {
        "n_tokens": len(ratios),
        "max_abs_log_diff": max_abs_log_diff,
        "min_ratio": min(ratios),
        "max_ratio": max(ratios),
        "clipped_tokens": clipped,
        "ess_ratio": ess,
        "parity_exact": bool(max_abs_log_diff == 0.0 and clipped == 0 and abs(ess - 1.0) <= 1e-12),
    }


# ---------------------------------------------------------------------------
# U-1: Asymmetric-Clip Dr. GRPO & 10%/5% Difficulty Anchor Filter
# ---------------------------------------------------------------------------


def asymmetric_clip_dr_grpo(rewards: np.ndarray, *, use_detreduce: bool = True) -> np.ndarray:
    """Std-free Asymmetric-Clip Dr. GRPO: A_safe = min(0, r_j - r_bar) for r_j <= 0 else r_j - r_bar.

    Eliminates 0-pass penalty inversions (0/6,561 on {-1/2, 0, 1}^8 vs 1,206/6,561 naive Dr. GRPO).
    """
    arr = np.asarray(rewards, dtype=np.float64)
    if arr.size < 2:
        return np.zeros_like(arr, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite reward in Asymmetric-Clip Dr. GRPO group: {arr.tolist()}")
    spread = float(np.max(arr) - np.min(arr))
    if spread <= _DEGENERATE_SPREAD:
        return np.zeros_like(arr, dtype=np.float64)
    r_list = arr.tolist()
    total_r = detreduce_tsd_sum(r_list) if use_detreduce else math.fsum(r_list)
    r_bar = total_r / float(arr.size)
    raw = arr - r_bar
    safe = np.where(arr <= 0.0, np.minimum(0.0, raw), raw)
    return np.where(safe == 0.0, 0.0, safe)


def _canonical_anchor_digest(salt: str, stratum: str, key: str) -> str:
    return hashlib.sha256(f"{salt}|{stratum}|{key}".encode()).hexdigest()


def select_difficulty_anchor_indices(
    group_rewards: Sequence[Sequence[float]],
    group_keys: Sequence[str],
    *,
    hard_keep_rate: float = 0.10,
    easy_keep_rate: float = 0.05,
    pass_threshold: float = 0.5,
    salt: str = "ft-gemma-v2-wave",
) -> dict[str, Any]:
    """Retain 100% frontier groups and deterministic SHA-256 keyed 10% hard / 5% easy anchor strata."""
    _require(len(group_rewards) == len(group_keys), "group_rewards and group_keys must have equal length")
    _require(
        _is_finite_number(hard_keep_rate) and 0.0 <= float(hard_keep_rate) <= 1.0,
        f"hard_keep_rate must be in [0, 1], got {hard_keep_rate!r}",
    )
    _require(
        _is_finite_number(easy_keep_rate) and 0.0 <= float(easy_keep_rate) <= 1.0,
        f"easy_keep_rate must be in [0, 1], got {easy_keep_rate!r}",
    )
    _require(_is_finite_number(pass_threshold), f"pass_threshold must be finite, got {pass_threshold!r}")

    frontier: list[int] = []
    hard: list[tuple[str, int]] = []
    easy: list[tuple[str, int]] = []
    degenerate = 0

    for idx, (rewards, key) in enumerate(zip(group_rewards, group_keys, strict=True)):
        r_vals = [float(r) for r in rewards]
        _require(all(math.isfinite(r) for r in r_vals), f"Non-finite reward in group {idx}")
        if len(r_vals) < 2 or (max(r_vals) - min(r_vals)) <= _DEGENERATE_SPREAD:
            degenerate += 1
        n_pass = sum(1 for r in r_vals if r > pass_threshold)
        if n_pass == 0:
            hard.append((_canonical_anchor_digest(salt, "hard", str(key)), idx))
        elif n_pass == len(r_vals):
            easy.append((_canonical_anchor_digest(salt, "easy", str(key)), idx))
        else:
            frontier.append(idx)

    hard.sort(key=lambda pair: (pair[0], str(group_keys[pair[1]])))
    easy.sort(key=lambda pair: (pair[0], str(group_keys[pair[1]])))
    n_hard_keep = int(round(len(hard) * float(hard_keep_rate)))
    n_easy_keep = int(round(len(easy) * float(easy_keep_rate)))
    kept_hard = sorted(idx for _, idx in hard[:n_hard_keep])
    kept_easy = sorted(idx for _, idx in easy[:n_easy_keep])
    selected = sorted([*frontier, *kept_hard, *kept_easy])

    return {
        "selected_indices": selected,
        "selected_keys": sorted(str(group_keys[i]) for i in selected),
        "counts": {
            "total": len(group_rewards),
            "frontier_total": len(frontier),
            "frontier_kept": len(frontier),
            "hard_total": len(hard),
            "hard_kept": len(kept_hard),
            "easy_total": len(easy),
            "easy_kept": len(kept_easy),
            "degenerate_total": degenerate,
            "selected_total": len(selected),
        },
    }


# ---------------------------------------------------------------------------
# LPI-14: Subcritical Wishart-Mobius LoRA Spectral Regularizer (a < a_c = 1)
# ---------------------------------------------------------------------------


def wishart_mobius_map(eigenvalues: torch.Tensor, a: float = 0.15) -> torch.Tensor:
    """Exact Mobius spectral contraction f_a(lambda) = lambda / (lambda + a) with fixed point 1 - a."""
    _require(_is_finite_number(a) and 0.0 < float(a) < 1.0, f"subcritical Wishart-Mobius requires 0 < a < 1, got {a!r}")
    return eigenvalues / (eigenvalues + float(a))


def iter_lora_factor_pairs(model: torch.nn.Module) -> list[tuple[str, torch.Tensor, torch.Tensor]]:
    """Collect trainable (module_prefix, lora_A, lora_B) weight pairs across PEFT LoRA layers."""
    a_params: dict[str, torch.Tensor] = {}
    b_params: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad or param.ndim != 2:
            continue
        if ".lora_A." in name:
            prefix, suffix = name.split(".lora_A.", 1)
            a_params[f"{prefix}|{suffix}"] = param
        elif ".lora_B." in name:
            prefix, suffix = name.split(".lora_B.", 1)
            b_params[f"{prefix}|{suffix}"] = param
    pairs: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    for key in sorted(set(a_params) & set(b_params)):
        pairs.append((key, a_params[key], b_params[key]))
    return pairs


def _gram_mobius_anisotropy(gram: torch.Tensor, a: float, eps: float) -> tuple[torch.Tensor, float, float]:
    """Compute (1/r) ||f_a(G_norm) - (1-a) I_r||_F^2 plus (kappa_0, kappa_1) contraction telemetry."""
    r = gram.shape[0]
    g_sym = 0.5 * (gram + gram.transpose(0, 1))
    trace = torch.trace(g_sym)
    lam_star = 1.0 - a
    if float(trace.detach().item()) <= eps:
        return g_sym.new_zeros(()), 1.0, 1.0
    # Normalize mean eigenvalue to fixed point lambda* = 1 - a so isotropic factors have exact 0 penalty.
    scale = (r * lam_star) / (trace + eps)
    g_norm = g_sym * scale
    eye = torch.eye(r, device=g_sym.device, dtype=g_sym.dtype)
    # Exact matrix Mobius map f_a(G) = G (G + a I)^{-1} = I - a (G + a I)^{-1}, smooth & differentiable.
    mobius_g = eye - a * torch.linalg.solve(g_norm + a * eye, eye)
    residual = mobius_g - lam_star * eye
    penalty = (residual * residual).sum() / float(r)
    with torch.no_grad():
        eigs = torch.linalg.eigvalsh(g_norm).clamp_min(0.0)
        l_min = float(eigs[0].item())
        l_max = float(eigs[-1].item())
        kappa0 = (l_max + eps) / (l_min + eps)
        f_min = l_min / (l_min + a)
        f_max = l_max / (l_max + a)
        kappa1 = (f_max + eps) / (f_min + eps)
    return penalty, kappa0, kappa1


def wishart_mobius_lora_penalty(
    model: torch.nn.Module,
    *,
    a: float = 0.15,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable LPI-14 Wishart-Mobius spectral regularizer over trainable LoRA (A, B) factors.

    Penalizes rank collapse without shrinking adapter norm: isotropic full-rank factors satisfy
    f_a((1-a) I_r) = (1-a) I_r with exact zero penalty, while rank-collapsed layers receive smooth
    spectral conditioning gradients bounded by a < a_c = 1.
    """
    _require(_is_finite_number(a) and 0.0 < float(a) < 1.0, f"subcritical Wishart-Mobius requires 0 < a < 1, got {a!r}")
    pairs = iter_lora_factor_pairs(model)
    device = next(model.parameters()).device if any(True for _ in model.parameters()) else torch.device("cpu")
    if not pairs:
        return torch.zeros((), device=device, dtype=torch.float32), {
            "lora_pairs": 0.0,
            "mean_penalty": 0.0,
            "mean_kappa0": 1.0,
            "mean_kappa1": 1.0,
            "mean_contraction_ratio": 1.0,
        }
    total_pen = torch.zeros((), device=pairs[0][1].device, dtype=torch.float32)
    k0_vals: list[float] = []
    k1_vals: list[float] = []
    for _, lora_a, lora_b in pairs:
        a_fp32 = lora_a.float()
        b_fp32 = lora_b.float()
        # lora_A: [r, d_in] -> G_A = A A^T in R^{r x r}; lora_B: [d_out, r] -> G_B = B^T B in R^{r x r}
        gram_a = a_fp32 @ a_fp32.transpose(0, 1)
        gram_b = b_fp32.transpose(0, 1) @ b_fp32
        pen_a, k0_a, k1_a = _gram_mobius_anisotropy(gram_a, float(a), eps)
        pen_b, k0_b, k1_b = _gram_mobius_anisotropy(gram_b, float(a), eps)
        total_pen = total_pen + pen_a + pen_b
        k0_vals.extend((k0_a, k0_b))
        k1_vals.extend((k1_a, k1_b))
    mean_pen = total_pen / float(2 * len(pairs))
    mean_k0 = detreduce_tsd_sum(k0_vals) / float(len(k0_vals))
    mean_k1 = detreduce_tsd_sum(k1_vals) / float(len(k1_vals))
    contraction = mean_k1 / mean_k0 if mean_k0 > 0.0 else 1.0
    return mean_pen, {
        "lora_pairs": float(len(pairs)),
        "mean_penalty": float(mean_pen.detach().item()),
        "mean_kappa0": mean_k0,
        "mean_kappa1": mean_k1,
        "mean_contraction_ratio": contraction,
    }


class WishartMobiusLoRACallback(TrainerCallback):
    """Logs subcritical LPI-14 Wishart-Mobius LoRA spectral conditioning metrics every ``interval`` steps."""

    def __init__(self, *, a: float = 0.15, interval: int = 8) -> None:
        _require(_is_finite_number(a) and 0.0 < float(a) < 1.0, f"a must be in (0, 1), got {a!r}")
        _require(type(interval) is int and interval >= 1, f"interval must be int >= 1, got {interval!r}")
        self.a = float(a)
        self.interval = interval
        self.history: list[dict[str, float]] = []

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if model is None or state.global_step <= 0 or (state.global_step % self.interval) != 0:
            return control
        with torch.no_grad():
            _, metrics = wishart_mobius_lora_penalty(model, a=self.a)
        self.history.append({"step": float(state.global_step), **metrics})
        return control
