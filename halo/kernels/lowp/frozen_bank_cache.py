"""Dynamic VRAM-aware two-tier cache for dequantized frozen expert banks (LIFO handoff + Kirchhoff loop arena)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch.utils.weak import WeakIdRef

_VALID_PHASES = frozenset({"fwd", "recompute", "bwd"})
# Device memory fraction reserved for all live allocations including Tier-1 cached BF16 banks.
_TIER1_VRAM_CEILING_FRACTION = 0.72
# Reserve headroom above the current allocation before admitting new Tier-1 banks so activation peaks stay safe.
_TIER1_HEADROOM_BYTES = 18 * (1 << 30)


@dataclass(frozen=True)
class BankCacheKey:
    """Identity of a dequantized frozen expert bank tensor."""

    data_ptr: int
    scales_ptr: int
    global_ptr: int
    version: int
    shape: tuple[int, ...]
    quant_format: str
    out_dtype: str
    sources: tuple[tuple[WeakIdRef, int], ...] = ()


@dataclass
class _Tier1Entry:
    value: torch.Tensor
    nbytes: int
    multiplicity: int
    crf: float
    last_tick: int


@dataclass
class FrozenBankCacheStats:
    """Telemetry counters for Tier-0 LIFO handoff and Tier-1 Kirchhoff pinning."""

    tier0_hits: int = 0
    tier1_hits: int = 0
    misses: int = 0
    tier1_evictions: int = 0
    tier0_live_bytes: int = 0
    tier1_live_bytes: int = 0
    tier1_peak_bytes: int = 0
    total_calls: int = 0


def _tensor_nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


class DynamicFrozenBankCache:
    """Two-tier dequant cache: Tier-0 2-slot LIFO recompute->bwd handoff plus VRAM-adaptive Tier-1 Kirchhoff arena.

    When device memory headroom is abundant, Tier-1 pins looped and non-looped banks alike (0 dequants per step after
    warmup). As sequence length or batch size increases, Tier-1 automatically evicts lowest-multiplicity entries first
    so peak VRAM stays within budget while preserving 0 B inter-layer Tier-0 handoff."""

    def __init__(
        self,
        *,
        tier0_slots: int = 2,
        crf_decay: float = 1.0 / 128.0,
        vram_ceiling_fraction: float = _TIER1_VRAM_CEILING_FRACTION,
        headroom_bytes: int = _TIER1_HEADROOM_BYTES,
    ) -> None:
        self.tier0_slots = max(int(tier0_slots), 0)
        self.crf_decay = float(crf_decay)
        self.vram_ceiling_fraction = float(vram_ceiling_fraction)
        self.headroom_bytes = int(headroom_bytes)
        self._tick = 0
        self._device_total_bytes: dict[int, int] = {}
        self._cached_budget: dict[int, int] = {}
        self._tier0: list[tuple[BankCacheKey, torch.Tensor, int]] = []
        self._tier1: dict[BankCacheKey, _Tier1Entry] = {}
        self._fwd_step_count: dict[BankCacheKey, int] = {}
        self._known_mult: dict[BankCacheKey, int] = {}
        self._last_phase = "fwd"
        self.stats = FrozenBankCacheStats()

    def clear(self) -> None:
        self._tier0.clear()
        self._tier1.clear()
        self._cached_budget.clear()
        self._fwd_step_count.clear()
        self._known_mult.clear()
        self.stats.tier0_live_bytes = 0
        self.stats.tier1_live_bytes = 0

    def _priority(self, entry: _Tier1Entry) -> tuple[int, float, int]:
        score = entry.multiplicity * entry.crf * math.exp(-self.crf_decay * (self._tick - entry.last_tick))
        return (entry.multiplicity, score, entry.last_tick)

    def _dynamic_tier1_budget(self, device: torch.device) -> int:
        if device.type != "cuda":
            return 0
        idx = device.index if device.index is not None else torch.cuda.current_device()
        total = self._device_total_bytes.get(idx)
        if total is None:
            total = int(torch.cuda.get_device_properties(idx).total_memory)
            self._device_total_bytes[idx] = total
        allocated = torch.cuda.memory_allocated(idx)
        non_cache = max(0, allocated - self.stats.tier1_live_bytes - self.stats.tier0_live_bytes)
        ceiling = min(int(total * self.vram_ceiling_fraction), total - self.headroom_bytes)
        budget = max(0, ceiling - non_cache)
        self._cached_budget[idx] = budget
        return budget

    def _pop_tier0(self, key: BankCacheKey) -> torch.Tensor | None:
        for idx in range(len(self._tier0) - 1, -1, -1):
            k, val, nbytes = self._tier0[idx]
            if k == key:
                del self._tier0[idx]
                self.stats.tier0_live_bytes -= nbytes
                return val
        return None

    def _push_tier0(self, key: BankCacheKey, value: torch.Tensor, nbytes: int) -> None:
        if self.tier0_slots <= 0:
            return
        self._pop_tier0(key)
        while len(self._tier0) >= self.tier0_slots:
            self.stats.tier0_live_bytes -= self._tier0.pop(0)[2]
        self._tier0.append((key, value, nbytes))
        self.stats.tier0_live_bytes += nbytes

    def _trim_tier1(self, budget: int) -> None:
        if self.stats.tier1_live_bytes <= budget:
            return
        ranked = sorted((self._priority(e), k) for k, e in self._tier1.items())
        for _, victim in ranked:
            if self.stats.tier1_live_bytes <= budget:
                break
            self.stats.tier1_live_bytes -= self._tier1.pop(victim).nbytes
            self.stats.tier1_evictions += 1

    def _try_admit_tier1(self, key: BankCacheKey, value: torch.Tensor, nbytes: int, mult: int, budget: int) -> bool:
        if nbytes > budget:
            return False
        need = self.stats.tier1_live_bytes + nbytes - budget
        if need > 0:
            eligible = sorted(
                (self._priority(e), k, e.nbytes) for k, e in self._tier1.items() if e.multiplicity <= mult
            )
            victims: list[BankCacheKey] = []
            freed = 0
            for _, vk, vbytes in eligible:
                victims.append(vk)
                freed += vbytes
                if freed >= need:
                    break
            if freed < need:
                return False
            for vk in victims:
                self.stats.tier1_live_bytes -= self._tier1.pop(vk).nbytes
                self.stats.tier1_evictions += 1
        self._pop_tier0(key)
        self._tier1[key] = _Tier1Entry(value, nbytes, mult, 1.0, self._tick)
        self.stats.tier1_live_bytes += nbytes
        self.stats.tier1_peak_bytes = max(self.stats.tier1_peak_bytes, self.stats.tier1_live_bytes)
        return True

    def get_or_dequant(
        self,
        key: BankCacheKey,
        dequant_fn: Callable[[], torch.Tensor],
        *,
        device: torch.device,
        phase: str = "fwd",
    ) -> torch.Tensor:
        """Fetch cached BF16 transposed bank weight or dequantize with dynamic VRAM pressure management."""
        if phase not in _VALID_PHASES:
            raise ValueError(f"Invalid phase={phase!r}")
        if phase == "fwd":
            if self._last_phase == "bwd":
                self._fwd_step_count.clear()
            cnt = self._fwd_step_count.get(key, 0) + 1
            self._fwd_step_count[key] = cnt
            if cnt > self._known_mult.get(key, 1):
                self._known_mult[key] = cnt
        self._last_phase = phase
        mult = self._known_mult.get(key, 1)

        self._tick += 1
        self.stats.total_calls += 1
        entry = self._tier1.get(key)
        idx = device.index if device.type == "cuda" and device.index is not None else 0
        cached_budget = self._cached_budget.get(idx, -1) if device.type == "cuda" else 0
        need_budget_check = (
            entry is None or cached_budget < 0 or self.stats.tier1_live_bytes > cached_budget or (self._tick & 31) == 0
        )
        budget = cached_budget
        if need_budget_check:
            budget = self._dynamic_tier1_budget(device)
            if self.stats.tier1_live_bytes > budget:
                self._trim_tier1(budget)
                entry = self._tier1.get(key)

        if entry is not None:
            entry.crf = 1.0 + entry.crf * math.exp(-self.crf_decay * (self._tick - entry.last_tick))
            entry.last_tick = self._tick
            if mult > entry.multiplicity:
                entry.multiplicity = mult
            self.stats.tier1_hits += 1
            return entry.value

        if phase == "bwd" and (cached := self._pop_tier0(key)) is not None:
            self.stats.tier0_hits += 1
            return cached

        self.stats.misses += 1
        value = dequant_fn()
        nbytes = _tensor_nbytes(value)
        # The miss already sampled before allocation. Sampling now charges this bank both
        # as a live non-cache allocation and as a candidate, evicting an extra bank.
        if not self._try_admit_tier1(key, value, nbytes, mult, budget) and phase == "recompute":
            self._push_tier0(key, value, nbytes)
        return value


_global_cache: DynamicFrozenBankCache | None = None


def get_frozen_bank_cache() -> DynamicFrozenBankCache:
    """Process-wide dynamic two-tier frozen expert bank cache."""
    global _global_cache
    if _global_cache is None:
        _global_cache = DynamicFrozenBankCache()
    return _global_cache
