"""CPU parity and cache-policy tests for Inkling-2 optimizations."""

from __future__ import annotations

import types

import pytest
import torch

from halo.kernels.fused_glu import GluCombine, resolve_softcapped_glu_mul, softcapped_silu_mul_eager
from halo.kernels.inkling2_triton import fused_msg_gate_combine, tiled_attnres
from halo.kernels.lowp.frozen_bank import FrozenExpertBank, bank_cache_key
from halo.kernels.lowp.frozen_bank_cache import BankCacheKey, DynamicFrozenBankCache
from halo.model_loading.inkling2_head import (
    _expected_tier1_footprint_bytes,
    estimate_inkling2_pass_bytes,
    select_inkling2_checkpoint_mask,
)


def test_softcapped_silu_combine_matches_eager_and_probes_cleanly():
    def ref_act(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        g, u = gate.float(), up.float()
        return ((4.0 * torch.tanh(g / 4.0)) * torch.sigmoid(g) * (25.0 * torch.tanh(u / 25.0))).to(gate.dtype)

    combine = resolve_softcapped_glu_mul(ref_act, 4.0, 25.0)
    assert isinstance(combine, GluCombine)
    assert combine.name == "softcapped_silu"
    other = lambda g, u: g * u  # noqa: E731
    assert resolve_softcapped_glu_mul(other, 4.0, 25.0) is other

    torch.manual_seed(0)
    gate = torch.randn(4, 16, requires_grad=True)
    up = torch.randn(4, 16, requires_grad=True)
    out = softcapped_silu_mul_eager(gate, up, 4.0, 25.0)
    want = ref_act(gate, up)
    torch.testing.assert_close(out, want, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("k_prev", [0, 1, 4])
@pytest.mark.parametrize("weighted", [False, True])
def test_tiled_attnres_cpu_matches_reference_forward_and_backward(k_prev: int, weighted: bool):
    torch.manual_seed(1)
    b, s, q, h = 2, 5, 3, 16
    blocks = torch.randn(b, s, k_prev, h, requires_grad=True)
    partial = torch.randn(b, s, h, requires_grad=True)
    query = torch.randn(q, h, requires_grad=True)
    nw = torch.randn(h, requires_grad=True) if weighted else None

    b_ref = blocks.detach().clone().requires_grad_(True)
    p_ref = partial.detach().clone().requires_grad_(True)
    q_ref = query.detach().clone().requires_grad_(True)
    nw_ref = nw.detach().clone().requires_grad_(True) if weighted else None

    out = tiled_attnres(blocks, partial, query, nw, eps=1e-6, out_dtype=torch.float32)
    stacked = torch.cat((b_ref, p_ref.unsqueeze(-2)), dim=-2).float()
    normed = stacked * torch.rsqrt(stacked.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    if nw_ref is not None:
        normed = normed * nw_ref.float()
    weights = ((normed @ q_ref.float().T) * (h**-0.5)).softmax(dim=-2)
    want = weights.transpose(-1, -2) @ normed

    torch.testing.assert_close(out, want, rtol=1e-5, atol=1e-6)
    cotangent = torch.randn_like(out)
    out.backward(cotangent)
    want.backward(cotangent)
    torch.testing.assert_close(blocks.grad, b_ref.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(partial.grad, p_ref.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(query.grad, q_ref.grad, rtol=1e-5, atol=1e-6)
    if weighted:
        torch.testing.assert_close(nw.grad, nw_ref.grad, rtol=1e-5, atol=1e-6)


def test_fused_msg_gate_combine_cpu_matches_reference():
    torch.manual_seed(2)
    h = torch.randn(2, 6, 16, requires_grad=True)
    m = torch.randn(2, 6, 16, requires_grad=True)
    fg = torch.randn(2, 6, 16, requires_grad=True)
    mg = torch.randn(2, 6, 16, requires_grad=True)
    h2, m2, fg2, mg2 = (t.detach().clone().requires_grad_(True) for t in (h, m, fg, mg))

    out = fused_msg_gate_combine(h, m, fg, mg, out_dtype=torch.float32)
    want = (1.0 - torch.tanh(fg2)) * h2 + torch.tanh(mg2) * m2
    torch.testing.assert_close(out, want, rtol=1e-6, atol=1e-6)

    cotangent = torch.randn_like(out)
    out.backward(cotangent)
    want.backward(cotangent)
    for got, exp in zip((h.grad, m.grad, fg.grad, mg.grad), (h2.grad, m2.grad, fg2.grad, mg2.grad), strict=True):
        torch.testing.assert_close(got, exp, rtol=1e-5, atol=1e-6)


def test_dynamic_frozen_bank_cache_tier1_kirchhoff_and_tier0_lifo():
    cache = DynamicFrozenBankCache(tier0_slots=2)
    budget_holder = [2048]
    cache._dynamic_tier1_budget = lambda _device: budget_holder[0]

    def make_key(idx: int) -> BankCacheKey:
        return BankCacheKey(idx, idx + 100, 0, 0, (4, 4), "nvfp4", "torch.bfloat16")

    def make_tensor(val: float) -> torch.Tensor:
        return torch.full((512,), val, dtype=torch.bfloat16)  # 1024 bytes

    k_single, k_loop = make_key(1), make_key(2)
    k_other = make_key(3)
    # Observe multiplicity: k_loop appears 3x in fwd, k_single 1x.
    cache.get_or_dequant(k_single, lambda: make_tensor(1.0), device=torch.device("cpu"), phase="fwd")
    for _ in range(3):
        cache.get_or_dequant(k_loop, lambda: make_tensor(2.0), device=torch.device("cpu"), phase="fwd")
    assert cache.stats.tier1_hits == 2

    # Shrink budget to 1024 bytes: lower-multiplicity k_single must be evicted while k_loop stays pinned.
    budget_holder[0] = 1024
    cache.get_or_dequant(k_loop, lambda: make_tensor(9.0), device=torch.device("cpu"), phase="bwd")
    assert cache.stats.tier1_evictions == 1
    assert k_loop in cache._tier1 and k_single not in cache._tier1

    # Zero Tier-1 budget: recompute pushes into Tier-0 and immediate backward consumes it with 0 extra dequants.
    budget_holder[0] = 0
    calls = [0]

    def deq():
        calls[0] += 1
        return make_tensor(3.0)

    cache.get_or_dequant(k_other, deq, device=torch.device("cpu"), phase="recompute")
    cache.get_or_dequant(k_other, deq, device=torch.device("cpu"), phase="bwd")
    assert calls[0] == 1
    assert cache.stats.tier0_hits == 1


def test_inkling2_adaptive_checkpoint_mask_scales_with_tokens():
    gib = 1 << 30
    passes = [1] * 6 + [4] * 12 + [1] * 6
    cfg = types.SimpleNamespace(
        hidden_size=1152, moe_intermediate_size=1152, num_experts_per_tok=8, num_attention_heads=16, head_dim=128
    )
    mask_1k = select_inkling2_checkpoint_mask(
        layer_passes=passes,
        pass_bytes=estimate_inkling2_pass_bytes(cfg, 1024),
        total_device_bytes=141 * gib,
        effective_allocated_bytes=65 * gib,
    )
    assert mask_1k == [False] * 24

    mask_8k = select_inkling2_checkpoint_mask(
        layer_passes=passes,
        pass_bytes=estimate_inkling2_pass_bytes(cfg, 8192),
        total_device_bytes=141 * gib,
        effective_allocated_bytes=65 * gib,
    )
    assert any(mask_8k) and not all(mask_8k)

    mask_tight = select_inkling2_checkpoint_mask(
        layer_passes=passes,
        pass_bytes=estimate_inkling2_pass_bytes(cfg, 32768),
        total_device_bytes=141 * gib,
        effective_allocated_bytes=105 * gib,
    )
    assert mask_tight == [True] * 24


def test_bank_key_distinguishes_scales_replacements_and_inference_tensors():
    data = torch.zeros(1, 2, 16, dtype=torch.uint8)
    scales = torch.ones(1, 2, 2)
    global_scale = torch.ones(1)
    bank = FrozenExpertBank("nvfp4", data, scales, global_scale)
    before = bank_cache_key(bank, torch.bfloat16)
    assert before == bank_cache_key(FrozenExpertBank("nvfp4", data, scales, global_scale), torch.bfloat16)
    for buf in (scales, global_scale, data):
        buf.add_(1)
        after = bank_cache_key(bank, torch.bfloat16)
        assert before != after
        before = after
    alias = FrozenExpertBank("nvfp4", data, scales.detach(), global_scale)
    assert bank_cache_key(alias, torch.bfloat16) != before
    with torch.inference_mode():
        unversioned = FrozenExpertBank("nvfp4", data, scales.clone(), global_scale)
        assert bank_cache_key(unversioned, torch.bfloat16) is None


def test_one_budget_sample_per_miss_does_not_double_charge_a_new_allocation():
    cache = DynamicFrozenBankCache()
    samples = []

    def budget(_device):
        samples.append(len(samples))
        return 128 - 128 * len(allocated) + cache.stats.tier1_live_bytes

    allocated = []

    def dequant():
        allocated.append(torch.ones(32))
        return allocated[-1]

    cache._dynamic_tier1_budget = budget
    key = BankCacheKey(1, 2, 0, 0, (32,), "mxfp8", "torch.float32")
    for _ in range(2):
        cache.get_or_dequant(key, dequant, device=torch.device("cuda", 0))
    assert len(allocated) == 1
    assert cache.stats.tier1_hits == 1
    assert len(samples) == 2


def test_reserve_uses_real_ep_buffer_interface():
    class Layer(torch.nn.Module):
        has_frozen_banks = True

        def frozen_bank_weight_count(self):
            return 8192

    model = torch.nn.Sequential(Layer(), Layer(), torch.nn.Linear(3, 3))
    assert _expected_tier1_footprint_bytes(model) == 2 * 8192 * 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
