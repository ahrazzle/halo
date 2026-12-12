"""CPU parity and adaptive-checkpointing tests for Muse Glimmer GPU optimizations."""

from __future__ import annotations

import types

import pytest
import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.model_loading.muse_glimmer_head import estimate_muse_layer_bytes, select_muse_checkpoint_mask
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches


def test_muse_glimmer_patched_norms_and_mlp_match_upstream_cpu():
    torch.manual_seed(0)
    x = torch.randn(2, 16, 64, dtype=torch.bfloat16)
    rms = modeling_muse_glimmer.MuseGlimmerRMSNorm(64, eps=1e-6).to(torch.bfloat16)
    rms.weight.data.normal_()
    ref_rms = rms(x)

    centered = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm(64, eps=1e-6).to(torch.bfloat16)
    centered.weight.data.normal_()
    ref_centered = centered(x)

    cfg = types.SimpleNamespace(hidden_size=64, intermediate_size=128, hidden_activation="silu")
    mlp = modeling_muse_glimmer.MuseGlimmerTextMLP(cfg).to(torch.bfloat16)
    ref_mlp = mlp(x)

    apply_muse_glimmer_patches()
    assert torch.allclose(rms(x), ref_rms, atol=1e-2)
    assert torch.allclose(centered(x), ref_centered, atol=1e-2)
    assert torch.allclose(mlp(x), ref_mlp, atol=1e-2)


def test_muse_adaptive_checkpoint_mask_bounds():
    gib = 1 << 30
    cfg = types.SimpleNamespace(
        hidden_size=5120, intermediate_size=16384, num_attention_heads=32, num_key_value_heads=2, head_dim=128
    )
    mask_1k = select_muse_checkpoint_mask(
        num_layers=52,
        layer_bytes=estimate_muse_layer_bytes(cfg, 1024),
        total_device_bytes=141 * gib,
        allocated_bytes=56 * gib,
    )
    assert mask_1k == [False] * 52

    mask_8k = select_muse_checkpoint_mask(
        num_layers=52,
        layer_bytes=estimate_muse_layer_bytes(cfg, 8192),
        total_device_bytes=141 * gib,
        allocated_bytes=56 * gib,
    )
    assert any(mask_8k) and not all(mask_8k)

    mask_32k = select_muse_checkpoint_mask(
        num_layers=52,
        layer_bytes=estimate_muse_layer_bytes(cfg, 32768),
        total_device_bytes=141 * gib,
        allocated_bytes=95 * gib,
    )
    assert mask_32k == [True] * 52


def test_saved_layers_spend_only_idle_reserve():
    gib = 1 << 30
    for allocated in [56, 68, 70, 71, 95, 135]:
        mask = select_muse_checkpoint_mask(
            num_layers=52,
            layer_bytes=2 * gib,
            total_device_bytes=140 * gib,
            allocated_bytes=allocated * gib,
        )
        saved = mask.count(False)
        baseline = max(0, int((140 * 0.78 - allocated - 12) // 2))
        assert baseline <= saved <= baseline + 3
        if allocated >= 70:
            assert saved == baseline
        elif allocated == 56:
            assert saved > baseline


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
