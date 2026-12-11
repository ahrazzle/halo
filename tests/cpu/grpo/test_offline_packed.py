#!/usr/bin/env python
"""CPU tests for offline GRPO padding-free varlen packing, shared-prefix trees, and adaptive checkpointing."""

import pytest
import torch
from transformers import Qwen3Config

from halo.models.adaptive_checkpointing import select_checkpointed_layer_count
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.trainers.grpo.offline_packed import build_offline_packed_batch, scatter_packed_logps


def test_varlen_packing_removes_padding_and_preserves_batch_order():
    config = Qwen3Config()
    # Left-padded prompts (lengths 3, 5) + right-padded completions (lengths 4, 2).
    prompt_ids = torch.tensor([[0, 0, 10, 11, 12], [20, 21, 22, 23, 24]], dtype=torch.long)
    prompt_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.long)
    comp_ids = torch.tensor([[100, 101, 102, 103], [200, 201, 0, 0]], dtype=torch.long)
    comp_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.long)

    packed = build_offline_packed_batch(prompt_ids, prompt_mask, comp_ids, comp_mask, config)

    assert not packed.used_tree
    assert packed.input_ids.tolist() == [[10, 11, 12, 100, 101, 102, 103, 20, 21, 22, 23, 24, 200, 201]]
    assert packed.position_ids.tolist() == [[0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6]]
    assert packed.attn_kwargs["cu_seq_lens_q"].tolist() == [0, 7, 14]
    assert packed.attn_kwargs["max_length_q"] == 7
    # Predictors for [100, 101, 102, 103] are indices [2, 3, 4, 5]; for [200, 201] are [11, 12].
    assert packed.hidden_index.tolist() == [2, 3, 4, 5, 11, 12]
    assert packed.completion_targets.tolist() == [100, 101, 102, 103, 200, 201]

    flat_logps = torch.tensor([-1.0, -2.0, -3.0, -4.0, -5.0, -6.0])
    restored = scatter_packed_logps(flat_logps, packed.widths, packed.row_order, completion_width=4)
    assert restored.tolist() == [[-1.0, -2.0, -3.0, -4.0], [-5.0, -6.0, 0.0, 0.0]]


def test_varlen_single_row_still_passes_explicit_cu_seqlens():
    config = Qwen3Config()
    prompt_ids = torch.tensor([[10, 11, 12]], dtype=torch.long)
    prompt_mask = torch.tensor([[1, 1, 1]], dtype=torch.long)
    comp_ids = torch.tensor([[100, 101]], dtype=torch.long)
    comp_mask = torch.tensor([[1, 1]], dtype=torch.long)

    packed = build_offline_packed_batch(prompt_ids, prompt_mask, comp_ids, comp_mask, config)
    assert packed.attn_kwargs["cu_seq_lens_q"].tolist() == [0, 5]
    assert packed.attn_kwargs["max_length_q"] == 5


def test_shared_prefix_tree_packs_duplicate_prompts_once_and_restores_order():
    config = Qwen3Config()
    shared = list(range(100, 140))  # 40 tokens >= MIN_TREE_PREFIX_TOKENS
    unique = list(range(200, 240))
    # Rows 0 and 2 share `shared`, row 1 has `unique`.
    prompt_ids = torch.tensor([shared, unique, shared], dtype=torch.long)
    prompt_mask = torch.ones_like(prompt_ids)
    comp_ids = torch.tensor([[1, 2, 0], [3, 4, 5], [6, 7, 0]], dtype=torch.long)
    comp_mask = torch.tensor([[1, 1, 0], [1, 1, 1], [1, 1, 0]], dtype=torch.long)

    packed = build_offline_packed_batch(
        prompt_ids, prompt_mask, comp_ids, comp_mask, config, tree_full_form="gather"
    )
    assert packed.used_tree
    assert TREE_ATTENTION_KEY in packed.attn_kwargs
    # Total tokens = 40 (shared) + 2 (row 0) + 2 (row 2) + 40 (unique) + 3 (row 1) = 87 vs 127 flat!
    assert packed.input_ids.size(1) == 87
    # Row 0 completion predicts from [39, 40], row 2 from [39, 42], row 1 from [83, 84, 85].
    assert packed.hidden_index.tolist() == [39, 40, 39, 42, 83, 84, 85]
    assert packed.completion_targets.tolist() == [1, 2, 6, 7, 3, 4, 5]

    flat_logps = torch.tensor([-0.1, -0.2, -2.1, -2.2, -1.1, -1.2, -1.3])
    restored = scatter_packed_logps(flat_logps, packed.widths, packed.row_order, completion_width=3)
    assert torch.allclose(
        restored,
        torch.tensor([[-0.1, -0.2, 0.0], [-1.1, -1.2, -1.3], [-2.1, -2.2, 0.0]]),
    )


def test_adaptive_checkpointing_layer_budget_bounds():
    gib = 1 << 30
    # Plenty of free H200 VRAM -> 0 checkpointed layers.
    assert (
        select_checkpointed_layer_count(
            num_layers=36,
            layer_bytes=300 * (1 << 20),
            total_device_bytes=140 * gib,
            allocated_bytes=32 * gib,
            head_reserve_bytes=2 * gib,
        )
        == 0
    )
    # Tight 80 GiB GPU -> checkpoints exact minimum subset.
    kept = select_checkpointed_layer_count(
        num_layers=36,
        layer_bytes=2 * gib,
        total_device_bytes=80 * gib,
        allocated_bytes=32 * gib,
        head_reserve_bytes=4 * gib,
    )
    assert 0 < kept < 36
    # Over-budget -> checkpoints all layers fail-closed.
    assert (
        select_checkpointed_layer_count(
            num_layers=36,
            layer_bytes=4 * gib,
            total_device_bytes=40 * gib,
            allocated_bytes=35 * gib,
            head_reserve_bytes=4 * gib,
        )
        == 36
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
