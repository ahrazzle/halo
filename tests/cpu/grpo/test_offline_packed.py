#!/usr/bin/env python
"""CPU tests for offline GRPO padding-free varlen packing, shared-prefix trees, and adaptive checkpointing."""

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from trl.trainer.utils import selective_log_softmax

from halo.models.adaptive_checkpointing import select_checkpointed_layer_count
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.head_transform import HeadTransform
from halo.trainers.grpo.offline_packed import (
    build_offline_packed_batch,
    scatter_packed_logps,
    score_packed_completion_logps,
)
from halo.trainers.head_projection import OutputEmbedding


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


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("lengths", [[3], [4, 3, 0, 1], [4, 4, 4]])
def test_packed_head_logps_and_backward_match_dense_predictors(dtype, lengths):
    torch.manual_seed(42)
    batch, width = len(lengths), max(lengths)
    prompts = torch.randint(64, (batch, 7))
    p_mask = torch.arange(7) >= torch.arange(batch)[:, None]
    completions = torch.randint(64, (batch, width))
    c_mask = torch.arange(width) < torch.tensor(lengths)[:, None]
    packed = build_offline_packed_batch(prompts, p_mask, completions, c_mask, Qwen3Config())
    assert packed.attn_kwargs["cu_seq_lens_q"] is packed.attn_kwargs["cu_seq_lens_k"]
    linear = torch.nn.Linear(16, 64, dtype=dtype)
    projector = OutputEmbedding(linear, None, HeadTransform()).projector()
    assert projector.weight is linear.weight and projector.bias is linear.bias
    hidden = torch.randn(1, packed.input_ids.size(1), 16, dtype=dtype, requires_grad=True)

    # Independent reconstruction from the original masks. A substituted completion keeps one masked pad.
    rows = [
        torch.cat((p[i:], c[: max(n, 1)]))
        for i, (p, c, n) in enumerate(zip(prompts, completions, lengths, strict=True))
    ]
    assert torch.equal(packed.input_ids[0], torch.cat(rows))
    pieces = hidden[0].split([len(row) for row in rows])
    predictors = torch.cat([row[6 - i : -1] for i, row in enumerate(pieces)])
    scores = score_packed_completion_logps(
        projector, packed.predictors(hidden), packed.completion_targets, temperature=1.0, use_chunked=False
    )
    got = scatter_packed_logps(scores, packed.widths, packed.row_order, width)
    targets = torch.cat([c[: max(n, 1)] for c, n in zip(completions, lengths, strict=True)])
    expected = selective_log_softmax(linear(predictors)[None], targets[None])[0]
    expected = torch.nn.utils.rnn.pad_sequence(expected.split([max(n, 1) for n in lengths]), batch_first=True)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    weights = torch.randn_like(got) * c_mask
    inputs = (hidden, linear.weight, linear.bias)
    grads = torch.autograd.grad(got, inputs, weights)
    reference = torch.autograd.grad(expected, inputs, weights)
    torch.testing.assert_close(grads, reference, rtol=0, atol=0)


@pytest.mark.parametrize(("limit", "width"), [(None, 64), (32, 48), (48, 32), (65, None)])
def test_projector_keeps_true_vocabulary_cuts(limit, width):
    linear = torch.nn.Linear(8, 64)
    projector = OutputEmbedding(linear, None, HeadTransform(vocab_size=limit)).projector(width=width)
    rows = min(n for n in (limit, width, 64) if n is not None)
    assert torch.equal(projector.weight, linear.weight[:rows])
    assert torch.equal(projector.bias, linear.bias[:rows])
    assert (projector.weight is linear.weight) == (rows == 64)
    projector.weight.sum().backward()
    assert torch.equal(linear.weight.grad[:rows], torch.ones_like(projector.weight))
    assert torch.count_nonzero(linear.weight.grad[rows:]) == 0


@pytest.mark.parametrize("tied", [True, False])
def test_single_row_qwen3_matches_causal_lm_and_all_parameter_gradients(tied):
    torch.manual_seed(17)
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=tied,
    )
    config._attn_implementation = "eager"
    model = Qwen3ForCausalLM(config).train()
    ids = torch.randint(128, (1, 16))
    mask = torch.ones_like(ids)
    completion = ids[:, 8:]
    reference_logits = model(ids, attention_mask=mask, logits_to_keep=9, use_cache=False).logits
    reference = selective_log_softmax(reference_logits[:, :-1], completion)
    packed = build_offline_packed_batch(ids[:, :8], mask[:, :8], completion, mask[:, 8:], config)
    hidden = model.model(packed.input_ids, position_ids=packed.position_ids, use_cache=False).last_hidden_state
    scores = score_packed_completion_logps(
        OutputEmbedding(model.lm_head, None, HeadTransform()).projector(),
        packed.predictors(hidden),
        packed.completion_targets,
        temperature=1.0,
        use_chunked=False,
    )
    actual = scatter_packed_logps(scores, packed.widths, packed.row_order, 8)
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    weights = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, tuple(model.parameters()), weights)
    base_grads = torch.autograd.grad(reference, tuple(model.parameters()), weights)
    torch.testing.assert_close(actual_grads, base_grads, atol=0, rtol=0)


def test_shared_prefix_tree_packs_duplicate_prompts_once_and_restores_order():
    config = Qwen3Config()
    shared = list(range(100, 140))  # 40 tokens >= MIN_TREE_PREFIX_TOKENS
    unique = list(range(200, 240))
    # Rows 0 and 2 share `shared`, row 1 has `unique`.
    prompt_ids = torch.tensor([shared, unique, shared], dtype=torch.long)
    prompt_mask = torch.ones_like(prompt_ids)
    comp_ids = torch.tensor([[1, 2, 0], [3, 4, 5], [6, 7, 0]], dtype=torch.long)
    comp_mask = torch.tensor([[1, 1, 0], [1, 1, 1], [1, 1, 0]], dtype=torch.long)

    packed = build_offline_packed_batch(prompt_ids, prompt_mask, comp_ids, comp_mask, config, tree_full_form="gather")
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
