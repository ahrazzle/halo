"""Padding-free varlen and depth-1 shared-prefix tree packing for offline GRPO log-probability scoring."""

from __future__ import annotations

from collections import OrderedDict
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from trl.trainer.utils import selective_log_softmax

from halo.models.attention.layout import compressed_layer_types
from halo.models.attention.selection import effective_attn_implementation, is_flash_attn_implementation
from halo.models.attention.tree import (
    TREE_ATTN_IMPLEMENTATIONS,
    TREE_FAMILIES,
    install_tree_attention,
    resolve_tree_full_form,
    resolve_tree_plan_options,
)
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY, NodeTable, build_tree_attention_plan
from halo.models.introspection.config_access import text_config
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.segment_markers import (
    SegmentMarkers,
    find_unmarked_sequence_mixer,
    packing_isolation_is_measured,
    segment_marker_kwargs,
    segment_markers_for,
)

# Minimum shared prompt length (tokens) to switch a micro-batch to depth-1 star-tree packing.
MIN_TREE_PREFIX_TOKENS = 32
# Maximum real-completion logits plane size (bf16 logits + bwd gradient = 4 B/logit) scored in a single linear pass.
MAX_DIRECT_LOGITS_BYTES = 2 * (1 << 30)


class PackedOfflineBatch(NamedTuple):
    """Flattened ``[1, N]`` varlen or depth-1 prefix-tree input and index map back to batch completion positions."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    attn_kwargs: dict
    hidden_index: torch.Tensor
    completion_targets: torch.Tensor
    widths: list[int]
    row_order: list[int]
    used_tree: bool


def supports_offline_varlen_packing(model) -> bool:
    """Whether ``model`` can safely run padding-free varlen offline GRPO batches on its active attention backend."""
    base = base_transformers_model(model)
    config = getattr(base, "config", None)
    if config is None:
        return False
    attn_impl = effective_attn_implementation(config)
    if not is_flash_attn_implementation(attn_impl):
        return False
    if not packing_isolation_is_measured(config):
        return False
    if find_unmarked_sequence_mixer(config) is not None:
        return False
    return not compressed_layer_types(config)


def maybe_install_offline_tree_attention(model) -> str | None:
    """Install Halo's native FlashAttention tree-attention registry on ``model`` when supported; return ``full_form``."""
    base = base_transformers_model(model)
    config = getattr(base, "config", None)
    if config is None:
        return None
    model_type = getattr(text_config(config), "model_type", None)
    if model_type not in TREE_FAMILIES:
        return None
    attn_impl = effective_attn_implementation(config)
    if attn_impl not in TREE_ATTN_IMPLEMENTATIONS:
        return None
    try:
        full_form = resolve_tree_full_form(config, attn_impl, None)
        install_tree_attention(base, full_form)
    except ValueError:
        return None
    return full_form


def _move_plan_to_device(obj, device: torch.device):
    if isinstance(obj, dict):
        return {k: _move_plan_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_plan_to_device(v, device) for v in obj]
    return obj.to(device, non_blocking=True) if torch.is_tensor(obj) else obj


def _extract_prompt_and_completion_spans(
    prompt_attention_mask: torch.Tensor,
    completion_attention_mask: torch.Tensor,
) -> tuple[list[tuple[int, int]], list[int]]:
    """Host-side ``(prompt_start, prompt_len)`` and ``completion_width`` (>=1) per row via one tiny D2H read."""
    p_width = prompt_attention_mask.size(1)
    p_lens = prompt_attention_mask.detach().sum(dim=1, dtype=torch.int64)
    c_lens = completion_attention_mask.detach().sum(dim=1, dtype=torch.int64).clamp(min=1)
    host_table = torch.stack((p_width - p_lens, p_lens, c_lens), dim=1).cpu().tolist()
    prompts = [(int(start), int(plen)) for start, plen, _ in host_table]
    widths = [int(clen) for _, _, clen in host_table]
    return prompts, widths


def _can_group_shared_prompts(
    prompt_input_ids: torch.Tensor,
    prompt_spans: list[tuple[int, int]],
) -> OrderedDict[tuple[int, ...], list[int]] | None:
    """Group batch row indices by exact prompt token tuple if any prompt >= ``MIN_TREE_PREFIX_TOKENS`` repeats."""
    if len(prompt_spans) < 2:
        return None
    host_prompts = prompt_input_ids.detach().cpu().tolist()
    groups: OrderedDict[tuple[int, ...], list[int]] = OrderedDict()
    saved_tokens = 0
    for row_idx, (start, plen) in enumerate(prompt_spans):
        key = tuple(host_prompts[row_idx][start : start + plen])
        if key in groups and plen >= MIN_TREE_PREFIX_TOKENS:
            saved_tokens += plen
        groups.setdefault(key, []).append(row_idx)
    return groups if saved_tokens > 0 else None


def build_offline_packed_batch(
    prompt_input_ids: torch.Tensor,
    prompt_attention_mask: torch.Tensor,
    completion_input_ids: torch.Tensor,
    completion_attention_mask: torch.Tensor,
    model_config,
    *,
    tree_full_form: str | None = None,
) -> PackedOfflineBatch:
    """Pack an offline GRPO micro-batch padding-free, using a depth-1 prefix tree whenever prompts repeat."""
    device = prompt_input_ids.device
    p_width = prompt_input_ids.size(1)
    c_width = completion_input_ids.size(1)
    prompt_spans, widths = _extract_prompt_and_completion_spans(prompt_attention_mask, completion_attention_mask)
    grouped = _can_group_shared_prompts(prompt_input_ids, prompt_spans) if tree_full_form is not None else None

    if grouped is not None:
        starts_l: list[int] = []
        lengths_l: list[int] = []
        parents_l: list[int] = []
        pos_parts: list[torch.Tensor] = []
        src_parts: list[torch.Tensor] = []
        hidden_parts: list[torch.Tensor] = []
        target_parts: list[torch.Tensor] = []
        row_order: list[int] = []
        ordered_widths: list[int] = []
        joined_ids = torch.cat((prompt_input_ids, completion_input_ids), dim=1).reshape(-1)
        row_stride = p_width + c_width
        cursor = 0
        for row_indices in grouped.values():
            first = row_indices[0]
            p_start, p_len = prompt_spans[first]
            root_node = len(starts_l)
            root_end = cursor + p_len
            starts_l.append(cursor)
            lengths_l.append(p_len)
            parents_l.append(-1)
            src_parts.append(torch.arange(first * row_stride + p_start, first * row_stride + p_start + p_len))
            pos_parts.append(torch.arange(p_len))
            cursor = root_end
            for r_idx in row_indices:
                w = widths[r_idx]
                c_start = cursor
                starts_l.append(c_start)
                lengths_l.append(w)
                parents_l.append(root_node)
                src_parts.append(torch.arange(r_idx * row_stride + p_width, r_idx * row_stride + p_width + w))
                pos_parts.append(torch.arange(p_len, p_len + w))
                hidden_parts.append(torch.tensor([root_end - 1, *range(c_start, c_start + w - 1)], dtype=torch.long))
                target_parts.append(completion_input_ids[r_idx, :w])
                row_order.append(r_idx)
                ordered_widths.append(w)
                cursor += w
        table = NodeTable(
            np.asarray(starts_l, dtype=np.int64),
            np.asarray(lengths_l, dtype=np.int64),
            np.asarray(parents_l, dtype=np.int64),
        )
        plan = build_tree_attention_plan(table, full_form=tree_full_form, **resolve_tree_plan_options(model_config))
        src_idx = torch.cat(src_parts).to(device, non_blocking=True)
        packed_ids = joined_ids[src_idx].unsqueeze(0)
        packed_pos = torch.cat(pos_parts).unsqueeze(0).to(device, non_blocking=True)
        hidden_index = torch.cat(hidden_parts).to(device, non_blocking=True)
        comp_targets = torch.cat(target_parts)
        return PackedOfflineBatch(
            packed_ids,
            packed_pos,
            {TREE_ATTENTION_KEY: _move_plan_to_device(plan, device)},
            hidden_index,
            comp_targets,
            ordered_widths,
            row_order,
            True,
        )

    # Flat padding-free varlen packing: always supply explicit cu_seq_lens (even for B=1) to skip per-layer syncs.
    joined_ids = torch.cat((prompt_input_ids, completion_input_ids), dim=1).reshape(-1)
    row_stride = p_width + c_width
    lengths = [plen + w for (_, plen), w in zip(prompt_spans, widths, strict=True)]
    src_parts = [
        torch.arange(i * row_stride + p_start, i * row_stride + p_width + w)
        for i, ((p_start, _), w) in enumerate(zip(prompt_spans, widths, strict=True))
    ]
    positions = torch.cat([torch.arange(length) for length in lengths]).unsqueeze(0)
    ends = np.cumsum(lengths).tolist()
    hidden_index = torch.cat([torch.arange(end - 1 - w, end - 1) for end, w in zip(ends, widths, strict=True)])
    markers = segment_markers_for(model_config)
    varlen_markers = SegmentMarkers(seq_idx=markers.seq_idx, cu_seq_lens=True)
    host_kwargs = segment_marker_kwargs(positions, varlen_markers)
    moved = {
        id(val): val.to(device, non_blocking=True) for val in host_kwargs.values() if isinstance(val, torch.Tensor)
    }
    attn_kwargs = {k: moved.get(id(v), v) for k, v in host_kwargs.items()}
    packed_ids = joined_ids[torch.cat(src_parts).to(device, non_blocking=True)].unsqueeze(0)
    comp_targets = torch.cat([completion_input_ids[i, :w] for i, w in enumerate(widths)])
    return PackedOfflineBatch(
        packed_ids,
        positions.to(device, non_blocking=True),
        attn_kwargs,
        hidden_index.to(device, non_blocking=True),
        comp_targets,
        widths,
        list(range(len(widths))),
        False,
    )


def scatter_packed_logps(
    flat_logps: torch.Tensor,
    widths: list[int],
    row_order: list[int],
    completion_width: int,
) -> torch.Tensor:
    """Restore packed per-token log-probs into ``[B, completion_width]`` in exact original batch row order."""
    parts = flat_logps.split(widths)
    ordered = [None] * len(widths)
    for part, orig_row in zip(parts, row_order, strict=True):
        ordered[orig_row] = F.pad(part, (0, completion_width - part.size(0)))
    return torch.stack(ordered)


def score_packed_completion_logps(
    head,
    comp_hidden: torch.Tensor,
    comp_targets: torch.Tensor,
    *,
    temperature: float,
    use_chunked: bool,
) -> torch.Tensor:
    """Score real completion tokens via direct fused selective log-softmax when it fits, else chunked head sweep."""
    head_inputs = head.head_inputs(comp_hidden)
    logits_bytes = comp_hidden.size(0) * head.width * 4
    if not use_chunked and logits_bytes <= MAX_DIRECT_LOGITS_BYTES:
        logits = head.project(*head_inputs)
        return selective_log_softmax(logits, comp_targets, temperature=temperature)
    logps, _ = head.logprobs(head_inputs, comp_targets, temperature, compute_entropy=False)
    return logps
