"""Padding-free varlen and depth-1 shared-prefix tree packing for offline GRPO log-probability scoring."""

from __future__ import annotations

from collections import OrderedDict
from itertools import accumulate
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
from halo.models.moe.family_specs import attention_reads_row_positions
from halo.models.segment_markers import (
    document_ids,
    find_unmarked_sequence_mixer,
    packing_isolation_is_measured,
    segment_markers_for,
)

# Minimum shared prompt length (tokens) to switch a micro-batch to depth-1 star-tree packing.
MIN_TREE_PREFIX_TOKENS = 32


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

    def predictors(self, hidden: torch.Tensor) -> torch.Tensor:
        """One completion uses contiguous hidden states. A shared tree can repeat the root predictor."""
        if len(self.widths) == 1:
            return hidden[0, -1 - self.widths[0] : -1]
        return hidden[0, self.hidden_index]


def supports_offline_varlen_packing(model) -> bool:
    """Whether ``model`` can safely run padding-free varlen offline GRPO batches on its active attention backend."""
    base = base_transformers_model(model)
    config = getattr(base, "config", None)
    if config is None:
        return False
    attn_impl = effective_attn_implementation(config)
    if not is_flash_attn_implementation(attn_impl):
        return False
    if not packing_isolation_is_measured(config) or attention_reads_row_positions(config):
        return False
    # A convolution or recurrence may not have its segment-aware kernels installed.
    if segment_markers_for(config).seq_idx:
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
    prompt_spans, widths = _extract_prompt_and_completion_spans(prompt_attention_mask, completion_attention_mask)
    grouped = _can_group_shared_prompts(prompt_input_ids, prompt_spans) if tree_full_form is not None else None

    if grouped is not None:
        starts_l: list[int] = []
        lengths_l: list[int] = []
        parents_l: list[int] = []
        pos_parts: list[torch.Tensor] = []
        id_parts: list[torch.Tensor] = []
        hidden_parts: list[torch.Tensor] = []
        target_parts: list[torch.Tensor] = []
        row_order: list[int] = []
        ordered_widths: list[int] = []
        cursor = 0
        for row_indices in grouped.values():
            first = row_indices[0]
            p_start, p_len = prompt_spans[first]
            root_node = len(starts_l)
            root_end = cursor + p_len
            starts_l.append(cursor)
            lengths_l.append(p_len)
            parents_l.append(-1)
            id_parts.append(prompt_input_ids[first, p_start:])
            pos_parts.append(torch.arange(p_len))
            cursor = root_end
            for r_idx in row_indices:
                w = widths[r_idx]
                c_start = cursor
                starts_l.append(c_start)
                lengths_l.append(w)
                parents_l.append(root_node)
                tokens = completion_input_ids[r_idx, :w]
                id_parts.append(tokens)
                pos_parts.append(torch.arange(p_len, p_len + w))
                predictors = torch.arange(c_start - 1, c_start + w - 1)
                predictors[0] = root_end - 1
                hidden_parts.append(predictors)
                target_parts.append(tokens)
                row_order.append(r_idx)
                ordered_widths.append(w)
                cursor += w
        table = NodeTable(
            np.asarray(starts_l, dtype=np.int64),
            np.asarray(lengths_l, dtype=np.int64),
            np.asarray(parents_l, dtype=np.int64),
        )
        plan = build_tree_attention_plan(table, full_form=tree_full_form, **resolve_tree_plan_options(model_config))
        packed_ids = torch.cat(id_parts).unsqueeze(0)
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
    lengths = [plen + w for (_, plen), w in zip(prompt_spans, widths, strict=True)]
    # The prefix sums are already known from the masks. Searching position_ids for zeros would reconstruct
    # them and copying the resulting q and k aliases separately would issue two identical transfers.
    ends = list(accumulate(lengths))
    cu = torch.tensor([0, *ends], dtype=torch.int32).to(device, non_blocking=True)
    attn_kwargs = {
        "cu_seq_lens_q": cu,
        "cu_seq_lens_k": cu,
        "max_length_q": max(lengths),
        "max_length_k": max(lengths),
    }
    if len(widths) == 1:
        p_start, p_len = prompt_spans[0]
        comp_targets = completion_input_ids[0, : widths[0]]
        packed_ids = torch.cat((prompt_input_ids[0, p_start:], comp_targets)).unsqueeze(0)
        positions = torch.arange(lengths[0], device=device).unsqueeze(0)
        hidden_index = positions[0, p_len - 1 : -1]
    else:
        # Concatenate the live slices directly, avoiding the padded temporary and the source-index transfer.
        completions = [completion_input_ids[i, :w] for i, w in enumerate(widths)]
        prompts = [prompt_input_ids[i, start:] for i, (start, _) in enumerate(prompt_spans)]
        packed_ids = torch.cat([part for pair in zip(prompts, completions, strict=True) for part in pair]).unsqueeze(0)
        comp_targets = torch.cat(completions)
        positions = torch.cat([torch.arange(length) for length in lengths]).unsqueeze(0).to(device, non_blocking=True)
        hidden_index = torch.cat([torch.arange(end - 1 - w, end - 1) for end, w in zip(ends, widths, strict=True)]).to(
            device, non_blocking=True
        )
    if segment_markers_for(model_config).seq_idx:
        attn_kwargs["seq_idx"] = document_ids(positions).to(torch.int32)
    return PackedOfflineBatch(
        packed_ids,
        positions,
        attn_kwargs,
        hidden_index,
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
    if row_order == list(range(len(widths))) and all(w == completion_width for w in widths):
        return flat_logps.reshape(len(widths), completion_width)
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
    """Keep the requested scorer and its precision independent of how many real tokens the batch holds."""
    head_inputs = head.head_inputs(comp_hidden)
    if not use_chunked:
        logits = head.project(*head_inputs)
        # As with the padded trainer, TRL's non-fused fallback loops over examples, never over tokens.
        return selective_log_softmax(logits[None], comp_targets[None], temperature=temperature)[0]
    logps, _ = head.logprobs(head_inputs, comp_targets, temperature, compute_entropy=False)
    return logps
