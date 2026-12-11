"""Fused softcapped LM head + cross-entropy and VRAM-adaptive loop-aware checkpointing for Inkling 2 models."""

from __future__ import annotations

import functools
import logging
from collections.abc import Iterator
from contextlib import contextmanager

import torch
import torch.nn as nn
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lowp.frozen_bank_cache import get_frozen_bank_cache
from halo.model_loading.liger.cross_entropy import fused_head_ce_sum
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.head_transform import HeadTransform, resolve_head_transform_spec
from halo.models.introspection.config_access import text_config
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names

logger = logging.getLogger(__name__)

_FUSED_HEAD_MARKER = "_halo_inkling2_fused_head"
_MIN_FUSED_HEAD_TOKENS = 1024
# Calibrated from H200 measurements (~260-295 KB/token/pass); leave ample allocator headroom at 8k and keep
# full checkpointing above 8k so 8k max (16k tokens) and 32k stay well below base peak VRAM.
_ADAPTIVE_GC_VRAM_FRACTION = 0.72
_ADAPTIVE_GC_RESERVE_BYTES = 14 * (1 << 30)
_ADAPTIVE_GC_MAX_TOKENS = 8192
_PASS_ACTIVATION_SAFETY = 2.60


def estimate_inkling2_pass_bytes(config, num_tokens: int, elem_bytes: int = 2) -> int:
    """Conservative upper bound on saved activation bytes for one uncheckpointed Inkling 2 layer pass."""
    cfg = text_config(config)
    hidden = int(getattr(cfg, "hidden_size", 1152))
    moe_inter = int(getattr(cfg, "moe_intermediate_size", hidden))
    top_k = int(getattr(cfg, "num_experts_per_tok", 8))
    heads = int(getattr(cfg, "num_attention_heads", 16))
    head_dim = int(getattr(cfg, "head_dim", hidden // max(heads, 1)))
    elems_per_token = 20 * hidden + 4 * top_k * moe_inter + 6 * heads * head_dim
    return int(num_tokens * elems_per_token * elem_bytes * _PASS_ACTIVATION_SAFETY)


def select_inkling2_checkpoint_mask(
    *,
    layer_passes: list[int],
    pass_bytes: int,
    total_device_bytes: int,
    effective_allocated_bytes: int,
    budget_fraction: float = _ADAPTIVE_GC_VRAM_FRACTION,
    reserve_bytes: int = _ADAPTIVE_GC_RESERVE_BYTES,
) -> list[bool]:
    """Per-layer checkpoint mask (True = keep checkpointed) maximizing uncheckpointed passes within VRAM budget."""
    n = len(layer_passes)
    if n == 0 or pass_bytes <= 0:
        return [True] * n
    budget = int(total_device_bytes * budget_fraction) - int(effective_allocated_bytes) - int(reserve_bytes)
    if budget <= 0:
        return [True] * n
    mask = [True] * n
    used = 0
    # Uncheckpoint later layers first (closest to loss; fewer live residuals kept across backward), preferring
    # layers whose pass count fits inside remaining budget.
    for idx in range(n - 1, -1, -1):
        cost = max(1, int(layer_passes[idx])) * pass_bytes
        if used + cost <= budget:
            mask[idx] = False
            used += cost
    return mask


def _layer_pass_counts(config, num_layers: int) -> list[int]:
    cfg = text_config(config)
    start = getattr(cfg, "loop_layer_index_start", None)
    end = getattr(cfg, "loop_layer_index_end", None)
    passes = int(getattr(cfg, "loop_num_passes", 1) or 1)
    if start is None or end is None or passes <= 1:
        return [1] * num_layers
    return [passes if int(start) <= idx < int(end) else 1 for idx in range(num_layers)]


def _expected_tier1_footprint_bytes(model: nn.Module) -> int:
    """Estimated steady-state BF16 size of frozen quantized expert banks so step 1 reserves Tier-1 headroom."""
    total = 0
    for module in model.modules():
        for attr in ("gate_up_bank", "down_bank"):
            bank = getattr(module, attr, None)
            if bank is None:
                continue
            num_experts = getattr(bank, "num_experts", 0)
            out_f = getattr(bank, "out_features", 0)
            in_f = getattr(bank, "in_features", 0)
            total += int(num_experts) * int(out_f) * int(in_f) * 2
    return total


@contextmanager
def _adaptive_inkling2_checkpointing(model: nn.Module, num_tokens: int) -> Iterator[None]:
    """Temporarily relax per-layer gradient checkpointing on Inkling 2 / Inkling-2-Mini when free VRAM allows."""
    if not (model.training and torch.is_grad_enabled() and torch.cuda.is_available()):
        yield
        return
    if num_tokens <= 0 or num_tokens > _ADAPTIVE_GC_MAX_TOKENS:
        yield
        return
    backbone = backbone_with_layers(model)
    if backbone is None:
        yield
        return
    raw_layers = decoder_layers(backbone)
    if not raw_layers:
        yield
        return
    layers = [layer for layer in raw_layers if isinstance(layer, GradientCheckpointingLayer)]
    if not layers or not all(layer.gradient_checkpointing for layer in layers):
        yield
        return
    device = next((p.device for p in layers[0].parameters()), None)
    if device is None or device.type != "cuda":
        yield
        return

    total_bytes = int(torch.cuda.get_device_properties(device).total_memory)
    allocated_bytes = int(torch.cuda.memory_allocated(device))
    # Reserve steady-state Tier-1 bank footprint on step 1 before the bank cache warms up.
    cache = get_frozen_bank_cache()
    tier1_target = getattr(model, "_halo_expected_tier1_bytes", None)
    if tier1_target is None:
        tier1_target = _expected_tier1_footprint_bytes(model)
        model._halo_expected_tier1_bytes = tier1_target
    tier1_headroom = max(0, int(tier1_target) - int(cache.stats.tier1_live_bytes))
    effective_allocated = allocated_bytes + tier1_headroom

    mask = select_inkling2_checkpoint_mask(
        layer_passes=_layer_pass_counts(model.config, len(layers)),
        pass_bytes=estimate_inkling2_pass_bytes(model.config, num_tokens),
        total_device_bytes=total_bytes,
        effective_allocated_bytes=effective_allocated,
    )
    if all(mask):
        yield
        return
    saved = [layer.gradient_checkpointing for layer in layers]
    try:
        for layer, keep in zip(layers, mask, strict=True):
            layer.gradient_checkpointing = keep
        yield
    finally:
        for layer, flag in zip(layers, saved, strict=True):
            layer.gradient_checkpointing = flag


def compute_fused_softcap_ce(
    lm_head: nn.Linear,
    transform: HeadTransform,
    hidden_states: torch.Tensor,
    labels: torch.Tensor | None,
    *,
    shift_labels: torch.Tensor | None = None,
    num_items_in_batch: torch.Tensor | int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shifted softcapped cross-entropy loss and token accuracy via Liger's chunked linear-CE kernel."""
    if shift_labels is not None:
        shift_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        targets = shift_labels.reshape(-1)
    else:
        shift_hidden = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
        targets = labels[:, 1:].reshape(-1)

    shift_hidden = shift_hidden.to(lm_head.weight.dtype).contiguous()
    targets = targets.to(device=shift_hidden.device, dtype=torch.long).contiguous()
    if targets.numel() == 0:
        return shift_hidden.sum() * 0.0, torch.zeros((), device=shift_hidden.device, dtype=torch.float32)

    valid = targets != LABEL_IGNORE_INDEX
    valid_count = valid.sum().clamp(min=1)
    frozen_head = not bool(lm_head.weight.requires_grad)
    ce_sum, preds = fused_head_ce_sum(lm_head, transform, shift_hidden, targets, frozen_head=frozen_head)
    if num_items_in_batch is not None:
        denom = num_items_in_batch.to(ce_sum.device) if torch.is_tensor(num_items_in_batch) else num_items_in_batch
        loss = ce_sum / denom
    else:
        loss = ce_sum / valid_count.to(ce_sum.dtype)
    token_acc = ((preds == targets) & valid).sum().float() / valid_count.float()
    return loss, token_acc


def _can_use_fused_head(
    model: nn.Module,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    logits_to_keep: int | torch.Tensor,
    kwargs: dict,
) -> bool:
    if not (model.training and torch.is_grad_enabled()):
        return False
    if labels is None and shift_labels is None:
        return False
    n_tok = int(labels.numel()) if labels is not None else int(shift_labels.numel())
    if n_tok < _MIN_FUSED_HEAD_TOKENS:
        return False
    if not (isinstance(logits_to_keep, int) and logits_to_keep == 0):
        return False
    if kwargs.get("output_router_logits", False):
        return False
    head = getattr(model, "lm_head", None)
    if type(head) is not nn.Linear or head.bias is not None:
        return False
    return bool(head.weight.is_cuda)


def _make_fused_head_forward(upstream):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs,
    ):
        shift_labels = kwargs.get("shift_labels")
        if not _can_use_fused_head(self, labels, shift_labels, logits_to_keep, kwargs):
            return upstream(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )
        num_items = kwargs.pop("num_items_in_batch", None)
        slabels = kwargs.pop("shift_labels", None)
        for key in ("skip_logits", "return_token_accuracy", "use_token_scaling"):
            kwargs.pop(key, None)
        cache_name = resolve_cache_name(self.model.forward)
        n_tok = int(labels.numel()) if labels is not None else int(slabels.numel())
        with _adaptive_inkling2_checkpointing(self, n_tok):
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **{cache_name: cache},
                **kwargs,
            )
        transform = resolve_head_transform_spec(type(self)).transform(self.config)
        loss, token_acc = compute_fused_softcap_ce(
            self.lm_head,
            transform,
            outputs.last_hidden_state,
            labels,
            shift_labels=slabels,
            num_items_in_batch=num_items,
        )
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_acc,
            logits=None,
            cache=getattr(outputs, cache_name, None),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=getattr(outputs, "router_logits", None),
        )

    return forward


def apply_inkling2_fused_head_patches() -> None:
    """Install the chunked softcapped fused LM head on Inkling 2 and Inkling-2-Mini causal/VLM classes."""
    classes = (
        getattr(inkling2_modeling, "Inkling2ForCausalLM", None),
        getattr(inkling2_modeling, "Inkling2ForConditionalGeneration", None),
        getattr(inkling2_loop_modeling, "Inkling2LoopForCausalLM", None),
        getattr(inkling2_loop_modeling, "Inkling2LoopForConditionalGeneration", None),
    )
    for cls in classes:
        if cls is None or getattr(cls, _FUSED_HEAD_MARKER, False):
            continue
        patch_layer_forward(cls, _make_fused_head_forward(cls.forward))
        setattr(cls, _FUSED_HEAD_MARKER, True)
