"""Fused scaled-softcapped LM head + cross-entropy and VRAM-adaptive checkpointing for Muse Glimmer."""

from __future__ import annotations

import functools
import logging
from collections.abc import Iterator
from contextlib import contextmanager

import torch
import torch.nn as nn
import transformers.models.muse_glimmer.modeling_muse_glimmer as muse_glimmer_modeling
from liger_kernel.transformers.model.output_classes import LigerCausalLMOutputWithPast
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger.cross_entropy import fused_head_ce_sum
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.head_transform import HeadTransform, resolve_head_transform_spec
from halo.models.introspection.config_access import text_config
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names

logger = logging.getLogger(__name__)

_FUSED_HEAD_MARKER = "_halo_muse_glimmer_fused_head"
_MIN_FUSED_HEAD_TOKENS = 1024
_ADAPTIVE_GC_VRAM_FRACTION = 0.78
_ADAPTIVE_GC_RESERVE_BYTES = 12 * (1 << 30)
_ADAPTIVE_GC_MAX_TOKENS = 32768
_LAYER_ACTIVATION_SAFETY = 1.45


def estimate_muse_layer_bytes(config, num_tokens: int, elem_bytes: int = 2) -> int:
    """Conservative upper bound on saved activation bytes per uncheckpointed Muse Glimmer decoder layer."""
    cfg = text_config(config)
    hidden = int(getattr(cfg, "hidden_size", 5120))
    intermediate = int(getattr(cfg, "intermediate_size", 16384))
    heads = int(getattr(cfg, "num_attention_heads", 32))
    kv_heads = int(getattr(cfg, "num_key_value_heads", 2))
    head_dim = int(getattr(cfg, "head_dim", 128))
    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
    # Sandwich norms + attention QKV/gate/O + SwiGLU MLP gate/up/down + LoRA intermediates.
    elems_per_token = 14 * hidden + 4 * intermediate + 5 * q_dim + 4 * kv_dim
    return int(num_tokens * elems_per_token * elem_bytes * _LAYER_ACTIVATION_SAFETY)


def select_muse_checkpoint_mask(
    *,
    num_layers: int,
    layer_bytes: int,
    total_device_bytes: int,
    allocated_bytes: int,
    budget_fraction: float = _ADAPTIVE_GC_VRAM_FRACTION,
    reserve_bytes: int = _ADAPTIVE_GC_RESERVE_BYTES,
) -> list[bool]:
    """Per-layer checkpoint mask (True = keep checkpointed) maximizing uncheckpointed layers within VRAM budget."""
    if num_layers <= 0 or layer_bytes <= 0:
        return [True] * num_layers
    # Trade at most half the fixed reserve for recompute savings when the
    # live weights, optimizer state and activations occupy less than half the device.
    slack = max(0, total_device_bytes // 2 - allocated_bytes)
    budget = (
        int(total_device_bytes * budget_fraction) - allocated_bytes - reserve_bytes + min(reserve_bytes // 2, slack)
    )
    if budget <= 0:
        return [True] * num_layers
    uncheckpointed = min(num_layers, budget // layer_bytes)
    keep = max(0, num_layers - uncheckpointed)
    return [idx < keep for idx in range(num_layers)]


@contextmanager
def _adaptive_muse_checkpointing(model: nn.Module, num_tokens: int) -> Iterator[None]:
    """Relax per-layer gradient checkpointing on Muse Glimmer when free VRAM safely fits activations."""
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
    mask = select_muse_checkpoint_mask(
        num_layers=len(layers),
        layer_bytes=estimate_muse_layer_bytes(model.config, num_tokens),
        total_device_bytes=total_bytes,
        allocated_bytes=allocated_bytes,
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


def compute_muse_fused_head_ce(
    lm_head: nn.Linear,
    transform: HeadTransform,
    hidden_states: torch.Tensor,
    labels: torch.Tensor | None,
    *,
    shift_labels: torch.Tensor | None = None,
    num_items_in_batch: torch.Tensor | int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shifted scaled-and-softcapped cross-entropy loss and token accuracy via chunked fused linear-CE."""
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
    ce_sum, preds = fused_head_ce_sum(
        lm_head, transform, shift_hidden, targets, frozen_head=frozen_head, widen_frozen_tiles=True
    )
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
    head = getattr(model, "lm_head", None)
    if type(head) is not nn.Linear or head.bias is not None:
        return False
    return bool(head.weight.is_cuda)


def _make_muse_fused_head_forward(upstream):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        shift_labels = kwargs.get("shift_labels")
        if (
            kwargs.get("use_token_scaling")
            or kwargs.get("skip_logits") is False
            or not _can_use_fused_head(self, labels, shift_labels, logits_to_keep)
        ):
            return upstream(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )
        num_items = kwargs.pop("num_items_in_batch", None)
        slabels = kwargs.pop("shift_labels", None)
        for key in ("skip_logits", "return_token_accuracy", "use_token_scaling"):
            kwargs.pop(key, None)
        cache_name = resolve_cache_name(self.model.forward)
        n_tok = int(labels.numel()) if labels is not None else int(slabels.numel())
        with _adaptive_muse_checkpointing(self, n_tok):
            outputs = self.model(
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                mm_encoder_outputs=mm_encoder_outputs,
                **{cache_name: cache},
                **kwargs,
            )
        transform = resolve_head_transform_spec(type(self)).transform(self.config)
        loss, token_acc = compute_muse_fused_head_ce(
            self.lm_head,
            transform,
            outputs.last_hidden_state,
            labels,
            shift_labels=slabels,
            num_items_in_batch=num_items,
        )
        return LigerCausalLMOutputWithPast(
            loss=loss,
            token_accuracy=token_acc,
            logits=None,
            cache=getattr(outputs, cache_name, None),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    return forward


def apply_muse_glimmer_fused_head_patches() -> None:
    """Install the chunked scaled-softcapped fused LM head on MuseGlimmerForConditionalGeneration."""
    cls = getattr(muse_glimmer_modeling, "MuseGlimmerForConditionalGeneration", None)
    if cls is None or getattr(cls, _FUSED_HEAD_MARKER, False):
        return
    patch_layer_forward(cls, _make_muse_fused_head_forward(cls.forward))
    setattr(cls, _FUSED_HEAD_MARKER, True)
