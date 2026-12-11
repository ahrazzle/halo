"""Per-step memory-budgeted activation checkpointing for variable-length training batches.

Checkpoints only the earliest decoder layers needed to keep peak device memory within a safe budget, avoiding
unnecessary recomputation when the step's active tokens fit comfortably in free VRAM."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.attention.layout import resolve_head_dim, resolve_num_key_value_heads
from halo.models.introspection.config_access import text_config
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

# Conservative target ceiling of device memory to leave ample headroom for cuBLAS workspaces and allocator splits.
ADAPTIVE_VRAM_FRACTION = 0.78
# Safety multiplier on analytical per-layer activation bytes (covers autograd metadata and transient intermediates).
_ACTIVATION_SAFETY_FACTOR = 1.6
# Minimum workspace reserve kept free on top of projected logits/head memory.
_MIN_WORKSPACE_RESERVE_BYTES = 2 * (1 << 30)


def _estimate_layer_activation_bytes(config, num_tokens: int, elem_bytes: int = 2) -> int:
    """Conservative upper bound on saved activation bytes per uncheckpointed decoder layer for ``num_tokens``."""
    cfg = text_config(config)
    hidden = int(getattr(cfg, "hidden_size", 4096))
    intermediate = int(getattr(cfg, "intermediate_size", hidden * 4))
    heads = int(getattr(cfg, "num_attention_heads", 32))
    kv_heads = int(resolve_num_key_value_heads(cfg) or heads)
    head_dim = int(resolve_head_dim(cfg) or (hidden // max(heads, 1)))
    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
    # Attention inputs/norms/QKV/O + MLP gate/up/silu/down + residual states.
    elems_per_token = 12 * hidden + 4 * intermediate + 4 * q_dim + 4 * kv_dim
    return int(num_tokens * elems_per_token * elem_bytes * _ACTIVATION_SAFETY_FACTOR)


def select_checkpointed_layer_count(
    *,
    num_layers: int,
    layer_bytes: int,
    total_device_bytes: int,
    allocated_bytes: int,
    head_reserve_bytes: int = 0,
    budget_fraction: float = ADAPTIVE_VRAM_FRACTION,
) -> int:
    """Minimum number of decoder layers to checkpoint so uncheckpointed layers fit inside the safe memory budget."""
    if num_layers <= 0:
        return 0
    if layer_bytes <= 0:
        return 0
    reserve = max(_MIN_WORKSPACE_RESERVE_BYTES, int(head_reserve_bytes))
    budget = int(total_device_bytes * budget_fraction) - int(allocated_bytes) - reserve
    if budget <= 0:
        return num_layers
    uncheckpointed = min(num_layers, budget // layer_bytes)
    return max(0, num_layers - uncheckpointed)


def _plannable_checkpoint_layers(model) -> list[GradientCheckpointingLayer]:
    base = base_transformers_model(model)
    backbone = backbone_with_layers(base)
    if backbone is None:
        return []
    layers = [layer for layer in decoder_layers(backbone) if isinstance(layer, GradientCheckpointingLayer)]
    if not layers or not all(layer.gradient_checkpointing for layer in layers):
        return []
    return layers


@contextmanager
def adaptive_gradient_checkpointing(
    model,
    *,
    num_tokens: int,
    head_reserve_bytes: int = 0,
    enabled: bool = True,
) -> Iterator[int]:
    """Relax per-layer gradient checkpointing for the active forward when ``num_tokens`` fits safely in free VRAM.

    Yields the number of layers kept checkpointed (``0`` when full activations fit safely) and restores every layer's
    flag on exit so later steps and callers see the original model state."""
    if not enabled or not model.training or not torch.is_grad_enabled() or not torch.cuda.is_available():
        yield -1
        return
    layers = _plannable_checkpoint_layers(model)
    if not layers:
        yield -1
        return
    base = base_transformers_model(model)
    device = next((p.device for p in layers[0].parameters()), None)
    if device is None or device.type != "cuda":
        yield -1
        return
    total_bytes = torch.cuda.get_device_properties(device).total_memory
    allocated_bytes = torch.cuda.memory_allocated(device)
    layer_bytes = _estimate_layer_activation_bytes(base.config, num_tokens)
    keep_checkpointed = select_checkpointed_layer_count(
        num_layers=len(layers),
        layer_bytes=layer_bytes,
        total_device_bytes=total_bytes,
        allocated_bytes=allocated_bytes,
        head_reserve_bytes=head_reserve_bytes,
    )
    if keep_checkpointed >= len(layers):
        yield len(layers)
        return
    saved = [layer.gradient_checkpointing for layer in layers]
    try:
        for idx, layer in enumerate(layers):
            layer.gradient_checkpointing = idx < keep_checkpointed
        yield keep_checkpointed
    finally:
        for layer, flag in zip(layers, saved, strict=True):
            layer.gradient_checkpointing = flag
