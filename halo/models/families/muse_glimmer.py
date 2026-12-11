"""Muse Glimmer patched forwards: native fused RMSNorm, fused centered ``1 + w`` RMSNorm, and fused SwiGLU MLP."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from liger_kernel.ops.rms_norm import LigerRMSNormFunction
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.fused_glu import resolve_fused_glu_mul
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

_GLU_MUL_ATTR = "_halo_muse_glu_mul"


def _norm_eps(module) -> float:
    eps = getattr(module, "variance_epsilon", None)
    if eps is None:
        eps = getattr(module, "eps", 1e-6)
    return float(eps)


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Native fused ``F.rms_norm`` in Gemma casting mode (weightless QK norm or fp32 weight multiply)."""
    weight = self.weight if getattr(self, "with_scale", True) else None
    shape, eps = (hidden_states.shape[-1],), _norm_eps(self)
    if weight is not None and weight.dtype != hidden_states.dtype:
        return F.rms_norm(hidden_states.float(), shape, weight.float(), eps).type_as(hidden_states)
    return F.rms_norm(hidden_states, shape, weight, eps)


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Fused ``1 + w`` Gemma-mode centered RMSNorm avoiding full-tensor fp32 activation copies on CUDA."""
    eps = _norm_eps(self)
    if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16, torch.float32) and self.weight.dtype == x.dtype:
        return LigerRMSNormFunction.apply(x, self.weight, eps, 1.0, "gemma", False)
    shape = (x.shape[-1],)
    return F.rms_norm(x.float(), shape, 1.0 + self.weight.float(), eps).type_as(x)


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Fused Triton SwiGLU activation-and-multiply preserving LoRA wrappers on gate/up/down projections."""
    glu_mul = getattr(self, _GLU_MUL_ATTR, None)
    if glu_mul is None:
        glu_mul = resolve_fused_glu_mul(self.act_fn)
        setattr(self, _GLU_MUL_ATTR, glu_mul)
    return self.down_proj(glu_mul(self.gate_proj(x), self.up_proj(x)))


def apply_muse_glimmer_patches() -> None:
    """Patch Muse Glimmer's RMSNorm, centered sandwich RMSNorm, and SwiGLU MLP forwards idempotently."""
    rms = modeling_muse_glimmer.MuseGlimmerRMSNorm
    if rms.forward is not _rms_norm_forward:
        verify_upstream_parameters(rms.forward, ("self", "hidden_states"), "_rms_norm_forward")
        patch_layer_forward(rms, _rms_norm_forward)

    centered = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    if centered.forward is not _centered_rms_norm_forward:
        verify_upstream_parameters(centered.forward, ("self", "x"), "_centered_rms_norm_forward")
        patch_layer_forward(centered, _centered_rms_norm_forward)

    mlp = modeling_muse_glimmer.MuseGlimmerTextMLP
    if mlp.forward is not _mlp_forward:
        verify_upstream_parameters(mlp.forward, ("self", "x"), "_mlp_forward")
        patch_layer_forward(mlp, _mlp_forward)
