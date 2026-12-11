"""EP layers for Inkling 2 (Thinking Machines): sigmoid-routed fused experts, softcapped SwiGLU, no shared expert;
and Inkling-2-Mini, whose MoE block is a copy of Inkling 2's."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.fused_glu import resolve_softcapped_glu_mul
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP

_DEFAULT_GATE_SOFTCAP = 4.0
_DEFAULT_UP_SOFTCAP = 25.0


def _numeric_cap(value) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    for attr in ("cap", "softcap", "max_val", "limit", "value"):
        candidate = getattr(value, attr, None)
        if isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
            return float(candidate)
    return None


def _extract_softcaps(act_fn: nn.Module, original_layer: nn.Module) -> tuple[float, float]:
    config = getattr(original_layer, "config", None)
    gate_cap = _DEFAULT_GATE_SOFTCAP
    for source in (act_fn, config):
        for attr in ("gate_softcap", "mlp_gate_softcap", "gate_cap"):
            if (cap := _numeric_cap(getattr(source, attr, None))) is not None:
                gate_cap = cap
                break
        else:
            continue
        break
    up_cap = _DEFAULT_UP_SOFTCAP
    for source in (act_fn, config):
        for attr in ("up_softcap", "mlp_up_softcap", "up_cap"):
            if (cap := _numeric_cap(getattr(source, attr, None))) is not None:
                up_cap = cap
                break
        else:
            continue
        break
    return gate_cap, up_cap


class EPInkling2MoELayer(EPFrozenBankMixin, EPGroupLimitedMoELayerBase):
    """``Inkling2TopKRouter`` selects top-k on ``sigmoid(logits)`` plus ``e_score_correction_bias``, renormalizes the
    unbiased scores and scales them by ``route_scale``: the group-limited template at one group. The expert activation
    takes gate and up together, so it is latched as the combine. Experts are bf16 parameters, or, under
    ``frozen_quantized_experts``, frozen banks in the release's NVFP4/MXFP8 layout."""

    HF_MODULE_NAMES = ("Inkling2SparseMoeBlock",)
    FAMILY = INKLING2
    _SHARED_EXPERT_REQUIRED = False
    # The router has no group limiting and always renormalizes; ``routed_scaling_factor`` stays required.
    _OPTIONAL_ROUTING_KNOBS = ("n_group", "num_group", "topk_group", "norm_topk_prob")

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32, as the upstream router; the weight is upcast too, since a loader may have cast it to the run
        dtype."""
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(self._router_input(flat).float(), self.gate.weight.float())

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """``Inkling2SoftcappedSwiGLU(gate, up)`` is the whole combine. Latches the fused Triton softcapped SwiGLU when
        its behavioral probe matches ``experts.act_fn``, falling back to ``experts.act_fn.forward`` otherwise."""
        self.act_fn = experts.act_fn
        gate_cap, up_cap = _extract_softcaps(experts.act_fn, original_layer)
        fused = resolve_softcapped_glu_mul(experts.act_fn, gate_cap, up_cap)
        self._fused_glu_mul = fused if fused is not None else experts.act_fn.forward


class EPInkling2LoopMoELayer(EPInkling2MoELayer):
    """Inkling-2-Mini's ``Inkling2LoopSparseMoeBlock``, a copy of Inkling 2's block. A looped layer's block runs once
    per pass, each call its own dispatch and combine, and under gradient checkpointing its own frame, which the
    recompute replays."""

    HF_MODULE_NAMES = ("Inkling2LoopSparseMoeBlock",)
    FAMILY = INKLING2_LOOP
