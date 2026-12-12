"""Memory and numerical checks for the frozen causal head's wider row tiles."""

import inspect
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
import triton
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

from halo.model_loading.liger import cross_entropy as ce
from halo.models.head_transform import HeadTransform


def _rows(tokens, width, vocab, multiplier):
    factor = triton.cdiv(vocab, multiplier * width)
    return min(tokens, triton.next_power_of_2(triton.cdiv(tokens, factor)))


@pytest.mark.parametrize("width,vocab", [(6656, 202048), (2304, 200058), (1152, 200058), (64, 64)])
def test_tile_budget(width, vocab):
    for tokens in (1, 511, 1023, 2047, 4093, 8192, 16383, 20475, 32767, 65536):
        for budget in (-1, 0, 8 << 20, 512 << 20):
            multiplier = ce.frozen_head_chunk_multiplier(tokens, width, vocab, 2 * vocab, budget)
            default = _rows(tokens, width, vocab, 1)
            widened = _rows(tokens, width, vocab, multiplier)
            assert default <= widened <= max(default, budget // (2 * vocab))
            if tokens == 1023 and budget == 512 << 20:
                assert widened == tokens


class _DeviceProbe(torch.Tensor):
    @property
    def is_cuda(self):
        return True


@pytest.mark.parametrize(
    "trainable,bias,reserve", [(False, False, 10), (True, False, 10), (False, True, 10), (False, False, 1)]
)
def test_widen_only_frozen_unbiased_heads_with_room(trainable, bias, reserve):
    head = torch.nn.Linear(16, 512, bias=bias).requires_grad_(trainable)
    hidden = torch.randn(128, 16).as_subclass(_DeviceProbe)
    with (
        patch.object(ce, "liger_fused_linear_cross_entropy") as kernel,
        patch.object(torch.cuda, "get_device_properties") as props,
        patch.object(torch.cuda, "memory_allocated", return_value=0),
    ):
        props.return_value.total_memory = reserve << 30
        ce.fused_head_ce_sum(
            head,
            HeadTransform(softcap=4.0),
            hidden,
            torch.arange(128),
            frozen_head=not trainable,
            widen_frozen_tiles=True,
        )
    args, kwargs = kernel.call_args
    inspect.signature(liger_fused_linear_cross_entropy).bind(*args, **kwargs)
    assert kwargs.get("chunk_mem_const", 1) == (32 if not trainable and not bias and reserve == 10 else 1)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("scale", [None, 0.196])
def test_frozen_projection_and_hidden_gradient_match_across_tile_boundaries(dtype, scale):
    gen = torch.Generator().manual_seed(17)
    n, h, v = 255, 64, 2048
    x = torch.randn(n, h, dtype=dtype, generator=gen)
    weight = torch.randn(v, h, dtype=dtype, generator=gen) * 0.1
    labels = torch.randint(0, v, (n,), generator=gen)
    labels[::3] = -100

    def score(multiplier):
        hidden = x.clone().requires_grad_()
        rows = _rows(n, h, v, multiplier)
        inputs = hidden if scale is None else hidden * scale
        logits = torch.cat([F.linear(part, weight) for part in inputs.split(rows)]).float()
        logits = 20 * torch.tanh(logits / 20)
        loss = F.cross_entropy(logits, labels, reduction="sum")
        loss.backward()
        return logits.detach(), loss.detach(), hidden.grad

    multiplier = ce.frozen_head_chunk_multiplier(n, h, v, v * x.element_size(), 512 << 20)
    assert multiplier > 1
    for old, new in zip(score(1), score(multiplier), strict=True):
        torch.testing.assert_close(old, new, atol=0, rtol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
