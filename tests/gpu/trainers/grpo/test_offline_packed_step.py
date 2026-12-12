#!/usr/bin/env python
"""One-GPU offline GRPO head, clipping and optimizer parity. No checkpoint download.

torchrun --standalone --nproc_per_node=1 tests/gpu/trainers/grpo/test_offline_packed_step.py
"""

from types import SimpleNamespace

import torch
from transformers import Qwen3Config
from trl.trainer.utils import selective_log_softmax

from halo.models.head_transform import HeadTransform
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.grpo.offline_packed import build_offline_packed_batch, score_packed_completion_logps
from halo.trainers.head_projection import OutputEmbedding
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin
from tests.common.adamw_bf16_reference import PerParameterAdamWBF16
from tests.common.harness import gpu_test_main, record_check


def _check(device, batch):
    generator = torch.Generator(device=device).manual_seed(42)
    prompts = torch.randint(151936, (batch, 64), device=device, generator=generator)
    completions = torch.randint(151936, (batch, 80), device=device, generator=generator)
    rows = torch.arange(batch, device=device)[:, None]
    pmask = torch.arange(64, device=device) >= rows
    cmask = torch.arange(80, device=device) < (80 - rows * 9)
    packed = build_offline_packed_batch(prompts, pmask, completions, cmask, Qwen3Config())
    hidden = torch.randn(1, packed.input_ids.size(1), 128, device=device, dtype=torch.bfloat16, generator=generator)
    linear = torch.nn.Linear(128, 151936, device=device, bias=False, dtype=hidden.dtype)
    head = OutputEmbedding(linear, None, HeadTransform()).projector()
    actual = [torch.nn.Parameter(hidden), linear.weight]
    expected = [torch.nn.Parameter(p.detach().clone()) for p in actual]
    names = ("hidden", "weight")
    fast = AdamWBF16(list(zip(names, actual, strict=True)))
    slow = PerParameterAdamWBF16(list(zip(names, expected, strict=True)))
    trainer = GradientClippingMixin()
    trainer.optimizer = fast
    trainer.accelerator = SimpleNamespace(distributed_type="NO", clip_grad_norm_=torch.nn.utils.clip_grad_norm_)
    trainer._install_deferred_clip()
    for limit in (0.5, 1e6):
        fast.zero_grad()
        slow.zero_grad()
        logps = score_packed_completion_logps(
            head, packed.predictors(actual[0]), packed.completion_targets, temperature=1.0, use_chunked=False
        )
        # The original packed path gathered every predictor and sliced even an uncut weight.
        logits = torch.nn.functional.linear(expected[0][0, packed.hidden_index], expected[1][:])
        reference = selective_log_softmax(logits, packed.completion_targets)
        torch.testing.assert_close(logps, reference, atol=0, rtol=0)
        grad = torch.randn(logps.shape, device=device, dtype=logps.dtype, generator=generator)
        logps.backward(grad)
        reference.backward(grad)
        for p, ref in zip(actual, expected, strict=True):
            torch.testing.assert_close(p.grad, ref.grad, atol=0, rtol=0)
        baseline_norm = torch.nn.utils.clip_grad_norm_(expected, limit)
        norm = trainer.accelerator.clip_grad_norm_(actual, limit)
        torch.testing.assert_close(norm, baseline_norm, atol=0, rtol=0)
        assert fast._grad_scale is not None
        fast.step()
        slow.step()
        for p, ref in zip(actual, expected, strict=True):
            torch.testing.assert_close(p, ref, atol=0, rtol=0)
            torch.testing.assert_close(fast.state[p], slow.state[ref], atol=0, rtol=0)


@gpu_test_main(exact_world_size=1, prefix="offline_packed_step", partial_state=False)
def run(ctx):
    checks = {}
    for batch in (1, 8):
        record_check(
            checks, f"packed_step_{batch}", lambda batch=batch: _check(torch.device("cuda", ctx.local_rank), batch)
        )
    return {"checks": checks}


if __name__ == "__main__":
    run()
