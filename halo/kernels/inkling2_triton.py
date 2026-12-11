"""Fused column-tiled Triton kernels for Inkling-2 block/message attention residuals and message gate combine."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh as _tl_tanh


@triton.jit(do_not_specialize=["n_tokens"])
def _tiled_attnres_fwd_kernel(
    b_ptr,
    p_ptr,
    q_ptr,
    nw_ptr,
    out_ptr,
    n_tokens,
    K_PREV: tl.constexpr,
    K: tl.constexpr,
    Q: tl.constexpr,
    K_PAD: tl.constexpr,
    Q_PAD: tl.constexpr,
    H: tl.constexpr,
    HAS_NW: tl.constexpr,
    eps,
    scale,
    BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    if tok >= n_tokens:
        return
    ki = tl.arange(0, K_PAD)
    qi = tl.arange(0, Q_PAD)
    km = ki < K
    qm = qi < Q
    is_b = ki < K_PREV
    is_p = ki == K_PREV
    sum_sq = tl.zeros((K_PAD,), dtype=tl.float32)
    dot_sq = tl.zeros((K_PAD, Q_PAD), dtype=tl.float32)
    b_base = b_ptr + tok * K_PREV * H
    p_base = p_ptr + tok * H
    for h0 in range(0, H, BLOCK_H):
        h = h0 + tl.arange(0, BLOCK_H)
        hm = h < H
        b_val = tl.load(b_base + ki[:, None] * H + h[None, :], mask=is_b[:, None] & hm[None, :], other=0.0).to(
            tl.float32
        )
        p_row = tl.load(p_base + h, mask=hm, other=0.0).to(tl.float32)
        st = tl.where(is_b[:, None], b_val, tl.where(is_p[:, None], p_row[None, :], 0.0))
        qt = tl.load(q_ptr + qi[:, None] * H + h[None, :], mask=qm[:, None] & hm[None, :], other=0.0).to(tl.float32)
        sum_sq += tl.sum(st * st, axis=1)
        st_n = st
        if HAS_NW:
            st_n = st * tl.load(nw_ptr + h, mask=hm, other=0.0).to(tl.float32)[None, :]
        dot_sq += tl.sum(st_n[:, None, :] * qt[None, :, :], axis=2)
    inv_rms = tl.where(km, tl.rsqrt(sum_sq / H + eps), 0.0)
    logits = tl.where(km[:, None] & qm[None, :], dot_sq * inv_rms[:, None] * scale, -1.0e30)
    probs = tl.where(km[:, None] & qm[None, :], tl.exp(logits - tl.max(logits, axis=0)[None, :]), 0.0)
    denom = tl.sum(probs, axis=0)[None, :]
    w_rms = tl.where(km[:, None] & qm[None, :], probs / tl.where(denom > 0.0, denom, 1.0), 0.0) * inv_rms[:, None]
    out_base = out_ptr + tok * Q * H
    for h0 in range(0, H, BLOCK_H):
        h = h0 + tl.arange(0, BLOCK_H)
        hm = h < H
        b_val = tl.load(b_base + ki[:, None] * H + h[None, :], mask=is_b[:, None] & hm[None, :], other=0.0).to(
            tl.float32
        )
        p_row = tl.load(p_base + h, mask=hm, other=0.0).to(tl.float32)
        st = tl.where(is_b[:, None], b_val, tl.where(is_p[:, None], p_row[None, :], 0.0))
        acc = tl.sum(w_rms[:, :, None] * st[:, None, :], axis=0)
        if HAS_NW:
            acc = acc * tl.load(nw_ptr + h, mask=hm, other=0.0).to(tl.float32)[None, :]
        tl.store(out_base + qi[:, None] * H + h[None, :], acc, mask=qm[:, None] & hm[None, :])


@triton.jit(do_not_specialize=["n_tokens"])
def _tiled_attnres_bwd_kernel(
    b_ptr,
    p_ptr,
    q_ptr,
    nw_ptr,
    dy_ptr,
    db_ptr,
    dp_ptr,
    dq_ptr,
    dnw_ptr,
    n_tokens,
    K_PREV: tl.constexpr,
    K: tl.constexpr,
    Q: tl.constexpr,
    K_PAD: tl.constexpr,
    Q_PAD: tl.constexpr,
    H: tl.constexpr,
    HAS_NW: tl.constexpr,
    NEED_Q: tl.constexpr,
    NEED_NW: tl.constexpr,
    N_PART: tl.constexpr,
    eps,
    scale,
    BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    if tok >= n_tokens:
        return
    ki = tl.arange(0, K_PAD)
    qi = tl.arange(0, Q_PAD)
    km = ki < K
    qm = qi < Q
    is_b = ki < K_PREV
    is_p = ki == K_PREV
    sum_sq = tl.zeros((K_PAD,), dtype=tl.float32)
    dot_sq = tl.zeros((K_PAD, Q_PAD), dtype=tl.float32)
    dot_sdy = tl.zeros((K_PAD, Q_PAD), dtype=tl.float32)
    b_base = b_ptr + tok * K_PREV * H
    p_base = p_ptr + tok * H
    dy_base = dy_ptr + tok * Q * H
    for h0 in range(0, H, BLOCK_H):
        h = h0 + tl.arange(0, BLOCK_H)
        hm = h < H
        b_val = tl.load(b_base + ki[:, None] * H + h[None, :], mask=is_b[:, None] & hm[None, :], other=0.0).to(
            tl.float32
        )
        p_row = tl.load(p_base + h, mask=hm, other=0.0).to(tl.float32)
        st = tl.where(is_b[:, None], b_val, tl.where(is_p[:, None], p_row[None, :], 0.0))
        qt = tl.load(q_ptr + qi[:, None] * H + h[None, :], mask=qm[:, None] & hm[None, :], other=0.0).to(tl.float32)
        dy = tl.load(dy_base + qi[:, None] * H + h[None, :], mask=qm[:, None] & hm[None, :], other=0.0).to(tl.float32)
        sum_sq += tl.sum(st * st, axis=1)
        st_n = st
        if HAS_NW:
            st_n = st * tl.load(nw_ptr + h, mask=hm, other=0.0).to(tl.float32)[None, :]
        dot_sq += tl.sum(st_n[:, None, :] * qt[None, :, :], axis=2)
        dot_sdy += tl.sum(st_n[:, None, :] * dy[None, :, :], axis=2)
    inv_rms = tl.where(km, tl.rsqrt(sum_sq / H + eps), 0.0)
    logits = tl.where(km[:, None] & qm[None, :], dot_sq * inv_rms[:, None] * scale, -1.0e30)
    probs = tl.where(km[:, None] & qm[None, :], tl.exp(logits - tl.max(logits, axis=0)[None, :]), 0.0)
    denom = tl.sum(probs, axis=0)[None, :]
    w = tl.where(km[:, None] & qm[None, :], probs / tl.where(denom > 0.0, denom, 1.0), 0.0)
    dw = dot_sdy * inv_rms[:, None]
    dlog = tl.where(km[:, None] & qm[None, :], w * (dw - tl.sum(dw * w, axis=0)[None, :]) * scale, 0.0)
    gs_mean = tl.sum(w * dot_sdy + dlog * dot_sq, axis=1) / H
    db_base = db_ptr + tok * K_PREV * H
    dp_base = dp_ptr + tok * H
    part_id = tok % N_PART
    dq_base = dq_ptr + part_id * Q * H
    dnw_base = dnw_ptr + part_id * H
    for h0 in range(0, H, BLOCK_H):
        h = h0 + tl.arange(0, BLOCK_H)
        hm = h < H
        b_val = tl.load(b_base + ki[:, None] * H + h[None, :], mask=is_b[:, None] & hm[None, :], other=0.0).to(
            tl.float32
        )
        p_row = tl.load(p_base + h, mask=hm, other=0.0).to(tl.float32)
        st = tl.where(is_b[:, None], b_val, tl.where(is_p[:, None], p_row[None, :], 0.0))
        qt = tl.load(q_ptr + qi[:, None] * H + h[None, :], mask=qm[:, None] & hm[None, :], other=0.0).to(tl.float32)
        dy = tl.load(dy_base + qi[:, None] * H + h[None, :], mask=qm[:, None] & hm[None, :], other=0.0).to(tl.float32)
        dx = tl.sum(w[:, :, None] * dy[None, :, :] + dlog[:, :, None] * qt[None, :, :], axis=1)
        if HAS_NW:
            nw = tl.load(nw_ptr + h, mask=hm, other=0.0).to(tl.float32)
            g = dx * nw[None, :]
            st_x = st * inv_rms[:, None] * nw[None, :]
        else:
            g = dx
            st_x = st * inv_rms[:, None]
        ds = inv_rms[:, None] * (g - st * (inv_rms * inv_rms * gs_mean)[:, None])
        tl.store(db_base + ki[:, None] * H + h[None, :], ds, mask=is_b[:, None] & hm[None, :])
        tl.store(dp_base + h, tl.sum(tl.where(is_p[:, None], ds, 0.0), axis=0), mask=hm)
        if NEED_Q:
            tl.atomic_add(
                dq_base + qi[:, None] * H + h[None, :],
                tl.sum(dlog[:, :, None] * st_x[:, None, :], axis=0),
                mask=qm[:, None] & hm[None, :],
            )
        if NEED_NW:
            tl.atomic_add(dnw_base + h, tl.sum(dx * st * inv_rms[:, None], axis=0), mask=hm)


@triton.jit(do_not_specialize=["n_elems"])
def _tiled_msggate_fwd_kernel(h_ptr, m_ptr, fg_ptr, mg_ptr, out_ptr, n_elems, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n_elems
    h = tl.load(h_ptr + off, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + off, mask=mask, other=0.0).to(tl.float32)
    fg = _tl_tanh(tl.load(fg_ptr + off, mask=mask, other=0.0).to(tl.float32))
    mg = _tl_tanh(tl.load(mg_ptr + off, mask=mask, other=0.0).to(tl.float32))
    tl.store(out_ptr + off, (1.0 - fg) * h + mg * m, mask=mask)


@triton.jit(do_not_specialize=["n_elems"])
def _tiled_msggate_bwd_kernel(
    h_ptr, m_ptr, fg_ptr, mg_ptr, do_ptr, dh_ptr, dm_ptr, dfg_ptr, dmg_ptr, n_elems, BLOCK: tl.constexpr
):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n_elems
    h = tl.load(h_ptr + off, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + off, mask=mask, other=0.0).to(tl.float32)
    do = tl.load(do_ptr + off, mask=mask, other=0.0).to(tl.float32)
    fg = _tl_tanh(tl.load(fg_ptr + off, mask=mask, other=0.0).to(tl.float32))
    mg = _tl_tanh(tl.load(mg_ptr + off, mask=mask, other=0.0).to(tl.float32))
    tl.store(dh_ptr + off, do * (1.0 - fg), mask=mask)
    tl.store(dm_ptr + off, do * mg, mask=mask)
    tl.store(dfg_ptr + off, -do * h * (1.0 - fg * fg), mask=mask)
    tl.store(dmg_ptr + off, do * m * (1.0 - mg * mg), mask=mask)


def _attnres_triton_fwd(
    b_flat: torch.Tensor,
    p_flat: torch.Tensor,
    q_2d: torch.Tensor,
    nw: torch.Tensor | None,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    n_tok, k_prev, h_dim = b_flat.shape
    q_dim, k_tot = q_2d.shape[0], k_prev + 1
    k_pad = max(triton.next_power_of_2(k_tot), 2)
    q_pad = max(triton.next_power_of_2(q_dim), 2)
    bh = 64 if (k_pad * q_pad) >= 32 else 128
    bc = p_flat if k_prev == 0 else b_flat.contiguous()
    pc, qc = p_flat.contiguous(), q_2d.contiguous()
    nwc = pc if nw is None else nw.contiguous()
    out = torch.empty((n_tok, q_dim, h_dim), device=pc.device, dtype=out_dtype)
    _tiled_attnres_fwd_kernel[(n_tok,)](
        bc, pc, qc, nwc, out, n_tok, k_prev, k_tot, q_dim, k_pad, q_pad, h_dim, nw is not None, float(eps),
        float(h_dim**-0.5), BLOCK_H=bh,
    )
    return out


def _attnres_triton_bwd(
    b_flat: torch.Tensor,
    p_flat: torch.Tensor,
    q_2d: torch.Tensor,
    nw: torch.Tensor | None,
    dy_flat: torch.Tensor,
    eps: float,
    need_q: bool,
    need_nw: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    n_tok, k_prev, h_dim = b_flat.shape
    q_dim, k_tot = q_2d.shape[0], k_prev + 1
    k_pad = max(triton.next_power_of_2(k_tot), 2)
    q_pad = max(triton.next_power_of_2(q_dim), 2)
    bh = 64 if (k_pad * q_pad) >= 32 else 128
    n_part = min(64, max(n_tok, 1))
    bc = p_flat if k_prev == 0 else b_flat.contiguous()
    pc, qc, dyc = p_flat.contiguous(), q_2d.contiguous(), dy_flat.contiguous()
    nwc = pc if nw is None else nw.contiguous()
    db, dp = torch.empty_like(b_flat), torch.empty_like(pc)
    db_arg = pc if k_prev == 0 else db
    dq_part = torch.zeros((n_part, q_dim, h_dim), device=pc.device, dtype=torch.float32) if need_q else pc
    dnw_part = torch.zeros((n_part, h_dim), device=pc.device, dtype=torch.float32) if (need_nw and nw is not None) else pc
    _tiled_attnres_bwd_kernel[(n_tok,)](
        bc, pc, qc, nwc, dyc, db_arg, dp, dq_part, dnw_part, n_tok, k_prev, k_tot, q_dim, k_pad, q_pad, h_dim,
        nw is not None, need_q, bool(need_nw and nw is not None), n_part, float(eps), float(h_dim**-0.5), BLOCK_H=bh,
    )
    return (
        db,
        dp,
        dq_part.sum(dim=0).to(q_2d.dtype) if need_q else None,
        dnw_part.sum(dim=0).to(nw.dtype) if (need_nw and nw is not None) else None,
    )


class _TiledAttnResFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial: torch.Tensor,
        query: torch.Tensor,
        nw: torch.Tensor | None,
        eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        lead, k_prev, h_dim = block_states.shape[:-2], block_states.shape[-2], block_states.shape[-1]
        q_dim = query.shape[0]
        n_tok = math.prod(lead) if lead else 1
        ctx.save_for_backward(block_states, partial, query, *([nw] if nw is not None else []))
        ctx.meta = (eps, lead, k_prev, h_dim, q_dim, nw is not None)
        b_flat, p_flat = block_states.reshape(n_tok, k_prev, h_dim), partial.reshape(n_tok, h_dim)
        if partial.is_cuda and n_tok > 0 and k_prev <= 31 and q_dim <= 16:
            return _attnres_triton_fwd(b_flat, p_flat, query, nw, eps, out_dtype).view(*lead, q_dim, h_dim)
        stacked = torch.cat((block_states, partial.unsqueeze(-2)), dim=-2).float()
        normed = stacked * torch.rsqrt(stacked.pow(2).mean(dim=-1, keepdim=True) + eps)
        if nw is not None:
            normed = normed * nw.float()
        weights = ((normed @ query.float().T) * (h_dim**-0.5)).softmax(dim=-2)
        return (weights.transpose(-1, -2) @ normed).to(out_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        block_states, partial, query = saved[0], saved[1], saved[2]
        eps, lead, k_prev, h_dim, q_dim, has_nw = ctx.meta
        nw = saved[3] if has_nw else None
        n_tok = math.prod(lead) if lead else 1
        b_flat = block_states.reshape(n_tok, k_prev, h_dim)
        p_flat = partial.reshape(n_tok, h_dim)
        dy_flat = grad_out.reshape(n_tok, q_dim, h_dim)
        if partial.is_cuda and n_tok > 0 and k_prev <= 31 and q_dim <= 16:
            db, dp, dq, dnw = _attnres_triton_bwd(
                b_flat,
                p_flat,
                query,
                nw,
                dy_flat,
                eps,
                bool(ctx.needs_input_grad[2]),
                bool(has_nw and ctx.needs_input_grad[3]),
            )
            return db.view_as(block_states), dp.view_as(partial), dq, dnw, None, None
        qf, nwf, scale = query.float(), (None if nw is None else nw.float()), h_dim**-0.5
        s = torch.cat((b_flat, p_flat.unsqueeze(1)), dim=1).float()
        inv_rms = torch.rsqrt(s.pow(2).mean(dim=-1, keepdim=True) + eps)
        x = s * inv_rms * (1.0 if nwf is None else nwf)
        dy = dy_flat.float()
        w = ((x @ qf.T) * scale).softmax(dim=1)
        dw = x @ dy.transpose(1, 2)
        dlog = w * (dw - (dw * w).sum(dim=1, keepdim=True)) * scale
        dx = (w @ dy) + (dlog @ qf)
        dq = torch.einsum("nkq,nkh->qh", dlog, x).to(query.dtype) if ctx.needs_input_grad[2] else None
        dnw = (dx * s * inv_rms).sum(dim=(0, 1)).to(nw.dtype) if (has_nw and ctx.needs_input_grad[3]) else None
        g = dx if nwf is None else dx * nwf
        ds = inv_rms * (g - s * (inv_rms * inv_rms) * (g * s).mean(dim=-1, keepdim=True))
        return (
            ds[:, :-1, :].to(block_states.dtype).view_as(block_states),
            ds[:, -1, :].to(partial.dtype).view_as(partial),
            dq,
            dnw,
            None,
            None,
        )


def tiled_attnres(
    block_states: torch.Tensor,
    partial: torch.Tensor,
    query: torch.Tensor,
    norm_weight: torch.Tensor | None = None,
    *,
    eps: float = 1e-6,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Zero-cat column-tiled Triton block/message attention residual avoiding ``[N, K, H]`` FP32 buffers."""
    dtype = block_states.dtype if out_dtype is None else out_dtype
    return _TiledAttnResFn.apply(block_states, partial, query, norm_weight, float(eps), dtype)


class _FusedMsgGateCombineFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, h: torch.Tensor, m: torch.Tensor, fg_pre: torch.Tensor, mg_pre: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        ctx.save_for_backward(h, m, fg_pre, mg_pre)
        if h.is_cuda and h.numel() > 0:
            hc, mc, fc, gc = h.contiguous(), m.contiguous(), fg_pre.contiguous(), mg_pre.contiguous()
            out = torch.empty(hc.shape, device=hc.device, dtype=out_dtype)
            _tiled_msggate_fwd_kernel[(triton.cdiv(hc.numel(), 1024),)](hc, mc, fc, gc, out, hc.numel(), BLOCK=1024)
            return out
        out = (1.0 - torch.tanh(fg_pre.float())) * h.float() + torch.tanh(mg_pre.float()) * m.float()
        return out.to(out_dtype)

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        h, m, fg_pre, mg_pre = ctx.saved_tensors
        if h.is_cuda and h.numel() > 0:
            hc, mc, fc, gc, doc = (
                h.contiguous(),
                m.contiguous(),
                fg_pre.contiguous(),
                mg_pre.contiguous(),
                dout.contiguous(),
            )
            dh, dm, df, dg = torch.empty_like(hc), torch.empty_like(mc), torch.empty_like(fc), torch.empty_like(gc)
            _tiled_msggate_bwd_kernel[(triton.cdiv(hc.numel(), 1024),)](
                hc, mc, fc, gc, doc, dh, dm, df, dg, hc.numel(), BLOCK=1024
            )
            return dh, dm, df, dg, None
        hf, mf, dof = h.float(), m.float(), dout.float()
        fg, mg = torch.tanh(fg_pre.float()), torch.tanh(mg_pre.float())
        return (
            (dof * (1.0 - fg)).to(h.dtype),
            (dof * mg).to(m.dtype),
            (-dof * hf * (1.0 - fg * fg)).to(fg_pre.dtype),
            (dof * mf * (1.0 - mg * mg)).to(mg_pre.dtype),
            None,
        )


def fused_msg_gate_combine(
    hidden: torch.Tensor,
    message: torch.Tensor,
    forget_pre: torch.Tensor,
    msg_pre: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Fused Triton ``(1 - tanh(forget_pre)) * hidden + tanh(msg_pre) * message`` with exact analytic backward."""
    return _FusedMsgGateCombineFn.apply(
        hidden, message, forget_pre, msg_pre, hidden.dtype if out_dtype is None else out_dtype
    )
