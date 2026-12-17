# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Based on Lightricks/LTX-2 fallback_na/triton_na.py (vendored comfy-kitchen).
# Modified for MetaX C500:
#  - flattened (tk,hk) loop, exp2 softmax
#  - query tile over h_tile adjacent H rows x block_q W queries (K/V plane reused
#    across H rows), packed window planes in dot N dimension, fp32 accumulation.
"""Triton 3D neighborhood attention (NATTEN ``na3d`` non-causal semantics).

One program handles an H-tile (``h_tile`` consecutive H rows) x ``block_q``
queries along W at a fixed frame t / head. Source (tk,hk) planes are looped
once and shared across all query rows in the H tile; online softmax with fp32
accumulation, no materialized scores.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_NEG_INF = tl.constexpr(-3.0e38)


@triton.jit
def _na3d_kernel(
    q_ptr, k_ptr, v_ptr, out_ptr,
    t_size, h_size, w_size, num_heads, bn_count,
    s_b, s_t, s_h, s_w, s_n, scale,
    kt: tl.constexpr, kh: tl.constexpr, kw: tl.constexpr,
    hd: tl.constexpr, hd_pad: tl.constexpr,
    block_q: tl.constexpr, block_k: tl.constexpr,
    h_tile: tl.constexpr, pack: tl.constexpr,
    num_stages: tl.constexpr, is_fp32: tl.constexpr,
):
    pid_w = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_tbn = tl.program_id(2)

    t_q = pid_tbn // bn_count
    pid_bn = pid_tbn % bn_count
    base = (pid_bn // num_heads).to(tl.int64) * s_b + (pid_bn % num_heads).to(tl.int64) * s_n

    # query tile: h_tile consecutive H rows x block_q W queries
    M: tl.constexpr = h_tile * block_q
    midx = tl.arange(0, M)
    row_h_raw = pid_h * h_tile + (midx // block_q)
    row_w_raw = pid_w * block_q + (midx % block_q)
    q_row_valid = (row_h_raw < h_size) & (row_w_raw < w_size)
    row_h = tl.minimum(row_h_raw, h_size - 1)
    row_w = tl.minimum(row_w_raw, w_size - 1)

    d_off = tl.arange(0, hd_pad)
    d_mask = d_off < hd
    q_ptrs = q_ptr + base + t_q.to(tl.int64) * s_t + row_h[:, None].to(tl.int64) * s_h + row_w[:, None] * s_w + d_off[None, :]
    q_blk = tl.load(q_ptrs, mask=q_row_valid[:, None] & d_mask[None, :], other=0.0)

    # temporal window (same for all rows in tile)
    t_lo = tl.minimum(tl.maximum(t_q - kt // 2, 0), t_size - kt)
    # H window per query row
    h_start = tl.minimum(tl.maximum(row_h - kh // 2, 0), h_size - kh)
    h_end = h_start + kh
    h0 = pid_h * h_tile
    h_last = tl.minimum(h0 + h_tile - 1, h_size - 1)
    h_lo = tl.minimum(tl.maximum(h0 - kh // 2, 0), h_size - kh)
    h_hi = tl.minimum(tl.maximum(h_last - kh // 2, 0), h_size - kh) + kh
    NH_MAX: tl.constexpr = h_tile + kh - 1

    # W window union for this W block
    w_lo = tl.minimum(tl.maximum(pid_w * block_q - kw // 2, 0), w_size - kw)
    blk_last = tl.minimum(pid_w * block_q + block_q - 1, w_size - 1)
    w_hi = tl.minimum(tl.maximum(blk_last - kw // 2, 0), w_size - kw) + kw
    w_start = tl.minimum(tl.maximum(row_w - kw // 2, 0), w_size - kw)
    w_end = w_start + kw

    m_i = tl.full((M,), _NEG_INF, dtype=tl.float32)
    l_i = tl.zeros((M,), dtype=tl.float32)
    acc = tl.zeros((M, hd_pad), dtype=tl.float32)

    WK: tl.constexpr = block_k * pack
    idx = tl.arange(0, WK)
    sel = idx // block_k
    wk = w_lo + (idx % block_k)
    log2_scale = scale * 1.4426950408889634
    n_planes: tl.constexpr = kt * NH_MAX
    n_iter: tl.constexpr = (n_planes + pack - 1) // pack

    for it in tl.range(0, n_iter, num_stages=num_stages):
        p = it * pack + sel
        plane_valid = (p < n_planes)
        tk_col = t_lo + p // NH_MAX
        hk_col = h_lo + p % NH_MAX
        plane_valid = plane_valid & (hk_col < h_hi)
        tk_safe = tl.minimum(tk_col, t_size - 1)
        hk_safe = tl.minimum(hk_col, h_size - 1)
        plane = base + tk_safe.to(tl.int64) * s_t + hk_safe.to(tl.int64) * s_h
        col_valid = plane_valid & (wk < w_hi)
        kv_ptrs = plane[:, None] + wk[:, None] * s_w + d_off[None, :]
        kv_mask = col_valid[:, None] & d_mask[None, :]
        k_blk = tl.load(k_ptr + kv_ptrs, mask=kv_mask, other=0.0)
        if is_fp32:
            s = tl.dot(q_blk, tl.trans(k_blk), input_precision="ieee") * log2_scale
        else:
            s = tl.dot(q_blk, tl.trans(k_blk)) * log2_scale
        vis = (
            (hk_col[None, :] >= h_start[:, None])
            & (hk_col[None, :] < h_end[:, None])
            & (wk[None, :] >= w_start[:, None])
            & (wk[None, :] < w_end[:, None])
            & col_valid[None, :]
        )
        s = tl.where(vis, s, _NEG_INF)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p_val = tl.where(vis, tl.exp2(s - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p_val, 1)
        v_blk = tl.load(v_ptr + kv_ptrs, mask=kv_mask, other=0.0)
        if is_fp32:
            acc = acc * alpha[:, None] + tl.dot(p_val, v_blk, input_precision="ieee")
        else:
            acc = acc * alpha[:, None] + tl.dot(p_val.to(v_blk.dtype), v_blk)
        m_i = m_new

    out = acc / tl.maximum(l_i, 1e-30)[:, None]
    out_ptrs = out_ptr + base + t_q.to(tl.int64) * s_t + row_h[:, None].to(tl.int64) * s_h + row_w[:, None] * s_w + d_off[None, :]
    tl.store(out_ptrs, out.to(out_ptr.dtype.element_ty), mask=q_row_valid[:, None] & d_mask[None, :])


def na3d(q, k, v, kernel_size, is_causal=None, scale=None,
         block_q=16, h_tile=4, pack=2, num_warps=4, num_stages=1):
    """3D non-causal neighborhood attention over (B, T, H, W, NH, HD) tensors."""
    assert is_causal is None or not any(is_causal), "na3d_triton is non-causal only"
    batch, t, h, w, nh, hd = q.shape
    kt, kh, kw = (min(k_, d) for k_, d in zip(kernel_size, (t, h, w)))
    assert kw <= 16 and block_q >= 16
    if scale is None:
        scale = hd ** -0.5
    q = q.contiguous(); k = k.contiguous(); v = v.contiguous()
    out = torch.empty_like(q)
    hd_p = max(16, triton.next_power_of_2(hd))
    block_k = max(16, min(32, triton.next_power_of_2(min(w, block_q + kw))))
    grid = (triton.cdiv(w, block_q), triton.cdiv(h, h_tile), t * batch * nh)
    _na3d_kernel[grid](
        q, k, v, out,
        t, h, w, nh, batch * nh,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3), q.stride(4), scale,
        kt=kt, kh=kh, kw=kw,
        hd=hd, hd_pad=hd_p,
        block_q=block_q, block_k=block_k,
        h_tile=h_tile, pack=pack,
        num_stages=num_stages, is_fp32=q.dtype == torch.float32,
        num_warps=num_warps,
    )
    return out
