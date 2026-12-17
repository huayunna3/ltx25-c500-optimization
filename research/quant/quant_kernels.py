"""Triton fused kernels for INT8-ConvRot activation quant + dequant on C500."""
import torch
import triton
import triton.language as tl


@triton.jit
def quant_row_kernel(X, XQ, XS, M, K, BLOCK_K: tl.constexpr):
    # one program per row
    row = tl.program_id(0)
    x_row = X + row * K
    offs = tl.arange(0, BLOCK_K)
    amax = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        idx = k0 + offs
        mask = idx < K
        v = tl.load(x_row + idx, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.abs(v))
    row_amax = tl.max(amax, axis=0)
    scale = tl.maximum(row_amax, 1e-30) / 127.0
    inv = 1.0 / scale
    # store scale
    tl.store(XS + row, scale)
    q_row = XQ + row * K
    for k0 in range(0, K, BLOCK_K):
        idx = k0 + offs
        mask = idx < K
        v = tl.load(x_row + idx, mask=mask, other=0.0).to(tl.float32)
        q = v * inv
        q = tl.where(q >= 0, tl.floor(q + 0.5), tl.ceil(q - 0.5))
        q = tl.minimum(tl.maximum(q, -128.0), 127.0)
        tl.store(q_row + idx, q.to(tl.int8), mask=mask)


@triton.jit
def dequant_kernel(ACC, XS, WS, BIAS, OUT, M, N, HAS_BIAS: tl.constexpr,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < M
    cmask = cols < N
    mask = rmask[:, None] & cmask[None, :]
    acc = tl.load(ACC + rows[:, None] * N + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    xs = tl.load(XS + rows, mask=rmask, other=0.0).to(tl.float32)
    ws = tl.load(WS + cols, mask=cmask, other=0.0).to(tl.float32)
    y = acc * xs[:, None] * ws[None, :]
    if HAS_BIAS:
        bias = tl.load(BIAS + cols, mask=cmask, other=0.0).to(tl.float32)
        y = y + bias[None, :]
    tl.store(OUT + rows[:, None] * N + cols[None, :], y.to(tl.bfloat16), mask=mask)


def quant_act(xr):
    """xr: [M,K] bf16 -> xq int8, xs fp32 [M]"""
    M, K = xr.shape
    xq = torch.empty((M, K), device=xr.device, dtype=torch.int8)
    xs = torch.empty((M,), device=xr.device, dtype=torch.float32)
    BLOCK_K = 1024
    quant_row_kernel[(M,)](xr, xq, xs, M, K, BLOCK_K=BLOCK_K, num_warps=4)
    return xq, xs


def dequant_out(acc, xs, ws, bias=None):
    """acc: [M,N] int32, xs [M] fp32, ws [N,1] or [N] fp32"""
    M, N = acc.shape
    out = torch.empty((M, N), device=acc.device, dtype=torch.bfloat16)
    ws2 = ws.reshape(-1).contiguous()
    bias_t = bias.reshape(-1).contiguous() if bias is not None else ws2
    BM, BN = 64, 64
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    dequant_kernel[grid](acc, xs, ws2, bias_t, out, M, N,
                         HAS_BIAS=bias is not None, BLOCK_M=BM, BLOCK_N=BN, num_warps=4)
    return out
