"""INT8-ConvRot linear module prototype (torch._int_mm + Triton quant/dequant)."""
import math
import torch
import triton
import triton.language as tl


def build_hadamard(n, dtype=torch.float32, device="cuda"):
    h = torch.ones((1, 1), dtype=dtype, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / math.sqrt(n)).contiguous()


@triton.jit
def quant_row_kernel(X, XQ, XS, M, K, BLOCK_K: tl.constexpr):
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


def quant_act_triton(xr):
    M, K = xr.shape
    xq = torch.empty((M, K), device=xr.device, dtype=torch.int8)
    xs = torch.empty((M,), device=xr.device, dtype=torch.float32)
    quant_row_kernel[(M,)](xr, xq, xs, M, K, BLOCK_K=1024, num_warps=4)
    return xq, xs


def dequant_out_triton(acc, xs, ws, bias=None):
    M, N = acc.shape
    out = torch.empty((M, N), device=acc.device, dtype=torch.bfloat16)
    ws2 = ws.reshape(-1).contiguous()
    bias_t = bias.reshape(-1).contiguous() if bias is not None else ws2
    BM, BN = 64, 64
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    dequant_kernel[grid](acc, xs, ws2, bias_t, out, M, N,
                         HAS_BIAS=bias is not None, BLOCK_M=BM, BLOCK_N=BN, num_warps=4)
    return out


class Int8ConvRotLinear:
    def __init__(self, w_bf16, bias=None, group_size=256, mse_clip=False, device="cuda"):
        self.N, self.K = w_bf16.shape
        self.group_size = group_size
        self.use_rot = (group_size is not None and self.K % group_size == 0)
        w = w_bf16.detach().to(device=device, dtype=torch.float32)
        if self.use_rot:
            H = build_hadamard(group_size, dtype=torch.float32, device=device)
            self.H_bf = H.to(torch.bfloat16).contiguous()
            sh = w.shape
            w = (w.reshape(-1, group_size) @ H).reshape(sh)
        else:
            self.H_bf = None
        absmax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-30)
        if mse_clip:
            grid = torch.linspace(0.55, 1.0, 80, device=w.device)
            best_mse = torch.full_like(absmax, float("inf"))
            best_scale = absmax / 127.0
            best_q = None
            for a in grid:
                s = (absmax * a / 127.0).clamp(min=1e-30)
                qq = (w / s).round().clamp(-128, 127)
                mse = ((qq * s - w) ** 2).mean(dim=1, keepdim=True)
                better = mse < best_mse
                best_mse = torch.where(better, mse, best_mse)
                best_scale = torch.where(better, s, best_scale)
                best_q = qq if best_q is None else torch.where(better.expand_as(qq), qq, best_q)
            scale, q = best_scale, best_q
        else:
            scale = absmax / 127.0
            q = (w / scale).round().clamp(-128, 127)
        self.weight = q.to(torch.int8).contiguous()          # [N, K]
        self.weight_scale = scale.to(torch.float32).reshape(-1).contiguous()  # [N]
        self.bias = None if bias is None else bias.detach().to(device=device, dtype=torch.bfloat16).contiguous()

    def to(self, device):
        self.weight = self.weight.to(device)
        self.weight_scale = self.weight_scale.to(device)
        if self.bias is not None:
            self.bias = self.bias.to(device)
        if self.H_bf is not None:
            self.H_bf = self.H_bf.to(device)
        return self

    def forward(self, x):
        sh = x.shape
        x2 = x.reshape(-1, sh[-1])
        if x2.dtype != torch.bfloat16:
            x2 = x2.bfloat16()
        if self.use_rot:
            g = self.group_size
            xr = (x2.reshape(-1, g) @ self.H_bf).reshape(x2.shape)
        else:
            xr = x2.contiguous()
        M = x2.shape[0]
        if M > 16:
            xq, xs = quant_act_triton(xr)
            acc = torch._int_mm(xq, self.weight.t())
            y = dequant_out_triton(acc, xs, self.weight_scale, self.bias)
        else:
            # small-M fallback: dequantize weight and bf16 matmul
            wf = (self.weight.float() * self.weight_scale[:, None]).to(x2.dtype)
            if self.use_rot:
                wf = (wf.reshape(-1, self.group_size) @ self.H_bf).reshape(wf.shape)
            y = torch.nn.functional.linear(xr, wf, self.bias)
        return y.reshape(*sh[:-1], self.N)
