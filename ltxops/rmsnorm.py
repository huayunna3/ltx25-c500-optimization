"""Fused RMSNorm for MetaX C500 (MACA, wave=64).

实测三条硬约束，全部来自本机测量而非 CUDA 经验：

1. 每块必须处理 >= 2 KB 连续数据，否则向量化失效。
   D=128 且 blk=1 时，64 线程摊到 256 B 行上只有 2 B/线程，
   退化成标量访存，263 GB/s。blk=16 后 1461 GB/s（5.6x）。

2. 每线程持有的 fp32 元素数不能超过 32。
   x + sq 两个 fragment 各占一份，blk=64/D=128 时 128+128=256 regs/thread
   直接溢出到 local memory：165 GB/s（比 blk=16 慢 8.8x）。

3. 绝对不要用除法。C500 除法器吞吐约为 FMA 的 1/4，
   且 TileLang 不会把 x/sqrt(s) 的 sqrt 提到循环外，会广播进 float4 各分量。
   先算 rstd = 1/sqrt(mean+eps) 存标量再乘，快 28.6%。

用法
    from ltxops.rmsnorm import rmsnorm
    k = rmsnorm(N=65536, D=2048)          # 自动选块
    Y = k(X, W)                            # X:(N,D) bf16, W:(D,) bf16
"""
# 注意：本模块不能用 `from __future__ import annotations`。
# TileLang 会把 T.Tensor((N, D), dtype) 的注解当字符串求值，
# 而 dtype 是闭包里的局部名，求值时找不到 -> "name 'dtype' is not defined"。
import torch
import tilelang
import tilelang.language as T

TARGET_ELEMS = 2048      # 每块目标元素数 = 2 KB(bf16) 连续数据
MAX_ELEMS_PER_THREAD = 32
WAVE = 64


def best_config(D: int) -> tuple:
    """按行宽推 (blk, threads)。规则见模块 docstring 的三条约束。"""
    blk = max(1, TARGET_ELEMS // D)
    # 单波归约(threads=64)在补丁后 0 次 barrier，是最优；
    # 仅当每线程元素数超限时才加线程。
    threads = WAVE
    while blk * D // threads > MAX_ELEMS_PER_THREAD and threads < 1024:
        threads *= 2
    return blk, threads


def build(N: int, D: int, blk: int, threads: int, eps: float = 1e-6):
    @tilelang.jit(out_idx=-1)
    def _k(N, D, blk, threads, eps, dtype="bfloat16"):
        @T.prim_func
        def main(X: T.Tensor((N, D), dtype),
                 Wt: T.Tensor((D,), dtype),
                 Y: T.Tensor((N, D), dtype)):
            with T.Kernel(T.ceildiv(N, blk), threads=threads) as bx:
                x = T.alloc_fragment((blk, D), "float32")
                sq = T.alloc_fragment((blk, D), "float32")
                ss = T.alloc_fragment((blk,), "float32")
                T.copy(X[bx * blk, 0], x)
                for i, j in T.Parallel(blk, D):
                    sq[i, j] = x[i, j] * x[i, j]
                T.reduce_sum(sq, ss, dim=1)
                # 标量倒数，不在元素循环里做 sqrt/div
                for i in T.Parallel(blk):
                    ss[i] = 1.0 / T.sqrt(ss[i] / D + eps)
                for i, j in T.Parallel(blk, D):
                    x[i, j] = x[i, j] * ss[i] * Wt[j]
                T.copy(x, Y[bx * blk, 0])
        return main
    return _k(N, D, blk, threads, eps)


def rmsnorm(N: int, D: int, blk: int | None = None,
            threads: int | None = None, eps: float = 1e-6):
    if blk is None or threads is None:
        b, t = best_config(D)
        blk = b if blk is None else blk
        threads = t if threads is None else threads
    return build(N, D, blk, threads, eps)


def torch_rmsnorm(X, W, eps=1e-6):
    xf = X.float()
    return (xf / (xf.pow(2).mean(-1, keepdim=True) + eps).sqrt()
            * W.float()).to(torch.bfloat16)
