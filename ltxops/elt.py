"""Fused elementwise kernels for LTX-2.5 on MetaX C500 (MACA, wave=64).

覆盖 LTX2VideoTransformerBlock 里绝大部分 elementwise 流量。三个算子：

    ada_rmsnorm(X, S, H, W)  ->  rmsnorm(X) * (1 + S) + H
    scale_shift(X, S, H)     ->  X * (1 + S) + H
    gated_residual(X, G, Ga) ->  X + G * Ga

动机（本机实测的 kernel 计数与耗时）：

    norm + mul + add  三个 kernel : 读/写 400 MB，0.2315 ms（8160x4096 bf16）
    融合成一个 kernel             : 读/写 134 MB，目标 0.0906 ms

三个 kernel 的中间结果都不需要落回 HBM。LTX2 block 里 `norm(x) * (1+scale) + shift`
这个模式每层出现 6 次（video/audio 各 norm1/norm2/norm3），48 层共 288 次，
正好对应 profiler 里 "broadcast 66.67 ms / 288 calls" 那一项。

设计约束全部来自本机测量，不是 CUDA 经验移植（详见 ltxops/rmsnorm.py）：
  1. 不用除法：先算标量 rstd 再乘（C500 除法器吞吐约 FMA 的 1/4）
  2. 每线程 fp32 元素数 <= 32，否则 fragment 溢出到 local memory
  3. blk 必须整除 rows_per_batch，这样块内 batch 索引是常量（免掉 per-row 取模）
  4. 每个 block 至少 2 KB 连续数据，否则向量化失效

batch 约定：所有算子接受展平的 (M, D)，M = B * rows_per_batch；
调制参数是 (B, D)（调用方用 .reshape(B, D) 把 (B,1,D) 压平）。
B=1 时退化成常量广播，这也是本部署的实际情况（max_num_seqs=1）。
"""
import torch
import tilelang
import tilelang.language as T

WAVE = 64
EPT = 32          # 每线程 fp32 元素上限
MAX_THREADS = 1024


def plan(D: int, rows_per_batch: int, ept: int = EPT) -> tuple:
    """选 (blk, threads)。取满足线程上限的最大 blk —— 块大 => 访存更连续。"""
    best = None
    for blk in (1, 2, 4, 8, 16, 32, 64):
        if rows_per_batch % blk:
            continue
        threads = max(WAVE, -(-blk * D // ept))       # ceil
        threads = -(-threads // WAVE) * WAVE           # 对齐到 wave
        if threads > MAX_THREADS:
            continue
        best = (blk, threads)
    if best is None:
        threads = min(MAX_THREADS, max(WAVE, -(-D // ept)))
        threads = -(-threads // WAVE) * WAVE
        best = (1, min(threads, MAX_THREADS))
    return best


# ---------------------------------------------------------------- ada_rmsnorm
def build_ada_rmsnorm(M, D, blk, threads, eps, has_w):
    @tilelang.jit(out_idx=-1)
    def _k(M, D, blk, threads, eps, has_w, dtype="bfloat16"):
        @T.prim_func
        def main(X: T.Tensor((M, D), dtype),
                 S: T.Tensor((D,), dtype),
                 H: T.Tensor((D,), dtype),
                 Wt: T.Tensor((D,), dtype),
                 Y: T.Tensor((M, D), dtype)):
            with T.Kernel(T.ceildiv(M, blk), threads=threads) as bx:
                x = T.alloc_fragment((blk, D), "float32")
                sq = T.alloc_fragment((blk, D), "float32")
                ss = T.alloc_fragment((blk,), "float32")
                T.copy(X[bx * blk, 0], x)
                for i, j in T.Parallel(blk, D):
                    sq[i, j] = x[i, j] * x[i, j]
                T.reduce_sum(sq, ss, dim=1)
                for i in T.Parallel(blk):
                    ss[i] = 1.0 / T.sqrt(ss[i] / D + eps)
                if has_w == 1:
                    for i, j in T.Parallel(blk, D):
                        x[i, j] = x[i, j] * ss[i] * (T.cast(Wt[j], "float32")
                                                     * (1.0 + T.cast(S[j], "float32"))) \
                                  + T.cast(H[j], "float32")
                else:
                    for i, j in T.Parallel(blk, D):
                        x[i, j] = x[i, j] * ss[i] * (1.0 + T.cast(S[j], "float32")) \
                                  + T.cast(H[j], "float32")
                T.copy(x, Y[bx * blk, 0])
        return main
    return _k(M, D, blk, threads, eps, has_w)


def ada_rmsnorm(M, D, rows_per_batch=None, has_w=False, eps=1e-6, cfg=None):
    rows_per_batch = rows_per_batch or M
    blk, threads = cfg or plan(D, rows_per_batch)
    return build_ada_rmsnorm(M, D, blk, threads, eps, 1 if has_w else 0)


# ----------------------------------------------------------------- scale_shift
def build_scale_shift(M, D, blk, threads, eps):
    @tilelang.jit(out_idx=-1)
    def _k(M, D, blk, threads, eps, dtype="bfloat16"):
        @T.prim_func
        def main(X: T.Tensor((M, D), dtype),
                 S: T.Tensor((D,), dtype),
                 H: T.Tensor((D,), dtype),
                 Y: T.Tensor((M, D), dtype)):
            with T.Kernel(T.ceildiv(M, blk), threads=threads) as bx:
                x = T.alloc_fragment((blk, D), "float32")
                T.copy(X[bx * blk, 0], x)
                for i, j in T.Parallel(blk, D):
                    x[i, j] = x[i, j] * (1.0 + T.cast(S[j], "float32")) \
                              + T.cast(H[j], "float32")
                T.copy(x, Y[bx * blk, 0])
        return main
    return _k(M, D, blk, threads, eps)


def scale_shift(M, D, rows_per_batch=None, cfg=None):
    rows_per_batch = rows_per_batch or M
    blk, threads = cfg or plan(D, rows_per_batch)
    return build_scale_shift(M, D, blk, threads, 0.0)


# --------------------------------------------------------------- gated_residual
def build_gated_residual(M, D, blk, threads):
    @tilelang.jit(out_idx=-1)
    def _k(M, D, blk, threads, dtype="bfloat16"):
        @T.prim_func
        def main(X: T.Tensor((M, D), dtype),
                 G: T.Tensor((M, D), dtype),
                 Ga: T.Tensor((D,), dtype),
                 Y: T.Tensor((M, D), dtype)):
            with T.Kernel(T.ceildiv(M, blk), threads=threads) as bx:
                x = T.alloc_fragment((blk, D), "float32")
                g = T.alloc_fragment((blk, D), "float32")
                T.copy(X[bx * blk, 0], x)
                T.copy(G[bx * blk, 0], g)
                for i, j in T.Parallel(blk, D):
                    x[i, j] = x[i, j] + g[i, j] * T.cast(Ga[j], "float32")
                T.copy(x, Y[bx * blk, 0])
        return main
    return _k(M, D, blk, threads)


def gated_residual(M, D, rows_per_batch=None, cfg=None):
    rows_per_batch = rows_per_batch or M
    blk, threads = cfg or plan(D, rows_per_batch)
    return build_gated_residual(M, D, blk, threads)


# ------------------------------------------------------------------ 参考实现
def torch_ada_rmsnorm(X, S, H, W=None, eps=1e-6):
    n = torch.nn.functional.rms_norm(X, (X.shape[-1],), W, eps)
    return n * (1 + S) + H


def torch_gated_residual(X, G, Ga):
    return X + G * Ga


def torch_scale_shift(X, S, H):
    return X * (1 + S) + H
