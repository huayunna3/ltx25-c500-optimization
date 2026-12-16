#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bench.py — 沐曦 C500 (MXC500) 统一基准测试入口

每优化一个 kernel 都用同一把尺子量，数据才横向可比。

四层口径
  1. 耗时      do_bench 三后端(event/cupti/cudagraph, 冷 L2) + 热缓存手测
  2. 达成率    TFLOPS / GB/s 相对本机实测 roofline
  3. 编译产物  kernel.get_kernel_source() 逐行 + 特征扫描
  4. 逐kernel  mcTracer -> cut_stat 官方汇总

硬件事实（实测，勿照搬 CUDA）
  smem/block = 64 KB, smem/SM = 64 KB  ← 无 optin，硬上限（H100 有 227 KB）
  warp = 64（非 32）, SM = 104, L2 = 8 MB（H100 50 MB）
  regs/SM = 131072, max_threads/block = 1024, max_threads/SM = 2048

roofline（本机实测峰值，纯 kernel 时间口径）
  带宽  1476 GB/s   TileLang copy 1 GiB 读写合计；理论 1843（4096bit x 1.8GHz x 2）
                  （torch copy_ 只有 1428，差 3.4%，用 TileLang 版当上限）
  bf16  200  TFLOPS  4096^3 mm

注意 cold/hot 只对工作集 < 8 MB(L2) 的 kernel 有意义。
大 kernel 上两者差异 < 2%，是口径噪声，不是两个基线。

三条实测经验
  0. C500 的 fdiv/sqrtf 吞吐极低（估算 ~2.66e12 ops/s，约等于 1/4 的 FMA 吞吐）。
     TileLang 把 x/sqrt(s) 里的 sqrt 广播进 float4 各分量重算，每行 2048 次 div+sqrt，
     实测让 RMSNorm 慢 28.6%（0.3648 -> 0.4678 ms）。
     归一化类 kernel 一律先算 1/sqrt 存标量，再用乘法，不要用除法。
  1. 短 kernel(<0.1 ms) 上 event 后端高报 ~19%(含 launch 间隔)，
     以 cupti 为准；长 kernel 三后端差异 < 3%。
  2. cudagraph 后端要求 fn 内不分配显存；TileLang out_idx=-1
     的 kernel 每次调用都分配输出，会直接失败，属正常。

用法
    cd /data/ltx25 && python bench.py info     # 环境 + roofline
    cd /data/ltx25 && python bench.py demo     # 自检，应复现 1428 GB/s / 200 TFLOPS

    from bench import bench, dump_source, tracer

    bench(lambda: k(X, Wt),
          bytes_moved=2 * N * D * 2,           # 读 X + 写 Y
          label="rmsnorm blk=4 th=256")
    dump_source(k, "/data/ltx25/prof/rms_src.txt")

    # 逐 kernel：把目标写成独立脚本，再整段 trace
    r = tracer("/opt/conda/bin/python target.py", tag="v1")
    print(r["summary"])
"""

from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from typing import Callable, Optional, Sequence

import torch

# --------------------------------------------------------------------- 常量

ROOFLINE = {
    # 纯 kernel 时间口径(cupti/cudagraph 一致)，event 会低 ~0.8%
    # torch copy_ = 1428；TileLang 手写 copy = 1476（向量化更狠），
    # 取后者作为可达峰值的真实上限。
    "bw_gbs": 1476.0,           # TileLang copy 1 GiB 读写合计
    "bw_theory_gbs": 1843.2,    # 4096 bit x 1.8 GHz x 2
    "bf16_tflops": 200.2,       # 4096^3 mm
}

# 注意：cold/hot 只对工作集 < 8 MB(L2) 的 kernel 有区别。
# matmul 4096^3 工作集 ~100 MB，1 GiB copy 更大，刷 L2 无影响——
# 实测冷热差异 < 2%，属于口径噪声，不要当成两个基线。

# MACA 的 wave 宽度是 64，不是 CUDA 的 32。
# 已把 tl_templates/maca/reduce.h 里 AllReduce 的 "offset >= 32 走 smem"
# 改成 "offset >= 64"，让 64 线程的归约完全留在 wave 内（0 次 barrier）。
# 回滚见 /data/ltx25/restore_tilelang.sh
WAVE = 64

DEVICE = {
    "name": "MetaX C500",
    "sm_count": 104,
    "warp_size": 64,
    "smem_kb_per_block": 64,
    "smem_kb_per_sm": 64,
    "l2_mb": 8,
    "regs_per_sm": 131072,
    "max_threads_per_block": 1024,
    "max_threads_per_sm": 2048,
    "hbm_gib": 63.6,
}

CUT_STAT_DIR = "/opt/maca/tools/cut_stat"
MCTRACER = "/opt/maca/bin/mcTracer"

DEFAULT_BACKENDS = ("event", "cupti", "cudagraph")

__all__ = [
    "ROOFLINE", "DEVICE", "bench", "hot_ms",
    "dump_source", "source_scan", "device_report",
    "tracer", "kernel_summary", "demo",
]


# --------------------------------------------------------------------- 工具

def _gbs(nbytes: float, ms: float) -> float:
    return nbytes / (ms * 1e-3) / 1e9


def _tflops(flops: float, ms: float) -> float:
    return flops / (ms * 1e-3) / 1e12


def hot_ms(fn: Callable, n_warmup: int = 20, n_rep: int = 100) -> float:
    """热缓存计时：背靠背连发，L2 不刷。反映稳定吞吐上限，含 launch 开销。"""
    for _ in range(n_warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n_rep):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / n_rep


def _metric_str(ms: float, nbytes: Optional[float],
                flops: Optional[float]) -> str:
    parts = []
    if flops:
        tf = _tflops(flops, ms)
        parts.append(f"{tf:8.1f} TF {tf / ROOFLINE['bf16_tflops'] * 100:5.1f}%")
    if nbytes:
        gb = _gbs(nbytes, ms)
        parts.append(f"{gb:7.0f} GB/s {gb / ROOFLINE['bw_gbs'] * 100:5.1f}%")
    return "  ".join(parts)


# --------------------------------------------------------------------- 计时

def bench(fn: Callable, *,
          bytes_moved: Optional[float] = None,
          flops: Optional[float] = None,
          label: str = "kernel",
          backends: Sequence[str] = DEFAULT_BACKENDS,
          cache_size: int = 256,
          hot: bool = True,
          warmup: float = 25.0,
          rep: float = 100.0,
          quiet: bool = False) -> dict:
    """三口径 + 热缓存，一次跑完。

    bytes_moved  有效访存量（读+写，单位 byte），用于算 GB/s
    flops        浮点运算次数，用于算 TFLOPS
    cache_size   L2 刷洗缓冲 MB；256 为冷 L2 口径
    """
    from tilelang.profiler import do_bench

    res = {
        "label": label, "bytes": bytes_moved, "flops": flops,
        "cold": {}, "hot_ms": None, "errors": {},
    }

    for b in backends:
        try:
            res["cold"][b] = float(do_bench(
                fn, warmup=warmup, rep=rep, backend=b, cache_size=cache_size))
        except Exception as e:                       # noqa: BLE001
            res["cold"][b] = None
            res["errors"][b] = f"{type(e).__name__}: {e}"

    if hot:
        try:
            res["hot_ms"] = float(hot_ms(fn))
        except Exception as e:                       # noqa: BLE001
            res["errors"]["hot"] = f"{type(e).__name__}: {e}"

    if not quiet:
        _print_bench(res)
    return res


def _print_bench(res: dict) -> None:
    nb, fl = res["bytes"], res["flops"]
    print(f"\n[{res['label']}]"
          + (f"  flops={fl:.3g}" if fl else "")
          + (f"  bytes={nb:.3g}" if nb else ""))

    vals = []
    for b in DEFAULT_BACKENDS:
        ms = res["cold"].get(b)
        if ms is None:
            err = res["errors"].get(b, "")
            print(f"  cold {b:9s} FAIL  {err[:70]}")
            continue
        vals.append(ms)
        print(f"  cold {b:9s} {ms:8.4f} ms   {_metric_str(ms, nb, fl)}")

    if vals:
        best = min(vals)
        res["cold_best"] = best
        if len(vals) > 1:
            spread = (max(vals) - best) / best * 100
            tail = ""
            if spread > 10:
                tail = "  <- event 含 launch 间隔, 短 kernel 以 cupti 为准"
            print(f"  cold best      {best:8.4f} ms   (口径差异 {spread:.1f}%){tail}")

    if res["hot_ms"] is not None:
        ms = res["hot_ms"]
        print(f"  hot  events    {ms:8.4f} ms   {_metric_str(ms, nb, fl)}")


# --------------------------------------------------------------- 编译产物

_SCAN_PATTERNS = [
    ("128b 向量化访存", r"uint4|float4|uint2|float2"),
    ("shared 内存", r"__shared__"),
    ("同步屏障", r"__syncthreads|barrier"),
    ("block 级归约", r"AllReduce|BlockReduce|__reduce"),
    ("warp shuffle", r"shfl"),
    ("矩阵乘指令", r"\bmma\b|wgmma|hmma|dp4a|ldsm"),
    ("异步拷贝", r"cp\.async|memcpy_async|async_copy"),
    ("bank 冲突 padding", r"\]\s*\+\s*[12]\b"),
    ("双缓冲/pipeline", r"num_stages|double_buffer|pipeline"),
]


def source_scan(src: str) -> dict:
    """扫生成代码的特征，替代被禁用的硬件计数器做结构判断。

    盲区：归约的 __syncthreads 在 tl_templates/maca/reduce.h 模板内部，
    生成的 .cu 只有调用点，所以『同步屏障』一项会漏报。
    用 reduction_info() 补这块。
    """
    # 去掉 #include 行，否则 ldsm.h / gemm.h 会被误判成用了矩阵乘指令
    body = re.sub(r"^\s*#include.*$", "", src, flags=re.M)
    return {name: len(re.findall(pat, body)) for name, pat in _SCAN_PATTERNS}


_ALLREDUCE_RE = re.compile(r"AllReduce<\s*[\w:]+\s*,\s*(\d+)\s*,\s*(\d+)")


def reduction_info(src: str) -> list:
    """解析 AllReduce 实例，推算跨 wave 归约轮数（每轮 2 次 __syncthreads）。"""
    out = []
    for m in _ALLREDUCE_RE.finditer(src):
        threads, scale = int(m.group(1)), int(m.group(2))
        off, rounds = threads // 2, 0
        while off >= scale:
            if off >= WAVE:
                rounds += 1
            off //= 2
        out.append((threads, scale, rounds))
    return out


def dump_source(kernel, path: Optional[str] = None, verbose: bool = True) -> str:
    """导出 kernel 的编译产物并扫描特征。"""
    if hasattr(kernel, "get_kernel_source"):
        src = kernel.get_kernel_source()
    elif hasattr(kernel, "kernel_source"):
        src = kernel.kernel_source
    else:
        src = str(kernel)

    if path:
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(src)

    if verbose:
        n = len(src.splitlines())
        print(f"\n[src] {n} 行" + (f" -> {path}" if path else ""))
        for name, cnt in source_scan(src).items():
            print(f"   {'x' if cnt else '.':1s} {name:20s} {cnt}")
        for threads, scale, rounds in reduction_info(src):
            print(f"   * AllReduce threads={threads} scale={scale}"
                  f" -> 跨 wave {rounds} 轮 ({rounds * 2} 次 barrier)")

    return src


# ------------------------------------------------------------------ 环境

def _prop(p, *names, default=-1):
    """沐曦与上游 torch 的属性名不完全一致，容错读取。"""
    for n in names:
        if hasattr(p, n):
            return getattr(p, n)
    return default


def device_report(quiet: bool = False) -> dict:
    """打印本机真实属性，确认没有照搬 CUDA 假设。"""
    p = torch.cuda.get_device_properties(0)
    info = {
        "torch": torch.__version__,
        "torch.version.cuda": torch.version.cuda,      # 假值 11.6
        "arch_list": torch.cuda.get_arch_list(),        # 假值 ['sm_80']
        "capability": torch.cuda.get_device_capability(0),
        "name": torch.cuda.get_device_name(0),
        "warp_size": _prop(p, "warp_size"),
        "sm_count": _prop(p, "multi_processor_count", "multiProcessorCount"),
        "smem_per_block_kb": _prop(p, "shared_memory_per_block") // 1024,
        "smem_optin_kb": _prop(p, "shared_memory_per_block_optin",
                               "shared_memory_per_block_optin",
                               default=0) // 1024,
        "l2_mb": _prop(p, "L2_cache_size", "l2CacheSize", default=0) // (1024 * 1024),
        "regs_per_sm": _prop(p, "regs_per_multiprocessor", default=0),
        "max_threads_per_block": _prop(p, "max_threads_per_block"),
        "max_threads_per_sm": _prop(p, "max_threads_per_multi_processor",
                                    "max_threads_per_multiprocessor"),
        "total_gib": round(_prop(p, "total_memory") / 1024 ** 3, 1),
    }
    if not quiet:
        print("\n== 环境 ==")
        for k, v in info.items():
            print(f"  {k:24s} {v}")
        print("\n== roofline（实测）==")
        print(f"  带宽  {ROOFLINE['bw_gbs']:.0f} GB/s "
              f"(理论 {ROOFLINE['bw_theory_gbs']:.0f}, "
              f"{ROOFLINE['bw_gbs'] / ROOFLINE['bw_theory_gbs'] * 100:.0f}%)")
        print(f"  bf16  {ROOFLINE['bf16_tflops']:.1f} TFLOPS")
    return info


# ------------------------------------------------------- mcTracer + cut_stat

def tracer(cmd: str, *,
           outdir: str = "/data/ltx25/prof/trace",
           tag: Optional[str] = None,
           summarize: bool = True,
           timeout: int = 3600,
           top: int = 20,
           echo: bool = False) -> dict:
    """用 mcTracer 跑一条命令，再交给官方 cut_stat 做逐 kernel 汇总。

    cmd 必须是独立可执行命令行，例如 'python foo.py'。
    """
    os.makedirs(outdir, exist_ok=True)
    tag = tag or time.strftime("run_%m%d_%H%M%S")
    sub = os.path.join(outdir, tag)
    os.makedirs(sub, exist_ok=True)

    # --odname 必须给相对名，绝对路径会被拼坏
    full = f"{MCTRACER} --mctx --odname ./{tag} --name tracer_out {cmd}"
    t0 = time.time()
    p = subprocess.run(full, shell=True, cwd=outdir, capture_output=True,
                       text=True, timeout=timeout)
    dt = time.time() - t0

    jsons = sorted(glob.glob(os.path.join(sub, "tracer_out*.json")))
    if not jsons:                                   # 兜底：有的版本写在 cwd
        jsons = sorted(glob.glob(os.path.join(outdir, "tracer_out*.json")))

    out = {
        "tag": tag, "cmd": full, "seconds": round(dt, 1),
        "rc": p.returncode,
        "json": os.path.normpath(jsons[-1]) if jsons else None,
        "summary": None,
    }
    if echo:
        print(p.stdout[-2000:])
        if p.stderr:
            print("[stderr]", p.stderr[-1000:])

    if summarize and out["json"]:
        out["summary"] = kernel_summary(out["json"], timeout=timeout,
                                        top=top)
    return out


_KERNEL_ROW = re.compile(
    r"^\s*([\d.]+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+"
    r"([\d.]+)\s+([\d.]+)\s{2,}(.+?)\s*$"
)


def _short_kernel(name: str, width: int = 48) -> str:
    """ATen 会把整个模板签名打进 kernel 名，压成可读的一段。"""
    m = re.search(r"at::native::(?:\(anonymous namespace\)::)?([A-Za-z_]\w*)", name)
    if m:
        n = m.group(1)
    else:
        n = name.split("<")[0]
        for pfx in ("void ", "float ", "int ", "static "):
            if n.startswith(pfx):
                n = n[len(pfx):]
    n = n.strip("(: ")
    return n if len(n) <= width else n[: width - 1] + "~"


def _reformat_kernel_txt(txt: str, top: Optional[int] = 20) -> str:
    """把 cut_stat 的宽表改成紧凑可读表，按总耗时降序。"""
    rows = []
    for line in txt.splitlines():
        m = _KERNEL_ROW.match(line)
        if not m:
            continue
        pct, calls, total, _mx, _mn, avg, std, name = m.groups()
        rows.append({
            "pct": float(pct), "calls": int(calls), "total_ns": int(total),
            "avg_ns": float(avg), "std_ns": float(std),
            "name": _short_kernel(name),
        })
    if not rows:
        return txt

    rows.sort(key=lambda r: r["total_ns"], reverse=True)
    grand = sum(r["total_ns"] for r in rows) or 1
    shown = rows[:top] if top else rows

    out = [f"Kernel Summary  ({len(rows)} 类, kernel 合计 {grand / 1e6:.3f} ms)"]
    out.append(f"  {'%kin':>6} {'calls':>6} {'total_ms':>9} {'avg_us':>8} "
               f"{'std_us':>9}  kernel")
    for r in shown:
        out.append(
            f"  {r['pct']:5.1f}% {r['calls']:6d} {r['total_ns'] / 1e6:9.3f} "
            f"{r['avg_ns'] / 1e3:8.2f} {r['std_ns'] / 1e3:9.1f}  {r['name']}"
        )
    if top and len(rows) > top:
        rest = sum(r["total_ns"] for r in rows[top:])
        out.append(f"  {rest / grand * 100:5.1f}% {'':>6s} {rest / 1e6:9.3f} "
                   f"{'':>8s} {'':>9s}  ... 其余 {len(rows) - top} 类")
    return "\n".join(out)


def kernel_summary(json_path: str, timeout: int = 1800,
                   top: Optional[int] = 20) -> str:
    """调 cut_stat 的 mc_gpu_kernel_sum.py，吐出逐 kernel 汇总（已压缩格式）。"""
    script = os.path.join(CUT_STAT_DIR, "mc_gpu_kernel_sum.py")
    if not os.path.isfile(script):
        return f"[cut_stat] 缺失: {script}"

    tmp = tempfile.mkdtemp(prefix="cutstat_")
    env = dict(os.environ, PYTHONPATH=CUT_STAT_DIR)
    # 脚本内部 create_table() 用固定 db 名，必须在独立目录跑
    r = subprocess.run([sys.executable, script, json_path],
                       cwd=tmp, capture_output=True, text=True,
                       timeout=timeout, env=env)
    raw = r.stdout or ""
    if r.returncode != 0 and r.stderr:
        raw += "\n[stderr] " + r.stderr[-800:]
    return _reformat_kernel_txt(raw, top=top)


# --------------------------------------------------------------------- 自检

def demo() -> None:
    device_report()
    print("\n== 自检：两个锚点应复现 roofline ==")

    n = 512 * 1024 * 1024                      # 1 GiB bf16
    a = torch.empty(n, dtype=torch.bfloat16, device="cuda")
    b = torch.empty(n, dtype=torch.bfloat16, device="cuda")
    bench(lambda: b.copy_(a), bytes_moved=2 * n * 2, label="copy 1GiB (r+w)")
    del a, b
    torch.cuda.empty_cache()

    M = 4096
    A = torch.randn(M, M, dtype=torch.bfloat16, device="cuda")
    B = torch.randn(M, M, dtype=torch.bfloat16, device="cuda")
    bench(lambda: A @ B, flops=2 * M ** 3, label="mm 4096^3 bf16")

    print("\n== 参照 ==")
    print(f"  copy  应≈ 1428 GB/s (torch copy_) / "
          f"{ROOFLINE['bw_gbs']:.0f} (TileLang copy)")
    print(f"  mm    应≈ {ROOFLINE['bf16_tflops']:.0f} TFLOPS")


def main(argv: list) -> int:
    what = argv[1] if len(argv) > 1 else "info"
    if what == "info":
        device_report()
    elif what == "demo":
        demo()
    elif what == "trace":
        if len(argv) < 3:
            print("usage: bench.py trace '<command>' [tag]")
            return 2
        r = tracer(argv[2], tag=argv[3] if len(argv) > 3 else None, echo=True)
        print(f"\n[trace] rc={r['rc']} {r['seconds']}s -> {r['json']}")
        if r["summary"]:
            print(r["summary"])
    else:
        print(__doc__)
        print("commands: info | demo | trace '<cmd>' [tag]")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
