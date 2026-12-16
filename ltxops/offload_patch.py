"""LTX-2.5 在 64 GiB 单卡上的部署优化补丁（不改 site-packages）。

两个独立开关（文件存在即启用）：
  /data/ltx25/ltxops/ENABLE_OVERLAP_SWAP   -> 把 SequentialOffloadHook.pre_forward 的
      D2H 与 H2D 改成按字节分 8 轮的双流交错拷贝（PCIe 两个方向并发，显存峰值不增）
  /data/ltx25/ltxops/ENABLE_TIMERS         -> 只读计时，把阶段耗时写到 /data/ltx25/logs/phase.log

导入方式：PYTHONPATH=/data/ltx25/ltxops/.. 由 sitecustomize.py 自动调用
"""
from __future__ import annotations

import os

_DIR = os.path.dirname(os.path.abspath(__file__))
FLAG_OVERLAP = os.path.join(_DIR, "ENABLE_OVERLAP_SWAP")
FLAG_TIMERS = os.path.join(_DIR, "ENABLE_TIMERS")
LOG = os.path.join(_DIR, "..", "logs", "phase.log")

_ST = {"applied": False, "s1": None, "s2": None}


def _logline(msg):
    try:
        with open(LOG, "a") as f:
            f.write(msg + "\n")
    except Exception:
        pass


def _apply():
    import time

    import torch
    import vllm_omni.diffusion.models.ltx2.ltx2_runtime as rt
    from vllm_omni.diffusion.offloader import sequential_backend as sb
    from vllm_omni.platforms import current_omni_platform

    timers = os.path.exists(FLAG_TIMERS)
    overlap = os.path.exists(FLAG_OVERLAP)
    if not timers and not overlap:
        return

    if timers:
        f = open(LOG, "a", buffering=1)
        pid = os.getpid()

        def wrap(cls, name, label, extra=None):
            orig = getattr(cls, name, None)
            if orig is None or getattr(orig, "_timed", False):
                return

            def w(*a, **k):
                self = a[0] if a else None
                w0 = time.perf_counter()
                torch.cuda.synchronize()
                w1 = time.perf_counter()
                r = orig(*a, **k)
                w2 = time.perf_counter()
                torch.cuda.synchronize()
                w3 = time.perf_counter()
                try:
                    tag = extra(self, a[1:], k) if extra else ""
                except Exception:
                    tag = ""
                f.write(f"{pid}\t{label}\t{tag}\t{(w3 - w0) * 1e3:.1f}\t"
                        f"sync_in={(w1 - w0) * 1e3:.1f}\tsync_out={(w3 - w2) * 1e3:.1f}\n")
                return r

            w._timed = True
            setattr(cls, name, w)

        def _name(s, a, k):
            return type(a[0]).__name__ if a else ""

        wrap(rt.LTXRuntime, "_forward_request", "TOTAL")
        wrap(rt.LTXRuntime, "run_phase", "PHASE",
             extra=lambda s, a, k: str(getattr(a[0], "name", type(a[0]).__name__)) if a else "")
        wrap(rt.LTXRuntime, "_denoise_step", "STEP")
        wrap(rt.LTXRuntime, "_predict_noise_for_step", "PREDICT")
        wrap(rt.LTXRuntime, "decode_phase", "DECODE")
        wrap(sb.SequentialOffloadHook, "_to_gpu", "TO_GPU", extra=_name)
        wrap(sb.SequentialOffloadHook, "_to_cpu", "TO_CPU", extra=_name)

    def _interleaved_swap(hook, module):
        dev = hook.device
        # O(1) 早退：看首个参数在哪个设备，避免稳态下每步全量扫 3899 个参数（~33 ms/步）
        need_off = []
        for t in hook.offload_targets:
            try:
                if next(t.parameters()).data.device.type != "cpu":
                    need_off.append(t)
            except StopIteration:
                pass
        try:
            if next(module.parameters()).data.device == dev:
                return False
        except StopIteration:
            return False
        if not need_off:
            return False
        off, on = [], []
        for t in need_off:
            for p in t.parameters():
                if p.data.device.type != "cpu":
                    off.append(p)
            for b in t.buffers():
                if b.device.type != "cpu":
                    off.append(b)
        for p in module.parameters():
            if p.data.device != dev:
                on.append(p)
        for b in module.buffers():
            if b.device != dev:
                on.append(b)
        if not off or not on:
            return False

        if _ST["s1"] is None:
            _ST["s1"] = torch.cuda.Stream()
            _ST["s2"] = torch.cuda.Stream()
        s1, s2 = _ST["s1"], _ST["s2"]
        cur = torch.cuda.current_stream()
        s1.wait_stream(cur)
        s2.wait_stream(cur)

        def nb(t):
            return t.numel() * t.element_size()

        rounds = 8
        off_per = sum(nb(p) for p in off) / rounds
        on_per = sum(nb(p) for p in on) / rounds
        oi = ni = 0
        pending_on = []
        for _ in range(rounds):
            acc = 0
            chunk = []
            while oi < len(off) and acc < off_per:
                chunk.append(off[oi]); acc += nb(off[oi]); oi += 1
            pairs = []
            for p in chunk:
                dst = torch.empty(p.data.shape, dtype=p.data.dtype, pin_memory=True)
                with torch.cuda.stream(s1):
                    dst.copy_(p.data, non_blocking=True)
                pairs.append((p, dst))
            if pairs:
                s1.synchronize()
                for p, dst in pairs:
                    p.data = dst
            acc = 0
            chunk2 = []
            while ni < len(on) and acc < on_per:
                chunk2.append(on[ni]); acc += nb(on[ni]); ni += 1
            for p in chunk2:
                with torch.cuda.stream(s2):
                    g = p.data.to(dev, non_blocking=True)
                pending_on.append((p, g))
        s2.synchronize()
        for p, g in pending_on:
            p.data = g
            try:
                g.record_stream(cur)
            except Exception:
                pass
        return True

    orig_pre = sb.SequentialOffloadHook.pre_forward
    if getattr(orig_pre, "_ltx_patched", False):
        return

    if timers:
        def pre_forward(self, module, *args, **kwargs):
            t0 = time.perf_counter()
            if overlap and _interleaved_swap(self, module):
                current_omni_platform.synchronize()
                f.write(f"{pid}\tSEG\t{type(module).__name__}\t"
                        f"interleaved tot={(time.perf_counter() - t0) * 1e3:.1f}\n")
                return args, kwargs
            for target in self.offload_targets:
                self._to_cpu(target)
            t1 = time.perf_counter()
            self._to_gpu(module)
            t2 = time.perf_counter()
            current_omni_platform.synchronize()
            t3 = time.perf_counter()
            try:
                _ = current_omni_platform.get_free_memory() / 1024 / 1024 / 1024
            except Exception:
                pass
            t4 = time.perf_counter()
            f.write(f"{pid}\tSEG\t{type(module).__name__}\t"
                    f"targets={(t1 - t0) * 1e3:.1f} load={(t2 - t1) * 1e3:.1f} "
                    f"sync={(t3 - t2) * 1e3:.1f} dbg={(t4 - t3) * 1e3:.1f} "
                    f"tot={(t4 - t0) * 1e3:.1f}\n")
            return args, kwargs
    else:
        def pre_forward(self, module, *args, **kwargs):
            if overlap and _interleaved_swap(self, module):
                current_omni_platform.synchronize()
                return args, kwargs
            for target in self.offload_targets:
                self._to_cpu(target)
            self._to_gpu(module)
            current_omni_platform.synchronize()
            return args, kwargs

    pre_forward._ltx_patched = True
    sb.SequentialOffloadHook.pre_forward = pre_forward
    _ST["applied"] = True
    _logline(f"APPLIED\tpid={os.getpid()}\toverlap={overlap}\ttimers={timers}")
