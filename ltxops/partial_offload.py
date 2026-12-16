"""LTX-2.5 部分 DiT offload + 永久 CPU pinned 备份原型（不改 site-packages）。

思路：
  - Gemma + connectors 在 CPU 永久保留 pinned 备份；GPU 副本用完通过 p.data 指回 CPU
    释放（不产生 D2H）。
  - DiT 只把前 N 个 transformer block 做 CPU 备份：文本阶段释放它们的 GPU 副本给
    Gemma/connectors 让位，DiT 阶段再从 CPU 备份 H2D 回来；其余 DiT block/参数常驻 GPU。
  - VAE/audio_vae/vocoder 暂时保持常驻 GPU。

开关：/data/ltx25/ltxops/ENABLE_PARTIAL_OFFLOAD 存在时生效；
block 数：/data/ltx25/ltxops/PARTIAL_BLOCKS 内容（默认 10）。
日志：/data/ltx25/logs/partial.log
"""
import os
import time

_DIR = os.path.dirname(os.path.abspath(__file__))
FLAG = os.path.join(_DIR, "ENABLE_PARTIAL_OFFLOAD")
NBLK_FILE = os.path.join(_DIR, "PARTIAL_BLOCKS")
LOG = os.path.join(_DIR, "..", "logs", "partial.log")
_applied = False
_S = {}


def _log(msg):
    try:
        with open(LOG, "a") as f:
            f.write(msg + "\n")
    except Exception:
        pass


def _mem_str():
    try:
        import torch
        free, total = torch.cuda.mem_get_info()
        alloc = torch.cuda.memory_allocated()
        return f"free={free/2**30:.2f}G alloc={alloc/2**30:.2f}G"
    except Exception:
        return "mem=?"


def _iter_tensors(mod):
    for p in mod.parameters():
        yield p
    for b in mod.buffers():
        yield b


def _apply():
    global _applied
    if _applied:
        return
    if not os.path.exists(FLAG):
        _log(f"SKIP pid={os.getpid()} flag=False")
        _applied = True
        return
    try:
        nblk = int(open(NBLK_FILE).read().strip())
    except Exception:
        nblk = 10

    import torch
    from vllm_omni.diffusion.offloader import sequential_backend as sb

    orig_pre = sb.SequentialOffloadHook.pre_forward
    if getattr(orig_pre, "_partial_patched", False):
        _applied = True
        return

    _S.update(
        {
            "backups": {},
            "nblk": nblk,
            "dit_ready": False,
            "pid": os.getpid(),
        }
    )

    def _ensure_backup(t):
        key = id(t)
        bk = _S["backups"].get(key)
        if bk is not None:
            return bk
        src = t.data
        try:
            dst = torch.empty(src.shape, dtype=src.dtype, device="cpu", pin_memory=True)
            if src.device.type == "cpu":
                dst.copy_(src)
            else:
                dst.copy_(src, non_blocking=False)
                torch.cuda.synchronize()
        except Exception:
            dst = src.detach().to("cpu").contiguous()
            try:
                dst = dst.pin_memory()
            except Exception:
                pass
        _S["backups"][key] = dst
        return dst

    def _load_cpu_backup(mod):
        """从 CPU 备份 H2D 恢复模块；没有备份且已在 GPU 则跳过。"""
        nbytes = 0
        for t in _iter_tensors(mod):
            bk = _S["backups"].get(id(t))
            if bk is None:
                continue
            if t.data.device.type != "cuda":
                t.data = bk.to(torch.device("cuda:0"), non_blocking=False)
                nbytes += bk.numel() * bk.element_size()
        return nbytes

    def _release_to_cpu(mod):
        """把模块 GPU 副本切回 CPU 备份（必要时首次创建备份）。"""
        nbytes = 0
        created = 0
        for t in _iter_tensors(mod):
            if t.data.device.type == "cuda":
                had = id(t) in _S["backups"]
                bk = _ensure_backup(t)
                if not had:
                    created += 1
                t.data = bk
                nbytes += bk.numel() * bk.element_size()
        return nbytes, created

    def _subset_blocks(dit):
        blocks = getattr(dit, "transformer_blocks", None)
        if blocks is None:
            return []
        n = min(_S["nblk"], len(blocks))
        return list(blocks[:n])

    def _release_dit_subset(dit):
        nbytes = 0
        for blk in _subset_blocks(dit):
            for t in _iter_tensors(blk):
                if t.data.device.type == "cuda":
                    bk = _ensure_backup(t)
                    t.data = bk
                    nbytes += bk.numel() * bk.element_size()
        _S["dit_ready"] = False
        return nbytes

    def _load_dit(dit):
        t0 = time.perf_counter()
        # 1) 确保前 nblk 个 block 有 CPU pinned 备份（首次从 CPU 权重复制）
        created = 0
        for blk in _subset_blocks(dit):
            for t in _iter_tensors(blk):
                if id(t) not in _S["backups"]:
                    _ensure_backup(t)
                    created += 1
        # 2) 常驻 block（没有备份的）从当前 CPU 搬到 GPU；有备份的从备份 H2D
        nbytes_res = 0
        nbytes_bk = 0
        for t in _iter_tensors(dit):
            bk = _S["backups"].get(id(t))
            if bk is None:
                if t.data.device.type != "cuda":
                    t.data = t.data.to(torch.device("cuda:0"), non_blocking=False)
                    nbytes_res += t.data.numel() * t.data.element_size()
            else:
                if t.data.device.type != "cuda":
                    t.data = bk.to(torch.device("cuda:0"), non_blocking=False)
                    nbytes_bk += bk.numel() * bk.element_size()
        _S["dit_ready"] = True
        dt = (time.perf_counter() - t0) * 1e3
        _log(
            f"LOAD_DIT\tpid={_S['pid']}\t{nblk=}\tcreated={created}\t"
            f"h2d_res={nbytes_res/2**30:.2f}G\th2d_bk={nbytes_bk/2**30:.2f}G\t"
            f"ms={dt:.1f}\t{_mem_str()}"
        )

    def pre_forward(self, module, *args, **kwargs):
        name = type(module).__name__
        try:
            if name.startswith("Gemma"):
                # 文本编码开始：释放少量 DiT block，恢复 Gemma
                _S["gemma"] = module
                t0 = time.perf_counter()
                rel = 0
                # DiT 是 encoder hook 的 offload_targets 之一
                for tgt in self.offload_targets:
                    tn = type(tgt).__name__
                    if "Transformer" in tn:
                        if _S["dit_ready"]:
                            rel = _release_dit_subset(tgt)
                nb = _load_cpu_backup(module)
                dt = (time.perf_counter() - t0) * 1e3
                _log(
                    f"GEMMA_IN\tpid={_S['pid']}\trel_dit={rel/2**30:.2f}G\t"
                    f"h2d={nb/2**30:.2f}G\tms={dt:.1f}\t{_mem_str()}"
                )
                return args, kwargs

            if "Connectors" in name:
                # Gemma forward 已结束：释放 Gemma，加载 connectors
                t0 = time.perf_counter()
                rel_gemma = 0
                gem = _S.get("gemma")
                if gem is not None:
                    b, c = _release_to_cpu(gem)
                    rel_gemma += b
                # 也确保 DiT 子集已释放（若 Gemma 阶段没释放）
                for tgt in self.offload_targets:
                    if "Transformer" in type(tgt).__name__ and _S["dit_ready"]:
                        _release_dit_subset(tgt)
                nb = _load_cpu_backup(module)
                dt = (time.perf_counter() - t0) * 1e3
                _log(
                    f"CONN_IN\tpid={_S['pid']}\trel_gemma={rel_gemma/2**30:.2f}G\t"
                    f"h2d={nb/2**30:.2f}G\tms={dt:.1f}\t{_mem_str()}"
                )
                return args, kwargs

            if "Transformer" in name:
                # 每个去噪 step 都会进来；稳态早退 O(1)
                if _S["dit_ready"]:
                    return args, kwargs
                if getattr(self, "_ltx_fallback", False):
                    return orig_pre(self, module, *args, **kwargs)
                t0 = time.perf_counter()
                rel_enc = 0
                # 释放所有 encoder targets（Gemma/connectors）到 CPU 备份
                for tgt in self.offload_targets:
                    b, c = _release_to_cpu(tgt)
                    rel_enc += b
                _load_dit(module)
                dt = (time.perf_counter() - t0) * 1e3
                _log(
                    f"DI T_IN\tpid={_S['pid']}\trel_enc={rel_enc/2**30:.2f}G\t"
                    f"outer_ms={dt:.1f}\t{_mem_str()}"
                )
                return args, kwargs

            # 未知模块：走原实现
            return orig_pre(self, module, *args, **kwargs)
        except Exception:
            try:
                import traceback
                _log("PF_FAIL " + traceback.format_exc().replace("\n", " | "))
            except Exception:
                pass
            raise

    pre_forward._partial_patched = True
    sb.SequentialOffloadHook.pre_forward = pre_forward
    _applied = True
    _log(f"APPLIED\tpid={os.getpid()}\tnblk={nblk}\tflag={os.path.exists(FLAG)}")


if __name__ == "__main__":
    print("partial_offload module syntax ok")
