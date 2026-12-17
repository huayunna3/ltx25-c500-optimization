"""INT8 ConvRot (W8A8, group-256 Hadamard rotation) for LTX-2.5 DiT on MetaX C500.

Plugs into vllm-omni's online-quant pipeline as a custom quantization method
"int8_convrot".  Uses vllm-omni's LazyWeightMixin (meta-device just-in-time
materialization + offload_after_quant) and replaces weights with:
  - weight: int8 [N, K] (rows = output features, W_rot = W @ H along K groups of 256)
  - weight_scale: fp32 [N, 1]
Runtime forward (bf16 activations):
  x_rot = x @ H (group-256 normalized Hadamard, bf16)
  per-token absmax dynamic int8 quant (Triton)
  acc = torch._int_mm(x_q, weight.t())  # int32
  y = acc * x_scale[:,None] * weight_scale[None,:] + bias  (Triton fused dequant/bias)

Flag: /data/ltx25/ltxops/ENABLE_INT8_CONVROT_DIT
"""
from __future__ import annotations

import math
import os
import time

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_DIR = os.path.dirname(os.path.abspath(__file__))
FLAG = os.path.join(_DIR, "ENABLE_INT8_CONVROT_DIT")
LOG = os.path.join(_DIR, "..", "logs", "int8_convrot.log")
LOG_ON = os.path.join(_DIR, "ENABLE_INT8_CONVROT_LOG")
NO_SWAP_FLAG = os.path.join(_DIR, "DISABLE_INT8_GEMMA_SWAP")

_applied = False
_H_CACHE: dict[tuple[int, int, torch.dtype], torch.Tensor] = {}
_S = {"layers": 0, "start": None}


def _log(msg: str) -> None:
    try:
        with open(LOG, "a") as f:
            f.write(msg + "\n")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Triton kernels
# ---------------------------------------------------------------------------
@triton.jit
def _quant_row_kernel(X, XQ, XS, M, K, BLOCK_K: tl.constexpr):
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
def _dequant_kernel(ACC, XS, WS, BIAS, OUT, M, N, HAS_BIAS: tl.constexpr,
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


def _build_hadamard(n: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=dtype, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / math.sqrt(n)).contiguous()


def _get_hadamard(group_size: int, device: torch.device) -> torch.Tensor:
    key = (group_size, device.index if device.index is not None else -1, torch.bfloat16)
    h = _H_CACHE.get(key)
    if h is None:
        h = _build_hadamard(group_size, torch.float32, device).to(torch.bfloat16).contiguous()
        _H_CACHE[key] = h
    return h


def _quant_act(xr: torch.Tensor):
    M, K = xr.shape
    xq = torch.empty((M, K), device=xr.device, dtype=torch.int8)
    xs = torch.empty((M,), device=xr.device, dtype=torch.float32)
    _quant_row_kernel[(M,)](xr, xq, xs, M, K, BLOCK_K=1024, num_warps=4)
    return xq, xs


def _dequant_out(acc: torch.Tensor, xs: torch.Tensor, ws: torch.Tensor, bias):
    M, N = acc.shape
    out = torch.empty((M, N), device=acc.device, dtype=torch.bfloat16)
    ws_flat = ws.reshape(-1)
    bias_flat = bias.reshape(-1) if bias is not None else ws_flat
    BM, BN = 64, 64
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _dequant_kernel[grid](acc, xs, ws_flat, bias_flat, out, M, N,
                          HAS_BIAS=bias is not None,
                          BLOCK_M=BM, BLOCK_N=BN, num_warps=4)
    return out


# ---------------------------------------------------------------------------
# Quantize one BF16 weight matrix [N, K] -> int8 [N, K] + fp32 scale [N, 1]
# ---------------------------------------------------------------------------
@torch.no_grad()
def quantize_weight_convrot(w: torch.Tensor, group_size: int = 256):
    N, K = w.shape
    assert K % group_size == 0, f"K={K} not divisible by group_size={group_size}"
    H = _get_hadamard(group_size, w.device)
    wb = w.to(torch.bfloat16)
    # rotate each row in groups of group_size: W' = W @ H
    wr = (wb.reshape(-1, group_size) @ H).reshape(N, K)
    wf = wr.float()
    scale = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-30) / 127.0
    q = (wf / scale).round().clamp(-128, 127).to(torch.int8)
    return q.contiguous(), scale.contiguous()


class Int8ConvRotLinearModule(torch.nn.Module):
    """Standalone nn.Linear replacement (used for Gemma text encoder)."""

    def __init__(self, linear: torch.nn.Linear, group_size: int = 256):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.group_size = int(group_size)
        q, scale = quantize_weight_convrot(linear.weight.detach(), self.group_size)
        self.weight = torch.nn.Parameter(q, requires_grad=False)
        self.weight_scale = torch.nn.Parameter(scale, requires_grad=False)
        if linear.bias is not None:
            self.bias = torch.nn.Parameter(linear.bias.detach().to(torch.bfloat16), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sh = x.shape
        x2 = x.reshape(-1, sh[-1])
        orig_dtype = x2.dtype
        if x2.dtype != torch.bfloat16:
            x2 = x2.to(torch.bfloat16)
        g = self.group_size
        H = _get_hadamard(g, x2.device)
        xr = (x2.reshape(-1, g) @ H).reshape(x2.shape)
        M = xr.shape[0]
        N, K = self.weight.shape
        if M > 16:
            xq, xs = _quant_act(xr)
            acc = torch._int_mm(xq, self.weight.t())
            y = _dequant_out(acc, xs, self.weight_scale, self.bias)
        else:
            wf = (self.weight.float() * self.weight_scale).to(torch.bfloat16)
            y = F.linear(xr, wf, self.bias.to(torch.bfloat16) if self.bias is not None else None)
        if orig_dtype != torch.bfloat16:
            y = y.to(orig_dtype)
        return y.reshape(*sh[:-1], N)


@torch.no_grad()
def _quantize_gemma_model(te, group_size: int = 256):
    """Replace Gemma4 text encoder language-model linears with INT8 ConvRot modules."""
    if te is None:
        _log("GEMMA_QUANT_SKIP no text_encoder")
        return None
    import torch.nn as nn

    t0 = time.perf_counter()
    names = []
    for name, mod in te.named_modules():
        if isinstance(mod, nn.Linear) and ".language_model.layers." in name:
            names.append(name)
    elems = 0
    for name in names:
        parent_name, _, child = name.rpartition(".")
        parent = te.get_submodule(parent_name)
        old = getattr(parent, child)
        if old.in_features % group_size != 0 or old.out_features < 8:
            continue
        elems += old.weight.numel()
        setattr(parent, child, Int8ConvRotLinearModule(old, group_size))
        del old
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    bf16_gib = elems * 2 / 2 ** 30
    int8_gib = elems / 2 ** 30
    _log(
        f"GEMMA_QUANT layers={len(names)} elems={elems/1e9:.4f}B "
        f"bf16={bf16_gib:.2f}GiB int8={int8_gib:.2f}GiB saved={bf16_gib-int8_gib:.2f}GiB "
        f"ms={(time.perf_counter()-t0)*1e3:.1f}"
    )
    return {"layers": len(names), "elems": elems}


# ---------------------------------------------------------------------------
# vllm-omni quantization method / config
# ---------------------------------------------------------------------------
def _make_method_classes():
    from vllm.model_executor.layers.linear import LinearMethodBase, UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
    from vllm.model_executor.model_loader.weight_utils import initialize_single_dummy_weight
    from vllm.model_executor.parameter import ModelWeightParameter
    from vllm.model_executor.utils import replace_parameter
    from vllm_omni.quantization.int8_config import DiffusionInt8Config, LazyWeightMixin
    from vllm_omni.quantization._copy_missing_attrs import copy_missing_attrs

    class Int8ConvRotOnlineLinearMethod(LazyWeightMixin, LinearMethodBase):
        """Online INT8 ConvRot W8A8 linear method (bf16 -> int8 at load time)."""

        uses_meta_device = True
        supports_offload_after_quant = True

        def __init__(self, quant_config):
            self.quant_config = quant_config
            self.out_dtype = torch.get_default_dtype()
            self.group_size = int(getattr(quant_config, "group_size", 256))
            self._offload_after_quant = False

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            if getattr(layer, "_already_called_process_weights_after_loading", False):
                return
            if layer.weight.device == torch.device("meta"):
                weight = ModelWeightParameter(
                    data=torch.empty_like(layer.weight, device=layer._load_device),
                    input_dim=1,
                    output_dim=0,
                    weight_loader=layer.weight.weight_loader,
                )
                copy_missing_attrs(layer.weight, weight)
                layer.register_parameter("weight", weight)
                initialize_single_dummy_weight(layer.weight)

            w = layer.weight
            t0 = time.perf_counter()
            q, scale = quantize_weight_convrot(w, self.group_size)
            replace_parameter(layer, "weight", torch.nn.Parameter(q, requires_grad=False))
            replace_parameter(layer, "weight_scale", torch.nn.Parameter(scale, requires_grad=False))
            layer._already_called_process_weights_after_loading = True
            _S["layers"] += 1
            if os.path.exists(LOG_ON):
                _log(f"QUANT {getattr(layer, 'prefix', '?')} {tuple(q.shape)} "
                     f"{scale.numel()} rows {torch.cuda.is_available() and w.device.type=='cuda'} "
                     f"{(time.perf_counter()-t0)*1e3:.1f}ms")
            # release the BF16 source early (when still referenced by caller it will be freed on return)
            if w.device.type == "cuda":
                del w
                torch.cuda.empty_cache()

        def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias=None) -> torch.Tensor:
            w = layer.weight
            if w.device != x.device:
                w = w.to(x.device)
            ws = layer.weight_scale
            if ws.device != x.device:
                ws = ws.to(x.device)
            if bias is not None and bias.device != x.device:
                bias = bias.to(x.device)
            sh = x.shape
            x2 = x.reshape(-1, sh[-1])
            if x2.dtype != torch.bfloat16:
                x2 = x2.to(torch.bfloat16)
            g = self.group_size
            H = _get_hadamard(g, x2.device)
            xr = (x2.reshape(-1, g) @ H).reshape(x2.shape)
            M = xr.shape[0]
            N, K = w.shape
            if M > 16:
                xq, xs = _quant_act(xr)
                acc = torch._int_mm(xq, w.t())
                y = _dequant_out(acc, xs, ws, bias)
            else:
                wf = (w.float() * ws).to(torch.bfloat16)
                y = F.linear(xr, wf, bias.to(torch.bfloat16) if bias is not None else None)
            if x.dtype != torch.bfloat16:
                y = y.to(x.dtype)
            return y.reshape(*sh[:-1], N)

    # Per-token GEMMs called with small M (audio tokens aT=126/251, text tokens TL=128).
    # BF16 is faster than W8A8 there (single GEMM vs 4 kernels) and keeps audio / KV
    # projections in high precision (sensitivity islands).
    SMALL_M_SUFFIXES = (
        ".audio_attn1.to_q", ".audio_attn1.to_k", ".audio_attn1.to_v", ".audio_attn1.to_out.0",
        ".audio_attn2.to_q", ".audio_attn2.to_k", ".audio_attn2.to_v", ".audio_attn2.to_out.0",
        ".audio_ff.net.0.proj", ".audio_ff.net.2",
        ".audio_to_video_attn.to_k", ".audio_to_video_attn.to_v",
        ".video_to_audio_attn.to_q", ".video_to_audio_attn.to_out.0",
        ".attn2.to_k", ".attn2.to_v",
    )

    class DiffusionInt8ConvRotConfig(QuantizationConfig):
        def __init__(
            self,
            block_start: int = 2,
            block_end: int = 45,
            group_size: int = 256,
            ignored_layers: list[str] | None = None,
            keep_small_m_bf16: bool = True,
            quantize_gemma: bool = False,
            activation_scheme: str = "dynamic",
            is_checkpoint_int8_serialized: bool = False,
            **kwargs,
        ):
            super().__init__()
            self.block_start = int(block_start)
            self.block_end = int(block_end)
            self.group_size = int(group_size)
            self.ignored_layers = ignored_layers or []
            self.keep_small_m_bf16 = bool(keep_small_m_bf16)
            self.quantize_gemma = bool(quantize_gemma)
            self.activation_scheme = activation_scheme
            self.is_checkpoint_int8_serialized = is_checkpoint_int8_serialized

        @classmethod
        def get_name(cls) -> str:
            return "int8_convrot"

        @classmethod
        def get_supported_act_dtypes(cls):
            return [torch.bfloat16, torch.float16]

        @classmethod
        def get_min_capability(cls) -> int:
            return 80

        @classmethod
        def get_config_filenames(cls):
            return []

        @classmethod
        def from_config(cls, config):
            cfg = dict(config)
            cfg.pop("quant_method", None)
            cfg.pop("method", None)
            return cls(**cfg)

        def get_quant_method(self, layer: torch.nn.Module, prefix: str):
            from vllm.model_executor.layers.linear import LinearBase
            if not isinstance(layer, LinearBase):
                return None
            if self._is_target(prefix):
                return Int8ConvRotOnlineLinearMethod(self)
            return UnquantizedLinearMethod()

        def _is_target(self, prefix: str) -> bool:
            if not prefix:
                return False
            parts = prefix.split(".")
            if len(parts) < 3 or parts[0] != "transformer_blocks":
                return False
            try:
                idx = int(parts[1])
            except ValueError:
                return False
            if not (self.block_start <= idx <= self.block_end):
                return False
            if self.keep_small_m_bf16 and any(prefix.endswith(suf) for suf in SMALL_M_SUFFIXES):
                return False
            for pat in self.ignored_layers:
                if pat and (pat in prefix):
                    return False
            return True

    return DiffusionInt8ConvRotConfig, Int8ConvRotOnlineLinearMethod


def _iter_tensors(mod):
    for p in mod.parameters():
        yield p
    for b in mod.buffers():
        yield b


def _install_gemma_swap(pipeline):
    """Keep DiT/connectors/VAEs resident on GPU; swap only Gemma to CPU pinned.

    Called after model weights are loaded on GPU (enable_cpu_offload=false).
    Frees ~22.3 GiB for DiT / DiffVAE activations; per request only one Gemma
    H2D (~0.47 s) remains.
    """
    if os.path.exists(NO_SWAP_FLAG):
        _log("SWAP_SKIP DISABLE_INT8_GEMMA_SWAP flag present (all weights stay on GPU)")
        return
    te = getattr(pipeline, "text_encoder", None)
    con = getattr(pipeline, "connectors", None)
    dit = getattr(pipeline, "transformer", None)
    if te is None or con is None or dit is None:
        _log("SWAP_SKIP missing components")
        return
    if getattr(te, "_int8_gemma_swap", False):
        return
    t0 = time.perf_counter()
    backups = {}

    def ensure_backup(t):
        key = id(t)
        bk = backups.get(key)
        if bk is not None:
            return bk
        src = t.data
        if src.device.type == "cuda":
            try:
                dst = torch.empty(src.shape, dtype=src.dtype, device="cpu", pin_memory=True)
                dst.copy_(src, non_blocking=False)
                torch.cuda.synchronize()
            except Exception:
                dst = src.detach().to("cpu").contiguous()
                try:
                    dst = dst.pin_memory()
                except Exception:
                    pass
        else:
            dst = src
        backups[key] = dst
        t.data = dst
        return dst

    state = {"on_gpu": False}

    def load_gemma():
        if state["on_gpu"]:
            return
        t_start = time.perf_counter()
        nbytes = 0
        for t in _iter_tensors(te):
            bk = backups.get(id(t))
            if bk is None:
                bk = ensure_backup(t)
            t.data = bk.to(torch.device("cuda:0"), non_blocking=False)
            nbytes += t.data.numel() * t.data.element_size()
        torch.cuda.synchronize()
        state["on_gpu"] = True
        _log(f"GEMMA_LOAD n={nbytes/2**30:.2f}G ms={(time.perf_counter()-t_start)*1e3:.1f}")

    def release_gemma():
        if not state["on_gpu"]:
            return
        for t in _iter_tensors(te):
            bk = backups.get(id(t))
            if bk is not None:
                t.data = bk
        state["on_gpu"] = False

    def gemma_pre(module, args):
        load_gemma()

    def conn_pre(module, args):
        release_gemma()

    def dit_pre(module, args):
        release_gemma()

    # create CPU pinned backup and offload Gemma immediately after loading
    for t in _iter_tensors(te):
        ensure_backup(t)
    state["on_gpu"] = False
    te.register_forward_pre_hook(gemma_pre)
    con.register_forward_pre_hook(conn_pre)
    dit.register_forward_pre_hook(dit_pre)
    te._int8_gemma_swap = True
    _log(f"GEMMA_SWAP_INSTALLED offloaded_ms={(time.perf_counter()-t0)*1e3:.1f} tensors={len(backups)}")


def _patch_loader():
    """Fix custom_pipeline + online-quant construction on CUDA.

    vllm-omni's custom_pipeline branch builds the model on CPU then calls
    model.to(target_device), which fails with LazyWeightMixin's meta params and
    also pins layer._load_device to CPU.  Build under torch.device(target_device)
    instead so meta params capture the CUDA load device and no .to() is needed.
    Also install the Gemma CPU-pinned swap after loading.
    """
    import vllm_omni.diffusion.model_loader.diffusers_loader as dl

    orig_init = dl.DiffusersPipelineLoader._init_from_load_format
    if not getattr(orig_init, "_int8_convrot_patched", False):
        def patched_init(self, load_format, target_device, custom_pipeline_name=None, is_hsdp=False):
            qc = getattr(self, "quant_config", None)
            if load_format == "custom_pipeline" and qc is not None and qc.get_name() == "int8_convrot" and not is_hsdp:
                model_cls = dl._resolve_custom_pipeline_cls(custom_pipeline_name)
                with dl.set_current_diffusion_config(self.od_config):
                    with torch.device(target_device):
                        model = model_cls(od_config=self.od_config)
                return model
            return orig_init(self, load_format, target_device, custom_pipeline_name, is_hsdp)

        patched_init._int8_convrot_patched = True
        dl.DiffusersPipelineLoader._init_from_load_format = patched_init

    orig_load = dl.DiffusersPipelineLoader.load_model
    if not getattr(orig_load, "_int8_convrot_patched", False):
        def patched_load(self, *args, **kwargs):
            model = orig_load(self, *args, **kwargs)
            try:
                qc = getattr(self, "quant_config", None)
                if qc is not None and qc.get_name() == "int8_convrot":
                    if getattr(qc, "quantize_gemma", False):
                        _quantize_gemma_model(getattr(model, "text_encoder", None),
                                              int(getattr(qc, "group_size", 256)))
                    _install_gemma_swap(model)
            except Exception:
                import traceback
                _log("SWAP_INSTALL_FAIL " + traceback.format_exc().replace("\n", " | "))
                raise
            return model

        patched_load._int8_convrot_patched = True
        dl.DiffusersPipelineLoader.load_model = patched_load


def _apply():
    """Register the custom quant config builder (safe early during factory import)."""
    global _applied
    if _applied:
        return
    if not os.path.exists(FLAG):
        _log(f"SKIP pid={os.getpid()} flag=False")
        _applied = True
        return
    try:
        from vllm_omni.quantization import factory as qf

        Config, Method = _make_method_classes()

        def _build(**kw):
            return Config(**kw)

        qf.register_quantization_override("int8_convrot", _build)
        _applied = True
        _log(f"APPLIED pid={os.getpid()} method=int8_convrot")
    except Exception:
        import traceback
        _log("APPLY_FAIL " + traceback.format_exc().replace("\n", " | "))
        raise


def _patch_loader_if_needed():
    if not os.path.exists(FLAG):
        return
    try:
        _patch_loader()
    except Exception:
        import traceback
        _log("LOADER_PATCH_FAIL " + traceback.format_exc().replace("\n", " | "))


if __name__ == "__main__":
    print("int8_convrot_patch syntax ok")
