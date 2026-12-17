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

    class DiffusionInt8ConvRotConfig(QuantizationConfig):
        def __init__(
            self,
            block_start: int = 2,
            block_end: int = 45,
            group_size: int = 256,
            ignored_layers: list[str] | None = None,
            activation_scheme: str = "dynamic",
            is_checkpoint_int8_serialized: bool = False,
            **kwargs,
        ):
            super().__init__()
            self.block_start = int(block_start)
            self.block_end = int(block_end)
            self.group_size = int(group_size)
            self.ignored_layers = ignored_layers or []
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
            tail = ".".join(parts[2:])
            for pat in self.ignored_layers:
                if pat and (pat in tail or pat in prefix):
                    return False
            return True

    return DiffusionInt8ConvRotConfig, Int8ConvRotOnlineLinearMethod


def _apply():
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


if __name__ == "__main__":
    print("int8_convrot_patch syntax ok")
