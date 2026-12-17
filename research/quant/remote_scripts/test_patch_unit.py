"""Unit test: custom int8_convrot quant method on real vllm Linear layers."""
import os, sys, time
import torch
import torch.nn.functional as F

sys.path.insert(0, "/data/test/quant")
# emulate sitecustomize flag / registration
os.makedirs("/data/test/quant/flagtest", exist_ok=True)
os.environ.setdefault("MACA_PATH", "/opt/maca")
import int8_convrot_patch as patch
patch.FLAG = "/data/test/quant/ENABLE_INT8_CONVROT_DIT"
open(patch.FLAG, "w").close()
patch._apply()

from vllm_omni.quantization.factory import build_quant_config
cfg = build_quant_config({"method": "int8_convrot"})
print("built config:", type(cfg).__name__, cfg.get_name(), cfg.block_start, cfg.block_end, cfg.group_size, flush=True)

import vllm_omni  # noqa
import vllm_omni_metax  # noqa
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import init_distributed_environment, initialize_model_parallel
init_distributed_environment(world_size=1, rank=0, local_rank=0,
                             distributed_init_method="tcp://127.0.0.1:29512", backend="gloo")
from vllm.model_executor.layers.linear import ColumnParallelLinear, QKVParallelLinear

torch.set_default_dtype(torch.bfloat16)
torch.manual_seed(0)
with set_current_vllm_config(VllmConfig()):
    initialize_model_parallel(tensor_model_parallel_size=1)

    def test_layer(prefix, N, K, bias=True):
        torch.manual_seed(42)
        w = (torch.randn(N, K, dtype=torch.bfloat16) * 0.02)
        b = (torch.randn(N, dtype=torch.bfloat16) * 0.02) if bias else None
        with torch.device("cuda"):
            layer = ColumnParallelLinear(K, N, bias=bias, gather_output=False,
                                         return_bias=False, quant_config=cfg, prefix=prefix)
        print(prefix, "method:", type(layer.quant_method).__name__, "weight device/dtype:",
              layer.weight.device, layer.weight.dtype, "is_meta:", layer.weight.is_meta, flush=True)
        # load weight the same way the loader does: param.weight_loader(param, tensor)
        layer.weight.weight_loader(layer.weight, w) if hasattr(layer.weight, "weight_loader") else None
        if bias:
            layer.bias.weight_loader(layer.bias, b) if hasattr(layer.bias, "weight_loader") else layer.bias.data.copy_(b)
        torch.cuda.synchronize()
        print("  after load: weight", layer.weight.dtype, tuple(layer.weight.shape), layer.weight.device,
              "scale", getattr(layer, "weight_scale", None).shape if hasattr(layer, "weight_scale") else None,
              "processed:", getattr(layer, "_already_called_process_weights_after_loading", False), flush=True)
        x = torch.randn(2048, K, device="cuda", dtype=torch.bfloat16)
        # reference uses original w,b
        wc = w.cuda(); bc = b.cuda() if bias else None
        ref = F.linear(x, wc, bc)
        y = layer(x)
        if isinstance(y, tuple):
            y = y[0]
        yf, rf = y.float(), ref.float()
        rel = ((yf - rf).norm() / rf.norm().clamp(min=1e-12)).item()
        cos = F.cosine_similarity(yf.flatten(), rf.flatten(), dim=0).item()
        print(f"  forward shape={tuple(y.shape)} dtype={y.dtype} rel={rel:.4f} cos={cos:.5f} "
              f"maxdiff={(yf-rf).abs().max().item():.4f}", flush=True)

    # target layer in blocks 2-45
    test_layer("transformer_blocks.2.attn2.to_q", 4096, 4096, bias=True)
    # non-target: block 0
    test_layer("transformer_blocks.0.attn2.to_q", 4096, 4096, bias=True)
    # non-target: root proj
    test_layer("proj_in", 128, 128, bias=True)

    # fused QKV in block 5
    prefix = "transformer_blocks.5.attn1.to_qkv"
    torch.manual_seed(7)
    D = 4096
    wq = torch.randn(D, D, dtype=torch.bfloat16) * 0.02
    wk = torch.randn(D, D, dtype=torch.bfloat16) * 0.02
    wv = torch.randn(D, D, dtype=torch.bfloat16) * 0.02
    bq = torch.randn(D, dtype=torch.bfloat16) * 0.02
    bk = torch.randn(D, dtype=torch.bfloat16) * 0.02
    bv = torch.randn(D, dtype=torch.bfloat16) * 0.02
    with torch.device("cuda"):
        layer = QKVParallelLinear(hidden_size=D, head_size=128, total_num_heads=32,
                                  bias=True, return_bias=True, quant_config=cfg, prefix=prefix)
    print(prefix, "method:", type(layer.quant_method).__name__, "is_meta:", layer.weight.is_meta, flush=True)
    for shard, wt, bt in [("q", wq, bq), ("k", wk, bk), ("v", wv, bv)]:
        layer.weight.weight_loader(layer.weight, wt, shard)
        layer.bias.weight_loader(layer.bias, bt, shard)
    torch.cuda.synchronize()
    print("  after load: weight", layer.weight.dtype, tuple(layer.weight.shape), "scale",
          layer.weight_scale.shape, "processed:", getattr(layer, "_already_called_process_weights_after_loading", False), flush=True)
    x = torch.randn(2048, D, device="cuda", dtype=torch.bfloat16)
    wcat = torch.cat([wq, wk, wv], 0).cuda(); bcat = torch.cat([bq, bk, bv], 0).cuda()
    ref = F.linear(x, wcat, bcat)
    out = layer(x)
    if isinstance(out, tuple):
        out = out[0]
    rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
    cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
    print(f"  forward shape={tuple(out.shape)} dtype={out.dtype} rel={rel:.4f} cos={cos:.5f}", flush=True)

print("unit test done", flush=True)
