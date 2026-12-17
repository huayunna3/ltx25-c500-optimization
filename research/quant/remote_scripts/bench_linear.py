import math, sys, time
import torch
import torch.nn.functional as F
sys.path.insert(0, "/data/test/quant")
from quant_linear import Int8ConvRotLinear, build_hadamard

torch.set_grad_enabled(False)
dev = "cuda"


def bench(fn, warm=3, rep=10):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(rep): fn()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) / rep


def err_stats(y, ref):
    yf, rf = y.float(), ref.float()
    diff = (yf - rf).abs()
    rel = (diff.norm() / rf.norm().clamp(min=1e-12)).item()
    cos = F.cosine_similarity(yf.flatten(), rf.flatten(), dim=0).item()
    return f"rel={rel:.4f} cos={cos:.5f} max={diff.max().item():.4f} mae={diff.mean().item():.4f} ref_rms={rf.pow(2).mean().sqrt().item():.3f}"

# accuracy: proper no-rot vs convrot variants
print("=== accuracy (N=4096,K=4096,M=2048,outlier channels x8) ===", flush=True)
torch.manual_seed(0)
N, K, M = 4096, 4096, 2048
w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.02
b = torch.randn(N, device=dev, dtype=torch.bfloat16) * 0.02
x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
out_ch = torch.randperm(K, device=dev)[:16]
x[:, out_ch] *= 8.0
ref = F.linear(x, w, b)
for tag, gs, mse in [("norot", None, False), ("rot64", 64, False), ("rot256", 256, False), ("rot256-mse", 256, True)]:
    lin = Int8ConvRotLinear(w, b, group_size=gs, mse_clip=mse)
    y = lin.forward(x)
    print(f"{tag:12s} {err_stats(y, ref)}", flush=True)

print("\n=== full linear speed (Triton quant/dequant) ===", flush=True)
shapes = [
    ("qkv_fused 12288x4096 M=6144", 6144, 12288, 4096),
    ("video_qkv 4096x4096 M=6144", 6144, 4096, 4096),
    ("video_ff_up 16384x4096 M=6144", 6144, 16384, 4096),
    ("video_ff_dn 4096x16384 M=6144", 6144, 4096, 16384),
    ("video_ff_up 16384x4096 M=12288", 12288, 16384, 4096),
    ("video_ff_dn 4096x16384 M=12288", 12288, 4096, 16384),
    ("audio_qkv 2048x2048 M=126", 126, 2048, 2048),
    ("audio_ff_up 8192x2048 M=126", 126, 8192, 2048),
    ("a2v 2048x4096 M=6144", 6144, 2048, 4096),
    ("v2a 2048x2048 M=126", 126, 2048, 2048),
    ("a2v_k 2048x2048 M=126", 126, 2048, 2048),
]
for name, M, N, K in shapes:
    w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.02
    b = torch.randn(N, device=dev, dtype=torch.bfloat16) * 0.02
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    lin = Int8ConvRotLinear(w, b, group_size=256)
    ms_bf = bench(lambda: F.linear(x, w, b))
    ms_q = bench(lambda: lin.forward(x))
    flops = 2 * M * N * K
    print(f"{name:34s} bf16 {ms_bf:8.2f}ms ({flops/ms_bf/1e9:5.1f}TF) | int8 {ms_q:8.2f}ms (x{ms_bf/ms_q:4.2f})", flush=True)

# verify forward matches reference within error for larger shape
print("\n=== check 6144x4096x4096 error ===", flush=True)
w = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16) * 0.02
b = torch.randn(4096, device=dev, dtype=torch.bfloat16) * 0.02
x = torch.randn(6144, 4096, device=dev, dtype=torch.bfloat16)
lin = Int8ConvRotLinear(w, b, group_size=256)
print(err_stats(lin.forward(x), F.linear(x, w, b)), flush=True)
