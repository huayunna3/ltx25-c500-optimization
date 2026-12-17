"""INT8-ConvRot feasibility probe for MetaX C500.
- _int_mm shape/layout support
- Hadamard group-256 W8A8 linear accuracy vs BF16
- microbench on real LTX-2.5 DiT linear shapes
"""
import time, math, json, sys
import torch
import torch.nn.functional as F

torch.set_grad_enabled(False)
dev = "cuda"
print("torch", torch.__version__, torch.cuda.get_device_name(0), flush=True)


def build_hadamard(n, dtype=torch.float32, device=dev):
    h = torch.ones((1, 1), dtype=dtype, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    h = h / math.sqrt(n)
    return h.contiguous()


H256 = build_hadamard(256)
print("H256 bf16 exact roundtrip:", torch.equal(H256.bfloat16().float(), H256), flush=True)


def rotate_last(x, H):
    g = H.shape[0]
    sh = x.shape
    x2 = x.reshape(-1, sh[-1] // g, g)
    y = torch.matmul(x2, H.to(x.dtype))
    return y.reshape(sh)


# ---------- 1. _int_mm support ----------
print("\n=== _int_mm shape support ===", flush=True)
def try_int_mm(M, K, N, layout="wT"):
    a = torch.randint(-127, 127, (M, K), device=dev, dtype=torch.int8)
    if layout == "wT":
        w = torch.randint(-127, 127, (N, K), device=dev, dtype=torch.int8)
        b = w.t()
    else:
        b = torch.randint(-127, 127, (K, N), device=dev, dtype=torch.int8)
    try:
        c = torch._int_mm(a, b)
        torch.cuda.synchronize()
        # correctness spot check on small
        ok_ref = True
        if M * N <= 2_000_000:
            if layout == "wT":
                ref = (a.float() @ b.float())
            else:
                ref = (a.float() @ b.float())
            ok_ref = torch.equal(c.float(), ref) if False else ((c.float() - ref).abs().max().item() < 1e-3)
        return True, tuple(c.shape), str(c.dtype), ok_ref
    except Exception as e:
        return False, None, f"{type(e).__name__}: {str(e)[:120]}", False

for M in [1, 2, 7, 8, 15, 16, 63, 64, 126, 127, 128, 256, 1000, 3072, 6144]:
    r = try_int_mm(M, 4096, 4096, "wT")
    print(f"M={M:5d} p=fp16>=7.5/wT -> {r}", flush=True)
print("layout variant KxN contig M=128:", try_int_mm(128, 4096, 4096, "kn"), flush=True)


# ---------- 2. INT8 ConvRot linear ----------
class Int8ConvRotLinear:
    def __init__(self, w_bf16, bias=None, H=H256, mse_clip=False):
        # w_bf16: [N, K]
        self.N, self.K = w_bf16.shape
        self.use_rot = (self.K % H.shape[0] == 0)
        w = w_bf16.float()
        if self.use_rot:
            w = rotate_last(w, H)
        absmax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-30)
        if not mse_clip:
            scale = absmax / 127.0
            q = (w / scale).round().clamp(-128, 127)
        else:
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
        # store transposed [K, N] contiguous for _int_mm? test both
        self.q_w_nk = q.to(torch.int8).contiguous()           # [N,K]
        self.q_w_kn = self.q_w_nk.t().contiguous()            # [K,N]
        self.scale = scale.float().contiguous()               # [N,1]
        self.bias = None if bias is None else bias.float()

    def forward(self, x, mode="fp32act"):
        sh = x.shape
        x2 = x.reshape(-1, sh[-1])
        M = x2.shape[0]
        if self.use_rot:
            xr = rotate_last(x2, H256)  # bf16 matmul
        else:
            xr = x2
        if mode == "fp32act":
            xf = xr.float()
            xs = xf.abs().amax(dim=1, keepdim=True).clamp(min=1e-30) / 127.0
            xq = (xf / xs).round().clamp(-128, 127).to(torch.int8)
            acc = torch._int_mm(xq, self.q_w_nk.t())
            y = acc.float() * xs * self.scale.t()
            if self.bias is not None:
                y = y + self.bias
            y = y.to(x.dtype)
        elif mode == "bf16act":
            # quantize in bf16 domain with fp32 scale
            absmax = xr.abs().amax(dim=1, keepdim=True).float().clamp(min=1e-30)
            xs = absmax / 127.0
            s_bf = xs.to(x.dtype).clamp(min=1e-30)
            xq = (xr / s_bf).round().clamp(-128, 127).to(torch.int8)
            acc = torch._int_mm(xq, self.q_w_nk.t())
            y = acc.float() * (xs * self.scale.t())
            if self.bias is not None:
                y = y + self.bias
            y = y.to(x.dtype)
        elif mode == "kn":
            xf = xr.float()
            xs = xf.abs().amax(dim=1, keepdim=True).clamp(min=1e-30) / 127.0
            xq = (xf / xs).round().clamp(-128, 127).to(torch.int8)
            acc = torch._int_mm(xq.contiguous(), self.q_w_kn)
            y = acc.float() * xs * self.scale.t()
            if self.bias is not None:
                y = y + self.bias
            y = y.to(x.dtype)
        return y.reshape(*sh[:-1], self.N)


def err_stats(y, ref):
    yf, rf = y.float(), ref.float()
    diff = (yf - rf).abs()
    rel = diff.norm() / rf.norm().clamp(min=1e-12)
    cos = F.cosine_similarity(yf.flatten(), rf.flatten(), dim=0)
    return dict(max=diff.max().item(), mean=diff.mean().item(), rel=rel.item(), cos=cos.item(),
                ref_rms=rf.pow(2).mean().sqrt().item())


print("\n=== accuracy on realistic-scale random layer (N=4096,K=4096,M=2048) ===", flush=True)
torch.manual_seed(0)
N, K, M = 4096, 4096, 2048
# simulate transformer weights ~ std 0.02 (gpt-ish) and activations with outliers
w = (torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.02)
b = (torch.randn(N, device=dev, dtype=torch.bfloat16) * 0.02)
x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
# add outliers on a few channels
out_ch = torch.randperm(K, device=dev)[:16]
x[:, out_ch] *= 8.0
ref = F.linear(x, w, b)
print("BF16 ref rms", ref.float().pow(2).mean().sqrt().item(), flush=True)
for tag, rot, mse in [("int8-norot", False, False), ("int8-convrot", True, False), ("int8-convrot-mseclip", True, True)]:
    t0 = time.time()
    lin = Int8ConvRotLinear(w, b, H=H256, mse_clip=mse)
    if not rot:
        lin.use_rot = False
    tq = time.time() - t0
    y = lin.forward(x, "fp32act")
    es = err_stats(y, ref)
    print(f"{tag:24s} quant={tq:5.2f}s  {es}", flush=True)


# ---------- 3. microbench on DiT linear shapes ----------
def bench(fn, warm=3, rep=10):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    ev0.record()
    for _ in range(rep): fn()
    ev1.record(); torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / rep

print("\n=== microbench: BF16 F.linear vs INT8-ConvRot (warm, ms) ===", flush=True)
shapes = [
    ("video_qkv 4096x4096 M=6144", 6144, 4096, 4096),
    ("video_qkv 4096x4096 M=12288", 12288, 4096, 4096),
    ("video_ff_up 16384x4096 M=6144", 6144, 16384, 4096),
    ("video_ff_up 16384x4096 M=12288", 12288, 16384, 4096),
    ("video_ff_dn 4096x16384 M=6144", 6144, 4096, 16384),
    ("video_ff_dn 4096x16384 M=12288", 12288, 4096, 16384),
    ("audio_qkv 2048x2048 M=126", 126, 2048, 2048),
    ("audio_ff_up 8192x2048 M=126", 126, 8192, 2048),
    ("audio_ff_dn 2048x8192 M=126", 126, 2048, 8192),
    ("a2v 2048x4096 M=6144", 6144, 2048, 4096),
    ("v2a 2048x2048 M=126", 126, 2048, 2048),
]
for name, M, N, K in shapes:
    w = (torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.02)
    b = (torch.randn(N, device=dev, dtype=torch.bfloat16) * 0.02)
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    lin = Int8ConvRotLinear(w, b, H=H256)
    ms_bf = bench(lambda: F.linear(x, w, b))
    ms_i32 = bench(lambda: lin.forward(x, "fp32act"))
    ms_ibf = bench(lambda: lin.forward(x, "bf16act"))
    flops = 2 * M * N * K
    print(f"{name:34s} bf16 {ms_bf:8.2f}ms ({flops/ms_bf/1e9:5.1f}TF) | int8_fp32a {ms_i32:8.2f}ms (x{ms_bf/ms_i32:4.2f}) | int8_bf16a {ms_ibf:8.2f}ms (x{ms_bf/ms_ibf:4.2f})", flush=True)

# breakdown for one shape
print("\n=== breakdown 6144x4096x4096 ===", flush=True)
M, N, K = 6144, 4096, 4096
w = (torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.02)
x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
lin = Int8ConvRotLinear(w, None, H=H256)
def step_rot():
    return rotate_last(x, H256)
xr = step_rot()
def step_quant():
    xf = xr.float(); xs = xf.abs().amax(dim=1, keepdim=True).clamp(min=1e-30) / 127.0
    xq = (xf / xs).round().clamp(-128, 127).to(torch.int8)
    return xq, xs
xq, xs = step_quant()
acc = torch._int_mm(xq, lin.q_w_nk.t())
def step_deq():
    y = acc.float() * xs * lin.scale.t()
    return y.to(torch.bfloat16)
print("rotate_ms", bench(step_rot), "quant_ms", bench(step_quant), flush=True)
print("gemm_ms", bench(lambda: torch._int_mm(xq, lin.q_w_nk.t())), "deq_ms", bench(step_deq), flush=True)
print("gemm_kn_ms", bench(lambda: torch._int_mm(xq.contiguous(), lin.q_w_kn)), flush=True)
print("done", flush=True)
