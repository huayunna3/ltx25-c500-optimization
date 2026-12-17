import math, time, sys
import torch
import torch.nn.functional as F
sys.path.insert(0, "/data/test/quant")
from quant_kernels import quant_act, dequant_out

torch.set_grad_enabled(False)
dev = "cuda"
print("torch", torch.__version__, flush=True)


def build_hadamard(n, dtype=torch.float32, device=dev):
    h = torch.ones((1, 1), dtype=dtype, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / math.sqrt(n)).contiguous()

H = build_hadamard(256)
H_bf = H.bfloat16()

def rotate_mat(x, Hm):
    g = Hm.shape[0]
    K = x.shape[-1]
    x2 = x.reshape(-1, g)
    return (x2 @ Hm).reshape(x.shape)

def rotate_flat(x, Hm):
    # flatten [M*(K/g), g] @ H^T
    g = Hm.shape[0]
    sh = x.shape
    x2 = x.reshape(-1, g)
    return (x2 @ Hm).reshape(sh)

def bench(fn, warm=3, rep=10):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    ev0.record()
    for _ in range(rep): fn()
    ev1.record(); torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / rep

# rotation variants
for M, K in [(6144, 4096), (6144, 16384), (126, 2048)]:
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    t0 = bench(lambda: rotate_mat(x, H_bf))
    t1 = bench(lambda: rotate_flat(x, H_bf))
    # 16x16 decomposition: x [M, K/256, 16,16] -> ... just test simple H16 matmul twice
    H16 = build_hadamard(16).bfloat16()
    def rot16():
        g = 16
        y = x.reshape(-1, 16, 16)
        y = torch.matmul(y, H16).reshape(-1, 16)
        y = torch.matmul(y, H16.t()).reshape(x.shape)
        return y
    t2 = bench(rot16)
    print(f"rot M={M} K={K}: 2d_mat {t0:.3f}ms flat {t1:.3f}ms h16x2 {t2:.3f}ms", flush=True)

# quant/dequant kernels bench
for M, K, N in [(6144, 4096, 4096), (6144, 4096, 16384), (6144, 16384, 4096), (126, 2048, 2048), (12288, 4096, 16384)]:
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    xr = rotate_mat(x, H_bf)
    xq = torch.empty((M, K), device=dev, dtype=torch.int8)
    xs = torch.empty((M,), device=dev, dtype=torch.float32)
    tq = bench(lambda: quant_act(xr))
    acc = torch.randint(0, 1000000, (M, N), device=dev, dtype=torch.int32)
    ws = torch.rand(N, 1, device=dev, dtype=torch.float32)
    bias = torch.randn(N, device=dev, dtype=torch.bfloat16)
    td = bench(lambda: dequant_out(acc, xs, ws, bias))
    tdn = bench(lambda: dequant_out(acc, xs, ws, None))
    # reference torch dequant
    def torch_deq():
        return (acc.float() * xs[:, None] * ws.t() + bias.float()).to(torch.bfloat16)
    tdt = bench(torch_deq)
    print(f"quant M={M} K={K}: triton {tq:.3f}ms | dequant M={M} N={N}: triton {td:.3f}ms (nobias {tdn:.3f}) torch {tdt:.3f}ms", flush=True)
