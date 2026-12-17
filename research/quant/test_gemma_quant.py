import os, sys, time, torch, torch.nn.functional as F
sys.path.insert(0, "/data/ltx25/ltxops")
import int8_convrot_patch as patch
from transformers import AutoTokenizer, Gemma4UnifiedForConditionalGeneration

torch.set_grad_enabled(False)
MODEL = "/data/ltx25/models/LTX-2.5-Diffusers"
tok = AutoTokenizer.from_pretrained(MODEL + "/tokenizer", local_files_only=True)
t0 = time.time()
model = Gemma4UnifiedForConditionalGeneration.from_pretrained(
    MODEL + "/text_encoder", torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True, local_files_only=True,
).to("cuda").eval()
torch.cuda.synchronize()
print(f"load {time.time()-t0:.1f}s alloc={torch.cuda.memory_allocated()/2**30:.2f}GiB", flush=True)

prompt = "A red fox in fresh snow at sunrise, warm rim light, 35mm film grain"
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
bos = tok.bos_token_id
enc = tok(prompt, padding=False, truncation=True, max_length=128, return_tensors=None)
ids = enc.input_ids
if not ids or ids[0] != bos:
    ids = [bos, *ids][:128]
inp = tok.pad({"input_ids": [ids]}, padding="max_length", max_length=128,
              return_tensors="pt", return_attention_mask=True)
input_ids = inp.input_ids.to("cuda")
am = inp.attention_mask.to("cuda")
print("tokens", int(am.sum().item()), "shape", tuple(input_ids.shape), flush=True)

def run():
    out = model(input_ids=input_ids, attention_mask=am, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    return torch.stack(hs, dim=-1).flatten(2, 3)

def bench(fn, n=3):
    fn(); torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(n): fn()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) / n

ref = run().clone()
torch.cuda.synchronize()
ms_bf = bench(run, 3)
print(f"BF16 out={tuple(ref.shape)} dtype={ref.dtype} forward={ms_bf:.2f}ms alloc={torch.cuda.memory_allocated()/2**30:.2f}GiB", flush=True)

t0 = time.time()
patch._quantize_gemma_model(model, 256)
torch.cuda.synchronize()
print(f"quantize {time.time()-t0:.2f}s alloc={torch.cuda.memory_allocated()/2**30:.2f}GiB", flush=True)

outq = run()
torch.cuda.synchronize()
ms_q = bench(run, 3)
d = (outq.float() - ref.float())
rel = (d.norm() / ref.float().norm().clamp(min=1e-12)).item()
cos = F.cosine_similarity(outq.float().flatten(), ref.float().flatten(), dim=0).item()
print(f"INT8 out={tuple(outq.shape)} dtype={outq.dtype} forward={ms_q:.2f}ms (x{ms_bf/ms_q:.2f}) rel={rel:.5f} cos={cos:.6f} maxdiff={d.abs().max().item():.4f} ref_rms={ref.float().pow(2).mean().sqrt().item():.4f}", flush=True)
print(f"free={torch.cuda.mem_get_info()[0]/2**30:.2f}GiB", flush=True)
