import sys, time, json, httpx

prompt = "A fox is walking in the snow, with heavy snow falling, gradually approaching the camera"
size = sys.argv[1] if len(sys.argv) > 1 else "768x512"
frames = int(sys.argv[2]) if len(sys.argv) > 2 else 121
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1234
out = sys.argv[4] if len(sys.argv) > 4 else "/data/test/quant/ref.mp4"
url = sys.argv[5] if len(sys.argv) > 5 else "http://127.0.0.1:8188/generate"
pr = sys.argv[6] if len(sys.argv) > 6 else prompt

fields = {"prompt": pr, "size": size, "num_frames": frames, "seed": seed}
client = httpx.Client(timeout=httpx.Timeout(1800.0, connect=10.0))
t0 = time.perf_counter()
r = client.post(url, json=fields)
dt = time.perf_counter() - t0
print(f"size={size} frames={frames} seed={seed} status={r.status_code} wall={dt:.2f}s bytes={len(r.content)}", flush=True)
if r.status_code == 200:
    with open(out, "wb") as f:
        f.write(r.content)
    print("saved", out, flush=True)
else:
    print(r.text[:1000], flush=True)
    sys.exit(1)
