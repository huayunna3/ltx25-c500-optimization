export MACA_PATH=/opt/maca MACA_HOME=/opt/maca
export PATH=/opt/maca/mxgpu_llvm/bin:/opt/maca/bin:/opt/conda/bin:/usr/local/bin:/usr/bin:/bin:$PATH
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/lib64:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib:/opt/maca/mxshmem/lib:${LD_LIBRARY_PATH:-}
export CUDA_PATH=/opt/maca/tools/cu-bridge
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR=/data/ltx25/cache/triton
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [ -f /data/ltx25/logs/serve.pid ]; then
  pid=$(cat /data/ltx25/logs/serve.pid 2>/dev/null || true)
  if [ -n "${pid:-}" ] && kill -0 "$pid" 2>/dev/null; then kill -TERM "$pid" 2>/dev/null || true; sleep 2; kill -KILL "$pid" 2>/dev/null || true; fi
fi
for p in $(ps -eo pid,comm | awk '$2 ~ /vllm/ {print $1}'); do kill -9 "$p" 2>/dev/null || true; done
sleep 2
cd /data/test/quant
/opt/conda/bin/python test_gemma_quant.py 2>&1 | tail -40
