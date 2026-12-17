#!/bin/bash
# Restore baseline BF16 + DiffVAE + v5 service (partial_offload 10)
set -u
export MACA_PATH=/opt/maca MACA_HOME=/opt/maca
export PATH=/opt/maca/mxgpu_llvm/bin:/opt/maca/bin:/opt/conda/bin:/usr/local/bin:/usr/bin:/bin:$PATH
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/lib64:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib:/opt/maca/mxshmem/lib:${LD_LIBRARY_PATH:-}
export CUDA_PATH=/opt/maca/tools/cu-bridge
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TILELANG_CACHE_DIR=/data/ltx25/cache/tilelang
export TRITON_CACHE_DIR=/data/ltx25/cache/triton
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH=/data/ltx25/ltxops

if [ -f /data/ltx25/logs/serve.pid ]; then
  pid=$(cat /data/ltx25/logs/serve.pid 2>/dev/null || true)
  if [ -n "${pid:-}" ] && kill -0 "$pid" 2>/dev/null; then
    kill -TERM "$pid" 2>/dev/null || true
    for i in $(seq 1 25); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -KILL "$pid" 2>/dev/null || true
  fi
fi
for p in $(ps -eo pid,comm | awk '$2 ~ /vllm/ {print $1}'); do
  kill -9 "$p" 2>/dev/null || true
done
sleep 2

rm -f /data/ltx25/ltxops/ENABLE_INT8_CONVROT_DIT
touch /data/ltx25/ltxops/ENABLE_DIFFVAE_NA
touch /data/ltx25/ltxops/ENABLE_PARTIAL_OFFLOAD
touch /data/ltx25/ltxops/ENABLE_SEQLEN_BUCKET
echo 10 > /data/ltx25/ltxops/PARTIAL_BLOCKS
rm -f /data/ltx25/ltxops/ENABLE_TIMERS

export LTX_OD_KWARGS_JSON='{
  "extras": {"ltx2_use_conv_vae": false},
  "vae_use_tiling": true,
  "enable_cpu_offload": true,
  "diffusion_compile_dynamic": false,
  "custom_pipeline_args": {"pipeline_class": "vllm_omni.diffusion.models.ltx2.pipeline_ltx2.LTX2DistilledOneStagePipeline"}
}'

cd /data/ltx25
nohup /opt/conda/bin/vllm serve /data/ltx25/models/LTX-2.5-Diffusers \
  --omni --deploy-config /data/ltx25/ltx25.yaml \
  --host 127.0.0.1 --port 8098 > logs/serve_diffvae.log 2>&1 &
echo $! > logs/serve.pid
echo "started baseline pid=$(cat logs/serve.pid)"
