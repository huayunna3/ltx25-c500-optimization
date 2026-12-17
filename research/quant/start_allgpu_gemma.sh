#!/bin/bash
# Start INT8-ConvRot DiT + INT8-ConvRot Gemma + Conv VAE, all weights GPU-resident
# Usage: start_allgpu_gemma.sh <full|mixed>
set -u
MODE=${1:-full}
case "$MODE" in
  full) SMALL_BF16=false ;;
  mixed) SMALL_BF16=true ;;
  *) echo "usage: $0 full|mixed"; exit 1 ;;
esac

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

cp /data/ltx25/ltx25.conv_bak.yaml /data/ltx25/ltx25.yaml
rm -f /data/ltx25/ltxops/ENABLE_DIFFVAE_NA
rm -f /data/ltx25/ltxops/ENABLE_PARTIAL_OFFLOAD
touch /data/ltx25/ltxops/ENABLE_INT8_CONVROT_DIT
touch /data/ltx25/ltxops/ENABLE_SEQLEN_BUCKET
touch /data/ltx25/ltxops/DISABLE_INT8_GEMMA_SWAP
rm -f /data/ltx25/ltxops/ENABLE_TIMERS

export LTX_OD_KWARGS_JSON="{
  \"extras\": {\"ltx2_use_conv_vae\": true},
  \"vae_use_tiling\": true,
  \"enable_cpu_offload\": false,
  \"diffusion_compile_dynamic\": false,
  \"quantization_config\": {\"method\": \"int8_convrot\", \"keep_small_m_bf16\": ${SMALL_BF16}, \"quantize_gemma\": true},
  \"custom_pipeline_args\": {\"pipeline_class\": \"vllm_omni.diffusion.models.ltx2.pipeline_ltx2.LTX2DistilledOneStagePipeline\"}
}"

cd /data/ltx25
LOG=/data/ltx25/logs/serve_allgpu_gemma_${MODE}.log
rm -f logs/int8_convrot.log "$LOG"
nohup /opt/conda/bin/vllm serve /data/ltx25/models/LTX-2.5-Diffusers \
  --omni --deploy-config /data/ltx25/ltx25.yaml \
  --host 127.0.0.1 --port 8098 > "$LOG" 2>&1 &
echo $! > logs/serve.pid
echo "started mode=$MODE pid=$(cat logs/serve.pid) log=$LOG"
