export PATH=/usr/bin:/bin:/opt/conda/bin:$PATH
MODE=$1
LOG=/data/ltx25/logs/serve_allgpu_gemma_${MODE}.log
cd /data/test/quant
PROMPT='A red fox in fresh snow at sunrise, warm rim light, 35mm film grain'
echo "mode=$MODE gemma_quant=$(grep -c '^GEMMA_QUANT' /data/ltx25/logs/int8_convrot.log) dit_quant=$(grep -c '^QUANT ' /data/ltx25/logs/int8_convrot.log)"
for spec in "768x512 121 5s cold" "768x512 121 5s warm" "768x512 241 10s cold" "768x512 241 10s warm"; do
  set -- $spec
  RES=$1; FR=$2; DUR=$3; TAG=$4
  echo "=== $RES $DUR $TAG ==="
  /opt/conda/bin/python gen_video.py $RES $FR 1234 /data/test/quant/allgpu_gemma_${MODE}_${RES}_${DUR}_${TAG}.mp4 http://127.0.0.1:8188/generate "$PROMPT" 2>&1
  grep -aE 'diffusion_engine_exec_time_s|postprocess_time_s|serving_time_to_first_output_ms' $LOG | tail -3
  grep -aE 'Traceback|out of memory|OutOfMemory' $LOG | tail -2
done
echo "--- smi after ---"
mx-smi 2>/dev/null | sed -n '8,24p'
