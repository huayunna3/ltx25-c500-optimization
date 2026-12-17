export PATH=/usr/bin:/bin:/opt/conda/bin:$PATH
MODE=$1
TAG=${2:-cold}
LOG=/data/ltx25/logs/serve_allgpu_conv_${MODE}.log
cd /data/test/quant
PROMPT='A red fox in fresh snow at sunrise, warm rim light, 35mm film grain'
echo "=== $MODE 1280x704 10s $TAG ==="
/opt/conda/bin/python gen_video.py 1280x704 241 1234 /data/test/quant/allgpu_${MODE}_1280x704_10s_${TAG}.mp4 http://127.0.0.1:8188/generate "$PROMPT" 2>&1
grep -aE 'diffusion_engine_exec_time_s|postprocess_time_s|serving_time_to_first_output_ms' $LOG | tail -3
grep -aE 'Traceback|out of memory|OutOfMemory|CUDA error' $LOG | tail -4
curl -s -m 3 -o /dev/null -w 'models=%{http_code}\n' http://127.0.0.1:8098/v1/models
grep -E 'VmRSS|VmHWM' /proc/$(cat /data/ltx25/logs/serve.pid)/status 2>/dev/null
