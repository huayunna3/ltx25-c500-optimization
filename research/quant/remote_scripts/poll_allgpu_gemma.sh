export PATH=/usr/bin:/bin:/opt/conda/bin:$PATH
MODE=${1:-full}
LOG=/data/ltx25/logs/serve_allgpu_gemma_${MODE}.log
for i in $(seq 1 45); do
  st=$(curl -s -o /dev/null -w '%{http_code}' -m 3 http://127.0.0.1:8098/v1/models 2>/dev/null || true)
  if [ "$st" = "200" ]; then echo "READY after ${i}x3s"; break; fi
  if ! kill -0 $(cat /data/ltx25/logs/serve.pid) 2>/dev/null; then echo "PROCESS DIED"; break; fi
  sleep 3
done
echo "mode=$MODE http=$st pid=$(cat /data/ltx25/logs/serve.pid)"
grep -aE "Building quantization|Loading weights took|Model loading took|Model runner: Model loaded|SWAP_|GEMMA_|Traceback|Error|Exception|out of memory|OOM" $LOG /data/ltx25/logs/int8_convrot.log 2>/dev/null | tail -15
echo "quant_dit_layers=$(grep -c '^QUANT ' /data/ltx25/logs/int8_convrot.log 2>/dev/null || echo 0)"
mx-smi 2>/dev/null | sed -n '8,24p'
