export PATH=/usr/bin:/bin:/opt/conda/bin:$PATH
LOG=/data/ltx25/logs/serve_int8_conv.log
for i in $(seq 1 30); do
  st=$(curl -s -o /dev/null -w '%{http_code}' -m 3 http://127.0.0.1:8098/v1/models 2>/dev/null || true)
  if [ "$st" = "200" ]; then echo "READY after ${i}x3s"; break; fi
  if ! kill -0 $(cat /data/ltx25/logs/serve.pid) 2>/dev/null; then echo "PROCESS DIED"; break; fi
  sleep 3
done
echo "http=$st pid=$(cat /data/ltx25/logs/serve.pid)"
echo "--- key lines ---"
grep -aE "Building quantization|Loading weights took|Model loading took|Model runner: Model loaded|Model runner: transformer configured|GEMMA_SWAP|Traceback|Error|Exception|out of memory|OOM" $LOG | tail -20
echo "--- int8 log tail ---"
tail -5 /data/ltx25/logs/int8_convrot.log 2>/dev/null
echo "--- yaml extras ---"
grep -n "ltx2_use_conv_vae" /data/ltx25/ltx25.yaml
echo "--- smi ---"
mx-smi 2>/dev/null | sed -n '8,26p'
