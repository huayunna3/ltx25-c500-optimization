export PATH=/usr/bin:/bin:/opt/conda/bin:$PATH
cd /data/test/quant
echo "quant layers: $(grep -c '^QUANT ' /data/ltx25/logs/int8_convrot.log)"
for spec in "768x512 121 mixed_768x512_5s_w1" "768x512 121 mixed_768x512_5s_w2" "768x512 241 mixed_768x512_10s_w1"; do
  set -- $spec
  echo "=== $1 $2 $3 ==="
  /opt/conda/bin/python gen_video.py $1 $2 1234 /data/test/quant/$3.mp4 http://127.0.0.1:8188/generate 2>&1
  grep -aE 'diffusion_engine_exec_time_s|postprocess_time_s|serving_time_to_first_output_ms' /data/ltx25/logs/serve_int8.log | tail -3
  grep -aE 'Traceback|out of memory|OutOfMemory' /data/ltx25/logs/serve_int8.log | tail -2
done
