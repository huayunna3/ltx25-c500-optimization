export PATH=/usr/bin:/bin:/opt/conda/bin:$PATH
cd /data/test/quant
PROMPT='A red fox in fresh snow at sunrise, warm rim light, 35mm film grain'
echo "quant_layers=$(grep -c '^QUANT ' /data/ltx25/logs/int8_convrot.log)"
for tag in cold warm; do
  echo "=== 768x512 5s $tag ==="
  /opt/conda/bin/python gen_video.py 768x512 121 1234 /data/test/quant/int8conv_768x512_5s_$tag.mp4 http://127.0.0.1:8188/generate "$PROMPT" 2>&1
  grep -aE 'diffusion_engine_exec_time_s|postprocess_time_s|serving_time_to_first_output_ms' /data/ltx25/logs/serve_int8_conv.log | tail -3
  grep -aE 'Traceback|out of memory|OutOfMemory' /data/ltx25/logs/serve_int8_conv.log | tail -2
done
