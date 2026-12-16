export PATH=/opt/maca/mxgpu_llvm/bin:/opt/maca/bin:/opt/conda/bin:/usr/local/bin:/usr/bin:/bin:$PATH
SOAK=/data/test/soak
mkdir -p $SOAK
rm -f $SOAK/results.tsv $SOAK/mem.tsv $SOAK/run.log

PID=$(cat /data/ltx25/logs/serve.pid 2>/dev/null)
echo "service_pid=$PID alive=$(kill -0 $PID 2>/dev/null && echo yes || echo no)" | tee -a $SOAK/run.log
curl -s -m 5 http://127.0.0.1:8098/v1/models -o /dev/null -w 'precheck HTTP %{http_code}\n' | tee -a $SOAK/run.log

sample_mem () {
  local TAG="$1"
  local P=$(cat /data/ltx25/logs/serve.pid 2>/dev/null)
  local RSS=$(awk '/VmRSS/{print $2}' /proc/$P/status 2>/dev/null)
  local HWM=$(awk '/VmHWM/{print $2}' /proc/$P/status 2>/dev/null)
  local CG=$(cat /sys/fs/cgroup/memory.current 2>/dev/null)
  local GPU=$(mx-smi 2>&1 | grep -a ' vllm ' | awk -F'|' '{n=split($2,a," "); print a[n]:-""}' | tail -1)
  printf '%s\t%s\t%s\t%s\t%s\n' "$(date +%s)" "$TAG" "$RSS" "$HWM" "$CG" >> $SOAK/mem.tsv
  echo "MEM $TAG rss=${RSS}kB hwm=${HWM}kB cgroup=${CG} gpu=$GPU" >> $SOAK/run.log
}

P1='A red fox in fresh snow at sunrise, warm rim light, 35mm film grain'
P2='A small wooden cabin in a snowy forest at dusk, warm window light, cinematic 35mm'
P3='Ocean waves hitting dark rocks at sunset, slow motion, cinematic color grading'

# 50 条串行混合：奇数 5s（121帧）/ 偶数 10s（241帧），3 个短 prompt 轮换（均 128 分桶）
sample_mem start
for i in $(seq 1 50); do
  if [ $((i % 2)) -eq 1 ]; then FR=121; DUR=5s; else FR=241; DUR=10s; fi
  case $((i % 3)) in 0) P="$P1";; 1) P="$P2";; 2) P="$P3";; esac
  SEED=$((1000 + i))
  S=$(date +%s)
  CODE=$(curl -s -m 2400 -X POST http://127.0.0.1:8098/v1/videos/sync \
    -F "prompt=$P" -F 'size=768x512' -F "num_frames=$FR" -F "seed=$SEED" \
    -o $SOAK/seq_last.mp4 -w '%{http_code}')
  E=$(date +%s)
  BYTES=$(stat -c %s $SOAK/seq_last.mp4 2>/dev/null)
  printf 'serial\t1\t%s\t%s\t%s\t%s\t%s\t%s\n' "$i" "$DUR" "$CODE" "$((E-S))" "$BYTES" "$SEED" >> $SOAK/results.tsv
  echo "serial $i $DUR HTTP=$CODE wall=$((E-S))s bytes=$BYTES" >> $SOAK/run.log
  if [ $((i % 5)) -eq 0 ]; then sample_mem "serial_$i"; fi
  if ! kill -0 $(cat /data/ltx25/logs/serve.pid) 2>/dev/null; then echo "SERVICE_DEAD after serial $i" >> $SOAK/run.log; break; fi
done
sample_mem serial_end

# 并发 2 客户端 × 5s
sample_mem conc2_5s_before
S=$(date +%s)
for j in 1 2; do
  (
    SEED=$((2000+j))
    ST=$(date +%s); C=$(curl -s -m 2400 -X POST http://127.0.0.1:8098/v1/videos/sync \
      -F "prompt=$P1" -F 'size=768x512' -F 'num_frames=121' -F "seed=$SEED" \
      -o $SOAK/c2_${j}.mp4 -w '%{http_code}'); EN=$(date +%s)
    printf 'conc2_5s\t2\t%s\t5s\t%s\t%s\t%s\t%s\n' "$j" "$C" "$((EN-ST))" "$(stat -c %s $SOAK/c2_${j}.mp4 2>/dev/null)" "$SEED" >> $SOAK/results.tsv
  ) &
done
wait
E=$(date +%s); echo "conc2_5s wave wall=$((E-S))s" >> $SOAK/run.log
sample_mem conc2_5s_after

# 并发 2 客户端 × 10s
sample_mem conc2_10s_before
S=$(date +%s)
for j in 1 2; do
  (
    SEED=$((2100+j))
    ST=$(date +%s); C=$(curl -s -m 2400 -X POST http://127.0.0.1:8098/v1/videos/sync \
      -F "prompt=$P1" -F 'size=768x512' -F 'num_frames=241' -F "seed=$SEED" \
      -o $SOAK/c2_10s_${j}.mp4 -w '%{http_code}'); EN=$(date +%s)
    printf 'conc2_10s\t2\t%s\t10s\t%s\t%s\t%s\t%s\n' "$j" "$C" "$((EN-ST))" "$(stat -c %s $SOAK/c2_10s_${j}.mp4 2>/dev/null)" "$SEED" >> $SOAK/results.tsv
  ) &
done
wait
E=$(date +%s); echo "conc2_10s wave wall=$((E-S))s" >> $SOAK/run.log
sample_mem conc2_10s_after

# 并发 4 客户端 × 5s
sample_mem conc4_5s_before
S=$(date +%s)
for j in 1 2 3 4; do
  (
    SEED=$((3000+j))
    ST=$(date +%s); C=$(curl -s -m 2400 -X POST http://127.0.0.1:8098/v1/videos/sync \
      -F "prompt=$P2" -F 'size=768x512' -F 'num_frames=121' -F "seed=$SEED" \
      -o $SOAK/c4_${j}.mp4 -w '%{http_code}'); EN=$(date +%s)
    printf 'conc4_5s\t4\t%s\t5s\t%s\t%s\t%s\t%s\n' "$j" "$C" "$((EN-ST))" "$(stat -c %s $SOAK/c4_${j}.mp4 2>/dev/null)" "$SEED" >> $SOAK/results.tsv
  ) &
done
wait
E=$(date +%s); echo "conc4_5s wave wall=$((E-S))s" >> $SOAK/run.log
sample_mem conc4_5s_after

PID=$(cat /data/ltx25/logs/serve.pid 2>/dev/null)
echo "service_alive_end=$(kill -0 $PID 2>/dev/null && echo yes || echo no) pid=$PID" >> $SOAK/run.log
echo '=== results ==='
cat $SOAK/results.tsv
echo '=== mem ==='
cat $SOAK/mem.tsv
echo '=== run.log ==='
cat $SOAK/run.log
echo '=== summary ==='
/opt/conda/bin/python - <<'PY'
import collections, statistics
rows=[]
for line in open("/data/test/soak/results.tsv", encoding="utf-8", errors="ignore"):
    p=line.rstrip("\n").split("\t")
    if len(p)==8:
        rows.append(p)
print("total_requests", len(rows), "http200", sum(1 for r in rows if r[4]=="200"))
for phase in ("serial","conc2_5s","conc2_10s","conc4_5s"):
    rr=[r for r in rows if r[0]==phase]
    if not rr: continue
    walls=[int(r[5]) for r in rr]
    print(f"{phase:10s} n={len(rr):3d} http={sum(1 for r in rr if r[4]=='200')}/{len(rr)} "
          f"wall min/med/max={min(walls)}/{statistics.median(walls):.0f}/{max(walls)}")
# per-duration serial
for dur in ("5s","10s"):
    walls=[int(r[5]) for r in rows if r[0]=="serial" and r[2]==dur]
    if walls:
        ss=sorted(walls)
        print(f"serial_{dur:3s} n={len(walls):2d} min/med/p90/max={min(walls)}/{statistics.median(walls):.0f}/{ss[int(0.9*(len(ss)-1))]}/{max(walls)}")
PY
echo '=== log issues ==='
grep -ac 'recompile_limit' /data/ltx25/logs/serve_final_opt.log 2>/dev/null || true
grep -aiE 'out of memory|CUDA error|RuntimeError|Traceback' /data/ltx25/logs/serve_final_opt.log 2>/dev/null | tail -4 || true
echo '=== recent stats lines ==='
grep -aE 'diffusion_engine_exec_time_s' /data/ltx25/logs/serve_final_opt.log 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' | tail -8
