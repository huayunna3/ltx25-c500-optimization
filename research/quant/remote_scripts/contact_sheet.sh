export PATH=/usr/bin:/bin:/opt/conda/bin:$PATH
cd /data/test/quant
mkdir -p cmp
REF=$1; TEST=$2; TAG=$3; N=$4
# side-by-side at 3 frames (0%, 50%, ~end). scale each to width 640 for jpg
ffmpeg -v error -y -i "$REF" -i "$TEST" -filter_complex \
 "[0:v]select='eq(n\,0)+eq(n\,$((N/2)))+eq(n\,$((N-2)))',setpts=N/FRAME_RATE/TB,scale=640:-1[a]; \
  [1:v]select='eq(n\,0)+eq(n\,$((N/2)))+eq(n\,$((N-2)))',setpts=N/FRAME_RATE/TB,scale=640:-1[b]; \
  [a][b]hstack" -frames:v 3 "cmp/${TAG}_sbs_%02d.jpg"
ls -la cmp/${TAG}_sbs_*.jpg
