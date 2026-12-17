export PATH=/usr/bin:/bin:/opt/conda/bin:$PATH
cd /data/test/quant
B=/data/test/clarity_matrix
run(){ bash /data/test/quant/cmp_video.sh "$1" "$2" "$3"; }
echo "##### FULL+GEMMA vs BF16 #####"
run $B/final_768x512_5s.mp4 allgpu_gemma_full_768x512_5s_warm.mp4 gfull_5s
run $B/final_768x512_10s.mp4 allgpu_gemma_full_768x512_10s_warm.mp4 gfull_10s
run $B/final_1280x704_10s.mp4 allgpu_gemma_full_1280x704_10s_warm.mp4 gfull_1280
echo "##### MIXED+GEMMA vs BF16 #####"
run $B/final_768x512_5s.mp4 allgpu_gemma_mixed_768x512_5s_warm.mp4 gmixed_5s
run $B/final_768x512_10s.mp4 allgpu_gemma_mixed_768x512_10s_warm.mp4 gmixed_10s
echo "##### GEMMA quant effect (no-gemma vs gemma, same DiT) #####"
run allgpu_full_768x512_5s_warm.mp4 allgpu_gemma_full_768x512_5s_warm.mp4 eff_gemma_full_5s
run allgpu_full_768x512_10s_warm.mp4 allgpu_gemma_full_768x512_10s_warm.mp4 eff_gemma_full_10s
run allgpu_mixed_768x512_5s_warm.mp4 allgpu_gemma_mixed_768x512_5s_warm.mp4 eff_gemma_mixed_5s
run int8conv_1280x704_10s_warm.mp4 allgpu_gemma_full_1280x704_10s_warm.mp4 eff_gemma_full_1280
echo "##### contact sheets #####"
bash /data/test/quant/contact_sheet.sh $B/final_768x512_5s.mp4 allgpu_gemma_full_768x512_5s_warm.mp4 gfull_5s 121
bash /data/test/quant/contact_sheet.sh $B/final_1280x704_10s.mp4 allgpu_gemma_full_1280x704_10s_warm.mp4 gfull_1280 241
bash /data/test/quant/contact_sheet.sh $B/final_768x512_10s.mp4 allgpu_gemma_mixed_768x512_10s_warm.mp4 gmixed_10s 241
