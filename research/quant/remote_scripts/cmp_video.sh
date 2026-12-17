#!/bin/bash
export PATH=/usr/bin:/bin:/opt/conda/bin:$PATH
cd /data/test/quant
mkdir -p cmp
REF=$1; TEST=$2; TAG=$3
echo "=== $TAG ==="
ffmpeg -hide_banner -nostats -i "$REF" -i "$TEST" -lavfi "[0:v][1:v]psnr" -f null - 2>&1 | grep -E "PSNR|average|min" | tail -2
ffmpeg -hide_banner -nostats -i "$REF" -i "$TEST" -lavfi "[0:v][1:v]ssim" -f null - 2>&1 | grep -E "SSIM|All" | tail -2
ffmpeg -v error -y -i "$REF" -vn -ac 2 -ar 48000 -f s16le cmp/ref_$TAG.pcm
ffmpeg -v error -y -i "$TEST" -vn -ac 2 -ar 48000 -f s16le cmp/int8_$TAG.pcm
/opt/conda/bin/python - <<PY
import numpy as np
r=np.fromfile('cmp/ref_$TAG.pcm',dtype='<i2').astype(np.float64)/32768
t=np.fromfile('cmp/int8_$TAG.pcm',dtype='<i2').astype(np.float64)/32768
n=min(len(r),len(t)); r=r[:n]; t=t[:n]
err=r-t; noise=(err**2).mean(); sig=(r**2).mean()
print(f"audio samples={n} ({n/48000/2:.2f}s) SNR={10*np.log10(sig/(noise+1e-20)):.2f} dB corr={np.corrcoef(r,t)[0,1]:.5f} maxdiff={np.abs(err).max():.4f} rms_ref={sig**0.5:.4f} rms_test={(t**2).mean()**0.5:.4f}")
PY
