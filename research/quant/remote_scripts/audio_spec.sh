export PATH=/usr/bin:/bin:/opt/conda/bin:$PATH
cd /data/test/quant/cmp
/opt/conda/bin/python - <<'PY'
import numpy as np, glob
def load(p):
    return np.fromfile(p,dtype='<i2').astype(np.float64)/32768
for tag in ['768_5s','768_10s','1280_10s']:
    r=load(f'ref_{tag}.pcm'); t=load(f'int8_{tag}.pcm')
    n=min(len(r),len(t)); r=r[:n]; t=t[:n]
    # mono mix
    r=r.reshape(-1,2).mean(1); t=t.reshape(-1,2).mean(1)
    # waveform snr
    snr=10*np.log10((r**2).sum()/(((r-t)**2).sum()+1e-30))
    # STFT magnitude (win 1024 hop 512)
    win=np.hanning(1024)
    def stft(x):
        nf=1+(len(x)-1024)//512
        out=np.empty((nf,513))
        for i in range(nf):
            seg=x[i*512:i*512+1024]*win
            out[i]=np.abs(np.fft.rfft(seg))
        return out
    R=stft(r); T=stft(t)
    eps=1e-12
    # per-frame spectral cosine / log-spectral distance
    num=(R*T).sum(1); den=np.linalg.norm(R,axis=1)*np.linalg.norm(T,axis=1)+eps
    cos=np.mean(num/den)
    logR=np.log10(R+1e-6); logT=np.log10(T+1e-6)
    lsd=np.sqrt(np.mean((logR-logT)**2))
    # energy envelope 50ms
    hop=2400
    ne=len(r)//hop
    er=np.sqrt((r[:ne*hop].reshape(ne,hop)**2).mean(1)+eps)
    et=np.sqrt((t[:ne*hop].reshape(ne,hop)**2).mean(1)+eps)
    ecos=np.corrcoef(er,et)[0,1]
    print(f"{tag}: waveform SNR={snr:.2f}dB spec_cos={cos:.4f} logLSD={lsd:.3f} env_corr={ecos:.4f} rms={np.sqrt((r**2).mean()):.4f} peak={np.abs(r).max():.4f}")
PY
