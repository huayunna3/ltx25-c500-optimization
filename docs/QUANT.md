# INT8-ConvRot DiT 量化可行性与测试（MetaX C500, LTX-2.5）

## 1. 方案概览

- 目标：把 LTX-2.5 22B DiT 的线性层从 BF16 量化到 **INT8 W8A8 + group-256 Hadamard 旋转（ConvRot）**，在 MetaX C500 单卡 64 GiB 上验证正确性、画质、速度与显存。
- 计算路径（`ltxops/int8_convrot_patch.py`）：
  - 离线/加载时权重：`W' = W @ H256`（每行按 256 分组做归一化 Hadamard 旋转，bf16 输入），per-row absmax 得 `scale=max|W'|/127`，`W_int8=round(W'/scale).clamp(-128,127)`（fp32 计算 scale/量化）。
  - 运行时激活：`x' = x @ H256`（bf16），Triton `quant_row_kernel` 做 per-token absmax 动态 INT8 量化。
  - GEMM：`torch._int_mm(x_int8, W_int8.T)`（C500 INT8 tensor core，int32 累加）。
  - 反量化：Triton `dequant_kernel` 融合 `acc * x_scale[:,None] * w_scale[None,:] + bias`，输出 BF16。
  - 小 M（≤16）回退：权重反量化回 BF16 后做 BF16 matmul。
- 接入方式：通过 vllm-omni 0.28 的 `quantization_config` 机制注册自定义方法 `int8_convrot`，复用其 meta-device 逐层加载/just-in-time 物化框架；不修改 site-packages。`ltxops/sitecustomize.py` 在 `vllm_omni.quantization.factory` 就绪时注册量化配置，在 `diffusers_loader` 就绪时打两个本地兼容补丁：
  1. `custom_pipeline + online quant` 时在 `torch.device(target_device)` 下构造模型（原实现 CPU 构造后 `model.to(cuda)` 会对 meta 参数报错，且 `_load_device` 会停在 CPU）。
  2. 模型加载后把 Gemma 文本编码器（22.28 GiB）换成 CPU pinned 备份并按阶段自动换入/换出（`GEMMA_LOAD ≈ 0.46 s/请求`），其余 DiT/connectors/VAE 常驻 GPU。
- 量化范围（默认 full）：`transformer_blocks.2..45`（44 个 block，保留官方配方的首尾各 2 个 block 为 BF16）中每个 block 的 26 个线性模块（含融合 `attn1.to_qkv`），共 **1144 个 vLLM Linear 模块**（≈ 官方 1496 个矩阵，gate_logits 由 vLLM 强制保留 BF16）。`keep_small_m_bf16=true` 时仅量化其中 10 个大 M 视频线性层（共 440 个模块），audio/cross-KV/text-KV 等 16 个小 M 层保持 BF16。
- 开关与文件：
  - 开关：`/data/ltx25/ltxops/ENABLE_INT8_CONVROT_DIT`（存在生效）
  - 代码：`ltxops/int8_convrot_patch.py`、`ltxops/sitecustomize.py`
  - 启动：`/data/ltx25/start_int8.sh`（实验 INT8，`enable_cpu_offload=false`）；回滚：`/data/ltx25/start_baseline.sh`
  - 日志：`/data/ltx25/logs/int8_convrot.log`、`/data/ltx25/logs/serve_int8.log`
  - 注意：`enable_cpu_offload=true` 与 online quant 同用时 vllm-omni 会把整个 pipeline `.to("cpu")`，本机 48 GiB cgroup 放不下（~50.3 GiB 权重 + 进程开销），因此实验路径用 `enable_cpu_offload=false` + 自研 Gemma 交换。

## 2. 精度 / 画质结果

统一口径：768×512（5s=121 帧 / 10s=241 帧）、24 fps、seed=1234、fox prompt、8 步 distilled、DiffVAE 解码（与线上基线一致）；对比基线为同配置 BF16 生成视频（`/data/test/quant/ref/`）。

### 2.1 单层 / 权重级

- 随机层（4096×4096，输入 16 通道 ×8 离群值）：convrot rel error 1.27%（cos 0.99992，max diff 0.109），无旋转 3.60%（cos 0.99935）。
- 真实权重 `transformer_blocks.20.attn2.to_q.weight`：[weight SQNR] 无旋转 per-row INT8 37.17 dB → group-256 Hadamard 旋转后 **41.22 dB**（与 Comfy 官方 INT8 tensorwise+ConvRot 报告 41.3 dB 一致；回到原基后 40.78 dB）。
- 单元测试真实 vLLM `ColumnParallelLinear` / `QKVParallelLinear`（608? 见 `/data/test/quant/test_patch_unit.py`）：目标层走 int8（rel 0.0127, cos 0.99992），未目标层（block 0 / proj_in）与 BF16 bit-exact；融合 QKV 三 shard 加载正常（rel 0.0127）。

### 2.2 端到端视频（BF16 基线 vs INT8）

| 场景 | 方案 | PSNR avg / Y (dB) | SSIM All / Y | 音频波形 SNR / corr | 音频谱 cos / logLSD | 音频包络 corr |
|---|---|---:|---:|---:|---:|---:|
| 768×512 5s | full INT8 | 33.51 / 31.77 | 0.9538 / 0.9330 | 7.72 dB / 0.918 | 0.9779 / 0.357 | 0.961 |
| 768×512 10s | full INT8 | 36.40 / 34.69 | 0.9666 / 0.9523 | 7.70 dB / 0.918 | 0.9816 / 0.357 | 0.972 |
| 1280×704 10s | full INT8 | 36.63 / 34.95 | 0.9662 / 0.9524 | 8.18 dB / 0.923 | 0.9838 / 0.360 | 0.981 |
| 768×512 5s | mixed 440 层 | 33.48 / 31.74 | 0.9540 / 0.9333 | 8.22 dB / 0.925 | 0.9745 / 0.355 | — |
| 768×512 10s | mixed 440 层 | 33.67 / 31.95 | 0.9499 / 0.9277 | 7.02 dB / 0.901 | 0.9765 / 0.369 | — |
| 1280×704 10s | mixed 440 层 | 38.26 / 36.59 | 0.9714 / 0.9599 | 8.25 dB / 0.925 | 0.9840 / 0.358 | 0.979 |

- 视觉：并排对比见 `research/quant/cmp/*_sbs_*.jpg`（左 BF16 / 右 INT8）；主体（狐狸姿态、毛色、构图、雪地/树林）一致，差异主要在雪花/背景细纹理与轻微姿态细节（8 步 distilled + 每步重注入噪声会把小权重扰动放大成轨迹差异）。
- 音频：生成音频能量本身很低（RMS≈0.002–0.004），波形 SNR 7–8 dB 看起来低，但频谱余弦 0.98+、包络相关 0.96–0.98，主体音色/节奏基本保持；正式上线前建议人工听感抽检。
- 确定性：INT8 同请求重复生成 bit-identical（视频 PSNR=inf/SSIM=1，音频 corr=1.000）。
- 说明：本次测量在 DiffVAE 解码链路下进行；BF16 参考视频是在基线 `partial_offload(10)` 配置生成，INT8 路径为 Gemma swap（无 DiT block offload），量化误差与执行路径差异都包含在 PSNR/SSIM 中。

## 3. 性能 / 显存 / 启动

统一口径：`diffusion_engine_exec_time_s`（热态/首次标注），DiffVAE v5 + 768×512 5s/10s/1280×704 10s。

| 场景 | BF16 基线 | full INT8 (1144 层) | mixed INT8 (440 层) | 备注 |
|---|---:|---:|---:|---|
| 768×512 5s 首次 | 34.10 s (冷) / 27.77 s 热 | 31.66 s 首次 / **27.18 s 热** | 32.83 s 首次 / **27.07 s 热** | 基线热=14:24 smoke / 14:56 ref |
| 768×512 10s | 64.41 s 首次 | 63.19 s 首次 / **59.95 s 热** | 64.61 s 首次 / **59.81 s 热** | 首次含形状编译 |
| 1280×704 10s | 165.78 s 首次 | **164.03 s 首次** | **163.49 s 首次** | 无 OOM（Gemma CPU swap）|
| 启动到 ready | ~4 min 17 s | ~2 min 46 s | ~2 min 38 s | |
| Model loading 常驻（swap 后） | GPU 驻留 38 blocks（38.09 GiB alloc）| **28.01 GiB** | 32.82 GiB | 含 Gemma 已换出到 CPU |
| CPU 进程 VmHWM | 47.9 GiB | **21.7 GiB** | 21.6 GiB | 48 GiB cgroup 下余量大幅增加 |
| 每请求交换 | Gemma 22.28 + connectors 5.91 + DiT前10 blocks 7.20 GiB（~0.84 s） | Gemma 22.28 GiB H2D（~0.46 s） | 同左 | |
| 量化阶段耗时 | — | 1144 层共 3.5 s（最大单层 750 ms） | 440 层，加载 51.95 s | 加载流式逐层量化 |

- 速度收益有限的原因：DiffVAE 解码/文本/VAE 等不量化部分占主要时间；DiT 8 步中 attention/逐元素与大量小层调用也占一定比例；microbench 上大 shape（16384×4096 M=6144）INT8 线性 1.23–1.36×，但整条 8 步 DiT 只有 ~3–5%。量化主要收益是 **显存/CPU 内存大幅下降 + 启动更快**，并留有进一步优化空间（融合 activation rotate+quant、减少 Python/内核启动、可选 Conv VAE 路线使 DiT 占比更高）。
- 对比已有基线：5s 热态 -0.59 s（-2.1%）；10s full INT8 热态比基线首次 -4.47 s，但同口径首次对比 -1.22 s；1280×704 10s 首次 -1.74 s（-1.05%）。不做跨口径夸大。

## 3.1 补充：切回 Conv VAE（保留 INT8 full 1144 层）测试

条件：`ltx25.yaml` 恢复为 Conv VAE（`ltx2_use_conv_vae: true`），启动脚本 `/data/ltx25/start_int8_conv.sh`；其余仍为 full INT8（1144 层）+ Gemma CPU swap、`enable_cpu_offload=false`、文本分桶 128；prompt 使用与旧 Conv VAE 基线相同的 `A red fox in fresh snow at sunrise, warm rim light, 35mm film grain`，seed=1234；对比基线为旧 BF16 Conv VAE `final` 配置（`partial_offload(10)`，视频在 `/data/test/clarity_matrix/final_*.mp4`）。

| 场景 | 旧 BF16 Conv VAE（冷/热） | INT8 + Conv VAE（冷/热） | 热态变化 | 冷态变化 |
|---|---:|---:|---:|---:|
| 768×512 5s | 18.448 / 12.735 s | **16.435 / 12.071 s** | -0.664 s（-5.2%） | -2.013 s（-10.9%） |
| 768×512 10s | 29.926 / 27.278 s | **28.721 / 25.442 s** | -1.836 s（-6.7%） | -1.205 s（-4.0%） |
| 1280×704 10s | 83.378 / 83.416 s | **78.254 / 75.598 s** | -7.818 s（-9.4%） | -5.124 s（-6.1%） |

- 画质（vs 同 prompt/seed 旧 BF16 Conv VAE 基线，MP4 解码逐帧）：

| 场景 | PSNR avg / Y (dB) | SSIM All / Y | 音频波形 SNR / corr | 音频谱 cos / 包络 corr |
|---|---:|---:|---:|---:|
| 768×512 5s | 34.28 / 32.76 | 0.959 / 0.949 | 13.85 dB / 0.980 | 0.9967 / 0.9979 |
| 768×512 10s | 30.05 / 28.44 | 0.935 / 0.917 | 14.98 dB / 0.984 | 0.9959 / 0.9827 |
| 1280×704 10s | 27.12 / 25.55 | 0.918 / 0.898 | 8.16 dB / 0.923 | 0.9859 / 0.9604 |

- 1280×704 10s 并排帧视觉基本一致（`research/quant/cmp/int8conv_1280_10s_sbs_02.jpg`）。
- Conv VAE 下 DiT/文本占比更高，量化收益比 DiffVAE 配置更明显（热态 -5.2% 至 -9.4%）；`Model loading` 常驻 **27.24 GiB**，进程 `VmHWM` 约 **21.9 GiB**。
- 产物：`/data/test/quant/int8conv_*`、对比图 `cmp/int8conv_*_sbs_*.jpg`；当前服务运行的就是 INT8 + Conv VAE（pid 349397，8098，Gateway 8188）。

## 3.2 Gemma INT8-ConvRot 量化 + DiT/Gemma 全量常驻（Conv VAE）

Gemma4 12B 文本编码器共 48 层 328 个语言模型线性层（q/k/v/o + MLP gate/up/down），量化 10.8999B 元素：BF16 20.30 GiB → INT8 10.15 GiB（省 10.15 GiB）；embedding/lm_head/视觉/音频投影保持 BF16。独立验证：Gemma GPU 占用 22.38→12.24 GiB，量化 1.04s；128 token 前向 124.02→136.07 ms（反慢 9%，小 M 4-kernel 开销）；hidden-states rel=0.383、cos=0.926、maxdiff=148.3。

全量常驻（`DISABLE_INT8_GEMMA_SWAP`，Conv VAE，red fox prompt，seed=1234）：

| 配置 | 权重常驻 | 768×512 5s（冷/热） | 768×512 10s（冷/热） | 1280×704 10s（冷/热） |
|---|---:|---:|---:|---:|
| full DiT + Gemma 全量常驻 | **39.37 GiB** | 16.227 / **11.682 s** | 28.563 / **25.056 s** | 78.233 / **75.264 s** |
| mixed DiT + Gemma 全量常驻 | **44.17 GiB** | 15.850 / **11.589 s** | 28.104 / **24.953 s** | **OOM（CUDNN）** |
| 对照 full DiT + Gemma BF16 全量常驻 | 49.51 GiB | 16.507 / 11.710 s | 28.350 / 25.024 s | OOM（需 +3.24 GiB） |
| 对照 mixed DiT + Gemma BF16 全量常驻 | 54.32 GiB | 15.809 / 11.714 s | OOM | 未测 |

画质（vs 旧 BF16 Conv VAE 基线）：

| 配置/场景 | PSNR avg / Y (dB) | SSIM All / Y | 音频波形 SNR / corr | 音频谱 cos / 包络 corr |
|---|---:|---:|---:|---:|
| full+Gemma 5s | 31.61 / 30.07 | 0.945 / 0.933 | 9.85 dB / 0.949 | 0.9909 / 0.9953 |
| full+Gemma 10s | 31.81 / 30.22 | 0.948 / 0.933 | 11.45 dB / 0.965 | 0.9906 / 0.9666 |
| full+Gemma 1280 10s | 26.78 / 25.21 | 0.914 / 0.893 | 5.32 dB / 0.858 | 0.9745 / 0.9240 |
| mixed+Gemma 5s | 34.09 / 32.58 | 0.960 / 0.951 | 10.41 dB / 0.955 | 0.9910 / 0.9930 |
| mixed+Gemma 10s | 28.42 / 26.81 | 0.917 / 0.894 | 12.27 dB / 0.971 | 0.9922 / 0.9786 |

- Gemma 量化前后直接差异（同 DiT 配方 no-Gemma vs Gemma）：full 5s PSNR 31.02/SSIM 0.938、10s 32.29/0.948、1280 31.03/0.946；mixed 5s 33.87/0.954。Gemma 量化对画质扰动明显但单 seed 下并非单调，1280 音频波形 SNR 最低（5.32 dB / corr 0.858）；并排帧视觉仍接近。
- full+Gemma 全量常驻是唯一能覆盖 1280×704 10s 的全量方案，但 1280 时 smi 仍达 64.85 GB/65.5 GB（Conv VAE CUDNN workspace），余量约 0.7 GB、76°C；mixed+Gemma 仅支持 ≤768×512 10s。
- Gemma 量化靠省内存让全量常驻成为可能，端到端速度主要来自省掉 Gemma swap（0.39s 5s/10s、0.33s 1280），Gemma 自身前向因小 M 反而慢 12ms。
- 汇总数据：`research/quant/results/{benchmark_summary,quality_summary,gemma_quant_standalone,weight_sqnr}.tsv`；日志同步在本地 `research/quant/remote_logs/`。

## 4. 相关文件与产物

- 量化/实验代码：`ltxops/int8_convrot_patch.py`、`ltxops/sitecustomize.py`、`research/quant/quant_linear.py`、`research/quant/quant_kernels.py`、`research/quant/test_patch_unit.py`、`research/quant/bench_linear.py`
- 启动脚本（远端）：`/data/ltx25/start_int8.sh`、`/data/ltx25/start_baseline.sh`
- 参考/输出视频（远端）：`/data/test/quant/ref/bf16_*.mp4`、`/data/test/quant/int8_*.mp4`、`/data/test/quant/mixed_*.mp4`
- 并排对比图（本地）：`research/quant/cmp/*.jpg`
- 日志：`/data/ltx25/logs/serve_int8.log`、`/data/ltx25/logs/int8_convrot.log`、`/data/test/quant/ref/`、`cmp/`

## 5. 结论与后续

- 可行：INT8-ConvRot W8A8 在 C500 上完整跑通（含融合 QKV、Gemma swap、DiffVAE 10s/1280 解码），权重 SQNR 与官方一致，视频 PSNR 33–37 dB / SSIM 0.95–0.97，视觉基本无差异，显存/CPU 峰值明显下降，端到端速度小幅提升（~1–4%）。
- 当前默认实验配置：**full INT8（1144 层）**，`keep_small_m_bf16=false`；`start_int8.sh` 已按此配置启动并验证 `quant_layers=1144`、`/v1/models` 200、5s 请求 200（首次 31.58 s，热态约 27.2 s）。运行期间 Gateway 仍为 `/data/ltx25/gateway.py`（8188）。
- 待定/可选：
  1. 量化配方选 full（1144 层，省显存）还是 mixed（440 层，保留更多敏感层）；目前数据 full 质量不差且更省显存（28.0 vs 32.8 GiB 常驻），故默认 full；如需切换 mixed 把 `quantization_config.keep_small_m_bf16` 设为 `true` 或删掉该键（代码默认 true）。
  2. 若需要把速度收益做大：1) 融合 rotate+quant Triton kernel；2) 减少逐层 Python 开销；3) 与 Conv VAE 或 DiffVAE 进一步优化组合（DiT 占比越高量化收益越大）；4) 音频做人工听感 A/B；5) 多 prompt/seed 统计 LPIPS/PSNR 后再决定是否作为默认。
  3. 回滚：运行 `/data/ltx25/start_baseline.sh`（BF16 + DiffVAE + partial_offload(10)），或删除 `ENABLE_INT8_CONVROT_DIT` 并恢复原 `LTX_OD_KWARGS_JSON`。
