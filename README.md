# LTX-2.5 on MetaX C500（64 GiB 单卡）部署与优化

本仓库是在**沐曦 MetaX C500 单卡 64 GiB** 上部署 **LTX-2.5（22B 音视频 DiT，distilled one-stage）** 的 vLLM-Omni 0.28 可迁移配方、运行时优化补丁与实测数据。

- 模型权重不随仓库分发（约 66 GiB）；需要自行从 `Lightricks/LTX-2.5-Diffusers` 获取。
- 所有补丁均为**可回滚、开关式**：不改模型权重，尽量不改 site-packages；核心运行时优化通过 `PYTHONPATH` + `sitecustomize.py` 注入。
- 5s/10s 基准口径：768×512、24fps、`seed=1234`、prompt `A red fox in fresh snow at sunrise, warm rim light, 35mm film grain`、8 步蒸馏；5s 对应 `num_frames=121`，10s 对应 `num_frames=241`。

> 注意：本仓库早期文档里的 1s（`num_frames=25`）数字会把权重搬运/文本编码等固定开销放大，已以 **5s/10s 口径**为准；1s 数据仅作开发过程中定位用。

---

## 1. 实测效果

### 1.1 速度对比总表：公开 GPU 横向参考（排前）+ 当前环境原始/优化后

统一任务口径：768×512、24fps、`seed=1234`、8 步蒸馏；5s = 121 帧，10s = 241 帧。
公开 GPU 参考均为 121 帧 / 8 步（对应 5s）；当前环境为 C500 服务端 `diffusion_engine_exec_time_s` 热态，原始默认与优化后都列入表中（加粗）。

| 类别 / 配置 | 5s（121 帧） | 10s（241 帧） | 备注 / 来源 |
|---|---:|---:|---|
| **公开 GPU 参考：A100 80GB，BF16** | **约 18.5 s/clip** | — | 峰值显存 76.8 GB，全常驻；[nunchaku-lite benchmark](https://nunchaku-lite.readthedocs.io/en/latest/models/ltx2/) |
| **公开 GPU 参考：A100 80GB，INT4 r32** | **15.3 s/clip** | — | 同上 |
| **公开 GPU 参考：RTX PRO 6000 96GB，BF16** | **9.4–10.9 s/clip** | — | untiled 9.4 / tiled 10.9；同上 |
| **公开 GPU 参考：RTX PRO 6000 96GB，NVFP4** | **6.2–8.0 s/clip** | — | untiled 6.2 / tiled 8.0；同上 |
| **公开 GPU 参考：RTX 5080 16GB，INT8，两阶段 8+3 步** | **21.94 s/clip** | — | [VRAM16](https://vram16.ullu-egg.com/en/models/ltx-2-5/) |
| **公开 GPU 参考：DGX Spark GB10，NVFP4** | **约 70 s/clip** | — | [DGX Spark 实测](https://github.com/Hitheshkaranth/LTX-2.5_Video_DGX_Spark_Setup) |
| **当前环境：MetaX C500 64GB，原始默认**（`dynamic=True` + 默认整模块 offload + 固定 1024 文本） | **16.08 s** | **30.51 s** | 当前环境优化前（同一测例） |
| **当前环境：MetaX C500 64GB，优化后**（`dynamic=False` + `partial_offload(10 blocks)` + 文本分桶 128） | **12.66–12.72 s** | **27.28 s** | **当前最终方案（加粗）** |

说明：A100 80GB 显存足以让 BF16 全模型常驻，而 C500 64GB 必须做部分 offload；两边软件栈、文本长度、解码实现也有差异，公开数字仅作量级参考。C500 实测 BF16 算力峰值约 200.2 TFLOPS（4096³），低于 A100 80GB 的 312 TFLOPS 理论值；最终 5s 12.7 s 已接近 C500 的 BF16 roofline（22B/18.99B 参数 8 步线性层 GEMM 理论下限约 10 s，再加解码/文本/搬运）。

### 1.2 当前环境各优化配置 5s/10s 热态对比

5s = 121 帧，10s = 241 帧，24fps。

| 配置 | 5s 热态 | 10s 热态 |
|---|---:|---:|
| 原始默认：`dynamic=True` + 默认整模块 offload + 固定 1024 | 16.08 s | 30.51 s |
| 上一轮优化：`dynamic=False` + `overlap_swap` + 固定 1024 | 15.38–15.44 s | 29.87 s |
| `overlap_swap` + 文本分桶 128 | 14.41–14.44 s | 28.58 s |
| 固定 1024 + `partial_offload`（10 blocks） | 13.75–13.86 s | 28.62 s |
| **最终：`partial_offload`（10 blocks）+ 文本分桶 128** | **12.66–12.72 s** | **27.28 s** |

最终配置实测冷/热（冷态含编译/预热差异，重启后首请求）：

- 5s：冷态约 18.4–18.6 s，热态 12.66–12.72 s（HTTP wall 约 13 s）
- 10s：冷态约 29.94 s，热态 27.28 s（HTTP wall 约 29 s）
- 相对原始默认：5s 约 **1.27×**，10s 约 **1.12×**；相对固定 1024 的上一轮优化，最终方案在 5s 省约 2.7 s、10s 省约 2.6 s。

### 1.2.1 扩散视频解码器（DiffVAE）优化后耗时与说明

LTX-2.5 新增的可选**扩散视频解码器（DiffVAE，`LTX2VideoDiffusionDecoderModel`）**，decoder-only（417M 参数，BF16 约 0.78 GiB），与卷积 VAE 共享同一 latent 空间；它替换的是**视频解码阶段**（`self.diffusion_decoder` 或 `self.vae` 二选一），不是整个 VAE。作为画质优先方案，在 C500 上经 `ltxops/na3d_triton.py` 的 Triton 3D 邻域注意力后端适配并做了 P1/P2 优化，实测热态如下（同一口径：768×512、24fps、seed=1234、8 步，`partial_offload(10)` + 文本分桶 128）：

| 配置 | 5s（121 帧） | 10s（241 帧） | 说明 |
|---|---:|---:|---|
| Conv VAE（`vae/`，当前默认方案） | 12.66–12.72 s | 27.28 s | 卷积解码器，速度优先 |
| DiffVAE 原始 Triton fallback | 62.583 s | 141.011 s | 官方 `triton_na.py`，未优化 |
| DiffVAE P1（扁平化 loop / exp2 / pack=2） | 36.650 s | 81.872 s | 单层 stage5 3.03× |
| **DiffVAE P2（H-tile=4 跨行复用 K/V，当前）** | **28.114 s**（wall 29 s） | **62.432 s**（wall 64 s） | **相对原始 2.23× / 2.26×**；warmup 34.314 s / 65.120 s |
| DiffVAE P2 独立解码（随机 latent，不计 DiT/文本/搬运） | 20.15 s | 37.13 s | 峰值显存 11.57 / 12.74 GiB |

与 Conv VAE 相比 DiffVAE 仍慢约 2.2–2.3×（最初约 5×）；对画质要求高的场景可切换 DiffVAE，追求速度保持 Conv VAE。

**重构原因 / 哪些地方不兼容：**

- **权重与开关**：vllm-omni 为 LTX-2.5 默认走 `diffusion_decoder`，但我们的 `LTX-2.5-Diffusers` 初始包没有 `diffusion_decoder/`，且 HF 官方仓库均为 gated、HF Hub 不可达。最终从 ModelScope `Lightricks/LTX-2.5` 拉取原生 `vae/ltx-2.5-video-vae-bf16.safetensors`（1.47 GB，整 VAE 含 encoder+decoder），放到模型根目录 `vae/` 下，并用 `diffusers 0.40.0` 默认配置生成 `diffusion_decoder/config.json`，走 vllm-omni 的 `from_ltx25_native_checkpoint` 只加载 decoder。官方 Diffusers 配置里的 `decoder_keyframe_type_embedding` 字段当前 `diffusers 0.40.0` 类不支持，因此使用本地生成配置。
- **NATTEN 依赖不可用**：vllm-omni 强制使用 `LTX2VideoVaeNeighborhoodNattenProcessor` → `kernels.get_kernel("shi-labs/natten", version=1)`。当前环境 `kernels 0.14.1` 已装但 `natten` 未装、HF Hub 不可达；`hf-mirror.com` 虽可访问 `shi-labs/natten` Kernel API，但其预编译变体只有 NVIDIA CUDA + torch 2.11/2.12/2.13（`kernels.has_kernel(...) == False`，`torch 2.10.0+metax3.8.2.2` 不匹配，且不支持 MACA），无法在 C500 上运行。diffusers 的 FlexAttention fallback 会在生产视频尺寸下构造超大 `BlockMask`（官方注释示例单个 stage 就需约 167 GiB），也不可用。
- **Triton 后端适配**：改用官方 Lightricks/LTX-2 仓库的 Triton fallback `packages/ltx-core/.../fallback_na/triton_na.py`（vendored comfy-kitchen），在 `ltxops/na3d_triton.py` 中实现非因果 3D 邻域注意力（inward-shift 窗口语义、fp32 online softmax、无 N×N 矩阵）。P1/P2 优化：去掉 wk 内层循环、扁平化 `(tk,hk)` plane 循环、`exp2` softmax、plane 打包，以及 `h_tile=4 × 16 = 64 queries` 的 H 方向 query tile 跨行复用 K/V。**当前 `na3d_triton.py` 仅支持非因果（DiffVAE 本身非因果）、`head_dim=64`、`kw<=16`**；不提供 NATTEN 的 causal/keyframe 变体。
- **Tiling 传递问题**：yaml 里的 `vae_use_tiling: true` 没有传到 `OmniDiffusionConfig`，导致服务实际未开启 DiffVAE tiling，10s（241 帧）全量解码触发 OOM（试分配 724 MiB，active 61.41 GiB）。在 `LTX_OD_KWARGS_JSON` 中显式加 `"vae_use_tiling": true` 后正常；5s/10s 峰值约 11.6–12.7 GiB 解码激活，服务各阶段显存可容纳（`partial.log` 显示 Gemma 阶段仍有余量）。

**保留不变的部分：**

- Conv VAE 路径完整保留：`vae/` 下的卷积 VAE 模型、`AutoencoderKLLTX2Video` 解码/编码及原 yaml（`/data/ltx25/ltx25.conv_bak.yaml`，仓库 `config/ltx25.yaml`）未改动；DiffVAE 模式下 `audio_vae` + `vocoder` 音频链路、`text_encoder`/`connectors`/`duration_head`/`transformer`/`scheduler` 均不变。
- 原有优化全部保留：`diffusion_compile_dynamic=false`、`partial_offload(10)` + 永久 CPU pinned 备份、文本分桶 `seqlen_patch.py`；无新增 site-packages 改动，DiffVAE 只通过 `PYTHONPATH=/data/ltx25/ltxops` + `sitecustomize.py` 注入 `ltxops/diffvae_na_patch.py`。
- 开关式可回滚：`ltxops/ENABLE_DIFFVAE_NA` 存在才启用 Triton 邻接补丁；删除即回到原 Conv VAE 路径。

**如何更换 VAE：**

1. **Conv VAE → DiffVAE**
   - 确认权重：`/data/ltx25/models/LTX-2.5-Diffusers/vae/ltx-2.5-video-vae-bf16.safetensors` 和 `/data/ltx25/models/LTX-2.5-Diffusers/diffusion_decoder/config.json` 存在。
   - 开启补丁：`touch /data/ltx25/ltxops/ENABLE_DIFFVAE_NA`。
   - yaml 切换：使用 `config/ltx25_diffvae.yaml`（或把 `/data/ltx25/ltx25.yaml` 的 `extras.ltx2_use_conv_vae: true` 改为 `false`）。
   - 启动环境 `LTX_OD_KWARGS_JSON` 设为（注意必须保留 `"vae_use_tiling": true`）：
     ```json
     {
       "extras": {"ltx2_use_conv_vae": false},
       "vae_use_tiling": true,
       "enable_cpu_offload": true,
       "diffusion_compile_dynamic": false,
       "custom_pipeline_args": {"pipeline_class": "vllm_omni.diffusion.models.ltx2.pipeline_ltx2.LTX2DistilledOneStagePipeline"}
     }
     ```
   - 停旧服务（用 `serve.pid` 杀子进程+父进程，不要用宽匹配 `pkill -f`），重新 `vllm serve ... --omni --deploy-config ...`，等待 `/v1/models` 就绪（约 4 分钟）；检查 `/data/ltx25/logs/diffvae_na.log` 有 `APPLIED`，即可请求 5s/10s（期望热态约 28.1 s / 62.4 s）。
2. **DiffVAE → Conv VAE**
   - 删除开关：`rm -f /data/ltx25/ltxops/ENABLE_DIFFVAE_NA`。
   - 恢复 yaml：`cp /data/ltx25/ltx25.conv_bak.yaml /data/ltx25/ltx25.yaml`（或 `config/ltx25.yaml` 中 `ltx2_use_conv_vae: true`）。
   - 把 `LTX_OD_KWARGS_JSON` 中 `"extras": {"ltx2_use_conv_vae": false}` 改回 `true`（`"vae_use_tiling": true` 可保留）。
   - 重启服务并等待就绪；期望 5s 约 12.7 s、10s 约 27.3 s；日志 `/data/ltx25/logs/partial.log`、`seqlen.log` 应有 `APPLIED`。

更详细的 DiffVAE 结构、P0/P1/P2 基准数据与文件说明见 `docs/DIFFVAE.md`。

### 1.3 文本分桶 128 / 256 / 512 / 1024 对比（512 最接近 1024 画面）

条件：`partial_offload(10 blocks)` + `dynamic=False`，768×512，seed=1234，8 步；5s=121 帧，10s=241 帧；5s/10s 均取两次热态均值。1024 的 10s 用新进程单独补测（同进程连续切 4 个桶会触发 `recompile_limit`，会污染 1024 的 10s 计时）。

| 分桶 | 5s 热态 | 10s 热态 | 5s 相对 1024 | 10s 相对 1024 | 相对 1024 偏移 5s（PSNR-Y / SSIM） | 相对 1024 偏移 10s（PSNR-Y / SSIM） |
|---|---:|---:|---:|---:|---:|---:|
| **1024（原方案）** | **13.74 s** | **27.96 s** | — | — | — | — |
| **512** | 13.17 s | 27.87 s | -0.57 s（-4.1%） | -0.09 s（-0.3%） | 18.66 dB / 0.706 | 22.07 dB / 0.806 |
| **256** | 12.88 s | 27.41 s | -0.86 s（-6.2%） | -0.55 s（-2.0%） | 15.37 dB / 0.637 | 12.87 dB / 0.671 |
| **128** | **12.74 s** | **27.29 s** | **-1.00 s（-7.3%）** | **-0.67 s（-2.4%）** | 13.15 dB / 0.568 | 13.97 dB / 0.686 |

![文本分桶对比：128 / 256 / 512 / 1024（5s，seed=1234，第 2.5s 帧）](docs/images/cmp_buckets_5s.jpg)

结论：

- **要极限速度：用 128**（5s 省 1.0 s / 10s 省 0.67 s），但构图偏移最大：狐狸从站立/行走变成坐姿面向镜头；若业务接受 128 画面或不要求与 1024 一致性，可用它。
- **要画质接近 1024：用 512**，视觉最接近 1024（SSIM 0.71/0.81），5s 省 0.57 s；10s 仅省 0.09 s（长视频里视频自注意力占比高，文本 KV 缩短的收益被稀释）。
- **256 定位尴尬**：偏移不比 128 小多少（10s SSIM 0.671 甚至低于 128 的 0.686），速度又不如 128，**不推荐**。
- 产物：`/data/test/bucket{128,256,512,1024}_*_{warmup,warm1,warm2}.mp4`、`/data/test/clean1024_10s_*.mp4`、`/data/test/cmp_buckets_5s.jpg`。

### 1.4 历史 1s（25 帧）数据（仅作定位参考，勿与 5s/10s 混比）

| 配置 | 冷态首请求 | 热态 |
|---|---:|---:|
| 默认（`dynamic=True` + 默认 offload） | 105.4 s | 7.72–7.78 s |
| + `diffusion_compile_dynamic=false` | 19.5 s | 7.23–7.35 s |
| + `ENABLE_OVERLAP_SWAP` | 18.2 s | 6.18–6.30 s（最终验证 6.17 s） |

1s 时固定开销占比大（DiT 计算仅约 3.3 s，其余文本/搬运/解码占比高），因此相对收益看起来更大；5s/10s 更接近实际视频生成负载。


### 1.5 质量/一致性注意

- **文本分桶 128/256/512** 都能生成连贯的狐狸雪景视频；同 seed 下与固定 1024 的内容构图会不同（512 最接近，完整对比见 1.3 节）：
  - 5s：PSNR-Y 13.18 dB / SSIM 0.57；10s：PSNR-Y 13.97 dB / SSIM 0.69
  - 若业务要求同 seed 可复现或与 1024 高度一致，需要试 256/512 分桶或关闭 `ENABLE_SEQLEN_BUCKET`。
- **部分 offload** 与旧的整模块交错方案在同 seed 下也有像素级数值漂移（5s PSNR-Y 约 23.9 dB，10s 约 34.3 dB），同配置重复请求逐帧完全一致；推测来自显存布局/非确定性核选择在扩散迭代中的放大。生产使用前建议用多组 prompt/分辨率/时长做质量回归。

### 1.6 稳定性 / 混合压力测试记录（部分完成）

测试条件：最终配置服务（`partial_offload` 10 + 自动文本分桶 128、`dynamic=False`），直接请求 `/v1/videos/sync`，3 个短 prompt 轮换、seed 逐条变化。

30 条串行混合请求（15×5s + 15×10s）结果：

- **30/30 HTTP 200**；无 OOM / RuntimeError / Traceback；服务进程始终存活
- 5s：首条 19 s（首次该形状热身），其余热态 **13–14 s**（中位 14 s）
- 10s：首条 31 s（首次该形状热身），其余热态 **28–29 s**（中位 29 s）
- 主机内存：`VmHWM` 全程恒定 **47.08 GiB**；RSS 在 17.35–18.71 GiB 间周期性波动；cgroup 内存 26.02 → 27.54 GiB，无持续上涨
- **说明**：这是 30 条串行混合请求的部分结果；原计划的并发 2/4 客户端阶段因让路 FastAPI 网关本地测试而中途停止，**尚未执行**，不能当作并发稳定性证明。

原始数据：`docs/soak/results.tsv`、`docs/soak/mem.tsv`、`docs/soak/run.log`；可重跑脚本：`bench/soak_test.sh`（含完整 50 条串行 + 并发 2×5s / 2×10s / 4×5s 流程，可补跑并发阶段）。

### 1.7 INT8-ConvRot DiT 量化效果（C500 实测，非线性常驻方案）

> 口径说明：本节结果在 **DiffVAE 解码 + 8 步 distilled + 文本分桶 128** 配置下测得，prompt 为 `A fox is walking in the snow, with heavy snow falling, gradually approaching the camera`，seed=1234。**不要与 1.1–1.3 的 Conv VAE 12.7 s 等数字直接对比**（解码器不同，且 prompt 也不同）；本节对比基线均为同配置 BF16 服务（DiffVAE v5）生成的视频，产物在 `/data/test/quant/`。

**做了哪些量化：**

- 方案：**INT8 W8A8 + group-256 Hadamard 旋转（ConvRot）**，只量化 DiT 线性层，不量化 Gemma/connectors/VAE。
- 默认 full 配方：量化 `blocks 2–45`（保留首尾各 2 个 block 为 BF16）内的 26 个线性模块/block（含视频自注意力的融合 `to_qkv`），共 **1144 个 vLLM Linear 模块**；`gate_logits` 仍按 vLLM 原逻辑保持 BF16（对齐官方首尾 block 保留思路）。可选 `keep_small_m_bf16=true` 只量化 10 个大 M 视频线性层/block（共 440 个模块），audio/cross-KV/text-KV 等 16 个小 M 敏感层保持 BF16。
- 实现：权重加载时按行做 group-256 归一化 Hadamard 旋转 + per-row absmax 量化存 INT8；运行时激活 bf16 旋转 + Triton 融合 per-token 动态 INT8 量化 → `torch._int_mm` int32 累加 → Triton 融合反量化/bias 输出 BF16；小 M（≤16）回退 BF16。
- 接入：注册 vllm-omni 自定义量化方法 `int8_convrot`，复用其 meta-device 逐层加载，不改 site-packages；`enable_cpu_offload=false`（online quant 与原生 model-level offload 同用时会把 ~50.3 GiB 整模型 `.to("cpu")`，超过 48 GiB cgroup），仅对 **Gemma 22.28 GiB** 做 CPU pinned 备份 + 按阶段换入/换出（`GEMMA_LOAD≈0.46 s/请求`），DiT/connectors/VAE 全常驻 GPU。

**量化精度 / 画质：**

- 真实权重 `transformer_blocks.20.attn2.to_q.weight`：无旋转 per-row INT8 的 weight SQNR 37.17 dB → group-256 旋转后 **41.22 dB**，与 Comfy 官方 INT8 tensorwise+ConvRot 报告的 41.3 dB 基本一致；单层输出相对误差约 1.27%（cos 0.99992），未量化层 bit-exact。
- 端到端 vs BF16 参考视频（同 prompt/seed/配置，MP4 解码后逐帧统计）：

| 场景 | 配方 | PSNR avg / Y (dB) | SSIM All / Y | 音频谱 cos / 包络 corr | 音频波形 SNR / corr |
|---|---|---:|---:|---:|---:|
| 768×512 5s（121 帧） | full 1144 层 | 33.51 / 31.77 | 0.954 / 0.933 | 0.978 / 0.961 | 7.7 dB / 0.918 |
| 768×512 10s（241 帧） | full 1144 层 | 36.40 / 34.69 | 0.967 / 0.952 | 0.982 / 0.972 | 7.7 dB / 0.918 |
| 1280×704 10s（241 帧） | full 1144 层 | 36.63 / 34.95 | 0.966 / 0.952 | 0.984 / 0.981 | 8.2 dB / 0.923 |
| 768×512 5s | mixed 440 层 | 33.48 / 31.74 | 0.954 / 0.933 | 0.975 / — | 8.2 dB / 0.925 |
| 768×512 10s | mixed 440 层 | 33.67 / 31.95 | 0.950 / 0.928 | 0.977 / — | 7.0 dB / 0.901 |
| 1280×704 10s | mixed 440 层 | 38.26 / 36.59 | 0.971 / 0.960 | 0.984 / 0.979 | 8.3 dB / 0.925 |

- 视觉：并排对比图在 `research/quant/cmp/*_sbs_*.jpg`（左 BF16 / 右 INT8）；主体姿态、毛色、构图、雪地/树林基本一致，差异集中在雪花/背景细纹理与轻微动作细节（8 步 distilled 每步重注入噪声，会把小权重扰动放大成轨迹差异；也因此单 seed 的 PSNR 会在 33–38 dB 间波动，不能只凭单条样本判定配方优劣）。
- 音频：生成音频能量很低（RMS≈0.002–0.004），波形 SNR 7–8 dB 并不代表听感差；频谱余弦 0.97–0.98、包络相关 0.96–0.98，主体音色/节奏保持；正式使用前建议做人工听感抽检。
- 确定性：INT8 同请求重复生成逐帧 bit-identical（视频 PSNR=inf/SSIM=1，音频 corr=1.000）。

**速度 / 显存 / 启动（DiffVAE 配置，`diffusion_engine_exec_time_s`）：**

| 场景 | BF16 基线 | full INT8（1144 层） | mixed INT8（440 层） |
|---|---:|---:|---:|
| 768×512 5s | 27.77 s（热态） | **27.18 s 热态**（首次 31.66 s） | **27.07 s 热态**（首次 32.83 s） |
| 768×512 10s | 64.41 s（首次；形状编译） | **63.19 s 首次 / 59.95 s 热态** | **64.61 s 首次 / 59.81 s 热态** |
| 1280×704 10s | 165.78 s（首次） | **164.03 s 首次** | **163.49 s 首次** |
| 启动到 `/v1/models` ready | ~4 min 17 s | **~2 min 46 s**（加载权重 53.5 s，其中 1144 层量化 3.5 s） | ~2 min 38 s |
| swap 后 Model loading 常驻 | GPU 38 个 DiT block（38.09 GiB alloc） | **28.01 GiB** | 32.82 GiB |
| CPU 进程 VmHWM | 47.9 GiB | **20.8 GiB** | 21.6 GiB |

- 速度收益仅约 **1–4%**（5s 热态 -0.59 s，10s 首次 -1.22 s，1280×704 首次 -1.74 s）：DiffVAE 解码/文本等非量化占比高，且每层 INT8 有 4 个内核启动开销；microbench 上大线性层（16384×4096, M=6144）有 1.23–1.36×。**量化主要收益是显存/CPU 内存大幅下降与启动更快**（DiT 从 35.37 GiB BF16 降到 19.6 GiB 左右，swap 后常驻 28.01 GiB；可安全跑通 1280×704 10s DiffVAE 解码，无 OOM）。
- 配方取舍：full（1144 层）比 mixed（440 层）少 ~4.8 GiB 常驻，本轮三个场景平均 PSNR 略好，因此当前默认 full；如更看重保留 audio/cross-KV 敏感层，可在 `quantization_config` 中设 `keep_small_m_bf16: true` 切 mixed。
- 开关/回滚：`ltxops/ENABLE_INT8_CONVROT_DIT` 存在启用；启动脚本 `/data/ltx25/start_int8.sh`（full INT8 + DiffVAE + Gemma swap）；回滚基线 `/data/ltx25/start_baseline.sh`（BF16 + DiffVAE + `partial_offload(10)`）。代码 `ltxops/int8_convrot_patch.py`、`ltxops/sitecustomize.py`，完整记录见 [docs/QUANT.md](docs/QUANT.md)，参考/输出视频与对比图见 `/data/test/quant/{ref,int8_*,mixed_*,cmp}` 与 `research/quant/`。
**补充：切回 Conv VAE（保留 full INT8 1144 层）实测**（prompt 与旧 BF16 Conv VAE 基线相同：`A red fox in fresh snow at sunrise, warm rim light, 35mm film grain`，seed=1234；旧基线为 `/data/test/clarity_matrix/final_*.mp4`，同为文本分桶 128）：

| 场景 | 旧 BF16 Conv VAE（冷/热） | INT8 + Conv VAE（冷/热） | 热态变化 | 冷态变化 |
|---|---:|---:|---:|---:|
| 768×512 5s | 18.448 / 12.735 s | **16.435 / 12.071 s** | -0.664 s（-5.2%） | -2.013 s（-10.9%） |
| 768×512 10s | 29.926 / 27.278 s | **28.721 / 25.442 s** | -1.836 s（-6.7%） | -1.205 s（-4.0%） |
| 1280×704 10s | 83.378 / 83.416 s | **78.254 / 75.598 s** | -7.818 s（-9.4%） | -5.124 s（-6.1%） |

- 画质 vs 同 prompt/seed 旧 BF16 Conv VAE：768×512 5s PSNR avg 34.28 dB / SSIM 0.959 / 音频谱 cos 0.9967；768×512 10s PSNR avg 30.05 dB / SSIM 0.935 / 音频谱 cos 0.9959；1280×704 10s PSNR avg 27.12 dB / SSIM 0.918 / 音频谱 cos 0.9859（1280 并排帧视觉基本一致，`research/quant/cmp/int8conv_1280_10s_sbs_02.jpg`）。
- Conv VAE 下 DiT/文本占比更高，量化收益比 DiffVAE 更明显（热态 -5.2% ~ -9.4%）；Model loading 常驻 **27.24 GiB**，进程 `VmHWM` 约 21.9 GiB。启动脚本 `/data/ltx25/start_int8_conv.sh`，产物 `/data/test/quant/int8conv_*`。
**再进一步：量化 Gemma + DiT/Gemma 全量常驻（Conv VAE）**

Gemma4 文本编码器 48 层 328 个线性层（q/k/v/o + MLP gate/up/down）量化（10.8999B 元素）：BF16 20.30 GiB → INT8 10.15 GiB；Gemma GPU 占用 22.38→12.24 GiB；独立前向 124→136 ms（小 M 4-kernel 开销反慢 9%）；hidden-states rel=0.383 / cos=0.926。

| 配置 | 权重常驻 | 768×512 5s（冷/热） | 768×512 10s（冷/热） | 1280×704 10s（冷/热） |
|---|---:|---:|---:|---:|
| full DiT + Gemma 全量常驻 | **39.37 GiB** | 16.227 / **11.682 s** | 28.563 / **25.056 s** | 78.233 / **75.264 s** |
| mixed DiT + Gemma 全量常驻 | **44.17 GiB** | 15.850 / **11.589 s** | 28.104 / **24.953 s** | **OOM（CUDNN）** |
| full DiT + Gemma BF16 全量常驻 | 49.51 GiB | 16.507 / 11.710 s | 28.350 / 25.024 s | OOM（需 +3.24 GiB） |
| mixed DiT + Gemma BF16 全量常驻 | 54.32 GiB | 15.809 / 11.714 s | OOM | 未测 |

- 量化画质 vs 旧 BF16 Conv VAE：full+Gemma 5s PSNR 31.61 dB/SSIM 0.945，10s 31.81/0.948，1280 10s 26.78/0.914（音频波形 SNR 5.32 dB/corr 0.858，频谱 cos 0.9745）；mixed+Gemma 5s 34.09/0.960，10s 28.42/0.917。并排帧视觉仍接近；Gemma 量化对画质有可见扰动且 1280 音频指标下降，需选择性量化/听感复核。
- 速度：full+Gemma 相对 BF16 基线热态 -8.3%（5s）/ -8.1%（10s）/ -9.8%（1280 10s）；1280 时 smi 达 64.85 GB/65.5 GB，余量很紧。mixed+Gemma 仅支持 ≤768×512 10s。
- 汇总表：`research/quant/results/*.tsv`；对比图 `research/quant/cmp/`；日志 `research/quant/remote_logs/`；启动脚本 `research/quant/start_allgpu_gemma.sh`。
- 当前服务状态：按最后一次启动记录为 **full INT8（1144 层）+ Gemma INT8 + Conv VAE 全量常驻**（pid 375423，8098 `/v1/models` 200；以实际进程为准）。

---

## 2. 优化点

### 2.1 `diffusion_compile_dynamic: false`（纯配置，必做）

- `OmniDiffusionConfig.diffusion_compile_dynamic` 默认是 `True`。
- regional `torch.compile` 在 `dynamic=True` 下会反复触发 dynamo guard 重编译（日志可见 `torch._dynamo hit config.recompile_limit (8)`），热态反而更慢。
- 通过 `LTX_OD_KWARGS_JSON` 透传 `"diffusion_compile_dynamic": false` 即可，不修改任何源码。
- `dynamic=False` 让 48 个 `LTX2VideoTransformerBlock` 使用静态形状编译，首请求编译时间也显著下降（16 s 量级 vs 60 s+）。

### 2.2 文本序列按实际 token 数分桶（`ltxops/seqlen_patch.py`）

- 原实现 `_get_gemma_prompt_embeds` 固定 `max_sequence_length=1024` 且 `padding="max_length"`：
  - 短 prompt（约 20 token）也跑 1024 token 的 Gemma4 12B eager 前向；
  - 更关键的是 LTX-2.5 connectors 用 128 个 learnable register 把 padding 位置填满，输出仍为 1024 个 context token，`encoder_attention_mask=None`，因此 **DiT 48 个 block × 8 步的 cross-attention 每步都消费 1024 个 text token**。
- 补丁按 `_get_gemma_prompt_embeds` 同样的 tokenize 规则（strip + BOS）统计实际 token 数，向上取整到 128 的倍数（connectors 要求 `seq_len % 128 == 0`），夹在 `[128, 1024]`：
  - 20 token 的示例 prompt → `new=128`（8× 缩短）。
  - 同时降低 Gemma/connectors 计算量与 DiT cross-attention 的 KV 长度。
- 开关：`ltxops/ENABLE_SEQLEN_BUCKET`（文件存在即生效，删除即恢复固定 1024）。
- 日志：`/data/ltx25/logs/seqlen.log`（`CHOOSE orig=1024 new=128 tokens=20`）。
- 测试用固定分桶：`ltxops/SEQ_FIXED` 写入 `128` / `256` / `512` / `1024` 可强制该长度（A/B 测试用，删除后恢复自动分桶）；`256`/`512` 的效果见 1.3 节。

### 2.3 部分 DiT offload + 永久 CPU pinned 备份（`ltxops/partial_offload.py`，当前主方案）

问题：C500 可用显存约 62.1 GiB（标称 64 GiB，总可用 63.59 GiB），权重总量约 65.25 GiB：

| 组件 | 权重 |
|---|---:|
| transformer (DiT) | 35.37 GiB（48 blocks，每 block 约 0.72 GiB） |
| text_encoder (Gemma4 12B) | 22.28 GiB |
| connectors | 5.91 GiB |
| vae + audio_vae + vocoder | 1.69 GiB |

原框架 `ModelLevelOffloadBackend` 按整模块做互斥换入换出（6 次搬运/请求，总计约 2.8 s）。而单卡也装不下三者同时常驻（DiT+Gemma+connectors=63.56 GiB，尚未算激活），且主机内存 cgroup 上限 48 GiB，不能简单同时做全量 CPU 备份。

最终采用的方案：

- **CPU 永久保留 pinned 备份**：
  - Gemma：22.28 GiB
  - connectors：5.91 GiB
  - DiT 前 `PARTIAL_BLOCKS=10` 个 block：7.20 GiB  
  - 合计约 35.39 GiB（与原来整块 DiT 搬运的峰值相当，实测进程 `VmHWM` 约 46.5 GiB，低于 48 GiB 上限）
- **GPU 常驻**：DiT 其余 38 个 block 及其余参数、VAE/audio_vae/vocoder。
- **每请求流程（稳态无 D2H）**：
  1. `Gemma` 前向开始前：将 10 个 DiT block 的 `p.data` 指回 CPU 备份（仅指针切换，释放显存，不做 D2H）；从 CPU 备份 H2D 恢复 Gemma（22.28 GiB，约 0.47 s）。
  2. `Gemma` 前向结束后：`Connectors` 前向开始前，将 Gemma 的 `p.data` 指回 CPU 备份（释放 22.28 GiB，不做 D2H）；H2D 恢复 connectors（5.91 GiB，约 0.18 s）。
  3. DiT 第 1 个 step 前：释放 connectors（指回 CPU 备份），从 CPU 备份 H2D 恢复 10 个 DiT block（7.20 GiB，约 0.19 s）；后续 7 个 step 直接早退。
  4. VAE decode 后请求结束，DiT 保持 GPU 常驻，等待下一请求。
- 开关与参数：
  - `ltxops/ENABLE_PARTIAL_OFFLOAD` 存在即启用；
  - `ltxops/PARTIAL_BLOCKS` 内容为同步/异步搬运的 DiT block 数（默认 `10`）；
  - 日志：`/data/ltx25/logs/partial.log`。
- 稳态每个请求仅剩 3 次 H2D（合计约 35.4 GiB，约 0.84 s），**0 次 D2H**；原整模块互斥方案约 1.9–2.0 s 搬运。

### 2.4 旧的交错搬运方案（`ltxops/offload_patch.py`，保留作对照）

- 不改变“整模块互斥”的分组，只把 `SequentialOffloadHook.pre_forward` 中的换出（D2H）与换入（H2D）按字节分 8 轮、用两条 CUDA stream 交错并发；
- 目标 pinned 内存直接分配（避免 `to("cpu")` + `pin_memory()` 二次拷贝）；
- 开关：`ltxops/ENABLE_OVERLAP_SWAP`（与 `partial_offload` 二选一，最终方案不启用它）；
- `ltxops/ENABLE_TIMERS` 可打开只读阶段计时（`logs/phase.log`，生产请关闭）。
- 在 1s 口径下实测单独贡献约 1.0 s（热态 7.23–7.35 s → 6.18–6.30 s）；5s/10s 数据见下表。

### 2.5 TileLang 实验算子（不在最终服务关键路径）

- `ltxops/rmsnorm.py`：可复用 RMSNorm TileLang 算子（C500 上达约 99.8% 带宽峰值）；
- `ltxops/elt.py`：`ada_rmsnorm` / `scale_shift` / `gated_residual` 融合实验；
- 已验证服务实际跑 regional `torch.compile` 时 inductor 已能融合这些 elementwise 链，手写 TileLang 收益很小甚至变慢，因此**当前部署未启用**，仅作为后续算子研究保留。

---

## 3. 仓库文件与部署时的替换/安装位置

仓库目录：

```
README.md                       # 本文件
docs/
  DEPLOY.md                     # 完整部署配方（含环境/模型/补丁/启动/请求）
  RESULTS.md                    # 基准与测量记录
  ISSUES.md                     # 已遇到的问题与解决记录
  DIFFVAE.md                    # 扩散视频解码器（DiffVAE）+ Triton NA 后端说明
  QUANT.md                      # INT8-ConvRot DiT 量化方案、精度/速度/显存与复现记录
  soak/                         # 稳定性/混合压力测试原始数据 (results.tsv / mem.tsv / run.log)
ltxops/                         # 运行时补丁，整目录复制到服务器 /data/ltx25/ltxops
  sitecustomize.py              # PYTHONPATH 注入入口：自动加载下面补丁（含 int8 提前注册）
  partial_offload.py            # 最终：部分 DiT offload + 永久 CPU pinned 备份
  seqlen_patch.py               # 最终：文本序列 128 分桶
  diffvae_na_patch.py           # 可选：DiffVAE 的 Triton NA processor 补丁（ENABLE_DIFFVAE_NA）
  na3d_triton.py                # 可选：DiffVAE P2 Triton 3D 邻域注意力 kernel
  int8_convrot_patch.py         # 可选：INT8-ConvRot DiT 量化方法 + Gemma CPU swap（ENABLE_INT8_CONVROT_DIT）
  offload_patch.py              # 旧：双流交错 overlap_swap（备选）
  rmsnorm.py / elt.py           # TileLang 实验算子（当前部署未启用）
  __init__.py
patches/
  patch_od.py                   # 唯一必须改 site-packages 的补丁：LTX_OD_KWARGS_JSON 透传
  restore_extras.sh             # 回滚 patch_od.py
  patch_extras.py               # 历史版本（已被 patch_od.py 取代，勿同时执行）
  patch_pipe.py                 # 历史版本（勿单独执行）
  restore_tilelang.sh           # 回滚可选 TileLang reduce.h 补丁（如手动打过）
config/
  ltx25.yaml                    # deploy yaml（Conv VAE）
  ltx25_diffvae.yaml            # DiffVAE 配置变体（ltx2_use_conv_vae: false）
  mk_yaml.py                    # 生成 ltx25.yaml（路径写死 /data/ltx25/ltx25.yaml，可手改）
  env.sh                        # 环境变量（HF/TILELANG 缓存目录等）
bench/
  bench.py                      # 早期单算子/模型基准脚本
  soak_test.sh                  # 稳定性测试脚本（串行混合 + 并发 2/4 客户端，可重跑）
```

### 3.1 需要改动的系统/模型文件（极少数）

1. **site-packages 补丁（必须）**：
   - 目标文件：`/opt/conda/lib/python3.12/site-packages/vllm_omni/engine/stage_init_utils.py`
   - 执行 `patches/patch_od.py`（在服务器上运行，需 root 可写该路径），使其支持 `LTX_OD_KWARGS_JSON` 环境变量透传 `OmniDiffusionConfig` 字段。
   - 回滚：`patches/restore_extras.sh`（从 `.orig_od` / `.orig_extras` 备份恢复）。
   - 该补丁是严格 no-op：不设 `LTX_OD_KWARGS_JSON` 时行为不变。
2. **模型目录只加一个合成配置（必须）**：
   - 在模型目录 `$MODEL` 下新建 `config.json`（不改任何权重文件）：

     ```json
     {"model_type": "clip",
      "architectures": ["LTX2DistilledOneStagePipeline"]}
     ```

   - 原因：diffusers 包只有 `model_index.json`，vLLM engine 引导链需要 `config.json`，且 `_ARCH_TO_MODEL_TYPE` 没有 LTX。
3. **运行时补丁目录（不改 site-packages）**：
   - 将 `ltxops/` 整个目录复制到 `/data/ltx25/ltxops/`，启动时把 `PYTHONPATH` 指向它；
   - `sitecustomize.py` 在 `vllm_omni` 初始化完成后自动加载补丁；
   - 开关通过文件标记（`ENABLE_PARTIAL_OFFLOAD` / `ENABLE_SEQLEN_BUCKET` 等）控制，因为 vllm worker 子进程不继承自定义环境变量。
4. **可选的 TileLang `reduce.h` 补丁**（`restore_tilelang.sh` 涉及）只与 `ltxops/rmsnorm.py` 等实验算子有关，最终服务不需要；如未手工改过，不需要运行。

模型文件（权重）不替换、不修改，也不上传本仓库。

---

## 4. 如何部署运行

以下命令在**远程沐曦 C500 服务器**执行（路径以 `/data/ltx25` 为例，可按实际调整）。

### 4.1 准备目录和模型

```bash
mkdir -p /data/ltx25/{models,outputs,cache/tilelang,cache/triton,hf,logs,ltxops}
# 自行准备权重到：
# /data/ltx25/models/LTX-2.5-Diffusers   （Lightricks/LTX-2.5-Diffusers，diffusers 目录结构）
# 并在该目录写入上面的合成 config.json
```

### 4.2 复制补丁/配置并安装 `patch_od.py`

```bash
# 假设本仓库已 clone 到 /data/ltx25/repo（或直接上传相应文件）
cp -r /data/ltx25/repo/ltxops/* /data/ltx25/ltxops/
cp /data/ltx25/repo/config/ltx25.yaml /data/ltx25/ltx25.yaml

# 安装 site-packages 补丁（只需一次）
/opt/conda/bin/python /data/ltx25/repo/patches/patch_od.py
```

### 4.3 选择最终优化开关

```bash
cd /data/ltx25/ltxops
rm -f ENABLE_OVERLAP_SWAP ENABLE_TIMERS
touch ENABLE_PARTIAL_OFFLOAD ENABLE_SEQLEN_BUCKET
printf '10\n' > PARTIAL_BLOCKS
```

- 关闭文本分桶：`rm -f ENABLE_SEQLEN_BUCKET`（恢复固定 1024，输出与历史 1024 兼容）；
- 切换回旧交错方案：`rm -f ENABLE_PARTIAL_OFFLOAD; touch ENABLE_OVERLAP_SWAP`；
- 调整部分 offload 的 DiT block 数：修改 `PARTIAL_BLOCKS`（默认 10，约 7.20 GiB CPU 备份）。

### 4.4 环境变量

```bash
export MACA_PATH=/opt/maca MACA_HOME=/opt/maca
export PATH=/opt/maca/mxgpu_llvm/bin:/opt/maca/bin:/opt/conda/bin:/usr/local/bin:/usr/bin:/bin:$PATH
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/lib64:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib:/opt/maca/mxshmem/lib:$LD_LIBRARY_PATH
export CUDA_PATH=/opt/maca/tools/cu-bridge
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TILELANG_CACHE_DIR=/data/ltx25/cache/tilelang
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH=/data/ltx25/ltxops

export LTX_OD_KWARGS_JSON='{
  "extras": {"ltx2_use_conv_vae": true},
  "enable_cpu_offload": true,
  "diffusion_compile_dynamic": false,
  "custom_pipeline_args": {"pipeline_class": "vllm_omni.diffusion.models.ltx2.pipeline_ltx2.LTX2DistilledOneStagePipeline"}
}'
```

三项配置的作用：

- `extras.ltx2_use_conv_vae=true`：走 `vae/` 的卷积 VAE，避开需要 `natten`/HF Hub 的 DiffVAE；
- `enable_cpu_offload=true`：让 OCR/辅助组件提前停在 CPU，避免初始化时编码器组 + DiT 直接 OOM；
- `custom_pipeline_args.pipeline_class=...LTX2DistilledOneStagePipeline`：覆盖 `model_index.json` 的 `LTX2Pipeline`（完整版需要 `transformer_full/`），改用 distilled one-stage（使用 `transformer/`）。

### 4.5 启动服务

```bash
cd /data/ltx25
nohup /opt/conda/bin/vllm serve /data/ltx25/models/LTX-2.5-Diffusers \
  --omni --deploy-config /data/ltx25/ltx25.yaml \
  --host 127.0.0.1 --port 8098 > logs/serve.log 2>&1 &
```

等待就绪（约 4–5 分钟，含加载 + regional compile + dummy run）：

```bash
for i in $(seq 1 200); do
  curl -s -m 3 http://127.0.0.1:8098/v1/models > /dev/null && break
  sleep 3
done
```

### 4.6 发送请求

`/v1/videos/sync` 只接受 **form-data**；`num_frames` 必须满足 `8k+1`（如 25=1s、121=5s、241=10s，24fps）：

```bash
curl -X POST http://127.0.0.1:8098/v1/videos/sync \
  -F 'prompt=A red fox in fresh snow at sunrise, warm rim light, 35mm film grain' \
  -F 'size=768x512' -F 'num_frames=121' -F 'seed=1234' \
  -o /data/test/out_5s.mp4
```

### 4.7 启动后自检

正常启动日志应包含：

```
Model-level offloading enabled: transformer <-> text_encoder, connectors (mutual exclusion); resident on GPU: vocoder
Regional compilation applied to 48 module(s) for repeated blocks ['LTX2VideoTransformerBlock'].
Model runner: transformer configured for lazy regional torch.compile with dynamic=False
```

启用文件后，对应日志：

```bash
tail -5 /data/ltx25/logs/partial.log     # 应有 APPLIED / GEMMA_IN / CONN_IN / LOAD_DIT / DI T_IN
tail -5 /data/ltx25/logs/seqlen.log      # 应有 APPLIED / CHOOSE orig=1024 new=128 ...
```

服务统计日志中可看每次请求的 `diffusion_engine_exec_time_s`。

---

## 5. 注意事项

- 目前实测环境：Ubuntu 22.04、MACA 3.8.2.6 / Driver 3.9.35、Python 3.12.11、torch 2.10.0+metax3.8.2.2、triton 3.6.0+metax、tilelang 0.1.12+maca、vllm 0.28.0、vllm-metax 0.28.0、vllm-omni 0.28.0、vllm_omni_metax 0.28.0、transformers 5.14.1、diffusers 0.40.0。
- `vllm_omni_metax` 按 MACA 3.9.0 编译，运行时 3.8.2 会打印兼容性 warning，但服务可运行。
- 本机无 NVML，显存统计走 profiling fallback。
- 主机内存 48 GiB cgroup 上限；`partial_offload` 的 CPU pinned 备份约 35.4 GiB，实测 `VmHWM` 约 46.5 GiB，部署时不要同时运行其他大内存进程。
- 首次请求/形状变化会触发 lazy regional compile，冷态比热态慢；`seqlen_patch` 动态切换 1024↔128 会在同一进程中触发一次新形状编译。
- 更多问题记录见 [docs/ISSUES.md](docs/ISSUES.md)，完整部署细节见 [docs/DEPLOY.md](docs/DEPLOY.md)，完整实测数据见 [docs/RESULTS.md](docs/RESULTS.md)。
- DiffVAE（扩散视频解码器）+ Triton 3D 邻域注意力后端：见 [docs/DIFFVAE.md](docs/DIFFVAE.md)，配置变体 `config/ltx25_diffvae.yaml`，补丁 `ltxops/na3d_triton.py` / `ltxops/diffvae_na_patch.py`（5s 28.1s / 10s 62.4s 热态，较原始 Triton 2.2–2.3×）。
- INT8-ConvRot DiT 量化（实验）：见 [docs/QUANT.md](docs/QUANT.md) 与 1.7 节；补丁 `ltxops/int8_convrot_patch.py`（`ENABLE_INT8_CONVROT_DIT`，当前实验服务用 full 1144 层 + DiffVAE + Gemma CPU swap，回滚用 `/data/ltx25/start_baseline.sh`）。
