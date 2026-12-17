# LTX-2.5 DiffVAE（扩散视频解码器）在 MetaX C500 上的部署与 Triton NA 后端

状态：**已跑通 5s/10s 端到端并完成 P0/P1/P2 优化**（2026-12-17）。

## 1. DiffVAE 是什么

- LTX-2.5 的第二种视频解码器，**decoder-only**，与卷积 VAE 共享同一个 latent 空间；替换的是视频解码阶段（`vllm_omni` 里 `video_decoder = self.diffusion_decoder if use_diffusion_decoder else self.vae`），不是整个 VAE autoencoder。
- 偏向画质（人脸/纹理/画面文字/运动伪影），代价是额外一次扩散解码步骤与显存/时间。
- 结构（`LTX2VideoDiffusionDecoderModel`）：417,133,616 参数（BF16 约 0.78 GiB）
  - 阶段 1–4：确定性 3D 邻域注意力上采样（`det_stages` 394M 参数）
  - 阶段 5：8 个扩散 block（`diff_blocks` 8.9M 参数），默认 `decoder_num_inference_steps=1`、`model_output_type="x0"`，单步 x0 预测
- 权重来源：ModelScope 官方 `Lightricks/LTX-2.5` 的 `vae/ltx-2.5-video-vae-bf16.safetensors`（1.47 GB，整 VAE 文件），放置到：
  `/data/ltx25/models/LTX-2.5-Diffusers/vae/ltx-2.5-video-vae-bf16.safetensors`
  `diffusion_decoder/config.json` 由 `diffusers 0.40.0` 默认配置生成（与 vllm-omni native 转换路径兼容；官方 Diffusers 配置里的 `decoder_keyframe_type_embedding` 为后续版本字段）。

## 2. 依赖与开启方式

vllm-omni 0.28.0 的 DiffVAE 路径默认强制使用 `LTX2VideoVaeNeighborhoodNattenProcessor`，依赖 `kernels` 从 HF Hub 拉取 `shi-labs/natten`：
- HF Hub 不可达；且 `shi-labs/natten` kernel 只有 NVIDIA CUDA / torch 2.11+ 的预编译变体，`torch 2.10.0+metax3.8.2.2` 下 `kernels.has_kernel(...) == False`；
- 即使走 `hf-mirror.com` 也只能拿到不兼容的 CUDA 变体，无法在 MACA 上执行。

替代方案：使用官方 Lightricks LTX-2 仓库的 Triton fallback（`packages/ltx-core/.../fallback_na/triton_na.py`），在本仓库 `ltxops/na3d_triton.py` 中适配并优化。

开启步骤：
```bash
# 1) 开关文件
touch /data/ltx25/ltxops/ENABLE_DIFFVAE_NA

# 2) yaml 里 extras.ltx2_use_conv_vae 设为 false（见 config/ltx25_diffvae.yaml）

# 3) 关键：vae_use_tiling 必须进 LTX_OD_KWARGS_JSON，否则 10s 全量解码 OOM
export LTX_OD_KWARGS_JSON='{
  "extras": {"ltx2_use_conv_vae": false},
  "vae_use_tiling": true,
  "enable_cpu_offload": true,
  "diffusion_compile_dynamic": false,
  "custom_pipeline_args": {"pipeline_class": "vllm_omni.diffusion.models.ltx2.pipeline_ltx2.LTX2DistilledOneStagePipeline"}
}'
```

关闭 / 恢复 Conv VAE：
```bash
rm -f /data/ltx25/ltxops/ENABLE_DIFFVAE_NA
cp /data/ltx25/ltx25.conv_bak.yaml /data/ltx25/ltx25.yaml
# 并把 LTX_OD_KWARGS_JSON 中的 ltx2_use_conv_vae 改回 true（vae_use_tiling 可保留）
```

## 3. Triton 3D 邻域注意力后端

- 接口：`ltxops/diffvae_na_patch.py` 定义 `TritonNAProcessor`，通过 sitecustomize 替换
  `vllm_omni.diffusion.models.ltx2.ltx2_components._create_ltx25_natten_processor`；
  输入 `(B,T,H,W,C)`，调用 `attn.project_qkv` 后做 `(B,T,H,W,NH,HD)` 的非因果 3D NA，`scale=1.0`（q 已预缩放），窗边界采用 NATTEN 的 inward-shift 语义。
- 正确性：小形状（含非整除网格）对比原 Triton kernel / fp32 参考：bf16 maxdiff 约 1.56e-2（exp2/规约舍入量级），fp32 约 1.2e-6；解码输出 finite。

### 优化记录（stage5 `11×11×11`，tile 79×128×192，bf16）

| 阶段 | 做法 | 单层耗时 | 相对原始 |
|---|---|---:|---:|
| 原始官方 Triton | one program=16 W queries, 逐 (tk,hk) 平面 | 2611.8 ms | 1.00× |
| P1 | 去掉 wk 循环、扁平化 plane 循环、exp2、pack=2 平面、`num_warps=4,num_stages=2` | 863.2 ms | 3.03× |
| **P2（最终）** | H 方向 query tile `h_tile=4 ×16=64 queries`，源平面 K/V 跨 H 行复用，pack=2，`num_warps=4,num_stages=1` | **294.5 ms** | **8.87×** |

P2 设计要点：
- `M = h_tile(4) × block_q(16) = 64` 个 query，`NH_MAX = h_tile + kh - 1 = 14` 个 H 源平面；H 方向 K/V 复用；
- 逐 query 行的 `h_start/h_end/w_start/w_end` 做 inward-shift mask（不满足可见性的行在该平面通常全 mask，代码显式用 `p_val = where(vis, exp2(...), 0)`，避免全 mask 行产生伪权重/NaN）；
- 扫描中 `h_tile=8` 因寄存器压力变慢，`num_warps=8` 变慢，`pack=4` 也退化。

## 4. 性能结果（768×512，24fps，seed=1234，fox prompt，8 步，partial10+128，tiling 开启）

独立 DiffVAE 解码（随机 latent，BF16，Triton 后端）：

| 时长 | 原始 DiffVAE Triton | P1 | P2 | P2 相对原始 |
|---|---:|---:|---:|---:|
| 5s（121 帧） | 59.36 s | 28.93 s | **20.15 s** | 2.95× |
| 10s（241 帧） | 115.67 s | 56.43 s | **37.13 s** | 3.11× |

峰值 allocated：11.57 / 12.74 GiB。

端到端服务（`diffusion_engine_exec_time_s` 热态）：

| 配置 | 5s | 10s |
|---|---:|---:|
| Conv VAE（原最终配置） | 12.66–12.72 s | 27.28 s |
| DiffVAE 原始 Triton（warm1） | 62.583 s | 141.011 s |
| DiffVAE P1（warm1） | 36.650 s | 81.872 s |
| **DiffVAE P2（warm1）** | **28.114 s**（wall 29 s） | **62.432 s**（wall 64 s） |
| DiffVAE P2 warmup | 34.314 s | 65.120 s |

P0 5s 独立解码 53.50 s 中 NA 占 52.43 s（98%），`(11,11,11)` 占 48.72 s（93%），因此只重点优化 stage5。

## 5. 当前状态 / 文件

- 远端当前服务：DiffVAE + P2 Triton，pid `312861`；配置备份 `/data/ltx25/ltx25.conv_bak.yaml`。
- 远端测试产物：`/data/test/diffvae_5s_warm1.mp4`、`/data/test/diffvae_10s_warm1.mp4`、`/data/test/diffvae_summary.tsv`、`/data/test/diffvae_na/{profile_na.log,bench_na_v2.log,bench_na_v3.log,bench_na_v4.log,decode_v3.log}`。
- 仓库文件：
  - `ltxops/diffvae_na_patch.py`：Triton processor patch
  - `ltxops/na3d_triton.py`：P2 Triton 3D NA kernel
  - `ltxops/sitecustomize.py`：加载 `diffvae_na_patch`
  - `config/ltx25_diffvae.yaml`：DiffVAE yaml 变体（`ltx2_use_conv_vae: false`；切 yaml 时仍需 `vae_use_tiling: true` 进 `LTX_OD_KWARGS_JSON`）
