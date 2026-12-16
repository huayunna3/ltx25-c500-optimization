# LTX-2.5 on MetaX C500 — 问题与解决方案汇总

四类：硬件差异 / 版本差异 / API 契约 / 测量口径。
每条都含：「现象 → 根因 → 解决 → 是否已解」。

---

## 一、硬件差异（CUDA 经验在这里全错）

| # | 现象 | 根因 | 解决方案 | 状态 |
|---|---|---|---|---|
| H1 | `p.max_threads_per_multiprocessor` AttributeError | 沐曦改名为 `max_threads_per_multi_processor`（多一个下划线） | `_prop(p, *names)` 容错读取 | 已解 |
| H2 | TileLang 归约多 2 次 `__syncthreads` | `tl_templates/maca/reduce.h` 硬编码 `offset >= 32` 走 smem，但 **wave=64**，offset=32 仍在同 wave 内 | 改 `>= 64`；th=64 归约变 0 barrier。+6.4%（短 kernel） | 已解 |
| H3 | 96 KB smem tile 编译报错 | `shared_memory_per_block = 65536` 且 optin 也是 65536，**64 KB 硬顶，无 opt-in**（H100 有 227 KB） | tile 上限按 64 KB 设计 | 已解（约束） |
| H4 | RMSNorm 慢 28.6% | C500 **除法器吞吐约 1/4 FMA**；TileLang 把 `x/sqrt(s)` 的 sqrt 广播进 float4 各分量重算 | 先算标量 `rstd = 1/sqrt(...)` 再乘。0.4678→0.3648 ms | 已解 |
| H5 | `torch.nn.RMSNorm` 带 weight 时 8 个 kernel，慢 6.9× | 沐曦无 fused rms_norm 的 affine 路径，fallback composite | 自写 TileLang 单 kernel（带 weight 也 1 个 kernel） | 已解 |
| H6 | `get_device_properties().L2_cache_size` 仅 8 MB | 实际硬件 | 所有 tile/L2 复用策略按 8 MB 设计 | 已解（约束） |
| H7 | `elementwise` 在 `FunctionEventAvg` 上不存在 `cuda_time_total` | torch 2.10 上游改名为 `device_time_total` | 容错读取 | 已解 |
| H8 | `torch.version.cuda` 报 11.6，`get_device_capability()` 报 (8,0) | 沐曦伪造兼容值 | 不信这两个值，只用实测属性 | 已解 |
| H9 | `cudagraph` 后端对 TileLang `out_idx=-1` 必然 FAIL | 每次调用分配输出，违反 cudagraph 约束 | 属正常，短 kernel 用 cupti | 已解（认知） |
| H10 | 硬件计数器采集失败 `mcErrorNotPermitted` | 官方定位：mcProfiler **仅 GPU 裸金属**，在线实验环境不适用；容器无 `CAP_SYS_ADMIN` | 放弃计数器，改用 do_bench 三后端 + torch.profiler + mcTracer | 已封案 |

## 二、版本差异

| # | 现象 | 根因 | 解决方案 | 状态 |
|---|---|---|---|---|
| V1 | `import kernels` 拿到 HuggingFace 的 `kernels 0.14.1` 而非本地目录 | 包名冲突 | 本地模块改名 `ltxops` | 已解 |
| V2 | `vllm_omni_metax` 警告 MACA 版本不兼容 | 插件按 **MACA 3.9.0 / torch 2.10.0+metax3.9.0.8** 编译，运行时是 **3.8.2 / 3.8.2.2** | 兼容检查通过（3.8.2 ≥ 3.7.0），可运行；但存在算子缺失风险 | 可运行，有风险 |
| V3 | `from __future__ import annotations` 导致 `name 'dtype' is not defined` | TileLang 把 `T.Tensor((N,D), dtype)` 注解当字符串求值，找不到闭包变量 | 删掉该 import（3.12 原生支持 `int \| None`） | 已解 |
| V4 | LTX-2.5 DiffVAE 要求 `shi-labs/natten` Hub kernel | `kernels.get_kernel("shi-labs/natten")` 需访问 HF Hub；本机 huggingface.co 不通 | `extras={"ltx2_use_conv_vae": True}` 走卷积 VAE；我们的 `vae/` 正是 `AutoencoderKLLTX2Video` | 已解 |
| V5 | diffusers 为 `0.40.0.dev0`，docstring/config 与实际不符 | dev 版 | 一律以实测形状为准（见 A3） | 已解 |
| V6 | `cut_stat` 脚本互相污染 | 内部 `create_table()` 用固定 db 文件名 | 每次在 `tempfile.mkdtemp()` 里跑并设 `PYTHONPATH` | 已解 |
| V7 | `cut_stat.py` 无法自动化 | 用 `input()` 交互问时间区间 | 直接调底层 `mc_gpu_kernel_sum.py` | 已解 |
| V8 | `torch.profiler` 输出 kernel 名不可读 | ATen 打印完整模板签名，一行上千字符 | 加压缩层，按总耗时降序重排 | 已解 |

## 三、API 契约（LTX-2.5 的 transformer 前向）

| # | 现象 | 根因 | 解决方案 | 状态 |
|---|---|---|---|---|
| A1 | `'NoneType' object has no attribute 'flatten'` | `use_prompt_adaln_single=True`（2.3 引入），`sigma` 必须显式给 | 传 `sigma=torch.full((B,), 1.0)` | 已解 |
| A2 | `tensor a(4) vs b(8) at dim 1` | `audio_timestep` 不传会**回落到视频 timestep**，token 数不匹配 | 显式传 `audio_timestep`，形状 `(B, aT)` | 已解 |
| A3 | `a(3840) vs b(4096) at dim 2` | `config.caption_channels=3840` 只在 `use_prompt_embeddings=True` 时用；**2.5 吃的是 connectors 输出**：video 4096 / audio 2048 | 按 `connectors` 的 `video_hidden_dim` / `audio_hidden_dim` 传 | 已解 |
| A4 | diffusers `RMSNorm` 是纯 Python composite，960 个实例 × ~7 kernel | 无融合，`x.float().pow(2).mean()` + `rsqrt` + `*` + `.to(bf16)` | 实例级替换 forward 为 TileLang 单 kernel | 已解，1.12× |
| A5 | monkeypatch 类名对已加载模型无效 | `from_pretrained` 已经实例化完毕 | 必须遍历 `named_modules()` 做**实例级** `mod.forward` 替换 | 已解 |

## 四、测量口径（会给出错误结论的坑）

| # | 现象 | 根因 | 解决方案 | 状态 |
|---|---|---|---|---|
| M1 | 同一 RMSNorm event 0.0812 vs cupti 0.0690 ms（差 19%） | event 含 launch 间隔，短 kernel 上系统性高报 | <0.1 ms 一律用 cupti；`bench.py` 在口径差 >10% 时告警 | 已解 |
| M2 | 「冷 L2 133 TFLOPS」无法复现 | 首次测量未预热 / 瞬时降频 | 改为单一参照 200.2 TFLOPS，并删掉冷热双基线 | 已解 |
| M3 | cold/hot 差异 <2% 却被当成两个基线 | 工作集 ≫ 8 MB L2 时刷 L2 无意义 | 只有工作集 <8 MB 才区分冷热 | 已解 |
| M4 | roofline 带宽取哪个 | torch `copy_` 1428，TileLang copy 1476（差 3.4%） | 取可达上限 1476，并在文档注明差别 | 已决 |
| M5 | 源码扫描报「同步屏障 0」误判 | 屏障在 `reduce.h` 模板内部，生成的 .cu 只有调用点 | 加 `reduction_info()` 解析 `AllReduce<N,scale>` 推算 barrier 轮数 | 已解 |
| M6 | 扫描报「矩阵乘指令 1」假阳性 | `#include <...ldsm.h>` 被正则命中 | 扫描前剔除 `#include` 行 | 已解 |

---

## 关键教训（跨类）

1. **任何「CUDA 上应该如此」的假设都要实测**：warp 64、smem 64KB、L2 8MB、除法器 1/4 吞吐，四条全部推翻了默认预期。
2. **先测尺子再测东西**：roofline 不立，优化就是盲人摸象。
3. **二分而非猜测**：copy → scale → norm → norm_h 四步递进，一步一个变量，28.6% 的缺口一测就现形。
4. **算术反验**：`2.6e8 div+sqrt ÷ 2.66e12 ops/s ≈ 0.098 ms` vs 实测多 0.104 ms，吻合才敢下结论。
5. **正确性阈值随 dtype 走**：bf16 的 eps 是 7.8e-3，所以 rel < 1e-2 才算通过。
6. **端到端要分段**：加载 → tiny → mid → REAL，一次只暴露一个错误，否则错会糊成一团。

---

## 五、部署链路（vLLM-Omni 端到端，2026-12-16 新增）

| # | 现象 | 根因 | 解决方案 | 状态 |
|---|---|---|---|---|
| D1 | `KeyError: Pipeline 'LTX2DistilledOneStagePipeline' is not registered to OMNI_PIPELINES` | 顶层 `pipeline:` 字段查的是**多阶段图**注册表，里面没有 LTX | 删掉顶层 `pipeline:`，纯扩散模型用 stage 的 `model_arch` | 已解 |
| D2 | `--deploy-config` 不被识别 | 该 flag 属于 `vllm serve --omni`，不属于 `vllm-omni serve` | 换入口 | 已解 |
| D3 | `no file named config.json found` | diffusers 包只有 `model_index.json`；vllm engine 引导硬要 `config.json`；`_ARCH_TO_MODEL_TYPE` 里没有 LTX 所以自动补丁不触发 | 手写根级 `config.json`（`model_type: clip`） | 已解 |
| D4 | 仍然去拉 `transformer_full/config.json` | `model_index.json` 声明 `_class_name=LTX2Pipeline`（完整版），不是 distilled | `custom_pipeline_args.pipeline_class` 显式指定 `LTX2DistilledOneStagePipeline` | 已解 |
| D5 | OOM，61.68 GiB allocated | `enable_cpu_offload` / `extras` 在 `build_engine_args_dict()` 里被按 `OmniEngineArgs` 字段过滤掉，deploy yaml 的 `engine_extras` 也一样 | 环境变量门控的 `LTX_OD_KWARGS_JSON` 透传补丁（no-op by default） | 已解 |
| D6 | 请求 400 `body.prompt missing, input: None` | `/v1/videos/sync` handler 全是 `Form(...)`，只吃 form-data | 用 `curl -F`，不是 `-d` | 已解 |
| D7 | 500 `num_frames must be 8*k+1, got 48` | 8 倍时间压缩 + 首帧 | 显式 `num_frames=25` | 已解 |
| D8 | 冷态 60.8 s vs 热态 7.78 s | 首请求触发 48 个 block 的 regional torch.compile + 文本编码器换入 | 属正常；可加 warmup 请求预热 | 已解（认知）|
| D9 | `NVML Shared Library Not Found` | 沐曦无 NVML | `gpu_memory_utils` 自动 fallback 到 profiling | 已解（自动）|


---

## 六、性能与测量（2026-12-16 新增）

| # | 现象 | 根因 | 解决方案 | 状态 |
|---|---|---|---|---|
| P1 | 服务里 `elementwise` 并没有 400 ms 那么大 | 400 ms 是 eager 测的；服务跑 regional `torch.compile`，inductor 已把 `ada_rmsnorm`/`gated_residual` 各融成 1 个 kernel（0.142/0.134 ms）；TileLang 手写仅 `ada_rmsnorm` 快 19%（0.115 ms），`gated_residual` 慢 16%；且跳变来源是融合后全程 fp32 vs 逐步 round 到 bf16（maxdiff 6e-2）| 不再以 eager 数据分析服务瓶颈；TileLang 的收益点应放在 inductor 做不好的地方（如融合的 `ada_rmsnorm`）| 已认知 |
| P2 | `torch._dynamo hit config.recompile_limit (8)`，热态变慢 | `diffusion_compile_dynamic` 默认 True，regional compile 每 block 触发 guard 重编译 | `LTX_OD_KWARGS_JSON` 加 `"diffusion_compile_dynamic": false`（纯配置，热态 7.7→7.3 s）| 已解 |
| P3 | 整个模型 CUDA graph 捕获失败：`operation would make the legacy stream depend on a capturing blocking stream` | `Transformer.forward` 里 `prepare_video_coords`/`prepare_audio_coords` 有 CPU→GPU 同步操作（在 block 之外）| 预计算 `video_coords`/`audio_coords` 传入 forward 即可捕获（单 block/算子级本来就能捕获）；regional dyn=False + graph replay 304 ms vs 335 ms | 已验证，未接入服务 |
| P4 | 热态 8.12 s 中 2.8 s（34.5%）在权重搬运 | 单卡 63.6 GiB 装不下 transformer(35.4)+text_encoder(22.3)+connectors(6.05)+VAE(2.4)=66.2 GiB；ModelLevelOffload 三对模块互斥换入换出 | ① 双流交错 D2H/H2D（`ltxops/offload_patch.py`，940+1010 ms）；② 不能只换出 connectors：三者权重 63.75 > 63.6 会 OOM（61.32 GiB 已分配 + 再请求 736 MiB 失败）| 已解/已量化 |
| P5 | 每步 `pre_forward` 量到 21 ms 空转开销 | 是计时 wrapper 里 `_mbytes()` 扫 3899 个参数（~17 ms）算进外层区间 | `_to_cpu`/`_to_gpu` 本来就有首参数早退，空转 ~0.2 ms/步；计时 wrapper 必须 O(1) | 已解 |
| P6 | `SWAP_PRE connectors` 的 470 ms 无法解释 | 实为 wrapper 入口 `cuda.synchronize()` 在等 Gemma 文本编码器的 GPU 计算（~417 ms），被算进下一个 pre_forward | 打点要区分 `sync_in` 与本体 | 已解 |
| P7 | `text_encoder` eager 慢（417 ms / 128 实 token）| `_get_gemma_prompt_embeds` 固定 `max_sequence_length=1024` 且 `padding="max_length"`，永远跑 1024 token 的 Gemma4 12B eager（~59 TFLOPS，29% 峰值）| 未做；可尝试对 text_encoder 单独 compile 或缩短有效序列（受 connectors 压缩比约束）| 遗留方向 |
| P8 | TileKernels 库（deepseek-ai/TileKernels）用不上 | sdist 审阅 145 模块：无 ada_rmsnorm/scale_shift/gated_residual；`quant/rstd.py` Ascend-only（`tilelang.ascend.language.simd`）；`rope_kernel.py` 只支持 rot_dim 64/128 的 1D RoPE，对不上 LTX-2 三轴 RoPE；要求 torch≥2.13 / tilelang≥0.1.15 / SM90+ | 继续用自研 ltxops | 已排除 |
| P9 | `torch.nn.RMSNorm(affine=True)`（bf16 输入 + fp32 weight）单次调用退化成 8 个 kernel | weight=None 时是 1 个 fused kernel，带 weight 时才是 8 个分解 kernel | 正常；不要误判成手写公式展开 | 已认知 |
| P10 | 单独导 `vllm_omni_metax` 报 `current_omni_platform` ImportError / `never became ready after 600 retries` | `vllm_omni` 的 import 次序要求 | 先 `import vllm_omni` 再 `import vllm_omni_metax` | 已解 |
| P11 | 服务 worker 里 `LTX_PHASE_LOG` 之类自定义环境变量丢失 | vllm 拉起 DiffusionWorker 时不清空但重建环境；只有特定变量（如 PYTHONPATH）保留 | 开关与日志路径用**文件标记**（`ltxops/ENABLE_*`），不依赖环境变量 | 已解 |

新增跨类教训：
7. **先看实际执行路径再优化**：服务是 regional torch.compile，测的是 eager 的 elementwise 400 ms → 打错靶子；profile 与优化必须在同一执行模式（compiled / graph / 服务）下对齐。
8. **计时器本身要 O(1)**：在 timed wrapper 里做任何随参数数量增长的工作都会污染外层计时。
9. **GPU 异步性会移动时间归属**：wrapper 拿到的 wall 往往包含上一段的待完成 GPU 工作；必须同时记录入口同步等待时间。
10. **换入换出占大头时，先算搬运账**：单卡 63.6 GiB 装不下全量常驻时，模型级 offload 的搬运时间可以超过计算本身；PCIe 双方向可并行，按字节交错能直接省时间且峰值显存不增。


---

## 七、5s/10s 口径复测与新优化（2026-12-16 最终版）

| # | 现象 | 根因/方案 | 状态 |
|---|---|---|---|
| P12 | 1s 口径下优化收益看起来很大，但与真实视频时长不符 | 1s 时 DiT 仅约 3.3 s，权重搬运/文本/解码等固定开销占比高；改为 5s（121 帧）/10s（241 帧）主口径。1s 仅保留作定位参考 | 已修正 |
| P13 | 固定 1024 文本 token 不只影响 Gemma | LTX-2.5 connectors 用 128 个 learnable registers 填满 padding，输出 1024 个 context token 且 `encoder_attention_mask=None`；DiT 48 block × 8 步 cross-attn 每步消费 1024 text tokens。另之前 standalone 基准用 128 text tokens，低估了 cross-attn | 已定位；`seqlen_patch.py` 分桶缓解 |
| P14 | 文本分桶 128 的质量/一致性问题 | 20 token fox prompt → 128；Gemma/connectors/DiT cross-attn 均缩短，5s 约省 1.0 s、10s 约省 1.3 s；视频连贯但同 seed 构图相对 1024 有变化（5s PSNR-Y 13.18/SSIM 0.57，10s 13.97/0.69）。若需严格复现 1024，试 256/512 或关闭开关 | 已实现，需画质回归 |
| P15 | 想永久 CPU 备份 Gemma + DiT 整块回 CPU 会 host OOM | 主机 cgroup 48 GiB；DiT 35.37 + Gemma 22.28 = 57.65 GiB；且服务 `VmHWM` 已接近 47 GiB。改成只备份 Gemma+connectors+前 10 个 DiT block（约 35.39 GiB），其余 DiT 常驻 GPU；`VmHWM ≈ 46.5 GiB` 可稳定运行 | 已实现（`partial_offload.py`） |
| P16 | 仅把 VAE/vocoder 移出 GPU 不够让三模型常驻 | vae+audio_vae+vocoder 仅 1.69 GiB；DiT+Gemma+connectors=63.56 GiB，仍超过可用空闲显存 62.1 GiB（还没算激活）；至少需再挪走约 6–9 GiB DiT（8–12 blocks）。最终挪 10 blocks（7.2 GiB） | 已定位 |
| P17 | 部分 offload 稳态搬运 | 每请求 0 次 D2H，仅 H2D：Gemma 22.28 GiB（468–489 ms）+ connectors 5.91 GiB（178 ms）+ 10 DiT blocks 7.20 GiB（192 ms）≈0.84 s；对比原整模块互斥约 1.9–2.0 s | 已实现并记录 |
| P18 | partial offload vs overlap 同 seed 输出不是逐帧相同 | 同配置重复请求逐帧一致；不同 offload 方案间有数值漂移（5s PSNR-Y 约 23.9 dB，10s 约 34.3 dB），推测为显存布局/非确定性核选择在扩散迭代中放大；生产前应多 prompt/尺寸回归 | 已记录 |
| P19 | VAE/vocoder 预取能否与 DiT 计算重叠 | 权重仅 1.69 GiB，pinned H2D 约 33 ms，放在独立 stream 的最后 1–2 个 DiT step 可完全隐藏；但当前保持常驻 GPU（省去预取复杂度，收益只有几十 ms）。完整 VAE 解码必须等最后一步去噪后的 latent，单请求内不能提前；如需重叠需做时间分块流水 | 已分析，未启用 |
| P20 | 1s 时早期 `overlap_swap` 数据 vs 5s/10s | 5s/10s 下交错方案（`dynamic=False`+`overlap_swap`+1024）热态 15.38–15.44 / 29.87 s；与原始默认（16.08 / 30.51 s）合计差约 0.65–0.7 s。5s/10s 下未单独测 `dynamic=False`+默认 offload，无法精确拆分 `dynamic=False` 与 `overlap_swap` 各自贡献 | 已记录 |
| P21 | 真实速度与 A100 公开数据量级 | 公开 A100 80GB BF16 768×512×121f×8步约 18.5 s（峰值显存 76.8 GB 全常驻）；C500 最终 5s 12.7 s、原始默认 16.1 s；RTX PRO 6000 BF16 9.4–10.9 s、NVFP4 6.2–8.0 s。C500 理论 BF16 200.2 TFLOPS（A100 312）且显存更小需 offload，当前 5s 已接近 BF16 roofline | 已核对公开数据 |
| P22 | 分桶 128/256/512/1024 如何取舍 | 同 seed 偏移（5s SSIM：128=0.568、256=0.637、512=0.706；10s：128=0.686、256=0.671、512=0.806），512 视觉最接近 1024；耗时 5s 128/256/512/1024=12.74/12.88/13.17/13.74 s，10s=27.29/27.41/27.87/27.96 s；同进程连续切 4 个桶会触发 `recompile_limit` 污染 1024 10s 计时，需分开进程测 | 已测；推荐 512 折中或 128 追速度 |
| P23 | 长稳/混合压力部分验证 | 30 条 5s/10s 串行混合请求：30/30 HTTP 200，5s 热态 13–14s、10s 热态 28–29s（首条 19/31s），VmHWM 恒定 47.08 GiB、RSS/cgroup 周期波动无上涨；并发 2/4 客户端阶段因让路网关测试中止，未验证，不能当并发结论；可重跑 bench/soak_test.sh | 部分完成 |
