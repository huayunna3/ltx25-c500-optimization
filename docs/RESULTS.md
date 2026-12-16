# LTX-2.5 on MetaX C500 — 基准与优化记录

机器: MetaX C500 1×64 GiB | MACA 3.8.2 | Driver 3.9.35 | torch 2.10.0+metax3.8.2.2
tilelang 0.1.12+maca | vllm-omni 0.28.0 | 权重 Lightricks/LTX-2.5-Diffusers 66.2 GiB

## roofline（实测峰值，cupti 纯 kernel 口径）

| 项 | 实测 | 理论 | 达成 |
|---|---|---|---|
| 带宽 torch copy_ (1 GiB r+w) | 1428 GB/s | 1843 (4096bit×1.8GHz×2) | 77% |
| **带宽 TileLang copy (537 MB r+w)** | **1476 GB/s** | 同上 | **80%** |
| bf16 算力 (4096³ mm) | 200.2 TFLOPS | — | — |

取 1476 作可达上限：torch 的 copy_ 调度不如手写 TileLang，低 3.4%。

## 硬件约束（勿照搬 CUDA）

| 项 | A100 参照 | C500 实测 |
|---|---|---|
| warp / wave | 32 | **64** |
| smem/block | 163 KB（可 opt-in） | **64 KB（硬上限）** |
| L2 | 40 MB | **8 MB** |
| regs/SM | 65536 | **131072** |
| SM 数 | 108 | 104 |
| `torch.version.cuda` | 12.x | **11.6（假值）** |
| `get_device_capability()` | 真实 | **(8,0) 伪造** |
| 除法器吞吐 | ~1/4 FMA | **~1/4 FMA，且是最贵指令** |

## RMSNorm（`qk_rms_norm` 靶点）—— 已收敛到带宽上限

D=2048, N=65536, 537 MB（torch 在此规模无 L2 红利，才是公平基线）

| 实现 | ms (cupti) | GB/s | %峰值 | 相对 torch |
|---|---|---|---|---|
| torch 原生（6 个 elementwise kernel） | 3.6230 | 148 | 10% | 1.00× |
| TileLang v1（`x/sqrt(s)*w`） | 0.4678 | 1148 | 78% | 7.74× |
| **TileLang v2（`rstd=1/sqrt; x*rstd*w`）** | **0.3648** | **1472** | **99.8%** | **9.93×** |
| 参照：纯 copy（同 tiling） | 0.3637 | 1476 | 100% | 9.96× |

自动选块后覆盖各 head_dim（每档 537 MB）：

| D | blk | th | GB/s | %峰值 | 相对 torch |
|---|---|---|---|---|---|
| 128 | 16 | 64 | 1461 | 98.9% | — |
| 256 | 8 | 64 | 1462 | 99.1% | — |
| 512 | 4 | 64 | 1460 | 98.9% | — |
| 1024 | 2 | 64 | 1459 | 98.9% | 9.99× |
| 2048 | 1 | 64 | 1472 | 99.8% | 10.03× |
| 4096 | 1 | 128 | 1454 | 98.5% | 9.94× |

**结论：RMSNorm 已无优化空间，与 memcpy 同速。**

## 关键发现

1. **C500 的除法器是全场最贵的指令**（缺口 28.6% 的唯一来源）
   TileLang 把 `x / T.sqrt(ss/D+eps) * Wt[j]` 向量化成
   `make_float4(sqrtf(k), sqrtf(k), sqrtf(k), sqrtf(k))` + 逐分量除法，
   每行 2048 次 div + 2048 次 sqrt。改成先算标量 `rstd = 1/sqrt(...)` 再乘，
   0.4678 → 0.3648 ms。误差模型：2.6e8 div+sqrt ÷ 2.66e12 ops/s ≈ 0.098 ms，
   与实测多出的 0.104 ms 吻合。
   **规则：归一化/缩放类 kernel 一律用乘法，禁用 `/`。**

2. **短 kernel 上 event 后端高报 ~19%**（含 launch 间隔），<0.1 ms 一律用 cupti。
   同一 RMSNorm：event 0.0812 vs cupti 0.0690 ms。

3. **torch 原生是 6 个独立 elementwise kernel**（cut_stat 实测），每个重读一遍显存。
   融合成 1 个是 ~10× 的来源。

4. **TileLang 的 MACA 归约模板按 warp=32 写死**，`offset >= 32` 走 smem。
   在 wave=64 上 offset=32 仍在同一 wave 内，白多 2 次 `__syncthreads`。
   补丁改成 `>= 64`，th=64 归约变 0 次 barrier：
   N=65536 1126→1147 GB/s，N=8192 969→1031 GB/s（+6.4%）。
   回滚: `bash /data/ltx25/restore_tilelang.sh`

5. **每块必须 ≥2 KB 连续数据，每线程 ≤32 个 fp32 元素**
   - D=128 blk=1（256 B 行 / 64 线程 = 2 B/线程）退化成标量访存：**263 GB/s**
   - D=128 blk=16（2 KB / 块）：**1461 GB/s**（5.6×）
   - D=128 blk=64：128+128 regs/thread 溢出到 local memory：**165 GB/s**（8.8× 回退）

6. **cold/hot 只对工作集 < 8 MB 有意义**。大 kernel 冷热差 < 2%，不是两个基线。

## 工具

- `/data/ltx25/bench.py` — 统一基准：三口径计时 / roofline 达成率 / 源码 dump + 特征扫描 / mcTracer+cut_stat
- `/data/ltx25/ltxops/rmsnorm.py` — 可复用 RMSNorm，按 D 自动选块，含三条约束的注释
- `/data/ltx25/restore_tilelang.sh` — reduce.h 补丁回滚
- `/data/ltx25/prof/` — 各轮扫描脚本与生成代码

## 踩过的坑

- `kernels` 目录名与 HuggingFace 的 `kernels` 包冲突 → 改名 `ltxops`
- `from __future__ import annotations` 会让 TileLang 求值 `T.Tensor((N,D), dtype)`
  字符串注解时找不到闭包变量 → 报 `name 'dtype' is not defined`
- `torch.cuda.get_device_properties` 里沐曦把 `max_threads_per_multiprocessor`
  写成 `max_threads_per_multi_processor`
- `cudagraph` 后端要求 fn 内不分配显存，TileLang `out_idx=-1` 每次分配输出 → 必然 FAIL，属正常

## 计数器结论（已封案）

`libmcpti.so` 有完整 166 个 metric 且可枚举，但采集被驱动拒绝 `mcErrorNotPermitted`。
官方定位：mcProfiler 仅支持 **GPU 裸金属**，明确不适用于本在线实验环境。
容器 `CapBnd` 无 `CAP_SYS_ADMIN`，无法自救。
替代方案：do_bench 三后端 + torch.profiler + mcTracer/cut_stat + 源码扫描 + 实测 roofline。

## 待办

- [x] bench.py 统一口径
- [x] RMSNorm 融合 + 除法消除 + wave-64 归约修复（**9.93×，99.8% 峰值**）
- [x] 权重下载与完整性校验（16/16 safetensors，66.2 GiB）
- [ ] vllm-omni distilled 端到端跑通，记录首帧延迟 / 单条耗时 / 显存峰值 / 温度
- [ ] TileLang GEMM 按 64 KB smem / 8 MB L2 重扫参数
- [ ] 其余靶点：`residual_adaln`、`swiglu`、`fna`、`rope_tables`


---

## 端到端（vLLM-Omni 服务，2026-12-16，C500 单卡 64 GiB）

测例：prompt "A red fox in fresh snow at sunrise, warm rim light, 35mm film grain"，
`size=768x512`，`num_frames=25`（latent 4×16×24 → 1536 video tokens，16 audio tokens，
text 128 tokens），24 fps，8 去噪步。

| 配置 | 冷态首请求 | 热态 | 相对基线 |
|---|---|---|---|
| 基线：默认 `diffusion_compile_dynamic=True`，默认 offload | 105.4 s | 7.72–7.78 s | 1.00× |
| `diffusion_compile_dynamic=false` | 19.5 s | 7.23–7.35 s | 1.06× |
| + `ltxops/offload_patch.py`（`ENABLE_OVERLAP_SWAP`）| 18.2 s | 6.18–6.30 s | **1.24×** |

冷态还受益于 dynamic=False 编译时间 60 s+ → 16 s（首请求里完成），
冷/热差 100 s+ → 12 s。

### DiT 单步（1536 tokens，vllm_omni 真实模型独立装载，standalone）

| 模式 | wall ms/step |
|---|---|
| eager | 391.2 |
| regional compile `dynamic=True` | 428.6（比 eager 还慢）|
| regional compile `dynamic=False` | 335.3 |
| regional dyn=False + CUDA graph（需预计算 coords 传入）| 304.1 |

FLOPs 口径：18.99B 参数 × 2 × 1536 tokens = 58.3 TFLOP/step；
335 ms → 174 TFLOPS（200.2 TFLOPS 峰值的 87%）。

### 基线热态 8.12 s 的分阶段归因（插桩实测）

| 组件 | ms | 占比 |
|---|---|---|
| DiT 计算 8 步（486 ms/步，dynamic=True）| 3887 | 47.8% |
| 权重搬运（DiT D2H 736、Gemma H2D 484、Gemma D2H 449、connectors H2D 129、DiT H2D 886、connectors D2H 119）| 2804 | 34.5% |
| VAE 解码 | 437 | 5.4% |
| 文本编码器 + 连接器计算（Gemma 固定 1024 token 填充序列，eager）| ~470 | 5.8% |
| 其他 | ~500 | 6.2% |

### 遗留优化点（未做）

- text_encoder 单独 torch.compile（417 ms eager，29% 峰值）
- 把 CUDA graph 接进服务（regional dyn=False + graph 再省 ~31 ms/step ≈ 250 ms/请求）
- VAE 解码 compile

产物在 `/data/test/`：`final_warm.mp4`、`final_warm2.mp4`、`dynF_overlap_*.mp4`、
`dynF_plain_*.mp4`，以及 8 s 基线产物 `/data/ltx25/outputs/ltx25_fox_cold.mp4` 等。


---

## 5s / 10s 口径复测与新优化（2026-12-16 最终版）

测例：prompt `A red fox in fresh snow at sunrise, warm rim light, 35mm film grain`，`size=768x512`，24fps，`seed=1234`，8 步；
5s = `num_frames=121`（latent 16×16×24 → 6144 video tokens），10s = `num_frames=241`（11904 video tokens）。
以下均为 `diffusion_engine_exec_time_s` 热态。

| 配置 | 5s | 10s |
|---|---:|---:|
| 原始默认：`dynamic=True` + 默认整模块 offload + 固定 1024 | 16.08 s | 30.51 s |
| `dynamic=False` + `overlap_swap` + 固定 1024 | 15.38–15.44 s | 29.87 s |
| `overlap_swap` + 文本分桶 128 | 14.41–14.44 s | 28.58 s |
| 固定 1024 + `partial_offload`（10 blocks） | 13.75–13.86 s | 28.62 s |
| **最终：`partial_offload`（10 blocks）+ 文本分桶 128** | **12.66–12.72 s** | **27.28 s** |

冷/热（最终配置）：
- 5s：冷态 `18.40–18.59 s`，热态 `12.66–12.72 s`（HTTP wall 约 13 s）
- 10s：冷态 `29.94 s`，热态 `27.28 s`（HTTP wall 约 29 s）
- 原始默认 5s 冷态 `44.12 s`（含 dynamic compile），10s 首次 10s 形状 `45.29 s`；上一轮 overlap 5s 首次 `30.64 s`。

权重搬运日志（最终配置，稳态每请求，`/data/ltx25/logs/partial.log`）：

| 阶段 | 动作 | 耗时 |
|---|---|---:|
| `GEMMA_IN` | 释放 10 个 DiT block（指针切回 CPU 备份）+ H2D Gemma 22.28 GiB | 约 468–489 ms |
| `CONN_IN` | 释放 Gemma 22.28 GiB（无 D2H）+ H2D connectors 5.91 GiB | 约 178 ms |
| `LOAD_DIT` | H2D 10 个 DiT block 7.20 GiB | 约 192 ms |
| 合计 | 0 次 D2H，H2D 约 35.4 GiB | 约 0.84 s |

主机内存：`VmHWM ≈ 46.5–46.8 GiB`（cgroup 上限 48 GiB）；GPU 峰值 allocated 约 52.39 GiB（文本阶段），DiT 阶段约 37.3 GiB + 缓存。

### 新优化补丁

- `ltxops/partial_offload.py`：部分 DiT offload + Gemma/connectors/10 blocks 永久 CPU pinned 备份；每请求无 D2H。
- `ltxops/seqlen_patch.py`：prompt token 数向上取整到 128 的倍数；示例 20 token → 128；日志确认 `CHOOSE orig=1024 new=128 tokens=20`。
- `ltxops/sitecustomize.py`：依次加载 `offload_patch`、`seqlen_patch`、`partial_offload`；`ENABLE_OVERLAP_SWAP` 与 `ENABLE_PARTIAL_OFFLOAD` 二选一。

### 一致性 / 画质记录

- 同配置重复请求：逐帧完全一致（PSNR `inf`）。
- 文本分桶 128 vs 固定 1024（同 seed）：
  - 5s：PSNR-Y 13.18 dB / SSIM 0.57；10s：PSNR-Y 13.97 dB / SSIM 0.69；两者均生成连贯的狐狸雪景视频，但构图/姿态不同（1024 站立/行走，128 坐姿面向镜头）。对比图：`/data/test/cmp_5s_1024_vs_128.jpg`。
- partial offload vs overlap_swap（同 1024 或同 128）：
  - 部分配置间有数值漂移（5s PSNR-Y 约 23.9 dB，10s 约 34.3 dB；128 的 10s 两次完全一致），同配置内逐帧一致。
- 公开横向参考：A100 80GB BF16 768×512×121f×8 steps 约 18.5 s；RTX PRO 6000 BF16 9.4–10.9 s、NVFP4 6.2–8.0 s（nunchaku-lite benchmark）。

### 产物（远端 `/data/test/`）

- `seq1024_5s_*.mp4`、`seq1024_10s_*.mp4`（overlap + 1024）
- `seq128_5s_*.mp4`、`seq128_10s_*.mp4`（overlap + 128）
- `partial1024_*`、`partial128_*`、`final_*`、`final_verify_5s_*`
- `cmp_5s_1024_vs_128.jpg`


---

## 文本分桶 128 / 256 / 512 / 1024 对比（2026-12-16）

条件：`partial_offload(10 blocks)` + `dynamic=False`，768×512，seed=1234，8 步；5s=121 帧，10s=241 帧。耗时来自 `/data/test/bucket_test_summary.tsv`（每次热身 warmup 后连续两次 warm1/warm2，取两次热态均值）。

> 注意：同一个服务进程内连续切换 128/256/512/1024 四个桶时，torch dynamo 在 1024 的 10s 处触发 `recompile_limit (8)` 并回退，导致脏测 29.82–29.86 s；已在新进程以固定 1024 单独补测，干净值为 27.94–27.97 s（`clean1024_10s_*`），下表使用干净值。5s 1024 在触发 warning 前已完成，仍为 13.72–13.75 s。

| 分桶 | 5s 热态（warm1/warm2） | 10s 热态（warm1/warm2） | 5s 相对 1024 | 10s 相对 1024 |
|---|---:|---:|---:|---:|
| 1024（原方案） | 13.724 / 13.754 → **13.74 s** | 27.942 / 27.974 → **27.96 s** | — | — |
| 512 | 13.170 / 13.177 → **13.17 s** | 27.858 / 27.878 → **27.87 s** | -0.57 s（-4.1%） | -0.09 s（-0.3%） |
| 256 | 12.916 / 12.848 → **12.88 s** | 27.403 / 27.422 → **27.41 s** | -0.86 s（-6.2%） | -0.55 s（-2.0%） |
| 128 | 12.766 / 12.706 → **12.74 s** | 27.309 / 27.275 → **27.29 s** | -1.00 s（-7.3%） | -0.67 s（-2.4%） |

同 seed 相对固定 1024 的偏移（ffmpeg 管道 PSNR/SSIM，视频流）：

| 分桶 | 5s PSNR-Y / SSIM All | 10s PSNR-Y / SSIM All | 画面观察 |
|---|---|---|---|
| 128 | 13.15 dB / 0.568 | 13.97 dB / 0.686 | 构图变化最大：狐狸坐姿面向镜头（1024 为站姿） |
| 256 | 15.37 dB / 0.637 | 12.87 dB / 0.671 | 仍站立但角度/姿态不同；PSNR/SSIM 非单调 |
| 512 | **18.66 dB / 0.706** | **22.07 dB / 0.806** | 最接近 1024，姿态/构图基本一致 |

对比图：`/data/test/cmp_buckets_5s.jpg`（仓库内见 `docs/images/cmp_buckets_5s.jpg`，README 1.3 节已嵌入）。
产物：`/data/test/bucket{128,256,512,1024}_5s_{warmup,warm1,warm2}.mp4`、`bucket{128,256,512,1024}_10s_*.mp4`、`clean1024_10s_*.mp4`。

结论：要极限速度选 **128**（5s -1.0 s / 10s -0.67 s，但画质/构图漂移最大）；要接近 1024 画质选 **512**（SSIM 0.71/0.81；5s -0.57 s，10s 因视频自注意力占比高只 -0.09 s）；**256 不推荐**（偏移接近 128，速度不如 128）。


---

## 稳定性 / 混合压力测试（2026-12-16，部分完成）

条件：最终服务配置（partial_offload 10 + 自动文本分桶 128、dynamic=False），直接请求 `/v1/videos/sync`，3 个短 prompt 轮换（A red fox... / A small wooden cabin... / Ocean waves...），seed 逐条变化（1001–1030）。

实际完成：**30 条串行混合请求**（奇数 5s=121帧，偶数 10s=241帧，共 15×5s + 15×10s）。

| 指标 | 5s | 10s |
|---|---:|---:|
| 成功/总数 | 15/15 HTTP 200 | 15/15 HTTP 200 |
| 首条（首次该形状） | 19 s | 31 s |
| 热态（不含首条） | 13–14 s（中位 14 s，n=14） | 28–29 s（中位 29 s；含首条 31 s 时 min/med/max=28/29/31） |

内存采样（`mem.tsv`）：

| 采样点 | RSS (GiB) | VmHWM (GiB) | cgroup (GiB) |
|---|---:|---:|---:|
| start | 17.35 | **47.08** | 26.02 |
| serial_5 | 18.17 | **47.08** | 26.92 |
| serial_10 | 18.70 | **47.08** | 27.47 |
| serial_15 | 18.18 | **47.08** | 26.94 |
| serial_20 | 18.71 | **47.08** | 27.54 |
| serial_25 | 18.18 | **47.08** | 27.01 |
| serial_30 | 18.71 | **47.08** | 27.54 |

观察：
- 30/30 HTTP 200；无 OOM / RuntimeError / Traceback；vLLM 进程存活。
- `VmHWM` 恒定 47.08 GiB，RSS/cgroup 呈周期性波动，无持续上涨趋势。
- 单卡单 worker 串行队列稳定；**并发 2 客户端（5s/10s）和并发 4 客户端（5s）阶段未执行**（压测中途为给 FastAPI 网关本地测试腾出 vLLM 队列而停止），不能作为并发稳定性结论。
- 原始文件：`docs/soak/results.tsv`、`docs/soak/mem.tsv`、`docs/soak/run.log`；完整测试脚本 `bench/soak_test.sh` 保留，可重跑补齐并发阶段。
