# LTX-2.5 on MetaX C500 / vLLM-Omni 0.28 — 可迁移部署配方

状态：**已跑通端到端 T2V**（2026-12-16）。

> 口径说明：第 1–9.4 节为早期 1s（25 帧）阶段记录；**最终优化方案与 5s/10s 口径结果见第 10 节**，那里也是当前推荐部署配置。

| 指标 | 值 |
|---|---|
| 冷启动首请求 | 60.8 s（含 torch.compile 首次编译 + 文本编码器换入）|
| 热态单条 | **7.78 s**（25 帧 768×512 @24fps + 1.01 s 音频）|
| 显存峰值 | 41.2 / 63.6 GiB |
| 温度 / 功耗 | 42 ℃ / 54 W（idle）|
| 产物 | H.264 MP4 644 KB（cold）/ 981 KB（warm）|

---

## 1. 环境（全部预装，不需要 docker）

```
/opt/conda        Python 3.12.11
torch 2.10.0+metax3.8.2.2   triton 3.6.0+metax
tilelang 0.1.12+maca
vllm 0.28.0  vllm-metax 0.28.0
vllm-omni 0.28.0  vllm_omni_metax 0.28.0
transformers 5.14.1  diffusers 0.40.0
MACA 3.8.2.6  Driver 3.9.35
```

必需环境变量（SSH 非交互会话不继承，每条命令都要带）：

```bash
export MACA_PATH=/opt/maca MACA_HOME=/opt/maca
export PATH=/opt/maca/mxgpu_llvm/bin:/opt/maca/bin:/opt/conda/bin:$PATH
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/lib64:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib:/opt/maca/mxshmem/lib:$LD_LIBRARY_PATH
export CUDA_PATH=/opt/maca/tools/cu-bridge
```

## 2. 权重

`Lightricks/LTX-2.5-Diffusers`（diffusers 目录结构），66.2 GiB，11 个组件：
`transformer/`(36.2G, 2.5 distilled 22B) `text_encoder/`(22.8G Gemma4) `connectors/`(6.0G)
`vae/`(1.4G conv) `audio_vae/` `vocoder/` `scheduler/` `tokenizer/` `processor/`
`duration_head/` `latent_upsampler/`

**缺 `diffusion_decoder/` 与 `prompt_enhancer/`** —— 必须用 ConvVAE 路径，否则 DiffVAE 要
`shi-labs/natten` Hub kernel（huggingface.co 不可达）。

## 3. 三处必需改动（缺一不可）

### 3.1 根级 `config.json`（模型目录只加这一个文件，不碰权重）

diffusers 包只有 `model_index.json`，但 vLLM 的 engine 引导链路硬性要求 `config.json`：

```bash
cat > $MODEL/config.json <<'JSON'
{"model_type": "clip",
 "architectures": ["LTX2DistilledOneStagePipeline"],
 "_note": "Synthetic. Only model_type/architectures are consumed by the engine bootstrap."}
JSON
```

`model_type` 必须能被 transformers 解析（`clip`/`t5`/`gemma3`/`llava` 实测均可）。
vllm-omni 自带的 `_patch_empty_hf_config` 依赖 `_ARCH_TO_MODEL_TYPE` 表，**表里没有 LTX**，所以必须手写。

### 3.2 `stage_init_utils.py` 环境变量补丁

`build_engine_args_dict()` 的返回值会被按 `OmniEngineArgs` 字段过滤，
导致 **纯扩散模型专属的 `OmniDiffusionConfig` 字段全部丢失**：`extras`、`enable_cpu_offload`、
`custom_pipeline_args`。deploy yaml 的 `engine_extras` 也救不了（同一个过滤器）。

补丁（`/data/ltx25/patch_od.py`，已应用，回滚 `/data/ltx25/restore_extras.sh`）：

```python
_d = build_legacy_engine_args_dict(...)
import json as _json, os as _os
_raw = _os.environ.get("LTX_OD_KWARGS_JSON")
if _raw:
    from dataclasses import fields as _fields
    from vllm_omni.diffusion.data import OmniDiffusionConfig as _ODC
    _valid = {f.name for f in _fields(_ODC)}
    for _k, _v in _json.loads(_raw).items():
        if _k not in _valid:
            raise ValueError(f"LTX_OD_KWARGS_JSON: {_k!r} is not an OmniDiffusionConfig field")
        _d[_k] = _v
return _d
```

严格 no-op：不设环境变量时行为不变。

### 3.3 环境变量

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1     # huggingface.co 不可达，避免 5 次重试
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TILELANG_CACHE_DIR=/data/ltx25/cache/tilelang
export LTX_OD_KWARGS_JSON='{
  "extras": {"ltx2_use_conv_vae": true},
  "enable_cpu_offload": true,
  "custom_pipeline_args": {"pipeline_class": "vllm_omni.diffusion.models.ltx2.pipeline_ltx2.LTX2DistilledOneStagePipeline"}
}'
```

三项各自解决一个问题：

- `extras.ltx2_use_conv_vae=true` → 走 `vae/` 的卷积 VAE，跳过 natten DiffVAE
- `enable_cpu_offload=true` → `_place_aux_components()` 提前返回，辅助组件留在 CPU；
  否则编码器组 30.3 GiB + DiT 35.4 GiB = 65.7 > 63.6 GiB 直接 OOM
- `custom_pipeline_args.pipeline_class` → 覆盖 `model_index.json` 里的 `_Class_name=LTX2Pipeline`
  （完整版，要 `transformer_full/`），改用 distilled one-stage（用 `transformer/`）

## 4. deploy yaml（`/data/ltx25/ltx25.yaml`）

```yaml
async_chunk: false
trust_remote_code: true
distributed_executor_backend: mp
stages:
  - stage_id: 0
    devices: "0"
    execution_type: diffusion
    model_arch: LTX2DistilledOneStagePipeline
    max_num_seqs: 1
    tensor_parallel_size: 1
    enforce_eager: true
    vae_use_tiling: true
    enable_cpu_offload: true
    engine_extras:
      extras:
        ltx2_use_conv_vae: true
    default_sampling_params:
      seed: 42
```

注意：**不要写顶层 `pipeline:`**。那个字段查的是多阶段图注册表 `OMNI_PIPELINES`，
里面没有 LTX，会 `KeyError`。纯扩散模型靠 stage 的 `model_arch` 选类
（`runtime` 走 `diffusion/registry.py`）。

## 5. 启动

```bash
cd /data/ltx25
nohup /opt/conda/bin/vllm serve /data/ltx25/models/LTX-2.5-Diffusers \
  --omni --deploy-config /data/ltx25/ltx25.yaml \
  --host 127.0.0.1 --port 8098 > logs/serve.log 2>&1 &
```

用 `vllm serve --omni`，**不是 `vllm-omni serve`**（后者不认 `--deploy-config`）。
模型加载 ~70 s，Orchestrator 初始化后总耗时 291 s 才 ready（内含 dummy run）。

## 6. 请求

`/v1/videos/sync` 是 **form-data**，不是 JSON（handler 全是 `Form(...)`）。

```bash
curl -X POST http://127.0.0.1:8098/v1/videos/sync \
  -F 'prompt=A cinematic close-up of a red fox walking through fresh snow at sunrise' \
  -F 'size=768x512' \
  -F 'num_frames=25' \
  -o out.mp4
```

约束：**`num_frames` 必须是 `8k+1`**（8 倍时间压缩 + 首帧）。直接给 `seconds=2`
会算出 48 帧然后 500 报错。

## 7. 怎么确认它真的在跑分时换入

启动日志必须出现这一行：

```
Model-level offloading enabled: transformer <-> text_encoder, connectors (mutual exclusion); resident on GPU: vocoder
```

以及：

```
Regional compilation applied to 48 module(s) for repeated blocks ['LTX2VideoTransformerBlock'].
```

## 8. 已知风险

- `vllm_omni_metax` 按 MACA 3.9.0 / torch +metax3.9.0.8 编译，运行时 3.8.2；
  兼容检查过（>=3.7.0）但会 `WARNING: Release maca version incompatibility`
- `torch.compile` regional 是 lazy 的，编译错误只在首请求暴露（实测未出错）
- NVML 缺失，显存统计走 profiling fallback（`gpu_memory_utils.py:88`）


## 9. 2026-12-16 性能优化（热态 7.78 s → 6.17 s，冷态 105 s → 18 s）

### 9.1 两个生效项

**① `diffusion_compile_dynamic: false`（纯配置，必做）**

`OmniDiffusionConfig.diffusion_compile_dynamic` 默认 `True`；regional torch.compile
在 `dynamic=True` 时会触发 dynamo guard 重编译（日志：`torch._dynamo hit config.recompile_limit (8)`），
热态反而更慢。`dynamic=False` 编译 16 s（对比 60 s+）、热态更快：

```bash
export LTX_OD_KWARGS_JSON='{
  "extras": {"ltx2_use_conv_vae": true},
  "enable_cpu_offload": true,
  "diffusion_compile_dynamic": false,
  "custom_pipeline_args": {"pipeline_class": "vllm_omni.diffusion.models.ltx2.pipeline_ltx2.LTX2DistilledOneStagePipeline"}
}'
```

**② 可选：offload 双流交错补丁 `ltxops/offload_patch.py`**

启动时把 `PYTHONPATH` 指向 `/data/ltx25/ltxops`（内有 `sitecustomize.py`）。
`ltxops/ENABLE_OVERLAP_SWAP` 文件存在即启用，删除即停用。
把 `SequentialOffloadHook.pre_forward` 的 D2H（换出目标模型）与 H2D（换入当前模型）
按字节分 8 轮在两条 copy stream 上交错：PCIe 两个方向并发，pinned 目标直接分配
（省掉 `to(cpu)` + `pin_memory()` 的二次拷贝）。不改变数值语义。
`ltxops/ENABLE_TIMERS` 存在时启用只读阶段计时（写 `logs/phase.log`），生产请删掉。

### 9.2 最终启动命令（可直接迁移）

```bash
export MACA_PATH=/opt/maca MACA_HOME=/opt/maca
export PATH=/opt/maca/mxgpu_llvm/bin:/opt/maca/bin:/opt/conda/bin:$PATH
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/lib64:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib:/opt/maca/mxshmem/lib:$LD_LIBRARY_PATH
export CUDA_PATH=/opt/maca/tools/cu-bridge
export TILELANG_CACHE_DIR=/data/ltx25/cache/tilelang
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/ltx25/ltxops
export LTX_OD_KWARGS_JSON='{
  "extras": {"ltx2_use_conv_vae": true},
  "enable_cpu_offload": true,
  "diffusion_compile_dynamic": false,
  "custom_pipeline_args": {"pipeline_class": "vllm_omni.diffusion.models.ltx2.pipeline_ltx2.LTX2DistilledOneStagePipeline"}
}'
cd /data/ltx25
nohup /opt/conda/bin/vllm serve /data/ltx25/models/LTX-2.5-Diffusers \
  --omni --deploy-config /data/ltx25/ltx25.yaml \
  --host 127.0.0.1 --port 8098 > logs/serve.log 2>&1 &
```

注意：必须把 `diffusion_compile_dynamic` 写进 `LTX_OD_KWARGS_JSON`（`patch_od.py`
会按 `OmniDiffusionConfig` 字段校验后透传）；`ENABLE_OVERLAP_SWAP` 对应
`ltxops/offload_patch.py`，`PYTHONPATH` 指向 `ltxops` 目录才会在 worker 里加载
（worker 进程不继承 `LTX_PHASE_LOG` 之类的自定义环境变量，所以开关做成文件）。

### 9.3 实测数字

| 配置 | 冷态首请求 | 热态（`diffusion_engine_exec_time_s`）|
|---|---|---|
| 基线（dynamic=True，默认 offload）| 105.4 s | 7.72–7.78 s |
| + `diffusion_compile_dynamic=false` | 19.5 s | 7.23–7.35 s |
| + `ENABLE_OVERLAP_SWAP` | **18.2 s** | **6.18–6.30 s**（最终验证 6.17 s）|

### 9.4 热态 8 s 的构成（基线，插桩实测，请求 4）

| 组件 | ms | 占比 |
|---|---|---|
| DiT 计算 8 步（约 486 ms/步）| 3887 | 47.8% |
| 权重换入换出（6 次搬运合计 129 GiB）| 2804 | 34.5% |
| VAE 解码（视频 + 音频）| 437 | 5.4% |
| 文本编码器 + 连接器计算 | ~470 | 5.8% |
| 其他（帧间同步/开销）| ~500 | 6.2% |

`diffusion_compile_dynamic=false` 后 DiT 单步 486 → ~330 ms；
双流交错后 2 次大搬运 1243+1478 → 936+1010 ms。
文本编码器每请求固定跑 `max_sequence_length=1024`（`ltx2_conditioning.py`
`_get_gemma_prompt_embeds`，padding="max_length"），eager ~417 ms（24.5 TFLOP，
59 TFLOPS，峰值的 29%），是最明显的剩余优化点（可考虑对 text_encoder 单独
torch.compile，未做）。


---

## 10. 最终优化方案与 5s/10s 口径结果（2026-12-16 更新）

> 第 9 节是 1s（25 帧）口径的中间结果。1s 时 DiT 计算只有约 3.3 s，权重搬运、文本编码、VAE 解码等固定开销占比被放大；实际视频生成应按 5s（121 帧）/ 10s（241 帧）评估。

### 10.1 最终生效项

1. `diffusion_compile_dynamic: false`（`LTX_OD_KWARGS_JSON` 透传，必做）
2. `ltxops/partial_offload.py`（**替代**第 9 节的 `overlap_swap` 整模块交错）：
   - `ENABLE_PARTIAL_OFFLOAD` + `PARTIAL_BLOCKS=10`
   - Gemma / connectors / 前 10 个 DiT block 在 CPU 永久 pinned 备份（约 35.39 GiB）
   - DiT 其余 38 个 block 与 VAE/audio_vae/vocoder 常驻 GPU
   - 每请求稳态 0 次 D2H、仅 3 次 H2D（Gemma 22.28 GiB ≈468 ms、connectors 5.91 GiB ≈178 ms、10 个 DiT block 7.20 GiB ≈192 ms），总搬运约 0.84 s
   - 日志：`logs/partial.log`（`GEMMA_IN` / `CONN_IN` / `LOAD_DIT` / `DI T_IN`）；主机 `VmHWM` 约 46.5 GiB（上限 48 GiB）
3. `ltxops/seqlen_patch.py`（文本序列按实际 token 数分桶到 128 的倍数）：
   - `ENABLE_SEQLEN_BUCKET`，示例 fox prompt 20 token → `new=128`
   - 不仅缩短 Gemma/connectors，也把 DiT 48 block × 8 步 cross-attention 的 text KV 从 1024 降到 128
   - 日志：`logs/seqlen.log`（`CHOOSE orig=1024 new=128 tokens=20`）
4. 旧的 `ltxops/ENABLE_OVERLAP_SWAP` 保留作对照，与 `partial_offload` 二选一；最终服务不启用。

### 10.2 最终启动开关

```bash
cd /data/ltx25/ltxops
rm -f ENABLE_OVERLAP_SWAP ENABLE_TIMERS
touch ENABLE_PARTIAL_OFFLOAD ENABLE_SEQLEN_BUCKET
printf '10\n' > PARTIAL_BLOCKS
```

启动环境变量与第 9.2 节相同，必须带 `"diffusion_compile_dynamic": false` 且 `PYTHONPATH=/data/ltx25/ltxops`。启动命令不变：

```bash
cd /data/ltx25
nohup /opt/conda/bin/vllm serve /data/ltx25/models/LTX-2.5-Diffusers \
  --omni --deploy-config /data/ltx25/ltx25.yaml \
  --host 127.0.0.1 --port 8098 > logs/serve.log 2>&1 &
```

### 10.3 5s / 10s 实测（768×512，24fps，seed=1234，8 步，热态 `diffusion_engine_exec_time_s`）

| 配置 | 5s（121 帧） | 10s（241 帧） |
|---|---:|---:|
| 原始默认（`dynamic=True` + 默认整模块 offload + 固定 1024） | 16.08 s | 30.51 s |
| `dynamic=False` + `overlap_swap` + 固定 1024 | 15.38–15.44 s | 29.87 s |
| `overlap_swap` + 文本分桶 128 | 14.41–14.44 s | 28.58 s |
| 固定 1024 + `partial_offload`（10 blocks） | 13.75–13.86 s | 28.62 s |
| **最终：`partial_offload`（10 blocks）+ 文本分桶 128** | **12.66–12.72 s** | **27.28 s** |

最终配置冷态：5s 约 18.4–18.6 s（wall 约 20 s），10s 约 29.94 s（wall 约 32 s）。
详细数据、画质/一致性注意（128 分桶同 seed 构图漂移、partial offload 数值漂移）见 `RESULTS.md` 末尾。

### 10.4 与公开 A100 结果对比

同 768×512、121 帧、8 步 distilled：公开 nunchaku-lite benchmark 中 A100 80GB BF16 约 **18.5 s/clip**（峰值显存 76.8 GB，全常驻）；RTX PRO 6000 BF16 约 9.4–10.9 s、NVFP4 约 6.2–8.0 s。C500 最终 5s ≈ 12.7 s，原始默认 16.1 s，均不慢于该 A100 BF16 数字（不同软件栈/文本长度/解码实现，仅作量级参考）。C500 BF16 实测峰值约 200.2 TFLOPS（A100 80GB 理论 312 TFLOPS），64 GB 显存还比 A100 80GB 少，需要部分 offload；当前 5s 已接近 C500 BF16 roofline（8 步线性 GEMM 理论下限约 10 s）。
