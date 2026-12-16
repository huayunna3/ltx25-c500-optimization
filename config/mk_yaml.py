from vllm_omni.config.stage_config import StageExecutionType as E
print("[enum]", [(m.name, m.value) for m in E])
val = E.DIFFUSION.value if hasattr(E, "DIFFUSION") else "diffusion"
y = f"""# LTX-2.5 distilled one-stage T2V — MetaX C500 (1x 64 GiB)
#
# pipeline: is deliberately OMITTED. That field selects a multi-stage graph from
# OMNI_PIPELINES, which has no LTX entry -> KeyError. A pure diffusion model is
# selected by the stage's model_arch instead.
#
# model_arch: LTX2DistilledOneStagePipeline -> registry.py -> uses transformer/
#   (the 22B distilled DiT we have), not transformer_full/.
# enable_cpu_offload: true -> _place_aux_components() keeps text_encoder /
#   connectors / vae / vocoder on CPU, moved in on demand. Otherwise the encoder
#   group (30.3 GiB) + DiT (35.4 GiB) = 65.7 GiB > 63.6 GiB HBM -> OOM.
# extras.ltx2_use_conv_vae: true -> skip shi-labs/natten DiffVAE (needs HF Hub,
#   unreachable) and use the conv AutoencoderKLLTX2Video in vae/.
async_chunk: false
trust_remote_code: true
distributed_executor_backend: mp

stages:
  - stage_id: 0
    devices: "0"
    execution_type: {val}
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
"""
open("/data/ltx25/ltx25.yaml", "w", encoding="utf-8").write(y)
print("[yaml] written")
