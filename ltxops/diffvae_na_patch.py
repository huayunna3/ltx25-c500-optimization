"""LTX-2.5 DiffVAE 邻域注意力后端：用官方 Triton na3d 取代 NATTEN ( shi-labs/natten )。

开关文件 /data/ltx25/ltxops/ENABLE_DIFFVAE_NA 存在时生效。
- 不修改 site-packages。
- 仅替换 vllm_omni ltx2_components._create_ltx25_natten_processor，返回自定义 processor。
- 需要 diffusers 的 LTX2VideoDiffusionDecoderModel 与同目录的 na3d_triton.py。
"""
import os

_DIR = os.path.dirname(os.path.abspath(__file__))
FLAG = os.path.join(_DIR, "ENABLE_DIFFVAE_NA")
LOG = os.path.join(_DIR, "..", "logs", "diffvae_na.log")
_applied = False
_started = False


def _log(msg):
    try:
        with open(LOG, "a") as f:
            f.write(msg + "\n")
    except Exception:
        pass


def _apply():
    global _applied, _started
    if _applied or _started:
        return
    if not os.path.exists(FLAG):
        _applied = True
        return
    _started = True
    try:
        import torch
        from diffusers.models.autoencoders.ltx2_diffusion_decoder import (
            LTX2VideoVaeNeighborhoodNattenProcessor,
        )
        import na3d_triton

        class TritonNAProcessor(LTX2VideoVaeNeighborhoodNattenProcessor):
            """Drop-in replacement using Triton na3d on (B,T,H,W,NH,HD) tensors."""

            def __init__(self, backend=None):
                self.backend = None

            def __call__(self, attn, hidden_states, block_mask=None):
                batch_size, num_frames, height, width, channels = hidden_states.shape
                query, key, value = attn.project_qkv(hidden_states)
                out = na3d_triton.na3d(
                    query, key, value,
                    kernel_size=attn.kernel_size,
                    is_causal=None,
                    scale=1.0,
                )
                out = out.reshape(batch_size, num_frames, height, width, channels)
                return attn.to_out[0](out)

        import vllm_omni.diffusion.models.ltx2.ltx2_components as comp

        orig = getattr(comp, "_create_ltx25_natten_processor", None)

        def _create():
            return TritonNAProcessor()

        comp._create_ltx25_natten_processor = _create
        _applied = True
        _log(f"APPLIED pid={os.getpid()} orig={getattr(orig, '__name__', orig)}")
    except Exception as ex:
        try:
            import traceback
            _log("FAIL " + traceback.format_exc().replace("\n", " | "))
        except Exception:
            pass
        _started = False
        raise


if __name__ == "__main__":
    print("diffvae_na_patch syntax ok")
