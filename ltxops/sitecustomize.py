"""在 vllm_omni 初始化完成后加载 ltxops 补丁（不改 site-packages）。"""
import builtins
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_LOG = os.path.join(_HERE, "..", "logs", "phase.log")
_orig_import = builtins.__import__
_state = {"done": False}


def _apply_all():
    for name in ("offload_patch", "seqlen_patch", "partial_offload", "diffvae_na_patch"):
        try:
            mod = __import__(name)
            mod._apply()
        except Exception:
            try:
                import traceback
                with open(_LOG, "a") as f:
                    f.write(f"APPLY_FAIL[{name}] " + traceback.format_exc().replace("\n", " | ") + "\n")
            except Exception:
                pass


def _hook(name, globals=None, locals=None, fromlist=(), level=0):
    mod = _orig_import(name, globals, locals, fromlist, level)
    if not _state["done"]:
        rt = sys.modules.get("vllm_omni.diffusion.models.ltx2.ltx2_runtime")
        if rt is not None and hasattr(rt, "LTXRuntime"):
            _state["done"] = True
            _apply_all()
    return mod


builtins.__import__ = _hook
