"""在 vllm_omni 初始化完成后加载 ltxops 补丁（不改 site-packages）。"""
import builtins
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_LOG = os.path.join(_HERE, "..", "logs", "phase.log")
_INT8_FLAG = os.path.join(_HERE, "ENABLE_INT8_CONVROT_DIT")
_orig_import = builtins.__import__
_state = {"done": False, "int8": False, "loader": False}


def _log_fail(name):
    try:
        import traceback
        with open(_LOG, "a") as f:
            f.write(f"APPLY_FAIL[{name}] " + traceback.format_exc().replace("\n", " | ") + "\n")
    except Exception:
        pass


def _apply_all():
    for name in ("offload_patch", "seqlen_patch", "partial_offload", "diffvae_na_patch"):
        try:
            mod = __import__(name)
            mod._apply()
        except Exception:
            _log_fail(name)


def _apply_int8_early():
    if _state["int8"]:
        return
    if not os.path.exists(_INT8_FLAG):
        return
    f = sys.modules.get("vllm_omni.quantization.factory")
    if f is None or not hasattr(f, "register_quantization_override"):
        return
    _state["int8"] = True
    try:
        mod = __import__("int8_convrot_patch")
        mod._apply()
    except Exception:
        _log_fail("int8_convrot_patch")


def _patch_loader_early():
    if _state["loader"]:
        return
    if not os.path.exists(_INT8_FLAG):
        return
    dl = sys.modules.get("vllm_omni.diffusion.model_loader.diffusers_loader")
    if dl is None or not hasattr(dl, "DiffusersPipelineLoader"):
        return
    _state["loader"] = True
    try:
        mod = sys.modules.get("int8_convrot_patch") or __import__("int8_convrot_patch")
        mod._patch_loader_if_needed()
    except Exception:
        _log_fail("int8_convrot_loader")


def _hook(name, globals=None, locals=None, fromlist=(), level=0):
    mod = _orig_import(name, globals, locals, fromlist, level)
    if os.path.exists(_INT8_FLAG):
        if not _state["int8"]:
            _apply_int8_early()
        if not _state["loader"]:
            _patch_loader_early()
    if not _state["done"]:
        rt = sys.modules.get("vllm_omni.diffusion.models.ltx2.ltx2_runtime")
        if rt is not None and hasattr(rt, "LTXRuntime"):
            _state["done"] = True
            _apply_all()
            _apply_int8_early()
            _patch_loader_early()
    return mod


builtins.__import__ = _hook
