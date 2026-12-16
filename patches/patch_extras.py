import shutil, sys
F = "/opt/conda/lib/python3.12/site-packages/vllm_omni/engine/stage_init_utils.py"
BAK = F + ".orig_extras"

src = open(F, encoding="utf-8").read()
if "LTX_EXTRAS_JSON" in src:
    print("[patch] already applied")
    sys.exit(0)
if not __import__("os").path.exists(BAK):
    shutil.copy2(F, BAK)
    print(f"[patch] backup -> {BAK}")

old = """    return build_legacy_engine_args_dict(
        stage_config,
        model,
        stage_connector_spec=stage_connector_spec,
        cli_tokenizer=cli_tokenizer,
    )"""
new = """    _d = build_legacy_engine_args_dict(
        stage_config,
        model,
        stage_connector_spec=stage_connector_spec,
        cli_tokenizer=cli_tokenizer,
    )
    # --- local patch: env-gated passthrough of OmniDiffusionConfig.extras ---
    # The arg-dict filter drops keys that are not OmniEngineArgs fields, so
    # `extras` (an OmniDiffusionConfig field, used by LTX to select ConvVAE vs
    # DiffVAE) never reaches the worker. No-op unless LTX_EXTRAS_JSON is set.
    import json as _json
    import os as _os

    _raw = _os.environ.get("LTX_EXTRAS_JSON")
    if _raw:
        _extra = _json.loads(_raw)
        _merged = dict(_d.get("extras") or {})
        _merged.update(_extra)
        _d["extras"] = _merged
    return _d"""

if old not in src:
    print("[patch] FAIL: anchor not found")
    sys.exit(1)
open(F, "w", encoding="utf-8").write(src.replace(old, new, 1))
print("[patch] applied")
