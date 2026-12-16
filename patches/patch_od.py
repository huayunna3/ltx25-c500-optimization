import shutil, os
F = "/opt/conda/lib/python3.12/site-packages/vllm_omni/engine/stage_init_utils.py"
BAK = F + ".orig_od"
shutil.copy2(F + (".orig_extras" if os.path.exists(F + ".orig_extras") else ""), BAK)
src = open(BAK, encoding="utf-8").read()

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
    # --- local patch: env-gated passthrough of OmniDiffusionConfig fields ---
    # The arg dict is filtered against OmniEngineArgs fields, so pure-diffusion
    # knobs (extras / enable_cpu_offload / custom_pipeline_args / model_class_name)
    # silently vanish before the worker builds OmniDiffusionConfig. Deploy-YAML
    # `engine_extras` cannot carry them for the same reason. This block is a
    # strict no-op unless LTX_OD_KWARGS_JSON is set.
    import json as _json
    import os as _os

    _raw = _os.environ.get("LTX_OD_KWARGS_JSON")
    if _raw:
        from dataclasses import fields as _fields

        from vllm_omni.diffusion.data import OmniDiffusionConfig as _ODC

        _valid = {f.name for f in _fields(_ODC)}
        for _k, _v in _json.loads(_raw).items():
            if _k not in _valid:
                raise ValueError(f"LTX_OD_KWARGS_JSON: {_k!r} is not an OmniDiffusionConfig field")
            _d[_k] = _v
    return _d"""

assert old in src, "anchor missing"
open(F, "w", encoding="utf-8").write(src.replace(old, new, 1))
print("[patch] applied (generic LTX_OD_KWARGS_JSON)")
