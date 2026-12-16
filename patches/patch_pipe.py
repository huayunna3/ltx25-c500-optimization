F = "/opt/conda/lib/python3.12/site-packages/vllm_omni/engine/stage_init_utils.py"
src = open(F, encoding="utf-8").read()
if "LTX_PIPELINE_CLASS" in src:
    print("[patch] already applied"); raise SystemExit(0)
old = """    _raw = _os.environ.get("LTX_EXTRAS_JSON")"""
new = """    _pc = _os.environ.get("LTX_PIPELINE_CLASS")
    if _pc:
        # model_index.json declares _class_name=LTX2Pipeline (the full pipeline,
        # needs transformer_full/). This override forces the distilled one-stage
        # pipeline, which uses transformer/.
        _d["custom_pipeline_args"] = {"pipeline_class": _pc}
    _raw = _os.environ.get("LTX_EXTRAS_JSON")"""
assert old in src, "anchor missing"
open(F, "w", encoding="utf-8").write(src.replace(old, new, 1))
print("[patch] applied")
