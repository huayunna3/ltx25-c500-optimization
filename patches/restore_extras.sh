#!/bin/bash
# 回滚 vllm-omni 的本地补丁（stage_init_utils.py）
F=/opt/conda/lib/python3.12/site-packages/vllm_omni/engine/stage_init_utils.py
for b in "$F.orig_od" "$F.orig_extras"; do
  if [ -f "$b" ]; then cp -f "$b" "$F" && echo "restored from $b"; exit 0; fi
done
echo "no backup found"
