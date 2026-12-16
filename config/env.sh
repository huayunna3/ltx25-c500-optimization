# MetaX + LTX-2.5 工作环境
export MACA_PATH=/opt/maca
export MACA_HOME=/opt/maca
export PATH=/opt/maca/mxgpu_llvm/bin:/opt/maca/bin:/opt/conda/bin:$PATH
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/lib64:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib:/opt/maca/mxshmem/lib:$LD_LIBRARY_PATH
export CUDA_PATH=/opt/maca/tools/cu-bridge
# HuggingFace 走镜像
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/data/ltx25/hf
export TILELANG_CACHE_DIR=/data/ltx25/cache/tilelang
export TRITON_CACHE_DIR=/data/ltx25/cache/triton
mkdir -p "$HF_HOME" "$TILELANG_CACHE_DIR" "$TRITON_CACHE_DIR"
