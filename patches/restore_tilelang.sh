#!/bin/bash
# 回滚 tl_templates/maca/reduce.h 的 wave-64 补丁
# 补丁内容: AllReduce 里 "offset >= 32 走 smem" -> "offset >= 64 走 smem"
# 原因: MACA wave = 64，offset=32 仍在同一 wave 内，可用 shuffle，
#       原阈值导致 64 线程归约多走 1 轮 smem + 2 次 __syncthreads
H=/opt/conda/lib/python3.12/site-packages/tilelang/src/tl_templates/maca/reduce.h
cp -f ${H}.orig $H && echo "已回滚 $H"
rm -rf /data/ltx25/cache/tilelang && echo "已清编译缓存"
# 重新应用: sed -i 's/if constexpr (offset >= 32) {/if constexpr (offset >= 64) {/' $H
