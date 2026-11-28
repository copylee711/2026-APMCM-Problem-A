#!/usr/bin/env bash
# 第1问：边界辅助头（GPT 建议 2），严格口径（随机初始化），与 noimg_t* 对照；边界半宽 1 像元、权重 0.5
set -u
cd "$(dirname "$0")/.."
for t in cv 0 1; do
  n=noimg_bnd_t$t
  [ -f outputs/p1_unet/$n/summary.csv ] && continue
  uv run python -m flood.train_unet --train $t --weights none --sar-norm scene --boundary 0.5 --boundary-r 1 --name $n \
    > outputs/p1_unet/log_$n.txt 2>&1
done
