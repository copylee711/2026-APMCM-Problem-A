#!/usr/bin/env bash
# 第1问严格口径：编码器随机初始化（不用 ImageNet 预训练权重），其余与主实验相同（scene 归一化、40 轮、种子 0）
set -u
cd "$(dirname "$0")/.."
for t in cv 0 1; do
  n=noimg_t$t
  [ -f outputs/p1_unet/$n/summary.csv ] && continue
  uv run python -m flood.train_unet --train $t --weights none --sar-norm scene --name $n > outputs/p1_unet/log_$n.txt 2>&1
done
