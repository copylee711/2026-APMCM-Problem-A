#!/usr/bin/env bash
# 跨湖基线补种子：第1问主模型（随机初始化）与第2问 B0（ImageNet 初始化，C45 的同协议基线）各补种子 1、2
set -u
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
for s in 1 2; do
  for t in 0 1; do
    n=noimg_t${t}_s$s
    [ -f outputs/p1_unet/$n/summary.csv ] || \
      uv run python -m flood.train_unet --train $t --weights none --sar-norm scene --seed $s --name $n > outputs/p1_unet/log_$n.txt 2>&1
    n=B0_base_t${t}_s$s
    [ -f outputs/p2/$n/summary.csv ] || \
      uv run python -m flood.train_unet --out p2 --train $t --seed $s --name $n > outputs/p2/log_$n.txt 2>&1
  done
done
echo all done
