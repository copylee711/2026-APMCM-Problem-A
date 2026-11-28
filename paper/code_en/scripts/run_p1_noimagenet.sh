#!/usr/bin/env bash
# Problem 1 strict regime: randomly initialized encoder (no ImageNet pretraining), other settings identical to main run (scene norm, 40 epochs, seed 0)
set -u
cd "$(dirname "$0")/.."
for t in cv 0 1; do
  n=noimg_t$t
  [ -f outputs/p1_unet/$n/summary.csv ] && continue
  uv run python -m flood.train_unet --train $t --weights none --sar-norm scene --name $n > outputs/p1_unet/log_$n.txt 2>&1
done
