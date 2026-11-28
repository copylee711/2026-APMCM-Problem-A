#!/usr/bin/env bash
# Problem 1: auxiliary boundary head, strict regime (random init), compared with noimg_t*; half-width 1 px, weight 0.5
set -u
cd "$(dirname "$0")/.."
for t in cv 0 1; do
  n=noimg_bnd_t$t
  [ -f outputs/p1_unet/$n/summary.csv ] && continue
  uv run python -m flood.train_unet --train $t --weights none --sar-norm scene --boundary 0.5 --boundary-r 1 --name $n \
    > outputs/p1_unet/log_$n.txt 2>&1
done
# Additional seeds (within-region 5-fold CV): 2 each for boundary head and baseline
for s in 1 2; do
  for b in bnd plain; do
    n=noimg_${b}_tcv_s$s
    [ -f outputs/p1_unet/$n/summary.csv ] && continue
    extra=""; [ $b = bnd ] && extra="--boundary 0.5 --boundary-r 1"
    uv run python -m flood.train_unet --train cv --weights none --sar-norm scene --seed $s $extra --name $n \
      > outputs/p1_unet/log_$n.txt 2>&1
  done
done
