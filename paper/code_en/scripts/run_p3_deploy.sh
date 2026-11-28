#!/usr/bin/env bash
# Problem 3 deployment model: trained on external events + both lakes, validated on Hefei, 3-seed ensemble (same config as C45, legacy texture)
set -u
cd "$(dirname "$0")/.."
for s in 0 1 2; do
  n=D_extall_tex_s$s
  [ -f outputs/p3/models/$n/model.pt ] && continue
  uv run python -m flood.train_unet --train extall --feats tex --val ext --seed $s --epochs 20 --out p3/models --name $n \
    > outputs/p3/models/log_$n.txt 2>&1
done
