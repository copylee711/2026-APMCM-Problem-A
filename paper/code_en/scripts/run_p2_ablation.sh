#!/usr/bin/env bash
# Problem 2 cross-region ablation: run both directions per config (Poyang -> Dongting, Dongting -> Poyang)
set -e
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
run() { name=$1; shift; for tr in 0 1; do
  [ -f outputs/p2/${name}_t$tr/summary.csv ] && continue
  uv run python -m flood.train_unet --out p2 --train $tr --name ${name}_t$tr "$@" > outputs/p2/log_${name}_t$tr.txt 2>&1
  tail -3 outputs/p2/log_${name}_t$tr.txt | head -2; done; }
run B0_base
run B1_dem --feats dem
run B2_tex --feats tex
run B3_dem_tex --feats dem,tex
run B4_dem_tex_aug2 --feats dem,tex --aug-gain 2.0
run B5_dem_tex_aug2_area --feats dem,tex --aug-gain 2.0 --area-w 0.5
