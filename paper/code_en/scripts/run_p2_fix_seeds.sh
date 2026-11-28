#!/usr/bin/env bash
# Problem 2 verification: C45 (external events + other lake, validated on Hefei) with masked texture / clipped aug across 3 seeds; 2 extra seeds on legacy version for comparison
set -e
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
run() { name=$1; tr=$2; shift 2
  [ -f outputs/p2/$name/summary.csv ] && return
  uv run python -m flood.train_unet --out p2 --train $tr --name $name --epochs 20 "$@" > outputs/p2/log_$name.txt 2>&1
  tail -3 outputs/p2/log_$name.txt; }
for s in 0 1 2; do
  run F4_fix_t0_s$s ext0 --feats tex --val ext --seed $s --tex-mask
  run F5_fix_t1_s$s ext1 --feats tex --val ext --seed $s --tex-mask
done
for s in 1 2; do
  run C4_ext_tex_t0_valext_s$s ext0 --feats tex --val ext --seed $s --legacy
  run C5_ext_tex_t1_valext_s$s ext1 --feats tex --val ext --seed $s --legacy
done
