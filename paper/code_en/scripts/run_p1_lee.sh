#!/usr/bin/env bash
# Problem 1 supplement: SAR Lee speckle filter ablation (Attachment 1 only). Within-region 5-fold CV + both cross-region directions
set -e
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
run() { name=$1; tr=$2; shift 2
  [ -f outputs/p1_unet/$name/summary.csv ] && return
  uv run python -m flood.train_unet --train $tr --name $name "$@" > outputs/p1_unet/log_$name.txt 2>&1
  grep -E "^ *$name " outputs/p1_unet/log_$name.txt | head -3; }
run lee_cv cv --feats lee
run lee_t0 0 --feats lee
run lee_t1 1 --feats lee
run tex_cv cv --feats tex
run lee_tex_cv cv --feats lee,tex
