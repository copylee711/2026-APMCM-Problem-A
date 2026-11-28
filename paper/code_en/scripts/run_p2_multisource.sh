#!/usr/bin/env bash
# Problem 2 multi-source training: 6 external Sen2GF3Floods events (excluding the 2 events overlapping Attachment 1)
set -e
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
run() { name=$1; tr=$2; shift 2
  [ -f outputs/p2/$name/summary.csv ] && return
  uv run python -m flood.train_unet --out p2 --train $tr --name $name --epochs 20 "$@" > outputs/p2/log_$name.txt 2>&1
  tail -6 outputs/p2/log_$name.txt; }
run C1_ext_tex ext --feats tex
run C2_ext_tex_t0 ext0 --feats tex
run C3_ext_tex_t1 ext1 --feats tex
run C4_ext_tex_t0_valext ext0 --feats tex --val ext
run C5_ext_tex_t1_valext ext1 --feats tex --val ext
run C1_ext_tex_s1 ext --feats tex --seed 1
run C1_ext_tex_s2 ext --feats tex --seed 2
