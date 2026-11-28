#!/usr/bin/env bash
# Problem 1 modality ablation: SAR-only / optical-only (compared against fusion baseline unet_resnet34_*_scene_aw0.0)
set -e
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
run() { name=$1; tr=$2; shift 2
  [ -f outputs/p1_unet/$name/summary.csv ] && return
  uv run python -m flood.train_unet --train $tr --name $name "$@" > outputs/p1_unet/log_$name.txt 2>&1; }
for tr in cv 0 1; do run sar_only_$tr $tr --drop opt; run opt_only_$tr $tr --drop sar; done
