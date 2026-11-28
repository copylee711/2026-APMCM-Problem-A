#!/usr/bin/env bash
# 第3问部署模型：外部事件 + 两个湖区全部训练、合肥事件验证，3 个种子集成（与 C45 同配置，旧纹理实现）
set -u
cd "$(dirname "$0")/.."
for s in 0 1 2; do
  n=D_extall_tex_s$s
  [ -f outputs/p3/models/$n/model.pt ] && continue
  uv run python -m flood.train_unet --train extall --feats tex --val ext --seed $s --epochs 20 --out p3/models --name $n \
    > outputs/p3/models/log_$n.txt 2>&1
done
