#!/usr/bin/env bash
# 第5问敏感性：K=30，容量 ±50%、舟艇 1500/6000（每组重新优化三种策略并在同一批留出情景上评估）
set -e
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
for a in "--cap 0.5" "--cap 1.5" "--boat 1500" "--boat 6000"; do
  echo "=== $a"
  uv run python -m flood.q5_rescue --K 30 $a 2>&1 | grep -v Warning | tail -6
done
