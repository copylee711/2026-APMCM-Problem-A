#!/usr/bin/env bash
# Problem 5 sensitivity: K=30, capacity +/-50%, boats 1500/6000 (re-optimize all three strategies per setting and evaluate on the same held-out scenarios)
set -e
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
for a in "--cap 0.5" "--cap 1.5" "--boat 1500" "--boat 6000"; do
  echo "=== $a"
  uv run python -m flood.q5_rescue --K 30 $a 2>&1 | grep -v Warning | tail -6
done
