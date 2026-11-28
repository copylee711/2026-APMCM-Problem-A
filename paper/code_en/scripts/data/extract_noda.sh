#!/usr/bin/env bash
# Extract L2/geocoded products from the NODA download directory to data/raw/noda/<date>_<sat>/, skipping L1A/SLC (same-scene L2 exists).
# Usage: bash scripts/data/extract_noda.sh /d/Download/apmcm
set -u
SRC=${1:-/d/Download/apmcm}
DST=$(cd "$(dirname "$0")/../.." && pwd)/data/raw/noda
mkdir -p "$DST"
find "$SRC" -type f \( -name "*.tar.gz" -o -name "*.zip" \) | sort | while read -r f; do
  b=$(basename "$f")
  case "$b" in
    *L1A_*|*SLC*|*Hengzhou_Guangxi*) echo "skip $b"; continue;;
  esac
  date=$(echo "$b" | grep -oE '20260[3-7][0-9]{2}' | head -1)
  sat=$(echo "$b" | cut -d_ -f1 | cut -d- -f1)
  stem=${b%.tar.gz}; stem=${stem%.zip}; out="$DST/${date}_${sat}/$stem"
  [ -f "$out/.done" ] && { echo "done $b"; continue; }
  mkdir -p "$out"
  echo "extract $b -> ${date}_${sat}"
  if [[ "$b" == *.zip ]]; then unzip -q -o "$f" -d "$out"; else tar -xzf "$f" -C "$out"; fi && touch "$out/.done"
done
# For NCDC LT1B-after archive, only L2 is needed
Z="$SRC/Hengzhou_Liulan_Dam_Breach_20260706_LT1B-after.zip"
echo "L2 inside LT1B-after.zip matches NODA -21 files in name and size; skipping duplicate extraction"
