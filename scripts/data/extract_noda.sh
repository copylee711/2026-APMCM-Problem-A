#!/usr/bin/env bash
# 把 NODA 下载目录里的 L2/地理编码产品解压到 data/raw/noda/<日期>_<卫星>/，跳过 L1A/SLC（已有同景 L2）。
# 用法：bash scripts/data/extract_noda.sh /d/Download/apmcm
set -u
SRC=${1:-/d/Download/apmcm}
DST=$(cd "$(dirname "$0")/../.." && pwd)/data/raw/noda
mkdir -p "$DST"
find "$SRC" -type f \( -name "*.tar.gz" -o -name "*.zip" \) | sort | while read -r f; do
  b=$(basename "$f")
  case "$b" in
    *L1A_*|*SLC*|*广西南宁横州市*) echo "skip $b"; continue;;
  esac
  date=$(echo "$b" | grep -oE '20260[3-7][0-9]{2}' | head -1)
  sat=$(echo "$b" | cut -d_ -f1 | cut -d- -f1)
  stem=${b%.tar.gz}; stem=${stem%.zip}; out="$DST/${date}_${sat}/$stem"
  [ -f "$out/.done" ] && { echo "done $b"; continue; }
  mkdir -p "$out"
  echo "extract $b -> ${date}_${sat}"
  if [[ "$b" == *.zip ]]; then unzip -q -o "$f" -d "$out"; else tar -xzf "$f" -C "$out"; fi && touch "$out/.done"
done
# NCDC 的 LT1B-after 包只取 L2
Z="$SRC/广西南宁横州市六蓝水库决堤灾害（20260706）LT1B-after.zip"
echo "LT1B-after.zip 内的 L2 与 NODA -21 号文件同名同大小，不重复解压"
