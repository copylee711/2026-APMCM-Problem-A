#!/usr/bin/env bash
# 把浏览器下载完成的 NCDC 文件从下载目录挪到 data/raw/ncdc（.crdownload/.tmp 视为未完成）
DST="$(dirname "$0")/../../data/raw/ncdc"
for i in $(seq 1 720); do
  for SRC in /c/Users/Alan/Downloads /d/Download/apmcm; do
    for f in "$SRC"/*.zip; do
      [ -e "$f" ] || continue
      case "$f" in *六蓝水库决堤灾害*|*横州市地理位置*|*六蓝水库位置*) ;; *) continue;; esac
      s1=$(stat -c %s "$f"); sleep 2; s2=$(stat -c %s "$f")
      [ "$s1" = "$s2" ] && mv "$f" "$DST/" && echo "$(date +%T) moved $(basename "$f") $s2"
    done
  done
  left=$(ls /c/Users/Alan/Downloads/*.crdownload /d/Download/apmcm/*.crdownload 2>/dev/null | wc -l)
  [ "$left" = 0 ] && [ $i -gt 3 ] && break
  sleep 60
done
echo done; ls -la "$DST"
