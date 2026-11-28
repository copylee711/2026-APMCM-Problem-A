#!/usr/bin/env bash
# Move completed NCDC downloads to data/raw/ncdc (.crdownload/.tmp treated as incomplete)
DST="$(dirname "$0")/../../data/raw/ncdc"
for i in $(seq 1 720); do
  for SRC in ~/Downloads /d/Download/apmcm; do
    for f in "$SRC"/*.zip; do
      [ -e "$f" ] || continue
      case "$f" in *Liulan_Reservoir_Dam_Breach*|*Hengzhou_Location*|*Liulan_Reservoir_Location*) ;; *) continue;; esac
      s1=$(stat -c %s "$f"); sleep 2; s2=$(stat -c %s "$f")
      [ "$s1" = "$s2" ] && mv "$f" "$DST/" && echo "$(date +%T) moved $(basename "$f") $s2"
    done
  done
  left=$(ls ~/Downloads/*.crdownload /d/Download/apmcm/*.crdownload 2>/dev/null | wc -l)
  [ "$left" = 0 ] && [ $i -gt 3 ] && break
  sleep 60
done
echo done; ls -la "$DST"
