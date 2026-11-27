"""NODA 影像覆盖检查：每景的日期、分辨率、范围，与横州县界及溃坝核心区的重叠比例。
运行：uv run python scripts/data/noda_coverage.py   输出 data/raw/noda/coverage.csv
"""
import json
import pathlib
import re

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform_bounds
from shapely.geometry import box, shape

ROOT = pathlib.Path(__file__).resolve().parents[2]
NODA = ROOT / "data" / "raw" / "noda"
county = shape(json.load(open(ROOT / "data/raw/osm/hengzhou_boundary.geojson", encoding="utf-8"))["features"][0]["geometry"])
# 溃坝核心区：六蓝水库坝址（22.95N,109.26E）下游镇龙江—云表—校椅—郁江一线
core = box(109.15, 22.70, 109.45, 23.05)

rows = []
for f in sorted(NODA.rglob("*.tif*")):
    if f.name.endswith("_cld.tif") or "browse" in f.name.lower() or "thumb" in f.name.lower():
        continue
    try:
        with rasterio.open(f) as d:
            crs, b, res, shp, gcps = d.crs, d.bounds, d.res, (d.height, d.width), d.gcps
            if crs is None and gcps[0]:
                pts = np.array([(g.x, g.y) for g in gcps[0]])
                lb = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
                geo = "GCP"
            elif crs is not None:
                lb = transform_bounds(crs, "EPSG:4326", *b)
                geo = f"EPSG:{crs.to_epsg()}" if crs.to_epsg() else ("UTM" if "Transverse_Mercator" in crs.to_wkt() else "其他")
            else:
                lb, geo = None, "无地理信息"
    except Exception as e:  # noqa: BLE001
        rows.append(dict(文件=f.name, 错误=str(e)[:80]))
        continue
    r = dict(目录=f.parent.relative_to(NODA).parts[0], 文件=f.name, 地理=geo, 行列=shp,
             像元=f"{res[0]:.3g}", 日期=(re.findall(r"2026\d{4}", f.name) or [""])[0])
    if lb:
        g = box(*lb)
        r.update(范围=tuple(round(v, 3) for v in lb), 县域覆盖=round(g.intersection(county).area / county.area, 3),
                 核心区覆盖=round(g.intersection(core).area / core.area, 3))
    rows.append(r)

df = pd.DataFrame(rows)
df.to_csv(NODA / "coverage.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 60)
print(df.drop(columns=["文件"]).to_string(index=False))
