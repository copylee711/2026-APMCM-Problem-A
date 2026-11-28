"""第3问 → 第4问：逐镇统计新增淹没（近似乡镇边界，非官方）。

每镇列：行政面积、落在核心区（研究区）内的面积；
  07-06（LT-1B 同轨变化检测，决策时点影像）：共同有效面积、变化检测新增 G、G ∩ 单景模型（高置信）；
  07-08（GF-3C，核心区全覆盖）：有效面积、有灾前 SAR 的面积、变化检测新增 G（跨传感器，仅新增可信）、
         单景模型新增（含季节性暗区，偏高）。
占比 = 新增 / 该镇在研究区内的有效面积；覆盖率 = 有效面积 / 研究区内面积。未观测部分不标为无灾。
运行：uv run python -m flood.township_stats   输出 outputs/p3/township_stats.csv
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize

from .change_lt1b import KM2, OUT, PROC
from .data import ROOT


def main():
    ref = rasterio.open(PROC / "opt_pre_core10m.tif")
    tw = gpd.read_file(ROOT / "data/raw/amap/hengzhou_townships_voronoi.geojson").to_crs(ref.crs)
    name_col = next(c for c in tw.columns if c in ("town", "乡镇", "name", "镇", "township"))
    tw["行政面积km2"] = tw.area / 1e6
    lab = rasterize([(geom, i + 1) for i, geom in enumerate(tw.geometry)], out_shape=ref.shape,
                    transform=ref.transform, dtype="int16")
    c6 = rasterio.open(OUT / "change_lt1b.tif").read(1)
    p6 = rasterio.open(OUT / "prob_lt1b_0706.tif").read(1)
    c8 = rasterio.open(OUT / "change_gf3c_0708.tif").read(1)
    s8 = rasterio.open(OUT / "change_gf3c_0708_src.tif").read(1)
    p8 = rasterio.open(OUT / "prob_gf3c_0708.tif").read(1)
    M6 = (p6 != 255) & (p6 > 127)
    v8 = p8 != 255
    M8 = v8 & (p8 > 127)
    rows = []
    for i, r in tw.iterrows():
        z = lab == i + 1
        inside = z.sum() * KM2
        if inside == 0:
            rows.append(dict(乡镇=r[name_col], 行政面积km2=r.行政面积km2, 研究区内km2=0.0))
            continue
        V6 = z & (c6 > 0)
        G6 = z & (c6 == 3)
        V8 = z & v8
        rows.append(dict(
            乡镇=r[name_col], 行政面积km2=r.行政面积km2, 研究区内km2=inside,
            **{"07-06有效km2": V6.sum() * KM2, "07-06新增G_km2": G6.sum() * KM2,
               "07-06高置信km2": (G6 & M6).sum() * KM2,
               "07-08有效km2": V8.sum() * KM2, "07-08有灾前SAR_km2": (z & np.isin(s8, [1, 2])).sum() * KM2,
               "07-08新增G_km2": (z & (c8 == 3)).sum() * KM2, "07-08单景模型km2": (z & M8).sum() * KM2}))
    df = pd.DataFrame(rows)
    df["07-06覆盖率"] = df["07-06有效km2"] / df.研究区内km2
    df["07-06新增占比"] = df["07-06新增G_km2"] / df["07-06有效km2"]
    df["07-08新增占比"] = df["07-08新增G_km2"] / df["07-08有灾前SAR_km2"]
    df["07-08单景占比"] = df["07-08单景模型km2"] / df["07-08有效km2"]
    df = df.sort_values("07-08单景模型km2", ascending=False)
    df.to_csv(OUT / "township_stats.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
