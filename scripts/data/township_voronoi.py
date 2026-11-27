"""用村级点近似生成横州 17 个乡镇的边界（找不到官方镇界时的兜底方案）。

做法：
1. 村级点 = 高德"乡镇以下政府"POI（村委会/社区居委会，typecode 130106）+ 17 个镇政府驻地（district API 中心点）；
2. 每个村点按"名称/地址里出现的镇名"归属乡镇，识别不了的归最近的镇中心；
3. 对全部点做泰森多边形，裁剪到 OSM 县界，按乡镇融合，得到近似镇界。
输出：data/raw/amap/hengzhou_townships_voronoi.geojson（WGS84），论文中须注明是近似边界。
运行：uv run python scripts/data/township_voronoi.py
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import MultiPoint, Point
from shapely.ops import voronoi_diagram

ROOT = Path(__file__).resolve().parents[2]
AM = ROOT / "data" / "raw" / "amap"


def main():
    towns = pd.read_csv(AM / "hengzhou_townships.csv")
    names = list(towns["name"])
    short = {n: n[:-1] for n in names}  # 去掉"镇/乡"，匹配"横县校椅"之类写法
    rg = AM / "village_town_regeo.csv"   # 由 amap_regeo_town.py 生成（逆地理编码得到的所属乡镇）
    if rg.exists():
        vil = pd.read_csv(rg)
        vil = vil[(vil["district_regeo"] == "横州市") & vil["town_regeo"].isin(names)].copy()
        vil["town"], vil["how"] = vil["town_regeo"], "逆地理编码"
    else:
        gov = pd.read_csv(AM / "poi_政府.csv")
        vil = gov[gov["typecode"].astype(str).str.startswith("130106")].copy()
        text = (vil["name"].fillna("") + " " + vil["address"].fillna("")).astype(str)

        def assign(s, x, y):
            hits = [n for n in names if n in s or short[n] in s]
            if len(hits) == 1:
                return hits[0], "地址匹配"
            d = (towns["lon_wgs84"] - x) ** 2 + (towns["lat_wgs84"] - y) ** 2
            return towns["name"].iloc[int(np.argmin(d))], "最近镇中心"

        res = [assign(s, x, y) for s, x, y in zip(text, vil["lon_wgs84"], vil["lat_wgs84"])]
        vil["town"], vil["how"] = zip(*res) if res else ([], [])
    pts = pd.concat([vil[["lon_wgs84", "lat_wgs84", "town", "how"]],
                     towns.rename(columns={"name": "town"})[["lon_wgs84", "lat_wgs84", "town"]].assign(how="镇中心")],
                    ignore_index=True).drop_duplicates(["lon_wgs84", "lat_wgs84"])

    county = gpd.read_file(ROOT / "data" / "raw" / "osm" / "hengzhou_boundary.geojson").to_crs(32649)
    cgeom = county.union_all()
    g = gpd.GeoDataFrame(pts, geometry=gpd.points_from_xy(pts.lon_wgs84, pts.lat_wgs84), crs=4326).to_crs(32649)
    g = g[g.within(cgeom.buffer(2000))]
    vor = voronoi_diagram(MultiPoint(list(g.geometry)), envelope=cgeom.buffer(5000))
    cells = gpd.GeoDataFrame(geometry=list(vor.geoms), crs=32649)
    cells = gpd.sjoin(cells, g[["town", "geometry"]], predicate="contains", how="inner")
    cells["geometry"] = cells.intersection(cgeom)
    out = cells.dissolve("town").reset_index()[["town", "geometry"]]
    out["area_km2"] = out.area / 1e6
    out = out.merge(g.groupby("town").size().rename("n_points").reset_index(), on="town")
    out.to_crs(4326).to_file(AM / "hengzhou_townships_voronoi.geojson", driver="GeoJSON")
    print(vil["how"].value_counts().to_string())
    print(out[["town", "n_points", "area_km2"]].sort_values("area_km2").round(1).to_string(index=False))
    print(f"合计 {out.area_km2.sum():.1f} km²（县界 {cgeom.area / 1e6:.1f} km²）")


if __name__ == "__main__":
    main()
