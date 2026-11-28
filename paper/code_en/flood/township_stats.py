"""Problem 3 -> Problem 4: Township-level new inundation statistics (approximate non-official boundaries).

Columns per township: administrative area, area within core study region;
  07-06 (same-track LT-1B change detection, decision-time scene): common valid area, change-detection
         new gain G, G & single-scene model (high confidence);
  07-08 (GF-3C, full core coverage): valid area, area with pre-event SAR, change-detection new gain G
         (cross-sensor, only new inundation reliable), single-scene model new (includes seasonal dark zones).
Fraction = new / valid area in study region; coverage = valid / study area. Unobserved areas are not labeled flood-free.
Usage: uv run python -m flood.township_stats   Output: outputs/p3/township_stats.csv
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
    tw = gpd.read_file(ROOT / "data/raw/admin/hengzhou_townships.geojson").to_crs(ref.crs)
    name_col = next(c for c in tw.columns if c in ("town", "township_name", "name", "town_name", "township"))
    tw["admin_km2"] = tw.area / 1e6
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
            rows.append(dict(township=r[name_col], admin_km2=r.admin_km2, area_in_study_km2=0.0))
            continue
        V6 = z & (c6 > 0)
        G6 = z & (c6 == 3)
        V8 = z & v8
        rows.append(dict(
            township=r[name_col], admin_km2=r.admin_km2, area_in_study_km2=inside,
            **{"07-06_valid_km2": V6.sum() * KM2, "07-06_new_G_km2": G6.sum() * KM2,
               "07-06_high_conf_km2": (G6 & M6).sum() * KM2,
               "07-08_valid_km2": V8.sum() * KM2, "07-08_has_pre_sar_km2": (z & np.isin(s8, [1, 2])).sum() * KM2,
               "07-08_new_G_km2": (z & (c8 == 3)).sum() * KM2, "07-08_model_km2": (z & M8).sum() * KM2}))
    df = pd.DataFrame(rows)
    df["07-06_observed_fraction"] = df["07-06_valid_km2"] / df.area_in_study_km2
    df["07-06_new_fraction"] = df["07-06_new_G_km2"] / df["07-06_valid_km2"]
    df["07-08_new_fraction"] = df["07-08_new_G_km2"] / df["07-08_has_pre_sar_km2"]
    df["07-08_model_fraction"] = df["07-08_model_km2"] / df["07-08_valid_km2"]
    df = df.sort_values("07-08_model_km2", ascending=False)
    df.to_csv(OUT / "township_stats.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
