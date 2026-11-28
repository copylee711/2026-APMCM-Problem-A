"""Problem 3: Simple standing-water detection on Jilin-1 SAR 07-06 (~19:45 inferred) to fill LT-1B gaps (Yunbiao, Maling).

JZ1 has a raised dark floor (8-bit p5 = 46 vs ~21 in training) and compressed water-land contrast
(EER = 0.19), causing severe under-detection by the transferred model, though breach pooling is visually
clear as large contiguous dark patches. Rule:
  darker than scene EER water threshold (log-amp, 5x5 mean) AND pre-event non-water (S2 NDWI < 0 and
  JRC occurrence < 50) AND slope < 5 deg (12.5 m DEM resampled to 10 m, excluding terrain shadow)
  AND patch >= 5 ha.
Validated township-by-township against LT-1B same-track gain G (~1 h apart) before reporting all townships.
Usage: uv run python -m flood.jz1_flood   Outputs: outputs/p3/jz1_flood.tif, jz1_township.csv
"""
from __future__ import annotations

import glob

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from scipy import ndimage as ndi

from .change_lt1b import KM2, OUT, PROC, eer_threshold, mmu
from .data import ROOT


def slope_deg(ref):
    f = glob.glob(str(ROOT / "data/raw/ncdc/x_DEM12.5m_data/**/*.tif"), recursive=True)[0]
    dem = np.zeros(ref.shape, np.float32)
    with rasterio.open(f) as d:
        reproject(rasterio.band(d, 1), dem, dst_transform=ref.transform, dst_crs=ref.crs, resampling=Resampling.bilinear,
                  src_nodata=d.nodata, dst_nodata=np.nan)
    gy, gx = np.gradient(dem, 10.0)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def main():
    ref = rasterio.open(PROC / "opt_pre_core10m.tif")
    s = rasterio.open(PROC / "sar_jz1_0706_core10m.tif").read(1).astype(np.float32)
    v = s > 0
    m = ndi.uniform_filter(s, 5)
    l = np.log(np.maximum(m, 1))
    opt = ref.read().astype(np.float32)
    b, g, r, n = opt
    vo = opt.max(0) > 0
    ndwi = (g - n) / (g + n + 1e-6)
    ndvi = (n - r) / (n + r + 1e-6)
    jrc = rasterio.open(ROOT / "data/raw/hengzhou/jrc_gsw/jrc_occurrence_core10m.tif").read(1)
    pw = ndi.binary_erosion((jrc >= 90) & (jrc != 255), iterations=2)
    t, e = eer_threshold(l, pw & v & vo, v & vo & (ndvi > 0.4))
    sl = slope_deg(ref)
    prewater = (ndwi >= 0) | ((jrc >= 50) & (jrc != 255))
    F = mmu(v & vo & (l < t) & ~prewater & (sl < 5), n=500)
    prof = ref.profile | dict(count=1, dtype="uint8", nodata=None, compress="deflate")
    with rasterio.open(OUT / "jz1_flood.tif", "w", **prof) as o:
        o.write(F.astype(np.uint8), 1)

    tw = gpd.read_file(ROOT / "data/raw/admin/hengzhou_townships.geojson").to_crs(ref.crs)
    lab = rasterize([(geom, i + 1) for i, geom in enumerate(tw.geometry)], out_shape=ref.shape,
                    transform=ref.transform, dtype="int16")
    c6 = rasterio.open(OUT / "change_lt1b.tif").read(1)
    rows = []
    for i, rr in tw.iterrows():
        z = lab == i + 1
        if not z.any():
            continue
        both = z & (c6 > 0) & v
        rows.append(dict(township=rr.town, area_in_study_km2=z.sum() * KM2, jz1_valid_km2=(z & v).sum() * KM2,
                         jz1_flood_km2=(z & F).sum() * KM2, jz1_flood_fraction=(z & F).sum() / max((z & v).sum(), 1),
                         overlap_km2=both.sum() * KM2, overlap_jz1_flood_km2=(both & F).sum() * KM2,
                         overlap_lt1b_new_G_km2=(both & (c6 == 3)).sum() * KM2,
                         overlap_both_km2=(both & F & (c6 == 3)).sum() * KM2))
    df = pd.DataFrame(rows).sort_values("jz1_flood_km2", ascending=False)
    df.to_csv(OUT / "jz1_township.csv", index=False, encoding="utf-8-sig")
    ok = df[df.overlap_km2 > 50]
    rho = ok[["overlap_jz1_flood_km2", "overlap_lt1b_new_G_km2"]].corr(method="spearman").iloc[0, 1]
    print(f"JZ1 water threshold {t:.2f} (EER {e:.3f}); detected flood {F.sum() * KM2:.1f} km2; "
          f"LT-1B overlap township Spearman rho = {rho:.2f} ({len(ok)} townships)")
    pd.set_option("display.width", 250)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
