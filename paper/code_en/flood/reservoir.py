"""Problem 3: Liulan Reservoir drainage process (confirmed component of receded zone L).

Within a 300 m buffer around the HydroLAKES reservoir polygon (3.54 km2), compute water area per date:
  SAR (pre: LT-1B 05-11, GF-3B 06-03; post: LT-1B 07-06 18:41, GF-3B 07-07, GF-3C 07-08) using each
  scene's EER threshold (GF-3B 06-03 lacks permanent water samples and borrows the median of other scenes);
  Optical (S2 pre Mar-Apr, post 07-12/13) using NDWI > 0 on cloud-free pixels.
Usage: uv run python -m flood.reservoir   Output: outputs/p3/reservoir.csv
"""
from __future__ import annotations

import glob

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from scipy import ndimage as ndi

from .change_lt1b import KM2, OUT, PROC, eer_threshold, logamp
from .data import ROOT

SCENES = [("LT-1B 05-11 (pre)", "lt1b_0511"), ("GF-3B 06-03 (pre)", "gf3b_0603"),
          ("LT-1B 07-06 18:41", "lt1b_0706"), ("GF-3B 07-07 ~18:48", "gf3b_0707"), ("GF-3C 07-08", "gf3c_0708")]


def main():
    ref = rasterio.open(PROC / "opt_pre_core10m.tif")
    f = glob.glob(str(ROOT / "data/raw/ncdc/x_liulan_reservoir_location/**/*.shp"), recursive=True)[0]
    g = gpd.read_file(f).to_crs(ref.crs)
    poly = rasterize(g.geometry, out_shape=ref.shape, transform=ref.transform).astype(bool)
    zone = rasterize(g.buffer(300).geometry, out_shape=ref.shape, transform=ref.transform).astype(bool)
    opt = ref.read().astype(np.float32)
    b, gr, r, n = opt
    ndvi = (n - r) / (n + r + 1e-6)
    vo = opt.max(0) > 0
    jrc = rasterio.open(ROOT / "data/raw/hengzhou/jrc_gsw/jrc_occurrence_core10m.tif").read(1)
    pw = ndi.binary_erosion((jrc >= 90) & (jrc != 255), iterations=2)
    rows, ts = [], []
    for name, tag in sorted(SCENES, key=lambda x: x[1] == "gf3b_0603"):     # Put 06-03 last to borrow thresholds
        l, v = logamp(tag)
        z = zone & v
        if z.sum() < 0.9 * zone.sum():
            rows.append(dict(scene=name, coverage=round(z.sum() / zone.sum(), 2), water_km2=np.nan))
            continue
        if (pw & v & vo).sum() >= 1000:
            t, e = eer_threshold(l, pw & v & vo, v & vo & (ndvi > 0.4))
            ts.append(t)
        else:                   # No permanent water samples in scene: use median threshold (all scaled to same p75)
            t = float(np.median(ts)) if ts else 3.85
        w = z & (l < t)
        rows.append(dict(scene=name, coverage=round(z.sum() / zone.sum(), 2), water_km2=round(w.sum() * KM2, 2),
                         normal_pool_water_fraction=round((w & poly).sum() / poly.sum(), 2)))
    S = ROOT / "data/raw/hengzhou/s2_l2a"
    for name, t in (("S2 pre Mar-Apr", "pre"), ("S2 post 07-12/13", "post")):
        rd = lambda bb: rasterio.open(S / f"s2_{t}_{bb}_core10m.tif").read(1).astype(np.float32)
        nd = (rd("B03") - rd("B08")) / (rd("B03") + rd("B08") + 1e-6)
        scl = rasterio.open(S / f"s2_{t}_SCL_core10m.tif").read(1)
        ok = zone & np.isin(scl, [2, 4, 5, 6, 7, 11])
        w = ok & (nd > 0)
        rows.append(dict(scene=name, coverage=round(ok.sum() / zone.sum(), 2), water_km2=round(w.sum() * KM2, 2),
                         normal_pool_water_fraction=round((w & poly).sum() / max((ok & poly).sum(), 1), 2)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "reservoir.csv", index=False, encoding="utf-8-sig")
    print(f"HydroLAKES normal pool {poly.sum() * KM2:.2f} km2, analysis buffer (+300 m) {zone.sum() * KM2:.2f} km2")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
