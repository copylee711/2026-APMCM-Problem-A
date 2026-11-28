"""第3问：六蓝水库放空过程（退水区 L 的确定组成部分）。

在 HydroLAKES 水库面（3.54 km²）外扩 300 m 的范围内，统计各期水面面积：
  SAR（灾前 LT-1B 05-11、GF-3B 06-03；灾中 LT-1B 07-06 18:41、GF-3B 07-07、GF-3C 07-08）用各景等误率阈值
  （GF-3B 06-03 覆盖内没有永久水体样本，借用其他景阈值中位数）；
  光学（S2 灾前 3–4 月、灾后 07-12/13）用 NDWI > 0，灾后只计无云像元。
运行：uv run python -m flood.reservoir   输出 outputs/p3/reservoir.csv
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

SCENES = [("LT-1B 05-11（灾前）", "lt1b_0511"), ("GF-3B 06-03（灾前）", "gf3b_0603"),
          ("LT-1B 07-06 18:41", "lt1b_0706"), ("GF-3B 07-07 约18:48", "gf3b_0707"), ("GF-3C 07-08", "gf3c_0708")]


def main():
    ref = rasterio.open(PROC / "opt_pre_core10m.tif")
    f = glob.glob(str(ROOT / "data/raw/ncdc/x_六蓝水库位置/**/*.shp"), recursive=True)[0]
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
    for name, tag in sorted(SCENES, key=lambda x: x[1] == "gf3b_0603"):     # 06-03 放最后，借用其他景阈值
        l, v = logamp(tag)
        z = zone & v
        if z.sum() < 0.9 * zone.sum():
            rows.append(dict(时相=name, 覆盖=round(z.sum() / zone.sum(), 2), 水面km2=np.nan))
            continue
        if (pw & v & vo).sum() >= 1000:
            t, e = eer_threshold(l, pw & v & vo, v & vo & (ndvi > 0.4))
            ts.append(t)
        else:                   # 该景覆盖内无永久水体样本：用其他景阈值的中位数（各景都已缩放到同一 p75）
            t = float(np.median(ts)) if ts else 3.85
        w = z & (l < t)
        rows.append(dict(时相=name, 覆盖=round(z.sum() / zone.sum(), 2), 水面km2=round(w.sum() * KM2, 2),
                         正常库面内水面比例=round((w & poly).sum() / poly.sum(), 2)))
    S = ROOT / "data/raw/hengzhou/s2_l2a"
    for name, t in (("S2 灾前 3–4 月", "pre"), ("S2 灾后 07-12/13", "post")):
        rd = lambda bb: rasterio.open(S / f"s2_{t}_{bb}_core10m.tif").read(1).astype(np.float32)
        nd = (rd("B03") - rd("B08")) / (rd("B03") + rd("B08") + 1e-6)
        scl = rasterio.open(S / f"s2_{t}_SCL_core10m.tif").read(1)
        ok = zone & np.isin(scl, [2, 4, 5, 6, 7, 11])
        w = ok & (nd > 0)
        rows.append(dict(时相=name, 覆盖=round(ok.sum() / zone.sum(), 2), 水面km2=round(w.sum() * KM2, 2),
                         正常库面内水面比例=round((w & poly).sum() / max((ok & poly).sum(), 1), 2)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "reservoir.csv", index=False, encoding="utf-8-sig")
    print(f"HydroLAKES 正常库面 {poly.sum() * KM2:.2f} km²，统计范围（外扩 300 m）{zone.sum() * KM2:.2f} km²")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
