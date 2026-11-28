"""第3问：吉林一号 SAR 07-06（约 19:45，推断）的简单积水检测，补 LT-1B 未覆盖的云表、马岭等镇。

JZ1 暗端被抬高（8 位 5% 分位 46，训练集约 21），水陆对比压缩（等误率 0.19），迁移模型在其上严重漏检，
但溃坝积水是大片连续暗区，目视清晰。规则：
  暗于本景等误率水体阈值（对数振幅，5×5 均值）∧ 灾前非水（S2 NDWI < 0 且 JRC occurrence < 50）
  ∧ 坡度 < 5°（DEM 12.5 m 重采样到 10 m，排除山体阴影）∧ 斑块 ≥ 5 ha。
在 LT-1B 同轨变化检测有效的镇上，与其新增 G 逐镇比较（两景相差约 1 小时）作为校验，再报告各镇结果。
运行：uv run python -m flood.jz1_flood   输出 outputs/p3/jz1_flood.tif、jz1_township.csv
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
    f = glob.glob(str(ROOT / "data/raw/ncdc/x_DEM12.5m数据/**/*.tif"), recursive=True)[0]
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

    tw = gpd.read_file(ROOT / "data/raw/amap/hengzhou_townships_voronoi.geojson").to_crs(ref.crs)
    lab = rasterize([(geom, i + 1) for i, geom in enumerate(tw.geometry)], out_shape=ref.shape,
                    transform=ref.transform, dtype="int16")
    c6 = rasterio.open(OUT / "change_lt1b.tif").read(1)
    rows = []
    for i, rr in tw.iterrows():
        z = lab == i + 1
        if not z.any():
            continue
        both = z & (c6 > 0) & v
        rows.append(dict(乡镇=rr.town, 研究区内km2=z.sum() * KM2, JZ1有效km2=(z & v).sum() * KM2,
                         JZ1积水km2=(z & F).sum() * KM2, JZ1积水占比=(z & F).sum() / max((z & v).sum(), 1),
                         共同区km2=both.sum() * KM2, 共同区JZ1积水=(both & F).sum() * KM2,
                         共同区LT1B新增G=(both & (c6 == 3)).sum() * KM2,
                         共同区两者重叠=(both & F & (c6 == 3)).sum() * KM2))
    df = pd.DataFrame(rows).sort_values("JZ1积水km2", ascending=False)
    df.to_csv(OUT / "jz1_township.csv", index=False, encoding="utf-8-sig")
    ok = df[df.共同区km2 > 50]
    rho = ok[["共同区JZ1积水", "共同区LT1B新增G"]].corr(method="spearman").iloc[0, 1]
    print(f"JZ1 水体阈值 {t:.2f}（等误率 {e:.3f}）；检测积水 {F.sum() * KM2:.1f} km²；"
          f"LT-1B 共同区逐镇 Spearman ρ = {rho:.2f}（{len(ok)} 镇）")
    pd.set_option("display.width", 250)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
