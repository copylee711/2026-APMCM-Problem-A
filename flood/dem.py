"""第2问地形先验：给附件1每个瓦片生成高程、坡度、局部相对高程（HAND 的简化近似）。

做法：把 Copernicus DEM GLO-30 拼接到每个湖区的经纬度网格（约 1″），在整区上计算
  - rel1k / rel3k：像元高程减去 1 km / 3 km 邻域内的 5% 分位高程（越小越可能积水）
  - slope：坡度（度）
再双线性采样到瓦片网格（8.333e-5°）。在整区上算邻域统计，避免瓦片边缘效应。
缓存：data/cache/att1_dem.npz
运行：uv run python -m flood.dem
"""
from __future__ import annotations

import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy import ndimage as ndi

from . import data
from .data import ROOT

CACHE = ROOT / "data" / "cache" / "att1_dem.npz"
DEM_DIR = ROOT / "data" / "raw" / "dem"
TILES = {0: ["N28_00_E115_00", "N28_00_E116_00"],
         1: ["N28_00_E112_00", "N28_00_E113_00", "N29_00_E112_00", "N29_00_E113_00"]}
RES = 8.333333e-5


def region_features(r: int):
    srcs = [rasterio.open(DEM_DIR / f"cop30_{t}.tif") for t in TILES[r]]
    mosaic, tr = merge(srcs)
    z = mosaic[0].astype(np.float32)
    for s in srcs:
        s.close()
    px = abs(tr.a)                    # 约 1″ ≈ 27 m（经向）/ 31 m（纬向）
    lat0 = tr.f - z.shape[0] * px / 2
    dx = px * 111320 * np.cos(np.deg2rad(lat0))
    dy = px * 110574
    gy, gx = np.gradient(z, dy, dx)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))

    def rel(win_m):
        k = int(round(win_m / dx)) | 1
        # 5% 分位用"先最小值滤波再平滑"近似，速度快且对单点噪声不敏感
        base = ndi.uniform_filter(ndi.minimum_filter(z, size=k), size=max(3, k // 3))
        return z - base

    return z, rel(1000), rel(3000), slope, tr


def build():
    d = data.load()
    H = W = 256
    out = {k: np.zeros((len(d), H, W), np.float32) for k in ("elev", "rel1k", "rel3k", "slope")}
    for r in (0, 1):
        z, r1, r3, sl, tr = region_features(r)
        for i in np.where(d.region == r)[0]:
            dst_tr = from_origin(d.lon[i], d.lat[i], RES, RES)
            for name, arr in (("elev", z), ("rel1k", r1), ("rel3k", r3), ("slope", sl)):
                reproject(arr, out[name][i], src_transform=tr, src_crs="EPSG:4326", dst_transform=dst_tr,
                          dst_crs="EPSG:4326", resampling=Resampling.bilinear)
        print(f"region {r}: elev median {np.median(out['elev'][d.region == r]):.1f} m")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, ids=d.ids, **{k: v.astype(np.float16) for k, v in out.items()})


def load():
    if not CACHE.exists():
        build()
    z = np.load(CACHE)
    return {k: z[k].astype(np.float32) for k in ("elev", "rel1k", "rel3k", "slope")}


if __name__ == "__main__":
    build()
    d = data.load()
    f = load()
    y = d.label.astype(bool) & d.valid
    nf = ~d.label.astype(bool) & d.valid
    for k in ("rel1k", "rel3k", "slope"):
        for r in (0, 1):
            m = (d.region == r)[:, None, None]
            print(f"{k} {data.REGION_NAMES[r]}: 新增淹没中位数 {np.median(f[k][y & m]):.2f}  "
                  f"非淹没中位数 {np.median(f[k][nf & m]):.2f}")
