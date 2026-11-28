"""CHIRPS v3（卫星版 sat）日降水 0.05°，远程裁剪横州周边 107.5–111.0E, 21.0–24.5N。
运行：uv run python scripts/data/chirps_clip.py   输出 data/raw/rain/chirps3_<日期>.tif
"""
import datetime as dt
import pathlib

import rasterio
from rasterio.windows import from_bounds

OUT = pathlib.Path(__file__).resolve().parents[2] / "data" / "raw" / "rain"
OUT.mkdir(parents=True, exist_ok=True)
BOX = (107.5, 21.0, 111.0, 24.5)
URL = "https://data.chc.ucsb.edu/products/CHIRPS/v3.0/daily/final/sat/2026/chirps-v3.0.sat.2026.{:02d}.{:02d}.tif"
d = dt.date(2026, 6, 20)
while d <= dt.date(2026, 7, 20):
    f = OUT / f"chirps3_{d:%Y%m%d}.tif"
    if not f.exists():
        try:
            with rasterio.Env(GDAL_HTTP_TIMEOUT=120, GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
                with rasterio.open("/vsicurl/" + URL.format(d.month, d.day)) as s:
                    w = from_bounds(*BOX, s.transform)
                    a = s.read(1, window=w)
                    p = s.profile | dict(height=a.shape[0], width=a.shape[1], transform=s.window_transform(w), driver="GTiff", compress="deflate")
                    p.pop("blockxsize", None); p.pop("blockysize", None); p.pop("tiled", None)
            with rasterio.open(f, "w", **p) as o:
                o.write(a, 1)
            print(d, a.shape, "max", float(a.max()))
        except Exception as e:  # noqa: BLE001
            print(d, "失败", str(e)[:100])
    d += dt.timedelta(days=1)
