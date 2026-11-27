"""从 Planetary Computer（免登录）和公开源下载横州研究区数据，统一裁剪/重投影到 UTM 49N 网格。

输出到 data/raw/hengzhou/：
  核心区 10 m 网格（CORE）：S1 RTC VV/VH、S2 L2A 波段、JRC 水体频率、DEM
  县域 30 m 网格（COUNTY）：S1 RTC VV/VH、JRC、DEM、WorldPop 2025
用法：uv run python scripts/data/download_hengzhou.py [--only s1,s2,jrc,dem,pop]
"""
import argparse
import os
from pathlib import Path

import numpy as np
import planetary_computer as pc
import pystac_client
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "raw" / "hengzhou"
DST_CRS = CRS.from_epsg(32649)

# 经纬度范围 (W, S, E, N)
AOI_CORE = (108.95, 22.55, 109.55, 23.10)    # 六蓝/云表水库、云表/校椅/石塘镇、横州城区、郁江
AOI_COUNTY = (108.70, 22.10, 109.90, 23.20)  # 横州市全域（含缓冲）

S1_DATES = {  # 升轨157（覆盖核心区）为主；84轨仅部分覆盖
    "20260627": "pre",
    "20260704": "early",
    "20260716": "post",
    "20260629": "pre_o84",
    "20260711": "post_o84",
}
S2_SCENES = {
    "pre": ["S2C_MSIL2A_20260404T031541_R118_T49QCF", "S2C_MSIL2A_20260404T031541_R118_T49QBF",
            "S2A_MSIL2A_20260403T031201_R075_T49QBE", "S2A_MSIL2A_20260314T031201_R075_T49QCE"],
    "post": ["S2A_MSIL2A_20260712T031151_R075_T49QCF", "S2C_MSIL2A_20260713T031521_R118_T49QBF",
             "S2A_MSIL2A_20260712T031151_R075_T49QBE", "S2A_MSIL2A_20260712T031151_R075_T49QCE",
             # 07-12 R075 轨在核心区中部到达幅宽边缘，用 07-13 R118 补缺
             "S2C_MSIL2A_20260713T031521_R118_T49QCF", "S2C_MSIL2A_20260713T031521_R118_T49QCE"],
}
S2_BANDS = ["B02", "B03", "B04", "B08", "B11", "B12", "SCL"]


def grid(aoi, res):
    w, s, e, n = transform_bounds("EPSG:4326", DST_CRS, *aoi, densify_pts=21)
    w, s = np.floor(w / res) * res, np.floor(s / res) * res
    e, n = np.ceil(e / res) * res, np.ceil(n / res) * res
    width, height = int((e - w) / res), int((n - s) / res)
    return from_origin(w, n, res, res), width, height


def mosaic(hrefs, aoi, res, dtype, resampling=Resampling.bilinear, nodata=0, overview_level=None):
    """把若干 COG 依次重投影到目标网格，先到先得填充。overview_level 用于低分辨率产品，只读概览层。"""
    tr, w, h = grid(aoi, res)
    out = np.full((h, w), nodata, dtype=dtype)
    filled = np.zeros((h, w), bool)
    for href in hrefs:
        kw = {} if overview_level is None else {"overview_level": overview_level}
        with rasterio.open(href, **kw) as src:
            with WarpedVRT(src, crs=DST_CRS, transform=tr, width=w, height=h,
                           resampling=resampling, src_nodata=src.nodata if src.nodata is not None else nodata,
                           nodata=nodata) as vrt:
                a = vrt.read(1)
        valid = (a != nodata) & np.isfinite(a) & ~filled
        out[valid] = a[valid]
        filled |= valid
    return out, tr, filled.mean()


def save(path, arr, tr, nodata=0, desc=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    prof = dict(driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1, dtype=arr.dtype,
                crs=DST_CRS, transform=tr, nodata=nodata, compress="deflate", tiled=True, predictor=2 if arr.dtype.kind in "iu" else 3)
    with rasterio.open(path, "w", **prof) as d:
        d.write(arr, 1)
        if desc:
            d.update_tags(source=desc)
    print(f"  saved {path.relative_to(ROOT)} {arr.shape} {arr.dtype}")


def catalog():
    return pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)


CORE_ORBIT = "157"  # 只有升轨157覆盖核心区


def s1_jobs(cat):
    items = list(cat.search(collections=["sentinel-1-rtc"], bbox=AOI_COUNTY, datetime="2026-06-25/2026-07-18").items())
    jobs = []
    for date, tag in S1_DATES.items():
        sel = [it for it in items if f"_{date}T" in it.id]
        if not sel:
            print("!! S1 missing", date)
            continue
        orbit = str(sel[0].properties.get("sat:relative_orbit"))
        desc = ";".join(it.id for it in sel) + " | linear gamma0 RTC (Planetary Computer)"
        for pol in ["vv", "vh"]:
            hrefs = [it.assets[pol].href for it in sel]
            if orbit == CORE_ORBIT:
                jobs.append((OUT / "s1_rtc" / f"s1_{date}_{tag}_{pol}_core10m.tif",
                             dict(hrefs=hrefs, aoi=AOI_CORE, res=10, dtype=np.float32, nodata=0), 0, desc))
            jobs.append((OUT / "s1_rtc" / f"s1_{date}_{tag}_{pol}_county30m.tif",
                         dict(hrefs=hrefs, aoi=AOI_COUNTY, res=30, dtype=np.float32, nodata=0, overview_level=0), 0, desc))
    return jobs


def s2_jobs(cat):
    jobs = []
    for tag, ids in S2_SCENES.items():
        items = []
        for sid in ids:
            got = list(cat.search(collections=["sentinel-2-l2a"], bbox=AOI_COUNTY,
                                  datetime="2026-03-01/2026-07-20",
                                  query={"s2:mgrs_tile": {"eq": sid.split("_T")[-1]}}).items())
            items += [g for g in got if g.id.startswith(sid)][:1]
        print(f"S2 {tag}: {[i.id for i in items]}")
        desc = ";".join(i.id for i in items)
        for b in S2_BANDS:
            rs = Resampling.nearest if b == "SCL" else Resampling.bilinear
            jobs.append((OUT / "s2_l2a" / f"s2_{tag}_{b}_core10m.tif",
                         dict(hrefs=[i.assets[b].href for i in items], aoi=AOI_CORE, res=10, dtype=np.uint16,
                              resampling=rs, nodata=0), 0, desc))
    return jobs


def run_jobs(jobs, workers=6):
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def one(job):
        path, kw, nodata, desc = job
        if path.exists():
            return f"skip {path.name}"
        arr, tr, cov = mosaic(**kw)
        save(path, arr, tr, nodata=nodata, desc=desc)
        return f"{path.name} coverage={cov:.2f}"

    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(one, j) for j in jobs]
        for f in as_completed(futs):
            try:
                print(f.result(), flush=True)
            except Exception as e:  # noqa: BLE001
                print("!! failed:", e, flush=True)


def do_jrc(cat):
    it = next(cat.search(collections=["jrc-gsw"], bbox=AOI_COUNTY).items())
    for name, aoi, res in [("core10m", AOI_CORE, 10), ("county30m", AOI_COUNTY, 30)]:
        for asset in ["occurrence", "seasonality"]:
            p = OUT / "jrc_gsw" / f"jrc_{asset}_{name}.tif"
            if p.exists():
                continue
            arr, tr, cov = mosaic([it.assets[asset].href], aoi, res, np.uint8, resampling=Resampling.nearest, nodata=255)
            save(p, arr, tr, nodata=255, desc=it.id)


def do_dem():
    tiles = sorted((ROOT / "data" / "raw" / "dem").glob("cop30_*.tif"))
    for name, aoi, res in [("core10m", AOI_CORE, 10), ("county30m", AOI_COUNTY, 30)]:
        p = OUT / "dem" / f"copdem30_{name}.tif"
        if p.exists():
            continue
        arr, tr, cov = mosaic([str(t) for t in tiles], aoi, res, np.float32, nodata=-9999)
        save(p, arr, tr, nodata=-9999, desc="Copernicus DEM GLO-30")


def do_pop():
    # 服务器不支持 Range 请求，需先整文件下载（约 922 MB）：
    # https://data.worldpop.org/GIS/Population/Global_2015_2030/R2025A/2025/CHN/v1/100m/constrained/chn_pop_2025_CN_100m_R2025A_v1.tif
    url = str(ROOT / "data" / "raw" / "pop" / "chn_pop_2025_CN_100m_R2025A_v1.tif")
    p = OUT / "pop" / "worldpop2025_constrained_county100m.tif"
    if p.exists():
        return
    # 人口是计数量：在原 100m 网格（EPSG:4326）上按窗口裁剪，不做重采样，避免总量失真
    from rasterio.windows import from_bounds
    with rasterio.open(url) as src:
        win = from_bounds(*AOI_COUNTY, transform=src.transform).round_offsets().round_lengths()
        arr = src.read(1, window=win)
        tr = src.window_transform(win)
        prof = dict(driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1, dtype=arr.dtype,
                    crs=src.crs, transform=tr, nodata=src.nodata, compress="deflate")
    p.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(p, "w", **prof) as d:
        d.write(arr, 1)
    a = arr[arr != prof["nodata"]] if prof["nodata"] is not None else arr
    print(f"  saved {p.relative_to(ROOT)} {arr.shape}, total pop in bbox = {a[a > 0].sum():,.0f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="dem,jrc,pop,s1,s2")
    jobs = ap.parse_args().only.split(",")
    os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
    os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "3")
    os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
    cat = catalog() if {"s1", "s2", "jrc"} & set(jobs) else None
    for j in jobs:
        print(f"===== {j}")
        {"s1": lambda: run_jobs(s1_jobs(cat)), "s2": lambda: run_jobs(s2_jobs(cat)), "jrc": lambda: do_jrc(cat),
         "dem": do_dem, "pop": do_pop}[j]()
