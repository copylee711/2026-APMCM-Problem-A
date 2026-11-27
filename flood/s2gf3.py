"""Sen2GF3Floods 外部数据集（Chen et al. 2026，9 次国内洪水事件，21483 组 256×256 瓦片）。

文件命名与附件1相同：sentinel2/before_s2_i、gaofen3/after_gf3_hh_i（另有 hv）、label/label_i。
附件1 的鄱阳湖区很可能取自该数据集（南昌事件），所以必须先按坐标剔除与附件1重叠的瓦片，
否则"跨区测试"会因数据泄漏而虚高。

步骤：
  1) scan()：只读文件头，得到每个瓦片的左上角坐标 → data/cache/s2gf3_index.csv
  2) 按坐标聚成事件（经纬度 0.5° 连通），剔除与附件1任一瓦片外包框相交的瓦片
  3) build()：每个事件最多抽 PER_EVENT 个瓦片，写成 uint8 memmap（光学 4 + HH + 标签）
运行：uv run python -m flood.s2gf3
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from . import data
from .data import ROOT, _tile_pixel_area

SRC = ROOT / "data" / "raw" / "sen2gf3floods" / "Sen2GF3Floods"
IDX = ROOT / "data" / "cache" / "s2gf3_index.csv"
MM = ROOT / "data" / "cache" / "s2gf3"
PER_EVENT = 600
# 事件质心 → 名称（按 scan() 的聚类结果核对；郑州与鹤壁、北京与保定各连成一片）
EVENT_NAMES = {(114.1, 35.0): "郑州-鹤壁", (117.5, 32.0): "合肥", (113.3, 29.4): "洞庭湖区(含附件1)",
               (111.2, 23.5): "梧州", (116.4, 28.8): "鄱阳湖区(含附件1)", (116.4, 39.5): "北京-保定",
               (126.4, 45.8): "哈尔滨", (110.1, 25.3): "桂林"}
VAL_EVENT = "合肥"


def event_name(lon, lat):
    k = min(EVENT_NAMES, key=lambda c: (c[0] - lon) ** 2 + (c[1] - lat) ** 2)
    return EVENT_NAMES[k]


def scan() -> pd.DataFrame:
    rows = []
    for p in sorted((SRC / "label").glob("label_*.tif")):
        i = int(p.stem.split("_")[1])
        with rasterio.open(p) as d:
            t = d.transform
            rows.append(dict(i=i, lon=t.c, lat=t.f, dx=t.a, dy=-t.e, w=d.width, h=d.height))
    df = pd.DataFrame(rows).sort_values("i").reset_index(drop=True)
    df["lon1"] = df.lon + df.dx * df.w
    df["lat0"] = df.lat - df.dy * df.h
    # 事件聚类：0.5° 栅格连通分量
    g = np.stack([np.floor(df.lon / 0.5), np.floor(df.lat / 0.5)], 1).astype(int)
    cells = {tuple(c) for c in g}
    lab, k = {}, 0
    for c in cells:
        if c in lab:
            continue
        stack = [c]
        lab[c] = k
        while stack:
            x, y = stack.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    n = (x + dx, y + dy)
                    if n in cells and n not in lab:
                        lab[n] = k
                        stack.append(n)
        k += 1
    df["event"] = [lab[tuple(c)] for c in g]
    # 与附件1重叠
    a = data.load()
    ax0, ay1 = a.lon, a.lat
    ax1, ay0 = a.lon + 256 * 8.333e-5, a.lat - 256 * 8.333e-5   # 两者像元都是 8.333e-5°
    ov = np.zeros(len(df), bool)
    for j in range(0, len(df), 2000):
        s = df.iloc[j:j + 2000]
        hit = ((s.lon.values[:, None] < ax1) & (s.lon1.values[:, None] > ax0) &
               (s.lat0.values[:, None] < ay1) & (s.lat.values[:, None] > ay0))
        ov[j:j + 2000] = hit.any(1)
    df["overlap_att1"] = ov
    cen = df.groupby("event")[["lon", "lat"]].mean()
    df["event_name"] = df.event.map({e: event_name(*cen.loc[e]) for e in cen.index})
    IDX.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(IDX, index=False)
    return df


def build(seed: int = 0):
    df = pd.read_csv(IDX) if IDX.exists() else scan()
    rng = np.random.default_rng(seed)
    keep = []
    bad = set(df.event[df.overlap_att1])          # 整个事件剔除（相邻瓦片也有空间自相关）
    for e, g in df[~df.event.isin(bad)].groupby("event"):
        keep += list(rng.choice(g.i.values, min(PER_EVENT, len(g)), replace=False))
    sel = df.set_index("i").loc[sorted(keep)].reset_index()
    n = len(sel)
    MM.mkdir(parents=True, exist_ok=True)
    opt = np.lib.format.open_memmap(MM / "opt.npy", "w+", np.uint8, (n, 4, 256, 256))
    sar = np.lib.format.open_memmap(MM / "sar.npy", "w+", np.uint8, (n, 256, 256))
    lab = np.lib.format.open_memmap(MM / "label.npy", "w+", np.uint8, (n, 256, 256))
    pa = np.zeros(n)
    for k, i in enumerate(sel.i):
        with rasterio.open(SRC / "sentinel2" / f"before_s2_{i}.TIF") as d:
            opt[k] = d.read()[:4]
            pa[k] = _tile_pixel_area(d.transform, d.width, d.height)
        with rasterio.open(SRC / "gaofen3" / f"after_gf3_hh_{i}.TIF") as d:
            sar[k] = d.read(1)
        with rasterio.open(SRC / "label" / f"label_{i}.tif") as d:
            lab[k] = (d.read(1) > 0).astype(np.uint8)
    opt.flush(); sar.flush(); lab.flush()
    sel["pix_area"] = pa
    sel.to_csv(MM / "meta.csv", index=False)
    return sel


def load() -> data.Att1:
    """以附件1同样的结构返回（region 字段 = 100 + 事件编号，便于和附件1两区合并）。"""
    meta = pd.read_csv(MM / "meta.csv")
    opt = np.load(MM / "opt.npy", mmap_mode="r")
    sar = np.load(MM / "sar.npy", mmap_mode="r")
    lab = np.load(MM / "label.npy", mmap_mode="r")
    valid = (np.asarray(opt).max(1) > 0) & (np.asarray(sar) > 0)
    return data.Att1(ids=100000 + meta.i.values, opt=np.asarray(opt), sar=np.asarray(sar), label=np.asarray(lab),
                     valid=valid, lon=meta.lon.values, lat=meta.lat.values, pix_area=meta.pix_area.values,
                     region=100 + meta.event.values)


if __name__ == "__main__":
    df = scan()
    s = df.groupby(["event", "event_name"]).agg(n=("i", "size"), lon=("lon", "mean"), lat=("lat", "mean"),
                                i_min=("i", "min"), i_max=("i", "max"), overlap=("overlap_att1", "sum"))
    print(s.round(3).to_string())
    print("与附件1重叠瓦片：", int(df.overlap_att1.sum()))
