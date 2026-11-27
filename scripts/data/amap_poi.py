"""抓取横州市范围内的设施 POI（高德 Web 服务 v5 多边形搜索），坐标从 GCJ-02 转到 WGS84。

key 从项目根目录 .env 的 AMAP_KEY 读取（.env 不进仓库）。
为避开单次查询的结果上限，采用自适应四叉树：某格子结果数达到上限就再切成 4 格。
输出：data/raw/amap/poi_<类别>.csv 和合并后的 poi_all.geojson（WGS84）。
运行：uv run python scripts/data/amap_poi.py
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "raw" / "amap"
KEY = dict(l.strip().split("=", 1) for l in (ROOT / ".env").read_text().splitlines() if "=" in l)["AMAP_KEY"]

# 横州县界（OSM）范围 108.79–109.62E, 22.49–23.14N，外扩一点；GCJ 偏移约 0.005°
BBOX = (108.76, 22.46, 109.66, 23.18)
CATS = {
    "医疗": dict(types="090100|090200|090400|090500"),          # 综合医院/专科医院/急救中心/疾控
    "诊所卫生室": dict(types="090300"),                          # 诊所（含乡村卫生室）
    "学校": dict(types="141201|141202|141203|141204|141206"),    # 高校/中学/小学/幼儿园/职校
    "政府": dict(types="130104|130105|130106"),                  # 县级/乡镇级/乡镇以下（村委会）
    "避难场所": dict(keywords="避难场所|应急避难"),
    "消防公安": dict(types="130501|130504"),
    "体育场馆": dict(types="080100"),                            # 可作临时安置点
}
PAGE_SIZE = 25
MAX_PAGES = 8          # 单格最多翻 8 页（200 条），满了就切分
calls = 0


def gcj2wgs(lng, lat):
    """GCJ-02 → WGS84（迭代反解，误差 < 1 m）。"""
    def delta(lng, lat):
        a, ee = 6378245.0, 0.00669342162296594323
        x, y = lng - 105.0, lat - 35.0
        dlat = (-100 + 2 * x + 3 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * math.sqrt(abs(x))
                + (20 * math.sin(6 * x * math.pi) + 20 * math.sin(2 * x * math.pi)) * 2 / 3
                + (20 * math.sin(y * math.pi) + 40 * math.sin(y / 3 * math.pi)) * 2 / 3
                + (160 * math.sin(y / 12 * math.pi) + 320 * math.sin(y * math.pi / 30)) * 2 / 3)
        dlng = (300 + x + 2 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * math.sqrt(abs(x))
                + (20 * math.sin(6 * x * math.pi) + 20 * math.sin(2 * x * math.pi)) * 2 / 3
                + (20 * math.sin(x * math.pi) + 40 * math.sin(x / 3 * math.pi)) * 2 / 3
                + (150 * math.sin(x / 12 * math.pi) + 300 * math.sin(x / 30 * math.pi)) * 2 / 3)
        rad = lat / 180 * math.pi
        magic = 1 - ee * math.sin(rad) ** 2
        sm = math.sqrt(magic)
        dlat = dlat * 180 / ((a * (1 - ee)) / (magic * sm) * math.pi)
        dlng = dlng * 180 / (a / sm * math.cos(rad) * math.pi)
        return dlng, dlat
    wl, wa = lng, lat
    for _ in range(5):
        dl, da = delta(wl, wa)
        wl, wa = lng - dl, lat - da
    return wl, wa


def query(cell, params, page):
    global calls
    x0, y0, x1, y1 = cell
    p = dict(key=KEY, polygon=f"{x0:.6f},{y1:.6f}|{x1:.6f},{y0:.6f}", page_size=PAGE_SIZE,
             page_num=page, show_fields="business", **params)
    for attempt in range(4):
        r = requests.get("https://restapi.amap.com/v5/place/polygon", params=p, timeout=20)
        calls += 1
        j = r.json()
        if j.get("status") == "1":
            return j.get("pois", [])
        if j.get("infocode") in ("10021", "10014", "10019", "10020"):  # 并发/QPS 超限，稍等重试
            time.sleep(1.5 * (attempt + 1))
            continue
        raise RuntimeError(f"高德返回错误：{j.get('info')} {j.get('infocode')}")
    raise RuntimeError("重试多次仍失败")


def crawl(cell, params, depth=0):
    pois = []
    for page in range(1, MAX_PAGES + 1):
        got = query(cell, params, page)
        pois += got
        if len(got) < PAGE_SIZE:
            return pois
        time.sleep(0.25)
    # 满页：切 4 格重抓
    x0, y0, x1, y1 = cell
    xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
    out = []
    for c in [(x0, y0, xm, ym), (xm, y0, x1, ym), (x0, ym, xm, y1), (xm, ym, x1, y1)]:
        out += crawl(c, params, depth + 1)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # 初始网格 0.15°（6×5 格）
    step = 0.15
    cells = []
    x = BBOX[0]
    while x < BBOX[2]:
        y = BBOX[1]
        while y < BBOX[3]:
            cells.append((x, y, min(x + step, BBOX[2]), min(y + step, BBOX[3])))
            y += step
        x += step
    feats, frames = [], []
    for cat, params in CATS.items():
        rows = {}
        for c in cells:
            for p in crawl(c, params):
                rows[p["id"]] = p
        recs = []
        for p in rows.values():
            lng, lat = map(float, p["location"].split(","))
            wl, wa = gcj2wgs(lng, lat)
            recs.append(dict(category=cat, id=p["id"], name=p.get("name"), type=p.get("type"),
                             typecode=p.get("typecode"), adname=p.get("adname"), address=p.get("address"),
                             lon_wgs84=round(wl, 6), lat_wgs84=round(wa, 6), lon_gcj02=lng, lat_gcj02=lat))
        df = pd.DataFrame(recs)
        df.to_csv(OUT / f"poi_{cat}.csv", index=False, encoding="utf-8-sig")
        frames.append(df)
        print(f"{cat}: {len(df)} 条（其中 adname=横州市 {int((df.get('adname') == '横州市').sum()) if len(df) else 0}），累计调用 {calls} 次", flush=True)
    allp = pd.concat(frames, ignore_index=True)
    for r in allp.itertuples():
        feats.append(dict(type="Feature", geometry=dict(type="Point", coordinates=[r.lon_wgs84, r.lat_wgs84]),
                          properties=dict(category=r.category, name=r.name, type=r.type, typecode=r.typecode,
                                          adname=r.adname, address=r.address, id=r.id)))
    json.dump(dict(type="FeatureCollection", features=feats), open(OUT / "poi_all.geojson", "w", encoding="utf-8"),
              ensure_ascii=False)
    print(f"完成：{len(allp)} 条，接口调用 {calls} 次")


if __name__ == "__main__":
    main()
