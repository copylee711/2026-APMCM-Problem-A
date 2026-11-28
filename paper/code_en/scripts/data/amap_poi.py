"""Fetch facility POIs within Hengzhou (Amap Web Service v5 polygon search) and convert GCJ-02 to WGS84.

Reads AMAP_KEY from .env in the project root (.env is excluded from git).
Uses an adaptive quadtree to bypass per-query result caps: cells reaching the limit split into 4 subcells.
Outputs: data/raw/amap/poi_<category>.csv and merged poi_all.geojson (WGS84).
Run: uv run python scripts/data/amap_poi.py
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

# Hengzhou county extent (OSM): 108.79-109.62E, 22.49-23.14N, slightly buffered; GCJ offset ~0.005 deg
BBOX = (108.76, 22.46, 109.66, 23.18)
CATS = {
    "medical": dict(types="090100|090200|090400|090500"),          # general/specialty hospitals, EMS, CDC
    "clinics": dict(types="090300"),                               # clinics (incl. village health posts)
    "schools": dict(types="141201|141202|141203|141204|141206"),   # universities/secondary/primary/kindergarten/vocational
    "government": dict(types="130104|130105|130106"),              # county/township/village committees
    "shelters": dict(keywords="shelter|emergency_shelter"),
    "fire_police": dict(types="130501|130504"),
    "sports_venues": dict(types="080100"),                         # candidate temporary shelters
}
PAGE_SIZE = 25
MAX_PAGES = 8          # at most 8 pages (200 items) per cell; split if full
calls = 0


def gcj2wgs(lng, lat):
    """GCJ-02 -> WGS84 (iterative inversion, error < 1 m)."""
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
        if j.get("infocode") in ("10021", "10014", "10019", "10020"):  # concurrency/QPS limit; wait and retry
            time.sleep(1.5 * (attempt + 1))
            continue
        raise RuntimeError(f"Amap API error: {j.get('info')} {j.get('infocode')}")
    raise RuntimeError("Failed after multiple retries")


def crawl(cell, params, depth=0):
    pois = []
    for page in range(1, MAX_PAGES + 1):
        got = query(cell, params, page)
        pois += got
        if len(got) < PAGE_SIZE:
            return pois
        time.sleep(0.25)
    # Full pages: split into 4 subcells and re-query
    x0, y0, x1, y1 = cell
    xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
    out = []
    for c in [(x0, y0, xm, ym), (xm, y0, x1, ym), (x0, ym, xm, y1), (xm, ym, x1, y1)]:
        out += crawl(c, params, depth + 1)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Initial 0.15 deg grid (6x5 cells)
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
        print(f"{cat}: {len(df)} records (adname=Hengzhou: {int((df.get('adname') == 'Hengzhou').sum()) if len(df) else 0}), total API calls: {calls}", flush=True)
    allp = pd.concat(frames, ignore_index=True)
    for r in allp.itertuples():
        feats.append(dict(type="Feature", geometry=dict(type="Point", coordinates=[r.lon_wgs84, r.lat_wgs84]),
                          properties=dict(category=r.category, name=r.name, type=r.type, typecode=r.typecode,
                                          adname=r.adname, address=r.address, id=r.id)))
    json.dump(dict(type="FeatureCollection", features=feats), open(OUT / "poi_all.geojson", "w", encoding="utf-8"),
              ensure_ascii=False)
    print(f"Done: {len(allp)} records, {calls} API calls")


if __name__ == "__main__":
    main()
