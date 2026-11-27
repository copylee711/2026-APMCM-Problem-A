"""用高德逆地理编码（批量，每次20点）给村级 POI 标注所属乡镇，供 township_voronoi.py 使用。
输出：data/raw/amap/village_town_regeo.csv
"""
from pathlib import Path
import time, requests, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
AM = ROOT / "data" / "raw" / "amap"
KEY = dict(l.strip().split("=", 1) for l in (ROOT / ".env").read_text().splitlines() if "=" in l)["AMAP_KEY"]
gov = pd.read_csv(AM / "poi_政府.csv")
v = gov[gov["typecode"].astype(str).str.startswith("130106")].reset_index(drop=True)
towns, ads = [], []
for i in range(0, len(v), 20):
    chunk = v.iloc[i:i + 20]
    loc = "|".join(f"{a},{b}" for a, b in zip(chunk.lon_gcj02, chunk.lat_gcj02))
    for k in range(4):
        j = requests.get("https://restapi.amap.com/v3/geocode/regeo", params=dict(key=KEY, location=loc, batch="true"), timeout=20).json()
        if j.get("status") == "1": break
        time.sleep(1.5)
    for r in j["regeocodes"]:
        c = r["addressComponent"]
        towns.append(c.get("township") if isinstance(c.get("township"), str) else "")
        ads.append(c.get("district") if isinstance(c.get("district"), str) else "")
    time.sleep(0.3)
v["town_regeo"], v["district_regeo"] = towns, ads
v.to_csv(AM / "village_town_regeo.csv", index=False, encoding="utf-8-sig")
print(len(v), (v.district_regeo == "横州市").sum()); print(v[v.district_regeo == "横州市"].town_regeo.value_counts().to_string())
