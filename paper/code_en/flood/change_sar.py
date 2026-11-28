"""Problem 3: General SAR change detection for GF-3C 07-08 (full core coverage, no same-track pre-event).

Pre-event reference is chosen per pixel by priority: GF-3B 06-03 (same GF-3 family) -> LT-1B 05-11
(cross-sensor, both linearly scaled to scene p75 = 103) -> no pre-event SAR. Method follows
flood/change_lt1b.py: 3x3 mean log-amplitude, EER threshold from JRC permanent water and pre-event
high vegetation, stable-vegetation offset, >= 3 dB flip, 0.5 ha MMU. Pixels without pre-event SAR
report only single-scene model output (seasonal dark zones not removed).

Usage: uv run python -m flood.change_sar [--post gf3c_0708]
Outputs: outputs/p3/change_<post>.tif (0 invalid, 1 persistent non-water, 2 persistent water, 3 new,
         4 receded, 5 uncertain), change_<post>_src.tif (1 GF-3B 06-03, 2 LT-1B 05-11, 3 no pre-SAR),
         transfer_<post>.csv.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import rasterio

from .change_lt1b import DROP, KM2, OUT, PROC, eer_threshold, logamp, mmu
from .data import ROOT

PRE_ORDER = ["gf3b_0603", "lt1b_0511"]


def detect(pre: str, post: str, ndvi, ndwi, vo, jrc):
    l0, v0 = logamp(pre)
    l1, v1 = logamp(post)
    V = v0 & v1 & vo
    d = l1 - l0
    off = float(np.median(d[V & (ndvi > 0.3) & (ndwi < 0)]))
    d -= off
    from scipy import ndimage as ndi
    pw = ndi.binary_erosion((jrc >= 90) & (jrc != 255), iterations=2)
    # Estimate thresholds on each scene's full valid extent (overlap may lack permanent water)
    perm1, land1 = pw & v1 & vo, v1 & vo & (ndvi > 0.4)
    t1, e1 = eer_threshold(l1, perm1, land1)
    perm0, land0 = pw & v0 & vo, v0 & vo & (ndvi > 0.4)
    if perm0.sum() >= 1000:
        t0, e0 = eer_threshold(l0, perm0, land0)
    else:                       # Insufficient pre-event water samples: shift post threshold by offset
        t0, e0 = t1 - off, float("nan")
    perm = perm1 | perm0
    W0, W1 = (l0 < t0) & V, (l1 < t1) & V
    G = mmu(~W0 & W1 & (d < -DROP))
    L = mmu(W0 & ~W1 & (d > DROP))
    info = dict(pre_scene=pre, offset=round(off, 3), thresh_pre=round(t0, 2), thresh_post=round(t1, 2),
                eer_pre=round(e0, 3), eer_post=round(e1, 3), perm_water_km2=round(perm.sum() * KM2, 1))
    return V, W0, W1, G, L, info


def main(post="gf3c_0708"):
    opt = rasterio.open(PROC / "opt_pre_core10m.tif").read().astype(np.float32)
    b, g, r, n = opt
    vo = opt.max(0) > 0
    ndwi = (g - n) / (g + n + 1e-6)
    ndvi = (n - r) / (n + r + 1e-6)
    jrc = rasterio.open(ROOT / "data" / "raw" / "hengzhou" / "jrc_gsw" / "jrc_occurrence_core10m.tif").read(1)
    shape = vo.shape
    cls = np.zeros(shape, np.uint8)
    src = np.zeros(shape, np.uint8)
    Bm = np.zeros(shape, bool); Tm = np.zeros(shape, bool); Gm = np.zeros(shape, bool); Lm = np.zeros(shape, bool)
    pp = rasterio.open(OUT / f"prob_{post}.tif").read(1)
    vpost = (pp != 255)
    infos = []
    for k, pre in enumerate(PRE_ORDER, start=1):
        V, W0, W1, G, L, info = detect(pre, post, ndvi, ndwi, vo, jrc)
        use = V & (src == 0)
        src[use] = k
        cls[use & ~W0 & ~W1] = 1
        cls[use & W0 & W1] = 2
        cls[use & G] = 3
        cls[use & L] = 4
        cls[use & (W0 != W1) & ~G & ~L] = 5
        Bm |= use & W0
        Tm |= use & ((W0 & ~L) | G)
        Gm |= use & G
        Lm |= use & L
        info["used_area_km2"] = round(use.sum() * KM2, 1)
        infos.append(info)
    none = vpost & vo & (src == 0)
    src[none] = 3
    prof = rasterio.open(PROC / f"sar_{post}_core10m.tif").profile | dict(dtype="uint8", nodata=0, compress="deflate")
    with rasterio.open(OUT / f"change_{post}.tif", "w", **prof) as o:
        o.write(cls, 1)
    with rasterio.open(OUT / f"change_{post}_src.tif", "w", **prof) as o:
        o.write(src, 1)

    M = vpost & (pp > 127)
    area = lambda m: m.sum() * KM2
    rows = []
    for k, name in ((1, "GF-3B 06-03 as pre-event"), (2, "LT-1B 05-11 as pre-event"), (3, "No pre-event SAR")):
        z = src == k
        rows.append(dict(region=name, valid_km2=area(z), pre_water_B_km2=area(Bm & z), post_water_T_km2=area(Tm & z),
                         new_G_km2=area(Gm & z), receded_L_km2=area(Lm & z),
                         net_change_km2=area(Tm & z) - area(Bm & z), G_minus_L_km2=area(Gm & z) - area(Lm & z),
                         model_new_km2=area(M & z), G_and_model_km2=area(Gm & M & z)))
    t = pd.DataFrame(rows)
    tot = t.drop(columns="region").sum()
    t = pd.concat([t, pd.DataFrame([dict(region="Total", **tot)])], ignore_index=True)
    t.to_csv(OUT / f"transfer_{post}.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(infos).to_string(index=False))
    print(t.round(1).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--post", default="gf3c_0708")
    main(ap.parse_args().post)
