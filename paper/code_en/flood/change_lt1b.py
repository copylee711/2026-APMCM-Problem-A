"""Problem 3: Same-track LT-1B change detection (05-11 pre-event -> 07-06 18:41 dam-breach day).

Outputs new inundation, receded water, and persistent water, and compares against the single-scene model.
Both scenes share satellite, orbit, and HH polarization with consistent geometry. Steps:
  1) 8-bit SAR (scaled to scene p75 via flood/hengzhou.py prep) -> 3x3 mean amplitude -> log-amplitude.
  2) Background offset: subtract median log-ratio on pre-event stable land (NDVI > 0.3 and NDWI < 0).
  3) Per-scene water threshold: equal-error-rate (EER) threshold between JRC permanent water
     (occurrence >= 90) and high-vegetation land (NDVI > 0.4); Otsu fails here.
  4) Transition classes (common valid domain): persistent non-water, persistent water, new gain G
     (non-water -> water and log-ratio < -DROP), recession L (water -> non-water and log-ratio > +DROP),
     filtering G and L patches < 0.5 ha; remaining flips are labeled uncertain and excluded from G/L.
     With B = pre-event water and T = post-event water (confirmed flips only), T - B = G - L.
  5) Comparison: single-scene model 07-06 (prob > 0.5), model difference (07-06 new and not 05-11),
     and change detection G.
  6) Independent check: post-event S2 (07-12/13) NDVI drop > 0.3 (silt/lodging flood trace).
Usage: uv run python -m flood.change_lt1b
Outputs: outputs/p3/change_lt1b.tif (0 invalid, 1 persistent non-water, 2 persistent water, 3 new,
         4 receded, 5 uncertain flip), transfer_lt1b.csv, change_lt1b_compare.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage as ndi

from .data import ROOT

PROC = ROOT / "data" / "proc" / "hengzhou"
OUT = ROOT / "outputs" / "p3"
DROP = np.log(10 ** (3 / 20))      # Confirm flip only when amplitude changes by >= 3 dB
KM2 = 100 / 1e6


def logamp(tag):
    s = rasterio.open(PROC / f"sar_{tag}_core10m.tif").read(1).astype(np.float32)
    v = s > 0
    m = ndi.uniform_filter(s, 3)
    n = ndi.uniform_filter(v.astype(np.float32), 3)
    a = np.where(n > 0.99, m / np.maximum(n, 1e-6), 0)
    return np.log(np.maximum(a, 1)), v & (n > 0.99)


MMU_PX = 50      # Minimum mapping unit 0.5 ha (50 10 m pixels) to remove paddy/pond speckle


def mmu(m, n=MMU_PX):
    lab, k = ndi.label(m, structure=np.ones((3, 3)))
    if k == 0:
        return m
    size = np.bincount(lab.ravel())
    keep = size >= n
    keep[0] = False
    return keep[lab]


def flood_trace(V):
    """Independent post-event optical check: S2 07-12/13 NDVI drop > 0.3 on cloud-free pixels.
    Returns (trace_mask, valid_mask) to evaluate credibility of new inundation classes."""
    S = ROOT / "data" / "raw" / "hengzhou" / "s2_l2a"
    rd = lambda t, b: rasterio.open(S / f"s2_{t}_{b}_core10m.tif").read(1).astype(np.float32)
    nd = lambda t: (rd(t, "B08") - rd(t, "B04")) / (rd(t, "B08") + rd(t, "B04") + 1e-6)
    scl = rasterio.open(S / "s2_post_SCL_core10m.tif").read(1)
    ok = V & np.isin(scl, [4, 5, 6, 7]) & (rd("post", "B04") > 0)
    return ok & (nd("pre") - nd("post") > 0.3), ok


def eer_threshold(x, water, land):
    """Threshold where water miss rate equals land false-alarm rate (water has lower log-amplitude)."""
    qs = np.linspace(x[water].min(), x[land].max(), 400)
    w, l_ = np.sort(x[water]), np.sort(x[land])
    miss = 1 - np.searchsorted(w, qs) / len(w)        # Fraction of water samples >= threshold
    fa = np.searchsorted(l_, qs) / len(l_)             # Fraction of land samples < threshold
    k = int(np.argmin(np.abs(miss - fa)))
    return float(qs[k]), float(miss[k])


def main():
    l0, v0 = logamp("lt1b_0511")
    l1, v1 = logamp("lt1b_0706")
    opt = rasterio.open(PROC / "opt_pre_core10m.tif").read().astype(np.float32)
    b, g, r, n = opt
    vo = opt.max(0) > 0
    ndwi = (g - n) / (g + n + 1e-6)
    ndvi = (n - r) / (n + r + 1e-6)
    V = v0 & v1 & vo
    d = l1 - l0
    stable = V & (ndvi > 0.3) & (ndwi < 0)
    off = float(np.median(d[stable]))
    d = d - off
    jrc = rasterio.open(ROOT / "data" / "raw" / "hengzhou" / "jrc_gsw" / "jrc_occurrence_core10m.tif").read(1)
    perm = V & (jrc >= 90) & (jrc != 255)
    perm = ndi.binary_erosion(perm, iterations=2)    # Remove mixed shoreline pixels
    land = V & (ndvi > 0.4)
    t0, e0 = eer_threshold(l0, perm, land)
    t1, e1 = eer_threshold(l1, perm, land)
    W0 = (l0 < t0) & V
    W1 = (l1 < t1) & V
    G = mmu(~W0 & W1 & (d < -DROP))
    L = mmu(W0 & ~W1 & (d > DROP))
    U = V & (W0 != W1) & ~G & ~L
    cls = np.zeros(V.shape, np.uint8)
    cls[V & ~W0 & ~W1] = 1
    cls[V & W0 & W1] = 2
    cls[G] = 3
    cls[L] = 4
    cls[U] = 5
    prof = rasterio.open(PROC / "sar_lt1b_0706_core10m.tif").profile | dict(dtype="uint8", nodata=0, compress="deflate")
    with rasterio.open(OUT / "change_lt1b.tif", "w", **prof) as o:
        o.write(cls, 1)

    Bm = W0
    Tm = (W0 & ~L) | G             # Post-event water: un-receded pre-event water + confirmed gain; uncertain keeps pre-event
    area = lambda m: m.sum() * KM2
    tab = pd.DataFrame([
        dict(item="Common valid area", km2=area(V)),
        dict(item="Pre-event water B (05-11)", km2=area(Bm)),
        dict(item="Post-event water T (07-06)", km2=area(Tm)),
        dict(item="Persistent water", km2=area(W0 & W1)),
        dict(item="New inundation G", km2=area(G)),
        dict(item="Receded water L", km2=area(L)),
        dict(item="Net change T - B", km2=area(Tm) - area(Bm)),
        dict(item="G - L (check)", km2=area(G) - area(L)),
        dict(item="Uncertain flips (excluded)", km2=area(U)),
        dict(item="New fraction of valid area", km2=area(G) / area(V)),
    ])
    tab.to_csv(OUT / "transfer_lt1b.csv", index=False, encoding="utf-8-sig")

    p0 = rasterio.open(OUT / "prob_lt1b_0511.tif").read(1)
    p1 = rasterio.open(OUT / "prob_lt1b_0706.tif").read(1)
    M1 = (p1 != 255) & (p1 > 127) & V
    M0 = (p0 != 255) & (p0 > 127) & V
    Md = M1 & ~M0
    cmp = pd.DataFrame([
        dict(item="Single-scene model 07-06 new", km2=area(M1)),
        dict(item="Model difference (07-06 new and not 05-11)", km2=area(Md)),
        dict(item="Change detection G", km2=area(G)),
        dict(item="G & single-scene model", km2=area(G & M1)),
        dict(item="G & model difference", km2=area(G & Md)),
        dict(item="Single-scene model only (not in G)", km2=area(M1 & ~G)),
        dict(item="  of which also predicted on 05-11", km2=area(M1 & ~G & M0)),
        dict(item="G only (missed by model)", km2=area(G & ~M1)),
        dict(item="  of which pre-event optical water (NDWI > 0)", km2=area(G & ~M1 & (ndwi > 0))),
    ])
    tr, ok = flood_trace(V)
    sets = {"G & single-scene model (agreement)": G & M1, "Single-scene model only": M1 & ~G,
            "Change detection G only": G & ~M1, "Neither predicted (background)": V & ~G & ~M1}
    cmp["post_valid_km2"] = np.nan
    cmp["flood_trace_fraction"] = np.nan
    extra = [dict(item=f"[Evidence] {k}", km2=area(m), post_valid_km2=area(m & ok),
                  flood_trace_fraction=(m & ok & tr).sum() / max((m & ok).sum(), 1)) for k, m in sets.items()]
    cmp = pd.concat([cmp, pd.DataFrame(extra)], ignore_index=True)
    cmp.to_csv(OUT / "change_lt1b_compare.csv", index=False, encoding="utf-8-sig")
    print(f"Background offset {off:+.3f} (log-amp); water threshold 05-11 {t0:.2f} (EER {e0:.3f}) / "
          f"07-06 {t1:.2f} ({e1:.3f}); permanent water samples {perm.sum() * KM2:.1f} km2")
    print(tab.round(3).to_string(index=False))
    print(cmp.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
