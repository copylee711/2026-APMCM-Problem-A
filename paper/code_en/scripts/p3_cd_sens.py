"""Problem 3: sensitivity of same-track change detection to parameter choices (reviewer request).
Cross darkening/brightening thresholds of 2/3/4 dB for confirmed transitions with minimum patch sizes
of 0.25/0.5/1 ha. Report gain G, loss L, net gain G-L, and uncertain transition area. Use 310 labeled
points with stratified design weights to estimate user's and producer's accuracy for G and its mapped
area within the sampling frame at each setting. Other steps reuse flood/change_lt1b.py unchanged.
Run: uv run python scripts/p3_cd_sens.py   Output: outputs/p3/cd_sensitivity.csv
"""
import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage as ndi

from flood.change_lt1b import KM2, OUT, PROC, ROOT, eer_threshold, logamp, mmu

SMP = ROOT / "outputs" / "p3" / "samples"


def main():
    l0, v0 = logamp("lt1b_0511")
    l1, v1 = logamp("lt1b_0706")
    opt = rasterio.open(PROC / "opt_pre_core10m.tif").read().astype(np.float32)
    b, g, r, n = opt
    V = v0 & v1 & (opt.max(0) > 0)
    ndwi = (g - n) / (g + n + 1e-6)
    ndvi = (n - r) / (n + r + 1e-6)
    d = l1 - l0
    d = d - float(np.median(d[V & (ndvi > 0.3) & (ndwi < 0)]))
    jrc = rasterio.open(ROOT / "data" / "raw" / "hengzhou" / "jrc_gsw" / "jrc_occurrence_core10m.tif").read(1)
    perm = ndi.binary_erosion(V & (jrc >= 90) & (jrc != 255), iterations=2)
    land = V & (ndvi > 0.4)
    W0 = (l0 < eer_threshold(l0, perm, land)[0]) & V
    W1 = (l1 < eer_threshold(l1, perm, land)[0]) & V
    pts = pd.read_csv(SMP / "points.csv")
    if "substratum" not in pts:
        pts["substratum"] = pts["stratum"]
    pts = pts[pts["label"].isin([0, 1])].copy()
    # As in flood.p3_sampling.estimate, design weight = (sub)stratum area / valid sample count.
    Nh = np.where(pts["substratum"].isin([41, 42]), pts["substratum_pixels"], pts["stratum_pixels"]) * KM2
    pts["w"] = Nh / pts.groupby("substratum")["substratum"].transform("size")
    rr, cc, y, w = pts["row"].values, pts["col"].values, pts["label"].values.astype(float), pts["w"].values
    rows = []
    for db in (2.0, 3.0, 4.0):
        drop = np.log(10 ** (db / 20))
        for ha in (0.25, 0.5, 1.0):
            npx = int(round(ha * 100))
            G = mmu(~W0 & W1 & (d < -drop), npx)
            L = mmu(W0 & ~W1 & (d > drop), npx)
            U = V & (W0 != W1) & ~G & ~L
            g_s = G[rr, cc].astype(float)
            ua = (w * y * g_s).sum() / max((w * g_s).sum(), 1e-9)
            pa = (w * y * g_s).sum() / max((w * y).sum(), 1e-9)
            rows.append(dict(threshold_dB=db, min_patch_ha=ha, gain_G=G.sum() * KM2, loss_L=L.sum() * KM2,
                             net_gain=(G.sum() - L.sum()) * KM2, uncertain_transition=U.sum() * KM2, user_accuracy=ua, producer_accuracy=pa,
                             mapped_G_in_frame=(w * g_s).sum()))
    out = pd.DataFrame(rows).round(3)
    out.to_csv(OUT / "cd_sensitivity.csv", index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
