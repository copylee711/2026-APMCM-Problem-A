"""Problem 1 error attribution: how FP/FN across land covers affect new inundation area
estimates, plus key influencing factors.

Land-cover classes are derived solely from Attachment 1 pre-flood optical imagery (no
external data): KMeans clustering on (NDWI, NDVI, brightness), named by cluster centers.
Run: uv run python -m flood.error_analysis outputs/p1_unet/<exp>/prob_test.npz
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from sklearn.cluster import KMeans

from . import data
from .data import ROOT


def landcover(d: data.Att1, k: int = 6, seed: int = 0):
    idx = data.indices(d.opt)
    feats = np.stack([idx["ndwi"], idx["ndvi"], idx["bright"] / 255.0], -1)  # (N,H,W,3)
    v = d.valid
    sample = feats[v][:: 97]
    km = KMeans(k, n_init=5, random_state=seed).fit(sample)
    lab = np.full(v.shape, -1, np.int8)
    flat = feats[v]
    out = np.empty(len(flat), np.int8)
    for i in range(0, len(flat), 2_000_000):
        out[i:i + 2_000_000] = km.predict(flat[i:i + 2_000_000])
    lab[v] = out
    c = km.cluster_centers_
    names = {}
    order_w = np.argsort(-c[:, 0])
    names[order_w[0]] = "Pre-flood water"
    rest = [j for j in range(k) if j not in names]
    # Remaining clusters: highest NDVI -> dense veg; highest brightness -> bright/built-up; rest split by NDVI
    j = max(rest, key=lambda j: c[j, 1]); names[j] = "Dense vegetation"; rest.remove(j)
    j = max(rest, key=lambda j: c[j, 2]); names[j] = "Bright surface (bare farmland/built-up)"; rest.remove(j)
    if len(rest) >= 1:
        j = max(rest, key=lambda j: c[j, 0]); names[j] = "Wetland/paddy (moist)"; rest.remove(j)
    for j in sorted(rest, key=lambda j: -c[j, 1]):
        names[j] = "Cropland/sparse vegetation" if "Cropland/sparse vegetation" not in names.values() else "Bare/dry land"
    centers = pd.DataFrame(c, columns=["NDWI", "NDVI", "Bright"]).assign(name=[names[i] for i in range(k)])
    return lab, names, centers


def analyze(prob_path: Path, thr: float = 0.5):
    d = data.load()
    z = np.load(prob_path)
    sel = np.searchsorted(d.ids, z["ids"])
    prob = z["prob"].astype(np.float32) / 255.0
    pred = prob > thr
    y = d.label[sel].astype(bool)
    v = d.valid[sel]
    k_area = (d.pix_area[sel] / 1e6)[:, None, None]
    lab_all, names, centers = landcover(d)
    lab = lab_all[sel]
    out_dir = prob_path.parent
    print(centers.round(3).to_string())

    # 1) Land-cover breakdown: FP/FN areas and contribution to area bias
    rows = []
    A_true = float((y & v).astype(float).__mul__(k_area).sum())
    for j, nm in names.items():
        m = (lab == j) & v
        fp = float(((pred & ~y & m) * k_area).sum())
        fn = float(((~pred & y & m) * k_area).sum())
        tp = float(((pred & y & m) * k_area).sum())
        rows.append(dict(landcover=nm, area_share=float((m * k_area).sum()) / float((v * k_area).sum()),
                         true_flood_km2=tp + fn, fp_km2=fp, fn_km2=fn, net_bias_km2=fp - fn,
                         share_of_total_true=(fp - fn) / A_true, precision=tp / (tp + fp) if tp + fp else np.nan,
                         recall=tp / (tp + fn) if tp + fn else np.nan))
    lc = pd.DataFrame(rows).sort_values("net_bias_km2")
    lc.to_csv(out_dir / "error_by_landcover.csv", index=False, encoding="utf-8-sig")

    # 2) Boundary band vs interior: error share within a 3-pixel buffer of ground-truth edges
    edge = np.zeros_like(y)
    for i in range(len(y)):
        edge[i] = ndi.binary_dilation(y[i], iterations=3) & ~ndi.binary_erosion(y[i], iterations=3)
    rows = []
    for nm, m in [("Edge band (+/-3px)", edge & v), ("Interior", ~edge & v)]:
        rows.append(dict(zone=nm, fp_km2=float(((pred & ~y & m) * k_area).sum()),
                         fn_km2=float(((~pred & y & m) * k_area).sum())))
    eb = pd.DataFrame(rows)
    eb.to_csv(out_dir / "error_edge_vs_interior.csv", index=False, encoding="utf-8-sig")

    # 3) Tile-level factors: Spearman correlation and binned summary vs tile features
    idx = data.indices(d.opt[sel])
    tile = pd.DataFrame(dict(
        id=d.ids[sel], region=d.region[sel],
        true_fraction=(y & v).mean((1, 2)),
        pre_water_fraction=((idx["ndwi"] > 0) & v).mean((1, 2)),
        mean_ndvi=np.nanmean(np.where(v, idx["ndvi"], np.nan), (1, 2)),
        sar_median=[np.median(s[m]) for s, m in zip(d.sar[sel], v)],
        sar_cv=[s[m].std() / max(s[m].mean(), 1) for s, m in zip(d.sar[sel].astype(float), v)],
        edge_pixel_ratio=edge.mean((1, 2)),
        invalid_pixel_ratio=1 - v.mean((1, 2)),
    ))
    tile["area_err_km2"] = ((pred & v).sum((1, 2)) - (y & v).sum((1, 2))) * k_area[:, 0, 0]
    tile["abs_area_err_km2"] = tile["area_err_km2"].abs()
    tile["IoU"] = (pred & y & v).sum((1, 2)) / np.maximum(((pred | y) & v).sum((1, 2)), 1)
    tile.to_csv(out_dir / "tile_factors.csv", index=False, encoding="utf-8-sig")
    feats = ["true_fraction", "pre_water_fraction", "mean_ndvi", "sar_median", "sar_cv", "edge_pixel_ratio", "invalid_pixel_ratio"]
    corr = tile[feats + ["area_err_km2", "abs_area_err_km2", "IoU"]].corr("spearman").loc[feats, ["area_err_km2", "abs_area_err_km2", "IoU"]]
    corr.to_csv(out_dir / "factor_spearman.csv", encoding="utf-8-sig")
    tile["true_fraction_bin"] = pd.cut(tile["true_fraction"], [-0.01, 0.01, 0.05, 0.2, 0.5, 1.0],
                                       labels=["<1%", "1-5%", "5-20%", "20-50%", ">50%"])
    grp = tile.groupby("true_fraction_bin", observed=True).agg(n_tiles=("id", "size"), mean_iou=("IoU", "mean"),
                                                               total_area_err_km2=("area_err_km2", "sum"),
                                                               mean_abs_err_km2=("abs_area_err_km2", "mean"))
    grp.to_csv(out_dir / "error_by_flood_fraction.csv", encoding="utf-8-sig")

    pd.set_option("display.width", 220)
    print("\n== Error by land cover\n", lc.round(3).to_string(index=False))
    print("\n== Edge band vs interior\n", eb.round(3).to_string(index=False))
    print("\n== Factor Spearman correlations\n", corr.round(3).to_string())
    print("\n== Error by true flood fraction\n", grp.round(3).to_string())


if __name__ == "__main__":
    analyze(Path(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 0.5)
