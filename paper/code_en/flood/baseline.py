"""Problem 1 physical baselines: new flood = post-disaster low-backscatter SAR water - pre-disaster optical water.

M0  Unsupervised: per-tile Otsu(SAR) + global Otsu(NDWI)
M1  Calibrated thresholds: grid search (t_sar, t_ndwi, min_px) on training region, evaluate cross-region
Usage: uv run python -m flood.baseline
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu

from . import data, metrics
from .data import ROOT

OUT = ROOT / "outputs" / "p1_baseline"


def remove_small(mask: np.ndarray, min_px: int) -> np.ndarray:
    if min_px <= 1:
        return mask
    out = np.zeros_like(mask)
    for i, m in enumerate(mask):
        lab, n = ndi.label(m)
        if n == 0:
            continue
        sizes = np.bincount(lab.ravel())
        keep = sizes >= min_px
        keep[0] = False
        out[i] = keep[lab]
    return out


def predict(sar, ndwi, valid, t_sar, t_ndwi, min_px=0, sar_smooth=0):
    s = sar.astype(np.float32)
    if sar_smooth:
        s = ndi.uniform_filter(s, size=(1, sar_smooth, sar_smooth))
    t_sar = np.asarray(t_sar, np.float32).reshape(-1, 1, 1) if np.ndim(t_sar) else t_sar
    water_post = s < t_sar
    water_pre = ndwi > t_ndwi
    new = water_post & ~water_pre & valid
    return remove_small(new, min_px)


def otsu_per_tile(sar, valid):
    ts = []
    for s, v in zip(sar, valid):
        x = s[v]
        ts.append(threshold_otsu(x) if x.size and x.min() != x.max() else 0)
    return np.array(ts, np.float32)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    d = data.load()
    ndwi = data.indices(d.opt)["ndwi"]
    rows = []

    # ---------- M0: Unsupervised ----------
    t_sar = otsu_per_tile(d.sar, d.valid)
    t_ndwi = threshold_otsu(ndwi[d.valid][::50])
    pred = predict(d.sar, ndwi, d.valid, t_sar, t_ndwi)
    for r in (0, 1):
        m = d.region == r
        s, _ = metrics.evaluate(pred[m], d.label[m], d.valid[m], d.pix_area[m])
        rows.append(dict(model="M0 Otsu", test=data.REGION_NAMES[r], **s))
    print(f"M0 global NDWI Otsu threshold = {t_ndwi:.3f}")

    # ---------- M1: Cross-region calibrated thresholds ----------
    grid_sar = np.arange(30, 111, 5)
    grid_ndwi = np.arange(-0.3, 0.41, 0.05)
    grid_min = [0, 10, 30]
    best_params = {}
    for tr in (0, 1):
        te = 1 - tr
        mtr = d.region == tr
        # Subsample training tiles (1 in 3) for faster grid search
        idx = np.where(mtr)[0][::3]
        best = None
        for ts in grid_sar:
            for tn in grid_ndwi:
                p = predict(d.sar[idx], ndwi[idx], d.valid[idx], ts, tn)
                for mp in grid_min:
                    pp = remove_small(p, mp) if mp else p
                    s, _ = metrics.evaluate(pp, d.label[idx], d.valid[idx], d.pix_area[idx])
                    # Objective: high F1 with low aggregate area error
                    score = s["F1"] - 0.5 * abs(s["RelAreaErr_agg"])
                    if best is None or score > best[0]:
                        best = (score, ts, tn, mp)
        _, ts, tn, mp = best
        best_params[data.REGION_NAMES[tr]] = dict(t_sar=float(ts), t_ndwi=float(tn), min_px=mp)
        mte = d.region == te
        p = predict(d.sar[mte], ndwi[mte], d.valid[mte], ts, tn, mp)
        s, tile = metrics.evaluate(p, d.label[mte], d.valid[mte], d.pix_area[mte])
        s["BoundaryF1"] = metrics.boundary_f1(p[::3], d.label[mte][::3])
        rows.append(dict(model="M1 calibrated", train=data.REGION_NAMES[tr], test=data.REGION_NAMES[te], **s))
        tile.insert(0, "id", d.ids[mte])
        tile.to_csv(OUT / f"tiles_M1_train{tr}_test{te}.csv", index=False)
        print(f"M1 train={data.REGION_NAMES[tr]} best t_sar={ts} t_ndwi={tn:.2f} min_px={mp}")

    # ---------- M2: Calibrated thresholds after SAR normalization (tile vs scene) ----------
    grid_rel = np.arange(10, 81, 5)
    for norm in ("tile", "scene"):
      sar_rel = (data.sar_normalized(d, norm) * 100).astype(np.float32)  # percentage
      for tr in (0, 1):
          te = 1 - tr
          idx = np.where(d.region == tr)[0][::3]
          best = None
          for ts in grid_rel:
              for tn in grid_ndwi:
                  p = predict(sar_rel[idx], ndwi[idx], d.valid[idx], ts, tn)
                  for mp in grid_min:
                      pp = remove_small(p, mp) if mp else p
                      s, _ = metrics.evaluate(pp, d.label[idx], d.valid[idx], d.pix_area[idx])
                      score = s["F1"] - 0.5 * abs(s["RelAreaErr_agg"])
                      if best is None or score > best[0]:
                          best = (score, ts, tn, mp)
          _, ts, tn, mp = best
          best_params[f"M2{norm}_" + data.REGION_NAMES[tr]] = dict(t_rel=float(ts), t_ndwi=float(tn), min_px=mp)
          mte = d.region == te
          p = predict(sar_rel[mte], ndwi[mte], d.valid[mte], ts, tn, mp)
          s, tile = metrics.evaluate(p, d.label[mte], d.valid[mte], d.pix_area[mte])
          s["BoundaryF1"] = metrics.boundary_f1(p[::3], d.label[mte][::3])
          rows.append(dict(model=f"M2 {norm}-norm calibrated", train=data.REGION_NAMES[tr], test=data.REGION_NAMES[te], **s))
          tile.insert(0, "id", d.ids[mte])
          tile.to_csv(OUT / f"tiles_M2{norm}_train{tr}_test{te}.csv", index=False)
          print(f"M2 train={data.REGION_NAMES[tr]} best t_rel={ts}% t_ndwi={tn:.2f} min_px={mp}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary.csv", index=False)
    json.dump(best_params, open(OUT / "best_params.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    cols = ["model", "train", "test", "F1", "IoU", "Precision", "Recall", "Kappa", "A_true_km2", "A_pred_km2",
            "RelAreaErr_agg", "MAE_tile_km2", "MedRAE_tile", "mIoU_tile", "BoundaryF1"]
    pd.set_option("display.width", 250)
    print(df.reindex(columns=cols).round(3).to_string(index=False))


if __name__ == "__main__":
    run()
