"""Problem 1 post-processing: multi-model ensemble + cross-fitted isotonic calibration + soft area.

1) Ensemble: average CV probability maps from models sharing the same 5-fold spatial split
   (U-Net and LightGBM across features/seeds).
2) Isotonic calibration: for fold k, fit a monotone mapping (prob -> empirical flood rate)
   on the other 4 folds only, then apply to fold k (cross-fitting prevents leakage).
3) Area definitions: hard area = pixels with prob > 0.5; soft area = sum(calibrated_prob * pix_area).
   Well-calibrated probabilities yield unbiased soft area independent of the 0.5 cutoff.
Run: uv run python -m flood.calibrate outputs/p1_unet/a/prob_cv.npz outputs/p1_lgbm/b/prob_cv.npz ...
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from . import data, metrics
from .data import ROOT


def ece(p, y, bins=15):
    b = np.minimum((p * bins).astype(int), bins - 1)
    n = np.bincount(b, minlength=bins)
    conf = np.bincount(b, p, minlength=bins) / np.maximum(n, 1)
    acc = np.bincount(b, y, minlength=bins) / np.maximum(n, 1)
    return float(np.sum(n / n.sum() * np.abs(conf - acc)))


def crossfit_isotonic(prob, d, folds, rng, n_fit=400_000):
    out = np.zeros_like(prob)
    for f in np.unique(folds):
        tr = np.flatnonzero(folds != f)
        pv = prob[tr][d.valid[tr]]
        yv = d.label[tr][d.valid[tr]]
        s = rng.choice(len(pv), min(n_fit, len(pv)), replace=False)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pv[s], yv[s])
        te = folds == f
        out[te] = iso.predict(prob[te].ravel()).reshape(prob[te].shape)
    return out


def evaluate(name, prob, d):
    pred = prob > 0.5
    s, _ = metrics.evaluate(pred, d.label, d.valid, d.pix_area, prob=prob)
    v = d.valid
    s_soft = (prob * v).sum((1, 2)) * d.pix_area / 1e6
    row = dict(method=name, F1=s["F1"], IoU=s["IoU"], hard_area_err=s["RelAreaErr_agg"],
               soft_area_err=s_soft.sum() / s["A_true_km2"] - 1, ECE=ece(prob[v][::5], d.label[v][::5]))
    for r in (0, 1):
        m = d.region == r
        row[f"F1_{data.REGION_NAMES[r]}"] = metrics.evaluate(pred[m], d.label[m], v[m], d.pix_area[m])[0]["F1"]
        row[f"soft_area_err_{data.REGION_NAMES[r]}"] = s_soft[m].sum() / (d.label[m] & v[m]).sum((1, 2)).dot(
            d.pix_area[m] / 1e6) - 1
    return row


def main(paths):
    d = data.load()
    folds = data.kfold_blocks(d, k=5, seed=0)
    rng = np.random.default_rng(0)
    probs = {}
    for p in paths:
        z = np.load(p)
        assert np.array_equal(z["ids"], d.ids), p
        probs[Path(p).parent.name] = z["prob"].astype(np.float32) / 255
    rows = []
    for k, pr in probs.items():
        rows.append(evaluate(k, pr, d))
        rows.append(evaluate(k + " +isotonic", crossfit_isotonic(pr, d, folds, rng), d))
    ens = np.mean(list(probs.values()), 0)
    rows.append(evaluate(f"Ensemble({len(probs)})", ens, d))
    ens_cal = crossfit_isotonic(ens, d, folds, rng)
    rows.append(evaluate(f"Ensemble({len(probs)}) +isotonic", ens_cal, d))
    df = pd.DataFrame(rows)
    out = ROOT / "outputs" / "p1_ensemble"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "calibration_summary.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(out / "prob_cv.npz", ids=d.ids, prob=(ens_cal * 255).astype(np.uint8))
    pd.set_option("display.width", 250)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
