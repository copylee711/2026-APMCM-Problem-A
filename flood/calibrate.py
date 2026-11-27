"""第1问后处理：多模型集成 + 交叉拟合保序校准 + 软面积。

1) 集成：对若干个使用同一套空间 5 折的 CV 概率图取平均（不同输入特征/种子的 U-Net、LightGBM）。
2) 保序校准（isotonic regression）：对第 k 折，只用其余 4 折的像元拟合"概率 → 真实淹没频率"的单调映射，
   再应用到第 k 折（交叉拟合，避免同一数据既拟合又评估）。
3) 面积两种口径：硬面积 = 概率 > 0.5 的像元面积；软面积 = Σ 校准后概率 × 像元面积。
   概率校准良好时软面积是无偏的，不受 0.5 阈值选择的影响。
运行：uv run python -m flood.calibrate outputs/p1_unet/a/prob_cv.npz outputs/p1_lgbm/b/prob_cv.npz ...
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
    row = dict(方法=name, F1=s["F1"], IoU=s["IoU"], 硬面积误差=s["RelAreaErr_agg"],
               软面积误差=s_soft.sum() / s["A_true_km2"] - 1, ECE=ece(prob[v][::5], d.label[v][::5]))
    for r in (0, 1):
        m = d.region == r
        row[f"F1_{data.REGION_NAMES[r]}"] = metrics.evaluate(pred[m], d.label[m], v[m], d.pix_area[m])[0]["F1"]
        row[f"软面积误差_{data.REGION_NAMES[r]}"] = s_soft[m].sum() / (d.label[m] & v[m]).sum((1, 2)).dot(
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
        rows.append(evaluate(k + " +保序校准", crossfit_isotonic(pr, d, folds, rng), d))
    ens = np.mean(list(probs.values()), 0)
    rows.append(evaluate(f"集成({len(probs)}个)", ens, d))
    ens_cal = crossfit_isotonic(ens, d, folds, rng)
    rows.append(evaluate(f"集成({len(probs)}个) +保序校准", ens_cal, d))
    df = pd.DataFrame(rows)
    out = ROOT / "outputs" / "p1_ensemble"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "calibration_summary.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(out / "prob_cv.npz", ids=d.ids, prob=(ens_cal * 255).astype(np.uint8))
    pd.set_option("display.width", 250)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
