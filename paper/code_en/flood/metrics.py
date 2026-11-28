"""Problem 1 evaluation metrics: pixel-level accuracy, area error, and spatial overlap.

Area conventions:
  - Aggregate: treat all test tiles as one study area and compare total predicted vs. true area (km2).
  - Per-tile: absolute area error per tile; relative error is computed only on tiles with
    true area >= min_area to avoid blow-up on near-zero ground truth.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def confusion(pred: np.ndarray, y: np.ndarray, valid: np.ndarray | None = None):
    pred, y = pred.astype(bool), y.astype(bool)
    if valid is None:
        valid = np.ones_like(y, bool)
    ax = tuple(range(1, y.ndim))
    tp = (pred & y & valid).sum(ax)
    fp = (pred & ~y & valid).sum(ax)
    fn = (~pred & y & valid).sum(ax)
    tn = (~pred & ~y & valid).sum(ax)
    return tp, fp, fn, tn


def pixel_scores(tp, fp, fn, tn) -> dict:
    tp, fp, fn, tn = (float(np.sum(x)) for x in (tp, fp, fn, tn))
    n = tp + fp + fn + tn
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    oa = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n**2
    kappa = (oa - pe) / (1 - pe) if pe < 1 else 0.0
    return dict(OA=oa, Precision=p, Recall=r, F1=f1, IoU=iou, Kappa=kappa)


def evaluate(pred, y, valid, pix_area, min_area_km2: float = 0.01, prob=None) -> tuple[dict, pd.DataFrame]:
    """pred/y/valid: (N, H, W); pix_area: (N,) in m2; prob: optional (N, H, W) probabilities for soft area."""
    tp, fp, fn, tn = confusion(pred, y, valid)
    s = pixel_scores(tp, fp, fn, tn)
    k = pix_area / 1e6  # km2 / pixel
    a_true = (tp + fn) * k
    a_pred = (tp + fp) * k
    tile = pd.DataFrame(dict(A_true=a_true, A_pred=a_pred, FP_area=fp * k, FN_area=fn * k,
                             IoU=np.where(tp + fp + fn > 0, tp / np.maximum(tp + fp + fn, 1), 1.0)))
    tile["AE"] = (tile.A_pred - tile.A_true).abs()
    big = tile.A_true >= min_area_km2
    tile["RAE"] = np.where(big, tile.AE / tile.A_true.where(big, np.nan), np.nan)
    At, Ap = a_true.sum(), a_pred.sum()
    s.update(
        A_true_km2=At, A_pred_km2=Ap,
        AreaBias_km2=Ap - At, RelAreaErr_agg=(Ap - At) / At if At else np.nan,
        FP_area_km2=tile.FP_area.sum(), FN_area_km2=tile.FN_area.sum(),
        MAE_tile_km2=tile.AE.mean(), MedRAE_tile=np.nanmedian(tile.RAE), MeanRAE_tile=np.nanmean(tile.RAE),
        mIoU_tile=tile.IoU.mean(),
    )
    if prob is not None:
        s["A_soft_km2"] = float(((prob * valid).sum((1, 2)) * k).sum())
        s["RelAreaErr_soft"] = (s["A_soft_km2"] - At) / At if At else np.nan
    return s, tile


def boundary_f1(pred: np.ndarray, y: np.ndarray, tol: int = 2) -> float:
    """Mean per-tile boundary F-score measuring contour alignment."""
    from scipy import ndimage as ndi

    def edge(m):
        return m ^ ndi.binary_erosion(m)

    fs = []
    for p, t in zip(pred.astype(bool), y.astype(bool)):
        ep, et = edge(p), edge(t)
        if not ep.any() and not et.any():
            continue
        dt_t = ndi.distance_transform_edt(~et)
        dt_p = ndi.distance_transform_edt(~ep)
        prec = (dt_t[ep] <= tol).mean() if ep.any() else 0.0
        rec = (dt_p[et] <= tol).mean() if et.any() else 0.0
        fs.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(np.mean(fs)) if fs else np.nan
