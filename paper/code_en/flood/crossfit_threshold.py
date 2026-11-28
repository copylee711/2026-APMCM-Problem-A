"""Problem 1: dual-objective area-IoU threshold selection via cross-fitting.

For each fold in 5-fold spatial CV, scan threshold tau in [0.2, 0.7] (step 0.025) on the other 4 folds,
pick the candidate with minimum aggregate area error among those within 0.005 of best IoU, and apply it
to the held-out fold. Report per-fold thresholds and combined F1 / IoU / area error vs. fixed 0.5.
Usage: uv run python -m flood.crossfit_threshold outputs/p1_unet/<exp>/prob_cv.npz
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from .local_threshold import conf, tile_hist

TAUS = np.arange(0.2, 0.701, 0.025)


def scores(tp, fp, fn, true):
    return dict(F1=2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum()), IoU=tp.sum() / (tp + fp + fn).sum(),
                area_err=(tp + fp).sum() / true.sum() - 1)


def main(path: Path):
    d = data.load()
    sel, h1, h0 = tile_hist(d, path)
    folds = data.kfold_blocks(d, k=5, seed=0)[sel]
    true = h1.sum(1)
    cache = {t: conf(h1, h0, t) for t in TAUS}
    taus = np.zeros(len(sel))
    rows = []
    for k in range(5):
        tr, te = folds != k, folds == k
        s = [(t, *scores(*(c[tr] for c in cache[t]), true[tr]).values()) for t in TAUS]
        b = np.array(s)
        cand = b[b[:, 2] >= b[:, 2].max() - 0.005]
        tau = cand[np.argmin(np.abs(cand[:, 3])), 0]
        taus[te] = tau
        rows.append(dict(fold=k, threshold=tau))
    tp = np.zeros(len(sel)); fp = np.zeros(len(sel)); fn = np.zeros(len(sel))
    for t in np.unique(taus):
        m = taus == t
        a, b_, c = conf(h1[m], h0[m], t)
        tp[m], fp[m], fn[m] = a, b_, c
    out = []
    for name, (a, b_, c) in (("fixed_0.5", conf(h1, h0, 0.5)), ("crossfit_threshold", (tp, fp, fn))):
        r = dict(method=name, region="both_lakes", **scores(a, b_, c, true))
        out.append(r)
        for reg in (0, 1):
            m = d.region[sel] == reg
            out.append(dict(method=name, region=data.REGION_NAMES[reg], **scores(a[m], b_[m], c[m], true[m])))
    df = pd.DataFrame(out)
    df.to_csv(path.parent / "crossfit_threshold.csv", index=False, encoding="utf-8-sig")
    print("Fold thresholds", [round(r["threshold"], 3) for r in rows])
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
