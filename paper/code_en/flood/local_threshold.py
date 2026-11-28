"""Problem 2 supplement: select a local threshold from a small target-region sample and
test separately whether map accuracy and area estimation improve.

Uses fixed C45 cross-lake probability maps (C4: Poyang+ext->Dongting; C5: Dongting+ext->Poyang).
Each target lake is split into 5 folds by 0.25-deg spatial blocks: 2 folds calibrate and
3 folds evaluate (5 rotations). In the calibration split, draw n=30 stratified tiles
(matching the PPI budget), compute inclusion-weighted IoU and area bias across thresholds,
and pick the minimum-bias threshold within 0.01 of the best IoU. Compare three arms on the
evaluation split (each using 30 labeled tiles):
  A Fixed 0.5; B Local threshold; C Fixed 0.5 map + Stratified PPI (30 tiles in eval split).
Run: uv run python -m flood.local_threshold
Outputs: outputs/p2/local_threshold.csv (per run) and local_threshold_summary.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data
from .area_ppi import STRATA, strat_ppi
from .data import ROOT

RUNS = {"Dongting (C45)": "C4_ext_tex_t0_valext", "Poyang (C45)": "C5_ext_tex_t1_valext"}
TAUS = np.arange(0.05, 0.951, 0.025)


def tile_hist(d, prob_path):
    """Per-tile 256-bin probability histograms of true positive/negative area (km2)."""
    z = np.load(prob_path)
    sel = np.searchsorted(d.ids, z["ids"])
    k = d.pix_area[sel] / 1e6
    n = len(sel)
    h1 = np.zeros((n, 256))
    h0 = np.zeros((n, 256))
    for i, j in enumerate(sel):
        p = z["prob"][i][d.valid[j]]
        y = d.label[j][d.valid[j]] > 0
        h1[i] = np.bincount(p[y], minlength=256) * k[i]
        h0[i] = np.bincount(p[~y], minlength=256) * k[i]
    return sel, h1, h0


def conf(h1, h0, tau):
    """Per-tile TP, FP, FN (km2) at threshold tau. prob is uint8 (*255); predict p > tau."""
    b = int(np.floor(tau * 255))
    tp = h1[:, b + 1:].sum(1)
    fp = h0[:, b + 1:].sum(1)
    fn = h1[:, :b + 1].sum(1)
    return tp, fp, fn


def strat_sample(frac, n, rng):
    """Proportional stratified sampling by predicted fraction (min 3 per stratum); returns (indices, weights)."""
    h = np.digitize(frac, STRATA) - 1
    idx, w = [], []
    Nh = np.array([(h == k).sum() for k in range(len(STRATA) - 1)])
    nh = np.minimum(np.maximum(np.round(n * Nh / Nh.sum()).astype(int), np.minimum(3, Nh)), Nh)
    for k in range(len(Nh)):
        if nh[k] == 0:
            continue
        s = rng.choice(np.flatnonzero(h == k), nh[k], replace=False)
        idx += list(s)
        w += [Nh[k] / nh[k]] * nh[k]
    return np.array(idx), np.array(w)


def run(n=30, reps_per_fold=40, seed=0):
    d = data.load()
    folds = data.kfold_blocks(d, k=5, seed=0)
    rng = np.random.default_rng(seed)
    rows = []
    for name, run_dir in RUNS.items():
        sel, h1, h0 = tile_hist(d, ROOT / "outputs" / "p2" / run_dir / "prob_test.npz")
        f = folds[sel]
        tp5, fp5, fn5 = conf(h1, h0, 0.5)
        tot = h1.sum(1) + h0.sum(1)
        frac5 = (tp5 + fp5) / np.maximum(tot, 1e-9)
        true = h1.sum(1)
        cache = {t: conf(h1, h0, t) for t in TAUS}
        for r in range(5):
            cal = np.isin(f, [r, (r + 1) % 5])
            ev = ~cal
            ic, ie = np.flatnonzero(cal), np.flatnonzero(ev)
            for _ in range(reps_per_fold):
                s, w = strat_sample(frac5[ic], n, rng)
                s = ic[s]
                best = []
                for t in TAUS:
                    tp, fp, fn = cache[t]
                    iou = (w * tp[s]).sum() / max((w * (tp[s] + fp[s] + fn[s])).sum(), 1e-9)
                    bias = (w * (tp[s] + fp[s] - true[s])).sum() / max((w * true[s]).sum(), 1e-9)
                    best.append((t, iou, bias))
                b = np.array(best)
                cand = b[b[:, 1] >= b[:, 1].max() - 0.01]
                tau = cand[np.argmin(np.abs(cand[:, 2])), 0]
                At = true[ie].sum()
                for arm, t in (("A Fixed 0.5", 0.5), ("B Local threshold", tau)):
                    tp, fp, fn = conf(h1[ie], h0[ie], t)
                    rows.append(dict(region=name, split=r, arm=arm, threshold=t, IoU=tp.sum() / (tp + fp + fn).sum(),
                                     FP_km2=fp.sum(), FN_km2=fn.sum(), rel_area_err=(tp + fp).sum() / At - 1))
                # C: fixed map + Stratified PPI (30 tiles in eval split)
                est, _ = strat_ppi(tp5[ie] + fp5[ie], true[ie], frac5[ie], n, rng)
                rows.append(dict(region=name, split=r, arm="C Fixed map + Stratified PPI", threshold=0.5,
                                 IoU=tp5[ie].sum() / (tp5[ie] + fp5[ie] + fn5[ie]).sum(),
                                 FP_km2=fp5[ie].sum(), FN_km2=fn5[ie].sum(), rel_area_err=est / At - 1))
    df = pd.DataFrame(rows)
    out = ROOT / "outputs" / "p2"
    df.to_csv(out / "local_threshold.csv", index=False, encoding="utf-8-sig")
    df["abs_area_err"] = df.rel_area_err.abs()
    sm = df.groupby(["region", "arm"]).agg(thr_mean=("threshold", "mean"), thr_sd=("threshold", "std"), IoU=("IoU", "mean"),
                                           FP_km2=("FP_km2", "mean"), FN_km2=("FN_km2", "mean"),
                                           mean_area_err=("rel_area_err", "mean"), area_rmse=("rel_area_err", lambda x: np.sqrt((x ** 2).mean())),
                                           mean_abs_area_err=("abs_area_err", "mean")).reset_index()
    sm.to_csv(out / "local_threshold_summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print(sm.round(3).to_string(index=False))


if __name__ == "__main__":
    run()
