"""Problem 2: Four-level flood severity grading (by new inundated area A and flood
fraction r) with Monte Carlo misclassification probabilities.

1) Thresholds: Jenks natural breaks (k=4) on log10(r) over units with r > 0.1%, and
   likewise on log10(A); unit grade = max(grade_r, grade_A) (dual-indicator max).
   Bootstrap resampling evaluates breakpoint stability.
2) Misclassification probability: fit residual distributions (predicted -> true fraction)
   on a calibration set binned by predicted fraction (preserving systematic bias rather
   than assuming independent pixels), draw 2000 realizations per application unit to get
   class probabilities, and set p_mis = 1 - max_k P_k. Verify reliability on the
   application set against ground truth.
Run: uv run python -m flood.grading outputs/p1_unet/<exp>/prob_cv.npz
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from .area_ppi import tile_areas

LEVELS = ["Level I (Mild)", "Level II (Moderate)", "Level III (Severe)", "Level IV (Extreme)"]


def jenks(x: np.ndarray, k: int = 4) -> np.ndarray:
    """1D Jenks natural breaks via dynamic programming (O(k*n^2), quantile-compressed to <=400). Returns k-1 breaks."""
    x = np.sort(np.asarray(x, float))
    if len(x) > 400:
        x = np.quantile(x, np.linspace(0, 1, 400))
    n = len(x)
    cs, cs2 = np.concatenate([[0], np.cumsum(x)]), np.concatenate([[0], np.cumsum(x * x)])

    def ssd(i, j):  # Sum of squared deviations of x[i:j]
        s, s2, m = cs[j] - cs[i], cs2[j] - cs2[i], j - i
        return s2 - s * s / m
    cost = np.full((k + 1, n + 1), np.inf)
    arg = np.zeros((k + 1, n + 1), int)
    cost[0, 0] = 0
    for c in range(1, k + 1):
        for j in range(c, n + 1):
            best, bi = np.inf, 0
            for i in range(c - 1, j):
                v = cost[c - 1, i] + ssd(i, j)
                if v < best:
                    best, bi = v, i
            cost[c, j], arg[c, j] = best, bi
    cuts, j = [], n
    for c in range(k, 0, -1):
        i = arg[c, j]
        cuts.append(i)
        j = i
    cuts = sorted(cuts)[1:]
    return np.array([(x[i - 1] + x[i]) / 2 for i in cuts])


def level(v: np.ndarray, br: np.ndarray) -> np.ndarray:
    return np.searchsorted(br, v, side="right")


def grade(A, r, brA, brR):
    """Dual-indicator max. Units with r=0 and A=0 are assigned Level I (mild/minimal)."""
    return np.maximum(level(np.log10(np.maximum(r, 1e-6)), brR), level(np.log10(np.maximum(A, 1e-6)), brA))


def fit_thresholds(A, r, min_r=1e-3):
    m = r > min_r
    return jenks(np.log10(A[m])), jenks(np.log10(r[m]))


def bootstrap_breaks(A, r, B=300, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        s = rng.integers(0, len(r), len(r))
        _, brR = fit_thresholds(A[s], r[s])
        out.append(10 ** brR)
    return np.array(out)


def _logit(r, eps=1e-4):
    r = np.clip(r, eps, 1 - eps)
    return np.log(r / (1 - r))


def residual_model(r_pred_cal, r_true_cal, bins=(0, .01, .05, .2, .5, 1.01), space="add"):
    """Bin residuals by predicted fraction. space="add": true - pred; "logit": logit(true) - logit(pred)
    (more homoscedastic on bounded, right-skewed [0, 1] fractions)."""
    b = np.digitize(r_pred_cal, bins) - 1
    e = _logit(r_true_cal) - _logit(r_pred_cal) if space == "logit" else r_true_cal - r_pred_cal
    return bins, {i: e[b == i] for i in range(len(bins) - 1)}, space


def mc_probs(r_pred, area_unit, bins, res, brA, brR, n=2000, seed=0, space="add"):
    rng = np.random.default_rng(seed)
    b = np.digitize(r_pred, bins) - 1
    P = np.zeros((len(r_pred), 4))
    for i, (rp, au, bi) in enumerate(zip(r_pred, area_unit, b)):
        e = res.get(bi, np.zeros(1))
        if len(e) == 0:
            e = np.zeros(1)
        if space == "logit":
            z = _logit(np.array([rp]))[0] + rng.choice(e, n)
            rt = 1 / (1 + np.exp(-z))
            rt[rt < 2e-4] = 0          # Treat values near logit lower bound as zero inundation
        else:
            rt = np.clip(rp + rng.choice(e, n), 0, 1)
        lv = grade(rt * au, rt, brA, brR)
        P[i] = np.bincount(lv, minlength=4)[:4] / n
    return P


def evaluate_split(t, au, r_true, r_pred, cal, app, space, thr_from="cal"):
    """Fit breakpoints (when thr_from="cal") and residuals on cal; evaluate grading and reliability on app."""
    fit = cal if thr_from == "cal" else np.ones_like(cal)
    brA, brR = fit_thresholds(t["true"][fit], r_true[fit])
    L_true = grade(t["true"], r_true, brA, brR)
    L_pred = grade(t["pred"], r_pred, brA, brR)
    bins, res, _ = residual_model(r_pred[cal], r_true[cal], space=space)
    P = mc_probs(r_pred[app], au[app], bins, res, brA, brR, space=space)
    p_mis = 1 - P.max(1)
    mis = (P.argmax(1) != L_true[app]).astype(float)
    g = pd.cut(p_mis, [-0.01, 0.1, 0.3, 0.5, 1.0], labels=["<10%", "10-30%", "30-50%", ">50%"])
    rel = pd.DataFrame(dict(bin=g, p=p_mis, m=mis)).groupby("bin", observed=True).agg(
        n_units=("p", "size"), mean_pred_mis_prob=("p", "mean"), actual_mis_rate=("m", "mean"))
    return dict(point_acc=np.mean(L_pred[app] == L_true[app]), mc_acc=1 - mis.mean(),
                Brier=np.mean(np.sum((P - np.eye(4)[L_true[app]]) ** 2, 1)),
                mean_pred_mis_prob=p_mis.mean(), actual_mis_rate=mis.mean(),
                ece_mis=float(np.sum(rel.n_units / rel.n_units.sum() * (rel.mean_pred_mis_prob - rel.actual_mis_rate).abs()))), rel


def compare(prob_path: Path):
    """Compare residual space (add/logit) x break fit set (all/cal) x region (merged / single lake)."""
    t = tile_areas(prob_path)
    au = t["v"].sum((1, 2)) * t["k"]
    r_true = t["true"] / np.maximum(au, 1e-9)
    r_pred = t["pred"] / np.maximum(au, 1e-9)
    d = data.load()
    blk = data.spatial_blocks(d)[np.searchsorted(d.ids, t["ids"])]
    rows, rels = [], []
    for reg in (None, 0, 1):
        inr = np.ones(len(blk), bool) if reg is None else t["region"] == reg
        cal = inr & (blk % 2 == 0)
        app = inr & (blk % 2 == 1)
        for space in ("add", "logit"):
            for thr in ("all", "cal"):
                if reg is not None and thr == "all":
                    continue
                r, rel = evaluate_split(t, au, r_true, r_pred, cal, app, space, thr)
                tag = dict(region="Both Lakes" if reg is None else data.REGION_NAMES[reg], residual_space=space, break_fit=thr,
                           n_app_units=int(app.sum()))
                rows.append({**tag, **r})
                rels.append(rel.reset_index().assign(**tag))
    df = pd.DataFrame(rows)
    out = prob_path.parent
    df.to_csv(out / "grading_compare.csv", index=False, encoding="utf-8-sig")
    pd.concat(rels).to_csv(out / "grading_compare_reliability.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print(df.round(3).to_string(index=False))
    print(pd.concat(rels).round(3).to_string(index=False))


def run(prob_path: Path):
    t = tile_areas(prob_path)
    au = t["v"].sum((1, 2)) * t["k"]                      # Valid area per tile (km2)
    r_true = t["true"] / np.maximum(au, 1e-9)
    r_pred = t["pred"] / np.maximum(au, 1e-9)
    brA, brR = fit_thresholds(t["true"], r_true)
    bs = bootstrap_breaks(t["true"], r_true)
    print("Fraction breaks r:", np.round(10 ** brR, 4), " Bootstrap 95% CI:",
          [tuple(np.round(np.percentile(bs[:, j], [2.5, 97.5]), 4)) for j in range(3)])
    print("Area breaks A (km2):", np.round(10 ** brA, 3))
    L_true = grade(t["true"], r_true, brA, brR)
    L_pred = grade(t["pred"], r_pred, brA, brR)
    print("True grade counts:", np.bincount(L_true, minlength=4), " Pred grade counts:", np.bincount(L_pred, minlength=4))
    # Calibration/application split by alternating spatial blocks
    d = data.load()
    blk = data.spatial_blocks(d)[np.searchsorted(d.ids, t["ids"])]
    cal = blk % 2 == 0
    app = ~cal
    bins, res, _ = residual_model(r_pred[cal], r_true[cal])
    P = mc_probs(r_pred[app], au[app], bins, res, brA, brR)
    L_mc = P.argmax(1)
    p_mis = 1 - P.max(1)
    acc_point = np.mean(L_pred[app] == L_true[app])
    acc_mc = np.mean(L_mc == L_true[app])
    # Reliability: bin by predicted misclassification probability vs actual error rate
    g = pd.cut(p_mis, [-0.01, 0.1, 0.3, 0.5, 1.0], labels=["<10%", "10-30%", "30-50%", ">50%"])
    rel = pd.DataFrame(dict(bin=g, pred_mis_prob=p_mis, actual_mis=(L_mc != L_true[app]).astype(float))).groupby(
        "bin", observed=True).agg(n_units=("pred_mis_prob", "size"), mean_pred_mis_prob=("pred_mis_prob", "mean"),
                                  actual_mis_rate=("actual_mis", "mean"))
    brier = np.mean(np.sum((P - np.eye(4)[L_true[app]]) ** 2, 1))
    conf = pd.crosstab(pd.Series(L_true[app], name="true_level"), pd.Series(L_pred[app], name="pred_level"))
    out = prob_path.parent
    rel.to_csv(out / "grading_reliability.csv", encoding="utf-8-sig")
    conf.to_csv(out / "grading_confusion.csv", encoding="utf-8-sig")
    pd.DataFrame(dict(id=t["ids"][app], r_pred=r_pred[app], r_true=r_true[app], L_true=L_true[app],
                      L_pred=L_pred[app], p_mis=p_mis, **{f"P{j + 1}": P[:, j] for j in range(4)})).to_csv(
        out / "grading_tiles.csv", index=False, encoding="utf-8-sig")
    print(f"Application set ({app.sum()} tiles): point acc {acc_point:.3f}, MC mode acc {acc_mc:.3f}, "
          f"multiclass Brier {brier:.3f}, mean p_mis {p_mis.mean():.3f}")
    print(conf.to_string())
    print(rel.round(3).to_string())
    return dict(brR=10 ** brR, brA=10 ** brA, acc_point=acc_point, acc_mc=acc_mc, brier=brier)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "compare":
        compare(Path(sys.argv[1]))
    else:
        run(Path(sys.argv[1]))
