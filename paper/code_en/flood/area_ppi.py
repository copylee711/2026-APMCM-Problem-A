"""Problem 2: Calibrate inundated area using a small labeled target sample with 95% CIs.

Setting: models trained on a source region exhibit systematic area bias when transferred
(Problem 1 cross-region: -37% / +60%). At deployment, a small sample can be visually
interpreted in the target region and corrected with two statistical estimators:
  1) PPI (Prediction-Powered Inference, Angelopoulos et al., Science 2023): tile-level
     sampling, A_hat = sum_all(pred) + N * mean_sample(true - pred); variance comes
     only from the rectification term; PPI++ adds an optimal weight lambda (closer to
     1 when predictions correlate more strongly with ground truth).
  2) Olofsson stratified estimator (Olofsson et al., RSE 2014): pixel-level stratified
     sampling by predicted class, correcting area via the sample error matrix.
Repeated simulations treating the target region as unlabeled (drawing n samples) evaluate
bias, 95% CI coverage, and interval width.
Run: uv run python -m flood.area_ppi outputs/p2/<exp>/prob_test.npz
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import data


def tile_areas(prob_path: Path, thr: float = 0.5):
    d = data.load()
    z = np.load(prob_path)
    sel = np.searchsorted(d.ids, z["ids"])
    prob = z["prob"].astype(np.float32) / 255
    v = d.valid[sel]
    k = d.pix_area[sel] / 1e6
    y = d.label[sel].astype(bool) & v
    pred = (prob > thr) & v
    return dict(ids=d.ids[sel], region=d.region[sel], k=k, true=(y.sum((1, 2)) * k), pred=(pred.sum((1, 2)) * k),
                soft=((prob * v).sum((1, 2)) * k), y=y, p=pred, v=v)


def ppi(pred_all, pred_s, true_s, plus=True):
    """Return (estimate, SE, lambda). pred_all: all N units; pred_s/true_s: n sampled units."""
    N, n = len(pred_all), len(pred_s)
    lam = 1.0
    if plus and n > 2:
        c = np.cov(true_s, pred_s)
        # Optimal lambda (PPI++ closed-form mean estimator; full population predicted, so cov/var clipped to [0, 1])
        lam = float(np.clip(c[0, 1] / max(c[1, 1], 1e-12), 0, 1))
    est = lam * pred_all.sum() + N * np.mean(true_s - lam * pred_s)
    se = N * np.std(true_s - lam * pred_s, ddof=1) / np.sqrt(n) * np.sqrt(1 - n / N)   # Finite-population correction
    return est, se, lam


def ppi_boot(pred_all, pred_s, true_s, rng, B=1000):
    """Percentile bootstrap CI for PPI++ (Lu et al. 2025: more reliable than normal approx. at small n). Re-estimates lambda per draw."""
    N, n = len(pred_all), len(pred_s)
    idx = rng.integers(0, n, (B, n))
    ps, ts = pred_s[idx], true_s[idx]
    pc, tc = ps - ps.mean(1, keepdims=True), ts - ts.mean(1, keepdims=True)
    lam = np.clip((pc * tc).sum(1) / np.maximum((pc * pc).sum(1), 1e-12), 0, 1)
    est = lam * pred_all.sum() + N * (ts - lam[:, None] * ps).mean(1)
    return np.percentile(est, [2.5, 97.5])


STRATA = (-1, 1e-4, 0.05, 2.0)     # Stratify by predicted flood fraction: near-zero / low / high


def strat_ppi(pred_all, true_all, frac_all, n, rng):
    """Stratified PPI: stratify by predicted fraction with proportional allocation (min 3 per stratum).
    Avoids Neyman allocation: proxying residual SD by predicted-area SD starves the near-zero
    stratum under heavy omission (increasing RMSE in Dongting->Poyang). Returns (estimate, SE)."""
    h = np.digitize(frac_all, STRATA) - 1
    H = len(STRATA) - 1
    Nh = np.array([(h == k).sum() for k in range(H)])
    w = Nh.astype(float)
    nh = np.maximum(np.round(n * w / w.sum()).astype(int), np.minimum(3, Nh))
    nh = np.minimum(nh, Nh)
    est, var = 0.0, 0.0
    for k in range(H):
        if Nh[k] == 0:
            continue
        idk = np.flatnonzero(h == k)
        s = rng.choice(idk, nh[k], replace=False)
        r = true_all[s] - pred_all[s]
        est += pred_all[idk].sum() + Nh[k] * r.mean()
        if nh[k] > 1:
            var += Nh[k] ** 2 * r.var(ddof=1) / nh[k] * (1 - nh[k] / Nh[k])
    return est, np.sqrt(var)


def olofsson(p_all, y_all, v_all, k_all, n_pix, rng):
    """Pixel-level stratified estimator: strata = predicted flood / non-flood, proportional allocation (min 50 per stratum)."""
    flat_p = p_all[v_all]
    flat_y = y_all[v_all]
    flat_k = np.broadcast_to(k_all[:, None, None], p_all.shape)[v_all]
    W = np.array([flat_k[~flat_p].sum(), flat_k[flat_p].sum()])   # Stratum areas (km2)
    Atot = W.sum()
    w = W / Atot
    n_h = np.maximum((w * n_pix).astype(int), 50)
    est_frac, var = 0.0, 0.0
    for h, mask in enumerate([~flat_p, flat_p]):
        idx = np.flatnonzero(mask)
        s = rng.choice(idx, size=min(n_h[h], len(idx)), replace=False)
        ph = flat_y[s].mean()                      # True flood proportion in stratum h
        est_frac += w[h] * ph
        var += w[h] ** 2 * ph * (1 - ph) / max(len(s) - 1, 1)
    return est_frac * Atot, np.sqrt(var) * Atot


def experiment(prob_path: Path, reps: int = 500, seed: int = 0, key: str = "pred", region=None):
    """key: predicted area used by PPI ("pred"=0.5-threshold hard area, "soft"=probability-sum soft area).
    region: sample and estimate within a single lake region (simulating single-region deployment); None merges both."""
    t = tile_areas(prob_path)
    if region is not None:
        m = t["region"] == region
        t = {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(m) else v) for k, v in t.items()}
    t["pred_hard"] = t["pred"]
    t["pred"] = t[key]
    rng = np.random.default_rng(seed)
    A_true = t["true"].sum()
    A_pred = t["pred"].sum()
    rows = []
    N = len(t["true"])
    for n in (10, 20, 30, 50, 100):
        for method in ("PPI", "PPI++", "PPI++ Bootstrap", "Stratified PPI", "Sample-only"):
            ests, cover, widths = [], [], []
            for _ in range(reps):
                s = rng.choice(N, n, replace=False)
                if method == "PPI++ Bootstrap":
                    est, _, _ = ppi(t["pred"], t["pred"][s], t["true"][s], plus=True)
                    lo, hi = ppi_boot(t["pred"], t["pred"][s], t["true"][s], rng)
                    ests.append(est)
                    cover.append(lo <= A_true <= hi)
                    widths.append(hi - lo)
                    continue
                if method == "Stratified PPI":
                    est, se = strat_ppi(t["pred"], t["true"], t["pred"] / np.maximum(t["v"].sum((1, 2)) * t["k"], 1e-9),
                                        n, rng)
                elif method == "Sample-only":
                    est = N * t["true"][s].mean()
                    se = N * t["true"][s].std(ddof=1) / np.sqrt(n) * np.sqrt(1 - n / N)
                else:
                    est, se, _ = ppi(t["pred"], t["pred"][s], t["true"][s], plus=(method == "PPI++"))
                ests.append(est)
                cover.append(abs(est - A_true) <= 1.96 * se)
                widths.append(2 * 1.96 * se)
            ests = np.array(ests)
            rows.append(dict(unit="tile", sample_size=n, method=method, rel_bias=ests.mean() / A_true - 1,
                             rel_rmse=np.sqrt(np.mean((ests - A_true) ** 2)) / A_true,
                             coverage_95=np.mean(cover), rel_ci_halfwidth=np.mean(widths) / 2 / A_true))
    for n_pix in (500, 1000, 2000):
        ests, cover, widths = [], [], []
        for _ in range(reps // 5):
            est, se = olofsson(t["p"], t["y"], t["v"], t["k"], n_pix, rng)   # Pixel strata always use hard predictions
            ests.append(est)
            cover.append(abs(est - A_true) <= 1.96 * se)
            widths.append(2 * 1.96 * se)
        ests = np.array(ests)
        rows.append(dict(unit="pixel", sample_size=n_pix, method="Olofsson Stratified", rel_bias=ests.mean() / A_true - 1,
                         rel_rmse=np.sqrt(np.mean((ests - A_true) ** 2)) / A_true,
                         coverage_95=np.mean(cover), rel_ci_halfwidth=np.mean(widths) / 2 / A_true))
    df = pd.DataFrame(rows)
    head = dict(predictor=key, region=region, true_area_km2=A_true, direct_area_km2=A_pred,
                direct_rel_area_err=A_pred / A_true - 1, n_tiles=N)
    return head, df


if __name__ == "__main__":
    p = Path(sys.argv[1])
    pd.set_option("display.width", 200)
    allrows = []
    for region in (None, 0, 1):
        for key in ("pred", "soft"):
            try:
                head, df = experiment(p, key=key, region=region)
            except (ValueError, ZeroDivisionError, IndexError):   # Single-region test file lacks the other lake
                continue
            if not head.get("n_tiles"):
                continue
            df.insert(0, "region", "Both Lakes" if region is None else data.REGION_NAMES[region])
            df.insert(1, "predictor", "hard_area" if key == "pred" else "soft_area")
            df.insert(2, "direct_rel_area_err", head["direct_rel_area_err"])
            allrows.append(df)
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in head.items()})
    df = pd.concat(allrows)
    df.to_csv(p.parent / "area_correction.csv", index=False, encoding="utf-8-sig")
    print(df[df.sample_size.isin([30, 1000])].round(3).to_string(index=False))
