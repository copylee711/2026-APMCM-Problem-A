"""第2问补充：地形先验的决策级（后）融合，对照 B1 的早融合（DEM 直接作为网络输入，跨湖变差）。

输入：C45 三个种子的跨湖测试概率（C4_*：鄱阳+外部→洞庭；C5_*：洞庭+外部→鄱阳），都是样本外预测。
两种后融合，都不在测试湖区拟合任何参数：
  1) 固定规则：坡度 > 5° 处置零（与第3问吉林一号规则相同，事先设定）。
  2) 跨湖 log-odds 堆叠：logit(p') = w0 + w1·logit(p) + w2·rel1k + w3·rel3k + w4·slope，
     在"另一个湖"的样本外预测与标签上拟合逻辑回归，再用到本湖（洞庭的系数来自鄱阳，反之亦然）。
     另报只用 logit(p) 的重标定（无地形）作对照，区分"地形的作用"和"重新标定的作用"。
运行：uv run python -m flood.late_fusion   输出 outputs/p2/late_fusion.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from . import data, dem, metrics
from .data import ROOT

OUT = ROOT / "outputs" / "p2"
RUNS = {0: "C4_ext_tex_t0_valext", 1: "C5_ext_tex_t1_valext"}   # 测试湖区由瓦片编号判断


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def feats(lp, f, idx, terrain=True):
    cols = [lp]
    if terrain:
        cols += [np.clip(f["rel1k"][idx], 0, 50) / 10, np.clip(f["rel3k"][idx], 0, 80) / 10,
                 np.clip(f["slope"][idx], 0, 30) / 10]
    return np.stack([c.ravel() for c in cols], 1)


def main():
    d = data.load()
    f = dem.load()
    pos = {int(i): k for k, i in enumerate(d.ids)}
    rows, rng = [], np.random.default_rng(0)
    for s in (0, 1, 2):
        P = {}
        for key, run in RUNS.items():
            name = run if s == 0 else f"{run}_s{s}"
            z = np.load(OUT / name / "prob_test.npz")
            idx = np.array([pos[int(i)] for i in z["ids"]])
            P[int(d.region[idx[0]])] = (idx, z["prob"].astype(np.float32) / 255)
        fits = {}
        for r, (idx, p) in P.items():          # 在湖 r 的样本外预测上拟合，供另一湖使用
            v = d.valid[idx]
            lp = logit(p)
            sel = rng.choice(v.sum(), min(600_000, v.sum()), replace=False)
            y = d.label[idx][v][sel]
            for terr in (False, True):
                X = feats(lp, f, idx, terr)[v.ravel()][sel]
                fits[r, terr] = LogisticRegression(max_iter=500).fit(X, y)
        for r, (idx, p) in P.items():
            lab, v, pa = d.label[idx], d.valid[idx], d.pix_area[idx]
            other = 1 - r
            variants = {"C45": p > 0.5, "slope>5° mask": (p > 0.5) & (f["slope"][idx] <= 5)}
            for terr, nm in ((False, "cross-lake recalibration"), (True, "cross-lake terrain stacking")):
                X = feats(logit(p), f, idx, terr)
                q = fits[other, terr].predict_proba(X)[:, 1].reshape(p.shape)
                variants[nm] = q > 0.5
            for nm, pred in variants.items():
                m, _ = metrics.evaluate(pred, lab, v, pa)
                rows.append(dict(seed=s, test=data.REGION_NAMES[r], variant=nm, F1=m["F1"], IoU=m["IoU"],
                                 area_err=m["RelAreaErr_agg"]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "late_fusion.csv", index=False, encoding="utf-8-sig")
    g = df.groupby(["test", "variant"]).agg(F1=("F1", "mean"), F1_sd=("F1", "std"), IoU=("IoU", "mean"),
                                            area_err=("area_err", "mean")).round(3)
    print(g.to_string())
    a = df.assign(abs_err=df.area_err.abs()).groupby(["variant", "seed"]).agg(F1=("F1", "mean"), mae=("abs_err", "mean"))
    print(a.groupby("variant").agg(F1=("F1", "mean"), mean_abs_area_err=("mae", "mean")).round(3).to_string())


if __name__ == "__main__":
    main()
