"""第1问：面积–IoU 双目标阈值（交叉拟合）。

对空间 5 折的每一折，只用其余 4 折扫描阈值 τ（0.2–0.7，步长 0.025），在 IoU 不低于最优值 −0.005 的候选里
取聚合面积误差最小者，再应用到本折。报告各折阈值与合并后的 F1 / IoU / 面积误差，并与固定 0.5 对比。
运行：uv run python -m flood.crossfit_threshold outputs/p1_unet/<实验>/prob_cv.npz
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
                面积误差=(tp + fp).sum() / true.sum() - 1)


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
        rows.append(dict(折=k, 阈值=tau))
    tp = np.zeros(len(sel)); fp = np.zeros(len(sel)); fn = np.zeros(len(sel))
    for t in np.unique(taus):
        m = taus == t
        a, b_, c = conf(h1[m], h0[m], t)
        tp[m], fp[m], fn[m] = a, b_, c
    out = []
    for name, (a, b_, c) in (("固定0.5", conf(h1, h0, 0.5)), ("交叉拟合阈值", (tp, fp, fn))):
        r = dict(方案=name, 区域="两湖", **scores(a, b_, c, true))
        out.append(r)
        for reg in (0, 1):
            m = d.region[sel] == reg
            out.append(dict(方案=name, 区域=data.REGION_NAMES[reg], **scores(a[m], b_[m], c[m], true[m])))
    df = pd.DataFrame(out)
    df.to_csv(path.parent / "crossfit_threshold.csv", index=False, encoding="utf-8-sig")
    print("各折阈值", [round(r["阈值"], 3) for r in rows])
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
