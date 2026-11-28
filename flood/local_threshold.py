"""第2问补充：用少量目标区标注选局地阈值，分别检验"地图"和"面积"是否改善（GPT 审阅改进点 1）。

固定 C45 的跨湖概率图（C4：鄱阳+外部→洞庭；C5：洞庭+外部→鄱阳）。目标湖按 0.25° 空间块分 5 折：
每次取 2 折作校准区、3 折作评估区（5 种轮换），在校准区按预测占比分层抽 n=30 块瓦片（与 PPI 预算相同），
按纳入概率加权计算各阈值的 IoU 与面积偏差，在 IoU 不低于最优值 0.01 的阈值中选面积偏差最小者。
在评估区比较三种方案（每种都只用 30 块标注瓦片）：
  A 固定 0.5；B 局地阈值；C 固定 0.5 地图 + 分层 PPI 校正总面积（在评估区抽 30 块）。
运行：uv run python -m flood.local_threshold
输出：outputs/p2/local_threshold.csv（逐次）与 local_threshold_summary.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data
from .area_ppi import STRATA, strat_ppi
from .data import ROOT

RUNS = {"洞庭（C45）": "C4_ext_tex_t0_valext", "鄱阳（C45）": "C5_ext_tex_t1_valext"}
TAUS = np.arange(0.05, 0.951, 0.025)


def tile_hist(d, prob_path):
    """逐瓦片按概率分箱（256 箱）统计真值正类/负类面积（km²）。"""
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
    """阈值 tau 下逐瓦片 TP、FP、FN（km²）。prob 存为 uint8（×255），预测为 p > tau。"""
    b = int(np.floor(tau * 255))
    tp = h1[:, b + 1:].sum(1)
    fp = h0[:, b + 1:].sum(1)
    fn = h1[:, :b + 1].sum(1)
    return tp, fp, fn


def strat_sample(frac, n, rng):
    """按预测占比分层、按层规模比例分配（每层至少 3 块），返回 (样本下标, 权重)。"""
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
                for arm, t in (("A 固定0.5", 0.5), ("B 局地阈值", tau)):
                    tp, fp, fn = conf(h1[ie], h0[ie], t)
                    rows.append(dict(区域=name, 轮换=r, 方案=arm, 阈值=t, IoU=tp.sum() / (tp + fp + fn).sum(),
                                     FP_km2=fp.sum(), FN_km2=fn.sum(), 面积相对误差=(tp + fp).sum() / At - 1))
                # C：固定地图 + 分层 PPI（评估区内抽 30 块）
                est, _ = strat_ppi(tp5[ie] + fp5[ie], true[ie], frac5[ie], n, rng)
                rows.append(dict(区域=name, 轮换=r, 方案="C 固定图+分层PPI", 阈值=0.5,
                                 IoU=tp5[ie].sum() / (tp5[ie] + fp5[ie] + fn5[ie]).sum(),
                                 FP_km2=fp5[ie].sum(), FN_km2=fn5[ie].sum(), 面积相对误差=est / At - 1))
    df = pd.DataFrame(rows)
    out = ROOT / "outputs" / "p2"
    df.to_csv(out / "local_threshold.csv", index=False, encoding="utf-8-sig")
    df["绝对面积误差"] = df.面积相对误差.abs()
    sm = df.groupby(["区域", "方案"]).agg(阈值均值=("阈值", "mean"), 阈值sd=("阈值", "std"), IoU=("IoU", "mean"),
                                       FP_km2=("FP_km2", "mean"), FN_km2=("FN_km2", "mean"),
                                       平均面积误差=("面积相对误差", "mean"), 面积RMSE=("面积相对误差", lambda x: np.sqrt((x ** 2).mean())),
                                       平均绝对面积误差=("绝对面积误差", "mean")).reset_index()
    sm.to_csv(out / "local_threshold_summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print(sm.round(3).to_string(index=False))


if __name__ == "__main__":
    run()
