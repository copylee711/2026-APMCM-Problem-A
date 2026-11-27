"""第2问：洪涝强度四级分级（按新增淹没面积 A 与淹没占比 r），并用蒙特卡洛给出误分概率。

1) 阈值：对评估单元真值占比 log10(r) 做 Jenks 自然断点（k=4，只用 r>0.1% 的单元），
   面积阈值同理（对 A 做断点）；单元等级 = max(按 r 的等级, 按 A 的等级)（双指标取高）。
   用自助法（重抽单元 1000 次）检验断点稳定性。
2) 误分概率：在"校准集"上统计 预测占比→真值占比 的残差分布（按预测占比分箱，保留系统偏差，
   不按像元独立抽样），对"应用集"每个单元抽 2000 次可能的真值，得到各等级概率；
   误分概率 = 1 − 最可能等级的概率。用应用集真值检验这些概率是否可信（可靠性）。
运行：uv run python -m flood.grading outputs/p1_unet/<实验>/prob_cv.npz
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from .area_ppi import tile_areas

LEVELS = ["Ⅰ级(轻度)", "Ⅱ级(中度)", "Ⅲ级(重度)", "Ⅳ级(特重)"]


def jenks(x: np.ndarray, k: int = 4) -> np.ndarray:
    """一维 Jenks 自然断点（动态规划，O(k·n²)，n 先分位数压缩到 ≤400）。返回 k−1 个内部断点。"""
    x = np.sort(np.asarray(x, float))
    if len(x) > 400:
        x = np.quantile(x, np.linspace(0, 1, 400))
    n = len(x)
    cs, cs2 = np.concatenate([[0], np.cumsum(x)]), np.concatenate([[0], np.cumsum(x * x)])

    def ssd(i, j):  # x[i:j] 的离差平方和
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
    """双指标取高。r、A 均为 0 的单元记为 Ⅰ级（轻度/无明显淹没）。"""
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


def residual_model(r_pred_cal, r_true_cal, bins=(0, .01, .05, .2, .5, 1.01)):
    """按预测占比分箱，存每箱的 (真值−预测) 残差。"""
    b = np.digitize(r_pred_cal, bins) - 1
    return bins, {i: (r_true_cal - r_pred_cal)[b == i] for i in range(len(bins) - 1)}


def mc_probs(r_pred, area_unit, bins, res, brA, brR, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    b = np.digitize(r_pred, bins) - 1
    P = np.zeros((len(r_pred), 4))
    for i, (rp, au, bi) in enumerate(zip(r_pred, area_unit, b)):
        e = res.get(bi, np.zeros(1))
        if len(e) == 0:
            e = np.zeros(1)
        rt = np.clip(rp + rng.choice(e, n), 0, 1)
        lv = grade(rt * au, rt, brA, brR)
        P[i] = np.bincount(lv, minlength=4)[:4] / n
    return P


def run(prob_path: Path):
    t = tile_areas(prob_path)
    au = t["v"].sum((1, 2)) * t["k"]                      # 每个瓦片的有效面积（km²）
    r_true = t["true"] / np.maximum(au, 1e-9)
    r_pred = t["pred"] / np.maximum(au, 1e-9)
    brA, brR = fit_thresholds(t["true"], r_true)
    bs = bootstrap_breaks(t["true"], r_true)
    print("占比断点 r：", np.round(10 ** brR, 4), " 自助法 95% 区间：",
          [tuple(np.round(np.percentile(bs[:, j], [2.5, 97.5]), 4)) for j in range(3)])
    print("面积断点 A(km²)：", np.round(10 ** brA, 3))
    L_true = grade(t["true"], r_true, brA, brR)
    L_pred = grade(t["pred"], r_pred, brA, brR)
    print("真值等级分布：", np.bincount(L_true, minlength=4), " 预测等级分布：", np.bincount(L_pred, minlength=4))
    # 校准/应用两半：按空间块交替划分
    d = data.load()
    blk = data.spatial_blocks(d)[np.searchsorted(d.ids, t["ids"])]
    cal = blk % 2 == 0
    app = ~cal
    bins, res = residual_model(r_pred[cal], r_true[cal])
    P = mc_probs(r_pred[app], au[app], bins, res, brA, brR)
    L_mc = P.argmax(1)
    p_mis = 1 - P.max(1)
    acc_point = np.mean(L_pred[app] == L_true[app])
    acc_mc = np.mean(L_mc == L_true[app])
    # 可靠性：按误分概率分组，比较"预测误分概率"与"实际误分率"
    g = pd.cut(p_mis, [-0.01, 0.1, 0.3, 0.5, 1.0], labels=["<10%", "10–30%", "30–50%", ">50%"])
    rel = pd.DataFrame(dict(组=g, 预测误分概率=p_mis, 实际误分=(L_mc != L_true[app]).astype(float))).groupby(
        "组", observed=True).agg(单元数=("预测误分概率", "size"), 平均预测误分概率=("预测误分概率", "mean"),
                                 实际误分率=("实际误分", "mean"))
    brier = np.mean(np.sum((P - np.eye(4)[L_true[app]]) ** 2, 1))
    conf = pd.crosstab(pd.Series(L_true[app], name="真值等级"), pd.Series(L_pred[app], name="预测等级"))
    out = prob_path.parent
    rel.to_csv(out / "grading_reliability.csv", encoding="utf-8-sig")
    conf.to_csv(out / "grading_confusion.csv", encoding="utf-8-sig")
    pd.DataFrame(dict(id=t["ids"][app], r_pred=r_pred[app], r_true=r_true[app], L_true=L_true[app],
                      L_pred=L_pred[app], p_mis=p_mis, **{f"P{j + 1}": P[:, j] for j in range(4)})).to_csv(
        out / "grading_tiles.csv", index=False, encoding="utf-8-sig")
    print(f"应用集 {app.sum()} 块：点估计分级准确率 {acc_point:.3f}，MC 最可能等级准确率 {acc_mc:.3f}，"
          f"多类 Brier {brier:.3f}，平均误分概率 {p_mis.mean():.3f}")
    print(conf.to_string())
    print(rel.round(3).to_string())
    return dict(brR=10 ** brR, brA=10 ** brA, acc_point=acc_point, acc_mc=acc_mc, brier=brier)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
