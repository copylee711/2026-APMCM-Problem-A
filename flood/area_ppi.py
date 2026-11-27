"""第2问：用少量目标区标注样本校正淹没面积，并给出 95% 置信区间。

场景：模型在源区训练，迁移到目标区后面积有系统偏差（第1问跨区 −37% / +60%）。
部署时可以在目标区目视解译少量样本，用两种统计方法校正：
  1) PPI（预测驱动推断，Angelopoulos et al., Science 2023）：以瓦片为抽样单元，
     Â = Σ_全部 预测面积 + N·mean_样本(真值 − 预测)；方差只来自校正项；
     PPI++ 再加一个最优权重 λ（预测与真值相关性越强，λ 越接近 1）。
  2) Olofsson 分层估计（Olofsson et al., RSE 2014）：以像元为单元，按预测类别分层抽样，
     用样本误差矩阵校正面积。
用"把目标区当成未标注区域、随机抽 n 个样本"的重复实验检验：偏差、区间覆盖率、区间宽度。
运行：uv run python -m flood.area_ppi outputs/p2/<实验>/prob_test.npz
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
    """返回 (估计值, 标准误)。pred_all：全部 N 个单元的预测；pred_s/true_s：n 个样本单元。"""
    N, n = len(pred_all), len(pred_s)
    lam = 1.0
    if plus and n > 2:
        c = np.cov(true_s, pred_s)
        # 最优 λ（PPI++，均值估计的闭式解；全部单元都有预测，未标注部分方差项为 0 → 取 cov/var，截断到 [0,1]）
        lam = float(np.clip(c[0, 1] / max(c[1, 1], 1e-12), 0, 1))
    est = lam * pred_all.sum() + N * np.mean(true_s - lam * pred_s)
    se = N * np.std(true_s - lam * pred_s, ddof=1) / np.sqrt(n)
    return est, se, lam


def olofsson(p_all, y_all, v_all, k_all, n_pix, rng):
    """像元级分层估计：层 = 预测淹没 / 预测非淹没；按层面积比例分配样本（每层至少 50）。"""
    flat_p = p_all[v_all]
    flat_y = y_all[v_all]
    flat_k = np.broadcast_to(k_all[:, None, None], p_all.shape)[v_all]
    W = np.array([flat_k[~flat_p].sum(), flat_k[flat_p].sum()])   # 各层面积（km²）
    Atot = W.sum()
    w = W / Atot
    n_h = np.maximum((w * n_pix).astype(int), 50)
    est_frac, var = 0.0, 0.0
    for h, mask in enumerate([~flat_p, flat_p]):
        idx = np.flatnonzero(mask)
        s = rng.choice(idx, size=min(n_h[h], len(idx)), replace=False)
        ph = flat_y[s].mean()                      # 该层中真实淹没的比例
        est_frac += w[h] * ph
        var += w[h] ** 2 * ph * (1 - ph) / max(len(s) - 1, 1)
    return est_frac * Atot, np.sqrt(var) * Atot


def experiment(prob_path: Path, reps: int = 500, seed: int = 0):
    t = tile_areas(prob_path)
    rng = np.random.default_rng(seed)
    A_true = t["true"].sum()
    A_pred = t["pred"].sum()
    rows = []
    N = len(t["true"])
    for n in (10, 20, 30, 50, 100):
        for method in ("PPI", "PPI++", "仅用样本外推"):
            ests, cover, widths = [], [], []
            for _ in range(reps):
                s = rng.choice(N, n, replace=False)
                if method == "仅用样本外推":
                    est = N * t["true"][s].mean()
                    se = N * t["true"][s].std(ddof=1) / np.sqrt(n)
                else:
                    est, se, _ = ppi(t["pred"], t["pred"][s], t["true"][s], plus=(method == "PPI++"))
                ests.append(est)
                cover.append(abs(est - A_true) <= 1.96 * se)
                widths.append(2 * 1.96 * se)
            ests = np.array(ests)
            rows.append(dict(单元="瓦片", 样本量=n, 方法=method, 相对偏差=ests.mean() / A_true - 1,
                             相对RMSE=np.sqrt(np.mean((ests - A_true) ** 2)) / A_true,
                             覆盖率95=np.mean(cover), 区间半宽相对=np.mean(widths) / 2 / A_true))
    for n_pix in (500, 1000, 2000):
        ests, cover, widths = [], [], []
        for _ in range(reps // 5):
            est, se = olofsson(t["p"], t["y"], t["v"], t["k"], n_pix, rng)
            ests.append(est)
            cover.append(abs(est - A_true) <= 1.96 * se)
            widths.append(2 * 1.96 * se)
        ests = np.array(ests)
        rows.append(dict(单元="像元", 样本量=n_pix, 方法="Olofsson分层", 相对偏差=ests.mean() / A_true - 1,
                         相对RMSE=np.sqrt(np.mean((ests - A_true) ** 2)) / A_true,
                         覆盖率95=np.mean(cover), 区间半宽相对=np.mean(widths) / 2 / A_true))
    df = pd.DataFrame(rows)
    head = dict(真值面积_km2=A_true, 模型直接面积_km2=A_pred, 直接面积相对误差=A_pred / A_true - 1, 瓦片数=N)
    return head, df


if __name__ == "__main__":
    p = Path(sys.argv[1])
    head, df = experiment(p)
    out = p.parent / "area_correction.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in head.items()})
    print(df.round(3).to_string(index=False))
