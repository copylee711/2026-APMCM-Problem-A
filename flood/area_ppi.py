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
    se = N * np.std(true_s - lam * pred_s, ddof=1) / np.sqrt(n) * np.sqrt(1 - n / N)   # 有限总体校正
    return est, se, lam


def ppi_boot(pred_all, pred_s, true_s, rng, B=1000):
    """PPI++ 的百分位自助法区间（Lu et al. 2025 建议：小样本时比正态近似可靠）。每次重抽都重估 λ。"""
    N, n = len(pred_all), len(pred_s)
    idx = rng.integers(0, n, (B, n))
    ps, ts = pred_s[idx], true_s[idx]
    pc, tc = ps - ps.mean(1, keepdims=True), ts - ts.mean(1, keepdims=True)
    lam = np.clip((pc * tc).sum(1) / np.maximum((pc * pc).sum(1), 1e-12), 0, 1)
    est = lam * pred_all.sum() + N * (ts - lam[:, None] * ps).mean(1)
    return np.percentile(est, [2.5, 97.5])


STRATA = (-1, 1e-4, 0.05, 2.0)     # 按预测淹没占比分层：几乎无淹没 / 少量 / 较多


def strat_ppi(pred_all, true_all, frac_all, n, rng):
    """分层 PPI：按预测占比分层，按层内瓦片数比例分配样本（每层至少 3 个）。
    不用 Neyman 分配：它要用预测面积的离散度代替残差离散度，模型漏检严重时"预测无淹没"层
    实际误差很大却只分到很少样本（洞庭训练→鄱阳测试时 RMSE 反而变大）。返回 (估计值, 标准误)。"""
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


def experiment(prob_path: Path, reps: int = 500, seed: int = 0, key: str = "pred", region=None):
    """key：PPI 用的模型预测面积，"pred"=0.5 阈值硬面积，"soft"=概率求和软面积。
    region：只在一个湖区内抽样与估计（模拟只部署到单一新区域）；None 为两湖区合并。"""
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
        for method in ("PPI", "PPI++", "PPI++自助法", "分层PPI", "仅用样本外推"):
            ests, cover, widths = [], [], []
            for _ in range(reps):
                s = rng.choice(N, n, replace=False)
                if method == "PPI++自助法":
                    est, _, _ = ppi(t["pred"], t["pred"][s], t["true"][s], plus=True)
                    lo, hi = ppi_boot(t["pred"], t["pred"][s], t["true"][s], rng)
                    ests.append(est)
                    cover.append(lo <= A_true <= hi)
                    widths.append(hi - lo)
                    continue
                if method == "分层PPI":
                    est, se = strat_ppi(t["pred"], t["true"], t["pred"] / np.maximum(t["v"].sum((1, 2)) * t["k"], 1e-9),
                                        n, rng)
                elif method == "仅用样本外推":
                    est = N * t["true"][s].mean()
                    se = N * t["true"][s].std(ddof=1) / np.sqrt(n) * np.sqrt(1 - n / N)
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
            est, se = olofsson(t["p"], t["y"], t["v"], t["k"], n_pix, rng)   # 像元层始终按硬分类分层
            ests.append(est)
            cover.append(abs(est - A_true) <= 1.96 * se)
            widths.append(2 * 1.96 * se)
        ests = np.array(ests)
        rows.append(dict(单元="像元", 样本量=n_pix, 方法="Olofsson分层", 相对偏差=ests.mean() / A_true - 1,
                         相对RMSE=np.sqrt(np.mean((ests - A_true) ** 2)) / A_true,
                         覆盖率95=np.mean(cover), 区间半宽相对=np.mean(widths) / 2 / A_true))
    df = pd.DataFrame(rows)
    head = dict(预测量=key, 区域=region, 真值面积_km2=A_true, 模型直接面积_km2=A_pred,
                直接面积相对误差=A_pred / A_true - 1, 瓦片数=N)
    return head, df


if __name__ == "__main__":
    p = Path(sys.argv[1])
    pd.set_option("display.width", 200)
    allrows = []
    for region in (None, 0, 1):
        for key in ("pred", "soft"):
            try:
                head, df = experiment(p, key=key, region=region)
            except (ValueError, ZeroDivisionError, IndexError):   # 单湖区测试文件里没有另一湖区
                continue
            if not head.get("瓦片数"):
                continue
            df.insert(0, "区域", "两湖区" if region is None else data.REGION_NAMES[region])
            df.insert(1, "预测量", "硬面积" if key == "pred" else "软面积")
            df.insert(2, "直接面积相对误差", head["直接面积相对误差"])
            allrows.append(df)
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in head.items()})
    df = pd.concat(allrows)
    df.to_csv(p.parent / "area_correction.csv", index=False, encoding="utf-8-sig")
    print(df[df.样本量.isin([30, 1000])].round(3).to_string(index=False))
