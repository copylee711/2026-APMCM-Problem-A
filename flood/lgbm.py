"""第1问中间层模型：像元级 LightGBM（邻域纹理 + 单调约束）与 SHAP 影响因素分析。

特征（逐像元，只用附件1）：
  光学：B、G、R、NIR、NDWI、NDVI、亮度，NDWI 9×9 均值（灾前水体上下文）
  SAR ：按景 p75 归一化值、景内百分位（相对排序，对整体明暗/拉伸变化不敏感）、
        3×3 / 9×9 局部均值与标准差、9×9 局部最小值
单调约束：SAR 亮度类特征越低，淹没概率越高（-1）。
训练：每个训练瓦片随机抽 1500 个有效像元（保持原始类别比例，概率不失真）。
验证：与 U-Net 相同的空间 5 折（cv）和跨区（0/1）。输出格式与 train_unet 一致。
运行：uv run python -m flood.lgbm --train cv     （或 0 / 1）
"""
from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from . import data, metrics
from .data import ROOT

OUT = ROOT / "outputs" / "p1_lgbm"
FEATS = ["B", "G", "R", "NIR", "NDWI", "NDVI", "亮度", "NDWI均值9", "SAR", "SAR景内百分位",
         "SAR均值3", "SAR标准差3", "SAR均值9", "SAR标准差9", "SAR最小值9"]
MONO = [0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, 0, -1, 0, -1]


def scene_rank(d: data.Att1) -> np.ndarray:
    """每个区域内 SAR 灰度的经验分布函数值（0–1）。"""
    out = np.zeros(d.sar.shape, np.float32)
    for r in np.unique(d.region):
        m = d.region == r
        h = np.bincount(d.sar[m][d.valid[m]], minlength=256).astype(float)
        cdf = np.cumsum(h) / h.sum()
        out[m] = cdf[d.sar[m]]
    return out


def features(d: data.Att1) -> np.ndarray:
    """返回 (N, F, H, W) float16。"""
    s = data.sar_normalized(d, "scene").astype(np.float32)
    rk = scene_rank(d)
    idx = data.indices(d.opt)
    X = np.empty((len(d), len(FEATS)) + d.sar.shape[1:], np.float16)
    for i in range(len(d)):
        v = d.valid[i]
        si = np.where(v, s[i], np.median(s[i][v]) if v.any() else 0)   # 无效区填中值，避免邻域统计被 0 拉低
        m3, m9 = ndi.uniform_filter(si, 3), ndi.uniform_filter(si, 9)
        sd3 = np.sqrt(np.maximum(ndi.uniform_filter(si * si, 3) - m3 * m3, 0))
        sd9 = np.sqrt(np.maximum(ndi.uniform_filter(si * si, 9) - m9 * m9, 0))
        o = d.opt[i].astype(np.float32) / 255
        X[i] = np.stack([o[0], o[1], o[2], o[3], idx["ndwi"][i], idx["ndvi"][i], idx["bright"][i] / 255,
                         ndi.uniform_filter(idx["ndwi"][i], 9), s[i], rk[i], m3, sd3, m9, sd9,
                         ndi.minimum_filter(si, 9)])
    return X


def sample(X, d, idx, n_px, rng):
    xs, ys = [], []
    for i in idx:
        p = np.flatnonzero(d.valid[i])
        if len(p) == 0:
            continue
        p = rng.choice(p, min(n_px, len(p)), replace=False)
        xs.append(X[i].reshape(len(FEATS), -1)[:, p].T)
        ys.append(d.label[i].ravel()[p])
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys)


def fit(X, d, tr, va, rng, n_px=1500):
    xt, yt = sample(X, d, tr, n_px, rng)
    xv, yv = sample(X, d, va, 500, rng)
    m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.05, num_leaves=63, min_child_samples=100,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                           monotone_constraints=MONO, monotone_constraints_method="advanced", verbose=-1)
    m.fit(xt, yt, eval_set=[(xv, yv)], callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


def predict(m, X, idx):
    out = np.zeros((len(idx),) + X.shape[2:], np.float32)
    for k, i in enumerate(idx):
        out[k] = m.predict_proba(X[i].reshape(len(FEATS), -1).T.astype(np.float32))[:, 1].reshape(X.shape[2:])
    return out


def shap_importance(m, X, d, idx, rng, n=20000):
    import shap
    x, _ = sample(X, d, idx, max(1, n // len(idx) + 1), rng)
    x = x[rng.choice(len(x), min(n, len(x)), replace=False)]
    sv = shap.TreeExplainer(m).shap_values(x)
    sv = sv[1] if isinstance(sv, list) else sv
    imp = pd.DataFrame(dict(特征=FEATS, 平均绝对SHAP=np.abs(sv).mean(0),
                            与特征值的相关=[np.corrcoef(x[:, j], sv[:, j])[0, 1] if x[:, j].std() > 0 else np.nan
                                      for j in range(len(FEATS))]))
    return imp.sort_values("平均绝对SHAP", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="cv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    d = data.load()
    X = features(d)
    print(f"特征 {X.shape}，{time.time() - t0:.0f}s", flush=True)
    folds = data.kfold_blocks(d, k=5, seed=args.seed)
    name = f"lgbm_train{args.train}"
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    if args.train in ("0", "1"):
        tr_r = int(args.train)
        in_tr = np.where(d.region == tr_r)[0]
        m = fit(X, d, in_tr[folds[in_tr] != 0], in_tr[folds[in_tr] == 0], rng)
        idx = np.where(d.region != tr_r)[0]
        prob = predict(m, X, idx)
        split = "test"
    else:
        idx = np.arange(len(d))
        prob = np.zeros(d.label.shape, np.float32)
        for f in range(5):
            te = np.where(folds == f)[0]
            rest = np.where(folds != f)[0]
            va = rest[folds[rest] == (f + 1) % 5]
            m = fit(X, d, rest[folds[rest] != (f + 1) % 5], va, rng)
            prob[te] = predict(m, X, te)
            print(f"fold {f} 树数 {m.best_iteration_}", flush=True)
        split = "cv"
    pred = prob > 0.5
    s, tile = metrics.evaluate(pred, d.label[idx], d.valid[idx], d.pix_area[idx], prob=prob)
    s["BoundaryF1"] = metrics.boundary_f1(pred[::3], d.label[idx][::3])
    rows = [dict(name=name, split=split, **s)]
    if split == "cv":
        for r in (0, 1):
            mm = d.region == r
            sr, _ = metrics.evaluate(pred[mm], d.label[mm], d.valid[mm], d.pix_area[mm], prob=prob[mm])
            rows.append(dict(name=name, split=f"cv-{data.REGION_NAMES[r]}", **sr))
    tile.insert(0, "id", d.ids[idx])
    tile.to_csv(out / f"tiles_{split}.csv", index=False)
    np.savez_compressed(out / f"prob_{split}.npz", ids=d.ids[idx], prob=(prob * 255).astype(np.uint8))
    imp = shap_importance(m, X, d, idx, rng)
    imp.to_csv(out / "shap_importance.csv", index=False, encoding="utf-8-sig")
    df = pd.DataFrame(rows)
    df.to_csv(out / "summary.csv", index=False)
    json.dump(vars(args), open(out / "args.json", "w"), indent=1)
    pd.set_option("display.width", 200)
    print(df[["name", "split", "F1", "IoU", "Precision", "Recall", "RelAreaErr_agg", "MedRAE_tile"]].round(3)
          .to_string(index=False))
    print(imp.round(4).to_string(index=False))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
