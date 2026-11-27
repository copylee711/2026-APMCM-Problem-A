"""第1问误差归因：不同地类上的误报/漏报如何影响新增淹没面积估计 + 关键影响因素。

地类只由附件1灾前光学影像本身划分（不引入外部数据）：
  在 (NDWI, NDVI, 亮度) 上做 KMeans，再按簇中心特征命名。
运行：uv run python -m flood.error_analysis outputs/p1_unet/<实验名>/prob_test.npz
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from sklearn.cluster import KMeans

from . import data
from .data import ROOT


def landcover(d: data.Att1, k: int = 6, seed: int = 0):
    idx = data.indices(d.opt)
    feats = np.stack([idx["ndwi"], idx["ndvi"], idx["bright"] / 255.0], -1)  # (N,H,W,3)
    v = d.valid
    sample = feats[v][:: 97]
    km = KMeans(k, n_init=5, random_state=seed).fit(sample)
    lab = np.full(v.shape, -1, np.int8)
    flat = feats[v]
    out = np.empty(len(flat), np.int8)
    for i in range(0, len(flat), 2_000_000):
        out[i:i + 2_000_000] = km.predict(flat[i:i + 2_000_000])
    lab[v] = out
    c = km.cluster_centers_
    names = {}
    order_w = np.argsort(-c[:, 0])
    names[order_w[0]] = "灾前水体"
    rest = [j for j in range(k) if j not in names]
    # 剩余簇：NDVI 最高→茂密植被；亮度最高→建成区/亮裸地；其余按 NDVI 分农田/稀疏植被
    j = max(rest, key=lambda j: c[j, 1]); names[j] = "茂密植被"; rest.remove(j)
    j = max(rest, key=lambda j: c[j, 2]); names[j] = "亮地表(裸露农田/建成区)"; rest.remove(j)
    if len(rest) >= 1:
        j = max(rest, key=lambda j: c[j, 0]); names[j] = "湿地/水田（偏湿）"; rest.remove(j)
    for j in sorted(rest, key=lambda j: -c[j, 1]):
        names[j] = "农田/稀疏植被" if "农田/稀疏植被" not in names.values() else "裸地/旱地"
    centers = pd.DataFrame(c, columns=["NDWI", "NDVI", "Bright"]).assign(name=[names[i] for i in range(k)])
    return lab, names, centers


def analyze(prob_path: Path, thr: float = 0.5):
    d = data.load()
    z = np.load(prob_path)
    sel = np.searchsorted(d.ids, z["ids"])
    prob = z["prob"].astype(np.float32) / 255.0
    pred = prob > thr
    y = d.label[sel].astype(bool)
    v = d.valid[sel]
    k_area = (d.pix_area[sel] / 1e6)[:, None, None]
    lab_all, names, centers = landcover(d)
    lab = lab_all[sel]
    out_dir = prob_path.parent
    print(centers.round(3).to_string())

    # 1) 地类分层：FP/FN 面积及对面积偏差的贡献
    rows = []
    A_true = float((y & v).astype(float).__mul__(k_area).sum())
    for j, nm in names.items():
        m = (lab == j) & v
        fp = float(((pred & ~y & m) * k_area).sum())
        fn = float(((~pred & y & m) * k_area).sum())
        tp = float(((pred & y & m) * k_area).sum())
        rows.append(dict(地类=nm, 面积占比=float((m * k_area).sum()) / float((v * k_area).sum()),
                         真值淹没_km2=tp + fn, 误报FP_km2=fp, 漏报FN_km2=fn, 净偏差_km2=fp - fn,
                         占总真值比例=(fp - fn) / A_true, 精确率=tp / (tp + fp) if tp + fp else np.nan,
                         召回率=tp / (tp + fn) if tp + fn else np.nan))
    lc = pd.DataFrame(rows).sort_values("净偏差_km2")
    lc.to_csv(out_dir / "error_by_landcover.csv", index=False, encoding="utf-8-sig")

    # 2) 边界带 vs 内部：真值边界 3 像元缓冲带内的误差占比
    edge = np.zeros_like(y)
    for i in range(len(y)):
        edge[i] = ndi.binary_dilation(y[i], iterations=3) & ~ndi.binary_erosion(y[i], iterations=3)
    rows = []
    for nm, m in [("边界带(±3px)", edge & v), ("非边界", ~edge & v)]:
        rows.append(dict(区域=nm, 误报FP_km2=float(((pred & ~y & m) * k_area).sum()),
                         漏报FN_km2=float(((~pred & y & m) * k_area).sum())))
    eb = pd.DataFrame(rows)
    eb.to_csv(out_dir / "error_edge_vs_interior.csv", index=False, encoding="utf-8-sig")

    # 3) 瓦片级影响因素：面积误差与瓦片特征的关系（Spearman + 分组）
    idx = data.indices(d.opt[sel])
    tile = pd.DataFrame(dict(
        id=d.ids[sel], region=d.region[sel],
        真值占比=(y & v).mean((1, 2)),
        灾前水体占比=((idx["ndwi"] > 0) & v).mean((1, 2)),
        植被均值NDVI=np.nanmean(np.where(v, idx["ndvi"], np.nan), (1, 2)),
        SAR中位数=[np.median(s[m]) for s, m in zip(d.sar[sel], v)],
        SAR变异系数=[s[m].std() / max(s[m].mean(), 1) for s, m in zip(d.sar[sel].astype(float), v)],
        边界像元比=edge.mean((1, 2)),
        无效像元比=1 - v.mean((1, 2)),
    ))
    tile["面积误差_km2"] = ((pred & v).sum((1, 2)) - (y & v).sum((1, 2))) * k_area[:, 0, 0]
    tile["绝对面积误差_km2"] = tile["面积误差_km2"].abs()
    tile["IoU"] = (pred & y & v).sum((1, 2)) / np.maximum(((pred | y) & v).sum((1, 2)), 1)
    tile.to_csv(out_dir / "tile_factors.csv", index=False, encoding="utf-8-sig")
    feats = ["真值占比", "灾前水体占比", "植被均值NDVI", "SAR中位数", "SAR变异系数", "边界像元比", "无效像元比"]
    corr = tile[feats + ["面积误差_km2", "绝对面积误差_km2", "IoU"]].corr("spearman").loc[feats, ["面积误差_km2", "绝对面积误差_km2", "IoU"]]
    corr.to_csv(out_dir / "factor_spearman.csv", encoding="utf-8-sig")
    tile["真值占比分组"] = pd.cut(tile["真值占比"], [-0.01, 0.01, 0.05, 0.2, 0.5, 1.0],
                             labels=["<1%", "1–5%", "5–20%", "20–50%", ">50%"])
    grp = tile.groupby("真值占比分组", observed=True).agg(瓦片数=("id", "size"), IoU均值=("IoU", "mean"),
                                                      面积误差合计_km2=("面积误差_km2", "sum"),
                                                      绝对误差均值_km2=("绝对面积误差_km2", "mean"))
    grp.to_csv(out_dir / "error_by_flood_fraction.csv", encoding="utf-8-sig")

    pd.set_option("display.width", 220)
    print("\n== 地类分层误差\n", lc.round(3).to_string(index=False))
    print("\n== 边界带 vs 内部\n", eb.round(3).to_string(index=False))
    print("\n== 影响因素 Spearman\n", corr.round(3).to_string())
    print("\n== 按真值淹没占比分组\n", grp.round(3).to_string())


if __name__ == "__main__":
    analyze(Path(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 0.5)
