"""第3问：同轨变化检测参数敏感性（评审意见）。确认翻转的变暗/变亮阈值 2/3/4 dB × 最小斑块 0.25/0.5/1 ha，
输出 G、L、净增 G−L、不确定翻转面积，以及用 310 个判读点（分层设计权重）估计的各参数下 G 的用户/生产者精度
与抽样框内制图面积。其余步骤与 flood/change_lt1b.py 完全相同（复用其函数）。
运行：uv run python scripts/p3_cd_sens.py   输出 outputs/p3/cd_sensitivity.csv
"""
import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage as ndi

from flood.change_lt1b import KM2, OUT, PROC, ROOT, eer_threshold, logamp, mmu

SMP = ROOT / "outputs" / "p3" / "samples"


def main():
    l0, v0 = logamp("lt1b_0511")
    l1, v1 = logamp("lt1b_0706")
    opt = rasterio.open(PROC / "opt_pre_core10m.tif").read().astype(np.float32)
    b, g, r, n = opt
    V = v0 & v1 & (opt.max(0) > 0)
    ndwi = (g - n) / (g + n + 1e-6)
    ndvi = (n - r) / (n + r + 1e-6)
    d = l1 - l0
    d = d - float(np.median(d[V & (ndvi > 0.3) & (ndwi < 0)]))
    jrc = rasterio.open(ROOT / "data" / "raw" / "hengzhou" / "jrc_gsw" / "jrc_occurrence_core10m.tif").read(1)
    perm = ndi.binary_erosion(V & (jrc >= 90) & (jrc != 255), iterations=2)
    land = V & (ndvi > 0.4)
    W0 = (l0 < eer_threshold(l0, perm, land)[0]) & V
    W1 = (l1 < eer_threshold(l1, perm, land)[0]) & V
    pts = pd.read_csv(SMP / "points.csv")
    if "子层" not in pts:
        pts["子层"] = pts["层"]
    pts = pts[pts["判读"].isin([0, 1])].copy()
    # 与 flood.p3_sampling.estimate 相同的（子）层设计权重：层面积 / 层内有效样本数
    Nh = np.where(pts["子层"].isin([41, 42]), pts["子层像元数"], pts["层像元数"]) * KM2
    pts["w"] = Nh / pts.groupby("子层")["子层"].transform("size")
    rr, cc, y, w = pts["行"].values, pts["列"].values, pts["判读"].values.astype(float), pts["w"].values
    rows = []
    for db in (2.0, 3.0, 4.0):
        drop = np.log(10 ** (db / 20))
        for ha in (0.25, 0.5, 1.0):
            npx = int(round(ha * 100))
            G = mmu(~W0 & W1 & (d < -drop), npx)
            L = mmu(W0 & ~W1 & (d > drop), npx)
            U = V & (W0 != W1) & ~G & ~L
            g_s = G[rr, cc].astype(float)
            ua = (w * y * g_s).sum() / max((w * g_s).sum(), 1e-9)
            pa = (w * y * g_s).sum() / max((w * y).sum(), 1e-9)
            rows.append(dict(阈值dB=db, 最小斑块ha=ha, 新增G=G.sum() * KM2, 退水L=L.sum() * KM2,
                             净增=(G.sum() - L.sum()) * KM2, 不确定翻转=U.sum() * KM2, 用户精度=ua, 生产者精度=pa,
                             框内制图G=(w * g_s).sum()))
    out = pd.DataFrame(rows).round(3)
    out.to_csv(OUT / "cd_sensitivity.csv", index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
