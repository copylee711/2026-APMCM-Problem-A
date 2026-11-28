"""第3问：通用 SAR 变化检测，用于 GF-3C 07-08（核心区全覆盖、无同轨灾前影像）。

灾前参照按优先级逐像元选择：GF-3B 06-03（同为 GF-3 系列）→ LT-1B 05-11（跨传感器，两景都已线性缩放到
整景 p75 = 103）→ 无灾前 SAR。方法与 flood/change_lt1b.py 相同：对数振幅 3×3 均值、JRC 永久水体与灾前
高植被样本定等误率水体阈值、稳定植被估背景偏移、翻转须 ≥ 3 dB、0.5 ha 最小制图单元。
无灾前 SAR 的像元只给单景模型结果，并单列为"未扣除季节性暗区"。

运行：uv run python -m flood.change_sar [--post gf3c_0708]
输出：outputs/p3/change_<post>.tif（类别同 change_lt1b：1 持续非水、2 持续水体、3 新增、4 退水、5 不确定；
      0 无效）、change_<post>_src.tif（1 GF-3B 06-03、2 LT-1B 05-11、3 无灾前 SAR）、transfer_<post>.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import rasterio

from .change_lt1b import DROP, KM2, OUT, PROC, eer_threshold, logamp, mmu
from .data import ROOT

PRE_ORDER = ["gf3b_0603", "lt1b_0511"]


def detect(pre: str, post: str, ndvi, ndwi, vo, jrc):
    l0, v0 = logamp(pre)
    l1, v1 = logamp(post)
    V = v0 & v1 & vo
    d = l1 - l0
    off = float(np.median(d[V & (ndvi > 0.3) & (ndwi < 0)]))
    d -= off
    from scipy import ndimage as ndi
    pw = ndi.binary_erosion((jrc >= 90) & (jrc != 255), iterations=2)
    # 阈值在每景各自的完整有效范围上估计（重叠区可能没有永久水体）
    perm1, land1 = pw & v1 & vo, v1 & vo & (ndvi > 0.4)
    t1, e1 = eer_threshold(l1, perm1, land1)
    perm0, land0 = pw & v0 & vo, v0 & vo & (ndvi > 0.4)
    if perm0.sum() >= 1000:
        t0, e0 = eer_threshold(l0, perm0, land0)
    else:                       # 灾前景水体样本不足：用灾后阈值扣除背景偏移换算
        t0, e0 = t1 - off, float("nan")
    perm = perm1 | perm0
    W0, W1 = (l0 < t0) & V, (l1 < t1) & V
    G = mmu(~W0 & W1 & (d < -DROP))
    L = mmu(W0 & ~W1 & (d > DROP))
    info = dict(灾前=pre, 偏移=round(off, 3), 阈值前=round(t0, 2), 阈值后=round(t1, 2), 等误率前=round(e0, 3),
                等误率后=round(e1, 3), 永久水样本km2=round(perm.sum() * KM2, 1))
    return V, W0, W1, G, L, info


def main(post="gf3c_0708"):
    opt = rasterio.open(PROC / "opt_pre_core10m.tif").read().astype(np.float32)
    b, g, r, n = opt
    vo = opt.max(0) > 0
    ndwi = (g - n) / (g + n + 1e-6)
    ndvi = (n - r) / (n + r + 1e-6)
    jrc = rasterio.open(ROOT / "data" / "raw" / "hengzhou" / "jrc_gsw" / "jrc_occurrence_core10m.tif").read(1)
    shape = vo.shape
    cls = np.zeros(shape, np.uint8)
    src = np.zeros(shape, np.uint8)
    Bm = np.zeros(shape, bool); Tm = np.zeros(shape, bool); Gm = np.zeros(shape, bool); Lm = np.zeros(shape, bool)
    pp = rasterio.open(OUT / f"prob_{post}.tif").read(1)
    vpost = (pp != 255)
    infos = []
    for k, pre in enumerate(PRE_ORDER, start=1):
        V, W0, W1, G, L, info = detect(pre, post, ndvi, ndwi, vo, jrc)
        use = V & (src == 0)
        src[use] = k
        cls[use & ~W0 & ~W1] = 1
        cls[use & W0 & W1] = 2
        cls[use & G] = 3
        cls[use & L] = 4
        cls[use & (W0 != W1) & ~G & ~L] = 5
        Bm |= use & W0
        Tm |= use & ((W0 & ~L) | G)
        Gm |= use & G
        Lm |= use & L
        info["使用面积km2"] = round(use.sum() * KM2, 1)
        infos.append(info)
    none = vpost & vo & (src == 0)
    src[none] = 3
    prof = rasterio.open(PROC / f"sar_{post}_core10m.tif").profile | dict(dtype="uint8", nodata=0, compress="deflate")
    with rasterio.open(OUT / f"change_{post}.tif", "w", **prof) as o:
        o.write(cls, 1)
    with rasterio.open(OUT / f"change_{post}_src.tif", "w", **prof) as o:
        o.write(src, 1)

    M = vpost & (pp > 127)
    area = lambda m: m.sum() * KM2
    rows = []
    for k, name in ((1, "GF-3B 06-03 为灾前"), (2, "LT-1B 05-11 为灾前"), (3, "无灾前 SAR")):
        z = src == k
        rows.append(dict(区域=name, 有效面积=area(z), 灾前水体B=area(Bm & z), 灾中水体T=area(Tm & z),
                         新增G=area(Gm & z), 退水L=area(Lm & z), 净增=area(Tm & z) - area(Bm & z),
                         G减L=area(Gm & z) - area(Lm & z), 单景模型新增=area(M & z), G与模型一致=area(Gm & M & z)))
    t = pd.DataFrame(rows)
    tot = t.drop(columns="区域").sum()
    t = pd.concat([t, pd.DataFrame([dict(区域="合计", **tot)])], ignore_index=True)
    t.to_csv(OUT / f"transfer_{post}.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(infos).to_string(index=False))
    print(t.round(1).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--post", default="gf3c_0708")
    main(ap.parse_args().post)
