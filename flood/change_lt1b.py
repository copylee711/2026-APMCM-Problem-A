"""第3问：LT-1B 同轨变化检测（05-11 灾前 → 07-06 溃坝当天 18:41），给出新增、退水、持续水体，并与单景模型对比。

两景同卫星、同轨道、同极化（HH），几何一致。步骤：
  1) 两景 8 位 SAR（已按整景 p75 线性缩放，flood/hengzhou.py prep）→ 振幅 3×3 均值 → 对数振幅。
  2) 背景偏移：在灾前光学"稳定地物"（NDVI>0.3 且 NDWI<0，排除易变的水边）上取对数比中位数并扣除。
  3) 每景水体阈值：以 JRC 永久水体（occurrence ≥ 90，郁江主河道等两期不变的水面）为水样本、灾前光学高植被
     （NDVI > 0.4）为陆样本，取两类经验分布误判率相等处（Otsu 在此会把暗/亮地物对半分，不适用）。
  4) 转移类别（共同有效域）：持续非水、持续水体、新增 G（灾前非水→灾中水，且对数比 < −DROP）、
     退水 L（灾前水→灾中非水，且对数比 > +DROP），G、L 再去掉小于 0.5 ha 的斑块；其余翻转记为"不确定"，不计入 G/L。
     B=灾前水体、T=灾中水体（T 中只计入确认的翻转），面积满足 T − B = G − L。
  5) 对比：单景模型 07-06 的新增概率 > 0.5；模型差分（07-06 判新增且 05-11 未判）；变化检测 G；三者交集与差异。
  6) 独立旁证：S2 07-12/13 相对灾前 NDVI 骤降 > 0.3（泥沙/倒伏痕迹），统计各类落在痕迹上的比例。
运行：uv run python -m flood.change_lt1b
输出：outputs/p3/change_lt1b.tif（0 无效、1 持续非水、2 持续水体、3 新增、4 退水、5 不确定翻转）、
      outputs/p3/transfer_lt1b.csv、outputs/p3/change_lt1b_compare.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage as ndi

from .data import ROOT

PROC = ROOT / "data" / "proc" / "hengzhou"
OUT = ROOT / "outputs" / "p3"
DROP = np.log(10 ** (3 / 20))      # 振幅变暗/变亮至少 3 dB 才确认翻转
KM2 = 100 / 1e6


def logamp(tag):
    s = rasterio.open(PROC / f"sar_{tag}_core10m.tif").read(1).astype(np.float32)
    v = s > 0
    m = ndi.uniform_filter(s, 3)
    n = ndi.uniform_filter(v.astype(np.float32), 3)
    a = np.where(n > 0.99, m / np.maximum(n, 1e-6), 0)
    return np.log(np.maximum(a, 1)), v & (n > 0.99)


MMU_PX = 50      # 最小制图单元 0.5 ha（10 m 像元 50 个），去掉稻田/坑塘斑点


def mmu(m, n=MMU_PX):
    lab, k = ndi.label(m, structure=np.ones((3, 3)))
    if k == 0:
        return m
    size = np.bincount(lab.ravel())
    keep = size >= n
    keep[0] = False
    return keep[lab]


def flood_trace(V):
    """灾后光学旁证：S2 07-12/13 相对灾前 NDVI 骤降（泥沙覆盖、植被倒伏），只在灾后无云像元上定义。
    返回 (痕迹掩膜, 可判掩膜)。与 SAR 完全独立，用于检验各类新增结果的可信度。"""
    S = ROOT / "data" / "raw" / "hengzhou" / "s2_l2a"
    rd = lambda t, b: rasterio.open(S / f"s2_{t}_{b}_core10m.tif").read(1).astype(np.float32)
    nd = lambda t: (rd(t, "B08") - rd(t, "B04")) / (rd(t, "B08") + rd(t, "B04") + 1e-6)
    scl = rasterio.open(S / "s2_post_SCL_core10m.tif").read(1)
    ok = V & np.isin(scl, [4, 5, 6, 7]) & (rd("post", "B04") > 0)
    return ok & (nd("pre") - nd("post") > 0.3), ok


def eer_threshold(x, water, land):
    """水样本漏判率 = 陆样本误判率时的阈值（水体对数振幅更低）。"""
    qs = np.linspace(x[water].min(), x[land].max(), 400)
    w, l_ = np.sort(x[water]), np.sort(x[land])
    miss = 1 - np.searchsorted(w, qs) / len(w)        # 水样本中 >= 阈值的比例
    fa = np.searchsorted(l_, qs) / len(l_)             # 陆样本中 < 阈值的比例
    k = int(np.argmin(np.abs(miss - fa)))
    return float(qs[k]), float(miss[k])


def main():
    l0, v0 = logamp("lt1b_0511")
    l1, v1 = logamp("lt1b_0706")
    opt = rasterio.open(PROC / "opt_pre_core10m.tif").read().astype(np.float32)
    b, g, r, n = opt
    vo = opt.max(0) > 0
    ndwi = (g - n) / (g + n + 1e-6)
    ndvi = (n - r) / (n + r + 1e-6)
    V = v0 & v1 & vo
    d = l1 - l0
    stable = V & (ndvi > 0.3) & (ndwi < 0)
    off = float(np.median(d[stable]))
    d = d - off
    jrc = rasterio.open(ROOT / "data" / "raw" / "hengzhou" / "jrc_gsw" / "jrc_occurrence_core10m.tif").read(1)
    perm = V & (jrc >= 90) & (jrc != 255)
    perm = ndi.binary_erosion(perm, iterations=2)    # 去掉水边混合像元
    land = V & (ndvi > 0.4)
    t0, e0 = eer_threshold(l0, perm, land)
    t1, e1 = eer_threshold(l1, perm, land)
    W0 = (l0 < t0) & V
    W1 = (l1 < t1) & V
    G = mmu(~W0 & W1 & (d < -DROP))
    L = mmu(W0 & ~W1 & (d > DROP))
    U = V & (W0 != W1) & ~G & ~L
    cls = np.zeros(V.shape, np.uint8)
    cls[V & ~W0 & ~W1] = 1
    cls[V & W0 & W1] = 2
    cls[G] = 3
    cls[L] = 4
    cls[U] = 5
    prof = rasterio.open(PROC / "sar_lt1b_0706_core10m.tif").profile | dict(dtype="uint8", nodata=0, compress="deflate")
    with rasterio.open(OUT / "change_lt1b.tif", "w", **prof) as o:
        o.write(cls, 1)

    Bm = W0
    Tm = (W0 & ~L) | G             # 灾中水体：灾前水体中未确认退水的 + 确认新增；不确定翻转保持灾前状态
    area = lambda m: m.sum() * KM2
    tab = pd.DataFrame([
        dict(项目="共同有效面积", km2=area(V)),
        dict(项目="灾前水体 B（05-11）", km2=area(Bm)),
        dict(项目="灾中水体 T（07-06）", km2=area(Tm)),
        dict(项目="持续水体", km2=area(W0 & W1)),
        dict(项目="新增 G", km2=area(G)),
        dict(项目="退水 L", km2=area(L)),
        dict(项目="净增加 T−B", km2=area(Tm) - area(Bm)),
        dict(项目="G−L（核对）", km2=area(G) - area(L)),
        dict(项目="不确定翻转（未计入）", km2=area(U)),
        dict(项目="新增占有效面积", km2=area(G) / area(V)),
    ])
    tab.to_csv(OUT / "transfer_lt1b.csv", index=False, encoding="utf-8-sig")

    p0 = rasterio.open(OUT / "prob_lt1b_0511.tif").read(1)
    p1 = rasterio.open(OUT / "prob_lt1b_0706.tif").read(1)
    M1 = (p1 != 255) & (p1 > 127) & V
    M0 = (p0 != 255) & (p0 > 127) & V
    Md = M1 & ~M0
    cmp = pd.DataFrame([
        dict(项目="单景模型 07-06 新增", km2=area(M1)),
        dict(项目="模型差分（07-06 新增且 05-11 未判）", km2=area(Md)),
        dict(项目="变化检测 G", km2=area(G)),
        dict(项目="G ∩ 单景模型", km2=area(G & M1)),
        dict(项目="G ∩ 模型差分", km2=area(G & Md)),
        dict(项目="单景模型独有（不在 G）", km2=area(M1 & ~G)),
        dict(项目="其中 05-11 也被模型判出", km2=area(M1 & ~G & M0)),
        dict(项目="G 独有（模型未判）", km2=area(G & ~M1)),
        dict(项目="其中灾前光学为水（NDWI>0）", km2=area(G & ~M1 & (ndwi > 0))),
    ])
    tr, ok = flood_trace(V)
    sets = {"G ∩ 单景模型（两者一致）": G & M1, "单景模型独有": M1 & ~G, "变化检测 G 独有": G & ~M1,
            "两者都未判（背景）": V & ~G & ~M1}
    cmp["灾后可判面积"] = np.nan
    cmp["落在洪水痕迹比例"] = np.nan
    extra = [dict(项目=f"[旁证] {k}", km2=area(m), 灾后可判面积=area(m & ok),
                  落在洪水痕迹比例=(m & ok & tr).sum() / max((m & ok).sum(), 1)) for k, m in sets.items()]
    cmp = pd.concat([cmp, pd.DataFrame(extra)], ignore_index=True)
    cmp.to_csv(OUT / "change_lt1b_compare.csv", index=False, encoding="utf-8-sig")
    print(f"背景偏移 {off:+.3f}（对数振幅）；水体阈值 05-11 {t0:.2f}（等误率 {e0:.3f}）/ 07-06 {t1:.2f}（{e1:.3f}）；"
          f"永久水样本 {perm.sum() * KM2:.1f} km²")
    print(tab.round(3).to_string(index=False))
    print(cmp.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
