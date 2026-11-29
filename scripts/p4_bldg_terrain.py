"""第4问补充：把建筑与地形纳入综合指数的敏感性检验（主模型不变）。

- 建筑（Bd）：2025 年 10 m 土地利用（NCDC，Esri 分类）中"Built Area"与 07-06 决策图相交的面积（km²）。
- 地形（Tr）：DEM 12.5 m 聚合到 100 m 人口格网，相对高程 = 高程 − 1 km 邻域最低值；
  Tr = 相对高程 < 5 m 且当晚未被制图为淹没的人口占镇人口比例（水位再涨时最先受威胁、需预防转移的人群）。
- 变体：R4b = H·E·V·Bd，R4t = H·E·V·Tr，R5 = H·E·V·Bd·Tr（等权几何平均，与主模型同样缩放到 [0.1, 1]）。
- 另报云表在吉林一号偏差系数 q（只缩放吉林一号贡献，乘到面积与受淹人口）下的受淹人口与排名。
运行：PYTHONPATH=. uv run python scripts/p4_bldg_terrain.py   输出 outputs/p4/bldg_terrain.csv
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from scipy import ndimage as ndi
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from flood.q4_assess import FACT_MU, OFFICIAL, P4, scaled
from flood.q4_impact import PROC, RAW, population

NC = RAW / "ncdc"


def main():
    ref = rasterio.open(PROC / "opt_pre_core10m.tif")
    county = gpd.read_file(RAW / "osm/hengzhou_boundary.geojson")
    tw = gpd.read_file(RAW / "admin/hengzhou_townships.geojson").to_crs(ref.crs)
    with rasterio.open(P4 / "flood_0706.tif") as s_:
        F, src = s_.read(1).astype(bool), s_.read(2)
    lab = rasterize([(g, i + 1) for i, g in enumerate(tw.geometry)], out_shape=ref.shape, transform=ref.transform,
                    dtype="int16")
    # 建筑：土地利用重采样到决策图网格
    lu_path = next(NC.glob("x_土地利用*/*/LULC10m_2025.tif"))
    lu = np.zeros(ref.shape, np.uint8)
    with rasterio.open(lu_path) as s:
        reproject(s.read(1), lu, src_transform=s.transform, src_crs=s.crs, dst_transform=ref.transform,
                  dst_crs=ref.crs, resampling=Resampling.nearest)
    bd = np.bincount(lab[F & (lu == 7)], minlength=len(tw) + 1) * 100 / 1e6
    # 地形：DEM → 100 m 人口格网
    pop, frac, ptr, pcrs = population(ref, F, county)
    z = np.full(pop.shape, np.nan, np.float32)
    with rasterio.open(next(NC.glob("x_DEM12.5m*/DEM 12.5m.tif"))) as s:
        a = s.read(1).astype(np.float32)
        a[a < -1000] = np.nan
        reproject(a, z, src_transform=s.transform, src_crs=s.crs, dst_transform=ptr, dst_crs=pcrs,
                  resampling=Resampling.average, src_nodata=np.nan, dst_nodata=np.nan)
    zmin = ndi.minimum_filter(np.where(np.isfinite(z), z, 9999), size=11)
    low = np.isfinite(z) & (z - zmin < 5)
    plab = rasterize([(g, i + 1) for i, g in enumerate(tw.to_crs(pcrs).geometry)], out_shape=pop.shape,
                     transform=ptr, dtype="int16")
    lowpop = np.bincount(plab.ravel(), weights=(pop * (1 - frac) * low).ravel(), minlength=len(tw) + 1)
    totpop = np.bincount(plab.ravel(), weights=pop.ravel(), minlength=len(tw) + 1)
    jzf = np.bincount(lab[F & (src == 2)], minlength=len(tw) + 1)
    allf = np.bincount(lab[F], minlength=len(tw) + 1)
    extra = pd.DataFrame(dict(乡镇=tw["town"].values, 受淹建成区km2=bd[1:], 吉林一号占淹没=jzf[1:] / np.maximum(allf[1:], 1),
                              低洼未淹人口占比=lowpop[1:] / np.maximum(totpop[1:], 1)))

    base = pd.read_csv(P4 / "impact_township.csv")
    base = base[base["研究区内km2"] > 0].reset_index(drop=True).merge(extra, on="乡镇", how="left")
    asm = pd.read_csv(P4 / "assessment.csv").set_index("乡镇")
    obs = base["研究区内km2"] * base["观测覆盖率"]
    fac = base[["受淹学校", "受淹医院卫生院", "受淹诊所卫生室", "受淹村居委会"]].sum(axis=1)

    def score(q=1.0, extra_f=()):
        jz_share = base["吉林一号占淹没"].fillna(0)
        area = base["新增淹没km2"] * (1 + (q - 1) * jz_share)
        r = (area * FACT_MU / obs.replace(0, np.nan)).fillna(0)
        E = base["受淹人口"] * (1 + (q - 1) * jz_share) + 50 * fac
        V = (base["失去医院服务人口"] + 0.5 * base["就医时间增加15分钟以上人口"]) / base["镇人口"]
        cols = [scaled(r), scaled(E), scaled(V)] + [scaled(base[c]) for c in extra_f]
        return np.exp(np.mean(np.log(np.stack(cols)), 0)), E

    off = base["乡镇"].isin(OFFICIAL).values
    R0, _ = score()
    rows = []
    for nm, ex in (("main H·E·V", ()), ("+buildings", ("受淹建成区km2",)), ("+terrain", ("低洼未淹人口占比",)),
                   ("+buildings+terrain", ("受淹建成区km2", "低洼未淹人口占比"))):
        R, _ = score(extra_f=ex)
        order = base["乡镇"].values[np.argsort(-R)]
        rows.append(dict(变体=nm, 第一=order[0], 前六=" ".join(order[:6]), 前六同主模型=set(order[:6]) == set(
            base["乡镇"].values[np.argsort(-R0)][:6]), Spearman=spearmanr(R, R0)[0], AUC=roc_auc_score(off, R)))
    for q in (0.40, 0.70, 1.44, 2.49):
        R, E = score(q=q)
        order = list(base["乡镇"].values[np.argsort(-R)])
        k = order.index("云表镇")
        rows.append(dict(变体=f"Jilin-1 q={q}", 第一=order[0], 前六=" ".join(order[:6]),
                         前六同主模型=set(order[:6]) == set(base["乡镇"].values[np.argsort(-R0)][:6]),
                         Spearman=spearmanr(R, R0)[0], AUC=roc_auc_score(off, R),
                         云表排名=k + 1, 云表受淹人口=float(E[base["乡镇"] == "云表镇"].iloc[0] - 50 * fac[base["乡镇"] == "云表镇"].iloc[0])))
    df = pd.DataFrame(rows)
    df.to_csv(P4 / "bldg_terrain.csv", index=False, encoding="utf-8-sig")
    print(base[["乡镇", "受淹建成区km2", "低洼未淹人口占比", "吉林一号占淹没"]].round(3).to_string())
    pd.set_option("display.width", 250)
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
