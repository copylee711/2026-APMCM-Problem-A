"""第4问 第二步：受灾程度分级、综合风险排名、稳健性与外部检验。

输入：outputs/p4/impact_township.csv（主情景，道路淹没 ≥ 100 m 断开）及 wet50/、wet200/ 两个情景。
1) 受灾程度分级（尺度不变指标为主）：r = 校正后新增淹没面积 / 研究区内有效面积，沿用第2问的 Jenks 断点
   （Ⅰ < 1.19%，Ⅱ 1.19–5.66%，Ⅲ 5.66–29.4%，Ⅳ ≥ 29.4%）；面积为辅：校正面积 < 1 km² 的镇最高只评Ⅱ级
   （避免小面积单元因占比被抬级）。蒙特卡洛给各等级概率：共同精度系数 UA/PA ~ N(1.04, 0.125)（第3问抽样
   区间换算），镇级乘性误差 lognormal(−σ²/2, σ=0.3)（均值为 1；镇级精度未单独验证，取保守值）。
2) 综合风险 R = H^a · E^b · V^c（乘法结构：任一维为零则风险低，不被其他维线性补偿）
   H 危险性 = r；E 暴露 = 受淹人口 + 50×(受淹学校 + 医院 + 诊所 + 村居委会)；V 脆弱性/救援难度 =
   (失去医院服务人口 + 0.5×就医增加 15 分钟以上人口) / 镇人口。各维按 0.1 + 0.9×(x / max) 缩放。
   主权重 a = b = c = 1/3；权重 Dirichlet(4,4,4) 抽样 2000 次 × 3 个道路情景 × 面积误差，得排名区间。
3) 基线：直接按受淹人口排序；列出与综合排名换位最大的镇及原因。
4) 外部检验：通报受灾镇（校椅、云表、马岭、陶圩、石塘）与排名前 5、前 6 的交集；其余镇不视为无灾。
运行：uv run python -m flood.q4_assess   输出 outputs/p4/assessment.csv、rank_intervals.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import ROOT

P4 = ROOT / "outputs" / "p4"
BREAKS = [0.0119, 0.0566, 0.294]
GRADES = ["Ⅰ轻度", "Ⅱ中度", "Ⅲ重度", "Ⅳ特重"]
OFFICIAL = {"校椅镇", "云表镇", "马岭镇", "陶圩镇", "石塘镇"}
FACT_MU, FACT_SD, TOWN_SIG = 1.04, 0.125, 0.3


def grade(r, area):
    g = np.digitize(r, BREAKS)
    return np.where(area < 1.0, np.minimum(g, 1), g)


def scaled(x):
    x = np.asarray(x, float)
    m = np.nanmax(x)
    return 0.1 + 0.9 * (x / m if m > 0 else 0 * x)


def components(df, fact=FACT_MU / (0.57 / 0.90) if False else None):
    obs_area = df["研究区内km2"] * df["观测覆盖率"]
    area_c = df["新增淹没km2"] * (FACT_MU if fact is None else fact)
    r = area_c / obs_area.replace(0, np.nan)
    E = df["受淹人口"] + 50 * df[["受淹学校", "受淹医院卫生院", "受淹诊所卫生室", "受淹村居委会"]].sum(axis=1)
    V = (df["失去医院服务人口"] + 0.5 * df["就医时间增加15分钟以上人口"]) / df["镇人口"]
    return r.fillna(0), area_c, E, V


def risk(r, E, V, w):
    return scaled(r) ** w[0] * scaled(E) ** w[1] * scaled(V) ** w[2]


def main(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    base = pd.read_csv(P4 / "impact_township.csv")
    base = base[base["研究区内km2"] > 0].reset_index(drop=True)
    towns = base["乡镇"].values
    scen = {s: pd.read_csv(P4 / f"wet{s}" / "impact_township.csv").set_index("乡镇").loc[towns].reset_index()
            for s in (50, 200)}
    scen[100] = base

    r, area_c, E, V = components(base)
    g0 = grade(r.values, area_c.values)
    R0 = risk(r, E, V, (1 / 3, 1 / 3, 1 / 3))

    # 等级概率（只受面积误差影响）
    G = np.zeros((n, len(towns)), int)
    for k in range(n):
        f = rng.normal(FACT_MU, FACT_SD) * rng.lognormal(-TOWN_SIG ** 2 / 2, TOWN_SIG, len(towns))
        rr, ac, _, _ = components(base, fact=1.0)
        G[k] = grade((rr * f).values, (ac * f).values)
    gp = np.stack([(G == i).mean(0) for i in range(4)], 1)

    # 排名区间：权重 × 道路情景 × 面积误差
    ranks = np.zeros((n * 3, len(towns)), int)
    k = 0
    for s, d in scen.items():
        for _ in range(n):
            f = rng.normal(FACT_MU, FACT_SD) * rng.lognormal(-TOWN_SIG ** 2 / 2, TOWN_SIG, len(towns))
            rr, _, EE, VV = components(d, fact=1.0)
            w = rng.dirichlet([4, 4, 4])
            fac = d[["受淹学校", "受淹医院卫生院", "受淹诊所卫生室", "受淹村居委会"]].sum(axis=1)
            R = risk(rr * f, d["受淹人口"] * f + 50 * fac, VV, w)        # 面积误差只缩放受淹人口，设施计数不变
            ranks[k] = (-R).argsort().argsort() + 1
            k += 1
    out = pd.DataFrame({
        "乡镇": towns, "校正淹没km2": area_c.round(2), "淹没占比r": r.round(4), "等级": [GRADES[i] for i in g0],
        **{f"P({GRADES[i]})": gp[:, i].round(2) for i in range(4)},
        "误分概率": (1 - gp.max(1)).round(2),
        "受淹人口": base["受淹人口"].round(0), "暴露E": E.round(0), "失去服务比例V": V.round(3),
        "综合风险R": R0.round(3),
    })
    out["综合排名"] = (-out["综合风险R"]).rank(method="first").astype(int)
    out["基线排名(受淹人口)"] = (-out["受淹人口"]).rank(method="first").astype(int)
    out["排名5%"] = np.percentile(ranks, 5, axis=0).astype(int)
    out["排名中位"] = np.median(ranks, axis=0).astype(int)
    out["排名95%"] = np.percentile(ranks, 95, axis=0).astype(int)
    out["进入前5概率"] = (ranks <= 5).mean(0).round(2)
    out["通报受灾镇"] = out["乡镇"].isin(OFFICIAL)
    out = out.sort_values("综合排名")
    out.to_csv(P4 / "assessment.csv", index=False, encoding="utf-8-sig")

    top5, top6 = set(out.head(5)["乡镇"]), set(out.head(6)["乡镇"])
    b5 = set(out.sort_values("基线排名(受淹人口)").head(5)["乡镇"])
    pd.set_option("display.width", 300)
    print(out.drop(columns=["暴露E"]).to_string(index=False))
    print(f"\n综合前5 与通报受灾镇交集 {len(top5 & OFFICIAL)}/5：{sorted(top5 & OFFICIAL)}；前5 中非通报镇 {sorted(top5 - OFFICIAL)}；"
          f"遗漏 {sorted(OFFICIAL - top5)}")
    print(f"综合前6 交集 {len(top6 & OFFICIAL)}/5；基线（受淹人口）前5 交集 {len(b5 & OFFICIAL)}/5：遗漏 {sorted(OFFICIAL - b5)}")
    sw = out.assign(换位=out["基线排名(受淹人口)"] - out["综合排名"]).sort_values("换位", key=abs, ascending=False).head(4)
    print("换位最大：", sw[["乡镇", "基线排名(受淹人口)", "综合排名", "淹没占比r", "失去服务比例V"]].to_string(index=False))


if __name__ == "__main__":
    main()
