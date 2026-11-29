"""第5问补充实验（评审意见）：与 flood/q5_rescue.py 同一数据、情景与求解器，K 默认 30。

1. 真正"无遥感"的策略 A'：需求取全部村庄中距河 500 m 内的人口 × 0.3（不用遥感筛出的需求村，也不按遥感总量缩放），
   路网完好；与原 A（限于遥感需求村、总量对齐）一起在 20 个留出情景上评估。
2. 安置点失效测试：云表二中（三策略共选、事后报道积水近 5 m）在所有留出情景中不可用：
   (a) 其余一阶段选址固定、只重配二阶段；(b) 禁用该点后重新求解一阶段（C 策略），看可替代程度。
3. 未安置惩罚 W_U 敏感性：W_U = 1e3 / 1e5（基准 1e4）下重解 B、C，报告留出情景平均未安置与平均转移时间。
4. 第4问评估接入优化：各村未安置惩罚乘 (1 + R̃)，R̃ 为所在乡镇综合风险 R / max R（outputs/p4/assessment.csv），
   一、二阶段都用该权重（策略 C+R），与等权 C 比较总未安置与综合风险前六镇的未安置。
运行：uv run python scripts/p5_extra.py [--K 30] [--part 1,2,3]   输出 outputs/p5/extra_K30/
"""
from __future__ import annotations

import argparse

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from scipy.spatial import cKDTree

import flood.q5_rescue as q
from flood.q5_rescue import (B_DIST, B_NEAR, BOAT, PROC, RAW, demand_points, point_flooded, road_samples,
                             scenario_maps, shelters, solve, travel, village_demand, wet_length)


def setup(K, seed=0):
    rng = np.random.default_rng(seed)
    ref = rasterio.open(PROC / "opt_pre_core10m.tif")
    county = gpd.read_file(RAW / "osm/hengzhou_boundary.geojson")
    maps, hold = scenario_maps(ref, rng)
    net = road_samples(ref)
    tree = cKDTree(net[0])
    V, P = demand_points(ref, county)
    S = shelters(ref)
    dv, vnode = tree.query(np.c_[V.geometry.x, V.geometry.y])
    ds, snode = tree.query(np.c_[S.geometry.x, S.geometry.y])
    voff, soff = dv / (5 / 3.6) / 60, ds / (5 / 3.6) / 60
    cap = S.cap.values.astype(float)
    nedge = len(net[1])

    def make(M, thr):
        d = village_demand(M, ref, P, len(V))
        return d, travel(net, wet_length(net[4], M, nedge), thr, vnode, snode, voff, soff), ~point_flooded(S, M, ref)

    opt = []
    for mname, M in maps.items():
        for thr in (50.0, 100.0, 200.0):
            d, T, av = make(M, thr)
            opt.append((1 / 9, d, T, av, mname, thr))
    act = np.flatnonzero(np.max([o[1] for o in opt], axis=0) > 0.5)
    vxy_all = np.c_[V.geometry.x, V.geometry.y]
    sxy = np.c_[S.geometry.x, S.geometry.y]
    dd, jj = cKDTree(sxy).query(vxy_all, k=B_NEAR)
    bj_all = [jj[i][dd[i] <= B_DIST] for i in range(len(V))]
    hold_ev = [make(M, thr) for M, thr in hold]
    return dict(K=K, V=V, P=P, S=S, net=net, vnode=vnode, snode=snode, voff=voff, soff=soff, cap=cap, nedge=nedge,
                opt=opt, act=act, bj_all=bj_all, hold=hold_ev)


def evaluate(E, y, name, closed=None, wu=None, umask=None):
    act, rows = E["act"], []
    bj = [E["bj_all"][i] for i in act]
    for h, (d, T, av) in enumerate(E["hold"]):
        av = av.copy()
        if closed is not None:
            av[closed] = False
        _, res, _ = solve([(1.0, d[act], T[act], av)], E["cap"], E["K"], y_fixed=y, bj=bj, wu=wu, umask=umask)
        rows.append(dict(策略=name, 留出情景=h, 需求=d[act].sum(), **res[0]))
    return pd.DataFrame(rows)


def solve_bc(E, which=("B", "C"), forbid=None):
    act = E["act"]
    bj = [E["bj_all"][i] for i in act]
    sub = lambda o: (o[0], o[1][act], o[2][act], o[3] if forbid is None else o[3] & ~forbid)
    out = {}
    if "B" in which:
        out["B"] = solve([sub(E["opt"][1])], E["cap"], E["K"], bj=bj)[0]
    if "C" in which:
        out["C"] = solve([sub(o) for o in E["opt"]], E["cap"], E["K"], bj=bj)[0]
    return out


def strategy_a(E, free=True):
    V, P, act = E["V"], E["P"], E["act"]
    riv = gpd.read_file(next((RAW / "ncdc/x_河网数据").rglob("*.shp"))).to_crs(V.crs)
    near_river = V.geometry.apply(lambda g: riv.distance(g).min() < 500).values
    popv = np.bincount(P["vi"], weights=P["pop"][P["rr"], P["cc"]], minlength=len(V))
    if free:
        idx = np.arange(len(V))
        dA = np.where(near_river, popv * 0.3, 0)
    else:
        idx = act
        dA = np.where(near_river, popv * 0.3, 0)[act]
        dA *= E["opt"][1][1][act].sum() / max(dA.sum(), 1)
    TA = travel(E["net"], np.zeros(E["nedge"]), np.inf, E["vnode"][idx], E["snode"], E["voff"][idx], E["soff"])
    bj = [E["bj_all"][i] for i in idx]
    y, _, st = solve([(1.0, dA, TA, np.ones(len(E["S"]), bool))], E["cap"], E["K"], bj=bj)
    print(f"A({'free' if free else 'matched'}) 需求总量 {dA.sum():.0f}，需求村 {(dA > 0.5).sum()}，求解 {st}")
    return y


def summ(df):
    return df.groupby("策略").agg(平均需求=("需求", "mean"), 平均未安置=("未安置", "mean"), 最坏未安置=("未安置", "max"),
                                平均转移分钟=("平均转移分钟", "mean")).round(1)


def main(K, parts):
    out = q.ROOT / "outputs" / "p5" / f"extra_K{K}"
    out.mkdir(parents=True, exist_ok=True)
    E = setup(K)
    S = E["S"]
    base = solve_bc(E)
    if 1 in parts:
        yAm, yAf = strategy_a(E, free=False), strategy_a(E, free=True)
        ev = pd.concat([evaluate(E, yAm, "A 原（遥感需求村、总量对齐）"), evaluate(E, yAf, "A' 无遥感（全县沿河先验）"),
                        evaluate(E, base["B"], "B"), evaluate(E, base["C"], "C")])
        ev.to_csv(out / "a_free_eval.csv", index=False, encoding="utf-8-sig")
        sm = summ(ev)
        sm.to_csv(out / "a_free_summary.csv", encoding="utf-8-sig")
        print(sm.to_string())
        piv = ev.pivot_table(index="留出情景", columns="策略", values="未安置")
        for a in piv.columns:
            if a != "C":
                print(f"C 优于 {a} 的情景数：{(piv['C'] < piv[a] - 0.5).sum()}/20")
        print("A' 选中：", sorted(S.name[np.flatnonzero(yAf)]))
    if 2 in parts:
        js = np.flatnonzero(S.name.str.contains("云表镇第二初级中学"))
        print("云表二中候选：", list(S.name[js]), "在 B/C 中被选：", [bool(base[k][j]) for k in "BC" for j in js])
        closed = np.zeros(len(S), bool)
        closed[js] = True
        ev = pd.concat([evaluate(E, base["C"], "C"), evaluate(E, base["C"], "C 固定选址、云表二中失效", closed),
                        evaluate(E, base["B"], "B"), evaluate(E, base["B"], "B 固定选址、云表二中失效", closed)])
        yC2 = solve_bc(E, ("C",), forbid=closed)["C"]
        ev = pd.concat([ev, evaluate(E, yC2, "C 预先排除云表二中重新选址", closed)])
        ev.to_csv(out / "closure_eval.csv", index=False, encoding="utf-8-sig")
        sm = summ(ev)
        sm.to_csv(out / "closure_summary.csv", encoding="utf-8-sig")
        print(sm.to_string())
        print("排除后新增选址：", sorted(set(S.name[np.flatnonzero(yC2 & ~base["C"])])),
              "；被替换：", sorted(set(S.name[np.flatnonzero(base["C"] & ~yC2)])))
    if 3 in parts:
        rows = []
        for wu in (1e3, 1e5):
            q.W_U = wu
            r = solve_bc(E)
            ev = pd.concat([evaluate(E, r["B"], "B"), evaluate(E, r["C"], "C")])
            s = summ(ev).reset_index()
            s["W_U"] = wu
            rows.append(s)
            print(f"W_U={wu:g}\n", s.to_string())
        q.W_U = 1e4
        pd.concat(rows).to_csv(out / "wu_summary.csv", index=False, encoding="utf-8-sig")
    if 4 in parts:
        tw = gpd.read_file(q.RAW / "admin/hengzhou_townships.geojson").to_crs(E["V"].crs)
        town = gpd.sjoin(E["V"][["geometry"]], tw[["town", "geometry"]], how="left", predicate="within")
        town = town[~town.index.duplicated()].town.reindex(E["V"].index)
        asm = pd.read_csv(q.ROOT / "outputs" / "p4" / "assessment.csv")
        rr = dict(zip(asm["乡镇"], asm["综合风险R"] / asm["综合风险R"].max()))
        top6 = set(asm.sort_values("综合排名")["乡镇"].head(6))
        rt = town.map(rr).fillna(min(rr.values())).values
        act = E["act"]
        wu, um = (1 + rt)[act], town.isin(top6).values[act]
        bj = [E["bj_all"][i] for i in act]
        yCR = solve([(o[0], o[1][act], o[2][act], o[3]) for o in E["opt"]], E["cap"], E["K"], bj=bj, wu=wu)[0]
        ev = pd.concat([evaluate(E, base["C"], "C 等权", umask=um), evaluate(E, yCR, "C+R 风险加权", wu=wu, umask=um)])
        ev.to_csv(out / "risk_eval.csv", index=False, encoding="utf-8-sig")
        sm = ev.groupby("策略").agg(平均未安置=("未安置", "mean"), 前六镇平均未安置=("未安置_掩膜村", "mean"),
                                  最坏未安置=("未安置", "max"), 平均转移分钟=("平均转移分钟", "mean")).round(1)
        sm.to_csv(out / "risk_summary.csv", encoding="utf-8-sig")
        print("前六镇：", sorted(top6), "；需求村中属于前六镇：", int(um.sum()), "/", len(um))
        print(sm.to_string())
        print("C+R 与 C 选址差异：+", sorted(set(S.name[np.flatnonzero(yCR & ~base["C"])])),
              " −", sorted(set(S.name[np.flatnonzero(base["C"] & ~yCR)])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--part", default="1,2,3,4")
    a = ap.parse_args()
    main(a.K, {int(x) for x in a.part.split(",")})
