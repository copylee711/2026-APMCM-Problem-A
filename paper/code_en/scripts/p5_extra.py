"""Problem 5 supplementary experiments (reviewer request). Data, scenarios and solver match flood/q5_rescue.py. Default K = 30.

1. Strategy A' uses no remote sensing: demand is 30% of the population of all villages within 500 m of a river,
   with intact roads. Evaluate A' on 20 holdout scenarios alongside the original A, which restricts demand to
   villages identified by remote sensing and scales it to the same total.
2. Shelter failure: close Yunbiao No. 2 Junior High School in all holdouts. All three strategies selected it,
   and later reports indicated nearly 5 m of flooding. (a) Keep other sites fixed and reallocate in stage two.
   (b) Reoptimize stage-one siting under strategy C with the school excluded to assess possible substitutes.
3. Unsheltered penalty: solve B and C with W_U = 1e3 and 1e5 (baseline 1e4). Report mean unsheltered
   population and mean evacuation time on the holdouts.
4. Use the Problem 4 assessment in both stages of strategy C+R. Multiply each village's unsheltered penalty
   by 1 + R_town / max R using township composite risk from outputs/p4/assessment.csv. Compare C+R with
   equal-weight C on unsheltered population overall and in the six highest-risk townships.
Run: uv run python scripts/p5_extra.py [--K 30] [--part 1,2,3]   Output: outputs/p5/extra_K30/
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
        rows.append(dict(strategy=name, holdout_scenario=h, demand=d[act].sum(), **res[0]))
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
    riv = gpd.read_file(next((RAW / "ncdc/x_river_network").rglob("*.shp"))).to_crs(V.crs)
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
    print(f"A({'free' if free else 'matched'}) total demand {dA.sum():.0f}, villages with demand {(dA > 0.5).sum()}, solver status {st}")
    return y


def summ(df):
    return df.groupby("strategy").agg(mean_demand=("demand", "mean"), mean_unsheltered=("unsheltered", "mean"), worst_unsheltered=("unsheltered", "max"),
                                mean_minutes=("mean_minutes", "mean")).round(1)


def main(K, parts):
    out = q.ROOT / "outputs" / "p5" / f"extra_K{K}"
    out.mkdir(parents=True, exist_ok=True)
    E = setup(K)
    S = E["S"]
    base = solve_bc(E)
    if 1 in parts:
        yAm, yAf = strategy_a(E, free=False), strategy_a(E, free=True)
        ev = pd.concat([evaluate(E, yAm, "A original (RS demand villages, matched total)"), evaluate(E, yAf, "A' no-RS (countywide river proximity prior)"),
                        evaluate(E, base["B"], "B"), evaluate(E, base["C"], "C")])
        ev.to_csv(out / "a_free_eval.csv", index=False, encoding="utf-8-sig")
        sm = summ(ev)
        sm.to_csv(out / "a_free_summary.csv", encoding="utf-8-sig")
        print(sm.to_string())
        piv = ev.pivot_table(index="holdout_scenario", columns="strategy", values="unsheltered")
        for a in piv.columns:
            if a != "C":
                print(f"C outperforms {a} in scenarios: {(piv['C'] < piv[a] - 0.5).sum()}/20")
        print("Sites selected by A':", sorted(S.name[np.flatnonzero(yAf)]))
    if 2 in parts:
        js = np.flatnonzero(S.name.str.contains("Yunbiao Town No. 2 Junior High School"))
        print("Yunbiao No. 2 candidates:", list(S.name[js]), "Selected by B/C:", [bool(base[k][j]) for k in "BC" for j in js])
        closed = np.zeros(len(S), bool)
        closed[js] = True
        ev = pd.concat([evaluate(E, base["C"], "C"), evaluate(E, base["C"], "C fixed sites, Yunbiao No. 2 closed", closed),
                        evaluate(E, base["B"], "B"), evaluate(E, base["B"], "B fixed sites, Yunbiao No. 2 closed", closed)])
        yC2 = solve_bc(E, ("C",), forbid=closed)["C"]
        ev = pd.concat([ev, evaluate(E, yC2, "C reoptimized with Yunbiao No. 2 excluded", closed)])
        ev.to_csv(out / "closure_eval.csv", index=False, encoding="utf-8-sig")
        sm = summ(ev)
        sm.to_csv(out / "closure_summary.csv", encoding="utf-8-sig")
        print(sm.to_string())
        print("Sites added after exclusion:", sorted(set(S.name[np.flatnonzero(yC2 & ~base["C"])])),
              "Sites replaced:", sorted(set(S.name[np.flatnonzero(base["C"] & ~yC2)])))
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
        rr = dict(zip(asm["township"], asm["composite_risk_r"] / asm["composite_risk_r"].max()))
        top6 = set(asm.sort_values("composite_rank")["township"].head(6))
        rt = town.map(rr).fillna(min(rr.values())).values
        act = E["act"]
        wu, um = (1 + rt)[act], town.isin(top6).values[act]
        bj = [E["bj_all"][i] for i in act]
        yCR = solve([(o[0], o[1][act], o[2][act], o[3]) for o in E["opt"]], E["cap"], E["K"], bj=bj, wu=wu)[0]
        ev = pd.concat([evaluate(E, base["C"], "C equal weights", umask=um), evaluate(E, yCR, "C+R risk weights", wu=wu, umask=um)])
        ev.to_csv(out / "risk_eval.csv", index=False, encoding="utf-8-sig")
        sm = ev.groupby("strategy").agg(mean_unsheltered=("unsheltered", "mean"), mean_unsheltered_top6=("unsheltered_masked_villages", "mean"),
                                  worst_unsheltered=("unsheltered", "max"), mean_minutes=("mean_minutes", "mean")).round(1)
        sm.to_csv(out / "risk_summary.csv", encoding="utf-8-sig")
        print("Top six townships:", sorted(top6), "Demand villages in the top six:", int(um.sum()), "/", len(um))
        print(sm.to_string())
        print("C+R site changes relative to C: +", sorted(set(S.name[np.flatnonzero(yCR & ~base["C"])])),
              " −", sorted(set(S.name[np.flatnonzero(base["C"] & ~yCR)])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--part", default="1,2,3,4")
    a = ap.parse_args()
    main(a.K, {int(x) for x in a.part.split(",")})
