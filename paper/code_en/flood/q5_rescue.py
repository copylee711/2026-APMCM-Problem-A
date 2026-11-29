"""Problem 5: Post-disaster 24-48 h shelter siting and evacuation allocation (two-stage stochastic programming), decision time: 07-06 evening.

Uses only information available at decision time: LT-1B 07-06 18:41 same-track change detection + Jilin-1 07-06 ~19:45 ponding detection (Problem 4 flood map).
Scenarios (spatially consistent: each scenario jointly determines village demand, passable roads, and available shelters):
  3 flood maps x 3 road-cut thresholds (segment impassable if flooded >= 50 / 100 / 200 m) = 9 equiprobable optimization scenarios:
    base: decision flood map F; expanded: F U low-confidence fringe within 300 m (LT-1B uncertain flip, model prob 0.3-0.5);
    contracted: retain only patches >= 5 ha.
  20 holdout evaluation scenarios: keep base patches independently (p = 0.85) U add fringe patches (p = 0.5), road threshold ~ U(30, 250) m.
Demand: village/residents committee points as demand nodes; WorldPop (7th-census calibrated) cells assigned to nearest village; demand = cell flood fraction x population (full evacuation).
Candidate shelters: emergency shelters, middle/vocational schools, primary schools, stadiums/sports venues, township governments (nominal capacities, +/-50% sensitivity);
  shelters within 50 m of flooding in a scenario are unavailable.
Model: Stage 1 opens K shelters (y); Stage 2 assigns road evacuations x_ijs (village-shelter pairs reachable within 90 min),
  boat relay transfers b_ijs (to open shelters within straight-line B_DIST, consuming shelter capacity), and unsheltered u_is:
  min sum_s p_s [ sum t_ijs x_ijs + W_B sum b_ijs + W_U sum u_is ]
  s.t. sum_j x_ijs + sum_j b_ijs + u_is = d_is; sum_i (x_ijs + b_ijs) <= C_j y_j (0 if flooded in scenario); sum_j y_j = K; sum b_ijs <= BOAT
  Boats only overcome road cuts without adding extra beds (shared capacity with road arrivals).
Information strategies (same K, capacity, boat limit): A no-RS (empirical prior from villages within 500 m of rivers, intact road network);
  B deterministic-RS (base map + 100 m single scenario); C stochastic-RS (9 scenarios). Compare on holdout scenarios with fixed y by re-solving Stage 2.
Run: uv run python -m flood.q5_rescue [--K 20]   Output: outputs/p5/
"""
from __future__ import annotations

import argparse
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pulp
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .change_lt1b import mmu
from .data import ROOT
from .q4_impact import CENSUS, SPEED

P3, P4, OUT = ROOT / "outputs" / "p3", ROOT / "outputs" / "p4", ROOT / "outputs" / "p5"
PROC, RAW = ROOT / "data" / "proc" / "hengzhou", ROOT / "data" / "raw"
T_CUT = 90.0
W_U, W_B = 10_000.0, 240.0       # 1 unsheltered person = 10,000 person-min; 1 boat transfer = 240 person-min (4 h equiv.)
NEAR = 25                        # Max nearest reachable candidate shelters per village
BOAT = 3000                      # 24 h boat/UAV transfer capacity (persons; tested in sensitivity)
B_DIST, B_NEAR = 15_000.0, 15     # Boat relay: nearest 15 candidate shelters within 15 km straight-line
CAP = {"emergency_shelter": 2000, "middle_school": 1000, "vocational_school": 1000, "stadium": 1500, "sports_venue": 500,
       "basketball_court": 500, "primary_school": 400, "township_gov": 300}


# ---------------- Data preparation ----------------
def scenario_maps(ref, rng, n_hold=20):
    F = rasterio.open(P4 / "flood_0706.tif").read(1).astype(bool)
    c6 = rasterio.open(P3 / "change_lt1b.tif").read(1)
    p6 = rasterio.open(P3 / "prob_lt1b_0706.tif").read(1)
    pj = rasterio.open(P3 / "prob_jz1_0706.tif").read(1)
    near = ndi.binary_dilation(F, iterations=30)
    fringe = near & ~F & ((c6 == 5) | ((p6 != 255) & (p6 > 0.3 * 254)) | ((pj != 255) & (pj > 0.3 * 254)))
    fringe = mmu(fringe, 50)
    maps = {"base": F, "expanded": F | fringe, "contracted": mmu(F, 500)}
    lf, nf = ndi.label(F, structure=np.ones((3, 3)))
    le, ne = ndi.label(fringe, structure=np.ones((3, 3)))
    hold = []
    for _ in range(n_hold):
        keep = np.r_[False, rng.random(nf) < 0.85]
        add = np.r_[False, rng.random(ne) < 0.5]
        hold.append((keep[lf] | add[le], float(rng.uniform(30, 250))))
    return maps, hold


def road_samples(ref):
    """OSM road network: nodes, edges (travel minutes), and 10 m edge-sample pixel indices (elevated segments excluded)."""
    j = json.load(open(RAW / "osm/roads.json", encoding="utf-8"))
    to = Transformer.from_crs("EPSG:4326", ref.crs, always_xy=True)
    inv = ~ref.transform
    H, W = ref.shape
    nid, xy = {}, []
    ea, eb, et, s_e, s_r, s_c, s_l = [], [], [], [], [], [], []
    for w in j["elements"]:
        t = w.get("tags", {})
        hw = t.get("highway")
        if w.get("type") != "way" or hw not in SPEED or "geometry" not in w:
            continue
        elev = t.get("bridge", "no") != "no" or "tunnel" in t or hw in ("motorway", "motorway_link")
        pts = np.array([to.transform(p["lon"], p["lat"]) for p in w["geometry"]])
        ids = []
        for k, n in enumerate(w["nodes"]):
            if n not in nid:
                nid[n] = len(xy)
                xy.append(pts[k])
            ids.append(nid[n])
        for k in range(len(ids) - 1):
            p, q = pts[k], pts[k + 1]
            L = float(np.hypot(*(q - p)))
            e = len(ea)
            ea.append(ids[k]); eb.append(ids[k + 1]); et.append(L / (SPEED[hw] / 3.6) / 60)
            if elev:
                continue
            n = max(int(L / 10), 1)
            s = p + (q - p) * (np.arange(n) + 0.5)[:, None] / n
            c, r = inv * (s[:, 0], s[:, 1])
            c, r = np.floor(c).astype(int), np.floor(r).astype(int)
            ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
            s_e += [e] * int(ok.sum()); s_r += list(r[ok]); s_c += list(c[ok]); s_l += [L / n] * int(ok.sum())
    return (np.array(xy), np.array(ea), np.array(eb), np.array(et),
            (np.array(s_e), np.array(s_r), np.array(s_c), np.array(s_l)))


def wet_length(samples, M, n_edges):
    e, r, c, l = samples
    return np.bincount(e, weights=l * M[r, c], minlength=n_edges)


def demand_points(ref, county):
    g = pd.read_csv(RAW / "amap/poi_government.csv")
    g = g[(g.adname == "Hengzhou") & g.name.str.contains("Villagers Committee|Residents Committee|Village Committee|Neighborhood Committee|Village Office|Community")
          & ~g.name.str.contains("Service Window|Service Station|Service Center|Health|Police")]
    v = gpd.GeoDataFrame(g, geometry=gpd.points_from_xy(g.lon_wgs84, g.lat_wgs84), crs="EPSG:4326").to_crs(ref.crs)
    v = v.drop_duplicates(subset=["name"]).reset_index(drop=True)
    with rasterio.open(RAW / "hengzhou/pop/worldpop2025_constrained_county100m.tif") as d:
        pop = np.where(d.read(1) > 0, d.read(1), 0).astype(np.float64)
        ptr, pcrs = d.transform, d.crs
    inside = rasterize(county.to_crs(pcrs).geometry, out_shape=pop.shape, transform=ptr).astype(bool)
    pop *= CENSUS / pop[inside].sum()
    pop[~inside] = 0
    rr, cc = np.nonzero(pop > 0)
    px, py = rasterio.transform.xy(ptr, rr, cc)
    gx, gy = Transformer.from_crs(pcrs, ref.crs, always_xy=True).transform(np.array(px), np.array(py))
    _, vi = cKDTree(np.c_[v.geometry.x, v.geometry.y]).query(np.c_[gx, gy])
    return v, dict(pop=pop, ptr=ptr, pcrs=pcrs, rr=rr, cc=cc, vi=vi)


def village_demand(M, ref, P, nv):
    frac = np.zeros(P["pop"].shape, np.float32)
    reproject(M.astype(np.float32), frac, src_transform=ref.transform, src_crs=ref.crs, dst_transform=P["ptr"],
              dst_crs=P["pcrs"], resampling=Resampling.average, dst_nodata=0)
    w = P["pop"][P["rr"], P["cc"]] * frac[P["rr"], P["cc"]]
    return np.bincount(P["vi"], weights=w, minlength=nv)


def shelters(ref):
    rows = []
    for f, rule in (("shelters", lambda t, n: "emergency_shelter"),
                    ("schools", lambda t, n: next((k for k in ("middle_school", "vocational_school", "primary_school") if t.endswith(k)), None)),
                    ("sports_venues", lambda t, n: next((k for k in ("stadium", "sports_venue", "basketball_court") if t.endswith(k)), None)),
                    ("government", lambda t, n: "township_gov" if ("People's Government" in n and ("Town" in n or "Township" in n)) else None)):
        d = pd.read_csv(RAW / f"amap/poi_{f}.csv")
        d = d[d.adname == "Hengzhou"]
        for _, r in d.iterrows():
            k = rule(str(r.type), str(r.name))
            if k in ("sports_venue", "basketball_court") and not any(w in str(r["name"]) for w in ("Sports", "Athletic Field", "Court", "Plaza", "Basketball")):
                continue
            if k:
                rows.append(dict(name=r["name"], kind=k, cap=CAP[k], lon=r.lon_wgs84, lat=r.lat_wgs84))
    s = pd.DataFrame(rows).drop_duplicates(subset=["name"]).reset_index(drop=True)
    return gpd.GeoDataFrame(s, geometry=gpd.points_from_xy(s.lon, s.lat), crs="EPSG:4326").to_crs(ref.crs)


def point_flooded(g, M, ref, buf=5):
    Md = ndi.binary_dilation(M, iterations=buf)
    c, r = ~ref.transform * (g.geometry.x.values, g.geometry.y.values)
    c, r = np.floor(c).astype(int), np.floor(r).astype(int)
    ok = (r >= 0) & (r < M.shape[0]) & (c >= 0) & (c < M.shape[1])
    out = np.zeros(len(g), bool)
    out[ok] = Md[r[ok], c[ok]]
    return out


def travel(net, wet, thr, vnode, snode, voff, soff):
    xy, ea, eb, et, _ = net
    keep = wet < thr
    n = len(xy)
    A = coo_matrix((np.r_[et[keep], et[keep]], (np.r_[ea[keep], eb[keep]], np.r_[eb[keep], ea[keep]])), shape=(n, n)).tocsr()
    D = dijkstra(A, indices=vnode, limit=T_CUT)
    T = D[:, snode] + voff[:, None] + soff[None, :]
    T[T > T_CUT] = np.inf
    return T


# ---------------- Optimization ----------------
def solve(scen, cap_all, K, y_fixed=None, boat=BOAT, bj=None, wu=None, umask=None):
    """scen: list of (p, d[i], T[i,j], avail[j]); bj[i]: candidate shelters reachable from village i by boat relay.
    Return y and per-scenario results. wu scales the unsheltered penalty per village (default 1; supplementary
    experiments use Problem 4 township risk). umask selects villages for a separate unsheltered count."""
    nv, ns = len(scen[0][1]), len(cap_all)
    prob = pulp.LpProblem("shelter", pulp.LpMinimize)
    if y_fixed is None:
        y = [prob.add_variable(f"y{j}", cat="Binary") for j in range(ns)]
        prob += pulp.lpSum(y) == K
    else:
        y = list(y_fixed)
    obj, recs = [], []
    for k, (p, d, T, av) in enumerate(scen):
        I = np.flatnonzero(d > 0.5)
        x, Ji = {}, {}
        for i in I:
            cand = np.flatnonzero(np.isfinite(T[i]) & av)
            Ji[i] = cand[np.argsort(T[i, cand])[:NEAR]]          # Only consider the NEAR closest reachable shelters per village
            for j in Ji[i]:
                x[i, j] = prob.add_variable(f"x{k}_{i}_{j}", lowBound=0)
        b = {(i, j): prob.add_variable(f"b{k}_{i}_{j}", lowBound=0) for i in I for j in bj[i] if av[j]}
        u = {i: prob.add_variable(f"u{k}_{i}", lowBound=0) for i in I}
        bi = {}
        for (i, j), v in b.items():
            bi.setdefault(i, []).append(v)
        for i in I:
            prob += pulp.lpSum(x[i, j] for j in Ji[i]) + pulp.lpSum(bi.get(i, [])) + u[i] == float(d[i])
        byj = {}
        for (i, j), v in list(x.items()) + list(b.items()):
            byj.setdefault(j, []).append(v)
        for j, vs in byj.items():
            prob += pulp.lpSum(vs) <= cap_all[j] * y[j]
        prob += pulp.lpSum(b.values()) <= boat
        obj.append(p * (pulp.lpSum(T[i, j] * v for (i, j), v in x.items()) + W_B * pulp.lpSum(b.values())
                        + W_U * pulp.lpSum((1.0 if wu is None else float(wu[i])) * v for i, v in u.items())))
        recs.append((x, b, u, I, T))
    prob += pulp.lpSum(obj)
    sol = prob.solve(pulp.HiGHS(msg=False, timeLimit=600, gapRel=0.005))
    yv = np.array([round(v.value() or 0) if y_fixed is None else v for v in y]).astype(bool)
    res = []
    for x, b, u, I, T in recs:
        xs = sum(v.value() or 0 for v in x.values())
        pm = sum((v.value() or 0) * T[i, j] for (i, j), v in x.items())
        res.append(dict(by_road=xs,
                        by_boat=sum(v.value() or 0 for v in b.values()), unsheltered=sum(v.value() or 0 for v in u.values()),
                        mean_minutes=pm / max(xs, 1)))
        if umask is not None:
            res[-1]["unsheltered_masked_villages"] = sum(v.value() or 0 for i, v in u.items() if umask[i])
    return yv, res, str(getattr(sol, "status", sol)).split("(")[0].strip()


def main(K=20, seed=0, cap_scale=1.0, boat=BOAT):
    """cap_scale: uniform shelter capacity multiplier (sensitivity); boat: 24 h boat/UAV transfer capacity. Non-default runs write to K{K}_cap{..}_boat{..}/."""
    global OUT
    rng = np.random.default_rng(seed)
    tag = f"K{K}" if (cap_scale == 1.0 and boat == BOAT) else f"K{K}_cap{cap_scale:g}_boat{boat}"
    OUT = ROOT / "outputs" / "p5" / tag
    OUT.mkdir(parents=True, exist_ok=True)
    ref = rasterio.open(PROC / "opt_pre_core10m.tif")
    county = gpd.read_file(RAW / "osm/hengzhou_boundary.geojson")
    maps, hold = scenario_maps(ref, rng)
    net = road_samples(ref)
    xy = net[0]
    tree = cKDTree(xy)
    V, P = demand_points(ref, county)
    S = shelters(ref)
    dv, vnode = tree.query(np.c_[V.geometry.x, V.geometry.y])
    ds, snode = tree.query(np.c_[S.geometry.x, S.geometry.y])
    voff, soff = dv / (5 / 3.6) / 60, ds / (5 / 3.6) / 60          # Off-road walking access at 5 km/h
    cap = S.cap.values.astype(float) * cap_scale
    nedge = len(net[1])

    def make(M, thr, p):
        d = village_demand(M, ref, P, len(V))
        return d, travel(net, wet_length(net[4], M, nedge), thr, vnode, snode, voff, soff), ~point_flooded(S, M, ref)

    # Optimization scenarios
    opt = []
    for mname, M in maps.items():
        for thr in (50.0, 100.0, 200.0):
            d, T, av = make(M, thr, 1 / 9)
            opt.append((1 / 9, d, T, av, mname, thr))
    act = np.flatnonzero(np.max([o[1] for o in opt], axis=0) > 0.5)        # Villages with positive demand in at least one scenario
    print(f"Demand villages: {len(act)}; candidate shelters: {len(S)}; optimization scenario demands (persons):",
          [round(o[1].sum()) for o in opt])
    sub = lambda o: (o[0], o[1][act], o[2][act], o[3])

    # Strategy A (no-RS): empirical prior = 0.3 x population for villages within 500 m of rivers, intact road network
    riv = gpd.read_file(next((RAW / "ncdc/x_river_network").rglob("*.shp"))).to_crs(ref.crs)
    near_river = V.geometry.apply(lambda g: riv.distance(g).min() < 500).values
    popv = np.bincount(P["vi"], weights=P["pop"][P["rr"], P["cc"]], minlength=len(V))
    dA = np.where(near_river, popv * 0.3, 0)[act]
    dA *= opt[1][1][act].sum() / max(dA.sum(), 1)                         # Scale total demand to match base scenario to isolate spatial allocation
    TA = travel(net, np.zeros(nedge), np.inf, vnode[act], snode, voff[act], soff)
    vxy = np.c_[V.geometry.x, V.geometry.y][act]
    dd, jj = cKDTree(np.c_[S.geometry.x, S.geometry.y]).query(vxy, k=B_NEAR)
    bj = [jj[i][dd[i] <= B_DIST] for i in range(len(act))]
    yA, _, stA = solve([(1.0, dA, TA, np.ones(len(S), bool))], cap, K, boat=boat, bj=bj)
    yB, _, stB = solve([sub(opt[1])], cap, K, boat=boat, bj=bj)                             # Base map + 100 m
    yC, _, stC = solve([sub(o) for o in opt], cap, K, boat=boat, bj=bj)
    print("Solver status:", stA, stB, stC)

    # Holdout evaluation
    rows = []
    for h, (M, thr) in enumerate(hold):
        d, T, av = make(M, thr, 1.0)
        sc = [(1.0, d[act], T[act], av)]
        for name, y in (("A no-RS", yA), ("B deterministic-RS", yB), ("C stochastic-RS", yC)):
            _, res, _ = solve(sc, cap, K, y_fixed=y, boat=boat, bj=bj)
            rows.append(dict(holdout_scenario=h, road_threshold_m=round(thr), demand=d[act].sum(), strategy=name, **res[0]))
    ev = pd.DataFrame(rows)
    ev.to_csv(OUT / "holdout_eval.csv", index=False, encoding="utf-8-sig")
    sm = ev.groupby("strategy").agg(mean_demand=("demand", "mean"), mean_unsheltered=("unsheltered", "mean"), worst_unsheltered=("unsheltered", "max"),
                              mean_boat=("by_boat", "mean"), mean_minutes=("mean_minutes", "mean")).round(1)
    sm.to_csv(OUT / "holdout_summary.csv", encoding="utf-8-sig")
    sel = []
    for name, y in (("A", yA), ("B", yB), ("C", yC)):
        for j in np.flatnonzero(y):
            sel.append(dict(strategy=name, shelter=S.name[j], kind=S.kind[j], capacity=S.cap[j],
                            lon=round(S.lon[j], 5), lat=round(S.lat[j], 5)))
    pd.DataFrame(sel).to_csv(OUT / "selected_shelters.csv", index=False, encoding="utf-8-sig")
    print(sm.to_string())
    print("Shelters selected by all three strategies:", sorted(set(S.name[np.flatnonzero(yA & yB & yC)])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--cap", type=float, default=1.0, help="Capacity scaling factor")
    ap.add_argument("--boat", type=int, default=BOAT, help="24 h boat transfer capacity (persons)")
    a = ap.parse_args()
    main(a.K, cap_scale=a.cap, boat=a.boat)
