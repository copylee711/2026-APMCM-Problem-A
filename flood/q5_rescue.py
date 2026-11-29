"""第5问：灾后 24–48 小时避难点选址 + 转移分配（两阶段随机规划），决策时点 7月6日晚。

只用决策时点可得的信息：LT-1B 07-06 18:41 同轨变化检测 + 吉林一号 07-06 约 19:45 积水检测（第4问淹没图）。
情景（空间一致：每个情景同时决定村级需求、可行道路、可用安置点）：
  淹没图 3 种 × 道路断开阈值 3 种（路段淹没 ≥ 50 / 100 / 200 m 不可通行）= 9 个等概率优化情景
    基准：决策淹没图 F；扩张：F ∪ 300 m 内的低置信边缘（LT-1B 不确定翻转、模型概率 0.3–0.5）；
    收缩：只保留 ≥ 5 ha 的斑块。
  留出评估情景 20 个：基准图逐斑块保留（p = 0.85）∪ 边缘斑块随机加入（p = 0.5），道路阈值 U(30, 250) m。
需求：村（居）委会点为需求点，WorldPop（七普校准）格点就近归村，需求 = 格内淹没比例 × 人口（全部转移）。
候选安置点：应急避难场所、中学/职校、小学、综合体育馆/运动场所、乡镇政府（容量为代表值，敏感性 ±50%）；
  情景中距淹没 50 m 内的安置点不可用。
模型：一阶段开放 K 个安置点（y），二阶段各情景分配 x_ijs（只允许 90 分钟内可达的村—点对）、
  舟艇接力转运 b_ijs（送往直线 B_DIST 内的已开放安置点，占用该点容量）、未安置 u_is：
  min Σ_s p_s [ Σ t_ijs x_ijs + W_B Σ b_ijs + W_U Σ u_is ]
  s.t. Σ_j x_ijs + Σ_j b_ijs + u_is = d_is；Σ_i (x_ijs + b_ijs) ≤ C_j y_j（情景中被淹则 0）；Σ_j y_j = K；Σ b_ijs ≤ BOAT
  舟艇只解决"路不通"，不额外增加床位（旧版 b_is 不占容量，等于免费扩容，已改）。
信息策略（同一 K、容量、舟艇能力）：A 无遥感（需求按沿河 500 m 村庄人口的经验先验，路网完好）；
  B 确定性遥感（基准图 + 100 m 阈值单情景）；C 不确定性遥感（9 情景）。在留出情景上固定 y、重解二阶段比较。
运行：uv run python -m flood.q5_rescue [--K 20]   输出 outputs/p5/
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
W_U, W_B = 10_000.0, 240.0       # 未安置 1 人 = 1 万人·分钟；舟艇转运 1 人 = 240 人·分钟（等效 4 小时）
NEAR = 25                        # 每个村候选的最近可达安置点数
BOAT = 3000                      # 24 小时内舟艇/无人机可转运人数（假设，作敏感性）
B_DIST, B_NEAR = 15_000.0, 15     # 舟艇接力：送往直线 15 km 内最近的 15 个候选安置点
CAP = {"应急避难场所": 2000, "中学": 1000, "职业技术学校": 1000, "综合体育馆": 1500, "运动场所": 500,
       "篮球场馆": 500, "小学": 400, "乡镇政府": 300}


# ---------------- 数据准备 ----------------
def scenario_maps(ref, rng, n_hold=20):
    F = rasterio.open(P4 / "flood_0706.tif").read(1).astype(bool)
    c6 = rasterio.open(P3 / "change_lt1b.tif").read(1)
    p6 = rasterio.open(P3 / "prob_lt1b_0706.tif").read(1)
    pj = rasterio.open(P3 / "prob_jz1_0706.tif").read(1)
    near = ndi.binary_dilation(F, iterations=30)
    fringe = near & ~F & ((c6 == 5) | ((p6 != 255) & (p6 > 0.3 * 254)) | ((pj != 255) & (pj > 0.3 * 254)))
    fringe = mmu(fringe, 50)
    maps = {"基准": F, "扩张": F | fringe, "收缩": mmu(F, 500)}
    lf, nf = ndi.label(F, structure=np.ones((3, 3)))
    le, ne = ndi.label(fringe, structure=np.ones((3, 3)))
    hold = []
    for _ in range(n_hold):
        keep = np.r_[False, rng.random(nf) < 0.85]
        add = np.r_[False, rng.random(ne) < 0.5]
        hold.append((keep[lf] | add[le], float(rng.uniform(30, 250))))
    return maps, hold


def road_samples(ref):
    """OSM 路网：节点、边（行程分钟）、边上 10 m 采样点的像元索引（高架路段不采样）。"""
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
    g = pd.read_csv(RAW / "amap/poi_政府.csv")
    g = g[(g.adname == "横州市") & g.name.str.contains("村民委员会|居民委员会|村委会|居委会|村委|社区")
          & ~g.name.str.contains("服务窗口|服务站|服务中心|卫生|警务")]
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
    for f, rule in (("避难场所", lambda t, n: "应急避难场所"),
                    ("学校", lambda t, n: next((k for k in ("中学", "职业技术学校", "小学") if t.endswith(k)), None)),
                    ("体育场馆", lambda t, n: next((k for k in ("综合体育馆", "运动场所", "篮球场馆") if t.endswith(k)), None)),
                    ("政府", lambda t, n: "乡镇政府" if ("人民政府" in n and ("镇" in n or "乡" in n)) else None)):
        d = pd.read_csv(RAW / f"amap/poi_{f}.csv")
        d = d[d.adname == "横州市"]
        for _, r in d.iterrows():
            k = rule(str(r.type), str(r.name))
            if k in ("运动场所", "篮球场馆") and not any(w in str(r["name"]) for w in ("体育", "运动场", "球场", "广场", "篮球")):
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


# ---------------- 优化 ----------------
def solve(scen, cap_all, K, y_fixed=None, boat=BOAT, bj=None, wu=None, umask=None):
    """scen: list of (p, d[i], T[i,j], avail[j])；bj[i]：村 i 可经舟艇接力送达的候选安置点。返回 y、各情景结果。
    wu：各村未安置惩罚倍数（默认全为 1；补充实验用第4问乡镇综合风险加权）；umask：另报这些村的未安置人数。"""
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
            Ji[i] = cand[np.argsort(T[i, cand])[:NEAR]]          # 每村只考虑最近的 NEAR 个可达安置点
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
        res.append(dict(道路安置=xs,
                        舟艇=sum(v.value() or 0 for v in b.values()), 未安置=sum(v.value() or 0 for v in u.values()),
                        平均转移分钟=pm / max(xs, 1)))
        if umask is not None:
            res[-1]["未安置_掩膜村"] = sum(v.value() or 0 for i, v in u.items() if umask[i])
    return yv, res, str(getattr(sol, "status", sol)).split("(")[0].strip()


def main(K=20, seed=0, cap_scale=1.0, boat=BOAT):
    """cap_scale：安置点容量统一缩放（敏感性）；boat：舟艇/无人机 24 h 转运能力。非默认值输出到 K{K}_cap{..}_boat{..}/。"""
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
    voff, soff = dv / (5 / 3.6) / 60, ds / (5 / 3.6) / 60          # 离路距离按步行 5 km/h
    cap = S.cap.values.astype(float) * cap_scale
    nedge = len(net[1])

    def make(M, thr, p):
        d = village_demand(M, ref, P, len(V))
        return d, travel(net, wet_length(net[4], M, nedge), thr, vnode, snode, voff, soff), ~point_flooded(S, M, ref)

    # 优化情景
    opt = []
    for mname, M in maps.items():
        for thr in (50.0, 100.0, 200.0):
            d, T, av = make(M, thr, 1 / 9)
            opt.append((1 / 9, d, T, av, mname, thr))
    act = np.flatnonzero(np.max([o[1] for o in opt], axis=0) > 0.5)        # 任一情景有需求的村
    print(f"需求村 {len(act)} 个；候选安置点 {len(S)} 个；各优化情景需求（人）：",
          [round(o[1].sum()) for o in opt])
    sub = lambda o: (o[0], o[1][act], o[2][act], o[3])

    # A 无遥感：沿河 500 m 内村庄人口 × 0.3 作经验需求（人口在村内的转移比例假设），路网完好
    riv = gpd.read_file(next((RAW / "ncdc/x_河网数据").rglob("*.shp"))).to_crs(ref.crs)
    near_river = V.geometry.apply(lambda g: riv.distance(g).min() < 500).values
    popv = np.bincount(P["vi"], weights=P["pop"][P["rr"], P["cc"]], minlength=len(V))
    dA = np.where(near_river, popv * 0.3, 0)[act]
    dA *= opt[1][1][act].sum() / max(dA.sum(), 1)                         # 总量与基准情景对齐，只比较空间分配
    TA = travel(net, np.zeros(nedge), np.inf, vnode[act], snode, voff[act], soff)
    vxy = np.c_[V.geometry.x, V.geometry.y][act]
    dd, jj = cKDTree(np.c_[S.geometry.x, S.geometry.y]).query(vxy, k=B_NEAR)
    bj = [jj[i][dd[i] <= B_DIST] for i in range(len(act))]
    yA, _, stA = solve([(1.0, dA, TA, np.ones(len(S), bool))], cap, K, boat=boat, bj=bj)
    yB, _, stB = solve([sub(opt[1])], cap, K, boat=boat, bj=bj)                             # 基准图 + 100 m
    yC, _, stC = solve([sub(o) for o in opt], cap, K, boat=boat, bj=bj)
    print("求解状态", stA, stB, stC)

    # 留出评估
    rows = []
    for h, (M, thr) in enumerate(hold):
        d, T, av = make(M, thr, 1.0)
        sc = [(1.0, d[act], T[act], av)]
        for name, y in (("A 无遥感", yA), ("B 确定性遥感", yB), ("C 不确定性遥感", yC)):
            _, res, _ = solve(sc, cap, K, y_fixed=y, boat=boat, bj=bj)
            rows.append(dict(留出情景=h, 道路阈值m=round(thr), 需求=d[act].sum(), 策略=name, **res[0]))
    ev = pd.DataFrame(rows)
    ev.to_csv(OUT / "holdout_eval.csv", index=False, encoding="utf-8-sig")
    sm = ev.groupby("策略").agg(平均需求=("需求", "mean"), 平均未安置=("未安置", "mean"), 最坏未安置=("未安置", "max"),
                              平均舟艇=("舟艇", "mean"), 平均转移分钟=("平均转移分钟", "mean")).round(1)
    sm.to_csv(OUT / "holdout_summary.csv", encoding="utf-8-sig")
    sel = []
    for name, y in (("A", yA), ("B", yB), ("C", yC)):
        for j in np.flatnonzero(y):
            sel.append(dict(策略=name, 安置点=S.name[j], 类型=S.kind[j], 容量=S.cap[j],
                            经度=round(S.lon[j], 5), 纬度=round(S.lat[j], 5)))
    pd.DataFrame(sel).to_csv(OUT / "selected_shelters.csv", index=False, encoding="utf-8-sig")
    print(sm.to_string())
    print("三种策略共同选中的安置点：", sorted(set(S.name[np.flatnonzero(yA & yB & yC)])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--cap", type=float, default=1.0, help="容量缩放系数")
    ap.add_argument("--boat", type=int, default=BOAT, help="舟艇 24 h 转运能力（人）")
    a = ap.parse_args()
    main(a.K, cap_scale=a.cap, boat=a.boat)
