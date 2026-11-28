"""第4问 第一步：逐镇可解释影响量（决策时点 07-06 傍晚）。

淹没图（研究区 10 m 网格）：LT-1B 同轨变化检测有效处用其新增 G（07-06 18:41），其余处用吉林一号 SAR 简单积水检测
（07-06 约 19:45）；研究区外视为未观测（不计入，单列覆盖率）。
影响量：
  - 新增淹没面积与占比（占该镇研究区内面积）；抽样校正面积 = 制图面积 × 用户精度 / 生产者精度（LT-1B 图 0.81/0.78，两人独立判读 310 点、分歧裁定后，
    JZ1 图无独立样本，同用该系数并注明）。
  - 受淹人口：WorldPop 2025（100 m）先按七普常住人口 896,099 校准横州总量，再按格内淹没比例分摊（格内均匀假设），
    不再乘镇级淹没比例。
  - 受淹设施：学校、医疗（综合医院/卫生院/诊所）、村（居）委会点距淹没像元 50 m 内的个数。
  - 受淹道路：OSM 道路按 10 m 加密采样，落在淹没像元上的长度。
  - 医院可达性：OSM 路网（按道路等级设车速），以综合医院 + 卫生院为源点做多源最短路；灾中删去淹没长度 ≥ WET_MIN
    的路段（桥梁、隧道与高速公路按高于地面处理，不断开）
    并剔除被淹医院。统计"受淹人口"之外的"因道路中断失去医院服务的人口"（灾前 60 分钟内可达、灾中不可达或超过 60
    分钟）与"行程增加 15 分钟以上的人口"。
运行：uv run python -m flood.q4_impact   输出 outputs/p4/impact_township.csv、flood_0706.tif
"""
from __future__ import annotations

import json

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .data import ROOT

P3 = ROOT / "outputs" / "p3"
OUT = ROOT / "outputs" / "p4"
PROC = ROOT / "data" / "proc" / "hengzhou"
RAW = ROOT / "data" / "raw"
KM2 = 100 / 1e6
UA, PA = 0.81, 0.78
CENSUS = 896_099
SPEED = {"motorway": 80, "trunk": 60, "primary": 60, "secondary": 50, "tertiary": 40, "motorway_link": 40,
         "trunk_link": 40, "primary_link": 40, "secondary_link": 30, "tertiary_link": 30, "unclassified": 30,
         "residential": 25, "living_street": 15, "service": 15, "track": 15}
T_MAX, T_INC = 60.0, 15.0
WET_MIN = 100.0    # 路段淹没长度 ≥ 100 m 视为不可通行（无水深时的情景参数；50/200 m 作敏感性，输出在 outputs/p4/wet<阈值>/）


def flood_map(ref):
    c6 = rasterio.open(P3 / "change_lt1b.tif").read(1)
    jz = rasterio.open(P3 / "jz1_flood.tif").read(1).astype(bool)
    vj = rasterio.open(PROC / "sar_jz1_0706_core10m.tif").read(1) > 0
    F = np.where(c6 > 0, c6 == 3, jz)
    obs = (c6 > 0) | vj
    src = np.where(c6 > 0, 1, np.where(vj, 2, 0)).astype(np.uint8)    # 1 LT-1B，2 JZ1，0 未观测
    OUT.mkdir(parents=True, exist_ok=True)
    prof = ref.profile | dict(count=2, dtype="uint8", nodata=None, compress="deflate")
    with rasterio.open(OUT / "flood_0706.tif", "w", **prof) as o:
        o.write(F.astype(np.uint8), 1)
        o.write(src, 2)
    return F & obs, obs, src


def population(ref, F, county):
    """WorldPop 校准到七普总量；返回 (人口格网, 格内淹没比例, 网格 transform, crs)。"""
    with rasterio.open(RAW / "hengzhou/pop/worldpop2025_constrained_county100m.tif") as d:
        pop = np.where(d.read(1) > 0, d.read(1), 0).astype(np.float64)
        tr, crs = d.transform, d.crs
    inside = rasterize(county.to_crs(crs).geometry, out_shape=pop.shape, transform=tr).astype(bool)
    pop *= CENSUS / pop[inside].sum()
    pop[~inside] = 0
    frac = np.zeros(pop.shape, np.float32)
    reproject(F.astype(np.float32), frac, src_transform=ref.transform, src_crs=ref.crs, dst_transform=tr, dst_crs=crs,
              resampling=Resampling.average, src_nodata=None, dst_nodata=0)
    return pop, frac, tr, crs


def load_roads():
    j = json.load(open(RAW / "osm/roads.json", encoding="utf-8"))
    ways = []
    for w in j["elements"]:
        hw = w.get("tags", {}).get("highway")
        if w.get("type") != "way" or hw not in SPEED or "geometry" not in w:
            continue
        t = w.get("tags", {})
        elevated = t.get("bridge", "no") != "no" or "tunnel" in t or hw in ("motorway", "motorway_link")
        ways.append((w["nodes"], [(p["lon"], p["lat"]) for p in w["geometry"]], SPEED[hw], elevated))
    return ways


def build_graph(ways, ref, F):
    """路网图；每条边记录长度、行程分钟、是否穿过淹没像元、淹没长度。"""
    to = Transformer.from_crs("EPSG:4326", ref.crs, always_xy=True)
    inv = ~ref.transform
    H, W = F.shape
    G0 = nx.Graph()
    coords = {}
    flooded_len = 0.0
    for nodes, pts, v, elevated in ways:
        xy = np.array([to.transform(*p) for p in pts])
        for k in range(len(nodes) - 1):
            a, b = nodes[k], nodes[k + 1]
            p, q = xy[k], xy[k + 1]
            L = float(np.hypot(*(q - p)))
            n = max(int(L / 10), 1)
            s = p + (q - p) * (np.arange(n) + 0.5)[:, None] / n
            c, r = inv * (s[:, 0], s[:, 1])
            c, r = np.floor(c).astype(int), np.floor(r).astype(int)
            ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
            wet = np.zeros(n, bool)
            wet[ok] = F[r[ok], c[ok]]
            if elevated:               # 桥梁、隧道、高速公路（路堤）不因地表积水断开
                wet[:] = False
            G0.add_edge(a, b, t=L / (v / 3.6) / 60, wet=bool(wet.any()), wlen=wet.sum() * L / n, mid=(p + q) / 2)
            coords[a], coords[b] = tuple(p), tuple(q)
            flooded_len += wet.sum() * L / n
    return G0, coords


def nearest_time(G, coords, src_nodes):
    """多源 Dijkstra：每个节点到最近源点的分钟数。"""
    d = nx.multi_source_dijkstra_path_length(G, set(src_nodes), weight="t")
    return d


def main():
    ref = rasterio.open(PROC / "opt_pre_core10m.tif")
    county = gpd.read_file(RAW / "osm/hengzhou_boundary.geojson")
    tw = gpd.read_file(RAW / "admin/hengzhou_townships.geojson").to_crs(ref.crs)
    F, obs, src = flood_map(ref)
    lab = rasterize([(g, i + 1) for i, g in enumerate(tw.geometry)], out_shape=ref.shape, transform=ref.transform,
                    dtype="int16")

    pop, frac, ptr, pcrs = population(ref, F, county)
    tw_p = tw.to_crs(pcrs)
    plab = rasterize([(g, i + 1) for i, g in enumerate(tw_p.geometry)], out_shape=pop.shape, transform=ptr, dtype="int16")
    pobs = np.zeros(pop.shape, np.float32)
    reproject(obs.astype(np.float32), pobs, src_transform=ref.transform, src_crs=ref.crs, dst_transform=ptr,
              dst_crs=pcrs, resampling=Resampling.average, dst_nodata=0)

    # 设施
    def poi(name, filt=None):
        d = pd.read_csv(RAW / f"amap/poi_{name}.csv")
        d = d[d.adname == "横州市"]
        if filt is not None:
            d = d[filt(d)]
        g = gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d.lon_wgs84, d.lat_wgs84), crs="EPSG:4326").to_crs(ref.crs)
        return g
    hosp = poi("医疗", lambda d: d.type.str.contains("综合医院"))
    clinic = poi("诊所卫生室")
    school = poi("学校")
    gov = poi("政府", lambda d: d.name.str.contains("村民委员会|居民委员会|村委会|居委会|村委|社区")
              & ~d.name.str.contains("服务窗口|服务站|服务中心|卫生|警务"))
    Fd = ndi.binary_dilation(F, iterations=5)      # 设施点距淹没像元 50 m 内即计为受淹/受影响（点位是门牌/建筑中心）
    inv = ~ref.transform

    def wet_flags(g):
        c, r = inv * (g.geometry.x.values, g.geometry.y.values)
        c, r = np.floor(c).astype(int), np.floor(r).astype(int)
        ok = (r >= 0) & (r < F.shape[0]) & (c >= 0) & (c < F.shape[1])
        w = np.zeros(len(g), bool)
        w[ok] = Fd[r[ok], c[ok]]
        lb = np.zeros(len(g), int)
        lb[ok] = lab[r[ok], c[ok]]
        return w, lb

    # 路网与可达性
    ways = load_roads()
    G0, coords = build_graph(ways, ref, F)
    nid = np.array(list(coords.keys()))
    xy = np.array([coords[k] for k in nid])
    tree = cKDTree(xy)
    hx = np.c_[hosp.geometry.x, hosp.geometry.y]
    hwet, _ = wet_flags(hosp)
    _, hi = tree.query(hx)
    src0 = set(nid[hi])
    src1 = set(nid[hi[~hwet]])
    G1 = G0.copy()
    G1.remove_edges_from([(a, b) for a, b, e in G0.edges(data=True) if e["wlen"] >= WET_MIN])
    d0 = nearest_time(G0, coords, src0)
    d1 = nearest_time(G1, coords, src1)
    # 人口格点 → 最近路网节点（离路距离按 15 km/h 计入）
    to_ref = Transformer.from_crs(pcrs, ref.crs, always_xy=True)
    rr, cc = np.nonzero(pop > 0)
    px, py = rasterio.transform.xy(ptr, rr, cc)
    gx, gy = to_ref.transform(np.array(px), np.array(py))
    dist, ni = tree.query(np.c_[gx, gy])
    walk = dist / (15 / 3.6) / 60
    t0 = np.array([d0.get(k, np.inf) for k in nid[ni]]) + walk
    t1 = np.array([d1.get(k, np.inf) for k in nid[ni]]) + walk
    pw = pop[rr, cc]
    pf = frac[rr, cc]
    tl = plab[rr, cc]
    lost = (t0 <= T_MAX) & (t1 > T_MAX)
    with np.errstate(invalid="ignore"):
        inc = (t1 - t0 > T_INC) & ~lost

    # 道路淹没长度按镇
    edge_mid = np.array([e["mid"] for _, _, e in G0.edges(data=True)])
    edge_wlen = np.array([e["wlen"] for _, _, e in G0.edges(data=True)])
    mc, mr = inv * (edge_mid[:, 0], edge_mid[:, 1])
    mc, mr = np.floor(mc).astype(int), np.floor(mr).astype(int)
    okm = (mr >= 0) & (mr < F.shape[0]) & (mc >= 0) & (mc < F.shape[1])
    elab = np.zeros(len(edge_mid), int)
    elab[okm] = lab[mr[okm], mc[okm]]

    rows = []
    sw, sl = wet_flags(school)
    cw, cl = wet_flags(clinic)
    hw2, hl = wet_flags(hosp)
    gw, gl = wet_flags(gov)
    for i, r in tw.iterrows():
        k = i + 1
        z = lab == k
        inside = z.sum() * KM2
        m = tl == k
        rows.append(dict(
            乡镇=r.town, 研究区内km2=inside, 观测覆盖率=(z & obs).sum() / max(z.sum(), 1),
            LT1B占观测=(z & (src == 1)).sum() / max((z & obs).sum(), 1),
            新增淹没km2=(z & F).sum() * KM2, 新增淹没占比=(z & F).sum() / max((z & obs).sum(), 1),
            校正面积km2=(z & F).sum() * KM2 * UA / PA,
            镇人口=pop[plab == k].sum(), 研究区观测内人口=(pop * pobs)[plab == k].sum(),
            受淹人口=(pop * frac)[plab == k].sum(),
            受淹学校=int((sw & (sl == k)).sum()), 受淹医院卫生院=int((hw2 & (hl == k)).sum()),
            受淹诊所卫生室=int((cw & (cl == k)).sum()), 受淹村居委会=int((gw & (gl == k)).sum()),
            受淹道路km=edge_wlen[elab == k].sum() / 1000,
            灾前平均就医分钟=np.average(np.minimum(t0[m], 180), weights=pw[m]) if m.any() else np.nan,
            灾中平均就医分钟=np.average(np.minimum(t1[m], 180), weights=pw[m]) if m.any() else np.nan,
            失去医院服务人口=pw[m & lost].sum(), 就医时间增加15分钟以上人口=pw[m & inc].sum(),
            其中未受淹而失去服务=(pw * (1 - pf))[m & lost].sum()))
    df = pd.DataFrame(rows)
    df["受淹人口占比"] = df.受淹人口 / df.镇人口
    df = df.sort_values("受淹人口", ascending=False)
    df.to_csv(OUT / "impact_township.csv", index=False, encoding="utf-8-sig")
    tot = df.select_dtypes("number").sum()
    print(f"路网边 {G0.number_of_edges()}，不可通行路段（淹没 ≥ {WET_MIN:.0f} m）"
          f"{sum(e['wlen'] >= WET_MIN for *_, e in G0.edges(data=True))}；"
          f"医院/卫生院 {len(hosp)} 个，其中受淹 {int(hwet.sum())}")
    print(f"合计：新增淹没 {tot.新增淹没km2:.1f} km²（校正 {tot.校正面积km2:.1f}），受淹人口 {tot.受淹人口:.0f}，"
          f"失去医院服务 {tot.失去医院服务人口:.0f}，受淹道路 {tot.受淹道路km:.1f} km")
    pd.set_option("display.width", 300)
    cols = ["乡镇", "观测覆盖率", "新增淹没km2", "新增淹没占比", "受淹人口", "受淹人口占比", "受淹学校", "受淹医院卫生院",
            "受淹村居委会", "受淹道路km", "灾前平均就医分钟", "灾中平均就医分钟", "失去医院服务人口", "就医时间增加15分钟以上人口"]
    print(df[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        WET_MIN = float(sys.argv[1])
        OUT = OUT / f"wet{int(WET_MIN)}"
    main()
