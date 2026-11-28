"""Problem 4, Step 1: interpretable township-level flood impacts (decision time: 07-06 evening).

Inundation map (study-area 10 m grid): use LT-1B same-track change detection new-flood class G
(07-06 18:41) where valid, and Jilin-1 SAR simple ponding detection (07-06 ~19:45) elsewhere;
outside the study area is treated as unobserved (excluded, coverage reported separately).
Impact metrics:
  - New flood area and fraction (of observed study area in each township); sampling-corrected
    area = mapped area * UA / PA (0.81/0.78 for LT-1B, 310 points labelled by two people and adjudicated; same factor applied to JZ1
    without independent samples, noted accordingly).
  - Flooded population: WorldPop 2025 (100 m) calibrated to the 7th-census Hengzhou total
    (896,099), then allocated by per-cell flood fraction (uniform-in-cell assumption).
  - Flooded facilities: counts of schools, healthcare (general hospitals/township clinics/
    village clinics), and village/neighborhood committees within 50 m of flooded pixels.
  - Flooded roads: OSM road length sampled at 10 m intervals falling on flooded pixels.
  - Hospital accessibility: multi-source shortest path on OSM road network (class-based speeds)
    from general/township hospitals; during flood, remove segments with flooded length >= WET_MIN
    (bridges, tunnels, and motorways stay passable) and flooded hospitals. Report population
    losing hospital access (<= 60 min pre-flood, unreachable or > 60 min during flood) and
    population with travel time increased by > 15 min.
Run: uv run python -m flood.q4_impact   Outputs: outputs/p4/impact_township.csv, flood_0706.tif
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
WET_MIN = 100.0    # Impassable if flooded length >= 100 m (50/200 m for sensitivity in outputs/p4/wet<thr>/)


def flood_map(ref):
    c6 = rasterio.open(P3 / "change_lt1b.tif").read(1)
    jz = rasterio.open(P3 / "jz1_flood.tif").read(1).astype(bool)
    vj = rasterio.open(PROC / "sar_jz1_0706_core10m.tif").read(1) > 0
    F = np.where(c6 > 0, c6 == 3, jz)
    obs = (c6 > 0) | vj
    src = np.where(c6 > 0, 1, np.where(vj, 2, 0)).astype(np.uint8)    # 1: LT-1B, 2: JZ1, 0: unobserved
    OUT.mkdir(parents=True, exist_ok=True)
    prof = ref.profile | dict(count=2, dtype="uint8", nodata=None, compress="deflate")
    with rasterio.open(OUT / "flood_0706.tif", "w", **prof) as o:
        o.write(F.astype(np.uint8), 1)
        o.write(src, 2)
    return F & obs, obs, src


def population(ref, F, county):
    """Calibrate WorldPop to census total; return (pop_grid, flood_frac, transform, crs)."""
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
    """Build road graph; each edge stores travel time (min), wet flag, flooded length, and midpoint."""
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
            if elevated:               # Bridges, tunnels, and raised motorways stay passable
                wet[:] = False
            G0.add_edge(a, b, t=L / (v / 3.6) / 60, wet=bool(wet.any()), wlen=wet.sum() * L / n, mid=(p + q) / 2)
            coords[a], coords[b] = tuple(p), tuple(q)
            flooded_len += wet.sum() * L / n
    return G0, coords


def nearest_time(G, coords, src_nodes):
    """Multi-source Dijkstra: shortest travel time (min) from each node to nearest source."""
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

    # Facilities
    def poi(name, filt=None):
        d = pd.read_csv(RAW / f"amap/poi_{name}.csv")
        d = d[d.adname == "Hengzhou"]
        if filt is not None:
            d = d[filt(d)]
        g = gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d.lon_wgs84, d.lat_wgs84), crs="EPSG:4326").to_crs(ref.crs)
        return g
    hosp = poi("medical", lambda d: d.type.str.contains("General Hospital"))
    clinic = poi("clinics")
    school = poi("schools")
    gov = poi("government", lambda d: d.name.str.contains("Village Committee|Residents Committee|Community")
              & ~d.name.str.contains("Service Window|Service Station|Service Center|Health|Police"))
    Fd = ndi.binary_dilation(F, iterations=5)      # Mark facility as flooded if within 50 m of flooded pixels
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

    # Road network and accessibility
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
    # Population cell -> nearest road node (off-road access at 15 km/h)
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

    # Flooded road length by township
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
            township=r.town, area_in_study_km2=inside, observed_fraction=(z & obs).sum() / max(z.sum(), 1),
            lt1b_observed_share=(z & (src == 1)).sum() / max((z & obs).sum(), 1),
            new_flood_km2=(z & F).sum() * KM2, new_flood_fraction=(z & F).sum() / max((z & obs).sum(), 1),
            corrected_area_km2=(z & F).sum() * KM2 * UA / PA,
            town_population=pop[plab == k].sum(), observed_population=(pop * pobs)[plab == k].sum(),
            flooded_population=(pop * frac)[plab == k].sum(),
            flooded_schools=int((sw & (sl == k)).sum()), flooded_hospitals=int((hw2 & (hl == k)).sum()),
            flooded_clinics=int((cw & (cl == k)).sum()), flooded_village_offices=int((gw & (gl == k)).sum()),
            flooded_road_km=edge_wlen[elab == k].sum() / 1000,
            pre_hospital_min=np.average(np.minimum(t0[m], 180), weights=pw[m]) if m.any() else np.nan,
            flood_hospital_min=np.average(np.minimum(t1[m], 180), weights=pw[m]) if m.any() else np.nan,
            pop_lost_hospital=pw[m & lost].sum(), pop_plus15min=pw[m & inc].sum(),
            unflooded_lost_hospital=(pw * (1 - pf))[m & lost].sum()))
    df = pd.DataFrame(rows)
    df["flooded_pop_fraction"] = df.flooded_population / df.town_population
    df = df.sort_values("flooded_population", ascending=False)
    df.to_csv(OUT / "impact_township.csv", index=False, encoding="utf-8-sig")
    tot = df.select_dtypes("number").sum()
    print(f"Road edges {G0.number_of_edges()}, impassable segments (flooded >= {WET_MIN:.0f} m) "
          f"{sum(e['wlen'] >= WET_MIN for *_, e in G0.edges(data=True))}; "
          f"hospitals/clinics {len(hosp)}, flooded {int(hwet.sum())}")
    print(f"Total: new flood {tot.new_flood_km2:.1f} km2 (corrected {tot.corrected_area_km2:.1f}), "
          f"flooded pop {tot.flooded_population:.0f}, "
          f"lost hospital access {tot.pop_lost_hospital:.0f}, flooded roads {tot.flooded_road_km:.1f} km")
    pd.set_option("display.width", 300)
    cols = ["township", "observed_fraction", "new_flood_km2", "new_flood_fraction", "flooded_population",
            "flooded_pop_fraction", "flooded_schools", "flooded_hospitals", "flooded_village_offices",
            "flooded_road_km", "pre_hospital_min", "flood_hospital_min", "pop_lost_hospital", "pop_plus15min"]
    print(df[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        WET_MIN = float(sys.argv[1])
        OUT = OUT / f"wet{int(WET_MIN)}"
    main()
