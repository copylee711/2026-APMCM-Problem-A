"""Problem 4 supplement: sensitivity of the composite index to buildings and terrain (main model unchanged).

- Buildings (Bd): area (km2) of "Built Area" in the 2025 10 m land-use map (NCDC, Esri classes) inside the
  6 July decision map.
- Terrain (Tr): the 12.5 m DEM averaged to the 100 m population grid; relative elevation = elevation - 1 km
  neighbourhood minimum; Tr = share of town residents in cells < 5 m above it and not mapped as flooded that
  evening (the first people threatened if water rises, who need preventive evacuation).
- Variants: R4b = H*E*V*Bd, R4t = H*E*V*Tr, R5 = H*E*V*Bd*Tr (equal-weight geometric mean, scaled to [0.1, 1]
  like the main model).
- Also reports Yunbiao's flooded population and rank under a Jilin-1 bias factor q (scaling only the Jilin-1
  contribution to area and flooded population).
Run: PYTHONPATH=. uv run python scripts/p4_bldg_terrain.py   Output: outputs/p4/bldg_terrain.csv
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
    # Buildings: land use resampled to the decision-map grid
    lu_path = next(NC.glob("x_land_use*/*/LULC10m_2025.tif"))
    lu = np.zeros(ref.shape, np.uint8)
    with rasterio.open(lu_path) as s:
        reproject(s.read(1), lu, src_transform=s.transform, src_crs=s.crs, dst_transform=ref.transform,
                  dst_crs=ref.crs, resampling=Resampling.nearest)
    bd = np.bincount(lab[F & (lu == 7)], minlength=len(tw) + 1) * 100 / 1e6
    # Terrain: DEM -> 100 m population grid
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
    extra = pd.DataFrame(dict(town=tw["town"].values, flooded_builtup_km2=bd[1:], jz1_share_of_flood=jzf[1:] / np.maximum(allf[1:], 1),
                              lowlying_unflooded_pop_share=lowpop[1:] / np.maximum(totpop[1:], 1)))

    base = pd.read_csv(P4 / "impact_township.csv")
    base = base[base["in_study_area_km2"] > 0].reset_index(drop=True).merge(extra, on="town", how="left")
    asm = pd.read_csv(P4 / "assessment.csv").set_index("town")
    obs = base["in_study_area_km2"] * base["observed_coverage"]
    fac = base[["flooded_schools", "flooded_hospitals", "flooded_clinics", "flooded_village_offices"]].sum(axis=1)

    def score(q=1.0, extra_f=()):
        jz_share = base["jz1_share_of_flood"].fillna(0)
        area = base["new_flood_km2"] * (1 + (q - 1) * jz_share)
        r = (area * FACT_MU / obs.replace(0, np.nan)).fillna(0)
        E = base["flooded_pop"] * (1 + (q - 1) * jz_share) + 50 * fac
        V = (base["pop_lost_hospital_access"] + 0.5 * base["pop_access_plus15min"]) / base["town_pop"]
        cols = [scaled(r), scaled(E), scaled(V)] + [scaled(base[c]) for c in extra_f]
        return np.exp(np.mean(np.log(np.stack(cols)), 0)), E

    off = base["town"].isin(OFFICIAL).values
    R0, _ = score()
    rows = []
    for nm, ex in (("main H·E·V", ()), ("+buildings", ("flooded_builtup_km2",)), ("+terrain", ("lowlying_unflooded_pop_share",)),
                   ("+buildings+terrain", ("flooded_builtup_km2", "lowlying_unflooded_pop_share"))):
        R, _ = score(extra_f=ex)
        order = base["town"].values[np.argsort(-R)]
        rows.append(dict(variant=nm, first=order[0], top6=" ".join(order[:6]), same_top6_as_main=set(order[:6]) == set(
            base["town"].values[np.argsort(-R0)][:6]), Spearman=spearmanr(R, R0)[0], AUC=roc_auc_score(off, R)))
    for q in (0.40, 0.70, 1.44, 2.49):
        R, E = score(q=q)
        order = list(base["town"].values[np.argsort(-R)])
        k = order.index("Yunbiao")
        rows.append(dict(variant=f"Jilin-1 q={q}", first=order[0], top6=" ".join(order[:6]),
                         same_top6_as_main=set(order[:6]) == set(base["town"].values[np.argsort(-R0)][:6]),
                         Spearman=spearmanr(R, R0)[0], AUC=roc_auc_score(off, R),
                         yunbiao_rank=k + 1, yunbiao_flooded_pop=float(E[base["town"] == "Yunbiao"].iloc[0] - 50 * fac[base["town"] == "Yunbiao"].iloc[0])))
    df = pd.DataFrame(rows)
    df.to_csv(P4 / "bldg_terrain.csv", index=False, encoding="utf-8-sig")
    print(base[["town", "flooded_builtup_km2", "lowlying_unflooded_pop_share", "jz1_share_of_flood"]].round(3).to_string())
    pd.set_option("display.width", 250)
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
