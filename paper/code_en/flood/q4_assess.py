"""Problem 4, Step 2: severity grading, composite risk ranking, robustness, and external validation.

Inputs: outputs/p4/impact_township.csv (main scenario, road cut if flooded >= 100 m) and wet50/, wet200/.
1) Severity grading (scale-invariant primary metric): r = corrected new flood area / observed area,
   using Problem 2 Jenks breaks (I < 1.19%, II 1.19-5.66%, III 5.66-29.4%, IV >= 29.4%); secondary
   area cap: townships with corrected area < 1 km2 are capped at Grade II. Monte Carlo grade
   probabilities: shared accuracy factor UA/PA ~ N(1.04, 0.125) (from Problem 3 sampling CI) and
   township multiplicative error lognormal(-sigma^2/2, sigma=0.3), with mean 1 and a conservative
   spread because township accuracy was not validated separately.
2) Composite risk R = H^a * E^b * V^c (multiplicative: low in any dimension yields low risk):
   H = r; E = flooded_population + 50 * (schools + hospitals + clinics + village offices);
   V = (pop_lost_hospital + 0.5 * pop_plus15min) / town_population. Each scaled via 0.1 + 0.9*(x/max).
   Main weights a = b = c = 1/3; 2000 Dirichlet(4,4,4) draws x 3 road scenarios x area error for rank CIs.
3) Baseline: rank directly by flooded population; report townships with the largest rank shifts.
4) External check: overlap of officially reported towns (Xiaoyi, Yunbiao, Maling, Taoxu, Shitang)
   with top-5 and top-6 rankings; unreported towns are not assumed unaffected.
Run: uv run python -m flood.q4_assess   Outputs: outputs/p4/assessment.csv, rank_intervals.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import ROOT

P4 = ROOT / "outputs" / "p4"
BREAKS = [0.0119, 0.0566, 0.294]
GRADES = ["I Mild", "II Moderate", "III Severe", "IV Extreme"]
OFFICIAL = {"Xiaoyi Town", "Yunbiao Town", "Maling Town", "Taoxu Town", "Shitang Town"}
FACT_MU, FACT_SD, TOWN_SIG = 1.04, 0.125, 0.3


def grade(r, area):
    g = np.digitize(r, BREAKS)
    return np.where(area < 1.0, np.minimum(g, 1), g)


def scaled(x):
    x = np.asarray(x, float)
    m = np.nanmax(x)
    return 0.1 + 0.9 * (x / m if m > 0 else 0 * x)


def components(df, fact=FACT_MU / (0.57 / 0.90) if False else None):
    obs_area = df["area_in_study_km2"] * df["observed_fraction"]
    area_c = df["new_flood_km2"] * (FACT_MU if fact is None else fact)
    r = area_c / obs_area.replace(0, np.nan)
    E = df["flooded_population"] + 50 * df[["flooded_schools", "flooded_hospitals", "flooded_clinics", "flooded_village_offices"]].sum(axis=1)
    V = (df["pop_lost_hospital"] + 0.5 * df["pop_plus15min"]) / df["town_population"]
    return r.fillna(0), area_c, E, V


def risk(r, E, V, w):
    return scaled(r) ** w[0] * scaled(E) ** w[1] * scaled(V) ** w[2]


def main(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    base = pd.read_csv(P4 / "impact_township.csv")
    base = base[base["area_in_study_km2"] > 0].reset_index(drop=True)
    towns = base["township"].values
    scen = {s: pd.read_csv(P4 / f"wet{s}" / "impact_township.csv").set_index("township").loc[towns].reset_index()
            for s in (50, 200)}
    scen[100] = base

    r, area_c, E, V = components(base)
    g0 = grade(r.values, area_c.values)
    R0 = risk(r, E, V, (1 / 3, 1 / 3, 1 / 3))

    # Grade probabilities (affected only by area uncertainty)
    G = np.zeros((n, len(towns)), int)
    for k in range(n):
        f = rng.normal(FACT_MU, FACT_SD) * rng.lognormal(-TOWN_SIG ** 2 / 2, TOWN_SIG, len(towns))
        rr, ac, _, _ = components(base, fact=1.0)
        G[k] = grade((rr * f).values, (ac * f).values)
    gp = np.stack([(G == i).mean(0) for i in range(4)], 1)

    # Rank intervals: weights x road scenarios x area error
    ranks = np.zeros((n * 3, len(towns)), int)
    k = 0
    for s, d in scen.items():
        for _ in range(n):
            f = rng.normal(FACT_MU, FACT_SD) * rng.lognormal(-TOWN_SIG ** 2 / 2, TOWN_SIG, len(towns))
            rr, _, EE, VV = components(d, fact=1.0)
            w = rng.dirichlet([4, 4, 4])
            fac = d[["flooded_schools", "flooded_hospitals", "flooded_clinics", "flooded_village_offices"]].sum(axis=1)
            R = risk(rr * f, d["flooded_population"] * f + 50 * fac, VV, w)        # Area error scales the flooded population only; facility counts stay fixed.
            ranks[k] = (-R).argsort().argsort() + 1
            k += 1
    out = pd.DataFrame({
        "township": towns, "corrected_flood_km2": area_c.round(2), "flood_fraction_r": r.round(4), "grade": [GRADES[i] for i in g0],
        **{f"P({GRADES[i]})": gp[:, i].round(2) for i in range(4)},
        "misclass_prob": (1 - gp.max(1)).round(2),
        "flooded_population": base["flooded_population"].round(0), "exposure_e": E.round(0), "lost_service_ratio_v": V.round(3),
        "composite_risk_r": R0.round(3),
    })
    out["composite_rank"] = (-out["composite_risk_r"]).rank(method="first").astype(int)
    out["baseline_rank_pop"] = (-out["flooded_population"]).rank(method="first").astype(int)
    out["rank_p05"] = np.percentile(ranks, 5, axis=0).astype(int)
    out["rank_median"] = np.median(ranks, axis=0).astype(int)
    out["rank_p95"] = np.percentile(ranks, 95, axis=0).astype(int)
    out["prob_top5"] = (ranks <= 5).mean(0).round(2)
    out["officially_reported"] = out["township"].isin(OFFICIAL)
    out = out.sort_values("composite_rank")
    out.to_csv(P4 / "assessment.csv", index=False, encoding="utf-8-sig")

    top5, top6 = set(out.head(5)["township"]), set(out.head(6)["township"])
    b5 = set(out.sort_values("baseline_rank_pop").head(5)["township"])
    pd.set_option("display.width", 300)
    print(out.drop(columns=["exposure_e"]).to_string(index=False))
    print(f"\nComposite top-5 overlap with reported towns {len(top5 & OFFICIAL)}/5: {sorted(top5 & OFFICIAL)}; unreported towns in the top five: {sorted(top5 - OFFICIAL)}; "
          f"missed {sorted(OFFICIAL - top5)}")
    print(f"Composite top-6 overlap {len(top6 & OFFICIAL)}/5; baseline (flooded pop) top-5 overlap {len(b5 & OFFICIAL)}/5: missed {sorted(OFFICIAL - b5)}")
    sw = out.assign(rank_shift=out["baseline_rank_pop"] - out["composite_rank"]).sort_values("rank_shift", key=abs, ascending=False).head(4)
    print("Largest rank shifts:", sw[["township", "baseline_rank_pop", "composite_rank", "flood_fraction_r", "lost_service_ratio_v"]].to_string(index=False))


if __name__ == "__main__":
    main()
