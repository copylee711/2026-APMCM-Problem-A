"""Problem 4: joint sensitivity to facility weights and the coefficient for increased travel time to care.
Check the paper's claim that the top six are unchanged across all 12 combinations of facility weights
{0, 25, 50, 100} and equation (7) coefficients {0, 0.5, 1}. Report each top six for comparison with the baseline.
Run: uv run python scripts/p4_weight_check.py
"""
import pandas as pd

from flood.q4_assess import FACT_MU, P4, risk

base = pd.read_csv(P4 / "impact_township.csv")
base = base[base["area_in_study_km2"] > 0].reset_index(drop=True)
obs = base["area_in_study_km2"] * base["observed_fraction"]
r = (base["new_flood_km2"] * FACT_MU / obs.replace(0, float("nan"))).fillna(0)
fac = base[["flooded_schools", "flooded_hospitals", "flooded_clinics", "flooded_village_offices"]].sum(axis=1)
ref = None
for w in (0, 25, 50, 100):
    for c in (0, 0.5, 1):
        E = base["flooded_population"] + w * fac
        V = (base["pop_lost_hospital"] + c * base["pop_plus15min"]) / base["town_population"]
        R = risk(r, E, V, (1 / 3, 1 / 3, 1 / 3))
        order = list(base["township"].iloc[R.argsort()[::-1]])
        if w == 50 and c == 0.5:
            ref = order
        print(f"w={w:>3} c={c:<3} top6={order[:6]} set={sorted(order[:6])}")
print("Baseline top six:", ref[:6])
