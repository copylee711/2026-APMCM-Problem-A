"""Summarize cross-region experiments under outputs/p2 by test lake (averaged over seeds) and across both lakes.
B series: single-lake training (_t0 = train Poyang, test Dongting; _t1 = reverse).
C series: external Sen2GF3Floods events added to training; summary.csv contains test-<lake> rows.
Usage: uv run python -m flood.summarize_p2
"""
import re

import pandas as pd

from .data import ROOT

P2 = ROOT / "outputs" / "p2"
# Merge paired cross-region runs that share the same configuration under different IDs
ALIAS = {"C2_ext_tex": "C23_ext_plus_other_lake", "C3_ext_tex": "C23_ext_plus_other_lake",
         "C4_ext_tex_valext": "C45_ext_plus_other_lake_hefei_val", "C5_ext_tex_valext": "C45_ext_plus_other_lake_hefei_val",
         "C1_ext_tex": "C1_ext_only"}
rows = []
for f in sorted(P2.glob("*/summary.csv")):
    m = re.match(r"(.+?)(?:_s(\d+))?$", f.parent.name)
    config, seed = m.group(1), int(m.group(2) or 0)
    df = pd.read_csv(f)
    per = df[df.split.str.startswith("test-")]
    if per.empty:      # B series: single 'test' row
        t = re.search(r"_t(\d)", config)
        if not t:
            continue
        per = df[df.split == "test"].assign(split="test-" + ("Dongting" if t.group(1) == "0" else "Poyang"))
    for _, s in per.iterrows():
        c = re.sub(r"_t\d", "", config)
        rows.append(dict(config=ALIAS.get(c, c), test_region=s.split[5:], seed=seed, F1=s.F1, IoU=s.IoU,
                         P=s.Precision, R=s.Recall, AreaErr=s.RelAreaErr_agg, MedRAE=s.MedRAE_tile))
df = pd.DataFrame(rows)
g = df.groupby(["config", "test_region"]).agg(n_seed=("seed", "nunique"), F1=("F1", "mean"), F1_sd=("F1", "std"),
                                              IoU=("IoU", "mean"), P=("P", "mean"), R=("R", "mean"),
                                              AreaErr=("AreaErr", "mean"), MedRAE=("MedRAE", "mean"))
avg = df.assign(absAE=df.AreaErr.abs()).groupby(["config", "test_region"])[["F1", "IoU", "absAE"]].mean() \
    .groupby("config").agg(F1=("F1", "mean"), IoU=("IoU", "mean"), absAE=("absAE", "mean"), n_regions=("F1", "size"))
pd.set_option("display.width", 200)
print(g.round(3).to_string())
print("\n== Two-lake mean (absAE = abs relative area error; configs with n_regions < 2 tested one lake only)")
print(avg.round(3).sort_values("F1", ascending=False).to_string())
g.round(4).to_csv(P2 / "ablation_by_dir.csv", encoding="utf-8-sig")
avg.round(4).to_csv(P2 / "ablation_avg.csv", encoding="utf-8-sig")
