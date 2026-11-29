"""Problem 5 out-of-sample test on observed floods: fix the first-stage sites of strategies A/B/C (K=30, as in
p5_extra) and re-solve the second stage on flood extents observed afterwards. This complements the 20 simulated
hold-out scenarios, which derive from the same decision map as the optimization scenarios.

Observed extents (none used in optimization):
  envelope = decision map (evening 6 July) U new water of GF-3B 7 July U new water of GF-3C 8 July
  (flood.change_sar, class 3). Also reported: later observations only (drops parts of the decision map not
  re-observed, testing robustness to an early map that is too large), and Yunbiao No. 2 closed as reported in news.
  Road thresholds 50/100/200 m. Demand villages are all villages with demand under that extent.
Run: PYTHONPATH=. uv run python scripts/p5_realized.py   Output: outputs/p5/extra_K30/realized_*.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio

import flood.q5_rescue as q
from flood.q5_rescue import solve, travel, village_demand, wet_length, point_flooded

import sys
sys.path.insert(0, str(q.ROOT / "scripts"))
from p5_extra import setup, solve_bc, strategy_a  # noqa: E402

P3, P4 = q.ROOT / "outputs" / "p3", q.ROOT / "outputs" / "p4"


def main(K=30):
    out = q.ROOT / "outputs" / "p5" / f"extra_K{K}"
    E = setup(K)
    S, V, P = E["S"], E["V"], E["P"]
    ref = rasterio.open(q.PROC / "opt_pre_core10m.tif")
    F = rasterio.open(P4 / "flood_0706.tif").read(1).astype(bool)
    g7 = rasterio.open(P3 / "change_gf3b_0707.tif").read(1) == 3
    g8 = rasterio.open(P3 / "change_gf3c_0708.tif").read(1) == 3
    env = F | g7 | g8
    later = g7 | g8
    print(f"decision map {F.sum() / 1e4:.1f} km2; new 07-07 {g7.sum() / 1e4:.1f}; new 07-08 {g8.sum() / 1e4:.1f}; "
          f"envelope {env.sum() / 1e4:.1f} (outside decision map {(env & ~F).sum() / 1e4:.1f})")
    plans = solve_bc(E)
    plans["A"] = strategy_a(E, free=False)
    js = np.flatnonzero(S.name.str.contains("Yunbiao No.2 Middle School"))
    rows = []
    for mname, M in (("envelope", env), ("later only", later)):
        d_all = village_demand(M, ref, P, len(V))
        idx = np.flatnonzero(d_all > 0.5)
        bj = [E["bj_all"][i] for i in idx]
        av0 = ~point_flooded(S, M, ref)
        wl = wet_length(E["net"][4], M, E["nedge"])
        for thr in (50.0, 100.0, 200.0):
            T = travel(E["net"], wl, thr, E["vnode"], E["snode"], E["voff"], E["soff"])
            for closed in (False, True):
                av = av0.copy()
                if closed:
                    av[js] = False
                for k in ("A", "B", "C"):
                    _, res, st = solve([(1.0, d_all[idx], T[idx], av)], E["cap"], K, y_fixed=plans[k], bj=bj)
                    rows.append(dict(extent=mname, road_threshold=thr, yunbiao2_closed=closed, strategy=k, demand=d_all[idx].sum(),
                                     demand_villages=len(idx), **res[0]))
                    print(mname, thr, closed, k, round(res[0]["unsheltered"]), st)
    df = pd.DataFrame(rows)
    df.to_csv(out / "realized_eval.csv", index=False, encoding="utf-8-sig")
    sm = df.groupby(["extent", "yunbiao2_closed", "strategy"]).agg(demand=("demand", "mean"), mean_unsheltered=("unsheltered", "mean"),
                                                   worst_unsheltered=("unsheltered", "max"),
                                                   mean_minutes=("mean_minutes", "mean")).round(1)
    sm.to_csv(out / "realized_summary.csv", encoding="utf-8-sig")
    print(sm.to_string())


if __name__ == "__main__":
    main()
