"""第5问真实样本外检验：固定 A/B/C 三策略的一阶段选址（K=30，与 p5_extra 相同），
在"事后观测"的淹没范围上重配二阶段，与 20 个模拟留出情景互补（后者与优化情景同由决策图派生）。

事后观测范围（均不参与优化）：
  包络 = 决策图（07-06 晚）∪ GF-3B 07-07 新增 ∪ GF-3C 07-08 新增（flood.change_sar，类别 3）
  另报两种限定：仅 07-07/07-08 观测（去掉决策图中后来未再观测到的部分，检验对"早期图过大"的稳健性）；
  以及云表二中按新闻报道关闭。路网阈值取 50/100/200 m。需求村取该范围下全部有需求的村（不限于优化时的需求村）。
运行：uv run python scripts/p5_realized.py   输出 outputs/p5/extra_K30/realized_*.csv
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
    print(f"决策图 {F.sum() / 1e4:.1f} km2；07-07 新增 {g7.sum() / 1e4:.1f}；07-08 新增 {g8.sum() / 1e4:.1f}；"
          f"包络 {env.sum() / 1e4:.1f}（决策图外新增 {(env & ~F).sum() / 1e4:.1f}）")
    plans = solve_bc(E)
    plans["A"] = strategy_a(E, free=False)
    js = np.flatnonzero(S.name.str.contains("云表镇第二初级中学"))
    rows = []
    for mname, M in (("包络", env), ("仅后续观测", later)):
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
                    rows.append(dict(范围=mname, 路阈值=thr, 云表二中关闭=closed, 策略=k, 需求=d_all[idx].sum(),
                                     需求村=len(idx), **res[0]))
                    print(mname, thr, closed, k, round(res[0]["未安置"]), st)
    df = pd.DataFrame(rows)
    df.to_csv(out / "realized_eval.csv", index=False, encoding="utf-8-sig")
    sm = df.groupby(["范围", "云表二中关闭", "策略"]).agg(需求=("需求", "mean"), 平均未安置=("未安置", "mean"),
                                                   最坏未安置=("未安置", "max"),
                                                   平均转移分钟=("平均转移分钟", "mean")).round(1)
    sm.to_csv(out / "realized_summary.csv", encoding="utf-8-sig")
    print(sm.to_string())


if __name__ == "__main__":
    main()
