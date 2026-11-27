"""汇总 outputs/p2 下的跨区消融结果：每个配置两个方向 + 平均。
运行：uv run python -m flood.summarize_p2
"""
import re

import pandas as pd

from .data import ROOT

P2 = ROOT / "outputs" / "p2"
rows = []
for f in sorted(P2.glob("*/summary.csv")):
    s = pd.read_csv(f).iloc[0]
    m = re.match(r"(.+)_t(\d)(?:_s(\d+))?$", f.parent.name)
    if not m:
        continue
    rows.append(dict(config=m.group(1), dir="鄱阳→洞庭" if m.group(2) == "0" else "洞庭→鄱阳",
                     seed=int(m.group(3) or 0), F1=s.F1, IoU=s.IoU, P=s.Precision, R=s.Recall,
                     AreaErr=s.RelAreaErr_agg, BF1=s.BoundaryF1, MedRAE=s.MedRAE_tile))
df = pd.DataFrame(rows)
g = df.groupby(["config", "dir"]).mean(numeric_only=True).drop(columns="seed")
avg = df.assign(absAE=df.AreaErr.abs()).groupby("config")[["F1", "IoU", "absAE", "BF1"]].mean()
pd.set_option("display.width", 200)
print(g.round(3).to_string())
print("\n== 两方向平均（absAE = 面积相对误差绝对值）")
print(avg.round(3).sort_values("F1", ascending=False).to_string())
g.round(4).to_csv(P2 / "ablation_by_dir.csv", encoding="utf-8-sig")
avg.round(4).to_csv(P2 / "ablation_avg.csv", encoding="utf-8-sig")
