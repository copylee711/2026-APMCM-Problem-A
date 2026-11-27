"""汇总 outputs/p2 下的跨区实验：按"测试湖区"列出每个配置（多种子取平均），再给两湖区平均。
B 系列：单湖区训练（_t0 = 鄱阳训练、洞庭测试；_t1 反之）。
C 系列：Sen2GF3Floods 外部事件参与训练；summary.csv 里有 test-<湖区> 分行。
运行：uv run python -m flood.summarize_p2
"""
import re

import pandas as pd

from .data import ROOT

P2 = ROOT / "outputs" / "p2"
# 同一配置的两个方向分两次跑、编号不同，这里合并
ALIAS = {"C2_ext_tex": "C23_外部+另一湖区", "C3_ext_tex": "C23_外部+另一湖区",
         "C4_ext_tex_valext": "C45_外部+另一湖区_合肥验证", "C5_ext_tex_valext": "C45_外部+另一湖区_合肥验证",
         "C1_ext_tex": "C1_仅外部事件"}
rows = []
for f in sorted(P2.glob("*/summary.csv")):
    m = re.match(r"(.+?)(?:_s(\d+))?$", f.parent.name)
    config, seed = m.group(1), int(m.group(2) or 0)
    df = pd.read_csv(f)
    per = df[df.split.str.startswith("test-")]
    if per.empty:      # B 系列：只有一行 test
        t = re.search(r"_t(\d)", config)
        if not t:
            continue
        per = df[df.split == "test"].assign(split="test-" + ("洞庭湖区" if t.group(1) == "0" else "鄱阳湖区"))
    for _, s in per.iterrows():
        c = re.sub(r"_t\d", "", config)
        rows.append(dict(config=ALIAS.get(c, c), 测试区=s.split[5:], seed=seed, F1=s.F1, IoU=s.IoU,
                         P=s.Precision, R=s.Recall, AreaErr=s.RelAreaErr_agg, MedRAE=s.MedRAE_tile))
df = pd.DataFrame(rows)
g = df.groupby(["config", "测试区"]).agg(n_seed=("seed", "nunique"), F1=("F1", "mean"), F1_sd=("F1", "std"),
                                       IoU=("IoU", "mean"), P=("P", "mean"), R=("R", "mean"),
                                       AreaErr=("AreaErr", "mean"), MedRAE=("MedRAE", "mean"))
avg = df.assign(absAE=df.AreaErr.abs()).groupby(["config", "测试区"])[["F1", "IoU", "absAE"]].mean() \
    .groupby("config").agg(F1=("F1", "mean"), IoU=("IoU", "mean"), absAE=("absAE", "mean"), n区=("F1", "size"))
pd.set_option("display.width", 200)
print(g.round(3).to_string())
print("\n== 两湖区平均（absAE = 面积相对误差绝对值；n区<2 的配置只测了一个湖区）")
print(avg.round(3).sort_values("F1", ascending=False).to_string())
g.round(4).to_csv(P2 / "ablation_by_dir.csv", encoding="utf-8-sig")
avg.round(4).to_csv(P2 / "ablation_avg.csv", encoding="utf-8-sig")
