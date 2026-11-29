"""第4问：设施折算权重与就医时间增加系数的组合敏感性（核对正文"12 种组合前六不变"）。
设施权重 ∈ {0, 25, 50, 100}，式 (7) 系数 ∈ {0, 0.5, 1}，共 12 组；输出每组前六名及与基准的差异。
运行：uv run python scripts/p4_weight_check.py
"""
import pandas as pd

from flood.q4_assess import FACT_MU, P4, risk

base = pd.read_csv(P4 / "impact_township.csv")
base = base[base["研究区内km2"] > 0].reset_index(drop=True)
obs = base["研究区内km2"] * base["观测覆盖率"]
r = (base["新增淹没km2"] * FACT_MU / obs.replace(0, float("nan"))).fillna(0)
fac = base[["受淹学校", "受淹医院卫生院", "受淹诊所卫生室", "受淹村居委会"]].sum(axis=1)
ref = None
for w in (0, 25, 50, 100):
    for c in (0, 0.5, 1):
        E = base["受淹人口"] + w * fac
        V = (base["失去医院服务人口"] + c * base["就医时间增加15分钟以上人口"]) / base["镇人口"]
        R = risk(r, E, V, (1 / 3, 1 / 3, 1 / 3))
        order = list(base["乡镇"].iloc[R.argsort()[::-1]])
        if w == 50 and c == 0.5:
            ref = order
        print(f"w={w:>3} c={c:<3} top6={order[:6]} set={sorted(order[:6])}")
print("基准前六：", ref[:6])
