"""第3问判读点：两位团队成员独立判读后的分歧裁定（写 review_merged.csv 的"最终"列 + adjudication.csv 说明）。

规则（事先固定，逐点记录）：
1. 两人给出相同 0/1 → 直接采用；
2. 一人填 -1（无法判读）、另一人给 0/1 → 采用给出的 0/1；
3. 0/1 冲突：第一轮点有 Claude 盲判初判，取三方多数；三方仍打平或第二轮点 → 由第三方（Claude）对照
   切片逐点复判，判据与指南相同（十字中心像元在 07-06 两景 SAR 上新变暗、且灾前不是水体才记 1）。
运行：uv run python scripts/p3_adjudicate.py && uv run python -m flood.p3_sampling merge --apply
"""
from pathlib import Path

import numpy as np
import pandas as pd

SMP = Path(__file__).resolve().parents[1] / "outputs" / "p3" / "samples"
# 第三方逐点复判（0/1 冲突、无多数时），附理由
THIRD = {
    23: (0, "07-06 十字处原有暗带反而消失，非新增"),
    53: (0, "十字在亮斑上，07-06 整景偏暗属定标差异"),
    57: (0, "暗区在十字一侧，BC5 十字处为中亮纹理"),
    118: (0, "新增暗弧在十字右侧，十字本身未变暗"),
    132: (1, "LT1B 07-06 十字落在大片新暗区内（05-11 为灰色）"),
    135: (1, "07-06 两景十字处均新变暗，位于新水体边缘内"),
    139: (0, "十字在桥/路亮线上"),
    141: (0, "05-11 十字处已是暗水面，属原有水体"),
    145: (1, "07-06 新暗带穿过十字，05-11 无"),
    155: (0, "低对比度变化，十字处未见明显变暗"),
    157: (0, "BC5 十字处为亮斑"),
    174: (0, "灾前 S2 十字处即有深色小水塘，原有水体"),
    178: (0, "暗斑在十字左下，十字处为中灰"),
    180: (0, "暗斑在十字左上和右侧，十字处未变暗"),
    193: (0, "十字处未见稳定变暗"),
    194: (0, "新暗河道在十字左侧，BC5 十字处为亮"),
    242: (0, "暗区在十字左侧"),
    250: (1, "07-06 两景十字处均为新暗斑"),
    251: (0, "05-11 十字处已是暗水面，属原有水体"),
    261: (0, "B 本人低信心；十字处仅轻微变暗"),
    262: (0, "暗带在上方，十字处未变"),
    268: (0, "十字在亮色半岛上，暗水在旁"),
    284: (0, "十字在亮线（道路/建筑）上"),
    287: (0, "十字在亮色建筑群上"),
    296: (1, "07-06 两景十字处出现新暗斑，05-11 无"),
    299: (0, "山地纹理，BC5 十字处无暗化"),
    302: (0, "十字在建筑亮斑旁，未见暗化"),
    308: (0, "05-11 即为暗色池塘，原有水体"),
}


def rd(f):
    r = pd.read_csv(f, encoding="utf-8-sig")[["编号", "判读", "信心", "备注"]]
    r["判读"] = pd.to_numeric(r["判读"], errors="coerce")
    return r.set_index("编号")


def main():
    p = pd.read_csv(SMP / "points.csv", encoding="utf-8-sig").set_index("编号")
    A, B = rd(SMP / "review_teammate1.csv").判读, rd(SMP / "review_teammate2.csv").判读
    rows = []
    for i in p.index:
        a, b, c = A.get(i, np.nan), B.get(i, np.nan), p.Claude初判.get(i, np.nan)
        if a in (0, 1) and a == b:
            continue
        votes = [x for x in (a, b, c) if x in (0, 1)]
        if not votes:
            fin, why = -1, "均无法判读"
        elif votes.count(1) * 2 > len(votes) or votes.count(0) * 2 > len(votes):
            fin = 1 if votes.count(1) * 2 > len(votes) else 0
            why = "一人无法判读，采用另一人" if len(votes) == 1 else ("一致（一人无法判读）" if len(set(votes)) == 1 else "三方多数（含 Claude 盲判初判）")
        else:
            fin, why = THIRD[i][0], "第三方复判：" + THIRD[i][1]
        rows.append(dict(编号=i, 层名=p.层名[i], 轮次=p.轮次[i], teammate1=a, teammate2=b, Claude初判=c, 最终=fin, 依据=why))
    adj = pd.DataFrame(rows)
    adj.to_csv(SMP / "adjudication.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"编号": adj.编号, "最终": adj.最终}).to_csv(SMP / "review_merged.csv", index=False, encoding="utf-8-sig")
    print(f"分歧/需裁定 {len(adj)} 点；最终 1/0/-1：{adj.最终.value_counts().to_dict()}")
    print(adj.依据.str.split("：").str[0].value_counts().to_string())


if __name__ == "__main__":
    main()
