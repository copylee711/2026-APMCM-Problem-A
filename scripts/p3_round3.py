"""第3问第三轮判读：由未参与前两轮的第三位队员，对两位判读者有分歧、此前需要第三方意见才能定稿的点重新独立判读。

prepare：从 adjudication.csv 选出依据为"第三方复判"或"三方多数"的点，打乱顺序、重新编号 1..n，
         按原样式重新渲染判读切片（层别、原编号和此前的标签都不出现），连同空白表与判读规则打包成
         outputs/p3/samples/round3/第3问判读第三轮.zip；新旧编号对照只保存在 round3/key.csv（不进压缩包）。
apply：读取第三位队员填好的 round3/blank_round3.csv，按新旧编号对照写回，规则为
         两位判读者一致 → 该标签；一人无法判读 → 另一人；两人分歧 → 第三位队员的判读（三人中的多数）。
         生成 adjudication.csv 与 review_merged.csv（编号, 最终），之后运行 flood.p3_sampling merge --apply 与 estimate。
运行：uv run python scripts/p3_round3.py prepare | apply
"""
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import flood.p3_sampling as ps

ROOT = Path(__file__).resolve().parents[1]
SMP = ROOT / "outputs" / "p3" / "samples"
R3 = SMP / "round3"
GUIDE = ROOT / "docs" / "第3问判读点复核指南.md"


def prepare(seed=3):
    adj = pd.read_csv(SMP / "adjudication.csv")
    pick = adj[adj["依据"].astype(str).str.contains("第三方复判|三方多数")]
    pts = pd.read_csv(SMP / "points.csv")
    df = pts[pts.编号.isin(pick.编号)].sample(frac=1, random_state=seed).reset_index(drop=True)
    R3.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"新编号": np.arange(1, len(df) + 1), "原编号": df.编号}).to_csv(R3 / "key.csv", index=False,
                                                                           encoding="utf-8-sig")
    df = df.assign(编号=np.arange(1, len(df) + 1))
    _, _, crs = ps.strata_map()
    ps.SMP = R3
    ps.render(df, crs)
    for f in R3.glob("sheet_*.png"):
        f.rename(R3 / f.name.replace("sheet_", "r3_sheet_"))
    pd.DataFrame({"编号": df.编号, "切片": [f"r3_sheet_{(i - 1) // 8 + 1:02d}.png 第{(i - 1) % 8 + 1}行" for i in df.编号],
                  "参照": df.参照, "判读": "", "信心": "", "备注": ""}).to_csv(R3 / "blank_round3.csv", index=False,
                                                                       encoding="utf-8-sig")
    guide = GUIDE.read_text(encoding="utf-8")
    rules = guide[guide.index("## 3."):guide.index("## 6.")]
    (R3 / "判读说明.md").write_text(
        "# 第3问第三轮判读说明\n\n"
        f"共 {len(df)} 个点，切片为 r3_sheet_01.png 起，每张 8 行，编号 n 在第 (n−1)//8+1 张第 (n−1)%8+1 行。\n"
        "这些点的顺序已打乱，看不出层别，也没有任何此前的判读结果。请独立判读，不与另外两位判读者讨论，\n"
        "按下面的规则在 blank_round3.csv 的“判读”列填 1/0/-1，“信心”填 高/低，低信心或 -1 写备注。\n\n" + rules,
        encoding="utf-8")
    zp = R3 / "第3问判读第三轮.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(R3.glob("r3_sheet_*.png")) + [R3 / "blank_round3.csv", R3 / "判读说明.md"]:
            z.write(f, f.name)
    print(f"{len(df)} 点；压缩包 {zp}（{zp.stat().st_size / 1e6:.1f} MB）")


def apply():
    key = pd.read_csv(R3 / "key.csv")
    r3 = pd.read_csv(R3 / "blank_round3.csv").merge(key, left_on="编号", right_on="新编号")
    lab3 = dict(zip(r3.原编号, pd.to_numeric(r3.判读, errors="coerce")))
    a = pd.read_csv(SMP / "review_teammate1.csv")[["编号", "判读"]].set_index("编号").判读
    b = pd.read_csv(SMP / "review_teammate2.csv")[["编号", "判读"]].set_index("编号").判读
    rows = []
    for i in a.index:
        x, y = a.get(i), b.get(i)
        x = int(x) if pd.notna(x) else -1
        y = int(y) if pd.notna(y) else -1
        c = lab3.get(i)
        c = int(c) if c is not None and pd.notna(c) else None
        if x in (0, 1) and x == y:
            fin, why = x, "一致"
        elif x in (0, 1) and y not in (0, 1):
            fin, why = x, "一人无法判读，采用另一人"
        elif y in (0, 1) and x not in (0, 1):
            fin, why = y, "一人无法判读，采用另一人"
        elif x in (0, 1):
            fin, why = (c, "两人分歧，第三位队员判读（三人多数）") if c in (0, 1) else (-1, "两人分歧，第三位队员无法判读")
        else:
            fin, why = (c, "两人均无法判读，采用第三位队员") if c in (0, 1) else (-1, "三人均无法判读")
        rows.append(dict(编号=i, teammate1=x, teammate2=y, teammate3=c if c is not None else "", 最终=fin, 依据=why))
    out = pd.DataFrame(rows)
    out.to_csv(SMP / "adjudication.csv", index=False, encoding="utf-8-sig")
    out[["编号", "最终"]].to_csv(SMP / "review_merged.csv", index=False, encoding="utf-8-sig")
    print(out.依据.value_counts().to_string())
    miss = set(key.原编号) - set(i for i, v in lab3.items() if pd.notna(v))
    if miss:
        print("第三轮未填的原编号：", sorted(miss))


if __name__ == "__main__":
    {"prepare": prepare, "apply": apply}[sys.argv[1]]()
