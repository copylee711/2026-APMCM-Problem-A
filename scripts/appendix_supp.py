"""生成论文附录 B（补充结果）：16 镇完整评估表（含 LT-1B / 吉林一号拼接分量）与策略 C 的 30 个安置点。
输出 paper/sections/appendix_supp.tex。运行：PYTHONPATH=. uv run python scripts/appendix_supp.py
"""
from pathlib import Path

import geopandas as gpd
import pandas as pd

from flood.paper_figs import OFFICIAL, TOWN_EN, TOWNS

ROOT = Path(__file__).resolve().parents[1]
GRADE = {"Ⅰ轻度": "I", "Ⅱ中度": "II", "Ⅲ重度": "III", "Ⅳ特重": "IV"}
TYPE_EN = {"应急避难场所": "emergency shelter", "中学": "middle school", "小学": "primary school",
           "职业技术学校": "vocational school", "综合体育馆": "gymnasium"}
# 安置点名称英译（与 outputs/p5/K30/selected_shelters.csv 中策略 C 的 30 处一一对应）
NAME_EN = {
    "应急避难场所(龙腾街)": "Shelter (Longteng St.)", "应急避难场所(城北一街)": "Shelter (Chengbei 1st St.)",
    "茉莉社区应急避灾场所交警大厦": "Moli Community shelter, Traffic Police Bldg.",
    "海棠社区应急避难场所": "Haitang Community shelter", "横县那阳镇那阳村委应急避灾场所": "Nayang Village shelter",
    "六景镇民族初级中学": "Liujing Ethnic Middle School", "六景镇一中": "Liujing No.1 Middle School",
    "横县莲塘镇初级中学": "Liantang Middle School", "横州市陶圩中学": "Taoxu Middle School",
    "横县陶圩镇谢村村委小学": "Xiecun Village Primary School", "校椅镇三中": "Xiaoyi No.3 Middle School",
    "横县石塘镇第三初级中学": "Shitang No.3 Middle School",
    "横州市人福长护职业技能培训学校": "Renfu Vocational Training School", "那阳镇第一初级中学": "Nayang No.1 Middle School",
    "横州市第二高级中学校椅校区": "Hengzhou No.2 High School (Xiaoyi campus)", "广西志光技工学校": "Guangxi Zhiguang Technical School",
    "横州市校椅镇第一初级中学": "Xiaoyi No.1 Middle School", "大和小学": "Dahe Primary School",
    "校椅镇二中": "Xiaoyi No.2 Middle School", "长寨村委小学": "Changzhai Village Primary School",
    "东圩街中学": "Dongxu Street Middle School", "邓圩村委小学": "Dengxu Village Primary School",
    "邓圩村新辉小学": "Xinhui Primary School (Dengxu)", "百合镇第二初级中学": "Baihe No.2 Middle School",
    "横县职业技术学校(云表校区)": "Hengxian Vocational School (Yunbiao campus)",
    "云表镇第二初级中学": "Yunbiao No.2 Middle School", "横县云表镇福塘村委小学": "Futang Village Primary School",
    "云表镇云表中心学校": "Yunbiao Central School", "甲俭村委小学": "Jiajian Village Primary School",
    "横州市体育馆": "Hengzhou Gymnasium",
}


def town_table():
    a = pd.read_csv(ROOT / "outputs/p4/assessment.csv")
    imp = pd.read_csv(ROOT / "outputs/p4/impact_township.csv").set_index("乡镇")
    ts = pd.read_csv(ROOT / "outputs/p3/township_stats.csv").set_index("乡镇")
    a = a.sort_values("综合排名")
    rows = []
    for _, r in a.iterrows():
        t = r["乡镇"]
        tot = imp.loc[t, "新增淹没km2"]
        lt = ts.loc[t, "07-06新增G_km2"] if t in ts.index else 0.0
        rows.append(f"{int(r['综合排名'])} & {TOWN_EN[t]} & {lt:.1f} & {tot - lt:.1f} & {r['校正淹没km2']:.1f} & "
                    f"{round(100 * r['淹没占比r'] + 1e-9, 1):.1f}\\% & {GRADE[r['等级']]} & {r['误分概率']:.2f} & "
                    f"{int(r['排名5%'])}--{int(r['排名95%'])} & {r['受淹人口']:,.0f} & {100 * r['失去服务比例V']:.1f}\\% & "
                    f"{r['综合风险R']:.3f} & {'$\\checkmark$' if t in OFFICIAL else ''} \\\\")
    return "\n".join([
        r"\begin{table}[H]", r"\centering\footnotesize\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Assessment of all 16 towns, ordered by composite risk. LT-1B and Jilin-1: mapped new inundation (km\textsuperscript{2}) "
        r"inside and outside the LT-1B swath; $A_c$: corrected area; $V$: share of residents losing hospital access; "
        r"$\checkmark$ = named in official reports.}\label{tab:p4all}",
        r"\begin{tabular}{clrrrrcccrrrc}", r"\toprule",
        r"Rank & Town & LT-1B & Jilin-1 & $A_c$ & $r$ & Grade & $P$(mis.) & Rank 5--95\% & Flooded pop. & $V$ & $R$ & Off. \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}", r"\end{table}"])


def shelter_table():
    sh = pd.read_csv(ROOT / "outputs/p5/K30/selected_shelters.csv")
    sets = {k: set(sh[sh["策略"] == k]["安置点"]) for k in "ABC"}
    c = sh[sh["策略"] == "C"].copy()
    g = gpd.GeoDataFrame(c, geometry=gpd.points_from_xy(c["经度"], c["纬度"]), crs="EPSG:4326")
    tw = gpd.read_file(TOWNS).to_crs("EPSG:4326")
    name = next(col for col in tw.columns if col in ("town", "乡镇", "name"))
    g = gpd.sjoin(g, tw[[name, "geometry"]], how="left", predicate="within")
    g["town"] = g[name].map(TOWN_EN).fillna("--")
    g = g.sort_values(["town", "容量"], ascending=[True, False])
    rows = [f"{i} & {NAME_EN[r['安置点']]} & {r['town']} & {TYPE_EN[r['类型']]} & {int(r['容量']):,} & "
            f"{'yes' if r['安置点'] in sets['B'] else ''} & {r['经度']:.4f}, {r['纬度']:.4f} \\\\"
            for i, (_, r) in enumerate(g.iterrows(), 1)]
    return "\n".join([
        r"\begin{table}[H]", r"\centering\footnotesize\setlength{\tabcolsep}{4pt}",
        rf"\caption{{The 30 shelters opened by strategy C ($K=30$); total capacity {int(c['容量'].sum()):,} people. "
        r"``Also in B'': opened by the single-map plan as well.}\label{tab:p5shelters}",
        r"\begin{tabular}{rllllcl}", r"\toprule",
        r"\# & Shelter & Town & Type & Capacity & Also in B & Lon, lat \\", r"\midrule", *rows,
        r"\bottomrule", r"\end{tabular}", r"\end{table}"])


def main():
    out = ROOT / "paper/sections/appendix_supp.tex"
    out.write_text(town_table() + "\n\n" + shelter_table() + "\n", encoding="utf-8")
    print("写出", out)


if __name__ == "__main__":
    main()
