"""生成论文附录的核心代码清单（英文）：从 flood/ 中抽取关键函数，去掉中文注释，中文文档字符串换成英文说明，
中文字段名按映射表换成英文。完整代码在支撑材料中。
运行：uv run python scripts/appendix_code.py   输出 paper/sections/appendix_code.tex；若仍有中文字符会报错。
"""
from __future__ import annotations

import ast
import io
import re
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CJK = re.compile(r"[　-〿一-鿿＀-￯]")

# (文件, 函数, 英文说明)
PICKS = [
    ("flood/data.py", "sar_scene_ref", "75th percentile of valid SAR pixels of each scene (P1)."),
    ("flood/data.py", "sar_normalized", "Scene-level (or tile-level) SAR normalization, clipped at 3 (P1)."),
    ("flood/train_unet.py", "loss_fn", "BCE + Dice loss over valid pixels, optional area term (P1, P2)."),
    ("flood/train_unet.py", "boundary_target", "Morphological-gradient boundary label for the auxiliary head."),
    ("flood/area_ppi.py", "ppi", "Prediction-powered inference (PPI / PPI++) for the regional area (P2)."),
    ("flood/area_ppi.py", "strat_ppi", "Stratified PPI with proportional allocation (P2)."),
    ("flood/area_ppi.py", "olofsson", "Olofsson stratified area estimator from a pixel sample (P2)."),
    ("flood/change_lt1b.py", "logamp", "Log amplitude of a 3x3 mean of a SAR scene (P3)."),
    ("flood/change_lt1b.py", "eer_threshold", "Equal-error water threshold from water and land samples (P3)."),
    ("flood/change_lt1b.py", "mmu", "Minimum mapping unit filter (P3)."),
    ("flood/p3_sampling.py", "estimate", "Stratified estimate of new inundation and its interval (P3)."),
    ("flood/q4_assess.py", "grade", "Intensity grade: proportion first, area cap (P4)."),
    ("flood/q4_assess.py", "scaled", "Scale an indicator to [0.1, 1] (P4)."),
    ("flood/q4_assess.py", "risk", "Multiplicative composite risk R = H^a E^b V^c (P4)."),
    ("flood/q5_rescue.py", "solve", "Two-stage stochastic shelter siting / evacuation MILP (P5)."),
]

# 中文字段名、输出文字 → 英文（只用于附录清单）
TERMS = {
    "道路安置": "by_road", "舟艇": "by_boat", "未安置": "unsheltered", "平均转移分钟": "mean_minutes",
    "子层像元数": "substratum_pixels", "层像元数": "stratum_pixels", "子层": "substratum", "判读": "label",
    "层面积km2": "stratum_km2", "有效样本": "n_valid", "无法判读": "n_undecidable", "新增比例": "new_fraction",
    "估计新增km2": "estimate_km2", "零命中上限km2": "zero_hit_upper_km2", "层": "stratum",
    "研究区内km2": "area_in_study_km2", "观测覆盖率": "observed_fraction", "新增淹没km2": "new_flood_km2",
    "受淹人口": "flooded_population", "受淹学校": "flooded_schools", "受淹医院卫生院": "flooded_hospitals",
    "受淹诊所卫生室": "flooded_clinics", "受淹村居委会": "flooded_village_offices",
    "失去医院服务人口": "pop_lost_hospital", "就医时间增加15分钟以上人口": "pop_plus15min", "镇人口": "town_population",
    "背景·边缘带": "background-edge", "背景·远离带": "background-far",
    "抽样总体内新增淹没估计 ": "New inundation in the sampling frame: ", "，95% 区间 [": ", 95% CI [",
    "（零命中子层另报单侧上限，合计最多再加 ": " (zero-hit strata may add at most ", " km²）": " km2)",
}


def strip(src: str) -> str:
    out = []
    toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    for t in toks:
        if t.type == tokenize.COMMENT and CJK.search(t.string):
            continue
        out.append(t)
    s = tokenize.untokenize(out)
    for zh in sorted(TERMS, key=len, reverse=True):
        s = s.replace(zh, TERMS[zh])
    return "\n".join(l.rstrip() for l in s.splitlines())


def func_src(path: Path, name: str, doc: str) -> str:
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    lines = text.splitlines()
    start = node.lineno - 1
    body = node.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        d0, d1 = body[0].lineno - 1, body[0].end_lineno
        indent = re.match(r"\s*", lines[d0]).group(0)
        seg = lines[start:d0] + [f'{indent}"""{doc}"""'] + lines[d1:node.end_lineno]
    else:
        indent = re.match(r"\s*", lines[body[0].lineno - 1]).group(0)
        seg = lines[start:body[0].lineno - 1] + [f'{indent}"""{doc}"""'] + lines[body[0].lineno - 1:node.end_lineno]
    return strip("\n".join(seg) + "\n")


def main():
    parts = []
    for f, name, doc in PICKS:
        src = func_src(ROOT / f, name, doc)
        bad = [l for l in src.splitlines() if CJK.search(l)]
        if bad:
            raise SystemExit(f"{f}:{name} 仍含中文：\n" + "\n".join(bad))
        parts.append(f"\\begin{{lstlisting}}[language=Python,caption={{\\texttt{{{f.replace('_', chr(92) + '_')}}}: \\texttt{{{name.replace('_', chr(92) + '_')}}}}}]\n{src}\\end{{lstlisting}}\n")
    out = ROOT / "paper" / "sections" / "appendix_code.tex"
    out.write_text("% 由 scripts/appendix_code.py 生成，勿手改\n" + "\n".join(parts), encoding="utf-8")
    print("wrote", out, len(parts), "listings")


if __name__ == "__main__":
    main()
