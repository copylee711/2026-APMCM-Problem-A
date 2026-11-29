"""生成论文附录的完整源码清单：逐文件 \\lstinputlisting 引入 paper/code_en/ 下的英文展示副本。

paper/code_en/ 是原代码的英文展示副本（注释、字符串、中文列名译成英文，程序逻辑不变），
由 AST 比对校验（去掉字符串常量后与原文件一致，仅中文标识符改名）。可运行的原代码在支撑材料中。
运行：uv run python scripts/appendix_full.py   输出 paper/sections/appendix_code_full.tex
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EN = ROOT / "paper" / "code_en"
GROUPS = [
    ("Problem 1: data, baselines and U-Net", ["flood/data.py", "flood/metrics.py", "flood/baseline.py", "flood/lgbm.py",
                                             "flood/train_unet.py", "flood/error_analysis.py", "flood/crossfit_threshold.py",
                                             "flood/calibrate.py"]),
    ("Problem 2: external events, terrain, area correction and grading",
     ["flood/s2gf3.py", "flood/dem.py", "flood/summarize_p2.py", "flood/area_ppi.py", "flood/local_threshold.py",
      "flood/grading.py", "flood/late_fusion.py"]),
    ("Problem 3: Hengzhou preprocessing, change detection and sampling",
     ["flood/hengzhou.py", "flood/change_lt1b.py", "flood/change_sar.py", "flood/jz1_flood.py", "flood/p3_sampling.py",
      "flood/township_stats.py", "flood/reservoir.py", "scripts/p3_round3.py", "scripts/p3_jz1_sampling.py", "scripts/p3_cd_sens.py"]),
    ("Problem 4: exposure, accessibility and assessment", ["flood/q4_impact.py", "flood/q4_assess.py", "scripts/p4_weight_check.py",
                                                          "scripts/p4_bldg_terrain.py"]),
    ("Problem 5: two-stage stochastic shelter model", ["flood/q5_rescue.py", "scripts/p5_extra.py", "scripts/p5_realized.py"]),
    ("Figures", ["flood/paper_figs.py", "scripts/fix_schem_p5.py"]),
    ("Data acquisition and exploration", sorted(f"scripts/data/{p.name}" for p in (EN / "scripts/data").iterdir())
     + sorted(f"scripts/eda/{p.name}" for p in (EN / "scripts/eda").iterdir())),
    ("Experiment batch scripts", sorted(f"scripts/{p.name}" for p in EN.joinpath("scripts").glob("*.sh"))),
]


def main():
    listed = {f for _, fs in GROUPS for f in fs}
    have = {p.relative_to(EN).as_posix() for p in EN.rglob("*") if p.is_file()}
    assert have <= listed, f"未编入附录的文件：{sorted(have - listed)}"
    missing = listed - have
    assert not missing, f"缺少英文副本：{sorted(missing)}"
    out = []
    for title, files in GROUPS:
        out.append(f"\\subsubsection*{{{title}}}")
        for f in files:
            lang = "bash" if f.endswith(".sh") else "Python"
            esc = f.replace("_", "\\_")
            out.append(f"\\lstinputlisting[language={lang},title={{\\texttt{{{esc}}}}}]{{code_en/{f}}}")
    (ROOT / "paper" / "sections" / "appendix_code_full.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(len(have), "个文件")


if __name__ == "__main__":
    main()
