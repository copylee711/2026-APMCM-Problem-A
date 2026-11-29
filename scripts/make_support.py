"""打包支撑材料 submission/Aapmcm26301936fj.zip（代码、英文代码副本、结果、小型辅助数据、论文源文件）。

不含附件1原始数据、外部大体量原始影像、模型权重 .pt 与概率缓存 .npz、.env 凭证、内部中文文档 docs/。
运行：uv run python scripts/make_support.py
"""
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEAM = "Aapmcm26301936"
OUT = ROOT / "submission" / f"{TEAM}fj.zip"
SKIP_SUFFIX = {".pt", ".npz", ".npy", ".pyc", ".aux", ".log", ".toc", ".fls", ".fdb_latexmk", ".xdv", ".out", ".gz"}
SKIP_PARTS = {"__pycache__", ".env", "chips", "sheets",
              "round1_backup", "round2_ai_backup"}   # 判读的旧版备份与大体积切片
SKIP_NAMES = {"第3问判读第三轮.zip", "polish_apply.py", "polish_flatten.py", "zh_check.py",
              "paper_layout_check.py", "code_en_check.py", "appendix_code.py", "appendix_full.py",
              "appendix_supp.py", "make_support.py", "appendix_code.tex", "label_jz1.html"}


def files(src, dst):
    src = ROOT / src
    it = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.is_file())
    for p in it:
        if p.suffix.lower() in SKIP_SUFFIX or SKIP_PARTS & set(p.parts) or p.name in SKIP_NAMES:
            continue
        rel = p.name if src.is_file() else p.relative_to(src).as_posix()
        yield p, f"{dst}/{rel}"


ITEMS = [("flood", "code/flood"), ("scripts", "code/scripts"), ("pyproject.toml", "code"), ("uv.lock", "code"),
         ("paper/code_en", "code_en"), ("outputs", "results"),
         ("data/raw/admin", "data/admin"), ("data/raw/osm", "data/osm"), ("data/raw/amap", "data/amap"),
         ("data/raw/gxhx", "data/gxhx"), ("data/raw/rain", "data/rain"), ("data/raw/official", "data/official"),
         ("paper/main.tex", "paper"), ("paper/apmcmthesis.cls", "paper"), ("paper/apmcmthesis.cfg", "paper"),
         ("paper/sections", "paper/sections"), ("paper/figs", "paper/figs")]


def main():
    OUT.parent.mkdir(exist_ok=True)
    n, size = 0, 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.write(ROOT / "scripts" / "support_README.md", "README.md")
        for src, dst in ITEMS:
            for p, arc in files(src, dst):
                if arc.startswith("code/scripts/") and p.name in ("support_README.md",):
                    continue
                z.write(p, arc)
                n += 1
                size += p.stat().st_size
    # 检查：不得含 .env、附件1 文件名
    names = zipfile.ZipFile(OUT).namelist()
    bad = [x for x in names if x.endswith(".env") or re.search(r"(before_s2|after_gf3_hh|label)_1\d{3}\.tif", x, re.I)]
    assert not bad, bad
    print(f"{n} 个文件，原始 {size / 2**20:.0f} MB → zip {OUT.stat().st_size / 2**20:.0f} MB：{OUT}")


if __name__ == "__main__":
    main()
