"""中文阅读版译文核对：逐文件比较英文终稿与中文译文的数字、\\ref/\\cite/\\label、图片与浮动体参数、数学公式。
运行：uv run python scripts/zh_check.py [译文目录，默认 paper_zh/retrans/zh_new]
"""
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZH = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "paper_zh" / "retrans" / "zh_new"
FILES = ["00_abstract", "01_intro", "02_assumptions", "03_data", "04_p1", "05_p2", "06_p3", "07_p4", "08_p5",
         "09_evaluation", "10_letter"]
PATTERNS = {
    "num": r"(?<![A-Za-z\\])\d+(?:\.\d+)?",
    "ref": r"\\ref\{[^}]+\}", "cite": r"\\cite\{[^}]+\}", "label": r"\\label\{[^}]+\}",
    "incl": r"\\includegraphics\[[^\]]*\]\{[^}]+\}", "float": r"\\begin\{(?:figure|table)\}\[[^\]]*\]",
    "env": r"\\(?:begin|end)\{[^}]+\}", "math": r"\$[^$]+\$",
}


def main():
    bad = 0
    for f in FILES:
        en = (ROOT / "paper" / "sections" / f"{f}.tex").read_text(encoding="utf-8")
        zh = (ZH / f"{f}.tex").read_text(encoding="utf-8")
        msgs = []
        for k, rx in PATTERNS.items():
            a, b = Counter(re.findall(rx, en)), Counter(re.findall(rx, zh))
            if a != b:
                msgs.append(f"  {k}: missing {dict(a - b)} extra {dict(b - a)}")
        print(f, "OK" if not msgs else "")
        for m in msgs:
            print(m[:400])
        bad += bool(msgs)
    print("files with differences:", bad)


if __name__ == "__main__":
    main()
