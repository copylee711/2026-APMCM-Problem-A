"""把 agy 润色稿 paper/polish/main_polished.tex 写回 sections/*.tex，按审阅结果把指定改动块恢复为原文。

REVERT 的块号与 difflib 按行比较的改动块编号一致（审阅时用同样方法列出）；FIX 为写回后的逐字修正。
运行：uv run python scripts/polish_apply.py
"""
import difflib
import re
from pathlib import Path

P = Path(__file__).resolve().parents[1] / "paper"
REVERT = {
    "sections/04_p1.tex": {9},          # "highest spatial-CV accuracy" 与表 4 不符（ImageNet 初始化更高）
    "sections/05_p2.tex": {12},         # 重组后 additive/logit 对比含混
    "sections/06_p3.tex": {5, 8, 13},   # 误报段易误读；"每层 200 点"错误；末句别扭
    "sections/07_p4.tex": {1, 6, 10},   # 病句；失去服务人口定义被弱化；定语别扭
    "sections/10_letter.tex": {2},      # "8 小时后才到"改变原意
}
FIX = {
    "sections/00_abstract.tex": [("plus the source lake raises", "plus the other lake raises")],
    "sections/04_p1.tex": [("\\subsection{How land-cover false positives and negatives affect area}",
                            "\\subsection{How false positives and negatives under different land covers affect the area}")],
}


def split(s):
    return dict(re.findall(r"%%%% BEGIN FILE (\S+)\n(.*?)\n%%%% END FILE \1", s, re.S))


def main():
    A = split((P / "polish" / "main_flat.tex").read_text(encoding="utf-8"))
    B = split((P / "polish" / "main_polished.tex").read_text(encoding="utf-8"))
    for f, old in A.items():
        a, b = old.split("\n"), B[f].split("\n")
        out, k = [], 0
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if op == "equal":
                out += a[i1:i2]
                continue
            k += 1
            out += a[i1:i2] if k in REVERT.get(f, ()) else b[j1:j2]
        s = "\n".join(out) + "\n"
        for x, y in FIX.get(f, []):
            assert x in s, (f, x)
            s = s.replace(x, y)
        (P / f).write_text(s, encoding="utf-8")
        print(f, "blocks", k, "reverted", sorted(REVERT.get(f, ())))


if __name__ == "__main__":
    main()
