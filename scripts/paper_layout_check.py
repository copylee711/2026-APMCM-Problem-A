"""论文 PDF 版面检查：空小节、未被引用的图表、图表出现顺序与正文首次引用顺序。
运行：uv run python scripts/paper_layout_check.py
"""
import re
from pathlib import Path

import pymupdf

PDF = Path(__file__).resolve().parents[1] / "paper" / "main.pdf"
HEAD = re.compile(r"^(?:[IVX]+\.\s+\S|\d+\s?\.\s?\d+\s+[A-Z])")


def main():
    d = pymupdf.open(PDF)
    body_end = next(i for i in range(len(d)) if re.search(r"\nXII\. Appendix|\nAppendix\n", d[i].get_text()))
    lines = []
    for pno in range(2, body_end):
        for b in d[pno].get_text("dict")["blocks"]:
            for l in b.get("lines", []):
                t = "".join(s["text"] for s in l["spans"]).strip()
                if t and not re.match(r"^(Team #|Page \d+ of)", t):
                    bold = any("Bold" in s["font"] for s in l["spans"])
                    size = max(s["size"] for s in l["spans"])
                    lines.append((pno + 1, l["bbox"][1], size, bold, t))
    heads = [i for i, x in enumerate(lines) if x[3] and x[2] >= 11.5 and HEAD.match(x[4])]
    for a, b in zip(heads, heads[1:]):
        if re.match(r"^\d", lines[a][4]) and b - a <= 1:
            print("EMPTY SUBSECTION:", lines[a][0], lines[a][4], "->", lines[b][4])
    cap, ment = {}, {}
    for idx, (p, y, s, bo, t) in enumerate(lines):
        m = re.match(r"^(Figure|Table) (\d+)\b", t)
        is_cap = bool(m and bo)
        if is_cap:
            cap.setdefault((m.group(1), int(m.group(2))), (p, y, idx))
        for mm in re.finditer(r"(Fig\.|Figure|Table)~?\s?(\d+)", t):
            if is_cap and mm.start() == 0:
                continue
            k = ("Figure" if mm.group(1).startswith("Fig") else "Table", int(mm.group(2)))
            ment.setdefault(k, (p, y, idx))
    for kind in ("Figure", "Table"):
        ks = sorted(k for k in cap if k[0] == kind)
        for k in ks:
            if k not in ment:
                print("NEVER REFERENCED:", k)
        order = sorted((k for k in ks if k in ment), key=lambda k: ment[k][2])
        if [k[1] for k in order] != sorted(k[1] for k in order):
            print(kind, "first-mention order:", [k[1] for k in order])
        for k in ks:
            if k in ment:
                cp, mp = cap[k][0], ment[k][0]
                note = "" if 0 <= cp - mp <= 1 else ("  <-- before first mention" if cp < mp else "  <-- far")
                print(f"{kind} {k[1]:2d}: page {cp}, first mention page {mp}{note}")


if __name__ == "__main__":
    main()
