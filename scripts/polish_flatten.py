"""论文润色辅助：把 paper/main.tex 的正文各节内联成单文件副本 paper/polish/main_flat.tex（附录保持 \\input）。
润色结果写在 paper/polish/main_polished.tex，人工审阅后逐处采纳回 sections/*.tex。
运行：uv run python scripts/polish_flatten.py
"""
import re
from pathlib import Path

P = Path(__file__).resolve().parents[1] / "paper"


def inline(m):
    name = m.group(1)
    if "appendix" in name:
        return m.group(0)
    body = (P / "sections" / f"{name}.tex").read_text(encoding="utf-8").rstrip()
    return f"%%%% BEGIN FILE sections/{name}.tex\n{body}\n%%%% END FILE sections/{name}.tex"


def main():
    src = (P / "main.tex").read_text(encoding="utf-8")
    out = re.sub(r"\\input\{sections/([^}]+)\}", inline, src)
    (P / "polish").mkdir(exist_ok=True)
    (P / "polish" / "main_flat.tex").write_text(out, encoding="utf-8")
    print(len(out), "chars,", out.count("BEGIN FILE"), "files inlined")


if __name__ == "__main__":
    main()
