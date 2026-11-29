"""核对 paper/code_en/ 英文展示副本与原代码逻辑一致：把两边语法树中的字符串常量统一替换、标识符按出现顺序
规范化后比较；并检查副本中没有中文字符。
运行：uv run python scripts/code_en_check.py [相对路径 ...]（默认检查 code_en 下全部 .py）
"""
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EN = ROOT / "paper" / "code_en"
CJK = re.compile(r"[　-〿一-鿿＀-￯]")


class Norm(ast.NodeTransformer):
    """字符串常量 → 'S'；标识符（变量、属性、参数、函数名）→ 按首次出现编号，允许中文标识符改名为英文。"""

    def __init__(self):
        self.ids = {}

    def _n(self, s, kind="v"):
        # 变量/参数/函数名共用一套编号；属性名、调用关键字各自编号，避免中文关键字译成英文后与已有变量重名造成误报
        d = self.ids.setdefault(kind, {})
        return d.setdefault(s, f"{kind}{len(d)}")

    def visit_Constant(self, node):
        if isinstance(node.value, str):
            return ast.copy_location(ast.Constant("S"), node)
        return node

    def visit_JoinedStr(self, node):
        return ast.copy_location(ast.Constant("S"), node)

    def visit_Name(self, node):
        node.id = self._n(node.id)
        return node

    def visit_Attribute(self, node):
        self.generic_visit(node)
        node.attr = self._n(node.attr, "a")
        return node

    def visit_arg(self, node):
        node.arg = self._n(node.arg)
        return node

    def visit_Call(self, node):
        # dict(...)/.assign(...)/.agg(...) 的关键字只是列名标签，与字符串常量同样处理
        f = node.func
        lab = (isinstance(f, ast.Name) and f.id == "dict") or (isinstance(f, ast.Attribute) and f.attr in ("assign", "agg"))
        for k in node.keywords:
            k.lab = lab
        self.generic_visit(node)
        return node

    def visit_keyword(self, node):
        self.generic_visit(node)
        if node.arg:
            node.arg = "K" if getattr(node, "lab", False) else self._n(node.arg, "k")
        return node

    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        node.name = self._n(node.name)
        return node


def dump(path):
    t = ast.parse(path.read_text(encoding="utf-8"))
    return ast.dump(Norm().visit(t), include_attributes=False)


def main(files):
    bad = 0
    for rel in files:
        src, en = ROOT / rel, EN / rel
        cjk = CJK.findall(en.read_text(encoding="utf-8"))
        same = dump(src) == dump(en)
        print(f"{rel}: 逻辑{'一致' if same else '不一致'}{'' if not cjk else f'，残留中文 {len(cjk)} 处'}")
        bad += (not same) or bool(cjk)
    print("有问题的文件数：", bad)
    return bad


if __name__ == "__main__":
    fs = sys.argv[1:] or sorted(p.relative_to(EN).as_posix() for p in EN.rglob("*.py"))
    sys.exit(main(fs))
