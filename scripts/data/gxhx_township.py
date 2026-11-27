"""横州市政府网站"乡镇概况"页面 -> 纯文本 + 关键指标初表。
输入：data/raw/gxhx/pages/<年份>_<乡镇>.html（UTF-8，由 curl 下载）
输出：data/raw/gxhx/txt/*.txt，data/raw/gxhx/township_profile_raw.csv（正则抽取，需人工核对）
运行：uv run python scripts/data/gxhx_township.py
"""
import html
import pathlib
import re

import pandas as pd

D = pathlib.Path(__file__).resolve().parents[2] / "data" / "raw" / "gxhx"
(D / "txt").mkdir(exist_ok=True)

PATS = {
    "面积_km2": r"(?:总?面积|行政区域面积|辖区面积|区域面积|总面积约)[^。；]{0,12}?([\d.]+)\s*(?:平方千米|平方公里|km)",
    "人口_万": r"(?:总人口|常住人口|户籍人口|人口)[^。；，]{0,10}?([\d.]+)\s*万",
    "人口_人": r"(?:总人口|常住人口|户籍人口|人口)[^。；，]{0,10}?([\d]{4,6})\s*人",
    "耕地_万亩": r"耕地(?:面积)?[^。；，]{0,8}?([\d.]+)\s*万亩",
    "村数": r"(\d+)\s*个(?:行政村|村委会|村（社区）|村\(社区\))",
    "规上工业产值_亿": r"规模以上工业(?:总)?产值[^。；，]{0,8}?([\d.]+)\s*亿",
    "财政收入_万": r"财政(?:收入|税收)[^。；，]{0,10}?([\d.]+)\s*万元",
    "农民人均收入_元": r"(?:农村居民|农民)人均可支配收入[^。；，]{0,8}?([\d.]+)\s*元",
}

rows = []
for f in sorted((D / "pages").glob("*.html")):
    t = f.read_bytes().decode("utf-8", errors="ignore")
    b = re.sub(r"<script.*?</script>|<style.*?</style>", "", t, flags=re.S)
    b = html.unescape(re.sub(r"<[^>]+>", " ", b))
    b = re.sub(r"\s+", " ", b)
    i = b.find("发布时间")
    j = b.find("打印本页")
    body = b[i:j if j > i else len(b)]
    body = re.sub(r"(?<=\d) (?=[\d.])|(?<=\.) (?=\d)", "", body)   # 页面里数字常被空格拆开
    (D / "txt" / (f.stem + ".txt")).write_text(body, "utf-8")
    year, town = f.stem.split("_", 1)
    r = dict(概况年份=int(year), 乡镇=town, 字数=len(body))
    for k, p in PATS.items():
        m = re.findall(p, body)
        r[k] = m[0] if m else None
    rows.append(r)

df = pd.DataFrame(rows)
df.to_csv(D / "township_profile_raw.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
print(df.to_string(index=False))
