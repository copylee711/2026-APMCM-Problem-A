"""Parse Hengzhou municipal government 'Township Profile' pages into plain text and a draft indicator table.
Input: data/raw/gxhx/pages/<year>_<township>.html (UTF-8, fetched via curl)
Output: data/raw/gxhx/txt/*.txt, data/raw/gxhx/township_profile_raw.csv (regex extraction; verify manually)
Run: uv run python scripts/data/gxhx_township.py
"""
import html
import pathlib
import re

import pandas as pd

D = pathlib.Path(__file__).resolve().parents[2] / "data" / "raw" / "gxhx"
(D / "txt").mkdir(exist_ok=True)

PATS = {
    "area_km2": r"(?:total\s+area|administrative\s+area|area)[^.;]{0,12}?([\d.]+)\s*(?:sq\s*km|km2|km)",
    "population_10k": r"(?:total\s+population|resident\s+population|registered\s+population|population)[^.;,]{0,10}?([\d.]+)\s*(?:10k|ten\s+thousand)",
    "population_count": r"(?:total\s+population|resident\s+population|registered\s+population|population)[^.;,]{0,10}?([\d]{4,6})\s*(?:people|persons)",
    "cropland_10k_mu": r"cropland(?:\s+area)?[^.;,]{0,8}?([\d.]+)\s*(?:10k\s*mu)",
    "n_villages": r"(\d+)\s*(?:administrative\s+villages|village\s+committees|villages\s*\(communities\))",
    "industrial_output_100m": r"above-scale\s+industrial\s+(?:gross\s+)?output[^.;,]{0,8}?([\d.]+)\s*(?:100m|billion)",
    "fiscal_revenue_10k": r"fiscal\s+(?:revenue|tax)[^.;,]{0,10}?([\d.]+)\s*(?:10k\s*CNY)",
    "rural_income_cny": r"rural\s+(?:resident|farmer)\s+per\s+capita\s+disposable\s+income[^.;,]{0,8}?([\d.]+)\s*(?:CNY|yuan)",
}

rows = []
for f in sorted((D / "pages").glob("*.html")):
    t = f.read_bytes().decode("utf-8", errors="ignore")
    b = re.sub(r"<script.*?</script>|<style.*?</style>", "", t, flags=re.S)
    b = html.unescape(re.sub(r"<[^>]+>", " ", b))
    b = re.sub(r"\s+", " ", b)
    i = b.find("Published")
    j = b.find("Print Page")
    body = b[i:j if j > i else len(b)]
    body = re.sub(r"(?<=\d) (?=[\d.])|(?<=\.) (?=\d)", "", body)   # numbers on pages are often split by spaces
    (D / "txt" / (f.stem + ".txt")).write_text(body, "utf-8")
    year, town = f.stem.split("_", 1)
    r = dict(profile_year=int(year), township=town, char_count=len(body))
    for k, p in PATS.items():
        m = re.findall(p, body)
        r[k] = m[0] if m else None
    rows.append(r)

df = pd.DataFrame(rows)
df.to_csv(D / "township_profile_raw.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
print(df.to_string(index=False))
