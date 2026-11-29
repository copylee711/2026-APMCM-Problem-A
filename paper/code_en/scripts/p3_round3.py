"""Problem 3, round 3: a third team member who did not participate in the first two rounds independently
reviews points where the first two interpreters disagreed and a third opinion was needed.

prepare: Select third-interpreter and majority-of-three decisions from adjudication.csv. Shuffle the
points, renumber them 1..n, and render chips in the original format, hiding strata, original IDs and
previous labels. Package the chips, blank form and rules in outputs/p3/samples/round3/p3_review_round3.zip.
Only round3/key.csv links the two sets of IDs and is excluded from the archive.
apply: Read round3/blank_round3.csv and restore the original IDs. Keep agreed labels. If one interpreter
was undecided, use the other's label. For conflicting labels, the third interpreter breaks the tie.
Write adjudication.csv and review_merged.csv (id, final), then run flood.p3_sampling merge --apply and estimate.
Run: uv run python scripts/p3_round3.py prepare | apply
"""
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import flood.p3_sampling as ps

ROOT = Path(__file__).resolve().parents[1]
SMP = ROOT / "outputs" / "p3" / "samples"
R3 = SMP / "round3"
GUIDE = ROOT / "docs" / "p3_sample_review_guide.md"


def prepare(seed=3):
    adj = pd.read_csv(SMP / "adjudication.csv")
    pick = adj[adj["basis"].astype(str).str.contains("third interpreter|majority of three")]
    pts = pd.read_csv(SMP / "points.csv")
    df = pts[pts.id.isin(pick.id)].sample(frac=1, random_state=seed).reset_index(drop=True)
    R3.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"new_id": np.arange(1, len(df) + 1), "original_id": df.id}).to_csv(R3 / "key.csv", index=False,
                                                                           encoding="utf-8-sig")
    df = df.assign(id=np.arange(1, len(df) + 1))
    _, _, crs = ps.strata_map()
    ps.SMP = R3
    ps.render(df, crs)
    for f in R3.glob("sheet_*.png"):
        f.rename(R3 / f.name.replace("sheet_", "r3_sheet_"))
    pd.DataFrame({"id": df.id, "chip": [f"r3_sheet_{(i - 1) // 8 + 1:02d}.png row {(i - 1) % 8 + 1}" for i in df.id],
                  "ref": df.ref, "label": "", "confidence": "", "note": ""}).to_csv(R3 / "blank_round3.csv", index=False,
                                                                       encoding="utf-8-sig")
    guide = GUIDE.read_text(encoding="utf-8")
    rules = guide[guide.index("## 3."):guide.index("## 6.")]
    (R3 / "review_instructions.md").write_text(
        "# Problem 3 round-three review instructions\n\n"
        f"Review {len(df)} points, starting with r3_sheet_01.png. Each sheet has 8 rows. Find ID n on sheet (n-1)//8+1, row (n-1)%8+1.\n"
        "The points are shuffled, with strata and previous labels hidden. Work independently of the other two interpreters.\n"
        "Follow the rules below. In blank_round3.csv, enter 1/0/-1 under 'label' and high/low under 'confidence'. Add a note for low confidence or -1.\n\n" + rules,
        encoding="utf-8")
    zp = R3 / "p3_review_round3.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(R3.glob("r3_sheet_*.png")) + [R3 / "blank_round3.csv", R3 / "review_instructions.md"]:
            z.write(f, f.name)
    print(f"{len(df)} points; archive: {zp} ({zp.stat().st_size / 1e6:.1f} MB)")


def apply():
    key = pd.read_csv(R3 / "key.csv")
    r3 = pd.read_csv(R3 / "blank_round3.csv").merge(key, left_on="id", right_on="new_id")
    lab3 = dict(zip(r3.original_id, pd.to_numeric(r3.label, errors="coerce")))
    a = pd.read_csv(SMP / "review_teammate1.csv")[["id", "label"]].set_index("id").label
    b = pd.read_csv(SMP / "review_teammate2.csv")[["id", "label"]].set_index("id").label
    rows = []
    for i in a.index:
        x, y = a.get(i), b.get(i)
        x = int(x) if pd.notna(x) else -1
        y = int(y) if pd.notna(y) else -1
        c = lab3.get(i)
        c = int(c) if c is not None and pd.notna(c) else None
        if x in (0, 1) and x == y:
            fin, why = x, "agree"
        elif x in (0, 1) and y not in (0, 1):
            fin, why = x, "one undecidable, other label used"
        elif y in (0, 1) and x not in (0, 1):
            fin, why = y, "one undecidable, other label used"
        elif x in (0, 1):
            fin, why = (c, "conflicting labels, third interpreter decided (majority of three)") if c in (0, 1) else (-1, "conflicting labels, third interpreter undecidable")
        else:
            fin, why = (c, "both undecidable, third interpreter label used") if c in (0, 1) else (-1, "all three undecidable")
        rows.append(dict(id=i, teammate1=x, teammate2=y, teammate3=c if c is not None else "", final=fin, basis=why))
    out = pd.DataFrame(rows)
    out.to_csv(SMP / "adjudication.csv", index=False, encoding="utf-8-sig")
    out[["id", "final"]].to_csv(SMP / "review_merged.csv", index=False, encoding="utf-8-sig")
    print(out.basis.value_counts().to_string())
    miss = set(key.original_id) - set(i for i, v in lab3.items() if pd.notna(v))
    if miss:
        print("Original IDs missing a round-three label:", sorted(miss))


if __name__ == "__main__":
    {"prepare": prepare, "apply": apply}[sys.argv[1]]()
