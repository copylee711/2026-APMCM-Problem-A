"""Problem 3 sample points: adjudication after two team members labelled independently (writes the 'final' column of
review_merged.csv plus an explanation in adjudication.csv).

Rules (fixed in advance, recorded point by point):
1. Both give the same 0/1 -> used directly;
2. One gives -1 (undecidable) and the other 0/1 -> the 0/1 is used;
3. 0/1 conflict: first-round points have a blind initial label by Claude, so the majority of three is used; ties, and
   second-round points, are re-examined by a third interpreter (Claude) on the chips with the same rule as the guide
   (label 1 only if the centre pixel turns newly dark on both 07-06 SAR scenes and was not water before the flood).
Usage: uv run python scripts/p3_adjudicate.py && uv run python -m flood.p3_sampling merge --apply
"""
from pathlib import Path

import numpy as np
import pandas as pd

SMP = Path(__file__).resolve().parents[1] / "outputs" / "p3" / "samples"
# Third-interpreter re-examination (0/1 conflicts without a majority), with reasons
THIRD = {
    23: (0, "the dark band at the cross disappears on 07-06; not new"),
    53: (0, "cross on a bright spot; the whole 07-06 scene is darker (calibration difference)"),
    57: (0, "dark area beside the cross; BC5 shows medium-bright texture at the cross"),
    118: (0, "new dark arc right of the cross; the cross itself does not darken"),
    132: (1, "on LT-1B 07-06 the cross lies inside a large new dark area (grey on 05-11)"),
    135: (1, "both 07-06 scenes darken at the cross, inside the edge of new water"),
    139: (0, "cross on a bridge/road bright line"),
    141: (0, "the cross is already dark water on 05-11; existing water body"),
    145: (1, "a new dark band crosses the cross on 07-06, absent on 05-11"),
    155: (0, "low-contrast change; no clear darkening at the cross"),
    157: (0, "BC5 shows a bright spot at the cross"),
    174: (0, "pre-flood S2 already shows a small dark pond at the cross; existing water"),
    178: (0, "dark patch lower-left of the cross; medium grey at the cross"),
    180: (0, "dark patches upper-left and right of the cross; the cross does not darken"),
    193: (0, "no consistent darkening at the cross"),
    194: (0, "new dark channel left of the cross; BC5 bright at the cross"),
    242: (0, "dark area left of the cross"),
    250: (1, "new dark patch at the cross on both 07-06 scenes"),
    251: (0, "the cross is already dark water on 05-11; existing water body"),
    261: (0, "low confidence by labeller B; only slight darkening at the cross"),
    262: (0, "dark band above; no change at the cross"),
    268: (0, "cross on a bright peninsula with dark water beside it"),
    284: (0, "cross on a bright line (road/buildings)"),
    287: (0, "cross on a bright building cluster"),
    296: (1, "new dark patch at the cross on both 07-06 scenes, absent on 05-11"),
    299: (0, "hill texture; no darkening at the cross on BC5"),
    302: (0, "cross next to bright buildings; no darkening"),
    308: (0, "dark pond already on 05-11; existing water body"),
}


def rd(f):
    r = pd.read_csv(f, encoding="utf-8-sig")[["id", "label", "confidence", "note"]]
    r["label"] = pd.to_numeric(r["label"], errors="coerce")
    return r.set_index("id")


def main():
    p = pd.read_csv(SMP / "points.csv", encoding="utf-8-sig").set_index("id")
    A, B = rd(SMP / "review_teammate1.csv").label, rd(SMP / "review_teammate2.csv").label
    rows = []
    for i in p.index:
        a, b, c = A.get(i, np.nan), B.get(i, np.nan), p.claude_initial.get(i, np.nan)
        if a in (0, 1) and a == b:
            continue
        votes = [x for x in (a, b, c) if x in (0, 1)]
        if not votes:
            fin, why = -1, "both undecidable"
        elif votes.count(1) * 2 > len(votes) or votes.count(0) * 2 > len(votes):
            fin = 1 if votes.count(1) * 2 > len(votes) else 0
            why = "one undecidable, other label used" if len(votes) == 1 else ("agree (one undecidable)" if len(set(votes)) == 1 else "majority of three (incl. Claude blind initial label)")
        else:
            fin, why = THIRD[i][0], "third interpreter: " + THIRD[i][1]
        rows.append(dict(id=i, stratum_name=p.stratum_name[i], round=p.round[i], teammate1=a, teammate2=b, claude_initial=c, final=fin, basis=why))
    adj = pd.DataFrame(rows)
    adj.to_csv(SMP / "adjudication.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"id": adj.id, "final": adj.final}).to_csv(SMP / "review_merged.csv", index=False, encoding="utf-8-sig")
    print(f"Points needing adjudication: {len(adj)}; final 1/0/-1: {adj.final.value_counts().to_dict()}")
    print(adj.basis.str.split(": ").str[0].value_counts().to_string())


if __name__ == "__main__":
    main()
