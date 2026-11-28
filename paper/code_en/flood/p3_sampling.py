"""Problem 3: Stratified probability sampling and visual-check chips for LT-1B 07-06 area calibration.

Sampling frame: LT-1B 05-11/07-06 common valid domain intersected with >= 1 high-res reference SAR
(Shenqi-02 BC5 07-06 22:38 CST, Dongpo-15 HTSC 07-07 11:38 CST; water appears dark and smooth).
Four strata: S1 change G & model; S2 change G only; S3 model only (07-06 prob > 0.5); S4 background.
Equal simple random sampling per stratum (weight = stratum_pixels / stratum_n).
Labeling question: "Is this point newly flooded water on 07-06 evening (non-water in Mar-May, water
in reference SAR)?": 1 yes, 0 no, -1 undecidable.
Chips (600 m x 600 m): pre-S2 RGB, LT-1B 05-11, LT-1B 07-06, reference SAR (2 m), post-S2 07-12/13 RGB.

Usage:
  uv run python -m flood.p3_sampling sample [--n 20] -> outputs/p3/samples/points.csv, sheet_*.png
  uv run python -m flood.p3_sampling extra           -> split background into edge (<= 300 m of candidate
                                                        or model prob 0.2-0.5) and far zones, draw 20 + 10 extra
  uv run python -m flood.p3_sampling round2          -> round 2: 200 more points (about 17 per S1-S3, 100 S4a, 50 S4b),
                                                        sheets from sheet_15, blank sheet blank_round2.csv
  uv run python -m flood.p3_sampling estimate        -> read 'label' in points.csv and compute stratified estimate
     Background is estimated by substratum: original 20 samples falling in each substratum remain equal-probability
     samples and are pooled with the extra draws.
"""
from __future__ import annotations

import argparse
import glob

import matplotlib
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .data import ROOT  # noqa: E402

PROC = ROOT / "data" / "proc" / "hengzhou"
NODA = ROOT / "data" / "raw" / "noda"
S2 = ROOT / "data" / "raw" / "hengzhou" / "s2_l2a"
OUT = ROOT / "outputs" / "p3"
SMP = OUT / "samples"
REFS = {"BC5 07-06 22:38": "20260706_BC5/*/*/*.tiff", "HTSC 07-07 11:38": "20260707_HTSC/*/*.tiff"}
STRATA = {1: "S1 agreement", 2: "S2 change-only", 3: "S3 model-only", 4: "S4 background"}
KM2 = 100 / 1e6


def ref_coverage(shape, tr, crs):
    """Cached coverage masks of each reference image on the target grid."""
    f = PROC / "ref_coverage.npz"
    if f.exists():
        z = np.load(f)
        return {k: z[k.replace(" ", "_")] for k in REFS}
    out = {}
    for name, pat in REFS.items():
        m = np.zeros(shape, bool)
        for src in glob.glob(str(NODA / pat)):
            with rasterio.open(src) as d:
                dst = np.zeros(shape, np.float32)
                reproject(rasterio.band(d, 1), dst, src_nodata=0, dst_transform=tr, dst_crs=crs, dst_nodata=0,
                          resampling=Resampling.average)
            m |= dst > 0
        out[name] = m
    np.savez_compressed(f, **{k.replace(" ", "_"): v for k, v in out.items()})
    return out


def strata_map():
    ch = rasterio.open(OUT / "change_lt1b.tif")
    cls = ch.read(1)
    p1 = rasterio.open(OUT / "prob_lt1b_0706.tif").read(1)
    V = cls > 0
    G = cls == 3
    M = (p1 != 255) & (p1 > 127) & V
    st = np.zeros(cls.shape, np.uint8)
    st[G & M] = 1
    st[G & ~M] = 2
    st[M & ~G] = 3
    st[V & ~G & ~M] = 4
    return st, ch.transform, ch.crs


def chip(src_path, x, y, crs, half=300, res=2.0, band=1):
    tr = from_origin(x - half, y + half, res, res)
    n = int(2 * half / res)
    dst = np.zeros((n, n), np.float32)
    with rasterio.open(src_path) as d:
        reproject(rasterio.band(d, band), dst, dst_transform=tr, dst_crs=crs, resampling=Resampling.bilinear,
                  src_nodata=d.nodata if d.nodata is not None else 0, dst_nodata=0)
    return dst


def sample(n=20, seed=0):
    st, tr, crs = strata_map()
    cov = ref_coverage(st.shape, tr, crs)
    anyref = np.zeros(st.shape, bool)
    for m in cov.values():
        anyref |= m
    rng = np.random.default_rng(seed)
    rows = []
    for h, name in STRATA.items():
        pool = np.flatnonzero((st == h) & anyref)
        pick = rng.choice(pool, min(n, len(pool)), replace=False)
        for k in pick:
            r, c = divmod(int(k), st.shape[1])
            x, y = tr * (c + 0.5, r + 0.5)
            ref = next(nm for nm, m in cov.items() if m[r, c])
            rows.append(dict(stratum=h, stratum_name=name, row=r, col=c, x=x, y=y, ref=ref,
                             stratum_pixels=len(pool), label=np.nan, note=""))
    df = pd.DataFrame(rows)
    df["stratum_n"] = df.groupby("stratum").stratum.transform("size")
    df["weight_km2"] = df.stratum_pixels / df.stratum_n * KM2
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)     # Shuffle to blind stratum during labeling
    df.insert(0, "id", np.arange(1, len(df) + 1))
    SMP.mkdir(parents=True, exist_ok=True)
    df.to_csv(SMP / "points.csv", index=False, encoding="utf-8-sig")
    render(df, crs)
    print(df.groupby("stratum_name").agg(n_samples=("id", "size"), stratum_km2=("stratum_pixels", lambda v: v.iloc[0] * KM2)).round(1))


def render(df, crs, per=8, start=1):
    pre = [str(S2 / f"s2_pre_{b}_core10m.tif") for b in ("B04", "B03", "B02")]
    post = [str(S2 / f"s2_post_{b}_core10m.tif") for b in ("B04", "B03", "B02")]
    l0, l1 = str(PROC / "sar_lt1b_0511_core10m.tif"), str(PROC / "sar_lt1b_0706_core10m.tif")
    refsrc = {k: glob.glob(str(NODA / p)) for k, p in REFS.items()}
    for s in range(0, len(df), per):
        sub = df.iloc[s:s + per]
        fig, ax = plt.subplots(len(sub), 5, figsize=(15, 3.1 * len(sub)))
        for i, (_, p) in enumerate(sub.iterrows()):
            rgb = lambda fs, k: np.clip(np.stack([chip(f, p.x, p.y, crs, res=10) for f in fs], -1) / k, 0, 1)
            panels = [(rgb(pre, 1800), "pre S2 Mar-Apr"), (chip(l0, p.x, p.y, crs, res=10), "LT1B 05-11"),
                      (chip(l1, p.x, p.y, crs, res=10), "LT1B 07-06 18:41")]
            rc = None
            for f in refsrc[p.ref]:
                c = chip(f, p.x, p.y, crs)
                if (c > 0).mean() > 0.5:
                    rc = c
                    break
            if rc is None:
                rc = np.zeros((300, 300))
            v = rc[rc > 0]
            panels.append((rc, p.ref, (0, np.percentile(v, 98) if v.size else 1)))
            panels.append((rgb(post, 2500), "post S2 07-12/13"))
            for j, pn in enumerate(panels):
                a = ax[i, j]
                img = pn[0]
                if img.ndim == 3:
                    a.imshow(img)
                else:
                    lim = pn[2] if len(pn) > 2 else (0, 200)
                    a.imshow(img, cmap="gray", vmin=lim[0], vmax=lim[1])
                h, w = img.shape[:2]
                a.plot([w / 2], [h / 2], "r+", ms=14, mew=2)
                a.set_xticks([]); a.set_yticks([])
                a.set_title(f"#{p.id} {pn[1]}" if j == 0 else pn[1], fontsize=9)
        plt.tight_layout()
        plt.savefig(SMP / f"sheet_{s // per + start:02d}.png", dpi=60)
        plt.close(fig)


def background_split(st):
    """Split background stratum (4): 41 edge zone, 42 far zone."""
    from scipy import ndimage as ndi
    p1 = rasterio.open(OUT / "prob_lt1b_0706.tif").read(1)
    cand = np.isin(st, [1, 2, 3])
    near = ndi.binary_dilation(cand, iterations=30)
    mid = (p1 != 255) & (p1 > 0.2 * 254) & (p1 <= 127)
    sub = np.zeros(st.shape, np.uint8)
    sub[(st == 4) & (near | mid)] = 41
    sub[(st == 4) & ~(near | mid)] = 42
    return sub


def extra(n_edge=20, n_far=10, seed=1):
    st, tr, crs = strata_map()
    cov = ref_coverage(st.shape, tr, crs)
    anyref = np.zeros(st.shape, bool)
    for m in cov.values():
        anyref |= m
    sub = background_split(st) * anyref
    df = pd.read_csv(SMP / "points.csv")
    df["substratum"] = [int(sub[r, c]) if h == 4 else h for h, r, c in zip(df.stratum, df.row, df.col)]
    rng = np.random.default_rng(seed)
    rows = []
    for h, n in ((41, n_edge), (42, n_far)):
        pool = np.flatnonzero(sub == h)
        for k in rng.choice(pool, n, replace=False):
            r, c = divmod(int(k), st.shape[1])
            x, y = tr * (c + 0.5, r + 0.5)
            ref = next(nm for nm, m in cov.items() if m[r, c])
            rows.append(dict(stratum=4, stratum_name=STRATA[4], substratum=h, row=r, col=c, x=x, y=y,
                             ref=ref, label=np.nan, note="extra"))
    add = pd.DataFrame(rows).sample(frac=1, random_state=seed)
    add.insert(0, "id", np.arange(df.id.max() + 1, df.id.max() + 1 + len(add)))
    df["substratum_pixels"] = df.substratum.map(lambda h: int((sub == h).sum()) if h in (41, 42) else np.nan)
    add["substratum_pixels"] = add.substratum.map(lambda h: int((sub == h).sum()))
    out = pd.concat([df, add], ignore_index=True)
    out.to_csv(SMP / "points.csv", index=False, encoding="utf-8-sig")
    render(add.reset_index(drop=True), crs, start=len(df) // 8 + 1)
    print("Edge zone", round((sub == 41).sum() * KM2, 1), "km2; far zone", round((sub == 42).sum() * KM2, 1), "km2")


ROUND2 = {1: 17, 2: 17, 3: 16, 41: 100, 42: 50}     # Round 2: more background points lower the zero-hit bound; candidate strata narrow the CI


def round2(seed=2):
    """Round-2 draw: equal-probability sampling in each (sub)stratum after removing already sampled pixels, so the pooled
    sample is still a simple random sample within each stratum. New ids start at a multiple of 8 plus 1, so every sheet has
    8 rows and sheet numbers follow blank().
    Output: appended to points.csv (round=2), sheets from sheet_15, blank_round2.csv (blank sheet for the new points)."""
    st, tr, crs = strata_map()
    cov = ref_coverage(st.shape, tr, crs)
    anyref = np.zeros(st.shape, bool)
    for m in cov.values():
        anyref |= m
    sub = background_split(st) * anyref
    df = pd.read_csv(SMP / "points.csv")
    if "round" not in df:
        df["round"] = 1
    if "substratum" not in df:
        df["substratum"] = df.stratum
    used = set(df.row.astype(int) * st.shape[1] + df.col.astype(int))
    rng = np.random.default_rng(seed)
    rows = []
    for h, n in ROUND2.items():
        mask = (sub == h) if h in (41, 42) else ((st == h) & anyref)
        pool_all = np.flatnonzero(mask)
        pool = np.setdiff1d(pool_all, np.fromiter(used, np.int64))
        for k in rng.choice(pool, n, replace=False):
            r, c = divmod(int(k), st.shape[1])
            x, y = tr * (c + 0.5, r + 0.5)
            ref = next(nm for nm, m in cov.items() if m[r, c])
            lay = 4 if h in (41, 42) else h
            rows.append(dict(stratum=lay, stratum_name=STRATA[lay], substratum=h, row=r, col=c, x=x, y=y, ref=ref,
                             stratum_pixels=int(((st == lay) & anyref).sum()),
                             substratum_pixels=len(pool_all) if h in (41, 42) else np.nan,
                             label=np.nan, note="round 2", round=2))
    add = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    start = int(np.ceil(df.id.max() / 8) * 8) + 1
    add.insert(0, "id", np.arange(start, start + len(add)))
    out = pd.concat([df, add], ignore_index=True)
    out["stratum_n"] = out.groupby("stratum").stratum.transform("size")
    out["weight_km2"] = out.stratum_pixels / out.stratum_n * KM2
    out.to_csv(SMP / "points.csv", index=False, encoding="utf-8-sig")
    bl = pd.DataFrame({"id": add.id, "chip": [f"sheet_{(i - 1) // 8 + 1:02d}.png row {(i - 1) % 8 + 1}" for i in add.id],
                       "ref_image": add.ref, "label": "", "confidence": "", "note": ""})
    bl.to_csv(SMP / "blank_round2.csv", index=False, encoding="utf-8-sig")
    print("Added", len(add), "points, ids", start, "-", start + len(add) - 1, "; per substratum:", add.groupby("substratum").size().to_dict())
    render(add, crs, start=(start - 1) // 8 + 1)


def estimate():
    df = pd.read_csv(SMP / "points.csv")
    if "substratum" not in df:
        df["substratum"] = df.stratum
    names = dict(STRATA) | {41: "S4a background-edge", 42: "S4b background-far"}
    rows = []
    tot, var = 0.0, 0.0
    for h, g in df.groupby("substratum"):
        okg = g[g.label.isin([0, 1])]
        Nh = (g.substratum_pixels.iloc[0] if h in (41, 42) else g.stratum_pixels.iloc[0]) * KM2
        nh = len(okg)
        p = okg.label.mean()
        tot += Nh * p
        var += Nh ** 2 * p * (1 - p) / max(nh - 1, 1)
        up = 1 - 0.05 ** (1 / nh) if p == 0 else np.nan        # One-sided 95% upper bound for 0 hits (exact binomial)
        rows.append(dict(stratum=names[h], stratum_km2=Nh, n_valid=nh, n_undecidable=int((g.label == -1).sum()),
                         new_fraction=p, estimate_km2=Nh * p, zero_hit_upper_km2=Nh * up if p == 0 else np.nan))
    t = pd.DataFrame(rows)
    se = np.sqrt(var)
    print(t.round(3).to_string(index=False))
    print(f"New inundation in the sampling frame: {tot:.1f} km2, 95% CI [{tot - 1.96 * se:.1f}, {tot + 1.96 * se:.1f}]"
          f" (zero-hit strata may add at most {np.nansum(t.zero_hit_upper_km2):.1f} km2)")
    t.to_csv(SMP / "estimate.csv", index=False, encoding="utf-8-sig")


def blank():
    """Export blind review sheet (omitting stratum, initial labels, and notes); reviewers copy to review_<name>.csv."""
    df = pd.read_csv(SMP / "points.csv")
    out = pd.DataFrame({"id": df.id, "chip": [f"sheet_{(i - 1) // 8 + 1:02d}.png row {(i - 1) % 8 + 1}" for i in df.id],
                        "ref_image": df.ref, "label": "", "confidence": "", "note": ""})
    out.to_csv(SMP / "review_blank.csv", index=False, encoding="utf-8-sig")
    print("Wrote", SMP / "review_blank.csv", len(out), "rows")


def _kappa(a, b):
    m = a.isin([0, 1]) & b.isin([0, 1])
    a, b = a[m].astype(int), b[m].astype(int)
    if len(a) == 0:
        return np.nan, 0
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else 1.0, len(a)


def merge(apply=False):
    """Merge review_*.csv: agreement stats and disagreement list; --apply writes final labels to points.csv and re-estimates.
    Final label = manual 'final' column in review_merged.csv; falls back to unanimous reviewer label; aborts --apply if unresolved."""
    df = pd.read_csv(SMP / "points.csv")
    if "claude_initial" not in df:
        df["claude_initial"] = df.label
    files = sorted(f for f in glob.glob(str(SMP / "review_*.csv")) if not f.endswith(("_blank.csv", "_merged.csv")))
    if not files:
        raise SystemExit("No outputs/p3/samples/review_<name>.csv found")
    m = df[["id", "stratum_name", "claude_initial"]].copy()
    names = []
    for f in files:
        nm = f.split("review_")[-1][:-4]
        r = pd.read_csv(f, encoding="utf-8-sig")[["id", "label", "confidence", "note"]]
        r["label"] = pd.to_numeric(r["label"], errors="coerce")
        bad = r[~r.label.isin([0, 1, -1])]
        if len(bad):
            print(f"[{nm}] {len(bad)} rows missing or not in 1/0/-1: ids {bad.id.tolist()[:20]}")
        m = m.merge(r.rename(columns={"label": nm, "confidence": f"{nm}_confidence", "note": f"{nm}_note"}), on="id", how="left")
        names.append(nm)
    L = m[names]
    m["agreed"] = L.nunique(axis=1, dropna=True).eq(1) & L.notna().all(axis=1)
    old = SMP / "review_merged.csv"
    if old.exists():
        o = pd.read_csv(old, encoding="utf-8-sig")
        if "final" in o:
            m = m.merge(o[["id", "final"]], on="id", how="left")
    if "final" not in m:
        m["final"] = np.nan
    m["final"] = pd.to_numeric(m["final"], errors="coerce")
    m["adopted"] = m["final"].where(m["final"].isin([0, 1, -1]), L.iloc[:, 0].where(m["agreed"]))
    m.to_csv(old, index=False, encoding="utf-8-sig")

    print(f"Reviewers: {names}; unanimous {int(m.agreed.sum())}/{len(m)} points")
    for i, a in enumerate(names):
        k, n = _kappa(m[a], m["claude_initial"])
        print(f"  {a} vs Claude initial: Cohen kappa = {k:.2f} (n={n}), changed {int((m[a] != m['claude_initial']).sum())} points")
        for b in names[i + 1:]:
            k, n = _kappa(m[a], m[b])
            print(f"  {a} vs {b}: Cohen kappa = {k:.2f} (n={n})")
    for lay, g in m.groupby("stratum_name"):
        print(f"  {lay}: agreement {g.agreed.mean():.2f}")
    todo = m[m["adopted"].isna()]
    if len(todo):
        print(f"\nPending review ({len(todo)} points; fill 'final' with 1/0/-1 in review_merged.csv and rerun):")
        print(todo[["id"] + names].to_string(index=False))
    if apply:
        if len(todo):
            raise SystemExit("Unresolved points remain; not written back.")
        df["label"] = df.id.map(m.set_index("id")["adopted"])
        df["reviewer"] = f"{len(names)} team members labelled independently; disagreements resolved per adjudication.csv"
        df.to_csv(SMP / "points.csv", index=False, encoding="utf-8-sig")
        print("\nWritten back to points.csv (initial labels kept in 'claude_initial'). Re-estimating:")
        estimate()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["sample", "extra", "round2", "estimate", "blank", "merge"])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    {"sample": lambda: sample(a.n), "extra": extra, "round2": round2, "estimate": estimate, "blank": blank,
     "merge": lambda: merge(a.apply)}[a.step]()
