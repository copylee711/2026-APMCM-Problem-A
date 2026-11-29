"""Problem 3 supplement: independent stratified random sampling and estimation for the Jilin-1 SAR exclusive zone.

Sampling frame: inside assessed town polygons, outside the LT-1B common valid domain, and covered by at least one
high-resolution independent SAR reference scene (BC5 07-06 22:38 3 m VV, HTSC 07-07 11:38 1.5 m, BC6 07-07 12:01 3 m VV).
Strata (3 strata, 80 points, shuffled blind):
  J1 Jilin-1 mapped ponding: 35 pts; J2a 300 m background edge: 25 pts; J2b far background: 20 pts.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy import ndimage as ndi

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "proc" / "hengzhou"
NODA = ROOT / "data" / "raw" / "noda"
S2 = ROOT / "data" / "raw" / "hengzhou" / "s2_l2a"
TOWNS = ROOT / "data" / "raw" / "admin" / "hengzhou_townships.geojson"
P3 = ROOT / "outputs" / "p3"
OUT = P3 / "samples_jz1"
KM2 = 100 / 1e6

REFS = {
    "BC5 07-06 22:38": "20260706_BC5/**/*.tif*",
    "HTSC 07-07 11:38": "20260707_HTSC/**/*.tif*",
    "BC6 07-07 12:01": "20260707_BC6/**/*.tif*",
}
STRATA = {1: "J1 Jilin-1 ponding", 21: "J2a background edge (300m)", 22: "J2b background far"}
ALLOC = {1: 35, 21: 25, 22: 20}


def build_ref_cov(shape, tr, crs):
    cache = PROC / "ref_coverage_jz1.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: z[k.replace(" ", "_")] for k in REFS}
    out = {}
    for name, pat in REFS.items():
        m = np.zeros(shape, bool)
        for src in glob.glob(str(NODA / pat), recursive=True):
            with rasterio.open(src) as d:
                sh, sw = max(1, d.height // 8), max(1, d.width // 8)
                arr = (d.read(1, out_shape=(sh, sw)) > 0).astype(np.uint8)
                str_ = d.transform * rasterio.Affine.scale(d.width / sw, d.height / sh)
                dst = np.zeros(shape, np.uint8)
                reproject(arr, dst, src_transform=str_, src_crs=d.crs,
                          dst_transform=tr, dst_crs=crs, resampling=Resampling.nearest)
                m |= dst > 0
        out[name] = m
    np.savez_compressed(cache, **{k.replace(" ", "_"): v for k, v in out.items()})
    return out


def chip(src_path, x, y, crs, half=300, res=2.5, band=1):
    tr = from_origin(x - half, y + half, res, res)
    n = int(2 * half / res)
    dst = np.zeros((n, n), np.float32)
    with rasterio.open(src_path) as d:
        reproject(rasterio.band(d, band), dst, dst_transform=tr, dst_crs=crs,
                  resampling=Resampling.bilinear,
                  src_nodata=d.nodata if d.nodata is not None else 0, dst_nodata=0)
    return dst


def best_ref_chip(files, x, y, crs, half=300, res=2.5):
    for f in files:
        c = chip(f, x, y, crs, half=half, res=res)
        if (c > 0).mean() > 0.35:
            return c
    return None


def sample(seed=2026):
    ch = rasterio.open(P3 / "change_lt1b.tif")
    c6 = ch.read(1)
    tr, crs, shape = ch.transform, ch.crs, ch.shape
    jz_fl = rasterio.open(P3 / "jz1_flood.tif").read(1) > 0
    jz_sar = rasterio.open(PROC / "sar_jz1_0706_core10m.tif").read(1) > 0
    tw = gpd.read_file(TOWNS).to_crs(crs)
    in_towns = rasterize(tw.geometry, out_shape=shape, transform=tr).astype(bool)
    lt_valid = np.isin(c6, [1, 2, 3, 4, 5])
    cov = build_ref_cov(shape, tr, crs)
    anyref = np.zeros(shape, bool)
    for m in cov.values():
        anyref |= m
    frame = (~lt_valid) & jz_sar & in_towns & anyref
    j1 = frame & jz_fl
    near = ndi.binary_dilation(j1, iterations=30)
    j2a = frame & (~jz_fl) & near
    j2b = frame & (~jz_fl) & (~near)
    masks = {1: j1, 21: j2a, 22: j2b}
    rng = np.random.default_rng(seed)
    rows = []
    for h, n in ALLOC.items():
        pool = np.flatnonzero(masks[h])
        pick = rng.choice(pool, min(n, len(pool)), replace=False)
        for k in pick:
            r, c = divmod(int(k), shape[1])
            x, y = tr * (c + 0.5, r + 0.5)
            avail = [nm for nm, m in cov.items() if m[r, c]]
            rows.append(dict(stratum=h, stratum_name=STRATA[h], row=r, col=c, x=x, y=y,
                             available_refs="; ".join(avail), stratum_pixels=len(pool), label=np.nan, note=""))
    df = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    df.insert(0, "id", np.arange(1, len(df) + 1))
    df["stratum_n"] = df.groupby("stratum").stratum.transform("size")
    df["weight_km2"] = df.stratum_pixels / df.stratum_n * KM2
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "chips").mkdir(exist_ok=True)
    df.to_csv(OUT / "points.csv", index=False, encoding="utf-8-sig")
    blank = pd.DataFrame({"id": df["id"], "chip": [f"chips/pt_{i:03d}.png" for i in df["id"]],
                          "available_refs": df["available_refs"], "label": "", "note": ""})
    blank.to_csv(OUT / "blank_jz1.csv", index=False, encoding="utf-8-sig")
    render_all(df, crs)


def render_all(df, crs):
    pre = [str(S2 / f"s2_pre_{b}_core10m.tif") for b in ("B04", "B03", "B02")]
    post = [str(S2 / f"s2_post_{b}_core10m.tif") for b in ("B04", "B03", "B02")]
    jz_path = str(PROC / "sar_jz1_0706_core10m.tif")
    ref_files = {k: glob.glob(str(NODA / p), recursive=True) for k, p in REFS.items()}

    def rgb(fs, x, y):
        arr = np.stack([chip(f, x, y, crs, res=10) for f in fs], -1)
        out = np.zeros_like(arr)
        for ch in range(3):
            v = arr[..., ch]
            pos = v[v > 0]
            if pos.size:
                lo, hi = np.percentile(pos, [2, 98])
                out[..., ch] = np.clip((v - lo) / max(hi - lo, 1.0), 0, 1)
        return out

    for _, p in df.iterrows():
        fig, ax = plt.subplots(1, 6, figsize=(18, 3.3))
        imgs = [
            (rgb(pre, p.x, p.y), "1. Pre S2 (Mar-Apr)", None),
            (chip(jz_path, p.x, p.y, crs, res=10), "2. Jilin-1 SAR (07-06 19:45)", "sar"),
            (best_ref_chip(ref_files["BC5 07-06 22:38"], p.x, p.y, crs), "3. BC5 3m (07-06 22:38)", "sar"),
            (best_ref_chip(ref_files["HTSC 07-07 11:38"], p.x, p.y, crs, res=1.5), "4. HTSC 1.5m (07-07 11:38)", "sar"),
            (best_ref_chip(ref_files["BC6 07-07 12:01"], p.x, p.y, crs), "5. BC6 3m (07-07 12:01)", "sar"),
            (rgb(post, p.x, p.y), "6. Post S2 (07-12/13)", None),
        ]
        for j, (im, title, mode) in enumerate(imgs):
            a = ax[j]
            if im is None:
                a.set_facecolor("#222222")
                a.text(0.5, 0.5, "No coverage", color="#aaaaaa", ha="center", va="center", transform=a.transAxes, fontsize=10)
            elif mode is None:
                a.imshow(im)
                h, w = im.shape[:2]
                a.plot([w / 2], [h / 2], "r+", ms=14, mew=2)
            else:
                v = im[im > 0]
                hi = float(np.percentile(v, 98)) if v.size else 1.0
                a.imshow(im, cmap="gray", vmin=0, vmax=max(hi, 1e-3))
                h, w = im.shape[:2]
                a.plot([w / 2], [h / 2], "r+", ms=14, mew=2)
            a.set_xticks([]); a.set_yticks([])
            a.set_title(f"#{int(p.id):02d}  {title}" if j == 0 else title, fontsize=9.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(OUT / "chips" / f"pt_{int(p.id):03d}.png", dpi=110)
        plt.close(fig)


def estimate(label_csv: str):
    pts = pd.read_csv(OUT / "points.csv")
    lab = pd.read_csv(label_csv)
    pts["label"] = pts["id"].map(lab.set_index("id")["label"])
    rows, tot, var = [], 0.0, 0.0
    for h, g in pts.groupby("stratum"):
        ok = g[g["label"].isin([0, 1])]
        Nh = g["stratum_pixels"].iloc[0] * KM2
        nh = len(ok)
        p = ok["label"].mean() if nh > 0 else np.nan
        est = Nh * p if nh > 0 else 0.0
        v = Nh ** 2 * p * (1 - p) / max(nh - 1, 1) if nh > 1 else 0.0
        tot += est
        var += v
        up = Nh * (1 - 0.05 ** (1 / nh)) if (nh > 0 and p == 0) else np.nan
        rows.append(dict(stratum=STRATA[h], stratum_km2=Nh, n_valid=nh, new_fraction=p, estimate_km2=est, zero_hit_upper_km2=up))
    t = pd.DataFrame(rows)
    se = np.sqrt(var)
    mapped_j1 = t.loc[t["stratum"] == STRATA[1], "stratum_km2"].iloc[0]
    tp_j1 = t.loc[t["stratum"] == STRATA[1], "estimate_km2"].iloc[0]
    ua = tp_j1 / mapped_j1 if mapped_j1 > 0 else np.nan
    pa = tp_j1 / tot if tot > 0 else np.nan
    f_jz1 = tot / mapped_j1 if mapped_j1 > 0 else np.nan
    print(t.round(3).to_string(index=False))
    print(f"Jilin-1 frame new flood: {tot:.2f} km2, 95% CI [{tot - 1.96 * se:.2f}, {tot + 1.96 * se:.2f}] km2")
    print(f"UA = {ua:.1%}, PA = {pa:.1%}, f_JZ1 = {f_jz1:.3f}")
    t.to_csv(OUT / "estimate_jz1.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "estimate"])
    ap.add_argument("csv", nargs="?")
    args = ap.parse_args()
    if args.cmd == "sample":
        sample()
    else:
        assert args.csv
        estimate(args.csv)
