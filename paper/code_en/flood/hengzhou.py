"""Problem 3: Hengzhou core-area image preprocessing and model inference.

Grid: pre-event Sentinel-2 mosaic 10 m core grid (EPSG:32649, 6165x6232, 108.95-109.55E, 22.55-23.10N).

Preprocessing (aligned to 8-bit Sen2GF3Floods training representation):
  - SAR: training 8-bit GF-3 values match the quantile shape of L2 amplitude DN (clipped at 255),
    and model input divides by scene p75; linearly scale to typical training p75 (~103, Wuzhou/Guilin/
    Hefei/Zhengzhou 98-107) and clip to 255. Resample 5 m -> 10 m by averaging.
  - Optical: per-band quantile matching of pre-event S2 L2A B02/B03/B04/B08 to the two Guangxi
    training events (Wuzhou, Guilin). SCL cloud/shadow/nodata pixels are marked invalid.
Inference: 256x256 sliding window (stride 192, center-distance weighted overlap averaging),
3 deployed models (scripts/run_p3_deploy.sh) x 3-flip TTA.

Usage:
  uv run python -m flood.hengzhou prep  [--sar gf3c_0708]
  uv run python -m flood.hengzhou infer [--sar gf3c_0708]
Outputs: data/proc/hengzhou/ (input stack), outputs/p3/prob_<sar>.tif (new flood probability x254,
255=invalid), and valid_<sar>.tif (valid mask); training label = post-event water minus pre-event water.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject

from .data import ROOT

S2 = ROOT / "data" / "raw" / "hengzhou" / "s2_l2a"
NODA = ROOT / "data" / "raw" / "noda"
PROC = ROOT / "data" / "proc" / "hengzhou"
OUT = ROOT / "outputs" / "p3"
SAR_P75_TRAIN = 103.0
# Available SAR products (HH polarization, matching training)
SAR_PRODUCTS = {
    "gf3c_0708": "20260708_GF3C/*/*_HH_*.tiff",
    "gf3b_0707": "20260707_GF3B/*/*_HH_*.tiff",
    "gf3b_0603": "20260603_GF3B/*/*_HH_*.tiff",
    "lt1b_0706": "20260706_LT1B/*/*.tif*",
    "lt1b_0511": "20260511_LT1B/*/*.tif*",
    "jz1_0706": "20260706_JZ1/*/*_SGC_HH_*.tiff",      # Jilin-1 SAR, 07-06 ~19:45 CST (metadata 11:45, inferred UTC)
}


def grid():
    with rasterio.open(S2 / "s2_pre_B02_core10m.tif") as d:
        return d.profile.copy(), d.transform, d.crs, d.shape


def train_opt_quantiles(qs: np.ndarray) -> np.ndarray:
    """Per-band quantiles on valid pixels of Guangxi training events (Wuzhou, Guilin), shape (4, len(qs))."""
    import pandas as pd
    mm = ROOT / "data" / "cache" / "s2gf3"
    meta = pd.read_csv(mm / "meta.csv")
    opt = np.load(mm / "opt.npy", mmap_mode="r")
    idx = np.where(meta.event_name.isin(["Wuzhou", "Guilin"]))[0]
    o = np.asarray(opt[idx]).transpose(1, 0, 2, 3).reshape(4, -1)
    o = o[:, o.max(0) > 0]
    return np.percentile(o, qs, axis=1).T


def prep_opt():
    prof, tr, crs, shape = grid()
    bands = [rasterio.open(S2 / f"s2_pre_{b}_core10m.tif").read(1) for b in ("B02", "B03", "B04", "B08")]
    scl = rasterio.open(S2 / "s2_pre_SCL_core10m.tif").read(1)
    valid = (scl > 0) & ~np.isin(scl, [1, 3, 8, 9, 10]) & (bands[0] > 0)
    qs = np.linspace(0.1, 99.9, 200)
    ref = train_opt_quantiles(qs)
    out = np.zeros((4,) + shape, np.uint8)
    for k, b in enumerate(bands):
        src = np.percentile(b[valid], qs)
        out[k][valid] = np.clip(np.round(np.interp(b[valid], src, ref[k])), 1, 255).astype(np.uint8)
    PROC.mkdir(parents=True, exist_ok=True)
    p = prof | dict(count=4, dtype="uint8", nodata=0, compress="deflate")
    with rasterio.open(PROC / "opt_pre_core10m.tif", "w", **p) as o:
        o.write(out)
    print("Optical valid ratio", valid.mean().round(3), "band medians", [int(np.median(out[k][valid])) for k in range(4)])


def prep_sar(tag: str):
    prof, tr, crs, shape = grid()
    files = sorted(glob.glob(str(NODA / SAR_PRODUCTS[tag])))
    files = [f for f in files if not f.endswith((".jpg", ".xml"))]
    acc = np.zeros(shape, np.float64)
    cnt = np.zeros(shape, np.float64)
    for f in files:                       # Multi-swath: average overlaps
        with rasterio.open(f) as d:
            dst = np.zeros(shape, np.float32)
            reproject(rasterio.band(d, 1), dst, src_nodata=0, dst_transform=tr, dst_crs=crs, dst_nodata=0,
                      resampling=Resampling.average)
        m = dst > 0
        acc[m] += dst[m]
        cnt[m] += 1
    dn = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0)
    v = dn > 0
    p75 = np.percentile(dn[v], 75)
    s8 = np.where(v, np.clip(np.round(dn * SAR_P75_TRAIN / p75), 1, 255), 0).astype(np.uint8)
    p = prof | dict(count=1, dtype="uint8", nodata=0, compress="deflate")
    with rasterio.open(PROC / f"sar_{tag}_core10m.tif", "w", **p) as o:
        o.write(s8, 1)
    print(tag, len(files), "files; valid ratio", v.mean().round(3), "DN p75", round(p75, 1),
          "8-bit quantiles (5/25/50/75/95)", np.percentile(s8[v], [5, 25, 50, 75, 95]).round(0))


def load_models(dev):
    import segmentation_models_pytorch as smp
    import torch
    ms = []
    for f in sorted((OUT / "models").glob("D_extall_tex_s*/model.pt")):
        m = smp.Unet("resnet34", encoder_weights=None, in_channels=10, classes=1).to(dev)
        m.load_state_dict(torch.load(f, map_location=dev))
        m.eval()
        ms.append(m)
    print("Deployed", len(ms), "models")
    return ms


def build_input(opt: np.ndarray, sar: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Same 7 channels as train_unet.make_inputs_lowmem (SAR normalized by scene p75)."""
    valid = (opt.max(0) > 0) & (sar > 0)
    ref = np.percentile(sar[valid][::7], 75)
    o = opt.astype(np.float32)
    b, g, r, n = o
    eps = 1e-6
    x = np.stack([b / 255, g / 255, r / 255, n / 255, np.clip(sar / max(ref, 1), 0, 3),
                  (g - n) / (g + n + eps), (n - r) / (n + r + eps)]).astype(np.float16)
    x[:, ~valid] = 0
    return x, valid


def infer(tag: str, win=256, stride=192, bs=16):
    import torch
    from . import train_unet as tu
    tu.TEX_MASK = False
    dev = torch.device("cuda")
    models = load_models(dev)
    prof, tr, crs, shape = grid()
    opt = rasterio.open(PROC / "opt_pre_core10m.tif").read()
    sar = rasterio.open(PROC / f"sar_{tag}_core10m.tif").read(1)
    x, valid = build_input(opt, sar)
    H, W = shape
    ys = list(range(0, H - win, stride)) + [H - win]
    xs = list(range(0, W - win, stride)) + [W - win]
    w1 = np.minimum(np.arange(win) + 1, win - np.arange(win)).astype(np.float32)
    wgt = np.minimum.outer(w1, w1) / (win / 2)
    acc = np.zeros(shape, np.float32)
    den = np.zeros(shape, np.float32)
    pos = [(y, x0) for y in ys for x0 in xs if valid[y:y + win, x0:x0 + win].any()]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(pos), bs):
            pb = pos[i:i + bs]
            xb = torch.from_numpy(np.stack([x[:, y:y + win, x0:x0 + win] for y, x0 in pb])).to(dev).float()
            xb = tu.add_tex(xb, True)
            ps = []
            for m in models:
                for fl in (None, -1, -2):
                    xi = xb if fl is None else xb.flip(fl)
                    pi = torch.sigmoid(m(xi).float())[:, 0]
                    ps.append(pi if fl is None else pi.flip(fl))
            p = torch.stack(ps).mean(0).cpu().numpy()
            for k, (y, x0) in enumerate(pb):
                acc[y:y + win, x0:x0 + win] += p[k] * wgt
                den[y:y + win, x0:x0 + win] += wgt
    prob = np.where(den > 0, acc / np.maximum(den, 1e-6), 0)
    OUT.mkdir(parents=True, exist_ok=True)
    # Probability 0-254 (x254), 255 = invalid (cloud/nodata or no SAR); save valid mask for township coverage
    q = np.where(valid, np.round(prob * 254), 255).astype(np.uint8)
    p = prof | dict(count=1, dtype="uint8", nodata=255, compress="deflate")
    with rasterio.open(OUT / f"prob_{tag}.tif", "w", **p) as o:
        o.write(q, 1)
    with rasterio.open(OUT / f"valid_{tag}.tif", "w", **(prof | dict(count=1, dtype="uint8", nodata=None,
                                                                     compress="deflate"))) as o:
        o.write(valid.astype(np.uint8), 1)
    area = (prob[valid] > 0.5).sum() * 100 / 1e6
    print(f"{tag}: valid {valid.mean():.3f}, new flood area (prob > 0.5) {area:.1f} km2")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prep", "infer"])
    ap.add_argument("--sar", default="gf3c_0708")
    a = ap.parse_args()
    if a.step == "prep":
        if not (PROC / "opt_pre_core10m.tif").exists():
            prep_opt()
        prep_sar(a.sar)
    else:
        infer(a.sar)
