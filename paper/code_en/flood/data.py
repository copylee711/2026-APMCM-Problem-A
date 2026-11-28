"""Attachment 1 data loading, caching, and spatial partitioning.

Attachment 1: 1000 tiles of 256x256 pixels, IDs 1001-2000:
  before_s2_*.TIF     Pre-disaster Sentinel-2, 4-band uint8 (B, G, R, NIR, verified)
  after_gf3_hh_*.TIF  Post-disaster GF-3 HH, uint8
  label_*.tif         Newly inundated area label (0/1)
Two non-overlapping regions: Poyang Lake (1001-1466) and Dongting Lake (1467-2000).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Geod

ROOT = Path(__file__).resolve().parents[1]
ATT1 = ROOT / "materials" / "2026 APMCM Problem A" / "Attachment 1 Model Training Dataset"
CACHE = ROOT / "data" / "cache" / "att1.npz"
IDS = np.arange(1001, 2001)
_GEOD = Geod(ellps="WGS84")


@dataclass
class Att1:
    ids: np.ndarray        # (N,)
    opt: np.ndarray        # (N, 4, H, W) uint8
    sar: np.ndarray        # (N, H, W) uint8
    label: np.ndarray      # (N, H, W) uint8
    valid: np.ndarray      # (N, H, W) bool, valid in both optical and SAR
    lon: np.ndarray        # (N,) top-left tile longitude
    lat: np.ndarray        # (N,) top-left tile latitude
    pix_area: np.ndarray   # (N,) pixel area in m2 (exact WGS84 ellipsoid)
    region: np.ndarray     # (N,) 0=Poyang, 1=Dongting

    def __len__(self):
        return len(self.ids)


def _tile_pixel_area(transform, w, h) -> float:
    x0, y0 = transform.c, transform.f
    x1, y1 = x0 + transform.a * w, y0 + transform.e * h
    area, _ = _GEOD.polygon_area_perimeter([x0, x1, x1, x0], [y0, y0, y1, y1])
    return abs(area) / (w * h)


def build_cache() -> None:
    opt, sar, lab, lon, lat, pa = [], [], [], [], [], []
    for i in IDS:
        with rasterio.open(ATT1 / "pre-disaster optical images" / f"before_s2_{i}.TIF") as d:
            opt.append(d.read())
            lon.append(d.transform.c)
            lat.append(d.transform.f)
            pa.append(_tile_pixel_area(d.transform, d.width, d.height))
        with rasterio.open(ATT1 / "post-disaster SAR images" / f"after_gf3_hh_{i}.TIF") as d:
            sar.append(d.read(1))
        with rasterio.open(ATT1 / "label information" / f"label_{i}.tif") as d:
            lab.append(d.read(1))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, ids=IDS, opt=np.stack(opt), sar=np.stack(sar), label=np.stack(lab),
                        lon=np.array(lon), lat=np.array(lat), pix_area=np.array(pa))


def load() -> Att1:
    if not CACHE.exists():
        build_cache()
    z = np.load(CACHE)
    opt, sar = z["opt"], z["sar"]
    # Optical black border (all 4 bands == 0) and SAR == 0 are treated as invalid
    valid = (opt.max(axis=1) > 0) & (sar > 0)
    ids = z["ids"]
    return Att1(ids=ids, opt=opt, sar=sar, label=z["label"], valid=valid, lon=z["lon"], lat=z["lat"],
                pix_area=z["pix_area"], region=(ids >= 1467).astype(int))


REGION_NAMES = {0: "Poyang", 1: "Dongting"}


def spatial_blocks(d: Att1, size_deg: float = 0.25) -> np.ndarray:
    """Group tiles into lon/lat grid blocks for intra-region spatial CV without neighbor leakage."""
    bx = np.floor(d.lon / size_deg).astype(int)
    by = np.floor(d.lat / size_deg).astype(int)
    _, block = np.unique(np.stack([d.region, bx, by], 1), axis=0, return_inverse=True)
    return block.ravel()


def kfold_blocks(d: Att1, k: int = 5, seed: int = 0, size_deg: float = 0.25):
    """Spatial-block k-fold split: distribute each region's blocks evenly across k folds; returns fold IDs (N,)."""
    rng = np.random.default_rng(seed)
    block = spatial_blocks(d, size_deg)
    fold = np.empty(len(d), int)
    for r in (0, 1):
        ub = np.unique(block[d.region == r])
        rng.shuffle(ub)
        # Greedily balance tile counts across folds
        sizes = np.zeros(k)
        for b in sorted(ub, key=lambda b: -(block == b).sum()):
            f = int(np.argmin(sizes))
            fold[block == b] = f
            sizes[f] += (block == b).sum()
    return fold


def lee_filter(sar: np.ndarray, valid: np.ndarray, size: int = 5) -> np.ndarray:
    """Per-tile Lee speckle filter using valid pixels only.
    x_hat = m + k * (x - m), k = max(0, 1 - Cu^2 * m^2 / v), where Cu^2 is the 10th percentile
    of local squared CV within each tile (homogeneous speckle proxy). uint8 -> uint8."""
    from scipy.ndimage import uniform_filter
    out = np.empty_like(sar)
    for i in range(len(sar)):
        x = sar[i].astype(np.float32)
        w = valid[i].astype(np.float32)
        n = uniform_filter(w, size) + 1e-6
        m = uniform_filter(x * w, size) / n
        v = np.maximum(uniform_filter(x * x * w, size) / n - m * m, 0)
        cv2 = v / np.maximum(m * m, 1e-6)
        cu2 = np.percentile(cv2[valid[i]], 10) if valid[i].any() else 0
        k = np.clip(1 - cu2 * m * m / np.maximum(v, 1e-6), 0, 1)
        out[i] = np.clip(np.rint(m + k * (x - m)), 0, 255).astype(np.uint8) * valid[i]
    return out


def concat(a: Att1, b: Att1) -> Att1:
    """Concatenate two datasets (Attachment 1 + external) with non-overlapping region IDs."""
    return Att1(**{k: np.concatenate([getattr(a, k), getattr(b, k)]) for k in Att1.__dataclass_fields__})


def sar_scene_ref(d: Att1) -> np.ndarray:
    """75th percentile of valid SAR pixels per scene (= region) for each tile."""
    ref = np.zeros(len(d), np.float32)
    for r in np.unique(d.region):
        m = np.flatnonzero(d.region == r)
        ref[m] = np.percentile(np.concatenate([d.sar[i][d.valid[i]][::7] for i in m]), 75)
    return ref


def sar_normalized(d: Att1, mode: str = "scene") -> np.ndarray:
    """Normalize SAR to relative values in [0, 3].

    scene: divide by scene (= region) 75th percentile of valid pixels; preserves intra-scene contrast
    tile : divide by per-tile 75th percentile (ablation; distorts heavily flooded tiles)
    raw  : divide by 255
    """
    s = d.sar.astype(np.float32)
    if mode == "raw":
        return s / 255.0
    if mode == "tile":
        ref = np.array([np.percentile(a[v], 75) if v.any() else 1 for a, v in zip(d.sar, d.valid)], np.float32)
    elif mode == "scene":
        ref = np.zeros(len(d), np.float32)
        for r in np.unique(d.region):
            m = d.region == r
            ref[m] = np.percentile(d.sar[m][d.valid[m]][::7], 75)
    else:
        raise ValueError(mode)
    return np.clip(s / np.maximum(ref, 1)[:, None, None], 0, 3)


def indices(opt: np.ndarray) -> dict[str, np.ndarray]:
    """Spectral indices from stretched uint8 optical bands (relative use only). opt: (..., 4, H, W)."""
    b, g, r, n = (opt[..., k, :, :].astype(np.float32) for k in range(4))
    eps = 1e-6
    return {
        "ndwi": (g - n) / (g + n + eps),
        "ndvi": (n - r) / (n + r + eps),
        "bright": (b + g + r) / 3.0,
    }
