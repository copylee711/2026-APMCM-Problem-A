"""附件1数据加载、缓存与空间划分。

附件1：1000 组 256×256 瓦片，编号 1001–2000
  before_s2_*.TIF     灾前 Sentinel-2，4 波段 uint8（B,G,R,NIR，已实测核对）
  after_gf3_hh_*.TIF  灾后 GF-3 HH，uint8
  label_*.tif         新增淹没标签 0/1
两个不重叠区域：鄱阳湖区（1001–1466）、洞庭湖区（1467–2000）。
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
    opt: np.ndarray        # (N,4,H,W) uint8
    sar: np.ndarray        # (N,H,W) uint8
    label: np.ndarray      # (N,H,W) uint8
    valid: np.ndarray      # (N,H,W) bool  光学/SAR 均有效
    lon: np.ndarray        # (N,) 瓦片左上角经度
    lat: np.ndarray        # (N,) 瓦片左上角纬度
    pix_area: np.ndarray   # (N,) 单像元面积 m²（按 WGS84 椭球精确计算）
    region: np.ndarray     # (N,) 0=鄱阳湖区 1=洞庭湖区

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
    # 光学黑边（4 波段全 0）和 SAR 0 值视为无效
    valid = (opt.max(axis=1) > 0) & (sar > 0)
    ids = z["ids"]
    return Att1(ids=ids, opt=opt, sar=sar, label=z["label"], valid=valid, lon=z["lon"], lat=z["lat"],
                pix_area=z["pix_area"], region=(ids >= 1467).astype(int))


REGION_NAMES = {0: "鄱阳湖区", 1: "洞庭湖区"}


def spatial_blocks(d: Att1, size_deg: float = 0.25) -> np.ndarray:
    """按经纬度方格分块，用于区域内空间交叉验证（避免相邻瓦片泄漏）。"""
    bx = np.floor(d.lon / size_deg).astype(int)
    by = np.floor(d.lat / size_deg).astype(int)
    _, block = np.unique(np.stack([d.region, bx, by], 1), axis=0, return_inverse=True)
    return block.ravel()


def kfold_blocks(d: Att1, k: int = 5, seed: int = 0, size_deg: float = 0.25):
    """空间分块 k 折：每个区域内的块分别均分到 k 折。返回 fold 编号数组 (N,)。"""
    rng = np.random.default_rng(seed)
    block = spatial_blocks(d, size_deg)
    fold = np.empty(len(d), int)
    for r in (0, 1):
        ub = np.unique(block[d.region == r])
        rng.shuffle(ub)
        # 按瓦片数贪心平衡
        sizes = np.zeros(k)
        for b in sorted(ub, key=lambda b: -(block == b).sum()):
            f = int(np.argmin(sizes))
            fold[block == b] = f
            sizes[f] += (block == b).sum()
    return fold


def lee_filter(sar: np.ndarray, valid: np.ndarray, size: int = 5) -> np.ndarray:
    """Lee 斑点滤波（逐瓦片，只用有效像元算局部统计）。
    x̂ = m + k (x − m)，k = max(0, 1 − Cu²·m² / v)，Cu² 取瓦片内局部变异系数平方的 10 分位
    （近似均质区的乘性噪声水平）。输入 uint8，输出 uint8。"""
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
    """合并两个数据集（附件1 + 外部数据），region 编号须不冲突。"""
    return Att1(**{k: np.concatenate([getattr(a, k), getattr(b, k)]) for k in Att1.__dataclass_fields__})


def sar_scene_ref(d: Att1) -> np.ndarray:
    """每个瓦片所在"景"（= region）有效 SAR 像元的 75 分位。"""
    ref = np.zeros(len(d), np.float32)
    for r in np.unique(d.region):
        m = np.flatnonzero(d.region == r)
        ref[m] = np.percentile(np.concatenate([d.sar[i][d.valid[i]][::7] for i in m]), 75)
    return ref


def sar_normalized(d: Att1, mode: str = "scene") -> np.ndarray:
    """SAR 归一化（输出约 0–3 的相对值）。

    scene：按景（这里 = 区域）有效像元的 75 分位归一化——部署时每景一个参考值，保留景内绝对亮度差异
    tile ：按瓦片 75 分位归一化——淹没比例大的瓦片会被错误放大（消融用）
    raw  ：/255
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
    """光谱指数（输入 uint8 拉伸值，只作相对量使用）。opt: (...,4,H,W)。"""
    b, g, r, n = (opt[..., k, :, :].astype(np.float32) for k in range(4))
    eps = 1e-6
    return {
        "ndwi": (g - n) / (g + n + eps),
        "ndvi": (n - r) / (n + r + eps),
        "bright": (b + g + r) / 3.0,
    }
