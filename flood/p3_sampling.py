"""第3问：分层概率抽样 + 判读切片，用于校正 LT-1B 07-06 的新增淹没面积并给出区间。

抽样总体：LT-1B 05-11/07-06 共同有效域 ∩ 至少一景高分参照有覆盖（神启02 BC5 07-06 22:38、东坡15 HTSC 07-07 11:38，
均为北京时间；两者都是 SAR，水面呈暗色平滑）。分 4 层：
  S1 变化检测 G ∩ 单景模型；S2 仅变化检测 G；S3 仅单景模型（07-06 概率 > 0.5）；S4 两者都未判（背景）。
每层等量简单随机抽样，权重 = 层像元数 / 层样本数。判读问题："该点在 07-06 傍晚是否为洪水新增的水面
（灾前 3–5 月非水体，参照影像上为水）"：1 是、0 否、-1 无法判读。
切片：灾前 S2 RGB、LT-1B 05-11、LT-1B 07-06、参照 SAR（2 m 重采样）、S2 07-12/13 RGB，600 m × 600 m。

运行：
  uv run python -m flood.p3_sampling sample [--n 20]   → outputs/p3/samples/points.csv、sheet_*.png
  uv run python -m flood.p3_sampling extra             → 背景层细分为边缘带（距候选 300 m 内或模型概率 0.2–0.5）
                                                          与远离带，补抽 20 + 10 点（追加到 points.csv）
  uv run python -m flood.p3_sampling round2            → 第二轮追加 200 点（S1–S3 各约 17、S4a 100、S4b 50），
                                                          判读图 sheet_15 起，空白表 blank_round2.csv
  uv run python -m flood.p3_sampling estimate          → 读取 points.csv 的"判读"列，输出分层估计
     背景层按子层估计：原 20 个背景样本是背景层的等概率样本，落入各子层的部分仍是该子层的等概率样本，
     与补抽样本合并后按子层估计。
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
STRATA = {1: "S1 一致", 2: "S2 仅变化检测", 3: "S3 仅模型", 4: "S4 背景"}
KM2 = 100 / 1e6


def ref_coverage(shape, tr, crs):
    """各参照影像在网格上的覆盖掩膜（缓存）。"""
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
            rows.append(dict(层=h, 层名=name, 行=r, 列=c, x=x, y=y, 参照=ref, 层像元数=len(pool), 判读=np.nan, 备注=""))
    df = pd.DataFrame(rows)
    df["层样本数"] = df.groupby("层").层.transform("size")
    df["权重km2"] = df.层像元数 / df.层样本数 * KM2
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)     # 打乱，判读时不知道层别
    df.insert(0, "编号", np.arange(1, len(df) + 1))
    SMP.mkdir(parents=True, exist_ok=True)
    df.to_csv(SMP / "points.csv", index=False, encoding="utf-8-sig")
    render(df, crs)
    print(df.groupby("层名").agg(样本=("编号", "size"), 层面积km2=("层像元数", lambda v: v.iloc[0] * KM2)).round(1))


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
            for f in refsrc[p.参照]:
                c = chip(f, p.x, p.y, crs)
                if (c > 0).mean() > 0.5:
                    rc = c
                    break
            if rc is None:
                rc = np.zeros((300, 300))
            v = rc[rc > 0]
            panels.append((rc, p.参照, (0, np.percentile(v, 98) if v.size else 1)))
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
                a.set_title(f"#{p.编号} {pn[1]}" if j == 0 else pn[1], fontsize=9)
        plt.tight_layout()
        plt.savefig(SMP / f"sheet_{s // per + start:02d}.png", dpi=60)
        plt.close(fig)


def background_split(st):
    """背景层（4）细分：41 边缘带、42 远离带。"""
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
    df["子层"] = [int(sub[r, c]) if h == 4 else h for h, r, c in zip(df.层, df.行, df.列)]
    rng = np.random.default_rng(seed)
    rows = []
    for h, n in ((41, n_edge), (42, n_far)):
        pool = np.flatnonzero(sub == h)
        for k in rng.choice(pool, n, replace=False):
            r, c = divmod(int(k), st.shape[1])
            x, y = tr * (c + 0.5, r + 0.5)
            ref = next(nm for nm, m in cov.items() if m[r, c])
            rows.append(dict(层=4, 层名=STRATA[4], 子层=h, 行=r, 列=c, x=x, y=y, 参照=ref, 判读=np.nan, 备注="补抽"))
    add = pd.DataFrame(rows).sample(frac=1, random_state=seed)
    add.insert(0, "编号", np.arange(df.编号.max() + 1, df.编号.max() + 1 + len(add)))
    df["子层像元数"] = df.子层.map(lambda h: int((sub == h).sum()) if h in (41, 42) else np.nan)
    add["子层像元数"] = add.子层.map(lambda h: int((sub == h).sum()))
    out = pd.concat([df, add], ignore_index=True)
    out.to_csv(SMP / "points.csv", index=False, encoding="utf-8-sig")
    render(add.reset_index(drop=True), crs, start=len(df) // 8 + 1)
    print("边缘带", round((sub == 41).sum() * KM2, 1), "km²；远离带", round((sub == 42).sum() * KM2, 1), "km²")


ROUND2 = {1: 17, 2: 17, 3: 16, 41: 100, 42: 50}     # 第二轮追加：背景层压低零命中上限，候选层缩小区间


def round2(seed=2):
    """第二轮追加抽样：在各（子）层中去掉已抽像元后再做等概率抽样，与第一轮合并仍是层内简单随机样本。
    新编号从 8 的倍数 + 1 开始，保证每张判读图 8 行、图号与 blank() 的编号规则一致。
    输出：追加到 points.csv（轮次=2）、sheet_15 起的判读图、blank_round2.csv（只含新点的空白判读表）。"""
    st, tr, crs = strata_map()
    cov = ref_coverage(st.shape, tr, crs)
    anyref = np.zeros(st.shape, bool)
    for m in cov.values():
        anyref |= m
    sub = background_split(st) * anyref
    df = pd.read_csv(SMP / "points.csv")
    if "轮次" not in df:
        df["轮次"] = 1
    if "子层" not in df:
        df["子层"] = df.层
    used = set(df.行.astype(int) * st.shape[1] + df.列.astype(int))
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
            rows.append(dict(层=lay, 层名=STRATA[lay], 子层=h, 行=r, 列=c, x=x, y=y, 参照=ref,
                             层像元数=int(((st == lay) & anyref).sum()),
                             子层像元数=len(pool_all) if h in (41, 42) else np.nan,
                             判读=np.nan, 备注="第二轮", 轮次=2))
    add = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    start = int(np.ceil(df.编号.max() / 8) * 8) + 1
    add.insert(0, "编号", np.arange(start, start + len(add)))
    out = pd.concat([df, add], ignore_index=True)
    out["层样本数"] = out.groupby("层").层.transform("size")
    out["权重km2"] = out.层像元数 / out.层样本数 * KM2
    out.to_csv(SMP / "points.csv", index=False, encoding="utf-8-sig")
    bl = pd.DataFrame({"编号": add.编号, "切片": [f"sheet_{(i - 1) // 8 + 1:02d}.png 第{(i - 1) % 8 + 1}行" for i in add.编号],
                       "参照影像": add.参照, "判读": "", "信心": "", "备注": ""})
    bl.to_csv(SMP / "blank_round2.csv", index=False, encoding="utf-8-sig")
    print("追加", len(add), "点，编号", start, "–", start + len(add) - 1, "；各层：", add.groupby("子层").size().to_dict())
    render(add, crs, start=(start - 1) // 8 + 1)


def estimate():
    df = pd.read_csv(SMP / "points.csv")
    if "子层" not in df:
        df["子层"] = df.层
    names = dict(STRATA) | {41: "S4a 背景·边缘带", 42: "S4b 背景·远离带"}
    rows = []
    tot, var = 0.0, 0.0
    for h, g in df.groupby("子层"):
        okg = g[g.判读.isin([0, 1])]
        Nh = (g.子层像元数.iloc[0] if h in (41, 42) else g.层像元数.iloc[0]) * KM2
        nh = len(okg)
        p = okg.判读.mean()
        tot += Nh * p
        var += Nh ** 2 * p * (1 - p) / max(nh - 1, 1)
        up = 1 - 0.05 ** (1 / nh) if p == 0 else np.nan        # 0 次命中时的单侧 95% 上限（精确二项）
        rows.append(dict(层=names[h], 层面积km2=Nh, 有效样本=nh, 无法判读=int((g.判读 == -1).sum()),
                         新增比例=p, 估计新增km2=Nh * p, 零命中上限km2=Nh * up if p == 0 else np.nan))
    t = pd.DataFrame(rows)
    se = np.sqrt(var)
    print(t.round(3).to_string(index=False))
    print(f"抽样总体内新增淹没估计 {tot:.1f} km²，95% 区间 [{tot - 1.96 * se:.1f}, {tot + 1.96 * se:.1f}]"
          f"（零命中子层另报单侧上限，合计最多再加 {np.nansum(t.零命中上限km2):.1f} km²）")
    t.to_csv(SMP / "estimate.csv", index=False, encoding="utf-8-sig")


def blank():
    """导出盲判用空白复核表（不含层别、Claude 初判和备注），每位复核人复制一份改名为 review_<名字>.csv 填写。"""
    df = pd.read_csv(SMP / "points.csv")
    out = pd.DataFrame({"编号": df.编号, "切片": [f"sheet_{(i - 1) // 8 + 1:02d}.png 第{(i - 1) % 8 + 1}行" for i in df.编号],
                        "参照影像": df.参照, "判读": "", "信心": "", "备注": ""})
    out.to_csv(SMP / "review_blank.csv", index=False, encoding="utf-8-sig")
    print("已写出", SMP / "review_blank.csv", len(out), "行")


def _kappa(a, b):
    m = a.isin([0, 1]) & b.isin([0, 1])
    a, b = a[m].astype(int), b[m].astype(int)
    if len(a) == 0:
        return np.nan, 0
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else 1.0, len(a)


def merge(apply=False):
    """合并 review_*.csv：一致性统计、分歧清单；--apply 时把最终判读写回 points.csv 并重新估计。
    最终判读 = review_merged.csv 中人工填写的"最终"列；未填时取复核人一致的结论；仍有分歧则拒绝 apply。"""
    df = pd.read_csv(SMP / "points.csv")
    if "Claude初判" not in df:
        df["Claude初判"] = df.判读
    files = sorted(f for f in glob.glob(str(SMP / "review_*.csv")) if not f.endswith(("_blank.csv", "_merged.csv")))
    if not files:
        raise SystemExit("没有找到 outputs/p3/samples/review_<名字>.csv")
    m = df[["编号", "层名", "Claude初判"]].copy()
    names = []
    for f in files:
        nm = f.split("review_")[-1][:-4]
        r = pd.read_csv(f, encoding="utf-8-sig")[["编号", "判读", "信心", "备注"]]
        r["判读"] = pd.to_numeric(r["判读"], errors="coerce")
        bad = r[~r.判读.isin([0, 1, -1])]
        if len(bad):
            print(f"[{nm}] 有 {len(bad)} 行未填或不是 1/0/-1：编号 {bad.编号.tolist()[:20]}")
        m = m.merge(r.rename(columns={"判读": nm, "信心": f"{nm}_信心", "备注": f"{nm}_备注"}), on="编号", how="left")
        names.append(nm)
    L = m[names]
    m["一致"] = L.nunique(axis=1, dropna=True).eq(1) & L.notna().all(axis=1)
    old = SMP / "review_merged.csv"
    if old.exists():
        o = pd.read_csv(old, encoding="utf-8-sig")
        if "最终" in o:
            m = m.merge(o[["编号", "最终"]], on="编号", how="left")
    if "最终" not in m:
        m["最终"] = np.nan
    m["最终"] = pd.to_numeric(m["最终"], errors="coerce")
    m["采用"] = m["最终"].where(m["最终"].isin([0, 1, -1]), L.iloc[:, 0].where(m["一致"]))
    m.to_csv(old, index=False, encoding="utf-8-sig")

    print(f"复核人：{names}；全部一致 {int(m.一致.sum())}/{len(m)} 点")
    for i, a in enumerate(names):
        k, n = _kappa(m[a], m["Claude初判"])
        print(f"  {a} vs Claude 初判：Cohen κ = {k:.2f}（n={n}），改判 {int((m[a] != m['Claude初判']).sum())} 点")
        for b in names[i + 1:]:
            k, n = _kappa(m[a], m[b])
            print(f"  {a} vs {b}：Cohen κ = {k:.2f}（n={n}）")
    for lay, g in m.groupby("层名"):
        print(f"  {lay}：一致率 {g.一致.mean():.2f}")
    todo = m[m["采用"].isna()]
    if len(todo):
        print(f"\n待讨论 {len(todo)} 点（在 review_merged.csv 的'最终'列填 1/0/-1 后重跑）：")
        print(todo[["编号"] + names].to_string(index=False))
    if apply:
        if len(todo):
            raise SystemExit("仍有未定的点，未写回。")
        df["判读"] = df.编号.map(m.set_index("编号")["采用"])
        df["判读人"] = f"团队 {len(names)} 人独立判读，分歧按 adjudication.csv 裁定"
        df.to_csv(SMP / "points.csv", index=False, encoding="utf-8-sig")
        print("\n已写回 points.csv（原初判保留在 'Claude初判' 列）。重新估计：")
        estimate()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["sample", "extra", "round2", "estimate", "blank", "merge"])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    {"sample": lambda: sample(a.n), "extra": extra, "round2": round2, "estimate": estimate, "blank": blank,
     "merge": lambda: merge(a.apply)}[a.step]()
