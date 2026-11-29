"""论文用图（全英文标注，赛规要求图表中不得出现中文）。

运行：uv run python -m flood.paper_figs [名称 ...]   不给名称则全部生成；输出 paper/figs/*.png
依赖已有输出：outputs/p1_unet/noimg_tcv、outputs/p2、outputs/p3、outputs/p4、outputs/p5。
"""
from __future__ import annotations

import sys

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from .data import ROOT

FIG = ROOT / "paper" / "figs"
P1 = ROOT / "outputs" / "p1_unet" / "noimg_tcv"
P2 = ROOT / "outputs" / "p2"
P3 = ROOT / "outputs" / "p3"
P4 = ROOT / "outputs" / "p4"
P5 = ROOT / "outputs" / "p5"
PROC = ROOT / "data" / "proc" / "hengzhou"
TOWNS = ROOT / "data" / "raw" / "admin" / "hengzhou_townships.geojson"

TOWN_EN = {"云表镇": "Yunbiao", "横州镇": "Hengzhou", "校椅镇": "Xiaoyi", "石塘镇": "Shitang", "陶圩镇": "Taoxu",
           "马岭镇": "Maling", "那阳镇": "Nayang", "百合镇": "Baihe", "镇龙乡": "Zhenlong", "莲塘镇": "Liantang",
           "南乡镇": "Nanxiang", "平马镇": "Pingma", "新福镇": "Xinfu", "六景镇": "Liujing", "马山镇": "Mashan",
           "峦城镇": "Luancheng", "平朗镇": "Pinglang"}
OFFICIAL = {"校椅镇", "云表镇", "马岭镇", "陶圩镇", "石塘镇"}
LC_EN = {"亮地表(裸露农田/建成区)": "Bright\nsurface", "裸地/旱地": "Bare /\ndry field",
         "湿地/水田（偏湿）": "Wetland /\npaddy", "农田/稀疏植被": "Cropland /\nsparse veg.",
         "茂密植被": "Dense\nvegetation", "灾前水体": "Pre-flood\nwater"}
GRADE_EN = ["I General", "II Relatively strong", "III Strong", "IV Extremely strong"]
BREAKS = [0.0119, 0.0566, 0.294]
C = dict(blue="#2b6cb0", red="#c53030", orange="#dd6b20", green="#2f855a", gray="#718096", purple="#6b46c1",
         teal="#2c7a7b")

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 220, "savefig.bbox": "tight", "legend.frameon": False})


def frame(ax):
    """地图四边细框。"""
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.6); sp.set_color("#4a5568")


# 第4问地图上标签位置微调（米，UTM 49N）
OFFS = {"马岭镇": (800, 1200), "校椅镇": (-1500, 2500), "平马镇": (-1500, 1500), "莲塘镇": (-1200, -1800),
        "马山镇": (-3600, -2200), "那阳镇": (-2000, 1800), "横州镇": (-1000, 0), "云表镇": (2500, 0),
        "六景镇": (500, 1500), "陶圩镇": (1500, -1500), "百合镇": (-1500, 0)}


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    if name in ("q3_map", "q1_examples"):     # 含影像底图的大图转 256 色调色板，体积约降 2/3，肉眼无差别
        from PIL import Image
        im = Image.open(FIG / f"{name}.png").convert("RGB")
        im.quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(FIG / f"{name}.png", optimize=True)
    print("saved", FIG / f"{name}.png")


def stretch(a, valid=None):
    v = a[valid] if valid is not None else a.ravel()
    lo, hi = np.percentile(v, [2, 98]) if v.size else (0, 1)
    return np.clip((a.astype(float) - lo) / max(hi - lo, 1e-6), 0, 1)


# ---------------------------------------------------------------- 第1问
def q1_examples():
    from .data import load
    d = load()
    z = np.load(P1 / "prob_cv.npz")
    pos = {i: k for k, i in enumerate(d.ids)}
    t = pd.read_csv(P1 / "tiles_cv.csv").set_index("id")
    frac = t.A_true / (d.pix_area[[pos[i] for i in t.index]] * 256 * 256 / 1e6)
    # 选 4 个不同占比的代表瓦片：大片淹没、中等、小斑块、零星
    picks = []
    for lo, hi in ((0.4, 0.8), (0.15, 0.3), (0.04, 0.1), (0.01, 0.03)):
        cand = t[(frac > lo) & (frac < hi)]
        picks.append(int(cand.IoU.sub(cand.IoU.median()).abs().idxmin()))
    fig, ax = plt.subplots(4, 4, figsize=(6.4, 6.7))
    cmap = ListedColormap(["#f7fafc", C["blue"], C["red"], C["orange"]])
    for r, tid in enumerate(picks):
        k = pos[tid]
        kp = int(np.where(z["ids"] == tid)[0][0])
        opt, sar, lab, val = d.opt[k], d.sar[k], d.label[k].astype(bool), d.valid[k]
        pred = z["prob"][kp] > 127   # 概率按 ×254 存储
        rgb = np.dstack([stretch(opt[i], val) for i in (2, 1, 0)])
        err = np.zeros(lab.shape, int)
        err[pred & lab] = 1
        err[pred & ~lab] = 2
        err[~pred & lab] = 3
        for c, (img, kw, ttl) in enumerate(((rgb, {}, "Pre-flood RGB"),
                                            (stretch(sar, val), dict(cmap="gray"), "Post-flood SAR"),
                                            (lab, dict(cmap=ListedColormap(["#f7fafc", C["blue"]])), "Label (new flood)"),
                                            (err, dict(cmap=cmap, vmin=0, vmax=3), "Errors"))):
            a = ax[r, c]
            a.imshow(img, interpolation="nearest", **kw)
            a.set_xticks([]); a.set_yticks([])
            if r == 0:
                a.set_title(ttl)
            if c == 0:
                a.set_ylabel(f"Tile {tid}\nflood frac. {frac[tid]:.1%}\nIoU {t.IoU[tid]:.2f}", fontsize=8.5)
    fig.legend(handles=[Patch(color=C["blue"], label="TP"), Patch(color=C["red"], label="FP"),
                        Patch(color=C["orange"], label="FN")], loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(wspace=0.04, hspace=0.06, bottom=0.05)
    save(fig, "q1_examples")


def q1_errors():
    lc = pd.read_csv(P1 / "error_by_landcover.csv")
    ff = pd.read_csv(P1 / "error_by_flood_fraction.csv")
    ee = pd.read_csv(P1 / "error_edge_vs_interior.csv")
    fig, ax = plt.subplots(1, 3, figsize=(7.6, 3.4), gridspec_kw=dict(width_ratios=[2.1, 1.6, 0.75]))
    x = np.arange(len(lc))
    a = ax[0]
    a.bar(x - 0.2, lc["误报FP_km2"], 0.4, color=C["red"], label="False positive")
    a.bar(x + 0.2, lc["漏报FN_km2"], 0.4, color=C["orange"], label="False negative")
    a.set_xticks(x, [LC_EN.get(s, s).replace("\n", " ") for s in lc["地类"]], fontsize=8, rotation=30, ha="right", rotation_mode="anchor")
    a.set_ylabel("Area (km²)")
    a2 = a.twinx()
    rec = lc["召回率"].where(lc["真值淹没_km2"] > 5)   # 灾前水体按定义几乎无新增，召回无意义
    a2.plot(x, rec, "o-", color=C["blue"], label="Recall")
    a2.set_ylim(0.4, 1.0); a2.set_ylabel("Recall", color=C["blue"]); a2.spines["top"].set_visible(False)
    a.set_ylim(0, 60)
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7.5, handlelength=1.2, columnspacing=0.8)
    a.set_title("(a) Area error by pre-flood land cover", pad=20)
    a = ax[1]
    lab = [s.replace("%", "") for s in ff["真值占比分组"]]
    a.bar(range(len(ff)), ff["IoU均值"], color=C["teal"])
    a.set_xticks(range(len(ff)), [x.replace("-", "–") for x in lab], fontsize=7.5, rotation=30); a.set_xlabel("True flood fraction of tile (%)")
    a.set_ylabel("Mean tile IoU"); a.set_ylim(0, 1)
    for i, v in enumerate(ff["瓦片数"]):
        a.text(i, ff["IoU均值"][i] + 0.02, f"n={v}", ha="center", fontsize=8)
    a.set_title("(b) IoU vs. flood fraction")
    a = ax[2]
    a.bar([0, 1], ee["漏报FN_km2"], color=C["orange"], label="FN")
    a.bar([0, 1], ee["误报FP_km2"], bottom=ee["漏报FN_km2"], color=C["red"], label="FP")
    a.set_xticks([0, 1], ["Edge\n±3 px", "Inte-\nrior"], fontsize=8); a.set_ylabel("Area (km²)")
    a.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2); a.set_title("(c) Boundary band")
    fig.tight_layout()
    save(fig, "q1_errors")


# ---------------------------------------------------------------- 第2问
def q2_ablation():
    d = pd.read_csv(P2 / "ablation_by_dir.csv")
    name = {"B0_base": "B0 baseline", "B1_dem": "B1 +terrain", "B2_tex": "B2 +SAR texture",
            "B3_dem_tex": "B3 terrain+texture", "B4_dem_tex_aug2": "B4 +strong aug.", "B5_dem_tex_aug2_area": "B5 +area loss"}
    d = d[d.config.isin(list(name)) | d.config.str.startswith(("C1", "C23", "C45"))].copy()
    def en(c):
        if c in name:
            return name[c]
        return {"C1": "C1 external events", "C23": "C23 ext.+lake (lake val.)", "C45": "C45 ext.+lake (Hefei val.)"}[c.split("_")[0]]
    d["name"] = d.config.map(en)
    # C45 用 3 种子均值 ± 标准差（docs/第2问结果.md §5.1）
    for lake, f1, sd, ae in (("洞庭湖区", 0.765, 0.016, -0.298), ("鄱阳湖区", 0.844, 0.006, 0.164)):
        m = d.config.str.startswith("C45") & (d["测试区"] == lake)
        d.loc[m, ["F1", "F1_sd", "AreaErr"]] = [f1, sd, ae]
    # B0 同样用 3 种子（scripts/run_baseline_seeds.sh 补种子 1、2）
    for t, lake in (("0", "洞庭湖区"), ("1", "鄱阳湖区")):
        rs = [pd.read_csv(P2 / f"B0_base_t{t}{s}" / "summary.csv").query("split == 'test'").iloc[0]
              for s in ("", "_s1", "_s2")]
        f1 = np.array([r.F1 for r in rs]); ae = np.array([r.RelAreaErr_agg for r in rs])
        m = (d.config == "B0_base") & (d["测试区"] == lake)
        d.loc[m, ["F1", "F1_sd", "AreaErr"]] = [f1.mean(), f1.std(ddof=1), ae.mean()]
    order = list(dict.fromkeys(d["name"]))
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.3))
    for a, col, ttl in ((ax[0], "F1", "(a) Cross-lake F1"), (ax[1], "AreaErr", "(b) Relative area error")):
        y = np.arange(len(order))
        for j, (lake, lab, cc) in enumerate((("洞庭湖区", "Test: Dongting", C["orange"]), ("鄱阳湖区", "Test: Poyang", C["blue"]))):
            s = d[d["测试区"] == lake].set_index("name").reindex(order)
            err = s["F1_sd"].fillna(0) if col == "F1" else None
            a.barh(y + (j - 0.5) * 0.38, s[col] * (100 if col == "AreaErr" else 1), 0.38, color=cc, label=lab,
                   xerr=err, error_kw=dict(lw=0.8))
        a.set_yticks(y, order, fontsize=8); a.invert_yaxis(); a.set_title(ttl)
        if col == "AreaErr":
            a.axvline(0, color="k", lw=0.6); a.set_xlabel("%"); a.set_yticks(y, [""] * len(y))
        else:
            a.set_xlim(0.5, 0.9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    for t in ax[0].get_yticklabels():
        if t.get_text().startswith("C45"):
            t.set_fontweight("bold")
    save(fig, "q2_ablation")


def q2_ppi():
    meth = {"仅用样本外推": "Sample only", "PPI": "PPI", "PPI++": "PPI++", "分层PPI": "Stratified PPI"}
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for a, (k, lake, ttl) in zip(ax, (("C4_ext_tex_t0_valext", "洞庭湖区", "(a) Dongting (direct error −27.7%)"),
                                      ("C5_ext_tex_t1_valext", "鄱阳湖区", "(b) Poyang (direct error +17.7%)"))):
        d = pd.read_csv(P2 / k / "area_correction.csv")
        d = d[(d["区域"] == lake) & (d["预测量"] == "硬面积")]
        for (m, lab), cc in zip(meth.items(), (C["gray"], C["orange"], C["purple"], C["blue"])):
            s = d[(d["方法"] == m) & (d["单元"] == "瓦片")].sort_values("样本量")
            a.plot(s["样本量"], s["相对RMSE"] * 100, "o-", ms=3, color=cc, label=lab)
        o = d[(d["方法"] == "Olofsson分层") & (d["样本量"] == 1000)]
        if len(o):
            a.axhline(o["相对RMSE"].iloc[0] * 100, ls="--", color=C["green"], label="Olofsson, 1000 pixels")
        a.set_xscale("log"); a.set_xlabel("Labelled tiles n"); a.set_title(ttl)
        a.set_xticks([10, 20, 30, 50, 100], ["10", "20", "30", "50", "100"])
    ax[0].set_ylabel("Relative RMSE of area estimate (%)"); ax[0].legend(fontsize=8)
    fig.tight_layout()
    save(fig, "q2_ppi")


def q2_grading():
    from .data import load
    d = load()
    t = pd.read_csv(P1 / "tiles_cv.csv").set_index("id")
    pos = {i: k for k, i in enumerate(d.ids)}
    r = t.A_true / (d.pix_area[[pos[i] for i in t.index]] * 256 * 256 / 1e6)
    lr = np.log10(r[r > 0.001])
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.hist(lr, bins=50, color=C["gray"], alpha=0.8)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.5)
    cols = [C["green"], C["teal"], C["orange"], C["red"]]
    edges = [lr.min(), *np.log10(BREAKS), lr.max()]
    for i in range(4):
        ax.axvspan(edges[i], edges[i + 1], color=cols[i], alpha=0.12)
        xc, ha = ((edges[i] + edges[i + 1]) / 2, "center") if i < 3 else (edges[i + 1] - 0.02, "right")
        ax.text(xc, ax.get_ylim()[1] * 0.92, GRADE_EN[i].replace(" ", "\n"),
                ha=ha, va="top", fontsize=8, color=cols[i], fontweight="bold")
    for b in BREAKS:
        ax.axvline(np.log10(b), color="k", lw=0.8)
        ax.text(np.log10(b) + 0.02, ax.get_ylim()[1] * 0.62, f"r = {b:.2%}", ha="left", fontsize=8)
    ax.set_xlabel("log10(newly inundated fraction r)"); ax.set_ylabel("Tiles")
    save(fig, "q2_grading")


# ---------------------------------------------------------------- 第3问
def _core():
    ref = rasterio.open(PROC / "opt_pre_core10m.tif")
    s = 6
    opt = ref.read(out_shape=(4, ref.height // s, ref.width // s))
    ext = (ref.bounds.left, ref.bounds.right, ref.bounds.bottom, ref.bounds.top)
    tw = gpd.read_file(TOWNS).to_crs(ref.crs)
    return ref, s, opt, ext, tw


def _rd(path, ref, s, band=1):
    with rasterio.open(path) as r:
        return r.read(band, out_shape=(ref.height // s, ref.width // s), resampling=rasterio.enums.Resampling.mode)


def _towns(ax, tw, ext, label=True):
    tw.boundary.plot(ax=ax, color="k", lw=0.5)
    if label:
        for _, r in tw.iterrows():
            p = r.geometry.representative_point()
            if ext[0] < p.x < ext[1] and ext[2] < p.y < ext[3]:
                dx = -2800 if r.town == "马山镇" else 0
                ax.text(p.x + dx, p.y, TOWN_EN.get(r.town, r.town), fontsize=7.5, ha="center",
                        fontweight="bold" if r.town in OFFICIAL else "normal",
                        bbox=dict(fc="white", ec="none", alpha=0.65, pad=0.5))
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    frame(ax)


def q3_map():
    ref, s, opt, ext, tw = _core()
    valid = opt.max(0) > 0
    rgb = np.dstack([stretch(opt[i], valid) for i in (2, 1, 0)]) * 0.55 + 0.45
    c6 = _rd(P3 / "change_lt1b.tif", ref, s)
    jz = _rd(P3 / "jz1_flood.tif", ref, s)
    ov = np.zeros((*c6.shape, 4))
    ov[c6 == 2] = (0.17, 0.42, 0.69, 0.9)     # 持续水体
    ov[c6 == 4] = (0.18, 0.52, 0.35, 0.9)     # 退水
    ov[(jz > 0) & ~np.isin(c6, [1, 2, 3, 4, 5])] = (0.42, 0.27, 0.76, 0.9)  # JZ1 积水（LT-1B 未覆盖）
    ov[c6 == 3] = (0.77, 0.19, 0.19, 1.0)     # 新增 G
    fig, ax = plt.subplots(figsize=(7.0, 7.0))
    ax.imshow(rgb, extent=ext)
    nod = np.zeros((*c6.shape, 4)); nod[(c6 == 0) & (jz == 0)] = (1, 1, 1, 0.35)
    ax.imshow(nod, extent=ext); ax.imshow(ov, extent=ext, interpolation="nearest")
    _towns(ax, tw, ext)
    ax.legend(handles=[Patch(color=C["red"], label="New inundation G (LT-1B change, 07-06 18:41)"),
                       Patch(color=C["purple"], label="Ponding (Jilin-1 SAR, 07-06 ~19:45), outside LT-1B"),
                       Patch(color=C["blue"], label="Persistent water"), Patch(color=C["green"], label="Receded water L"),
                       Patch(color="white", ec="k", lw=0.4, label="Not observed by LT-1B")],
              loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=8, frameon=False)
    km = 10_000
    x0, y0 = ext[0] + 0.72 * (ext[1] - ext[0]), ext[2] + 0.04 * (ext[3] - ext[2])
    ax.plot([x0, x0 + km], [y0, y0], "k-", lw=2); ax.text(x0 + km / 2, y0 + 600, "10 km", ha="center", fontsize=8)
    save(fig, "q3_map")


def q3_bars():
    tr = pd.read_csv(P3 / "transfer_lt1b.csv").set_index("项目")["km2"]
    rs = pd.read_csv(P3 / "reservoir.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw=dict(width_ratios=[1.2, 1]))
    keys = ["灾前水体 B（05-11）", "灾中水体 T（07-06）", "持续水体", "新增 G", "退水 L", "净增加 T−B"]
    labs = ["Pre-\nflood B", "Flood-\ntime T", "Persis-\ntent", "New\nG", "Receded\nL", "Net\nT−B"]
    cols = [C["gray"], C["blue"], C["teal"], C["red"], C["green"], C["orange"]]
    v = [tr[k] for k in keys]
    ax[0].bar(range(6), v, color=cols)
    for i, x in enumerate(v):
        ax[0].text(i, x + 6, f"{x:.1f}", ha="center", fontsize=8)
    ax[0].set_xticks(range(6), labs, fontsize=8); ax[0].set_ylabel("km²")
    ax[0].set_title("(a) LT-1B water transfer, common valid area 2264 km²")
    tl = ["05-11\n(pre)", "06-03\n(pre)", "07-06\n18:41", "07-07\n18:48", "07-08", "07-12\n/13"]
    want = ["LT-1B 05-11", "GF-3B 06-03", "LT-1B 07-06", "GF-3B 07-07", "GF-3C 07-08", "S2 灾后"]
    vals = [rs[rs["时相"].str.startswith(w)]["水面km2"].iloc[0] for w in want]
    ax[1].plot(range(6), vals, "o-", color=C["blue"])
    ax[1].axvspan(1.5, 2.0, color=C["red"], alpha=0.12); ax[1].text(1.55, 0.3, "breach\n07-06 09:20", fontsize=7.5, color=C["red"])
    for i, x in enumerate(vals):
        dx = -0.05 if i == 0 else 0.1
        dy = 0.18 if i == 0 else 0.1
        ha = "center" if i == 0 else "left"
        ax[1].text(i + dx, x + dy, f"{x:.2f}", ha=ha, va="bottom", fontsize=8)
    ax[1].set_xticks(range(6), tl, fontsize=8); ax[1].set_ylabel("Water surface (km²)"); ax[1].set_ylim(0, 3.8)
    ax[1].set_title("(b) Liulan Reservoir water surface")
    fig.tight_layout()
    save(fig, "q3_bars")


# ---------------------------------------------------------------- 第4问
def q4_towns():
    a = pd.read_csv(P4 / "assessment.csv")
    ref, s, opt, ext, tw = _core()
    g = tw.merge(a, left_on="town", right_on="乡镇", how="left")
    fig = plt.figure(figsize=(8.0, 4.2))
    ax = [fig.add_axes([0.0, 0.0, 0.54, 0.9]), fig.add_axes([0.73, 0.2, 0.26, 0.7])]
    cax = fig.add_axes([0.505, 0.15, 0.015, 0.6])
    g.plot(column="综合风险R", ax=ax[0], cmap="OrRd", vmin=0, vmax=1, edgecolor="k", lw=0.5,
           missing_kwds=dict(color="#eeeeee"), legend=True, cax=cax, legend_kwds=dict(label="Composite risk R"))
    gm = {"Ⅰ轻度": "I", "Ⅱ中度": "II", "Ⅲ重度": "III", "Ⅳ特重": "IV"}
    for _, r in g.iterrows():
        if pd.isna(r["综合风险R"]):
            continue
        p = r.geometry.representative_point()
        if ext[0] < p.x < ext[1] and ext[2] < p.y < ext[3]:
            dx, dy = OFFS.get(r.town, (0, 0))
            ax[0].text(p.x + dx, p.y + dy, f"{TOWN_EN[r.town]}\n{gm[r['等级']]} · #{int(r['综合排名'])}", fontsize=7.5,
                       ha="center", va="center", fontweight="bold" if r.town in OFFICIAL else "normal",
                       color="white" if r["综合风险R"] > 0.7 else "k",
                       path_effects=[pe.withStroke(linewidth=2.4, foreground="k" if r["综合风险R"] > 0.7 else "white")])
    ax[0].set_xlim(ext[0], ext[1]); ax[0].set_ylim(ext[2], ext[3]); ax[0].set_xticks([]); ax[0].set_yticks([])
    ax[0].set_xlabel(""); ax[0].set_ylabel(""); frame(ax[0])
    ax[0].set_title("(a) Risk R, grade · rank (bold: reported)")
    b = a.sort_values("综合排名").head(10)
    y = np.arange(len(b))
    ax[1].hlines(y, b["排名5%"], b["排名95%"], color=C["gray"], lw=3, alpha=0.6, label="5–95% rank interval")
    ax[1].plot(b["综合排名"], y, "o", color=C["red"], label="Rank (main weights)")
    ax[1].plot(b["基线排名(受淹人口)"], y, "x", color=C["blue"], label="Baseline: exposed population")
    ax[1].set_yticks(y, [TOWN_EN[t] + (" *" if t in OFFICIAL else "") for t in b["乡镇"]]); ax[1].invert_yaxis()
    ax[1].axhline(5.5, color="k", ls=":", lw=0.8)
    ax[1].set_xlabel("Rank (1 = most severe)"); ax[1].set_xticks(range(1, 16, 2))
    ax[1].legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.4, -0.13), ncol=1)
    ax[1].set_title("(b) Rank over 6000 MC draws\n(* officially reported town)")
    save(fig, "q4_towns")


# ---------------------------------------------------------------- 第5问
def q5_result():
    fig, ax = plt.subplots(1, 2, figsize=(8.0, 4.2), gridspec_kw=dict(width_ratios=[1.2, 1]))
    ref, s, opt, ext, tw = _core()
    fl = _rd(P4 / "flood_0706.tif", ref, s)
    ov = np.zeros((*fl.shape, 4)); ov[fl > 0] = (0.17, 0.42, 0.69, 1)
    ax[0].imshow(np.ones((*fl.shape, 3)) * 0.96, extent=ext); ax[0].imshow(ov, extent=ext, interpolation="nearest")
    _towns(ax[0], tw, ext, label=False)
    sh = pd.read_csv(P5 / "K30" / "selected_shelters.csv")
    gs = gpd.GeoDataFrame(sh, geometry=gpd.points_from_xy(sh["经度"], sh["纬度"]), crs="EPSG:4326").to_crs(ref.crs)
    sets = {k: set(gs[gs["策略"] == k]["安置点"]) for k in "ABC"}
    allk = sets["A"] & sets["B"] & sets["C"]
    sty = {"A": ("s", C["gray"], "A: river prior, no map"), "B": ("^", C["orange"], "B: deterministic RS map"),
           "C": ("o", C["red"], "C: RS with uncertainty (stochastic)")}
    for k, (m, cc, lab) in sty.items():
        q = gs[(gs["策略"] == k) & ~gs["安置点"].isin(allk)]
        ax[0].scatter(q.geometry.x, q.geometry.y, marker=m, s=22, c=cc, edgecolor="k", lw=0.3, label=lab, zorder=3)
    q = gs[gs["安置点"].isin(allk)].drop_duplicates("安置点")
    ax[0].scatter(q.geometry.x, q.geometry.y, marker="*", s=70, c="gold", edgecolor="k", lw=0.4,
                  label=f"Chosen by all three ({len(q)})", zorder=4)
    yb = q[q["安置点"].str.contains("云表镇第二")]
    if len(yb):
        p = yb.geometry.iloc[0]
        ax[0].annotate("Yunbiao No.2 Middle School\n(flooded ~5 m afterwards)", (p.x, p.y), (p.x - 3000, p.y + 7000),
                       fontsize=7.5, ha="center", bbox=dict(fc="white", ec="0.6", lw=0.4, pad=1.5), arrowprops=dict(arrowstyle="->", lw=0.6))
    ax[0].legend(handles=ax[0].get_legend_handles_labels()[0] + [Patch(color=C["blue"], label="Flood map, 07-06 evening")],
                 fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False)
    ax[0].set_title("(a) Shelters opened (K = 30)")
    rows = []
    for K in (20, 30):
        h = pd.read_csv(P5 / f"K{K}" / "holdout_summary.csv")
        h["K"] = K
        rows.append(h)
    h = pd.concat(rows)
    x = np.arange(2)
    for j, (k, cc) in enumerate(zip("ABC", (C["gray"], C["orange"], C["red"]))):
        s_ = h[h["策略"].str.startswith(k)].set_index("K")
        ax[1].bar(x + (j - 1) * 0.27, s_["平均未安置"], 0.27, color=cc, label=sty[k][2])
        ax[1].scatter(x + (j - 1) * 0.27, s_["最坏未安置"], marker="_", s=120, c="k", zorder=3,
                      label="Worst hold-out scenario" if j == 0 else None)
        for i, v in enumerate(s_["平均未安置"]):
            ax[1].text(x[i] + (j - 1) * 0.27, v / 2, f"{v:,.0f}", ha="center", rotation=90, fontsize=8, color="white")
    ax[1].set_xticks(x, ["K = 20 shelters", "K = 30 shelters"]); ax[1].set_ylabel("Unsheltered people")
    ax[1].legend(fontsize=7.5, loc="upper right"); ax[1].set_ylim(0, 17000)
    ax[1].set_title("(b) 20 hold-out scenarios (mean demand 31,412)")
    fig.tight_layout()
    save(fig, "q5_result")


ALL = dict(q1_examples=q1_examples, q1_errors=q1_errors, q2_ablation=q2_ablation, q2_ppi=q2_ppi,
           q2_grading=q2_grading, q3_map=q3_map, q3_bars=q3_bars, q4_towns=q4_towns, q5_result=q5_result)

if __name__ == "__main__":
    for n in sys.argv[1:] or ALL:
        ALL[n]()
