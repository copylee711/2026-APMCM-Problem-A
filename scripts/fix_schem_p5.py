"""修正第5问示意图 paper/figs/schem_p5.png 的 3×3 情景矩阵（评审意见），并把右栏 "by boat or drone" 改为 "by boat"：
原图同一行三列的淹没范围逐列扩大、"contracted" 一行没有水，画错了变量。改为：
  每行淹没范围相同（contracted < base < expanded，取原图中三种大小的缩略图），
  列只改变道路断开阈值，用红色 × 表示断开的路段，断路数 50 m > 100 m > 200 m。
原图备份为 paper/figs/schem_p5_orig.png（只在第一次运行时生成）。
运行：uv run python scripts/fix_schem_p5.py
"""
from pathlib import Path

from PIL import Image, ImageDraw

F = Path(__file__).resolve().parents[1] / "paper" / "figs"
src = F / "schem_p5_orig.png"
if not src.exists():
    Image.open(F / "schem_p5.png").save(src)
im = Image.open(src).convert("RGB")

XS = [810, 992, 1175]          # 三列缩略图框左上角 x
YS = [194, 365, 537]           # 三行（base / expanded / contracted）框左上角 y
W, H, PAD = 165, 121, 4        # 框宽高；只替换框内区域，保留边框与连线


def cell(r, c):
    return im.crop((XS[c] + PAD, YS[r] + PAD, XS[c] + W - PAD, YS[r] + H - PAD))


small, medium, large = cell(0, 0), cell(0, 2), cell(1, 2)
rows = {0: medium, 1: large, 2: small}
# 断路位置（相对框左上角）：河流与两条道路的交叉口、交汇点及下方道路
CUTS = [(82, 76), (72, 56), (105, 75), (58, 66)]
NCUT = {0: (3, 2, 1), 1: (4, 3, 2), 2: (1, 1, 0)}
out = im.copy()
dr = ImageDraw.Draw(out)
for r, thumb in rows.items():
    for c in range(3):
        out.paste(thumb, (XS[c] + PAD, YS[r] + PAD))
        for (x, y) in CUTS[:NCUT[r][c]]:
            x0, y0, s = XS[c] + x, YS[r] + y, 6
            dr.line((x0 - s, y0 - s, x0 + s, y0 + s), fill=(214, 39, 40), width=3)
            dr.line((x0 - s, y0 + s, x0 + s, y0 - s), fill=(214, 39, 40), width=3)
# 右栏 "by boat or drone" → "by boat"（模型只有舟艇接力，没有无人机）
ox, oy = 1380, 150                                  # 右栏裁剪原点（相对整图）
bg = out.getpixel((ox + 360, oy + 250))
dr.rectangle((ox + 185, oy + 205, ox + 362, oy + 296), fill=bg)
from PIL import ImageFont  # noqa: E402
font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 31)
dr.text((ox + 190, oy + 232), "by boat", font=font, fill=(40, 40, 40))
out.quantize(colors=256, method=Image.Quantize.MEDIANCUT).save(F / "schem_p5.png", optimize=True)
out.crop((790, 170, 1350, 680)).resize((1120, 1020)).save(F.parent / "polish" / "schem_p5_check.png")
print("saved")
