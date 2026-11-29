"""Correct the 3 x 3 scenario matrix in paper/figs/schem_p5.png for Problem 5 (reviewer request),
and change "by boat or drone" in the right panel to "by boat".
The original showed flood extent increasing across columns and no water in the contracted row.
Use the three original thumbnail sizes to keep extent constant within each row (contracted < base < expanded).
Vary only the road closure threshold across columns. Mark closed segments with red crosses,
with more closures at 50 m than at 100 m or 200 m, in that order.
Back up the original as paper/figs/schem_p5_orig.png on the first run only.
Run: uv run python scripts/fix_schem_p5.py
"""
from pathlib import Path

from PIL import Image, ImageDraw

F = Path(__file__).resolve().parents[1] / "paper" / "figs"
src = F / "schem_p5_orig.png"
if not src.exists():
    Image.open(F / "schem_p5.png").save(src)
im = Image.open(src).convert("RGB")

XS = [810, 992, 1175]          # Left x-coordinate of each thumbnail column
YS = [194, 365, 537]           # Top y-coordinate of each row (base / expanded / contracted)
W, H, PAD = 165, 121, 4        # Frame width and height; replace only the interior to preserve borders and connectors


def cell(r, c):
    return im.crop((XS[c] + PAD, YS[r] + PAD, XS[c] + W - PAD, YS[r] + H - PAD))


small, medium, large = cell(0, 0), cell(0, 2), cell(1, 2)
rows = {0: medium, 1: large, 2: small}
# Closure marks relative to the top-left corner: road-river crossings, junction and lower road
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
# Right panel: "by boat or drone" -> "by boat" (the model has boat relays only, no drones)
ox, oy = 1380, 150                                  # Origin of the right-panel crop (in full-image pixels)
bg = out.getpixel((ox + 360, oy + 250))
dr.rectangle((ox + 185, oy + 205, ox + 362, oy + 296), fill=bg)
from PIL import ImageFont  # noqa: E402
font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 31)
dr.text((ox + 190, oy + 232), "by boat", font=font, fill=(40, 40, 40))
out.quantize(colors=256, method=Image.Quantize.MEDIANCUT).save(F / "schem_p5.png", optimize=True)
out.crop((790, 170, 1350, 680)).resize((1120, 1020)).save(F.parent / "polish" / "schem_p5_check.png")
print("saved")
