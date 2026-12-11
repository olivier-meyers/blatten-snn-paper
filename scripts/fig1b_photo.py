"""Figure 1b: annotated Bietschhorn photo from Fischbiel (photo I. Huseynzada), rebuilt 2026-12-02.

The PowerPoint original of thesis Fig 1 was lost, so this redraws it from the raw photo with the same
crop, label positions, arrows, station triangles and legend box. Positions were read from the old
print (paper figures/from_thesis/F1c_thesisFig1_bietschhorn_photo.pdf): the photo there is the raw
1200x1600 jpg cropped to x 116-1200, y 471-1116 px at scale 1.0 (template match r = 0.997).

Added 2026-12-02 (user): white arrows with the distance from BLA01 (450 m) and BLA02 (600 m), as in the caption, to the
foot of the failure scarp.
Changes vs the old panel (co-author feedback): all text one size (FS, in points at print size) and
in Tahoma, the font QGIS uses for "MS Shell Dlg 2" on Windows, so it matches the map in panel a).
Tahoma has no italic, so glacier names get a synthetic 12 deg slant, as QGIS/Windows does.

Removed 2026-12-04 (user): the 450 m / 600 m distance arrows and labels again (DISTANCES = []).
v4 (2026-12-07, co-author asked for an approximate distance): a 1 km scale bar left of the legend, in the
style of the QGIS bar in panel a) (white line, upward end and mid ticks, white labels). It is set from
the BLA01-BLA02 separation, 961 m (user, measured on a map), over the image distance between the two
triangle apexes, so it holds only at about the stations' distance from the camera.

Writes  figures/F1b_photo_v4.pdf and .png  (432.24 bp = 15.25 cm wide, drawn at print size)
Usage   python scripts/fig1b_photo.py [raw photo path]   (sed env)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import PathPatch, Polygon, Rectangle
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
from PIL import Image

PAPER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(PAPER_DIR, "data", "photos", "bietschhorn_fischbiel_huseynzada_raw.jpg")
OUT = os.path.join(PAPER_DIR, "figures", "F1b_photo_v4")

FS = 8.0                      # every label, points at print size
W_BP = 432.24                # printed width (15.25 cm text column)
CROP = (116, 471, 1200, 1116)  # raw photo px (left, top, right, bottom)
RED = (0.8588, 0.1176, 0.1647)
RED_EDGE = (0.5529, 0.1412, 0.1686)
FONT = {"regular": FontProperties(fname=r"C:\Windows\Fonts\tahoma.ttf"),
        "bold": FontProperties(fname=r"C:\Windows\Fonts\tahomabd.ttf")}
SLANT = 12.0

# old print: page bp -> crop px
OX, OY, SX, SY = 9.460063, 7.752524, 0.508854, 0.509364
def px(x, y):
    return (x - OX) / SX, (y - OY) / SY

# labels from the old print: (lines, x, first baseline, ha, style, colour); x is the centre for
# ha="center", the left edge for ha="left"; old line spacing 8.5 bp at ~7 pt
LABELS = [
    (["Bietschhorn 3934 m"], 332.6, 29.78, "center", "bold", "k"),
    (["Kleines Nesthorn 3341 m"], 370.2, 48.70, "left", "bold", "k"),
    (["Birchgletscher", "(remnant)"], 232.9, 44.87, "left", "italic", "k"),
    (["Kleines Nesthorn", "failure scarp"], 200.0, 67.62, "center", "regular", "k"),
    (["Rote Galn"], 182.3, 95.51, "center", "regular", "k"),
    (["Nestgletscher"], 359.8, 99.58, "center", "italic", "k"),
    (["BLA01"], 204.3, 144.36, "center", "bold", RED),
    (["BLA02"], 259.3, 169.27, "center", "bold", RED),
    (["Grat Mannlich"], 238.6, 189.38, "center", "regular", "k"),
    (["Birchchinn"], 137.6, 243.86, "center", "regular", "k"),
]
# arrows (tail, tip) and station triangles (top-left, top-right, apex), old page bp
ARROWS = [((247.6, 58.9), (259.9, 98.5)),    # Birchgletscher remnant
          ((366.0, 51.8), (310.9, 82.1)),    # Kleines Nesthorn summit
          ((201.3, 79.8), (246.3, 133.5))]   # failure scarp
TRIANGLES = [((198.62, 121.85), (209.88, 121.85), (204.25, 133.34)),   # BLA01
             ((253.71, 148.55), (264.97, 148.55), (259.34, 160.05))]   # BLA02
# distance from each station to the foot of the failure scarp (user, 2026-12-02); the foot is the
# tip of the failure-scarp arrow; (station triangle index, distance label, label offset in points)
SCARP_FOOT = ARROWS[2][1]
DISTANCES = []   # was [(0, "450 m", (0.0, 5.5)), (1, "600 m", (19.0, -1.5))], removed 2026-12-04
# scale bar (v4): BLA01-BLA02 ground distance and the bar length shown, style of the map bar in a)
STATION_SEP_M = 961.0
BAR_M, BAR_TICKS, BAR_UNIT = 1000.0, [(0, "0"), (500, "0.5"), (1000, "1")], "km"
BAR_LW, BAR_TICK, BAR_GAP = 0.6, 6.7, 5.8   # line width, tick height, baseline to tick top (points)
LEGEND = [("Peak", "bold", "k"), ("Station", "bold", RED), ("Glacier", "italic", "k"),
          ("Topography", "regular", "k")]


def main(raw=RAW):
    img = Image.open(raw).convert("RGB").crop(CROP)
    w, h = img.size
    k = W_BP / w                       # bp per crop px
    fig = plt.figure(figsize=(W_BP / 72, h * k / 72), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img, extent=(0, w, h, 0), interpolation="lanczos")
    ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.axis("off")
    pt = 1 / k                         # crop px per printed point

    def text(s, x, y, ha, style, col):
        """Draw s with its baseline at crop px (x, y), as vector outlines."""
        tp = TextPath((0, 0), s, size=FS, prop=FONT["bold" if style == "bold" else "regular"])
        bb = tp.get_extents()
        dx = -bb.x0 - bb.width / 2 if ha == "center" else (-bb.x1 if ha == "right" else 0)
        tr = Affine2D().translate(dx, 0)
        if style == "italic":
            tr = tr.skew_deg(SLANT, 0)
        tr = tr.scale(pt, -pt).translate(x, y)
        ax.add_patch(PathPatch(tr.transform_path(tp), fc=col, ec="none", lw=0))

    lead = 1.2 * FS * pt
    for lines, x, y, ha, style, col in LABELS:
        x0, y0 = px(x, y)
        for i, s in enumerate(lines):
            text(s, x0, y0 + i * lead, ha, style, col)

    for j, (t0, t1) in enumerate(ARROWS):
        (x0, y0), (x1, y1) = px(*t0), px(*t1)
        hang = {0: 2, 2: 3}.get(j)     # arrows that start under a two-line label (LABELS index)
        if hang is not None:           # slide the tail along the arrow to just below that label
            ylab = px(0, LABELS[hang][2])[1] + lead + 0.45 * FS * pt
            if y0 < ylab:
                x0 += (x1 - x0) * (ylab - y0) / (y1 - y0); y0 = ylab
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.17", lw=0.6,
                                    color="k", shrinkA=0, shrinkB=0))
    for tri in TRIANGLES:
        ax.add_patch(Polygon([px(*p) for p in tri], closed=True, fc=RED, ec=RED_EDGE, lw=0.6))

    # station -> scarp foot distance arrows: white with a thin dark edge so they read on rock and
    # snow, label at the arrow midpoint (offset in points), same 8 pt as all other text
    import numpy as np
    from matplotlib import patheffects as pe
    fx, fy = px(*SCARP_FOOT)
    for i, lab, (ox, oy) in DISTANCES:
        tri = np.array([px(*p) for p in TRIANGLES[i]])
        cx, cy = tri.mean(0)                       # triangle centroid
        d = np.array([fx - cx, fy - cy]); L = np.hypot(*d); u = d / L
        a0 = np.array([cx, cy]) + u * 0.75 * FS * pt          # start at the triangle edge
        a1 = np.array([fx, fy]) - u * 0.25 * FS * pt        # stop just short of the foot
        ax.annotate("", xy=a1, xytext=a0,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.4,head_width=0.18", lw=0.9,
                                    color="white", shrinkA=0, shrinkB=0,
                                    path_effects=[pe.withStroke(linewidth=1.8, foreground="0.15")]))
        mx, my = (a0 + a1) / 2
        tp = TextPath((0, 0), lab, size=FS, prop=FONT["bold"])
        bb = tp.get_extents()
        tr = (Affine2D().translate(-bb.x0 - bb.width / 2, -bb.y0 - bb.height / 2)
              .scale(pt, -pt).translate(mx + ox * pt, my - oy * pt))
        path = tr.transform_path(tp)
        ax.add_patch(PathPatch(path, fc="white", ec="none", lw=0,
                               path_effects=[pe.withStroke(linewidth=1.6, foreground="0.15")]))

    # legend box: same bottom-right margins as before, grown to the new font size
    pad = 0.55 * FS * pt
    widths = [TextPath((0, 0), s, size=FS, prop=FONT["bold" if st == "bold" else "regular"])
              .get_extents().width * pt for s, st, _ in LEGEND]
    bw = max(widths) + 2 * pad
    bh = (len(LEGEND) - 1) * lead + FS * pt + 2 * pad
    right, bottom = px(553.52, 328.27)
    ax.add_patch(Rectangle((right - bw, bottom - bh), bw, bh, fc="white", ec="white", lw=0.8))
    cx = right - bw / 2
    for i, (s, st, col) in enumerate(LEGEND):
        text(s, cx, bottom - bh + pad + 0.8 * FS * pt + i * lead, "center", st, col)

    # scale bar: metres -> crop px from the two station apexes; bottom aligned with the legend box,
    # its "km" label ending one pad left of the box
    (ax1, ay1), (ax2, ay2) = px(*TRIANGLES[0][2]), px(*TRIANGLES[1][2])
    m2px = np.hypot(ax2 - ax1, ay2 - ay1) / STATION_SEP_M
    unit_w = TextPath((0, 0), " " + BAR_UNIT, size=FS, prop=FONT["regular"]).get_extents().width * pt
    last_w = TextPath((0, 0), BAR_TICKS[-1][1], size=FS, prop=FONT["regular"]).get_extents().width * pt
    x1 = right - bw - 2 * pad - unit_w - last_w / 2
    x0 = x1 - BAR_M * m2px
    yb = bottom - pad
    ax.plot([x0, x1], [yb, yb], color="white", lw=BAR_LW, solid_capstyle="projecting")
    for m, lab in BAR_TICKS:
        xt = x0 + m * m2px
        ax.plot([xt, xt], [yb, yb - BAR_TICK * pt], color="white", lw=BAR_LW, solid_capstyle="butt")
        text(lab, xt, yb - (BAR_TICK + BAR_GAP) * pt, "center", "regular", "white")
    lw_ = TextPath((0, 0), BAR_TICKS[-1][1], size=FS, prop=FONT["regular"]).get_extents()
    text(" " + BAR_UNIT, x1 + (lw_.x1 - lw_.width / 2 - lw_.x0) * pt, yb - (BAR_TICK + BAR_GAP) * pt,
         "left", "regular", "white")
    print(f"scale: {m2px * 1000 / pt:.1f} pt per km at print size")

    fig.savefig(OUT + ".pdf")
    fig.savefig(OUT + ".png", dpi=300)
    print(f"{W_BP:.0f} x {h * k:.1f} bp, text {FS} pt -> {OUT}.pdf/.png")


if __name__ == "__main__":
    main(*sys.argv[1:2])
