"""Figure 1 (outline): study site, from thesis Figs 1-2 (Anne's comment, 2026-11-10).

a) the valley map, the user's new QGIS export (figures/qgisblatten_paper.pdf, 2026-11-13): map
   with stations, glacier extent, Swiss inset, scale bar and legend, one block at full width.
b) the annotated Bietschhorn photo from Fischbiel (thesis Fig 1, photo I. Huseynzada), full
   width so its labels stay readable.
The QGIS map is a vector PDF with outlined text, so it is cropped and placed in TikZ (xelatex)
rather than redrawn; nothing is rasterised.
v1 (thesis Fig 2 export: map left, legend + source-area photo right, Bietschhorn photo below) is
kept in figures/F1_site_v1.*; v2 used the new export with both photos in one row, too small for
the photo labels; v3 (user, 2026-11-13) drops the source-area photo (thesis Fig 3); v4 uses the
re-export figures/blatten paper.pdf, whose legend says "Location of photo b)".
v5 (2026-12-02, co-author: all text larger and one size) takes b) from scripts/fig1b_photo.py
(the photo rebuilt from the raw jpg at print size, all labels 8 pt Tahoma) instead of the thesis print,
the 2 Dec QGIS export figures/qgis_map_2026-12-02.pdf (legend and inset inside the map frame; the
frame is 609.6 bp wide, so QGIS text at 10 pt prints at 8 pt), and 8 pt Tahoma Bold panel letters.
v6 (2026-12-03) uses the 3 Dec QGIS export figures/qgis_map_2026-12-03.pdf (all text 10 pt, BLA05
label style matched, lat/lon labels outside the frame). The crop includes those labels, so it is
636.9 bp wide and 10 pt QGIS text prints at 7.6 pt.
v7 (2026-12-03) uses the later 3 Dec export figures/qgis_map_2026-12-03b.pdf, with the lat/lon labels
inside the frame again, so the crop is the 609.6 bp frame and 10 pt QGIS text prints at 7.9 pt.
v8 (user, 2026-12-03): panel letters 10 pt (one step above the 8 pt text, all paper figures); v7 kept.
v10 (user, 2026-12-04): a) the 4 Dec QGIS export figures/qgis_map_2026-12-04.pdf (BLA03-05 removed,
one station legend entry); b) F1b_photo_v3 without the 450 m / 600 m distance arrows.
v11 (2026-12-07): b) F1b_photo_v4, with a scale bar from the BLA01-BLA02 distance; a) unchanged.

Writes  figures/F1_site_v11.pdf and .png  (build files in figures/build/F1/)
Usage   python scripts/fig1_site.py   (sed env; needs MiKTeX xelatex and pdftoppm)
"""
import os
import shutil
import subprocess

import matplotlib

PAPER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(os.path.dirname(PAPER_DIR), "paper figures", "from_thesis")
BUILD = os.path.join(PAPER_DIR, "figures", "build", "F1")
OUT = os.path.join(PAPER_DIR, "figures", "F1_site_v11")
FONTS = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf").replace("\\", "/")
FILES = {"F1a.pdf": os.path.join(PAPER_DIR, "figures", "qgis_map_2026-12-04.pdf"),
         "F1b.pdf": os.path.join(PAPER_DIR, "figures", "F1b_photo_v4.pdf")}

W = 432.24       # figure width in bp (15.25 cm text column)
LBL = 16.0       # vertical room for a panel letter
# crops in bp (trim = left bottom right top), measured on a render
MAP_PAGE = (842.0, 595.0)
MAP_TRIM = (48.48, 132.48, 183.96, 122.88)  # map frame, labels inside (600 dpi render)
PHOTO_PAGE = (432.24, 257.15)
PHOTO_TRIM = (0.0, 0.0, 0.0, 0.0)           # already cropped, drawn at 482 bp


def crop_size(page, trim):
    return page[0] - trim[0] - trim[2], page[1] - trim[1] - trim[3]


def layout():
    """Map block and photo, both at full width."""
    mw, mh = crop_size(MAP_PAGE, MAP_TRIM)
    pw, ph = crop_size(PHOTO_PAGE, PHOTO_TRIM)
    return dict(map_h=W * mh / mw, photo_h=W * ph / pw)


def tex():
    L = layout()
    tr = lambda t: " ".join(f"{v}bp" for v in t)
    y2 = -(L["map_h"] + LBL)
    lab = lambda x, y, t: (rf"\node[anchor=south west, inner sep=0, font=\panel\fontsize{{10}}{{12}}\selectfont, "
                           rf"text=black!82] at ({x - 1:.1f},{y + 3:.1f}) {{{t})}};")
    return rf"""\documentclass[border=2bp]{{standalone}}
\usepackage{{graphicx}}
\usepackage{{fontspec}}
\usepackage{{tikz}}
\newfontfamily\panel[Path=C:/Windows/Fonts/]{{tahomabd.ttf}}
\begin{{document}}
\begin{{tikzpicture}}[x=1bp, y=1bp]
  \node[anchor=north west, inner sep=0] at (0,0)
    {{\includegraphics[trim={tr(MAP_TRIM)}, clip, width={W:.2f}bp]{{F1a.pdf}}}};
  {lab(0, 0, "a")}
  \node[anchor=north west, inner sep=0] at (0,{y2:.2f})
    {{\includegraphics[trim={tr(PHOTO_TRIM)}, clip, width={W:.2f}bp]{{F1b.pdf}}}};
  {lab(0, y2, "b")}
\end{{tikzpicture}}
\end{{document}}
""", L


def main():
    os.makedirs(BUILD, exist_ok=True)
    for dst, src in FILES.items():
        shutil.copy2(src, os.path.join(BUILD, dst))
    body, L = tex()
    with open(os.path.join(BUILD, "F1_site.tex"), "w", encoding="utf-8") as f:
        f.write(body)
    subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", "F1_site.tex"], cwd=BUILD,
                   check=True, stdout=subprocess.DEVNULL)
    shutil.copy2(os.path.join(BUILD, "F1_site.pdf"), OUT + ".pdf")
    subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", OUT + ".pdf", OUT], check=True)
    print(f"map {W:.0f}x{L['map_h']:.0f} bp, photo {W:.0f}x{L['photo_h']:.0f} bp, "
          f"total height {L['map_h'] + 2 * LBL + L['photo_h']:.0f} bp")
    print(f"-> {OUT}.pdf/.png")


if __name__ == "__main__":
    main()
