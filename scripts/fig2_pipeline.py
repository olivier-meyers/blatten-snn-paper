"""Paper Figure 2 (v8; v5 layout plus the 2026-12-03 comments, see F2_pipeline.py): SNN detection pipeline, rearranged (user, 2026-12-03, and Dario's comment).

v1-v4 were built by scripts/fig4_pipeline.py from plotneuralnet/F4_pipeline.py (kept unchanged).
v5 uses plotneuralnet/F2_pipeline.py (changes listed in its docstring): the waveforms move to the
top (templates left, the four query examples in one row with "or" between them), the legend into
the gap between the conv chain and the template row, and all text at one size, 8 pt at the 17 cm
print width.

This script
  1. crops the existing panels (plotneuralnet/img/, drawn by fig4_pipeline.py) to their axes
     rectangle: waveforms WF_RECT, STFTs STFT_RECT, colour bar CBAR_RECT, into img/crop/; all
     ticks and labels are drawn by TikZ instead;
  2. generates and compiles the TikZ drawing, measures its natural width and resets the TeX font
     size so that the text prints at 8 pt when the figure is set 17 cm (482 bp) wide; repeats
     until the width settles;
  3. exports the PDF and a 300 dpi PNG.

Writes  figures/F4_pipeline_v12.pdf (v5 to v11 kept) and .png; v12 (Dario, 2026-12-10): more vertical space; v11 (Dario, 2026-12-10): templates under their STFT stack; v10 (user, 2026-12-08): query tag "Query (80 s window)", "one" dropped (Anne)
Usage   python scripts/fig2_pipeline.py   (sed env; needs MiKTeX pdflatex, pdfinfo and pdftoppm)
"""
import os
import re
import shutil
import subprocess
import sys

from PIL import Image

PAPER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PNN = os.path.join(PAPER_DIR, "plotneuralnet")
IMG = os.path.join(PNN, "img")
CROP = os.path.join(IMG, "crop")
OUT = os.path.join(PAPER_DIR, "figures", "F4_pipeline_v12")

W_PRINT = 432.24     # bp, 15.25 cm text column
FONT_PRINT = 8.0     # pt at print size

# panel geometry of fig4_pipeline.py / the thesis notebook (figure fractions)
WF_RECT = [0.13, 0.22, 0.72, 0.70]
STFT_RECT = [0.13, 0.22, 0.72, 0.70]
CBAR_RECT = [0.875, 0.22, 0.025, 0.70]


def box(im, rect):
    w, h = im.size
    x0, y0, rw, rh = rect
    return (round(x0 * w), round((1 - y0 - rh) * h), round((x0 + rw) * w), round((1 - y0) * h))


def crops():
    os.makedirs(CROP, exist_ok=True)
    for i in range(1, 5):
        for name in (f"example_{i}", f"tmpl_wf_green_{i}"):
            im = Image.open(os.path.join(IMG, name + ".png"))
            im.crop(box(im, WF_RECT)).save(os.path.join(CROP, name + ".png"))
        im = Image.open(os.path.join(IMG, f"tmpl_stft_{i}.png"))
        im.crop(box(im, STFT_RECT)).save(os.path.join(CROP, f"tmpl_stft_{i}.png"))
        if i == 1:
            im.crop(box(im, CBAR_RECT)).save(os.path.join(CROP, "tmpl_stft_1_cbar.png"))
    im = Image.open(os.path.join(IMG, "example_1_stft.png"))
    im.crop(box(im, STFT_RECT)).save(os.path.join(CROP, "example_1_stft.png"))
    im.crop(box(im, CBAR_RECT)).save(os.path.join(CROP, "example_1_stft_cbar.png"))


def build(font_pt):
    env = dict(os.environ, F2_FONT_PT="%.3f" % font_pt)
    subprocess.run([sys.executable, "-W", "ignore", "F2_pipeline.py"], cwd=PNN, check=True, env=env)
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "F2_pipeline.tex"],
                       cwd=PNN, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:])
        raise SystemExit("pdflatex failed")
    info = subprocess.run(["pdfinfo", "F2_pipeline.pdf"], cwd=PNN, capture_output=True, text=True).stdout
    w, h = map(float, re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", info).groups())
    return w, h


def main():
    crops()
    font = FONT_PRINT
    for _ in range(6):
        w, h = build(font)
        new = FONT_PRINT * w / W_PRINT
        print(f"font {font:.3f} pt -> natural {w:.1f} x {h:.1f} bp, scale {W_PRINT / w:.3f}")
        if abs(new - font) < 0.02:
            break
        font = new
    shutil.copy2(os.path.join(PNN, "F2_pipeline.pdf"), OUT + ".pdf")
    subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", OUT + ".pdf", OUT], check=True)
    print(f"text prints at {font * W_PRINT / w:.2f} pt; printed size {W_PRINT / 72 * 2.54:.1f} x "
          f"{h * W_PRINT / w / 72 * 2.54:.1f} cm -> {OUT}.pdf/.png")


if __name__ == "__main__":
    main()
