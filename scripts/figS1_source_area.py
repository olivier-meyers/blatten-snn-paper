"""Figure S1 (supplement): the rockfall source area photo (thesis Fig 3).

Dropped from F1 in v3 (user, 2026-11-13) to keep the Bietschhorn photo at full width; kept for the
first draft as a supplementary figure so Anne and Dario can decide whether it goes back in.
The photo is placed as is (no labels, as in the thesis), at full width (17 cm).

Writes  figures/S1_source_area_v1.png and .pdf
Usage   python scripts/figS1_source_area.py   (sed env)
"""
import os

from PIL import Image

PAPER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(os.path.dirname(PAPER_DIR), "paper figures", "from_thesis", "F1b_thesisFig3_source_area_photo.jpeg")
OUT = os.path.join(PAPER_DIR, "figures", "S1_source_area_v2")
WIDTH_CM = 15.25


def main():
    img = Image.open(SRC).convert("RGB")
    dpi = img.width / (WIDTH_CM / 2.54)   # prints at 17 cm wide
    img.save(OUT + ".png", dpi=(dpi, dpi))
    img.save(OUT + ".pdf", resolution=dpi)
    print(f"{img.width}x{img.height} px at {dpi:.0f} dpi -> {OUT}.png/.pdf")


if __name__ == "__main__":
    main()
