"""All text of a matplotlib figure at one printed size (co-author comment 2026-12-02, as Figures 1, 2).

print_size(fig) sets every text (titles, labels, tick labels, legends, colorbars, annotations,
panel letters) to the size that prints at PT when the saved figure (bbox_inches="tight") is set
WIDTH_CM wide; panel letters ("a)", "b)", ...) at LETTER_PT bold (user 2026-12-03: one step above
the text, as Figure 1). The saved width depends on the text size (labels stick out of the axes), so the
size is iterated until it settles.

Usage   from paper_text import print_size; print_size(fig); fig.savefig(..., bbox_inches="tight")
"""
import re

from matplotlib.legend import Legend
from matplotlib.text import Text

PT = 8.0          # printed text size
LETTER_PT = 10.0  # printed panel letter size
WIDTH_CM = 15.25  # printed width = text column of the Google Doc (user 2026-12-03; was 17.0)
PAD_IN = 0.1      # savefig pad_inches default for bbox_inches="tight"


def _is_letter(t):
    return re.fullmatch(r"[a-z]\)", t.get_text()) is not None


def _apply(fig, size, letter=None):
    for ax in fig.axes:
        ax.tick_params(axis="both", which="both", labelsize=size)
    for leg in fig.findobj(Legend):
        leg.prop.set_size(size)
        leg._fontsize = size          # handle length and spacing scale with it
    for t in fig.findobj(Text):
        if letter and _is_letter(t):
            t.set_fontsize(letter)
            t.set_fontweight("bold")
        else:
            t.set_fontsize(size)


def print_size(fig, pt=PT, width_cm=WIDTH_CM, iters=6, letter_pt=LETTER_PT):
    """Set all text so it prints at pt (panel letters at letter_pt); returns (size in figure
    units, printed scale)."""
    size = pt
    for _ in range(iters):
        _apply(fig, size, size * letter_pt / pt)
        fig.canvas.draw()
        w = fig.get_tightbbox(fig.canvas.get_renderer()).width + 2 * PAD_IN
        new = pt * w / (width_cm / 2.54)
        if abs(new - size) < 0.02:
            break
        size = new
    _apply(fig, size, size * letter_pt / pt)
    scale = width_cm / 2.54 / w
    print(f"text {size:.2f} pt in figure units, saved width {w:.2f} in, prints at {size * scale:.2f} pt "
          f"at {width_cm:g} cm")
    return size, scale
