"""Figure 3 (outline): experiment design on top, F1 against the training window below (Anne's
comment, user 2026-11-12: combine F3 and F5, design on top and result below).

a) the timeline of scripts/fig3_experiment_design.py (v4), full width;
b), c) the BLA01 and BLA02 panels of scripts/fig5_f1_vs_window.py (v6), unchanged.
Both panels are drawn by those scripts' draw() functions, so the separate figures and this one
cannot drift apart. The plot frames share their left and right edges.
v2 (user, 2026-11-12): text in a) one size up (row labels 10 pt) to match b), c); F1 axis from
0.60 instead of 0.55 (0.01 instead of 0.02 room below the lowest seed).
v3 (user, 2026-11-23): a) annotated, why each held-out day was chosen and the 23 Sep drop
(f3.draw(annotate=True)); v2 files kept.
v4 (user, 2026-11-23): tags only, the 23 Sep drop line and its label removed; v3 files kept.
v5 (user, 2026-11-23): a bracket under the 27 and 30 Sep bars so "quiet" covers both; v4 kept.
v6 (user, 2026-12-03): all text one size, 8 pt at the 17 cm print width (scripts/paper_text.py);
a) tags above the held-out bars, dates beside them, bracket removed; v5 kept.
v7 (user, 2026-12-03): panel letters 10 pt bold (scripts/paper_text.py); v6 kept.
v8 (2026-12-03): 15.25 cm text column. v9: a) ticks every 14 days (labels overlapped), F1 axis to 0.95 so the
legend clears the data, BLA01 STA/LTA label above the line at the left; v8 kept.

Writes  figures/F3_design_result_v9.png and .pdf
Usage   python scripts/fig35_design_result.py   (sed env; after scripts/pooled_eval.py)
"""
import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig3_experiment_design as f3  # noqa: E402
import fig5_f1_vs_window as f5  # noqa: E402
from paper_text import print_size  # noqa: E402

PAPER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    fig = plt.figure(figsize=(9.6, 7.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[2.0, 4.0], left=0.14, right=0.985, top=0.965, bottom=0.075,
                          hspace=0.42, wspace=0.07)
    ax = fig.add_subplot(gs[0, :])
    f3.draw(ax, fs=10, tags_on_top=True, tick_days=14)
    axb = fig.add_subplot(gs[1, 0])
    f5.draw([axb, fig.add_subplot(gs[1, 1])], f5.load(), letters="bc", pad=0.01, left_label=True)
    # a) at the same x as b) (f5 puts b) at -0.05 of its own axes width)
    pb, pa = axb.get_position(), ax.get_position()
    ax.text((pb.x0 - 0.05 * pb.width - pa.x0) / pa.width, 1.13, "a)", transform=ax.transAxes, ha="left",
            va="top", fontsize=13, fontweight="bold", color="0.18")

    # 8 pt legend is wider than b): the SNN entry on two lines, same words
    # v9: room above the data for the legend, so it no longer covers the W2 seed bar
    for a_ in (axb, fig.axes[-1]):
        a_.set_ylim(0.60, 0.95)
        a_.set_yticks([0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95])
    leg = axb.get_legend()
    leg.get_texts()[0].set_text("SNN, median of 3 seeds\n(bar: seed range)")
    print_size(fig)
    out = os.path.join(PAPER_DIR, "figures", "F3_design_result_v9")
    fig.savefig(out + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(out + ".pdf", bbox_inches="tight")
    print("wrote", out + ".png/.pdf")


if __name__ == "__main__":
    main()
