"""Figure 3 (outline): experiment design, training windows and labelled days on one time axis.

One row each: the three training windows W1-W3 (nested, all start at installation on 13 Aug 2025;
F6/F8 window shades), the three tuning days (5-7 Sep, where every operating point is chosen), the
four held-out labelled days (17, 27, 30 Sep, 23 Oct, scored at the frozen points) and the
continuous season run (13 Aug - 31 Dec 2025, F7-F9), which runs on past the right edge.
v2 (user, 2026-11-09): no temperature panel (F7 shows it), short row labels only; the labelled
counts per window stay in Table 2. v3: axis to the end of October for the held-out days.
v4: date labels above the held-out days.
draw(annotate=True) (used by fig35_design_result.py v3/v4, 2026-11-23): a short tag beside each
held-out day giving why it was chosen (paper 4.5: active before the drop, quiet after it, first
autumn storm). v3 also had a dashed line at the 23 Sep drop; removed for v4 (user). The
standalone v4 below is unchanged.
draw(tags_on_top=True) (fig35_design_result.py v6, user 2026-12-03): the tags above the bars
("quiet" once, centred over 27 and 30 Sep), the dates beside the bars where the tags were, no
bracket.

Writes  figures/F3_experiment_design_v4.png and .pdf
Usage   python scripts/fig3_experiment_design.py   (sed env)
"""
import os
import sys

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_label_sheet import EXTRA_DAYS  # noqa: E402
from count_labels_per_window import TRAIN_WINDOWS  # noqa: E402
from fig7_season_timeline import START  # noqa: E402

PAPER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST = ("2025-09-05", "2025-09-08")   # end exclusive: 5-7 Sep 2025
XMAX = "2025-10-29"                   # right edge of the axis, past the last held-out day
SHADE = {"W1": "#A898D0", "W2": "#6B5B95", "W3": "#3B2E66"}
# why each held-out day was chosen (paper 4.5): tag -> (day it sits next to, side); in the bar row,
# since below the bars it touches the season-catalogue bar
HELD_OUT_TAGS = {"active": ("2025-09-17", "right"), "quiet": ("2025-09-30", "right"),
                 "storm": ("2025-10-23", "left")}
QUIET_SPAN = ("2025-09-27", "2025-09-30")   # bracket under both quiet days, so the tag covers both
# tags_on_top: tag -> days it is centred over; date side per held-out day (17 Sep on the left, so
# its label leaves room for 27 Sep to its right)
TOP_TAGS = {"active": ["2025-09-17"], "quiet": ["2025-09-27", "2025-09-30"], "storm": ["2025-10-23"]}
DATE_SIDE = {"2025-09-17": "left", "2025-09-27": "left", "2025-09-30": "right", "2025-10-23": "left"}


def draw(ax, fs=9, annotate=False, tags_on_top=False, tick_days=7):
    """The timeline on ax (also panel a of scripts/fig35_design_result.py); fs = row label size,
    the other text scales with it. annotate: held-out day tags."""
    rows = [(f"{w} ({i} week{'s' if i > 1 else ''})", pd.Timestamp(a), pd.Timestamp(b), SHADE[w])
            for i, (w, (a, b)) in enumerate(TRAIN_WINDOWS.items(), start=1)]
    rows.append(("Tuning days", pd.Timestamp(TEST[0]), pd.Timestamp(TEST[1]), "black"))
    rows.append(("Held-out days", [pd.Timestamp(d) for d in EXTRA_DAYS], None, "black"))
    rows.append(("Season catalogue", pd.Timestamp(START), pd.Timestamp(XMAX) + pd.Timedelta(days=2), "0.75"))

    for i, (_, a, b, col) in enumerate(rows):
        for a_, b_ in ([(d, d + pd.Timedelta(days=1)) for d in a] if b is None else [(a, b)]):
            ax.barh(-i, b_ - a_, left=a_, height=0.62, color=col, zorder=2)
            if b is None and tags_on_top:   # date beside the bar
                side = DATE_SIDE[f"{a_:%Y-%m-%d}"]
                x = b_ + pd.Timedelta(hours=12) if side == "right" else a_ - pd.Timedelta(hours=12)
                ax.text(x, -i, f"{a_.day} {a_:%b}", ha="left" if side == "right" else "right", va="center",
                        fontsize=fs - 1.5, color="0.15", zorder=3)
            elif b is None:   # single days: date above the bar; close neighbours (27, 30 Sep) are pushed apart
                near = lambda d: any(0 < abs((d - o).days) <= 5 for o in a)
                ha = "center" if not near(a_) else ("right" if any(0 < (o - a_).days <= 5 for o in a) else "left")
                x = {"center": a_ + pd.Timedelta(hours=12), "right": b_, "left": a_}[ha]
                ax.text(x, -i + 0.36, f"{a_.day} {a_:%b}", ha=ha, va="bottom", fontsize=fs - 1.5, color="0.15", zorder=3)
    ax.text(pd.Timestamp(XMAX) - pd.Timedelta(hours=12), -(len(rows) - 1), "to 31 Dec 2025 →",
            va="center", ha="right", fontsize=fs - 0.6, color="0.15", zorder=3)
    if tags_on_top:
        i = next(k for k, r in enumerate(rows) if r[0] == "Held-out days")
        for tag, days in TOP_TAGS.items():
            ds = [pd.Timestamp(d) for d in days]
            x = ds[0] + (ds[-1] + pd.Timedelta(days=1) - ds[0]) / 2
            ax.text(x, -i + 0.36, tag, ha="center", va="bottom", fontsize=fs - 1.5, style="italic",
                    color="0.15", zorder=3)
    elif annotate:
        i = next(k for k, r in enumerate(rows) if r[0] == "Held-out days")
        for tag, (day, side) in HELD_OUT_TAGS.items():
            d = pd.Timestamp(day)
            x = d + pd.Timedelta(days=1, hours=12) if side == "right" else d - pd.Timedelta(hours=12)
            ax.text(x, -i, tag, ha="left" if side == "right" else "right", va="center", fontsize=fs - 1.5,
                    style="italic", color="0.15", zorder=3)
        # bracket just under the two quiet bars (bar bottom at -i - 0.31, season bar top at -i - 0.69)
        a, b = pd.Timestamp(QUIET_SPAN[0]), pd.Timestamp(QUIET_SPAN[1]) + pd.Timedelta(days=1)
        y0, y1 = -i - 0.34, -i - 0.44
        ax.plot([a, a, b, b], [y0, y1, y1, y0], color="0.15", lw=0.8, solid_capstyle="butt", zorder=3,
                clip_on=False)
    ax.set_yticks([-i for i in range(len(rows))])
    ax.set_yticklabels([r[0] for r in rows], fontsize=fs)
    ax.set_ylim(-len(rows) + 0.4, 0.6)

    ax.set_xlim(pd.Timestamp(START) - pd.Timedelta(days=1), pd.Timestamp(XMAX))
    ax.set_xticks(pd.date_range(START, XMAX, freq=f"{tick_days}D"))   # from installation
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b" if os.name != "nt" else "%#d %b"))
    ax.xaxis.set_minor_locator(mdates.DayLocator(interval=7 if tick_days == 14 else 1))
    ax.set_xlabel("2025")


def main():
    fig, ax = plt.subplots(figsize=(8.4, 2.75), facecolor="white")
    draw(ax)
    out = os.path.join(PAPER_DIR, "figures", "F3_experiment_design_v4")
    fig.savefig(out + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(out + ".pdf", bbox_inches="tight")
    print(f"-> {out}.png/.pdf")


if __name__ == "__main__":
    main()
