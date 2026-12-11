"""Figure 5 (outline): F1 against the amount of training data, all labelled days, >= 200 counts.

Styling follows thesis Fig 29 (sweeeeeep/combined_pr_summary.ipynb), as F6: default font, boxed
axes, no grid, thesis colours and markers, framed legend, bold panel letters; lines and dots
thinner than the thesis and no dashed lines.

Columns: BLA01, BLA02, pooled over all 7 labelled days (5-7 Sep tuning + 17, 27, 30 Sep, 23 Oct).
Every run stays at its FROZEN 5-7 Sep operating point (results/sweep/operating_points.csv, the
fine optimum where it exists); the values are pooled tp/fp/fn from scripts/pooled_eval.py. SNN:
per window the seed median (dot, joined by a line) and a capped bar over the seed range; with 3
seeds the bar ends and the dot are the three seeds, so single seeds need no marker of their own.
FM: one bank per window. STA/LTA (tuned) does not depend on the window: a horizontal line,
labelled with its F1. One symbol per method; the window is read from the x axis, so no
per-window shades or markers (unlike F6).
Only the >= 200 counts cut is shown (paper decision 2026-11-05). v5 had a second row with the
held-out days alone; the user dropped it as redundant (v6), the held-out numbers stay in T3.

Writes  figures/F5_f1_vs_window_v6.png and .pdf
Usage   python scripts/fig5_f1_vs_window.py   (sed env; after scripts/pooled_eval.py)
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAPER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIONS = ["BLA01", "BLA02"]
STATION_ELEV = {"BLA01": 2985, "BLA02": 2613}   # m a.s.l., thesis panel titles
WINDOWS = ["W1", "W2", "W3"]
SET = "all"
# thesis palette (combined_pr_summary `config`): SNN violet o, STA/LTA teal s, FM goldenrod D
STYLE = {
    "SNN":     dict(color="#6B5B95", lw=1.3, zorder=5, marker="o"),
    "STA/LTA": dict(color="#4E7C7C", lw=1.1, zorder=3, marker="s"),
    "FM":      dict(color="#B8860B", lw=1.1, zorder=4, marker="D"),
}
MED_MS, FM_MS = 6.5, 5    # SNN median dots, FM diamonds (markersize)


def load():
    d = pd.read_csv(os.path.join(PAPER_DIR, "results", "evaluation_pooled", "frozen_points.csv"))
    return d[d.station.isin(STATIONS) & (d.set == SET)]


def draw(axes, d, letters="ab", pad=0.02, left_label=False):
    """The two station panels on axes (also panels b, c of scripts/fig35_design_result.py)."""
    x = np.arange(1, 4)
    # one y range for both stations, in 0.05 steps around the data (at least pad of room)
    lo = np.floor((d.F1.min() - pad) / 0.05) * 0.05
    hi = np.ceil((d.F1.max() + pad) / 0.05) * 0.05
    for i, sta in enumerate(STATIONS):
        ax = axes[i]
        s = d[d.station == sta]
        snn = s[s.method == "SNN"]
        fm = s[s.method == "FM"].set_index("window").F1.reindex(WINDOWS)
        stalta = s[s.method == "STA/LTA"].F1.iloc[0]
        n_cat = int(s.n_cat.iloc[0])

        st = STYLE["STA/LTA"]
        ax.axhline(stalta, color=st["color"], lw=st["lw"], zorder=st["zorder"])
        if left_label and i == 0:   # above the line at the left: right of it the FM line is in the way
            ax.annotate(f"STA/LTA {stalta:.2f}", xy=(0.55, stalta), xytext=(4, 3), textcoords="offset points",
                        fontsize=7.5, color=st["color"], ha="left", va="bottom")
        else:
            ax.annotate(f"STA/LTA {stalta:.2f}", xy=(3.45, stalta), xytext=(-4, -3), textcoords="offset points",
                        fontsize=7.5, color=st["color"], ha="right", va="top")

        st = STYLE["FM"]
        ax.plot(x, fm.values, color=st["color"], lw=st["lw"], marker=st["marker"], ms=FM_MS,
                mec="white", mew=0.8, zorder=st["zorder"])

        st = STYLE["SNN"]
        g = snn.groupby("window").F1
        med, mn, mx = (g.agg(f).reindex(WINDOWS).values for f in ("median", "min", "max"))
        ax.errorbar(x, med, yerr=[med - mn, mx - med], fmt="none", ecolor=st["color"], elinewidth=1.0,
                    capsize=3, capthick=1.0, zorder=st["zorder"])
        ax.plot(x, med, color=st["color"], lw=st["lw"], marker=st["marker"], ms=MED_MS, mec="white",
                mew=0.8, zorder=st["zorder"] + 1, solid_capstyle="round")

        ax.set_title(f"{sta}, {STATION_ELEV[sta]} m   (n = {n_cat})", fontsize=12)
        ax.set_xticks(x, ["W1\n1 week", "W2\n2 weeks", "W3\n3 weeks"])
        ax.set_xlim(0.55, 3.45)
        ax.set_ylim(lo, hi)
        ax.set_yticks(np.arange(lo, hi + 1e-9, 0.05))
        ax.text(-0.05, 1.11, f"{letters[i]})", transform=ax.transAxes, ha="left", va="top", fontsize=13,
                fontweight="bold", color="0.18")
    axes[0].set_ylabel("F1")
    axes[1].tick_params(labelleft=False)

    handles = [(plt.Line2D([], [], color=STYLE["SNN"]["color"], lw=1.3, marker="o", ms=MED_MS, mec="white"),
                "SNN, median of 3 seeds (bar: seed range)"),
               (plt.Line2D([], [], color=STYLE["FM"]["color"], lw=1.1, marker="D", ms=FM_MS, mec="white"),
                "FM (frozen)"),
               (plt.Line2D([], [], color=STYLE["STA/LTA"]["color"], lw=1.1), "STA/LTA (tuned)")]
    axes[0].legend([h for h, _ in handles], [l for _, l in handles], fontsize=8.4, loc="upper left",
                   framealpha=0.93, facecolor="white", edgecolor="0.8", handlelength=3)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6), facecolor="white")
    fig.subplots_adjust(left=0.08, right=0.985, top=0.87, bottom=0.16, wspace=0.07)
    draw(axes, load())
    out = os.path.join(PAPER_DIR, "figures", "F5_f1_vs_window_v6")
    fig.savefig(out + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(out + ".pdf", bbox_inches="tight")
    print("wrote", out + ".png/.pdf")


if __name__ == "__main__":
    main()
