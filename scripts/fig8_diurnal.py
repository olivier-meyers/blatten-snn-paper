"""Figure 8 (outline): diurnal cycle per model, 13 Aug - 31 Dec 2025.

Mean number of detections per hour of day (UTC), per station, for the tuned season catalogues
(results/catalogue_tuned/, scripts/season_catalogue_tuned.py): SNN W1/W2/W3 seed1 and STA/LTA. The
thesis gives the same quantity as tables per month (appendix, tab:overview_hourly_snn / _stalta);
here it is one curve per catalogue over the whole period. Each detection counts once, in the hour
of its onset; the mean is over all days of the period (data gaps count as days, as in F7).
Faint grey bands: range of sunrise and of sunset (UTC) over the period, astral at 46.38 N, 7.82 E
(as F7).

Styling as F5/F6 (thesis Fig 29): default font, boxed axes, no grid, framed legend, bold panel
letters; SNN windows in the F6 violet shades and markers, STA/LTA teal.

v2 (user, 2026-12-03, supplement S6): all text 8 pt at the 17 cm print width, panel letters
10 pt (scripts/paper_text.py); v1 kept.

Writes  figures/F8_diurnal_v2.png and .pdf
Usage   python scripts/fig8_diurnal.py   (sed env)
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig7_season_timeline import END, START, load, sun_hours  # noqa: E402
from paper_text import print_size  # noqa: E402

PAPER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIONS = ["BLA01", "BLA02"]
STATION_ELEV = {"BLA01": 2985, "BLA02": 2613}   # m a.s.l., thesis panel titles
# catalogue: (label, colour, marker); SNN shades and markers as F6, STA/LTA as the thesis
CATS = {"W1": ("SNN W1", "#A898D0", "^"),
        "W2": ("SNN W2", "#6B5B95", "v"),
        "W3": ("SNN W3", "#3B2E66", "o"),
        "STALTA": ("STA/LTA (tuned)", "#4E7C7C", "s")}


def hourly(d, n_days):
    """Mean detections per hour of day (onset hour, UTC), per station."""
    return {sta: d[d.station == sta].t_on.dt.hour.value_counts().reindex(range(24), fill_value=0)
            .to_numpy() / n_days for sta in STATIONS}


def compute():
    days = pd.date_range(START, END, freq="D")
    rise, sset = sun_hours(days)
    return {c: hourly(load(c), len(days)) for c in CATS}, rise, sset


def draw(axes, curves, rise, sset, letters="ab"):
    """The two station panels on axes (also panels d, e of scripts/fig89_clusters_diurnal.py)."""
    h = np.arange(24) + 0.5
    for i, sta in enumerate(STATIONS):
        ax = axes[i]
        for lo, hi in ((rise.min(), rise.max()), (sset.min(), sset.max())):
            ax.axvspan(lo, hi, color="0.5", alpha=0.10, lw=0, zorder=0)
        for c, (lab, col, mk) in CATS.items():
            ax.plot(h, curves[c][sta], color=col, lw=1.2, marker=mk, ms=3.8, mec="white", mew=0.5,
                    zorder=4 if c == "STALTA" else 5, label=lab)
        ax.set_title(f"{sta}, {STATION_ELEV[sta]} m", fontsize=12)
        ax.set_xlim(0, 24)
        ax.set_xticks(range(0, 25, 3))
        ax.set_xlabel("UTC [h]")
        ax.set_ylim(bottom=0)
        ax.text(-0.05, 1.11, f"{letters[i]})", transform=ax.transAxes, ha="left", va="top", fontsize=13,
                fontweight="bold", color="0.18")
        for x, s in ((rise.mean(), "sunrise"), (sset.mean(), "sunset")):
            ax.text(x, 0.015, s, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7,
                    color="0.45")
    axes[0].set_ylabel("Detections per hour (mean per day)")
    axes[1].tick_params(labelleft=False)
    axes[0].legend(fontsize=8.4, loc="upper left", framealpha=0.93,
                   facecolor="white", edgecolor="0.8", handlelength=2.4)


def main():
    curves, rise, sset = compute()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), facecolor="white", sharey=True)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.87, bottom=0.13, wspace=0.07)
    draw(axes, curves, rise, sset)

    out = os.path.join(PAPER_DIR, "figures", "F8_diurnal_v3")
    print_size(fig)
    fig.savefig(out + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(out + ".pdf", bbox_inches="tight")
    print("wrote", out + ".png/.pdf")
    for sta in STATIONS:
        for c in CATS:
            v = curves[c][sta]
            print(f"{sta} {c:6s} min {v.min():.2f} (h{v.argmin():02d})  max {v.max():.2f} (h{v.argmax():02d})"
                  f"  ratio {v.max() / max(v.min(), 1e-9):.1f}")


if __name__ == "__main__":
    main()
