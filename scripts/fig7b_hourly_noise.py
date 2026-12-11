"""Hourly SNN detection count with temperature, over the BLA01 noise level; update of thesis
Fig. "Hourly Siamese detection count and noise level" (figures/meteo_ts_noise.png, fig:temp_timeseries).

Same catalogue as F7: SNN W2 seed1 at the tuned operating points (results/catalogue_tuned/), both
stations, 13 Aug - 31 Dec 2025.
Top: detections per hour (onset hour, BLA01 + BLA02), one dot per hour coloured by the hourly
height-corrected temperature at BLA01, joined by a faint grey line (thesis model_evaluation.ipynb,
cell MET-C: RdBu_r, colour limits at the 5th / 95th percentile of the hourly temperature).
Temperature: hourly mean of the EGH 10-min series corrected to BLA01 (data/meteo, as F7).
v5 (2026-12-11): hourly EGH-JUN interpolated T at BLA01 from Anne, relabelled to hour start
(fig7_season_timeline.temperature_hourly, as F7 v5).
Bottom: BLA01 noise level, log10 RMS spectral amplitude density 5-80 Hz per 1-min bin (thesis
core/noise_cache.py, Welch median averaging, no response removed); faint: hourly median, bold:
24 h running median of the hourly medians.
Changes from the thesis: no grid (paper style), period 13 Aug - 31 Dec only.

Noise input: data/noise/noise_bla01_hourly.csv, built on the first run from the thesis cache
(AGP/Github/SNNRockfallBlatten/eval_results_07_03/noise_cache.csv, 55 MB) and kept in the paper
folder.

v3 (user, 2026-12-03, supplement S7): all text 8 pt at the 17 cm print width (scripts/paper_text.py);
v2 kept.
Writes  figures/F7b_hourly_noise_v3.png and .pdf  (v1: top y label did not name the stations)
Usage   python scripts/fig7b_hourly_noise.py   (sed env)
"""
import os
import sys

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig7_season_timeline import END, START, load, temperature_hourly  # noqa: E402
from paper_text import print_size  # noqa: E402

PAPER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOISE_CSV = os.path.join(PAPER_DIR, "data", "noise", "noise_bla01_hourly.csv")
THESIS_NOISE = os.path.join(os.path.dirname(os.path.dirname(PAPER_DIR)), "AGP", "Github",
                            "SNNRockfallBlatten", "eval_results_07_03", "noise_cache.csv")
WINDOW = "W2"   # as F7


def noise_hourly():
    """Hourly median of the BLA01 1-min noise level (built once from the thesis cache)."""
    if not os.path.exists(NOISE_CSV):
        n = pd.read_csv(THESIS_NOISE, usecols=["station", "time", "log10_amp"])
        n = n[n.station == "BLA01"]
        n["dt"] = pd.to_datetime(n.time, utc=True).dt.tz_localize(None)
        s = n.drop_duplicates("dt", keep="last").set_index("dt").log10_amp.sort_index()
        os.makedirs(os.path.dirname(NOISE_CSV), exist_ok=True)
        s.resample("h").median().rename("log10_amp_median").to_csv(NOISE_CSV, index_label="hour")
    return pd.read_csv(NOISE_CSV, parse_dates=["hour"], index_col="hour").log10_amp_median


def main():
    hours = pd.date_range(START, pd.Timestamp(END) + pd.Timedelta(hours=23), freq="h")
    d = load(WINDOW)
    n_h = d.groupby(d.t_on.dt.floor("h")).size().reindex(hours, fill_value=0)
    t_h = temperature_hourly().reindex(hours)
    nz = noise_hourly().reindex(hours)
    nz24 = nz.rolling(24, center=True, min_periods=12).median()

    # v3: taller, noise panel larger, so the 8 pt colour bar and noise labels fit their axes
    fig = plt.figure(figsize=(12, 6.8), facecolor="white")
    gs = gridspec.GridSpec(2, 2, width_ratios=[1, 0.022], height_ratios=[2, 1.4], wspace=0.02,
                           hspace=0.08)
    ax = fig.add_subplot(gs[0, 0])
    axn = fig.add_subplot(gs[1, 0], sharex=ax)
    cax = fig.add_subplot(gs[0, 1])

    ax.plot(hours, n_h, lw=0.4, color="grey", alpha=0.4, zorder=2)
    sc = ax.scatter(hours, n_h, c=t_h, cmap="RdBu_r", s=4, zorder=3,
                    vmin=t_h.quantile(0.05), vmax=t_h.quantile(0.95))
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("T BLA01 [°C]\n(EGH-JUN interpolated)", fontsize=9)   # v3: two lines, fits the bar at 8 pt
    ax.set_ylabel(f"SNN {WINDOW} events / hour\n(BLA01 + BLA02)")   # v2: stations named, F9 is BLA01 only
    ax.set_ylim(bottom=0)
    ax.tick_params(labelbottom=False)

    axn.plot(hours, nz, lw=0.4, color="grey", alpha=0.5, label="hourly median")
    axn.plot(hours, nz24, lw=1.2, color="black", label="daily median (24 h)")
    axn.set_ylabel("BLA01 noise level\n" r"$\log_{10}$(counts/$\sqrt{\mathrm{Hz}}$), 5-80 Hz",
                   fontsize=9)
    axn.set_xlim(hours[0] - pd.Timedelta(days=2), hours[-1] + pd.Timedelta(days=2))
    axn.xaxis.set_major_locator(mdates.MonthLocator())
    axn.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axn.xaxis.set_minor_locator(mdates.MonthLocator(bymonthday=15))
    axn.legend(fontsize=8.4, loc="upper right", ncol=2, framealpha=0.93, facecolor="white",
               edgecolor="0.8")

    out = os.path.join(PAPER_DIR, "figures", "F7b_hourly_noise_v5")
    print_size(fig)
    fig.savefig(out + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(out + ".pdf", bbox_inches="tight")
    print(f"{WINDOW}: {int(n_h.sum())} detections, max {int(n_h.max())}/h; "
          f"T limits {t_h.quantile(0.05):.1f} .. {t_h.quantile(0.95):.1f} degC; "
          f"noise hours {int(nz.notna().sum())}/{len(hours)}  -> {out}.png/.pdf")


if __name__ == "__main__":
    main()
