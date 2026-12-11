"""Figure 7 (outline): continuous catalogue 13 Aug - 31 Dec 2025, update of thesis Fig. 31.

Layout as thesis Fig. 31 (model_evaluation.ipynb, cell MET-D): a date x hour-of-day raster of one
catalogue with sunrise/sunset and the height-corrected temperature as background, and a side panel
with the detections per day (stacked BLA01 / BLA02 bars) and the daily temperature on a top axis.
One figure per SNN window (user's call, 2026-11-06): W2 seed1 is F7 in the main text, W1 and W3
seed1 go to the appendix, as does the tuned STA/LTA (update of thesis Fig. 32). Changes from the thesis: no dashed line (0 degC line solid grey), fainter
sunrise/sunset curves, no panel letters, period 13 Aug - 31 Dec only.
v3 / appendix v2 (user, 2026-12-03): all text one size, 8 pt at the 17 cm print width
(scripts/paper_text.py); v2 / appendix v1 kept.

Catalogues: results/catalogue_tuned/ (scripts/season_catalogue_tuned.py, tuned per-station operating
points); one mark per merged detection, at its onset. A BLA01 detection whose interval overlaps a
BLA02 detection is drawn once, as "BLA01 & BLA02" (thesis: same 40 s window at both stations).
Daily counts are per station, per UTC day of onset.
Temperature (v5 / appendix v4, 2026-12-11; co-authors: same correction as Obermann et al.): hourly
air temperature at 2985 m (BLA01), height-interpolated between MeteoSwiss Eggishorn (EGH, 2892 m) and
Jungfraujoch (JUN), from Anne (data/meteo/T_site_stations_EGH_JUN.txt). Its timestamps mark
the END of the hourly mean (MeteoSwiss convention, UTC: best fit to the EGH 10-min series is the
mean over (H-1, H], r 0.999 in both summer and winter time, so no CET/CEST offset); temperature_hourly()
relabels each value to the start of its hour, so the raster's 24 hourly cells line up with the UTC
axis. Earlier versions: EGH 10-min corrected with -0.0065 degC/m (data/meteo/meteo_egh_10min_temp.csv). Sunrise/sunset (UTC) with astral at 46.38 N, 7.82 E, as the thesis.

Writes  figures/F7_season_timeline_v5.png and .pdf                 (W2)
        figures/appendix/FA_season_timeline_W1_v4.png and .pdf     (W1)
        figures/appendix/FA_season_timeline_W3_v4.png and .pdf     (W3)
        figures/appendix/FA_season_timeline_STALTA_v4.png and .pdf (STA/LTA)
Usage   python scripts/fig7_season_timeline.py [W1] [W2] [W3] [STALTA]   (sed env; default: all four)
"""
import datetime as dt
import os
import sys

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astral import LocationInfo
from astral.sun import sun
from matplotlib import gridspec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_text import print_size  # noqa: E402

PAPER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAT_DIR = os.path.join(PAPER_DIR, "results", "catalogue_tuned")
FIG_DIR = os.path.join(PAPER_DIR, "figures")
T_CSV = os.path.join(PAPER_DIR, "data", "meteo", "meteo_egh_10min_temp.csv")   # up to v4, kept
T_SITE = os.path.join(PAPER_DIR, "data", "meteo", "T_site_stations_EGH_JUN.txt")  # v5 on
START, END = "2025-08-13", "2025-12-31"
OUT = {"W2": os.path.join(FIG_DIR, "F7_season_timeline_v5"),
       "W1": os.path.join(FIG_DIR, "appendix", "FA_season_timeline_W1_v4"),
       "W3": os.path.join(FIG_DIR, "appendix", "FA_season_timeline_W3_v4"),
       "STALTA": os.path.join(FIG_DIR, "appendix", "FA_season_timeline_STALTA_v4")}
# thesis Fig. 31 markers and bar colours
MARK = {"b01": dict(marker="^", color="steelblue", label="BLA01 only"),
        "b02": dict(marker="o", color="tomato", label="BLA02 only"),
        "both": dict(marker="s", color="green", label="BLA01 & BLA02")}


def load(window):
    name = "stalta.csv" if window == "STALTA" else f"snn_{window}_seed1.csv"
    d = pd.read_csv(os.path.join(CAT_DIR, name))
    for c in ("t_on", "t_off"):
        d[c] = pd.to_datetime(d[c], utc=True).dt.tz_localize(None)
    return d[(d.t_on >= START) & (d.t_on < pd.Timestamp(END) + pd.Timedelta(days=1))]


def overlaps(a, b):
    """For each interval in `a`, whether it overlaps any interval in `b` (b merged: sorted, disjoint)."""
    b = b.sort_values("t_on")
    j = np.searchsorted(b.t_on.to_numpy(), a.t_off.to_numpy(), side="right") - 1
    off = b.t_off.to_numpy()
    return (j >= 0) & (off[np.clip(j, 0, None)] >= a.t_on.to_numpy())


def sun_hours(days):
    """Sunrise and sunset in UTC hours (thesis `_sr3`)."""
    obs = LocationInfo(latitude=46.38, longitude=7.82).observer
    s = [sun(obs, date=d.date(), tzinfo=dt.timezone.utc) for d in days]
    return (np.array([x["sunrise"].hour + x["sunrise"].minute / 60 for x in s]),
            np.array([x["sunset"].hour + x["sunset"].minute / 60 for x in s]))


def temperature_hourly():
    """Hourly T at BLA01 (EGH-JUN interpolation), indexed by the START of each hour (UTC)."""
    t = pd.read_csv(T_SITE, sep="\t")
    t.columns = ["time", "temp"]
    return t.set_index(pd.to_datetime(t.time) - pd.Timedelta(hours=1)).temp


def temperature(days):
    t = temperature_hourly()
    grid = t.reindex(pd.date_range(days[0], days[-1] + pd.Timedelta(days=1), freq="h",
                                   inclusive="left")).to_numpy(float).reshape(len(days), 24)
    return grid, t.resample("D").mean().reindex(days)


def plot(window, days, grid, t_day, rise, sset):
    dn = mdates.date2num(days)
    y_top, y_bot = dn[0], dn[-1] + 1
    ymid = dn + 0.5
    tabs = float(np.nanpercentile(np.abs(grid), 98))
    d = load(window)
    b01, b02 = d[d.station == "BLA01"], d[d.station == "BLA02"]

    fig = plt.figure(figsize=(10, 9.2), facecolor="white")
    gs = gridspec.GridSpec(1, 2, width_ratios=[2.5, 8], wspace=0.0, left=0.1, right=0.98, top=0.9,
                           bottom=0.07)
    ax = fig.add_subplot(gs[0, 1])
    axs = fig.add_subplot(gs[0, 0], sharey=ax)

    # --- raster: detections over temperature --------------------------------------------
    im = ax.imshow(grid, aspect="auto", origin="upper", extent=[0, 24, y_bot, y_top], cmap="RdBu_r",
                   vmin=-tabs, vmax=tabs, interpolation="nearest", alpha=0.20)
    ax.plot(rise, ymid, color="steelblue", lw=0.8, alpha=0.45, zorder=4, label="sunrise")
    ax.plot(sset, ymid, color="navy", lw=0.8, alpha=0.45, zorder=4, label="sunset")
    both01 = overlaps(b01, b02)
    sets = {"b01": b01[~both01], "b02": b02[~overlaps(b02, b01)], "both": b01[both01]}
    for k, s in sets.items():
        h = s.t_on.dt.hour + s.t_on.dt.minute / 60 + s.t_on.dt.second / 3600
        y = mdates.date2num(s.t_on.dt.normalize()) + 0.5
        ax.scatter(h, y, s=7 if k == "b02" else 8, linewidths=0, zorder=6 if k == "both" else 5, **MARK[k])
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 2))
    ax.set_xlabel("UTC [h]")
    ax.tick_params(axis="y", which="both", length=0, labelleft=False)
    ax.spines["left"].set_visible(False)
    # v3: two rows, so the 8 pt legend stays left of the colour bar
    ax.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=3, framealpha=0.93,
              facecolor="white", edgecolor="0.8", columnspacing=0.9, handletextpad=0.3, handlelength=1.6,
              markerscale=1.6)
    cax = ax.inset_axes([0.78, 1.02, 0.21, 0.013])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("T BLA01 (corr.) [°C]", fontsize=7.5, labelpad=4)
    cb.ax.tick_params(labelsize=6.5, length=1.5)
    cb.ax.xaxis.set_label_position("top")
    cb.ax.xaxis.tick_top()

    # --- side panel: events/day per station (stacked) + temperature (thesis) --------------
    c01 = b01.groupby(b01.t_on.dt.normalize()).size().reindex(days, fill_value=0).to_numpy()
    c02 = b02.groupby(b02.t_on.dt.normalize()).size().reindex(days, fill_value=0).to_numpy()
    axs.barh(ymid, c01, height=0.82, color="steelblue", alpha=0.55, label="BLA01")
    axs.barh(ymid, c02, left=c01, height=0.82, color="tomato", alpha=0.55, label="BLA02")
    axs.set_xlim(left=0)
    axs.invert_xaxis()
    axs.set_xlabel("Events/day")
    axs.spines["right"].set_visible(False)
    axs.set_ylim(y_bot, y_top)
    axs.yaxis_date()
    axs.yaxis.set_major_locator(mdates.MonthLocator())
    axs.yaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axs.yaxis.set_minor_locator(mdates.DayLocator(bymonthday=[6, 11, 16, 21, 26]))
    axs.yaxis.set_minor_formatter(mdates.DateFormatter("%d"))
    axs.tick_params(axis="y", which="major", labelsize=8.5, length=6)
    axs.tick_params(axis="y", which="minor", labelsize=6.5, length=3)
    axT = axs.twiny()
    axT.plot(t_day.values, ymid, color="black", lw=1.2, alpha=0.9, zorder=6, label="T BLA01 (corr.) [°C]")
    axT.axvline(0, color="0.6", lw=0.6, zorder=1)
    axT.invert_xaxis()
    axT.set_xlabel("T BLA01 (corr.) [°C]", fontsize=8.5)
    axT.tick_params(axis="x", labelsize=7.5)
    axT.grid(axis="x", alpha=0.12, color="black")
    axT.set_title("#Events & Temperature", fontsize=9)
    h1, l1 = axs.get_legend_handles_labels()
    h2, l2 = axT.get_legend_handles_labels()
    # on the twin axis, so the box sits above the temperature line; short labels keep it left of it
    axT.legend(h1 + h2, l1 + ["T BLA01"], fontsize=7.5, loc="lower left", framealpha=0.93,
               facecolor="white", edgecolor="0.8", handlelength=1.4, borderaxespad=0.4).set_zorder(10)   # above the T line

    print_size(fig)
    out = OUT[window]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(out + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"{window}: {len(d)} detections (BLA01 {len(b01)}, BLA02 {len(b02)}; raster BLA01 only "
          f"{len(sets['b01'])}, BLA02 only {len(sets['b02'])}, both {len(sets['both'])})  -> {out}.png/.pdf")


def main():
    windows = [w for w in OUT if w in sys.argv] or list(OUT)
    days = pd.date_range(START, END, freq="D")
    grid, t_day = temperature(days)
    rise, sset = sun_hours(days)
    for w in windows:
        plot(w, days, grid, t_day, rise, sset)


if __name__ == "__main__":
    main()
