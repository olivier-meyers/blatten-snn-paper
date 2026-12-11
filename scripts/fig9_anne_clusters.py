"""SNN detections on BLA01 compared with the two rockfall-like clusters of Anne's group
(annes docs/Blatten_GJI.pdf, Fig. 2: the two high-energy BLA01 clusters).

Layout follows F7b (scripts/fig7b_hourly_noise.py), without the temperature colouring.
Left, one row each: SNN W2 seed1 at the tuned operating point (results/catalogue_tuned/, as F7),
BLA01 only, detections per hour by onset hour; then the two clusters, windows per hour. The
cluster files (data/annes clusters/cluster_{6,7}_detections) list the start times of the 120 s
windows assigned to each cluster, so their unit is windows per hour, not events per hour.
Names as Anne asked (email 9 Nov 2026): USL big (unsupervised learning, large events) = cluster 6,
USL small = cluster 7; cluster 6 windows have the higher BLA01 amplitude (median of the max
timeline amp per window 901 vs 576 counts).
Faint grey = hourly count, bold = 24 h running mean (centred, min 12 h); as F7b, SNN in violet,
the external reference series in black. Light grey bands through all rows: the days with the
highest SNN counts (daily count >= HI_THR), defined from SNN only so the comparison is not
circular; a visual guide. For the text, the
threshold-free Spearman r of the daily counts is also printed for the period both clusters are
active (to ACTIVE_END), so the season-long drop of USL big does not drive it.
Right: time-of-day distribution, share of the row's total per UTC hour (as Anne's Fig. 2c), with
the faint grey sunrise / sunset ranges of F8.
Period: 13 Aug - 12 Dec 2025 (cluster 7 ends 12 Dec, cluster 6 on 10 Dec).
Prints the Pearson r of the hourly and daily counts against SNN, for the caption.

Writes  figures/F9_clusters_v7.png and .pdf
Usage   python scripts/fig9_anne_clusters.py   (sed env)
"""
import os
import sys

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig7_season_timeline import START, load, sun_hours  # noqa: E402

PAPER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLUSTER_DIR = os.path.join(PAPER_DIR, "data", "annes clusters")
END = "2025-12-12"      # last day of Anne's cluster lists
WINDOW = "W2"           # as F7
STATION = "BLA01"       # Anne's clusters are computed on BLA01
HI_THR = 200            # high-activity days: SNN daily count >= this
ACTIVE_END = "2025-09-22"  # last day before USL big stops

# (label, file, colour)
ROWS = [
    (f"SNN {WINDOW} {STATION}\nevents / hour", None, "#6B5B95"),
    ("USL big\nwindows / hour", "cluster_6_detections", "black"),
    ("USL small\nwindows / hour", "cluster_7_detections", "black"),
]


def hourly(times, hours):
    return times.dt.floor("h").value_counts().reindex(hours, fill_value=0).sort_index()


def compute():
    hours = pd.date_range(START, pd.Timestamp(END) + pd.Timedelta(hours=23), freq="h")
    rise, sset = sun_hours(pd.date_range(START, END, freq="D"))
    d = load(WINDOW)
    d = d[d.station == STATION]
    series = []
    for _, fname, _ in ROWS:
        if fname is None:
            t = d.t_on
        else:
            t = pd.to_datetime(pd.read_csv(os.path.join(CLUSTER_DIR, fname), header=None)[0])
        series.append(hourly(t, hours))
    snn_d = series[0].resample("D").sum()
    return dict(hours=hours, rise=rise, sset=sset, series=series, snn_d=snn_d,
                hi_days=snn_d.index[snn_d >= HI_THR])


def draw(fig, spec, c, letters=None, share_width=0.17, legend_above=False, same_y=False,
         band_color="0.5", band_alpha=0.18):
    """The three rows in the subplot spec (also panels a-c of scripts/fig89_clusters_diurnal.py);
    letters, if given, go at the top left of each row. Returns the time-series and share axes.
    legend_above: legend above row a (applies to all rows) and the bands labelled as SNN active
    days, instead of the legend inside row a (user 2026-12-01, F9_clusters_diurnal_v5)."""
    hi_label = (f"SNN {WINDOW} active days (≥ {HI_THR} events / day)" if legend_above
                else f"SNN ≥ {HI_THR} events / day")
    hours, rise, sset, series, hi_days = c["hours"], c["rise"], c["sset"], c["series"], c["hi_days"]
    gs = gridspec.GridSpecFromSubplotSpec(3, 2, subplot_spec=spec, width_ratios=[1, share_width], wspace=0.05,
                                          hspace=0.08)
    axes = [fig.add_subplot(gs[0, 0])]
    axes += [fig.add_subplot(gs[i, 0], sharex=axes[0]) for i in (1, 2)]
    hax = [fig.add_subplot(gs[0, 1])]
    hax += [fig.add_subplot(gs[i, 1], sharex=hax[0], sharey=hax[0]) for i in (1, 2)]

    for ax, hx, (label, _, col), n_h in zip(axes, hax, ROWS, series):
        for i, day in enumerate(hi_days):
            ax.axvspan(day, day + pd.Timedelta(days=1), color=band_color, alpha=band_alpha, lw=0, zorder=0,
                       label=hi_label if i == 0 else None)
        ax.plot(hours, n_h, lw=0.4, color="grey", alpha=0.5, label="hourly")
        ax.plot(hours, n_h.rolling(24, center=True, min_periods=12).mean(), lw=1.2, color=col,
                label="24 h running mean")
        ax.set_ylabel(label, fontsize=9)
        ax.set_ylim(bottom=0)

        share = 100 * n_h.groupby(n_h.index.hour).sum() / n_h.sum()
        for lo, hi in ((rise.min(), rise.max()), (sset.min(), sset.max())):
            hx.axvspan(lo, hi, color="0.5", alpha=0.25, lw=0, zorder=0)
        hx.bar(share.index + 0.5, share.values, width=0.85, color=col, zorder=2)
        hx.yaxis.tick_right()
        hx.yaxis.set_label_position("right")

    if same_y:   # user 2026-12-03: rows a-c on one y range (top of the tallest row)
        top = max(ax.get_ylim()[1] for ax in axes)
        for ax in axes:
            ax.set_ylim(0, top)
    for ax in axes[:-1] + hax[:-1]:
        ax.tick_params(labelbottom=False)
    if legend_above:
        axes[0].legend(fontsize=8.4, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3,
                       frameon=False, borderaxespad=0)
    else:
        axes[0].legend(fontsize=8.4, loc="upper right", ncol=3, framealpha=0.93, facecolor="white",
                       edgecolor="0.8")

    ax = axes[-1]
    ax.set_xlim(hours[0] - pd.Timedelta(days=2), hours[-1] + pd.Timedelta(days=2))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonthday=15))
    fig.align_ylabels(axes)

    hx = hax[-1]
    hx.set_xlim(0, 24)
    hx.set_ylim(0, max(100 * s.groupby(s.index.hour).sum().max() / s.sum() for s in series) * 1.12)
    hx.set_xticks([0, 6, 12, 18, 24])
    hx.set_xlabel("Hour (UTC)")
    hax[1].set_ylabel("Share per hour [%]", fontsize=9)
    for x, s in ((rise.mean(), "sunrise"), (sset.mean(), "sunset")):
        hax[0].text(x, 0.97, s, transform=hax[0].get_xaxis_transform(), ha="center", va="top",
                    fontsize=7, color="0.45")
    for ax, l in zip(axes, letters or ""):
        ax.text(-0.085, 1.0, f"{l})", transform=ax.transAxes, ha="left", va="top", fontsize=13,
                fontweight="bold", color="0.18")
    return axes, hax


def main():
    c = compute()
    hi_days, snn_d, series = c["hi_days"], c["snn_d"], c["series"]
    fig = plt.figure(figsize=(12.6, 6.4), facecolor="white")
    draw(fig, gridspec.GridSpec(1, 1, figure=fig)[0], c)

    out = os.path.join(PAPER_DIR, "figures", "F9_clusters_v7")
    fig.savefig(out + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(out + ".pdf", bbox_inches="tight")

    snn = series[0]
    print(f"SNN {WINDOW} {STATION}: {int(snn.sum())} detections, max {int(snn.max())}/h; "
          f"{len(hi_days)} high-activity days (>= {HI_THR}/day, "
          f"{(snn_d < HI_THR).mean():.0%} of days below): "
          f"{', '.join(hi_days.strftime('%d %b'))}")
    for (label, _, _), n_h in zip(ROWS, series):
        r_h = np.corrcoef(snn, n_h)[0, 1]
        n_d = n_h.resample("D").sum()
        r_d = np.corrcoef(snn_d, n_d)[0, 1]
        print(f"{label.splitlines()[0]}: {int(n_h.sum())} total, max {int(n_h.max())}/h, "
              f"r hourly {r_h:.2f}, r daily {r_d:.2f}, share on high-activity days "
              f"{n_d[hi_days].sum() / n_d.sum():.0%} ({len(hi_days) / len(n_d):.0%} of days), "
              f"Spearman daily to {ACTIVE_END} "
              f"{snn_d[:ACTIVE_END].corr(n_d[:ACTIVE_END], method='spearman'):.2f}")
    print(f"-> {out}.png/.pdf")


if __name__ == "__main__":
    main()
