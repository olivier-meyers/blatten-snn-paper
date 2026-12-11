"""Figure 9 (outline): season activity against Anne's clusters, with the diurnal cycle of the other
methods folded into the time-of-day panel (Anne's comment, user 2026-11-12: F8 into F9).

a)-c) the BLA01 rows of scripts/fig9_anne_clusters.py (v7): SNN W2, USL big, USL small, each with
      its time-of-day share on the right (as Anne's Fig. 2b, c);
in the a) share panel, thin lines add SNN W1, SNN W3 and STA/LTA (tuned) at BLA01, same quantity
(share of the catalogue's detections per UTC hour, 13 Aug - 12 Dec), colours and markers of F8.
SNN W2 is the bars only, so it is not drawn twice. Absolute rates and BLA02 stay in F8
(scripts/fig8_diurnal.py), which goes to the appendix.
v1 (F9_clusters_diurnal_v1.*) had the two F8 station panels as d), e) below; the user found them
too much and W2 drawn twice (2026-11-13).
The rows are drawn by the draw() function of fig9_anne_clusters.py, so the separate figure and this
one cannot drift apart.

v6 (user, 2026-12-03): v5 with all text one size, 8 pt at the 17 cm print width
(scripts/paper_text.py); share panels wider (0.25), panel letters left of the y labels, STA/LTA
label above the bars, share ticks every 2 %; v5 kept.
v7 (user, 2026-12-03): v6 with panel letters 10 pt bold and "sunrise", "sunset" above the top share
panel; v6 kept.
v8 (user, 2026-12-03): in v7 the 10 pt letters overlapped the two-line y labels; letters now placed
from the measured y-label extent, a fixed gap left of the leftmost label; v7 kept.

v11 (user, 2026-12-03): the three time-series rows share one y range; v10 kept.
v12 (user, 2026-12-10, Dario's comment): v11 with the SNN active-day bands yellow instead of grey,
     which clashed with the grey hourly counts; v11 kept.

Writes  figures/F9_clusters_diurnal_<version>.png and .pdf (latest: v12)
Usage   python scripts/fig89_clusters_diurnal.py   (sed env)
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec
from matplotlib.ticker import MultipleLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig8_diurnal as f8  # noqa: E402
import fig9_anne_clusters as f9  # noqa: E402
from fig7_season_timeline import START, load  # noqa: E402
from paper_text import print_size  # noqa: E402

PAPER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# version: (F8 catalogues drawn next to the W2 bars, output name); v2 had markers on the lines
VERSIONS = {"v3": (["W1", "W3", "STALTA"], "F9_clusters_diurnal_v3"),   # same lines, no markers
            "v4": (["STALTA"], "F9_clusters_diurnal_v4"),               # STA/LTA only, direct label
            "v5": (["STALTA"], "F9_clusters_diurnal_v5"),               # v4, legend above a, 'active days'
            "v6": (["STALTA"], "F9_clusters_diurnal_v6"),               # v5, 8 pt text
            "v7": (["STALTA"], "F9_clusters_diurnal_v7"),               # v6, 10 pt letters, sun labels above
            "v8": (["STALTA"], "F9_clusters_diurnal_v8"),              # v7, letters clear of the y labels
            "v9": (["STALTA"], "F9_clusters_diurnal_v9"),               # v8 at the 15.25 cm text column
            "v10": (["STALTA"], "F9_clusters_diurnal_v10"),             # v9, sunrise/sunset in the bottom share panel
            "v11": (["STALTA"], "F9_clusters_diurnal_v11"),             # v10, rows a-c on one y range
            "v12": (["STALTA"], "F9_clusters_diurnal_v12")}             # v11, yellow active-day bands
LEGEND_ABOVE = {"v12", "v11", "v10", "v5", "v6", "v7", "v8", "v9"}
PRINT_SIZE = {"v12", "v11", "v10", "v6", "v7", "v8", "v9"}
SUN_ABOVE = {"v7", "v8", "v9"}
SUN_BOTTOM = {"v12", "v11", "v10"}
LETTER_CLEAR = {"v12", "v11", "v10", "v8", "v9"}


def share(cat):
    """Share [%] of the catalogue's BLA01 detections per UTC onset hour, over the F9 period."""
    d = load(cat)
    t = d.t_on[(d.station == f9.STATION) & (d.t_on >= START) & (d.t_on < pd.Timestamp(f9.END) + pd.Timedelta(days=1))]
    n = t.dt.hour.value_counts().reindex(range(24), fill_value=0).to_numpy()
    return 100 * n / n.sum()


def main(version):
    extra, name = VERSIONS[version]
    single = len(extra) == 1
    fig = plt.figure(figsize=(12.6, 6.4), facecolor="white")
    c = f9.compute()
    axes, hax = f9.draw(fig, gridspec.GridSpec(1, 1, figure=fig, top=0.9)[0], c, letters="abc",
                        share_width=(0.25 if version in PRINT_SIZE else 0.17) if single else 0.24,
                        legend_above=version in LEGEND_ABOVE, same_y=version in ("v11", "v12"),
                        **(dict(band_color="#f2b400", band_alpha=0.22) if version == "v12" else {}))

    hx = hax[0]
    w2 = share(f9.WINDOW)
    hx.containers[0].set_label(f8.CATS[f9.WINDOW][0])
    if not single:   # lighter bars so the W3 line reads against the same violet
        for bar in hx.containers[0]:
            bar.set_alpha(0.5)
    top = hx.get_ylim()[1]
    for cat in extra:
        lab, col, _ = f8.CATS[cat]
        s = share(cat)
        if single:   # step line along the bar tops, labelled in its own colour
            hx.stairs(s, np.arange(25), color=col, lw=1.3, zorder=5, baseline=None)
            y = 5.0 if version in PRINT_SIZE else s[:3].max() + 0.25   # v6: clear of the bars at 8 pt
            hx.text(0.4, y, lab.split(" (")[0], color=col, fontsize=7.6, ha="left",
                    va="bottom", fontweight="bold")
        else:
            hx.plot(np.arange(24) + 0.5, s, color=col, lw=1.1, zorder=5, label=lab)
        top = max(top, s.max() * 1.12)
        print(f"{lab}: max {s.max():.1f} % (h{s.argmax():02d}), min {s.min():.1f} % (h{s.argmin():02d}), "
              f"max |diff| to {f9.WINDOW} {np.abs(s - w2).max():.1f} points")
    hx.set_ylim(0, top)
    if not single:
        handles, labels = hx.get_legend_handles_labels()
        order = sorted(range(len(labels)), key=lambda i: labels[i] != f8.CATS[f9.WINDOW][0])   # bars first
        hx.legend([handles[i] for i in order], [labels[i] for i in order], fontsize=7.6, loc="lower center",
                  bbox_to_anchor=(0.5, 1.02), ncol=2, framealpha=0.93, facecolor="white", edgecolor="0.8",
                  handlelength=1.8, columnspacing=1.0, borderaxespad=0)

    if version in PRINT_SIZE:
        hx.yaxis.set_major_locator(MultipleLocator(2))
        for ax in axes:   # letters left of the two-line y labels
            for t in ax.texts:
                if t.get_text() in ("a)", "b)", "c)"):
                    t.set_position((-0.105, 1.0)); t.set_ha("right")
        if version in SUN_ABOVE:   # sunrise/sunset above the a) share panel
            for t in hx.texts:
                if t.get_text() in ("sunrise", "sunset"):
                    t.set_y(1.02); t.set_va("bottom")
        if version in SUN_BOTTOM:   # sunrise/sunset in the free top of the bottom share panel (user 2026-12-03)
            for t in list(hx.texts):
                if t.get_text() in ("sunrise", "sunset"):
                    hax[-1].text(t.get_position()[0], 0.97, t.get_text(), transform=hax[-1].get_xaxis_transform(),
                                 ha="center", va="top", fontsize=7, color="0.45")
                    t.remove()
        print_size(fig, letter_pt=8.0 if version == "v6" else 10.0)
        if version in LETTER_CLEAR:   # letters a fixed gap left of the leftmost y label, re-sized after
            for _ in range(2):
                fig.canvas.draw()
                r = fig.canvas.get_renderer()
                x0 = min(ax.yaxis.label.get_window_extent(r).x0 for ax in axes)
                for ax in axes:
                    xa = ax.transAxes.inverted().transform((x0 - 4 * fig.dpi / 72, 0))[0]
                    for t in ax.texts:
                        if t.get_text() in ("a)", "b)", "c)"):
                            t.set_position((xa, 1.0)); t.set_ha("right")
                print_size(fig)
    out = os.path.join(PAPER_DIR, "figures", name)
    fig.savefig(out + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(out + ".pdf", bbox_inches="tight")
    print("wrote", out + ".png/.pdf")


if __name__ == "__main__":
    for v in sys.argv[1:] or VERSIONS:
        main(v)
