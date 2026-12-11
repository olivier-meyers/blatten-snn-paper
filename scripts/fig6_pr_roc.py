"""Figure 6 (outline): precision-recall on all 7 labelled days, >= 200 counts; ROC in the appendix.

Update of thesis Fig 29 (sweeeeeep/combined_pr_summary.ipynb), whose styling it keeps: no grid,
iso-F1 guides in place of a grid, threshold-coloured curve points on a monochrome ramp of the
method colour with one colorbar per method, framed legend, bold panel letters. Unlike the thesis,
every swept point with at least one correct detection is drawn (no `usable()` display rules;
v8 drew every point with at least one detection, which put STA/LTA BLA01 at (0, 0)).

Days: 5-7 Sep 2025 (tuning) + 17, 27, 30 Sep and 23 Oct (held out), pooled; all data from
scripts/pooled_eval.py. Columns: BLA01, BLA02. Curves: SNN W1, W2, W3 (per station the seed with
the median 7-day F1, matching the median reported in the tables), frozen FM (W3 bank), tuned
STA/LTA. The SNN windows share the violet threshold ramp for their points; the lines are solid,
one violet shade per window, and each window has its own operating-point marker. Lines, points
and markers are thinner than the thesis.
v8 (figure plan 2026-11-10): the PR row is F6, the ROC row a separate appendix figure.
F6, PR (event level): the overlap scorer of scripts/threshold_sweep.py at each run's frozen
  amp gate, the threshold swept over every distinct window score (SNN, FM) or the thr_on grid
  (tuned geometry). The large marker is the FROZEN 5-7 Sep operating point scored on all 7 days,
  so it need not sit on the 7-day F1 maximum.
Appendix, ROC (candidate level): each labelled candidate is one item (correct = positive,
  incorrect/unclear = negative); SNN, FM: max window score; STA/LTA: the highest thr_on at which
  the tuned pipeline still detects the candidate, so the ROC shows the same detector as the PR row.

v10 (user, 2026-12-03): PR figure only, all text one size, 8 pt at the 17 cm print width
  (scripts/paper_text.py); v9 kept.
v11 / ROC v2 (user, 2026-12-03): panel letters 10 pt bold; the ROC (supplement S2) gets the same
  8 pt text; v10 and ROC v1 kept.
v12 / ROC v3 (user, 2026-12-03): the 10 pt letters overlapped the frame corner and the "1.0" tick
  label; letters now sit left of the corner on the title baseline; v11 and ROC v2 kept.

Writes  figures/F6_pr_v12.png and .pdf, figures/appendix/FA_roc_v3.png and .pdf
Usage   python scripts/fig6_pr_roc.py   (sed env; after scripts/pooled_eval.py)
"""
import os, sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import threshold_sweep as T    # noqa: E402
import pooled_eval as P        # noqa: E402
from paper_text import print_size  # noqa: E402

PAPER_DIR = T.PAPER_DIR
WINDOWS = ["W1", "W2", "W3"]
FM_RUN = "FM_W3"
METHODS = ["SNN", "STA/LTA", "FM"]
STATION_ELEV = {"BLA01": 2985, "BLA02": 2613}   # m a.s.l., thesis panel titles
N_SCATTER = 60                                   # thesis `thin()`
# thesis palette and line weights (combined_pr_summary `config`)
STYLE = {
    "SNN":     dict(color="#6B5B95", lw=1.3, zorder=5, marker="o"),
    "STA/LTA": dict(color="#4E7C7C", lw=1.1, zorder=4, marker="s"),
    "FM":      dict(color="#B8860B", lw=1.1, zorder=3, marker="D"),
}
DOT_S, OP_S = 7, 55     # threshold points and operating-point markers (thinner than the thesis 15 / 85)
# SNN windows: solid lines, one violet shade per window (light = least training data) and their
# own operating-point marker; the curve points keep the shared SNN threshold ramp
SNN_WIN_STYLE = {"W1": dict(color="#A898D0", marker="^"),
                 "W2": dict(color="#6B5B95", marker="v"),
                 "W3": dict(color="#3B2E66", marker="o")}
CBAR_LABEL = {"SNN": "SNN threshold", "STA/LTA": "STA/LTA thr_on", "FM": "FM threshold"}
# colorbar range = the swept threshold range rounded out, so both ends of each bar carry a tick
CBAR_TICKS = {"SNN": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
              "STA/LTA": [2.5, 4, 6, 8, 10, 12],
              "FM": [0.90, 0.92, 0.94, 0.96, 0.98]}
CBAR_FMT = {"SNN": "{:.1f}", "STA/LTA": "{:g}", "FM": "{:.2f}"}


# =============================================================================
# curves
# =============================================================================

def thin(c, n=N_SCATTER):
    """thesis `thin()`: ~n points evenly spaced along the curve in (R, P)."""
    if len(c) <= n:
        return c
    r, p = c.R.values, c.P.values
    d = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(r), np.diff(p)))])
    if d[-1] <= 0:
        return c.iloc[np.unique(np.linspace(0, len(c) - 1, n).round().astype(int))]
    return c.iloc[np.unique(np.abs(d[:, None] - np.linspace(0, d[-1], n)[None, :]).argmin(axis=0))]


def roc(s, y):
    """ROC points over every distinct score, plus AUC (ties count half, as evaluate_labels.auc)."""
    thr = np.r_[np.inf, np.unique(s)[::-1]]
    tpr = np.array([(s[y] >= t).mean() for t in thr])
    fpr = np.array([(s[~y] >= t).mean() for t in thr])
    p, n = s[y], s[~y]
    a = ((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n))
    return np.r_[fpr, 1.0], np.r_[tpr, 1.0], a


def _mix(c, other, f):
    return tuple(np.array(to_rgb(c)) * (1 - f) + np.array(to_rgb(other)) * f)


# =============================================================================
# figure
# =============================================================================

def main():
    fp, pr, cand = P.load()
    fp = fp[fp.set == "all"]
    ops = {(r.run, r.station): r for r in fp.itertuples()}
    cand["y"] = cand.label.str.strip().str.lower() == "correct"

    # curve list per station: (label, method, run, line colour, op marker)
    entries = {}
    for sta in T.STATIONS:
        e = []
        for w in WINDOWS:
            e.append((f"SNN {w}", "SNN", P.median_seed(fp, w, sta, "all")[0].run,
                      SNN_WIN_STYLE[w]["color"], SNN_WIN_STYLE[w]["marker"]))
        e += [("STA/LTA", "STA/LTA", "STALTA", STYLE["STA/LTA"]["color"], STYLE["STA/LTA"]["marker"]),
              ("FM", "FM", FM_RUN, STYLE["FM"]["color"], STYLE["FM"]["marker"])]
        entries[sta] = e

    curves = {}
    for sta in T.STATIONS:
        for label, meth, run, *_ in entries[sta]:
            c = pr[(pr.run == run) & (pr.station == sta) & (pr.set == "all")].sort_values("thr")
            # precision is undefined without detections (the scorer stores 0), and a threshold with
            # detections but no correct one sits at (0, 0) and draws a confusing line up the y axis
            # (v8, STA/LTA BLA01): only thresholds with at least one correct detection are curve points
            curves[(label, sta)] = c[c.tp > 0]

    cmaps, norms = {}, {}
    for meth in METHODS:
        base = STYLE[meth]["color"]
        cmaps[meth] = LinearSegmentedColormap.from_list(
            meth.replace("/", ""), [_mix(base, "white", 0.75), to_rgb(base), _mix(base, "black", 0.45)])
        vals = np.concatenate([curves[(label, sta)].thr.values for sta in T.STATIONS
                               for label, m, *_ in entries[sta] if m == meth])
        lo, hi = CBAR_TICKS[meth][0], CBAR_TICKS[meth][-1]
        assert lo <= vals.min() and vals.max() <= hi, f"{meth} thresholds outside the colorbar range"
        norms[meth] = Normalize(vmin=lo, vmax=hi)

    # panels near-square as in the thesis (5.1 x 4.2 in): a wide, short panel exaggerates recall
    # differences and flattens precision differences
    fig = plt.figure(figsize=(11.2, 6.0), facecolor="white")
    gs_pr = fig.add_gridspec(1, 2, left=0.075, right=0.985, top=0.94, bottom=0.27, wspace=0.22)   # v10: room for the 8 pt F1 labels
    gs_cb = fig.add_gridspec(1, 3, left=0.145, right=0.895, top=0.14, bottom=0.115, wspace=0.35)
    fig_roc = plt.figure(figsize=(11.2, 5.0), facecolor="white")
    gs_roc = fig_roc.add_gridspec(1, 2, left=0.075, right=0.985, top=0.92, bottom=0.1, wspace=0.12)
    ax_pr = [fig.add_subplot(gs_pr[0, i]) for i in range(2)]
    ax_roc = [fig_roc.add_subplot(gs_roc[0, i]) for i in range(2)]
    for ax in (ax_pr[1], ax_roc[1]):
        ax.tick_params(labelleft=False)

    rows = []
    for i, sta in enumerate(T.STATIONS):
        ax = ax_pr[i]
        # iso-F1 guides in place of a grid (thesis)
        # each arc starts where it crosses the top of the frame (P = 1.02) and is labelled just
        # outside the right edge
        for f in [0.4, 0.6, 0.8]:
            rr = np.linspace(f * 1.02 / (2 * 1.02 - f), 1.0, 400)
            pp = f * rr / (2 * rr - f)
            ax.plot(rr, pp, color="0.85", lw=0.8, zorder=1)
            ax.annotate(f"F1={f:g}", xy=(1.0, pp[-1]), xytext=(3, 0), textcoords="offset points",
                        fontsize=6.5, color="0.6", ha="left", va="center", annotation_clip=False)
        for label, meth, run, col, mk in entries[sta]:
            st, c = STYLE[meth], curves[(label, sta)]
            ax.plot(c.R, c.P, color=col, lw=st["lw"], alpha=0.45, zorder=st["zorder"], solid_capstyle="round")
            cs = thin(c)
            ax.scatter(cs.R, cs.P, c=cs.thr, cmap=cmaps[meth], norm=norms[meth], s=DOT_S, linewidths=0,
                       zorder=st["zorder"] + 1)
            o = ops[(run, sta)]
            ax.scatter([o.R], [o.P], marker=mk, s=OP_S, color=col, edgecolor="white", linewidths=1.0,
                       zorder=st["zorder"] + 3)
            ax.plot([], [], color=col, lw=st["lw"], marker=mk, markersize=5, markeredgecolor="white",
                    label=f"{label}, F1 {o.F1:.2f} (P {o.P:.2f}, R {o.R:.2f})")
        ax.set_title(f"{sta}, {STATION_ELEV[sta]} m   (n = {int(ops[('STALTA', sta)].n_cat)})", fontsize=12)
        ax.set_xlabel("Recall")
        ax.set_xlim(0, 1.0); ax.set_ylim(0, 1.02)
        ax.legend(fontsize=8.4, loc="lower left", framealpha=0.93, facecolor="white", edgecolor="0.8",
                  handlelength=3)
        # v12: letter left of the frame corner, on the title baseline, clear of the "1.0" tick label
        ax.annotate(f"{'ab'[i]})", xy=(0, 1), xycoords="axes fraction", xytext=(-2, 6),
                    textcoords="offset points", ha="right", va="baseline", fontsize=13,
                    fontweight="bold", color="0.18")

        ax = ax_roc[i]
        cs_ = cand[cand.station == sta]
        y = cs_.y.to_numpy()
        ax.plot([0, 1], [0, 1], color="0.85", lw=0.8, zorder=1)
        ax.annotate("chance", xy=(1.0, 1.0), xytext=(-2, -60),   # v2: below the curves at 8 pt
                    textcoords="offset points", fontsize=6.5,
                    color="0.6", ha="right")
        for label, meth, run, col, mk in entries[sta]:
            st = STYLE[meth]
            fpr, tpr, a = roc(cs_[run].to_numpy(), y)
            ax.plot(fpr, tpr, color=col, lw=st["lw"], zorder=st["zorder"], solid_capstyle="round",
                    label=f"{label}, AUC {a:.2f}")
            rows.append((sta, label, run, a))
        ax.set_title(f"{sta}, {STATION_ELEV[sta]} m   ({int(y.sum())} rockfalls, {int((~y).sum())} other)",
                     fontsize=12)
        ax.set_xlabel("False positive rate")
        ax.set_xlim(0, 1.0); ax.set_ylim(0, 1.02)
        ax.legend(fontsize=8.4, loc="lower right", framealpha=0.93, facecolor="white", edgecolor="0.8",
                  handlelength=3)
        # v12: letter left of the frame corner, on the title baseline, clear of the "1.0" tick label
        ax.annotate(f"{'ab'[i]})", xy=(0, 1), xycoords="axes fraction", xytext=(-2, 6),
                    textcoords="offset points", ha="right", va="baseline", fontsize=13,
                    fontweight="bold", color="0.18")
    ax_pr[0].set_ylabel("Precision")
    ax_roc[0].set_ylabel("True positive rate")

    # one horizontal colorbar per method (dark = strict), for the PR points
    for k, meth in enumerate(METHODS):
        cb = fig.colorbar(ScalarMappable(norm=norms[meth], cmap=cmaps[meth]), cax=fig.add_subplot(gs_cb[0, k]),
                          orientation="horizontal")
        cb.set_label(CBAR_LABEL[meth], fontsize=8.5)
        cb.set_ticks(CBAR_TICKS[meth], labels=[CBAR_FMT[meth].format(t) for t in CBAR_TICKS[meth]])
        cb.ax.tick_params(labelsize=7)

    print(pd.DataFrame(rows, columns=["station", "curve", "run", "AUC"]).round(3).to_string(index=False))
    print_size(fig)
    print_size(fig_roc)
    for f, name in ((fig, "F6_pr_v13"),(fig_roc, os.path.join("appendix", "FA_roc_v4"))):
        out = os.path.join(PAPER_DIR, "figures", name)
        f.savefig(out + ".png", dpi=300, bbox_inches="tight")
        f.savefig(out + ".pdf", bbox_inches="tight")
        print("wrote", out + ".png/.pdf")


if __name__ == "__main__":
    main()
