"""Review PNGs WITH detector scores, for studying the SNN after labelling.

Same three panels as the blind label sheet (build_label_sheet.py / bench_days.save_review_png)
plus a fourth: the score of every 80 s window of the 9 SNN runs (W1/W2/W3 x seeds) over the
plotted span, with the 0.60 threshold. The title adds the median SNN score, the number of runs
>= 0.60, and the label if the day is labelled.

NOT BLIND: do not open a day's png_scored/ before that day's labels are done.

Writes  results/labelling/<day>/png_scored/   (same file names as png/)
Usage   python scripts/build_scored_pngs.py [day ...]     (sed env; default: all test days)
"""
import glob, os, sys

import numpy as np
import pandas as pd
from scipy.signal import sosfiltfilt, stft as scipy_stft

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_label_sheet as L    # noqa: E402  day_trace, paths, bench_days as L.B
B = L.B

SNN_THR = 0.60
W_COLOR = {"W1": "tab:blue", "W2": "tab:orange", "W3": "tab:green"}
PRE_S = POST_S = 20.0


def load_snn(day):
    """{(window, seed): timeline of the day}, scored windows only. Outside the test days
    only the season seed-1 runs exist."""
    out = {}
    for p in [p for p in L.timeline_paths([day]) if "fm_timelines" not in p]:
        w, s = p.split(os.sep)[-3:-1]
        t = pd.read_csv(p).dropna(subset=["score"])
        t = t[t.day == day].copy()
        t["ts"] = pd.to_datetime(t.time, utc=True).astype("int64") / 1e9
        out[(w, s)] = t
    return out


def render(data2, t0, r, snn, title, out_path):
    on_ts, off_ts = B._ts(r.t_on_utc), B._ts(r.t_off_utc)
    dur_s = off_ts - on_ts
    on = int(round((on_ts - float(t0.timestamp)) * B.FS))
    w0 = max(0, on - int(PRE_S * B.FS))
    w1 = min(len(data2), on + int((dur_s + POST_S) * B.FS))
    raw = np.asarray(data2[w0:w1], dtype=float)
    filt = sosfiltfilt(B._BP_REVIEW, raw)
    tsec = (np.arange(w0, w1) - on) / B.FS
    snr, ev_dur, t_on, t_off, env = B.envelope_snr_dur(filt)
    f, _, Zxx = scipy_stft(raw, **B._STFT)
    S = 20.0 * np.log10(np.abs(Zxx) + 1e-10)
    fmask = f <= 60.0

    fig = plt.figure(figsize=(8.5, 7.6))
    gs = fig.add_gridspec(4, 2, width_ratios=[40, 1], height_ratios=[1.0, 1.0, 1.6, 1.1],
                          hspace=0.16, wspace=0.03)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[1, 0], sharex=ax0)
    ax2 = fig.add_subplot(gs[2, 0], sharex=ax0)
    ax3 = fig.add_subplot(gs[3, 0], sharex=ax0)
    cax = fig.add_subplot(gs[2, 1])

    ax0.plot(tsec, raw, lw=0.5, color="0.4")
    ax0.set_title(f"{title}  |  SNR {snr:.0f}x  |  5-95% dur {ev_dur:.0f} s", fontsize=8)
    ax0.set_ylabel("counts\n(raw, 2 Hz HP)", fontsize=7)
    ax1.plot(tsec, filt, lw=0.5, color="k")
    ax1.plot(tsec, env, lw=0.6, color="tab:orange", alpha=0.85)
    ax1.set_ylabel("counts\n(10-50 Hz)", fontsize=7)
    im = ax2.imshow(S[fmask], origin="lower", aspect="auto",
                    extent=[tsec[0], tsec[-1], float(f[fmask][0]), float(f[fmask][-1])], cmap="viridis")
    for fb in (10, 50):
        ax2.axhline(fb, color="w", ls="--", lw=0.4, alpha=0.55)
    ax2.set_ylabel("freq (Hz)", fontsize=7)

    # score panel: each 80 s window drawn as a bar over the span it covers, one row per run
    lo, hi = on_ts - PRE_S - L.CROP_S, off_ts + POST_S
    for (w, s), t in snn.items():
        m = (t.station == r.station) & (t.ts >= lo) & (t.ts <= hi)
        for ts, sc in zip(t.ts[m], t.score[m]):
            x0 = ts - on_ts
            ax3.plot([x0, x0 + L.CROP_S], [sc, sc], color=W_COLOR[w], lw=1.6, alpha=0.75,
                     solid_capstyle="butt")
    ax3.axhline(SNN_THR, color="k", ls="--", lw=0.7)
    ax3.set_ylim(0, 1.02)
    ax3.set_ylabel("SNN score\n(80 s windows)", fontsize=7)
    ax3.set_xlabel("s from detection start", fontsize=7)
    for w, c in W_COLOR.items():
        ax3.plot([], [], color=c, lw=1.6, label=w)
    ax3.legend(fontsize=6, loc="lower right", ncol=3, frameon=False)

    for ax in (ax0, ax1, ax2, ax3):
        ax.tick_params(labelsize=6, labelbottom=(ax is ax3))
        ax.axvline(0.0, color="lime", lw=1.0)
        ax.axvline(dur_s, color="red", lw=1.0)
        if t_on is not None and ax is not ax3:
            ax.axvline(tsec[0] + t_on, color="red", ls=":", lw=0.7)
            ax.axvline(tsec[0] + t_off, color="red", ls=":", lw=0.7)
    ax3.set_xlim(tsec[0], tsec[-1])

    cb = fig.colorbar(im, cax=cax)
    cb.set_label("dB", fontsize=6)
    cb.ax.tick_params(labelsize=5)
    fig.savefig(out_path, dpi=90, bbox_inches="tight")
    plt.close(fig)


def main(days):
    for day in days:
        sheet = pd.read_excel(os.path.join(L.OUT_DIR, day, f"labeling_{day}.xlsx"))
        out_dir = os.path.join(L.OUT_DIR, day, "png_scored")
        os.makedirs(out_dir, exist_ok=True)
        snn = load_snn(day)
        for sta in L.STATIONS:
            tr = L.day_trace(sta, day)
            data2, t0 = tr.data.astype(float), tr.stats.starttime
            for r in sheet[sheet.station == sta].itertuples():
                on, off = B._ts(r.t_on_utc), B._ts(r.t_off_utc) - L.CROP_S
                sc = [t.score[(t.station == sta) & (t.ts >= on) & (t.ts <= off)].max() for t in snn.values()]
                sc = np.array(sc, dtype=float)
                title = (f"#{r.rank} {sta} {r.t_on_utc}  |  amp {r.peak_amp:.0f}  |  "
                         f"SNN median {np.nanmedian(sc):.2f}, {int((sc >= SNN_THR).sum())}/{len(sc)} runs >= {SNN_THR}")
                if isinstance(r.label, str) and r.label.strip():
                    title += f"  |  label: {r.label.strip()}"
                render(data2, t0, r, snn, title, os.path.join(out_dir, os.path.basename(r.png_path)))
            del data2, tr
        print(f"{day}: {len(sheet)} PNGs -> {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1:] or L.DAYS)
