"""Review PNGs for the 24 field-logged rockfalls of 11 Sep 2025, one per event and station.

Panels as build_scored_pngs.py (raw 2 Hz HP trace, 5-80 Hz trace (was 10-50 Hz + envelope), STFT of the 5-80 Hz trace, score of every
80 s window), but the score panel shows the SNN W3 seed-1 season run only, with the station's
operating threshold, and the title carries the field log entry and the result from
field_events_W3_scores.xlsx (scripts/field_visit_overlap.py).

Time axis: seconds from the logged start (CEST - 2 h = UTC). Shaded band = logged start - 10 s to
(end or start) + 10 s, the interval used for matching.

Writes  results/field_visit_2025-09-11/png_5-80Hz/e<NN>_<HHMMSS CEST>_<station>.png
Usage   python scripts/field_visit_pngs.py   (sed env, ~1 min)
"""
import datetime as dt
import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, stft as scipy_stft

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_label_sheet as L    # noqa: E402
B = L.B

DAY = "2025-09-11"
BASE = L.PAPER_DIR
FV_DIR = os.path.join(BASE, "results", "field_visit_2025-09-11")
XLSX = os.path.join(FV_DIR, "field_events_W3_scores.xlsx")
TL = os.path.join(BASE, "results", "catalogue", "windows_22_10_2026_1159", "W3", "seed1", "timelines.csv")
OP = os.path.join(BASE, "results", "catalogues", "operating_points.csv")
OUT_DIR = os.path.join(FV_DIR, "png_5-80Hz")
EMAIL_DIR = os.path.join(FV_DIR, "email_2026-12-04")
EMAIL = ["e05_114308_BLA02", "e14_123024_BLA01", "e21_131745_BLA01",
         "e10_120728_BLA01", "e20_131020_BLA02", "e12_122043_BLA02"]
BP = (5.0, 80.0)
_SOS = butter(2, BP, btype="bandpass", fs=B.FS, output="sos")
PRE_S, POST_S, TOL_S = 60.0, 120.0, 10.0

# the field log's umlauts were lost before we got it; repaired for display only
FIX = {"gr�sser": "grösser", "h�rr": "hörr", "l�nger": "länger", "L�nger": "Länger",
       "l�st": "löst", "�ber": "über", "Ger�usch": "Geräusch", "schl�ge": "schläge",
       "abgelasse": "abgelassen"}


def fix(s):
    s = "" if pd.isna(s) else str(s).strip()
    for k, v in FIX.items():
        s = s.replace(k, v)
    return s.replace("�", "?")


def ts(t):
    return pd.Timestamp(t).timestamp()


def render(data, t0, sta, ev, tl, thr, title, out_path):
    start = ts(f"{DAY} {ev['UTC start']}+00:00")
    end = ts(f"{DAY} {ev['UTC end']}+00:00") if isinstance(ev["UTC end"], str) and ev["UTC end"] else start
    i0 = int(round((start - PRE_S - float(t0.timestamp)) * B.FS))
    i1 = int(round((end + POST_S - float(t0.timestamp)) * B.FS))
    raw = np.asarray(data[i0:i1], dtype=float)
    filt = sosfiltfilt(_SOS, raw)
    tsec = np.arange(len(raw)) / B.FS - PRE_S
    f, _, Z = scipy_stft(filt, **B._STFT)
    S = 20.0 * np.log10(np.abs(Z) + 1e-10)
    fm = (f >= BP[0]) & (f <= BP[1])

    fig = plt.figure(figsize=(8.5, 8.0))
    gs = fig.add_gridspec(4, 2, width_ratios=[40, 1], height_ratios=[1.0, 1.0, 1.6, 1.1],
                          hspace=0.16, wspace=0.03)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[1, 0], sharex=ax0)
    ax2 = fig.add_subplot(gs[2, 0], sharex=ax0)
    ax3 = fig.add_subplot(gs[3, 0], sharex=ax0)
    cax = fig.add_subplot(gs[2, 1])

    ax0.plot(tsec, raw, lw=0.5, color="0.4")
    ax0.set_title(title, fontsize=7.5, loc="left")
    ax0.set_ylabel("counts\n(raw, 2 Hz HP)", fontsize=7)
    ax1.plot(tsec, filt, lw=0.5, color="k")
    ax1.set_ylabel("counts\n(5-80 Hz)", fontsize=7)
    im = ax2.imshow(S[fm], origin="lower", aspect="auto",
                    extent=[tsec[0], tsec[-1], float(f[fm][0]), float(f[fm][-1])], cmap="viridis")
    ax2.set_ylabel("freq (Hz)", fontsize=7)

    m = (tl.station == sta) & (tl.ts >= start - PRE_S - L.CROP_S) & (tl.ts <= end + POST_S)
    for wts, sc, amp in zip(tl.ts[m], tl.score[m], tl.amp[m]):
        ax3.plot([wts - start, wts - start + L.CROP_S], [sc, sc], color="tab:green", lw=1.8,
                 alpha=0.8 if amp >= L.AMP_GATE else 0.25, solid_capstyle="butt")
    ax3.axhline(thr, color="k", ls="--", lw=0.7)
    ax3.text(tsec[-1], thr + 0.02, f"W3 threshold {thr:.2f}", fontsize=6, ha="right", va="bottom")
    ax3.set_ylim(0, 1.02)
    ax3.set_ylabel("SNN W3 score\n(80 s windows)", fontsize=7)
    ax3.set_xlabel("s from logged start (UTC = CEST - 2 h)", fontsize=7)

    for ax in (ax0, ax1, ax2, ax3):
        ax.tick_params(labelsize=6, labelbottom=(ax is ax3))
        ax.axvspan(-TOL_S, end - start + TOL_S, color="red", alpha=0.12, lw=0)
        ax.axvline(0.0, color="red", lw=0.9)
        if end > start:
            ax.axvline(end - start, color="red", lw=0.9, ls="--")
    ax3.set_xlim(tsec[0], tsec[-1])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("dB", fontsize=6)
    cb.ax.tick_params(labelsize=5)
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    ev = pd.read_excel(XLSX, dtype={"UTC start": str, "UTC end": str})
    ev = ev[ev["In the 24 rockfalls"] == "yes"].reset_index(drop=True)
    tl = pd.read_csv(TL)
    tl = tl[tl.day == DAY].dropna(subset=["score"]).copy()
    tl["ts"] = pd.to_datetime(tl.time, utc=True).astype("int64") / 1e9
    op = pd.read_csv(OP)
    os.makedirs(OUT_DIR, exist_ok=True)
    for sta in L.STATIONS:
        tr = L.day_trace(sta, DAY)
        data, t0 = tr.data.astype(float), tr.stats.starttime
        thr = float(op[(op.run == "SNN_W3_seed1") & (op.station == sta)].thr_used.iloc[0])
        for i, e in ev.iterrows():
            cest = e["Time Start (CEST)"]
            cest = cest.strftime("%H:%M:%S") if isinstance(cest, dt.time) else str(cest)
            end_cest = e["Time End (CEST)"]
            span = cest + (f" to {end_cest.strftime('%H:%M:%S')}" if isinstance(end_cest, dt.time) else "")
            sc = e[f"{sta} W3 max score"]
            sc = "not scored" if pd.isna(sc) else f"{sc:.3f}"
            title = (f"E{i + 1:02d}  {sta}  {DAY}  {span} CEST ({e['UTC start']} UTC)\n"
                     f"Field log: region {fix(e['Region']) or 'n/a'}  |  Trillium: {fix(e['Visible in TrilliumCompact signal']) or 'n/a'}"
                     f"  |  uncertainty {fix(e['Uncertainty'])}\n"
                     f"\"{fix(e['Descritpion']) or '(no description)'}\"\n"
                     f"W3 max score in band: {sc}  |  detected: {e[f'{sta} detected']}  |  {e[f'{sta} status']}")
            name = f"e{i + 1:02d}_{cest.replace(':', '')}_{sta}.png"
            render(data, t0, sta, e, tl, thr, title, os.path.join(OUT_DIR, name))
        del data, tr
    print(f"{2 * len(ev)} PNGs -> {OUT_DIR}")
    import shutil
    os.makedirs(EMAIL_DIR, exist_ok=True)
    for n in EMAIL:
        shutil.copy2(os.path.join(OUT_DIR, n + ".png"), EMAIL_DIR)
    print(f"{len(EMAIL)} PNGs -> {EMAIL_DIR}")


if __name__ == "__main__":
    main()
