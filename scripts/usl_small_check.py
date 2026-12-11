"""Label sheet of USL small windows the SNN missed (Dario's comment on the draft, 2026-12-10).

USL small = Anne's cluster 7 (data/annes clusters/cluster_7_detections, start times of 120 s
windows on BLA01). A window counts as missed when it overlaps no BLA01 event of the SNN W2 seed-1
catalogue at the tuned operating point (results/catalogue_tuned, as F7 and F9). From the missed
windows N are drawn at random (fixed seed) and get the thesis three-panel review PNG
(bench_days.save_review_png, 20 s before and after the 120 s window, title without any score),
so the check is blind to the SNN as the other sheets are.

The sheet has the columns scripts/label_app.py reads; its `day` column holds the set name
(usl_small), so the app finds the folder; the real date is in t_on_utc. peak_amp = max |counts|
of the 2 Hz HP trace inside the window. Same labels and criteria as results/labelling.

Writes  results/labelling_usl_small/usl_small/labeling_usl_small.xlsx  and  png/
        (an existing sheet is never overwritten: labels are carried over by time)
Usage   python scripts/usl_small_check.py [N]     (sed env; default N = 50)
Label   python scripts/label_app.py usl_small --root results/labelling_usl_small
"""
import os
import sys

import numpy as np
import obspy
import pandas as pd
from obspy import UTCDateTime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_label_sheet as L                     # noqa: E402
from fig7_season_timeline import load, overlaps  # noqa: E402
B = L.B

SET = "usl_small"
ROOT = os.path.join(L.PAPER_DIR, "results", "labelling_usl_small")
CLUSTER = os.path.join(L.PAPER_DIR, "data", "annes clusters", "cluster_7_detections")
STATION, WINDOW, WIN_S, SEED = "BLA01", "W2", 120, 20261210
PAD_S = 20.0


def trace(t_on):
    """2 Hz HP trace (detect.fetch_trace processing) covering t_on - PAD .. t_on + WIN + PAD."""
    a, b = UTCDateTime(t_on) - PAD_S, UTCDateTime(t_on) + WIN_S + PAD_S
    h = UTCDateTime(a.year, a.month, a.day, a.hour)
    st = obspy.Stream()
    while h < b:
        st += L.cached_hour(STATION, h)
        h += 3600
    st.merge(method=1, fill_value=0)
    return st[0]


def main(n):
    win = pd.DataFrame({"t_on": pd.to_datetime(pd.read_csv(CLUSTER, header=None)[0])})
    win["t_off"] = win.t_on + pd.Timedelta(seconds=WIN_S)
    snn = load(WINDOW)
    snn = snn[snn.station == STATION]
    win["snn"] = overlaps(win, snn)
    miss = win[~win.snn]
    print(f"USL small: {len(win)} windows, {int(win.snn.sum())} overlap an SNN {WINDOW} {STATION} event, "
          f"{len(miss)} missed")
    pick = miss.sample(n=min(n, len(miss)), random_state=SEED).sort_values("t_on").reset_index(drop=True)
    print("picked per month:", pick.t_on.dt.strftime("%b").value_counts().reindex(
        ["Aug", "Sep", "Oct", "Nov", "Dec"], fill_value=0).to_dict())

    wdir = os.path.join(ROOT, SET)
    png_dir = os.path.join(wdir, "png")
    os.makedirs(png_dir, exist_ok=True)
    rows = []
    for k, r in pick.iterrows():
        on, off = r.t_on.strftime("%Y-%m-%dT%H:%M:%SZ"), r.t_off.strftime("%Y-%m-%dT%H:%M:%SZ")
        tr = trace(on)
        seg = tr.slice(UTCDateTime(on), UTCDateTime(off)).data.astype(float)
        amp = float(np.abs(seg).max()) if len(seg) else np.nan
        p = os.path.join(png_dir, f"u{k + 1:03d}_{STATION}_{on.replace(':', '-')}.png")
        if not os.path.exists(p):
            B.save_review_png(tr.data.astype(float), tr.stats.starttime, B._ts(on), float(WIN_S),
                              f"USL small #{k + 1} {STATION} {on}  |  max {amp:.0f} counts", p)
        rows.append({"rank": k + 1, "station": STATION, "day": SET, "time": on, "t_on_utc": on,
                     "t_off_utc": off, "peak_amp": round(amp, 1), "dur_s": float(WIN_S), "n_win": 1,
                     "png_path": p})
        print(f"  #{k + 1:2d} {on}  max {amp:7.0f}")

    cand = pd.DataFrame(rows)
    sheet_path = os.path.join(wdir, f"labeling_{SET}.xlsx")
    sheet, n_carried, n_todo, n_dropped = B.merge_verdicts(
        cand, sheet_path, key_cols=["station", "time"], keep_cols=("label", "n_rockfalls", "notes"))
    days = sorted(pick.t_on.dt.strftime("%Y-%m-%d").unique())
    sheet = L.eq_columns(sheet[L.COLS], L.fetch_eq(days))
    print(f"{len(sheet)} windows | eq-flagged {int(sheet.eq_flag.sum())} | labels carried {n_carried}, "
          f"blank {n_todo}" + (f" | !! {n_dropped} labelled rows dropped" if n_dropped else ""))
    B.safe_to_excel(sheet, sheet_path)
    print("   ->", sheet_path)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 50)
