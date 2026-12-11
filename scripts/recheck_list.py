"""Re-check list of possible labelling slips for one labelled day.

Two kinds of rule, kept apart in the `source` column:
  criteria   detector-independent: `correct` with a 5-95% duration < 10 s (criterion 4), the
             same signal labelled differently on BLA01 and BLA02, `correct` while the SED
             catalogue has an earthquake arriving in the window
  detectors  strong disagreement with the detectors: `incorrect` with >= 7/9 SNN runs over
             0.60, or `correct` with 0/9 SNN runs and no STA/LTA trigger
Re-checking only the `detectors` rows pulls the labels towards the detectors; fix those only
when the PNG clearly breaks the criteria.

Writes  results/labelling/<day>/recheck_<day>.xlsx   (new_label column to fill)
Usage   python scripts/recheck_list.py <day>        (sed env)
"""
import glob, os, sys

import numpy as np
import pandas as pd
from scipy.signal import sosfiltfilt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_label_sheet as L    # noqa: E402
B = L.B

MIN_DUR_S, SNN_THR, VOTES_HI = 10.0, 0.60, 7


def main(day):
    lab = pd.read_excel(os.path.join(L.OUT_DIR, day, f"labeling_{day}.xlsx"))
    lab["label"] = lab.label.astype(str).str.strip().str.lower()
    lab["on"], lab["off"] = lab.t_on_utc.map(B._ts), lab.t_off_utc.map(B._ts)

    # 5-95% duration, computed on the same span and filter as the review PNG title
    dur = pd.Series(np.nan, index=lab.index)
    for sta in L.STATIONS:
        tr = L.day_trace(sta, day)
        data2, t0 = tr.data.astype(float), float(tr.stats.starttime.timestamp)
        for i, r in lab[lab.station == sta].iterrows():
            a = max(0, int(round((r.on - t0 - 20) * B.FS)))
            b = int(round((r.off - t0 + 20) * B.FS))
            dur[i] = B.envelope_snr_dur(sosfiltfilt(B._BP_REVIEW, data2[a:b]))[1]
    lab["dur_5_95_s"] = dur.round(0)

    votes = np.zeros(len(lab), int)
    for p in glob.glob(os.path.join(L.DET_DIR, "windows_*", "W*", "seed*", "timelines.csv")):
        t = pd.read_csv(p).dropna(subset=["score"])
        t = t[t.day == day]
        ts = pd.to_datetime(t.time, utc=True).astype("int64") / 1e9
        votes += [int((t.score[(t.station == r.station) & (ts >= r.on) & (ts <= r.off - L.CROP_S)]
                       >= SNN_THR).any()) for r in lab.itertuples()]
    lab["snn_runs_over_thr"] = votes
    st = pd.read_csv(os.path.join(L.DET_DIR, "stalta", "stalta_detections.csv"))
    st = st[st.day == day]
    sts = pd.to_datetime(st.time, utc=True).astype("int64") / 1e9
    lab["stalta_trigger"] = [bool(((st.station == r.station) & (sts >= r.on) & (sts <= r.off)).any())
                             for r in lab.itertuples()]

    rows = []
    def flag(i, source, why):
        rows.append({**lab.loc[i].to_dict(), "source": source, "why": why})

    for i in lab.index[(lab.label == "correct") & (lab.dur_5_95_s < MIN_DUR_S)]:
        flag(i, "criteria", f"correct, but 5-95% duration {lab.dur_5_95_s[i]:.0f} s < {MIN_DUR_S:.0f} s")
    one, two = lab[lab.station == "BLA01"], lab[lab.station == "BLA02"]
    for i, a in one.iterrows():
        for j, b in two[(two.on <= a.off) & (two.off >= a.on)].iterrows():
            if a.label != b.label:
                why = f"BLA01 #{a['rank']} {a.label} vs BLA02 #{b['rank']} {b.label}, same time"
                flag(i, "criteria", why); flag(j, "criteria", why)
    for i in lab.index[(lab.label == "correct") & (lab.eq_flag == True)]:  # noqa: E712
        flag(i, "criteria", f"correct, but catalogue M{lab.eq_mag[i]:.1f} {lab.eq_type[i]} "
                            f"at {lab.eq_dist_km[i]:.0f} km arrives in the window")
    for i in lab.index[(lab.label == "incorrect") & (lab.snn_runs_over_thr >= VOTES_HI)]:
        flag(i, "detectors", f"incorrect, but {lab.snn_runs_over_thr[i]}/9 SNN runs >= {SNN_THR}")
    for i in lab.index[(lab.label == "correct") & (lab.snn_runs_over_thr == 0) & ~lab.stalta_trigger]:
        flag(i, "detectors", "correct, but 0/9 SNN runs and no STA/LTA trigger")

    out = pd.DataFrame(rows)
    out = (out.groupby("rank", as_index=False)
              .agg({**{c: "first" for c in out.columns if c not in ("rank", "why", "source")},
                    "source": lambda s: " + ".join(sorted(set(s))), "why": "; ".join})
              .sort_values(["source", "rank"]))
    out["new_label"] = ""
    cols = ["rank", "station", "t_on_utc", "peak_amp", "dur_5_95_s", "label", "notes", "source", "why",
            "snn_runs_over_thr", "stalta_trigger", "png_path", "new_label"]
    path = os.path.join(L.OUT_DIR, day, f"recheck_{day}.xlsx")
    B.safe_to_excel(out[cols], path)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    print(out[cols[:9]].to_string(index=False))
    print(f"{len(out)} rows -> {path}")


if __name__ == "__main__":
    main(sys.argv[1])
