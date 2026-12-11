"""Where do the season SNN models lose to STA/LTA on the test days? (sed env)

Each detector at its swept operating point (results/sweep/operating_points.csv: SNN fine optimum,
STA/LTA grid optimum), matched to the catalogue with the sweep scorer. Per station:
  events.csv      every `correct` candidate: found by each detector, peak amp, duration, max SNN score
  detections.csv  every SNN / STA/LTA detection: TP / FP, the candidate it overlaps (label, notes),
                  and for the SNN the peak-score window with the position of its largest
                  5-80 Hz sample (s from window start), to test whether false alarms are peaks in
                  the border of the 80 s window
Writes results/error_analysis/<station>/ and prints a summary.
Usage  python scripts/error_analysis.py [station ...]     (default BLA01)
"""
import os, sys

import numpy as np
import pandas as pd
from obspy.signal.trigger import classic_sta_lta
from scipy.signal import sosfiltfilt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import threshold_sweep as T    # noqa: E402

SNN_RUNS = {"W2": os.path.join(T.DET_DIR, "windows_22_10_2026_1159", "W2", "seed1", "timelines.csv"),
            "W3": os.path.join(T.DET_DIR, "windows_22_10_2026_1159", "W3", "seed1", "timelines.csv")}
OUT_DIR = os.path.join(T.PAPER_DIR, "results", "error_analysis")
BORDER_S = 20   # a peak this close to either window edge counts as "border"


def labelled():
    lab = pd.concat([pd.read_excel(os.path.join(T.LAB_DIR, d, f"labeling_{d}.xlsx")) for d in T.DAYS],
                    ignore_index=True)
    lab["label"] = lab.label.astype(str).str.strip().str.lower()
    lab["on"], lab["off"] = T._ts(lab.t_on_utc), T._ts(lab.t_off_utc)
    return lab


def overlapping(lab, on, off):
    """Candidate rows overlapping [on, off] (same 30 s margin as the scorer)."""
    m = (np.minimum(off, lab.off + T.MATCH_MARGIN_S) - np.maximum(on, lab.on - T.MATCH_MARGIN_S)) > 0
    return lab[m]


def peak_pos(traces, ts):
    """Position (s) of the largest 5-80 Hz sample in the 80 s window starting at ts."""
    for (data2, t0, ds) in traces:
        i0 = int(round((ts - t0) * T.FS))
        if 0 <= i0 and i0 + T.CROP_S * T.FS <= len(data2):
            seg = sosfiltfilt(T._BP_SOS, data2[i0:i0 + T.CROP_S * T.FS])
            return float(np.argmax(np.abs(seg)) / T.FS)
    return np.nan


def main():
    stations = sys.argv[1:] or ["BLA01"]
    op = pd.read_csv(os.path.join(T.OUT_DIR, "operating_points.csv"))
    lab = labelled()
    for sta in stations:
        out = os.path.join(OUT_DIR, sta)
        os.makedirs(out, exist_ok=True)
        L = lab[lab.station == sta].reset_index(drop=True)
        ev_rows = L[L.label == "correct"].reset_index(drop=True)
        ev = np.c_[ev_rows.on, ev_rows.off]
        traces = []
        for day in T.DAYS:
            tr = T.day_trace(sta, day)
            traces.append((tr.data, float(tr.stats.starttime.timestamp), T._ts(pd.Series([day]))[0]))

        det_rows, found = [], {}
        # --- SNN ---
        for w, path in SNN_RUNS.items():
            o = op[(op.run == f"SNN_{w}_seed1") & (op.station == sta)].iloc[0]
            thr, ag = float(o.fine_thr), float(o.amp_gate)
            tl = pd.read_csv(path).dropna(subset=["score", "amp"])
            tl = tl[tl.day.isin(T.DAYS) & (tl.station == sta)]
            tl = tl.assign(ts=T._ts(tl.time)).sort_values("ts")
            ts, sc, amp = tl.ts.to_numpy(), tl.score.to_numpy(), tl.amp.to_numpy()
            dets = T.merge_windows(ts, sc, amp, thr, ag)
            m = T.match(dets, ev)
            found[f"SNN {w}"] = np.isin(np.arange(len(ev)), m[m >= 0])
            ev_rows[f"max score {w}"] = [sc[(ts >= a) & (ts <= b - T.CROP_S)].max(initial=0) for a, b in ev]
            for (on, off), k in zip(dets, m):
                inw = (ts >= on) & (ts <= off - T.CROP_S) & (sc >= thr) & (amp >= ag)
                j = np.flatnonzero(inw)[np.argmax(sc[inw])]
                c = overlapping(L, on, off)
                det_rows.append({"detector": f"SNN {w}", "thr": round(thr, 4), "amp_gate": ag,
                                 "on_utc": pd.to_datetime(on, unit="s", utc=True),
                                 "dur_s": off - on, "result": {-1: "FP", -2: "redundant"}.get(k, "TP"),
                                 "peak_score": sc[j], "peak_win_utc": pd.to_datetime(ts[j], unit="s", utc=True),
                                 "peak_pos_s": peak_pos(traces, ts[j]), "win_amp": amp[j],
                                 "cand_labels": ",".join(c.label), "cand_notes": " | ".join(c.notes.dropna().astype(str)),
                                 "png_path": c.png_path.iloc[0] if len(c) else ""})
        # --- STA/LTA (5-80 Hz cft, sweep trigger chain) ---
        o = op[(op.run == "STALTA") & (op.station == sta)].iloc[0]
        trig = []
        for data2, t0, ds in traces:
            cft = classic_sta_lta(sosfiltfilt(T._BP_SOS, data2), int(o.sta_s * T.FS), int(o.lta_s * T.FS))
            x = T.extract_triggers(cft, data2, t0, float(o.thr))
            trig.append(x[(x[:, 0] >= ds) & (x[:, 0] < ds + 86400)])
        x = np.concatenate(trig)
        dets = T.merge_triggers(x[x[:, 2] >= o.amp_gate])
        m = T.match(dets, ev)
        found["STA/LTA"] = np.isin(np.arange(len(ev)), m[m >= 0])
        for (on, off), k in zip(dets, m):
            c = overlapping(L, on, off)
            det_rows.append({"detector": "STA/LTA", "thr": o.thr, "amp_gate": o.amp_gate,
                             "on_utc": pd.to_datetime(on, unit="s", utc=True), "dur_s": off - on,
                             "result": {-1: "FP", -2: "redundant"}.get(k, "TP"),
                             "cand_labels": ",".join(c.label), "cand_notes": " | ".join(c.notes.dropna().astype(str)),
                             "png_path": c.png_path.iloc[0] if len(c) else ""})

        for k, v in found.items():
            ev_rows[f"found {k}"] = v
        det = pd.DataFrame(det_rows)
        keep = ["day", "rank", "t_on_utc", "t_off_utc", "peak_amp", "dur_s", "n_win", "notes", "png_path"]
        ev_rows[keep + [c for c in ev_rows if c.startswith(("found", "max score"))]].to_csv(
            os.path.join(out, "events.csv"), index=False)
        det.to_csv(os.path.join(out, "detections.csv"), index=False)

        # --- summary ---
        print(f"\n===== {sta}: {len(ev)} catalogue events =====")
        for w in SNN_RUNS:
            s, t = found[f"SNN {w}"], found["STA/LTA"]
            print(f"SNN {w} vs STA/LTA: both {np.sum(s & t)} | SNN only {np.sum(s & ~t)} | "
                  f"STA/LTA only {np.sum(~s & t)} | neither {np.sum(~s & ~t)}")
            for name, mask in [("found by both", s & t), ("STA/LTA only", ~s & t), ("SNN only", s & ~t)]:
                e = ev_rows[mask]
                if len(e):
                    print(f"   {name:14s} n={len(e):3d}  peak_amp median {e.peak_amp.median():6.0f}  "
                          f"dur median {e.dur_s.median():4.0f} s  max {w} score median {e[f'max score {w}'].median():.2f}")
        for d, g in det.groupby("detector", sort=False):
            n = g.result.value_counts()
            fp = g[g.result == "FP"]
            print(f"\n{d}: TP {n.get('TP', 0)}  FP {n.get('FP', 0)}  redundant {n.get('redundant', 0)}  "
                  f"| FP overlap: " + ", ".join(f"{k or 'no candidate'} {v}" for k, v in fp.cand_labels.value_counts().items()))
            if d.startswith("SNN"):
                for res in ("TP", "FP"):
                    p = g[g.result == res].peak_pos_s.dropna()
                    border = ((p < BORDER_S) | (p > T.CROP_S - BORDER_S)).mean()
                    print(f"   {res}: peak position in window: border (<{BORDER_S} s or >{T.CROP_S - BORDER_S} s) "
                          f"{border:.0%} | quartiles {np.percentile(p, [25, 50, 75]).round(0)} s")
        print(f"-> {out}")


if __name__ == "__main__":
    main()
