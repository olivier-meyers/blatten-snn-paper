"""P / R / F1 per labelled day, to see whether detector performance changes over the season.

Every run is scored at its FIXED test-day operating point (results/sweep/operating_points.csv:
amp gate and fine_thr, else thr; STA/LTA geometry, thr_on and gate), so the extra days are a
true out-of-sample check of the settings chosen on 5-7 Sep. Scoring is threshold_sweep's
(thesis overlap scorer, 30 s margin, correct = rockfall, unclear = negative).
  SNN      9 runs, rebuilt from the timelines with threshold_sweep.merge_windows
           (test days: results/detections; extra days: season seed1 + detections_extra seed2/3)
  FM       3 runs, same rebuild (test days: results/detections/fm; extra days: detections_extra/fm)
  STA/LTA  the tuned season catalogue, results/catalogue_tuned/stalta.csv
Detections are merged over the whole timeline and assigned to the day of their onset. Pooled
over 5-7 Sep every run must reproduce its operating_points F1; this is checked.

A day is scored once its sheet has no blank label. SNN rows in the overview are the median-F1
seed of each window (as T3), with the 3-seed F1 range.

Writes  results/evaluation_season/per_day.csv          every run x day x station (BLA01, BLA02, both)
        results/evaluation_season/season_overview.xlsx sheets F1, P, R (method x station, days as columns)
Usage   python scripts/season_performance.py           (sed env, seconds)
"""
import os, sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_label_sheet as L    # noqa: E402  days, timeline paths
import threshold_sweep as ts     # noqa: E402  merge_windows, score, operating points

OUT_DIR = os.path.join(L.PAPER_DIR, "results", "evaluation_season")
TEST = "5-7 Sep"
ALL = "all days"


def labelled_days():
    days, cats = [], {}
    for day in L.DAYS + L.EXTRA_DAYS:
        p = os.path.join(L.OUT_DIR, day, f"labeling_{day}.xlsx")
        if not os.path.exists(p):
            continue
        lab = pd.read_excel(p)
        lab["label"] = lab.label.fillna("").astype(str).str.strip().str.lower()
        todo = (~lab.label.isin(["correct", "incorrect", "unclear"])).sum()
        if todo:
            print(f"{day}: {todo} of {len(lab)} candidates unlabelled, not scored yet")
            continue
        days.append(day)
        c = lab[lab.label == "correct"]
        for sta in L.STATIONS:
            s = c[c.station == sta]
            cats[(day, sta)] = np.c_[ts._ts(s.t_on_utc), ts._ts(s.t_off_utc), np.ones(len(s))]
    return days, cats


def run_name(path):
    p = path.split(os.sep)
    return f"FM_{p[-2]}" if p[-1] == "fm_timelines.csv" else f"SNN_{p[-3]}_{p[-2]}"


def detections(days, op):
    """{run: {station: (n, 2) on/off}} at each run's operating point, over all `days`."""
    groups = [[d for d in days if d in L.DAYS], [d for d in days if d not in L.DAYS]]
    tl = {}
    for g in filter(None, groups):
        for p in L.timeline_paths(g):
            t = pd.read_csv(p).dropna(subset=["score", "amp"])
            tl.setdefault(run_name(p), []).append(t[t.day.isin(g)])
    out = {}
    for run, parts in tl.items():
        t = pd.concat(parts, ignore_index=True)
        t["ts"] = ts._ts(t.time)
        out[run] = {}
        for sta in L.STATIONS:
            d = t[t.station == sta].drop_duplicates("ts").sort_values("ts")
            o = op.loc[(run, sta)]
            out[run][sta] = ts.merge_windows(d.ts.to_numpy(), d.score.to_numpy(), d.amp.to_numpy(),
                                             o.thr_used, o.amp_gate)
    st = pd.read_csv(os.path.join(L.PAPER_DIR, "results", "catalogue_tuned", "stalta.csv"))
    out["STALTA"] = {sta: np.c_[ts._ts(s.t_on), ts._ts(s.t_off)] for sta, s in st.groupby("station")}
    return out


def score_days(dets, cats, days):
    """tp/fp/fn of `dets` with onset in `days` against those days' rockfalls."""
    d0 = np.array([pd.Timestamp(d, tz="UTC").timestamp() for d in days])
    on = dets[:, 0]
    keep = ((on[:, None] >= d0) & (on[:, None] < d0 + 86400)).any(axis=1)
    return ts.score(dets[keep], np.concatenate([cats[d] for d in days]))


def main():
    days, cats = labelled_days()
    op = pd.read_csv(os.path.join(ts.OUT_DIR, "operating_points.csv"))
    op["thr_used"] = op.fine_thr.fillna(op.thr)
    op["F1_used"] = op.fine_F1.fillna(op.F1)
    op = op.set_index(["run", "station"])
    dets = detections(days, op)

    periods = [(d, [d]) for d in days] + [(TEST, L.DAYS), (ALL, days)]
    rows = []
    for run, by_sta in sorted(dets.items()):
        for name, ds in periods:
            if not set(ds) <= set(days):
                continue
            per = {sta: score_days(by_sta[sta], {d: cats[(d, sta)] for d in ds}, ds) for sta in L.STATIONS}
            if name == TEST:
                for sta, m in per.items():
                    ref = op.loc[(run, sta)].F1_used
                    if abs(m["F1"] - ref) > 1e-3:
                        sys.exit(f"ERROR: {run} {sta} 5-7 Sep F1 {m['F1']:.4f} != operating_points {ref:.4f}")
            tp, fp, fn = (sum(m[k] for m in per.values()) for k in ("tp", "fp", "fn"))
            p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
            per["both"] = dict(tp=tp, fp=fp, fn=fn, P=p, R=r, F1=2 * p * r / (p + r) if p + r else 0.0)
            method, w, s = (run.split("_") + ["-", "-"])[:3]
            for sta, m in per.items():
                rows.append({"run": run, "method": method.replace("STALTA", "STA/LTA"), "window": w,
                             "seed": s, "day": name, "station": sta, **m})
    perf = pd.DataFrame(rows)
    print(f"5-7 Sep reproduces operating_points F1 for all {perf.run.nunique()} runs")

    # overview: SNN = median-F1 seed per window, day and station (T3 convention)
    ov = []
    for k, g in perf.groupby(["method", "window", "station", "day"], sort=False):
        g = g.sort_values("F1").reset_index(drop=True)
        r = g.iloc[(len(g) - 1) // 2]
        ov.append({**dict(zip(["method", "window", "station", "day"], k)),
                   **r[["seed", "tp", "fp", "fn", "P", "R", "F1"]], "F1_min": g.F1.min(), "F1_max": g.F1.max()})
    ov = pd.DataFrame(ov)
    ov["row"] = (ov.method + " " + ov.window.replace("-", "")).str.strip()
    cols = days + [TEST, ALL]

    os.makedirs(OUT_DIR, exist_ok=True)
    perf.round(4).to_csv(os.path.join(OUT_DIR, "per_day.csv"), index=False)
    pd.set_option("display.width", 250)
    with pd.ExcelWriter(os.path.join(OUT_DIR, "season_overview.xlsx")) as xw:
        for metric in ("F1", "P", "R"):
            t = ov.pivot_table(index=["station", "row"], columns="day", values=metric, sort=False)[cols]
            t.round(3).to_excel(xw, sheet_name=metric)
            print(f"\n{metric}  (SNN: median-F1 seed)\n{t.round(2).to_string()}")
        t = ov[ov.method == "SNN"].pivot_table(index=["station", "row"], columns="day",
                                                values=["F1_min", "F1_max"], sort=False)
        t.round(3).to_excel(xw, sheet_name="SNN F1 seed range")
        perf.round(4).to_excel(xw, sheet_name="all runs", index=False)
    print(f"\n-> {OUT_DIR}")


if __name__ == "__main__":
    main()
