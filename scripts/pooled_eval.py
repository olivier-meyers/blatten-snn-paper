"""Pooled evaluation over every labelled day, all runs at their FROZEN 5-7 Sep operating points.

Days: the tuning days 5-7 Sep 2025 (scripts/threshold_sweep.py picks every operating point there)
and the held-out days 17, 27, 30 Sep and 23 Oct (build_label_sheet.EXTRA_DAYS), labelled later and
never used to tune. Sets: "all" (the 7 days, the headline, as the thesis scored its three days),
"tuning" and "held-out". Scoring is threshold_sweep's; detections are merged over the whole
timeline and assigned to the day of their onset, as in scripts/season_performance.py, whose
per_day.csv every frozen point here must reproduce (checked).
  SNN, FM  the timelines of season_performance (test days: results/detections; extra days: season
           seed1 + detections_extra seed2/3 and FM), merged at the run's amp gate
  STA/LTA  triggers at the tuned geometry: test days from threshold_sweep's trigger cache, extra
           days computed the same way from data/continuous_cache (day_trace, 600 s warm-up) and
           cached in results/sweep/stalta_triggers_extra.npz; merged at the tuned amp gate
Candidate scores (ROC, AUC) as in fig6_pr_roc: SNN and FM the maximum window score over the
candidate's windows, STA/LTA the highest thr_on at which the tuned pipeline still detects it.
SNN tables use the median-F1 seed of each window, chosen per station and set (T3 convention).

Writes  results/evaluation_pooled/frozen_points.csv     P/R/F1/AUC, run x station (BLA01, BLA02, both) x set
        results/evaluation_pooled/pr_curves.csv         PR over the threshold at the frozen amp gate, set "all"
        results/evaluation_pooled/candidate_scores.csv  every labelled candidate with every run's score
Usage   python scripts/pooled_eval.py   (sed env; a few minutes the first time, for the STA/LTA triggers)
"""
import os, sys, time

import numpy as np
import pandas as pd
from obspy import UTCDateTime
from obspy.signal.trigger import classic_sta_lta
from scipy.signal import sosfiltfilt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_label_sheet as L      # noqa: E402  days, labelling sheets, timeline paths
import threshold_sweep as T        # noqa: E402  scorer, merge rules, STA/LTA pipeline
import season_performance as S     # noqa: E402  run names, per_day.csv to reproduce

OUT_DIR = os.path.join(L.PAPER_DIR, "results", "evaluation_pooled")
SETS = {"all": L.DAYS + L.EXTRA_DAYS, "tuning": L.DAYS, "held-out": L.EXTRA_DAYS}
TRIG_EXTRA = os.path.join(T.OUT_DIR, "stalta_triggers_extra.npz")
THR_DEC = {"SNN": 3, "FM": 4}      # PR curve: distinct window scores, rounded


# =============================================================================
# inputs
# =============================================================================

def labels():
    lab = pd.concat([pd.read_excel(os.path.join(L.OUT_DIR, d, f"labeling_{d}.xlsx")) for d in SETS["all"]],
                    ignore_index=True)
    lab["label"] = lab.label.fillna("").astype(str).str.strip().str.lower()
    assert lab.label.isin(["correct", "incorrect", "unclear"]).all(), "unlabelled candidates"
    lab["day"] = pd.to_datetime(lab.day).dt.strftime("%Y-%m-%d")
    lab["on"], lab["off"] = T._ts(lab.t_on_utc), T._ts(lab.t_off_utc)
    lab["y"] = lab.label == "correct"
    return lab


def catalogue(lab, sta, days):
    c = lab[lab.y & (lab.station == sta) & lab.day.isin(days)]
    return np.c_[c.on, c.off, np.ones(len(c))]


def timelines():
    """{run: DataFrame day, station, ts, score, amp} over all labelled days."""
    parts = {}
    for days in (L.DAYS, L.EXTRA_DAYS):
        for p in L.timeline_paths(days):
            t = pd.read_csv(p).dropna(subset=["score", "amp"])
            parts.setdefault(S.run_name(p), []).append(t[t.day.isin(days)])
    out = {}
    for run, ps in parts.items():
        t = pd.concat(ps, ignore_index=True)
        t["ts"] = T._ts(t.time)
        out[run] = t.drop_duplicates(["station", "ts"]).sort_values("ts")
    return out


def _extra_triggers(geo):
    """{station: {thr_on: (n, 3) on_t, off_t, peak_amp}} on the extra days, at geo[station]."""
    params = np.r_[T.TRIG_PARAMS, [g for sta in T.STATIONS for g in geo[sta]]]
    out = {sta: {thr: np.empty((0, 3)) for thr in T.THR_ON_GRID} for sta in T.STATIONS}
    if os.path.exists(TRIG_EXTRA):
        z = np.load(TRIG_EXTRA)
        if str(z["days"]) == ",".join(L.EXTRA_DAYS) and np.array_equal(z["params"], params):
            for (si, thr), g in pd.DataFrame(z["trig"]).groupby([0, 1]):   # station index, thr_on, on, off, amp
                out[T.STATIONS[int(si)]][round(thr, 2)] = g[[2, 3, 4]].to_numpy()
            print(f"  extra-day STA/LTA triggers from cache ({len(z['trig'])} triggers)", flush=True)
            return out
        print("  extra-day STA/LTA trigger cache is stale: rebuilding", flush=True)
    trig = {sta: {thr: [] for thr in T.THR_ON_GRID} for sta in T.STATIONS}
    for sta in T.STATIONS:
        sl, ll = geo[sta]
        for day in L.EXTRA_DAYS:
            t_start = time.time()
            tr = T.day_trace(sta, day)
            data2, t0, ds = tr.data, float(tr.stats.starttime.timestamp), float(UTCDateTime(day).timestamp)
            cft = classic_sta_lta(sosfiltfilt(T._BP_SOS, data2), int(sl * T.FS), int(ll * T.FS))
            for thr in T.THR_ON_GRID:
                x = T.extract_triggers(cft, data2, t0, thr)
                trig[sta][thr].append(x[(x[:, 0] >= ds) & (x[:, 0] < ds + 86400)])
            print(f"  triggers {sta} {day}: {tr.stats.starttime} -> {tr.stats.endtime} "
                  f"({time.time() - t_start:.0f} s)", flush=True)
    flat = []
    for sta in T.STATIONS:
        for thr in T.THR_ON_GRID:
            out[sta][thr] = np.concatenate(trig[sta][thr])
            flat.append(np.c_[np.tile([T.STATIONS.index(sta), thr], (len(out[sta][thr]), 1)), out[sta][thr]])
    np.savez_compressed(TRIG_EXTRA, trig=np.concatenate(flat), params=params, days=",".join(L.EXTRA_DAYS))
    return out


def stalta_triggers(ops):
    """{station: {thr_on: (n, 3)}} at each station's tuned geometry, over all labelled days."""
    geo = {sta: (ops[("STALTA", sta)].sta_s, ops[("STALTA", sta)].lta_s) for sta in T.STATIONS}
    test, extra = T.stalta_triggers(), _extra_triggers(geo)
    return {sta: {thr: np.r_[test[geo[sta]][sta][thr], extra[sta][thr]] for thr in T.THR_ON_GRID}
            for sta in T.STATIONS}


# =============================================================================
# detections and scores
# =============================================================================

def onset_in(dets, days):
    d0 = np.array([pd.Timestamp(d, tz="UTC").timestamp() for d in days])
    on = dets[:, 0]
    return dets[((on[:, None] >= d0) & (on[:, None] < d0 + 86400)).any(axis=1)]


class Detector:
    """Detections of one run at one station for any threshold, at the run's frozen amp gate."""

    def __init__(self, run, sta, op, tl=None, trig=None):
        self.run, self.op = run, op
        if run == "STALTA":
            self.trig = trig[sta]
        else:
            d = tl[tl.station == sta]
            self.ts, self.sc, self.amp = d.ts.to_numpy(), d.score.to_numpy(), d.amp.to_numpy()

    def __call__(self, thr):
        if self.run == "STALTA":
            x = self.trig[round(thr, 2)]
            return T.merge_triggers(x[x[:, 2] >= self.op.amp_gate])
        return T.merge_windows(self.ts, self.sc, self.amp, thr, self.op.amp_gate)

    def frozen_thr(self):
        return self.op.thr if self.run == "STALTA" else self.op.thr_used

    def thresholds(self):
        if self.run == "STALTA":
            return np.array(T.THR_ON_GRID)
        meth = self.run.split("_")[0]
        lo, hi = (min(T.GRIDS[meth]), max(T.GRIDS[meth]) + 1e-9) if meth == "SNN" else (min(T.GRIDS["FM"]), self.sc.max())
        thr = np.unique(np.r_[np.round(self.sc[self.amp >= self.op.amp_gate], THR_DEC[meth]), self.frozen_thr()])
        return thr[(thr >= lo) & (thr <= hi)]


def window_max(lab, tl):
    """Max window score over the windows a candidate was merged from (evaluate_labels.window_max)."""
    out = np.zeros(len(lab))
    g = {k: (v.ts.to_numpy(), v.score.to_numpy()) for k, v in tl.groupby(["day", "station"])}
    for i, r in enumerate(lab.itertuples()):
        ts, sc = g[(r.day, r.station)]
        v = sc[(ts >= r.on) & (ts <= r.off - L.CROP_S)]
        out[i] = v.max() if len(v) else 0.0
    return out


def stalta_candidate_scores(lab, det):
    """Highest thr_on at which the tuned STA/LTA pipeline has a detection overlapping the
    candidate (fig6_pr_roc.stalta_candidate_scores); 0 without one."""
    out = np.zeros(len(lab))
    for sta in T.STATIONS:
        m = (lab.station == sta).to_numpy()
        on, off = lab.on.to_numpy()[m], lab.off.to_numpy()[m]
        s = np.zeros(m.sum())
        for thr in T.THR_ON_GRID:
            d = det[sta](thr)
            s[((d[:, 0][None, :] < off[:, None]) & (d[:, 1][None, :] > on[:, None])).any(1)] = thr
        out[m] = s
    return out


def auc(s, y):
    p, n = s[y], s[~y]
    return ((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n))


def prf(tp, fp, fn):
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(tp=tp, fp=fp, fn=fn, P=p, R=r, F1=2 * p * r / (p + r) if p + r else 0.0)


def median_seed(fp, window, station, set_):
    """Row of the median-F1 SNN seed (season_performance convention) and the seed F1 range."""
    g = fp[(fp.method == "SNN") & (fp.window == window) & (fp.station == station) & (fp.set == set_)]
    g = g.sort_values("F1").reset_index(drop=True)
    return g.iloc[(len(g) - 1) // 2], g.F1.min(), g.F1.max()


def load():
    """(frozen_points, pr_curves, candidate_scores) as written by main()."""
    return tuple(pd.read_csv(os.path.join(OUT_DIR, f)) for f in
                 ("frozen_points.csv", "pr_curves.csv", "candidate_scores.csv"))


# =============================================================================

def main():
    lab = labels()
    op = pd.read_csv(os.path.join(T.OUT_DIR, "operating_points.csv"))
    op["thr_used"] = op.fine_thr.fillna(op.thr)
    ops = {(r.run, r.station): r for r in op.itertuples()}
    tl = timelines()
    trig = stalta_triggers(ops)
    runs = sorted(tl) + ["STALTA"]
    assert len(runs) == 13, runs
    print("candidates:", lab.groupby(["day", "station"]).y.agg(["size", "sum"]).unstack().to_dict(), flush=True)

    cand = lab[["day", "rank", "station", "t_on_utc", "t_off_utc", "peak_amp", "label", "on", "off", "y"]].copy()
    rows, curves = [], []
    for run in runs:
        det = {sta: Detector(run, sta, ops[(run, sta)], tl.get(run), trig) for sta in T.STATIONS}
        cand[run] = stalta_candidate_scores(cand, det) if run == "STALTA" else window_max(cand, tl[run])
        for set_, days in SETS.items():
            per = {}
            for sta in T.STATIONS:
                m = T.score(onset_in(det[sta](det[sta].frozen_thr()), days), catalogue(lab, sta, days))
                c = cand[(cand.station == sta) & cand.day.isin(days)]
                per[sta] = {**m, "AUC": auc(c[run].to_numpy(), c.y.to_numpy())}
            c = cand[cand.day.isin(days)]
            per["both"] = {**prf(*(sum(per[s][k] for s in T.STATIONS) for k in ("tp", "fp", "fn"))),
                           "AUC": auc(c[run].to_numpy(), c.y.to_numpy())}
            method, w, s = (run.split("_") + ["-", "-"])[:3]
            for sta, m in per.items():
                rows.append({"run": run, "method": method.replace("STALTA", "STA/LTA"), "window": w, "seed": s,
                             "set": set_, "station": sta, "n_cat": m["tp"] + m["fn"], **m})
        for sta in T.STATIONS:
            ev = catalogue(lab, sta, SETS["all"])
            for thr in det[sta].thresholds():
                curves.append({"run": run, "station": sta, "set": "all", "thr": thr, **T.score(det[sta](thr), ev)})
        print(f"  {run} done", flush=True)
    fp = pd.DataFrame(rows)
    pr = pd.DataFrame(curves)

    # every frozen point must reproduce season_performance (tp/fp/fn, per station and day set)
    ref = pd.read_csv(os.path.join(S.OUT_DIR, "per_day.csv"))
    ref = ref[ref.day.isin([S.TEST, S.ALL])].assign(set=lambda d: d.day.map({S.TEST: "tuning", S.ALL: "all"}))
    chk = fp.merge(ref, on=["run", "station", "set"], suffixes=("", "_ref"))
    assert len(chk) == 13 * 3 * 2, f"per_day.csv does not cover all runs and days ({len(chk)} rows)"
    bad = chk[(chk[["tp", "fp", "fn"]].to_numpy() != chk[["tp_ref", "fp_ref", "fn_ref"]].to_numpy()).any(1)]
    if len(bad):
        sys.exit(f"ERROR: frozen points differ from per_day.csv:\n{bad[['run', 'station', 'set', 'tp', 'tp_ref', 'fp', 'fp_ref', 'fn', 'fn_ref']]}")
    print("frozen points reproduce season_performance per_day.csv (tuning and all days, 13 runs)")

    os.makedirs(OUT_DIR, exist_ok=True)
    fp.round(4).to_csv(os.path.join(OUT_DIR, "frozen_points.csv"), index=False)
    pr.round(4).to_csv(os.path.join(OUT_DIR, "pr_curves.csv"), index=False)
    cand.drop(columns=["on", "off"]).round(4).to_csv(os.path.join(OUT_DIR, "candidate_scores.csv"), index=False)

    pd.set_option("display.width", 250)
    for sta in ["BLA01", "BLA02", "both"]:
        out = []
        for meth, w in [("SNN", "W1"), ("SNN", "W2"), ("SNN", "W3"), ("FM", "W1"), ("FM", "W2"), ("FM", "W3"), ("STA/LTA", "-")]:
            r = {"method": f"{meth} {w}".replace(" -", "")}
            for set_ in SETS:
                if meth == "SNN":
                    m, lo, hi = median_seed(fp, w, sta, set_)
                    r[set_] = f"{m.F1:.2f} ({lo:.2f}-{hi:.2f})"
                else:
                    m = fp[(fp.method == meth) & (fp.window == w) & (fp.station == sta) & (fp.set == set_)].iloc[0]
                    r[set_] = f"{m.F1:.2f}"
                r[set_] += f" P {m.P:.2f} R {m.R:.2f} AUC {m.AUC:.2f}"
            out.append(r)
        print(f"\n=== {sta}: F1 (SNN: median seed, seed range), P, R, AUC ===\n{pd.DataFrame(out).to_string(index=False)}")
    print(f"\n-> {OUT_DIR}")


if __name__ == "__main__":
    main()
