"""Season catalogue (13 Aug - 31 Dec 2025) at the TUNED per-station operating points.

Paper decision 2026-11-06: the season figures (F7-F9) use the same operating points as the test-day
results, not the thesis's fixed season settings (SNN 0.60, detect.py STA/LTA thr_on 4.0), which
results/catalogue/ was run at. results/catalogue/ is left as it is; output goes to
results/catalogue_tuned/.

Operating points: results/sweep/operating_points.csv, seed1 rows (the season models).
  SNN      amp gate and the fine threshold (fine_thr, else thr), i.e. the point whose F1 is reported
           in F5/T2. Rebuilt from the season timelines.csv (every window with amp >= 200 has a
           score), merged as threshold_sweep.merge_windows. Takes seconds.
  STA/LTA  STA/LTA geometry, thr_on and amp gate per station. Rerun over the season with the
           threshold_sweep pipeline (day_trace from data/continuous_cache, 5-80 Hz bandpass,
           classic_sta_lta, extract_triggers, merge_triggers). detect.py's STA/LTA has no bandpass
           and one thr_on for both stations, so it cannot be reused. Triggers are saved per
           station-day in results/catalogue_tuned/stalta_parts/, so a stopped run resumes.

Both modes first check the test days (5-7 Sep): rebuilt there, each catalogue must give the F1 in
operating_points.csv.

Writes  results/catalogue_tuned/snn_W{1,2,3}_seed1.csv   station, t_on, t_off, dur_s, n_win, peak_amp, max_score
        results/catalogue_tuned/stalta.csv               station, t_on, t_off, dur_s, n_trig, peak_amp, ratio_max
        results/catalogue_tuned/operating_points_used.csv
Usage   python scripts/season_catalogue_tuned.py snn                     (sed env, seconds)
        python scripts/season_catalogue_tuned.py stalta [--workers N]    (sed env, ~15-30 min, resumes)
        python scripts/season_catalogue_tuned.py stalta --test-days      (test days only, ~1 min)
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from obspy import UTCDateTime
from obspy.signal.trigger import classic_sta_lta
from scipy.signal import sosfiltfilt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import threshold_sweep as ts   # noqa: E402  (pipeline, scorer and constants of the test-day sweep)

PAPER_DIR = ts.PAPER_DIR
SEASON_DIR = os.path.join(PAPER_DIR, "results", "catalogue", "windows_22_10_2026_1159")
OUT_DIR = os.path.join(PAPER_DIR, "results", "catalogue_tuned")
PARTS_DIR = os.path.join(OUT_DIR, "stalta_parts")
SEASON_DAYS = [d.strftime("%Y-%m-%d") for d in pd.date_range("2025-08-13", "2025-12-31")]
WINDOWS = ["W1", "W2", "W3"]


def operating_points():
    op = pd.read_csv(os.path.join(ts.OUT_DIR, "operating_points.csv"))
    op = op[op.run.str.endswith("seed1") | (op.run == "STALTA")].copy()
    op["thr_used"] = op.fine_thr.fillna(op.thr)
    op["F1_used"] = op.fine_F1.fillna(op.F1)
    return op.set_index(["run", "station"])


def iso(t):
    return pd.to_datetime(t, unit="s", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def check(name, sta, dets, cat, f1_ref):
    on = dets[:, 0]
    d0 = UTCDateTime(ts.DAYS[0]).timestamp
    m = ts.score(dets[(on >= d0) & (on < d0 + len(ts.DAYS) * 86400)], cat[sta])
    ok = "ok" if abs(m["F1"] - f1_ref) < 1e-3 else "MISMATCH"
    print(f"  test days {name:14s} {sta}: F1 {m['F1']:.4f} (operating_points {f1_ref:.4f})  {ok}", flush=True)


# =============================================================================
# SNN: rebuilt from the season timelines
# =============================================================================

def snn_detections(d, thr, gate):
    """merge_windows with per-detection stats; `d` one station, sorted by ts."""
    k = d[(d.amp >= gate) & (d.score >= thr)]
    grp = np.r_[0, np.cumsum(np.diff(k.ts.to_numpy()) > ts.MERGE_GAP_S)]
    g = k.groupby(grp).agg(t_on=("ts", "min"), t_last=("ts", "max"), n_win=("ts", "size"),
                           peak_amp=("amp", "max"), max_score=("score", "max"))
    g["t_off"] = g.t_last + ts.CROP_S
    ref = ts.merge_windows(d.ts.to_numpy(), d.score.to_numpy(), d.amp.to_numpy(), thr, gate)
    assert np.allclose(g[["t_on", "t_off"]].to_numpy(), ref), "grouping differs from merge_windows"
    return g


def run_snn():
    op, cat = operating_points(), ts.load_catalogue()
    for w in WINDOWS:
        run = f"SNN_{w}_seed1"
        tl = pd.read_csv(os.path.join(SEASON_DIR, w, "seed1", "timelines.csv")).dropna(subset=["score", "amp"])
        tl["ts"] = ts._ts(tl.time)
        out = []
        for sta in ts.STATIONS:
            d = tl[tl.station == sta].drop_duplicates("ts").sort_values("ts")
            o = op.loc[(run, sta)]
            g = snn_detections(d, o.thr_used, o.amp_gate)
            check(run, sta, g[["t_on", "t_off"]].to_numpy(), cat, o.F1_used)
            out.append(g.assign(station=sta))
        out = pd.concat(out, ignore_index=True)
        out["dur_s"] = out.t_off - out.t_on
        out["t_on"], out["t_off"] = iso(out.t_on), iso(out.t_off)
        cols = ["station", "t_on", "t_off", "dur_s", "n_win", "peak_amp", "max_score"]
        path = os.path.join(OUT_DIR, f"snn_{w}_seed1.csv")
        out[cols].to_csv(path, index=False, float_format="%.4f")
        print(f"{run}: {len(out)} detections "
              f"({', '.join(f'{s} {n}' for s, n in out.station.value_counts().sort_index().items())})  -> {path}",
              flush=True)


# =============================================================================
# STA/LTA: season rerun with the test-day pipeline
# =============================================================================

def stalta_day(sta, day, sl, ll, thr):
    """Triggers (on_t, off_t, peak_amp, ratio_max) with onset in `day`, 200-count floor, no gate."""
    part = os.path.join(PARTS_DIR, f"{sta}_{day}_sta{sl:g}_lta{ll:g}_thr{thr:g}.npy")
    if os.path.exists(part):
        return np.load(part)
    try:
        tr = ts.day_trace(sta, day)
    except IndexError:                                # no cache files for this day
        x = np.empty((0, 4))
    else:
        data2, t0 = tr.data, float(tr.stats.starttime.timestamp)
        cft = classic_sta_lta(sosfiltfilt(ts._BP_SOS, data2), int(sl * ts.FS), int(ll * ts.FS))
        x = ts.extract_triggers(cft, data2, t0, thr)
        i = np.rint((x[:, :2] - t0) * ts.FS).astype(int)
        rmax = np.array([cft[a:b + 1].max() for a, b in i])
        ds = UTCDateTime(day).timestamp
        x = np.c_[x, rmax].reshape(-1, 4)
        x = x[(x[:, 0] >= ds) & (x[:, 0] < ds + 86400)]
    np.save(part, x)
    return x


def stalta_detections(x):
    """merge_triggers with per-detection stats; `x` one station, all days."""
    x = x[np.argsort(x[:, 0], kind="stable")]
    rows = []
    for on, off, pa, r in x:
        if rows and on - rows[-1][1] <= ts.STALTA_MERGE_GAP_S:
            p = rows[-1]
            p[1], p[2], p[3], p[4] = max(p[1], off), max(p[2], pa), max(p[3], r), p[4] + 1
        else:
            rows.append([on, off, pa, r, 1])
    g = pd.DataFrame(rows, columns=["t_on", "t_off", "peak_amp", "ratio_max", "n_trig"])
    g = g[(g.t_off - g.t_on) >= ts.MIN_DETECTION_S]
    assert np.allclose(g[["t_on", "t_off"]].to_numpy(), ts.merge_triggers(x[:, :3]).reshape(-1, 2)), \
        "grouping differs from merge_triggers"
    return g


def run_stalta(days, workers):
    op, cat = operating_points(), ts.load_catalogue()
    os.makedirs(PARTS_DIR, exist_ok=True)
    jobs = []
    for sta in ts.STATIONS:
        o = op.loc[("STALTA", sta)]
        jobs += [(sta, day, o.sta_s, o.lta_s, o.thr) for day in days]
    t_start, trig = time.time(), {sta: [] for sta in ts.STATIONS}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [(j, ex.submit(stalta_day, *j)) for j in jobs]
        for k, (j, f) in enumerate(futs, 1):
            x = f.result()
            trig[j[0]].append(x)
            if not len(x):
                print(f"  {j[0]} {j[1]}: no triggers (no data?)", flush=True)
            if k % 20 == 0 or k == len(futs):
                print(f"  {k}/{len(futs)} station-days  ({time.time() - t_start:.0f} s)", flush=True)
    out = []
    for sta in ts.STATIONS:
        o = op.loc[("STALTA", sta)]
        x = np.concatenate(trig[sta])
        g = stalta_detections(x[x[:, 2] >= o.amp_gate])
        check("STALTA", sta, g[["t_on", "t_off"]].to_numpy(), cat, o.F1_used)
        out.append(g.assign(station=sta))
    if days == ts.DAYS:
        return
    out = pd.concat(out, ignore_index=True)
    out["dur_s"] = out.t_off - out.t_on
    out["t_on"], out["t_off"] = iso(out.t_on), iso(out.t_off)
    cols = ["station", "t_on", "t_off", "dur_s", "n_trig", "peak_amp", "ratio_max"]
    path = os.path.join(OUT_DIR, "stalta.csv")
    out[cols].to_csv(path, index=False, float_format="%.4f")
    print(f"STALTA: {len(out)} detections "
          f"({', '.join(f'{s} {n}' for s, n in out.station.value_counts().sort_index().items())})  -> {path}",
          flush=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    op = operating_points()
    op[["amp_gate", "thr_used", "F1_used", "sta_s", "lta_s"]].to_csv(
        os.path.join(OUT_DIR, "operating_points_used.csv"))
    if "snn" in sys.argv:
        run_snn()
    if "stalta" in sys.argv:
        workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4
        run_stalta(ts.DAYS if "--test-days" in sys.argv else SEASON_DAYS, workers)


if __name__ == "__main__":
    main()
