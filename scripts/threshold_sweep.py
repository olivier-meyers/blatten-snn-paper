"""Threshold sweeps on the labelled test days (5-7 Sep 2025), thesis protocol (sweeeeeep/*.ipynb).

Each detector's operating point is its F1 maximum, per station, over the thesis grids:
  SNN      amp gate 200..350 (step 10) x score 0.00..0.95 (step 0.025)   9 runs (W1-W3 x seed1-3)
           The thesis floor was 0.50, the score cut of its SNN candidate pass. These candidates are
           built without a score, and W1/W3 optima sat on 0.50, so the floor is lowered (as the
           thesis extended the STA/LTA grid when its optimum sat on the corner).
  FM       amp gate 200..350 (step 10) x score 0.900..0.965 (step 0.005) 3 runs (one bank per window)
  STA/LTA  (STA, LTA) geometry x thr_on 2.5..12 (step 0.1) x amp gate 200..350; the optimum is
           restricted to LTA/STA in [5, 20], every geometry is still scored
Scoring is the thesis overlap scorer (bench_days.merge_windows / match_detections / score, copied
here): detections are re-merged at every grid point and matched one-to-one to catalogue events by
interval overlap (30 s margin); a second detection of a matched event is dropped, not an FP. For
SNN and FM the fine optimum at the best amp gate is also found over every distinct window score,
as in the thesis `plots` cells.

The catalogue is the labelled candidates (`correct` = rockfall). The candidate set holds every
merged window with amp >= 200, built without any detector score, so it already is the shared
ground truth the thesis assembled in three review passes (SNN, STA/LTA floor, FM floor).

STA/LTA runs on one 2 Hz-HP trace per station-day, rebuilt from data/continuous_cache (the hourly
files detect.py wrote) with 600 s LTA warm-up, as the thesis sweep's day cache.

--eval-gate N raises the evaluated population to rockfalls with peak amp >= N (thesis `in_denom`):
smaller `correct` events stay in the matching set, so a detection on one is dropped (neither TP
nor FP), but they leave the recall denominator. Used for "rockfalls of interest": events below
500 counts are not visible from the valley (fieldwork). The detector amp grid then widens to
200..max(800, N + 100) (step 25), so each method can still choose its own gate; output goes to
results/sweep_gate<N>/.

Writes  results/sweep/operating_points.csv     optimum per run x station
        results/sweep/grid_snn_fm.csv          full SNN / FM grids
        results/sweep/grid_stalta.csv          full STA/LTA grid
        results/sweep/plots/<run>_<station>.png  thesis sweep figure (seed1 runs, FM, STA/LTA)
Usage   python scripts/threshold_sweep.py [snn] [fm] [stalta] [--eval-gate N]   (sed env; default: all three, 200)
"""
import glob, os, sys, time
from itertools import product

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import obspy
from obspy import UTCDateTime
from obspy.signal.trigger import classic_sta_lta, trigger_onset
from scipy.signal import butter, filtfilt, sosfiltfilt

PAPER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DET_DIR   = os.path.join(PAPER_DIR, "results", "detections")
LAB_DIR   = os.path.join(PAPER_DIR, "results", "labelling")
CACHE_DIR = os.path.join(PAPER_DIR, "data", "continuous_cache")
EVAL_GATE = int(sys.argv[sys.argv.index("--eval-gate") + 1]) if "--eval-gate" in sys.argv else 200
OUT_DIR   = os.path.join(PAPER_DIR, "results", "sweep" if EVAL_GATE == 200 else f"sweep_gate{EVAL_GATE}")
PLOTS_DIR = os.path.join(OUT_DIR, "plots")

DAYS     = ["2025-09-05", "2025-09-06", "2025-09-07"]
STATIONS = ["BLA01", "BLA02"]
FS, CROP_S = 200, 80
MERGE_GAP_S, MATCH_MARGIN_S = 80, 30.0   # bench_days values
AMP_GATE = 200                           # candidate floor: every window scored has amp >= 200

AMP_GRID = list(range(200, 351, 10)) if EVAL_GATE == 200 else list(range(200, max(800, EVAL_GATE + 100) + 1, 25))
GRIDS = {"SNN": [round(x, 3) for x in np.arange(0.0, 0.951, 0.025)],
         "FM":  [round(x, 4) for x in np.arange(0.90, 0.96501, 0.005)]}

# STA/LTA, sta_lta_sweep `config`
BAND, THR_OFF, MIN_EVENT_S, MIN_DETECTION_S, STALTA_MERGE_GAP_S = (5, 80), 1.5, 2.0, 10.0, 10.0
STA_GRID = [1.0, 2.0, 5.0, 10.0, 20.0, 30.0]
LTA_GRID = [60.0, 120.0, 300.0, 600.0]
THR_ON_GRID = [round(x, 2) for x in np.arange(2.5, 12.001, 0.1)]
VALID_RATIO = (5.0, 20.0)
WARMUP_S = 600


def ratio_ok(sl, ll):
    return VALID_RATIO[0] <= ll / sl <= VALID_RATIO[1]


def _ts(t):
    return pd.to_datetime(t, utc=True).astype("int64").to_numpy() / 1e9


# =============================================================================
# catalogue + scorer
# =============================================================================

def load_catalogue():
    lab = pd.concat([pd.read_excel(os.path.join(LAB_DIR, d, f"labeling_{d}.xlsx")) for d in DAYS],
                    ignore_index=True)
    lab["label"] = lab.label.astype(str).str.strip().str.lower()
    assert lab.label.isin(["correct", "incorrect", "unclear"]).all(), "unlabelled candidates"
    cat = lab[lab.label == "correct"]
    return {sta: np.c_[_ts(c.t_on_utc), _ts(c.t_off_utc), c.peak_amp >= EVAL_GATE]
            for sta, c in cat.groupby("station")}


def merge_windows(ts, score, amp, thr, amp_gate, gap_s=MERGE_GAP_S):
    """bench_days.merge_windows: windows with amp >= gate and score >= thr whose starts lie within
    gap_s chain into one detection with support [first start, last start + 80 s]. `ts` sorted."""
    t = ts[(amp >= amp_gate) & (score >= thr)]
    if not len(t):
        return np.empty((0, 2))
    brk = np.flatnonzero(np.diff(t) > gap_s)
    return np.c_[t[np.r_[0, brk + 1]], t[np.r_[brk, len(t) - 1]] + CROP_S]


def match(dets, ev, margin_s=MATCH_MARGIN_S):
    """bench_days.match_detections: greedy one-to-one overlap match in onset order, events widened
    by margin_s; the free event with the largest overlap (then nearest centre) is taken.
    Returns per detection the matched event index, -1 = FP, -2 = redundant (dropped)."""
    s, e = ev[:, 0] - margin_s, ev[:, 1] + margin_s
    centre = (ev[:, 0] + ev[:, 1]) / 2
    matched = np.zeros(len(ev), bool)
    out = np.full(len(dets), -1)
    for i in np.argsort(dets[:, 0], kind="stable"):
        on, off = dets[i, 0], dets[i, 1]
        ov = np.minimum(off, e) - np.maximum(on, s)
        cand = ov > 0
        free = np.flatnonzero(cand & ~matched)
        if len(free):
            key = np.lexsort((np.abs((on + off) / 2 - centre[free]), -ov[free]))
            out[i] = free[key[0]]
            matched[out[i]] = True
        elif cand.any():
            out[i] = -2
    return out


def score(dets, ev, margin_s=MATCH_MARGIN_S):
    """bench_days.score: TP/FP/FN -> P/R/F1. `ev` columns: start, end, in_denom; a detection
    matched to an event outside the denominator is dropped, not counted."""
    m = match(dets, ev, margin_s)
    in_denom = ev[:, 2].astype(bool)
    tp, fp, n = int(in_denom[m[m >= 0]].sum()), int((m == -1).sum()), int(in_denom.sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / n if n else 0.0
    return dict(tp=tp, fp=fp, fn=n - tp, P=p, R=r, F1=2 * p * r / (p + r) if p + r else 0.0)


# =============================================================================
# SNN / FM: amp gate x score grid
# =============================================================================

def score_runs():
    """[(run, method, window, seed, timelines path)]"""
    out = []
    for p in sorted(glob.glob(os.path.join(DET_DIR, "windows_*", "W*", "seed*", "timelines.csv"))):
        w, s = p.split(os.sep)[-3:-1]
        out.append((f"SNN_{w}_{s}", "SNN", w, s, p))
    for p in sorted(glob.glob(os.path.join(DET_DIR, "fm", "W*", "fm_timelines.csv"))):
        w = p.split(os.sep)[-2]
        out.append((f"FM_{w}", "FM", w, "-", p))
    return out


def sweep_scores(cat, run, method, path):
    tl = pd.read_csv(path).dropna(subset=["score", "amp"])
    tl = tl[tl.day.isin(DAYS)]
    grid = GRIDS[method]
    rows, best = [], []
    for sta in STATIONS:
        d = tl[tl.station == sta]
        d = d.assign(ts=_ts(d.time)).sort_values("ts")
        ts, sc, amp = d.ts.to_numpy(), d.score.to_numpy(), d.amp.to_numpy()
        res = {k: np.zeros((len(AMP_GRID), len(grid))) for k in ("P", "R", "F1", "tp", "fp", "fn")}
        for (ia, ag), (js, thr) in product(enumerate(AMP_GRID), enumerate(grid)):
            m = score(merge_windows(ts, sc, amp, thr, ag), cat[sta])
            for k in res:
                res[k][ia, js] = m[k]
            rows.append({"run": run, "station": sta, "amp_gate": ag, "thr": thr, **m})
        ia, js = np.unravel_index(np.argmax(res["F1"]), res["F1"].shape)
        amp_star = AMP_GRID[ia]
        # fine optimum at amp_star over every distinct window score (thesis `plots` cell); the
        # upper end is the top of the grid for the SNN and the highest observed score for the FM
        top = max(grid) + 1e-9 if method == "SNN" else sc.max()
        thr_f = np.unique(np.r_[sc[amp >= amp_star], grid[js]])
        thr_f = thr_f[(thr_f >= min(grid)) & (thr_f <= top)]
        fine = [score(merge_windows(ts, sc, amp, t, amp_star), cat[sta]) for t in thr_f]
        kb = int(np.argmax([f["F1"] for f in fine]))
        best.append({"run": run, "station": sta, "n_cat": int(cat[sta][:, 2].sum()),
                     "amp_gate": amp_star, "thr": grid[js],
                     **{k: res[k][ia, js] for k in ("P", "R", "F1", "tp", "fp", "fn")},
                     "fine_thr": thr_f[kb], **{f"fine_{k}": fine[kb][k] for k in ("P", "R", "F1")}})
        b = best[-1]
        print(f"  {run:28s} {sta}: F1={b['F1']:.3f} @ amp={amp_star}, thr={grid[js]}  "
              f"(P={b['P']:.3f} R={b['R']:.3f})  | fine F1={b['fine_F1']:.3f} @ {b['fine_thr']:.4f}",
              flush=True)
        if method == "FM" or run.endswith("seed1"):
            plot_score_sweep(run, method, sta, grid, res, ia, js, thr_f, fine, kb)
    return rows, best


def plot_score_sweep(run, method, sta, grid, res, ia, js, thr_f, fine, kb):
    """snn_threshold_sweep `plots`: P/R/F1 heatmaps over (amp gate, score) on top, PR curve and
    P/R/F1 vs threshold at the best amp gate below."""
    Pv = np.array([f["P"] if f["tp"] + f["fp"] else np.nan for f in fine])
    Rv = np.array([f["R"] for f in fine]); Fv = np.array([f["F1"] for f in fine])
    amp_star = AMP_GRID[ia]
    fig = plt.figure(figsize=(17, 10))
    gst = fig.add_gridspec(1, 3, left=0.05, right=0.90, top=0.92, bottom=0.55, wspace=0.32)
    ax_heat = [fig.add_subplot(gst[0, i]) for i in range(3)]
    for a, name in zip(ax_heat, ["P", "R", "F1"]):
        M = res[name]
        im = a.imshow(M, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=1)
        a.set_xticks(range(len(grid))); a.set_xticklabels([f"{s:g}" for s in grid], rotation=90, fontsize=6)
        a.set_yticks(range(len(AMP_GRID))); a.set_yticklabels(AMP_GRID, fontsize=6)
        a.set_xlabel(f"{method} threshold"); a.set_ylabel("amp threshold (counts)")
        a.set_title({"P": "Precision", "R": "Recall", "F1": "F1"}[name])
        for ii, jj in product(range(len(AMP_GRID)), range(len(grid))):
            a.text(jj, ii, f"{M[ii, jj]:.2f}", ha="center", va="center", fontsize=5.0,
                   color="w" if M[ii, jj] < 0.6 else "k")
    fig.colorbar(im, cax=fig.add_axes([0.915, 0.55, 0.012, 0.37]), label="Precision / Recall / F1")
    ix = (thr_f[kb] - grid[0]) / (grid[1] - grid[0])
    ax_heat[2].scatter([ix], [ia], marker="X", s=90, color="red", edgecolor="k", linewidths=0.8,
                       zorder=6)

    gsb = fig.add_gridspec(1, 2, left=0.13, right=0.87, top=0.42, bottom=0.07, wspace=0.55)
    axPR, axT = fig.add_subplot(gsb[0, 0]), fig.add_subplot(gsb[0, 1])
    ok = ~np.isnan(Pv)
    axPR.plot(Rv[ok], Pv[ok], "-", color="0.7", lw=1, zorder=1)
    sc = axPR.scatter(Rv[ok], Pv[ok], c=thr_f[ok], cmap="viridis", s=16, zorder=2)
    Pb, Rb = Pv[kb], Rv[kb]
    axPR.plot([-0.02, Rb], [Pb, Pb], ls="--", color="red", lw=0.8)
    axPR.plot([Rb, Rb], [0.0, Pb], ls="--", color="red", lw=0.8)
    axPR.annotate(f"P={Pb:.2f}", xy=(0.0, Pb), xytext=(3, 3), textcoords="offset points",
                  fontsize=8, color="red")
    axPR.annotate(f"R={Rb:.2f}", xy=(Rb, 0.0), xytext=(3, 3), textcoords="offset points",
                  fontsize=8, color="red")
    axPR.scatter([Rb], [Pb], marker="X", s=110, color="red", edgecolor="k", linewidths=0.8,
                 zorder=4, label=f"fine max F1 = {Fv[kb]:.2f} @ {thr_f[kb]:.3f}")
    fig.colorbar(sc, ax=axPR, fraction=0.046, pad=0.03, label=f"{method} threshold")
    axPR.set_xlabel("Recall"); axPR.set_ylabel("Precision"); axPR.set_title(f"PR curve  (amp = {amp_star})")
    axPR.set_xlim(-0.02, 1.02); axPR.set_ylim(0, 1.02); axPR.grid(alpha=0.3)
    axPR.legend(fontsize=8, loc="lower left")
    axT.plot(thr_f, np.where(np.isnan(Pv), np.nanmin(Pv), Pv), drawstyle="steps-post", lw=1.5,
             color="tab:blue", label="Precision")
    axT.plot(thr_f, Rv, drawstyle="steps-post", lw=1.5, color="tab:orange", label="Recall")
    axT.plot(thr_f, Fv, drawstyle="steps-post", lw=1.5, ls="--", color="0.3", label="F1")
    axT.axvline(thr_f[kb], color="red", ls=":", lw=1, label="max F1")
    axT.set_xlabel(f"{method} threshold"); axT.set_ylabel("score"); axT.set_ylim(0, 1.02)
    axT.set_title(f"P / R / F1 vs {method} threshold  (amp = {amp_star})"); axT.grid(alpha=0.3)
    axT.legend(fontsize=8, loc="lower center", ncol=2)
    fig.suptitle(f"{run}  |  {sta}  |  {DAYS[0]} .. {DAYS[-1]}  |  rockfalls >= {EVAL_GATE} counts")
    fig.savefig(os.path.join(PLOTS_DIR, f"{run}_{sta}.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# STA/LTA: geometry x thr_on x amp gate
# =============================================================================

_BP_SOS = butter(2, list(BAND), btype="bandpass", fs=FS, output="sos")


def day_trace(sta, day):
    """2 Hz-HP HH1 trace over [day - 600 s, day + 24 h] from detect.py's hourly cache files
    (each covers hour - 300 s .. hour + 3680 s, so neighbours overlap with identical samples).
    Processing as detect.fetch_trace / bench_days.fetch_2hz_trace: detrend per contiguous
    piece, merge with zero fill, select HH1, 2 Hz butter(4) high-pass via filtfilt."""
    d0 = UTCDateTime(day)
    st = obspy.Stream()
    for h in range(-1, 24):
        t = d0 + h * 3600
        fn = os.path.join(CACHE_DIR, sta, f"9S.{sta}.c1_{(t - 300).strftime('%Y%m%dT%H%M%S')}"
                                          f"_{(t + 3600 + CROP_S).strftime('%Y%m%dT%H%M%S')}.mseed")
        if os.path.exists(fn):
            st += obspy.read(fn)
    vel = st.select(channel="HH1")
    st = vel if len(vel) else st
    for tr in st:
        tr.stats.sampling_rate = round(tr.stats.sampling_rate)
    st.merge(method=1)                              # raw counts; overlaps hold identical samples
    st.trim(d0 - WARMUP_S, d0 + 86400)
    st = st.split()
    st.detrend("linear").detrend("demean")
    st.merge(method=1, fill_value=0)
    tr = st[0]
    b, a = butter(4, 2.0 / (0.5 * FS), btype="high")
    tr.data = filtfilt(b, a, tr.data.astype(float))
    return tr


def extract_triggers(cft, data2, t0, thr_on):
    """sta_lta_sweep `core`: per-trigger 2 s floor, amp = max|2 Hz-HP| over 80 s from onset."""
    out = []
    for on, off in trigger_onset(cft, thr_on, THR_OFF):
        if (off - on) / FS < MIN_EVENT_S:
            continue
        pa = float(np.max(np.abs(data2[on:min(len(data2), on + CROP_S * FS)])))
        if pa >= AMP_GATE:
            out.append((t0 + on / FS, t0 + off / FS, pa))
    return np.array(out).reshape(-1, 3)


def merge_triggers(trig):
    """sta_lta_sweep `core`: triggers whose gap <= 10 s merge; merged span must be >= 10 s."""
    if not len(trig):
        return np.empty((0, 2))
    trig = trig[np.argsort(trig[:, 0], kind="stable")]
    m = [[trig[0, 0], trig[0, 1]]]
    for on, off, _ in trig[1:]:
        if on - m[-1][1] <= STALTA_MERGE_GAP_S:
            m[-1][1] = max(m[-1][1], off)
        else:
            m.append([on, off])
    m = np.array(m)
    return m[(m[:, 1] - m[:, 0]) >= MIN_DETECTION_S]


# Triggers do not depend on the catalogue, the evaluation gate or the amp-gate grid (they are cut at
# the 200 floor; the gate is a post-filter on peak_amp), so they are computed once and saved. The
# cache is rebuilt whenever a parameter below changes or the file is deleted.
TRIG_CACHE = os.path.join(PAPER_DIR, "results", "sweep", "stalta_triggers.npz")
TRIG_PARAMS = np.r_[len(DAYS), BAND, THR_OFF, MIN_EVENT_S, AMP_GATE, WARMUP_S, CROP_S,
                    STA_GRID, LTA_GRID, THR_ON_GRID]


def stalta_triggers():
    """{(STA, LTA): {station: {thr_on: (n, 3) array of on_t, off_t, peak_amp}}} over DAYS."""
    if os.path.exists(TRIG_CACHE):
        z = np.load(TRIG_CACHE)
        if str(z["days"]) == ",".join(DAYS) and np.array_equal(z["params"], TRIG_PARAMS):
            a = z["trig"]    # columns: sta_s, lta_s, station index, thr_on, on_t, off_t, peak_amp
            out = {(sl, ll): {sta: {thr: np.empty((0, 3)) for thr in THR_ON_GRID} for sta in STATIONS}
                   for sl, ll in product(STA_GRID, LTA_GRID)}
            for (sl, ll, si, thr), g in pd.DataFrame(a).groupby([0, 1, 2, 3]):
                out[(sl, ll)][STATIONS[int(si)]][round(thr, 2)] = g[[4, 5, 6]].to_numpy()
            print(f"  STA/LTA triggers from cache ({len(a)} triggers)", flush=True)
            return out
        print("  STA/LTA trigger cache is stale: rebuilding", flush=True)
    traces = {}
    for sta, day in product(STATIONS, DAYS):
        tr = day_trace(sta, day)
        traces[(sta, day)] = (tr.data, float(tr.stats.starttime.timestamp), float(UTCDateTime(day).timestamp))
        print(f"  trace {sta} {day}: {tr.stats.starttime} -> {tr.stats.endtime}", flush=True)
    out, flat = {}, []
    for sl, ll in product(STA_GRID, LTA_GRID):
        t_start = time.time()
        trig = {sta: {thr: [] for thr in THR_ON_GRID} for sta in STATIONS}
        for (sta, day), (data2, t0, ds) in traces.items():
            cft = classic_sta_lta(sosfiltfilt(_BP_SOS, data2), int(sl * FS), int(ll * FS))
            for thr in THR_ON_GRID:
                x = extract_triggers(cft, data2, t0, thr)
                trig[sta][thr].append(x[(x[:, 0] >= ds) & (x[:, 0] < ds + 86400)])
        out[(sl, ll)] = {sta: {thr: np.concatenate(v) for thr, v in d.items()} for sta, d in trig.items()}
        for sta, d in out[(sl, ll)].items():
            for thr, x in d.items():
                flat.append(np.c_[np.tile([sl, ll, STATIONS.index(sta), thr], (len(x), 1)), x])
        print(f"  triggers STA={sl:>4}s LTA={ll:>5}s   ({time.time() - t_start:.0f} s)", flush=True)
    np.savez_compressed(TRIG_CACHE, trig=np.concatenate(flat), params=TRIG_PARAMS, days=",".join(DAYS))
    return out


def sweep_stalta(cat):
    triggers = stalta_triggers()
    rows, curves = [], {}
    for (ia, sl), (il, ll) in product(enumerate(STA_GRID), enumerate(LTA_GRID)):
        trig = triggers[(sl, ll)]
        msg = []
        for sta in STATIONS:
            F = {k: np.zeros((len(THR_ON_GRID), len(AMP_GRID))) for k in ("P", "R", "F1", "tp", "fp", "fn")}
            for (jt, thr), (kg, ag) in product(enumerate(THR_ON_GRID), enumerate(AMP_GRID)):
                x = trig[sta][thr]
                m = score(merge_triggers(x[x[:, 2] >= ag]), cat[sta])
                for k in F:
                    F[k][jt, kg] = m[k]
                rows.append({"sta_s": sl, "lta_s": ll, "ratio_ok": ratio_ok(sl, ll), "station": sta,
                             "thr_on": thr, "amp_gate": ag, **m})
            curves[(sta, ia, il)] = F
            msg.append(f"{sta} bestF1={F['F1'].max():.3f}")
        print(f"  STA={sl:>4}s LTA={ll:>5}s {'  ' if ratio_ok(sl, ll) else 'x '}| " + " | ".join(msg), flush=True)

    best = []
    valid = np.array([[ratio_ok(sl, ll) for ll in LTA_GRID] for sl in STA_GRID])
    for sta in STATIONS:
        bf = np.array([[curves[(sta, ia, il)]["F1"].max() for il in range(len(LTA_GRID))]
                       for ia in range(len(STA_GRID))])
        ia, il = np.unravel_index(np.nanargmax(np.where(valid, bf, np.nan)), bf.shape)
        c = curves[(sta, ia, il)]
        jt, kg = np.unravel_index(np.argmax(c["F1"]), c["F1"].shape)
        best.append({"run": "STALTA", "station": sta, "n_cat": int(cat[sta][:, 2].sum()),
                     "sta_s": STA_GRID[ia], "lta_s": LTA_GRID[il], "thr": THR_ON_GRID[jt],
                     "amp_gate": AMP_GRID[kg], **{k: c[k][jt, kg] for k in c}})
        b = best[-1]
        print(f"  STA/LTA {sta}: F1={b['F1']:.3f} @ STA={b['sta_s']}s LTA={b['lta_s']}s "
              f"thr_on={b['thr']} amp={b['amp_gate']}  (P={b['P']:.3f} R={b['R']:.3f})", flush=True)
        plot_stalta(sta, curves, b, ia, il, jt, kg, valid)
    return rows, best


def plot_stalta(sta, curves, b, ia, il, jt, kg, valid_full):
    """sta_lta_sweep `plots`: P/R/F1 over (STA, LTA), each cell at its own best (thr_on, amp
    gate), STA < 5 s not drawn (ratio-invalid throughout); thr_on curves at the optimum below."""
    rows = [i for i, sl in enumerate(STA_GRID) if sl >= 5.0]
    sta_view = [STA_GRID[i] for i in rows]
    reach = np.array([[ll / sl > min(THR_ON_GRID) for ll in LTA_GRID] for sl in sta_view])
    valid = valid_full[rows]
    M = {k: np.full((len(rows), len(LTA_GRID)), np.nan) for k in ("P", "R", "F1", "thr", "amp")}
    for r, i in enumerate(rows):
        for j in range(len(LTA_GRID)):
            if not reach[r, j]:
                continue
            c = curves[(sta, i, j)]
            a, g = np.unravel_index(np.argmax(c["F1"]), c["F1"].shape)
            M["P"][r, j], M["R"][r, j], M["F1"][r, j] = c["P"][a, g], c["R"][a, g], c["F1"][a, g]
            M["thr"][r, j], M["amp"][r, j] = THR_ON_GRID[a], AMP_GRID[g]
    cmap = plt.cm.viridis.copy(); cmap.set_bad("0.82")

    fig = plt.figure(figsize=(17, 10))
    gst = fig.add_gridspec(1, 3, left=0.05, right=0.90, top=0.92, bottom=0.55, wspace=0.32)
    ax_heat = [fig.add_subplot(gst[0, i]) for i in range(3)]
    for a, name in zip(ax_heat, ["P", "R", "F1"]):
        im = a.imshow(M[name], origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=1)
        a.set_xticks(range(len(LTA_GRID))); a.set_xticklabels([f"{x:g}" for x in LTA_GRID], fontsize=7)
        a.set_yticks(range(len(rows))); a.set_yticklabels([f"{x:g}" for x in sta_view], fontsize=7)
        a.set_xlabel("LTA (s)"); a.set_ylabel("STA (s)")
        a.set_title({"P": "Precision", "R": "Recall", "F1": "F1"}[name])
        for ii, jj in product(range(len(rows)), range(len(LTA_GRID))):
            v = M[name][ii, jj]
            if not reach[ii, jj]:
                a.text(jj, ii, "n/t", ha="center", va="center", fontsize=8.5, color="0.35")
                continue
            tc, al = ("w" if v < 0.62 else "k"), (1.0 if valid[ii, jj] else 0.6)
            a.text(jj, ii, f"{v:.2f}", ha="center", va="center", fontsize=8.5, color=tc, alpha=al)
            if name == "F1":
                a.text(jj, ii - 0.32, f"({M['thr'][ii, jj]:g}, {M['amp'][ii, jj]:.0f})", ha="center",
                       va="top", fontsize=6, style="italic", color=tc, alpha=al)
        segs = []
        for ii, jj in product(range(len(rows)), range(len(LTA_GRID))):
            if not valid[ii, jj]:
                continue
            x0, x1, y0, y1 = jj - 0.5, jj + 0.5, ii - 0.5, ii + 0.5
            if jj == 0 or not valid[ii, jj - 1]: segs.append([(x0, y0), (x0, y1)])
            if jj == len(LTA_GRID) - 1 or not valid[ii, jj + 1]: segs.append([(x1, y0), (x1, y1)])
            if ii == 0 or not valid[ii - 1, jj]: segs.append([(x0, y0), (x1, y0)])
            if ii == len(rows) - 1 or not valid[ii + 1, jj]: segs.append([(x0, y1), (x1, y1)])
        a.add_collection(LineCollection(segs, colors="black", linewidths=2.2, zorder=6))
        a.set_xlim(-0.5, len(LTA_GRID) - 0.5); a.set_ylim(-0.5, len(rows) - 0.5)
    fig.colorbar(im, cax=fig.add_axes([0.915, 0.55, 0.012, 0.37]), label="Precision / Recall / F1")
    ax_heat[2].scatter([il + 0.15], [rows.index(ia) + 0.15], marker="X", s=70, color="red",
                       edgecolor="k", linewidths=0.8, zorder=7,
                       label=f"max F1 = {b['F1']:.3f} (thr_on={b['thr']:g}, amp={b['amp_gate']})")
    h, l = ax_heat[2].get_legend_handles_labels()
    h += [Line2D([], [], color="black", lw=2.2), Patch(facecolor="0.82", edgecolor="0.6")]
    l += [f"LTA/STA in [{VALID_RATIO[0]:g}, {VALID_RATIO[1]:g}]: eligible for the optimum",
          f"n/t: LTA/STA <= thr_on floor ({min(THR_ON_GRID):g}), cannot trigger"]
    ax_heat[2].legend(h, l, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), framealpha=0.85)

    c = curves[(sta, ia, il)]
    thr = np.array(THR_ON_GRID)
    P, R, F1 = c["P"][:, kg], c["R"][:, kg], c["F1"][:, kg]
    gsb = fig.add_gridspec(1, 2, left=0.13, right=0.87, top=0.42, bottom=0.07, wspace=0.55)
    axPR, axT = fig.add_subplot(gsb[0, 0]), fig.add_subplot(gsb[0, 1])
    axPR.plot(R, P, "-", color="0.7", lw=1, zorder=1)
    sc = axPR.scatter(R, P, c=thr, cmap="viridis", s=16, zorder=2, vmin=thr.min(), vmax=6)
    axPR.plot([-0.02, b["R"]], [b["P"], b["P"]], ls="--", color="red", lw=0.8)
    axPR.plot([b["R"], b["R"]], [0.0, b["P"]], ls="--", color="red", lw=0.8)
    axPR.annotate(f"P={b['P']:.2f}", xy=(0.0, b["P"]), xytext=(3, 3), textcoords="offset points",
                  fontsize=8, color="red")
    axPR.annotate(f"R={b['R']:.2f}", xy=(b["R"], 0.0), xytext=(3, 3), textcoords="offset points",
                  fontsize=8, color="red")
    axPR.scatter([b["R"]], [b["P"]], marker="X", s=110, color="red", edgecolor="k", linewidths=0.8,
                 zorder=4, label=f"max F1 = {b['F1']:.2f}")
    fig.colorbar(sc, ax=axPR, fraction=0.046, pad=0.03, label="thr_on")
    geo = f"STA={b['sta_s']:g}s, LTA={b['lta_s']:g}s, amp_gate={b['amp_gate']}"
    axPR.set_xlabel("Recall"); axPR.set_ylabel("Precision"); axPR.set_title(f"PR curve  ({geo})")
    axPR.set_xlim(-0.02, 1.02); axPR.set_ylim(0, 1.02); axPR.grid(alpha=0.3)
    axPR.legend(fontsize=8, loc="lower left")
    axT.plot(thr, P, drawstyle="steps-post", lw=1.5, color="tab:blue", label="Precision")
    axT.plot(thr, R, drawstyle="steps-post", lw=1.5, color="tab:orange", label="Recall")
    axT.plot(thr, F1, drawstyle="steps-post", lw=1.5, ls="--", color="0.3", label="F1")
    axT.axvline(b["thr"], color="red", ls=":", lw=1, label="max F1")
    axT.set_xlabel("thr_on"); axT.set_ylabel("score"); axT.set_xlim(thr.min(), 6); axT.set_ylim(0, 1.02)
    axT.set_title(f"P / R / F1 vs thr_on  ({geo})"); axT.grid(alpha=0.3)
    axT.legend(fontsize=8, loc="lower center", ncol=2)
    fig.suptitle(f"STA/LTA  |  {sta}  |  {DAYS[0]} .. {DAYS[-1]}  |  rockfalls >= {EVAL_GATE} counts")
    fig.savefig(os.path.join(PLOTS_DIR, f"STALTA_{sta}.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


# =============================================================================

def _write(df, name, key):
    """Replace the rows of the methods just swept, keep the others (so modes can run separately)."""
    p = os.path.join(OUT_DIR, name)
    if os.path.exists(p):
        old = pd.read_csv(p)
        df = pd.concat([old[~old.run.isin(df.run.unique())], df], ignore_index=True) if key else df
    df.round(4).to_csv(p, index=False)


def main():
    modes = [a for a in sys.argv[1:] if a in ("snn", "fm", "stalta")] or ["snn", "fm", "stalta"]
    os.makedirs(PLOTS_DIR, exist_ok=True)
    cat = load_catalogue()
    print(f"catalogue (correct candidates, in denominator at peak amp >= {EVAL_GATE}):",
          {s: f"{int(v[:, 2].sum())} of {len(v)}" for s, v in cat.items()})
    grid_rows, best = [], []
    for run, method, w, s, path in score_runs():
        if method.lower() in modes:
            r, b = sweep_scores(cat, run, method, path)
            grid_rows += r; best += b
    if grid_rows:
        _write(pd.DataFrame(grid_rows), "grid_snn_fm.csv", key=True)
    if "stalta" in modes:
        r, b = sweep_stalta(cat)
        _write(pd.DataFrame(r), "grid_stalta.csv", key=False)
        best += b
    if best:
        _write(pd.DataFrame(best), "operating_points.csv", key=True)
    print(f"\n-> {OUT_DIR}")


if __name__ == "__main__":
    main()
