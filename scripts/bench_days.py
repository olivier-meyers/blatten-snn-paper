# =============================================================================
# bench_days.py — single source of truth for the benchmark-day registry.
#
# The four sweep notebooks (snn_threshold_sweep, sta_lta_sweep,
# fm_threshold_sweep, combined_pr_summary) all need the SAME answers to:
#   - which days are benchmark days,
#   - where that day's SNN and FM per-window scores live,
#   - which amplitude floor that day's candidate set was built at,
#   - where the day's label / review / catalogue sheets are kept.
# Those answers used to be four hard-coded copies, which is how the stale
# DENOM_EXPECTED and the "201 detections" markdown drifted out of sync with the
# files on disk. They now live here once; the notebooks only choose DAYS.
#
# Also holds the machinery every review pass shares: the three-panel review PNG
# (raw / band-passed / spectrogram, mirroring detect.py's inspection view) and a
# verdict-preserving sheet writer, so re-running a floor cell after the
# catalogue moved never costs a label already typed.
#
# Usage in a notebook:
#     import sys; sys.path.insert(0, r"...\sweeeeeep")
#     import importlib, bench_days as B; importlib.reload(B)
#     DAYS = ["2026-06-09"]
# =============================================================================

import os
import glob

import numpy as np
import pandas as pd

import obspy
from obspy import UTCDateTime
from obspy.clients.fdsn import RoutingClient
from scipy.signal import butter, sosfiltfilt, filtfilt, stft as scipy_stft, hilbert

import matplotlib
import matplotlib.pyplot as plt


GITHUB_DIR = r"C:\Users\olivi\OneDrive\Bureaublad\AGP\Github\SNNRockfallBlatten"
STALTA_DIR = r"C:\Users\olivi\OneDrive\Bureaublad\AGP\Thesis\data processing\STALTA"
THESIS_FIG_DIR = r"C:\Users\olivi\OneDrive\Bureaublad\AGP\Thesis\latex report\figures"

BENCH_DIR = os.path.join(GITHUB_DIR, "sweeeeeep", "bench")   # per-day sheets for days added after 9 Jun
CACHE_DIR = os.path.join(STALTA_DIR, "waveform_cache")
PLOTS_DIR = os.path.join(GITHUB_DIR, "plots")
EIDA_TOKEN = os.path.join(GITHUB_DIR, "eidatoken")

STATIONS = ["BLA01", "BLA02"]
NETWORK = "9S"

# --- window / merge geometry (detect.py & detect_fm.py; do not diverge) ----------------------
FS = 200
CROP_S = 80            # window length (s)
CROP_N = CROP_S * FS
MERGE_GAP_S = 80       # detect.py SNN_MERGE_GAP_S: window STARTS within this chain into one detection
MATCH_MARGIN_S = 30.0  # interval-overlap edge allowance
AMP_GATE = 200         # EVALUATION gate: the fixed recall-denominator population, every method
SNN_FLOOR_SCORE = 0.50 # lowest SNN threshold any curve is evaluated at
FM_FLOOR_SCORE = 0.90  # lowest FM threshold any curve is evaluated at


# =============================================================================
# DAY REGISTRY
# =============================================================================
# `snn_tl` / `fm_tl` : the per-window score timelines the day's candidate set is
#                      replayed from. 9 Jun has its own dedicated re-detection;
#                      the later days are served by the seasonal runs, which were
#                      verified to reproduce the 9 Jun dedicated run window for
#                      window (SNN max |dscore| = 5e-4, from CSV rounding only;
#                      FM 0.0; amp identical; 638/638 windows). Re-running
#                      detect.py for them would therefore only reproduce numbers
#                      that already exist.
# `amp_floor`        : the amplitude the day's candidate set is COMPLETE down to.
#                      9 Jun was detected at 50, so it carries sub-gate absorber
#                      events (a real but sub-200 rockfall absorbs its detection
#                      instead of charging it as a false positive). The seasonal
#                      runs ran at 200, so the later days have no absorbers. Both
#                      are scored at the same amp >= 200 evaluation gate, so this
#                      changes no denominator -- it only makes the later days
#                      marginally HARSHER on every detector, equally. Stated as a
#                      limitation rather than corrected.
# `work_dir`         : where that day's label sheet, review sheets and catalogue
#                      live. 9 Jun keeps its historical location so the labels
#                      already typed are found where they are.
DAYS_REGISTRY = {
    "2026-06-09": dict(
        snn_tl=os.path.join(GITHUB_DIR, "eval_results_3feat_june_38final", "timelines.csv"),
        fm_tl=os.path.join(GITHUB_DIR, "eval_results_fm", "fm_timelines.csv"),
        amp_floor=50,
        work_dir=os.path.join(GITHUB_DIR, "eval_results_3feat_june_38final"),
    ),
    "2026-05-29": dict(
        snn_tl=os.path.join(GITHUB_DIR, "eval_results_07_03", "timelines.csv"),
        fm_tl=os.path.join(GITHUB_DIR, "09_07_first_season_run_fm", "fm_timelines.csv"),
        amp_floor=200,
        work_dir=os.path.join(BENCH_DIR, "2026-05-29"),
    ),
    "2026-07-02": dict(
        snn_tl=os.path.join(GITHUB_DIR, "eval_results_07_03", "timelines.csv"),
        fm_tl=os.path.join(GITHUB_DIR, "09_07_first_season_run_fm", "fm_timelines.csv"),
        amp_floor=200,
        work_dir=os.path.join(BENCH_DIR, "2026-07-02"),
    ),
}

ALL_DAYS = sorted(DAYS_REGISTRY)


def date_tag(days):
    """Filename tag for a day list. Single-day form is unchanged from the original
    notebooks, so every 9 Jun file keeps the name it already has on disk."""
    days = sorted(days)
    tag = f"{days[0]}_{days[-1]}"
    return tag + (f"_{len(days)}d" if len(days) > 1 else "")


def fig_scope(days):
    """Thesis-figure name stamp: a single day carries its own date, a multi-day
    run is `pooled`. Same keys combined_pr_summary uses for SCOPES, so
    pr_summary_2026-06-09.png and fm_sweep_bla01_2026-06-09.png belong together."""
    days = sorted(days)
    return days[0] if len(days) == 1 else "pooled"


def date_label(days):
    """Plot-title form."""
    days = sorted(days)
    return " + ".join(days) if len(days) <= 3 else f"{days[0]} .. {days[-1]} ({len(days)} days)"


def check_days(days):
    unknown = [d for d in days if d not in DAYS_REGISTRY]
    assert not unknown, (
        f"{unknown} are not in DAYS_REGISTRY. A day with no registry entry has no timeline "
        f"source and no work dir, so its triggers would score against an empty catalogue and "
        f"collapse precision. Add it to bench_days.DAYS_REGISTRY first.")
    return sorted(days)


def work_dir(day):
    d = DAYS_REGISTRY[day]["work_dir"]
    os.makedirs(d, exist_ok=True)
    return d


def amp_floor(day):
    return DAYS_REGISTRY[day]["amp_floor"]


def sheet_paths(day):
    """Every per-day artefact, in one place. Single-day tags, so the pooled run
    reads each day's own sheets rather than one merged sheet -- days can be
    labelled one at a time and pooled afterwards without relabelling."""
    w, tag = work_dir(day), date_tag([day])
    return dict(
        label=os.path.join(w, f"labeling_{tag}.xlsx"),
        catalog=os.path.join(w, f"rockfall_catalog_{tag}.xlsx"),
        seed=os.path.join(w, f"_catalog_seed_{tag}.xlsx"),
        stalta_review=os.path.join(w, f"_catalog_review_{tag}.xlsx"),
        fm_review=os.path.join(w, f"_catalog_review_fm_{tag}.xlsx"),
        fm_key=os.path.join(w, f"_catalog_review_fm_{tag}_KEY.xlsx"),
    )


# =============================================================================
# TIMELINE LOADING
# =============================================================================

def _ts(t):
    return float(UTCDateTime(str(t)).timestamp)


def load_timelines(days, kind="snn"):
    """Concatenated per-window timeline for `days`. `kind` is 'snn' or 'fm'.
    Each day is read from ITS OWN registry source and filtered to that day, so a
    seasonal CSV contributes only the benchmark day it is registered for."""
    days = check_days(days)
    key = "snn_tl" if kind == "snn" else "fm_tl"
    out = []
    for day in days:
        tl = pd.read_csv(DAYS_REGISTRY[day][key])
        tl = tl[tl["day"] == day].copy()
        tl["score"] = pd.to_numeric(tl["score"], errors="coerce")
        tl["amp"] = pd.to_numeric(tl["amp"], errors="coerce")
        tl = tl.dropna(subset=["score", "amp"])
        out.append(tl)
    tl = pd.concat(out, ignore_index=True)
    tl["ts"] = [_ts(t) for t in tl["time"]]
    return tl


def load_catalogs(days):
    """Concatenated shared catalogue over `days`, one per-day file each. Raises if
    a day has no catalogue yet, which is the honest failure: an unreviewed day
    scores every trigger in it as a false positive."""
    days = check_days(days)
    out = []
    for day in days:
        p = sheet_paths(day)["catalog"]
        assert os.path.exists(p), (
            f"no catalogue for {day} at {p}. Build it first (all three review passes) "
            f"or drop {day} from DAYS.")
        c = pd.read_excel(p)
        c["day"] = pd.to_datetime(c["t_true_utc"], utc=True, errors="coerce").dt.strftime("%Y-%m-%d")
        c = c[c["day"] == day].copy()
        assert len(c), f"catalogue {p} holds no events dated {day}."
        out.append(c)
    return pd.concat(out, ignore_index=True)


def cat_events(cat_df, sta, gate=AMP_GATE):
    """Per-station match intervals. `in_denom` is FIXED at `gate` and must not move
    with a swept detector amp gate; sub-gate events stay in the matching set so a
    real but sub-gate rockfall absorbs its detection instead of being charged FP."""
    s = cat_df[cat_df.station == sta]
    return [{"start": _ts(e["t_win_start_utc"]), "end": _ts(e["t_win_end_utc"]),
             "in_denom": float(e["peak_amp"]) >= gate}
            for _, e in s.iterrows()]


# =============================================================================
# MERGE REPLAY  (identical rule for SNN and FM; only the score column differs)
# =============================================================================

def merge_windows(df, thr, amp_gate, gap_s=MERGE_GAP_S, crop_s=CROP_S):
    """Replay detect.py extract_snn_detections at (amp_gate, thr): windows with
    amp>=amp_gate AND score>=thr whose STARTS are within gap_s chain into one
    detection. Support = [first_start, last_start + crop_s]. `peak_score`/`peak_t`
    are the peak-SCORE window (what the label sheet keys on); `peak_amp` is the max
    amp over members; `win_amp` is the amp AT the peak-score window."""
    sub = df[(df["amp"] >= amp_gate) & (df["score"] >= thr)]
    dets, g = [], None

    def _flush(g):
        if g is not None:
            dets.append({"on_t": g["first"], "off_t": g["last"] + crop_s,
                         "score": g["pscore"], "peak_t": g["ptime"],
                         "peak_amp": g["pamp"], "win_amp": g["wamp"]})

    for r in sub.sort_values("ts").itertuples():
        if g is not None and (r.ts - g["last"]) <= gap_s:
            g["last"] = r.ts
            g["pamp"] = max(g["pamp"], r.amp)
            if r.score > g["pscore"]:
                g["pscore"], g["ptime"], g["wamp"] = r.score, r.ts, r.amp
        else:
            _flush(g)
            g = {"first": r.ts, "last": r.ts, "pscore": r.score, "ptime": r.ts,
                 "pamp": r.amp, "wamp": r.amp}
    _flush(g)
    return dets


def _overlap_s(a0, a1, b0, b1):
    return min(a1, b1) - max(a0, b0)


def match_detections(detections, events, margin_s=MATCH_MARGIN_S):
    """Greedy one-to-one interval-overlap match; events widened by margin_s.
    Returns (matched {event_idx: det}, fp_dets, n_redundant). Redundant = overlaps
    only already-matched events (dropped, not FP -- a method is not penalised for
    detecting one real event twice)."""
    centers = [(e["start"] + e["end"]) / 2.0 for e in events]
    matched, fp_dets, n_red = {}, [], 0
    for d in sorted(detections, key=lambda x: x["on_t"]):
        on, off = d["on_t"], d["off_t"]
        dc = (on + off) / 2.0
        cand = [i for i, e in enumerate(events)
                if _overlap_s(on, off, e["start"] - margin_s, e["end"] + margin_s) > 0]
        free = [i for i in cand if i not in matched]
        if free:
            best = max(free, key=lambda i: (_overlap_s(on, off, events[i]["start"] - margin_s,
                                                       events[i]["end"] + margin_s),
                                            -abs(dc - centers[i])))
            matched[best] = d
        elif cand:
            n_red += 1
        else:
            fp_dets.append(d)
    return matched, fp_dets, n_red


def score(detections, events, margin_s=MATCH_MARGIN_S):
    """TP/FP/FN -> P/R/F1. Only in_denom events count for TP/recall; a detection
    matched to a sub-gate event is DROPPED (not FP); unmatched detections are FPs."""
    matched, fp_dets, _ = match_detections(detections, events, margin_s)
    in_denom = [bool(e.get("in_denom", True)) for e in events]
    n_denom = int(np.sum(in_denom))
    tp = sum(1 for i in matched if in_denom[i])
    fp = len(fp_dets)
    fn = n_denom - tp
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / n_denom if n_denom else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return dict(tp=tp, fp=fp, fn=fn, P=p, R=r, F1=f1)


# =============================================================================
# VERDICT-PRESERVING SHEET WRITER
# =============================================================================

def merge_verdicts(new_df, path, key_cols, keep_cols=("rockfall", "label", "notes"),
                   tol_s=1.0):
    """Rewrite a review sheet from the CURRENT candidate set while carrying every
    verdict already typed across, keyed on `key_cols` (a time column is matched to
    within tol_s so float/string round-trips do not orphan a row).

    The old cells kept an existing sheet untouched and rebuilt only when it was
    absent, which is safe for labels but silently WRONG when the candidate set
    moves: rebuilding the catalogue changes which detections are unmatched, and a
    kept sheet then misses the new rows entirely. Merging instead means a floor
    cell can be re-run after any catalogue change with no relabelling and no
    missing candidates.

    Returns (merged_df, n_carried, n_new, n_dropped)."""
    new_df = new_df.copy()
    for c in keep_cols:
        if c not in new_df.columns:
            new_df[c] = ""
        new_df[c] = new_df[c].fillna("").astype(str)

    if not os.path.exists(path):
        return new_df, 0, len(new_df), 0

    old = pd.read_excel(path)
    tcol = next((c for c in key_cols if "t_" in c or "time" in c), None)
    okeys = [c for c in key_cols if c != tcol]

    def _index(df):
        idx = {}
        for i, r in df.iterrows():
            k = tuple(str(r[c]) for c in okeys)
            t = _ts(r[tcol]) if tcol else 0.0
            idx.setdefault(k, []).append((t, i))
        return idx

    old_idx = _index(old)
    n_carried = 0
    matched_old = set()
    for i, r in new_df.iterrows():
        k = tuple(str(r[c]) for c in okeys)
        t = _ts(r[tcol]) if tcol else 0.0
        best = None
        for (ot, oi) in old_idx.get(k, []):
            if abs(ot - t) <= tol_s and (best is None or abs(ot - t) < best[0]):
                best = (abs(ot - t), oi)
        if best is None:
            continue
        oi = best[1]
        matched_old.add(oi)
        got = False
        for c in keep_cols:
            if c in old.columns:
                v = old.at[oi, c]
                if pd.notna(v) and str(v).strip() != "":
                    new_df.at[i, c] = str(v)
                    if c != "notes":
                        got = True
        if got:
            n_carried += 1

    # a dropped row that carried a verdict is worth knowing about: it means the
    # candidate set moved under a decision someone already made.
    verdict_cols = [c for c in keep_cols if c != "notes"]
    n_dropped = 0
    for oi in old.index:
        if oi in matched_old:
            continue
        if any(c in old.columns and pd.notna(old.at[oi, c]) and str(old.at[oi, c]).strip()
               for c in verdict_cols):
            n_dropped += 1

    # rows still awaiting a human: every verdict column empty
    n_new = int(sum(all(str(new_df.at[i, c]).strip() == "" for c in verdict_cols)
                    for i in new_df.index))
    return new_df, n_carried, n_new, n_dropped


def safe_to_excel(df, path):
    """Write, or say plainly that Excel is holding the file open."""
    try:
        df.to_excel(path, index=False)
        return True
    except PermissionError:
        print(f"  !! could not write {os.path.basename(path)} — close it in Excel and re-run.")
        return False


# =============================================================================
# WAVEFORM CACHE + THREE-PANEL REVIEW PNG
# =============================================================================

WARMUP_S = 600   # LTA warm-up lead per day (>= the longest LTA in the STA/LTA grid)
_BP_REVIEW = butter(2, [10, 50], btype="bandpass", fs=FS, output="sos")
_STFT = dict(fs=FS, nperseg=256, noverlap=128, nfft=256, boundary="zeros", padded=False)


def cache_path(station, day):
    return os.path.join(CACHE_DIR, f"{station}_{day}.mseed")


def fetch_2hz_trace(station, start_utc, end_utc):
    """MIRRORS detect.py fetch_trace: HH1, rounded fs, detrend lin+demean, merge
    fill 0, 2 Hz butter(4) high-pass via filtfilt. The 2 Hz-HP trace is the single
    canonical input -- amplitudes are measured on it and every band-pass is applied
    on top of it."""
    with open(EIDA_TOKEN, encoding="utf-8") as fh:
        token = fh.read().strip()
    client = RoutingClient("eida-routing", credentials={"EIDA_TOKEN": token})
    st = client.get_waveforms(network=NETWORK, station=station, channel="*",
                              starttime=start_utc, endtime=end_utc)
    st1 = obspy.Stream(tr for tr in st if tr.stats.channel[-1] == "1")
    if not st1:
        st1 = st.copy()
    for tr in st1:
        tr.stats.sampling_rate = round(tr.stats.sampling_rate)
    st1.detrend("linear").detrend("demean")
    st1.merge(method=1, fill_value=0)
    vel = st1.select(channel="HH1")
    if len(vel) > 0:
        st1 = vel
    st1.sort(["sampling_rate"], reverse=True)
    tr = st1[0]
    fs_tr = float(tr.stats.sampling_rate)
    b, a = butter(4, 2.0 / (0.5 * fs_tr), btype="high")
    tr.data = filtfilt(b, a, tr.data.astype(float)).astype(np.float32)
    return tr


def ensure_cache(days, stations=STATIONS, force=False):
    """Download + cache one 2 Hz-HP trace per (station, day), spanning
    [day_start - WARMUP_S, next_day_start]. Resumable: skips what is on disk."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    for day in check_days(days):
        d0 = UTCDateTime(day)
        for sta in stations:
            p = cache_path(sta, day)
            if os.path.exists(p) and not force:
                print(f"  cached  {sta} {day}")
                continue
            try:
                tr = fetch_2hz_trace(sta, d0 - WARMUP_S, d0 + 86400)
                tr.write(p, format="MSEED")
                print(f"  saved   {sta} {day}  ({tr.stats.npts} samp, "
                      f"{tr.stats.starttime} -> {tr.stats.endtime})")
            except Exception as e:
                print(f"  FAILED  {sta} {day}: {e}")


def load_cached(station, day):
    p = cache_path(station, day)
    return obspy.read(p, format="MSEED")[0] if os.path.exists(p) else None


def envelope_snr_dur(wf, fs=FS, smooth_s=0.5, noise_pct=20, e_lo=0.05, e_hi=0.95):
    """Envelope SNR + the 5-95% cumulative-energy significant duration
    (Trifunac & Brady 1975). Mirrors detect.py.envelope_snr_dur -- the two helper
    variables the labelling criteria lean on."""
    env = np.abs(hilbert(wf))
    k = max(1, int(smooth_s * fs))
    env = np.convolve(env, np.ones(k) / k, mode="same")
    noise = float(np.percentile(env, noise_pct)) + 1e-9
    snr = float(env.max()) / noise
    csum = np.cumsum(np.asarray(wf, dtype=np.float64) ** 2)
    total = float(csum[-1])
    if total <= 0.0:
        return snr, 0.0, None, None, env
    H = csum / total
    i = min(int(np.searchsorted(H, e_lo)), len(wf) - 1)
    j = min(int(np.searchsorted(H, e_hi)), len(wf) - 1)
    return snr, (j - i) / fs, i / fs, j / fs, env


def save_review_png(data2, t0, on_ts, dur_s, title, out_path, pre_s=20.0, post_s=20.0):
    """Three-panel review view (raw 2 Hz-HP / 10-50 Hz + envelope / STFT), the same
    view detect.py writes for the SNN inspection PNGs. The pass-2 and pass-3 sheets
    previously offered a single band-passed trace, which is a weak basis for the
    emergent-vs-impulsive judgement the labelling criteria ask for -- a spectrogram
    separates a rockfall from a tonal or broadband artefact at a glance."""
    on = int(round((on_ts - float(t0.timestamp)) * FS))
    w0 = max(0, on - int(pre_s * FS))
    w1 = min(len(data2), on + int((dur_s + post_s) * FS))
    if w1 - w0 < FS:
        return False
    raw = np.asarray(data2[w0:w1], dtype=float)
    filt = sosfiltfilt(_BP_REVIEW, raw)
    tsec = (np.arange(w0, w1) - on) / FS
    snr, ev_dur, t_on, t_off, env = envelope_snr_dur(filt)

    f, _, Zxx = scipy_stft(raw, **_STFT)
    S = 20.0 * np.log10(np.abs(Zxx) + 1e-10)
    fmask = f <= 60.0

    fig = plt.figure(figsize=(8.5, 6.0))
    gs = fig.add_gridspec(3, 2, width_ratios=[40, 1], height_ratios=[1.0, 1.0, 1.6],
                          hspace=0.16, wspace=0.03)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[1, 0], sharex=ax0)
    ax2 = fig.add_subplot(gs[2, 0], sharex=ax0)
    cax = fig.add_subplot(gs[2, 1])

    ax0.plot(tsec, raw, lw=0.5, color="0.4")
    ax0.set_title(f"{title}  |  SNR {snr:.0f}x  |  5-95% dur {ev_dur:.0f} s", fontsize=8)
    ax0.set_ylabel("counts\n(raw, 2 Hz HP)", fontsize=7)
    ax0.tick_params(labelsize=6, labelbottom=False)

    ax1.plot(tsec, filt, lw=0.5, color="k")
    ax1.plot(tsec, env, lw=0.6, color="tab:orange", alpha=0.85)
    ax1.set_ylabel("counts\n(10-50 Hz)", fontsize=7)
    ax1.tick_params(labelsize=6, labelbottom=False)

    im = ax2.imshow(S[fmask], origin="lower", aspect="auto",
                    extent=[tsec[0], tsec[-1], float(f[fmask][0]), float(f[fmask][-1])],
                    cmap="viridis")
    for fb in (10, 50):
        ax2.axhline(fb, color="w", ls="--", lw=0.4, alpha=0.55)
    ax2.set_ylabel("freq (Hz)", fontsize=7)
    ax2.set_xlabel("s from detection start", fontsize=7)
    ax2.tick_params(labelsize=6)

    for ax in (ax0, ax1, ax2):
        ax.axvline(0.0, color="lime", lw=1.0)          # detection start
        ax.axvline(dur_s, color="red", lw=1.0)          # detection end
        if t_on is not None:
            ax.axvline(tsec[0] + t_on, color="red", ls=":", lw=0.7)
            ax.axvline(tsec[0] + t_off, color="red", ls=":", lw=0.7)

    cb = fig.colorbar(im, cax=cax)
    cb.set_label("dB", fontsize=6)
    cb.ax.tick_params(labelsize=5)
    fig.savefig(out_path, dpi=90, bbox_inches="tight")
    plt.close(fig)
    return True


def render_review_pngs(rows, out_dir, prefix, day_col="_day", overwrite=False):
    """Three-panel PNG per review row. `rows` needs station / t_on_utc / dur_s /
    rank plus a title. Groups by (station, day) so each cached trace is read once.
    Returns {row_index: png_path}."""
    os.makedirs(out_dir, exist_ok=True)
    rows = rows.copy()
    rows[day_col] = pd.to_datetime(rows["t_on_utc"], utc=True).dt.strftime("%Y-%m-%d")
    paths = {}
    for (sta, day), grp in rows.groupby(["station", day_col]):
        tr = load_cached(sta, day)
        if tr is None:
            print(f"  !! missing waveform cache for {sta} {day} — run the cache cell first")
            continue
        data2 = tr.data.astype(float)
        t0 = tr.stats.starttime
        for idx, r in grp.iterrows():
            fname = f"{prefix}{int(r['rank']):04d}_{sta}_{str(r['t_on_utc']).replace(':', '-')}.png"
            p = os.path.join(out_dir, fname)
            paths[idx] = p
            if os.path.exists(p) and not overwrite:
                continue
            title = f"#{int(r['rank'])} {sta} {r['t_on_utc']}  |  amp {r['peak_amp']:.0f}"
#             title = f"#{int(r['rank'])} {sta} {r['t_on_utc']}  |  score {float(r['score']):.4f}  |  amp {r['peak_amp']:.0f}"
            if "prior" in r and str(r.get("prior", "")):
                title += f"  |  prior {r['prior']}"
            save_review_png(data2, t0, _ts(r["t_on_utc"]), float(r["dur_s"]), title, p)
        del data2
    return paths


def save_thesis_fig(fig, name, dpi=130, scope=None):
    """Write a figure to the thesis figures folder, stamped with `scope`
    (from fig_scope) before the extension. The stamp is not cosmetic: under a
    stable name a sweep run on ANY other day silently overwrote the figure the
    .tex includes, and the swap is invisible in the compiled PDF."""
    os.makedirs(THESIS_FIG_DIR, exist_ok=True)
    if scope:
        stem, ext = os.path.splitext(name)
        name = f"{stem}_{scope}{ext}"
    p = os.path.join(THESIS_FIG_DIR, name)
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    print("saved", p)
    return p


print(f"bench_days ready | registry: {ALL_DAYS}")
