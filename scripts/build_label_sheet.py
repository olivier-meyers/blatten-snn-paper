"""Blind label sheets for the test days (thesis protocol, one pass).

The thesis built each benchmark day's catalogue in three review passes (SNN at
score >= 0.50, STA/LTA at r_on = 2.5, FM at 0.90), each complete over the 200-count
gate, so between them they covered every gated window. Here that coverage is
reached directly: every 80 s window with amp >= 200 is a candidate, merged with
the detect.py rule (window starts within 80 s chain into one candidate, per day and
station). No detector score enters the sheet, so it is blind by construction, it is
the same for all 9 SNN runs, STA/LTA and the FM, and recall is true recall at the gate.

Everything else is the thesis pass-1 sheet (snn_threshold_sweep `labelsheet` +
`earthquake check`, sweeeeeep/bench_days.py):
  - one row per merged candidate; t_on_utc / t_off_utc = full merged support,
    which becomes the catalogue event's match interval
  - `time` = start of the peak-AMPLITUDE window (thesis: peak-score window)
  - three-panel review PNG (raw 2 Hz HP / 10-50 Hz + envelope / STFT) from
    bench_days.save_review_png, title without any score
  - verdict-preserving rewrite (bench_days.merge_verdicts): re-running never
    loses a typed label
  - eq_* helper columns from the SED catalogue (arclink.ethz.ch, 1.8 deg,
    5 km/s arrival estimate, +/- 15 s)

Waveforms are the hourly MiniSEED files detect.py cached, processed exactly as
detect.fetch_trace does, so the PNGs show the data every detector scored.

Fill `label`: correct / incorrect / unclear (type `incorrect`, not `false`:
Excel coerces `false` to a boolean). unclear counts as FP in every figure.
For a correct candidate with several separate rockfalls, put the count in n_rockfalls.

Writes  results/labelling/<day>/labeling_<day>.xlsx
        results/labelling/<day>/png/
Usage   python scripts/build_label_sheet.py [day ...]   (sed env; default: the three test days)

Days outside the test days take their gated windows from the season timelines
(results/catalogue, seed-1 runs); amp does not depend on the model, so the candidates
are the same as the test-day pipeline would give.
"""
import glob, os, sys, warnings
from io import StringIO

import numpy as np
import pandas as pd
import requests
import obspy
from obspy import UTCDateTime
from scipy.signal import butter, filtfilt

import matplotlib
matplotlib.use("Agg")

warnings.filterwarnings("ignore")

PAPER_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GITHUB_DIR = os.path.normpath(os.path.join(PAPER_DIR, "..", "..", "AGP", "Github", "SNNRockfallBlatten"))
sys.path.insert(0, os.path.join(GITHUB_DIR, "sweeeeeep"))
import bench_days as B    # noqa: E402  thesis review PNG, merge rule, verdict-preserving writer

DET_DIR   = os.path.join(PAPER_DIR, "results", "detections")
SEASON_DIR = os.path.join(PAPER_DIR, "results", "catalogue")
EXTRA_DIR = os.path.join(PAPER_DIR, "results", "detections_extra")   # scripts/run_extra_days.ps1
CACHE_DIR = os.path.join(PAPER_DIR, "data", "continuous_cache")
OUT_DIR   = os.path.join(PAPER_DIR, "results", "labelling")

DAYS     = ["2025-09-05", "2025-09-06", "2025-09-07"]
EXTRA_DAYS = ["2025-09-17", "2025-09-27", "2025-09-30", "2025-10-23"]   # labelled later, spread over the season
# Curiosity days (2026-11-30): one random day per Eggishorn weather class (warm calm / cold calm /
# windy), seeded draw. Deliberately NOT in EXTRA_DAYS, so pooled_eval / season_performance and the
# paper numbers stay as they are. Same run layout as EXTRA_DAYS (season seed1 + detections_extra).
BONUS_DAYS = ["2025-10-02", "2025-10-05", "2025-10-11"]
STATIONS = B.STATIONS
NETWORK, FS = "9S", 200
AMP_GATE = B.AMP_GATE      # 200
WARMUP_S, CROP_S = 300, 80   # detect.py request window: hour - 300 s .. hour + 3600 + 80 s

# earthquake check (snn_threshold_sweep `earthquake check`)
EQ_TOL_S = 15
BLA_LAT, BLA_LON = 46.4034, 7.8434
V_KMS = 5.0
MAXRADIUS_DEG = 1.8

# n_rockfalls: only for a `correct` candidate holding several separate rockfalls (busy hours
# chain up to 13 windows); blank = 1. Scoring treats a candidate as one event, as the thesis
# did; the column records how often that undercounts.
COLS = ["rank", "station", "day", "time", "t_on_utc", "t_off_utc", "peak_amp", "dur_s",
        "n_win", "png_path", "label", "n_rockfalls", "notes"]


# --- gated windows ----------------------------------------------------------------------------
def timeline_paths(days):
    """Test-day timelines (9 SNN runs + FM) when they cover `days`; on the extra labelling
    days the season seed-1 runs plus the seed-2/3 and FM runs of detections_extra;
    else the season seed-1 runs only."""
    tls = sorted(glob.glob(os.path.join(DET_DIR, "windows_*", "W*", "seed*", "timelines.csv")))
    tls += sorted(glob.glob(os.path.join(DET_DIR, "fm", "W*", "fm_timelines.csv")))
    if set(days) <= set(DAYS):
        return tls
    tls = sorted(glob.glob(os.path.join(SEASON_DIR, "windows_*", "W*", "seed*", "timelines.csv")))
    if set(days) <= set(EXTRA_DAYS) or set(days) <= set(BONUS_DAYS):
        tls += sorted(glob.glob(os.path.join(EXTRA_DIR, "windows_*", "W*", "seed*", "timelines.csv")))
        tls += sorted(glob.glob(os.path.join(EXTRA_DIR, "fm", "W*", "fm_timelines.csv")))
    return tls


def load_windows(days=DAYS):
    """Gated windows (station, time, amp) of `days`. amp does not depend on the
    model, so every timeline must agree; checked rather than assumed."""
    tls = timeline_paths(days)
    ref = None
    for p in tls:
        t = pd.read_csv(p).dropna(subset=["score"])[["day", "station", "time", "amp"]]
        t = t[t.day.isin(days)].sort_values(["station", "time"]).reset_index(drop=True)
        if ref is None:
            ref = t
        elif not t.equals(ref):
            sys.exit(f"ERROR: window set / amp of {p} differs from {tls[0]}")
    print(f"{len(ref)} gated windows, identical in {len(tls)} timelines")
    ref["ts"] = pd.to_datetime(ref["time"], utc=True).astype("int64") / 1e9
    return ref[ref.amp >= AMP_GATE]


# --- waveforms (detect.fetch_trace on the cached file) ----------------------------------------
def _select_channel(st):
    st_1 = obspy.Stream(tr for tr in st if tr.stats.channel[-1] == "1")
    return st_1 if st_1 else st.copy()


def cached_hour(station, h_start):
    """detect.fetch_trace processing of one cached hour, trimmed to the hour."""
    s, e = h_start - WARMUP_S, h_start + 3600 + CROP_S
    fn = os.path.join(CACHE_DIR, station, f"{NETWORK}.{station}.c1_{s.strftime('%Y%m%dT%H%M%S')}"
                                          f"_{e.strftime('%Y%m%dT%H%M%S')}.mseed")
    st_1 = _select_channel(obspy.read(fn))
    for tr in st_1:
        tr.stats.sampling_rate = round(tr.stats.sampling_rate)
    st_1.detrend("linear").detrend("demean")
    st_1.merge(method=1, fill_value=0)
    vel = st_1.select(channel="HH1")
    if len(vel) > 0:
        st_1 = vel
    st_1.sort(["sampling_rate"], reverse=True)
    tr = st_1[0]
    b, a = butter(4, 2.0 / (0.5 * float(tr.stats.sampling_rate)), btype="high")
    tr.data = filtfilt(b, a, tr.data.astype(float)).astype(tr.data.dtype)
    return tr.trim(h_start, h_start + 3600)


def day_trace(station, day):
    d0 = UTCDateTime(day)
    st = obspy.Stream([cached_hour(station, d0 + h * 3600) for h in range(24)])
    st.merge(method=1, fill_value=0)
    return st[0]


# --- earthquake check -------------------------------------------------------------------------
def _haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0; rad = np.radians
    dlat, dlon = rad(lat2 - lat1), rad(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(rad(lat1)) * np.cos(rad(lat2)) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


def fetch_eq(days):
    """SED/ETH catalogue over [min(days) - 2 h, max(days) + 1 d], with a crude expected
    arrival time at Blatten. Non-earthquake types are kept."""
    t0 = (pd.Timestamp(min(days), tz="UTC") - pd.Timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%S")
    t1 = (pd.Timestamp(max(days), tz="UTC") + pd.Timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%S")
    url = ("http://arclink.ethz.ch/fdsnws/event/1/query"
           f"?starttime={t0}&endtime={t1}&lat={BLA_LAT}&lon={BLA_LON}"
           f"&maxradius={MAXRADIUS_DEG}&format=text&nodata=404")
    r = requests.get(url, timeout=30)
    if r.status_code != 200 or not r.text.strip():
        print(f"catalogue returned nothing for {min(days)}..{max(days)} (HTTP {r.status_code})")
        return pd.DataFrame(columns=["Time", "Magnitude", "EventType", "dist_km", "arrival"])
    eq = pd.read_csv(StringIO(r.text), sep="|").rename(columns={"#EventID": "EventID"})
    for c in ("Magnitude", "Latitude", "Longitude"):
        eq[c] = pd.to_numeric(eq[c], errors="coerce")
    eq["Time"] = pd.to_datetime(eq["Time"], utc=True, errors="coerce")
    eq["dist_km"] = _haversine_km(BLA_LAT, BLA_LON, eq["Latitude"].values, eq["Longitude"].values)
    eq["arrival"] = eq["Time"] + pd.to_timedelta(eq["dist_km"] / V_KMS, unit="s")
    eq = eq.dropna(subset=["arrival"]).reset_index(drop=True)
    print(f"{len(eq)} catalogued events within {MAXRADIUS_DEG} deg "
          f"({eq['EventType'].value_counts().to_dict()})")
    return eq


def eq_columns(d, eq, on_col="t_on_utc", off_col="t_off_utc"):
    """eq_* helper columns (annotate_eq), computed in memory."""
    s = pd.to_datetime(d[on_col], utc=True, errors="coerce")
    e = pd.to_datetime(d[off_col], utc=True, errors="coerce")
    tol = pd.Timedelta(seconds=EQ_TOL_S)
    arr = pd.to_datetime(eq["arrival"], utc=True) if len(eq) else pd.Series([], dtype="datetime64[ns, UTC]")
    flag, typ, mag, dist, off = [], [], [], [], []
    for a, b in zip(s, e):
        m = (arr >= a - tol) & (arr <= b + tol) if (pd.notna(a) and len(arr)) else None
        if m is not None and m.any():
            k = m.idxmax()
            flag.append(True); typ.append(str(eq["EventType"].loc[k]))
            mag.append(float(eq["Magnitude"].loc[k])); dist.append(round(float(eq["dist_km"].loc[k]), 1))
            off.append(round(float((arr.loc[k] - a).total_seconds()), 1))
        else:
            flag.append(False); typ.append(""); mag.append(np.nan); dist.append(np.nan); off.append(np.nan)
    d = d.copy()
    d["eq_flag"], d["eq_type"], d["eq_mag"], d["eq_dist_km"], d["eq_off_s"] = flag, typ, mag, dist, off
    return d


# --- main -------------------------------------------------------------------------------------
def main(days=DAYS):
    win = load_windows(days)
    eq = fetch_eq(days)
    for day in days:
        wdir = os.path.join(OUT_DIR, day)
        png_dir = os.path.join(wdir, "png")
        os.makedirs(png_dir, exist_ok=True)
        sheet_path = os.path.join(wdir, f"labeling_{day}.xlsx")

        rows = []
        for sta in STATIONS:
            w = win[(win.day == day) & (win.station == sta)]
            # merge rule of detect.py / bench_days.merge_windows; score := amp, so the
            # kept window is the peak-amplitude one and no model score is involved
            for d in B.merge_windows(w.assign(score=w.amp), thr=-np.inf, amp_gate=AMP_GATE):
                on, off = d["on_t"], d["off_t"]
                rows.append({
                    "station": sta, "day": day,
                    "time": str(UTCDateTime(d["peak_t"]))[:19] + "Z",
                    "t_on_utc": str(UTCDateTime(on))[:19] + "Z",
                    "t_off_utc": str(UTCDateTime(off))[:19] + "Z",
                    "peak_amp": round(float(d["peak_amp"]), 1),
                    "dur_s": round(float(off - on), 1),
                    "n_win": int(((w.ts >= on) & (w.ts <= off - CROP_S)).sum()),
                })
        cand = pd.DataFrame(rows).sort_values(["station", "time"]).reset_index(drop=True)
        cand.insert(0, "rank", cand.index + 1)

        cand["png_path"] = ""
        for sta in STATIONS:
            idx = cand.index[cand.station == sta]
            tr = day_trace(sta, day)
            data2, t0 = tr.data.astype(float), tr.stats.starttime
            for i in idx:
                r = cand.loc[i]
                p = os.path.join(png_dir, f"c{int(r['rank']):04d}_{sta}_{r['t_on_utc'].replace(':', '-')}.png")
                if not os.path.exists(p):
                    title = f"#{int(r['rank'])} {sta} {r['t_on_utc']}  |  amp {r['peak_amp']:.0f}"
                    B.save_review_png(data2, t0, B._ts(r["t_on_utc"]), float(r["dur_s"]), title, p)
                cand.at[i, "png_path"] = p
            del data2, tr

        sheet, n_carried, n_todo, n_dropped = B.merge_verdicts(
            cand, sheet_path, key_cols=["station", "time"], keep_cols=("label", "n_rockfalls", "notes"))
        sheet = eq_columns(sheet[COLS], eq)

        n1 = int((sheet.station == "BLA01").sum()); n2 = int((sheet.station == "BLA02").sum())
        print(f"{day}: {len(sheet)} candidates (BLA01={n1}, BLA02={n2}) at amp>={AMP_GATE} | "
              f"eq-flagged {int(sheet.eq_flag.sum())}")
        print(f"   labels carried over: {n_carried} | still blank: {n_todo}"
              + (f" | !! {n_dropped} labelled rows no longer candidates" if n_dropped else ""))
        B.safe_to_excel(sheet, sheet_path)
        print("   ->", sheet_path)


if __name__ == "__main__":
    main(sys.argv[1:] or DAYS)
