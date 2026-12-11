# =============================================================================
# detect_fm.py — Tier-0 foundation-model detector (frozen EnCodec encoder +
# template matching), the third detector alongside the SNN and STA/LTA.
# Paper copy of the thesis FM_laura/detect_fm.py. Encoder, weights, preprocessing,
# scoring, threshold and merge are unchanged; what differs mirrors detect.py:
#   - the template bank is the window's own (summary.json "template_files" of a
#     training run), instead of all of TP/, read from the frozen catalogue copy
#     in codebase/data. The encoder itself is never trained, so W1/W2/W3 differ
#     ONLY in their templates;
#   - fetch_trace is detect.py's cached version with the same request window
#     (hour - 300 s .. hour + 3600 + 80 s), so the FM reads the cached MiniSEED
#     the SNN runs wrote and scores byte-identical candidate windows;
#   - the date range is required, and each window writes to its own folder.
#
# Pipeline (thesis):
#     SNN : STFT(97x126) -> Conv2D siamese -> 48-d embedding
#     FM  : bandpass 5-80 -> resample 200->100 Hz -> EnCodec encoder
#           (STEAD-retrained) -> mean over frames -> 128-d embedding
#     dist = arccos(clip(cos))/pi ;  score = median(1 - dist) over templates.
#
# Usage (base env: torch + transformers; tf215 has no torch):
#   python detect_fm.py <seed_dir> 2025-09-05 2025-09-07
# start / end inclusive. Any seed of a window works: all three seeds of a window
# share the same template bank (checked below). Run once per window (3x).
#
# Output (results/detections/fm/<W>/):
#   fm_timelines.csv   day,station,time,score,amp   (all gated windows)
#   fm_detections.csv  day,station,time,score,label,type
#   detect_config.json what this run was scored with
# Same schema as the SNN timelines.csv / snn_detections.csv.
#
# Resume: FM_APPEND=1 (default) skips (day, station, hour) triples already in
# fm_timelines.csv.
# =============================================================================

import os
# Windows OpenMP double-init guard: numpy/scipy (MKL) and torch each bundle their
# own libiomp5md.dll; loading both aborts with OMP Error #15. Allow the duplicate.
# Must be set BEFORE numpy/scipy/torch import below.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import gc
import csv
import glob
import json
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, resample_poly

warnings.filterwarnings("ignore")

import obspy                                            # noqa: E402
from obspy import UTCDateTime                           # noqa: E402
from obspy.clients.fdsn import RoutingClient            # noqa: E402
import torch                                            # noqa: E402
from transformers import EncodecModel, EncodecConfig    # noqa: E402


# =============================================================================
# CONFIG  (constants MIRRORED VERBATIM from detect.py — keep in sync)
# =============================================================================

if len(sys.argv) != 4:
    print("Usage: python detect_fm.py <seed_dir> START_DATE END_DATE")
    sys.exit(1)
_seed_dir, _start, _end = sys.argv[1:4]

PAPER_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GITHUB_DIR       = os.path.normpath(os.path.join(PAPER_DIR, "..", "..", "AGP", "Github", "SNNRockfallBlatten"))   # thesis repo: EIDA token + FM weights
FS               = 200                     # native rate
CROP_S           = 80
CROP_N           = CROP_S * FS             # 16000 = 80 s @ 200 Hz
STEP_S           = 60
STEP_N           = STEP_S * FS             # 60 s step
AMP_THRESHOLD    = int(os.environ.get("AMP_THRESHOLD_OVERRIDE", 200))  # identical gate
NETWORK          = "9S"
STATIONS         = ["BLA01", "BLA02"]
CHANNEL          = os.environ.get("CHANNEL_OVERRIDE", "").strip() or None
CATALOG_DIR      = os.path.join(PAPER_DIR, "data", "picked_events_catalog_final")
EIDA_TOKEN       = os.path.join(GITHUB_DIR, "eidatoken")
TEMPLATE_ONSET_POS_S = 25
SNN_MERGE_GAP_S  = CROP_S                  # merge windows within this gap -> 1 detection
STALTA_WARMUP_S  = 300
FETCH_WORKERS    = 4
FETCH_TIMEOUT_S  = 90
WAVEFORM_CACHE_DIR = os.environ.get("WAVEFORM_CACHE_DIR",
                                    os.path.join(PAPER_DIR, "data", "continuous_cache"))

# --- FM-specific (thesis values) ---------------------------------------------
FM_FS        = 100                          # STEAD/EnCodec training rate (Nyquist 50 Hz)
FM_CH        = int(os.environ.get("FM_CH", 0))   # STEAD_ch0/1/2 = E/N/Z; HH1 -> ch0 (E)
WEIGHTS_DIR  = os.path.join(GITHUB_DIR, "FM_laura", "zenodo")
WEIGHTS_PATH = os.environ.get("FM_WEIGHTS_OVERRIDE",
                              os.path.join(WEIGHTS_DIR, f"STEAD_ch{FM_CH}.pth"))
FM_BANDPASS      = os.environ.get("FM_BANDPASS", "1") == "1"   # 5-80 Hz, matches SNN preproc
FM_BAND          = (5, 80)
FM_POOL          = os.environ.get("FM_POOL", "mean")           # mean | max over time frames
FM_THRESHOLD     = float(os.environ.get("FM_THRESHOLD_OVERRIDE", 0.952))  # swept downstream
FM_DEVICE        = os.environ.get("FM_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")

APPEND_RESULTS = os.environ.get("FM_APPEND", "1") == "1"

# Template bank of this window. All seeds of a window draw the same bank (the
# split seed only changes train/val pairs), so the FM runs once per window.
RUN_DIR = os.path.abspath(_seed_dir)
with open(os.path.join(RUN_DIR, "summary.json")) as _fh:
    RUN_SUMMARY = json.load(_fh)
WINDOW = RUN_SUMMARY["window"]
for _f in glob.glob(os.path.join(PAPER_DIR, "models", "windows_*", WINDOW, "seed*", "summary.json")):
    with open(_f) as _fh:
        if json.load(_fh)["template_files"] != RUN_SUMMARY["template_files"]:
            print(f"ERROR: template bank of {_f} differs from {RUN_DIR}")
            sys.exit(1)

RESULTS_DIR = os.environ.get("RESULTS_DIR_OVERRIDE",
                             os.path.join(PAPER_DIR, "results", "detections", "fm", WINDOW))

_fm_bp_sos = butter(2, FM_BAND, btype="bandpass", fs=FS, output="sos") if FM_BANDPASS else None


# =============================================================================
# Date range — required on the command line (see Usage at the top)
# =============================================================================
EVAL_DAYS = [d.strftime("%Y-%m-%d") for d in pd.date_range(_start, _end)]

os.makedirs(RESULTS_DIR, exist_ok=True)
print(f"[FM] device      : {FM_DEVICE}")
print(f"[FM] weights     : {WEIGHTS_PATH}  (ch{FM_CH})")
print(f"[FM] preproc     : bandpass={FM_BANDPASS} {FM_BAND if FM_BANDPASS else ''} -> resample {FS}->{FM_FS} Hz -> max-abs norm")
print(f"[FM] window/gate : {CROP_N//FS}s window, {STEP_N//FS}s step, amp>={AMP_THRESHOLD} (identical to SNN)")
print(f"[FM] pool/thresh : pool={FM_POOL}, threshold={FM_THRESHOLD}")
print(f"[FM] templates   : {WINDOW} {RUN_SUMMARY['window_dates']} (end excl.), "
      f"{ {k: len(v) for k, v in RUN_SUMMARY['template_files'].items()} }")
print(f"[FM] results dir : {RESULTS_DIR}")
print(f"[FM] days        : {len(EVAL_DAYS)}  ({EVAL_DAYS[0]} -> {EVAL_DAYS[-1]})")
print(f"[FM] cache       : {WAVEFORM_CACHE_DIR or 'off'}")

_in_win = [d for d in EVAL_DAYS
           if RUN_SUMMARY["window_dates"][0] <= d < RUN_SUMMARY["window_dates"][1]]
if _in_win:
    print(f"WARNING: {len(_in_win)} day(s) lie inside this window's template period: "
          f"{_in_win[0]} .. {_in_win[-1]}")

with open(os.path.join(RESULTS_DIR, "detect_config.json"), "w") as _fh:
    json.dump({"run_dir": RUN_DIR, "window": WINDOW, "window_dates": RUN_SUMMARY["window_dates"],
               "weights": WEIGHTS_PATH, "days": [EVAL_DAYS[0], EVAL_DAYS[-1]],
               "fm_threshold": FM_THRESHOLD, "amp_threshold": AMP_THRESHOLD,
               "step_s": STEP_S, "merge_gap_s": SNN_MERGE_GAP_S,
               "bandpass": list(FM_BAND) if FM_BANDPASS else None, "fm_fs": FM_FS, "pool": FM_POOL,
               "n_template_files": {k: len(v) for k, v in RUN_SUMMARY["template_files"].items()}},
              _fh, indent=1)


# =============================================================================
# Waveforms + merge  (MIRRORED VERBATIM from detect.py — keep in sync)
# =============================================================================

def _select_channel(st):
    if CHANNEL:
        st_1 = st.select(channel=CHANNEL)
        if not st_1:
            st_1 = st.copy()
    else:
        st_1 = obspy.Stream(tr for tr in st if tr.stats.channel[-1] == "1")
        if not st_1:
            st_1 = st.copy()
    return st_1


def fetch_trace(station, start_utc, end_utc):
    """MIRRORED VERBATIM from detect.fetch_trace — keep in sync. Returns the
    HH1 trace, rounded fs, detrended/merged, 2 Hz high-passed. Reads/writes the
    same raw MiniSEED cache as detect.py."""
    from scipy.signal import filtfilt as _filtfilt
    cache_fn = None
    if WAVEFORM_CACHE_DIR:
        cache_fn = os.path.join(
            WAVEFORM_CACHE_DIR, station,
            f"{NETWORK}.{station}.{CHANNEL or 'c1'}_{start_utc.strftime('%Y%m%dT%H%M%S')}"
            f"_{end_utc.strftime('%Y%m%dT%H%M%S')}.mseed")
    if cache_fn and os.path.exists(cache_fn):
        st_1 = obspy.read(cache_fn)
    else:
        client = RoutingClient("eida-routing",
                               credentials={"EIDA_TOKEN": EIDA_TOKEN},
                               timeout=FETCH_TIMEOUT_S)
        st = client.get_waveforms(network=NETWORK, station=station,
                                  channel="*", starttime=start_utc, endtime=end_utc)
        st_1 = _select_channel(st)
        if cache_fn:
            os.makedirs(os.path.dirname(cache_fn), exist_ok=True)
            st_1.write(cache_fn + ".part", format="MSEED")
            os.replace(cache_fn + ".part", cache_fn)   # no half-written file on a crash
    st_1 = _select_channel(st_1)
    for tr in st_1:
        tr.stats.sampling_rate = round(tr.stats.sampling_rate)
    st_1.detrend("linear").detrend("demean")
    st_1.merge(method=1, fill_value=0)
    if not CHANNEL:
        vel = st_1.select(channel="HH1")
        if len(vel) > 0:
            st_1 = vel
    st_1.sort(["sampling_rate"], reverse=True)
    tr    = st_1[0]
    if abs(float(tr.stats.sampling_rate) - FS) > 1e-6:
        tr.resample(FS, window="hann")
    fs_tr = float(tr.stats.sampling_rate)
    b, a  = butter(4, 2.0 / (0.5 * fs_tr), btype="high")
    tr.data = _filtfilt(b, a, tr.data.astype(float)).astype(tr.data.dtype)
    return tr


def extract_fm_detections(timeline, threshold):
    """MIRRORED VERBATIM from detect.extract_snn_detections — merge above-threshold
    windows within SNN_MERGE_GAP_S into one detection (keep peak window)."""
    hits = sorted(
        ({"time": UTCDateTime(e["t"]), "score": e["score"]}
         for e in timeline if e["score"] >= threshold),
        key=lambda d: d["time"],
    )
    detections = []
    for h in hits:
        if detections and (h["time"] - detections[-1]["_last"]) <= SNN_MERGE_GAP_S:
            grp = detections[-1]
            grp["_last"] = h["time"]
            if h["score"] > grp["score"]:
                grp["score"], grp["time"] = h["score"], h["time"]
        else:
            detections.append({"time": h["time"], "score": h["score"], "_last": h["time"]})
    for d in detections:
        del d["_last"]
    return detections


# =============================================================================
# Foundation model — load frozen encoder once  (thesis, unchanged)
# =============================================================================
_fm_net = None
def get_fm_encoder():
    """EncodecModel(EncodecConfig()) with STEAD-retrained weights; return its
    frozen .encoder on FM_DEVICE. Loaded once (matches NewEncodecModel in
    utils_phase_detection.py). state_dict is a perfect match (missing=unexpected=0)."""
    global _fm_net
    if _fm_net is None:
        net = EncodecModel(EncodecConfig())
        sd  = torch.load(WEIGHTS_PATH, map_location="cpu")
        missing, unexpected = net.load_state_dict(sd, strict=False)
        if missing or unexpected:
            print(f"[FM] WARN load_state_dict missing={len(missing)} unexpected={len(unexpected)}")
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        _fm_net = net.encoder.to(FM_DEVICE)
    return _fm_net


def _preprocess(wf):
    """200 Hz raw window -> (bandpass 5-80) -> resample to 100 Hz -> max-abs norm.
    Identical preprocessing is applied to templates and detection windows, mirroring
    detect.waveform_to_inputs' internal symmetry."""
    wf = np.asarray(wf, dtype=np.float32)
    if FM_BANDPASS:
        wf = sosfiltfilt(_fm_bp_sos, wf).astype(np.float32)
    wf = resample_poly(wf, FM_FS, FS).astype(np.float32)   # 200 -> 100 (down=2, anti-aliased)
    m = float(np.max(np.abs(wf)))
    return wf / (m + 1e-10)


def waveform_to_fm_embedding(windows):
    """windows: 1-D array (single 200 Hz window) OR list/2-D array of them.
    Returns L2-normalized 128-d embedding(s): shape (128,) or (N, 128).

    Pipeline per window: _preprocess -> EnCodec encoder -> pool over time frames.
    Batched through the encoder in one forward pass."""
    single = (np.ndim(windows) == 1)
    wlist  = [windows] if single else list(windows)
    proc   = [_preprocess(w) for w in wlist]
    T      = min(len(p) for p in proc)          # equal-length windows -> identical T
    x      = np.stack([p[:T] for p in proc])[:, None, :]   # [N, 1, T]
    enc    = get_fm_encoder()
    with torch.no_grad():
        z = enc(torch.from_numpy(x).to(FM_DEVICE))          # [N, 128, frames]
        z = z.amax(dim=-1) if FM_POOL == "max" else z.mean(dim=-1)   # [N, 128]
        z = torch.nn.functional.normalize(z, dim=1)
    emb = z.cpu().numpy().astype(np.float32)
    return emb[0] if single else emb


# =============================================================================
# Templates — mirror detect.load_templates crop (the window's own bank), embed with the FM
# =============================================================================
_fm_tmpl_cache = {}
def get_fm_template_embeddings(station):
    if station in _fm_tmpl_cache:
        return _fm_tmpl_cache[station]
    tp_dir    = os.path.join(CATALOG_DIR, station, "TP")
    key       = f"filtered_{station.lower()}"
    onset_pos = TEMPLATE_ONSET_POS_S * FS
    files     = RUN_SUMMARY["template_files"][station]
    crops = []
    for fname in files:
        d     = np.load(os.path.join(tp_dir, fname))
        wf    = d[key] if key in d else d["filtered"]
        onset = int(d["onset_sample"]) if "onset_sample" in d else onset_pos
        start = max(0, min(onset - onset_pos, len(wf) - CROP_N))
        if start < 0 or len(wf) - start < CROP_N:
            continue
        crops.append(wf[start:start + CROP_N].astype(np.float32))
    emb = waveform_to_fm_embedding(crops)       # [M, 128]
    print(f"  {station}: {len(crops)}/{len(files)} FM templates embedded -> {emb.shape}")
    _fm_tmpl_cache[station] = emb
    return emb


# =============================================================================
# Detection over one hour trace — mirror detect.run_detection scoring
# =============================================================================
def run_fm_detection(trace, tmpl_emb):
    data   = trace.data.astype(np.float32)
    starts = list(range(0, len(data) - CROP_N + 1, STEP_N))
    start_amps   = {s: float(np.max(np.abs(data[s:s + CROP_N]))) for s in starts}
    valid_starts = [s for s in starts if start_amps[s] >= AMP_THRESHOLD]
    if not valid_starts:
        return []

    windows = [data[s:s + CROP_N] for s in valid_starts]
    embs    = waveform_to_fm_embedding(windows)                      # [N, 128]

    dists  = np.arccos(np.clip(embs @ tmpl_emb.T, -1.0, 1.0)) / np.pi
    scores = np.median(1.0 - dists, axis=1)

    timeline = []
    for i, s in enumerate(valid_starts):
        t_str = (trace.stats.starttime + s / FS).strftime("%Y-%m-%dT%H:%M:%S")
        timeline.append({"t": t_str, "score": round(float(scores[i]), 4),
                         "amp": round(start_amps[s], 1)})
    n_det = int((scores >= FM_THRESHOLD).sum())
    print(f"FM: {n_det} dets ({len(timeline)} windows) | ", end="", flush=True)
    return timeline


# =============================================================================
# Main — FM-only loop, resume via fm_timelines.csv (mirrors detect.main)
# =============================================================================
def main():
    tl_csv  = os.path.join(RESULTS_DIR, "fm_timelines.csv")
    det_csv = os.path.join(RESULTS_DIR, "fm_detections.csv")

    file_mode    = "a" if APPEND_RESULTS else "w"
    write_header = (not APPEND_RESULTS) or (not os.path.exists(tl_csv))

    done_hours = set()
    if APPEND_RESULTS and os.path.exists(tl_csv):
        try:
            ex = pd.read_csv(tl_csv, usecols=["station", "time"])
            ex["t"] = pd.to_datetime(ex["time"], utc=True)
            for _, r in pd.DataFrame({
                "day": ex["t"].dt.strftime("%Y-%m-%d"),
                "station": ex["station"],
                "hour": ex["t"].dt.hour}).drop_duplicates().iterrows():
                done_hours.add((r["day"], r["station"], int(r["hour"])))
            if done_hours:
                print(f"[FM] resuming — {len(done_hours)} hour-slots already done")
        except Exception as e:
            print(f"[FM] resume check failed: {e}")

    get_fm_encoder()
    print(f"[FM] encoder loaded from {os.path.basename(WEIGHTS_PATH)}")

    det_rows = []
    tl_f = open(tl_csv, file_mode, newline="")
    tl_w = csv.DictWriter(tl_f, fieldnames=["day", "station", "time", "score", "amp"])
    if write_header:
        tl_w.writeheader()

    try:
        for day_str in EVAL_DAYS:
            for sta in STATIONS:
                if all((day_str, sta, h) in done_hours for h in range(24)):
                    print(f"  SKIP {day_str} | {sta} (all 24h done)")
                    continue
                print(f"\n=== {day_str} | {sta} ===")
                day_start = UTCDateTime(day_str)
                tmpl_emb  = get_fm_template_embeddings(sta)

                hours_todo = [h for h in range(24) if (day_str, sta, h) not in done_hours]
                pool = ThreadPoolExecutor(max_workers=FETCH_WORKERS)
                # same request window as detect.py (+CROP_S), so the cache file is shared
                futs = {h: pool.submit(fetch_trace, sta,
                                       (day_start + h * 3600) - STALTA_WARMUP_S,
                                       (day_start + h * 3600) + 3600 + CROP_S)
                        for h in hours_todo}

                for hour in range(24):
                    if (day_str, sta, hour) in done_hours:
                        continue
                    h_start = day_start + hour * 3600
                    h_end   = h_start + 3600
                    print(f"  {hour:02d}:00  ", end="", flush=True)
                    try:
                        trace = futs.pop(hour).result(timeout=FETCH_TIMEOUT_S + 30)
                    except Exception as e:
                        print(f"FETCH FAILED: {e}")
                        continue

                    trace_hour = trace.copy().trim(h_start, h_end)
                    timeline   = run_fm_detection(trace_hour, tmpl_emb)
                    fm_dets    = extract_fm_detections(timeline, FM_THRESHOLD)
                    print(flush=True)

                    for e in timeline:
                        tl_w.writerow({"day": day_str, "station": sta,
                                       "time": e["t"] + "Z",
                                       "score": e["score"], "amp": e["amp"]})
                    if not timeline:   # still mark hour done for resume
                        tl_w.writerow({"day": day_str, "station": sta,
                                       "time": h_start.strftime("%Y-%m-%dT%H:%M:%S") + "Z",
                                       "score": "", "amp": ""})
                    tl_f.flush()

                    for d in fm_dets:
                        det_rows.append({"day": day_str, "station": sta,
                                         "time": str(d["time"]), "score": d["score"],
                                         "label": "", "type": ""})
                    del trace, trace_hour, timeline
                    gc.collect()

                pool.shutdown(wait=True)
                if det_rows:
                    pd.DataFrame(det_rows, columns=["day", "station", "time",
                                 "score", "label", "type"]).to_csv(
                        det_csv, mode="a", index=False,
                        header=not os.path.exists(det_csv))
                    det_rows.clear()
                print(f"  [{day_str} | {sta} done]")
    finally:
        if det_rows:
            pd.DataFrame(det_rows, columns=["day", "station", "time",
                         "score", "label", "type"]).to_csv(
                det_csv, mode="a", index=False, header=not os.path.exists(det_csv))
        tl_f.close()

    n = len(pd.read_csv(det_csv)) if os.path.exists(det_csv) else 0
    print(f"\n[FM] Done. {n} detections in {det_csv}")
    print(f"[FM] Timeline: {tl_csv}")


if __name__ == "__main__":
    main()
