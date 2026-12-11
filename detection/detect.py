# =============================================================================
# detect.py — SNN + STA/LTA detection over a configurable date range.
# Paper copy of the thesis core/detect.py. Detection chain unchanged; what
# differs is where the model-specific inputs come from:
#   - weights, template bank and z-score constants are read from ONE training
#     run (models/windows_<ts>/<W>/seed<s>/: best.weights.h5 + summary.json),
#     instead of the thesis model file, all of TP/ and hardcoded constants;
#   - templates are read from the frozen catalogue copy in codebase/data;
#   - fetched raw waveforms are cached on disk, so the 9 window x seed models
#     and the STA/LTA baseline all score byte-identical continuous data;
#   - the date range is required (test days), and each mode writes to its own
#     results folder.
#
# Usage (tf215 env):
#   python detect.py <seed_dir> 2025-09-05 2025-09-07   # SNN, one training run
#   python detect.py --stalta   2025-09-05 2025-09-07   # STA/LTA baseline only
# start / end inclusive. Run once per seed_dir for all window x seed models.
# Test days 5-7 Sep: first three days after W3 (ends 3 Sep) plus a 1-day buffer.
#
# Resume: set APPEND_RESULTS = True (default). Already-completed (day, station,
# hour) triples are skipped automatically, so re-running after a crash or
# overnight stop just picks up from the first missing hour.
# =============================================================================

import os
import sys
import gc
import csv
import json
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"GPU enabled: {gpus[0].name}")
else:
    print("No GPU found, running on CPU")

from tensorflow.keras import layers, models, regularizers

import obspy
from obspy import UTCDateTime
from obspy.clients.fdsn import RoutingClient
from obspy.signal.trigger import classic_sta_lta, trigger_onset

from scipy.signal import butter, sosfiltfilt, stft as scipy_stft, hilbert

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — no display needed
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

warnings.filterwarnings("ignore")


# =============================================================================
# CONFIG — mirror of notebook CONFIG cell
# =============================================================================

if len(sys.argv) != 4:
    print("Usage: python detect.py (<seed_dir> | --stalta) START_DATE END_DATE")
    sys.exit(1)
_mode, _start, _end = sys.argv[1:4]

APPEND_RESULTS = True   # True = resume; False = overwrite CSVs from scratch
PLOT_ENABLED   = False  # inspection PNGs are always saved; this controls hourly plots
SNN_ENABLED        = _mode != "--stalta"   # set from the command line: SNN for a seed_dir, STA/LTA for --stalta
STALTA_ENABLED     = not SNN_ENABLED       # each mode once: STA/LTA does not depend on the model
STALTA_PNG_ENABLED = False  # False = skip saving STA/LTA inspection PNGs (detections still go to CSV)
SNN_PNG_ENABLED    = False   # False = skip saving SNN inspection PNGs (detections still go to CSV)

STATIONS = ["BLA01", "BLA02"]

# Templates come from a (possibly different) station than the one whose data is
# scanned. WISS1 has no picked-event catalog, so we transfer the BLA01
# templates onto WISS1 continuous data. None => use the data station itself.
TEMPLATE_STATION = os.environ.get("TEMPLATE_STATION_OVERRIDE", "").strip() or None

# Waveform channel. BLA stations expose HH1 (component '1'); WISS1 uses
# HHN/HHE/HHZ, so the component-'1' heuristic finds nothing. Set an explicit
# channel here. Empty => original BLA behaviour (prefer component '1' / HH1).
CHANNEL = os.environ.get("CHANNEL_OVERRIDE", "").strip() or None

SNN_THRESHOLD  = float(os.environ.get("SNN_THRESHOLD_OVERRIDE", 0.60))
AMP_THRESHOLD  = int(os.environ.get("AMP_THRESHOLD_OVERRIDE", 200))   # min max|amplitude| (counts, 2 Hz highpass) to enter SNN

# STA/LTA — geometry and gating matched to sweeeeeep/sta_lta_sweep.ipynb, which selected
# STA=5 s / LTA=60 s at both stations. THR_ON = 4.0 sits below both station optima (4.2 at BLA01,
# 5.6 at BLA02), mirroring the SNN's global 0.60 threshold, which likewise sits below its optimum.
# ratio_max is stored per detection, so a stricter threshold can still be applied offline by
# filtering ratio_max >= X. The full detection chain (duration floor, amplitude gate, merge,
# merged-span floor) runs inline in run_stalta_on_trace; merging is within the hour only.
STA_SEC     = 5
LTA_SEC     = 60
THR_ON      = float(os.environ.get("THR_ON_OVERRIDE", 4.0))
THR_OFF     = 1.5
MIN_EVENT_S = 2.0     # per-trigger duration floor (s), pre-merge — sweep value. Kept small so the
                      # individual bursts of a blocky rockfall survive to be merged.
BP_BAND     = (5, 80) # STA/LTA band-pass — matched to the SNN passband and the STA/LTA sweep

STALTA_AMP_FLOOR       = AMP_THRESHOLD  # same 200-count gate an SNN/FM window must clear
STALTA_MERGE_GAP_S     = 10.0           # sweep MERGE_GAP_S — merged within the hour
STALTA_MIN_DETECTION_S = 10.0           # sweep MIN_DETECTION_S — post-merge span floor

PAPER_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GITHUB_DIR  = os.path.normpath(os.path.join(PAPER_DIR, "..", "..", "AGP", "Github", "SNNRockfallBlatten"))   # thesis repo: EIDA token only

# The paper notebook trains 3-feature models only (amp, sharp, fband; domf + coda dropped).
META_FEATURES = ["amp", "sharp", "fband"]

# One training run = one seed directory written by SNN_paper_training.ipynb. Its
# summary.json fixes the z-score constants and the template bank that belong to
# these weights; the run name (windows_<ts>/<W>/seed<s>) also names the results folder.
if SNN_ENABLED:
    RUN_DIR    = os.path.abspath(_mode)
    MODEL_PATH = os.path.join(RUN_DIR, "best.weights.h5")
    with open(os.path.join(RUN_DIR, "summary.json")) as _fh:
        RUN_SUMMARY = json.load(_fh)
    _run_name = os.path.join(os.path.basename(os.path.dirname(os.path.dirname(RUN_DIR))),
                             RUN_SUMMARY["window"], f"seed{RUN_SUMMARY['seed']}")
else:
    RUN_DIR, MODEL_PATH, RUN_SUMMARY, _run_name = None, None, None, "stalta"

# Position of each meta feature in the waveform_to_inputs() / load_templates
# output (which always computes all five, in this order). Used to select the
# active subset when feeding the extractor.
_META_ORDER = ["amp", "domf", "sharp", "coda", "fband"]
def _select_metas(full_metas):
    """full_metas ordered as _META_ORDER -> active subset in META_FEATURES order."""
    idx = {m: i for i, m in enumerate(_META_ORDER)}
    return [full_metas[idx[m]] for m in META_FEATURES]
CATALOG_DIR = os.path.join(PAPER_DIR, "data", "picked_events_catalog_final")
EIDA_TOKEN  = os.path.join(GITHUB_DIR, "eidatoken")
RESULTS_DIR = os.environ.get("RESULTS_DIR_OVERRIDE",
                             os.path.join(PAPER_DIR, "results", "detections", _run_name))

# Raw FDSN streams are cached per (station, request window) before any processing,
# so every model and the STA/LTA run see identical data and re-runs need no network.
# WAVEFORM_CACHE_DIR="" disables the cache (thesis behaviour).
WAVEFORM_CACHE_DIR = os.environ.get("WAVEFORM_CACHE_DIR",
                                    os.path.join(PAPER_DIR, "data", "continuous_cache"))

NETWORK = "9S"

FS            = 200
CROP_S        = 80
CROP_N        = CROP_S * FS
STFT_PARAMS   = dict(fs=FS, nperseg=256, noverlap=128, nfft=256,
                     boundary="zeros", padded=False)
F_LO          = 5
F_HI          = 80
STFT_SHAPE    = (97, 126, 1)
EMBEDDING_DIM = 48
BANDPASS      = True
BANDPASS_FREQ = [5, 80]
STEP_S        = 60   # was 80; 20 s overlap (matches training onset coverage P_train=60)
STEP_N        = STEP_S * FS
SNN_MERGE_GAP_S = CROP_S   # merge above-threshold windows within this gap (s) into one detection
TEMPLATE_ONSET_POS_S = 25

# Train-split z-score constants of THIS run (thesis: hardcoded). They differ per
# window and seed (W1 amp mean ~6.7 vs thesis 5.93), so they must travel with the weights.
if SNN_ENABLED:
    _ns = RUN_SUMMARY["norm_stats"]
    AMP_MEAN,   AMP_STD   = _ns["amp"]["mean"],   _ns["amp"]["std"]
    DOMF_MEAN,  DOMF_STD  = _ns["domf"]["mean"],  _ns["domf"]["std"]
    SHARP_MEAN, SHARP_STD = _ns["sharp"]["mean"], _ns["sharp"]["std"]
    CODA_MEAN,  CODA_STD  = _ns["coda"]["mean"],  _ns["coda"]["std"]
    FBAND_MEAN, FBAND_STD = _ns["fband"]["mean"], _ns["fband"]["std"]

STALTA_WARMUP_S = 300

FETCH_WORKERS = 4   # concurrent hourly FDSN fetches (prefetch). Each fetch_trace
                    # call is independent, so results are identical to serial
                    # fetching — this only overlaps network latency. Lower it if
                    # the FDSN service pushes back (esp. running two scripts at once).

FETCH_TIMEOUT_S = 90   # per-request client-side timeout passed to RoutingClient
                       # (obspy default is 120s). A stuck FDSN/routing response
                       # otherwise blocks the whole run indefinitely; a hung hour
                       # is treated like a FETCH FAILED and retried next run.

# =============================================================================
# Date range — required on the command line (see Usage at the top)
# =============================================================================

EVAL_DAYS = [d.strftime("%Y-%m-%d") for d in pd.date_range(_start, _end)]

os.makedirs(RESULTS_DIR, exist_ok=True)
print(f"Results dir : {RESULTS_DIR}")
print(f"Features    : {', '.join(META_FEATURES)}")
print(f"Model       : {MODEL_PATH}")
print(f"Append mode : {APPEND_RESULTS}")
print(f"Days to run : {len(EVAL_DAYS)}  ({EVAL_DAYS[0]} -> {EVAL_DAYS[-1]})")
print(f"Cache       : {WAVEFORM_CACHE_DIR or 'off'}")

if SNN_ENABLED:
    print(f"Run         : {RUN_SUMMARY['window']} {RUN_SUMMARY['window_dates']} (end excl.), "
          f"seed {RUN_SUMMARY['seed']}, best epoch {RUN_SUMMARY['best_epoch']}")
    # a test day inside the window would score the model on its own training period
    _in_win = [d for d in EVAL_DAYS
               if RUN_SUMMARY["window_dates"][0] <= d < RUN_SUMMARY["window_dates"][1]]
    if _in_win:
        print(f"WARNING: {len(_in_win)} day(s) lie inside this model's training window: "
              f"{_in_win[0]} .. {_in_win[-1]}")
    # what this run was scored with, next to its CSVs
    with open(os.path.join(RESULTS_DIR, "detect_config.json"), "w") as _fh:
        json.dump({"run_dir": RUN_DIR, "weights": MODEL_PATH, "days": [EVAL_DAYS[0], EVAL_DAYS[-1]],
                   "snn_threshold": SNN_THRESHOLD, "amp_threshold": AMP_THRESHOLD,
                   "step_s": STEP_S, "merge_gap_s": SNN_MERGE_GAP_S,
                   "norm_stats": RUN_SUMMARY["norm_stats"],
                   "n_template_files": {k: len(v) for k, v in RUN_SUMMARY["template_files"].items()}},
                  _fh, indent=1)


# =============================================================================
# Pre-compiled filters
# =============================================================================

_waveform_bp_sos = butter(2, BANDPASS_FREQ, btype="bandpass", fs=FS, output="sos") if BANDPASS else None
_stalta_bp_sos   = butter(2, BP_BAND,       btype="bandpass", fs=FS, output="sos")
_bp_sos          = butter(2, BANDPASS_FREQ, btype="bandpass", fs=FS, output="sos")  # SNN-detection PNG: match SNN band


# =============================================================================
# Library functions — identical to notebook library cell
# =============================================================================

def dominant_frequency(wf, fs, f_low=5.0, f_high=80.0):
    n     = len(wf)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mag   = np.abs(np.fft.rfft(wf))
    mask  = (freqs >= f_low) & (freqs <= f_high)   
    freqs, mag = freqs[mask], mag[mask]
    return float((freqs * mag).sum() / (mag.sum() + 1e-8))


def onset_sharpness(wf, fs, smooth_s=0.1, pre_s=20.0):
    env       = np.abs(hilbert(wf))
    k         = max(1, int(smooth_s * fs))
    env       = np.convolve(env, np.ones(k) / k, mode="same")
    peak_idx  = int(np.argmax(env))
    pre_start = max(0, peak_idx - int(pre_s * fs))
    pre_mean  = env[pre_start:peak_idx].mean() + 1e-8
    return float(env[peak_idx] / pre_mean)


def coda_ratio(wf, fs, smooth_s=0.1, coda_s=20.0, pre_s=20.0):
    env      = np.abs(hilbert(wf))
    k        = max(1, int(smooth_s * fs))
    env      = np.convolve(env, np.ones(k) / k, mode="same")
    peak_idx = int(np.argmax(env))
    pre_peak  = max(0, peak_idx - int(pre_s * fs))
    pre_mean  = env[pre_peak:peak_idx].mean() + 1e-8
    coda_end  = min(len(env), peak_idx + int(coda_s * fs))
    post_mean = env[peak_idx:coda_end].mean()
    return float(post_mean / pre_mean)


def fband_energy_ratio(wf, fs, low_band=(5.0, 20.0), high_band=(20.0, 80.0)):
    n     = len(wf)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    power = np.abs(np.fft.rfft(wf)) ** 2
    lo = power[(freqs >= low_band[0])  & (freqs < low_band[1])].sum()  + 1e-8
    hi = power[(freqs >= high_band[0]) & (freqs < high_band[1])].sum() + 1e-8
    return float(lo / hi)

def max_amp (wf):
    return float(np.max(np.abs(wf)))


def envelope_snr_dur(wf, fs, smooth_s=0.5, noise_pct=20, e_lo=0.05, e_hi=0.95):
    """Envelope SNR + 5-95% cumulative-energy 'significant duration' (Husid /
    Trifunac-Brady) — threshold-free and robust to spiky peaks.
    - env  : 0.5 s-smoothed analytic envelope (returned for plotting)
    - snr  : peak(env) / noise, noise = `noise_pct`-th percentile of env
    - dur  : width of the e_lo..e_hi cumulative-energy interval of wf**2
    - t_on/t_off : the e_lo / e_hi energy times (significant-duration bounds)
    Returns (snr, dur_s, t_on, t_off, env, noise)."""
    env = np.abs(hilbert(wf))
    k   = max(1, int(smooth_s * fs))
    env = np.convolve(env, np.ones(k) / k, mode="same")
    noise = float(np.percentile(env, noise_pct)) + 1e-9
    snr   = float(env.max()) / noise

    csum  = np.cumsum(np.asarray(wf, dtype=np.float64) ** 2)
    total = float(csum[-1])
    if total <= 0.0:
        return snr, 0.0, None, None, env, noise
    H = csum / total
    i = min(int(np.searchsorted(H, e_lo)), len(wf) - 1)
    j = min(int(np.searchsorted(H, e_hi)), len(wf) - 1)
    return snr, (j - i) / fs, i / fs, j / fs, env, noise


def _z(v, mean, std):
    return np.float32((v - mean) / std)


def waveform_to_inputs(wf):
    if BANDPASS:
        wf = sosfiltfilt(_waveform_bp_sos, wf)
    max_amp = float(np.max(np.abs(wf)))
    dom_f   = dominant_frequency(wf, FS)
    sharp   = onset_sharpness(wf, FS)
    coda    = coda_ratio(wf, FS)
    fband   = fband_energy_ratio(wf, FS)

    wf_n = wf / (max_amp + 1e-8)
    _, _, Zxx = scipy_stft(wf_n, **STFT_PARAMS)
    mag   = np.abs(Zxx).astype(np.float32)
    f_res = STFT_PARAMS["fs"] / STFT_PARAMS["nfft"]
    mag   = mag[round(F_LO / f_res) : round(F_HI / f_res) + 1]

    return (
        mag[..., np.newaxis],
        _z(np.log1p(max_amp), AMP_MEAN,   AMP_STD),
        _z(np.log1p(dom_f),   DOMF_MEAN,  DOMF_STD),
        _z(np.log1p(sharp),   SHARP_MEAN, SHARP_STD),
        _z(np.log1p(coda),    CODA_MEAN,  CODA_STD),
        _z(np.log1p(fband),   FBAND_MEAN, FBAND_STD),
    )


def _build_feature_extractor(input_shape, embedding_dim, reg=0.001):
    stft_inp  = layers.Input(shape=input_shape, name="stft_input")
    meta_inp  = [layers.Input(shape=(1,), name=f"{m}_input") for m in META_FEATURES]

    x = stft_inp
    for _ in range(4):
        x = layers.Conv2D(32, (3, 3), activation="elu", padding="same",
                          kernel_regularizer=regularizers.l2(reg))(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.2)(x)
    x   = layers.Flatten()(x)
    x   = layers.concatenate([x] + meta_inp)
    x   = layers.BatchNormalization()(x)
    out = layers.Dense(embedding_dim)(x)
    return models.Model([stft_inp] + meta_inp, out, name="feature_extractor")


def build_siamese_model(input_shape, embedding_dim):
    stft_A   = layers.Input(shape=input_shape, name="stft_A")
    meta_A   = [layers.Input(shape=(1,), name=f"{m}_A") for m in META_FEATURES]
    stft_B   = layers.Input(shape=input_shape, name="stft_B")
    meta_B   = [layers.Input(shape=(1,), name=f"{m}_B") for m in META_FEATURES]

    extractor = _build_feature_extractor(input_shape, embedding_dim)
    feats_A   = extractor([stft_A] + meta_A)
    feats_B   = extractor([stft_B] + meta_B)

    a        = tf.math.l2_normalize(feats_A, axis=1)
    b        = tf.math.l2_normalize(feats_B, axis=1)
    cos_sim  = tf.clip_by_value(tf.reduce_sum(a * b, axis=1, keepdims=True), -1.0, 1.0)
    distance = tf.acos(cos_sim) / np.pi

    return models.Model(
        inputs=[stft_A] + meta_A + [stft_B] + meta_B,
        outputs=distance)


def load_templates(station):
    tp_dir    = os.path.join(CATALOG_DIR, station, "TP")
    key       = f"filtered_{station.lower()}"
    onset_pos = TEMPLATE_ONSET_POS_S * FS

    # the run's own bank (window rockfalls of this station), not every file in TP/
    files = RUN_SUMMARY["template_files"][station]

    imgs, amps, domfs, sharps, codas, fbands = [], [], [], [], [], []
    for fname in files:
        d     = np.load(os.path.join(tp_dir, fname))
        wf    = d[key] if key in d else d["filtered"]
        onset = int(d["onset_sample"]) if "onset_sample" in d else onset_pos
        start = max(0, min(onset - onset_pos, len(wf) - CROP_N))
        if start < 0 or len(wf) - start < CROP_N:
            continue
        img, a, do, sh, co, fb = waveform_to_inputs(
            wf[start : start + CROP_N].astype(np.float32))
        imgs.append(img); amps.append(a); domfs.append(do)
        sharps.append(sh); codas.append(co); fbands.append(fb)

    print(f"  {station}: {len(imgs)}/{len(files)} templates loaded")
    return (np.array(imgs,   dtype=np.float32),
            np.array(amps,   dtype=np.float32)[:, np.newaxis],
            np.array(domfs,  dtype=np.float32)[:, np.newaxis],
            np.array(sharps, dtype=np.float32)[:, np.newaxis],
            np.array(codas,  dtype=np.float32)[:, np.newaxis],
            np.array(fbands, dtype=np.float32)[:, np.newaxis])


_templates_cache = {}


def get_templates(station):
    """Cache load_templates() output per station. Templates never change across
    days, so this avoids re-reading the .npz catalog and recomputing STFT/features
    every day. Output is identical to calling load_templates(station) directly."""
    t = _templates_cache.get(station)
    if t is None:
        t = load_templates(station)
        _templates_cache[station] = t
    return t


def compute_template_embeddings(templates_tuple, model):
    t_imgs, t_amps, t_domfs, t_sharps, t_codas, t_fbands = templates_tuple
    extractor = model.get_layer("feature_extractor")
    t_metas   = _select_metas([t_amps, t_domfs, t_sharps, t_codas, t_fbands])
    emb = extractor([t_imgs] + t_metas, training=False).numpy()
    return emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)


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
    from scipy.signal import filtfilt as _filtfilt
    # Cache the channel-selected raw stream (lossless MiniSEED). The selection is
    # idempotent, so re-running it on a cached stream returns the same traces and
    # everything below is identical with or without the cache.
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
    # Bring every station onto the pipeline rate FS. BLA HH = 200 Hz already;
    # WISS1 HH records at 250 Hz and MUST be resampled or the 80 s / STFT
    # windowing (all hard-coded to 200 Hz) reads the wrong time span.
    if abs(float(tr.stats.sampling_rate) - FS) > 1e-6:
        # window='hann': ObsPy 1.3 defaults to the legacy SciPy name 'hanning',
        # which SciPy >=1.13 removed. 'hann' is the current, equivalent name.
        tr.resample(FS, window="hann")
    fs_tr = float(tr.stats.sampling_rate)
    b, a  = butter(4, 2.0 / (0.5 * fs_tr), btype="high")
    tr.data = _filtfilt(b, a, tr.data.astype(float)).astype(tr.data.dtype)
    return tr


def run_detection(trace, tmpl_emb, model):
    extractor = model.get_layer("feature_extractor")
    data      = trace.data.astype(np.float32)

    starts       = list(range(0, len(data) - CROP_N + 1, STEP_N))
    start_amps   = {s: float(np.max(np.abs(data[s:s + CROP_N]))) for s in starts}
    valid_starts = [s for s in starts if start_amps[s] >= AMP_THRESHOLD]

    if not valid_starts:
        return [], []

    batch_imgs   = np.empty((len(valid_starts), *STFT_SHAPE), dtype=np.float32)
    batch_amps   = np.empty((len(valid_starts), 1),           dtype=np.float32)
    batch_domfs  = np.empty((len(valid_starts), 1),           dtype=np.float32)
    batch_sharps = np.empty((len(valid_starts), 1),           dtype=np.float32)
    batch_codas  = np.empty((len(valid_starts), 1),           dtype=np.float32)
    batch_fbands = np.empty((len(valid_starts), 1),           dtype=np.float32)

    def _process(args):
        i, s = args
        return i, waveform_to_inputs(data[s:s + CROP_N])

    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (img, a, do, sh, co, fb) in pool.map(_process, enumerate(valid_starts)):
            batch_imgs[i]   = img
            batch_amps[i]   = a
            batch_domfs[i]  = do
            batch_sharps[i] = sh
            batch_codas[i]  = co
            batch_fbands[i] = fb

    batch_metas = _select_metas(
        [batch_amps, batch_domfs, batch_sharps, batch_codas, batch_fbands])
    embs = extractor([batch_imgs] + batch_metas, training=False).numpy()
    embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8)

    dists  = np.arccos(np.clip(embs @ tmpl_emb.T, -1.0, 1.0)) / np.pi
    scores = np.median(1.0 - dists, axis=1)

    timeline = []
    for i, s in enumerate(valid_starts):
        t_str = (trace.stats.starttime + s / FS).strftime("%Y-%m-%dT%H:%M:%S")
        timeline.append({"t": t_str, "score": round(float(scores[i]), 4),
                         "amp": round(start_amps[s], 1)})

    n_det = int((scores >= SNN_THRESHOLD).sum())
    print(f"SNN: {n_det} dets ({len(timeline)} windows) | ", end="", flush=True)
    return timeline, []


def run_stalta_on_trace(trace):
    """Trigger -> per-trigger duration floor -> amplitude gate -> merge -> merged-span floor.

    Mirrors extract_triggers / merge_triggers in sweeeeeep/sta_lta_sweep.ipynb, the chain that
    produced the reported operating points, so the continuous run and the benchmark day are the
    same detector. Amplitude is measured on the 2 Hz high-passed trace (trace.data), over the same
    80 s window an SNN/FM crop would cover, against the shared 200-count gate.
    """
    tr_filt      = trace.copy()
    tr_filt.data = sosfiltfilt(_stalta_bp_sos, tr_filt.data).astype(np.float32)
    cft          = classic_sta_lta(tr_filt.data, int(STA_SEC * FS), int(LTA_SEC * FS))
    data2        = trace.data
    n            = len(data2)

    trigs = []
    for on, off in trigger_onset(cft, THR_ON, THR_OFF):
        if (off - on) / FS < MIN_EVENT_S:
            continue
        a_end    = min(n, on + CROP_N)
        peak_amp = float(np.max(np.abs(data2[on:a_end]))) if a_end > on else 0.0
        if peak_amp < STALTA_AMP_FLOOR:
            continue
        trigs.append({"on": on, "off": off, "peak_amp": peak_amp,
                      "ratio_max": float(cft[on:off].max())})

    # Merge triggers separated by <= STALTA_MERGE_GAP_S: one physical event that repeatedly
    # crosses the threshold is counted once. Merged attributes are the max over members.
    gap_n  = int(STALTA_MERGE_GAP_S * FS)
    merged = []
    for tg in trigs:
        if merged and (tg["on"] - merged[-1]["off"]) <= gap_n:
            g = merged[-1]
            g["off"]       = max(g["off"], tg["off"])
            g["peak_amp"]  = max(g["peak_amp"], tg["peak_amp"])
            g["ratio_max"] = max(g["ratio_max"], tg["ratio_max"])
        else:
            merged.append(dict(tg))

    detections = []
    for g in merged:
        dur = (g["off"] - g["on"]) / FS
        if dur < STALTA_MIN_DETECTION_S:
            continue
        detections.append({
            "time":      trace.stats.starttime + g["on"] / FS,
            "ratio_max": g["ratio_max"],
            "peak_amp":  round(g["peak_amp"], 1),
            "dur_s":     round(dur, 2),
        })
    return detections, cft, tr_filt


def extract_snn_detections(timeline, threshold):
    # Above-threshold windows, sorted by time.
    hits = sorted(
        ({"time": UTCDateTime(e["t"]), "score": e["score"]}
         for e in timeline if e["score"] >= threshold),
        key=lambda d: d["time"],
    )
    # Merge windows within SNN_MERGE_GAP_S of the previous one (overlap dedup): with
    # STEP_S < CROP_S one physical event trips ~2 adjacent windows. Keep the peak window.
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


def save_detection_png(window, t_str, value, label, out_path, raw_window=None):
    t_sec = np.arange(len(window)) / FS
    if raw_window is not None:
        # three panels sharing the 0-80 s time axis:
        #   (0) raw 2 Hz-HP waveform, (1) 10-50 Hz waveform + envelope, (2) STFT of raw
        win_s = len(window) / FS
        snr, ev_dur, t_on, t_off, env, _thr = envelope_snr_dur(window, FS)
        ev_txt = f"{ev_dur:.0f} s" if ev_dur else "n/a"

        f, _, Zxx = scipy_stft(raw_window, **STFT_PARAMS)
        S     = 20.0 * np.log10(np.abs(Zxx) + 1e-10)
        fmask = f <= 60.0

        fig = plt.figure(figsize=(8.5, 6.0))
        gs  = fig.add_gridspec(3, 2, width_ratios=[40, 1],
                               height_ratios=[1.0, 1.0, 1.6],
                               hspace=0.16, wspace=0.03)
        ax0 = fig.add_subplot(gs[0, 0])
        ax1 = fig.add_subplot(gs[1, 0], sharex=ax0)
        ax2 = fig.add_subplot(gs[2, 0], sharex=ax0)
        cax = fig.add_subplot(gs[2, 1])

        ax0.plot(t_sec, raw_window, lw=0.5, color="0.4")
        ax0.set_title(f"{t_str}  |  SNR {snr:.0f}×  |  dur {ev_txt}  |  {label}", fontsize=8)
        ax0.set_ylabel("counts\n(raw, 2 Hz HP)", fontsize=7)
        ax0.tick_params(labelsize=6, labelbottom=False)

        ax1.plot(t_sec, window, lw=0.5, color="k")
        ax1.plot(t_sec, env, lw=0.6, color="tab:orange", alpha=0.85)
        ax1.set_ylabel("counts\n(10-50 Hz)", fontsize=7)
        ax1.tick_params(labelsize=6, labelbottom=False)

        im = ax2.imshow(S[fmask], origin="lower", aspect="auto",
                        extent=[0.0, win_s, float(f[fmask][0]), float(f[fmask][-1])],
                        cmap="viridis")
        for fb in (10, 50):
            ax2.axhline(fb, color="w", ls="--", lw=0.4, alpha=0.55)
        ax2.set_ylabel("freq (Hz)", fontsize=7)
        ax2.set_xlabel("time (s)", fontsize=7)
        ax2.set_xlim(0.0, win_s)
        ax2.tick_params(labelsize=6)

        if t_on is not None:
            for ax in (ax0, ax1, ax2):
                ax.axvline(t_on,  color="red", ls=":", lw=0.7)
                ax.axvline(t_off, color="red", ls=":", lw=0.7)

        cb = fig.colorbar(im, cax=cax)
        cb.set_label("dB", fontsize=6)
        cb.ax.tick_params(labelsize=5)

        fig.savefig(out_path, dpi=90, bbox_inches="tight")
        plt.close(fig)
        return
    fig, ax = plt.subplots(figsize=(8, 2))
    ax.plot(t_sec, window, lw=0.5, color="k")
    ax.set_title(f"{t_str}  |  {label}", fontsize=8)
    ax.set_xlabel("time (s)", fontsize=7)
    ax.set_ylabel("counts", fontsize=7)
    ax.tick_params(labelsize=6)
    plt.tight_layout()
    plt.savefig(out_path, dpi=80, bbox_inches="tight")
    plt.close(fig)


def _flush_detection_csvs(snn_rows, stalta_rows, snn_csv, stalta_csv):
    if not snn_rows and not stalta_rows:
        return
    if snn_rows:
        df_new = pd.DataFrame(snn_rows,
                              columns=["day", "station", "time", "score", "label", "type"])
        write_header = not os.path.exists(snn_csv)
        df_new.to_csv(snn_csv, mode="a", index=False, header=write_header)
        snn_rows.clear()
    if stalta_rows:
        df_new = pd.DataFrame(stalta_rows,
                              columns=["day", "station", "time", "ratio_max", "label", "type",
                                       # appended after "type" so the leading six columns keep
                                       # their old names and order (df_stalta in
                                       # model_evaluation.ipynb reads those)
                                       "peak_amp", "dur_s"])
        write_header = not os.path.exists(stalta_csv)
        df_new.to_csv(stalta_csv, mode="a", index=False, header=write_header)
        stalta_rows.clear()


# =============================================================================
# Main
# =============================================================================

def main():
    _insp_snn_dir    = os.path.join(RESULTS_DIR, "inspection", "SNN")
    _insp_stalta_dir = os.path.join(RESULTS_DIR, "inspection", "STALTA")
    os.makedirs(_insp_snn_dir,    exist_ok=True)
    os.makedirs(_insp_stalta_dir, exist_ok=True)

    _timelines_csv = os.path.join(RESULTS_DIR, "timelines.csv")
    snn_csv        = os.path.join(RESULTS_DIR, "snn_detections.csv")
    stalta_csv     = os.path.join(RESULTS_DIR, "stalta_detections.csv")

    _file_mode       = "a" if APPEND_RESULTS else "w"
    _write_tl_header = (not APPEND_RESULTS) or (not os.path.exists(_timelines_csv))

    _done_hours = set()
    if APPEND_RESULTS and os.path.exists(_timelines_csv):
        try:
            _existing_tl = pd.read_csv(_timelines_csv, usecols=["station", "time"])
            _existing_tl["time_utc"] = pd.to_datetime(_existing_tl["time"], utc=True)
            _existing_tl["day"]  = _existing_tl["time_utc"].dt.strftime("%Y-%m-%d")
            _existing_tl["hour"] = _existing_tl["time_utc"].dt.hour
            for _, row in _existing_tl[["day", "station", "hour"]].drop_duplicates().iterrows():
                _done_hours.add((row["day"], row["station"], int(row["hour"])))
            if _done_hours:
                n_pairs = len({(d, s) for d, s, h in _done_hours})
                print(f"Resuming — {len(_done_hours)} hour-slots already done "
                      f"across {n_pairs} (day, station) pairs.")
        except Exception as e:
            print(f"Warning: could not read existing timelines for resume check: {e}")

    all_snn_rows    = []
    all_stalta_rows = []

    if SNN_ENABLED:
        model = build_siamese_model(STFT_SHAPE, EMBEDDING_DIM)
        model.load_weights(MODEL_PATH)
        print(f"Model loaded: {MODEL_PATH}")
    else:
        model = None
        print("SNN disabled — STA/LTA only "
              f"(STA={STA_SEC}s, LTA={LTA_SEC}s, on={THR_ON}, off={THR_OFF}, "
              f"min_event={MIN_EVENT_S}s, amp>={STALTA_AMP_FLOOR}, "
              f"merge={STALTA_MERGE_GAP_S}s, min_det={STALTA_MIN_DETECTION_S}s)")

    _timelines_f = open(_timelines_csv, _file_mode, newline="")
    _timelines_w = csv.DictWriter(_timelines_f, fieldnames=["day", "station", "time", "score", "amp"])
    if _write_tl_header:
        _timelines_w.writeheader()

    print(f"{'Appending to' if APPEND_RESULTS else 'Overwriting'} CSVs in {RESULTS_DIR}")

    try:
        for day_str in EVAL_DAYS:
            for sta in STATIONS:
                if all((day_str, sta, h) in _done_hours for h in range(24)):
                    print(f"  SKIP {day_str} | {sta}  (all 24 hours already in CSV)")
                    continue

                print(f"\n=== {day_str} | {sta} ===")
                day_start = UTCDateTime(day_str)

                if SNN_ENABLED:
                    templates_sta = get_templates(TEMPLATE_STATION or sta)
                    tmpl_emb_sta  = compute_template_embeddings(templates_sta, model)
                else:
                    templates_sta, tmpl_emb_sta = None, None

                # Prefetch this (day, station)'s not-yet-done hours concurrently.
                # Each fetch_trace call is self-contained (own client, own
                # detrend/merge/highpass over its [h_start-warmup, h_end] segment),
                # so parallel fetching yields byte-identical per-hour traces.
                _hours_todo = [h for h in range(24)
                               if (day_str, sta, h) not in _done_hours]
                _fetch_pool = ThreadPoolExecutor(max_workers=FETCH_WORKERS)
                _futures = {
                    h: _fetch_pool.submit(
                        fetch_trace, sta,
                        (day_start + h * 3600) - STALTA_WARMUP_S,
                        # +CROP_S so an onset in the last seconds of the hour still gets a full
                        # 80 s amplitude window; triggers past h_end are dropped below so the
                        # overlap does not double-count with the next hour.
                        (day_start + h * 3600) + 3600 + CROP_S)
                    for h in _hours_todo
                }

                for hour in range(24):
                    if (day_str, sta, hour) in _done_hours:
                        continue

                    h_start = day_start + hour * 3600
                    h_end   = h_start + 3600
                    print(f"  {hour:02d}:00  ", end="", flush=True)

                    try:
                        trace = _futures.pop(hour).result(timeout=FETCH_TIMEOUT_S + 30)
                    except Exception as e:
                        print(f"FETCH FAILED: {e}")
                        continue

                    if STALTA_ENABLED:
                        stalta_dets, cft, tr_filt = run_stalta_on_trace(trace)
                        stalta_dets = [d for d in stalta_dets
                                       if h_start <= d["time"] < h_end]
                        print(f"STA/LTA: {len(stalta_dets)} dets | ", end="", flush=True)
                    else:
                        stalta_dets, cft, tr_filt = [], None, None

                    for d in stalta_dets:
                        all_stalta_rows.append({
                            "day":       day_str,
                            "station":   sta,
                            "time":      str(d["time"]),
                            "ratio_max": d["ratio_max"],
                            "label":     "",
                            "type":      "",
                            "peak_amp":  d["peak_amp"],
                            "dur_s":     d["dur_s"],
                        })
                        if not STALTA_PNG_ENABLED:
                            continue
                        det_sample = int((d["time"] - trace.stats.starttime) * FS)
                        w_start = max(0, det_sample)
                        w_end   = min(len(tr_filt.data), w_start + CROP_N)
                        if w_end - w_start == CROP_N:
                            window_filt = tr_filt.data[w_start:w_end].copy()
                            t_safe = str(d["time"]).replace(":", "-").replace(".", "-")[:19]
                            fname  = f"{sta}_{t_safe}_ratio{d['ratio_max']:.2f}.png"
                            save_detection_png(
                                window_filt, str(d["time"])[:19],
                                d["ratio_max"], f"STA/LTA ratio={d['ratio_max']:.2f}",
                                os.path.join(_insp_stalta_dir, fname))

                    if SNN_ENABLED:
                        trace_hour = trace.copy().trim(h_start, h_end)
                        timeline, _ = run_detection(trace_hour, tmpl_emb_sta, model)
                        snn_dets    = extract_snn_detections(timeline, SNN_THRESHOLD)
                        print(flush=True)

                        for e in timeline:
                            _timelines_w.writerow({
                                "day":     day_str,
                                "station": sta,
                                "time":    e["t"] + "Z",
                                "score":   e["score"],
                                "amp":     e["amp"],
                            })
                    else:
                        trace_hour, timeline, snn_dets = None, [], []
                        print(flush=True)
                        # One marker row per completed hour so the resume check
                        # (_done_hours from timelines.csv) still works without SNN scores.
                        _timelines_w.writerow({
                            "day":     day_str,
                            "station": sta,
                            "time":    h_start.strftime("%Y-%m-%dT%H:%M:%S") + "Z",
                            "score":   "",
                            "amp":     "",
                        })
                    _timelines_f.flush()

                    for d in snn_dets:
                        all_snn_rows.append({
                            "day":     day_str,
                            "station": sta,
                            "time":    str(d["time"]),
                            "score":   d["score"],
                            "label":   "",
                            "type":    "",
                        })
                        if not SNN_PNG_ENABLED:
                            continue
                        det_sample = int((d["time"] - trace_hour.stats.starttime) * FS)
                        w_start = max(0, det_sample)
                        w_end   = min(len(trace_hour.data), w_start + CROP_N)
                        if w_end - w_start == CROP_N:
                            raw_window  = trace_hour.data[w_start:w_end].astype(np.float32)
                            window_filt = sosfiltfilt(_bp_sos, raw_window)
                            t_safe = str(d["time"]).replace(":", "-").replace(".", "-")[:19]
                            fname  = f"{sta}_{t_safe}_score{d['score']:.4f}.png"
                            save_detection_png(
                                window_filt, str(d["time"])[:19],
                                d["score"], f"SNN score={d['score']:.4f}",
                                os.path.join(_insp_snn_dir, fname),
                                raw_window=raw_window)

                    del trace, trace_hour, cft, tr_filt, timeline
                    gc.collect()

                    # Reset TF graph every 6 hours to release accumulated allocations
                    if SNN_ENABLED and hour % 6 == 5:
                        del model
                        gc.collect()
                        tf.keras.backend.clear_session()
                        model        = build_siamese_model(STFT_SHAPE, EMBEDDING_DIM)
                        model.load_weights(MODEL_PATH)
                        tmpl_emb_sta = compute_template_embeddings(templates_sta, model)
                        gc.collect()

                _fetch_pool.shutdown(wait=True)
                _flush_detection_csvs(all_snn_rows, all_stalta_rows, snn_csv, stalta_csv)

                del templates_sta, tmpl_emb_sta
                gc.collect()
                print(f"  [{day_str} | {sta} done — results saved]")

    finally:
        _flush_detection_csvs(all_snn_rows, all_stalta_rows, snn_csv, stalta_csv)
        _timelines_f.close()

    _n_snn    = len(pd.read_csv(snn_csv))    if os.path.exists(snn_csv)    else 0
    _n_stalta = len(pd.read_csv(stalta_csv)) if os.path.exists(stalta_csv) else 0
    print(f"\nDone.  SNN: {_n_snn} detections | STA/LTA: {_n_stalta} detections (total in CSV)")
    print(f"Timeline CSV: {_timelines_csv}")


if __name__ == "__main__":
    main()
