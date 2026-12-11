"""Candidate-level performance of every detector run on the labelled test days.

Each labelled candidate is one item (label `correct` = positive; `incorrect` and `unclear`
= negative, as in the thesis). A run's score for a candidate is its maximum window score
over the windows whose start lies in [t_on, t_off - 80 s], the windows the candidate was
merged from; the candidate is detected when that score clears the run's operating threshold.
  SNN      9 runs (W1-W3 x seed1-3), threshold 0.60
  FM       3 runs (one template bank per window), threshold 0.952
  STA/LTA  1 run, detected = a trigger in [t_on, t_off], score = ratio_max (0 without one)
AUC is threshold-free (rank of positives over negatives), so it compares runs independently
of the operating thresholds.

Writes  results/evaluation/performance.csv          one row per run x day x station
        results/evaluation/candidate_scores.csv     every candidate with every run's score
Usage   python scripts/evaluate_labels.py            (sed env)
"""
import glob, os, sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_label_sheet as L    # noqa: E402
B = L.B

SNN_THR, FM_THR = 0.60, 0.952
EVAL_DIR = os.path.join(L.PAPER_DIR, "results", "evaluation")


def load_labels():
    lab = pd.concat([pd.read_excel(os.path.join(L.OUT_DIR, d, f"labeling_{d}.xlsx")) for d in L.DAYS],
                    ignore_index=True)
    lab["label"] = lab.label.astype(str).str.strip().str.lower()
    bad = lab[~lab.label.isin(["correct", "incorrect", "unclear"])]
    if len(bad):
        sys.exit(f"ERROR: {len(bad)} candidates without a valid label, e.g. {bad[['day', 'rank']].head().values}")
    lab["on"], lab["off"] = lab.t_on_utc.map(B._ts), lab.t_off_utc.map(B._ts)
    lab["y"] = lab.label == "correct"
    return lab


def runs():
    """[(column, method, window, seed, path, threshold)]"""
    out = []
    for p in sorted(glob.glob(os.path.join(L.DET_DIR, "windows_*", "W*", "seed*", "timelines.csv"))):
        w, s = p.split(os.sep)[-3:-1]
        out.append((f"SNN {w} {s}", "SNN", w, s, p, SNN_THR))
    for p in sorted(glob.glob(os.path.join(L.DET_DIR, "fm", "W*", "fm_timelines.csv"))):
        w = p.split(os.sep)[-2]
        out.append((f"FM {w}", "FM", w, "-", p, FM_THR))
    return out


def window_max(lab, path):
    t = pd.read_csv(path).dropna(subset=["score"])
    t["ts"] = pd.to_datetime(t.time, utc=True).astype("int64") / 1e9
    g = {k: v for k, v in t.groupby(["day", "station"])}
    out = np.zeros(len(lab))
    for i, r in enumerate(lab.itertuples()):
        v = g[(r.day, r.station)]
        v = v.score[(v.ts >= r.on) & (v.ts <= r.off - L.CROP_S)]
        out[i] = v.max() if len(v) else 0.0
    return out


def auc(s, y):
    p, n = s[y], s[~y]
    if not len(p) or not len(n):
        return np.nan
    return ((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n))


def metrics(s, d, y):
    tp, fp, fn, tn = (d & y).sum(), (d & ~y).sum(), (~d & y).sum(), (~d & ~y).sum()
    return {"n_pos": int(y.sum()), "n_neg": int((~y).sum()), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "F1": 2 * tp / max(2 * tp + fp + fn, 1), "AUC": auc(s, y)}


def main():
    lab = load_labels()
    cols = []
    for col, method, w, s, path, thr in runs():
        lab[col] = window_max(lab, path)
        lab[col + " det"] = lab[col] >= thr
        cols.append((col, method, w, s))
    st = pd.read_csv(os.path.join(L.DET_DIR, "stalta", "stalta_detections.csv"))
    st["ts"] = pd.to_datetime(st.time, utc=True).astype("int64") / 1e9
    ratio = []
    for r in lab.itertuples():
        m = (st.day == r.day) & (st.station == r.station) & (st.ts >= r.on) & (st.ts <= r.off)
        ratio.append(st.ratio_max[m].max() if m.any() else 0.0)
    lab["STA/LTA"] = ratio
    lab["STA/LTA det"] = lab["STA/LTA"] > 0
    cols.append(("STA/LTA", "STA/LTA", "-", "-"))

    rows = []
    for day in L.DAYS + ["all"]:
        for sta in L.STATIONS + ["both"]:
            m = ((lab.day == day) | (day == "all")) & ((lab.station == sta) | (sta == "both"))
            y = lab.y[m].to_numpy()
            for col, method, w, s in cols:
                rows.append({"method": method, "window": w, "seed": s, "day": day, "station": sta,
                             **metrics(lab[col][m].to_numpy(), lab[col + " det"][m].to_numpy(), y)})
    perf = pd.DataFrame(rows)
    os.makedirs(EVAL_DIR, exist_ok=True)
    perf.round(4).to_csv(os.path.join(EVAL_DIR, "performance.csv"), index=False)
    keep = ["day", "rank", "station", "t_on_utc", "t_off_utc", "peak_amp", "dur_s", "n_win", "label", "notes",
            "png_path"] + [c for c, *_ in cols]
    lab[keep].round(4).to_csv(os.path.join(EVAL_DIR, "candidate_scores.csv"), index=False)

    pd.set_option("display.width", 250)
    both = perf[perf.station == "both"]
    print("labels:", lab.groupby("day").label.value_counts().unstack(fill_value=0).to_dict("index"))
    for metric in ("F1", "precision", "recall", "AUC"):
        t = both.pivot_table(index=["method", "window", "seed"], columns="day", values=metric, sort=False)
        print(f"\n{metric} (both stations)\n{t.round(3).to_string()}")
    print(f"\n-> {EVAL_DIR}")


if __name__ == "__main__":
    main()
