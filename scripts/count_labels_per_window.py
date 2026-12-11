"""Labelled data per training window (paper Table 2).

Replicates the loaders and the source-event grouping (_event_key, 60 s
single-linkage over the filename timestamp) of training/SNN_paper_training.ipynb,
so the counts here are exactly what each window's model sees.

Columns
  records : station recordings (one .npz per station) inside the window
  BLA01 / BLA02 : records per station
  events  : source events (co-recordings at both stations merged) -- the unit
            of the train/val split
  both_sta: events recorded at both stations
  crops   : training samples after augmentation (rockfall/eq: N_CROPS=3 random
            crops; noise: original + time-reversed)

Usage: python scripts/count_labels_per_window.py
"""
import glob, os, re, datetime, csv
import numpy as np
from collections import Counter

PAPER_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR    = os.path.join(PAPER_DIR, 'data')
CATALOG_DIR = os.path.join(DATA_DIR, 'picked_events_catalog_final')
NOISE_DIR   = os.path.join(DATA_DIR, 'noise_waveforms')
EQ_DIR      = os.path.join(DATA_DIR, 'earthquakes_100km_curated')
OUT_CSV     = os.path.join(PAPER_DIR, 'results', 'label_counts_per_window.csv')

FS, CROP_N, N_CROPS = 200, 80 * 200, 3
AUG = {'rockfall': N_CROPS, 'noise': 2, 'earthquake': N_CROPS}

# end exclusive, i.e. the last listed day is included in full
TRAIN_WINDOWS = {
    'W1': ('2025-08-13', '2025-08-21'),   # 13-20 Aug 2025
    'W2': ('2025-08-13', '2025-08-28'),   # 13-27 Aug 2025
    'W3': ('2025-08-13', '2025-09-04'),   # 13 Aug - 3 Sep 2025
}

_TS_RE = re.compile(r'\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}')


def ts(fname):
    return datetime.datetime.strptime(_TS_RE.search(fname).group(0), '%Y-%m-%dT%H-%M-%S')


def _event_key(fnames, tol_s=60):
    t = [ts(f) for f in fnames]
    order = sorted(range(len(t)), key=lambda i: (t[i], fnames[i]))
    keys, gid, prev = [None] * len(t), 0, None
    for i in order:
        if prev is None or (t[i] - prev).total_seconds() > tol_s:
            gid += 1
        keys[i] = 'g%04d' % gid
        prev = t[i]
    return np.array(keys)


def load(cls):
    """(filename, station) for every record the notebook loader keeps (>= 80 s)."""
    recs = []
    if cls == 'rockfall':
        for sta in ('BLA01', 'BLA02'):
            for f in sorted(glob.glob(os.path.join(CATALOG_DIR, sta, 'TP', '*.npz'))):
                d, k = np.load(f), f'filtered_{sta.lower()}'
                if (d[k] if k in d else d['filtered']).shape[0] >= CROP_N:
                    recs.append((os.path.basename(f), sta))
    elif cls == 'noise':
        for sta in ('BLA01', 'BLA02'):
            for f in sorted(glob.glob(os.path.join(NOISE_DIR, sta, '*.npz'))):
                if np.load(f)['data'].shape[0] >= CROP_N:
                    recs.append((os.path.basename(f), sta))
    else:
        for f in sorted(glob.glob(os.path.join(EQ_DIR, '*.npz'))):
            d = np.load(f)
            if d['filtered'].shape[0] >= CROP_N:
                recs.append((os.path.basename(f), str(d['station'])))
    return recs


def main():
    rows = []
    for cls in ('rockfall', 'noise', 'earthquake'):
        recs   = load(cls)
        groups = _event_key([r[0] for r in recs])      # grouped over the full catalogue, as in the notebook
        g_t0   = {}
        for r, g in zip(recs, groups):
            g_t0[g] = min(g_t0.get(g, ts(r[0])), ts(r[0]))
        for w, (a, b) in TRAIN_WINDOWS.items():
            a, b = datetime.datetime.fromisoformat(a), datetime.datetime.fromisoformat(b)
            keep = [a <= g_t0[g] < b for g in groups]   # a source event is in the window by its first record
            kr   = [r for r, k in zip(recs, keep) if k]
            kg   = Counter(g for g, k in zip(groups, keep) if k)
            rows.append({'window': w, 'class': cls, 'records': len(kr),
                         'BLA01': sum(r[1] == 'BLA01' for r in kr),
                         'BLA02': sum(r[1] == 'BLA02' for r in kr),
                         'events': len(kg), 'both_sta': sum(v >= 2 for v in kg.values()),
                         'crops': len(kr) * AUG[cls]})

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    print(f"{'window':6s} {'class':11s} {'records':>7s} {'BLA01':>6s} {'BLA02':>6s} {'events':>7s} {'both_sta':>8s} {'crops':>6s}")
    for r in sorted(rows, key=lambda r: (r['window'], ['rockfall', 'noise', 'earthquake'].index(r['class']))):
        print(f"{r['window']:6s} {r['class']:11s} {r['records']:7d} {r['BLA01']:6d} {r['BLA02']:6d} "
              f"{r['events']:7d} {r['both_sta']:8d} {r['crops']:6d}")
    print(f'\nwrote {OUT_CSV}')


if __name__ == '__main__':
    main()
