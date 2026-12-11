"""Build the catalogue files for the Zenodo release in results/catalogues/.

Writes
  training_records.csv     every labelled training record (rockfall, noise, earthquake) the
                           notebook loader keeps, with its source-event id and W1/W2/W3 membership.
                           Waveforms are not redistributed; the 9S waveforms are restricted (access via SED).
  evaluation_candidates.csv  the 1355 labelled candidates of the seven evaluation days with
                           the scores of every run (copy of results/evaluation_pooled/candidate_scores.csv).
  season_<run>.csv         the August to December 2025 catalogues at the tuned operating points
                           (copies of results/catalogue_tuned/), plus operating_points.csv.
  README.md                column descriptions.

Usage: python scripts/build_release_catalogues.py
"""
import csv, datetime, os, shutil, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import count_labels_per_window as L  # same loaders, event grouping and windows as Table 2

PAPER_DIR = os.path.dirname(HERE)
OUT = os.path.join(PAPER_DIR, 'results', 'catalogues')


def onset_utc(cls, fname, sta):
    if cls == 'noise':
        d = np.load(os.path.join(L.NOISE_DIR, sta, fname))
        if 'starttime' in d.files:
            return str(d['starttime']), 'record start'
        return L.ts(fname).strftime('%Y-%m-%dT%H:%M:%SZ'), 'record start'
    if cls == 'earthquake':
        d = np.load(os.path.join(L.EQ_DIR, fname))
        t = datetime.datetime.fromtimestamp(float(d['arrival_unix']), datetime.timezone.utc)
        return t.strftime('%Y-%m-%dT%H:%M:%S.%fZ'), f"M{float(d['magnitude']):.1f}, {float(d['dist_km']):.0f} km"
    d = np.load(os.path.join(L.CATALOG_DIR, sta, 'TP', fname))
    t = L.ts(fname) + datetime.timedelta(seconds=int(d['onset_sample']) / L.FS)
    return t.strftime('%Y-%m-%dT%H:%M:%SZ'), ''


def training_records():
    rows = []
    wins = {w: tuple(datetime.datetime.fromisoformat(x) for x in ab) for w, ab in L.TRAIN_WINDOWS.items()}
    for cls in ('rockfall', 'noise', 'earthquake'):
        recs = L.load(cls)
        groups = L._event_key([r[0] for r in recs])
        g_t0 = {}
        for r, g in zip(recs, groups):
            g_t0[g] = min(g_t0.get(g, L.ts(r[0])), L.ts(r[0]))
        for (fname, sta), g in zip(recs, groups):
            t, note = onset_utc(cls, fname, sta)
            row = {'class': cls, 'station': sta, 'channel': f'9S.{sta}..HH1', 'time_utc': t,
                   'event_id': f'{cls[:2]}_{g}', 'note': note, 'source_file': fname}
            for w, (a, b) in wins.items():
                row[f'in_{w}'] = int(a <= g_t0[g] < b)
            rows.append(row)
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = training_records()
    with open(os.path.join(OUT, 'training_records.csv'), 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    # sanity check against Table 2 (label_counts_per_window.csv)
    with open(os.path.join(PAPER_DIR, 'results', 'label_counts_per_window.csv')) as fh:
        for t2 in csv.DictReader(fh):
            n = sum(r['class'] == t2['class'] and r[f"in_{t2['window']}"] == 1 for r in rows)
            assert n == int(t2['records']), (t2, n)
    print(f'training_records.csv: {len(rows)} records, matches Table 2')

    shutil.copy(os.path.join(PAPER_DIR, 'results', 'evaluation_pooled', 'candidate_scores.csv'),
                os.path.join(OUT, 'evaluation_candidates.csv'))
    cat = os.path.join(PAPER_DIR, 'results', 'catalogue_tuned')
    for f in ('snn_W1_seed1', 'snn_W2_seed1', 'snn_W3_seed1', 'stalta'):
        shutil.copy(os.path.join(cat, f + '.csv'), os.path.join(OUT, f'season_{f}.csv'))
    shutil.copy(os.path.join(cat, 'operating_points_used.csv'), os.path.join(OUT, 'operating_points.csv'))
    print('wrote', OUT)


if __name__ == '__main__':
    main()
