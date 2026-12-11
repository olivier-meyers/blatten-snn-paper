# Blatten SNN paper

Code, trained models, catalogues and labels for the paper on Siamese neural network (SNN)
rockfall detection at Blatten (Lötschental, Switzerland). The paper tests how detection
performance changes with 1, 2 or 3 weeks of labelled data after station installation (W1, W2,
W3), compared with STA/LTA and a frozen foundation-model (FM) baseline, at stations 9S.BLA01
and 9S.BLA02.

```
training/     SNN_paper_training.ipynb, the training notebook
models/       windows_<timestamp>/<W>/seed<s>/: weights (.keras, best.weights.h5), history.csv,
              summary.json for all 9 runs (W1, W2, W3 x 3 seeds)
detection/    detect.py (SNN and STA/LTA), detect_fm.py (frozen FM baseline)
results/catalogues/   training records, labelled evaluation candidates, season catalogues,
              operating points
results/labelling/    labelling criteria and the labelling sheet of each evaluation day
figures/paper_2026-12-02/   paper and supplement figures
```

## Data availability

The waveforms (network 9S, https://doi.org/10.12686/SED/NETWORKS/XP) are restricted and not
included; access can be requested from the Swiss Seismological Service (SED). The FM weights
(EnCodec, `STEAD_ch*.pth`) are available from the Zenodo record of the foundation model cited
in the paper.

## Running the detection

Each `summary.json` stores the window, the train-only z-score constants and the template bank
per station; `detect.py` takes a seed directory and uses exactly those. It needs an EIDA token
with access to 9S (path set in the script header) and caches MiniSEED in `data/`.

```
python detection/detect.py models/windows_22_10_2026_1159/W1/seed1 2025-09-05 2025-09-07
python detection/detect.py --stalta 2025-09-05 2025-09-07
python detection/detect_fm.py models/windows_22_10_2026_1159/W1/seed1 2025-09-05 2025-09-07
```

Environments:
- `environment_tf215.yml`: training and `detect.py` (Python 3.9, TensorFlow 2.10.1, obspy 1.3.0).
- `environment.yml`: analysis (Python 3.12); `detect_fm.py` additionally needs torch 2.6.0 and
  transformers 4.44.2.

## Catalogues

All times are UTC. Channels are 9S.BLA01..HH1 and 9S.BLA02..HH1.

**training_records.csv**: the 608 labelled training records, one row per station recording.

| column | meaning |
|---|---|
| class | rockfall, noise or earthquake |
| station, channel | recording station |
| time_utc | rockfall: picked onset; earthquake: arrival time; noise: record start |
| event_id | source event (recordings at both stations within 60 s share an id); the unit of the train/validation split |
| note | earthquakes: magnitude and epicentral distance |
| source_file | file name in the original archive |
| in_W1, in_W2, in_W3 | 1 if the record is in the 1, 2 or 3 week training window (13 Aug to 20 Aug, 27 Aug, 3 Sep 2025) |

**evaluation_candidates.csv**: the 1355 labelled candidates of the seven evaluation days (5, 6,
7, 17, 27, 30 Sep and 23 Oct 2025). A candidate is an 80 s window (merged over overlaps) with a
peak amplitude of at least 200 counts.

| column | meaning |
|---|---|
| day, rank, station | evaluation day, candidate number, station |
| t_on_utc, t_off_utc | candidate start and end |
| peak_amp | peak absolute amplitude after a 2 Hz high-pass, in counts |
| label, y | manual label (correct = rockfall, incorrect = not rockfall, unclear); y is True for rockfall only |
| FM_W*, SNN_W*_seed* | highest window score of each run inside the candidate |
| STALTA | highest trigger-on threshold at which the tuned STA/LTA still detects the candidate (0 = never) |

**season_\*.csv**: continuous catalogues from 13 August to 31 December 2025, at the operating
points in `operating_points.csv` (seed 1 for the SNN).

| column | meaning |
|---|---|
| station, t_on, t_off, dur_s | detection and its duration in seconds |
| n_win / n_trig | merged SNN windows / STA/LTA triggers |
| peak_amp | peak amplitude in counts |
| max_score / ratio_max | highest SNN score / highest STA/LTA ratio in the detection |

## Labelling

`results/labelling/labelling_criteria.txt` gives the criteria; `labeling_<day>.xlsx` holds the
manual labels of each evaluation day.

## Licence

MIT, see `LICENSE`.
