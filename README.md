# Blatten SNN paper

<img width="3046" height="2718" alt="F7_season_timeline_v5" src="https://github.com/user-attachments/assets/60cdd266-0cdf-44e8-9c5a-f6879e45e695" />
<img width="2176" height="1754" alt="F4_pipeline_v12" src="https://github.com/user-attachments/assets/38b44762-9707-4bc7-81dc-8c248d52b7be" />

The code, trained models, catalogues and labels for the paper on a siamese neural network
rockfall detector at Blatten (Lötschental, Switzerland), stations 9S.BLA01 and 9S.BLA02.

```
training/             training notebook
models/               trained models, 9 runs (3 seeds for W1, W2, W3 each)
detection/            detect.py (SNN, STA/LTA), detect_fm.py (FM baseline)
results/catalogues/   training records, evaluation candidates, season catalogues, operating points
results/labelling/    labelling criteria and labels per evaluation day
figures/              paper and supplement figures
```

```
python detection/detect.py models/windows_22_10_2026_1159/W1/seed1 2025-09-05 2025-09-07
python detection/detect.py --stalta 2025-09-05 2025-09-07
```

Environments: `environment_tf215.yml` (training, detection), `environment.yml` (analysis).

## Data availability

The waveforms are from the 9S network (https://doi.org/10.12686/SED/NETWORKS/XP). All times
in the catalogues are UTC.

## Licence

MIT, see `LICENSE`.
