"""Figure 4 (outline): SNN detection pipeline, thesis Fig 23 with the four example windows of
thesis Fig 9 as its query (Anne: F2 is not needed as its own figure; user, 2026-11-12: F4b,
minimal changes, the four waveforms on the left in place of the single query crop, the
template row smaller to make room).

The pipeline is the thesis PlotNeuralNet drawing (snn_infer_stack.py), copied unchanged into
plotneuralnet/ with its helpers, layers and image assets; plotneuralnet/F4_pipeline.py is that
script with the changes listed in its docstring. This script
  1. redraws the four thesis Fig 9 windows (same recordings, same 80 s crops and 5-80 Hz
     band-pass as dataset_overview.ipynb) exactly like the template panels (_save_tmpl_waveform
     in SNNRockfallBlatten.ipynb: figure size, axes rectangle, y-limits, peak-normalised), in
     the F2 class colours, so query and template traces have the same size;
  2. draws the query STFT from the first window (the emergent rockfall) with the notebook's
     query/template STFT code (waveform_to_stft + _save_tmpl_stft panel 0), so it matches the
     trace beside it and has the template STFTs' size;
  3. generates and compiles the TikZ drawing (pdflatex) and exports it.
v2 (user, 2026-11-12): query and template panels the same size and lined up, the query STFT
from the emergent rockfall, "rockfall templates", formatting pass.
v3 (user, 2026-11-13): the Query / Rockfall templates tags small and light (were 12 pt bold on grey).
v4 (user, 2026-11-13): template traces in the rockfall green of the query examples (were black).

Writes  figures/F4_pipeline_v4.pdf and .png  (panels in plotneuralnet/img/)
Usage   python scripts/fig4_pipeline.py   (sed env; needs MiKTeX pdflatex and pdftoppm)
"""
import glob
import os
import shutil
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from PIL import Image
from scipy.signal import butter, sosfiltfilt, stft

PAPER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PNN = os.path.join(PAPER_DIR, "plotneuralnet")
OUT = os.path.join(PAPER_DIR, "figures", "F4_pipeline_v4")
WF_DIR = r"C:\rescue\Bureaublad\AGP\Github\SNNRockfallBlatten\waveformdata"

# detection/detect.py constants (not imported: the module runs a detection on import)
FS = 200
CROP_N = 80 * FS
ONSET_POS = 25 * FS                       # TEMPLATE_ONSET_POS_S: onset 25 s into the crop
BP_SOS = butter(2, [5, 80], btype="bandpass", fs=FS, output="sos")

# thesis Fig 9 rows (dataset_overview.ipynb, PRESENTATION = False), F2 class colours
EXAMPLES = [("tp", r"picked_events_catalog_final\BLA02\TP\BLA02_2025-08-16T02-20-20.npz", "tab:green"),
            ("tp", r"picked_events_catalog_final\BLA01\TP\BLA01_2025-08-18T02-46-49.npz", "tab:green"),
            ("noise", r"noise_waveforms\BLA01\BLA01_2025-08-15T00-38-12.npz", "tab:gray"),
            ("eq", r"earthquakes_100km_curated\eq_369_M0.6_2025-08-31T04-26-09_2km_BLA02.npz", "tab:red")]
# template panel geometry (SNNRockfallBlatten.ipynb, template stack cell)
WF_FIGSIZE = (6.2, 1.6)
WF_RECT = [0.13, 0.22, 0.72, 0.70]
STFT_FIGSIZE = (6.2, 2.4)
STFT_RECT = [0.13, 0.22, 0.72, 0.70]
CBAR_RECT = [0.875, 0.22, 0.025, 0.70]
# model input (SNNRockfallBlatten.ipynb): 1.28 s windows, 0.64 s hop, 97 bins in 5-80 Hz
STFT_PARAMS = dict(fs=FS, nperseg=256, noverlap=128, nfft=256, boundary="zeros", padded=False)
F_LO, F_HI = 5, 80
GAMMA = 0.3                               # display stretch of the thesis STFT panels
FONT = 12


def crop80(wf, onset):
    start = int(max(0, min(onset - ONSET_POS, len(wf) - CROP_N)))
    return wf[start:start + CROP_N]


def noise_crop(path):
    """The notebook crops noise at a random offset: replay its rng(14) stream up to this file."""
    rng = np.random.default_rng(14)
    for station in ("BLA01", "BLA02"):
        for fp in sorted(glob.glob(os.path.join(WF_DIR, "noise_waveforms", station, "*.npz"))):
            wf = np.load(fp)["data"].astype(np.float32)
            if wf.shape[0] < CROP_N:
                continue
            room = wf.shape[0] - CROP_N
            start = int(rng.integers(0, room)) if room > 0 else 0
            if os.path.samefile(fp, path):
                return wf[start:start + CROP_N]
    raise FileNotFoundError(path)


def load(cls, rel):
    path = os.path.join(WF_DIR, rel)
    d = np.load(path)
    if cls == "noise":
        wf = noise_crop(path)
    elif cls == "tp":
        sta = os.path.basename(path)[:5].lower()
        raw = d[f"filtered_{sta}"] if f"filtered_{sta}" in d else d["filtered"]
        wf = crop80(raw.astype(np.float32), int(d["onset_sample"]) if "onset_sample" in d else ONSET_POS)
    else:
        wf = crop80(d["filtered"].astype(np.float32), int(d["onset_sample"]))
    return sosfiltfilt(BP_SOS, wf)


def draw_examples():
    """Returns the band-passed windows; panels as _save_tmpl_waveform, in class colours."""
    wfs = []
    for i, (cls, rel, col) in enumerate(EXAMPLES, start=1):
        wf = load(cls, rel)
        wfs.append(wf)
        wf = wf / (np.abs(wf).max() + 1e-12)
        t = np.arange(len(wf)) / FS
        fig = plt.figure(figsize=WF_FIGSIZE)
        ax = fig.add_axes(WF_RECT)
        ax.plot(t, wf, color=col, lw=0.5)
        ax.set_xlim(t[0], t[-1])
        ax.set_ylim(-1.05, 1.20)
        ax.axis("off")
        fig.savefig(os.path.join(PNN, "img", f"example_{i}.png"), dpi=200, transparent=True)
        plt.close(fig)
        print(f"example_{i}: {os.path.basename(rel)}")
    return wfs


def draw_query_stft(wf, out_name):
    """waveform_to_stft (band-pass already applied by load) + _save_tmpl_stft(panel=0)."""
    wf = wf / (np.max(np.abs(wf)) + 1e-8)
    _, _, z = stft(wf, **STFT_PARAMS)
    f_res = FS / STFT_PARAMS["nfft"]
    mag = np.abs(z)[round(F_LO / f_res): round(F_HI / f_res) + 1]
    assert mag.shape == (97, 126), mag.shape
    disp = (mag / (mag.max() + 1e-12)) ** GAMMA
    hop = STFT_PARAMS["nperseg"] - STFT_PARAMS["noverlap"]
    t_axis = np.arange(mag.shape[1]) * hop / FS
    f_axis = np.linspace(F_LO, F_HI, mag.shape[0])

    fig = plt.figure(figsize=STFT_FIGSIZE)
    ax = fig.add_axes(STFT_RECT)
    cax = fig.add_axes(CBAR_RECT)
    im = ax.pcolormesh(t_axis, f_axis, disp, cmap="viridis", shading="auto", vmin=0.0, vmax=1.0)
    ax.set_xticks([0, 40, 80])
    ax.set_yticks([F_LO, F_HI])
    ax.tick_params(labelsize=13)
    ax.set_xlabel("[sec]", fontsize=FONT)
    ax.set_ylabel("[Hz]", fontsize=FONT)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("norm. ampl.", fontsize=FONT)
    cbar.set_ticks([0.0, 0.5, 1.0])
    cbar.ax.tick_params(labelsize=10)
    fig.savefig(os.path.join(PNN, "img", out_name), dpi=200, transparent=True)
    plt.close(fig)
    print(f"{out_name}: STFT of example_1")


def green_templates():
    """Thesis template traces (black on transparent) recoloured to the rockfall class colour;
    the alpha channel, and so the antialiasing, is kept. Writes img/tmpl_wf_green_*.png."""
    rgb = np.array([round(255 * c) for c in to_rgb("tab:green")], dtype=np.uint8)
    for i in range(1, 5):
        a = np.asarray(Image.open(os.path.join(PNN, "img", f"tmpl_wf_{i}.png")).convert("RGBA")).copy()
        a[..., :3] = rgb
        Image.fromarray(a).save(os.path.join(PNN, "img", f"tmpl_wf_green_{i}.png"))


def main():
    wfs = draw_examples()
    draw_query_stft(wfs[0], "example_1_stft.png")
    green_templates()
    subprocess.run([sys.executable, "-W", "ignore", "F4_pipeline.py"], cwd=PNN, check=True,
                   stdout=subprocess.DEVNULL)   # tikzeng echoes the whole .tex
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "F4_pipeline.tex"], cwd=PNN,
                   check=True, stdout=subprocess.DEVNULL)
    shutil.copy2(os.path.join(PNN, "F4_pipeline.pdf"), OUT + ".pdf")
    subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", OUT + ".pdf", OUT], check=True)
    print(f"-> {OUT}.pdf/.png")


if __name__ == "__main__":
    main()
