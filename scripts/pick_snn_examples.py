"""Example review PNGs (with SNN scores) of where the SNN fails and where it works as trained.

  1_false_alarm   labelled incorrect, most SNN runs >= 0.60 (your notes: mostly the windowing
                  effect, a short pulse in the last ~20 s of an 80 s window)
  2_missed        labelled correct, few SNN runs >= 0.60
  3_as_trained    labelled correct with all 9 runs >= 0.60 (notes "beauty" first), plus incorrect
                  candidates the SNN rejects while STA/LTA triggers (earthquakes, loud non-rockfall)
Picks are by vote count and your notes, N_PER per folder; index.csv lists why each was picked.

Writes  results/snn_examples/<folder>/   copies of png_scored/ files, prefixed by day
Usage   python scripts/evaluate_labels.py; python scripts/pick_snn_examples.py   (sed env)
"""
import os, shutil, sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_label_sheet as L    # noqa: E402

N_PER = 12
OUT = os.path.join(L.PAPER_DIR, "results", "snn_examples")


def main():
    c = pd.read_csv(os.path.join(L.PAPER_DIR, "results", "evaluation", "candidate_scores.csv"))
    snn = [k for k in c.columns if k.startswith("SNN ")]
    c["votes"] = (c[snn] >= 0.60).sum(axis=1)
    c["snn_median"] = c[snn].median(axis=1)
    notes = c.notes.fillna("").str.lower()
    c["noted"] = notes != ""

    fa = c[(c.label != "correct") & (c.votes >= 4)].copy()
    fa["prio"] = notes[fa.index].str.contains("window")
    fa = fa.sort_values(["prio", "votes", "snn_median"], ascending=False).head(N_PER)
    fa["why"] = "incorrect, " + fa.votes.astype(str) + "/9 runs >= 0.60"

    ms = c[(c.label == "correct") & (c.votes <= 2)].copy()
    ms["prio"] = notes[ms.index].str.contains("mistake|false negative|bad snn|higher snn")
    ms = ms.sort_values(["prio", "peak_amp"], ascending=False).head(N_PER)
    ms["why"] = "correct, only " + ms.votes.astype(str) + "/9 runs >= 0.60"

    ok = c[(c.label == "correct") & (c.votes == 9)].copy()
    ok["prio"] = notes[ok.index].str.contains("beauty")
    ok = ok.sort_values(["prio", "snn_median"], ascending=False).head(N_PER - 3)
    ok["why"] = "correct, 9/9 runs >= 0.60"
    tn = c[(c.label != "correct") & (c.votes == 0) & (c["STA/LTA"] > 0)].copy()
    tn["prio"] = notes[tn.index].str.contains("eq|low")
    tn = tn.sort_values(["prio", "peak_amp"], ascending=False).head(3)
    tn["why"] = "incorrect, 0/9 SNN runs while STA/LTA triggers"

    index = []
    for folder, d in [("1_false_alarm", fa), ("2_missed", ms), ("3_as_trained", pd.concat([ok, tn]))]:
        dst = os.path.join(OUT, folder)
        shutil.rmtree(dst, ignore_errors=True)
        os.makedirs(dst)
        for r in d.itertuples():
            src = os.path.join(L.OUT_DIR, r.day, "png_scored", os.path.basename(r.png_path))
            name = f"{r.day}_{os.path.basename(r.png_path)}"
            shutil.copy2(src, os.path.join(dst, name))
            index.append({"folder": folder, "file": name, "day": r.day, "rank": r.rank, "station": r.station,
                          "label": r.label, "peak_amp": r.peak_amp, "votes": r.votes,
                          "snn_median": round(r.snn_median, 3), "stalta_ratio": round(c.loc[r.Index, "STA/LTA"], 2),
                          "notes": r.notes, "why": r.why})
    idx = pd.DataFrame(index)
    idx.to_csv(os.path.join(OUT, "index.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    print(idx.drop(columns=["file"]).to_string(index=False))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
