"""Field visit 11 Sep 2025: which field-logged events are in the SNN W3 (seed 1) season catalogue.

Field log (Obermann et al. 2027) times are CEST; UTC = CEST - 2 h. An event is the interval
[start - 10 s, (end or start) + 10 s]. W3 windows are 80 s long, one per minute; a window covers the
event if it overlaps that interval. Per station the event gets the highest W3 score of those windows.
Windows below the 200-count amplitude gate are not scored (not stored in timelines.csv), so an event
without any scored window is "below amplitude gate".

Anne's 24 rockfall events = all logged rows except: lake drawdown (11:00), walking past the system
(11:46), quiet note (12:10:20), the two excavator slides (11:57:25, 12:48:50) and the blank 11:10:20
row (decision 2026-12-04).

Reads   C:/Users/Admin/Downloads/2025-09-11_Eventdokumentation_Blatten (1).xlsx
        results/catalogue/windows_22_10_2026_1159/W3/seed1/timelines.csv
        results/catalogues/season_snn_W3_seed1.csv, operating_points.csv
Writes  results/field_visit_2025-09-11/field_events_W3_scores.xlsx
Usage   python scripts/field_visit_overlap.py   (sed env, seconds)
"""
import datetime as dt
import os

import openpyxl
import pandas as pd
from openpyxl.styles import Font, PatternFill

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELD = r"C:/Users/Admin/Downloads/2025-09-11_Eventdokumentation_Blatten (1).xlsx"
TL = os.path.join(BASE, "results", "catalogue", "windows_22_10_2026_1159", "W3", "seed1", "timelines.csv")
CAT = os.path.join(BASE, "results", "catalogues", "season_snn_W3_seed1.csv")
OP = os.path.join(BASE, "results", "catalogues", "operating_points.csv")
OUT_DIR = os.path.join(BASE, "results", "field_visit_2025-09-11")
OUT = os.path.join(OUT_DIR, "field_events_W3_scores.xlsx")

DAY = dt.date(2025, 9, 11)
TOL_S, WIN_S, GATE = 10, 80, 200
STATIONS = ["BLA01", "BLA02"]
EXCLUDE = {dt.time(11, 46): "walking past the system",
           dt.time(11, 57, 25): "excavator in the valley",
           dt.time(12, 48, 50): "excavator in the valley",
           dt.time(12, 10, 20): "quiet period, no event",
           dt.time(11, 10, 20): "blank row (dropped, 2026-12-04)"}


def utc(t):
    return pd.Timestamp(dt.datetime.combine(DAY, t), tz="UTC") - pd.Timedelta(hours=2)


def main():
    tl = pd.read_csv(TL)
    tl = tl[tl.day == DAY.isoformat()].dropna(subset=["score", "amp"]).copy()
    tl["t"] = pd.to_datetime(tl.time, utc=True)
    cat = pd.read_csv(CAT, parse_dates=["t_on", "t_off"])
    op = pd.read_csv(OP)
    thr = {s: float(op[(op.run == "SNN_W3_seed1") & (op.station == s)].thr_used.iloc[0]) for s in STATIONS}

    src = openpyxl.load_workbook(FIELD).active
    rows = list(src.iter_rows(min_row=1, max_row=31, values_only=True))   # header + 30 logged rows
    header, rows = list(rows[0]), rows[1:]

    new_cols = ["UTC start", "UTC end", "In the 24 rockfalls", "Excluded because"]
    for s in STATIONS:
        new_cols += [f"{s} W3 max score", f"{s} peak amp (counts)", f"{s} scored windows",
                     f"{s} detected", f"{s} status"]
    new_cols += ["Detected (any station)"]

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "events"
    ws.append(header + new_cols)
    green = PatternFill("solid", fgColor="C6EFCE")
    n24 = ndet = 0
    for r in rows:
        t0, t1 = r[0], r[1]
        out = list(r)
        if not isinstance(t0, dt.time):          # "gegen 11:00", lake drawdown
            ws.append(out + ["", "", "no", "lake drawdown, river noise (no time)"])
            continue
        a, b = utc(t0), utc(t1 if isinstance(t1, dt.time) else t0)
        in24 = t0 not in EXCLUDE
        out += [a.strftime("%H:%M:%S"), b.strftime("%H:%M:%S") if isinstance(t1, dt.time) else "",
                "yes" if in24 else "no", EXCLUDE.get(t0, "")]
        e0, e1 = a - pd.Timedelta(seconds=TOL_S), b + pd.Timedelta(seconds=TOL_S)
        any_det = False
        for s in STATIONS:
            w = tl[(tl.station == s) & (tl.t < e1) & (tl.t + pd.Timedelta(seconds=WIN_S) > e0)]
            c = cat[(cat.station == s) & (cat.t_on < e1) & (cat.t_off > e0)]
            det = len(c) > 0
            if det:
                status = "detected"
            elif len(w):
                status = f"scored below threshold ({thr[s]:.2f})"
            else:
                status = f"below amplitude gate (< {GATE} counts), not scored"
            assert det == (len(w) > 0 and w.score.max() >= thr[s]), (t0, s)
            any_det |= det
            out += [round(w.score.max(), 3) if len(w) else None,
                    round(w.amp.max(), 1) if len(w) else None,
                    len(w), "yes" if det else "no", status]
        out += ["yes" if any_det else "no"]
        ws.append(out)
        n24 += in24
        ndet += in24 and any_det
        if any_det:
            for cell in ws[ws.max_row]:
                cell.fill = green

    for cell in ws[1]:
        cell.font = Font(bold=True)
    for col in ws.columns:
        ws.column_dimensions[col[0].column_letter].width = 16
    ws.column_dimensions["F"].width = 60
    for cell in ws["A"][1:] + ws["B"][1:]:
        if isinstance(cell.value, dt.time):
            cell.number_format = "hh:mm:ss"
    ws.freeze_panes = "B2"

    notes = wb.create_sheet("method")
    for line in [
        "Field log: Obermann et al. 2027, 2025-09-11_Eventdokumentation_Blatten (1).xlsx (text copied unchanged).",
        "UTC = CEST - 2 h. Event interval = [start - 10 s, (end or start) + 10 s].",
        "Catalogue: SNN W3 seed 1 season catalogue (results/catalogues/season_snn_W3_seed1.csv), frozen operating point.",
        f"Thresholds: BLA01 {thr['BLA01']:.4f}, BLA02 {thr['BLA02']:.4f}; amplitude gate {GATE} counts.",
        "W3 max score = highest score of the 80 s windows (one per minute) overlapping the event interval.",
        "Windows below the amplitude gate are never scored, so those events have no score.",
        "The max score can come from other signal in the same window (windows are 80 s).",
        f"Result: {ndet} of {n24} rockfall events detected at one or both stations.",
    ]:
        notes.append([line])
    notes.column_dimensions["A"].width = 110

    os.makedirs(OUT_DIR, exist_ok=True)
    wb.save(OUT)
    print(f"{ndet} of {n24} detected; wrote {OUT}")


if __name__ == "__main__":
    main()
