"""Keyboard labelling app for the label sheets (build_label_sheet.py).

Shows each candidate's review PNG, the score PNG under it (build_scored_pngs.py, SNN scores
per 80 s window) and the sheet metadata, and writes the verdict straight into
results/labelling/<day>/labeling_<day>.xlsx, in the columns evaluate_labels.py reads
(label = correct / incorrect / unclear, n_rockfalls, notes). Every verdict is also appended
to label_log_<day>.csv, so nothing is lost if a save fails.

Keys   y rockfall (correct)   n not a rockfall (incorrect)   u unclear   backspace clear
       2-9 n_rockfalls (correct only)   t notes (enter saves)   left/right previous/next
       space next unlabelled

Runs on 127.0.0.1 only; stop with Ctrl+C. If Excel holds a sheet open the save fails, the
page says so, and the verdict waits in memory and in the log until the next save.

Usage  python scripts/label_app.py DAY [DAY ...] [--port 8765]
       (sed env; build the sheet first with build_label_sheet.py DAY, and the score
       PNGs with build_scored_pngs.py DAY)
"""
import argparse, csv, json, os, sys, threading, webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pandas as pd

PAPER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(PAPER_DIR, "results", "labelling")
LABELS = ("correct", "incorrect", "unclear")
SHOWN = ["day", "rank", "station", "t_on_utc", "t_off_utc", "peak_amp", "dur_s", "n_win",
         "eq_flag", "eq_type", "eq_mag", "eq_dist_km"]
LOG_COLS = ["saved_utc", "day", "rank", "station", "time", "label", "n_rockfalls", "notes"]


# --- sheets -----------------------------------------------------------------------------------
class Sheets:
    def __init__(self, days, root):
        self.root, self.lock = root, threading.Lock()
        self.df, self.dirty = {}, set()
        for day in days:
            p = self.path(day)
            if not os.path.exists(p):
                sys.exit(f"ERROR: no sheet {p}; run build_label_sheet.py {day} first")
            d = pd.read_excel(p)
            d["notes"] = d.notes.fillna("").astype(str)
            d["label"] = d.label.fillna("").astype(str).str.strip().str.lower()
            bad = d[~d.label.isin(LABELS + ("",))]
            if len(bad):
                sys.exit(f"ERROR: {day}: unknown labels {sorted(bad.label.unique())}")
            self.df[day] = d

    def path(self, day):
        return os.path.join(self.root, day, f"labeling_{day}.xlsx")

    def png(self, day, kind, rank):
        """Review PNG of one candidate, found by name in <day>/png or <day>/png_scored."""
        d = self.df[day]
        row = d.loc[d["rank"] == rank, "png_path"]
        if row.empty:
            return None
        p = os.path.join(self.root, day, kind, os.path.basename(str(row.iloc[0])))
        return p if os.path.exists(p) else None

    def items(self):
        out = []
        for day, d in self.df.items():
            for r in d.itertuples(index=False):
                it = {c: getattr(r, c) for c in SHOWN}
                it.update(label=r.label, notes=r.notes,
                          n_rockfalls="" if pd.isna(r.n_rockfalls) else int(r.n_rockfalls),
                          has_scored=self.png(day, "png_scored", r.rank) is not None)
                out.append({k: (None if isinstance(v, float) and np.isnan(v) else
                                v.item() if isinstance(v, np.generic) else v) for k, v in it.items()})
        return out

    def set(self, day, rank, label, n_rockfalls, notes):
        if label not in LABELS + ("",):
            raise ValueError(f"unknown label {label!r}")
        with self.lock:
            d = self.df[day]
            i = d.index[d["rank"] == rank][0]
            n = int(n_rockfalls) if label == "correct" and str(n_rockfalls).strip() not in ("", "1") else np.nan
            d.at[i, "label"], d.at[i, "notes"], d.at[i, "n_rockfalls"] = label, notes, n
            log = os.path.join(self.root, day, f"label_log_{day}.csv")
            new = not os.path.exists(log)
            with open(log, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(LOG_COLS)
                w.writerow([datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), day, rank,
                            d.at[i, "station"], d.at[i, "time"], label,
                            "" if np.isnan(n) else n, notes])
            self.dirty.add(day)
            return self.save()

    def save(self):
        """Write every changed sheet; returns the names Excel kept locked."""
        locked = []
        for day in sorted(self.dirty):
            d = self.df[day].copy()
            d["label"] = d.label.replace("", np.nan)
            d["notes"] = d.notes.replace("", np.nan)
            try:
                d.to_excel(self.path(day), index=False)
                self.dirty.discard(day)
            except PermissionError:
                locked.append(os.path.basename(self.path(day)))
        return locked


# --- server -----------------------------------------------------------------------------------
def make_handler(sheets):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            if self.path == "/":
                return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            if self.path == "/api/items":
                return self._json(sheets.items())
            parts = self.path.strip("/").split("/")
            if len(parts) == 4 and parts[0] == "png" and parts[1] in sheets.df \
                    and parts[2] in ("png", "png_scored") and parts[3].isdigit():
                p = sheets.png(parts[1], parts[2], int(parts[3]))
                if p:
                    with open(p, "rb") as f:
                        return self._send(200, f.read(), "image/png")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/label":
                return self._send(404, b"not found", "text/plain")
            q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                locked = sheets.set(q["day"], int(q["rank"]), q["label"], q.get("n_rockfalls", ""),
                                    q.get("notes", ""))
            except (KeyError, ValueError, IndexError) as e:
                return self._json({"ok": False, "msg": str(e)}, 400)
            self._json({"ok": not locked,
                        "msg": f"Close {', '.join(locked)} in Excel; the label is kept and saves "
                               f"with the next verdict." if locked else "saved"})
    return H


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Label candidates</title>
<style>
 body{font-family:system-ui,sans-serif;margin:0;background:#fafafa;color:#222}
 header{display:flex;gap:18px;align-items:center;padding:8px 16px;background:#fff;border-bottom:1px solid #ddd;position:sticky;top:0}
 #meta{font-size:14px} #prog{margin-left:auto;font-size:13px;color:#555}
 main{display:flex;gap:16px;padding:12px 16px;align-items:flex-start}
 #imgs{flex:1;min-width:0} #imgs img{max-width:100%;display:block;margin-bottom:8px;background:#fff}
 aside{width:250px;font-size:13px}
 .lab{font-size:20px;font-weight:600;padding:6px 10px;border-radius:4px;display:inline-block;margin:4px 0 10px}
 .correct{background:#d8f0d8}.incorrect{background:#f4d6d6}.unclear{background:#f3e8c8}.none{background:#eee;color:#777}
 button{margin:2px 0;width:100%;padding:7px;font-size:14px;cursor:pointer}
 textarea{width:100%;height:60px;box-sizing:border-box}
 #msg{margin-top:8px;font-size:12px} .err{color:#b00020;font-weight:600}
 kbd{border:1px solid #bbb;border-radius:3px;padding:0 4px;font-size:11px;background:#fff}
 .eq{color:#b00020;font-weight:600}
</style></head><body>
<header><div id="meta"></div><div id="prog"></div></header>
<main><div id="imgs"></div>
<aside>
 <div id="lab" class="lab none">unlabelled</div>
 <button onclick="setLab('correct')"><kbd>y</kbd> rockfall (correct)</button>
 <button onclick="setLab('incorrect')"><kbd>n</kbd> not a rockfall (incorrect)</button>
 <button onclick="setLab('unclear')"><kbd>u</kbd> unclear</button>
 <button onclick="setLab('')"><kbd>backspace</kbd> clear</button>
 <p>n_rockfalls: <b id="nrf">1</b> <span style="color:#777">(<kbd>2</kbd>-<kbd>9</kbd>, correct only)</span></p>
 <p>notes <span style="color:#777">(<kbd>t</kbd>, <kbd>enter</kbd> saves)</span><textarea id="notes"></textarea></p>
 <button onclick="go(-1)"><kbd>&larr;</kbd> previous</button>
 <button onclick="go(1)"><kbd>&rarr;</kbd> next</button>
 <button onclick="nextOpen()"><kbd>space</kbd> next unlabelled</button>
 <div id="msg"></div>
</aside></main>
<script>
let items=[], i=0;
const $=id=>document.getElementById(id);
function render(){
  const it=items[i]; if(!it) return;
  const eq=it.eq_flag?` <span class="eq">EQ ${it.eq_type||""} M${it.eq_mag??"?"} ${it.eq_dist_km??"?"} km</span>`:"";
  $("meta").innerHTML=`<b>${it.day} ${it.station} #${it.rank}</b> ${it.t_on_utc.slice(11,19)} to ${it.t_off_utc.slice(11,19)} UTC, amp ${Math.round(it.peak_amp)}, ${it.dur_s} s, ${it.n_win} win${eq}`;
  const done=items.filter(x=>x.label!=="").length;
  $("prog").textContent=`${i+1} / ${items.length}   labelled ${done} / ${items.length}`;
  let h=`<img src="/png/${it.day}/png/${it.rank}">`;
  if(it.has_scored) h+=`<img src="/png/${it.day}/png_scored/${it.rank}">`;
  $("imgs").innerHTML=h;
  $("lab").className="lab "+(it.label||"none"); $("lab").textContent=it.label||"unlabelled";
  $("nrf").textContent=it.n_rockfalls||1; $("notes").value=it.notes||"";
  const nx=items[i+1];
  if(nx){ new Image().src=`/png/${nx.day}/png/${nx.rank}`; if(nx.has_scored) new Image().src=`/png/${nx.day}/png_scored/${nx.rank}`; }
}
async function save(it){
  const r=await fetch("/api/label",{method:"POST",body:JSON.stringify({day:it.day,rank:it.rank,label:it.label,
    n_rockfalls:it.n_rockfalls,notes:it.notes})});
  const j=await r.json(); $("msg").className=j.ok?"":"err"; $("msg").textContent=j.msg;
}
async function setLab(l){
  const it=items[i]; it.label=l; if(l!=="correct") it.n_rockfalls="";
  await save(it); render();
  if(l!=="") nextOpen();
}
function go(d){ i=Math.max(0,Math.min(items.length-1,i+d)); render(); }
function nextOpen(){
  for(let k=1;k<=items.length;k++){const j=(i+k)%items.length; if(items[j].label===""){i=j;render();return;}}
  $("msg").className=""; $("msg").textContent="All candidates labelled."; render();
}
document.addEventListener("keydown",async e=>{
  if(document.activeElement===$("notes")){
    if(e.key==="Enter"&&!e.shiftKey){e.preventDefault(); items[i].notes=$("notes").value; $("notes").blur(); await save(items[i]);}
    if(e.key==="Escape") $("notes").blur();
    return;
  }
  const k=e.key;
  if(k==="y") setLab("correct"); else if(k==="n") setLab("incorrect"); else if(k==="u") setLab("unclear");
  else if(k==="Backspace") setLab("");
  else if(k==="ArrowLeft") go(-1); else if(k==="ArrowRight") go(1);
  else if(k===" "){e.preventDefault(); nextOpen();}
  else if(k==="t"){e.preventDefault(); $("notes").focus();}
  else if(/^[2-9]$/.test(k)&&items[i].label==="correct"){items[i].n_rockfalls=+k; await save(items[i]); render();}
});
fetch("/api/items").then(r=>r.json()).then(j=>{items=j; const o=items.findIndex(x=>x.label===""); i=o<0?0:o; render();});
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("days", nargs="+")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--root", default=OUT_DIR, help="labelling folder (default results/labelling)")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    sheets = Sheets(a.days, a.root)
    n = sum(len(d) for d in sheets.df.values())
    todo = sum(int((d.label == "").sum()) for d in sheets.df.values())
    url = f"http://127.0.0.1:{a.port}/"
    print(f"{n} candidates on {', '.join(a.days)}, {todo} unlabelled | {url}  (Ctrl+C stops)")
    srv = HTTPServer(("127.0.0.1", a.port), make_handler(sheets))
    if not a.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    locked = sheets.save()
    print("not saved, close in Excel and restart: " + ", ".join(locked) if locked else "all labels saved")


if __name__ == "__main__":
    main()
