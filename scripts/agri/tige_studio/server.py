"""Tigé report studio: a local web page that runs the crop report pipeline step by step.

   C:/Users/xoryt/.conda/envs/drone/python.exe scripts/agri/tige_studio/server.py      (opens http://127.0.0.1:8765)

Steps: parcel -> analysis (download + draft report) -> Claude review -> your review -> final PDF.
Listens on 127.0.0.1 only. Run it with the drone environment: the jobs use the same Python.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FIELDS = ROOT / "agri" / "fields"
OUTS = ROOT / "outputs" / "agri"
PY = sys.executable
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "agri")]

from agri.satellite.fields import load_fields  # noqa: E402
import claude_review  # noqa: E402

TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".png": "image/png",
         ".webp": "image/webp", ".jpg": "image/jpeg", ".svg": "image/svg+xml", ".pdf": "application/pdf",
         ".json": "application/json", ".geojson": "application/geo+json", ".kml": "application/vnd.google-earth.kml+xml",
         ".csv": "text/csv; charset=utf-8", ".md": "text/markdown; charset=utf-8"}


def inside(base: Path, rel: str) -> Path | None:
    p = (base / unquote(rel)).resolve()
    return p if p.is_file() and (p == base or base.resolve() in p.parents) else None


def parcel_info(path: Path) -> dict:
    fs = load_fields(path)
    f = fs[0]
    return dict(path=path.relative_to(ROOT).as_posix(), file=path.name, id=f.id, name=f.name, n=len(fs),
                area_ha=f.props.get("area_ha"), ref="neighbour" in path.name or len(fs) > 1)


def out_dir(parcel: str) -> Path:
    fid = load_fields(ROOT / parcel)[0].id
    return OUTS / ("studio_" + re.sub(r"[^A-Za-z0-9_-]", "_", fid))


# ---------------------------------------------------------------- jobs (one at a time)
JOB = dict(kind="", state="idle", stage="", progress=0.0, log=[], steps=[], error="", started=0.0, parcel="")
LOCK = threading.Lock()


def jlog(line: str) -> None:
    with LOCK:
        JOB["log"] = (JOB["log"] + [line])[-300:]


def sh(args: list[str], stage: str, p0: float, p1: float) -> None:
    """Run one pipeline script; map its progress lines onto JOB progress p0..p1."""
    JOB.update(stage=stage, progress=p0)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    p = subprocess.Popen([PY, "-W", "ignore", *args], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace", env=env)
    for line in p.stdout:
        line = line.rstrip()
        jlog(line)
        m = re.match(r"\[(\d+)/(\d+)\]", line)
        if m:
            JOB["progress"] = p0 + (p1 - p0) * int(m[1]) / max(1, int(m[2]))
    if p.wait():
        raise RuntimeError(f"{stage} failed (exit {p.returncode}); see the log")
    JOB["progress"] = p1


def job_analyse(q: dict) -> None:
    out = out_dir(q["parcel"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "studio.json").write_text(json.dumps(q, indent=1), encoding="utf-8")
    s0, s1 = q["season_start"], q["season_end"]
    h0 = q.get("history_from") or s0[:4]
    months = f"{int(s0[5:7])}-{int(s1[5:7])}"
    start = f"{h0}-{s0[5:]}"
    sh(["scripts/agri/sat_watch.py", "fetch", "--fields", q["parcel"], "--start", start, "--end", s1, "--months", months],
       "Downloading parcel images", 0.0, 0.35)
    if q.get("reference"):
        sh(["scripts/agri/sat_watch.py", "fetch", "--fields", q["reference"], "--start", s0, "--end", s1, "--months", months],
           "Downloading neighbour images", 0.35, 0.7)
    sh(report_args(q, out, notes=False), "Analysing and drawing the report", 0.7, 1.0)


def report_args(q: dict, out: Path, notes: bool) -> list[str]:
    a = ["scripts/agri/field_report_pdf.py", "--fields", q["parcel"], "--season", f"{q['season_start']}:{q['season_end']}",
         "--place", q.get("place") or "Romania", "--n-rate", str(q.get("n_rate") or 60), "--strategy",
         q.get("strategy") or "potential", "--out", out.relative_to(ROOT).as_posix()]
    if q.get("history_from") and q.get("history_to"):
        a += ["--history", f"{q['history_from']}:{q['history_to']}"]
    if q.get("reference"):
        a += ["--reference", q["reference"]]
    if notes:
        a += ["--notes", (out / "notes.json").relative_to(ROOT).as_posix()]
    return a


def job_claude(q: dict) -> None:
    out = out_dir(q["parcel"])
    s = json.loads((out / "studio.json").read_text(encoding="utf-8"))
    JOB.update(stage="Claude is reviewing the report", progress=0.05)

    def step(t: str) -> None:
        with LOCK:
            JOB["steps"].append(dict(t=t, at=round(time.time() - JOB["started"])))
        JOB["progress"] = min(0.95, JOB["progress"] + 0.05)
    claude_review.run(out, s["parcel"], f"{s['season_start']}:{s['season_end']}", on_step=step)
    JOB["progress"] = 1.0


def job_final(q: dict) -> None:
    out = out_dir(q["parcel"])
    s = json.loads((out / "studio.json").read_text(encoding="utf-8"))
    (out / "notes.json").write_text(json.dumps(q["notes"], indent=1, ensure_ascii=False), encoding="utf-8")
    sh(report_args(s, out, notes=True), "Building the final report", 0.0, 1.0)


JOBS = dict(analyse=job_analyse, claude=job_claude, final=job_final)


def start_job(kind: str, q: dict) -> bool:
    with LOCK:
        if JOB["state"] == "running":
            return False
        JOB.update(kind=kind, state="running", stage="Starting", progress=0.0, log=[], steps=[], error="",
                   started=time.time(), parcel=q.get("parcel", ""))

    def go():
        try:
            JOBS[kind](q)
            JOB.update(state="done", stage="Done", progress=1.0)
        except Exception as e:  # shown in the page
            jlog(traceback.format_exc())
            JOB.update(state="error", error=str(e))
    threading.Thread(target=go, daemon=True).start()
    return True


# ---------------------------------------------------------------- state for the page
def state(parcel: str) -> dict:
    out = out_dir(parcel)
    rd = lambda n: json.loads((out / n).read_text(encoding="utf-8")) if (out / n).is_file() else None  # noqa: E731
    files = {n: (out / n).stat().st_mtime for n in ("report.pdf", "zones.geojson", "alerts.geojson", "flights.kml",
                                                     "timeline.csv") if (out / n).is_file()}
    return dict(out=out.name, settings=rd("studio.json"), review=rd("review.json"), claude=rd("notes_claude.json"),
                notes=rd("notes.json"), files=files, final=(out / "notes.json").is_file() and "report.pdf" in files
                and files["report.pdf"] >= (out / "notes.json").stat().st_mtime)


def measure(q: dict) -> dict:
    out = out_dir(q["parcel"])
    s = json.loads((out / "studio.json").read_text(encoding="utf-8"))
    a = [PY, "-W", "ignore", "scripts/agri/measure_area.py", "--fields", s["parcel"], "--season",
         f"{s['season_start']}:{s['season_end']}", "--ndvi-above", str(float(q["threshold"])), "--json"]
    if q.get("below"):
        a.append("--below")
    p = subprocess.run(a, cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    if p.returncode:
        raise RuntimeError((p.stderr or p.stdout).strip().splitlines()[-1])
    return json.loads(p.stdout)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def js(self, obj, code: int = 200) -> None:
        self.send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json")

    def file(self, p: Path | None, download: bool = False) -> None:
        if not p:
            return self.js(dict(error="not found"), 404)
        extra = {"Content-Disposition": f'attachment; filename="{p.name}"'} if download else None
        self.send(200, p.read_bytes(), TYPES.get(p.suffix.lower(), "application/octet-stream"), extra)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                return self.file(HERE / "index.html")
            if u.path.startswith("/static/"):
                return self.file(inside(HERE / "static", u.path[8:]))
            if u.path.startswith("/out/"):  # /out/<studio_dir>/<file>
                d, _, rel = u.path[5:].partition("/")
                if not d.startswith("studio_"):
                    return self.js(dict(error="not found"), 404)
                return self.file(inside(OUTS / d, rel), download="dl" in q)
            if u.path == "/api/parcels":
                items = []
                for p in sorted(FIELDS.rglob("*.geojson"), key=lambda p: -p.stat().st_mtime):
                    try:
                        items.append(parcel_info(p))
                    except Exception:  # skip files that are not parcel outlines
                        pass
                return self.js(items)
            if u.path == "/api/geojson":
                p = inside(FIELDS, q.get("path", "").removeprefix("agri/fields/"))
                return self.file(p)
            if u.path == "/api/state":
                return self.js(state(q["parcel"]))
            if u.path == "/api/job":
                with LOCK:
                    return self.js({k: v for k, v in JOB.items()} | dict(elapsed=round(time.time() - JOB["started"])
                                                                         if JOB["started"] else 0))
            self.js(dict(error="not found"), 404)
        except Exception as e:
            self.js(dict(error=str(e)), 500)

    def do_POST(self):
        u = urlparse(self.path)
        try:
            q = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if u.path == "/api/job":
                kind = q.pop("kind", "")
                if kind not in JOBS:
                    return self.js(dict(error="unknown job"), 400)
                return self.js(dict(ok=start_job(kind, q)), 200 if JOB["kind"] == kind else 409)
            if u.path == "/api/notes":
                out = out_dir(q["parcel"])
                (out / "notes.json").write_text(json.dumps(q["notes"], indent=1, ensure_ascii=False), encoding="utf-8")
                return self.js(dict(ok=True))
            if u.path == "/api/measure":
                return self.js(measure(q))
            if u.path == "/api/upload":
                name = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(q["name"]).stem)[:60] or "parcel"
                d = FIELDS / "uploads"
                d.mkdir(parents=True, exist_ok=True)
                tmp = d / f"_{name}.tmp"
                tmp.write_text(q["text"], encoding="utf-8")
                try:
                    load_fields(tmp)  # validates: polygons, unique ids
                    dst = d / f"{name}.geojson"
                    tmp.replace(dst)
                finally:
                    tmp.unlink(missing_ok=True)
                return self.js(parcel_info(dst))
            self.js(dict(error="not found"), 404)
        except Exception as e:
            self.js(dict(error=str(e)), 400)


def main() -> None:
    port = int(os.environ.get("TIGE_PORT", 8765))
    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    url = f"http://127.0.0.1:{port}"
    print(f"Tigé report studio: {url}  (Ctrl+C to stop)  {date.today()}")
    if "--no-browser" not in sys.argv:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
