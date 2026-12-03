"""Claude Code reviews a draft crop report and writes the analyst notes (notes_claude.json) for field_report_pdf.py.

   python scripts/agri/claude_review.py --out outputs/agri/report_280839 --fields agri/fields/lpis_280839_ialomita.geojson

Runs `claude -p` (headless Claude Code, your Claude login) read-only: it may read files and run measure_area.py,
nothing else. Its answer is a draft: a person checks it in the report app before the final PDF.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRIORITIES = ("High", "Medium", "Low", "Info")

PROMPT = """You are the analyst who reviews an automatic satellite crop-health report before it goes to a farmer.
The scripts found the alert zones and wrote an automatic reading for each; those readings are often wrong
(for example a strip with another crop, an irrigation circle edge or a field corner flagged as disease or a sprayer fault).
Your job: look at the evidence, work out what is really happening on this parcel, and write the notes that replace
the automatic text. Evidence is Sentinel-2 only (10 m, no field visit), so say "likely" / "possible" where it is a guess.

Files (paths relative to the project root, the current directory):
- {out}/review.json: parcel facts, season, crop group, and every alert (A01...) and weak-every-year zone (K01...)
  with area, dates, position and the automatic reading.
- {out}/fig/parcel.png (true colour at peak), season.png (index curves), ndvi.png, ndre.png, ndmi.png, zones.png
  (management zones), annotations.png (where A and K zones are), alert_01.png, alert_02.png ... (one per alert:
  true colour, index map, the zone's NDVI against the parcel median).
- {out}/timeline.csv: parcel median indices on every clear date.
Look at the figures with the Read tool; look at every alert figure.

Measuring tool (the only command you may run; use exactly this form, python is already the right one):
  python scripts/agri/measure_area.py --fields {fields} --season {season} --ndvi-above 0.6
  python scripts/agri/measure_area.py --fields {fields} --season {season} --ndvi-above 0.6 --below
It compares the pixels above/below an NDVI threshold on the greenest date with the rest of the parcel, on every clear
date, and in earlier years. Use it to check any pattern you see (irrigated vs dry, a weak block vs the rest) and quote
its numbers. Do not quote numbers you did not read from the files or the tool.

Answer with ONLY one JSON object, no other text, in this form:
{{
  "findings": ["2-4 short key findings for the executive summary, plain language, <b>bold</b> allowed. The first
                one starts with <b>Analyst assessment:</b> and says what the parcel is and what the real problem is,
                or that there is none."],
  "known_text": "one sentence about the biggest weak-every-year zone. Optional placeholders, filled in by the report:
                 {{area:.1f}} = its area in ha, {{name}} = its id (K01), {{section}} = the NUMBER of the report section
                 that lists it (write 'Section {{section}}'), {{years}} = the earlier years. Empty string if there are
                 no K zones.",
  "alerts": {{"A01": {{"priority": "High|Medium|Low|Info", "reading": "what this area most likely is and why, with numbers"}}}},
  "actions": ["3-4 recommended actions for the farmer, most important first"],
  "steps": [["short title", "details"], ["...", "..."]]
}}
Include every alert id from review.json in "alerts". Priority: High = a drone/field check is needed soon,
Medium = check when convenient, Low = watch next season, Info = not a crop problem (other crop, edge, harvest).
Write in English, for a farmer, no jargon without an explanation. Never recommend a pesticide or a dose."""


def step_text(block: dict) -> str:
    """One tool call of Claude as a short line for the progress view."""
    name, inp = block.get("name", ""), block.get("input") or {}
    if name == "Read":
        return f"Looking at {Path(inp.get('file_path', '')).name}"
    if name == "Bash":
        c = inp.get("command", "")
        thr = c.split("--ndvi-above")[-1].split()[0] if "--ndvi-above" in c else ""
        return f"Measuring: NDVI {'below' if '--below' in c else 'above'} {thr}" if thr else "Measuring an area"
    if name == "Glob":
        return "Listing the report files"
    return name


def run(out: Path, fields: str, season: str, model: str = "", timeout: int = 1800, on_step=None) -> dict:
    review = json.loads((out / "review.json").read_text(encoding="utf-8"))
    exe = shutil.which("claude")
    if not exe:
        raise RuntimeError("Claude Code (claude) not found on PATH")
    env = dict(os.environ)
    py = Path(sys.executable).parent  # the measuring tool must run in this (drone) environment
    env["PATH"] = os.pathsep.join([str(py), str(py / "Scripts"), str(py / "Library" / "bin"), env.get("PATH", "")])
    env["PYTHONIOENCODING"] = "utf-8"
    prompt = PROMPT.format(out=out.relative_to(ROOT).as_posix() if out.is_absolute() else out.as_posix(),
                           fields=fields, season=season)
    cmd = [exe, "-p", "--output-format", "stream-json", "--verbose", "--permission-mode", "dontAsk",
           "--allowedTools", "Read,Glob,Bash(python scripts/agri/measure_area.py:*)"]
    if model:
        cmd += ["--model", model]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         encoding="utf-8", cwd=ROOT, env=env)
    p.stdin.write(prompt)
    p.stdin.close()
    res = {}
    for line in p.stdout:  # one JSON event per line; tool calls become progress steps
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("type") == "assistant" and on_step:
            for b in ev.get("message", {}).get("content", []):
                if b.get("type") == "tool_use":
                    on_step(step_text(b))
        elif ev.get("type") == "result":
            res = ev
    if p.wait(timeout=timeout) != 0 or not res or res.get("is_error"):
        raise RuntimeError(f"claude failed ({p.returncode}): {p.stderr.read()[-2000:] or res.get('result', '')[:2000]}")
    text = res.get("result", "")
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j < i:
        raise RuntimeError(f"no JSON in Claude's answer:\n{text[:2000]}")
    notes = json.loads(text[i:j + 1])
    # keep only known alert ids and valid priorities; fall back to the automatic reading
    auto = {x["id"]: x for x in review["alerts"]}
    al = {}
    for aid, x in auto.items():
        n = notes.get("alerts", {}).get(aid, {})
        pr = n.get("priority") if n.get("priority") in PRIORITIES else x["priority"]
        al[aid] = dict(priority=pr, reading=n.get("reading") or x["reading"])
    notes["alerts"] = al
    notes["steps"] = [list(s)[:2] for s in notes.get("steps", []) if isinstance(s, (list, tuple)) and len(s) >= 2]
    notes["_claude"] = dict(turns=res.get("num_turns"), cost_usd=res.get("total_cost_usd"),
                            seconds=round(res.get("duration_ms", 0) / 1000))
    (out / "notes_claude.json").write_text(json.dumps(notes, indent=1, ensure_ascii=False), encoding="utf-8")
    return notes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="report folder (with review.json and fig/)")
    ap.add_argument("--fields", required=True, help="the parcel GeoJSON used for the report")
    ap.add_argument("--season", required=True)
    ap.add_argument("--model", default="")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    n = run(out, a.fields, a.season, a.model, on_step=lambda s: print("  ", s, flush=True))
    print(json.dumps(n, indent=1, ensure_ascii=False))
    print(f"written {out / 'notes_claude.json'}")


if __name__ == "__main__":
    main()
