"""Local review / annotation tool for the solar PV data (standard library only).

A task is a folder with a task.json (written by scripts/pv/make_review_tasks.py) and its images:

    {"title": ..., "mode": "choice" | "boxes", "question": ..., "help": ...,
     "options": [{"key": "fault", "label": "Fault (missed label)"}, ...],      # choice mode
     "classes": [{"key": "hotspot", "label": "Hotspot"}, ...],                 # boxes mode
     "items": [{"id": ..., "info": ..., "images": [{"src": "img/x.png", "caption": ...}]}]}

Answers are appended to <task>/answers_<annotator>.jsonl (one line per click; the last line per item wins),
so the tool can be closed and reopened at any time.

Usage:
    python scripts/pv/review_server.py data/pv/review/vn_missed --annotator tica
    python scripts/pv/review_server.py data/pv/review/vn_missed --annotator erik --part 2/2   # split the work

Keys: 1-9 = pick option (choice mode) or class (boxes mode), Left/Right = previous/next item,
U = jump to the next unanswered item. Boxes mode: drag on the main image to draw a box (the class
buttons set the class of new boxes), click a box to select it, Delete removes it, N = "no faults here".
"""
import argparse
import json
import mimetypes
import pathlib
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

HTML = pathlib.Path(__file__).with_name("review_page.html")


def load_answers(path: pathlib.Path) -> dict:
    ans = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                ans[rec["id"]] = rec
    return ans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", help="task folder containing task.json")
    ap.add_argument("--annotator", required=True, help="your name; answers go to answers_<name>.jsonl")
    ap.add_argument("--part", default="1/1", help="k/n: review only the k-th of n equal parts (to split the work)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()

    root = pathlib.Path(a.task).resolve()
    task = json.loads((root / "task.json").read_text(encoding="utf-8"))
    k, n = map(int, a.part.split("/"))
    items = task["items"]
    size = -(-len(items) // n)
    task["items"] = items[(k - 1) * size: k * size]
    task["part"] = a.part
    task["annotator"] = a.annotator
    out = root / f"answers_{a.annotator}.jsonl"
    lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body: bytes, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            if path == "/":
                return self.send(200, HTML.read_bytes(), "text/html; charset=utf-8")
            if path == "/api/task":
                return self.send(200, json.dumps(task).encode())
            if path == "/api/answers":
                with lock:
                    return self.send(200, json.dumps(load_answers(out)).encode())
            if path.startswith("/files/"):
                f = (root / path[len("/files/"):]).resolve()
                if root not in f.parents or not f.is_file():   # never serve outside the task folder
                    return self.send(404, b"{}")
                return self.send(200, f.read_bytes(), mimetypes.guess_type(f.name)[0] or "application/octet-stream")
            return self.send(404, b"{}")

        def do_POST(self):
            if urlparse(self.path).path != "/api/answer":
                return self.send(404, b"{}")
            rec = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            rec = {"id": str(rec["id"]), "choice": rec.get("choice"), "boxes": rec.get("boxes"),
                   "note": rec.get("note", ""), "annotator": a.annotator, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            with lock, out.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            return self.send(200, b'{"ok": true}')

    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"{task['title']}: {len(task['items'])} items (part {a.part}); answers -> {out}")
    print(f"Open {url}   (Ctrl+C to stop; answers are saved after every click)")
    if not a.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
