"""Local browser interface for Geo-Silhouette."""
import math
import tempfile
import threading
import webbrowser
from pathlib import Path
from uuid import uuid4

import cv2
from flask import Flask, abort, request, send_file

from main import main

app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=512 * 1024**2, TRUSTED_HOSTS=["localhost", "127.0.0.1"])
root = Path(__file__).resolve().parent
workspace = tempfile.TemporaryDirectory(prefix="geo-studio-")
jobs = {}
busy = threading.Lock()


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/poster")
def poster():
    return send_file(root / "examples/preview_jpn.png")


@app.get("/sample")
def sample():
    return send_file(root / "examples/example_jpn.mp4")


def render(key, args):
    def progress(done, total):
        jobs[key] = {"message": "frames", "done": done, "total": total, "percent": int(95 * done / total)}

    try:
        main(args, progress=progress)
        jobs[key] = {"ready": True}
    except Exception:
        app.logger.exception("Render failed")
        jobs[key] = {"error": "failed"}
    finally:
        (Path(workspace.name) / key / "input.mp4").unlink(missing_ok=True)
        busy.release()


@app.post("/jobs")
def create():
    if request.headers.get("X-Studio") != "local":
        abort(403)
    if not busy.acquire(False):
        return {"error": "busy"}, 409
    started = False
    key = uuid4().hex
    folder = Path(workspace.name) / key
    source = folder / "input.mp4"
    try:
        data = request.form
        country, mode = data["country"], data["mode"]
        if country not in ("VNM", "JPN", "KOR", "ITA", "PHL") or mode not in ("otsu", "adaptive", "edge", "bg_diff"):
            abort(400)
        folder.mkdir()
        request.files["video"].save(source)
        cap = cv2.VideoCapture(str(source))
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, _ = cap.read()
        cap.release()
        if not ok or not 0 < fps <= 240 or count < 1:
            return {"error": "invalid"}, 400
        start = data.get("start", type=float)
        length = data.get("length", type=float)
        if start is None or length is None or not 0 <= start < count / fps or not 0 < length <= 30:
            return {"error": "range"}, 400
        first = math.floor(start * fps)
        frames = 1 if data["kind"] == "image" else min(count - first, round(length * fps))
        if frames < 2 and data["kind"] != "image":
            return {"error": "short"}, 400
        args = ["--video", str(source), "--out-dir", str(folder), "--country", country,
                "--binarize", mode, "--frame", str(first), "--num-frames", str(frames),
                "--title=" + data.get("title", "")[:32]]
        if "sound" not in data:
            args.append("--no-audio")
        jobs[key] = {"message": "prepare", "percent": 0}
        threading.Thread(target=render, args=(key, args)).start()
        started = True
        return {"key": key}
    finally:
        if not started:
            source.unlink(missing_ok=True)
            busy.release()


@app.get("/jobs/<key>")
def status(key):
    return jobs.get(key) or abort(404)


@app.get("/jobs/<key>/result")
def result(key):
    if not jobs.get(key, {}).get("ready"):
        abort(404)
    folder = Path(workspace.name) / key
    path = folder / "output.mp4"
    return send_file(path if path.exists() else folder / "frame.png", as_attachment="download" in request.args)


if __name__ == "__main__":
    threading.Timer(1, webbrowser.open, ["http://127.0.0.1:7860"]).start()
    app.run(port=7865)
