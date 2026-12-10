"""
Serwer: API + interfejs React (web/dist).

Uruchomienie:  python -m src.pipeline serve   (domyslnie http://127.0.0.1:8000)
"""
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from pathlib import Path

from fastapi.responses import FileResponse, HTMLResponse

from . import dj
from .analysis import Analyzer
from .config import ROOT, load_config
from .library import Library
from .sessions import SessionStore
from .states import goal_rule_text

app = FastAPI(title="NeuroListen")
analyzer = Analyzer()
library = Library(analyzer)
sessions = SessionStore()
library.scan()


def _track_or_404(tid):
    if tid not in library.tracks:
        library.scan()
    if tid not in library.tracks:
        raise HTTPException(404, "Nie ma takiego utworu")
    return library.tracks[tid]


@app.get("/api/config")
def get_config():
    cfg = load_config()
    return {
        "predictor": analyzer.predictor_name,
        "metrics": cfg["metrics"],
        "states": {
            "threshold": cfg["states"]["threshold"],
            "labels": {k: v["label"] for k, v in cfg["states"]["labels"].items()},
            "trend": cfg["states"]["trend"],
        },
        "goals": [{"id": g["id"], "label": g["label"], "rule": g["rule"], "rule_text": goal_rule_text(g["rule"])}
                  for g in cfg["session_goals"]],
        "live": {"window_s": cfg["analysis"]["live_window_s"], "interval_s": cfg["analysis"]["live_interval_s"],
                 "loudness_ref_s": cfg["rule_model"]["loudness_ref_s"]},
        "bass_filter": cfg["dsp"]["bass_filter"],
        "waveform": cfg["waveform"],
        "extensions": cfg["analysis"]["audio_extensions"],
    }


# utwory
@app.get("/api/tracks")
def list_tracks():
    library.scan()
    return [library.public(tid) for tid in library.tracks]


@app.get("/api/tracks/{tid}")
def get_track(tid: str):
    _track_or_404(tid)
    return library.public(tid)


@app.get("/api/tracks/{tid}/analysis")
def get_analysis(tid: str):
    _track_or_404(tid)
    data = library.analysis(tid)
    if not data:
        st = library.status(tid)
        raise HTTPException(409, {"message": "Analiza niegotowa", **st})
    return data


@app.post("/api/tracks/{tid}/analyze")
def analyze_track(tid: str, force: bool = False):
    _track_or_404(tid)
    library.request_analysis(tid, force=force)
    return library.status(tid)


@app.get("/api/tracks/{tid}/audio")
def get_audio(tid: str):
    t = _track_or_404(tid)
    return FileResponse(t["path"])  # obsluguje naglowek Range (przewijanie)


@app.post("/api/tracks/upload")
async def upload_track(request: Request, filename: str = Query(...)):
    data = await request.body()
    if not data:
        raise HTTPException(400, "Pusty plik")
    try:
        tid = library.save_upload(filename, data)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return library.public(tid)


# DJ USE
@app.get("/api/dj/{tid}")
def dj_recommend(tid: str, mode: str = "plynnie", off: str = ""):
    """off: wylaczone kryteria, np. off=tempo,bas (tempo, harmonia, bas, klimat, energia)."""
    _track_or_404(tid)
    try:
        res = dj.recommend(library, tid, mode, {k for k in off.split(",") if k})
    except ValueError as e:
        raise HTTPException(400, str(e))
    if res is None:
        raise HTTPException(409, {"message": "Analiza niegotowa", **library.status(tid)})
    return res


# na zywo
@app.post("/api/live/analyze")
async def live_analyze(request: Request, sr: int = Query(..., gt=1000), ref_db: float | None = None,
                       sid: str | None = Query(None, max_length=64), t: float | None = None):
    """
    Body: surowe probki PCM int16 mono (little-endian).
    ref_db: mediana raw_db z poprzednich buforow (ostatnie loudness_ref_s) - glosnosc wzgledna.
    sid, t: identyfikator sluchania i czas konca bufora (s) - historia tempa z ostatnich 30 s.
    """
    raw = await request.body()
    if len(raw) < 2:
        raise HTTPException(400, "Brak probek")
    y = np.frombuffer(raw[: len(raw) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
    from starlette.concurrency import run_in_threadpool
    return await run_in_threadpool(analyzer.analyze_buffer, y, sr, ref_db, sid, t)


# sesje
@app.post("/api/session/events")
async def add_session_event(request: Request):
    ev = await request.json()
    try:
        sessions.add_event(ev)
    except (KeyError, TypeError, ValueError) as e:
        raise HTTPException(400, f"Niepoprawny pomiar: {e}")
    return {"ok": True}


@app.get("/api/session/current")
def current_session():
    return sessions.summary()


@app.post("/api/session/new")
def new_session():
    return {"id": sessions.new_session()}


# aplikacja
# Interfejs React (web/, Vite): `npm run build` w web/ tworzy web/dist. Pliki czytane przy kazdym
# zadaniu, wiec nowy build dziala bez restartu serwera.
WEB_DIST = ROOT / "web" / "dist"

NO_BUILD = """<!doctype html><meta charset="utf-8"><title>NeuroListen</title>
<body style="background:#000;color:#fff;font-family:monospace;padding:40px;line-height:1.6">
<h3>Brak zbudowanego interfejsu</h3>
<p>W katalogu projektu uruchom:</p>
<pre>cd web
npm install
npm run build</pre>
<p>i odswiez te strone.</p></body>"""


@app.get("/", response_class=HTMLResponse)
@app.get("/app", response_class=HTMLResponse)
def index():
    """index.html Reacta bez cache (pliki w assets/ maja skrot zawartosci w nazwie)."""
    if (WEB_DIST / "index.html").is_file():
        return FileResponse(WEB_DIST / "index.html", headers={"Cache-Control": "no-store"})
    return HTMLResponse(NO_BUILD, status_code=503)


@app.get("/{path:path}")
def web_asset(path: str):
    """Pliki z web/dist (assets/*.js, *.css, ...)."""
    target = (WEB_DIST / path).resolve()
    if WEB_DIST.resolve() not in target.parents or not target.is_file():
        raise HTTPException(404)
    cache = "public, max-age=31536000, immutable" if path.startswith("assets/") else "no-cache"
    return FileResponse(target, headers={"Cache-Control": cache})
