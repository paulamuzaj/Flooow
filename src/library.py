"""
Biblioteka utworow: skanuje analysis.audio_dir, wyciaga metadane, kolejkuje
analize w tle i trzyma wyniki w cache (analysis.cache_dir/<id>.json).

Nowe utwory wystarczy wrzucic do data/raw_audio/ - przy nastepnym skanie
(GET /api/tracks) zostana wykryte i (gdy auto_analyze) przeanalizowane.

Opcjonalnie data/raw_audio/tracks.yaml nadpisuje metadane:
    "nazwa pliku.wav": { title: "Tytul", artist: "Wykonawca" }
"""
import hashlib
import json
import queue
import re
import threading
import time
import traceback
from pathlib import Path

import yaml

from .analysis import ANALYZER_VERSION
from .config import load_config, project_path


def track_id_for(filename):
    return hashlib.sha1(filename.encode("utf-8")).hexdigest()[:12]


def _parse_filename(stem):
    """'Wykonawca - Tytul -DOPISEK-' -> (wykonawca, tytul)."""
    artist, title = None, stem
    if " - " in stem:
        artist, title = stem.split(" - ", 1)
    title = re.sub(r"\s+-[^-]+-\s*$", "", title).strip() or title  # np. " -DOW FREE SERIES 008-"
    title = title.replace("_", " ")
    return (artist.strip() if artist else None), title


def _read_tags(path):
    try:
        import mutagen  # opcjonalne: pip install mutagen
    except ImportError:
        return {}
    try:
        f = mutagen.File(path, easy=True)
        if not f or not f.tags:
            return {}
        return {k: f.tags[k][0] for k in ("title", "artist") if f.tags.get(k)}
    except Exception:
        return {}


class Library:
    def __init__(self, analyzer):
        cfg = load_config()["analysis"]
        self.analyzer = analyzer
        self.audio_dir = project_path(cfg["audio_dir"])
        self.cache_dir = project_path(cfg["cache_dir"])
        self.extensions = {e.lower() for e in cfg["audio_extensions"]}
        self.auto = cfg.get("auto_analyze", True)
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.tracks = {}
        self.jobs = {}  # id -> {"status": queued|analyzing|error, "progress": float, "error": str}
        self.lock = threading.Lock()
        self.queue = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()

    #  skan
    def _overrides(self):
        p = self.audio_dir / "tracks.yaml"
        if p.exists():
            with open(p, encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        return {}

    def scan(self):
        overrides = self._overrides()
        found = {}
        for p in sorted(self.audio_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in self.extensions:
                continue
            tid = track_id_for(p.name)
            st = p.stat()
            artist, title = _parse_filename(p.stem)
            meta = {"title": title, "artist": artist, **_read_tags(p), **overrides.get(p.name, {})}
            found[tid] = {
                "id": tid,
                "file": p.name,
                "path": p,
                "title": meta.get("title"),
                "artist": meta.get("artist"),
                "size": st.st_size,
                "mtime": int(st.st_mtime),
            }
        with self.lock:
            self.tracks = found
        if self.auto:
            for tid in found:
                if self.status(tid)["status"] == "pending":
                    self.request_analysis(tid)
        return found

    #  cache
    def _cache_path(self, tid):
        return self.cache_dir / f"{tid}.json"

    def _load_cache(self, tid):
        track = self.tracks.get(tid)
        p = self._cache_path(tid)
        if not track or not p.exists():
            return None
        try:
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            return None
        src = data.get("source", {})
        fresh = (data.get("version") == ANALYZER_VERSION
                 and data.get("predictor") == self.analyzer.predictor_name
                 and src.get("size") == track["size"] and src.get("mtime") == track["mtime"])
        return data if fresh else None

    def analysis(self, tid):
        return self._load_cache(tid)

    def status(self, tid):
        with self.lock:
            job = self.jobs.get(tid)
        if job:
            return dict(job)
        if self._load_cache(tid):
            return {"status": "ready", "progress": 1.0}
        return {"status": "pending", "progress": 0.0}

    # analiza
    def request_analysis(self, tid, force=False):
        if tid not in self.tracks:
            raise KeyError(tid)
        with self.lock:
            if tid in self.jobs and self.jobs[tid]["status"] in ("queued", "analyzing"):
                return
            self.jobs[tid] = {"status": "queued", "progress": 0.0}
        if force:
            self._cache_path(tid).unlink(missing_ok=True)
        self.queue.put(tid)

    def _worker(self):
        while True:
            tid = self.queue.get()
            track = self.tracks.get(tid)
            if not track:
                continue

            def progress(p, tid=tid):
                with self.lock:
                    self.jobs[tid] = {"status": "analyzing", "progress": round(p, 2)}

            try:
                progress(0.0)
                t0 = time.time()
                data = self.analyzer.analyze_file(track["path"], progress)
                data["source"] = {"file": track["file"], "size": track["size"], "mtime": track["mtime"]}
                data["analyzed_in_s"] = round(time.time() - t0, 1)
                tmp = self._cache_path(tid).with_suffix(".tmp")
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False)
                tmp.replace(self._cache_path(tid))
                with self.lock:
                    self.jobs.pop(tid, None)
                print(f"[library] Przeanalizowano: {track['file']} ({data['analyzed_in_s']} s)")
            except Exception as e:
                traceback.print_exc()
                with self.lock:
                    self.jobs[tid] = {"status": "error", "progress": 0.0, "error": str(e)}

    # upload
    def save_upload(self, filename, data: bytes):
        name = Path(filename).name
        if Path(name).suffix.lower() not in self.extensions:
            raise ValueError(f"Nieobslugiwany format: {name}")
        target = self.audio_dir / name
        with open(target, "wb") as f:
            f.write(data)
        self.scan()
        return track_id_for(name)

    # publiczne
    def public(self, tid):
        t = self.tracks[tid]
        info = {k: t[k] for k in ("id", "file", "title", "artist")}
        info.update(self.status(tid))
        cached = self._load_cache(tid)
        if cached:
            info["duration"] = cached["duration"]
            info["bpm"] = cached["bpm"]
            info["key"] = cached.get("key")
            info["grid"] = cached.get("grid")
            info["summary"] = cached["summary"]
        return info
