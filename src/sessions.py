"""
Sesje sluchania. Aplikacja wysyla pomiar co ~2 s (POST /api/session/events);
przerwa dluzsza niz session_gap_min zaczyna nowa sesje. Kazda sesja to plik
JSONL w analysis.sessions_dir (jedna linia = jeden pomiar).
"""
import json
import threading
import time
from collections import Counter

import numpy as np

from .config import load_config, metric_ids, project_path
from .states import classify_state, goal_rule_text, matches_goal


def _upgrade(e):
    """Pomiary zapisane przed zmiana wskaznikow: pobudzenie -> energia."""
    if "energy" not in e and "arousal" in e:
        e["energy"] = e["arousal"]
    return e


class SessionStore:
    def __init__(self):
        cfg = load_config()
        self.dir = project_path(cfg["analysis"]["sessions_dir"])
        self.dir.mkdir(parents=True, exist_ok=True)
        self.gap_s = cfg["session_gap_min"] * 60
        self.lock = threading.Lock()
        self.session_id = None
        self.events = []
        self._resume_latest()

    def _resume_latest(self):
        files = sorted(self.dir.glob("*.jsonl"))
        if not files:
            return
        events = []
        with open(files[-1], encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        events.append(_upgrade(json.loads(line)))
                    except json.JSONDecodeError:
                        pass
        if events and time.time() - events[-1]["ts"] < self.gap_s:
            self.session_id = files[-1].stem
            self.events = events

    def new_session(self):
        with self.lock:
            self.session_id = time.strftime("%Y%m%d-%H%M%S")
            self.events = []
        return self.session_id

    def add_event(self, ev):
        keys = metric_ids()
        clean = {
            "ts": time.time(),
            "source": ev.get("source"),
            "track_id": ev.get("track_id"),
            "title": ev.get("title"),  # brak = nieznany utwor (nazwe w jezyku UI daje aplikacja)
            "artist": ev.get("artist"),
            "position": ev.get("position"),
            "bpm": ev.get("bpm"),
        }
        for k in keys:
            clean[k] = float(ev[k])
        clean["state"] = classify_state(clean["energy"], clean["valence"])
        with self.lock:
            expired = bool(self.events) and clean["ts"] - self.events[-1]["ts"] > self.gap_s
            if not self.session_id or expired:
                self.session_id = time.strftime("%Y%m%d-%H%M%S")
                self.events = []
            self.events.append(clean)
            with open(self.dir / f"{self.session_id}.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(clean, ensure_ascii=False) + "\n")

    def summary(self):
        cfg = load_config()
        with self.lock:
            events = list(self.events)
            sid = self.session_id
        state_ids = list(cfg["states"]["labels"])
        goals = [{"id": g["id"], "label": g["label"], "rule_text": goal_rule_text(g["rule"]), "zone_pct": None}
                 for g in cfg["session_goals"]]
        if not events:
            return {"id": sid, "duration_min": 0, "n_tracks": 0, "n_events": 0, "goals": goals,
                    "state_share": {s: 0 for s in state_ids}, "tracks": [], "most_arousing": None,
                    "most_calming": None}

        n = len(events)
        for g, gc in zip(goals, cfg["session_goals"]):
            g["zone_pct"] = round(100 * sum(matches_goal(e, gc["rule"]) for e in events) / n)

        counts = Counter(e["state"] for e in events)
        share = {s: round(100 * counts.get(s, 0) / n) for s in state_ids}

        # Kolejne odtworzenia (ten sam utwor pod rzad = jedno odtworzenie)
        t0 = events[0]["ts"]
        plays = []
        for e in events:
            key = e["track_id"] or e["title"]
            if not plays or plays[-1]["key"] != key:
                plays.append({"key": key, "track_id": e["track_id"], "title": e["title"], "artist": e["artist"],
                              "start_s": round(e["ts"] - t0), "events": []})
            plays[-1]["events"].append(e)
        tracks = []
        for p in plays:
            evs = p.pop("events")
            p.pop("key")
            for k in ("energy", "valence", "entrainment", "groove", "chills"):
                vals = [e[k] for e in evs if e.get(k) is not None]
                p[k] = round(float(np.mean(vals)), 1) if vals else None
            p["state"] = Counter(e["state"] for e in evs).most_common(1)[0][0]
            p["n_events"] = len(evs)
            tracks.append(p)

        # Utwory unikalne - srednie po wszystkich odtworzeniach
        per_track = {}
        for e in events:
            per_track.setdefault(e["track_id"] or e["title"], []).append(e)
        uniq = [{"title": evs[0]["title"], "artist": evs[0]["artist"],
                 "energy": round(float(np.mean([e["energy"] for e in evs])), 1)} for evs in per_track.values()]
        most = max(uniq, key=lambda u: u["energy"])
        least = min(uniq, key=lambda u: u["energy"]) if len(uniq) > 1 else None

        return {
            "id": sid,
            "started_at": t0,
            "duration_min": round((events[-1]["ts"] - t0) / 60),
            "n_tracks": len(uniq),
            "n_events": n,
            "goals": goals,
            "state_share": share,
            "tracks": tracks,
            "most_arousing": most,
            "most_calming": least,
        }
