"""
DJ USE: ktore utwory z biblioteki dobrze zmiksuja sie z biezacym.

Skladowe dopasowania (kazda 0..1, wagi w config.yaml -> dj.weights):
- tempo:    roznica BPM do wyrownania pitchem (z polowa/podwojeniem tempa),
- harmonia: relacja kluczy Camelot (ten sam, +-1, A<->B, +2 ...) - konwencja DJ-ska,
- flow:     ciaglosc rdzenia na przejsciu (outro A -> intro B): groove, synchronizacja i kierunek energii,
- bas:      udzial basu w outro biezacego vs intro kandydata ("bas do basu"),
- klimat:   VIBE - zgodnosc kontekstu: nastroj, napiecie afektywne i profil GEMS.

"""
import numpy as np

from .config import load_config, metric_ids

def profile(analysis):
    """Profil utworu do miksowania: tempo, klucz, srednie, intro i outro."""
    cfg = load_config()["dj"]
    ws = [w for w in analysis["windows"] if not w.get("silent")]
    if not ws:
        return None
    bpm = analysis["bpm"]
    dur = analysis["duration"]
    # Intro/outro = pierwsze/ostatnie N taktow (4 beaty), ale nie wiecej niz 1/3 utworu
    edge_s = min(dur / 3, cfg["edge_bars"] * 4 * 60.0 / bpm) if bpm else min(dur / 3, 30.0)

    def avg(sel):
        sel = sel or ws
        return {k: round(float(np.mean([w[k] for w in sel])), 1) for k in metric_ids()} | {
            "bass": round(float(np.mean([w.get("bass", 0.0) for w in sel])) / 100, 3)}  # wskaznik 0-100 -> 0..1

    states = {}
    for w in ws:
        states[w["state"]] = states.get(w["state"], 0) + 1
    grid = analysis.get("grid") or {}
    stable = bool(grid.get("stable", True))
    hop = analysis.get("hop_s", 1.0)

    def snap_bar(t):
        """Do poczatku taktu siatki (4 beaty) nie pozniej niz t."""
        if not (stable and bpm and grid.get("first_beat") is not None):
            return max(0.0, t)
        bar = 4 * 60.0 / bpm
        k = np.floor((t - grid["first_beat"]) / bar)
        return max(0.0, float(grid["first_beat"] + k * bar))

    first_sound = max(0.0, ws[0]["t"] - hop)
    return {
        "bpm": bpm,
        "tempo_stable": stable,
        "outro_s": round(snap_bar(dur - edge_s), 2),
        "entry_s": round(grid["first_beat"] if stable and grid.get("first_beat") is not None
                         and grid["first_beat"] >= first_sound else first_sound, 2),
        "key": analysis.get("key"),
        "duration": dur,
        "edge_s": round(edge_s, 1),
        "avg": avg(ws),
        "intro": avg([w for w in ws if w["t"] <= edge_s]),
        "outro": avg([w for w in ws if w["t"] >= dur - edge_s]),
        "state": max(states, key=states.get),
    }

def tempo_match(bpm_a, bpm_b):
    """O ile trzeba zmienic tempo B, zeby zgralo sie z A (z polowa/podwojeniem)."""
    cfg = load_config()["dj"]["tempo"]
    best = None
    for mult in (1.0, 2.0, 0.5):
        pitch = bpm_a / (bpm_b * mult) - 1
        if best is None or abs(pitch) < abs(best[1]):
            best = (mult, pitch)
    mult, pitch = best
    pct = abs(pitch) * 100
    score = float(np.clip((cfg["max_pct"] - pct) / (cfg["max_pct"] - cfg["perfect_pct"]), 0, 1))
    if mult != 1.0:
        score *= cfg["half_double_factor"]
    return score, round(pitch * 100, 2), mult


def _camelot(code):
    return int(code[:-1]), code[-1]


def key_match(key_a, key_b):
    """Relacja kluczy Camelot -> (wynik, kod relacji, klucz niepewny?). Opisy sklada aplikacja (PL/EN)."""
    if not key_a or not key_b:
        return 0.5, "none", False
    rel = load_config()["dj"]["key_relations"]
    na, la = _camelot(key_a["camelot"])
    nb, lb = _camelot(key_b["camelot"])
    step = (nb - na) % 12  # 0..11, +1 = zgodnie z kolem
    if la == lb and step == 0:
        code = "same"
    elif la == lb and step in (1, 11):
        code = "adjacent"
    elif la != lb and step == 0:
        code = "relative"
    elif la == lb and step == 2:
        code = "energy_boost"
    elif la != lb and step in (1, 11):
        code = "diagonal"
    else:
        code = "other"
    score = rel[code]
    # Niepewny klucz -> wynik blizej neutralnego
    uncertain = "niska" in (key_a.get("confidence"), key_b.get("confidence"))
    if uncertain:
        score = 0.5 + 0.5 * (score - 0.5)
    return float(score), code, uncertain


def energy_delta(a, b):
    return b["avg"]["energy"] - a["avg"]["energy"]


def flow_match(a, b, mode):
    """
    FLOW: czy przejscie nie przerwie doswiadczenia rytmu. Outro A vs intro B:
    zmiana groove i synchronizacji (male = plynnie) oraz zmiana energii wzgledem kierunku seta.
    """
    cfg = load_config()["dj"]["flow"]
    e = load_config()["dj"]["energy"]
    d_e = energy_delta(a, b)
    energy_ok = float(np.exp(-(((d_e - e["targets"][mode]) / e["width"]) ** 2)))
    groove_ok = float(np.clip(1 - abs(b["intro"]["groove"] - a["outro"]["groove"]) / cfg["groove_max_diff"], 0, 1))
    entr_ok = float(np.clip(1 - abs(b["intro"]["entrainment"] - a["outro"]["entrainment"]) / cfg["entrainment_max_diff"], 0, 1))
    w = cfg["weights"]
    score = (w["groove"] * groove_ok + w["entrainment"] * entr_ok + w["energy"] * energy_ok) / sum(w.values())
    return score, round(d_e, 1)


def bass_match(a, b):
    """Bas w outro A vs intro B. Oba mocne = trzeba zamienic basy EQ na przejsciu."""
    cfg = load_config()["dj"]["bass"]
    ba, bb = a["outro"]["bass"], b["intro"]["bass"]
    score = float(np.clip(1 - abs(ba - bb) / cfg["max_diff"], 0, 1))
    return score, ba >= cfg["heavy"] and bb >= cfg["heavy"]


def vibe_match(a, b):
    """VIBE: zgodnosc kontekstu - nastroj, napiecie afektywne i profil GEMS (cosinus)."""
    dv = abs(a["avg"]["valence"] - b["avg"]["valence"])
    dt = abs(a["avg"]["tense"] - b["avg"]["tense"])
    gems = [k for k in metric_ids() if k.startswith("gems_")]
    ga = np.array([a["avg"][k] for k in gems])
    gb = np.array([b["avg"][k] for k in gems])
    cos = float(ga @ gb / (np.linalg.norm(ga) * np.linalg.norm(gb) + 1e-9))
    score = 0.35 * (1 - min(1.0, dv / 40)) + 0.25 * (1 - min(1.0, dt / 40)) + 0.40 * cos
    if a["state"] == b["state"]:
        score = min(1.0, score + 0.1)
    return float(np.clip(score, 0, 1))

def compatibility(a, b, mode, off=()):
    """
    Dopasowanie B do A. Zwraca liczby i kody (bez gotowych zdan): teksty przejscia,
    tagi i opisy w wybranym jezyku sklada aplikacja (web/src/lib/i18n.js).
    """
    cfg = load_config()["dj"]
    w = {k: (0.0 if k in off else v) for k, v in cfg["weights"].items()}
    t_score, pitch, mult = tempo_match(a["bpm"], b["bpm"])
    if not (a["tempo_stable"] and b["tempo_stable"]):
        t_score *= 0.8
    k_score, k_code, k_uncertain = key_match(a["key"], b["key"])
    e_score, e_delta = flow_match(a, b, mode)
    b_score, bass_swap = bass_match(a, b)
    v_score = vibe_match(a, b)
    parts = {"tempo": t_score, "harmonia": k_score, "flow": e_score, "bas": b_score, "klimat": v_score}
    total = sum(w[k] * v for k, v in parts.items()) / sum(w.values()) if sum(w.values()) else 0.0

    d = round(e_delta)
    tags = []
    if b_score >= 0.8:
        tags.append("bass")
    if abs(d) < 4:
        tags.append("smooth")
    elif d > 0:
        tags.append("up2" if d >= 12 else "up")
    else:
        tags.append("down2" if d <= -12 else "down")
    if a["state"] != b["state"]:
        tags.append("state:" + b["state"])

    return {
        "score": round(100 * total),
        "parts": {k: round(100 * v) for k, v in parts.items()},
        "pitch_pct": pitch,
        "tempo_mult": mult,
        "out_of_range": t_score == 0,
        "key_rel": k_code,
        "key_uncertain": k_uncertain,
        "energy_delta": e_delta,
        "bass_swap": bass_swap,
        "state_a": a["state"],
        "state_b": b["state"],
        "tags": tags,
        "transition": {"exit_s": a["outro_s"], "entry_s": b["entry_s"], "edge_bars": cfg["edge_bars"]},
    }


def recommend(library, tid, mode="plynnie", off=()):
    if mode not in load_config()["dj"]["energy"]["targets"]:
        raise ValueError(f"Nieznany tryb: {mode}")
    base_an = library.analysis(tid)
    base = profile(base_an) if base_an else None
    if not base:
        return None
    out = []
    for other in list(library.tracks):
        if other == tid:
            continue
        an = library.analysis(other)
        prof = profile(an) if an else None
        if not prof:
            continue
        t = library.tracks[other]
        out.append({"id": other, "title": t["title"], "artist": t["artist"], "bpm": prof["bpm"],
                    "key": prof["key"], "state": prof["state"], "energy": prof["avg"]["energy"],
                    "source": "BIBLIOTEKA", **compatibility(base, prof, mode, off)})
    out.sort(key=lambda c: -c["score"])
    cfg = load_config()["dj"]
    return {"base": base, "mode": mode, "off": sorted(off), "weights": cfg["weights"],
            "tempo_max_pct": cfg["tempo"]["max_pct"], "candidates": out}
