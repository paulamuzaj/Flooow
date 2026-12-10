"""Klasyfikacja stanu (cwiartki pobudzenie x nastroj), pewnosc i cele sesji."""
from .config import load_config


def classify_state(arousal, valence):
    cfg = load_config()["states"]
    thr = cfg["threshold"]
    hi_a, hi_v = arousal >= thr, valence >= thr
    for sid, s in cfg["labels"].items():
        if s["arousal_high"] == hi_a and s["valence_high"] == hi_v:
            return sid
    return None


def confidence(arousal, valence):
    """Im dalej od granic cwiartki, tym pewniejsza klasyfikacja stanu."""
    cfg = load_config()["states"]
    margin = min(abs(arousal - cfg["threshold"]), abs(valence - cfg["threshold"]))
    if margin >= cfg["confidence"]["high_margin"]:
        return "wysoka"
    if margin >= cfg["confidence"]["medium_margin"]:
        return "srednia"
    return "niska"


def matches_goal(metrics, rule):
    """rule: {metric: {min: x, max: y}} - min wlacznie (>=), max wylacznie (<)."""
    for key, bounds in rule.items():
        val = metrics.get(key)
        if val is None:
            return False
        if "min" in bounds and val < bounds["min"]:
            return False
        if "max" in bounds and val >= bounds["max"]:
            return False
    return True


def goal_rule_text(rule):
    # Etykiety w jezyku UI sklada aplikacja (web/src/lib/i18n.js); tu tylko identyfikatory
    labels = {m["id"]: m.get("label", m["id"].upper()) for m in load_config()["metrics"]}
    parts = []
    for key, b in rule.items():
        name = labels.get(key, key.upper())
        if "min" in b and "max" in b:
            parts.append(f"{name} {b['min']}–{b['max']}")
        elif "min" in b:
            parts.append(f"{name} ≥ {b['min']}")
        else:
            parts.append(f"{name} < {b['max']}")
    return ", ".join(parts)
